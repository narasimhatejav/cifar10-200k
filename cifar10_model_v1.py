import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from tqdm import tqdm

# CIFAR-10 mean and std
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

class AlbumentationsTransform:
    """Wrapper for Albumentations transforms"""
    def __init__(self, transform):
        self.transform = transform
    
    def __call__(self, img):
        # Convert PIL to numpy
        img = np.array(img)
        # Apply augmentations
        augmented = self.transform(image=img)
        # Return tensor (already on CPU, will be moved to device in training loop)
        return augmented['image']

# Training transforms with Albumentations
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Affine(
        translate_percent={'x': (-0.1, 0.1), 'y': (-0.1, 0.1)},
        scale=(0.9, 1.1),
        rotate=(-15, 15),
        p=0.5
    ),
    A.CoarseDropout(
        num_holes=1,
        max_height=16,
        max_width=16,
        min_height=16,
        min_width=16,
        fill_value=tuple([int(x * 255) for x in CIFAR10_MEAN]),
        p=0.5
    ),
    A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ToTensorV2()
])

# Test transforms
test_transform = A.Compose([
    A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ToTensorV2()
])

class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class CIFAR10Net(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        self.c1 = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),

            nn.Conv2d(12, 20, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),

            nn.Conv2d(20, 28, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(28),
            nn.ReLU(inplace=True),
        )


        self.c2 = nn.Sequential(
            DepthwiseSeparableConv(28, 32, kernel_size=3, padding=1),

            DepthwiseSeparableConv(32, 40, kernel_size=3, padding=1),

            nn.Conv2d(40, 48, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # C3 Block - More dilated convolutions
        self.c3 = nn.Sequential(
            nn.Conv2d(48, 40, kernel_size=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),

            nn.Conv2d(40, 48, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),

            nn.Conv2d(48, 56, kernel_size=1, bias=False),
            nn.BatchNorm2d(56),
            nn.ReLU(inplace=True),
        )

        self.C4 = nn.Sequential(
            nn.Conv2d(56, 60, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(60),
            nn.ReLU(inplace=True),

            nn.Conv2d(60, 64, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 72, kernel_size=3, stride=2, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(72),
            nn.ReLU(inplace=True),
        )

        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Fully Connected layer
        self.fc = nn.Linear(72, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.c1(x)
        x = self.c2(x)
        x = self.c3(x)
        x = self.C4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def print_model_summary(model, input_size=(3, 32, 32)):
    """Print detailed model summary in tabular format"""
    device = next(model.parameters()).device
    summary = {}
    hooks = []
    
    def register_hook(module):
        def hook(module, input, output):
            class_name = str(module.__class__).split(".")[-1].split("'")[0]
            module_idx = len(summary)
            m_key = f"{class_name}-{module_idx+1}"
            
            summary[m_key] = {}
            summary[m_key]["input_shape"] = list(input[0].size())
            summary[m_key]["input_shape"][0] = -1
            
            if isinstance(output, (list, tuple)):
                summary[m_key]["output_shape"] = [[-1] + list(o.size())[1:] for o in output]
            else:
                summary[m_key]["output_shape"] = list(output.size())
                summary[m_key]["output_shape"][0] = -1
            
            params = 0
            if hasattr(module, "weight") and hasattr(module.weight, "size"):
                params += torch.prod(torch.LongTensor(list(module.weight.size()))).item()
            if hasattr(module, "bias") and hasattr(module.bias, "size"):
                params += torch.prod(torch.LongTensor(list(module.bias.size()))).item()
            summary[m_key]["nb_params"] = params
        
        if not isinstance(module, nn.Sequential) and \
           not isinstance(module, nn.ModuleList) and \
           not (module == model):
            hooks.append(module.register_forward_hook(hook))
    
    model.apply(register_hook)
    x = torch.zeros(1, *input_size).to(device)
    model(x)
    
    for h in hooks:
        h.remove()
    
    # Print summary
    print("=" * 64)
    print(f"{'Layer (type)':<30} {'Output Shape':<20} {'Param #':<10}")
    print("=" * 64)
    
    total_params = 0
    trainable_params = 0
    
    for layer in summary:
        output_shape = str(summary[layer]["output_shape"])
        params = summary[layer]["nb_params"]
        total_params += params
        trainable_params += params
        
        print(f"{layer:<30} {output_shape:<20} {params:,}")
    
    print("=" * 64)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Non-trainable params: 0")
    print("=" * 64)

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for inputs, labels in pbar:
        # Explicitly move to device and ensure contiguous memory
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss/len(pbar):.3f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss / len(dataloader), 100. * correct / total

def test(model, dataloader, criterion, device):
    """Test the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Testing')
        for inputs, labels in pbar:
            # Explicitly move to device
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{running_loss/len(pbar):.3f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    return running_loss / len(dataloader), 100. * correct / total

def main():
    # Device configuration
    try:
        if torch.backends.mps.is_available():
            device = torch.device('mps')
            print(f'Using device: MPS (Apple Silicon GPU)')
        elif torch.cuda.is_available():
            device = torch.device('cuda')
            print(f'Using device: CUDA')
        else:
            device = torch.device('cpu')
            print(f'Using device: CPU')
    except Exception as e:
        print(f'Error setting device: {e}')
        device = torch.device('cpu')
        print(f'Falling back to CPU')
    
    # Load CIFAR-10 dataset
    print('\nLoading CIFAR-10 dataset...')
    try:
        trainset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True,
            transform=AlbumentationsTransform(train_transform)
        )
        print(f'Training set loaded: {len(trainset)} images')
        
        testset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True,
            transform=AlbumentationsTransform(test_transform)
        )
        print(f'Test set loaded: {len(testset)} images')
    except Exception as e:
        print(f'Error loading dataset: {e}')
        return
    
    try:
        trainloader = DataLoader(trainset, batch_size=128, shuffle=True, 
                                num_workers=0, pin_memory=False)
        testloader = DataLoader(testset, batch_size=128, shuffle=False, 
                               num_workers=0, pin_memory=False)
        print(f'DataLoaders created: {len(trainloader)} training batches, {len(testloader)} test batches')
    except Exception as e:
        print(f'Error creating DataLoaders: {e}')
        return
    
    # Create model
    print('\nInitializing model...')
    try:
        model = CIFAR10Net(num_classes=10).to(device)
        print('Model created and moved to device successfully')
    except Exception as e:
        print(f'Error creating model: {e}')
        return
    
    # Print model summary
    print('\n')
    try:
        print_model_summary(model, input_size=(3, 32, 32))
    except Exception as e:
        print(f'Error printing model summary: {e}')
        print('Skipping summary...')
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.01, epochs=50,
        steps_per_epoch=len(trainloader), pct_start=0.2
    )
    
    # Training loop
    print('\n' + '='*60)
    print('Starting training...')
    print('='*60)
    best_acc = 0.0
    patience = 10
    patience_counter = 0

    try:
        for epoch in range(50):
            print(f'\nEpoch {epoch+1}/50')
            train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, device)
            test_loss, test_acc = test(model, testloader, criterion, device)

            # Step scheduler
            for _ in range(len(trainloader)):
                scheduler.step()

            print(f'Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.2f}%')
            print(f'Test Loss: {test_loss:.3f} | Test Acc: {test_acc:.2f}%')

            # Save best model and handle early stopping
            if test_acc > best_acc:
                best_acc = test_acc
                patience_counter = 0
                torch.save(model.state_dict(), 'best_model.pth')
                print(f'✓ Best model saved with accuracy: {best_acc:.2f}%')
            else:
                patience_counter += 1
                print(f'No improvement for {patience_counter}/{patience} epochs')

            # Early stopping based on patience
            if patience_counter >= patience:
                print(f'\nEarly stopping triggered after {patience} epochs without improvement')
                print(f'Best Test Accuracy: {best_acc:.2f}%')
                break
    except Exception as e:
        print(f'\nError during training: {e}')
        import traceback
        traceback.print_exc()
        return
    
    print(f'\nTraining complete!')
    print(f'Best Test Accuracy: {best_acc:.2f}%')
    print(f'Total Parameters: {total_params:,}')

if __name__ == '__main__':
    main()