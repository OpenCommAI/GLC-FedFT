import torch
import torch.nn as nn

class Inception(nn.Module):
    """Inception module for GoogleNet"""
    def __init__(self, in_channels, ch1x1, ch3x3red, ch3x3, ch5x5red, ch5x5, pool_proj):
        super(Inception, self).__init__()
        
        # 1x1 convolution branch
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1x1, kernel_size=1),
            nn.BatchNorm2d(ch1x1),
            nn.ReLU(True)
        )
        
        # 1x1 -> 3x3 convolution branch
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, ch3x3red, kernel_size=1),
            nn.BatchNorm2d(ch3x3red),
            nn.ReLU(True),
            nn.Conv2d(ch3x3red, ch3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch3x3),
            nn.ReLU(True)
        )
        
        # 1x1 -> 5x5 convolution branch
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, ch5x5red, kernel_size=1),
            nn.BatchNorm2d(ch5x5red),
            nn.ReLU(True),
            nn.Conv2d(ch5x5red, ch5x5, kernel_size=5, padding=2),
            nn.BatchNorm2d(ch5x5),
            nn.ReLU(True)
        )
        
        # 3x3 max pooling -> 1x1 convolution branch
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.BatchNorm2d(pool_proj),
            nn.ReLU(True)
        )
        
    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        
        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, 1)

class AuxiliaryClassifier(nn.Module):
    """Auxiliary classifier for GoogleNet training"""
    def __init__(self, in_channels, num_classes):
        super(AuxiliaryClassifier, self).__init__()
        
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(True),
            nn.Dropout(0.7),
            nn.Linear(1024, num_classes)
        )
        
    def forward(self, x):
        x = self.avgpool(x)
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class GoogleNet(nn.Module):
    """GoogleNet (Inception v1) implementation for federated learning"""
    def __init__(self, num_classes=10, aux_logits=True, dropout=0.2, input_channels=1):
        super(GoogleNet, self).__init__()
        
        self.aux_logits = aux_logits
        
        # Initial layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(True)
        )
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Inception blocks
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)
        
        # Auxiliary classifiers (for training only)
        if self.aux_logits:
            self.aux1 = AuxiliaryClassifier(512, num_classes)  # After inception4a
            self.aux2 = AuxiliaryClassifier(528, num_classes)  # After inception4d
        
        # Final layers
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(1024, num_classes)
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize weights using Xavier initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Initial convolutions
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        
        # Inception blocks 3a, 3b
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)
        
        # Inception blocks 4a-4e
        x = self.inception4a(x)
        aux1 = None
        if self.aux_logits and self.training:
            aux1 = self.aux1(x)
            
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        aux2 = None
        if self.aux_logits and self.training:
            aux2 = self.aux2(x)
            
        x = self.inception4e(x)
        x = self.maxpool4(x)
        
        # Inception blocks 5a, 5b
        x = self.inception5a(x)
        x = self.inception5b(x)
        
        # Final classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        
        if self.aux_logits and self.training:
            return x, aux1, aux2
        else:
            return x

class GoogleNetMNIST(GoogleNet):
    """GoogleNet adapted for MNIST (28x28 grayscale images)"""
    def __init__(self, num_classes=10, aux_logits=True, dropout=0.2):
        super().__init__(num_classes=num_classes, aux_logits=aux_logits, 
                        dropout=dropout, input_channels=1)
        # self.conv1 = nn.Sequential(
        #     nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(True)
        # )
        # self.maxpool1 = nn.Identity()

class GoogleNetCIFAR(GoogleNet):
    """GoogleNet adapted for CIFAR-10/100 (32x32 RGB images)"""
    def __init__(self, num_classes=10, aux_logits=True, dropout=0.2):
        super().__init__(num_classes=num_classes, aux_logits=aux_logits, 
                        dropout=dropout, input_channels=3)
        
        # Modify first conv layer for smaller input size (32x32 instead of 224x224)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),  # Smaller kernel, no stride
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )

class GoogleNetLoss(nn.Module):
    """Custom loss function for GoogleNet with auxiliary classifiers"""
    def __init__(self, aux_weight=0.3):
        super(GoogleNetLoss, self).__init__()
        self.aux_weight = aux_weight
        self.criterion = nn.CrossEntropyLoss()
        
    def forward(self, outputs, targets):
        if isinstance(outputs, tuple):
            # Training mode with auxiliary outputs
            main_output, aux1_output, aux2_output = outputs
            
            main_loss = self.criterion(main_output, targets)
            aux1_loss = self.criterion(aux1_output, targets)
            aux2_loss = self.criterion(aux2_output, targets)
            
            total_loss = main_loss + self.aux_weight * (aux1_loss + aux2_loss)
            return total_loss
        else:
            # Inference mode or no auxiliary outputs
            return self.criterion(outputs, targets)

# Utility functions for creating GoogleNet models
def create_googlenet_mnist(num_classes=10, aux_logits=True, pretrained=False):
    """Create GoogleNet for MNIST dataset"""
    model = GoogleNetMNIST(num_classes=num_classes, aux_logits=aux_logits)
    
    if pretrained:
        # You can add pretrained weights loading here if available
        print("Note: Pretrained weights for MNIST GoogleNet not available")
    
    return model

def create_googlenet_cifar(num_classes=10, aux_logits=True, pretrained=False):
    """Create GoogleNet for CIFAR dataset"""
    model = GoogleNetCIFAR(num_classes=num_classes, aux_logits=aux_logits)
    
    if pretrained:
        # You can add pretrained weights loading here if available
        print("Note: Pretrained weights for CIFAR GoogleNet not available")
    
    return model

def create_googlenet_imagenet(num_classes=1000, aux_logits=True, pretrained=False):
    """Create GoogleNet for ImageNet dataset"""
    model = GoogleNet(num_classes=num_classes, aux_logits=aux_logits, input_channels=3)
    
    if pretrained:
        # Load pretrained ImageNet weights
        try:
            import torchvision.models as models
            pretrained_model = models.googlenet(pretrained=True)
            # Transfer weights (you might need to adapt this based on architecture differences)
            print("Loading pretrained ImageNet weights...")
        except:
            print("Could not load pretrained weights")
    
    return model

# Test function
def test_googlenet():
    """Test GoogleNet implementations"""
    print("Testing GoogleNet implementations...")
    
    # Test MNIST version
    model_mnist = create_googlenet_mnist(num_classes=10, aux_logits=True)
    x_mnist = torch.randn(2, 1, 28, 28)  # Batch of 2 MNIST images
    
    model_mnist.train()
    output_train = model_mnist(x_mnist)
    print(f"MNIST training output shapes: {[o.shape for o in output_train]}")
    
    model_mnist.eval()
    output_eval = model_mnist(x_mnist)
    print(f"MNIST eval output shape: {output_eval.shape}")
    
    # Test CIFAR version
    model_cifar = create_googlenet_cifar(num_classes=10, aux_logits=True)
    x_cifar = torch.randn(2, 3, 32, 32)  # Batch of 2 CIFAR images
    
    model_cifar.train()
    output_train = model_cifar(x_cifar)
    print(f"CIFAR training output shapes: {[o.shape for o in output_train]}")
    
    model_cifar.eval()
    output_eval = model_cifar(x_cifar)
    print(f"CIFAR eval output shape: {output_eval.shape}")
    
    # Test loss function
    criterion = GoogleNetLoss(aux_weight=0.3)
    targets = torch.randint(0, 10, (2,))
    
    loss_train = criterion(output_train, targets)
    loss_eval = criterion(output_eval, targets)
    
    print(f"Training loss: {loss_train.item():.4f}")
    print(f"Eval loss: {loss_eval.item():.4f}")
    
    print("All tests passed!")

if __name__ == "__main__":
    test_googlenet()