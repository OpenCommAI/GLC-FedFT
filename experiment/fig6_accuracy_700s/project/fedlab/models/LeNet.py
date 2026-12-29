import torch
import torch.nn as nn

# 定义LeNet-5模型

import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet5(nn.Module):
    def __init__(self, num_classes=10, p_drop_conv=0.1, p_drop_fc=0.5):
        super().__init__()
        # 比原版LeNet略加宽：更适合CIFAR10
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=1, padding=2)  # 32x32 -> 32x32
        self.pool1 = nn.AvgPool2d(2, 2)                                    # 32x32 -> 16x16
        self.do1   = nn.Dropout2d(p_drop_conv)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2) # 16x16 -> 16x16
        self.pool2 = nn.AvgPool2d(2, 2)                                    # 16x16 -> 8x8
        self.do2   = nn.Dropout2d(p_drop_conv)

        # 固定到4x4，避免动态建fc，稳妥简单
        self.adapt = nn.AdaptiveAvgPool2d((4, 4))                          # 8x8 -> 4x4
        self.fc1 = nn.Linear(32 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        self.dofc1 = nn.Dropout(p_drop_fc)
        self.dofc2 = nn.Dropout(p_drop_fc)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.do1(x)
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.do2(x)
        x = self.adapt(x)                 # B,32,4,4
        x = torch.flatten(x, 1)           # B,512
        x = F.relu(self.fc1(x)); x = self.dofc1(x)
        x = F.relu(self.fc2(x)); x = self.dofc2(x)
        return self.fc3(x)

# class LeNet5(nn.Module):
#     def __init__(self):
#         super(LeNet5, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5, stride=1)
#         self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
#         self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
#         self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
#         self.fc1 = None
#         # self.fc1 = nn.Linear(in_features=16 * 4 * 4, out_features=120)
#         self.fc2 = nn.Linear(in_features=120, out_features=84)
#         self.fc3 = nn.Linear(in_features=84, out_features=10)
        
#     def forward(self, x):
#         x = self.pool1(torch.relu(self.conv1(x)))
#         x = self.pool2(torch.relu(self.conv2(x)))
#         if self.fc1 is None:
#             flat_dim = x.shape[1] * x.shape[2] * x.shape[3]
#             self.fc1 = nn.Linear(flat_dim, 120).to(x.device)
#         x = torch.flatten(x, 1)
#         # x = x.view(-1, 16 * 4 * 4)
#         x = torch.relu(self.fc1(x))
#         x = torch.relu(self.fc2(x))
#         x = self.fc3(x)
#         return x


import torch
import torch.nn as nn
import torch.nn.functional as F

# class LeNet5(nn.Module):
#     def __init__(self):
#         super(LeNet5, self).__init__()
        
#         self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2)
#         self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

#         self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2)
#         self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
#         self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
#         self.pool3 = nn.AvgPool2d(kernel_size=2, stride=2)

#         self.conv4 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
#         self.pool4 = nn.AvgPool2d(kernel_size=2, stride=2)

#         # 全连接层
#         self.fc1 = nn.Linear(256 * 2 * 2, 512)  
#         self.fc2 = nn.Linear(512, 256)
#         self.fc3 = nn.Linear(256, 10) 
        
#     def forward(self, x):
#         x = self.pool1(torch.relu(self.conv1(x))) 
#         x = self.pool2(torch.relu(self.conv2(x)))  
#         x = self.pool3(torch.relu(self.conv3(x))) 
#         x = self.pool4(torch.relu(self.conv4(x)))  
        
#         x = torch.flatten(x, 1) 
#         x = torch.relu(self.fc1(x))  
#         x = torch.relu(self.fc2(x))  
#         x = self.fc3(x)  
#         return x