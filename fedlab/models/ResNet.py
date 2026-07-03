import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    """用于ResNet的小型基本残差块"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        # 卷积层1
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # 卷积层2
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 残差连接（shortcut）
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))  # 卷积1 -> BatchNorm -> ReLU
        out = self.bn2(self.conv2(out))  # 卷积2 -> BatchNorm
        out += self.shortcut(x)  # 加上shortcut
        out = self.relu(out)  # 最后加上ReLU
        return out


class CifarResNet(nn.Module):
    """专为CIFAR-10设计的ResNet变体，结构更小"""
    def __init__(self, num_classes=10):
        super(CifarResNet, self).__init__()
        self.in_channels = 16

        # 第一层：3x3卷积，16个滤波器
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 固定的残差层结构
        # ResNet-20 结构（每个阶段3个BasicBlock）
        self.layer1 = self._make_layer(16, 3, stride=1)  # 第一个阶段：16个滤波器
        self.layer2 = self._make_layer(32, 3, stride=2)  # 第二个阶段：32个滤波器，第一个block步幅为2
        self.layer3 = self._make_layer(64, 3, stride=2)  # 第三个阶段：64个滤波器，第一个block步幅为2

        # 全连接层
        self.fc = nn.Linear(64 * BasicBlock.expansion, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        layers = []
        # 第一个block使用stride调整图像尺寸
        layers.append(BasicBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels * BasicBlock.expansion
        # 后续的block保持步幅为1
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 第一层卷积 + BatchNorm + ReLU
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)  # 第一个残差块
        out = self.layer2(out)  # 第二个残差块
        out = self.layer3(out)  # 第三个残差块
        out = F.avg_pool2d(out, 8)  # 4x4的平均池化
        out = out.view(out.size(0), -1)  # 展平
        out = self.fc(out)  # 全连接层输出
        return out

# # 初始化模型，输出类别数为10（适应CIFAR-10）
# model = CifarResNet(num_classes=10)
# print(model)
