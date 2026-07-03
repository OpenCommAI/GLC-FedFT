
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from copy import deepcopy
import os

class CIFARFeatureExtractor(nn.Module):
    """
    默认 forward() 输出 [B,3,32,32] 的“图像状增强数据”，能直接送入 LeNet。
    如需向量特征，可调用 feature_vector(x)。
    """
    def __init__(self,
                 vec_channels=512,
                 img_channels=3,
                 out_size=32,
                 use_in_norm=True):
        super().__init__()

        # === 1. 官方 ImageNet-1K 预训练 GoogLeNet ===
        from torchvision.models import GoogLeNet_Weights
        base = models.googlenet(
            weights=GoogLeNet_Weights.IMAGENET1K_V1,
            aux_logits=True
        )

        # === 2. CIFAR / ImageNet32 适配 ===
        base.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        base.maxpool1 = nn.Identity()
        base.aux1 = None
        base.aux2 = None

        # 去掉分类头，只保留 backbone
        base.fc = nn.Identity()

        # === 3. 主干（保持你原来的精细拆解） ===
        self.backbone = nn.Sequential(
            base.conv1, base.maxpool1,
            base.conv2, base.conv3, base.maxpool2,
            base.inception3a, base.inception3b, base.maxpool3,
            base.inception4a, base.inception4b, base.inception4c,
            base.inception4d, base.inception4e, base.maxpool4,
            base.inception5a, base.inception5b
        )

        # 1024 → vec_channels
        self.reduce_vec = nn.Conv2d(1024, vec_channels, kernel_size=1, bias=False)

        # vec_channels → 3（伪图像）
        self.img_proj = nn.Conv2d(vec_channels, img_channels, kernel_size=1, bias=True)
        self.out_size = out_size

        self.use_in_norm = use_in_norm
        if use_in_norm:
            self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)

    def feature_vector(self, x):
        feat = self.backbone(x)
        feat = self.reduce_vec(feat)
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.reduce_vec(feat)
        y = self.img_proj(feat)
        y = F.interpolate(
            y, size=(self.out_size, self.out_size),
            mode="bilinear", align_corners=False
        )
        if self.use_in_norm:
            y = self.img_norm(y)
        return y

    def sync_from_teacher(self, teacher: nn.Module, device, freeze: bool = True):
        """
        用合并后的 teacher 模型刷新 self.backbone 的各个子模块引用。
        注意：这里是“引用替换”，不是 state_dict 拷贝。
        """
        if isinstance(teacher, nn.DataParallel):
            teacher = teacher.module

        need = [
            "conv1","maxpool1",
            "conv2","conv3","maxpool2",
            "inception3a","inception3b","maxpool3",
            "inception4a","inception4b","inception4c",
            "inception4d","inception4e","maxpool4",
            "inception5a","inception5b"
        ]
        for name in need:
            if not hasattr(teacher, name):
                raise RuntimeError(f"Teacher missing layer: {name}")

        self.backbone = nn.Sequential(
            teacher.conv1, teacher.maxpool1,
            teacher.conv2, teacher.conv3, teacher.maxpool2,
            teacher.inception3a, teacher.inception3b, teacher.maxpool3,
            teacher.inception4a, teacher.inception4b, teacher.inception4c,
            teacher.inception4d, teacher.inception4e, teacher.maxpool4,
            teacher.inception5a, teacher.inception5b
        )
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.to(device).eval()
