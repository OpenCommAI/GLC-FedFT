import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

class MNISTFeatureExtractor(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        aux_logits: bool = False,
        output_channels: int = 3,
        output_size: tuple = (28, 28)
    ):
        super().__init__()
        self.output_size = output_size
        self.output_channels = output_channels

        base = models.googlenet(
            weights=models.GoogLeNet_Weights.IMAGENET1K_V1 if pretrained else None,
            aux_logits=True if pretrained else False
        )
        self.backbone = nn.Sequential(
            base.conv1,    base.maxpool1,
            base.conv2,    base.conv3,   base.maxpool2,
            base.inception3a, base.inception3b, base.maxpool3,
            base.inception4a, base.inception4b,
            base.inception4c, base.inception4d, base.inception4e,
            base.maxpool4,
            base.inception5a, base.inception5b,
        )
        self.reduce = nn.Conv2d(1024, output_channels, kernel_size=1)

        self.teacher_model = None
        self.teacher_device = None
        self.teacher_layer_name = None
        self._teacher_hook = None
        self._teacher_buf = None

    def attach_teacher(self, model: nn.Module, layer_name: str | None = None, device: torch.device | None = None):
        self.teacher_model = model.module if isinstance(model, nn.DataParallel) else model
        self.teacher_model.eval()

        self.teacher_device = device if device is not None else next(self.teacher_model.parameters()).device
        self.teacher_layer_name = layer_name
        self._teacher_buf = None


        if self._teacher_hook is not None:
            self._teacher_hook.remove()
            self._teacher_hook = None

        if layer_name is not None:
            modules = dict(self.teacher_model.named_modules())
            assert layer_name in modules, f"[extractor] teacher has no layer '{layer_name}'"
            self._teacher_hook = modules[layer_name].register_forward_hook(
                lambda m, inp, out: setattr(self, "_teacher_buf", out.detach())
            )

    @torch.no_grad()
    def _teacher_features(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.teacher_model is None:
            return None

        x = x.to(self.teacher_device, non_blocking=True).float()

        if not hasattr(self, "_teacher_in_ch") or self._teacher_in_ch is None:
            in_ch = None
            for m in self.teacher_model.modules():
                if isinstance(m, nn.Conv2d):
                    in_ch = m.in_channels
                    break
            self._teacher_in_ch = in_ch if in_ch is not None else 3

        req_c = self._teacher_in_ch
        cur_c = x.size(1)

        if cur_c != req_c:
            if req_c == 1 and cur_c == 3:
                x = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3])
            elif req_c == 3 and cur_c == 1:
                x = x.repeat(1, 3, 1, 1)
            else:
                mapper = nn.Conv2d(cur_c, req_c, kernel_size=1, bias=False).to(x.device)
                mapper.weight.data.zero_()
                c = min(cur_c, req_c)
                mapper.weight.data[:c, :c, 0, 0] = torch.eye(c, device=x.device)
                x = mapper(x)

        out = self.teacher_model(x)
        if isinstance(out, (tuple, list)): 
            out = out[0]

        if self.teacher_layer_name is not None:
            feat = self._teacher_buf
            self._teacher_buf = None
            return feat
        else:
            return out 


    def _resize_to_output(self, feat: torch.Tensor) -> torch.Tensor:
        return F.interpolate(feat, size=self.output_size, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tfeat = self._teacher_features(x)  
        if tfeat is not None:
            if tfeat.dim() == 2:  # logits [B, C] -> [B, C, 1, 1]
                tfeat = tfeat.unsqueeze(-1).unsqueeze(-1)
            if tfeat.dim() == 4:
           
                in_ch = tfeat.shape[1]
                if in_ch != self.output_channels:
                    
                    mapper = nn.Conv2d(in_ch, self.output_channels, kernel_size=1, bias=False).to(tfeat.device)
                    # mapper.weight.data.zero_()
                  
                    # c = min(in_ch, self.reduce.in_channels)
                    # mapper.weight.data[:c, :c, 0, 0] = torch.eye(c, device=tfeat.device)out
                    nn.init.kaiming_normal_(mapper.weight)
                    tfeat = mapper(tfeat)
                else:
                    tfeat = self.reduce(tfeat)          # [B, output_channels, H', W']
                tfeat = self._resize_to_output(tfeat)
                return tfeat

        feat = self.backbone(x)                     # [B,1024,7,7]
        feat = self.reduce(feat)                    # [B,output_channels,7,7]
        feat = self._resize_to_output(feat)         # [B,output_channels,H_out,W_out]
        return feat

    @staticmethod
    def default_transform(resize: int = 224) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize(resize),
            # transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225],
            ),
        ])


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class CIFARFeatureExtractor(nn.Module):
    """
    默认 forward() 输出 [B,3,32,32] 的“图像状增强数据”，能直接送入 LeNet。
    如需向量特征，可调用 feature_vector(x)。
    """
    def __init__(self, pretrained_path=None,
                 vec_channels=512,     # 中间向量通道数
                 img_channels=3,       # LeNet 期望的输入通道
                 out_size=32,          # LeNet 期望的空间尺寸
                 use_in_norm=True):    # 是否对伪图像做 InstanceNorm 稳定分布
        super().__init__()
        base = models.googlenet(weights=None, aux_logits=False)

        # CIFAR 适配
        base.conv1    = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool1 = nn.Identity()
        base.aux1 = None; base.aux2 = None
        base.fc = nn.Linear(base.fc.in_features, 10)

        if pretrained_path:
            sd = torch.load(pretrained_path, map_location="cpu")
            base.load_state_dict(sd, strict=False)

        # 主干
        self.backbone = nn.Sequential(
            base.conv1, base.maxpool1,
            base.conv2, base.conv3, base.maxpool2,
            base.inception3a, base.inception3b, base.maxpool3,
            base.inception4a, base.inception4b, base.inception4c,
            base.inception4d, base.inception4e, base.maxpool4,
            base.inception5a, base.inception5b
        )

        # 1024 -> vec_channels（为向量或图像投影做准备）
        self.reduce_vec = nn.Conv2d(1024, vec_channels, kernel_size=1, bias=False)

        # 向“图像状”输出的投影：vec_channels -> 3 通道
        self.img_proj = nn.Conv2d(vec_channels, img_channels, kernel_size=1, bias=True)
        self.out_size = out_size

        self.use_in_norm = use_in_norm
        if use_in_norm:
            self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)

    def feature_vector(self, x):
        """返回 [B, vec_channels] 的全局向量特征（可做别的用途）"""
        feat = self.backbone(x)              # [B,1024,h,w]
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)  # [B,vec_channels]

    def forward(self, x):
        """
        默认输出 [B,3,32,32] 的“伪图像”，可直接喂给 LeNet。
        不改变你调用处的任何参数或写法。
        """
        feat = self.backbone(x)              # [B,1024,h,w]（h,w一般为1~2）
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        y = self.img_proj(feat)              # [B,3,h,w]
        y = F.interpolate(y, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)  # [B,3,32,32]
        if self.use_in_norm:
            y = self.img_norm(y)             # 稳定分布，便于与原图归一化对齐
        return y

    @staticmethod
    def _teacher_backbone(teacher: nn.Module) -> nn.Sequential:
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

        return nn.Sequential(
            teacher.conv1, teacher.maxpool1,
            teacher.conv2, teacher.conv3, teacher.maxpool2,
            teacher.inception3a, teacher.inception3b, teacher.maxpool3,
            teacher.inception4a, teacher.inception4b, teacher.inception4c,
            teacher.inception4d, teacher.inception4e, teacher.maxpool4,
            teacher.inception5a, teacher.inception5b
        )

    def sync_from_teacher(self, teacher: nn.Module, device, freeze: bool = True):
        """
        用合并后的 teacher 模型刷新 self.backbone 的各个子模块引用。
        注意：这里是“引用替换”，不是 state_dict 拷贝。
        """
        self.backbone = self._teacher_backbone(teacher)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.to(device).eval()

    @torch.no_grad()
    def sync_from_teacher_ema(self, teacher: nn.Module, device, beta: float = 0.1, freeze: bool = True):
        """
        用 teacher backbone 对当前 extractor backbone 做 EMA 更新。
        beta 越小，特征分布变化越平滑；beta=1.0 等价于硬同步参数。
        """
        beta = float(max(0.0, min(1.0, beta)))
        self.to(device)
        teacher_backbone = self._teacher_backbone(teacher).to(device).eval()

        current_state = self.backbone.state_dict()
        teacher_state = teacher_backbone.state_dict()
        ema_state = {}

        for key, current_value in current_state.items():
            teacher_value = teacher_state[key].to(device=current_value.device)
            if torch.is_floating_point(current_value):
                teacher_value = teacher_value.to(dtype=current_value.dtype)
                ema_state[key] = current_value.mul(1.0 - beta).add(teacher_value, alpha=beta)
            else:
                ema_state[key] = teacher_value.to(dtype=current_value.dtype)

        self.backbone.load_state_dict(ema_state, strict=True)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.eval()
