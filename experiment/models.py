"""Legacy-protocol Web-SSL models, separate from the completed 20-round pilot.

No model is instantiated or downloaded at import.  The frozen Web-SSL backbone
has dynamic, float32 low-rank factors only in the last two blocks' Q/V and in a
random, frozen classification layer.  Client alpha/r and server raw-AB scaling
are explicit caller choices, intentionally retaining the approved legacy rule.
"""
from __future__ import annotations

import math
import re
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class DynamicLinearLoRA(nn.Module):
    """A frozen Linear with replaceable factors or a frozen fused dense weight."""
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.register_parameter("A", None)
        self.register_parameter("B", None)
        self.register_buffer("_dense_weight", None, persistent=False)
        self.scale = 1.0

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def clear(self):
        self.A = None
        self.B = None
        self._dense_weight = None
        self.scale = 1.0

    def set_factors(self, a: torch.Tensor, b: torch.Tensor, scale: float,
                    trainable: bool):
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] < 1
                or a.shape[0] != b.shape[1]
                or a.shape[1] != self.in_features or b.shape[0] != self.out_features):
            raise ValueError(f"Invalid factors A={tuple(a.shape)}, B={tuple(b.shape)} "
                             f"for Linear({self.in_features}, {self.out_features})")
        if not math.isfinite(float(scale)):
            raise ValueError("LoRA scale must be finite")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Non-finite LoRA factors")
        self._dense_weight = None
        self.A = nn.Parameter(a.detach().to(device=self.base.weight.device, dtype=torch.float32).clone(),
                              requires_grad=trainable)
        self.B = nn.Parameter(b.detach().to(device=self.base.weight.device, dtype=torch.float32).clone(),
                              requires_grad=trainable)
        self.scale = float(scale)

    @torch.no_grad()
    def set_dense_delta(self, delta: torch.Tensor | None):
        self.clear()
        if delta is None:
            return
        if delta.shape != self.base.weight.shape or not torch.isfinite(delta).all():
            raise ValueError(f"Invalid dense delta {tuple(delta.shape)} for {tuple(self.base.weight.shape)}")
        # Matches temporary legacy W.add_(delta.to(W.dtype)) semantics. The
        # original base remains immutable; no extra dense matmul in forward.
        increment = delta.detach().to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        self._dense_weight = (self.base.weight.detach() + increment).contiguous()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self._dense_weight is not None:
            return F.linear(inputs, self._dense_weight, self.base.bias)
        output = self.base(inputs)
        if self.A is not None:
            # Keep factor arithmetic and factor gradients in float32 even when
            # the caller runs the BF16 base inside autocast.
            with torch.autocast(device_type=inputs.device.type, enabled=False):
                update = F.linear(F.linear(inputs.float(), self.A), self.B)
                update = update * self.scale
            output = output + update.to(dtype=output.dtype)
        return output


def _layer_number(name: str) -> int | None:
    match = re.search(r"(?:^|\.)(?:layer|layers|blocks)\.(\d+)\.", name)
    return int(match.group(1)) if match else None


class LegacyDino(nn.Module):
    def __init__(
        self,
        model_dir,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        target_blocks=(30, 31),
        random_base: bool = False,
        gradient_checkpointing: bool = True,
        *,
        test_only: bool = False,
        expected_hidden_size: int = 4096,
        expected_num_layers: int = 32,
        expected_min_parameters: int = 6_000_000_000,
        attention_implementation: str = "sdpa",
    ):
        super().__init__()
        if not test_only and (expected_hidden_size != 4096 or expected_num_layers != 32
                              or expected_min_parameters < 6_000_000_000):
            raise ValueError("Production architecture guards can only be relaxed with test_only=True")
        from transformers import AutoConfig, AutoModel

        config = AutoConfig.from_pretrained(model_dir, local_files_only=True, token=False)
        if config.model_type != "dinov2":
            raise ValueError(f"Expected Web-SSL Dinov2, found {config.model_type}")
        if config.hidden_size != expected_hidden_size or config.num_hidden_layers != expected_num_layers:
            raise ValueError("Unexpected hidden size or layer count")
        if not test_only and (config.patch_size != 14 or config.image_size != 224):
            raise ValueError("Production Web-SSL requires image_size=224, patch_size=14")
        target_blocks = tuple(int(value) for value in target_blocks)
        if (not target_blocks or len(set(target_blocks)) != len(target_blocks)
                or any(value < 0 or value >= config.num_hidden_layers for value in target_blocks)):
            raise ValueError("Invalid target_blocks")
        if random_base:
            # HF from_config honors torch_dtype while constructing parameters,
            # avoiding a temporary full-sized float32 random CPU backbone.
            with torch.device("cpu"):
                backbone = AutoModel.from_config(
                    config, torch_dtype=dtype, attn_implementation=attention_implementation,
                )
        else:
            backbone, loading_info = AutoModel.from_pretrained(
                model_dir, local_files_only=True, token=False, torch_dtype=dtype,
                low_cpu_mem_usage=True, attn_implementation=attention_implementation,
                output_loading_info=True,
            )
            failures = {key: loading_info.get(key) for key in
                        ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                        if loading_info.get(key)}
            if failures:
                raise RuntimeError(f"Pretrained checkpoint did not load completely: {failures}")
        backbone.requires_grad_(False)
        base_parameters = sum(parameter.numel() for parameter in backbone.parameters())
        if base_parameters <= expected_min_parameters:
            raise ValueError(f"Backbone parameter count {base_parameters} does not exceed {expected_min_parameters}")
        if not test_only and base_parameters != 6_450_170_880:
            raise ValueError(f"Unexpected Web-SSL backbone parameter count: {base_parameters}")
        backbone.to(device=device, dtype=dtype)
        self.backbone = backbone
        self.config = config
        self.test_only = bool(test_only)
        self.random_base = bool(random_base)
        self.target_blocks = target_blocks
        self._base_parameters = base_parameters
        self._adapters: dict[str, DynamicLinearLoRA] = {}
        selected = [
            (name, module) for name, module in backbone.named_modules()
            if isinstance(module, nn.Linear) and "attention" in name
            and name.rsplit(".", 1)[-1] in {"query", "value", "q_proj", "v_proj"}
            and _layer_number(name) in target_blocks
        ]
        if len(selected) != 2 * len(target_blocks):
            raise ValueError(f"Expected Q/V in every selected block, found {len(selected)} targets")
        for block in target_blocks:
            leaves = {name.rsplit(".", 1)[-1] for name, _ in selected if _layer_number(name) == block}
            if leaves not in ({"query", "value"}, {"q_proj", "v_proj"}):
                raise ValueError(f"Incomplete Q/V pair in block {block}: {leaves}")
        for name, module in selected:
            parent_name, leaf = name.rsplit(".", 1)
            wrapped = DynamicLinearLoRA(module)
            setattr(backbone.get_submodule(parent_name), leaf, wrapped)
            self._adapters[name] = wrapped
        head = nn.Linear(config.hidden_size, 10, device=device, dtype=dtype)
        nn.init.kaiming_normal_(head.weight, nonlinearity="relu")
        nn.init.zeros_(head.bias)
        self.classifier = DynamicLinearLoRA(head)
        self._adapters["classifier"] = self.classifier
        if gradient_checkpointing:
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def initial_factors(self, rank: int, seed: int) -> dict:
        if rank < 1:
            raise ValueError("rank must be positive")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        return {
            name: {
                "A": torch.randn(rank, module.in_features, generator=generator,
                                  dtype=torch.float32) * 0.02,
                "B": torch.zeros(module.out_features, rank, dtype=torch.float32),
            }
            for name, module in self._adapters.items()
        }

    def set_factors(self, state: Mapping | None, scale: float = 1.0,
                    trainable: bool = False) -> None:
        if not state:
            for module in self._adapters.values():
                module.clear()
            return
        if set(state) != set(self._adapters):
            raise ValueError("Factor state must contain every Q/V target and classifier")
        # Validate the complete state before replacing any registered parameter.
        for name, entry in state.items():
            module = self._adapters[name]
            a, b = entry["A"], entry["B"]
            if (a.ndim != 2 or b.ndim != 2 or a.shape[0] < 1 or a.shape[0] != b.shape[1]
                    or a.shape[1] != module.in_features or b.shape[0] != module.out_features
                    or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                raise ValueError(f"Invalid factor state for {name}")
        if not math.isfinite(float(scale)):
            raise ValueError("scale must be finite")
        for name, entry in state.items():
            self._adapters[name].set_factors(entry["A"], entry["B"], scale, trainable)

    def get_factors(self) -> dict:
        return {
            name: {"A": module.A.detach().cpu().clone(), "B": module.B.detach().cpu().clone()}
            for name, module in self._adapters.items() if module.A is not None
        }

    def set_dense_delta(self, state_or_none: Mapping | None) -> None:
        state = {} if state_or_none is None else state_or_none
        if set(state) - set(self._adapters):
            raise ValueError("Dense state contains unknown module names")
        for name, delta in state.items():
            if (delta.shape != self._adapters[name].base.weight.shape
                    or not torch.isfinite(delta).all()):
                raise ValueError(f"Invalid dense delta for {name}")
        for name, module in self._adapters.items():
            module.set_dense_delta(state.get(name))

    def _input(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected [batch,3,height,width] image tensor")
        if not self.test_only and tuple(images.shape[-2:]) != (224, 224):
            raise ValueError("Production FM input must be 224x224")
        parameter = next(self.backbone.get_input_embeddings().parameters())
        return images.to(device=parameter.device, dtype=parameter.dtype, non_blocking=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.backbone(pixel_values=self._input(images))
        return self.classifier(output.last_hidden_state[:, 0, :])

    @torch.no_grad()
    def features(self, images: torch.Tensor) -> torch.Tensor:
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            images = self._input(images)
            tokens = self.backbone(pixel_values=images).last_hidden_state
            patch_size = self.config.patch_size
            patch_h, patch_w = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
            grid_h, grid_w = images.shape[-2] // patch_h, images.shape[-1] // patch_w
            count = grid_h * grid_w
            if tokens.shape[1] != count + 1:
                raise ValueError("Expected one CLS token and the complete native patch grid")
            return tokens[:, 1:, :].transpose(1, 2).reshape(
                images.shape[0], self.config.hidden_size, grid_h, grid_w,
            ).detach().contiguous()
        finally:
            self.backbone.train(was_training)

    def trainable_parameters(self):
        for module in self._adapters.values():
            if module.A is not None and module.A.requires_grad:
                yield module.A
                yield module.B

    def metadata(self) -> dict:
        return {
            "architecture": "Web-SSL DINO ViT-7B", "model_type": self.config.model_type,
            "base_parameters": self._base_parameters, "hidden_size": self.config.hidden_size,
            "num_hidden_layers": self.config.num_hidden_layers, "patch_size": self.config.patch_size,
            "image_size": self.config.image_size, "random_base": self.random_base,
            "test_only": self.test_only, "target_blocks": list(self.target_blocks),
            "target_modules": list(self._adapters),
            "module_shapes": {name: {"in": module.in_features, "out": module.out_features}
                              for name, module in self._adapters.items()},
            "factor_dtypes": {name: str(module.A.dtype) if module.A is not None else None
                              for name, module in self._adapters.items()},
            "factor_scales": {name: module.scale for name, module in self._adapters.items()},
            "base_dtype": str(next(self.backbone.parameters()).dtype),
            "classifier_base": "frozen Kaiming-normal weight and zero bias",
            "trainable_parameters": sum(parameter.numel() for parameter in self.trainable_parameters()),
        }


class LeNet5(nn.Module):
    """Exact active legacy fedlab/models/LeNet.py architecture."""
    def __init__(self, num_classes=10, p_drop_conv=0.1, p_drop_fc=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.AvgPool2d(2, 2)
        self.do1 = nn.Dropout2d(p_drop_conv)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.AvgPool2d(2, 2)
        self.do2 = nn.Dropout2d(p_drop_conv)
        self.adapt = nn.AdaptiveAvgPool2d((4, 4))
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
        x = self.adapt(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dofc1(x)
        x = F.relu(self.fc2(x))
        x = self.dofc2(x)
        return self.fc3(x)


class FrozenProjector(nn.Module):
    """Legacy shared frozen feature projection; no private learned bridge."""
    def __init__(self, hidden_size=4096, channels=512):
        super().__init__()
        self.reduce_vec = nn.Conv2d(hidden_size, channels, kernel_size=1, bias=False)
        self.img_proj = nn.Conv2d(channels, 3, kernel_size=1, bias=True)
        self.img_norm = nn.InstanceNorm2d(3, affine=True)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, features):
        parameter = self.reduce_vec.weight
        features = features.detach().to(device=parameter.device, dtype=parameter.dtype,
                                       non_blocking=True)
        output = self.img_proj(self.reduce_vec(features))
        output = F.interpolate(output, size=(32, 32), mode="bilinear", align_corners=False)
        return self.img_norm(output)
