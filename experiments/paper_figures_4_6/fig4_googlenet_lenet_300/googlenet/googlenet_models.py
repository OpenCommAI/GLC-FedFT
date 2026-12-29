"""Original CIFAR GoogLeNet foundation and frozen image projection.

The source project uses ``googlenet_cinic10.pth``, a 3x3 stride-one stem,
10-class heads, inception5 Conv2d adapters and all fc Linear adapters.  Its
feature extractor omits maxpool1, while the global classifier keeps it.
Conv factors are exposed as matrices B=[out*kH*kW,r], A=[r,in], preserving
the original 1x1-A then spatial-B LoRA while using generic matrix aggregation.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _cpu_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def checkpoint_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


class DynamicGoogLeNetLoRA(nn.Module):
    """Frozen Linear/Conv2d with explicit, independently swappable factors."""
    def __init__(self, base):
        super().__init__()
        _require(isinstance(base, (nn.Conv2d, nn.Linear)), 'Unsupported LoRA base')
        _require(not isinstance(base, nn.Conv2d) or base.groups == 1, 'Only original groups=1 convs supported')
        self.base = base.requires_grad_(False)
        self.register_parameter('A', None)
        self.register_parameter('B', None)
        self.register_buffer('_dense_weight', None, persistent=False)
        self.scale = 1.

    @property
    def input_size(self):
        return self.base.in_channels if isinstance(self.base, nn.Conv2d) else self.base.in_features

    @property
    def output_size(self):
        if isinstance(self.base, nn.Conv2d):
            return self.base.out_channels * math.prod(self.base.kernel_size)
        return self.base.out_features

    def clear(self):
        self.A = None
        self.B = None
        self._dense_weight = None
        self.scale = 1.

    def set_factors(self, factors, *, scale=1., trainable=False):
        _require(isinstance(factors, Mapping) and set(factors) == {'A', 'B'}, 'Expected matrix A/B')
        a, b = factors['A'], factors['B']
        _require(a.ndim == b.ndim == 2 and a.shape[0] > 0 and a.shape[0] == b.shape[1]
                 and a.shape[1] == self.input_size and b.shape[0] == self.output_size,
                 'LoRA factor shapes differ from the original layer')
        _require(math.isfinite(float(scale)) and bool(torch.isfinite(a).all())
                 and bool(torch.isfinite(b).all()), 'Non-finite factor or scale')
        self.clear()
        self.A = nn.Parameter(a.detach().to(self.base.weight.device, dtype=torch.float32).clone(), requires_grad=trainable)
        self.B = nn.Parameter(b.detach().to(self.base.weight.device, dtype=torch.float32).clone(), requires_grad=trainable)
        self.scale = float(scale)

    def matrix_to_weight(self, matrix):
        _require(tuple(matrix.shape) == (self.output_size, self.input_size), 'Dense matrix shape differs')
        if isinstance(self.base, nn.Linear):
            return matrix
        out, inp = self.base.out_channels, self.base.in_channels
        kh, kw = self.base.kernel_size
        return matrix.reshape(out, kh, kw, inp).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def set_dense_delta(self, matrix):
        self.clear()
        if matrix is None:
            return
        _require(bool(torch.isfinite(matrix).all()), 'Non-finite dense update')
        increment = self.matrix_to_weight(matrix).to(self.base.weight.device, dtype=self.base.weight.dtype)
        self._dense_weight = (self.base.weight.detach() + increment).contiguous()

    def _apply_base(self, inputs, weight):
        if isinstance(self.base, nn.Linear):
            return F.linear(inputs, weight, self.base.bias)
        return F.conv2d(inputs, weight, self.base.bias, self.base.stride,
                        self.base.padding, self.base.dilation, self.base.groups)

    def forward(self, inputs):
        if self._dense_weight is not None:
            return self._apply_base(inputs, self._dense_weight)
        result = self.base(inputs)
        if self.A is None:
            return result
        if isinstance(self.base, nn.Linear):
            update = F.linear(F.linear(inputs.float(), self.A), self.B)
        else:
            out = self.base.out_channels
            kh, kw = self.base.kernel_size
            b = self.B.reshape(out, kh, kw, self.B.shape[1]).permute(0, 3, 1, 2).contiguous()
            reduced = F.conv2d(inputs.float(), self.A[:, :, None, None])
            update = F.conv2d(reduced, b, None, self.base.stride, self.base.padding, self.base.dilation)
        return result + (self.scale * update).to(result.dtype)


def build_cifar_googlenet():
    """Instantiate the exact torchvision topology without downloading weights."""
    from torchvision.models import googlenet
    base = googlenet(weights=None, aux_logits=True, init_weights=False,
                     transform_input=False, num_classes=10)
    base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    base.transform_input = False
    return base


class GoogLeNetFoundation(nn.Module):
    def __init__(self, checkpoint_path, device='cpu', *, model_seed=0,
                 reset_classifier=True, freeze_bn=True):
        super().__init__()
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.checkpoint_sha256 = checkpoint_sha256(self.checkpoint_path)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(model_seed))
            base = build_cifar_googlenet()
            state = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
            _require(isinstance(state, Mapping) and state and all(torch.is_tensor(v) for v in state.values()),
                     'Checkpoint must contain a plain GoogLeNet state_dict')
            if all(name.startswith('module.') for name in state):
                state = {name[len('module.'):]: value for name, value in state.items()}
            _require(not any(name.startswith('module.') for name in state), 'Mixed checkpoint module prefixes')
            base.load_state_dict(state, strict=True)
            if reset_classifier:
                for head in (base.fc, base.aux1.fc2, base.aux2.fc2):
                    nn.init.kaiming_normal_(head.weight, nonlinearity='relu')
                    nn.init.zeros_(head.bias)
        self.backbone = base.requires_grad_(False)
        self.model_seed = int(model_seed)
        self.reset_classifier = bool(reset_classifier)
        self.freeze_bn = bool(freeze_bn)
        self._base_parameters = sum(p.numel() for p in base.parameters())
        self._adapters = {}
        for name, module in list(base.named_modules()):
            if ((isinstance(module, nn.Linear) and 'fc' in name)
                    or (isinstance(module, nn.Conv2d) and 'inception5' in name)):
                parent, _, leaf = name.rpartition('.')
                wrapped = DynamicGoogLeNetLoRA(module)
                setattr(base.get_submodule(parent) if parent else base, leaf, wrapped)
                self._adapters[name] = wrapped
        self.feature_target_names = tuple(name for name in self._adapters if name.startswith('inception5'))
        _require(len(self.feature_target_names) == 12 and len(self._adapters) == 17,
                 'Unexpected original GoogLeNet LoRA target set')
        self.to(device=device, dtype=torch.float32)
        # The legacy trainer and server are distinct model copies: trainer BN
        # evolves serially, whereas features use the server's pretrained BN.
        # Separate small buffer dictionaries reproduce that behavior without
        # storing a second copy of all convolution weights.
        self._initial_feature_bn = self.bn_state()
        self._training_bn = {name: value.clone() for name, value in self._initial_feature_bn.items()}
        self._bn_mode = 'feature'
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn or getattr(self, '_bn_mode', 'feature') == 'feature':
            for module in self.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def initial_factors(self, rank, seed):
        _require(isinstance(rank, int) and rank > 0, 'Invalid LoRA rank')
        generator = torch.Generator(device='cpu').manual_seed(int(seed))
        result = {}
        for name, layer in self._adapters.items():
            if isinstance(layer.base, nn.Conv2d):
                bound = 1 / math.sqrt(layer.input_size)
                a = torch.empty(rank, layer.input_size).uniform_(-bound, bound, generator=generator)
            else:
                # Preserve the original [in,r] random draw layout before transpose.
                a = (torch.randn(layer.input_size, rank, generator=generator) * .02).T.contiguous()
            result[name] = {'A': a, 'B': torch.zeros(layer.output_size, rank)}
        return result

    def set_factors(self, state, scale=1., trainable=False):
        _require(set(state) == set(self._adapters), 'LoRA factor target set differs')
        if trainable:
            self._activate_training_bn()
        else:
            self._activate_feature_bn()
        for name, layer in self._adapters.items():
            layer.set_factors(state[name], scale=scale, trainable=trainable)

    def get_factors(self):
        _require(all(layer.A is not None for layer in self._adapters.values()), 'No active factors')
        return {name: {'A': layer.A.detach().cpu().clone(), 'B': layer.B.detach().cpu().clone()}
                for name, layer in self._adapters.items()}

    def trainable_parameters(self):
        for layer in self._adapters.values():
            if layer.A is not None:
                for parameter in (layer.A, layer.B):
                    if parameter.requires_grad:
                        yield parameter

    def set_dense_delta(self, state):
        _require(set(state) <= set(self._adapters), 'Unknown dense GoogLeNet module')
        self._activate_feature_bn()
        for name, layer in self._adapters.items():
            layer.set_dense_delta(state.get(name))

    def _trunk(self, images, *, extractor=False, auxiliaries=False):
        _require(images.ndim == 4 and tuple(images.shape[1:]) == (3, 32, 32),
                 'GoogLeNet requires original cached RGB32 inputs, without DINO resizing')
        base = self.backbone
        x = base.conv1(images)
        if not extractor:
            x = base.maxpool1(x)
        x = base.conv2(x); x = base.conv3(x); x = base.maxpool2(x)
        x = base.inception3a(x); x = base.inception3b(x); x = base.maxpool3(x)
        x = base.inception4a(x)
        aux1 = base.aux1(x) if auxiliaries else None
        x = base.inception4b(x); x = base.inception4c(x); x = base.inception4d(x)
        aux2 = base.aux2(x) if auxiliaries else None
        x = base.inception4e(x); x = base.maxpool4(x)
        x = base.inception5a(x); x = base.inception5b(x)
        return x, aux1, aux2

    def forward(self, images):
        features, _, _ = self._trunk(images)
        base = self.backbone
        return base.fc(base.dropout(torch.flatten(base.avgpool(features), 1)))

    def training_loss(self, images, labels, *, aux_weight=.2, reduction='mean'):
        features, aux1, aux2 = self._trunk(images, auxiliaries=True)
        base = self.backbone
        logits = base.fc(base.dropout(torch.flatten(base.avgpool(features), 1)))
        return (F.cross_entropy(logits, labels, reduction=reduction)
                + float(aux_weight) * (F.cross_entropy(aux1, labels, reduction=reduction)
                                       + F.cross_entropy(aux2, labels, reduction=reduction)))

    @torch.no_grad()
    def features(self, images):
        self._activate_feature_bn()
        return self._trunk(images, extractor=True)[0]

    def bn_state(self):
        return {name: value.detach().cpu().clone() for name, value in self.backbone.named_buffers()
                if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}

    @torch.no_grad()
    def load_bn_state(self, state):
        buffers = {name: value for name, value in self.backbone.named_buffers()
                   if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
        _require(set(buffers) == set(state), 'BatchNorm buffer set differs')
        for name, value in buffers.items():
            _require(value.shape == state[name].shape and value.dtype == state[name].dtype,
                     'BatchNorm buffer shape/dtype differs')
            value.copy_(state[name].to(value.device))

    def _activate_feature_bn(self):
        if self._bn_mode == 'training':
            self._training_bn = self.bn_state()
            self.load_bn_state(self._initial_feature_bn)
            self._bn_mode = 'feature'
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def _activate_training_bn(self):
        if self._bn_mode == 'training':
            self._training_bn = self.bn_state()
        self.load_bn_state(self._training_bn)
        self._bn_mode = 'training'
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.train(self.training and not self.freeze_bn)

    def training_bn_state(self):
        if self._bn_mode == 'training':
            self._training_bn = self.bn_state()
        return {name: value.clone() for name, value in self._training_bn.items()}

    def load_training_bn_state(self, state):
        expected = self._initial_feature_bn
        _require(set(state) == set(expected), 'Training BatchNorm buffer set differs')
        for name, value in state.items():
            _require(value.shape == expected[name].shape and value.dtype == expected[name].dtype
                     and bool(torch.isfinite(value).all()), 'Invalid training BatchNorm buffer')
        self._training_bn = {name: value.detach().cpu().clone() for name, value in state.items()}
        if self._bn_mode == 'training':
            self.load_bn_state(self._training_bn)

    def metadata(self):
        return {'architecture': 'CIFAR GoogLeNet (torchvision Inception-v1)',
                'checkpoint_path': self.checkpoint_path, 'checkpoint_sha256': self.checkpoint_sha256,
                'base_parameters': self._base_parameters, 'base_dtype': 'torch.float32',
                'image_size': 32, 'transform_input': False, 'num_classes': 10,
                'pretrained_checkpoint': 'original googlenet_cinic10.pth',
                'classifier_reset': self.reset_classifier, 'classifier_reset_seed': self.model_seed,
                'classifier_reset_policy': 'Kaiming-normal mainfc andauxfc2; zero biases, matching original source',
                'feature_channels': 1024, 'classifier_maxpool1': 'original torchvision MaxPool2d',
                'extractor_maxpool1': 'Identity, matching original CIFARFeatureExtractor',
                'auxiliary_objective': 'mainCE + .2*(aux1CE+aux2CE)',
                'batchnorm_policy': 'frozen checkpoint running statistics' if self.freeze_bn else
                    'training BN persists serially; extractor BN remains immutable pretrained server BN',
                'target_modules': list(self._adapters), 'feature_target_modules': list(self.feature_target_names),
                'factor_convention': 'Linear A=[r,in],B=[out,r]; Conv A=[r,in],B=[out*kH*kW,r]',
                'module_shapes': {name: {'in': layer.input_size, 'out': layer.output_size,
                                         'weight_shape': list(layer.base.weight.shape)}
                                  for name, layer in self._adapters.items()},
                'trainable_parameters': sum(p.numel() for p in self.trainable_parameters())}


class FrozenGoogLeNetProjector(nn.Module):
    def __init__(self, hidden_size=1024, channels=512):
        super().__init__()
        _require(hidden_size == 1024, 'Original GoogLeNet projection requires1024 feature channels')
        self.reduce_vec = nn.Conv2d(hidden_size, channels, kernel_size=1, bias=False)
        self.img_proj = nn.Conv2d(channels, 3, kernel_size=1, bias=True)
        self.img_norm = nn.InstanceNorm2d(3, affine=True)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, features):
        parameter = self.reduce_vec.weight
        x = features.detach().to(device=parameter.device, dtype=parameter.dtype)
        x = self.img_proj(self.reduce_vec(x))
        x = F.interpolate(x, size=(32, 32), mode='bilinear', align_corners=False)
        return self.img_norm(x)


def make_googlenet(checkpoint_path, device='cpu', projection_seed=0, model_seed=0, *, freeze_bn=True):
    model = GoogLeNetFoundation(checkpoint_path, device=device, model_seed=model_seed, freeze_bn=freeze_bn)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(projection_seed))
        projector = FrozenGoogLeNetProjector().to(device=device)
    return model, projector
