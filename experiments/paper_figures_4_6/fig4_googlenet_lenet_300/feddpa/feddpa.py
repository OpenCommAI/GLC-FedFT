"""FedDPA-T equations 2/3 and section 4.3, adapted to frozen random LeNet.

The native LLM attention projections become CNN/linear projections. Both factor
sets start with zero output. No full weight, bias or head parameter is trained.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from models import LeNet5

TARGETS = ('conv1', 'conv2', 'fc1', 'fc2', 'fc3')


class DualLoRA(nn.Module):
    def __init__(self, base, rank=8, alpha=16, dropout=.05):
        super().__init__()
        if not isinstance(base, (nn.Linear, nn.Conv2d)):
            raise TypeError('LoRA requires a linear or convolutional projection')
        if isinstance(base, nn.Conv2d) and base.groups != 1:
            raise ValueError('Only non-grouped LeNet convolutions are supported')
        if rank < 1:
            raise ValueError('Rank must be positive')
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        # Flattening convolutional kernels gives W:[out, in*kh*kw]. The
        # resulting update is Conv_k(A) followed by Conv_1(B), exactly B@A.
        out_features = base.weight.shape[0]
        in_features = base.weight[0].numel()
        for branch in ('global', 'private'):
            a = nn.Parameter(torch.empty(rank, in_features))
            b = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.register_parameter(branch + '_A', a)
            self.register_parameter(branch + '_B', b)

    def delta(self, inputs, branch):
        a, b = getattr(self, branch + '_A'), getattr(self, branch + '_B')
        inputs = self.dropout(inputs)
        if isinstance(self.base, nn.Linear):
            return F.linear(F.linear(inputs, a), b) * self.scale
        a = a.reshape(a.shape[0], self.base.in_channels, *self.base.kernel_size)
        hidden = F.conv2d(inputs, a, None, self.base.stride, self.base.padding,
                          self.base.dilation, 1)
        return F.conv2d(hidden, b[:, :, None, None]) * self.scale

    def forward(self, inputs, alpha=.5, global_only=False):
        output = self.base(inputs)
        global_delta = self.delta(inputs, 'global')
        if global_only:
            return output + global_delta
        private_delta = self.delta(inputs, 'private')
        if torch.is_tensor(alpha):
            if alpha.ndim != 1 or alpha.shape[0] != inputs.shape[0]:
                raise ValueError('Each input needs exactly one mixing coefficient')
            alpha = alpha.reshape((-1,) + (1,) * (output.ndim - 1))
        return output + (1 - alpha) * global_delta + alpha * private_delta


class FedDPALeNet(nn.Module):
    def __init__(self, initial_state, rank=8, lora_alpha=16, dropout=.05):
        super().__init__()
        self.backbone = LeNet5()
        self.backbone.load_state_dict(initial_state, strict=True)
        for name in TARGETS:
            setattr(self.backbone, name, DualLoRA(getattr(self.backbone, name),
                                                 rank, lora_alpha, dropout))
        self.phase = 'global'
        self.train_alpha = .5
        self.set_phase('global')

    def set_phase(self, phase):
        if phase not in ('global', 'private'):
            raise ValueError('Unknown training branch')
        self.phase = phase
        self.requires_grad_(False)
        for name in TARGETS:
            layer = getattr(self.backbone, name)
            getattr(layer, phase + '_A').requires_grad_(True)
            getattr(layer, phase + '_B').requires_grad_(True)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def adapter_state(self, branch):
        return {name + '.' + factor: getattr(getattr(self.backbone, name), branch + '_' + factor)
                .detach().cpu().clone() for name in TARGETS for factor in ('A', 'B')}

    @torch.no_grad()
    def load_adapter(self, branch, state):
        expected = {name + '.' + factor for name in TARGETS for factor in ('A', 'B')}
        if set(state) != expected:
            raise ValueError('Adapter state keys differ')
        for name in TARGETS:
            for factor in ('A', 'B'):
                target = getattr(getattr(self.backbone, name), branch + '_' + factor)
                value = state[name + '.' + factor]
                if value.shape != target.shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid LoRA factors')
                target.copy_(value.to(target.device))

    def base_state(self):
        return {name + '.' + key: value.detach().cpu().clone()
                for name in TARGETS for key, value in getattr(self.backbone, name).base.state_dict().items()}

    def _forward(self, inputs, alpha, global_only, features=False):
        b = self.backbone
        x = b.do1(b.pool1(F.relu(b.conv1(inputs, alpha, global_only))))
        x = b.do2(b.pool2(F.relu(b.conv2(x, alpha, global_only))))
        x = torch.flatten(b.adapt(x), 1)
        x = b.dofc1(F.relu(b.fc1(x, alpha, global_only)))
        x = b.dofc2(F.relu(b.fc2(x, alpha, global_only)))
        return x if features else b.fc3(x, alpha, global_only)

    def forward(self, inputs, alpha=None):
        if alpha is None:
            return self._forward(inputs, self.train_alpha, self.phase == 'global')
        return self._forward(inputs, alpha, False)

    def global_embedding(self, inputs):
        # LeNet's penultimate representation replaces the LLM last-token state.
        return self._forward(inputs, 0., True, features=True)


def average_global(states):
    """Equal-client arithmetic mean of A/B, matching official FedAvg code."""
    if not states or any(set(s) != set(states[0]) for s in states):
        raise ValueError('Invalid shared adapter collection')
    return {key: torch.stack([s[key].float() for s in states]).mean(0)
            for key in states[0]}


def dynamic_alpha(query, references, maximum=.5):
    if references.ndim != 3 or query.shape != (references.shape[0], references.shape[2]):
        raise ValueError('References must be [queries, S, embedding_dim]')
    # ReLU LeNet embeddings are nonnegative; clamp only numerical roundoff to
    # the [0,1] range specified by the paper. No labels enter this calculation.
    similarities = F.cosine_similarity(query[:, None, :], references, dim=-1)
    return maximum * similarities.mean(1).clamp(0., 1.)
