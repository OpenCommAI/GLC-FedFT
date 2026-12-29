"""Channel sampler shared by DU-PDD and MDU-PDD."""
import numpy as np
import torch

CPU = torch.device("cpu")
TRAIN_ROUND = 0
TRAIN_SEED = 42 + TRAIN_ROUND


def channel_bytes(tensor):
    values = tensor.detach().cpu().numpy().astype("<f4", copy=False)
    return values.tobytes(order="C")


def sample_channels(batch_size, num_users, max_distance, generator):
    """Use the legacy path loss and fading with a persistent CPU generator."""
    shape = (batch_size, num_users)
    distances = torch.rand(shape, device=CPU, generator=generator) * (max_distance - 10) + 10
    path_loss_dB = 128.1 + 37.6 * torch.log10(distances / 1000.0)
    large_scale_gain = 1.0 / (10 ** (path_loss_dB / 10.0))
    fading = torch.sqrt(-2 * torch.log(torch.rand(shape, device=CPU, generator=generator) + 1e-8))
    return (torch.sqrt(large_scale_gain) * fading * 1e3).clamp_min(1e-3)
