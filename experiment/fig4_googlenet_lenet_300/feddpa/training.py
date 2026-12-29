"""Budget-matched FedDPA-T local phases and label-free dynamic inference."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from feddpa import dynamic_alpha
from utils import require, seed_for, tensor_sha

ROUNDS = 300
MAX_LR, MIN_LR = 3e-4, 1e-5


def round_lr(rnd):
    """One rate per communication round, including both end points."""
    require(1 <= rnd <= ROUNDS, 'Round outside cosine schedule')
    if rnd == 1:
        return MAX_LR
    if rnd == ROUNDS:
        return MIN_LR
    return MIN_LR + (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * (rnd - 1) / (ROUNDS - 1))) / 2


def matched_batches(length, rnd, cid, batch=200, epochs=3):
    require(length >= 48, 'Original training client is too small for the extra steps')
    generator = torch.Generator().manual_seed(rnd * 1_000_000 + cid + 123)
    batches = []
    for _ in range(epochs):
        order = torch.randperm(length, generator=generator).tolist()
        batches.extend(order[start:start + batch] for start in range(0, length, batch))
    generator = torch.Generator().manual_seed(seed_for(0, 'extra_subset', rnd, cid))
    extra = torch.randperm(length, generator=generator)[:48].tolist()
    batches.extend([extra[:24], extra[24:]])
    return batches[::2], batches[1::2]


def train_phase(model, dataset, batches, branch, rnd, cid, device, heartbeat=None):
    model.set_phase(branch); model.zero_grad(set_to_none=True); model.train()
    seed = seed_for(0, 'feddpa_train', rnd, cid, branch)
    torch.manual_seed(seed)
    if str(device).startswith('cuda'): torch.cuda.manual_seed_all(seed)
    parameters = model.trainable_parameters()
    lr = round_lr(rnd)
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0., betas=(.9, .999), eps=1e-8)
    iterator = DataLoader(dataset, batch_sampler=batches, num_workers=0,
                          generator=torch.Generator().manual_seed(seed))
    count = steps = 0; loss_sum = 0.
    for index, (images, labels) in enumerate(iterator):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        require(bool(torch.isfinite(loss)), 'Non-finite training CE')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        require(all(g['lr'] == lr for g in optimizer.param_groups), 'Unexpected local LR change')
        optimizer.step()
        n = labels.numel(); count += n; loss_sum += loss.item() * n; steps += 1
        if heartbeat: heartbeat('training_' + branch, rnd, cid, batch=index, batches=len(batches))
    require(steps == len(batches) and count == sum(map(len, batches)), 'Local budget changed')
    return {'samples': count, 'optimizer_steps': steps, 'loss': loss_sum / count, 'lr': lr}


def train_client(model, dataset, server_global, private_state, rnd, cid, device, heartbeat=None):
    frozen_before = tensor_sha(model.base_state())
    model.load_adapter('global', server_global)
    model.load_adapter('private', private_state)
    global_batches, private_batches = matched_batches(len(dataset), rnd, cid)
    global_work = train_phase(model, dataset, global_batches, 'global', rnd, cid, device, heartbeat)
    upload = model.adapter_state('global')
    # Algorithm 2 / equation 3 use the received global adapter as the fixed
    # anchor. Keep the separately trained local global update for server upload.
    # This also matches the official implementation's private-before-global
    # ordering, while retaining the paper's global-then-private presentation.
    model.load_adapter('global', server_global)
    private_work = train_phase(model, dataset, private_batches, 'private', rnd, cid, device, heartbeat)
    require(tensor_sha(model.base_state()) == frozen_before, 'Frozen original LeNet changed')
    require(all(not p.requires_grad and p.grad is None
                for name in ('conv1', 'conv2', 'fc1', 'fc2', 'fc3')
                for p in getattr(model.backbone, name).base.parameters()), 'Base gradient leak')
    require(all(torch.equal(value, model.adapter_state('global')[key])
                for key, value in server_global.items()), 'Private phase updated shared LoRA')
    expected = 3 * len(dataset) + 48
    require(global_work['samples'] + private_work['samples'] == expected, 'Sample budget doubled or reduced')
    return {'global_state': upload, 'private_state': model.adapter_state('private'),
            'global_work': global_work, 'private_work': private_work,
            'samples': expected, 'optimizer_steps': global_work['optimizer_steps'] + private_work['optimizer_steps']}


@torch.no_grad()
def evaluate_client(model, test, train, rnd, cid, device, heartbeat=None, batch_size=256):
    model.eval()
    # Draw S=5 distinct local TRAIN records independently per test input.
    # This helper never inspects training or test labels for the gate.
    rng = np.random.RandomState(seed_for(0, 'feddpa_gate', rnd, cid))
    references = np.stack([rng.choice(len(train), 5, replace=False) for _ in range(len(test))])
    iterator = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0,
                          generator=torch.Generator().manual_seed(0))
    loss_sum = correct = total = 0; alpha_sum = 0.; alpha_min = 1.; alpha_max = 0.
    for index, (images, labels) in enumerate(iterator):
        n = labels.numel(); images = images.to(device); labels = labels.to(device)
        query = model.global_embedding(images)
        indices = references[total:total + n].reshape(-1).tolist()
        unique = sorted(set(indices)); position = {key: i for i, key in enumerate(unique)}
        embeddings = []
        for start in range(0, len(unique), batch_size):
            ref_images = torch.stack([train[i][0] for i in unique[start:start + batch_size]]).to(device)
            embeddings.append(model.global_embedding(ref_images))
        embeddings = torch.cat(embeddings)
        selection = torch.tensor([position[i] for i in indices], device=device)
        ref = embeddings[selection].reshape(n, 5, -1)
        alpha = dynamic_alpha(query, ref, maximum=.5)
        logits = model(images, alpha=alpha)
        value = F.cross_entropy(logits.float(), labels, reduction='sum')
        require(bool(torch.isfinite(value)), 'Non-finite test CE')
        loss_sum += value.item(); correct += (logits.argmax(1) == labels).sum().item()
        total += n; alpha_sum += alpha.sum().item()
        alpha_min = min(alpha_min, alpha.min().item()); alpha_max = max(alpha_max, alpha.max().item())
        if heartbeat: heartbeat('test_evaluation', rnd, cid, batch=index)
    require(total == len(test), 'Partial test evaluation')
    return {'loss': loss_sum / total, 'accuracy': correct / total, 'samples': total,
            'alpha_mean': alpha_sum / total, 'alpha_min': alpha_min, 'alpha_max': alpha_max,
            'reference_source': 'client-local train_personal only', 'reference_count_per_query': 5}
