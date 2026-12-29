"""Shared training settings for the nonempty-selection comparison."""

from contextlib import contextmanager
from statistics import mean

import numpy as np
import torch
from torch import nn

from convergence import evaluation_mode


def frozen_prefix_bn(name, layer):
    block = name.removeprefix("module.").split(".")[0]
    return (isinstance(layer, nn.BatchNorm2d) and layer.track_running_stats and
            block in {"conv2","conv3","inception3a","inception3b","inception4a",
                      "inception4b","inception4c","inception4d"})


def normalization_layers(model):
    return [module for module in model.modules()
            if isinstance(module, nn.BatchNorm2d) and module.track_running_stats]


@contextmanager
def preserve_batchnorm_statistics(model):
    backups = []
    hooks = []
    modes = {}
    def use_calibrated_stats(layer, inputs):
        layer.training = False
    # The baseline calls model.train() inside each client step. Restrict the
    # override to the frozen prefix, never the LoRA layers or auxiliary heads.
    for name, layer in model.named_modules():
        if frozen_prefix_bn(name, layer):
            modes[layer] = layer.training
            hooks.append(layer.register_forward_pre_hook(use_calibrated_stats))
    for layer in normalization_layers(model):
        for name in ("running_mean", "running_var", "num_batches_tracked"):
            buffer = getattr(layer, name)
            backups.append((buffer, buffer.detach().clone()))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        for layer, mode in modes.items():
            layer.training = mode
        with torch.no_grad():
            for buffer, original in backups:
                buffer.copy_(original)


class ServerBatchNormCalibration:
    def __init__(self, system, *, seed, per_class=64, batch_size=128):
        self.system = system
        self.layers = normalization_layers(system.handler._model)
        datasets = [system.cifar.get_dataset(client, "train_global")
                    for client in range(system.total_clients)]
        by_class = [[] for _ in range(10)]
        for client, dataset in enumerate(datasets):
            for index, label in enumerate(dataset.tensors[1].tolist()):
                by_class[label].append((client, index))
        count = min(per_class, *(len(examples) for examples in by_class))
        if count < 1:
            raise ValueError("BatchNorm calibration requires training examples for all ten classes")
        rng = np.random.default_rng(seed)
        selected = [examples[index] for examples in by_class
                    for index in rng.choice(len(examples), count, replace=False)]
        rng.shuffle(selected)
        examples = torch.stack([datasets[client].tensors[0][index] for client, index in selected])
        self.batches = examples.split(batch_size)
        self.settings = {"source": "fixed class-balanced train_global entries",
                         "seed": seed, "examples_per_class": count, "batch_size": batch_size,
                         "client_batchnorm_updates_persist": False}

    @torch.no_grad()
    def run(self):
        from training_adapter import baseline

        model = self.system.handler._model
        previous_momenta = [layer.momentum for layer in self.layers]
        calibrated = set()

        def reset_on_first_batch(layer, _inputs):
            if layer not in calibrated:
                layer.reset_running_stats()
                calibrated.add(layer)

        with evaluation_mode(model), baseline.apply_lora_ab_temporarily(
                model, self.system.handler._agg_lora):
            hooks = [layer.register_forward_pre_hook(reset_on_first_batch) for layer in self.layers]
            try:
                for layer in self.layers:
                    layer.momentum = None
                    layer.train()
                for images in self.batches:
                    model(images.to(self.system.device))
            finally:
                for hook in hooks:
                    hook.remove()
                for layer, momentum in zip(self.layers, previous_momenta, strict=True):
                    layer.momentum = momentum
        if any(not torch.isfinite(value).all().item() for layer in calibrated
               for value in (layer.running_mean, layer.running_var)):
            raise ValueError("Non-finite pooled BatchNorm calibration statistics")
        # Handler and trainer can hold distinct copies of the backbone.
        client = self.system.trainer._model
        if client is not model:
            sources = {k.removeprefix("module."):v for k,v in model.named_modules()}
            for name, layer in client.named_modules():
                if frozen_prefix_bn(name,layer):
                    src = sources[name.removeprefix("module.")]
                    if src not in calibrated:
                        raise RuntimeError("No calibrated statistics for "+name)
                    for key in ("running_mean","running_var","num_batches_tracked"):
                        getattr(layer,key).copy_(getattr(src,key))
        return len(calibrated)


from tuning import SETTINGS

class TrainingLossLearningRates:
    settings = {"initial_global": SETTINGS["global_initial_lr"], "initial_local": SETTINGS["local_initial_lr"],
                "minimum_global": 0.000025, "minimum_local": 0.00005,
                "warmup_rounds": 15, "factor": 0.5, "patience": 5,
                "relative_improvement": 0.002,
                "signals": "global and mean local fixed training-probe losses"}

    def update(self, row, previous=None):
        losses = {"global": row["global_probe_loss"], "local": mean(row["local_probe_losses"])}
        used_rates, next_rates, best, stale = {}, {}, {}, {}
        for model, loss in losses.items():
            rate = (self.settings[f"initial_{model}"] if previous is None
                    else previous["next_learning_rates"][model])
            used_rates[model] = rate
            best[model] = loss if previous is None else previous["best_probe_losses"][model]
            stale[model] = 0
            if loss < best[model] * (1 - self.settings["relative_improvement"]):
                best[model] = loss
            elif previous is not None and row["round"] > self.settings["warmup_rounds"]:
                stale[model] = previous["lr_plateau_rounds"][model] + 1
            if stale[model] >= self.settings["patience"]:
                rate = max(self.settings[f"minimum_{model}"], rate * self.settings["factor"])
                stale[model] = 0
            next_rates[model] = rate
        row.update(learning_rates=used_rates, next_learning_rates=next_rates,
                   best_probe_losses=best, lr_plateau_rounds=stale)

    def apply_next(self, system, previous):
        system.trainer.lr = previous["next_learning_rates"]["global"]
        system.trainer.local_lr = previous["next_learning_rates"]["local"]
