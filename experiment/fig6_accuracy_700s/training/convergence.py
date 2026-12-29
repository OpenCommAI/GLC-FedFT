"""Empirical C5/C6 checks on fixed training examples at round boundaries."""

from contextlib import contextmanager
from math import isfinite

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from tuning import local_mix


def add_convergence_arguments(parser):
    parser.add_argument("--convergence-patience", type=int, default=10)
    parser.add_argument("--convergence-probe-size", type=int, default=128)


@contextmanager
def evaluation_mode(*models):
    modes = {module: module.training for model in models for module in model.modules()}
    try:
        for model in models:
            model.eval()
        yield
    finally:
        for module, mode in modes.items():
            module.training = mode


class ConvergenceMonitor:
    def __init__(self, system, args, scenario):
        self.system = system
        self.eta_global = float(scenario["eta_max"])
        self.eta_local = float(scenario["eta_maxl"])
        self.patience = args.convergence_patience
        self.max_rounds = args.rounds
        if (not all(isfinite(eta) and eta >= 0 for eta in (self.eta_global, self.eta_local))
                or self.patience < 1 or args.convergence_probe_size < 1):
            raise ValueError("Invalid loss convergence settings")
        rng = np.random.default_rng(args.seed)
        self.global_probes = []
        self.local_probes = []
        for client in range(system.total_clients):
            for split, probes in (("train_global", self.global_probes),
                                  ("train_personal", self.local_probes)):
                dataset = system.cifar.get_dataset(client, split)
                size = len(dataset)
                indices = np.sort(rng.choice(size, min(size, args.convergence_probe_size), replace=False))
                inputs, labels = dataset.tensors
                probes.append((inputs[indices], labels[indices], size))
        if not sum(probe[2] for probe in self.global_probes) or any(
                probe[2] == 0 for probe in self.local_probes):
            raise ValueError("Convergence requires global training data and a local probe for every client")
        self.settings = {
            "criterion": "absolute empirical training loss change between communication rounds",
            "eta_global": self.eta_global,
            "eta_local_per_client": self.eta_local,
            "consecutive_passes": self.patience,
            "round_limit": self.max_rounds,
            "probe_seed": args.seed,
            "global_probe_counts": [len(labels) for _, labels, _ in self.global_probes],
            "local_probe_counts": [len(labels) for _, labels, _ in self.local_probes],
            "global_loss": "main head cross entropy weighted by each client's global training size",
            "local_loss": "per-client cross entropy with the same raw/enhanced mixture as local training",
        }

    @torch.no_grad()
    def snapshot(self):
        from training_adapter import baseline

        system = self.system
        model = system.handler._model
        global_total = 0.0
        global_samples = 0
        with evaluation_mode(model), baseline.apply_lora_ab_temporarily(model, system.handler._agg_lora):
            for x, y, population in self.global_probes:
                if population:
                    loss = cross_entropy(model(x.to(system.device)), y.to(system.device)).item()
                    global_total += population * loss
                    global_samples += population

        local_losses = []
        for cid, (x, y, _) in enumerate(self.local_probes):
            local_model = system.trainer.get_or_create_local_model(cid)
            x, y = x.to(system.device), y.to(system.device)
            with evaluation_mode(local_model, system.extractor):
                loss = cross_entropy(local_model(x), y)
                if system.trainer.use_enhanced_local:
                    enhanced_loss = cross_entropy(local_model(system.extractor(x)), y)
                    loss = local_mix(loss, enhanced_loss)
            local_losses.append(loss.item())
        global_loss = global_total / global_samples
        if not all(isfinite(loss) for loss in [global_loss, *local_losses]):
            raise ValueError("Non-finite training loss in convergence probe")
        return {"global_probe_loss": global_loss, "local_probe_losses": local_losses}

    def update(self, row, previous=None):
        row.update(self.snapshot())
        if previous is None:
            row.update(convergence_streak=0, converged=False, stop_reason="")
            return
        global_change = abs(row["global_probe_loss"] - previous["global_probe_loss"])
        local_changes = [abs(after - before) for after, before in zip(
            row["local_probe_losses"], previous["local_probe_losses"], strict=True)]
        c5 = global_change <= self.eta_global
        c6 = all(change <= self.eta_local for change in local_changes)
        streak = previous["convergence_streak"] + 1 if c5 and c6 else 0
        converged = streak >= self.patience
        stop = "loss_convergence" if converged else "round_limit" if row["round"] == self.max_rounds else ""
        row.update(c5_absolute_loss_change=global_change, c6_absolute_loss_changes=local_changes,
                   c6_max_absolute_loss_change=max(local_changes), c5_passed=c5, c6_passed=c6,
                   convergence_streak=streak, converged=converged, stop_reason=stop)
