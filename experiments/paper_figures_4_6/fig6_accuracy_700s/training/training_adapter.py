"""Isolated, cache-preserving training adapter for the PDD experiment.

The original project files and cached data splits are never modified.  This
adapter shares one training protocol, repairs LoRA transport scaling and
first-participation loading, and evaluates held-out data only.
"""
from __future__ import annotations

import copy
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import googlenet

import LoRA_data_v3 as baseline
from prepare_data import CACHE, OPTIONS, SPLIT, cache_metadata
from tuning import SETTINGS, global_loader, global_batch_count, set_training_rng, train_personal
from torch.optim.optimizer import register_optimizer_step_post_hook
from stability import ServerBatchNormCalibration, preserve_batchnorm_statistics


class PairedDataLoader(DataLoader):
    """Finish the sampler on both sides of zip before yielding the last batch."""

    def __iter__(self):
        batches = super().__iter__()
        count = len(self)
        for step, batch in enumerate(batches, 1):
            if step == count:
                # With an exact multiple of batch_size, zip would otherwise
                # exhaust only the first sampler. RandomSampler can still draw
                # a permutation on exhaustion, desynchronizing the next epoch.
                end = object()
                if next(batches, end) is not end:
                    raise RuntimeError("Unexpected number of paired batches")
            yield batch


class CachedCIFAR(baseline.PathologicalCIFAR10_v1):
    """Use an existing split, with lazy CPU caches and per-round features."""
    def __init__(self, *args, feature_batch_size=256, **kwargs):
        self.partition_record = cache_metadata()
        kwargs["preprocess"] = False
        super().__init__(*args, **kwargs)
        if Path(self.path).resolve() != SPLIT:
            raise RuntimeError("Unexpected CIFAR-10 cache directory")
        self._cache = {}
        self._feature_round = None
        self._feature_cache = {}
        self.feature_batch_size = int(feature_batch_size)
        self.round_provider = lambda: 0
        files = [Path(self.path) / "global_test.pkl"]
        files += [Path(self.path) / split / f"data{i}.pkl"
                  for split in ("train_global", "train_personal", "test")
                  for i in range(self.num_clients)]
        missing = [str(p) for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError("Existing CIFAR cache is incomplete: " + ", ".join(missing[:6]))

    def preprocess(self, download=True):
        raise RuntimeError("The PDD experiment does not regenerate or overwrite cached splits")

    def get_dataset(self, id=None, type="train_global"):
        key = (type, id)
        if key not in self._cache:
            dataset = super().get_dataset(id, type)
            # Keep contiguous tensors rather than thousands of Python tensors.
            xs = dataset.x
            x = torch.stack(xs) if isinstance(xs, (list, tuple)) else torch.as_tensor(xs)
            y = torch.as_tensor(dataset.y, dtype=torch.long)
            ref = (self.partition_record["global_test_label_counts"] if type == "global_test"
                   else self.partition_record["client_label_counts"][id][type])
            if torch.bincount(y, minlength=10).tolist() != ref:
                raise ValueError(f"Unexpected CIFAR-10 labels for {type}, client {id}")
            self._cache[key] = TensorDataset(x, y)
        return self._cache[key]

    def get_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        data = self.get_dataset(id, type)
        if type=="train_global" and generator is not None:
            if batch_size != SETTINGS["global_batch_size"]:
                raise RuntimeError(f"Unexpected requested global batch size: {batch_size}")
            return global_loader(data, generator)
        if shuffle is None:
            shuffle = type in ("train_global", "train_personal")
        loader = PairedDataLoader if type == "train_personal" and shuffle else DataLoader
        return loader(data, batch_size=batch_size or len(data), shuffle=shuffle,
                      generator=generator, num_workers=0, pin_memory=True)

    def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        round_id = self.round_provider()
        if self._feature_round != round_id:
            self._feature_cache.clear()
            self._feature_round = round_id
        key = (type, id)
        if key not in self._feature_cache:
            original = self.get_dataset(id, type)
            dev = next(self.enhancer.parameters()).device
            feats = []
            self.enhancer.eval()
            with torch.inference_mode():
                for (x, _) in DataLoader(original, batch_size=self.feature_batch_size,
                                         shuffle=False, num_workers=0, pin_memory=True):
                    x = x.to(dev, non_blocking=True)
                    with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                        out = self.enhancer(x)
                    feats.append(out.float().cpu())
            self._feature_cache[key] = TensorDataset(torch.cat(feats), original.tensors[1])
        data = self._feature_cache[key]
        if shuffle is None:
            shuffle = type in ("train_global", "train_personal")
        loader = PairedDataLoader if type == "train_personal" and shuffle else DataLoader
        return loader(data, batch_size=batch_size or len(data), shuffle=shuffle,
                      generator=generator, num_workers=0, pin_memory=True)


class CorrectedTrainer(baseline.LoRASerialClientTrainer):
    """Server AB is the effective delta, including the client alpha/r factor."""
    def load_lora_parameters(self, params_dict, client_id):
        if client_id not in self.client_shared_lora:
            self.activate_lora_for_client(client_id)
        module = self.client_shared_lora[client_id]
        if params_dict:
            scale = module.alpha / module.rank
            normalized = {}
            for name, entry in params_dict.items():
                normalized[name] = dict(entry)
                if "AB" in entry:
                    normalized[name]["AB"] = entry["AB"] / scale
                elif "B" in entry:
                    normalized[name]["B"] = entry["B"] / scale
            module.load_lora_params(normalized)

    def local_train_personalized(self, client_id, gen_ori, gen_enh):
        if gen_ori.initial_seed()!=gen_enh.initial_seed():
            raise ValueError("Expected paired client seeds")
        return train_personal(self,client_id,gen_ori)

    def train_global_with_lora(self, server_lora, train_loader, client_id):
        if train_loader.batch_size != SETTINGS["global_batch_size"] or train_loader.drop_last:
            raise RuntimeError("Unexpected global training loader")
        # The base trainer builds its optimizer inside the method. Observe only
        # this client's global updates; remove the hook before personal training.
        steps = 0
        def count_update(optimizer, args, kwargs):
            nonlocal steps
            steps += 1
        handle = register_optimizer_step_post_hook(count_update)
        try:
            with preserve_batchnorm_statistics(self._model):
                package = super().train_global_with_lora(server_lora, train_loader, client_id)
        finally:
            handle.remove()
        expected = self.epochs * global_batch_count(len(train_loader.dataset))
        if steps != expected:
            raise RuntimeError(f"Client {client_id} completed {steps} optimizer steps, expected {expected}")
        self.global_optimizer_steps += steps
        module = self.client_shared_lora[client_id]
        scale = module.alpha / module.rank
        for entry in package.values():
            if "B" in entry:
                entry["B"] = entry["B"] * scale
            elif "AB" in entry:
                entry["AB"] = entry["AB"] * scale
        return package


class PDDTrainingSystem(baseline.FedLoRATrainingSystem):
    def __init__(self, project_root, *, feature_batch_size=256, calibration_seed=42, **kwargs):
        super().__init__(**kwargs)
        self.project_root = Path(project_root).resolve()
        self.feature_batch_size = feature_batch_size
        self.calibration_seed = calibration_seed

    def setup(self):
        weights = self.project_root / "datasets" / "googlenet_cinic10.pth"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.extractor = baseline.CIFARFeatureExtractor(pretrained_path=str(weights)).to(self.device)
        for p in self.extractor.parameters():
            p.requires_grad_(False)
        model = googlenet(weights=None, aux_logits=True, init_weights=False)
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        model.transform_input = False
        model.fc = nn.Linear(1024, 10)
        model.aux1.fc2 = nn.Linear(1024, 10)
        model.aux2.fc2 = nn.Linear(1024, 10)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        for layer in (model.fc, model.aux1.fc2, model.aux2.fc2):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        model.to(self.device)
        for p in model.parameters():
            p.requires_grad_(False)
        local = baseline.LeNet5(num_classes=10).to(self.device)
        for layer in local.modules():
            if isinstance(layer,nn.Dropout2d):
                layer.p=SETTINGS["local_dropout_conv"]
            elif isinstance(layer,nn.Dropout):
                layer.p=SETTINGS["local_dropout_fc"]
        if sum(isinstance(layer,nn.Dropout2d) for layer in local.modules())!=2 or sum(isinstance(layer,nn.Dropout) for layer in local.modules())!=2:
            raise RuntimeError("Unexpected LeNet architecture")
        self.handler = baseline.SyncServerHandler_LoRA(
            model=model, num_clients=self.total_clients, global_round=self.com_round,
            sample_ratio=self.sample_ratio, cuda=self.device.type == "cuda", device=self.device)
        self.trainer = CorrectedTrainer(
            global_model=model, local_model=local, num_clients=self.total_clients,
            cuda=self.device.type == "cuda", device=self.device, extractor=self.extractor,
            min_rank=6, max_rank=12, lora_alpha=12, param_strategy="factorized",
            use_googlenet_loss=True, aux_weight=0.2)
        self.trainer.setup_optim(self.global_epochs, SETTINGS["global_batch_size"], SETTINGS["global_initial_lr"])
        self.trainer.global_optimizer_steps = 0
        self.trainer.setup_optim_local(self.local_epochs, SETTINGS["local_batch_size"], SETTINGS["local_initial_lr"])
        self.trainer.client_resources = self._initialize_with_resources(self.client_resources)
        if self.total_clients != OPTIONS["num_clients"]:
            raise ValueError("Client count differs from shared CIFAR-10 split")
        self.cifar = CachedCIFAR(
            root=str(self.project_root / "datasets" / "CIFAR10"),
            path=str(CACHE), download=False, enhancer=self.extractor,
            feature_batch_size=self.feature_batch_size, **OPTIONS)
        self.cifar.round_provider = lambda: self.trainer.current_round
        self.trainer.setup_dataset(self.cifar)
        self.google_test_loader = self.cifar.get_dataloader(type="global_test", batch_size=256, shuffle=False)
        self.global_criterion = baseline.GoogleNetLoss(aux_weight=0.2)
        self.local_criterion = nn.CrossEntropyLoss()
        self.extractor.eval()
        for cid in range(self.total_clients):
            self.trainer.assign_client_rank(cid)
            self.trainer.activate_lora_for_client(cid)
            self.trainer.get_or_create_local_model(cid)
        self.calibration = ServerBatchNormCalibration(self, seed=self.calibration_seed)
        self.calibration.run()

    def communication_bits(self):
        counts = []
        for cid in range(self.total_clients):
            mod = self.trainer.client_shared_lora[cid]
            counts.append(sum(p.numel() for name, p in mod.named_parameters()
                              if "lora_A" in name or "lora_B" in name))
        return np.asarray(counts, dtype=np.float64) * 32.0

    def evaluate_test(self):
        with baseline.apply_lora_ab_temporarily(self.handler._model, self.handler._agg_lora):
            global_loss, global_acc = baseline.evaluate(
                self.handler._model, self.global_criterion, self.google_test_loader)
        client_metrics = []
        for cid in range(self.total_clients):
            loader = self.cifar.get_dataloader(cid, 256, type="test", shuffle=False)
            loss, acc = baseline.evaluate(
                self.trainer.get_or_create_local_model(cid), self.local_criterion, loader)
            client_metrics.append({"client": cid, "test_n": len(loader.dataset),
                                   "accuracy": float(acc), "loss": float(loss)})
        return {"global_accuracy": float(global_acc), "global_loss": float(global_loss),
                "local_accuracy": float(np.mean([c["accuracy"] for c in client_metrics])),
                "local_loss": float(np.mean([c["loss"] for c in client_metrics])),
                "clients": client_metrics}

    def train_round(self, z):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        training_start = time.perf_counter()
        z = np.asarray(z, dtype=float)
        if z.shape != (self.total_clients,) or not np.isin(z, [0, 1]).all():
            raise ValueError("A completed collaboration round requires a binary client selection")
        selected = [int(i) for i in np.flatnonzero(z > 0.5)]
        if not selected:
            raise ValueError("An empty global selection is not a completed collaborative training round")
        previous_aggregate = {
            name: entry["AB"].detach().float().cpu().clone()
            for name, entry in self.handler._agg_lora.items()
        }
        previous_extractor = {
            name: param.detach().float().cpu().clone()
            for name, param in self.extractor.named_parameters()
        }
        previous_locals = {
            cid: {name: p.detach().float().cpu().clone()
                  for name, p in self.trainer.get_or_create_local_model(cid).named_parameters()}
            for cid in range(self.total_clients)
        }
        previous_server_round = int(self.handler.round)
        set_training_rng(self.handler.round+1)
        self.trainer.global_optimizer_steps = 0
        self.trainer.local_process(self.handler.downlink_package, selected,
                                   local_id_list=list(range(self.total_clients)))
        packages = self.trainer.uplink_package
        if len(packages) != len(selected):
            raise RuntimeError("Incomplete LoRA upload set")
        for package in packages:
            self.handler.load(package, len(selected))
        if int(self.handler.round) != previous_server_round + 1:
            raise RuntimeError("The selected clients did not complete one server aggregation")
        aggregate_change_sq = 0.0
        for name, entry in self.handler._agg_lora.items():
            current = entry["AB"].detach().float().cpu()
            previous = previous_aggregate.get(name)
            change = current if previous is None else current - previous
            aggregate_change_sq += float(change.double().square().sum())
        calibration_start = time.perf_counter()
        self.calibration.run()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        server_calibration_wall_s = time.perf_counter() - calibration_start
        teacher = baseline.fuse_lora_into_model(
            self.handler._model, self.handler._agg_lora, device=self.device, clone=True)
        self.extractor.sync_from_teacher_ema(
            teacher, device=self.device, beta=self.extractor_ema_beta, freeze=True)
        del teacher
        extractor_change_sq = sum(
            float((param.detach().float().cpu() - previous_extractor[name]).double().square().sum())
            for name, param in self.extractor.named_parameters()
        )
        local_change_norms = []
        for cid in range(self.total_clients):
            change_sq = sum(
                float((p.detach().float().cpu() - previous_locals[cid][name]).double().square().sum())
                for name, p in self.trainer.get_or_create_local_model(cid).named_parameters()
            )
            local_change_norms.append(change_sq ** 0.5)
        if not np.isfinite([aggregate_change_sq, extractor_change_sq, *local_change_norms]).all():
            raise RuntimeError("Non-finite model updates in the collaborative training round")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        evaluation_start = time.perf_counter()
        metrics = self.evaluate_test()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        metrics["training_wall_s"] = evaluation_start - training_start
        metrics["evaluation_wall_s"] = time.perf_counter() - evaluation_start
        metrics["server_calibration_wall_s"] = server_calibration_wall_s
        metrics.update(selected_count=len(selected), global_update_performed=True,
                       global_optimizer_steps=self.trainer.global_optimizer_steps,
                       zero_selected=False, global_lora_update_l2=aggregate_change_sq ** 0.5,
                       extractor_update_l2=extractor_change_sq ** 0.5,
                       local_training_clients=self.total_clients,
                       local_updated_clients=sum(value > 0 for value in local_change_norms),
                       local_update_l2=local_change_norms)
        return metrics

    def training_state(self):
        return {"global": self.handler._model.state_dict(),
                "client_global": self.trainer._model.state_dict(),
                "extractor": self.extractor.state_dict(), "aggregate": self.handler._agg_lora,
                "previous_aggregate": self.handler.prev_lora_agg,
                "handler_round": self.handler.round, "trainer_round": self.trainer.current_round,
                "locals": {i: m.state_dict() for i, m in self.trainer._client_local_models.items()},
                "lora": {i: m.state_dict() for i, m in self.trainer.client_shared_lora.items()}}

    def load_training_state(self, state):
        self.handler._model.load_state_dict(state["global"])
        self.trainer._model.load_state_dict(state["client_global"])
        self.extractor.load_state_dict(state["extractor"])
        self.handler._agg_lora = state["aggregate"]
        self.handler.prev_lora_agg = state["previous_aggregate"]
        self.handler.round = state["handler_round"]
        self.trainer.current_round = state["trainer_round"]
        for cid, params in state["locals"].items():
            self.trainer.get_or_create_local_model(int(cid)).load_state_dict(params)
        for cid, params in state["lora"].items():
            self.trainer.client_shared_lora[int(cid)].load_state_dict(params)
