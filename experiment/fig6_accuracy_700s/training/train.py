"""Train CIFAR-10 models for the original per-method Figure 6 allocation history.

Run from the FedFT project root. The shared alpha=0.5 data and base weights are
read only. All metrics are evaluated on the trained models, including round 0.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
from protocol import PLANS, ROUNDS_BY_METHOD
CLIENTS, MIN_SELECTED = 20, 5
SEED = 42
PAYLOAD_BITS = 25_600_000
METHODS = ("PDD", "DU-PDD", "MDU-PDD")


def read_plan(path, method):
    ROUNDS = ROUNDS_BY_METHOD[method]
    with np.load(path, allow_pickle=False) as data:
        fmax, bits, channels = (data[name] for name in ("fmax", "bits", "channels"))
        planned_ranks = data["ranks"]
        np.testing.assert_array_equal(data["rounds"], np.arange(1, ROUNDS + 1))
        z, latency = data[method + "_z"], data[method + "_latency"]
    for name, a, shape in (
            ("fmax", fmax, (CLIENTS,)), ("bits", bits, (CLIENTS,)),
            ("channels", channels, (ROUNDS, CLIENTS)), ("latency", latency, (ROUNDS,))):
        if a.shape != shape or not np.all(np.isfinite(a) & (a > 0)):
            raise ValueError(f"Invalid {name} in {path}")
    if (z.shape != (ROUNDS, CLIENTS) or not np.isin(z, (0, 1)).all()
            or (z.sum(axis=1) < MIN_SELECTED).any()):
        raise ValueError(f"Invalid {method} selections in {path}")
    fmax = fmax.astype(np.float64)
    norm = (fmax - fmax.min()) / np.ptp(fmax) if np.ptp(fmax) else np.full(CLIENTS, .5)
    ranks = np.rint(6 + 6 * norm).astype(int)
    if not np.array_equal(planned_ranks, ranks):
        raise ValueError("Figure 5 LoRA ranks do not match client resources")
    if not np.all(bits == PAYLOAD_BITS):
        raise ValueError("Expected 25.6 Mbit per download and per selected upload")
    return fmax, ranks, bits, z, latency


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_rows(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    tmp.replace(path)


def publish(output, method, rows, clients):
    ROUNDS = ROUNDS_BY_METHOD[method]
    row = rows[-1]
    write_rows(output / "client_test_metrics.csv", clients)
    write_rows(output / "metrics.csv", rows)
    status = {k: row[k] for k in ("modeled_time_s", "wall_time_s", "global_accuracy_percent",
                                   "local_accuracy_percent", "selected_count", "stop_reason")}
    status.update(algorithm=method, finished_round=row["round"], target_rounds=ROUNDS,
                  completed=row["round"] == ROUNDS, modeled_training_seconds=row["modeled_time_s"])
    write_json(output / "status.json", status)
    print(json.dumps(status, allow_nan=False), flush=True)


def validate_metrics(metrics):
    clients = metrics["clients"]
    if (sorted(c["client"] for c in clients) != list(range(CLIENTS))
            or sum(c["test_n"] for c in clients) != 10000
            or any(c["test_n"] < 1 or not 0 <= c["accuracy"] <= 1
                   or not np.isfinite(c["loss"]) for c in clients)
            or not np.isclose(metrics["local_accuracy"], np.mean([c["accuracy"] for c in clients]))
            or not 0 <= metrics["global_accuracy"] <= 1
            or not np.isfinite([metrics["global_loss"], metrics["local_loss"]]).all()):
        raise ValueError("Invalid CIFAR-10 held-out results")


def run(args, output):
    root = Path.cwd().resolve()
    checkpoint = output / "checkpoint.pt"
    if args.resume and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not args.resume and (checkpoint.exists() or (output / "metrics.csv").exists()):
        raise FileExistsError(f"Existing result under {output}. Use --resume to continue.")
    ROUNDS = ROUNDS_BY_METHOD[args.method]
    plan = HERE / PLANS[args.method]
    fmax, ranks, bits, decisions, delays = read_plan(plan, args.method)
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [str(HERE), str(root)]
    from prepare_data import AUDIT, RUN_ID, cache_metadata, digest
    os.environ.setdefault("RUN_ID", RUN_ID)
    audit = cache_metadata()
    if audit["alpha"] != 0.5 or audit["global_frac"] != 0.03 or audit["num_clients"] != CLIENTS:
        raise RuntimeError("Expected the 20-client alpha=0.5 training split with 3% sampling")
    data_digest = digest(AUDIT)
    import torch
    from convergence import ConvergenceMonitor
    from stability import TrainingLossLearningRates
    from training_adapter import PDDTrainingSystem
    from tuning import SETTINGS, global_batch_count

    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    use_cuda = torch.device(args.device).type == "cuda"
    if use_cuda:
        torch.cuda.set_device(args.device)
        if os.getenv("SHARED_GPU") == "1":
            if torch.cuda.device_count()!=1:
                raise RuntimeError("Unexpected shared device")
            total=torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(4096*1024**2/total,0)
            print(f"PyTorch allocator limit for {args.method}: 4096 MiB",flush=True)
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f"Initializing {args.method} on {args.device} with CIFAR-10 Dirichlet alpha={audit['alpha']}", flush=True)
    system = PDDTrainingSystem(
        root, device=args.device, client_resources=fmax, total_clients=CLIENTS,
        com_round=ROUNDS, global_epochs=2, local_epochs=3, feature_batch_size=256,
        calibration_seed=SEED)
    system.setup()
    actual = [int(system.trainer.client_ranks[i]) for i in range(CLIENTS)]
    # The radio model has a fixed message size. Changing this budget must not
    # change the LoRA ranks or the number of model parameters being trained.
    parameter_bits = system.communication_bits()
    if not np.array_equal(actual, ranks) or not np.array_equal(parameter_bits, ranks * 33214 * 32):
        raise ValueError("The trained model's LoRA ranks or parameter counts changed")
    sizes = [{"client": i, **{split + "_n": len(system.cifar.get_dataset(i, split))
                              for split in ("train_global", "train_personal", "test")}}
             for i in range(CLIENTS)]
    if sizes != audit["dataset_sizes"] or digest(AUDIT) != data_digest:
        raise RuntimeError("Loaded CIFAR-10 split does not match the alpha=0.5 audit")
    if len(system.google_test_loader.dataset) != 10000 or sum(d["test_n"] for d in sizes) != 10000:
        raise ValueError("Expected 10,000 CIFAR-10 test images for both evaluations")
    batches = np.array([global_batch_count(d["train_global_n"]) for d in sizes])
    step_counts = (decisions.astype(int) @ batches) * 2
    print(f"Global batch=128, initial LR=0.0005, expected updates per round="
          f"{step_counts.min()} to {step_counts.max()}, radio payload=25.6 Mbit", flush=True)
    # Keep all original global scheduling and probe settings.
    probe = SimpleNamespace(seed=SEED, rounds=ROUNDS, convergence_probe_size=128,
                            convergence_patience=201)
    monitor = ConvergenceMonitor(system, probe, {"eta_max": .01, "eta_maxl": .01})
    rates = TrainingLossLearningRates()
    config = dict(algorithm=args.method, run_id=os.environ["RUN_ID"], seed=SEED, rounds=ROUNDS,
                  partition=audit["partition"], alpha=audit["alpha"], global_frac=audit["global_frac"],
                  personal_expand=audit["personal_expand"], personal_min=audit["personal_min"],
                  extras_replace=audit["extras_replace"], balance_extras=audit["balance_extras"],
                  data_audit_sha256=data_digest, global_cycles=800000000, personal_cycles=600000000,
                  solver_reference="fig5_du_midpace_20261215 (damping 0.005, du05 LR study, MDU-PDD)",
                  clients=CLIENTS, minimum_selected=MIN_SELECTED, global_epochs=2,
                  local_epochs=3, batch_size=128, feature_batch_size=256, tuning=SETTINGS,
                  global_batch_size=SETTINGS["global_batch_size"], global_updates_per_round=step_counts.tolist(),
                  batch_size_scope="both models, final partial batch retained",
                  fmax_ghz=fmax.tolist(), lora_ranks=actual, upload_bits=bits.tolist(),
                  lora_parameter_bits=parameter_bits.astype(int).tolist(),
                  downlink_clients="all", uplink_clients="selected",
                  download_bits=bits.tolist(), dataset_sizes=sizes, global_test_n=10000,
                  early_stopping=False, convergence=monitor.settings,
                  learning_rate_schedule=rates.settings, server_batchnorm=system.calibration.settings,
                  allocations_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
                  local_accuracy_aggregation="unweighted mean of all 20 client test accuracies",
                  time_model="sum of per-round Equation 13 latencies, excluding solver time")
    records, clients = [], []
    if args.resume:
        state = torch.load(checkpoint, map_location=args.device, weights_only=False)
        if state["config"] != config or state["use_cuda"] != use_cuda:
            raise ValueError("Checkpoint and run configuration differ")
        system.load_training_state(state["training_state"])
        records, clients = state["records"], state["clients"]
        last = records[-1]["round"]
        if (not 0 <= last <= ROUNDS or [r["round"] for r in records] != list(range(last + 1))
                or len(clients) != CLIENTS * (last + 1)
                or int(system.handler.round) != last or int(system.trainer.current_round) != last
                or not np.isclose(records[-1]["modeled_time_s"], delays[:last].sum(dtype=float))):
            raise ValueError("Inconsistent checkpoint round history")
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if use_cuda:
            torch.cuda.set_rng_state(state["cuda"].cpu(), args.device)
        del state
        print(f"Resuming after round {last}", flush=True)
        # Rebuild both CSVs in case interruption occurred immediately after checkpointing.
        publish(output, args.method, records, clients)
    else:
        write_json(output / "experiment_config.json", {
            **config, "device": args.device, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "allocator_cap_mib": 4096 if os.getenv("SHARED_GPU")=="1" else None,
            "python": sys.version, "torch": str(torch.__version__)})

    elapsed = records[-1]["wall_time_s"] if records else 0.0
    start = time.monotonic()
    for number in range(len(records), ROUNDS + 1):
        prev = records[-1] if records else None
        if number:
            z = decisions[number - 1]
            selected = np.flatnonzero(z).tolist()
            delay = float(delays[number - 1])
            print(f"{args.method} round {number}/{ROUNDS} selected={selected} delay={delay:.6f}s",
                  flush=True)
            rates.apply_next(system, prev)
            metrics = system.train_round(z)
            if metrics["global_optimizer_steps"] != step_counts[number - 1]:
                raise RuntimeError("Global optimizer step count differs from selection and sizes")
            if (not metrics["global_update_performed"] or metrics["selected_count"] != len(selected)
                    or metrics["local_training_clients"] != CLIENTS or int(system.handler.round) != number
                    or int(system.trainer.current_round) != number):
                raise RuntimeError(f"Incomplete collaboration at round {number}")
        else:
            selected, delay = [], 0.0
            metrics = system.evaluate_test()
        validate_metrics(metrics)
        row = dict(
            round=number, modeled_time_s=(prev["modeled_time_s"] if prev else 0.0) + delay,
            round_modeled_delay_s=delay,
            global_accuracy_percent=100 * metrics["global_accuracy"],
            local_accuracy_percent=100 * metrics["local_accuracy"],
            global_test_loss=metrics["global_loss"], local_test_loss=metrics["local_loss"],
            selected_count=len(selected), selected_ids=selected,
            round_download_bits=CLIENTS * PAYLOAD_BITS if number else 0,
            round_upload_bits=len(selected) * PAYLOAD_BITS,
            global_update_performed=bool(metrics.get("global_update_performed", False)),
            global_optimizer_steps=int(metrics.get("global_optimizer_steps", 0)),
            local_training_clients=metrics.get("local_training_clients", 0),
            local_updated_clients=metrics.get("local_updated_clients", 0),
            global_lora_update_l2=metrics.get("global_lora_update_l2", 0.0),
            extractor_update_l2=metrics.get("extractor_update_l2", 0.0),
            round_training_wall_s=metrics.get("training_wall_s", 0.0),
            server_calibration_wall_s=metrics.get("server_calibration_wall_s", 0.0),
            round_evaluation_wall_s=metrics.get("evaluation_wall_s", 0.0))
        monitor.update(row, prev)
        rates.update(row, prev)
        if not number:
            start = time.monotonic()
        row["wall_time_s"] = elapsed + time.monotonic() - start if number else 0.0
        records.append(row)
        clients.extend({"round": number, **c} for c in metrics["clients"])
        tmp = checkpoint.with_suffix(".pt.tmp")
        torch.save(dict(config=config, training_state=system.training_state(), records=records,
                        clients=clients, use_cuda=use_cuda, python=random.getstate(),
                        numpy=np.random.get_state(), torch=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(args.device) if use_cuda else None), tmp)
        tmp.replace(checkpoint)
        publish(output, args.method, records, clients)
    print(f"Completed {args.method} rounds 0 through {ROUNDS} under {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = HERE / "results" / args.method
    output.mkdir(parents=True, exist_ok=True)
    # The experiment runs on Linux. Keep two workers from sharing a checkpoint.
    import fcntl
    with (output / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, output)


if __name__ == "__main__":
    main()
