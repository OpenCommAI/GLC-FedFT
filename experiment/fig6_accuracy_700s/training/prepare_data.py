"""Prepare one isolated CIFAR-10 split shared by all three training jobs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
RUN_ID = "alpha050_seed42"
CACHE = HERE / "cache"
SPLIT = CACHE / RUN_ID
AUDIT = HERE / "data_audit.json"
OPTIONS = dict(num_clients=20, partition="dirichlet", alpha=0.5, global_frac=0.03,
               personal_expand=5.0, personal_min=2500, extras_replace=True, balance_extras=True)
SEEDS = dict(train=42, test=43, augmentation_and_sampling=42)


def parameters():
    return dict(run_id=RUN_ID, **OPTIONS, seeds=SEEDS, cache=SPLIT.relative_to(HERE).as_posix())


def cache_metadata():
    if os.environ.get("RUN_ID") != RUN_ID or SPLIT.resolve() != SPLIT:
        raise RuntimeError("Expected the experiment-local CIFAR-10 split " + RUN_ID)
    record = json.loads(AUDIT.read_text(encoding="utf-8"))
    if any(record.get(k) != v for k, v in parameters().items()):
        raise ValueError("The cached CIFAR-10 split has different preprocessing settings")
    if len(record["sha256"]) != 61 or len(record["dataset_sizes"]) != 20:
        raise ValueError("Incomplete CIFAR-10 cache audit")
    return record


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def histogram(labels):
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or not len(labels) or np.any((labels < 0) | (labels >= 10)):
        raise ValueError("Invalid CIFAR-10 labels")
    return np.bincount(labels, minlength=10).tolist()


def audit(dataset, raw, module):
    from torchvision.datasets import CIFAR10

    # Recreate the original train and test index sets independently from the raw labels.
    partitions = {}
    for key, train in (("train", True), ("test", False)):
        labels = np.asarray(CIFAR10(str(raw), train=train, download=False).targets)
        if histogram(labels) != [5000 if train else 1000] * 10:
            raise ValueError("Unexpected raw CIFAR-10 class counts")
        indices = module.dirichlet_slicing(labels, OPTIONS["num_clients"],
                                           alpha=OPTIONS["alpha"], seed=SEEDS[key])
        if sorted(i for part in indices.values() for i in part) != list(range(len(labels))):
            raise RuntimeError("Original split is not a disjoint partition")
        partitions[key] = [labels[indices[i]] for i in range(OPTIONS["num_clients"])]
    test_all = np.asarray(dataset.get_dataset(type="global_test").y)
    np.testing.assert_array_equal(test_all, labels)
    clients, sizes = [], []
    for cid, (base, test) in enumerate(zip(partitions["train"], partitions["test"], strict=True)):
        local = np.asarray(dataset.get_dataset(cid, "train_personal").y)
        global_ = np.asarray(dataset.get_dataset(cid, "train_global").y)
        heldout = np.asarray(dataset.get_dataset(cid, "test").y)
        n = max(int(len(base) * OPTIONS["personal_expand"]), OPTIONS["personal_min"])
        if len(local) != n or len(global_) != max(1, int(OPTIONS["global_frac"] * n)):
            raise RuntimeError(f"Training split size differs for client {cid}")
        np.testing.assert_array_equal(local[:len(base)], base)
        np.testing.assert_array_equal(heldout, test)
        if min(histogram(local[len(base):])) < (n - len(base)) // 10:
            raise RuntimeError(f"Extra samples not balanced for client {cid}")
        clients.append(dict(client=cid, raw_train=histogram(base), train_personal=histogram(local),
                            train_global=histogram(global_), test=histogram(heldout)))
        sizes.append(dict(client=cid, train_global_n=len(global_),
                          train_personal_n=len(local), test_n=len(heldout)))
    folder = Path(dataset.path)
    hashes = {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*.pkl"))}
    if len(hashes) != 61:
        raise RuntimeError("Expected 61 CIFAR-10 dataset files")
    return dict(**parameters(), dataset_sizes=sizes, client_label_counts=clients,
                global_test_n=len(test_all), global_test_label_counts=histogram(test_all),
                sha256=hashes, partition_code_sha256=digest(Path(module.__file__)))


def main():
    if os.environ.setdefault("RUN_ID", RUN_ID) != RUN_ID or SPLIT.resolve() != SPLIT:
        raise RuntimeError("Refusing to prepare data outside the experiment split")
    if AUDIT.exists():
        record = cache_metadata()
        for rel, expected in record["sha256"].items():
            if digest(SPLIT / rel) != expected:
                raise ValueError(f"Changed CIFAR-10 cache file: {rel}")
        print("Reusing 61 verified split files", SPLIT, flush=True)
        return
    project = Path.cwd().resolve()
    raw = project / "datasets" / "CIFAR10"
    sys.path.insert(0, str(project))
    import torch
    from fedlab.contrib.dataset import pathological_mnist as module

    if Path(module.__file__).resolve() != project / "fedlab/contrib/dataset/pathological_mnist.py":
        raise RuntimeError("Expected FedFT's project-local partitioning implementation")
    if digest(Path(module.__file__)) != "5765efcc37051fb4c2685eb80568c2bebd884ff998a9f4e5110ccaf820bc4bbf":
        raise RuntimeError("The original partitioner has changed")
    torch.set_num_threads(1)
    seed = SEEDS["augmentation_and_sampling"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    CACHE.mkdir(exist_ok=True)
    # Create split files in a fresh temporary directory. Incomplete data cannot be used by training.
    with tempfile.TemporaryDirectory(prefix=".building-", dir=CACHE) as staging:
        existing = SPLIT.is_dir()
        dataset = module.PathologicalCIFAR10_v1(
            root=str(raw), path=str(CACHE if existing else staging),
            download=False, preprocess=False, **OPTIONS)
        if Path(dataset.path).resolve() != (CACHE if existing else Path(staging)) / RUN_ID:
            raise RuntimeError("Dataset constructor did not honor RUN_ID")
        if not existing:
            print("Building shared CIFAR-10 cache", parameters(), flush=True)
            dataset.preprocess(download=False)
        record = audit(dataset, raw, module)
        if not existing:
            Path(dataset.path).rename(SPLIT)
        tmp = AUDIT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        tmp.replace(AUDIT)
    print("Verified alpha=0.5 across 20 clients, train/test seeds 42/43", flush=True)
    print(json.dumps(record["dataset_sizes"]), flush=True)
    print("Global, personal, test:",[sum(row[k] for row in record["dataset_sizes"])
          for k in ("train_global_n","train_personal_n","test_n")],flush=True)


if __name__ == "__main__":
    main()
