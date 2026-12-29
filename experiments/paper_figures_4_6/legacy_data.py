"""Read the existing legacy CIFAR caches without rebuilding or repartitioning.

The pickle files are trusted project artifacts and are intentionally loaded with
weights_only=False so the original FedLab BaseDataset class remains compatible.
No cache file is written.  Duplicate samples and cross-client overlap, if present
in the legacy caches, are retained rather than silently filtered out.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


LEGACY_MEAN = (0.4914, 0.4822, 0.4465)
LEGACY_STD = (0.247, 0.243, 0.261)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIENT_SPLITS = ("train_global", "train_personal", "test")


class LegacyCacheError(ValueError):
    """A cache is incomplete, malformed, or changed while in use."""


def _label_value(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1 or value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise LegacyCacheError("Cached labels must be scalar CIFAR10 integer class IDs")
        value = value.item()
    if isinstance(value, bool):
        raise LegacyCacheError("Boolean labels are not CIFAR10 class IDs")
    try:
        import operator
        result = operator.index(value)
    except TypeError as error:
        raise LegacyCacheError("Cached labels must be integer class IDs") from error
    if not 0 <= result < 10:
        raise LegacyCacheError(f"Cached label {result} is outside CIFAR10 classes 0..9")
    return int(result)


def _image_tensor(image: Any, *, check_finite: bool = False) -> torch.Tensor:
    tensor = image if isinstance(image, torch.Tensor) else torch.as_tensor(image)
    if tensor.device.type != "cpu":
        raise LegacyCacheError("Cached images must have been mapped to CPU")
    if tuple(tensor.shape) != (3, 32, 32) or not tensor.is_floating_point():
        raise LegacyCacheError("Expected cached CIFAR-normalized floating image [3,32,32]; raw uint8/HWC is not accepted")
    if check_finite and not bool(torch.isfinite(tensor).all()):
        raise LegacyCacheError("Cached image contains non-finite values")
    return tensor


class CachedDataset(Dataset):
    """A no-transform view over loaded images/labels; no tensor contents copied."""

    def __init__(self, images, labels):
        if len(images) != len(labels):
            raise LegacyCacheError(f"Cached image/label lengths differ: {len(images)} != {len(labels)}")
        if not len(labels):
            raise LegacyCacheError("Cached dataset is empty")
        self.images, self.labels = images, labels
        # Compatibility with both the original BaseDataset and torchvision names.
        self.x, self.y = images, labels
        self.data, self.targets = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], _label_value(self.labels[index])


def _cached_dataset(source) -> CachedDataset:
    """Accept original .x/.y, .data/.targets, TensorDataset or iterable caches."""
    if hasattr(source, "x") and hasattr(source, "y"):
        images, labels = source.x, source.y
    elif hasattr(source, "data") and hasattr(source, "targets"):
        images, labels = source.data, source.targets
    elif hasattr(source, "tensors") and len(source.tensors) == 2:
        images, labels = source.tensors
    elif isinstance(source, Mapping):
        if "x" in source and "y" in source:
            images, labels = source["x"], source["y"]
        elif "data" in source and "targets" in source:
            images, labels = source["data"], source["targets"]
        elif "images" in source and "labels" in source:
            images, labels = source["images"], source["labels"]
        else:
            raise LegacyCacheError("Unsupported cached dataset mapping")
    else:
        if getattr(source, "transform", None) is not None or getattr(source, "target_transform", None) is not None:
            raise LegacyCacheError("Cannot evaluate transforms while reading a precomputed legacy cache")
        try:
            pairs = list(source)
        except TypeError as error:
            raise LegacyCacheError("Cached object is not a supported dataset or iterable") from error
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs):
            raise LegacyCacheError("Cached iterable must contain (image, label) pairs")
        images, labels = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    dataset = CachedDataset(images, labels)
    # Check every stored label and shape, without stacking/copying a full cache.
    for index in range(len(dataset)):
        _label_value(dataset.labels[index])
        _image_tensor(dataset.images[index])
    return dataset


class FMView(Dataset):
    """Only adapt the cached image normalization/resolution for the FM branch."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        image = _image_tensor(image, check_finite=True).to(dtype=torch.float32)
        mean = image.new_tensor(LEGACY_MEAN).view(3, 1, 1)
        std = image.new_tensor(LEGACY_STD).view(3, 1, 1)
        # Operations are out-of-place: the cached Student image is untouched.
        raw = image * std + mean
        resized = F.interpolate(raw.unsqueeze(0), size=(224, 224), mode="bicubic",
                                align_corners=False, antialias=True).squeeze(0)
        fm_mean = resized.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
        fm_std = resized.new_tensor(IMAGENET_STD).view(3, 1, 1)
        return (resized - fm_mean) / fm_std, label


def fm_view(dataset) -> FMView:
    return FMView(dataset)


def _file_signature(path: Path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _sha256_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


class LegacyCache:
    def __init__(self, cache_root, num_clients=20, *, legacy_project_root=None,
                 max_cached_datasets=4):
        self.cache_root = Path(cache_root).expanduser().resolve()
        if isinstance(num_clients, bool) or not isinstance(num_clients, int) or num_clients < 1:
            raise ValueError("num_clients must be a positive integer")
        if isinstance(max_cached_datasets, bool) or not isinstance(max_cached_datasets, int) or max_cached_datasets < 1:
            raise ValueError("max_cached_datasets must be a positive integer")
        if not self.cache_root.is_dir():
            raise FileNotFoundError("Legacy cache directory is missing: " + str(self.cache_root))
        self.num_clients = num_clients
        self.max_cached_datasets = max_cached_datasets
        self._cache = OrderedDict()
        self._manifest = None
        self.legacy_project_root = self._prepare_import_path(legacy_project_root)
        self._paths = {(cid, split): self.cache_root / split / f"data{cid}.pkl"
                       for split in CLIENT_SPLITS for cid in range(num_clients)}
        self._paths[(None, "global_test")] = self.cache_root / "global_test.pkl"
        self._signatures = {}
        for key, path in self._paths.items():
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError("Required legacy cache file is missing or empty: " + str(path))
            self._signatures[key] = _file_signature(path)

    def _prepare_import_path(self, explicit_root):
        value = explicit_root or os.environ.get("LEGACY_PROJECT_ROOT")
        if value:
            root = Path(value).expanduser().resolve()
            if not root.is_dir():
                raise FileNotFoundError("legacy_project_root is missing: " + str(root))
        else:
            root = next((candidate for candidate in self.cache_root.parents
                         if (candidate / "fedlab" / "contrib" / "dataset" / "basic_dataset.py").is_file()), None)
        if root is not None and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        return str(root) if root is not None else None

    def _check_source(self, key):
        path = self._paths[key]
        if not path.is_file() or _file_signature(path) != self._signatures[key]:
            raise LegacyCacheError("Legacy cache changed after initialization: " + str(path))
        return path

    def _load(self, key):
        path = self._check_source(key)
        try:
            # The original cache serializes FedLab BaseDataset instances, not weights.
            source = torch.load(path, map_location="cpu", weights_only=False)
        except (ModuleNotFoundError, ImportError, AttributeError) as error:
            raise LegacyCacheError("Cannot import the cached dataset class; provide legacy_project_root for the original FedLab project") from error
        try:
            dataset = _cached_dataset(source)
        except (ValueError, TypeError, IndexError) as error:
            raise LegacyCacheError(f"Invalid legacy dataset {path}: {error}") from error
        self._check_source(key)
        return dataset

    def _get(self, key):
        self._check_source(key)
        if key in self._cache:
            dataset = self._cache.pop(key)
        else:
            dataset = self._load(key)
        self._cache[key] = dataset
        while len(self._cache) > self.max_cached_datasets:
            self._cache.popitem(last=False)
        return dataset

    def get(self, cid, split):
        if isinstance(cid, bool) or not isinstance(cid, int) or not 0 <= cid < self.num_clients:
            raise ValueError("Unknown legacy client ID")
        if split not in CLIENT_SPLITS:
            raise ValueError("split must be train_global, train_personal, or test")
        return self._get((cid, split))

    def global_test(self):
        return self._get((None, "global_test"))

    def fm_view(self, dataset):
        return fm_view(dataset)

    def manifest(self):
        """Hash the 3*N+1 original files and report their actual cached labels.

        This is a sequential one-dataset-at-a-time audit, not a preload of all
        client datasets.  The content SHA excludes the absolute cache pathname.
        """
        for key in self._paths:
            self._check_source(key)
        if self._manifest is not None:
            return copy.deepcopy(self._manifest)
        files = []
        totals = {split: {"samples": 0, "label_counts": {str(label): 0 for label in range(10)}}
                  for split in (*CLIENT_SPLITS, "global_test")}
        for key, path in sorted(self._paths.items(), key=lambda item: str(item[1].relative_to(self.cache_root))):
            dataset = self._cache.get(key)
            if dataset is None:
                dataset = self._load(key)
            counts = Counter(_label_value(value) for value in dataset.labels)
            dtypes = Counter(str(_image_tensor(dataset.images[index]).dtype) for index in range(len(dataset)))
            file_hash = _sha256_file(path)
            self._check_source(key)
            cid, split = key
            entry = {"relative_path": path.relative_to(self.cache_root).as_posix(), "client_id": cid,
                     "split": split, "sha256": file_hash, "file_bytes": self._signatures[key][0],
                     "samples": len(dataset), "label_counts": {str(label): counts[label] for label in range(10)},
                     "image_shape": [3, 32, 32], "image_dtype_counts": dict(sorted(dtypes.items()))}
            files.append(entry)
            totals[split]["samples"] += len(dataset)
            for label, count in entry["label_counts"].items():
                totals[split]["label_counts"][label] += count
            del dataset
        source_digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self._manifest = {
            "schema_version": 1, "cache_root": str(self.cache_root), "legacy_project_root": self.legacy_project_root,
            "num_clients": self.num_clients, "source_file_count": len(files), "files": files,
            "totals": totals, "sha256": source_digest, "manifest_sha256": source_digest,
            "preprocess_done_marker_exists": (self.cache_root / ".preprocess_done").is_file(),
            "student_image_policy": "Unmodified existing cached CIFAR-normalized32 tensors; no new augmentation",
            "fm_image_policy": "Invert legacy CIFAR normalization, bicubic antialias resize224, ImageNet normalization",
            "sample_policy": "Existing sample order, multiplicity and labels retained; no repartition, validation split, caps or overlap filtering",
            "isolation_claim": "No client-isolation claim is inferred from the directory name; legacy resampling/overlap is preserved",
        }
        return copy.deepcopy(self._manifest)
