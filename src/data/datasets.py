"""Training-pool loaders and provenance helpers.

This module intentionally has no official-test loader. The only such constructor
lives in :mod:`src.evaluation.outcomes` (FROZEN-09).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

SUPPORTED_DATASETS = ("fmnist", "cifar10", "covertype")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_training_pool(name: str, root: str | Path, *, download: bool = False) -> Any:
    """Load only the optimization-side pool for a supported dataset."""

    normalized = name.lower().replace("-", "")
    if normalized in {"fmnist", "fashionmnist"}:
        from torchvision.datasets import FashionMNIST
        from torchvision.transforms import ToTensor

        return FashionMNIST(root=str(root), train=True, transform=ToTensor(), download=download)
    if normalized == "cifar10":
        from torchvision.datasets import CIFAR10
        from torchvision.transforms import ToTensor

        return CIFAR10(root=str(root), train=True, transform=ToTensor(), download=download)
    if normalized == "covertype":
        from sklearn.datasets import fetch_covtype

        from src.data.covertype import covertype_population_indices

        data = fetch_covtype(data_home=str(root), download_if_missing=download)
        labels = data.target.astype("int64") - 1
        train_indices, _ = covertype_population_indices(labels)
        return data.data[train_indices], labels[train_indices]
    raise ValueError(f"unsupported dataset: {name!r}; expected one of {SUPPORTED_DATASETS}")
