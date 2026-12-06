"""Canonical, deterministic population splits (FROZEN-03/FROZEN-09)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SplitIndices:
    """Indices into a training pool; the official test set is deliberately absent."""

    train_fit: np.ndarray
    probe_pool: np.ndarray
    val_sanity: np.ndarray
    seed: int

    def __post_init__(self) -> None:
        for field_name in ("train_fit", "probe_pool", "val_sanity"):
            value = np.asarray(getattr(self, field_name), dtype=np.int64)
            if value.ndim != 1:
                raise ValueError(f"{field_name} must be one-dimensional")
            value = value.copy()
            value.setflags(write=False)
            object.__setattr__(self, field_name, value)
        self.validate()

    def validate(self) -> None:
        parts = (self.train_fit, self.probe_pool, self.val_sanity)
        if any(np.any(part < 0) for part in parts):
            raise ValueError("split indices must be non-negative")
        if any(np.unique(part).size != part.size for part in parts):
            raise ValueError("duplicate index within a split")
        sets = tuple(set(map(int, part)) for part in parts)
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError("train_fit, probe_pool, and val_sanity must be disjoint")

    @property
    def digest(self) -> str:
        return split_digest(self)

    def as_serializable(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "train_fit": self.train_fit.tolist(),
            "probe_pool": self.probe_pool.tolist(),
            "val_sanity": self.val_sanity.tolist(),
        }


def canonical_split(
    pool_size: int,
    seed: int,
    *,
    probe_pool_size: int = 2_048,
    val_sanity_size: int = 2_048,
) -> SplitIndices:
    """Split a training pool without ever accepting or returning test indices."""

    if pool_size <= 0:
        raise ValueError("pool_size must be positive")
    if probe_pool_size < 1 or val_sanity_size < 1:
        raise ValueError("probe and validation pools must be non-empty")
    held_out = probe_pool_size + val_sanity_size
    if held_out >= pool_size:
        raise ValueError("held-out pools must leave at least one training example")

    permutation = np.random.default_rng(seed).permutation(pool_size).astype(np.int64)
    probe = permutation[:probe_pool_size]
    val = permutation[probe_pool_size:held_out]
    train = permutation[held_out:]
    return SplitIndices(train_fit=train, probe_pool=probe, val_sanity=val, seed=seed)


def split_digest(split: SplitIndices) -> str:
    payload = json.dumps(split.as_serializable(), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()
