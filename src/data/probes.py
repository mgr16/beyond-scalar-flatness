"""Structurally unlabeled probes used only for functional distances."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass(frozen=True)
class ProbeBatch(Generic[T]):
    inputs: T
    # Deliberately fixed to None: downstream code can share a batch interface but
    # cannot recover labels through this object.
    labels: None = None


class UnlabeledProbeDataset(Sequence[Any]):
    """A view that exposes inputs only and never stores labels."""

    def __init__(self, inputs: Sequence[Any]) -> None:
        self._inputs = inputs

    def __len__(self) -> int:
        return len(self._inputs)

    def __getitem__(self, index: int | slice) -> Any:
        return self._inputs[index]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._inputs)


def select_probe_indices(
    pool_indices: Sequence[int] | np.ndarray, *, size: int = 1_024, seed: int
) -> np.ndarray:
    """Select the canonical per-run probe from the held-out probe pool."""

    pool = np.asarray(pool_indices, dtype=np.int64)
    if pool.ndim != 1:
        raise ValueError("pool_indices must be one-dimensional")
    if size < 1 or size > pool.size:
        raise ValueError("probe size must lie within the held-out pool size")
    selection = np.random.default_rng(seed).choice(pool, size=size, replace=False)
    selection.setflags(write=False)
    return selection
