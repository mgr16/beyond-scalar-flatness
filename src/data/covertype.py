"""Deterministic population partition for Covertype, which has no official split."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def covertype_population_indices(
    labels: np.ndarray,
    *,
    seed: int = 20_260_716,
    test_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a seeded stratified train-pool/test partition."""

    y = np.asarray(labels)
    indices = np.arange(y.size, dtype=np.int64)
    train, test = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        shuffle=True,
        stratify=y,
    )
    return np.sort(train), np.sort(test)
