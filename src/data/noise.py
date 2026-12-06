"""Seeded symmetric label-noise injection with an auditable mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LabelNoiseResult:
    noisy_labels: np.ndarray
    clean_labels: np.ndarray
    changed_mask: np.ndarray
    seed: int
    rate: float


def inject_symmetric_label_noise(
    labels: np.ndarray,
    rate: float,
    num_classes: int,
    seed: int,
) -> LabelNoiseResult:
    """Replace exactly ``round(rate * n)`` labels by a different class."""

    clean = np.asarray(labels, dtype=np.int64)
    if clean.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must lie in [0, 1]")
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    if clean.size and (clean.min() < 0 or clean.max() >= num_classes):
        raise ValueError("labels fall outside the declared class range")

    noisy = clean.copy()
    mask = np.zeros(clean.size, dtype=bool)
    count = round(rate * clean.size)
    if count:
        rng = np.random.default_rng(seed)
        selected = rng.choice(clean.size, size=count, replace=False)
        # Draw uniformly from all incorrect labels without rejection sampling.
        offsets = rng.integers(1, num_classes, size=count)
        noisy[selected] = (clean[selected] + offsets) % num_classes
        mask[selected] = True
    return LabelNoiseResult(noisy, clean.copy(), mask, seed, rate)
