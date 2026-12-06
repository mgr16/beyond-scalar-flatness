"""Cluster-aware bootstrap utilities used by the preregistered analyses.

The experimental unit is a training run, but runs that share a hyperparameter
cell are not independent.  All confidence intervals therefore resample whole
cells.  When ``strata`` are supplied, cells are sampled independently inside
each stratum so that the planned dataset-by-architecture composition is kept
fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]
ScalarStatistic = Callable[[pd.DataFrame], float]


@dataclass(frozen=True)
class BootstrapCI:
    """A scalar estimate and its percentile cluster-bootstrap interval."""

    estimate: float
    lower: float
    upper: float
    standard_error: float
    replicates: FloatArray
    confidence_level: float
    n_clusters: int

    @property
    def ci(self) -> tuple[float, float]:
        """Return ``(lower, upper)`` for convenient unpacking."""

        return self.lower, self.upper

    @property
    def n_bootstrap(self) -> int:
        """Number of finite bootstrap replicates retained."""

        return int(self.replicates.size)


def _as_object_vector(values: Sequence[object] | pd.Series, *, name: str) -> np.ndarray[Any, Any]:
    array = np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if pd.isna(array).any():
        raise ValueError(f"{name} must not contain missing values")
    return array


def cluster_bootstrap_indices(
    clusters: Sequence[object] | pd.Series,
    *,
    n_bootstrap: int = 2_000,
    seed: int = 0,
    strata: Sequence[object] | pd.Series | None = None,
) -> list[IndexArray]:
    """Draw positional row indices by resampling complete clusters.

    A sampled cluster contributes every one of its rows.  A cluster sampled
    twice contributes its rows twice, which is the standard pairs cluster
    bootstrap.  Cluster identifiers may be reused in different strata; the
    pair ``(stratum, cluster)`` is treated as the sampling unit in that case.
    """

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    cluster_values = _as_object_vector(clusters, name="clusters")
    if strata is None:
        stratum_values = np.full(cluster_values.size, "__all__", dtype=object)
    else:
        stratum_values = _as_object_vector(strata, name="strata")
        if stratum_values.size != cluster_values.size:
            raise ValueError("strata and clusters must have the same length")

    sampling_frames: list[list[IndexArray]] = []
    for stratum in pd.unique(stratum_values):
        stratum_positions = np.flatnonzero(stratum_values == stratum).astype(np.intp)
        stratum_clusters = cluster_values[stratum_positions]
        members = [
            stratum_positions[np.flatnonzero(stratum_clusters == cluster)].astype(np.intp)
            for cluster in pd.unique(stratum_clusters)
        ]
        if members:
            sampling_frames.append(members)

    if not sampling_frames:
        raise ValueError("no clusters are available for bootstrap")

    rng = np.random.default_rng(seed)
    draws: list[IndexArray] = []
    for _ in range(n_bootstrap):
        pieces: list[IndexArray] = []
        for members in sampling_frames:
            selected = rng.integers(0, len(members), size=len(members))
            pieces.extend(members[int(index)] for index in selected)
        draws.append(np.concatenate(pieces).astype(np.intp, copy=False))
    return draws


def percentile_interval(
    replicates: Sequence[float] | FloatArray,
    *,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Return a two-sided percentile interval after dropping non-finite draws."""

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    values = np.asarray(replicates, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("at least two finite bootstrap replicates are required")
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def cluster_bootstrap_ci(
    data: pd.DataFrame,
    statistic: ScalarStatistic,
    *,
    cluster_col: str,
    strata_col: str | None = None,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Estimate a scalar statistic and a percentile cluster-bootstrap CI."""

    required = [cluster_col] + ([strata_col] if strata_col is not None else [])
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(f"missing bootstrap columns: {missing}")
    if data.empty:
        raise ValueError("data must not be empty")

    estimate = float(statistic(data))
    draws = cluster_bootstrap_indices(
        data[cluster_col],
        n_bootstrap=n_bootstrap,
        seed=seed,
        strata=data[strata_col] if strata_col is not None else None,
    )
    replicate_values = np.asarray(
        [float(statistic(data.iloc[indices])) for indices in draws],
        dtype=np.float64,
    )
    finite = replicate_values[np.isfinite(replicate_values)]
    if finite.size < 2:
        raise ValueError("the statistic produced fewer than two finite bootstrap replicates")
    lower, upper = percentile_interval(finite, confidence_level=confidence_level)
    n_clusters = int(data[[*required]].drop_duplicates().shape[0])
    return BootstrapCI(
        estimate=estimate,
        lower=lower,
        upper=upper,
        standard_error=float(np.std(finite, ddof=1)),
        replicates=finite,
        confidence_level=confidence_level,
        n_clusters=n_clusters,
    )


def inverse_variance_weights(
    standard_errors: Sequence[float], *, floor: float = 1e-12
) -> FloatArray:
    """Return normalized inverse-variance weights with a numerical floor."""

    errors = np.asarray(standard_errors, dtype=np.float64)
    if errors.ndim != 1 or errors.size == 0:
        raise ValueError("standard_errors must be a non-empty one-dimensional sequence")
    if np.any(~np.isfinite(errors)) or np.any(errors < 0.0):
        raise ValueError("standard_errors must be finite and non-negative")
    if floor <= 0.0:
        raise ValueError("floor must be positive")
    raw = 1.0 / np.maximum(errors**2, floor)
    return np.asarray(raw / raw.sum(), dtype=np.float64)


__all__ = [
    "BootstrapCI",
    "cluster_bootstrap_ci",
    "cluster_bootstrap_indices",
    "inverse_variance_weights",
    "percentile_interval",
]
