"""Partial Spearman correlations and false-discovery-rate control."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from src.statistics.bootstrap import BootstrapCI, cluster_bootstrap_ci

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PartialCorrelationResult:
    """Result of a complete-case partial rank correlation."""

    coefficient: float
    pvalue: float
    n_obs: int
    n_covariates: int
    degrees_of_freedom: int
    lower: float | None = None
    upper: float | None = None
    standard_error: float | None = None
    bootstrap_replicates: FloatArray | None = None
    qvalue: float | None = None
    degenerate: bool = False

    @property
    def rho(self) -> float:
        """Alias matching the notation in the research plan."""

        return self.coefficient

    @property
    def p_value(self) -> float:
        """Spelling-compatible alias for ``pvalue``."""

        return self.pvalue

    @property
    def ci(self) -> tuple[float, float] | None:
        """Return the bootstrap interval when one was requested."""

        if self.lower is None or self.upper is None:
            return None
        return self.lower, self.upper


def _rank_columns(values: FloatArray) -> FloatArray:
    if values.ndim == 1:
        return np.asarray(stats.rankdata(values, method="average"), dtype=np.float64)
    ranked = np.empty_like(values, dtype=np.float64)
    for column in range(values.shape[1]):
        ranked[:, column] = stats.rankdata(values[:, column], method="average")
    return ranked


def _residualize(values: FloatArray, design: FloatArray) -> FloatArray:
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    return np.asarray(values - design @ coefficients, dtype=np.float64)


def partial_spearman_arrays(
    x: Sequence[float] | FloatArray,
    y: Sequence[float] | FloatArray,
    covariates: Sequence[Sequence[float]] | FloatArray | None = None,
) -> PartialCorrelationResult:
    """Compute Spearman correlation after rank-residualizing covariates.

    Rows containing a non-finite value in any argument are removed.  Ranking
    precedes linear residualization, including for every control variable.
    """

    x_values = np.asarray(x, dtype=np.float64).reshape(-1)
    y_values = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_values.size != y_values.size:
        raise ValueError("x and y must have the same length")
    if covariates is None:
        controls = np.empty((x_values.size, 0), dtype=np.float64)
    else:
        controls = np.asarray(covariates, dtype=np.float64)
        if controls.ndim == 1:
            controls = controls.reshape(-1, 1)
        if controls.ndim != 2 or controls.shape[0] != x_values.size:
            raise ValueError("covariates must have one row per observation")

    complete = np.isfinite(x_values) & np.isfinite(y_values)
    if controls.shape[1]:
        complete &= np.isfinite(controls).all(axis=1)
    x_complete = x_values[complete]
    y_complete = y_values[complete]
    controls_complete = controls[complete]
    n_obs = int(x_complete.size)
    if n_obs < controls_complete.shape[1] + 3:
        raise ValueError("too few complete observations for the requested controls")

    if np.ptp(x_complete) == 0.0 or np.ptp(y_complete) == 0.0:
        # Zero variance: residualization would only leave floating-point noise, whose
        # "correlation" is meaningless (ESC-004 H1). Report an undefined coefficient.
        return PartialCorrelationResult(
            coefficient=float("nan"),
            pvalue=float("nan"),
            n_obs=n_obs,
            n_covariates=int(controls_complete.shape[1]),
            degrees_of_freedom=n_obs - controls_complete.shape[1] - 2,
            degenerate=True,
        )

    ranked_x = _rank_columns(x_complete)
    ranked_y = _rank_columns(y_complete)
    if controls_complete.shape[1]:
        ranked_controls = _rank_columns(controls_complete)
        design = np.column_stack([np.ones(n_obs, dtype=np.float64), ranked_controls])
        residual_x = _residualize(ranked_x, design)
        residual_y = _residualize(ranked_y, design)
    else:
        design = np.ones((n_obs, 1), dtype=np.float64)
        residual_x = ranked_x - ranked_x.mean()
        residual_y = ranked_y - ranked_y.mean()

    design_rank = int(np.linalg.matrix_rank(design))
    degrees_of_freedom = n_obs - design_rank - 1
    denominator = float(np.linalg.norm(residual_x) * np.linalg.norm(residual_y))
    if denominator <= np.finfo(np.float64).eps or degrees_of_freedom <= 0:
        coefficient = float("nan")
        pvalue = float("nan")
    else:
        coefficient = float(np.clip(np.dot(residual_x, residual_y) / denominator, -1.0, 1.0))
        if abs(coefficient) >= 1.0:
            pvalue = 0.0
        else:
            t_statistic = coefficient * np.sqrt(
                degrees_of_freedom / max(1.0 - coefficient**2, np.finfo(np.float64).eps)
            )
            pvalue = float(2.0 * stats.t.sf(abs(t_statistic), degrees_of_freedom))

    return PartialCorrelationResult(
        coefficient=coefficient,
        pvalue=pvalue,
        n_obs=n_obs,
        n_covariates=int(controls_complete.shape[1]),
        degrees_of_freedom=degrees_of_freedom,
    )


def partial_spearman(
    data: pd.DataFrame,
    x: str,
    y: str,
    covariates: Sequence[str] = (),
) -> PartialCorrelationResult:
    """DataFrame interface to :func:`partial_spearman_arrays`."""

    columns = [x, y, *covariates]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise KeyError(f"missing partial-correlation columns: {missing}")
    controls: FloatArray | None = (
        data.loc[:, list(covariates)].to_numpy(dtype=np.float64) if covariates else None
    )
    return partial_spearman_arrays(
        data[x].to_numpy(dtype=np.float64),
        data[y].to_numpy(dtype=np.float64),
        controls,
    )


def cluster_bootstrap_partial_spearman(
    data: pd.DataFrame,
    x: str,
    y: str,
    covariates: Sequence[str] = (),
    *,
    cluster_col: str = "cell_id",
    strata_col: str | None = None,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> PartialCorrelationResult:
    """Partial Spearman estimate with a cluster-bootstrap percentile CI."""

    estimate = partial_spearman(data, x, y, covariates)

    def statistic(sample: pd.DataFrame) -> float:
        try:
            return partial_spearman(sample, x, y, covariates).coefficient
        except (ValueError, np.linalg.LinAlgError):
            return float("nan")

    interval: BootstrapCI = cluster_bootstrap_ci(
        data,
        statistic,
        cluster_col=cluster_col,
        strata_col=strata_col,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
    )
    return replace(
        estimate,
        lower=interval.lower,
        upper=interval.upper,
        standard_error=interval.standard_error,
        bootstrap_replicates=interval.replicates,
    )


def partial_spearman_by_stratum(
    data: pd.DataFrame,
    x: str,
    y: str,
    covariates: Sequence[str] = (),
    *,
    stratum_col: str = "stratum",
    cluster_col: str = "cell_id",
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[object, PartialCorrelationResult]:
    """Run the preregistered E1 analysis separately in each stratum."""

    if stratum_col not in data:
        raise KeyError(f"missing stratum column: {stratum_col}")
    output: dict[object, PartialCorrelationResult] = {}
    for index, (stratum, frame) in enumerate(data.groupby(stratum_col, sort=True, observed=True)):
        output[stratum] = cluster_bootstrap_partial_spearman(
            frame,
            x,
            y,
            covariates,
            cluster_col=cluster_col,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed + index,
        )
    return output


def benjamini_hochberg(pvalues: Sequence[float] | FloatArray) -> FloatArray:
    """Benjamini-Hochberg adjusted p-values, preserving NaN positions."""

    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("pvalues must be one-dimensional")
    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    if np.any((finite < 0.0) | (finite > 1.0)):
        raise ValueError("finite p-values must lie in [0, 1]")
    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    if finite.size == 0:
        return adjusted
    order = np.argsort(finite, kind="stable")
    ordered = finite[order]
    ranks = np.arange(1, finite.size + 1, dtype=np.float64)
    ordered_adjusted = ordered * finite.size / ranks
    ordered_adjusted = np.minimum.accumulate(ordered_adjusted[::-1])[::-1]
    restored = np.empty_like(ordered_adjusted)
    restored[order] = np.clip(ordered_adjusted, 0.0, 1.0)
    adjusted[finite_mask] = restored
    return adjusted


def attach_bh_qvalues(
    results: Sequence[PartialCorrelationResult],
) -> list[PartialCorrelationResult]:
    """Return copies of correlation results with BH q-values attached."""

    qvalues = benjamini_hochberg([result.pvalue for result in results])
    return [
        replace(result, qvalue=float(qvalue))
        for result, qvalue in zip(results, qvalues, strict=True)
    ]


__all__ = [
    "PartialCorrelationResult",
    "attach_bh_qvalues",
    "benjamini_hochberg",
    "cluster_bootstrap_partial_spearman",
    "partial_spearman",
    "partial_spearman_arrays",
    "partial_spearman_by_stratum",
]
