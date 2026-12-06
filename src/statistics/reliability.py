"""Monte Carlo reliability, attenuation, and SIMEX sensitivity analyses."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.statistics.bootstrap import percentile_interval
from src.statistics.partial_corr import partial_spearman_arrays

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ICCResult:
    """Two-way random-effects, absolute-agreement ICC(2,1)."""

    coefficient: float
    n_targets: int
    n_raters: int
    mean_square_targets: float
    mean_square_raters: float
    mean_square_error: float
    lower: float | None = None
    upper: float | None = None
    standard_error: float | None = None
    bootstrap_replicates: FloatArray | None = None

    @property
    def icc(self) -> float:
        return self.coefficient

    @property
    def ci(self) -> tuple[float, float] | None:
        if self.lower is None or self.upper is None:
            return None
        return self.lower, self.upper


@dataclass(frozen=True)
class SIMEXResult:
    """Quadratic SIMEX extrapolation of a partial Spearman coefficient."""

    observed: float
    corrected: float
    reliability: float
    lambdas: FloatArray
    mean_estimates: FloatArray
    simulations: FloatArray
    polynomial_coefficients: FloatArray


ReliabilityAction = Literal[
    "pass",
    "increase_directions",
    "exclude_unreliable",
    "proceed_with_caution",
]


@dataclass(frozen=True)
class ReliabilityGateResult:
    """Outcome-independent application of the preregistered reliability gate."""

    median_icc: float
    proportion_at_least_0_8: float
    action: ReliabilityAction
    recommended_directions: int
    excluded_features: tuple[str, ...]


def _icc_matrix(
    values: pd.DataFrame | Sequence[Sequence[float]] | FloatArray,
    *,
    target_col: str | None,
    rater_col: str | None,
    value_col: str | None,
) -> FloatArray:
    if isinstance(values, pd.DataFrame) and any(
        column is not None for column in (target_col, rater_col, value_col)
    ):
        if target_col is None or rater_col is None or value_col is None:
            raise ValueError("target_col, rater_col, and value_col must be supplied together")
        missing = [
            column for column in (target_col, rater_col, value_col) if column not in values.columns
        ]
        if missing:
            raise KeyError(f"missing ICC columns: {missing}")
        if values.duplicated([target_col, rater_col]).any():
            raise ValueError("each target-rater pair must occur exactly once")
        matrix = values.pivot(index=target_col, columns=rater_col, values=value_col).to_numpy(
            dtype=np.float64
        )
    elif isinstance(values, pd.DataFrame):
        matrix = values.to_numpy(dtype=np.float64)
    else:
        matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise ValueError("ICC requires a complete matrix with at least two targets and raters")
    if not np.isfinite(matrix).all():
        raise ValueError("ICC(2,1) requires a balanced matrix without missing values")
    return np.asarray(matrix, dtype=np.float64)


def _icc_from_matrix(matrix: FloatArray) -> ICCResult:
    n_targets, n_raters = matrix.shape
    grand_mean = float(matrix.mean())
    target_means = matrix.mean(axis=1)
    rater_means = matrix.mean(axis=0)
    ss_targets = n_raters * float(np.sum((target_means - grand_mean) ** 2))
    ss_raters = n_targets * float(np.sum((rater_means - grand_mean) ** 2))
    residuals = matrix - target_means[:, None] - rater_means[None, :] + grand_mean
    ss_error = float(np.sum(residuals**2))
    ms_targets = ss_targets / (n_targets - 1)
    ms_raters = ss_raters / (n_raters - 1)
    ms_error = ss_error / ((n_targets - 1) * (n_raters - 1))
    denominator = (
        ms_targets + (n_raters - 1) * ms_error + n_raters * (ms_raters - ms_error) / n_targets
    )
    coefficient = (ms_targets - ms_error) / denominator if denominator != 0.0 else float("nan")
    return ICCResult(
        coefficient=float(coefficient),
        n_targets=n_targets,
        n_raters=n_raters,
        mean_square_targets=float(ms_targets),
        mean_square_raters=float(ms_raters),
        mean_square_error=float(ms_error),
    )


def icc_2_1(
    values: pd.DataFrame | Sequence[Sequence[float]] | FloatArray,
    *,
    target_col: str | None = None,
    rater_col: str | None = None,
    value_col: str | None = None,
    n_bootstrap: int = 0,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> ICCResult:
    """Estimate ICC(2,1), optionally bootstrapping independent targets."""

    matrix = _icc_matrix(
        values,
        target_col=target_col,
        rater_col=rater_col,
        value_col=value_col,
    )
    result = _icc_from_matrix(matrix)
    if not n_bootstrap:
        return result
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be zero or at least two")
    rng = np.random.default_rng(seed)
    replicates = np.asarray(
        [
            _icc_from_matrix(
                matrix[rng.integers(0, matrix.shape[0], size=matrix.shape[0])]
            ).coefficient
            for _ in range(n_bootstrap)
        ],
        dtype=np.float64,
    )
    finite = replicates[np.isfinite(replicates)]
    lower, upper = percentile_interval(finite, confidence_level=confidence_level)
    return ICCResult(
        coefficient=result.coefficient,
        n_targets=result.n_targets,
        n_raters=result.n_raters,
        mean_square_targets=result.mean_square_targets,
        mean_square_raters=result.mean_square_raters,
        mean_square_error=result.mean_square_error,
        lower=lower,
        upper=upper,
        standard_error=float(np.std(finite, ddof=1)),
        bootstrap_replicates=finite,
    )


def icc_by_feature(
    data: pd.DataFrame,
    *,
    feature_col: str,
    target_col: str,
    rater_col: str,
    value_col: str,
    n_bootstrap: int = 0,
    seed: int = 0,
) -> dict[object, ICCResult]:
    """Estimate a separate ICC(2,1) for every feature in long-format data."""

    if feature_col not in data:
        raise KeyError(f"missing feature column: {feature_col}")
    output: dict[object, ICCResult] = {}
    for index, (feature, frame) in enumerate(data.groupby(feature_col, sort=True, observed=True)):
        output[feature] = icc_2_1(
            frame,
            target_col=target_col,
            rater_col=rater_col,
            value_col=value_col,
            n_bootstrap=n_bootstrap,
            seed=seed + index,
        )
    return output


def direction_bootstrap_standard_error(
    values: Sequence[Sequence[float]] | FloatArray,
    *,
    statistic: Callable[[FloatArray], FloatArray] | None = None,
    n_bootstrap: int = 2_000,
    seed: int = 0,
) -> FloatArray:
    """Bootstrap direction rows jointly and return feature-wise Monte Carlo SEs."""

    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or not np.isfinite(matrix).all():
        raise ValueError("values must be a finite directions-by-features matrix")
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be at least two")
    summarize = statistic if statistic is not None else lambda sample: sample.mean(axis=0)
    rng = np.random.default_rng(seed)
    replicates = np.stack(
        [
            np.asarray(
                summarize(matrix[rng.integers(0, matrix.shape[0], size=matrix.shape[0])]),
                dtype=np.float64,
            ).reshape(-1)
            for _ in range(n_bootstrap)
        ]
    )
    return np.asarray(np.std(replicates, axis=0, ddof=1), dtype=np.float64)


def attenuation_corrected_spearman(rho_observed: float, reliability: float) -> float:
    """Apply the preregistered one-variable correction ``rho/sqrt(rel)``."""

    if not 0.0 < reliability <= 1.0:
        raise ValueError("reliability must lie in (0, 1]")
    return float(np.clip(rho_observed / np.sqrt(reliability), -1.0, 1.0))


def simex_partial_spearman(
    feature: Sequence[float] | FloatArray,
    outcome: Sequence[float] | FloatArray,
    covariates: Sequence[Sequence[float]] | FloatArray | None = None,
    *,
    reliability: float,
    lambdas: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    n_simulations: int = 200,
    seed: int = 0,
) -> SIMEXResult:
    """SIMEX sensitivity analysis for measurement error in one feature."""

    if not 0.0 < reliability <= 1.0:
        raise ValueError("reliability must lie in (0, 1]")
    if n_simulations < 1:
        raise ValueError("n_simulations must be positive")
    lambda_values = np.asarray(lambdas, dtype=np.float64)
    if lambda_values.ndim != 1 or lambda_values.size < 2 or np.any(lambda_values <= 0.0):
        raise ValueError("lambdas must contain at least two positive values")
    x = np.asarray(feature, dtype=np.float64).reshape(-1)
    y = np.asarray(outcome, dtype=np.float64).reshape(-1)
    controls = None if covariates is None else np.asarray(covariates, dtype=np.float64)
    observed = partial_spearman_arrays(x, y, controls).coefficient
    if not np.isfinite(observed):
        raise ValueError("the observed partial Spearman coefficient is not finite")
    variance = float(np.var(x, ddof=1))
    error_sd = float(np.sqrt(max((1.0 - reliability) * variance, 0.0)))
    rng = np.random.default_rng(seed)
    simulations = np.empty((lambda_values.size, n_simulations), dtype=np.float64)
    for lambda_index, lambda_value in enumerate(lambda_values):
        for simulation in range(n_simulations):
            contaminated = x + rng.normal(0.0, np.sqrt(lambda_value) * error_sd, size=x.size)
            simulations[lambda_index, simulation] = partial_spearman_arrays(
                contaminated, y, controls
            ).coefficient
    means = np.nanmean(simulations, axis=1)
    fit_lambdas = np.concatenate([[0.0], lambda_values])
    fit_estimates = np.concatenate([[observed], means])
    degree = min(2, fit_lambdas.size - 1)
    coefficients = np.asarray(np.polyfit(fit_lambdas, fit_estimates, deg=degree), dtype=np.float64)
    corrected = float(np.clip(np.polyval(coefficients, -1.0), -1.0, 1.0))
    return SIMEXResult(
        observed=float(observed),
        corrected=corrected,
        reliability=reliability,
        lambdas=lambda_values,
        mean_estimates=np.asarray(means, dtype=np.float64),
        simulations=simulations,
        polynomial_coefficients=coefficients,
    )


def apply_reliability_gate(
    reliabilities: Mapping[str, float],
    *,
    n_directions: int = 64,
) -> ReliabilityGateResult:
    """Apply the frozen reliability rule without consulting any outcomes."""

    if not reliabilities:
        raise ValueError("reliabilities must not be empty")
    names = tuple(reliabilities)
    values = np.asarray([reliabilities[name] for name in names], dtype=np.float64)
    if np.any(~np.isfinite(values)):
        raise ValueError("all reliability estimates must be finite")
    median = float(np.median(values))
    proportion = float(np.mean(values >= 0.8))
    excluded = tuple(name for name, value in zip(names, values, strict=True) if value < 0.7)
    if median >= 0.9 and proportion >= 0.8:
        action: ReliabilityAction = "pass"
        recommended = n_directions
        excluded = ()
    elif n_directions < 128:
        action = "increase_directions"
        recommended = 128
        excluded = ()
    elif excluded:
        action = "exclude_unreliable"
        recommended = n_directions
    else:
        action = "proceed_with_caution"
        recommended = n_directions
    return ReliabilityGateResult(
        median_icc=median,
        proportion_at_least_0_8=proportion,
        action=action,
        recommended_directions=recommended,
        excluded_features=excluded,
    )


__all__ = [
    "ICCResult",
    "ReliabilityAction",
    "ReliabilityGateResult",
    "SIMEXResult",
    "apply_reliability_gate",
    "attenuation_corrected_spearman",
    "direction_bootstrap_standard_error",
    "icc_2_1",
    "icc_by_feature",
    "simex_partial_spearman",
]
