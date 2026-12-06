"""Leakage-safe nested group cross-validation for incremental Kendall tau-b."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.statistics.bootstrap import (
    cluster_bootstrap_indices,
    inverse_variance_weights,
    percentile_interval,
)

FloatArray = npt.NDArray[np.float64]
ModelKind = Literal["ridge", "gbm"]


@dataclass(frozen=True)
class FoldAssignment:
    """Group membership of one outer fold, exposed for leakage audits."""

    train_groups: tuple[object, ...]
    test_groups: tuple[object, ...]


@dataclass(frozen=True)
class DeltaTauResult:
    """Out-of-fold base/full prediction comparison."""

    delta_tau: float
    tau_base: float
    tau_full: float
    lower: float | None
    upper: float | None
    standard_error: float | None
    bootstrap_replicates: FloatArray
    y_true: FloatArray
    predictions_base: FloatArray
    predictions_full: FloatArray
    groups: npt.NDArray[np.object_]
    fold_deltas: FloatArray
    folds: tuple[FoldAssignment, ...]
    n_obs: int
    n_groups: int
    outer_splits: int
    inner_splits: tuple[int, ...]
    model: ModelKind
    base_columns: tuple[str, ...]
    added_columns: tuple[str, ...]

    @property
    def estimate(self) -> float:
        """Alias used by generic reporting code."""

        return self.delta_tau

    @property
    def ci(self) -> tuple[float, float] | None:
        """Return the bootstrap interval when bootstrapping was enabled."""

        if self.lower is None or self.upper is None:
            return None
        return self.lower, self.upper


@dataclass(frozen=True)
class StratifiedDeltaTauResult:
    """Inverse-variance aggregation of stratum-specific delta tau estimates."""

    estimate: float
    lower: float | None
    upper: float | None
    standard_error: float | None
    weights: dict[object, float]
    by_stratum: dict[object, DeltaTauResult]
    bootstrap_replicates: FloatArray

    @property
    def delta_tau(self) -> float:
        return self.estimate


@dataclass(frozen=True)
class SigmaGridComparisonResult:
    """OOF comparison of the full sigma grid against inner-selected scale."""

    delta_tau: float
    tau_single_scale: float
    tau_full_grid: float
    lower: float | None
    upper: float | None
    standard_error: float | None
    bootstrap_replicates: FloatArray
    y_true: FloatArray
    predictions_single_scale: FloatArray
    predictions_full_grid: FloatArray
    groups: npt.NDArray[np.object_]
    selected_sigmas: tuple[float, ...]
    inner_candidate_scores: tuple[dict[float, float], ...]
    folds: tuple[FoldAssignment, ...]
    n_obs: int
    n_groups: int
    outer_splits: int
    inner_splits: tuple[int, ...]
    model: ModelKind
    base_columns: tuple[str, ...]
    sigma_columns: dict[float, tuple[str, ...]]
    grid_only_columns: tuple[str, ...]

    @property
    def estimate(self) -> float:
        """Alias used by endpoint reporting code."""

        return self.delta_tau

    @property
    def ci(self) -> tuple[float, float] | None:
        """Return the paired cluster-bootstrap interval when available."""

        if self.lower is None or self.upper is None:
            return None
        return self.lower, self.upper


def _safe_kendall_tau(y_true: FloatArray, prediction: FloatArray) -> float:
    if y_true.size < 2:
        return float("nan")
    result = stats.kendalltau(y_true, prediction, variant="b", nan_policy="omit")
    value = float(result.statistic)
    # An undefined tau (e.g. constant predictions) stays NaN: it is not evidence of zero
    # association and must not enter a delta as 0 (ESC-004, AMD-003).
    return value if np.isfinite(value) else float("nan")


def kendall_delta(
    y_true: Sequence[float] | FloatArray,
    predictions_base: Sequence[float] | FloatArray,
    predictions_full: Sequence[float] | FloatArray,
) -> tuple[float, float, float]:
    """Return ``(delta, tau_base, tau_full)`` using Kendall's tau-b.

    ``delta`` is NaN whenever either tau is undefined.
    """

    outcome = np.asarray(y_true, dtype=np.float64)
    base = np.asarray(predictions_base, dtype=np.float64)
    full = np.asarray(predictions_full, dtype=np.float64)
    if outcome.ndim != 1 or base.shape != outcome.shape or full.shape != outcome.shape:
        raise ValueError("outcome and both prediction arrays must have the same 1D shape")
    tau_base = _safe_kendall_tau(outcome, base)
    tau_full = _safe_kendall_tau(outcome, full)
    return tau_full - tau_base, tau_base, tau_full


def _adaptive_splits(requested: int, n_groups: int, *, allow_single: bool = False) -> int:
    if requested < 2:
        raise ValueError("requested group folds must be at least two")
    if n_groups < 2:
        return 1 if allow_single and n_groups == 1 else 0
    return min(requested, n_groups)


def _preprocessor(frame: pd.DataFrame, columns: Sequence[str]) -> ColumnTransformer:
    numeric = [column for column in columns if pd.api.types.is_numeric_dtype(frame[column])]
    categorical = [column for column in columns if column not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("at least one predictor column is required")
    return ColumnTransformer(transformers, remainder="drop")


def _estimator_pipeline(frame: pd.DataFrame, columns: Sequence[str], model: ModelKind) -> Pipeline:
    estimator: Ridge | GradientBoostingRegressor
    if model == "ridge":
        estimator = Ridge(alpha=1.0)
    elif model == "gbm":
        estimator = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=5,
            random_state=0,
        )
    else:
        raise ValueError(f"unsupported model: {model}")
    return Pipeline([("preprocess", _preprocessor(frame, columns)), ("model", estimator)])


def _parameter_grid(model: ModelKind) -> dict[str, list[float | int]]:
    if model == "ridge":
        return {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
    return {
        "model__max_depth": [1, 2, 3],
        "model__learning_rate": [0.03, 0.1],
    }


def _permuted_group_codes(groups: npt.NDArray[np.object_], seed: int) -> npt.NDArray[np.int64]:
    unique = pd.unique(groups)
    rng = np.random.default_rng(seed)
    codes = rng.permutation(len(unique))
    lookup = {group: int(code) for group, code in zip(unique, codes, strict=True)}
    return np.asarray([lookup[group] for group in groups], dtype=np.int64)


def _fit_predict_fold(
    frame: pd.DataFrame,
    columns: Sequence[str],
    outcome: str,
    groups: npt.NDArray[np.object_],
    train_indices: npt.NDArray[np.int64],
    test_indices: npt.NDArray[np.int64],
    *,
    model: ModelKind,
    requested_inner_splits: int,
    seed: int,
) -> tuple[FloatArray, int]:
    train = frame.iloc[train_indices]
    test = frame.iloc[test_indices]
    train_groups = groups[train_indices]
    n_train_groups = int(pd.unique(train_groups).size)
    inner_splits = _adaptive_splits(requested_inner_splits, n_train_groups, allow_single=True)
    pipeline = _estimator_pipeline(train, columns, model)
    if inner_splits >= 2:
        inner_codes = _permuted_group_codes(train_groups, seed)
        search = GridSearchCV(
            pipeline,
            _parameter_grid(model),
            scoring="neg_mean_squared_error",
            cv=GroupKFold(n_splits=inner_splits),
            refit=True,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(train.loc[:, list(columns)], train[outcome], groups=inner_codes)
        fitted = search.best_estimator_
    else:
        fitted = pipeline.fit(train.loc[:, list(columns)], train[outcome])
    prediction = np.asarray(fitted.predict(test.loc[:, list(columns)]), dtype=np.float64)
    return prediction, inner_splits


def _tuned_pipeline(
    train: pd.DataFrame,
    columns: Sequence[str],
    outcome: str,
    train_groups: npt.NDArray[np.object_],
    *,
    model: ModelKind,
    inner_splits: int,
    seed: int,
) -> tuple[Pipeline, float]:
    """Tune one candidate with group CV and refit it on the outer training set."""

    if inner_splits < 2:
        raise ValueError("inner scale selection requires at least two group folds")
    pipeline = _estimator_pipeline(train, columns, model)
    inner_codes = _permuted_group_codes(train_groups, seed)
    search = GridSearchCV(
        pipeline,
        _parameter_grid(model),
        scoring="neg_mean_squared_error",
        cv=GroupKFold(n_splits=inner_splits),
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(train.loc[:, list(columns)], train[outcome], groups=inner_codes)
    return cast(Pipeline, search.best_estimator_), float(search.best_score_)


def compare_sigma_grid(
    meta: pd.DataFrame,
    base_cols: Sequence[str],
    sigma_feature_sets: Mapping[float, Sequence[str]],
    *,
    grid_only_cols: Sequence[str] = (),
    group_col: str = "cell_id",
    outcome: str = "gap_acc",
    model: ModelKind = "ridge",
    n_outer_splits: int = 10,
    n_inner_splits: int = 5,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    strata_col: str | None = None,
    seed: int = 0,
) -> SigmaGridComparisonResult:
    """Estimate preregistered P3 without selecting sigma on an outer fold.

    For every outer group fold, each single-sigma candidate is tuned and
    scored using only inner group folds from the outer training partition.
    The best inner-CV candidate is then refit on that partition and evaluated
    on the untouched outer fold.  The full-grid predictor is tuned on the same
    inner partition.  ``grid_only_cols`` may contain summaries (for example,
    multiscale slopes) that by definition cannot be computed at one scale.
    """

    base_columns = tuple(dict.fromkeys(base_cols))
    if not base_columns:
        raise ValueError("base_cols must contain at least one predictor")
    normalized_sigma_columns: dict[float, tuple[str, ...]] = {}
    for raw_sigma, raw_columns in sigma_feature_sets.items():
        sigma = float(raw_sigma)
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma candidates must be finite and strictly positive")
        columns = tuple(
            column for column in dict.fromkeys(raw_columns) if column not in base_columns
        )
        if not columns:
            raise ValueError(f"sigma={sigma:g} has no scale-specific predictor columns")
        if sigma in normalized_sigma_columns:
            raise ValueError(f"duplicate normalized sigma candidate: {sigma:g}")
        normalized_sigma_columns[sigma] = columns
    normalized_sigma_columns = dict(sorted(normalized_sigma_columns.items()))
    if len(normalized_sigma_columns) < 2:
        raise ValueError("P3 requires at least two sigma candidates")
    grid_only_columns = tuple(
        column for column in dict.fromkeys(grid_only_cols) if column not in base_columns
    )
    all_scale_columns = tuple(
        dict.fromkeys(column for columns in normalized_sigma_columns.values() for column in columns)
    )
    full_grid_columns = tuple(
        dict.fromkeys((*base_columns, *all_scale_columns, *grid_only_columns))
    )
    required = [*full_grid_columns, group_col, outcome]
    if strata_col is not None:
        required.append(strata_col)
    missing = [column for column in required if column not in meta.columns]
    if missing:
        raise KeyError(f"missing P3 columns: {missing}")
    frame = meta.loc[meta[group_col].notna() & meta[outcome].notna(), required].reset_index(
        drop=True
    )
    if frame.empty:
        raise ValueError("no rows have a non-missing group and outcome")
    if not np.isfinite(frame[outcome].to_numpy(dtype=np.float64)).all():
        raise ValueError("outcome must contain only finite values")

    groups = frame[group_col].to_numpy(dtype=object)
    n_groups = int(pd.unique(groups).size)
    if n_groups < 3:
        raise ValueError("P3 requires at least three groups for inner-only scale selection")
    outer_splits = _adaptive_splits(n_outer_splits, n_groups)
    group_codes = _permuted_group_codes(groups, seed)
    splits = tuple(
        (train.astype(np.int64), test.astype(np.int64))
        for train, test in GroupKFold(n_splits=outer_splits).split(frame, groups=group_codes)
    )
    single_predictions = np.full(len(frame), np.nan, dtype=np.float64)
    grid_predictions = np.full(len(frame), np.nan, dtype=np.float64)
    selected_sigmas: list[float] = []
    candidate_scores: list[dict[float, float]] = []
    inner_used: list[int] = []
    assignments: list[FoldAssignment] = []
    for fold, (train_indices, test_indices) in enumerate(splits):
        train = frame.iloc[train_indices]
        test = frame.iloc[test_indices]
        train_groups = groups[train_indices]
        fold_inner_splits = _adaptive_splits(n_inner_splits, int(pd.unique(train_groups).size))
        if fold_inner_splits < 2:
            raise ValueError("an outer training fold has too few groups for scale selection")
        scores: dict[float, float] = {}
        fitted_candidates: dict[float, Pipeline] = {}
        fold_seed = seed + 10_000 + fold * 101
        for sigma, scale_columns in normalized_sigma_columns.items():
            candidate_columns = tuple(dict.fromkeys((*base_columns, *scale_columns)))
            fitted, score = _tuned_pipeline(
                train,
                candidate_columns,
                outcome,
                train_groups,
                model=model,
                inner_splits=fold_inner_splits,
                seed=fold_seed,
            )
            scores[sigma] = score
            fitted_candidates[sigma] = fitted
        selected_sigma = max(scores, key=lambda sigma: (scores[sigma], -sigma))
        selected = fitted_candidates[selected_sigma]
        single_columns = tuple(
            dict.fromkeys((*base_columns, *normalized_sigma_columns[selected_sigma]))
        )
        single_predictions[test_indices] = np.asarray(
            selected.predict(test.loc[:, list(single_columns)]), dtype=np.float64
        )
        fitted_grid, _ = _tuned_pipeline(
            train,
            full_grid_columns,
            outcome,
            train_groups,
            model=model,
            inner_splits=fold_inner_splits,
            seed=fold_seed,
        )
        grid_predictions[test_indices] = np.asarray(
            fitted_grid.predict(test.loc[:, list(full_grid_columns)]), dtype=np.float64
        )
        selected_sigmas.append(selected_sigma)
        candidate_scores.append(scores)
        inner_used.append(fold_inner_splits)
        assignments.append(
            FoldAssignment(
                train_groups=tuple(pd.unique(groups[train_indices]).tolist()),
                test_groups=tuple(pd.unique(groups[test_indices]).tolist()),
            )
        )
    if np.any(~np.isfinite(single_predictions)) or np.any(~np.isfinite(grid_predictions)):
        raise RuntimeError("P3 nested CV failed to predict every outer-fold row")

    y_true = frame[outcome].to_numpy(dtype=np.float64)
    delta, tau_single, tau_grid = kendall_delta(y_true, single_predictions, grid_predictions)
    if n_bootstrap:
        bootstrap_indices = cluster_bootstrap_indices(
            groups,
            n_bootstrap=n_bootstrap,
            seed=seed + 20_000,
            strata=frame[strata_col] if strata_col is not None else None,
        )
        replicates = np.asarray(
            [
                kendall_delta(
                    y_true[indices],
                    single_predictions[indices],
                    grid_predictions[indices],
                )[0]
                for indices in bootstrap_indices
            ],
            dtype=np.float64,
        )
        replicates = replicates[np.isfinite(replicates)]
        lower, upper = percentile_interval(replicates, confidence_level=confidence_level)
        standard_error: float | None = float(np.std(replicates, ddof=1))
    else:
        replicates = np.empty(0, dtype=np.float64)
        lower = None
        upper = None
        standard_error = None
    return SigmaGridComparisonResult(
        delta_tau=float(delta),
        tau_single_scale=float(tau_single),
        tau_full_grid=float(tau_grid),
        lower=lower,
        upper=upper,
        standard_error=standard_error,
        bootstrap_replicates=replicates,
        y_true=y_true,
        predictions_single_scale=single_predictions,
        predictions_full_grid=grid_predictions,
        groups=np.asarray(groups, dtype=object),
        selected_sigmas=tuple(selected_sigmas),
        inner_candidate_scores=tuple(candidate_scores),
        folds=tuple(assignments),
        n_obs=len(frame),
        n_groups=n_groups,
        outer_splits=outer_splits,
        inner_splits=tuple(inner_used),
        model=model,
        base_columns=base_columns,
        sigma_columns=normalized_sigma_columns,
        grid_only_columns=grid_only_columns,
    )


def _nested_predictions(
    frame: pd.DataFrame,
    columns: Sequence[str],
    outcome: str,
    group_col: str,
    *,
    model: ModelKind,
    n_outer_splits: int,
    n_inner_splits: int,
    seed: int,
    splits: Sequence[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]] | None = None,
) -> tuple[
    FloatArray,
    tuple[int, ...],
    tuple[FoldAssignment, ...],
    tuple[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]], ...],
]:
    groups = frame[group_col].to_numpy(dtype=object)
    n_groups = int(pd.unique(groups).size)
    outer_splits = _adaptive_splits(n_outer_splits, n_groups)
    if outer_splits < 2:
        raise ValueError("nested group CV requires at least two distinct groups")
    if splits is None:
        group_codes = _permuted_group_codes(groups, seed)
        generated = tuple(
            (train.astype(np.int64), test.astype(np.int64))
            for train, test in GroupKFold(n_splits=outer_splits).split(frame, groups=group_codes)
        )
    else:
        generated = tuple(splits)

    predictions = np.full(len(frame), np.nan, dtype=np.float64)
    inner_used: list[int] = []
    assignments: list[FoldAssignment] = []
    for fold, (train_indices, test_indices) in enumerate(generated):
        fold_prediction, fold_inner = _fit_predict_fold(
            frame,
            columns,
            outcome,
            groups,
            train_indices,
            test_indices,
            model=model,
            requested_inner_splits=n_inner_splits,
            seed=seed + fold + 1,
        )
        predictions[test_indices] = fold_prediction
        inner_used.append(fold_inner)
        assignments.append(
            FoldAssignment(
                train_groups=tuple(pd.unique(groups[train_indices]).tolist()),
                test_groups=tuple(pd.unique(groups[test_indices]).tolist()),
            )
        )
    if np.any(~np.isfinite(predictions)):
        raise RuntimeError("nested CV failed to produce a finite prediction for every row")
    return predictions, tuple(inner_used), tuple(assignments), generated


def incremental_delta_tau(
    meta: pd.DataFrame,
    base_cols: Sequence[str],
    add_cols: Sequence[str],
    *,
    group_col: str = "cell_id",
    outcome: str = "gap_acc",
    model: ModelKind = "ridge",
    n_outer_splits: int = 10,
    n_inner_splits: int = 5,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    strata_col: str | None = None,
    seed: int = 0,
) -> DeltaTauResult:
    """Compare base and augmented predictors using paired out-of-fold tau-b.

    The same outer folds are used for both models.  Inner and outer fold counts
    adapt to the number of available training groups; with a single group in
    an outer training set, tuning is skipped and the preregistered default
    hyperparameters are used.
    """

    base_columns = tuple(dict.fromkeys(base_cols))
    added_columns = tuple(
        column for column in dict.fromkeys(add_cols) if column not in base_columns
    )
    full_columns = (*base_columns, *added_columns)
    if not base_columns:
        raise ValueError("base_cols must contain at least one predictor")
    required = [*full_columns, group_col, outcome]
    if strata_col is not None:
        required.append(strata_col)
    missing = [column for column in required if column not in meta.columns]
    if missing:
        raise KeyError(f"missing nested-CV columns: {missing}")

    frame = meta.loc[meta[group_col].notna() & meta[outcome].notna(), required].reset_index(
        drop=True
    )
    if frame.empty:
        raise ValueError("no rows have a non-missing group and outcome")
    if not np.isfinite(frame[outcome].to_numpy(dtype=np.float64)).all():
        raise ValueError("outcome must contain only finite values")

    predictions_base, inner_used, assignments, splits = _nested_predictions(
        frame,
        base_columns,
        outcome,
        group_col,
        model=model,
        n_outer_splits=n_outer_splits,
        n_inner_splits=n_inner_splits,
        seed=seed,
    )
    if added_columns:
        predictions_full, _, _, _ = _nested_predictions(
            frame,
            full_columns,
            outcome,
            group_col,
            model=model,
            n_outer_splits=n_outer_splits,
            n_inner_splits=n_inner_splits,
            seed=seed,
            splits=splits,
        )
    else:
        predictions_full = predictions_base.copy()

    y_true = frame[outcome].to_numpy(dtype=np.float64)
    groups = frame[group_col].to_numpy(dtype=object)
    delta, tau_base, tau_full = kendall_delta(y_true, predictions_base, predictions_full)
    fold_deltas = np.asarray(
        [
            kendall_delta(y_true[test], predictions_base[test], predictions_full[test])[0]
            for _, test in splits
        ],
        dtype=np.float64,
    )

    if n_bootstrap:
        bootstrap_indices = cluster_bootstrap_indices(
            groups,
            n_bootstrap=n_bootstrap,
            seed=seed + 10_000,
            strata=frame[strata_col] if strata_col is not None else None,
        )
        replicates = np.asarray(
            [
                kendall_delta(
                    y_true[indices],
                    predictions_base[indices],
                    predictions_full[indices],
                )[0]
                for indices in bootstrap_indices
            ],
            dtype=np.float64,
        )
        replicates = replicates[np.isfinite(replicates)]
        lower, upper = percentile_interval(replicates, confidence_level=confidence_level)
        standard_error: float | None = float(np.std(replicates, ddof=1))
    else:
        replicates = np.empty(0, dtype=np.float64)
        lower = None
        upper = None
        standard_error = None

    return DeltaTauResult(
        delta_tau=float(delta),
        tau_base=float(tau_base),
        tau_full=float(tau_full),
        lower=lower,
        upper=upper,
        standard_error=standard_error,
        bootstrap_replicates=replicates,
        y_true=y_true,
        predictions_base=predictions_base,
        predictions_full=predictions_full,
        groups=np.asarray(groups, dtype=object),
        fold_deltas=fold_deltas,
        folds=assignments,
        n_obs=len(frame),
        n_groups=int(pd.unique(groups).size),
        outer_splits=len(splits),
        inner_splits=inner_used,
        model=model,
        base_columns=base_columns,
        added_columns=added_columns,
    )


def incremental_delta_tau_by_stratum(
    meta: pd.DataFrame,
    base_cols: Sequence[str],
    add_cols: Sequence[str],
    *,
    stratum_col: str = "stratum",
    group_col: str = "cell_id",
    outcome: str = "gap_acc",
    model: ModelKind = "ridge",
    n_outer_splits: int = 10,
    n_inner_splits: int = 5,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> StratifiedDeltaTauResult:
    """Estimate E2 per stratum and aggregate by inverse bootstrap variance."""

    if stratum_col not in meta:
        raise KeyError(f"missing stratum column: {stratum_col}")
    by_stratum: dict[object, DeltaTauResult] = {}
    for index, (stratum, frame) in enumerate(meta.groupby(stratum_col, sort=True, observed=True)):
        by_stratum[stratum] = incremental_delta_tau(
            frame,
            base_cols,
            add_cols,
            group_col=group_col,
            outcome=outcome,
            model=model,
            n_outer_splits=n_outer_splits,
            n_inner_splits=n_inner_splits,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed + index * 1_000,
        )
    return aggregate_inverse_variance(by_stratum, confidence_level=confidence_level)


def aggregate_inverse_variance(
    by_stratum: Mapping[Any, DeltaTauResult],
    *,
    confidence_level: float = 0.95,
) -> StratifiedDeltaTauResult:
    """Aggregate per-stratum delta tau by inverse bootstrap variance (E2 aggregate, G3 1b).

    The interval is the percentile interval of the weighted sum of paired bootstrap replicates.
    """

    if not by_stratum:
        raise ValueError("no strata are available")
    if any(result.standard_error is None for result in by_stratum.values()):
        raise ValueError("stratified aggregation requires n_bootstrap > 0")
    errors = [cast(float, result.standard_error) for result in by_stratum.values()]
    normalized = inverse_variance_weights(errors)
    estimates = np.asarray([result.delta_tau for result in by_stratum.values()], dtype=np.float64)
    estimate = float(np.dot(normalized, estimates))
    replicate_count = min(result.bootstrap_replicates.size for result in by_stratum.values())
    combined = np.zeros(replicate_count, dtype=np.float64)
    for weight, result in zip(normalized, by_stratum.values(), strict=True):
        combined += weight * result.bootstrap_replicates[:replicate_count]
    lower, upper = percentile_interval(combined, confidence_level=confidence_level)
    weights = {
        stratum: float(weight) for stratum, weight in zip(by_stratum, normalized, strict=True)
    }
    return StratifiedDeltaTauResult(
        estimate=estimate,
        lower=lower,
        upper=upper,
        standard_error=float(np.std(combined, ddof=1)),
        weights=weights,
        by_stratum=dict(by_stratum),
        bootstrap_replicates=combined,
    )


def incremental_chain(
    meta: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    *,
    group_col: str = "cell_id",
    outcome: str = "gap_acc",
    model: ModelKind = "ridge",
    n_outer_splits: int = 10,
    n_inner_splits: int = 5,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    strata_col: str | None = None,
    seed: int = 0,
) -> dict[str, DeltaTauResult]:
    """Evaluate consecutive stages of an explicitly supplied B0-to-J chain.

    ``feature_sets`` is ordered and every value is the *total* set of columns
    available at that stage.  Names such as ``B0`` or ``J`` are conventional,
    not interpreted by this helper.
    """

    stages = list(feature_sets.items())
    if len(stages) < 2:
        raise ValueError("feature_sets must contain at least two ordered stages")
    output: dict[str, DeltaTauResult] = {}
    for (base_name, base_columns), (full_name, full_columns) in pairwise(stages):
        additions = [column for column in full_columns if column not in base_columns]
        output[f"{base_name}->{full_name}"] = incremental_delta_tau(
            meta,
            base_columns,
            additions,
            group_col=group_col,
            outcome=outcome,
            model=model,
            n_outer_splits=n_outer_splits,
            n_inner_splits=n_inner_splits,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            strata_col=strata_col,
            seed=seed,
        )
    return output


__all__ = [
    "DeltaTauResult",
    "FoldAssignment",
    "ModelKind",
    "SigmaGridComparisonResult",
    "StratifiedDeltaTauResult",
    "aggregate_inverse_variance",
    "compare_sigma_grid",
    "incremental_chain",
    "incremental_delta_tau",
    "incremental_delta_tau_by_stratum",
    "kendall_delta",
]
