"""Within-stratum permutation tests for signatures and incremental prediction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.statistics.nested_cv import DeltaTauResult, ModelKind, incremental_delta_tau
from src.statistics.partial_corr import partial_spearman

FloatArray = npt.NDArray[np.float64]
Alternative = Literal["two-sided", "greater", "less"]


@dataclass(frozen=True)
class PermutationTestResult:
    """Observed statistic, empirical null distribution, and valid randomization p-value."""

    statistic: float
    pvalue: float
    null_distribution: FloatArray
    alternative: Alternative
    n_permutations: int

    @property
    def p_value(self) -> float:
        return self.pvalue


@dataclass(frozen=True)
class DeltaTauPermutationResult(PermutationTestResult):
    """Permutation result retaining the fitted observed nested-CV comparison."""

    observed: DeltaTauResult


def _strata_columns(strata: str | Sequence[str]) -> list[str]:
    return [strata] if isinstance(strata, str) else list(strata)


def permute_columns_within_strata(
    data: pd.DataFrame,
    columns: Sequence[str],
    *,
    strata: str | Sequence[str] = "stratum",
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Apply one common row permutation to all selected columns per stratum.

    A common permutation preserves the joint multiscale signature while
    breaking its pairing with the run outcome and baselines.
    """

    selected = list(dict.fromkeys(columns))
    strata_columns = _strata_columns(strata)
    required = [*selected, *strata_columns]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(f"missing permutation columns: {missing}")
    if not selected:
        raise ValueError("columns must not be empty")
    if rng is not None and seed is not None:
        raise ValueError("pass either seed or rng, not both")
    generator = rng if rng is not None else np.random.default_rng(seed)
    output = data.copy()
    selected_positions = [output.columns.get_loc(column) for column in selected]
    grouper: str | list[str] = strata_columns[0] if len(strata_columns) == 1 else strata_columns
    for positions in data.groupby(grouper, sort=False, dropna=False).indices.values():
        row_positions = np.asarray(positions, dtype=np.intp)
        source_positions = generator.permutation(row_positions)
        output.iloc[row_positions, selected_positions] = data.iloc[
            source_positions, selected_positions
        ].to_numpy()
    return output


def permute_cluster_blocks_within_strata(
    data: pd.DataFrame,
    columns: Sequence[str],
    *,
    cluster_col: str = "cell_id",
    strata: str | Sequence[str] = "stratum",
    within_cluster_order: str | Sequence[str] | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Permute complete feature blocks between exchangeable cells.

    Cells are shuffled only inside a stratum, and all rows belonging to a cell
    move together.  This preserves the within-cell dependence induced by
    repeated training seeds.  If ``within_cluster_order`` is supplied (the
    pilot uses ``seed``), rows are matched by those keys across source and
    destination cells.  Unequal-sized cells are exchangeable only with cells
    of the same size.
    """

    selected = list(dict.fromkeys(columns))
    strata_columns = _strata_columns(strata)
    if within_cluster_order is None:
        order_columns: list[str] = []
    elif isinstance(within_cluster_order, str):
        order_columns = [within_cluster_order]
    else:
        order_columns = list(within_cluster_order)
    required = [*selected, cluster_col, *strata_columns, *order_columns]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(f"missing cluster-permutation columns: {missing}")
    if not selected:
        raise ValueError("columns must not be empty")
    if data[cluster_col].isna().any():
        raise ValueError("cluster_col must not contain missing values")
    if rng is not None and seed is not None:
        raise ValueError("pass either seed or rng, not both")
    generator = rng if rng is not None else np.random.default_rng(seed)
    output = data.copy()
    selected_positions = [output.columns.get_loc(column) for column in selected]
    grouper: str | list[str] = strata_columns[0] if len(strata_columns) == 1 else strata_columns

    def ordered_positions(positions: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
        if not order_columns:
            return positions
        ordering = data.iloc[positions].loc[:, order_columns].copy()
        ordering["__row_position"] = positions
        ordered = ordering.sort_values(order_columns, kind="stable")
        return np.asarray(ordered["__row_position"], dtype=np.intp)

    for stratum_positions in data.groupby(grouper, sort=True, dropna=False).indices.values():
        positions = np.asarray(stratum_positions, dtype=np.intp)
        clusters = data.iloc[positions][cluster_col].to_numpy(dtype=object)
        blocks = [positions[clusters == cluster] for cluster in pd.unique(clusters)]
        blocks_by_size: dict[int, list[npt.NDArray[np.intp]]] = {}
        for block in blocks:
            blocks_by_size.setdefault(int(block.size), []).append(block)
        for same_size_blocks in blocks_by_size.values():
            source_order = generator.permutation(len(same_size_blocks))
            for target_block, source_index in zip(same_size_blocks, source_order, strict=True):
                source_block = same_size_blocks[int(source_index)]
                target_rows = ordered_positions(target_block)
                source_rows = ordered_positions(source_block)
                if order_columns:
                    target_keys = (
                        data.iloc[target_rows].loc[:, order_columns].to_numpy(dtype=object)
                    )
                    source_keys = (
                        data.iloc[source_rows].loc[:, order_columns].to_numpy(dtype=object)
                    )
                    if not np.array_equal(target_keys, source_keys):
                        raise ValueError(
                            "within_cluster_order keys must match across exchangeable cells"
                        )
                output.iloc[target_rows, selected_positions] = data.iloc[
                    source_rows, selected_positions
                ].to_numpy()
    return output


def empirical_pvalue(
    observed: float,
    null_distribution: Sequence[float] | FloatArray,
    *,
    alternative: Alternative = "two-sided",
) -> float:
    """Compute a plus-one corrected randomization p-value."""

    null = np.asarray(null_distribution, dtype=np.float64)
    null = null[np.isfinite(null)]
    if null.size == 0 or not np.isfinite(observed):
        raise ValueError("observed and at least one null statistic must be finite")
    if alternative == "two-sided":
        exceedances = int(np.count_nonzero(np.abs(null) >= abs(observed)))
    elif alternative == "greater":
        exceedances = int(np.count_nonzero(null >= observed))
    elif alternative == "less":
        exceedances = int(np.count_nonzero(null <= observed))
    else:
        raise ValueError(f"unsupported alternative: {alternative}")
    return float((exceedances + 1) / (null.size + 1))


def permutation_test(
    data: pd.DataFrame,
    columns: Sequence[str],
    statistic: Callable[[pd.DataFrame], float],
    *,
    strata: str | Sequence[str] = "stratum",
    n_permutations: int = 1_000,
    alternative: Alternative = "two-sided",
    seed: int = 0,
) -> PermutationTestResult:
    """Generic within-stratum signature permutation test."""

    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    observed = float(statistic(data))
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=np.float64)
    for index in range(n_permutations):
        permuted = permute_columns_within_strata(data, columns, strata=strata, rng=rng)
        null[index] = float(statistic(permuted))
    finite = null[np.isfinite(null)]
    return PermutationTestResult(
        statistic=observed,
        pvalue=empirical_pvalue(observed, finite, alternative=alternative),
        null_distribution=finite,
        alternative=alternative,
        n_permutations=int(finite.size),
    )


def permutation_test_partial_spearman(
    data: pd.DataFrame,
    feature: str,
    outcome: str,
    covariates: Sequence[str] = (),
    *,
    strata: str | Sequence[str] = "stratum",
    cluster_col: str | None = None,
    within_cluster_order: str | Sequence[str] | None = None,
    signature_columns: Sequence[str] | None = None,
    n_permutations: int = 1_000,
    alternative: Alternative = "two-sided",
    seed: int = 0,
) -> PermutationTestResult:
    """Permutation test for a named E1 partial Spearman endpoint.

    Passing ``cluster_col`` activates the confirmatory block randomization:
    complete signature blocks are shuffled between cells within each stratum.
    """

    columns = list(dict.fromkeys(signature_columns or (feature,)))
    if feature not in columns:
        raise ValueError("signature_columns must include the tested feature")
    if cluster_col is None:
        return permutation_test(
            data,
            columns,
            lambda frame: partial_spearman(frame, feature, outcome, covariates).coefficient,
            strata=strata,
            n_permutations=n_permutations,
            alternative=alternative,
            seed=seed,
        )
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    observed = partial_spearman(data, feature, outcome, covariates).coefficient
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=np.float64)
    for index in range(n_permutations):
        permuted = permute_cluster_blocks_within_strata(
            data,
            columns,
            cluster_col=cluster_col,
            strata=strata,
            within_cluster_order=within_cluster_order,
            rng=rng,
        )
        null[index] = partial_spearman(permuted, feature, outcome, covariates).coefficient
    finite = null[np.isfinite(null)]
    return PermutationTestResult(
        statistic=float(observed),
        pvalue=empirical_pvalue(observed, finite, alternative=alternative),
        null_distribution=finite,
        alternative=alternative,
        n_permutations=int(finite.size),
    )


def permutation_test_delta_tau(
    meta: pd.DataFrame,
    base_cols: Sequence[str],
    add_cols: Sequence[str],
    *,
    group_col: str = "cell_id",
    strata: str | Sequence[str] = "stratum",
    outcome: str = "gap_acc",
    model: ModelKind = "ridge",
    n_outer_splits: int = 10,
    n_inner_splits: int = 5,
    n_permutations: int = 1_000,
    alternative: Alternative = "greater",
    seed: int = 0,
) -> DeltaTauPermutationResult:
    """Refit nested CV after each within-stratum permutation of added features."""

    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    observed = incremental_delta_tau(
        meta,
        base_cols,
        add_cols,
        group_col=group_col,
        outcome=outcome,
        model=model,
        n_outer_splits=n_outer_splits,
        n_inner_splits=n_inner_splits,
        n_bootstrap=0,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 1)
    null = np.empty(n_permutations, dtype=np.float64)
    for index in range(n_permutations):
        permuted = permute_columns_within_strata(meta, add_cols, strata=strata, rng=rng)
        null[index] = incremental_delta_tau(
            permuted,
            base_cols,
            add_cols,
            group_col=group_col,
            outcome=outcome,
            model=model,
            n_outer_splits=n_outer_splits,
            n_inner_splits=n_inner_splits,
            n_bootstrap=0,
            seed=seed,
        ).delta_tau
    finite = null[np.isfinite(null)]
    return DeltaTauPermutationResult(
        statistic=observed.delta_tau,
        pvalue=empirical_pvalue(observed.delta_tau, finite, alternative=alternative),
        null_distribution=finite,
        alternative=alternative,
        n_permutations=int(finite.size),
        observed=observed,
    )


__all__ = [
    "Alternative",
    "DeltaTauPermutationResult",
    "PermutationTestResult",
    "empirical_pvalue",
    "permutation_test",
    "permutation_test_delta_tau",
    "permutation_test_partial_spearman",
    "permute_cluster_blocks_within_strata",
    "permute_columns_within_strata",
]
