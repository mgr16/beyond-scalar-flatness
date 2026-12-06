from __future__ import annotations

import numpy as np
import pandas as pd

from src.statistics.bootstrap import cluster_bootstrap_ci, cluster_bootstrap_indices
from src.statistics.mixed_models import fit_mixedlm
from src.statistics.nested_cv import compare_sigma_grid, incremental_delta_tau
from src.statistics.partial_corr import benjamini_hochberg, partial_spearman
from src.statistics.permutation import (
    permutation_test_partial_spearman,
    permute_cluster_blocks_within_strata,
    permute_columns_within_strata,
)
from src.statistics.reliability import (
    apply_reliability_gate,
    attenuation_corrected_spearman,
    icc_2_1,
    simex_partial_spearman,
)


def _clustered_signal(seed: int = 7, n_groups: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), 3)
    n_obs = groups.size
    control = rng.normal(size=n_obs)
    feature = rng.normal(size=n_obs)
    outcome = 0.8 * control + 1.2 * feature + rng.normal(scale=0.45, size=n_obs)
    return pd.DataFrame(
        {
            "control": control,
            "feature": feature,
            "outcome": outcome,
            "cell_id": groups,
            "stratum": np.where(groups < n_groups // 2, "a", "b"),
        }
    )


def test_cluster_bootstrap_resamples_whole_cells_and_has_nominal_small_sim_coverage() -> None:
    groups = np.repeat(np.arange(8), 3)
    for indices in cluster_bootstrap_indices(groups, n_bootstrap=20, seed=3):
        counts = np.bincount(indices, minlength=groups.size).reshape(-1, 3)
        assert np.all(counts == counts[:, :1])

    rng = np.random.default_rng(19)
    covered = 0
    for simulation in range(24):
        cluster_effect = rng.normal(size=20)
        data = pd.DataFrame(
            {
                "value": np.repeat(cluster_effect, 3) + rng.normal(scale=0.3, size=60),
                "cell": np.repeat(np.arange(20), 3),
            }
        )
        interval = cluster_bootstrap_ci(
            data,
            lambda frame: float(frame["value"].mean()),
            cluster_col="cell",
            n_bootstrap=120,
            seed=simulation,
        )
        covered += int(interval.lower <= 0.0 <= interval.upper)
    assert covered / 24 >= 0.75


def test_partial_spearman_recovers_incremental_effect_and_bh_is_monotone() -> None:
    data = _clustered_signal()
    result = partial_spearman(data, "feature", "outcome", ["control"])
    assert result.rho > 0.75
    assert result.pvalue < 1e-10
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adjusted[:3], [0.03, 0.04, 0.04])
    assert np.isnan(adjusted[3])


def test_nested_group_cv_recovers_signal_adapts_folds_and_permutation_is_null() -> None:
    data = _clustered_signal(n_groups=18)
    result = incremental_delta_tau(
        data,
        ["control"],
        ["feature"],
        outcome="outcome",
        n_outer_splits=10,
        n_inner_splits=5,
        n_bootstrap=80,
        seed=11,
    )
    assert result.delta_tau > 0.25
    assert result.outer_splits == 10
    assert all(set(fold.train_groups).isdisjoint(fold.test_groups) for fold in result.folds)

    permuted = permute_columns_within_strata(
        data,
        ["feature"],
        strata="stratum",
        seed=91,
    )
    null_result = incremental_delta_tau(
        permuted,
        ["control"],
        ["feature"],
        outcome="outcome",
        n_outer_splits=5,
        n_inner_splits=3,
        n_bootstrap=0,
        seed=11,
    )
    assert abs(null_result.delta_tau) < 0.15

    small = data[data["cell_id"] < 4]
    adaptive = incremental_delta_tau(
        small,
        ["control"],
        ["feature"],
        outcome="outcome",
        n_bootstrap=0,
    )
    assert adaptive.outer_splits == 4
    assert adaptive.inner_splits == (3, 3, 3, 3)


def test_cluster_block_permutation_preserves_seed_blocks_and_is_deterministic() -> None:
    data = pd.DataFrame(
        {
            "stratum": np.repeat(["a", "b"], 8),
            "cell_id": np.repeat(["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"], 2),
            "seed": np.tile([0, 1], 8),
            "feature": [cluster * 10 + seed for cluster in range(8) for seed in (0, 1)],
        }
    )
    first = permute_cluster_blocks_within_strata(
        data,
        ["feature"],
        cluster_col="cell_id",
        strata="stratum",
        within_cluster_order="seed",
        seed=17,
    )
    second = permute_cluster_blocks_within_strata(
        data,
        ["feature"],
        cluster_col="cell_id",
        strata="stratum",
        within_cluster_order="seed",
        seed=17,
    )
    pd.testing.assert_frame_equal(first, second)
    for stratum, frame in first.groupby("stratum"):
        allowed_source_clusters = {0, 1, 2, 3} if stratum == "a" else {4, 5, 6, 7}
        for _, cell in frame.groupby("cell_id"):
            source_clusters = (cell["feature"].to_numpy(dtype=int) // 10).tolist()
            source_seeds = (cell["feature"].to_numpy(dtype=int) % 10).tolist()
            assert len(set(source_clusters)) == 1
            assert source_clusters[0] in allowed_source_clusters
            assert source_seeds == cell["seed"].tolist()


def test_partial_spearman_cluster_permutation_has_fixed_b_and_seed() -> None:
    data = _clustered_signal(n_groups=12)
    data["seed"] = data.groupby("cell_id").cumcount()
    first = permutation_test_partial_spearman(
        data,
        "feature",
        "outcome",
        ["control"],
        strata="stratum",
        cluster_col="cell_id",
        within_cluster_order="seed",
        n_permutations=31,
        seed=123,
    )
    second = permutation_test_partial_spearman(
        data,
        "feature",
        "outcome",
        ["control"],
        strata="stratum",
        cluster_col="cell_id",
        within_cluster_order="seed",
        n_permutations=31,
        seed=123,
    )
    assert first.n_permutations == 31
    assert first.pvalue == second.pvalue
    np.testing.assert_array_equal(first.null_distribution, second.null_distribution)


def test_gbm_sensitivity_runs_with_depth_bounded_at_three() -> None:
    data = _clustered_signal(n_groups=12)
    result = incremental_delta_tau(
        data,
        ["control"],
        ["feature"],
        outcome="outcome",
        model="gbm",
        n_outer_splits=3,
        n_inner_splits=2,
        n_bootstrap=0,
        seed=2,
    )
    assert result.tau_full > result.tau_base


def test_p3_selects_sigma_only_on_inner_group_folds() -> None:
    rng = np.random.default_rng(32)
    groups = np.repeat(np.arange(18), 3)
    n_obs = groups.size
    control = rng.normal(size=n_obs)
    useful_scale = rng.normal(size=n_obs)
    data = pd.DataFrame(
        {
            "cell_id": groups,
            "control": control,
            "sigma_001": rng.normal(size=n_obs),
            "sigma_003": useful_scale,
            "sigma_01": rng.normal(size=n_obs),
            "grid_summary": 0.5 * useful_scale + rng.normal(scale=0.2, size=n_obs),
            "outcome": 0.2 * control + 2.0 * useful_scale + rng.normal(scale=0.05, size=n_obs),
        }
    )
    kwargs = {
        "base_cols": ["control"],
        "sigma_feature_sets": {
            0.01: ["sigma_001"],
            0.03: ["sigma_003"],
            0.1: ["sigma_01"],
        },
        "grid_only_cols": ["grid_summary"],
        "outcome": "outcome",
        "n_outer_splits": 6,
        "n_inner_splits": 3,
        "n_bootstrap": 0,
        "seed": 44,
    }
    result = compare_sigma_grid(data, **kwargs)
    assert result.selected_sigmas == (0.03,) * result.outer_splits
    assert np.isfinite(result.delta_tau)
    assert all(set(fold.train_groups).isdisjoint(fold.test_groups) for fold in result.folds)

    # Changing only the first outer test outcome cannot affect the scale chosen
    # for that fold; the selector never receives those rows.
    first_test_groups = set(result.folds[0].test_groups)
    perturbed = data.copy()
    held_out = perturbed["cell_id"].isin(first_test_groups)
    perturbed.loc[held_out, "outcome"] = 1_000.0 * perturbed.loc[held_out, "sigma_001"].to_numpy(
        dtype=float
    )
    rerun = compare_sigma_grid(perturbed, **kwargs)
    assert rerun.selected_sigmas[0] == result.selected_sigmas[0]


def test_icc_gate_attenuation_and_simex_are_outcome_blind_components() -> None:
    rng = np.random.default_rng(4)
    target = rng.normal(size=40)
    measurements = target[:, None] + rng.normal(scale=0.08, size=(40, 3))
    reliability = icc_2_1(measurements, n_bootstrap=80, seed=4)
    assert reliability.icc > 0.95
    assert reliability.ci is not None
    assert attenuation_corrected_spearman(0.5, 0.81) == 0.5 / 0.9
    gate = apply_reliability_gate({"good": 0.92, "also_good": 0.91}, n_directions=64)
    assert gate.action == "pass"
    high_median_but_too_few_reliable = apply_reliability_gate(
        {"high_a": 0.99, "high_b": 0.98, "high_c": 0.97, "low": 0.10},
        n_directions=64,
    )
    assert high_median_but_too_few_reliable.median_icc >= 0.9
    assert high_median_but_too_few_reliable.proportion_at_least_0_8 == 0.75
    assert high_median_but_too_few_reliable.action == "increase_directions"
    increase = apply_reliability_gate({"a": 0.82, "b": 0.85}, n_directions=64)
    assert increase.action == "increase_directions"
    assert increase.recommended_directions == 128

    observed = target + rng.normal(scale=0.5, size=target.size)
    outcome = target + rng.normal(scale=0.3, size=target.size)
    simex = simex_partial_spearman(
        observed,
        outcome,
        reliability=0.75,
        n_simulations=30,
        seed=8,
    )
    assert simex.corrected >= simex.observed - 0.05


def test_clustered_gaussian_model_uses_one_coherent_gee_fit_for_beta_and_se() -> None:
    rng = np.random.default_rng(82)
    groups = np.repeat(np.arange(35), 4)
    n_obs = groups.size
    feature = rng.normal(size=n_obs)
    moderator = rng.normal(size=n_obs)
    random_intercept = rng.normal(scale=0.7, size=35)[groups]
    outcome = (
        0.8 * feature
        + 0.6 * moderator
        + 0.9 * feature * moderator
        + random_intercept
        + rng.normal(scale=0.35, size=n_obs)
    )
    data = pd.DataFrame(
        {
            "gap": outcome,
            "feature": feature,
            "moderator": moderator,
            "cell_id": groups,
            "stratum": "synthetic",
        }
    )
    result = fit_mixedlm(
        data,
        "gap",
        ["feature", "moderator"],
        interactions=[("feature", "moderator")],
    )
    assert result.converged
    assert result.params["feature"] > 0.4
    assert result.params["feature:moderator"] > 0.4
    assert np.isfinite(result.standard_errors).all()
    assert result.estimator == "gaussian_exchangeable_gee"
    assert result.covariance_type == "cluster_sandwich_robust"
    pd.testing.assert_series_equal(
        result.params,
        pd.Series(result.model_result.params, dtype=np.float64).reindex(result.params.index),
    )
    pd.testing.assert_series_equal(
        result.standard_errors,
        pd.Series(result.model_result.bse, dtype=np.float64).reindex(result.params.index),
    )
