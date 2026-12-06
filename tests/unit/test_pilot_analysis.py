from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import analyze as analyze_script
from src.baselines import (
    BASELINE_B1_COLUMNS,
    BASELINE_B2_ADDITIONS,
    BASELINE_B3_ADDITIONS,
    FINITE_TRACE_COLUMN,
    FUNCTION_NORM_COLUMN,
)
from src.loss_profiles.features_v1 import load_feature_spec
from src.statistics.pilot_analysis import (
    AnalysisInputError,
    PilotAnalysisConfig,
    PowerReportEvidence,
    analyze_comparators,
    analyze_pilot_frame,
    analyze_two_factor_descriptive,
    build_feature_sets,
    comparator_feature_sets,
    pareto_contradiction_rate,
    render_gng1_report,
    summarize_cost,
    summarize_reliability,
    validate_pilot_meta,
    verify_power_report_precommit,
)


def _git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )


def test_power_guard_requires_unchanged_report_in_ancestor_before_meta_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(tmp_path, "init")
    (tmp_path / "README.md").write_text("test\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(
        tmp_path,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "base",
    )
    report = tmp_path / "artifacts/metrics/power_report.md"
    report.parent.mkdir(parents=True)
    reliability = tmp_path / "artifacts/metrics/reliability.parquet"
    reliability.write_bytes(b"outcome-blind ICC evidence")
    reliability_hash = hashlib.sha256(reliability.read_bytes()).hexdigest()
    marker = json.dumps(
        {
            "schema": "BSF_POWER_REPORT_V2",
            "status": "FINAL",
            "reliability_mode": "measured_artifact",
            "reliability_artifact": "artifacts/metrics/reliability.parquet",
            "reliability_artifact_sha256": reliability_hash,
            "reliability_lineage_sha256": "1" * 64,
            "reliability_by_stratum": {
                "fmnist-mlp": 0.91,
                "fmnist-cnn_small": 0.92,
            },
            "simulation_config_sha256": "2" * 64,
            "master_seed": 20260716,
            "analysis_id": "t15-power-v2",
            "derived_seed_count": 10,
            "derived_seeds_sha256": "3" * 64,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    report.write_text(
        f"<!-- BSF_POWER_REPORT_EVIDENCE {marker} -->\n"
        "At N=192, simulated power is 0.850 for Delta tau=0.05.\n",
        encoding="utf-8",
    )

    opened_meta = False

    def forbidden_meta_read(_: object) -> pd.DataFrame:
        nonlocal opened_meta
        opened_meta = True
        raise AssertionError("meta read crossed the T15 guard")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(analyze_script, "load_pilot_meta", forbidden_meta_read)
    with pytest.raises(AnalysisInputError, match="not contained in any commit"):
        analyze_script.main(["--phase", "pilot"])
    assert not opened_meta

    _git(tmp_path, "add", "-f", "artifacts/metrics/power_report.md")
    _git(
        tmp_path,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "preregister power",
    )
    evidence = verify_power_report_precommit(repository=tmp_path)
    assert evidence.pilot_power_at_mde == pytest.approx(0.85)
    assert evidence.adequate_for_mde is True

    report.write_text("modified after preregistration\n", encoding="utf-8")
    with pytest.raises(AnalysisInputError, match="differs from its committed"):
        verify_power_report_precommit(repository=tmp_path)


def _sigma_token(value: float) -> str:
    return format(value, ".12g").replace(".", "p")


def _synthetic_meta(seed: int = 71) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows_per_stratum = 18
    strata = np.repeat(["fmnist-mlp", "fmnist-cnn_small"], rows_per_stratum)
    within = np.tile(np.arange(rows_per_stratum), 2)
    cell = within // 3
    latent = rng.normal(size=strata.size)
    meta = pd.DataFrame(
        {
            "run_id": [f"pilot-{index:03d}" for index in range(strata.size)],
            "cell_id": [f"{stratum}-{group}" for stratum, group in zip(strata, cell, strict=True)],
            "stratum": strata,
            "meta_scope": "DEV",
            "experiment": "pilot",
            "population_role": "canonical",
            "optimizer": np.where(within % 2, "sgd", "adamw"),
            "lr": np.where(within % 2, 0.01, 0.001),
            "weight_decay": np.where(within % 3, 0.0005, 0.0),
            "batch_size": np.where(within % 2, 64, 256),
            "label_smoothing": np.where(within % 2, 0.0, 0.1),
            "augmentation": "none",
            "architecture": np.where(strata == "fmnist-mlp", "mlp", "cnn_small"),
            "dataset": "fmnist",
            "gap_acc": 0.20 + 0.07 * latent + rng.normal(scale=0.004, size=strata.size),
            "test_ece": 0.10 + 0.03 * latent + rng.normal(scale=0.003, size=strata.size),
            "profile_seconds": 90.0 + rng.uniform(-5.0, 5.0, strata.size),
            "training_seconds": 450.0 + rng.uniform(-20.0, 20.0, strata.size),
        }
    )
    all_baselines = (*BASELINE_B1_COLUMNS, *BASELINE_B2_ADDITIONS, *BASELINE_B3_ADDITIONS)
    for index, column in enumerate(dict.fromkeys(all_baselines)):
        values = rng.normal(loc=1.0 + index * 0.01, scale=0.15, size=strata.size)
        if column == "baseline_parameter_l2_norm":
            values = rng.uniform(1.0, 3.0, strata.size)
        elif column == "baseline_num_params":
            values = np.where(strata == "fmnist-mlp", 700_000.0, 500_000.0)
        elif column == "baseline_n_train":
            values = np.where(within % 2, 5_000.0, 50_000.0)
        elif column == "baseline_label_noise":
            values = np.where(within % 2, 0.0, 0.2)
        meta[column] = values

    spec = load_feature_spec()
    for sigma_index, sigma in enumerate(spec.families["B"]):
        token = _sigma_token(float(sigma))
        independent = rng.normal(size=strata.size)
        marginal = latent if sigma_index % 3 == 0 else independent
        meta[f"feature_marginal__b__sigma_{token}__delta_loss__q50"] = marginal + rng.normal(
            scale=0.04, size=strata.size
        )
        meta[f"feature_joint__b__sigma_{token}__si"] = latent + rng.normal(
            scale=0.03 + sigma_index * 0.005, size=strata.size
        )
        meta[f"feature_joint__b__sigma_{token}__pd"] = -latent + rng.normal(
            scale=0.04 + sigma_index * 0.005, size=strata.size
        )
    meta["feature_joint__b__strat__si_q"] = latent + rng.normal(scale=0.05, size=strata.size)
    meta["feature_joint__b__strat__pd_q"] = -latent + rng.normal(scale=0.05, size=strata.size)
    meta["feature_joint__b__strat__rho_jsd"] = rng.normal(size=strata.size)
    meta["sens__joint__b__strat__si_threshold"] = latent + rng.normal(scale=0.1, size=strata.size)
    meta["sens__joint__b__strat__si_threshold_support"] = np.where(within % 6 == 0, 0, 16)
    meta["sens__joint__b__strat__pd_threshold"] = -latent + rng.normal(scale=0.1, size=strata.size)
    meta["sens__joint__b__strat__pd_threshold_support"] = 16
    meta["feature_multiscale__b__auc_log_sigma__jsd"] = latent + rng.normal(
        scale=0.05, size=strata.size
    )
    return meta


def test_pilot_analysis_runs_full_chain_and_renders_all_numeric_gates() -> None:
    meta = _synthetic_meta()
    meta.loc[[17, 35], "population_role"] = "matched_loss"
    reliability = pd.DataFrame(
        {
            "stratum": ["fmnist-mlp", "fmnist-cnn_small"] * 2,
            "feature": [
                "feature_joint__b__sigma_0p03__si",
                "feature_joint__b__sigma_0p03__si",
                "feature_joint__b__strat__si_q",
                "feature_joint__b__strat__si_q",
            ],
            "icc": [0.96, 0.95, 0.99, 0.98],
            "n_directions": [64] * 4,
        }
    )
    controls = pd.DataFrame(
        {
            "control_type": ["exact_symmetry", "exact_symmetry"],
            "family": ["B", "B"],
            "feature": ["top-si", "top-pd"],
            "relative_drift": [0.10, 0.12],
            "is_top_feature": [True, True],
        }
    )
    power = PowerReportEvidence(Path("power_report.md"), "abc123", 0.90)
    result = analyze_pilot_frame(
        meta,
        reliability,
        controls,
        feature_spec=load_feature_spec(),
        power=power,
        config=PilotAnalysisConfig(
            n_bootstrap=0,
            outer_splits=2,
            inner_splits=2,
            models=("ridge",),
            n_permutations=31,
            n_simex=10,
            seed=9,
        ),
    )

    assert set(result.chain["transition"]) == {
        "B0->B1",
        "B1->B2",
        "B2->B3",
        "B3->M",
        "M->J",
    }
    assert set(result.p2["feature_kind"]) == {"SI", "PD"}
    assert set(result.p2["n_permutations"]) == {31}
    assert set(result.p2["variant"]) == {"named", "original_constants", "threshold_sensitivity"}
    estimated = result.p2.loc[result.p2["status"] == "estimated"]
    assert (estimated.groupby(["variant", "stratum"])["permutation_seed"].nunique() == 1).all()
    threshold = result.p2.loc[result.p2["variant"] == "threshold_sensitivity"]
    assert set(threshold.loc[threshold["feature_kind"] == "SI", "n_unsupported"]) == {3}
    np.testing.assert_allclose(
        result.p2["pvalue"].to_numpy(dtype=float) * 32,
        np.round(result.p2["pvalue"].to_numpy(dtype=float) * 32),
    )
    assert set(result.p3["family"]) == {"B"}
    assert set(result.p3["model"]) == {"ridge"}
    assert result.population_counts == {"canonical": 34, "matched_loss": 2}
    assert len(result.meta) == 34
    assert (
        result.p2.loc[
            (result.p2["feature_kind"] == "SI") & (result.p2["variant"] == "named"),
            "rho_attenuation_corrected",
        ]
        .notna()
        .all()
    )
    assert set(result.scale_signal["sigma"]) == set(load_feature_spec().families["B"])
    assert {gate.gate for gate in result.gates} == {f"G{index}" for index in range(1, 7)}
    assert result.reliability.passed
    assert result.reparameterization.passed
    assert result.cost.passed
    assert result.cost.family_b_aggregate_by_stratum["fmnist-mlp"] == pytest.approx(0.1, abs=0.01)
    assert set(result.scale_redundancy["feature_filter"]) == {
        "joint_nondegenerate",
        "marginal",
        "all_literal",
    }
    assert set(result.strata_constants) == {"fmnist-cnn_small", "fmnist-mlp"}
    assert all(gate.literal_value for gate in result.gates)
    aggregate = result.chain.loc[result.chain["stratum"] == "aggregate_iv"]
    assert aggregate.empty  # n_bootstrap=0: no IV aggregate, so no route 1b or PIVOT-NEG
    assert set(result.comparators["comparator"]) == {"C-2F", "C-FS"}
    assert len(result.comparators) == 2 * 2 * 2  # comparators x strata x outcomes (ridge only)
    assert result.comparators["q_value"].isna().all()  # no aggregate without the bootstrap
    assert set(result.two_factor["stratum"]) == {"fmnist-cnn_small", "fmnist-mlp"}

    report = render_gng1_report(result, power, meta_path="meta.parquet")
    assert "B0 -> B1 -> B2 -> B3 -> M -> J" in report
    assert all(f"| G{index} |" in report for index in range(1, 7))
    assert "scientific control retains" in report
    assert "No LOCKBOX" in report
    assert "exact_symmetry" in report
    assert "matched_loss=2" in report
    assert "Provisional P3" in report
    assert "31 whole-cell" in report
    assert "knee sigma*=0.3" in report
    assert "Literal status" in report
    assert "AMD-004 secondary comparators" in report
    assert "| C-2F |" in report and "| C-FS |" in report
    assert "Two-factor model of Cheng et al." in report


def test_g6_piloto_uses_absolute_cost_and_family_b_aggregate() -> None:
    meta = pd.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "stratum": ["cnn", "cnn", "mlp", "mlp"],
            "baseline_n_train": [5_000, 50_000, 5_000, 50_000],
            "profile_seconds": [90.0, 100.0, 60.0, 179.0],
            "training_seconds": [30.0, 600.0, 35.0, 900.0],
        }
    )
    summary = summarize_cost(meta, controls=None)
    assert not summary.literal_passed  # 90/30 = 3.0 per model
    assert summary.family_b_aggregate_by_stratum == pytest.approx(
        {"cnn": 95.0 / 630.0, "mlp": 119.5 / 935.0}
    )
    assert summary.absolute_max_seconds == 179.0
    assert summary.passed
    table = summary.literal_table()
    assert table.loc[table["n_train"] == 5_000, "fraction_above_0_30"].tolist() == [1.0, 1.0]

    slow = meta.assign(profile_seconds=[90.0, 100.0, 60.0, 181.0])
    assert not summarize_cost(slow, controls=None).passed
    heavy = meta.assign(training_seconds=[30.0, 100.0, 35.0, 900.0])
    assert summarize_cost(heavy, controls=None).family_b_aggregate_by_stratum["cnn"] > 0.30
    assert not summarize_cost(heavy, controls=None).passed
    with pytest.raises(AnalysisInputError, match="profile_seconds"):
        summarize_cost(meta.drop(columns="profile_seconds"), controls=None)


def test_default_chain_models_include_preregistered_gbm_sensitivity() -> None:
    assert PilotAnalysisConfig().models == ("ridge", "gbm")
    assert PilotAnalysisConfig().n_permutations == 1_000


def test_pilot_meta_rejects_lockbox_and_nonpilot_rows() -> None:
    meta = _synthetic_meta()
    meta.loc[0, "meta_scope"] = "LOCKBOX"
    with pytest.raises(AnalysisInputError, match="DEV-only"):
        validate_pilot_meta(meta)

    meta = _synthetic_meta()
    meta.loc[0, "experiment"] = "main_fmnist"
    with pytest.raises(AnalysisInputError, match="only experiment=pilot"):
        validate_pilot_meta(meta)


def _degenerate_reliability() -> pd.DataFrame:
    rows = []
    for stratum in ("fmnist-cnn_small", "fmnist-mlp"):
        for index in range(10):
            rows.append(
                {
                    "stratum": stratum,
                    "feature": f"feature_joint__b__sigma_0p1__cell_{index}",
                    "icc": 1.0 if index < 3 else (0.65 if index == 3 else 0.85 + index * 0.01),
                    "is_degenerate": index < 3,
                    "n_directions": 64,
                }
            )
        rows.append(
            {
                "stratum": stratum,
                "feature": "feature_marginal__b__sigma_0p1__jsd__q50",
                "icc": 0.99,
                "is_degenerate": False,
                "n_directions": 64,
            }
        )
    return pd.DataFrame(rows)


def test_g1_uses_non_degenerate_features_and_reports_the_literal_value() -> None:
    summary = summarize_reliability(_degenerate_reliability())
    estimated = [0.65, *(0.85 + index * 0.01 for index in range(4, 10)), 0.99]
    assert summary.median_icc == pytest.approx(float(np.median(estimated)))
    assert summary.proportion_at_least_0_8 == pytest.approx(7 / 8)
    literal = [1.0, 1.0, 1.0, *estimated]
    assert summary.literal_median_icc == pytest.approx(float(np.median(literal)))
    assert summary.excluded_count("fmnist-mlp") == 4
    assert "feature_joint__b__sigma_0p1__cell_3" in summary.excluded["fmnist-mlp"]
    kept_joint = [0.85 + index * 0.01 for index in range(4, 10)]
    assert summary.joint_after_exclusion["fmnist-mlp"] == pytest.approx(
        float(np.median(kept_joint))
    )
    assert len(summary.degenerate) == 6


def test_feature_sets_drop_excluded_and_sensitivity_columns() -> None:
    meta = _synthetic_meta()
    meta["sens__joint__b__strat__si_threshold"] = 0.0
    dropped = "feature_joint__b__sigma_0p1__si"
    sets = build_feature_sets(meta, {dropped})
    assert dropped not in sets["J"]
    assert "feature_joint__b__sigma_0p1__pd" in sets["J"]
    assert not any(column.startswith("sens__") for column in sets["J"])
    assert set(sets["M"]) < set(sets["J"])


def test_analysis_rejects_an_exclusion_list_that_disagrees_with_reliability() -> None:
    with pytest.raises(AnalysisInputError, match="does not match"):
        analyze_pilot_frame(
            _synthetic_meta(),
            _degenerate_reliability(),
            None,
            feature_spec=load_feature_spec(),
            power=PowerReportEvidence(Path("power_report.md"), "abc123", 0.90),
            feature_exclusions={"fmnist-mlp": {"feature_joint__b__sigma_0p1__cell_9"}},
        )


def _stratum_sets(meta: pd.DataFrame) -> dict[str, object]:
    return {
        str(stratum): build_feature_sets(frame)
        for stratum, frame in meta.groupby("stratum", sort=True)
    }


def test_comparator_sets_use_b1_plus_their_scalar_battery_and_profile_features() -> None:
    meta = _synthetic_meta()
    sets = _stratum_sets(meta.loc[meta["population_role"] == "canonical"])
    comparators = comparator_feature_sets(sets)
    for stratum, by_name in comparators.items():
        stages = sets[stratum]
        profile_features = tuple(c for c in stages["J"] if c not in set(stages["B3"]))
        two_factor_base, two_factor_added = by_name["C-2F"]
        assert two_factor_base == (*stages["B1"], FUNCTION_NORM_COLUMN, FINITE_TRACE_COLUMN)
        assert two_factor_added == profile_features
        functional_base, functional_added = by_name["C-FS"]
        assert functional_base == (*stages["B1"], *BASELINE_B3_ADDITIONS)
        assert functional_added == profile_features
        assert not any(column.startswith("baseline_") for column in profile_features)


def test_comparator_aggregates_carry_bh_q_values_for_the_primary_model() -> None:
    meta = validate_pilot_meta(_synthetic_meta())
    canonical = meta.loc[meta["analysis_population_role"] == "canonical"].reset_index(drop=True)
    config = PilotAnalysisConfig(
        n_bootstrap=20, outer_splits=2, inner_splits=2, models=("ridge", "gbm"), seed=4
    )
    rows = analyze_comparators(canonical, _stratum_sets(canonical), config)
    aggregate = rows.loc[rows["stratum"] == "aggregate_iv"]
    assert len(aggregate) == 2 * 2 * 2  # comparators x outcomes x models
    primary = aggregate.loc[aggregate["model"] == "ridge"]
    assert primary["q_value"].notna().all()
    assert (primary["q_value"] >= primary["p_value"] - 1e-12).all()
    gbm = aggregate.loc[aggregate["model"] == "gbm"]
    assert gbm["q_value"].isna().all()
    assert gbm["p_value"].isna().all()  # ESC-005 D3: GBM rows carry CIs without p or q
    assert gbm["ci_lower"].notna().all()
    assert rows.loc[rows["stratum"] != "aggregate_iv", "p_value"].isna().all()
    again = analyze_comparators(canonical, _stratum_sets(canonical), config)
    pd.testing.assert_frame_equal(rows, again)


def test_pareto_contradiction_rate_counts_dominated_pairs() -> None:
    assert pareto_contradiction_rate([1, 2, 3], [1, 2, 3], [3, 2, 1]) == (1.0, 3)
    assert pareto_contradiction_rate([1, 2, 3], [1, 2, 3], [1, 2, 3]) == (0.0, 3)
    assert pareto_contradiction_rate([1, 2, 3], [3, 2, 1], [1, 2, 3])[1] == 0
    rate, candidates = pareto_contradiction_rate([1, 1], [1, 2], [0, 1])
    assert candidates == 0 and np.isnan(rate)
    with pytest.raises(ValueError):
        pareto_contradiction_rate([1, 2], [1], [1, 2])


def test_two_factor_descriptive_recovers_a_linear_gap() -> None:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "stratum": ["a"] * 20 + ["b"] * 20,
            FINITE_TRACE_COLUMN: rng.normal(size=40),
            FUNCTION_NORM_COLUMN: rng.normal(size=40),
        }
    )
    frame["gap_acc"] = 0.5 + 2.0 * frame[FINITE_TRACE_COLUMN] - frame[FUNCTION_NORM_COLUMN]
    table = analyze_two_factor_descriptive(frame)
    assert list(table["stratum"]) == ["a", "b"]
    np.testing.assert_allclose(table["r_squared_in_sample"], 1.0)
    np.testing.assert_allclose(table["coef_finite_trace"], 2.0)
    np.testing.assert_allclose(table["coef_function_norm"], -1.0)
