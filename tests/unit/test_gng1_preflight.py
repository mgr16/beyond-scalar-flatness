"""Outcome-blind GNG-1 pre-evaluation (AMD-003, B11 tooling)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import scripts.analyze as analyze
from src.loss_profiles.features_v1 import load_feature_spec
from src.statistics.gng1_preflight import render_preflight_report, run_preflight
from tests.unit.test_pilot_analysis import _synthetic_meta

OUTCOMES = ("gap_acc", "test_ece")


def _features() -> pd.DataFrame:
    meta = _synthetic_meta(17).drop(columns=list(OUTCOMES))
    rng = np.random.default_rng(3)
    for sigma in ("0p1", "0p5"):
        meta[f"feature_marginal__b__sigma_{sigma}__jsd__q10"] = meta[
            "feature_joint__b__strat__pd_q"
        ] * 2.0 + rng.normal(scale=1e-3, size=len(meta))
    return meta


def _reliability(features: pd.DataFrame) -> pd.DataFrame:
    names = [name for name in features if name.startswith("feature_")]
    rows = [
        {
            "scope": "DEV",
            "stratum": stratum,
            "feature": name,
            "icc": 0.99 if "strat" in name else 0.92,
            "is_degenerate": False,
            "n_directions": 64,
        }
        for stratum in ("fmnist-cnn_small", "fmnist-mlp")
        for name in names
    ]
    return pd.DataFrame(rows)


def _cost(features: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scope": "DEV",
            "control_type": "profile_cost",
            "run_id": features["run_id"],
            "stratum": features["stratum"],
            "n_train": 5_000.0,
            "profile_seconds": 90.0,
            "profile_seconds_family_b": 45.0,
            "training_seconds": 158.0,
        }
    )


def test_preflight_evaluates_g1_g2_g6_and_reports_concordance() -> None:
    features = _features()
    result = run_preflight(features, _reliability(features), _cost(features), load_feature_spec())
    assert result.reliability.passed
    assert {"pooled", "fmnist-cnn_small", "fmnist-mlp"} <= set(result.g2_pairs)
    assert result.cost.passed
    assert result.cost.family_b_aggregate_by_stratum["fmnist-mlp"] == pytest.approx(45 / 158)
    assert result.pd_q_alignment["passed"].all()
    concordance = result.concordance.set_index("check")
    for check in ("sigma_mid", "destruction anchors", "knee_sigma"):
        assert bool(concordance.loc[f"{check} fmnist-cnn_small", "within"])
        assert bool(concordance.loc[f"{check} fmnist-mlp", "within"])
    assert concordance.loc["destruction anchors fmnist-mlp", "recomputed"] == "none"
    assert not bool(concordance.loc["G1 median ICC (non-degenerate)", "within"])
    assert bool(concordance.loc["G6 family-B aggregate fmnist-cnn_small", "within"])
    assert not bool(concordance.loc["G6 family-B aggregate fmnist-mlp", "within"])
    report = render_preflight_report(result, inputs={"features": "features.parquet"})
    assert "outcome-blind" in report
    assert "knee_sigma" in report and "Concordance with the ESC-004" in report
    assert "All checks within tolerance: **NO**" in report


def test_preflight_mode_never_checks_t15_or_reads_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = _features()
    features_path = tmp_path / "features.parquet"
    reliability_path = tmp_path / "reliability.parquet"
    features.to_parquet(features_path, index=False)
    _reliability(features).to_parquet(reliability_path, index=False)
    records = [
        SimpleNamespace(run_id=run_id, stratum=stratum)
        for run_id, stratum in zip(features["run_id"], features["stratum"], strict=True)
    ]

    class FakeOrchestrator:
        def __init__(self, settings: object, *, control_code_sha: str) -> None:
            self.records = records
            self.canonical = records

        def profile_cost_rows(self) -> pd.DataFrame:
            return _cost(features)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("preflight touched T15 evidence or meta.parquet")

    real_read = pd.read_parquet

    def guarded_read(path: object, *args: object, **kwargs: object) -> pd.DataFrame:
        if "meta" in Path(str(path)).name or "outcome" in Path(str(path)).name:
            raise AssertionError(f"preflight read {path}")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(analyze, "verify_power_report_precommit", forbidden)
    monkeypatch.setattr(analyze, "load_pilot_meta", forbidden)
    monkeypatch.setattr(analyze.pd, "read_parquet", guarded_read)
    monkeypatch.setattr(analyze, "ControlOrchestrator", FakeOrchestrator)
    monkeypatch.setattr(
        analyze,
        "load_control_settings",
        lambda _path: SimpleNamespace(
            profile_dir=tmp_path, profile_runtime_ledger=tmp_path / "profile_runtime.jsonl"
        ),
    )
    out = tmp_path / "gng1_preflight.md"
    assert (
        analyze.main(
            [
                "--phase",
                "pilot",
                "--preflight-outcome-blind",
                "--features",
                str(features_path),
                "--reliability",
                str(reliability_path),
                "--meta",
                str(tmp_path / "meta.parquet"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert "GNG-1 outcome-blind pre-evaluation" in out.read_text(encoding="utf-8")


def test_joint_block_v10_drops_the_stratified_block_and_exclusions() -> None:
    from src.statistics.gng1_preflight import joint_block_v10
    from src.statistics.pilot_analysis import summarize_reliability

    rows = [
        ("feature_joint__b__sigma_0p1__rho__jsd", 0.80, False),
        ("feature_joint__b__sigma_0p1__pd", 0.90, False),
        ("feature_joint__b__sigma_0p3__pd", 0.60, False),
        ("feature_joint__b__sigma_0p5__pd", 1.00, True),
        ("feature_joint__b__strat__si_q", 0.99, False),
        ("feature_marginal__b__sigma_0p1__jsd__q10", 0.95, False),
    ]
    table = pd.DataFrame(
        [
            {
                "scope": "DEV",
                "stratum": "fmnist-mlp",
                "feature": name,
                "icc": icc,
                "is_degenerate": degenerate,
                "n_directions": 64,
            }
            for name, icc, degenerate in rows
        ]
    )
    assert joint_block_v10(summarize_reliability(table)) == {"fmnist-mlp": pytest.approx(0.85)}


def test_g6_is_measured_on_the_analysed_population_only() -> None:
    from src.statistics.pilot_analysis import AnalysisInputError, summarize_cost

    features = _features()
    rows = _cost(features)
    extra = rows.iloc[:2].assign(run_id=["matched-1", "matched-2"], training_seconds=10_000.0)
    cost = summarize_cost(features[["run_id"]], pd.concat([rows, extra], ignore_index=True))
    assert len(cost.profile_seconds) == len(features)
    assert cost.family_b_aggregate_by_stratum["fmnist-mlp"] == pytest.approx(45 / 158)
    assert cost.family_b_source == "measured_family_b_seconds"
    declared = summarize_cost(
        features[["run_id"]], rows.assign(family_b_seconds_source="half_of_canonical_ab_rows")
    )
    assert declared.family_b_source == "half_of_canonical_ab_rows"
    with pytest.raises(AnalysisInputError, match="lack analysed runs"):
        summarize_cost(features[["run_id"]], rows.iloc[1:])
