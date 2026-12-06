from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.loss_profiles.features_v1 import (
    FROZEN_DISTANCES,
    FROZEN_FAMILY_SIGMAS,
    FeatureSpecV1,
    StratumConstants,
    extract_feature_table,
    extract_features_frame,
    feature_groups,
    load_feature_spec,
    write_feature_table,
)
from src.loss_profiles.strata_constants import build_strata_constants, fix_stratum_constants

SYNTHETIC_STRATUM = "synthetic"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _spec(**constants: object) -> FeatureSpecV1:
    values = {
        "sigma_mid": 0.03,
        "tau_d": 0.018,
        "sens_epsilon_loss": 0.02,
        "sens_tau_distance": 0.016,
        "knee_sigma": 0.3,
        **constants,
    }
    return load_feature_spec().model_copy(
        update={"strata_constants": {SYNTHETIC_STRATUM: StratumConstants(**values)}}
    )


def _extract(profile: pd.DataFrame, spec: FeatureSpecV1 | None = None) -> dict[str, object]:
    return dict(
        extract_features_frame(
            profile, _spec() if spec is None else spec, stratum=SYNTHETIC_STRATUM
        )
    )


def _synthetic_profile(run_id: str = "run-1", *, destroyed: bool = False) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    loss = np.linspace(0.0, 0.04, 64)
    jsd = np.linspace(0.0, 0.02, 64)
    for family, sigmas in FROZEN_FAMILY_SIGMAS.items():
        for sigma in sigmas:
            for delta_idx in range(len(loss)):
                values = {
                    "jsd": jsd[delta_idx],
                    "l2_logits": 2.0 * jsd[delta_idx],
                    "cos": 3.0 * jsd[delta_idx],
                    "dmargin": 4.0 * jsd[delta_idx],
                    "disagree": 5.0 * jsd[delta_idx],
                    "kl_sym": 6.0 * jsd[delta_idx],
                }
                delta_loss = loss[delta_idx]
                if destroyed and family == "B" and sigma == sigmas[-1]:
                    delta_loss = float("nan")
                    values = dict.fromkeys(FROZEN_DISTANCES, float("nan"))
                rows.append(
                    {
                        "run_id": run_id,
                        "family": family,
                        "sigma": sigma,
                        "delta_idx": delta_idx,
                        "replicate_id": 0,
                        "delta_loss": delta_loss,
                        **values,
                        "config_hash": f"config-{run_id}",
                        "code_sha": "code-sha",
                    }
                )
    return pd.DataFrame.from_records(rows)


def test_frozen_synthetic_features_have_known_values() -> None:
    record = _extract(_synthetic_profile())

    assert record["feature_marginal__a__sigma_0p01__delta_loss__q50"] == pytest.approx(0.02)
    assert record["feature_marginal__a__sigma_0p01__jsd__q90"] == pytest.approx(0.018)
    assert record["feature_joint__a__sigma_0p01__rho__jsd"] == pytest.approx(1.0)
    assert record["feature_joint__a__sigma_0p01__pd"] == pytest.approx(0.01)
    assert record["feature_joint__a__sigma_0p01__quadrant__loss_le_distance_le"] == pytest.approx(
        0.5
    )
    assert record["feature_joint__a__sigma_0p01__cdf__epsilon_0p01__tau_0p005"] == pytest.approx(
        0.25
    )
    assert record["feature_multiscale__a__loss_slope__low"] == pytest.approx(0.0)
    assert record["feature_multiscale__b__loss_knee_sigma"] == 1.0
    assert not any("__z__" in name for name in record)

    groups = feature_groups(record)
    assert {name: len(columns) for name, columns in groups.items()} == {
        "marginal": 336 + 2 * 8 * 8,
        "joint": 288 + 7,
        "multiscale": 18,
        "sensitivity": 4,
    }
    assert record["stratum"] == SYNTHETIC_STRATUM


def test_cdf_features_are_monotone_in_epsilon_and_tau() -> None:
    record = _extract(_synthetic_profile())
    epsilons = ("0p01", "0p05", "0p1", "0p5")
    taus = ("0p005", "0p01", "0p05", "0p2")
    grid = np.array(
        [
            [
                float(record[f"feature_joint__a__sigma_0p01__cdf__epsilon_{epsilon}__tau_{tau}"])
                for tau in taus
            ]
            for epsilon in epsilons
        ]
    )
    assert np.all(np.diff(grid, axis=0) >= 0.0)
    assert np.all(np.diff(grid, axis=1) >= 0.0)
    assert np.all((grid >= 0.0) & (grid <= 1.0))


def test_destroyed_sigma_is_nan_safe() -> None:
    record = _extract(_synthetic_profile(destroyed=True), _spec(sigma_mid=1.0))
    predictors = [float(value) for name, value in record.items() if name.startswith("feature_")]
    assert predictors
    assert all(math.isfinite(value) for value in predictors)
    assert record["feature_marginal__b__sigma_1__jsd__q50"] == 0.0
    assert record["feature_joint__b__sigma_1__rho__jsd"] == 0.0
    availability = json.loads(str(record["features_availability_json"]))
    assert availability["B:sigma=1"]["jsd"] == 0
    assert availability["B:sigma=1"]["si_support"] == 0
    assert record["feature_marginal__b__sigma_1__cdf_loss__epsilon_0p5"] == 0.0
    assert record["feature_joint__b__strat__si_q"] == 0.0
    assert record["sens__joint__b__strat__si_threshold"] == 0.0
    assert record["sens__joint__b__strat__si_threshold_support"] == 0
    assert availability["B:strat"] == {
        "si_q_support": 0,
        "pd_q_support": 0,
        "sens_si_support": 0,
        "sens_pd_support": 0,
    }


def test_partial_profile_is_rejected_before_feature_extraction() -> None:
    profile = _synthetic_profile()
    incomplete = profile.loc[
        ~(
            (profile["family"] == "A")
            & np.isclose(profile["sigma"], 0.0001)
            & (profile["delta_idx"] == 63)
        )
    ]
    with pytest.raises(ValueError, match="exactly delta_idx"):
        _extract(incomplete)


@pytest.mark.parquet
def test_feature_table_resume_is_one_row_per_run(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    destination = tmp_path / "features.parquet"
    strata = {"run-1": SYNTHETIC_STRATUM, "run-2": SYNTHETIC_STRATUM}
    write_feature_table(_synthetic_profile("run-1"), destination, spec=_spec(), strata=strata)
    for _ in range(2):
        write_feature_table(
            _synthetic_profile("run-2"), destination, spec=_spec(), strata=strata, resume=True
        )

    table = pd.read_parquet(destination)
    assert table["run_id"].tolist() == ["run-1", "run-2"]
    assert not table["run_id"].duplicated().any()


def test_dictionary_rejects_non_semantic_version() -> None:
    spec = load_feature_spec()
    raw = spec.model_dump(mode="python", by_alias=True)
    raw["version"] = "v1"
    with pytest.raises(ValueError, match="semantic"):
        FeatureSpecV1.model_validate(raw)


def test_optional_z_is_gated_by_explicit_flag() -> None:
    spec = _spec()
    enabled = spec.model_copy(
        update={"optional_z": spec.optional_z.model_copy(update={"enabled": True})}
    )
    record = _extract(_synthetic_profile(), enabled)
    z_columns = [name for name in record if "__z__" in name]
    assert len(z_columns) == 2 * 8 * 3 * 3
    assert all(math.isfinite(float(record[name])) for name in z_columns)


def test_marginal_cdfs_cover_every_sigma_with_known_values() -> None:
    record = _extract(_synthetic_profile())
    for family, sigmas in FROZEN_FAMILY_SIGMAS.items():
        for sigma in sigmas:
            token = format(sigma, ".12g").replace(".", "p")
            prefix = f"feature_marginal__{family.lower()}__sigma_{token}"
            losses = [
                float(record[f"{prefix}__cdf_loss__epsilon_{eps}"])
                for eps in ("0p01", "0p05", "0p1", "0p5")
            ]
            distances = [
                float(record[f"{prefix}__cdf_distance__tau_{tau}"])
                for tau in ("0p005", "0p01", "0p05", "0p2")
            ]
            assert losses == pytest.approx([16 / 64, 1.0, 1.0, 1.0])
            assert distances == pytest.approx([16 / 64, 32 / 64, 1.0, 1.0])


def test_named_stratum_features_use_per_run_quantiles_at_sigma_mid() -> None:
    record = _extract(_synthetic_profile())
    jsd = np.linspace(0.0, 0.02, 64)
    assert record["feature_joint__b__strat__si_q"] == pytest.approx(9 / 16)
    assert record["feature_joint__b__strat__pd_q"] == pytest.approx(float(np.mean(jsd[:16])))
    assert record["feature_joint__b__strat__rho_jsd"] == pytest.approx(1.0)
    assert record["feature_joint__b__strat__quadrant_loss_le_distance_le"] == pytest.approx(0.5)
    assert record["feature_joint__b__strat__quadrant_loss_le_distance_gt"] == pytest.approx(0.0)
    assert record["feature_joint__b__strat__quadrant_loss_gt_distance_le"] == pytest.approx(25 / 64)
    assert record["feature_joint__b__strat__quadrant_loss_gt_distance_gt"] == pytest.approx(7 / 64)
    assert record["sens__joint__b__strat__si_threshold"] == pytest.approx(19 / 32)
    assert record["sens__joint__b__strat__si_threshold_support"] == 32
    assert record["sens__joint__b__strat__pd_threshold"] == pytest.approx(float(np.mean(jsd[:32])))
    assert not any(name.startswith("feature_") and "sens" in name for name in record)


def test_stratum_constants_select_the_cell_and_the_threshold() -> None:
    profile = _synthetic_profile()
    loose = _extract(profile, _spec(tau_d=0.05))
    assert loose["feature_joint__b__strat__si_q"] == pytest.approx(1.0)
    shifted = profile.copy()
    at_mid = (shifted["family"] == "B") & np.isclose(shifted["sigma"], 0.5)
    shifted.loc[at_mid, "jsd"] = 1.0
    assert _extract(shifted)["feature_joint__b__strat__si_q"] == pytest.approx(9 / 16)
    assert _extract(shifted, _spec(sigma_mid=0.5))["feature_joint__b__strat__si_q"] == 0.0


def test_extraction_requires_fixed_constants_for_the_stratum() -> None:
    profile = _synthetic_profile()
    with pytest.raises(ValueError, match="no FEATURES_V1 stratum constants"):
        extract_features_frame(profile, _spec(), stratum="unknown")
    unfixed = load_feature_spec().model_copy(update={"strata_constants": None})
    with pytest.raises(ValueError, match="not fixed"):
        extract_features_frame(profile, unfixed, stratum=SYNTHETIC_STRATUM)
    with pytest.raises(ValueError, match="stratum mapping"):
        extract_feature_table(profile, _spec(), strata={})


def test_stratum_constants_must_lie_on_the_family_b_grid() -> None:
    with pytest.raises(ValueError, match="grid sigma"):
        StratumConstants(
            sigma_mid=0.05, tau_d=0.01, sens_epsilon_loss=0.0, sens_tau_distance=0.0, knee_sigma=1.0
        )
    with pytest.raises(ValueError, match="destruction anchors"):
        StratumConstants(
            sigma_mid=0.1,
            tau_d=0.01,
            sens_epsilon_loss=0.0,
            sens_tau_distance=0.0,
            knee_sigma=1.0,
            destruction_sigmas=(0.7,),
        )


def test_dictionary_rejects_changed_strata_rules_and_inline_constants(tmp_path: Path) -> None:
    raw = load_feature_spec().model_dump(mode="python", by_alias=True)
    raw["strata"]["high_loss_quantile"] = 0.8
    raw["strata_constants"] = None
    with pytest.raises(ValueError, match="ESC-004 D3"):
        FeatureSpecV1.model_validate(raw)
    source = (REPOSITORY_ROOT / "configs/FEATURES_V1.yaml").read_text(encoding="utf-8")
    inline = tmp_path / "FEATURES_V1.yaml"
    inline.write_text(source + "strata_constants: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="own file"):
        FeatureSpecV1.from_yaml(inline)


def _scaled_profile(run_id: str) -> pd.DataFrame:
    profile = _synthetic_profile(run_id)
    scale = np.tile(np.linspace(0.5, 1.5, 64), len(profile) // 64)
    profile["delta_loss"] = 0.1 * profile["sigma"].to_numpy() * scale
    return profile


def test_constants_are_fixed_by_the_esc004_rule() -> None:
    spec = load_feature_spec()
    fixed = fix_stratum_constants("s", [_scaled_profile("r1"), _scaled_profile("r2")], spec)
    jsd = np.linspace(0.0, 0.02, 64)
    assert fixed.n_runs == 2
    assert fixed.sigma_mid == 0.5
    assert fixed.q50_loss_by_sigma["0.5"] == pytest.approx(0.05)
    assert fixed.tau_d == pytest.approx(float(np.median(jsd)))
    assert fixed.sens_epsilon_loss == pytest.approx(0.05)
    assert fixed.sens_tau_distance == pytest.approx(float(np.quantile(jsd[32:], 0.25)))
    assert fixed.sens_tau_support == 2 * 32
    # q50 = 0.1 * sigma: the first sigma with q50 > 0.1 nat is never reached -> largest sigma.
    assert fixed.knee_sigma == 1.0
    assert fixed.destruction_sigmas == ()
    assert fixed.median_disagreement_by_sigma["1"] == pytest.approx(5 * float(np.median(jsd)))
    payload = build_strata_constants({"s": [_scaled_profile("r1")]}, spec, population={})
    assert payload["schema"] == "FEATURES_V1_strata"
    assert payload["features_version"] == "1.1.0"


def test_committed_constants_match_esc004_and_load_with_the_dictionary() -> None:
    payload = json.loads(
        (REPOSITORY_ROOT / "configs/FEATURES_V1_strata.json").read_text(encoding="utf-8")
    )
    assert payload["rule"] == "ESC-004 D3"
    assert payload["population"]["n_runs_by_stratum"] == {
        "fmnist-cnn_small": 95,
        "fmnist-mlp": 96,
    }
    spec = load_feature_spec()
    assert spec.status == "gng1_working_dictionary"
    assert spec.strata_constants is not None
    assert spec.stratum_constants("fmnist-cnn_small").sigma_mid == 0.1
    assert spec.stratum_constants("fmnist-mlp").sigma_mid == 0.5
    cnn = spec.stratum_constants("fmnist-cnn_small")
    mlp = spec.stratum_constants("fmnist-mlp")
    assert (cnn.destruction_sigmas, cnn.knee_sigma) == ((1.0,), 0.3)
    assert (mlp.destruction_sigmas, mlp.knee_sigma) == ((), 1.0)
    assert cnn.pre_knee_sigmas == (0.001, 0.003, 0.01, 0.03, 0.1)
    assert mlp.ordinary_sigmas == FROZEN_FAMILY_SIGMAS["B"]
    assert load_feature_spec(with_constants=False).strata_constants is None


def test_destruction_anchors_and_knee_follow_the_esc004_d4_rule() -> None:
    spec = load_feature_spec()
    profiles = []
    for run in range(3):
        profile = _scaled_profile(f"r{run}")
        profile["delta_loss"] = profile["delta_loss"] * (40.0 + run)
        profiles.append(profile)
    fixed = fix_stratum_constants("s", profiles, spec)
    # q50 = 0.1 * sigma * (40 + run): >= 1 nat from sigma=0.3 (1.2, 1.23, 1.26).
    assert fixed.destruction_sigmas == (0.3, 0.5, 1.0)
    # first sigma with q50 > 0.1: sigma=0.03 for every run (0.12, 0.123, 0.126).
    assert fixed.knee_sigma == 0.03
