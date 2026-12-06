"""ICC against the number of directions (AMD-003 B9)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.loss_profiles.features_v1 import (
    FROZEN_FAMILY_SIGMAS,
    extract_features_frame,
    load_feature_spec,
)
from src.statistics.reliability import icc_2_1
from src.statistics.reliability_curve import (
    CurveSource,
    reliability_curve,
    summarize_curve,
    truncated_replicate,
)

DISTANCES = ("jsd", "l2_logits", "cos", "dmargin", "disagree", "kl_sym")


def _profile(run_id: str, level: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for replicate_id in (0, 1, 2):
        for family, sigmas in FROZEN_FAMILY_SIGMAS.items():
            for sigma in sigmas:
                for delta_idx in range(64):
                    base = level * sigma * (1.0 + 0.5 * rng.random())
                    rows.append(
                        {
                            "run_id": run_id,
                            "family": family,
                            "sigma": sigma,
                            "delta_idx": delta_idx,
                            "replicate_id": replicate_id,
                            "delta_loss": base**2 * 40.0,
                            "jsd": min(base, 0.69),
                            "l2_logits": base * 3.0,
                            "cos": min(base, 1.0),
                            "dmargin": base,
                            "disagree": min(base * 2.0, 1.0),
                            "kl_sym": base * 1.5,
                            "config_hash": f"cfg-{run_id}",
                            "code_sha": "sha",
                        }
                    )
    return pd.DataFrame.from_records(rows)


def _sources() -> list[CurveSource]:
    return [
        CurveSource(f"{stratum}-{index}", stratum, _profile(f"{stratum}-{index}", level, seed))
        for stratum in ("fmnist-cnn_small", "fmnist-mlp")
        for index, (level, seed) in enumerate(((0.2, 1), (0.5, 2), (0.9, 3), (1.4, 4)))
    ]


def test_truncation_keeps_the_first_k_directions_of_one_bank() -> None:
    profile = _profile("r", 0.5, 0)
    truncated = truncated_replicate(profile, 2, 8)
    assert set(truncated["delta_idx"]) == set(range(8))
    assert set(truncated["replicate_id"]) == {0}
    assert len(truncated) == 8 * sum(len(sigmas) for sigmas in FROZEN_FAMILY_SIGMAS.values())
    spec = load_feature_spec()
    with pytest.raises(ValueError, match=r"delta_idx=0\.\.63"):
        extract_features_frame(truncated, spec, stratum="fmnist-mlp")
    record = extract_features_frame(truncated, spec, stratum="fmnist-mlp", n_directions=8)
    assert record["run_id"] == "r"
    with pytest.raises(ValueError, match="n_directions"):
        extract_features_frame(truncated, spec, stratum="fmnist-mlp", n_directions=65)


def test_curve_reports_icc_per_stratum_feature_and_k_and_matches_g1_at_64() -> None:
    spec = load_feature_spec()
    sources = _sources()
    curve = reliability_curve(sources, spec, direction_counts=(16, 64))
    assert set(curve["n_directions"]) == {16, 64}
    assert set(curve["stratum"]) == {"fmnist-cnn_small", "fmnist-mlp"}
    assert (curve["n_models"] == 4).all()
    feature = "feature_marginal__b__sigma_0p1__jsd__q50"
    observed = curve.loc[
        (curve["stratum"] == "fmnist-mlp")
        & (curve["feature"] == feature)
        & (curve["n_directions"] == 64),
        "icc",
    ].item()
    matrix = np.asarray(
        [
            [
                extract_features_frame(
                    truncated_replicate(source.profile, replicate_id, 64),
                    spec,
                    stratum=source.stratum,
                )[feature]
                for replicate_id in (0, 1, 2)
            ]
            for source in sorted(sources, key=lambda item: item.run_id)
            if source.stratum == "fmnist-mlp"
        ]
    )
    assert observed == pytest.approx(icc_2_1(matrix).icc)
    summary = summarize_curve(curve)
    assert set(summary.columns) >= {"stratum", "n_directions", "median_icc", "share_at_least_0_8"}
    flagged = pd.DataFrame(
        {"stratum": ["fmnist-mlp"], "feature": [feature], "is_degenerate": [True]}
    )
    reduced = summarize_curve(curve, flagged)
    mlp = summary["stratum"] == "fmnist-mlp"
    assert (
        reduced.loc[reduced["stratum"] == "fmnist-mlp", "n_features"].to_numpy() + 1
        == summary.loc[mlp, "n_features"].to_numpy()
    ).all()
