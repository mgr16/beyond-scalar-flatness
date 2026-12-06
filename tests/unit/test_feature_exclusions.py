from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import make_feature_exclusions
from src.statistics.feature_exclusions import (
    RULE_DEGENERATE,
    RULE_LOW_ICC,
    FeatureExclusionError,
    derive_feature_exclusions,
    load_feature_exclusions,
)


def _reliability() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stratum": ["s1", "s1", "s1", "s2", "s2"],
            "feature": [
                "feature_joint__b__sigma_1__si",
                "feature_marginal__b__sigma_1__jsd__q50",
                "feature_joint__b__strat__si_q",
                "feature_joint__b__sigma_1__si",
                "feature_marginal__b__sigma_1__jsd__q50",
            ],
            "icc": [1.0, 0.69, 0.70, 0.95, 0.2],
            "is_degenerate": [True, False, False, False, False],
            "features_version": "1.1.0",
            "features_spec_hash": "spec",
        }
    )


def test_degenerate_and_low_icc_features_are_excluded_per_stratum() -> None:
    rows = derive_feature_exclusions(_reliability())
    assert [(row["stratum"], row["feature"], row["rule"]) for row in rows] == [
        ("s1", "feature_joint__b__sigma_1__si", RULE_DEGENERATE),
        ("s1", "feature_marginal__b__sigma_1__jsd__q50", RULE_LOW_ICC),
        ("s2", "feature_marginal__b__sigma_1__jsd__q50", RULE_LOW_ICC),
    ]


def test_exclusion_list_must_rederive_from_its_reliability_table(tmp_path: Path) -> None:
    reliability_path = tmp_path / "reliability.parquet"
    pytest.importorskip("pyarrow")
    _reliability().to_parquet(reliability_path, index=False)
    out = tmp_path / "pilot_feature_exclusions.json"
    assert (
        make_feature_exclusions.main(["--reliability", str(reliability_path), "--out", str(out)])
        == 0
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["counts"]["s1"] == {"features": 3, RULE_DEGENERATE: 1, RULE_LOW_ICC: 1}
    loaded = load_feature_exclusions(
        out, reliability=_reliability(), reliability_path=reliability_path
    )
    assert loaded["s2"] == frozenset({"feature_marginal__b__sigma_1__jsd__q50"})

    changed = _reliability()
    changed.loc[2, "icc"] = 0.5
    with pytest.raises(FeatureExclusionError, match="does not match"):
        load_feature_exclusions(out, reliability=changed)
    changed.to_parquet(reliability_path, index=False)
    with pytest.raises(FeatureExclusionError, match="was not derived"):
        load_feature_exclusions(out, reliability_path=reliability_path)


def test_reliability_without_degeneracy_flag_is_rejected() -> None:
    with pytest.raises(FeatureExclusionError, match="is_degenerate"):
        derive_feature_exclusions(_reliability().drop(columns="is_degenerate"))
