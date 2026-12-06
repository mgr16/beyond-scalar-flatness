from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.assemble_meta import (
    MetaAssemblyError,
    _restrict_registry,
    assemble_meta,
    constant_columns_by_stratum,
    write_constant_columns,
    write_meta_dataset,
)


def _sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    registry = pd.DataFrame(
        {
            "run_id": ["dev-1", "dev-2", "sealed-1"],
            "config_hash": ["cfg-1", "cfg-2", "cfg-3"],
            "code_sha": ["sha", "sha", "sha"],
            "replicate_id": [0, 0, 0],
            "status": ["done", "done", "done"],
            "cell_id": ["cell-1", "cell-2", "cell-3"],
            "stratum": ["d-a", "d-a", "d-a"],
            "scope": ["DEV", "DEV", "LOCKBOX"],
            "seed": [1, 2, 3],
        }
    )
    lineage = registry[["run_id", "config_hash", "code_sha", "replicate_id"]]
    outcomes = lineage.assign(gap_acc=[0.1, 0.2, 99.0], test_ece=[0.01, 0.02, 99.0])
    baselines = lineage.assign(baseline_norm=[1.0, 2.0, 99.0])
    features = lineage.assign(
        features_version="1.0.0",
        features_spec_hash="spec-hash",
        feature_marginal__a__sigma_0p01__jsd__q50=[0.01, 0.02, 99.0],
    )
    return registry, outcomes, baselines, features


def test_integral_dev_join_excludes_lockbox_and_validates_lineage(tmp_path: Path) -> None:
    registry, outcomes, baselines, features = _sources()
    meta = assemble_meta(registry, outcomes, baselines, features, scope="dev")

    assert meta["run_id"].tolist() == ["dev-1", "dev-2"]
    assert set(meta["meta_scope"]) == {"DEV"}
    assert not meta.isna().any().any()
    assert all(
        len(str(meta[column].iloc[0])) == 64
        for column in (
            "meta_registry_hash",
            "meta_outcomes_hash",
            "meta_baselines_hash",
            "meta_features_hash",
        )
    )

    destination = tmp_path / "meta.parquet"
    write_meta_dataset(meta, destination, resume=True)
    write_meta_dataset(meta, destination, resume=True)
    resumed = pd.read_parquet(destination)
    assert resumed["run_id"].tolist() == ["dev-1", "dev-2"]


def test_dev_join_rejects_lineage_mismatch_and_protected_scope() -> None:
    registry, outcomes, baselines, features = _sources()
    outcomes.loc[outcomes["run_id"] == "dev-1", "config_hash"] = "wrong"
    with pytest.raises(MetaAssemblyError, match="config_hash mismatch"):
        assemble_meta(registry, outcomes, baselines, features)
    with pytest.raises(MetaAssemblyError, match="DEV-only"):
        assemble_meta(registry, outcomes, baselines, features, scope="lockbox")


def test_population_boundary_excludes_other_completed_experiments() -> None:
    registry, _, _, _ = _sources()
    selected = _restrict_registry(registry, ["dev-2", "dev-1"])
    assert set(selected["run_id"]) == {"dev-1", "dev-2"}
    with pytest.raises(MetaAssemblyError, match="missing configured runs"):
        _restrict_registry(registry, ["dev-1", "unknown"])


def test_only_pilot_runs_default_to_dev_without_a_scope_marker() -> None:
    registry, outcomes, baselines, features = _sources()
    unmarked = registry.drop(columns="scope").iloc[:2].copy()
    with pytest.raises(MetaAssemblyError, match="not a pilot run"):
        assemble_meta(unmarked, outcomes, baselines, features)
    by_list = assemble_meta(
        unmarked, outcomes, baselines, features, pilot_run_ids={"dev-1", "dev-2"}
    )
    assert by_list["run_id"].tolist() == ["dev-1", "dev-2"]
    by_config = unmarked.assign(config_json='{"experiment": "pilot"}')
    meta = assemble_meta(by_config, outcomes, baselines, features)
    assert set(meta["meta_scope"]) == {"DEV"}
    other = unmarked.assign(config_json='{"experiment": "p2"}')
    with pytest.raises(MetaAssemblyError, match="not a pilot run"):
        assemble_meta(other, outcomes, baselines, features, pilot_run_ids={"dev-1"})


def test_constant_predictor_columns_are_listed_per_stratum(tmp_path: Path) -> None:
    meta = pd.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "stratum": ["s1", "s1", "s2", "s2"],
            "feature_x": [1.0, 1.0, 1.0, 2.0],
            "feature_y": [0.0, 1.0, 3.0, 3.0],
            "baseline_z": [5.0, 5.0, 5.0, 5.0],
            "gap_acc": [0.1, 0.1, 0.1, 0.1],
        }
    )
    assert constant_columns_by_stratum(meta) == {
        "s1": ["baseline_z", "feature_x"],
        "s2": ["baseline_z", "feature_y"],
    }
    written = write_constant_columns(meta, tmp_path / "meta.parquet")
    assert written.name == "meta_constant_columns.json"
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["constant_in_every_stratum"] == ["baseline_z"]
    assert "gap_acc" not in json.dumps(payload)


def test_main_verifies_the_final_t15_report_before_any_parquet_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.assemble_meta as cli
    from src.statistics.pilot_analysis import AnalysisInputError

    def refuse() -> None:
        raise AnalysisInputError("T18 blocked: power_report.md does not exist")

    def forbidden(*_args: object, **_kwargs: object) -> pd.DataFrame:
        raise AssertionError("read_parquet before the T15 check")

    monkeypatch.setattr(cli, "verify_power_report_precommit", refuse)
    monkeypatch.setattr(cli.pd, "read_parquet", forbidden)
    with pytest.raises(MetaAssemblyError, match="power_report"):
        cli.main([])
