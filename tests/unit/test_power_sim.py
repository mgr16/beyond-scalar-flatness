from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.statistics.power_sim import (
    ClusterStructure,
    PowerSimulationConfig,
    explicit_reliability_evidence,
    generate_synthetic_meta,
    load_reliability_evidence,
    parse_power_report_lineage,
    render_power_report,
    run_power_simulation,
)


def test_synthetic_generator_uses_configured_cluster_and_reliability_inputs() -> None:
    meta = generate_synthetic_meta(
        31,
        0.05,
        reliability=0.8,
        cluster=ClusterStructure(mean_cluster_size=3, cluster_size_jitter=1),
        signal_coefficient=0.7,
        generation_seed=9,
        base_loading_seed=10,
        joint_loading_seed=11,
    )
    assert len(meta) == 31
    assert meta["cell_id"].value_counts().between(2, 4).all()
    assert set(meta["stratum"]) == {"synthetic"}
    assert "gap_synthetic" in meta


def test_power_grid_and_report_are_complete_without_empirical_inputs() -> None:
    config = PowerSimulationConfig(
        reliability=explicit_reliability_evidence(0.8),
        sample_sizes=(24,),
        n_simulations=1,
        n_bootstrap=8,
        outer_splits=3,
        inner_splits=2,
    )
    result = run_power_simulation(config)
    assert len(result.curve) == 12
    assert set(result.curve["target_delta_tau"]) == {0.0, 0.02, 0.05, 0.1}
    assert set(result.curve["stratum"]) == {
        "aggregate",
        "fmnist-cnn_small",
        "fmnist-mlp",
    }
    assert result.curve["power"].between(0.0, 1.0).all()
    assert result.derived_seeds
    report = render_power_report(result)
    assert "No pilot outcome" in report
    assert "432 new runs" in report
    assert "Delta tau=0.02" in report
    assert "MUST NOT unlock T18" in report
    lineage = parse_power_report_lineage(report)
    assert lineage.status == "PROVISIONAL"
    assert lineage.derived_seed_count == len(result.derived_seeds)


def test_final_reliability_plug_in_ignores_degenerate_features(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    rows = []
    for stratum in ("fmnist-mlp", "fmnist-cnn_small"):
        for index, (icc, degenerate) in enumerate(((1.0, True), (1.0, True), (0.8, False))):
            rows.append(
                {
                    "reliability_schema_version": "1.1.0",
                    "reliability_complete": True,
                    "scope": "DEV",
                    "stratum": stratum,
                    "feature": f"feature_joint__b__sigma_1__f{index}",
                    "icc": icc,
                    "is_degenerate": degenerate,
                    "n_targets": 30,
                    "n_raters": 3,
                    "replicate_ids": "0,1,2",
                    "n_directions": 64,
                    "features_version": "1.1.0",
                    "features_spec_hash": "spec",
                    "source_run_ids_hash": "a" * 64,
                    "source_config_hashes_hash": "b" * 64,
                    "source_code_shas_hash": "c" * 64,
                    "control_code_sha": "code",
                    "master_seed": 20_260_716,
                    "seed_purpose": "feature-direction-bootstrap",
                    "derived_seeds_json": '{"run": 1}',
                }
            )
    path = tmp_path / "reliability.parquet"
    pd.DataFrame.from_records(rows).to_parquet(path, index=False)
    evidence = load_reliability_evidence(path)
    assert dict(evidence.by_stratum) == {"fmnist-mlp": 0.8, "fmnist-cnn_small": 0.8}
    assert "non-degenerate" in evidence.description
