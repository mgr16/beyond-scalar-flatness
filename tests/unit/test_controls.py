from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import src.experiments.controls as controls_module
from src.experiments.controls import (
    PRIMARY_TOP_FEATURES,
    ControlArtifactError,
    RandomLabelControlsMissing,
    build_random_label_plan,
    build_reliability_table,
    canonical_profile_seconds,
    deterministic_within_cell_shuffle,
    feature_bootstrap_standard_errors,
    feature_drift_rows,
    load_control_settings,
    pixel_destroyed_probe,
    random_probe,
    register_random_label_records,
    require_random_label_records,
    stratified_select_per_stratum,
)
from src.functional_metrics.fused_eval import FixedBatch
from src.loss_profiles.features_v1 import FROZEN_FAMILY_SIGMAS, load_feature_spec
from src.utils.config import canonical_json, config_hash
from src.utils.registry import RunRecord, RunRegistry, RunStatus
from src.utils.seeds import MASTER_SEED, SeedDeriver


def _record(
    run_id: str,
    *,
    cell_id: str,
    stratum: str,
    seed: int,
    artifact_paths: dict[str, str] | None = None,
) -> RunRecord:
    architecture = "mlp" if stratum.endswith("mlp") else "cnn_small"
    config = {
        "experiment": "pilot",
        "population_role": "canonical",
        "architecture": architecture,
        "optimizer": "sgd",
        "lr": 0.03,
        "weight_decay": 0.0,
        "batch_size": 64,
        "label_smoothing": 0.0,
        "label_noise": 0.0,
        "n_train": 5000,
        "dataset": {"name": "fmnist", "root": "artifacts/data"},
    }
    return RunRecord(
        run_id=run_id,
        config_hash=config_hash(config),
        code_sha="code-sha",
        seed=seed,
        status=RunStatus.DONE,
        cell_id=cell_id,
        stratum=stratum,
        config_json=canonical_json(config),
        artifact_paths=artifact_paths or {},
        created_at="2026-07-17T00:00:00Z",
        updated_at="2026-07-17T00:00:00Z",
        finished_at="2026-07-17T00:00:00Z",
    )


def _population() -> list[RunRecord]:
    records: list[RunRecord] = []
    for stratum in ("fmnist-cnn_small", "fmnist-mlp"):
        for cell in range(4):
            for seed in range(3):
                records.append(
                    _record(
                        f"{stratum}-{cell}-{seed}",
                        cell_id=f"{stratum}-cell-{cell}",
                        stratum=stratum,
                        seed=seed,
                    )
                )
    return records


def test_load_pilot_records_uses_strict_manifest_minus_validated_exclusions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_ids = [f"run-{index:03d}" for index in range(208)]
    excluded = run_ids[150]
    records = {
        run_id: SimpleNamespace(
            run_id=run_id,
            status=RunStatus.FAILED if run_id == excluded else RunStatus.DONE,
            config={
                "experiment": "pilot",
                "population_role": "canonical",
                "label_noise": 0.2 if index % 4 < 2 else 0.0,
            },
            metadata={"population_role": "canonical"},
            stratum="fmnist-cnn_small" if index % 2 else "fmnist-mlp",
            seed=index % 3,
            cell_id=f"cell-{index:03d}",
        )
        for index, run_id in enumerate(run_ids)
    }

    class FakeRegistry:
        def require(self, run_id: str) -> SimpleNamespace:
            return records[run_id]

    settings = load_control_settings().model_copy(
        update={
            "pilot_run_ids_path": tmp_path / "pilot_run_ids.json",
            "pilot_exclusions_path": tmp_path / "pilot_exclusions.json",
        }
    )
    settings.pilot_run_ids_path.write_text(json.dumps(run_ids), encoding="utf-8")
    monkeypatch.setattr(
        controls_module,
        "load_pilot_exclusions",
        lambda *_args: {excluded: object()},
    )

    eligible = controls_module.load_pilot_records(  # type: ignore[arg-type]
        settings,
        FakeRegistry(),
    )
    assert [record.run_id for record in eligible] == [
        run_id for run_id in run_ids if run_id != excluded
    ]

    monkeypatch.setattr(
        controls_module,
        "load_pilot_exclusions",
        lambda *_args: {"failed-outside-frozen-pilot": object()},
    )
    with pytest.raises(ControlArtifactError, match="absent from the frozen"):
        controls_module.load_pilot_records(  # type: ignore[arg-type]
            settings,
            FakeRegistry(),
        )

    settings.pilot_run_ids_path.write_text(
        json.dumps([*run_ids[:-1], run_ids[0]]),
        encoding="utf-8",
    )
    with pytest.raises(ControlArtifactError, match="duplicates"):
        controls_module.load_pilot_records(  # type: ignore[arg-type]
            settings,
            FakeRegistry(),
        )


def test_load_pilot_records_rejects_exclusions_in_frozen_subsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_ids = [f"run-{index:03d}" for index in range(208)]
    records = {
        run_id: SimpleNamespace(
            run_id=run_id,
            status=RunStatus.DONE,
            config={
                "experiment": "pilot",
                "population_role": "canonical",
                "label_noise": 0.2 if index % 4 < 2 else 0.0,
            },
            metadata={"population_role": "canonical"},
            stratum="fmnist-cnn_small" if index % 2 else "fmnist-mlp",
            seed=index % 3,
            cell_id=f"cell-{index:03d}",
        )
        for index, run_id in enumerate(run_ids)
    }

    class FakeRegistry:
        def require(self, run_id: str) -> SimpleNamespace:
            return records[run_id]

    settings = load_control_settings().model_copy(
        update={
            "pilot_run_ids_path": tmp_path / "pilot_run_ids.json",
            "pilot_exclusions_path": tmp_path / "pilot_exclusions.json",
        }
    )
    settings.pilot_run_ids_path.write_text(json.dumps(run_ids), encoding="utf-8")

    records[run_ids[0]].status = RunStatus.FAILED
    monkeypatch.setattr(
        controls_module,
        "load_pilot_exclusions",
        lambda *_args: {run_ids[0]: object()},
    )
    with pytest.raises(ControlArtifactError, match="family-C first-30"):
        controls_module.load_pilot_records(  # type: ignore[arg-type]
            settings,
            FakeRegistry(),
        )

    matched = run_ids[200]
    records[run_ids[0]].status = RunStatus.DONE
    records[matched].status = RunStatus.FAILED
    records[matched].config["population_role"] = "matched_loss"
    records[matched].metadata["population_role"] = "matched_loss"
    monkeypatch.setattr(
        controls_module,
        "load_pilot_exclusions",
        lambda *_args: {matched: object()},
    )
    with pytest.raises(ControlArtifactError, match="matched"):
        controls_module.load_pilot_records(  # type: ignore[arg-type]
            settings,
            FakeRegistry(),
        )


def test_control_orchestrator_budget_keeps_excluded_manifest_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eligible = SimpleNamespace(
        run_id="eligible",
        config={"population_role": "canonical"},
        cell_id="cell",
        seed=0,
    )
    excluded = SimpleNamespace(
        run_id="excluded",
        config={"population_role": "canonical"},
        cell_id="cell",
        seed=1,
    )
    fake_registry = SimpleNamespace()
    monkeypatch.setattr(controls_module, "RunRegistry", lambda _path: fake_registry)
    monkeypatch.setattr(
        controls_module,
        "_validated_pilot_manifest",
        lambda *_args: ([eligible, excluded], {"excluded": object()}),
    )
    monkeypatch.setattr(controls_module, "load_feature_spec", lambda _path: object())

    orchestrator = controls_module.ControlOrchestrator(
        load_control_settings(),
        control_code_sha="controls-code",
    )

    assert orchestrator.pilot_run_ids == ["eligible", "excluded"]
    assert [record.run_id for record in orchestrator.records] == ["eligible"]


def _profile(
    run_id: str = "run",
    directions: int = 64,
    *,
    config_hash_value: str = "config-hash",
    code_sha: str = "code-sha",
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for replicate_id in (0, 1, 2):
        for family, sigmas in FROZEN_FAMILY_SIGMAS.items():
            for sigma in sigmas:
                for delta_idx in range(directions):
                    scale = (1.0 + replicate_id * 0.03) * sigma * (delta_idx + 1)
                    rows.append(
                        {
                            "run_id": run_id,
                            "family": family,
                            "sigma": sigma,
                            "delta_idx": delta_idx,
                            "replicate_id": replicate_id,
                            "delta_loss": scale**2,
                            "jsd": scale / (1.0 + scale),
                            "l2_logits": scale,
                            "cos": scale**1.5,
                            "dmargin": np.log1p(scale),
                            "disagree": min(scale, 1.0),
                            "kl_sym": scale**0.5,
                            "config_hash": config_hash_value,
                            "code_sha": code_sha,
                        }
                    )
    return pd.DataFrame.from_records(rows)


def test_shuffle_is_a_reproducible_derangement_inside_each_cell() -> None:
    records = _population()
    first = deterministic_within_cell_shuffle(records, 91)
    second = deterministic_within_cell_shuffle(records, 91)

    assert [(a.run_id, b.run_id) for a, b in first] == [(a.run_id, b.run_id) for a, b in second]
    assert all(left.run_id != right.run_id for left, right in first)
    assert all(left.cell_id == right.cell_id for left, right in first)
    selected = stratified_select_per_stratum(records, 5)
    assert pd.Series(record.stratum for record in selected).value_counts().to_dict() == {
        "fmnist-cnn_small": 5,
        "fmnist-mlp": 5,
    }


def test_symmetry_selection_uses_configured_count_per_stratum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator = controls_module.ControlOrchestrator.__new__(controls_module.ControlOrchestrator)
    orchestrator.canonical = _population()
    orchestrator.settings = SimpleNamespace(
        selection=SimpleNamespace(symmetry_models_per_stratum=5)
    )
    observed: dict[str, object] = {}

    def select(records: list[RunRecord], count_per_stratum: int) -> list[RunRecord]:
        observed["records"] = records
        observed["count_per_stratum"] = count_per_stratum
        return []

    monkeypatch.setattr(controls_module, "stratified_select_per_stratum", select)

    assert orchestrator._symmetry_rows() == []
    assert observed == {
        "records": orchestrator.canonical,
        "count_per_stratum": 5,
    }


def test_probe_controls_are_deterministic_and_pixel_permutation_preserves_values() -> None:
    inputs = torch.arange(24, dtype=torch.float32).reshape(2, 1, 3, 4) / 24
    probe = FixedBatch(inputs, None)

    random_first = random_probe(probe, seed=3)
    random_second = random_probe(probe, seed=3)
    assert torch.equal(random_first.inputs, random_second.inputs)
    assert not torch.equal(random_first.inputs, inputs)

    destroyed = pixel_destroyed_probe(probe, seed=4)
    assert destroyed.inputs.shape == inputs.shape
    assert not torch.equal(destroyed.inputs, inputs)
    torch.testing.assert_close(
        torch.sort(destroyed.inputs.flatten(1), dim=1).values,
        torch.sort(inputs.flatten(1), dim=1).values,
    )


def test_random_label_plan_has_eight_balanced_materializable_cells_and_fails_closed(
    tmp_path: Path,
) -> None:
    settings = load_control_settings().model_copy(
        update={
            "registry_path": tmp_path / "runs.parquet",
            "outputs": load_control_settings().outputs.model_copy(
                update={"random_label_plan": tmp_path / "random-plan.json"}
            ),
        }
    )
    plan = build_random_label_plan(_population(), settings)

    assert len(plan["entries"]) == 8
    strata = [entry["source_stratum"] for entry in plan["entries"]]
    assert pd.Series(strata).value_counts().to_dict() == {
        "fmnist-cnn_small": 4,
        "fmnist-mlp": 4,
    }
    for entry in plan["entries"]:
        scientific = entry["scientific_config"]
        assert scientific["label_protocol"] == "iid_uniform_10"
        assert scientific["random_label_fraction"] == 1.0
        assert scientific["control_plan_id"] == plan["control_plan_id"]
        assert "random_label_seed" not in scientific
    with pytest.raises(RandomLabelControlsMissing, match="not trained"):
        require_random_label_records(plan, settings, RunRegistry(settings.registry_path))

    registry = RunRegistry(settings.registry_path)
    registered = register_random_label_records(plan, registry, code_sha="controls-code")
    assert len(registered) == 8
    assert all(record.status is RunStatus.PENDING for record in registered)
    for record in registered:
        expected = SeedDeriver(record.run_id, MASTER_SEED).many(
            "model_init",
            "training",
            "loader",
            "train_subset",
            "random_labels",
            "label_noise",
            "train_eval",
            "canonical_probe",
        )
        assert record.derived_seeds == expected


def test_feature_drift_marks_only_frozen_primary_features_as_top() -> None:
    source = _record("source", cell_id="cell", stratum="fmnist-mlp", seed=0)
    primary = next(iter(PRIMARY_TOP_FEATURES))
    other = "feature_marginal__a__sigma_0p01__jsd__q50"
    original = {primary: 0.2, other: 0.4, "profile_hash": "source-profile"}
    controlled = {primary: 0.3, other: 0.2, "profile_hash": "control-profile"}

    rows = feature_drift_rows(
        original,
        controlled,
        source=source,
        control_run_id="control",
        control_type="exact_symmetry",
        attack="relu_rescale_alpha_2",
        floor=1e-8,
        control_config_hash="control-config",
        control_code_sha="control-code",
        seed=8,
        seed_purpose="relu-rescale-alpha-2",
        n_directions=64,
    )

    by_feature = {row["feature"]: row for row in rows}
    assert by_feature[primary]["family"] == "B"
    assert by_feature[primary]["is_top_feature"] is True
    assert by_feature[other]["is_top_feature"] is False
    assert by_feature[primary]["relative_drift"] == pytest.approx(1 / 3)


def test_feature_bootstrap_materializes_finite_se_for_features_v1() -> None:
    errors = feature_bootstrap_standard_errors(
        _profile(),
        load_feature_spec(),
        stratum="fmnist-mlp",
        n_directions=64,
        n_bootstrap=3,
        seed=7,
    )

    assert errors
    assert set(errors) >= PRIMARY_TOP_FEATURES
    assert all(np.isfinite(value) and value >= 0.0 for value in errors.values())
    assert any(value > 0.0 for value in errors.values())


@pytest.mark.parquet
def test_reliability_producer_emits_complete_per_stratum_schema_hook(
    tmp_path: Path,
) -> None:
    settings = load_control_settings()
    settings = settings.model_copy(
        update={
            "profile_dir": tmp_path,
            "selection": settings.selection.model_copy(
                update={"reliability_models_per_stratum": 2}
            ),
            "reliability": settings.reliability.model_copy(update={"n_bootstrap": 0}),
        }
    )
    records: list[RunRecord] = []
    for stratum_index, stratum in enumerate(("fmnist-cnn_small", "fmnist-mlp")):
        for target in range(2):
            run_id = f"reliability-{stratum_index}-{target}"
            path = tmp_path / f"raw_{run_id}.parquet"
            record = _record(
                run_id,
                cell_id=f"cell-{stratum_index}-{target}",
                stratum=stratum,
                seed=target,
                artifact_paths={"profile": str(path)},
            )
            profile = _profile(
                run_id,
                config_hash_value=record.config_hash,
                code_sha=record.code_sha,
            )
            factor = 1.0 + target * 0.4 + stratum_index * 0.2
            for column in ("delta_loss", "jsd", "l2_logits", "cos", "dmargin", "kl_sym"):
                profile[column] = profile[column] * factor
            profile.to_parquet(path, index=False)
            records.append(record)

    table = build_reliability_table(
        records,
        settings,
        spec=load_feature_spec(),
        control_code_sha="controls-code",
    )

    assert set(table["stratum"]) == {"fmnist-cnn_small", "fmnist-mlp"}
    assert table["feature"].str.startswith("feature_").all()
    assert set(table["n_targets"]) == {2}
    assert set(table["n_raters"]) == {3}
    assert set(table["reliability_complete"]) == {True}
    assert set(table["control_code_sha"]) == {"controls-code"}
    assert table["source_config_hashes_hash"].str.len().eq(64).all()
    assert table["is_degenerate"].dtype == bool
    assert set(table["n_canonical_runs"]) == {2}
    assert (table.loc[~table["is_degenerate"], "degenerate_reason"] == "").all()
    disagree = table.loc[table["feature"] == "feature_marginal__b__sigma_0p001__disagree__q50"]
    assert disagree["degenerate_reason"].tolist() == ["canonical_dev_constant"] * 2
    both = table.loc[
        table["degenerate_reason"] == "icc_replicates_constant,canonical_dev_constant", "icc"
    ]
    assert not both.empty and (both == 1.0).all()


def test_cost_ledger_uses_only_labeled_positive_canonical_attempts() -> None:
    events = [
        {
            "phase": "canonical_ab",
            "elapsed_seconds": 2.5,
            "rows_added": 128,
        },
        {
            "phase": "canonical_ab",
            "elapsed_seconds": 0.2,
            "rows_added": 0,
        },
        {"phase": "addons", "elapsed_seconds": 30.0, "rows_added": 500},
    ]
    assert canonical_profile_seconds(events, run_id="run", n_directions=8) == 2.5

    with pytest.raises(ControlArtifactError, match="no phase label"):
        canonical_profile_seconds(
            [{"elapsed_seconds": 4.0, "rows_added": 128}],
            run_id="run",
            n_directions=8,
        )
