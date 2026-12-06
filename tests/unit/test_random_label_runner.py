from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import src.experiments.controls as controls_module
from scripts.train_random_label_controls import _validated_config_path
from src.experiments import random_label_runner
from src.experiments.controls import (
    RandomLabelControlsMissing,
    build_random_label_plan,
    load_control_settings,
    register_random_label_records,
    require_random_label_records,
    validate_random_label_artifacts,
    validate_random_label_checkpoint,
)
from src.experiments.random_label_runner import (
    RandomLabelArtifacts,
    generate_random_labels,
    run_random_label_controls,
)
from src.utils.environment import event_numeric_fields
from src.utils.registry import RunRecord, RunRegistry, RunStatus


def _source_config(*, architecture: str) -> dict[str, Any]:
    return {
        "experiment": "pilot",
        "population_role": "canonical",
        "architecture": architecture,
        "optimizer": "sgd",
        "lr_level": "low",
        "lr": 0.03,
        "momentum": 0.9,
        "weight_decay": 0.0,
        "batch_size": 64,
        "label_smoothing": 0.0,
        "label_noise": 0.0,
        "n_train": 5_000,
        "epochs": 40,
        "scheduler": "cosine",
        "loss": "cross_entropy",
        "amp": False,
        "dataset": {
            "name": "fmnist",
            "root": "artifacts/data",
            "download": False,
            "split_seed": 20_260_716,
            "probe_pool_size": 2_048,
            "val_sanity_size": 2_048,
        },
    }


def _registered_plan(tmp_path: Path) -> tuple[Any, dict[str, Any], RunRegistry, list[RunRecord]]:
    base = load_control_settings()
    settings = base.model_copy(
        update={
            "registry_path": tmp_path / "runs.parquet",
            "pilot_run_ids_path": tmp_path / "pilot_run_ids.json",
            "pilot_exclusions_path": tmp_path / "pilot_exclusions.json",
            "profile_dir": tmp_path / "profiles",
            "profile_runtime_ledger": tmp_path / "profile_runtime.jsonl",
            "control_runtime_ledger": tmp_path / "control_runtime.jsonl",
            "outputs": base.outputs.model_copy(
                update={"random_label_plan": tmp_path / "random_label_plan.json"}
            ),
            "profiles": base.profiles.model_copy(update={"device": "cpu"}),
        }
    )
    registry = RunRegistry(settings.registry_path)
    sources: list[RunRecord] = []
    for architecture in ("cnn_small", "mlp"):
        for index in range(4):
            record = registry.register(
                _source_config(architecture=architecture),
                seed=index,
                code_sha="pilot-code",
                cell_id=f"{architecture}-cell-{index}",
                stratum=f"fmnist-{architecture}",
                metadata={"population_role": "canonical"},
            )
            registry.mark_done(record.run_id)
            sources.append(registry.require(record.run_id))
    settings.pilot_run_ids_path.write_text(
        json.dumps([record.run_id for record in sources]),
        encoding="utf-8",
    )
    settings.pilot_exclusions_path.write_text(
        json.dumps({"schema_version": 1, "exclusions": []}),
        encoding="utf-8",
    )
    plan = build_random_label_plan(sources, settings)
    settings.outputs.random_label_plan.write_text(json.dumps(plan), encoding="utf-8")
    controls = register_random_label_records(plan, registry, code_sha="controls-code")
    return settings, plan, registry, controls


def _allow_compact_pilot_manifest(
    monkeypatch: pytest.MonkeyPatch,
    settings: Any,
    registry: RunRegistry,
) -> None:
    run_ids = json.loads(settings.pilot_run_ids_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(
        random_label_runner,
        "load_pilot_records",
        lambda _settings, _registry: [registry.require(run_id) for run_id in run_ids],
    )


def _checkpoint_config(record: RunRecord) -> dict[str, Any]:
    config = record.config
    return {
        "run_id": record.run_id,
        "epochs": int(config["epochs"]),
        "optimizer": str(config["optimizer"]),
        "lr": float(config["lr"]),
        "learning_rate": float(config["lr"]),
        "momentum": float(config["momentum"]),
        "weight_decay": float(config["weight_decay"]),
        "adamw_betas": [0.9, 0.999],
        "adamw_eps": 1e-8,
        "scheduler": str(config["scheduler"]),
        "min_lr": 0.0,
        "loss": str(config["loss"]),
        "label_smoothing": float(config["label_smoothing"]),
        "amp": bool(config["amp"]),
        "device": "cpu",
        "seed": int(record.derived_seeds["training"]),
        "deterministic": True,
        "target_train_ce": None,
        "checkpoint_name": "checkpoint.pt",
        "log_name": "train.jsonl",
        "metrics_name": "metrics.json",
    }


def _valid_checkpoint_payload(record: RunRecord, *, epochs_completed: int = 1) -> dict[str, Any]:
    model = controls_module.build_run_model(record)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(record.config["lr"]),
        momentum=float(record.config["momentum"]),
        weight_decay=float(record.config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(record.config["epochs"]),
    )
    for _ in range(epochs_completed):
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    status = "done" if epochs_completed == int(record.config["epochs"]) else "running"
    return {
        "epochs_completed": epochs_completed,
        "epoch": epochs_completed,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": {},
        "rng_state": {
            "python": random.getstate(),
            "numpy": {
                "algorithm": algorithm,
                "keys": keys.tolist(),
                "position": int(position),
                "has_gauss": int(has_gauss),
                "cached_gaussian": float(cached_gaussian),
            },
            "torch": torch.get_rng_state(),
        },
        "loader_generator_states": {"train": torch.Generator().manual_seed(7).get_state()},
        "history": [{"epoch": epoch} for epoch in range(1, epochs_completed + 1)],
        "metrics": {
            "run_id": record.run_id,
            "epochs_completed": epochs_completed,
            "status": status,
        },
        "config": _checkpoint_config(record),
    }


def test_random_labels_are_reproducible_and_independent_of_clean_targets() -> None:
    clean = np.arange(100_000, dtype=np.int64) % 10

    first = generate_random_labels(clean, seed=981)
    repeated = generate_random_labels(clean, seed=981)
    other = generate_random_labels(clean, seed=982)

    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, other)
    assert first.dtype == np.int64
    assert int(first.min()) == 0
    assert int(first.max()) == 9
    assert float(np.mean(first == clean)) == pytest.approx(0.1, abs=0.01)


@pytest.mark.parquet
def test_done_records_require_all_real_artifact_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, plan, registry, _ = _registered_plan(tmp_path)
    _allow_compact_pilot_manifest(monkeypatch, settings, registry)
    calls: list[str] = []
    monkeypatch.setattr(random_label_runner, "require_training_code_sha", lambda sha: sha)
    monkeypatch.setattr(random_label_runner, "load_training_pool", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        random_label_runner, "validate_random_label_artifacts", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        controls_module, "validate_random_label_artifacts", lambda *args, **kwargs: None
    )

    def _fake_execute(
        record: RunRecord,
        *args: Any,
        **kwargs: Any,
    ) -> RandomLabelArtifacts:
        calls.append(record.run_id)
        paths = {
            name: tmp_path / f"{record.run_id}-{name}.artifact"
            for name in ("checkpoint", "metrics", "outcomes", "runtime", "profile")
        }
        for path in paths.values():
            path.touch()
        return RandomLabelArtifacts(**paths, epochs_completed=40)

    monkeypatch.setattr(random_label_runner, "_execute_one", _fake_execute)

    first = run_random_label_controls(settings, resume=True)
    second = run_random_label_controls(settings, resume=True)

    assert len(first) == len(second) == 8
    assert len(calls) == 8
    assert all(record.gpu_hours == 0.0 for record in second)
    assert all(
        registry.require(source).gpu_hours > 0.0
        for source in {str(record.metadata["budget_charge_run_id"]) for record in second}
    )
    required = require_random_label_records(plan, settings, registry)
    assert [record.run_id for record in required] == [record.run_id for record in second]


@pytest.mark.parquet
def test_execution_missing_artifact_fails_before_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, _, registry, _ = _registered_plan(tmp_path)
    _allow_compact_pilot_manifest(monkeypatch, settings, registry)
    monkeypatch.setattr(random_label_runner, "require_training_code_sha", lambda sha: sha)
    monkeypatch.setattr(random_label_runner, "load_training_pool", lambda *args, **kwargs: object())

    def _fake_execute(
        record: RunRecord,
        *args: Any,
        **kwargs: Any,
    ) -> RandomLabelArtifacts:
        paths = {
            name: tmp_path / f"{record.run_id}-{name}.artifact"
            for name in ("checkpoint", "metrics", "outcomes", "runtime", "profile")
        }
        for name, path in paths.items():
            if name != "profile":
                path.touch()
        return RandomLabelArtifacts(**paths, epochs_completed=40)

    monkeypatch.setattr(random_label_runner, "_execute_one", _fake_execute)

    with pytest.raises(RandomLabelControlsMissing, match=r"did not produce artifacts:.*profile"):
        run_random_label_controls(settings, resume=True)

    statuses = [
        record.status
        for record in registry.records()
        if record.config.get("population_role") == "random_labels"
    ]
    assert statuses.count(RunStatus.FAILED) == 1
    assert RunStatus.DONE not in statuses


@pytest.mark.parquet
def test_empty_placeholder_artifacts_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, _, _, controls = _registered_plan(tmp_path)
    record = controls[0]
    monkeypatch.chdir(tmp_path)
    checkpoint_dir = Path("artifacts/checkpoints") / record.run_id
    checkpoint_dir.mkdir(parents=True)
    metrics_dir = Path("artifacts/metrics")
    metrics_dir.mkdir(parents=True)
    settings.profile_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "checkpoint": checkpoint_dir / "checkpoint.pt",
        "metrics": checkpoint_dir / "metrics.json",
        "outcomes": metrics_dir / f"outcomes_{record.run_id}.parquet",
        "runtime": metrics_dir / f"runtime_{record.run_id}.json",
        "profile": settings.profile_dir / f"raw_{record.run_id}.parquet",
    }
    for path in paths.values():
        path.touch()
    paths["outcomes"].write_bytes(b"opaque-outcome-placeholder")

    with pytest.raises(RandomLabelControlsMissing, match="invalid random-label checkpoint"):
        validate_random_label_artifacts(record, settings, artifact_paths=paths)


@pytest.mark.parquet
def test_empty_outcome_artifact_is_rejected_without_opening_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, _, _, controls = _registered_plan(tmp_path)
    record = controls[0]
    monkeypatch.chdir(tmp_path)
    checkpoint_dir = Path("artifacts/checkpoints") / record.run_id
    checkpoint_dir.mkdir(parents=True)
    metrics_dir = Path("artifacts/metrics")
    metrics_dir.mkdir(parents=True)
    settings.profile_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "checkpoint": checkpoint_dir / "checkpoint.pt",
        "metrics": checkpoint_dir / "metrics.json",
        "outcomes": metrics_dir / f"outcomes_{record.run_id}.parquet",
        "runtime": metrics_dir / f"runtime_{record.run_id}.json",
        "profile": settings.profile_dir / f"raw_{record.run_id}.parquet",
    }
    for path in paths.values():
        path.touch()

    with pytest.raises(RandomLabelControlsMissing, match="empty outcomes artifact"):
        validate_random_label_artifacts(record, settings, artifact_paths=paths)


def test_foreign_checkpoint_is_rejected_before_resume(tmp_path: Path) -> None:
    _, _, _, controls = _registered_plan(tmp_path)
    record = controls[0]
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "epochs_completed": 0,
            "model_state_dict": {},
            "history": [],
            "metrics": {},
            "config": {
                "run_id": "foreign-run",
                "epochs": int(record.config["epochs"]),
                "optimizer": record.config["optimizer"],
                "lr": record.config["lr"],
                "momentum": record.config["momentum"],
                "weight_decay": record.config["weight_decay"],
                "scheduler": record.config["scheduler"],
                "loss": record.config["loss"],
                "label_smoothing": record.config["label_smoothing"],
                "amp": record.config["amp"],
                "seed": record.derived_seeds["training"],
            },
        },
        checkpoint,
    )

    with pytest.raises(RandomLabelControlsMissing, match="checkpoint run_id drift"):
        validate_random_label_checkpoint(record, checkpoint, require_complete=False)


def test_valid_checkpoint_has_complete_resume_lineage(tmp_path: Path) -> None:
    _, _, _, controls = _registered_plan(tmp_path)
    record = controls[0]
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(_valid_checkpoint_payload(record), checkpoint)

    assert validate_random_label_checkpoint(record, checkpoint, require_complete=False) == 1


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("empty_model", "nonempty model_state_dict"),
        ("missing_optimizer", "optimizer_state_dict"),
        ("bad_history", "history epochs are not sequential"),
    ),
)
def test_structurally_incomplete_checkpoint_is_rejected(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    _, _, _, controls = _registered_plan(tmp_path)
    record = controls[0]
    payload = _valid_checkpoint_payload(record)
    if mutation == "empty_model":
        payload["model_state_dict"] = {}
    elif mutation == "missing_optimizer":
        payload.pop("optimizer_state_dict")
    else:
        payload["history"] = [{}]
    checkpoint = tmp_path / f"{mutation}.pt"
    torch.save(payload, checkpoint)

    with pytest.raises(RandomLabelControlsMissing, match=message):
        validate_random_label_checkpoint(record, checkpoint, require_complete=False)


def test_checkpoint_with_nonfinite_model_state_is_rejected(tmp_path: Path) -> None:
    _, _, _, controls = _registered_plan(tmp_path)
    record = controls[0]
    payload = _valid_checkpoint_payload(record)
    state = dict(payload["model_state_dict"])
    name = next(key for key, value in state.items() if value.is_floating_point())
    corrupted = state[name].clone()
    corrupted.reshape(-1)[0] = float("nan")
    state[name] = corrupted
    payload["model_state_dict"] = state
    checkpoint = tmp_path / "nonfinite.pt"
    torch.save(payload, checkpoint)

    with pytest.raises(RandomLabelControlsMissing, match="non-finite tensor"):
        validate_random_label_checkpoint(record, checkpoint, require_complete=False)


def test_registered_random_label_records_reject_derived_seed_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, plan, registry, records = _registered_plan(tmp_path)
    drifted = []
    for record in records:
        seeds = dict(record.derived_seeds)
        seeds["training"] += 1
        drifted.append(record.model_copy(update={"derived_seeds": seeds}))
    monkeypatch.setattr(registry, "records", lambda: drifted)

    with pytest.raises(controls_module.ControlArtifactError, match="derived seeds drift"):
        require_random_label_records(plan, settings, registry)


def test_lockbox_config_is_rejected_before_read() -> None:
    path = Path("artifacts/LOCKBOX/controls.yaml")

    with pytest.raises(controls_module.ControlArtifactError, match="LOCKBOX config path"):
        _validated_config_path(path)
    with pytest.raises(controls_module.ControlArtifactError, match="LOCKBOX path"):
        load_control_settings(path)


def test_symlinked_lockbox_config_is_rejected_before_read(tmp_path: Path) -> None:
    target = tmp_path / "LOCKBOX" / "controls.yaml"
    target.parent.mkdir()
    target.write_text("this content must not be parsed\n", encoding="utf-8")
    alias = tmp_path / "controls.yaml"
    alias.symlink_to(target)

    with pytest.raises(controls_module.ControlArtifactError, match="LOCKBOX config path"):
        _validated_config_path(alias)
    with pytest.raises(controls_module.ControlArtifactError, match="LOCKBOX path"):
        load_control_settings(alias)


@pytest.mark.parquet
def test_stale_attempt_hours_are_required_and_reconciliation_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, _, registry, controls = _registered_plan(tmp_path)
    _allow_compact_pilot_manifest(monkeypatch, settings, registry)
    record = controls[0]
    assert registry.claim(record.run_id)
    running = registry.require(record.run_id)
    source_id = str(running.metadata["budget_charge_run_id"])

    with pytest.raises(RuntimeError, match="requires audited --stale-attempt-hours"):
        run_random_label_controls(settings, resume=True, requeue_running=True)

    random_label_runner._reconcile_stale_attempt(
        registry,
        settings,
        running,
        audited_hours=0.125,
    )
    charged_once = registry.require(source_id).gpu_hours
    random_label_runner._reconcile_stale_attempt(
        registry,
        settings,
        running,
        audited_hours=0.125,
    )

    assert charged_once == pytest.approx(0.125)
    assert registry.require(source_id).gpu_hours == pytest.approx(charged_once)
    events = [
        json.loads(line)
        for line in settings.control_runtime_ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == [
        "t17_stale_reconciliation_prepared",
        "t17_stale_reconciliation_committed",
    ]


@pytest.mark.parquet
def test_frozen_projection_stops_before_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, _, registry, controls = _registered_plan(tmp_path)
    _allow_compact_pilot_manifest(monkeypatch, settings, registry)
    source_id = str(controls[0].metadata["budget_charge_run_id"])
    projected_reserve = len(controls) * random_label_runner.RANDOM_LABEL_RUN_RESERVE_HOURS
    cap = settings.budget.accelerator_hours * (1.0 + settings.budget.allowance_fraction)
    registry.add_gpu_hours(source_id, cap - projected_reserve + 0.001)
    monkeypatch.setattr(
        random_label_runner,
        "require_training_code_sha",
        lambda _sha: pytest.fail("provenance guard must run only after projected budget gate"),
    )

    with pytest.raises(RuntimeError, match="projected pilot budget would exceed"):
        run_random_label_controls(settings, resume=True)

    assert all(registry.require(record.run_id).status is RunStatus.PENDING for record in controls)


@pytest.mark.parquet
def test_runtime_payload_accumulates_attempts_and_ledger_is_append_only(tmp_path: Path) -> None:
    settings, _, _, controls = _registered_plan(tmp_path)
    first_record = controls[0].model_copy(update={"attempt": 1})
    first = random_label_runner._cumulative_runtime_payload(
        {},
        record=first_record,
        status="profile_failed",
        error="RuntimeError: interrupted",
        device=torch.device("cpu"),
        epochs_completed=40,
        attempt_seconds=12.0,
        training_seconds=8.0,
        outcomes_seconds=1.0,
        profile_seconds=3.0,
        data=None,
    )
    second_record = controls[0].model_copy(update={"attempt": 2})
    second = random_label_runner._cumulative_runtime_payload(
        first,
        record=second_record,
        status="done",
        error=None,
        device=torch.device("cpu"),
        epochs_completed=40,
        attempt_seconds=4.0,
        training_seconds=0.5,
        outcomes_seconds=1.0,
        profile_seconds=2.5,
        data=None,
    )
    numeric = event_numeric_fields(None, numerics_mode="p1_legacy")
    random_label_runner._append_attempt_event(settings, first_record, first, numeric)
    random_label_runner._append_attempt_event(settings, second_record, second, numeric)

    assert second["attempt_count"] == 2
    assert second["cumulative_attempt_seconds"] == pytest.approx(16.0)
    assert second["training_seconds"] == pytest.approx(8.5)
    assert second["outcomes_seconds"] == pytest.approx(2.0)
    assert second["profile_seconds"] == pytest.approx(5.5)
    events = settings.control_runtime_ledger.read_text(encoding="utf-8").splitlines()
    assert len(events) == 2
    assert [json.loads(line)["attempt"] for line in events] == [1, 2]
    for line in events:
        payload = json.loads(line)
        assert payload["numerics_mode"] == "p1_legacy"
        assert {"cudnn_allow_tf32", "matmul_allow_tf32", "deterministic"} <= set(payload)
