"""Operational guard rails of ``run_pilot`` around the frozen population."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.experiments import pilot_runner
from src.experiments.pilot import _fixed_inputs
from src.experiments.pilot_runner import PlannedRun
from src.utils.config import canonical_json, make_run_id
from src.utils.provenance import ProvenanceError
from src.utils.registry import RunRecord, RunRegistry, RunStatus


def _plan(index: int) -> PlannedRun:
    return PlannedRun(
        scientific_config={
            "experiment": "pilot",
            "population_role": "canonical",
            "cell": index,
        },
        seed=0,
        cell_id=f"cell-{index}",
        stratum="fmnist-mlp",
        metadata={"population_role": "canonical", "lhs_attempt": 0},
    )


def _config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "registry_path": str(tmp_path / "runs.parquet"),
        "run_ids_path": str(tmp_path / "pilot_run_ids.json"),
        "exclusions_path": str(tmp_path / "pilot_exclusions.json"),
        "population": {"device": "cpu"},
        "dataset": {"name": "fmnist", "root": str(tmp_path)},
        "controls": {"nonconverged_checkpoint_runs": 0},
        "budget": {"accelerator_hours": 1.0, "allowance_fraction": 0.0},
    }
    base.update(overrides)
    return base


@pytest.fixture(autouse=True)
def _empty_exclusions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pilot_runner, "load_pilot_exclusions", lambda path, registry: {})


def _record(
    index: int,
    *,
    status: RunStatus,
    artifact_paths: dict[str, str] | None = None,
) -> RunRecord:
    config = {
        "experiment": "pilot",
        "population_role": "canonical",
        "label_noise": 0.0,
    }
    return RunRecord(
        run_id=f"run-{index:03d}",
        config_hash=f"config-{index:03d}",
        code_sha="frozen-sha",
        seed=index % 3,
        status=status,
        cell_id=f"cell-{index // 3:03d}",
        stratum="fmnist-mlp",
        config_json=canonical_json(config),
        artifact_paths=artifact_paths or {},
        metadata={"population_role": "canonical", "lhs_attempt": 0},
        created_at="2026-07-18T00:00:00Z",
        updated_at="2026-07-18T00:00:00Z",
        attempt=3 if status is RunStatus.FAILED else 1,
        error="FloatingPointError: non-finite training loss"
        if status is RunStatus.FAILED
        else None,
    )


def _done_artifact_paths(path: Path) -> dict[str, str]:
    return {
        name: str(path)
        for name in (
            "checkpoint",
            "metrics",
            "outcomes",
            "runtime",
            "data_arrays",
            "data_provenance",
        )
    }


def _expect_test_population(monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    monkeypatch.setattr(pilot_runner, "FROZEN_PILOT_RUN_COUNT", size)


@pytest.mark.torch
def test_fixed_inputs_never_alias_readonly_index_arrays() -> None:
    dataset = SimpleNamespace(data=torch.arange(10 * 4 * 4, dtype=torch.uint8).reshape(10, 4, 4))
    indices = np.asarray([7, 2], dtype=np.int64)
    indices.setflags(write=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = _fixed_inputs(dataset, indices)
    expected = dataset.data[torch.tensor([7, 2])].unsqueeze(1).to(torch.float32) / 255.0
    assert torch.equal(values, expected)


@pytest.mark.parquet
def test_resume_requires_every_frozen_id_registered_without_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 1)
    monkeypatch.setattr(
        pilot_runner,
        "plan_pilot_runs",
        lambda config: (_ for _ in ()).throw(AssertionError("resume must not plan")),
    )
    registered: list[Any] = []

    def _record_registration(*args: Any) -> list[Any]:
        registered.append(args)
        return []

    monkeypatch.setattr(pilot_runner, "_register_plans", _record_registration)
    config = _config(tmp_path)
    Path(config["run_ids_path"]).write_text(json.dumps(["someone-else"]), encoding="utf-8")

    with pytest.raises(RuntimeError, match="unregistered IDs"):
        pilot_runner.run_pilot(config, code_sha="cafe", resume=True, register_only=True)
    assert not registered


@pytest.mark.parquet
def test_resume_rejects_tampered_207_id_manifest_without_replanning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    Path(config["run_ids_path"]).write_text(
        json.dumps([f"run-{index:03d}" for index in range(207)]),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pilot_runner,
        "plan_pilot_runs",
        lambda config: (_ for _ in ()).throw(AssertionError("resume must not plan")),
    )

    with pytest.raises(RuntimeError, match=r"found 207 IDs, expected 208"):
        pilot_runner.run_pilot(
            config,
            code_sha="new-amended-head",
            resume=True,
            register_only=True,
        )


@pytest.mark.parquet
@pytest.mark.parametrize("invalid_id", [42, "", " padded"])
def test_resume_rejects_noncanonical_manifest_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_id: object,
) -> None:
    run_ids: list[object] = [f"run-{index:03d}" for index in range(208)]
    run_ids[17] = invalid_id
    config = _config(tmp_path)
    Path(config["run_ids_path"]).write_text(json.dumps(run_ids), encoding="utf-8")
    monkeypatch.setattr(
        pilot_runner,
        "plan_pilot_runs",
        lambda config: (_ for _ in ()).throw(AssertionError("resume must not plan")),
    )

    with pytest.raises(RuntimeError, match="invalid ID at position 17"):
        pilot_runner.run_pilot(
            config,
            code_sha="new-amended-head",
            resume=True,
            register_only=True,
        )


@pytest.mark.parquet
def test_register_only_requires_clean_training_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 1)
    monkeypatch.setattr(pilot_runner, "plan_pilot_runs", lambda config: ([_plan(0)], 0))
    registered: list[Any] = []

    def _record_registration(*args: Any) -> list[Any]:
        registered.append(args)
        return []

    monkeypatch.setattr(pilot_runner, "_register_plans", _record_registration)

    def _dirty(sha: str) -> str:
        raise ProvenanceError("artifact production requires a clean Git worktree")

    monkeypatch.setattr(pilot_runner, "require_training_code_sha", _dirty)
    with pytest.raises(ProvenanceError):
        pilot_runner.run_pilot(
            _config(tmp_path), code_sha="cafe-dirty-beef", resume=False, register_only=True
        )
    assert not registered


@pytest.mark.parquet
def test_first_launch_registers_and_writes_the_frozen_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 1)
    plan = _plan(0)
    monkeypatch.setattr(pilot_runner, "plan_pilot_runs", lambda config: ([plan], 0))
    monkeypatch.setattr(pilot_runner, "require_training_code_sha", lambda sha: sha)
    config = _config(tmp_path)
    frozen_id = make_run_id(plan.scientific_config, plan.seed, "cafe")

    pilot_runner.run_pilot(config, code_sha="cafe", resume=True, register_only=True)

    persisted = json.loads(Path(config["run_ids_path"]).read_text(encoding="utf-8"))
    assert persisted == [frozen_id]
    record = RunRegistry(config["registry_path"]).require(frozen_id)
    assert record.status.value == "pending"


@pytest.mark.parquet
def test_resume_uses_registered_sha_without_plan_register_or_manifest_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 1)
    plan = _plan(0)
    config = _config(tmp_path)
    registry = RunRegistry(config["registry_path"])
    record = pilot_runner._register_plans(registry, [plan], "frozen-sha")[0]
    run_ids_path = Path(config["run_ids_path"])
    original = json.dumps([record.run_id], indent=2) + "\n"
    run_ids_path.write_text(original, encoding="utf-8")
    checked_shas: list[str] = []
    monkeypatch.setattr(
        pilot_runner,
        "plan_pilot_runs",
        lambda config: (_ for _ in ()).throw(AssertionError("resume must not plan")),
    )
    monkeypatch.setattr(
        pilot_runner,
        "_register_plans",
        lambda *args: (_ for _ in ()).throw(AssertionError("resume must not register")),
    )
    monkeypatch.setattr(
        pilot_runner,
        "_write_run_ids",
        lambda *args: (_ for _ in ()).throw(AssertionError("resume must not rewrite IDs")),
    )

    def _record_checked_sha(sha: str) -> str:
        checked_shas.append(sha)
        return sha

    monkeypatch.setattr(
        pilot_runner,
        "require_training_code_sha",
        _record_checked_sha,
    )

    pilot_runner.run_pilot(
        config,
        code_sha="new-amended-head",
        resume=True,
        register_only=True,
    )

    assert checked_shas == ["frozen-sha"]
    assert run_ids_path.read_text(encoding="utf-8") == original


@pytest.mark.parquet
def test_resume_rejects_more_than_one_registered_code_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 2)
    config = _config(tmp_path)
    registry = RunRegistry(config["registry_path"])
    left = pilot_runner._register_plans(registry, [_plan(0)], "sha-left")[0]
    right = pilot_runner._register_plans(registry, [_plan(1)], "sha-right")[0]
    Path(config["run_ids_path"]).write_text(
        json.dumps([left.run_id, right.run_id]),
        encoding="utf-8",
    )
    checked: list[str] = []

    def _record_checked_sha(sha: str) -> str:
        checked.append(sha)
        return sha

    monkeypatch.setattr(
        pilot_runner,
        "require_training_code_sha",
        _record_checked_sha,
    )

    with pytest.raises(RuntimeError, match="exactly one registered code_sha"):
        pilot_runner.run_pilot(
            config,
            code_sha="new-amended-head",
            resume=True,
            register_only=True,
        )

    assert not checked


@pytest.mark.parquet
def test_resume_rejects_exclusion_outside_frozen_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 2)
    config = _config(tmp_path)
    registry = RunRegistry(config["registry_path"])
    frozen = pilot_runner._register_plans(
        registry,
        [_plan(0), _plan(1)],
        "frozen-sha",
    )
    foreign = pilot_runner._register_plans(registry, [_plan(2)], "frozen-sha")[0]
    for _ in range(3):
        assert registry.claim(foreign.run_id)
        registry.mark_failed(foreign.run_id, "FloatingPointError: non-finite training loss")
    Path(config["run_ids_path"]).write_text(
        json.dumps([record.run_id for record in frozen]),
        encoding="utf-8",
    )
    monkeypatch.setattr(pilot_runner, "require_training_code_sha", lambda sha: sha)
    monkeypatch.setattr(
        pilot_runner,
        "load_pilot_exclusions",
        lambda path, registry: {foreign.run_id: object()},
    )

    with pytest.raises(RuntimeError, match="outside the frozen run-id manifest"):
        pilot_runner.run_pilot(
            config,
            code_sha="new-amended-head",
            resume=True,
            register_only=True,
        )


@pytest.mark.parquet
def test_budget_is_enforced_before_each_training_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 2)
    plans = [_plan(0), _plan(1)]
    monkeypatch.setattr(pilot_runner, "plan_pilot_runs", lambda config: (plans, 0))
    monkeypatch.setattr(pilot_runner, "require_training_code_sha", lambda sha: sha)
    monkeypatch.setattr(pilot_runner, "load_training_pool", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        pilot_runner,
        "select_nonconverged_runs",
        lambda records, count: set(),
    )
    config = _config(tmp_path)
    registry = RunRegistry(config["registry_path"])
    trained: list[str] = []

    def _fake_train_one(record: Any, *args: Any, **kwargs: Any) -> Any:
        trained.append(record.run_id)
        registry.add_gpu_hours(record.run_id, 100.0)
        artifact = tmp_path / f"{record.run_id}.txt"
        artifact.write_text("artifact", encoding="utf-8")
        result = SimpleNamespace(
            checkpoint_path=artifact, metrics_path=artifact, epochs_completed=40
        )
        return result, artifact, None, artifact, artifact, artifact

    monkeypatch.setattr(pilot_runner, "_train_one", _fake_train_one)

    with pytest.raises(RuntimeError, match="exceeding the"):
        pilot_runner.run_pilot(config, code_sha="cafe", resume=False)

    assert len(trained) == 1
    completed = registry.require(trained[0])
    assert completed.status.value == "done"


@pytest.mark.parquet
def test_resume_prints_skip_excluded_and_never_claims_or_requires_its_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _expect_test_population(monkeypatch, 2)
    config = _config(tmp_path)
    registry = RunRegistry(config["registry_path"])
    excluded, eligible = pilot_runner._register_plans(
        registry,
        [_plan(0), _plan(1)],
        "frozen-sha",
    )
    registry.mark_failed(excluded.run_id, "FloatingPointError: non-finite training loss")
    artifact = tmp_path / "done-artifact"
    artifact.write_text("done", encoding="utf-8")
    registry.mark_done(eligible.run_id, artifact_paths=_done_artifact_paths(artifact))
    Path(config["run_ids_path"]).write_text(
        json.dumps([excluded.run_id, eligible.run_id]),
        encoding="utf-8",
    )
    monkeypatch.setattr(pilot_runner, "require_training_code_sha", lambda sha: sha)
    monkeypatch.setattr(
        pilot_runner,
        "load_pilot_exclusions",
        lambda path, registry: {excluded.run_id: object()},
    )
    monkeypatch.setattr(pilot_runner, "load_training_pool", lambda *args, **kwargs: object())
    monkeypatch.setattr(pilot_runner, "select_nonconverged_runs", lambda records, count: set())
    monkeypatch.setattr(
        pilot_runner,
        "_train_one",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("excluded/DONE runs must not train")
        ),
    )
    claimed: list[str] = []
    original_claim = RunRegistry.claim

    def tracking_claim(self: RunRegistry, run_id: str) -> bool:
        claimed.append(run_id)
        return original_claim(self, run_id)

    monkeypatch.setattr(RunRegistry, "claim", tracking_claim)

    with pytest.raises(RuntimeError, match="below the preregistered 98% gate"):
        pilot_runner.run_pilot(
            config,
            code_sha="new-amended-head",
            resume=True,
        )

    assert f"SKIP-EXCLUDED {excluded.run_id}" in capsys.readouterr().out
    assert excluded.run_id not in claimed


@pytest.mark.parquet
def test_resume_rejects_exclusion_in_frozen_nonconverged_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expect_test_population(monkeypatch, 2)
    config = _config(tmp_path)
    registry = RunRegistry(config["registry_path"])
    excluded, eligible = pilot_runner._register_plans(
        registry,
        [_plan(0), _plan(1)],
        "frozen-sha",
    )
    registry.mark_failed(excluded.run_id, "FloatingPointError: non-finite training loss")
    Path(config["run_ids_path"]).write_text(
        json.dumps([excluded.run_id, eligible.run_id]),
        encoding="utf-8",
    )
    monkeypatch.setattr(pilot_runner, "require_training_code_sha", lambda sha: sha)
    monkeypatch.setattr(
        pilot_runner,
        "load_pilot_exclusions",
        lambda path, registry: {excluded.run_id: object()},
    )
    monkeypatch.setattr(pilot_runner, "load_training_pool", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        pilot_runner,
        "select_nonconverged_runs",
        lambda records, count: {excluded.run_id},
    )
    monkeypatch.setattr(
        RunRegistry,
        "claim",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("subset collision must fail before claiming")
        ),
    )

    with pytest.raises(RuntimeError, match="frozen nonconverged subset contains excluded"):
        pilot_runner.run_pilot(
            config,
            code_sha="new-amended-head",
            resume=True,
        )


def test_final_acceptance_allows_four_exclusions_and_checks_only_done_artifacts(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "done-artifact"
    artifact.write_text("done", encoding="utf-8")
    paths = _done_artifact_paths(artifact)
    records = [
        _record(index, status=RunStatus.DONE, artifact_paths=paths)
        if index < 204
        else _record(index, status=RunStatus.FAILED)
        for index in range(208)
    ]
    excluded_ids = {record.run_id for record in records[204:]}

    done, eligible, completion = pilot_runner._validate_final_population(
        records,
        excluded_ids,
        set(),
    )

    assert (done, eligible) == (204, 204)
    assert completion == pytest.approx(204 / 208)


def test_final_acceptance_rejects_a_fifth_exclusion(tmp_path: Path) -> None:
    artifact = tmp_path / "done-artifact"
    artifact.write_text("done", encoding="utf-8")
    paths = _done_artifact_paths(artifact)
    records = [
        _record(index, status=RunStatus.DONE, artifact_paths=paths)
        if index < 203
        else _record(index, status=RunStatus.FAILED)
        for index in range(208)
    ]

    with pytest.raises(RuntimeError, match="below the preregistered 98% gate"):
        pilot_runner._validate_final_population(
            records,
            {record.run_id for record in records[203:]},
            set(),
        )


def test_final_acceptance_requires_exclusions_to_remain_failed(tmp_path: Path) -> None:
    artifact = tmp_path / "done-artifact"
    artifact.write_text("done", encoding="utf-8")
    paths = _done_artifact_paths(artifact)
    records = [
        _record(index, status=RunStatus.DONE, artifact_paths=paths)
        if index < 204
        else _record(
            index,
            status=RunStatus.PENDING if index == 204 else RunStatus.FAILED,
        )
        for index in range(208)
    ]

    with pytest.raises(RuntimeError, match=r"excluded_not_failed=\['run-204'\]"):
        pilot_runner._validate_final_population(
            records,
            {record.run_id for record in records[204:]},
            set(),
        )


def test_final_acceptance_rejects_failed_run_outside_exclusions(tmp_path: Path) -> None:
    artifact = tmp_path / "done-artifact"
    artifact.write_text("done", encoding="utf-8")
    paths = _done_artifact_paths(artifact)
    records = [
        _record(index, status=RunStatus.DONE, artifact_paths=paths)
        if index < 204
        else _record(index, status=RunStatus.FAILED)
        for index in range(208)
    ]

    with pytest.raises(RuntimeError, match=r"unexpected_failed=\['run-204'\]"):
        pilot_runner._validate_final_population(
            records,
            {record.run_id for record in records[205:]},
            set(),
        )


def test_final_acceptance_requires_every_eligible_run_done(tmp_path: Path) -> None:
    artifact = tmp_path / "done-artifact"
    artifact.write_text("done", encoding="utf-8")
    paths = _done_artifact_paths(artifact)
    records = [
        _record(index, status=RunStatus.DONE, artifact_paths=paths)
        if index < 204
        else _record(
            index,
            status=RunStatus.PENDING if index == 204 else RunStatus.FAILED,
        )
        for index in range(208)
    ]

    with pytest.raises(RuntimeError, match=r"done=204 eligible=205"):
        pilot_runner._validate_final_population(
            records,
            {record.run_id for record in records[205:]},
            set(),
        )
