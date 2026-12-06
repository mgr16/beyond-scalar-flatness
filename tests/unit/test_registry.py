from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.utils.config import make_run_id
from src.utils.registry import (
    InvalidStatusTransition,
    RegistryConflictError,
    RunRecord,
    RunRegistry,
    RunStatus,
    can_transition,
)


@pytest.fixture
def memory_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRegistry:
    registry = RunRegistry(tmp_path / "runs.parquet")
    rows: list[RunRecord] = []

    def read() -> list[RunRecord]:
        return list(rows)

    def write(records: list[RunRecord]) -> None:
        rows[:] = records

    monkeypatch.setattr(registry, "_read_unlocked", read)
    monkeypatch.setattr(registry, "_write_unlocked", write)
    return registry


def test_register_is_idempotent_and_preserves_one_row(memory_registry: RunRegistry) -> None:
    config = {"dataset": "fmnist", "training": {"lr": 0.01}}
    first = memory_registry.register(
        config,
        seed=7,
        code_sha="deadbeef",
        cell_id="cell-1",
        stratum="fmnist-mlp",
    )
    second = memory_registry.register(
        {"training": {"lr": 0.01}, "dataset": "fmnist"},
        seed=7,
        code_sha="deadbeef",
        cell_id="cell-1",
        stratum="fmnist-mlp",
    )

    assert first == second
    assert first.run_id == make_run_id(config, 7, "deadbeef")
    assert len(memory_registry.records()) == 1


def test_same_run_with_incompatible_metadata_is_rejected(memory_registry: RunRegistry) -> None:
    config = {"dataset": "fmnist"}
    memory_registry.register(config, seed=7, code_sha="abc", cell_id="one")

    with pytest.raises(RegistryConflictError, match="incompatible provenance"):
        memory_registry.register(config, seed=7, code_sha="abc", cell_id="two")


def test_resume_lifecycle_is_idempotent(memory_registry: RunRegistry) -> None:
    record = memory_registry.register({"run": 1}, seed=9, code_sha="abc")
    assert memory_registry.should_run(record.run_id)
    assert memory_registry.claim(record.run_id)
    assert not memory_registry.claim(record.run_id)

    failed = memory_registry.mark_failed(record.run_id, "transient")
    assert failed.status is RunStatus.FAILED
    first_attempt = memory_registry.add_gpu_hours(record.run_id, 0.10)
    assert first_attempt.gpu_hours == pytest.approx(0.10)
    assert memory_registry.should_run(record.run_id)
    assert memory_registry.claim(record.run_id)

    second_attempt = memory_registry.add_gpu_hours(record.run_id, 0.15)
    assert second_attempt.gpu_hours == pytest.approx(0.25)

    done = memory_registry.mark_done(
        record.run_id,
        artifact_paths={"checkpoint": Path("artifacts/checkpoints/model.pt")},
    )
    assert done.status is RunStatus.DONE
    assert done.attempt == 2
    assert done.gpu_hours == pytest.approx(0.25)
    assert done.artifact_paths["checkpoint"].endswith("model.pt")
    assert not memory_registry.should_run(record.run_id)
    assert memory_registry.status_counts() == {
        "pending": 0,
        "running": 0,
        "done": 1,
        "failed": 0,
    }

    with pytest.raises(InvalidStatusTransition, match="cannot be requeued"):
        memory_registry.requeue(record.run_id)


def test_transition_table_protects_completed_runs() -> None:
    assert can_transition("pending", "running")
    assert can_transition("running", "failed")
    assert can_transition("failed", "pending")
    assert not can_transition("done", "running")


@pytest.mark.parquet
def test_parquet_round_trip_and_double_registration_do_not_duplicate(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    registry = RunRegistry(tmp_path / "runs.parquet")
    kwargs: dict[str, Any] = {
        "config": {"dataset": "fmnist", "seed_namespace": [1, 2]},
        "seed": 4,
        "code_sha": "abc123",
    }

    first = registry.register(**kwargs)
    second = registry.register(**kwargs)

    assert first == second
    assert registry.records() == [first]
    assert registry.path.read_bytes()[:4] == b"PAR1"
