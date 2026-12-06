from __future__ import annotations

from pathlib import Path

import pytest

from src.experiments.budget import enforce_pilot_budget, pilot_budget_limit
from src.utils.registry import RunRegistry


def test_budget_includes_all_accumulated_attempts(tmp_path: Path) -> None:
    registry = RunRegistry(tmp_path / "runs.parquet")
    first = registry.register({"run": 1}, seed=1, code_sha="abc")
    second = registry.register({"run": 2}, seed=2, code_sha="abc")
    registry.add_gpu_hours(first.run_id, 0.4)
    registry.add_gpu_hours(first.run_id, 0.1)
    registry.add_gpu_hours(second.run_id, 0.25)

    spent = enforce_pilot_budget(
        registry,
        [first.run_id, second.run_id],
        {"budget": {"accelerator_hours": 1.0, "allowance_fraction": 0.0}},
    )
    assert spent == pytest.approx(0.75)


def test_budget_fails_closed_after_allowance(tmp_path: Path) -> None:
    registry = RunRegistry(tmp_path / "runs.parquet")
    record = registry.register({"run": 1}, seed=1, code_sha="abc")
    registry.add_gpu_hours(record.run_id, 1.21)

    with pytest.raises(RuntimeError, match="exceeding"):
        enforce_pilot_budget(
            registry,
            [record.run_id],
            {"budget": {"accelerator_hours": 1.0, "allowance_fraction": 0.2}},
        )


def test_default_budget_matches_manifest_allowance() -> None:
    assert pilot_budget_limit({}) == pytest.approx(36.0)
