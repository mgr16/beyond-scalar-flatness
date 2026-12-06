"""Phase C0 budget pre-flight and B5 control helpers (AMD-003)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.experiments.budget import (
    baseline_ledger_progress,
    median_canonical_profile_seconds,
    project_pilot_budget,
    require_budget_projection,
)
from src.experiments.controls import (
    ControlArtifactError,
    eligible_training_code_sha,
    load_control_settings,
)
from src.utils.registry import RunRegistry


def test_canonical_profile_medians_use_only_measured_canonical_ab_events() -> None:
    events = [
        {"run_id": "a", "phase": "canonical_ab", "rows_added": 512, "elapsed_seconds": 40.0},
        {"run_id": "a", "phase": "canonical_ab", "rows_added": 512, "elapsed_seconds": 50.0},
        {"run_id": "b", "phase": "canonical_ab", "rows_added": 1024, "elapsed_seconds": 70.0},
        {"run_id": "b", "phase": "icc_replicates", "rows_added": 2048, "elapsed_seconds": 999.0},
        {"run_id": "c", "phase": "canonical_ab", "rows_added": 0, "elapsed_seconds": 5.0},
        {"run_id": "d", "phase": "canonical_ab", "rows_added": 1024, "elapsed_seconds": 61.0},
    ]
    medians = median_canonical_profile_seconds(
        events, {"a": "cnn", "b": "cnn", "c": "mlp", "d": "mlp"}
    )
    assert medians == {"cnn": pytest.approx(80.0), "mlp": pytest.approx(61.0)}


def test_projection_adds_pending_work_and_fails_closed(tmp_path: Path) -> None:
    registry = RunRegistry(tmp_path / "runs.parquet")
    run_id = registry.register({"experiment": "pilot", "x": 1}, code_sha="sha", seed=1).run_id
    registry.add_gpu_hours(run_id, 30.0)
    raw = {"budget": {"accelerator_hours": 30.0, "allowance_fraction": 0.2}}
    projection = project_pilot_budget(
        registry,
        [run_id],
        raw,
        median_profile_seconds={"cnn": 90.0, "mlp": 60.0},
        pending_profiles=40,
        pending_random_label_runs=8,
        random_label_seconds_per_run=180.0,
        pending_baseline_runs=207,
    )
    assert projection.pending_profile_hours == pytest.approx(1.0)
    assert projection.random_label_hours == pytest.approx(0.4)
    assert projection.baseline_hours == pytest.approx(207 * 60 / 3600)
    assert projection.limit_hours == pytest.approx(36.0)
    assert require_budget_projection(projection) is projection
    over = project_pilot_budget(
        registry,
        [run_id],
        raw,
        median_profile_seconds={"cnn": 90.0},
        pending_profiles=400,
    )
    with pytest.raises(RuntimeError, match="ESC-002"):
        require_budget_projection(over)


def test_planned_control_profiles_match_ops04_and_sources_share_one_sha() -> None:
    settings = load_control_settings()
    selection = settings.selection
    planned = (
        selection.probe_models * 2
        + selection.symmetry_models_per_stratum * 2 * (1 + len(settings.symmetry.relu_alphas))
        + selection.nonconverged_models
    )
    assert planned == 256

    class Record:
        def __init__(self, sha: str) -> None:
            self.code_sha = sha

    assert eligible_training_code_sha([Record("a"), Record("a")]) == "a"  # type: ignore[list-item]
    with pytest.raises(ControlArtifactError, match="2 training code SHAs"):
        eligible_training_code_sha([Record("a"), Record("b")])  # type: ignore[list-item]


def test_baseline_ledger_progress_reports_done_runs_and_first_measurement(tmp_path: Path) -> None:
    import json

    ledger = tmp_path / "baseline_runtime.jsonl"
    assert baseline_ledger_progress(ledger) == (set(), None)
    events = [
        {"event": "baseline_attempt_started", "run_id": "a"},
        {
            "event": "baseline_attempt_finished",
            "run_id": "a",
            "status": "failed",
            "elapsed_seconds": 5.0,
        },
        {
            "event": "baseline_attempt_finished",
            "run_id": "a",
            "status": "done",
            "elapsed_seconds": 42.0,
        },
        {
            "event": "baseline_attempt_finished",
            "run_id": "b",
            "status": "done",
            "elapsed_seconds": 50.0,
        },
    ]
    ledger.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    assert baseline_ledger_progress(ledger) == ({"a", "b"}, 42.0)
