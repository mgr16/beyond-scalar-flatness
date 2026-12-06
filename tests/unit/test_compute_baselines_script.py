from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

import scripts.compute_baselines as cli
from src.baselines import BASELINE_COLUMNS
from src.utils.registry import RunStatus


def _row(run_id: str) -> dict[str, str | float]:
    return {
        "run_id": run_id,
        "config_hash": f"config-{run_id}",
        "code_sha": "code-sha",
        "replicate_id": 0,
        **{column: float(index + 1) for index, column in enumerate(BASELINE_COLUMNS)},
    }


def _fake_registry_type(
    *,
    run_ids: tuple[str, ...] = ("a", "b", "c"),
    gpu_hours: float = 0.0,
) -> tuple[type[Any], dict[str, Any]]:
    state = {
        run_id: SimpleNamespace(
            run_id=run_id,
            config_hash=f"config-{run_id}",
            code_sha="code-sha",
            status=RunStatus.DONE,
            gpu_hours=gpu_hours,
        )
        for run_id in run_ids
    }

    class FakeRegistry:
        def __init__(self, path: str | Path) -> None:
            assert Path(path).name == "registry.parquet"

        def records(self) -> list[Any]:
            return [state[run_id] for run_id in sorted(state)]

        def get(self, run_id: str) -> Any | None:
            return state.get(run_id)

        def require(self, run_id: str) -> Any:
            return state[run_id]

        def update_status(
            self,
            run_id: str,
            status: RunStatus,
            *,
            gpu_hours: float,
        ) -> Any:
            record = state[run_id]
            assert status is record.status
            record.gpu_hours = gpu_hours
            return record

        def add_gpu_hours(self, run_id: str, gpu_hours: float) -> Any:
            record = state[run_id]
            record.gpu_hours += gpu_hours
            return record

    return FakeRegistry, state


def _observed_budget(registry: Any, run_ids: list[str], _raw: Any) -> float:
    return sum(float(registry.require(run_id).gpu_hours) for run_id in run_ids)


def test_run_id_selection_uses_frozen_order_and_rejects_unknown(tmp_path: Path) -> None:
    run_ids_path = tmp_path / "run_ids.json"
    run_ids = [f"run-{index:03d}" for index in range(208)]
    run_ids_path.write_text(json.dumps(run_ids), encoding="utf-8")
    raw = {"run_ids_path": str(run_ids_path)}

    assert cli._select_run_ids(raw, None) == run_ids
    assert cli._select_run_ids(raw, ["run-003", "run-003"]) == ["run-003"]
    with pytest.raises(cli.BaselineArtifactError, match="absent"):
        cli._select_run_ids(raw, ["outside-population"])

    run_ids_path.write_text(json.dumps([*run_ids[:-1], run_ids[0]]), encoding="utf-8")
    with pytest.raises(cli.BaselineArtifactError, match="duplicate"):
        cli._configured_run_ids(raw)


def test_output_validation_rejects_duplicate_runs_and_nonfinite_values() -> None:
    duplicate = pd.DataFrame([_row("a"), _row("a")])
    with pytest.raises(cli.BaselineArtifactError, match="more than one row"):
        cli._validate_output(duplicate)

    nonfinite = pd.DataFrame([_row("a")])
    nonfinite.loc[0, BASELINE_COLUMNS[0]] = float("inf")
    with pytest.raises(cli.BaselineArtifactError, match="non-finite"):
        cli._validate_output(nonfinite)

    noncanonical = pd.DataFrame([_row("a")])
    noncanonical["replicate_id"] = noncanonical["replicate_id"].astype(float)
    noncanonical.loc[0, "replicate_id"] = 0.5
    with pytest.raises(cli.BaselineArtifactError, match="exactly 0"):
        cli._validate_output(noncanonical)

    with pytest.raises(cli.BaselineArtifactError, match="outside the eligible"):
        cli._validate_existing_lineage(
            pd.DataFrame([_row("excluded")]),
            {
                "excluded": SimpleNamespace(
                    run_id="excluded",
                    config_hash="config-excluded",
                    code_sha="code-sha",
                )
            },
            eligible_run_ids={"eligible"},
        )


def test_pilot_population_excludes_only_validated_manifest_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_ids = [f"run-{index:03d}" for index in range(208)]
    excluded = run_ids[150]
    run_ids_path = tmp_path / "run_ids.json"
    run_ids_path.write_text(json.dumps(run_ids), encoding="utf-8")
    raw = {
        "experiment": "pilot",
        "run_ids_path": str(run_ids_path),
        "pilot_exclusions_path": str(tmp_path / "exclusions.json"),
    }
    records = {
        run_id: SimpleNamespace(
            run_id=run_id,
            status=RunStatus.FAILED if run_id == excluded else RunStatus.DONE,
            config={"experiment": "pilot"},
            code_sha="foreign-sha" if run_id == excluded else "eligible-sha",
        )
        for run_id in run_ids
    }

    class FakeRegistry:
        def require(self, run_id: str) -> Any:
            return records[run_id]

    registry = FakeRegistry()
    monkeypatch.setattr(cli, "load_pilot_exclusions", lambda *_args: {excluded: object()})
    manifest, eligible, exclusions = cli._validated_pilot_population(raw, registry)  # type: ignore[arg-type]

    assert manifest == run_ids
    assert excluded not in eligible
    assert exclusions == {excluded}
    observed: list[str] = []
    monkeypatch.setattr(cli, "require_training_code_sha", lambda sha: observed.append(sha) or sha)
    assert cli._require_eligible_code_sha(registry, eligible) == "eligible-sha"  # type: ignore[arg-type]
    assert observed == ["eligible-sha"]
    with pytest.raises(cli.BaselineArtifactError, match="excluded"):
        cli._select_run_ids(raw, [excluded], eligible_run_ids=eligible)

    monkeypatch.setattr(
        cli,
        "load_pilot_exclusions",
        lambda *_args: {"failed-outside-frozen-pilot": object()},
    )
    with pytest.raises(cli.BaselineArtifactError, match="absent from run_ids_path"):
        cli._validated_pilot_population(raw, registry)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "load_pilot_exclusions", lambda *_args: {excluded: object()})
    records[run_ids[10]].status = RunStatus.PENDING
    with pytest.raises(cli.BaselineArtifactError, match="not done"):
        cli._validated_pilot_population(raw, registry)  # type: ignore[arg-type]


def test_compute_is_atomic_idempotent_and_resumes_by_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "baselines.parquet"
    calls: list[str] = []
    fake_registry, state = _fake_registry_type()

    def fake_compute(record: Any, raw: Any, *, device: str) -> dict[str, str | float]:
        assert Path(raw["registry_path"]).name == "registry.parquet"
        assert device == "cpu"
        calls.append(str(record.run_id))
        return _row(str(record.run_id))

    monkeypatch.setattr(cli, "RunRegistry", fake_registry)
    monkeypatch.setattr(cli, "_compute_row", fake_compute)
    monkeypatch.setattr(cli, "enforce_pilot_budget", _observed_budget)
    raw = {"registry_path": str(tmp_path / "registry.parquet")}

    first = cli.compute_experiment_baselines(raw, ["b", "a"], output=output, device="cpu")
    assert calls == ["b", "a"]
    assert first["run_id"].tolist() == ["a", "b"]
    assert output.is_file()
    assert not list(tmp_path.glob(".baselines.parquet.*.tmp"))

    calls.clear()
    repeated = cli.compute_experiment_baselines(raw, ["b", "a"], output=output, device="cpu")
    assert calls == []
    pd.testing.assert_frame_equal(first, repeated)

    with pytest.raises(FileExistsError, match="--resume"):
        cli.compute_experiment_baselines(raw, ["a", "b", "c"], output=output, device="cpu")

    resumed = cli.compute_experiment_baselines(
        raw, ["a", "b", "c"], output=output, resume=True, device="cpu"
    )
    assert calls == ["c"]
    assert resumed["run_id"].tolist() == ["a", "b", "c"]
    assert pd.read_parquet(output)["run_id"].tolist() == ["a", "b", "c"]
    ledger = [
        json.loads(line) for line in (tmp_path / "baselines_runtime.jsonl").read_text().splitlines()
    ]
    assert [event["event"] for event in ledger].count("baseline_attempt_started") == 3
    assert [event["event"] for event in ledger].count("baseline_attempt_committed") == 3
    assert [event["status"] for event in ledger if "status" in event] == ["done"] * 3
    assert all(float(record.gpu_hours) >= 0.0 for record in state.values())


def test_compute_stops_before_starting_when_budget_has_no_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_registry, _ = _fake_registry_type(run_ids=("a",), gpu_hours=35.5)
    calls: list[str] = []
    monkeypatch.setattr(cli, "RunRegistry", fake_registry)
    monkeypatch.setattr(cli, "enforce_pilot_budget", _observed_budget)
    monkeypatch.setattr(cli, "_compute_row", lambda *_args, **_kwargs: calls.append("called"))

    with pytest.raises(RuntimeError, match="reserves"):
        cli.compute_experiment_baselines(
            {"registry_path": str(tmp_path / "registry.parquet")},
            ["a"],
            output=tmp_path / "baselines.parquet",
            device="cpu",
        )

    assert calls == []
    assert not (tmp_path / "baselines_runtime.jsonl").exists()


def test_fallback_budget_counts_unselected_registry_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_registry, state = _fake_registry_type(run_ids=("a", "b"))
    state["b"].gpu_hours = 35.5
    calls: list[str] = []
    monkeypatch.setattr(cli, "RunRegistry", fake_registry)
    monkeypatch.setattr(cli, "enforce_pilot_budget", _observed_budget)
    monkeypatch.setattr(cli, "_compute_row", lambda *_args, **_kwargs: calls.append("called"))

    with pytest.raises(RuntimeError, match="reserves"):
        cli.compute_experiment_baselines(
            {"registry_path": str(tmp_path / "registry.parquet")},
            ["a"],
            output=tmp_path / "baselines.parquet",
            device="cpu",
        )

    assert calls == []


def test_protocol_binding_prevents_switching_outputs_after_a_crash(tmp_path: Path) -> None:
    binding = tmp_path / "runs.parquet.baseline_protocol.json"
    registry = tmp_path / "runs.parquet"
    output = tmp_path / "first.parquet"
    runtime = tmp_path / "first_runtime.jsonl"
    budget_base = tmp_path / "first_registry_start.json"
    cli._ensure_protocol_binding(
        binding,
        registry_path=registry,
        output=output,
        runtime_log=runtime,
        budget_base=budget_base,
    )

    with pytest.raises(cli.BaselineArtifactError, match="differ from the registry binding"):
        cli._ensure_protocol_binding(
            binding,
            registry_path=registry,
            output=tmp_path / "second.parquet",
            runtime_log=tmp_path / "second_runtime.jsonl",
            budget_base=tmp_path / "second_registry_start.json",
        )


def test_budget_crossing_row_is_published_before_the_process_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_registry, _ = _fake_registry_type(run_ids=("a",), gpu_hours=35.0)
    calls: list[str] = []
    ticks = iter((100.0, 4060.0))
    monkeypatch.setattr(cli, "RunRegistry", fake_registry)
    monkeypatch.setattr(cli, "enforce_pilot_budget", _observed_budget)
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(ticks))

    def fake_compute(record: Any, _raw: Any, *, device: str) -> dict[str, str | float]:
        assert device == "cpu"
        calls.append(str(record.run_id))
        return _row(str(record.run_id))

    monkeypatch.setattr(cli, "_compute_row", fake_compute)
    output = tmp_path / "baselines.parquet"
    raw = {"registry_path": str(tmp_path / "registry.parquet")}

    with pytest.raises(RuntimeError, match="exceeding"):
        cli.compute_experiment_baselines(
            raw,
            ["a"],
            output=output,
            device="cpu",
        )

    assert pd.read_parquet(output)["run_id"].tolist() == ["a"]
    assert calls == ["a"]
    with pytest.raises(RuntimeError, match="exceeding"):
        cli.compute_experiment_baselines(
            raw,
            ["a"],
            output=output,
            device="cpu",
        )
    assert calls == ["a"]


def test_attempt_overrun_stops_after_preserving_the_valid_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_registry, _ = _fake_registry_type(run_ids=("a",))
    ticks = iter((100.0, 4060.0))
    monkeypatch.setattr(cli, "RunRegistry", fake_registry)
    monkeypatch.setattr(cli, "enforce_pilot_budget", _observed_budget)
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(cli, "_compute_row", lambda *_args, **_kwargs: _row("a"))
    output = tmp_path / "baselines.parquet"

    with pytest.raises(RuntimeError, match="exceeding its"):
        cli.compute_experiment_baselines(
            {"registry_path": str(tmp_path / "registry.parquet")},
            ["a"],
            output=output,
            device="cpu",
        )

    assert pd.read_parquet(output)["run_id"].tolist() == ["a"]


def test_committed_row_is_recovered_without_gpu_even_when_budget_is_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_registry, state = _fake_registry_type(run_ids=("a",), gpu_hours=35.0)
    registry = fake_registry(tmp_path / "registry.parquet")
    output = tmp_path / "baselines.parquet"
    runtime_log = tmp_path / "baselines_runtime.jsonl"
    base_path = tmp_path / "baselines_registry_start.json"
    cli._ensure_budget_base(
        base_path,
        registry,
        ["a"],
        output=output,
        runtime_log=runtime_log,
    )
    baseline_row, baseline_row_sha256 = cli._canonical_baseline_row(pd.DataFrame([_row("a")]))
    start = {
        "schema_version": cli.BASELINE_LEDGER_SCHEMA_VERSION,
        "event": "baseline_attempt_started",
        "attempt_id": "attempt-1",
        "run_id": "a",
        "config_hash": "config-a",
        "code_sha": "code-sha",
        "phase": "baselines",
        "device": "cuda",
        "registry_gpu_hours_before": 35.0,
        "attempt_reserve_hours": 1.0,
        "started_at": "2026-07-21T00:00:00Z",
    }
    cli._append_runtime(runtime_log, start)
    cli._append_runtime(
        runtime_log,
        {
            **start,
            "event": "baseline_attempt_finished",
            "status": "done",
            "error": None,
            "elapsed_seconds": 3960.0,
            "accelerator_hours": 1.1,
            "registry_gpu_hours_target": 36.1,
            "baseline_row": baseline_row,
            "baseline_row_sha256": baseline_row_sha256,
            "finished_at": "2026-07-21T01:06:00Z",
        },
    )
    state["a"].gpu_hours = 36.1  # crash after atomic charge, before commit/output
    _, _, commits = cli._read_runtime_ledger(runtime_log, state)
    assert commits == {}
    assert state["a"].gpu_hours == pytest.approx(36.1)
    assert not output.exists()

    calls: list[str] = []
    monkeypatch.setattr(cli, "RunRegistry", fake_registry)
    monkeypatch.setattr(cli, "enforce_pilot_budget", _observed_budget)
    monkeypatch.setattr(cli, "_compute_row", lambda *_args, **_kwargs: calls.append("called"))

    with pytest.raises(RuntimeError, match="exceeding"):
        cli.compute_experiment_baselines(
            {"registry_path": str(tmp_path / "registry.parquet")},
            ["a"],
            output=output,
            device="cpu",
        )

    assert calls == []
    assert pd.read_parquet(output)["run_id"].tolist() == ["a"]


@pytest.mark.parametrize("hours", [float("nan"), float("inf"), -0.1])
def test_budget_rejects_invalid_registry_hours(hours: float) -> None:
    fake_registry, _ = _fake_registry_type(run_ids=("a",), gpu_hours=hours)
    registry = fake_registry("registry.parquet")

    with pytest.raises(cli.BaselineArtifactError, match="invalid gpu_hours"):
        cli._enforce_finite_pilot_budget(
            registry,
            ["a"],
            {},
            required_headroom_hours=1.0,
        )


@pytest.mark.parametrize(
    "budget",
    [
        {"accelerator_hours": float("nan")},
        {"accelerator_hours": float("inf")},
        {"allowance_fraction": float("nan")},
    ],
)
def test_budget_rejects_nonfinite_configuration(budget: dict[str, float]) -> None:
    fake_registry, _ = _fake_registry_type(run_ids=("a",))
    registry = fake_registry("registry.parquet")

    with pytest.raises(cli.BaselineArtifactError, match="must be finite"):
        cli._enforce_finite_pilot_budget(
            registry,
            ["a"],
            {"budget": budget},
            required_headroom_hours=1.0,
        )


def test_compute_rejects_an_understated_attempt_reserve(tmp_path: Path) -> None:
    with pytest.raises(cli.BaselineArtifactError, match="at least"):
        cli.compute_experiment_baselines(
            {"registry_path": str(tmp_path / "registry.parquet")},
            ["a"],
            output=tmp_path / "baselines.parquet",
            attempt_reserve_hours=0.999,
        )


def test_budget_base_is_immutable_and_ledger_reconciliation_is_idempotent(
    tmp_path: Path,
) -> None:
    fake_registry, state = _fake_registry_type(run_ids=("a",), gpu_hours=1.25)
    registry = fake_registry("registry.parquet")
    base_path = tmp_path / "baseline_registry_start.json"
    runtime_log = tmp_path / "baseline_runtime.jsonl"
    output = tmp_path / "baselines.parquet"
    base = cli._ensure_budget_base(
        base_path,
        registry,
        ["a"],
        output=output,
        runtime_log=runtime_log,
    )
    baseline_row, baseline_row_sha256 = cli._canonical_baseline_row(pd.DataFrame([_row("a")]))
    start = {
        "schema_version": cli.BASELINE_LEDGER_SCHEMA_VERSION,
        "event": "baseline_attempt_started",
        "attempt_id": "attempt-1",
        "run_id": "a",
        "config_hash": "config-a",
        "code_sha": "code-sha",
        "phase": "baselines",
        "device": "cuda",
        "registry_gpu_hours_before": 1.25,
        "attempt_reserve_hours": 1.0,
        "started_at": "2026-07-21T00:00:00Z",
    }
    cli._append_runtime(runtime_log, start)
    cli._append_runtime(
        runtime_log,
        {
            **start,
            "event": "baseline_attempt_finished",
            "status": "done",
            "error": None,
            "elapsed_seconds": 36.0,
            "accelerator_hours": 0.01,
            "registry_gpu_hours_target": 1.26,
            "baseline_row": baseline_row,
            "baseline_row_sha256": baseline_row_sha256,
            "finished_at": "2026-07-21T00:00:36Z",
        },
    )
    _, finishes, commits = cli._read_runtime_ledger(runtime_log, state)

    cli._reconcile_registry_from_ledger(runtime_log, base, finishes, commits, registry)
    _, finishes, commits = cli._read_runtime_ledger(runtime_log, state)
    cli._reconcile_registry_from_ledger(runtime_log, base, finishes, commits, registry)
    assert state["a"].gpu_hours == pytest.approx(1.26)

    state["a"].gpu_hours += 0.5
    cli._reconcile_registry_from_ledger(runtime_log, base, finishes, commits, registry)
    assert state["a"].gpu_hours == pytest.approx(1.76)

    state["a"].config_hash = "drifted"
    with pytest.raises(cli.BaselineArtifactError, match="lineage changed"):
        cli._ensure_budget_base(
            base_path,
            registry,
            ["a"],
            output=output,
            runtime_log=runtime_log,
        )


def test_open_runtime_attempt_requires_audited_reconciliation(tmp_path: Path) -> None:
    fake_registry, state = _fake_registry_type(run_ids=("a",), gpu_hours=1.0)
    registry = fake_registry("registry.parquet")
    runtime_log = tmp_path / "baseline_runtime.jsonl"
    start = {
        "schema_version": cli.BASELINE_LEDGER_SCHEMA_VERSION,
        "event": "baseline_attempt_started",
        "attempt_id": "attempt-1",
        "run_id": "a",
        "config_hash": "config-a",
        "code_sha": "code-sha",
        "phase": "baselines",
        "device": "cuda",
        "registry_gpu_hours_before": 1.0,
        "attempt_reserve_hours": 1.0,
        "started_at": "2026-07-21T00:00:00Z",
    }
    cli._append_runtime(runtime_log, start)
    starts, finishes, _ = cli._read_runtime_ledger(runtime_log, state)

    with pytest.raises(cli.BaselineArtifactError, match="open attempt"):
        cli._reconcile_stale_attempt(runtime_log, starts, finishes, None)

    cli._reconcile_stale_attempt(runtime_log, starts, finishes, 0.02)
    _, finishes, commits = cli._read_runtime_ledger(runtime_log, state)
    base = {
        "runs": {
            "a": {
                "config_hash": "config-a",
                "code_sha": "code-sha",
                "gpu_hours": 1.0,
            }
        }
    }
    cli._reconcile_registry_from_ledger(runtime_log, base, finishes, commits, registry)
    assert state["a"].gpu_hours == pytest.approx(1.02)


def test_runtime_ledger_rejects_overlapping_attempts_for_one_run(tmp_path: Path) -> None:
    _, records = _fake_registry_type(run_ids=("a",), gpu_hours=1.0)
    runtime_log = tmp_path / "baseline_runtime.jsonl"
    start = {
        "schema_version": cli.BASELINE_LEDGER_SCHEMA_VERSION,
        "event": "baseline_attempt_started",
        "attempt_id": "attempt-1",
        "run_id": "a",
        "config_hash": "config-a",
        "code_sha": "code-sha",
        "phase": "baselines",
        "device": "cuda",
        "registry_gpu_hours_before": 1.0,
        "attempt_reserve_hours": 1.0,
        "started_at": "2026-07-21T00:00:00Z",
    }
    cli._append_runtime(runtime_log, start)
    cli._append_runtime(runtime_log, {**start, "attempt_id": "attempt-2"})

    with pytest.raises(cli.BaselineArtifactError, match="overlapping attempts"):
        cli._read_runtime_ledger(runtime_log, records)


def test_invalid_computed_row_is_charged_as_failed_and_never_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_registry, _ = _fake_registry_type(run_ids=("a",))
    monkeypatch.setattr(cli, "RunRegistry", fake_registry)
    monkeypatch.setattr(cli, "enforce_pilot_budget", _observed_budget)
    invalid = _row("a")
    invalid[BASELINE_COLUMNS[0]] = float("nan")
    monkeypatch.setattr(cli, "_compute_row", lambda *_args, **_kwargs: invalid)
    output = tmp_path / "baselines.parquet"

    with pytest.raises(cli.BaselineArtifactError, match="non-finite"):
        cli.compute_experiment_baselines(
            {"registry_path": str(tmp_path / "registry.parquet")},
            ["a"],
            output=output,
            device="cpu",
        )

    assert not output.exists()
    events = [
        json.loads(line) for line in (tmp_path / "baselines_runtime.jsonl").read_text().splitlines()
    ]
    assert [event.get("status") for event in events if "status" in event] == ["failed"]
    assert [event["event"] for event in events][-1] == "baseline_attempt_committed"


def test_published_output_requires_a_committed_success() -> None:
    frame = pd.DataFrame([_row("a")])
    finishes = {"attempt-1": {"run_id": "a", "status": "done"}}

    with pytest.raises(cli.BaselineArtifactError, match="lack successful runtime"):
        cli._validate_published_rows_have_runtime(frame, finishes, {})


def test_published_output_must_match_its_durable_row_hash() -> None:
    _, records = _fake_registry_type(run_ids=("a",))
    baseline_row, baseline_row_sha256 = cli._canonical_baseline_row(pd.DataFrame([_row("a")]))
    altered = pd.DataFrame([_row("a")])
    altered.loc[0, BASELINE_COLUMNS[0]] += 0.5
    finishes = {
        "attempt-1": {
            "run_id": "a",
            "status": "done",
            "baseline_row": baseline_row,
            "baseline_row_sha256": baseline_row_sha256,
        }
    }

    with pytest.raises(cli.BaselineArtifactError, match="differs from its runtime evidence"):
        cli._recover_committed_rows(
            altered,
            finishes,
            {"attempt-1": {}},
            records,
            eligible_run_ids=None,
        )


def test_profile_lineage_must_match_registry(tmp_path: Path) -> None:
    path = tmp_path / "raw_run-a.parquet"
    pd.DataFrame(
        {
            "run_id": ["different"],
            "config_hash": ["config-run-a"],
            "code_sha": ["code-sha"],
            "replicate_id": [0],
        }
    ).to_parquet(path, index=False)
    record = SimpleNamespace(
        run_id="run-a",
        config_hash="config-run-a",
        code_sha="code-sha",
        artifact_paths={"profile": str(path)},
    )

    with pytest.raises(cli.BaselineArtifactError, match="run_id"):
        cli._read_profile(record, {})


def test_profile_reader_accepts_icc_replicates_and_requires_canonical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "raw_run-a.parquet"
    record = SimpleNamespace(
        run_id="run-a",
        config_hash="config-run-a",
        code_sha="code-sha",
        artifact_paths={"profile": str(path)},
    )
    monkeypatch.setattr(cli, "load_feature_spec", lambda: object())
    monkeypatch.setattr(cli, "validate_feature_profile", lambda *_args: None)

    def write_profile(replicate_ids: list[int]) -> None:
        pd.DataFrame(
            {
                "run_id": ["run-a"] * len(replicate_ids),
                "config_hash": ["config-run-a"] * len(replicate_ids),
                "code_sha": ["code-sha"] * len(replicate_ids),
                "replicate_id": replicate_ids,
            }
        ).to_parquet(path, index=False)

    write_profile([0, 1, 2])
    observed = cli._read_profile(record, {})
    assert set(observed["replicate_id"]) == {0, 1, 2}

    write_profile([1, 2])
    with pytest.raises(cli.BaselineArtifactError, match="canonical replicate_id=0"):
        cli._read_profile(record, {})


def test_sigma_mid_comes_from_the_stratum_constants_and_cannot_be_configured() -> None:
    class Record:
        run_id = "r"

        def __init__(self, stratum: str) -> None:
            self.stratum = stratum

    assert cli._stratum_sigma_mid(Record("fmnist-cnn_small"), {}) == pytest.approx(0.1)  # type: ignore[arg-type]
    assert cli._stratum_sigma_mid(Record("fmnist-mlp"), {}) == pytest.approx(0.5)  # type: ignore[arg-type]
    with pytest.raises(cli.BaselineArtifactError, match="no FEATURES_V1 stratum constants"):
        cli._stratum_sigma_mid(Record("cifar-resnet"), {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fixed per stratum"):
        cli._baseline_options({"baselines": {"sigma_mid": 0.03}})
