from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.experiments.exclusions import (
    ExclusionManifestError,
    PilotExclusion,
    load_pilot_exclusions,
)
from src.utils.registry import RunRecord, RunRegistry, RunStatus


def _registry_with_record(
    tmp_path: Path,
    *,
    status: RunStatus = RunStatus.FAILED,
    attempts: int = 3,
    error: str = "FloatingPointError: non-finite training loss",
) -> tuple[RunRegistry, RunRecord]:
    registry = RunRegistry(tmp_path / "runs.parquet")
    record = registry.register(
        {"experiment": "pilot", "seed_index": 0},
        seed=0,
        code_sha="fa6231f",
        cell_id="pilot-036",
        stratum="fmnist-cnn_small",
    )
    if status is RunStatus.PENDING:
        return registry, record
    for attempt_index in range(attempts):
        assert registry.claim(record.run_id)
        is_final_attempt = attempt_index == attempts - 1
        if is_final_attempt and status is RunStatus.RUNNING:
            break
        if is_final_attempt and status is RunStatus.DONE:
            registry.mark_done(record.run_id)
            break
        registry.mark_failed(record.run_id, error)
    return registry, registry.require(record.run_id)


def _entry(record: RunRecord) -> dict[str, Any]:
    return {
        "run_id": record.run_id,
        "cell_id": record.cell_id,
        "seed_index": record.seed,
        "stratum": record.stratum,
        "error_class": "FloatingPointError",
        "attempts": max(3, record.attempt),
        "evidence": {
            "hosts": ["community-rtx4090", "secure-eu-cz-1-rtx4090"],
            "reproduction": "same failure reproduced across two hosts",
        },
        "decided_by": "ESC-003",
    }


def _write_manifest(path: Path, entries: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"schema_version": 1, "exclusions": entries}), encoding="utf-8")
    return path


@pytest.mark.parquet
def test_load_pilot_exclusions_validates_registry_evidence(tmp_path: Path) -> None:
    registry, record = _registry_with_record(tmp_path)
    manifest = _write_manifest(tmp_path / "pilot_exclusions.json", [_entry(record)])

    exclusions = load_pilot_exclusions(manifest, registry)

    assert set(exclusions) == {record.run_id}
    exclusion = exclusions[record.run_id]
    assert isinstance(exclusion, PilotExclusion)
    assert exclusion.cell_id == "pilot-036"
    assert exclusion.seed_index == 0
    assert exclusion.attempts == 3
    assert exclusion.evidence.hosts == (
        "community-rtx4090",
        "secure-eu-cz-1-rtx4090",
    )


@pytest.mark.parquet
@pytest.mark.parametrize("status", [RunStatus.PENDING, RunStatus.RUNNING, RunStatus.DONE])
def test_load_pilot_exclusions_rejects_healthy_or_active_runs(
    tmp_path: Path, status: RunStatus
) -> None:
    registry, record = _registry_with_record(tmp_path, status=status)
    manifest = _write_manifest(tmp_path / "pilot_exclusions.json", [_entry(record)])

    with pytest.raises(ExclusionManifestError, match="must be FAILED"):
        load_pilot_exclusions(manifest, registry)


@pytest.mark.parquet
def test_load_pilot_exclusions_requires_three_matching_attempts(tmp_path: Path) -> None:
    registry, record = _registry_with_record(tmp_path, attempts=2)
    manifest = _write_manifest(tmp_path / "pilot_exclusions.json", [_entry(record)])

    with pytest.raises(ExclusionManifestError, match="only 2 registry attempts"):
        load_pilot_exclusions(manifest, registry)


@pytest.mark.parquet
def test_load_pilot_exclusions_requires_matching_error_class(tmp_path: Path) -> None:
    registry, record = _registry_with_record(
        tmp_path, error="RuntimeError: transient provider failure"
    )
    manifest = _write_manifest(tmp_path / "pilot_exclusions.json", [_entry(record)])

    with pytest.raises(ExclusionManifestError, match="error class disagrees"):
        load_pilot_exclusions(manifest, registry)


@pytest.mark.parquet
@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda entry: entry.update(cell_id="pilot-035"), "cell_id disagrees"),
        (lambda entry: entry.update(seed_index=1), "seed_index disagrees"),
        (lambda entry: entry.update(stratum="fmnist-mlp_small"), "stratum disagrees"),
        (lambda entry: entry.update(attempts=4), "attempts disagree"),
    ],
)
def test_load_pilot_exclusions_rejects_manifest_registry_drift(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    registry, record = _registry_with_record(tmp_path)
    entry = _entry(record)
    mutate(entry)
    manifest = _write_manifest(tmp_path / "pilot_exclusions.json", [entry])

    with pytest.raises(ExclusionManifestError, match=message):
        load_pilot_exclusions(manifest, registry)


@pytest.mark.parquet
def test_load_pilot_exclusions_rejects_unknown_and_duplicate_ids(tmp_path: Path) -> None:
    registry, record = _registry_with_record(tmp_path)
    entry = _entry(record)
    unknown = dict(entry, run_id="not-registered")
    unknown_manifest = _write_manifest(tmp_path / "unknown.json", [unknown])
    duplicate_manifest = _write_manifest(tmp_path / "duplicate.json", [entry, entry])

    with pytest.raises(ExclusionManifestError, match="does not exist"):
        load_pilot_exclusions(unknown_manifest, registry)
    with pytest.raises(ExclusionManifestError, match="duplicate excluded run_id"):
        load_pilot_exclusions(duplicate_manifest, registry)


@pytest.mark.parquet
def test_load_pilot_exclusions_rejects_unversioned_or_extended_schema(tmp_path: Path) -> None:
    registry, record = _registry_with_record(tmp_path)
    entry = _entry(record)
    entry["unreviewed"] = True
    manifest = _write_manifest(tmp_path / "pilot_exclusions.json", [entry])

    with pytest.raises(ExclusionManifestError, match=r"extra=\['unreviewed'\]"):
        load_pilot_exclusions(manifest, registry)

    manifest.write_text(json.dumps({"schema_version": 2, "exclusions": []}), encoding="utf-8")
    with pytest.raises(ExclusionManifestError, match=r"unsupported.*schema_version"):
        load_pilot_exclusions(manifest, registry)


@pytest.mark.parquet
def test_load_pilot_exclusions_fails_closed_at_a_fifth_exclusion(tmp_path: Path) -> None:
    registry, record = _registry_with_record(tmp_path)
    manifest = _write_manifest(tmp_path / "pilot_exclusions.json", [_entry(record)] * 5)

    with pytest.raises(ExclusionManifestError, match="fifth exclusion requires escalation"):
        load_pilot_exclusions(manifest, registry)


def test_load_pilot_exclusions_requires_a_manifest(tmp_path: Path) -> None:
    with pytest.raises(ExclusionManifestError, match="does not exist"):
        load_pilot_exclusions(tmp_path / "missing.json", RunRegistry(tmp_path / "runs.parquet"))
