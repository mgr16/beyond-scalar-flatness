"""Resume-safe Parquet registry for experiment runs."""

from __future__ import annotations

import importlib
import json
import os
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.utils.config import canonical_json, config_hash, make_run_id


class RegistryError(RuntimeError):
    """Base error for registry operations."""


class RegistryDependencyError(RegistryError):
    """Raised when the configured Parquet engine is unavailable."""


class RegistryConflictError(RegistryError):
    """Raised when an existing run identifier has incompatible provenance."""


class RegistryCorruptionError(RegistryError):
    """Raised when persisted rows violate registry invariants."""


class InvalidStatusTransition(RegistryError):
    """Raised for an unsupported run-state transition."""


class RunStatus(StrEnum):
    """Frozen lifecycle states for one experiment run."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class RunRecord(BaseModel):
    """Typed logical representation of one row in ``runs.parquet``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    config_hash: str
    code_sha: str
    seed: int
    replicate_id: int = 0
    status: RunStatus = RunStatus.PENDING
    cell_id: str = ""
    stratum: str = ""
    config_json: str
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    derived_seeds: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    attempt: int = 0
    gpu_hours: float = 0.0
    error: str | None = None

    @property
    def config(self) -> dict[str, Any]:
        """Return the canonical configuration stored in this record."""

        value = json.loads(self.config_json)
        if not isinstance(value, dict):
            raise RegistryCorruptionError(f"Config for {self.run_id} is not a mapping")
        return value


_COLUMNS = (
    "run_id",
    "config_hash",
    "code_sha",
    "seed",
    "replicate_id",
    "status",
    "cell_id",
    "stratum",
    "config_json",
    "artifact_paths_json",
    "derived_seeds_json",
    "metadata_json",
    "created_at",
    "updated_at",
    "started_at",
    "finished_at",
    "attempt",
    "gpu_hours",
    "error",
)

_ALLOWED_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.PENDING: frozenset(
        {RunStatus.PENDING, RunStatus.RUNNING, RunStatus.DONE, RunStatus.FAILED}
    ),
    RunStatus.RUNNING: frozenset(
        {RunStatus.RUNNING, RunStatus.PENDING, RunStatus.DONE, RunStatus.FAILED}
    ),
    RunStatus.FAILED: frozenset({RunStatus.FAILED, RunStatus.PENDING, RunStatus.RUNNING}),
    RunStatus.DONE: frozenset({RunStatus.DONE}),
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def can_transition(current: RunStatus | str, target: RunStatus | str) -> bool:
    """Return whether the lifecycle permits a transition."""

    current_status = RunStatus(current)
    target_status = RunStatus(target)
    return target_status in _ALLOWED_TRANSITIONS[current_status]


def _require_transition(current: RunStatus, target: RunStatus) -> None:
    if not can_transition(current, target):
        message = f"Cannot transition a run from {current.value} to {target.value}"
        raise InvalidStatusTransition(message)


def _parquet_modules() -> tuple[Any, Any]:
    try:
        import pandas
        import pyarrow
    except ImportError as exc:
        raise RegistryDependencyError(
            "RunRegistry requires pandas and pyarrow; install the project environment with "
            "`make setup`"
        ) from exc
    return pandas, pyarrow


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    """Serialize registry mutations between local processes on POSIX systems."""

    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+")
    try:
        try:
            fcntl: Any = importlib.import_module("fcntl")
        except ImportError:  # pragma: no cover - project execution targets are POSIX
            fcntl = None
        if fcntl is not None:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _record_to_row(record: RunRecord) -> dict[str, Any]:
    return {
        "run_id": record.run_id,
        "config_hash": record.config_hash,
        "code_sha": record.code_sha,
        "seed": record.seed,
        "replicate_id": record.replicate_id,
        "status": record.status.value,
        "cell_id": record.cell_id,
        "stratum": record.stratum,
        "config_json": record.config_json,
        "artifact_paths_json": canonical_json(record.artifact_paths),
        "derived_seeds_json": canonical_json(record.derived_seeds),
        "metadata_json": canonical_json(record.metadata),
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "attempt": record.attempt,
        "gpu_hours": record.gpu_hours,
        "error": record.error,
    }


def _optional_string(value: Any, pandas: Any) -> str | None:
    if value is None or bool(pandas.isna(value)):
        return None
    return str(value)


def _json_mapping(value: Any, *, field: str, run_id: str) -> dict[str, Any]:
    try:
        parsed = json.loads(str(value))
    except (TypeError, json.JSONDecodeError) as exc:
        raise RegistryCorruptionError(f"Invalid {field} for run {run_id}") from exc
    if not isinstance(parsed, dict):
        raise RegistryCorruptionError(f"{field} for run {run_id} is not a mapping")
    return parsed


def _row_to_record(row: Mapping[str, Any], pandas: Any) -> RunRecord:
    run_id = str(row["run_id"])
    artifacts = _json_mapping(row["artifact_paths_json"], field="artifact paths", run_id=run_id)
    seeds = _json_mapping(row["derived_seeds_json"], field="derived seeds", run_id=run_id)
    metadata = _json_mapping(row["metadata_json"], field="metadata", run_id=run_id)
    try:
        return RunRecord(
            run_id=run_id,
            config_hash=str(row["config_hash"]),
            code_sha=str(row["code_sha"]),
            seed=int(row["seed"]),
            replicate_id=int(row["replicate_id"]),
            status=RunStatus(str(row["status"])),
            cell_id=str(row["cell_id"]),
            stratum=str(row["stratum"]),
            config_json=str(row["config_json"]),
            artifact_paths={str(key): str(value) for key, value in artifacts.items()},
            derived_seeds={str(key): int(value) for key, value in seeds.items()},
            metadata=metadata,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            started_at=_optional_string(row["started_at"], pandas),
            finished_at=_optional_string(row["finished_at"], pandas),
            attempt=int(row["attempt"]),
            gpu_hours=float(row["gpu_hours"]),
            error=_optional_string(row["error"], pandas),
        )
    except (TypeError, ValueError) as exc:
        raise RegistryCorruptionError(f"Invalid row for run {run_id}: {exc}") from exc


class RunRegistry:
    """Atomic, idempotent interface to ``artifacts/registry/runs.parquet``."""

    def __init__(self, path: str | Path = "artifacts/registry/runs.parquet") -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(f"{self.path.suffix}.lock")

    def _read_unlocked(self) -> list[RunRecord]:
        if not self.path.exists():
            return []
        pandas, _ = _parquet_modules()
        try:
            frame = pandas.read_parquet(self.path, engine="pyarrow")
        except Exception as exc:
            raise RegistryCorruptionError(f"Could not read registry {self.path}: {exc}") from exc

        # Pre-P1 registries are migrated losslessly: a training run is the
        # canonical replicate by definition.
        if "replicate_id" not in frame.columns:
            frame["replicate_id"] = 0
        missing = sorted(set(_COLUMNS).difference(frame.columns))
        if missing:
            raise RegistryCorruptionError(f"Registry {self.path} is missing columns: {missing}")
        records = [_row_to_record(row, pandas) for row in frame.to_dict(orient="records")]
        identifiers = [record.run_id for record in records]
        duplicates = sorted(run_id for run_id, count in Counter(identifiers).items() if count > 1)
        if duplicates:
            raise RegistryCorruptionError(f"Registry contains duplicate run IDs: {duplicates}")
        return records

    def _write_unlocked(self, records: Sequence[RunRecord]) -> None:
        pandas, _ = _parquet_modules()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = [_record_to_row(record) for record in sorted(records, key=lambda item: item.run_id)]
        frame = pandas.DataFrame(rows, columns=_COLUMNS)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            frame.to_parquet(temporary, index=False, engine="pyarrow")
            os.replace(temporary, self.path)
        except Exception as exc:
            raise RegistryError(f"Could not atomically write registry {self.path}: {exc}") from exc
        finally:
            temporary.unlink(missing_ok=True)

    def records(self, *, status: RunStatus | str | None = None) -> list[RunRecord]:
        """Return records ordered by run identifier, optionally filtered by status."""

        with _exclusive_lock(self.lock_path):
            records = self._read_unlocked()
        if status is not None:
            wanted = RunStatus(status)
            records = [record for record in records if record.status is wanted]
        return sorted(records, key=lambda record: record.run_id)

    def get(self, run_id: str) -> RunRecord | None:
        """Return a record or ``None`` when it is not registered."""

        return next((record for record in self.records() if record.run_id == run_id), None)

    def require(self, run_id: str) -> RunRecord:
        """Return a record, raising ``KeyError`` when absent."""

        record = self.get(run_id)
        if record is None:
            raise KeyError(run_id)
        return record

    def register(
        self,
        config: Any,
        *,
        seed: int,
        code_sha: str,
        cell_id: str = "",
        stratum: str = "",
        artifact_paths: Mapping[str, str | Path] | None = None,
        derived_seeds: Mapping[str, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunRecord:
        """Register a pending run exactly once and return its stable record.

        Repeating the same call is a no-op. Reusing a run identifier with different provenance
        raises :class:`RegistryConflictError` instead of silently overwriting data.
        """

        canonical = canonical_json(config)
        digest = config_hash(config)
        expected_id = make_run_id(config, seed, code_sha)
        if run_id is not None and run_id != expected_id:
            raise RegistryConflictError(
                f"Explicit run_id {run_id} does not match derived run_id {expected_id}"
            )
        identifier = expected_id
        now = _utc_now()
        new_record = RunRecord(
            run_id=identifier,
            config_hash=digest,
            code_sha=code_sha,
            seed=seed,
            cell_id=cell_id,
            stratum=stratum,
            config_json=canonical,
            artifact_paths={key: str(value) for key, value in (artifact_paths or {}).items()},
            derived_seeds=dict(derived_seeds or {}),
            metadata=dict(metadata or {}),
            created_at=now,
            updated_at=now,
        )

        with _exclusive_lock(self.lock_path):
            records = self._read_unlocked()
            existing = next((record for record in records if record.run_id == identifier), None)
            if existing is not None:
                provenance = (
                    existing.config_hash,
                    existing.code_sha,
                    existing.seed,
                    existing.cell_id,
                    existing.stratum,
                )
                requested = (digest, code_sha, seed, cell_id, stratum)
                if provenance != requested:
                    raise RegistryConflictError(
                        f"Run {identifier} already exists with incompatible provenance"
                    )
                return existing
            records.append(new_record)
            self._write_unlocked(records)
        return new_record

    def update_status(
        self,
        run_id: str,
        status: RunStatus | str,
        *,
        error: str | None = None,
        artifact_paths: Mapping[str, str | Path] | None = None,
        gpu_hours: float | None = None,
    ) -> RunRecord:
        """Transition a run atomically while preserving its immutable provenance."""

        target = RunStatus(status)
        if gpu_hours is not None and gpu_hours < 0:
            raise RegistryError("gpu_hours must be non-negative")

        with _exclusive_lock(self.lock_path):
            records = self._read_unlocked()
            index = next((i for i, record in enumerate(records) if record.run_id == run_id), None)
            if index is None:
                raise KeyError(run_id)
            current = records[index]
            _require_transition(current.status, target)

            updates: dict[str, Any] = {}
            changed_status = current.status is not target
            if changed_status:
                now = _utc_now()
                updates.update({"status": target, "updated_at": now})
                if target is RunStatus.RUNNING:
                    updates.update(
                        {
                            "attempt": current.attempt + 1,
                            "started_at": now,
                            "finished_at": None,
                            "error": None,
                        }
                    )
                elif target in {RunStatus.DONE, RunStatus.FAILED}:
                    updates["finished_at"] = now
                    if target is RunStatus.DONE:
                        updates["error"] = None
                elif target is RunStatus.PENDING:
                    updates.update({"started_at": None, "finished_at": None, "error": None})

            if error is not None:
                updates["error"] = error
            if artifact_paths:
                updates["artifact_paths"] = {
                    **current.artifact_paths,
                    **{key: str(value) for key, value in artifact_paths.items()},
                }
            if gpu_hours is not None:
                updates["gpu_hours"] = gpu_hours

            if not updates:
                return current
            if not changed_status:
                updates["updated_at"] = _utc_now()
            updated = current.model_copy(update=updates)
            records[index] = updated
            self._write_unlocked(records)
        return updated

    def claim(self, run_id: str) -> bool:
        """Claim a pending or failed run; return ``False`` for running or completed runs."""

        with _exclusive_lock(self.lock_path):
            records = self._read_unlocked()
            index = next((i for i, record in enumerate(records) if record.run_id == run_id), None)
            if index is None:
                raise KeyError(run_id)
            record = records[index]
            if record.status in {RunStatus.RUNNING, RunStatus.DONE}:
                return False
            now = _utc_now()
            records[index] = record.model_copy(
                update={
                    "status": RunStatus.RUNNING,
                    "updated_at": now,
                    "started_at": now,
                    "finished_at": None,
                    "attempt": record.attempt + 1,
                    "error": None,
                }
            )
            self._write_unlocked(records)
        return True

    def should_run(self, run_id: str) -> bool:
        """Return whether an idempotent resume loop should attempt this run."""

        record = self.get(run_id)
        return record is None or record.status in {RunStatus.PENDING, RunStatus.FAILED}

    def mark_done(
        self,
        run_id: str,
        *,
        artifact_paths: Mapping[str, str | Path] | None = None,
        gpu_hours: float | None = None,
    ) -> RunRecord:
        """Mark a run complete."""

        return self.update_status(
            run_id,
            RunStatus.DONE,
            artifact_paths=artifact_paths,
            gpu_hours=gpu_hours,
        )

    def mark_failed(self, run_id: str, error: str) -> RunRecord:
        """Mark a run failed with a resumable diagnostic."""

        if not error:
            raise RegistryError("A failed run requires a non-empty error message")
        return self.update_status(run_id, RunStatus.FAILED, error=error)

    def add_gpu_hours(self, run_id: str, gpu_hours: float) -> RunRecord:
        """Atomically add accelerator time without changing the run lifecycle."""

        if gpu_hours < 0:
            raise RegistryError("gpu_hours increment must be non-negative")
        with _exclusive_lock(self.lock_path):
            records = self._read_unlocked()
            index = next((i for i, record in enumerate(records) if record.run_id == run_id), None)
            if index is None:
                raise KeyError(run_id)
            current = records[index]
            updated = current.model_copy(
                update={
                    "gpu_hours": current.gpu_hours + gpu_hours,
                    "updated_at": _utc_now(),
                }
            )
            records[index] = updated
            self._write_unlocked(records)
        return updated

    def requeue(self, run_id: str, *, include_running: bool = False) -> RunRecord:
        """Return a failed run (or explicitly a stale running run) to pending."""

        record = self.require(run_id)
        if record.status is RunStatus.DONE:
            raise InvalidStatusTransition("Completed runs cannot be requeued")
        if record.status is RunStatus.RUNNING and not include_running:
            raise InvalidStatusTransition(
                "Running run may be active; pass include_running=True only after stale-run audit"
            )
        return self.update_status(run_id, RunStatus.PENDING)

    def status_counts(self) -> dict[str, int]:
        """Return counts for all frozen states, including zero-count states."""

        counts = Counter(record.status.value for record in self.records())
        return {status.value: counts[status.value] for status in RunStatus}


__all__ = [
    "InvalidStatusTransition",
    "RegistryConflictError",
    "RegistryCorruptionError",
    "RegistryDependencyError",
    "RegistryError",
    "RunRecord",
    "RunRegistry",
    "RunStatus",
    "can_transition",
]
