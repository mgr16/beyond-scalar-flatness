#!/usr/bin/env python3
"""Compute the frozen baseline battery with atomic, run-level resume semantics.

Every relaunch after an interruption MUST keep ``--resume`` (the default): completed runs are
validated against the ledger and skipped, and only missing rows are computed. ``--no-resume``
is for a fresh, empty artifact only. Each run's sigma_mid is its stratum's constant from
``configs/FEATURES_V1_strata.json`` (ESC-004 D3/D10.1), and the process runs with strict
numerics (D9.2).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.baselines import BASELINE_COLUMNS, compute_baselines  # noqa: E402
from src.experiments.budget import (  # noqa: E402
    DEFAULT_BASELINE_LEDGER,
    baseline_ledger_progress,
    enforce_pilot_budget,
    pilot_budget_limit,
)
from src.experiments.exclusions import (  # noqa: E402
    FROZEN_PILOT_RUN_COUNT,
    load_pilot_exclusions,
)
from src.experiments.pilot import pilot_profile_runtime  # noqa: E402
from src.loss_profiles.features_v1 import (  # noqa: E402
    FeatureSpecV1,
    load_feature_spec,
    validate_feature_profile,
)
from src.utils.environment import (  # noqa: E402
    ProducerEnvironment,
    event_numeric_fields,
    prepare_producer_environment,
)
from src.utils.provenance import require_training_code_sha  # noqa: E402
from src.utils.registry import RunRecord, RunRegistry, RunStatus  # noqa: E402

LINEAGE_COLUMNS: tuple[str, ...] = ("run_id", "config_hash", "code_sha", "replicate_id")
BASELINE_ARTIFACT_COLUMNS: tuple[str, ...] = (*LINEAGE_COLUMNS, *BASELINE_COLUMNS)
DEFAULT_OUTPUT = Path("artifacts/metrics/baselines.parquet")
DEFAULT_FEATURE_SPEC = Path("configs/FEATURES_V1.yaml")
DEFAULT_RUNTIME_LOG = DEFAULT_BASELINE_LEDGER
DEFAULT_BUDGET_BASE = Path("artifacts/metrics/baseline_registry_start.json")
DEFAULT_PILOT_EXCLUSIONS = Path("artifacts/registry/pilot_exclusions.json")
BUDGET_RECONCILIATION_TOLERANCE_HOURS = 1e-9
BASELINE_LEDGER_SCHEMA_VERSION = 2
DEFAULT_ATTEMPT_RESERVE_HOURS = 1.0
MINIMUM_ATTEMPT_RESERVE_HOURS = 1.0


class BaselineArtifactError(RuntimeError):
    """Raised when baseline inputs or an existing output violate invariants."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute one validated baseline row per trained experiment run."
    )
    parser.add_argument("--experiment", required=True, help="experiment name or YAML path")
    parser.add_argument(
        "--run-id",
        action="append",
        dest="run_ids",
        help="restrict execution to one run; may be repeated",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "append missing rows to an existing validated artifact (default: true); "
            "mandatory on every relaunch"
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runtime-log", type=Path)
    parser.add_argument("--budget-base", type=Path)
    parser.add_argument(
        "--attempt-reserve-hours",
        type=float,
        default=DEFAULT_ATTEMPT_RESERVE_HOURS,
        help="conservative per-attempt budget reservation checked before GPU work",
    )
    parser.add_argument(
        "--stale-attempt-hours",
        type=float,
        help=("reconcile exactly one interrupted baseline attempt with audited accelerator-hours"),
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    return parser


def _experiment_path(value: str) -> Path:
    direct = Path(value)
    candidates = (
        direct,
        Path("experiments") / f"{value}.yaml",
        Path("configs/experiments") / f"{value}.yaml",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"cannot find experiment {value!r}; checked {checked}")


def _load_experiment(value: str) -> dict[str, Any]:
    path = _experiment_path(value)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise TypeError(f"experiment {path} must contain a YAML mapping")
    result = dict(payload)
    if str(result.get("experiment", "")) != "pilot":
        raise ValueError("compute_baselines currently supports only --experiment pilot")
    return result


def _configured_run_ids(raw: Mapping[str, Any]) -> list[str]:
    configured_path = raw.get("run_ids_path")
    if configured_path is None:
        raise ValueError("pilot configuration lacks run_ids_path")
    path = Path(str(configured_path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("run_ids")
    if not isinstance(payload, list):
        raise TypeError(f"{path} must contain a JSON run-id list")
    if len(payload) != FROZEN_PILOT_RUN_COUNT:
        raise BaselineArtifactError(
            f"pilot run-id manifest must contain exactly {FROZEN_PILOT_RUN_COUNT} IDs, "
            f"found {len(payload)}"
        )
    values: list[str] = []
    for index, value in enumerate(payload):
        if not isinstance(value, str) or not value or value != value.strip():
            raise BaselineArtifactError(f"{path} contains an invalid run_id at position {index}")
        values.append(value)
    if len(values) != len(set(values)):
        raise BaselineArtifactError(f"{path} contains duplicate run ids")
    return values


def _select_run_ids(
    raw: Mapping[str, Any],
    explicit: Sequence[str] | None,
    *,
    eligible_run_ids: Sequence[str] | None = None,
) -> list[str]:
    configured = _configured_run_ids(raw)
    eligible = configured if eligible_run_ids is None else list(eligible_run_ids)
    if not explicit:
        return eligible
    selected = list(dict.fromkeys(value.strip() for value in explicit if value.strip()))
    if not selected:
        raise BaselineArtifactError("--run-id did not select a non-empty run id")
    unknown = sorted(set(selected).difference(configured))
    if unknown:
        raise BaselineArtifactError(
            f"requested run ids are absent from run_ids_path: {unknown[:5]}"
        )
    excluded = sorted(set(selected).difference(eligible))
    if excluded:
        raise BaselineArtifactError(f"requested baseline runs are excluded: {excluded[:5]}")
    return selected


def _exclusions_path(raw: Mapping[str, Any]) -> Path:
    configured = raw.get("pilot_exclusions_path", raw.get("exclusions_path"))
    return DEFAULT_PILOT_EXCLUSIONS if configured is None else Path(str(configured))


def _validated_pilot_population(
    raw: Mapping[str, Any],
    registry: RunRegistry,
) -> tuple[list[str], list[str], set[str]]:
    """Validate the frozen manifest and return manifest/eligible/excluded IDs."""

    manifest_run_ids = _configured_run_ids(raw)
    excluded_run_ids = set(load_pilot_exclusions(_exclusions_path(raw), registry))
    outside = sorted(excluded_run_ids.difference(manifest_run_ids))
    if outside:
        raise BaselineArtifactError(f"pilot exclusions are absent from run_ids_path: {outside[:5]}")
    eligible_run_ids = [run_id for run_id in manifest_run_ids if run_id not in excluded_run_ids]
    if not eligible_run_ids:
        raise BaselineArtifactError("pilot manifest contains no baseline-eligible runs")
    for run_id in eligible_run_ids:
        record = registry.require(run_id)
        if record.status is not RunStatus.DONE:
            raise BaselineArtifactError(
                f"baseline-eligible run {run_id} is {record.status.value}, not done"
            )
        if str(record.config.get("experiment", "")).lower() != "pilot":
            raise BaselineArtifactError(f"baseline-eligible run {run_id} is not experiment=pilot")
    return manifest_run_ids, eligible_run_ids, excluded_run_ids


def _require_eligible_code_sha(registry: RunRegistry, eligible_run_ids: list[str]) -> str:
    registered_shas = {registry.require(run_id).code_sha for run_id in eligible_run_ids}
    if len(registered_shas) != 1:
        raise BaselineArtifactError(
            "eligible baseline population spans more than one registered code SHA"
        )
    return require_training_code_sha(registered_shas.pop())


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _profile_path(record: RunRecord, raw: Mapping[str, Any]) -> Path:
    registered = record.artifact_paths.get("profile")
    if registered:
        registered_path = Path(registered)
        if registered_path.is_file():
            return registered_path
    profile_config = raw.get("profiles", raw.get("profile", {}))
    if not isinstance(profile_config, Mapping):
        raise TypeError("pilot profiles configuration must be a mapping")
    template = str(profile_config.get("output_path", "artifacts/profiles/raw_{run_id}.parquet"))
    return Path(template.format(run_id=record.run_id))


def _read_profile(record: RunRecord, raw: Mapping[str, Any]) -> pd.DataFrame:
    path = _profile_path(record, raw)
    if not path.is_file():
        raise FileNotFoundError(f"profile for {record.run_id} does not exist: {path}")
    frame = pd.read_parquet(path)
    if frame.empty:
        raise BaselineArtifactError(f"profile for {record.run_id} is empty")
    missing = sorted(set(LINEAGE_COLUMNS).difference(frame.columns))
    if missing:
        raise BaselineArtifactError(f"profile {path} lacks lineage columns: {missing}")
    expected = {
        "run_id": record.run_id,
        "config_hash": record.config_hash,
        "code_sha": record.code_sha,
    }
    for column, value in expected.items():
        observed = set(frame[column].astype(str))
        if observed != {value}:
            raise BaselineArtifactError(
                f"profile {path} has {column}={sorted(observed)}, expected {value!r}"
            )
    replicate_ids = pd.to_numeric(frame["replicate_id"], errors="coerce")
    if not replicate_ids.eq(0).any():
        raise BaselineArtifactError(f"profile {path} lacks canonical replicate_id=0")
    validate_feature_profile(frame.copy(), load_feature_spec())
    return frame


def _validate_output(frame: pd.DataFrame, *, allow_empty: bool = False) -> pd.DataFrame:
    missing = sorted(set(BASELINE_ARTIFACT_COLUMNS).difference(frame.columns))
    extra = sorted(set(frame.columns).difference(BASELINE_ARTIFACT_COLUMNS))
    if missing or extra:
        raise BaselineArtifactError(
            f"baseline artifact schema mismatch; missing={missing}, extra={extra}"
        )
    result = frame.loc[:, BASELINE_ARTIFACT_COLUMNS].copy()
    if result.empty:
        if allow_empty:
            return result
        raise BaselineArtifactError("baseline artifact is empty")
    empty_ids = result["run_id"].isna() | result["run_id"].astype(str).str.len().eq(0)
    if empty_ids.any():
        raise BaselineArtifactError("baseline artifact contains an empty run_id")
    duplicate_ids = sorted(
        result.loc[result["run_id"].duplicated(keep=False), "run_id"].astype(str).unique()
    )
    if duplicate_ids:
        raise BaselineArtifactError(
            f"baseline artifact has more than one row per run: {duplicate_ids[:5]}"
        )
    for column in ("config_hash", "code_sha"):
        invalid = result[column].isna() | result[column].astype(str).str.len().eq(0)
        if invalid.any():
            raise BaselineArtifactError(f"baseline artifact contains an empty {column}")
    replicate_ids = pd.to_numeric(result["replicate_id"], errors="coerce")
    if replicate_ids.isna().any() or not replicate_ids.eq(0).all():
        raise BaselineArtifactError("baseline artifact replicate_id must be exactly 0")
    nonfinite = [
        column
        for column in BASELINE_COLUMNS
        if any(not math.isfinite(float(value)) for value in result[column])
    ]
    if nonfinite:
        raise BaselineArtifactError(f"baseline artifact contains non-finite metrics: {nonfinite}")
    return result.sort_values("run_id", kind="stable").reset_index(drop=True)


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=BASELINE_ARTIFACT_COLUMNS)
    return _validate_output(pd.read_parquet(path))


def _validate_existing_lineage(
    frame: pd.DataFrame,
    records: Mapping[str, RunRecord],
    *,
    eligible_run_ids: set[str] | None = None,
) -> None:
    for row in frame.loc[:, LINEAGE_COLUMNS].to_dict(orient="records"):
        run_id = str(row["run_id"])
        record = records.get(run_id)
        if record is None:
            raise BaselineArtifactError(
                f"baseline artifact run {run_id} is absent from the configured registry"
            )
        if eligible_run_ids is not None and run_id not in eligible_run_ids:
            raise BaselineArtifactError(
                f"baseline artifact run {run_id} is outside the eligible pilot population"
            )
        for column in ("config_hash", "code_sha"):
            if str(row[column]) != str(getattr(record, column)):
                raise BaselineArtifactError(f"baseline artifact {column} mismatch for run {run_id}")
        if int(row["replicate_id"]) != 0:
            raise BaselineArtifactError(f"baseline artifact replicate_id mismatch for run {run_id}")


def _fsync_parent(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    validated = _validate_output(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        validated.to_parquet(temporary, index=False, engine="pyarrow")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_parent(path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_runtime(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    created = not path.exists()
    encoded = json.dumps(dict(payload), sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    if created:
        _fsync_parent(path)


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _write_json_atomic(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(dict(payload), stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_parent(path)
    finally:
        temporary.unlink(missing_ok=True)


def _run_ids_hash(run_ids: Sequence[str]) -> str:
    encoded = json.dumps(list(run_ids), separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _canonical_baseline_row(
    frame: pd.DataFrame,
) -> tuple[dict[str, str | int | float], str]:
    validated = _validate_output(frame)
    if len(validated) != 1:
        raise BaselineArtifactError("baseline runtime evidence must contain exactly one row")
    row = validated.iloc[0]
    payload: dict[str, str | int | float] = {
        "run_id": str(row["run_id"]),
        "config_hash": str(row["config_hash"]),
        "code_sha": str(row["code_sha"]),
        "replicate_id": int(row["replicate_id"]),
        **{column: float(row[column]) for column in BASELINE_COLUMNS},
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return payload, hashlib.sha256(encoded).hexdigest()


def _finite_gpu_hours(record: RunRecord, *, context: str) -> float:
    hours = float(record.gpu_hours)
    if not math.isfinite(hours) or hours < 0.0:
        raise BaselineArtifactError(
            f"{context} has invalid gpu_hours={hours!r} for run {record.run_id}"
        )
    return hours


def _enforce_finite_pilot_budget(
    registry: RunRegistry,
    run_ids: Sequence[str],
    raw: Mapping[str, Any],
    *,
    required_headroom_hours: float,
) -> float:
    configured = raw.get("budget", {})
    if not isinstance(configured, Mapping):
        raise TypeError("pilot budget configuration must be a mapping")
    base = float(configured.get("accelerator_hours", 30.0))
    allowance = float(configured.get("allowance_fraction", 0.20))
    if (
        not math.isfinite(base)
        or base <= 0.0
        or not math.isfinite(allowance)
        or not 0.0 <= allowance <= 1.0
    ):
        raise BaselineArtifactError("pilot budget must be finite and non-negative")
    limit = pilot_budget_limit(raw)
    if not math.isfinite(limit) or limit <= 0.0:
        raise BaselineArtifactError(f"pilot budget limit is invalid: {limit!r}")
    reserve = float(required_headroom_hours)
    if not math.isfinite(reserve) or reserve < 0.0:
        raise BaselineArtifactError("pilot budget headroom must be finite and non-negative")
    records = {record.run_id: record for record in registry.records()}
    missing = sorted(set(run_ids).difference(records))
    if missing:
        raise BaselineArtifactError(f"pilot budget registry is missing runs: {missing[:5]}")
    spent = math.fsum(
        _finite_gpu_hours(records[run_id], context="pilot budget") for run_id in run_ids
    )
    observed = enforce_pilot_budget(registry, run_ids, raw)
    if not math.isfinite(observed) or not math.isclose(
        observed, spent, rel_tol=0.0, abs_tol=BUDGET_RECONCILIATION_TOLERANCE_HOURS
    ):
        raise BaselineArtifactError(
            f"pilot budget helper returned {observed!r}, expected finite spent={spent:.12f}"
        )
    projected = spent + reserve
    if spent > limit or projected > limit:
        raise RuntimeError(
            f"pilot spent {spent:.6f} accelerator-hours"
            + (
                f" and reserves {reserve:.6f}, projecting {projected:.6f} above"
                if spent <= limit
                else ", exceeding"
            )
            + f" the {limit:.6f}-hour cap"
        )
    return spent


def _ensure_budget_base(
    path: Path,
    registry: RunRegistry,
    run_ids: Sequence[str],
    *,
    output: Path,
    runtime_log: Path,
) -> dict[str, Any]:
    ordered_ids = list(run_ids)
    if len(ordered_ids) != len(set(ordered_ids)):
        raise BaselineArtifactError("baseline budget population contains duplicate run IDs")
    records = {record.run_id: record for record in registry.records()}
    missing = sorted(set(ordered_ids).difference(records))
    if missing:
        raise BaselineArtifactError(f"baseline budget base is missing registry runs: {missing[:5]}")
    expected_hash = _run_ids_hash(ordered_ids)

    if not path.exists():
        runtime_present = runtime_log.exists() and bool(
            runtime_log.read_text(encoding="utf-8").strip()
        )
        if output.exists() or runtime_present:
            raise BaselineArtifactError(
                "cannot create baseline budget base after output or runtime ledger exists"
            )
        payload: dict[str, Any] = {
            "schema_version": 1,
            "created_at": _utc_timestamp(),
            "run_ids_sha256": expected_hash,
            "runs": {
                run_id: {
                    "config_hash": records[run_id].config_hash,
                    "code_sha": records[run_id].code_sha,
                    "gpu_hours": _finite_gpu_hours(records[run_id], context="baseline budget base"),
                }
                for run_id in ordered_ids
            },
        }
        _write_json_atomic(payload, path)

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BaselineArtifactError(f"cannot read baseline budget base {path}") from error
    if not isinstance(payload, Mapping) or int(payload.get("schema_version", -1)) != 1:
        raise BaselineArtifactError(f"invalid baseline budget base schema in {path}")
    if str(payload.get("run_ids_sha256", "")) != expected_hash:
        raise BaselineArtifactError("baseline budget population hash changed")
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, Mapping) or set(raw_runs) != set(ordered_ids):
        raise BaselineArtifactError("baseline budget base run IDs changed")
    normalized_runs: dict[str, dict[str, str | float]] = {}
    for run_id in ordered_ids:
        value = raw_runs[run_id]
        if not isinstance(value, Mapping):
            raise BaselineArtifactError(f"invalid baseline budget base row for {run_id}")
        config_hash_value = str(value.get("config_hash", ""))
        code_sha = str(value.get("code_sha", ""))
        hours = float(value.get("gpu_hours", float("nan")))
        if config_hash_value != records[run_id].config_hash or code_sha != records[run_id].code_sha:
            raise BaselineArtifactError(f"baseline budget base lineage changed for {run_id}")
        if not math.isfinite(hours) or hours < 0.0:
            raise BaselineArtifactError(f"invalid baseline budget base gpu_hours for {run_id}")
        normalized_runs[run_id] = {
            "config_hash": config_hash_value,
            "code_sha": code_sha,
            "gpu_hours": hours,
        }
    return {
        "schema_version": 1,
        "created_at": str(payload.get("created_at", "")),
        "run_ids_sha256": expected_hash,
        "runs": normalized_runs,
    }


def _ensure_protocol_binding(
    path: Path,
    *,
    registry_path: Path,
    output: Path,
    runtime_log: Path,
    budget_base: Path,
) -> None:
    expected = {
        "schema_version": 1,
        "registry_path": str(registry_path.resolve()),
        "output_path": str(output.resolve()),
        "runtime_log_path": str(runtime_log.resolve()),
        "budget_base_path": str(budget_base.resolve()),
    }
    if not path.exists():
        _write_json_atomic(expected, path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BaselineArtifactError(f"cannot read baseline protocol binding {path}") from error
    if payload != expected:
        raise BaselineArtifactError(
            "baseline protocol paths differ from the registry binding; resume with the original "
            "output, runtime log, and budget base"
        )


def _read_runtime_ledger(
    path: Path,
    records: Mapping[str, RunRecord],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    if not path.exists():
        return {}, {}, {}
    starts: dict[str, dict[str, Any]] = {}
    finishes: dict[str, dict[str, Any]] = {}
    commits: dict[str, dict[str, Any]] = {}
    active_by_run: dict[str, str] = {}
    committed_after_by_run: dict[str, float] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise BaselineArtifactError(
                f"invalid baseline runtime JSON at line {line_number}"
            ) from error
        if not isinstance(event, Mapping):
            raise BaselineArtifactError(f"baseline runtime line {line_number} is not an object")
        payload = dict(event)
        attempt_id = str(payload.get("attempt_id", ""))
        run_id = str(payload.get("run_id", ""))
        if (
            payload.get("schema_version") != BASELINE_LEDGER_SCHEMA_VERSION
            or not attempt_id
            or run_id not in records
        ):
            raise BaselineArtifactError(
                f"baseline runtime line {line_number} has invalid schema or attempt/run ID"
            )
        record = records[run_id]
        if (
            str(payload.get("config_hash", "")) != record.config_hash
            or str(payload.get("code_sha", "")) != record.code_sha
            or str(payload.get("phase", "")) != "baselines"
            or not str(payload.get("device", ""))
        ):
            raise BaselineArtifactError(f"baseline runtime line {line_number} has invalid lineage")
        kind = str(payload.get("event", ""))
        if kind == "baseline_attempt_started":
            if attempt_id in starts or attempt_id in finishes or attempt_id in commits:
                raise BaselineArtifactError(f"duplicate baseline attempt {attempt_id}")
            if run_id in active_by_run:
                raise BaselineArtifactError(
                    f"baseline run {run_id} has overlapping attempts "
                    f"{active_by_run[run_id]} and {attempt_id}"
                )
            if not str(payload.get("started_at", "")):
                raise BaselineArtifactError(f"baseline attempt {attempt_id} lacks started_at")
            before = float(payload.get("registry_gpu_hours_before", float("nan")))
            reserve = float(payload.get("attempt_reserve_hours", float("nan")))
            committed_after = committed_after_by_run.get(run_id, 0.0)
            if (
                not math.isfinite(before)
                or before < 0.0
                or not math.isfinite(reserve)
                or reserve < MINIMUM_ATTEMPT_RESERVE_HOURS
                or before + BUDGET_RECONCILIATION_TOLERANCE_HOURS < committed_after
            ):
                raise BaselineArtifactError(
                    f"baseline attempt {attempt_id} has invalid registry start hours"
                )
            starts[attempt_id] = payload
            active_by_run[run_id] = attempt_id
            continue
        if kind == "baseline_attempt_committed":
            if attempt_id not in finishes or attempt_id in commits:
                raise BaselineArtifactError(
                    f"baseline runtime line {line_number} has an unmatched commit"
                )
            finish = finishes[attempt_id]
            before = float(payload.get("registry_gpu_hours_before", float("nan")))
            target = float(payload.get("registry_gpu_hours_target", float("nan")))
            after = float(payload.get("registry_gpu_hours_after", float("nan")))
            if (
                run_id != str(finish["run_id"])
                or active_by_run.get(run_id) != attempt_id
                or str(payload["device"]) != str(finish["device"])
                or not math.isclose(
                    before,
                    float(finish["registry_gpu_hours_before"]),
                    rel_tol=0.0,
                    abs_tol=BUDGET_RECONCILIATION_TOLERANCE_HOURS,
                )
                or not math.isclose(
                    target,
                    float(finish["registry_gpu_hours_target"]),
                    rel_tol=0.0,
                    abs_tol=BUDGET_RECONCILIATION_TOLERANCE_HOURS,
                )
                or not math.isfinite(after)
                or after + BUDGET_RECONCILIATION_TOLERANCE_HOURS < target
                or not str(payload.get("committed_at", ""))
            ):
                raise BaselineArtifactError(f"baseline attempt {attempt_id} has invalid commit")
            commits[attempt_id] = payload
            committed_after_by_run[run_id] = after
            del active_by_run[run_id]
            continue
        if kind != "baseline_attempt_finished" or attempt_id not in starts:
            raise BaselineArtifactError(
                f"baseline runtime line {line_number} has an unmatched event"
            )
        if attempt_id in finishes:
            raise BaselineArtifactError(f"duplicate baseline finish {attempt_id}")
        start = starts[attempt_id]
        if (
            run_id != str(start["run_id"])
            or active_by_run.get(run_id) != attempt_id
            or str(payload["device"]) != str(start["device"])
        ):
            raise BaselineArtifactError(f"baseline attempt {attempt_id} changed identity")
        status = str(payload.get("status", ""))
        if status not in {"done", "failed", "interrupted"}:
            raise BaselineArtifactError(f"baseline attempt {attempt_id} has status={status!r}")
        error_value = payload.get("error")
        if (status == "done" and error_value is not None) or (
            status != "done" and not str(error_value or "")
        ):
            raise BaselineArtifactError(f"baseline attempt {attempt_id} has invalid status/error")
        elapsed = float(payload.get("elapsed_seconds", float("nan")))
        hours = float(payload.get("accelerator_hours", float("nan")))
        before = float(payload.get("registry_gpu_hours_before", float("nan")))
        target = float(payload.get("registry_gpu_hours_target", float("nan")))
        if (
            not math.isfinite(elapsed)
            or elapsed < 0.0
            or not math.isfinite(hours)
            or hours < 0.0
            or not math.isclose(hours, elapsed / 3600.0, rel_tol=0.0, abs_tol=1e-12)
            or not math.isclose(
                before,
                float(start["registry_gpu_hours_before"]),
                rel_tol=0.0,
                abs_tol=BUDGET_RECONCILIATION_TOLERANCE_HOURS,
            )
            or not math.isfinite(target)
            or not math.isclose(
                target,
                before + hours,
                rel_tol=0.0,
                abs_tol=BUDGET_RECONCILIATION_TOLERANCE_HOURS,
            )
        ):
            raise BaselineArtifactError(f"baseline attempt {attempt_id} has invalid runtime")
        raw_row = payload.get("baseline_row")
        row_sha256 = payload.get("baseline_row_sha256")
        if status == "done":
            if not isinstance(raw_row, Mapping) or not isinstance(row_sha256, str):
                raise BaselineArtifactError(
                    f"baseline attempt {attempt_id} lacks durable row evidence"
                )
            row_frame = _validate_output(pd.DataFrame([dict(raw_row)]))
            _validate_existing_lineage(row_frame, {run_id: record})
            canonical_row, expected_row_sha256 = _canonical_baseline_row(row_frame)
            if row_sha256 != expected_row_sha256:
                raise BaselineArtifactError(
                    f"baseline attempt {attempt_id} has an invalid row hash"
                )
            payload["baseline_row"] = canonical_row
        elif raw_row is not None or row_sha256 is not None:
            raise BaselineArtifactError(
                f"baseline attempt {attempt_id} has row evidence with status={status}"
            )
        finishes[attempt_id] = payload
    return starts, finishes, commits


def _validate_attempt_reservations(
    starts: Mapping[str, Mapping[str, Any]],
    finishes: Mapping[str, Mapping[str, Any]],
) -> None:
    for attempt_id, finish in finishes.items():
        reserve = float(starts[attempt_id]["attempt_reserve_hours"])
        hours = float(finish["accelerator_hours"])
        if hours > reserve + BUDGET_RECONCILIATION_TOLERANCE_HOURS:
            raise RuntimeError(
                f"baseline attempt {attempt_id} used {hours:.6f} hours, exceeding its "
                f"{reserve:.6f}-hour reservation; audit the remaining budget before resuming"
            )


def _reconcile_stale_attempt(
    path: Path,
    starts: Mapping[str, Mapping[str, Any]],
    finishes: Mapping[str, Mapping[str, Any]],
    stale_attempt_hours: float | None,
) -> None:
    open_ids = sorted(set(starts).difference(finishes))
    if stale_attempt_hours is None:
        if open_ids:
            raise BaselineArtifactError(
                f"baseline runtime has open attempt {open_ids[0]}; audit it before resuming"
            )
        return
    if len(open_ids) != 1:
        raise BaselineArtifactError(
            f"--stale-attempt-hours requires exactly one open attempt, found {len(open_ids)}"
        )
    hours = float(stale_attempt_hours)
    if not math.isfinite(hours) or hours < 0.0:
        raise BaselineArtifactError("--stale-attempt-hours must be finite and non-negative")
    attempt_id = open_ids[0]
    start = starts[attempt_id]
    before = float(start["registry_gpu_hours_before"])
    _append_runtime(
        path,
        {
            "schema_version": BASELINE_LEDGER_SCHEMA_VERSION,
            "event": "baseline_attempt_finished",
            "attempt_id": attempt_id,
            "run_id": str(start["run_id"]),
            "config_hash": str(start["config_hash"]),
            "code_sha": str(start["code_sha"]),
            "phase": "baselines",
            "device": str(start["device"]),
            "status": "interrupted",
            "error": "audited stale baseline attempt",
            "elapsed_seconds": hours * 3600.0,
            "accelerator_hours": hours,
            "registry_gpu_hours_before": before,
            "registry_gpu_hours_target": before + hours,
            "finished_at": _utc_timestamp(),
        },
    )


def _reconcile_registry_from_ledger(
    path: Path,
    base: Mapping[str, Any],
    finishes: Mapping[str, Mapping[str, Any]],
    commits: Mapping[str, Mapping[str, Any]],
    registry: RunRegistry,
) -> None:
    raw_runs = base["runs"]
    if not isinstance(raw_runs, Mapping):
        raise BaselineArtifactError("baseline budget base has invalid runs")
    run_ids = {str(run_id) for run_id in raw_runs}
    for finish in finishes.values():
        if str(finish["run_id"]) not in run_ids:
            raise BaselineArtifactError(
                f"baseline runtime run {finish['run_id']} is outside the budget population"
            )
    if not set(commits).issubset(finishes):
        raise BaselineArtifactError("baseline ledger contains a commit without a finish")

    required_floor = {
        str(run_id): float(value["gpu_hours"])
        for run_id, value in raw_runs.items()
        if isinstance(value, Mapping)
    }
    if set(required_floor) != run_ids or any(
        not math.isfinite(floor) or floor < 0.0 for floor in required_floor.values()
    ):
        raise BaselineArtifactError("baseline budget base has an invalid run row")
    for attempt_id, commit in commits.items():
        run_id = str(commit["run_id"])
        target = float(commit["registry_gpu_hours_target"])
        if not math.isfinite(target) or target < 0.0:
            raise BaselineArtifactError(f"baseline commit {attempt_id} has an invalid target")
        required_floor[run_id] = max(required_floor[run_id], target)

    current_records = {record.run_id: record for record in registry.records()}
    for run_id, floor in required_floor.items():
        current = current_records.get(run_id)
        if current is None:
            raise BaselineArtifactError(f"baseline registry is missing run {run_id}")
        observed = _finite_gpu_hours(current, context="baseline registry reconciliation")
        if observed < floor - BUDGET_RECONCILIATION_TOLERANCE_HOURS:
            current = registry.add_gpu_hours(run_id, floor - observed)
            current_records[run_id] = current

    uncommitted = [attempt_id for attempt_id in finishes if attempt_id not in commits]
    if len(uncommitted) > 1:
        raise BaselineArtifactError(
            f"baseline ledger has {len(uncommitted)} uncommitted attempts; audit before resuming"
        )
    if not uncommitted:
        return
    attempt_id = uncommitted[0]
    finish = finishes[attempt_id]
    run_id = str(finish["run_id"])
    before = float(finish["registry_gpu_hours_before"])
    target = float(finish["registry_gpu_hours_target"])
    hours = float(finish["accelerator_hours"])
    current = current_records[run_id]
    observed = _finite_gpu_hours(current, context="baseline attempt reconciliation")
    if math.isclose(
        observed,
        before,
        rel_tol=0.0,
        abs_tol=BUDGET_RECONCILIATION_TOLERANCE_HOURS,
    ):
        current = registry.add_gpu_hours(run_id, hours)
        observed = _finite_gpu_hours(current, context="baseline attempt commit")
    elif not math.isclose(
        observed,
        target,
        rel_tol=0.0,
        abs_tol=BUDGET_RECONCILIATION_TOLERANCE_HOURS,
    ):
        raise BaselineArtifactError(
            f"baseline attempt {attempt_id} has ambiguous registry hours: "
            f"observed={observed:.12f}, before={before:.12f}, target={target:.12f}"
        )
    if observed + BUDGET_RECONCILIATION_TOLERANCE_HOURS < target:
        raise BaselineArtifactError(f"baseline attempt {attempt_id} remains undercharged")
    _append_runtime(
        path,
        {
            "schema_version": BASELINE_LEDGER_SCHEMA_VERSION,
            "event": "baseline_attempt_committed",
            "attempt_id": attempt_id,
            "run_id": run_id,
            "config_hash": str(finish["config_hash"]),
            "code_sha": str(finish["code_sha"]),
            "phase": "baselines",
            "device": str(finish["device"]),
            "registry_gpu_hours_before": before,
            "registry_gpu_hours_target": target,
            "registry_gpu_hours_after": observed,
            "committed_at": _utc_timestamp(),
        },
    )


def _validate_published_rows_have_runtime(
    frame: pd.DataFrame,
    finishes: Mapping[str, Mapping[str, Any]],
    commits: Mapping[str, Mapping[str, Any]],
) -> None:
    successful = {
        str(finish["run_id"])
        for attempt_id, finish in finishes.items()
        if attempt_id in commits and str(finish["status"]) == "done"
    }
    missing = sorted(set(frame["run_id"].astype(str)).difference(successful))
    if missing:
        raise BaselineArtifactError(
            f"published baseline rows lack successful runtime evidence: {missing[:5]}"
        )


def _recover_committed_rows(
    frame: pd.DataFrame,
    finishes: Mapping[str, Mapping[str, Any]],
    commits: Mapping[str, Mapping[str, Any]],
    records: Mapping[str, RunRecord],
    *,
    eligible_run_ids: set[str] | None,
) -> tuple[pd.DataFrame, bool]:
    successful: dict[str, Mapping[str, Any]] = {}
    for attempt_id, finish in finishes.items():
        if attempt_id not in commits or str(finish["status"]) != "done":
            continue
        run_id = str(finish["run_id"])
        if run_id in successful:
            raise BaselineArtifactError(
                f"baseline ledger has more than one committed success for run {run_id}"
            )
        successful[run_id] = finish

    for row in frame.to_dict(orient="records"):
        run_id = str(row["run_id"])
        evidence = successful.get(run_id)
        if evidence is None:
            raise BaselineArtifactError(
                f"published baseline row {run_id} lacks a committed success"
            )
        _, observed_hash = _canonical_baseline_row(pd.DataFrame([row]))
        if observed_hash != str(evidence["baseline_row_sha256"]):
            raise BaselineArtifactError(
                f"published baseline row {run_id} differs from its runtime evidence"
            )

    existing_ids = set(frame["run_id"].astype(str))
    missing = [run_id for run_id in successful if run_id not in existing_ids]
    if not missing:
        return frame, False
    recovered_rows = [dict(successful[run_id]["baseline_row"]) for run_id in missing]
    recovered = pd.DataFrame(recovered_rows)
    combined = recovered if frame.empty else pd.concat([frame, recovered], ignore_index=True)
    combined = _validate_output(combined)
    _validate_existing_lineage(
        combined,
        records,
        eligible_run_ids=eligible_run_ids,
    )
    return combined, True


@contextmanager
def _exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def _exclusive_output_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_suffix(f"{path.suffix}.lock")
    with _exclusive_file_lock(lock_path):
        yield


def _runtime_raw(raw: Mapping[str, Any], device: str) -> dict[str, Any]:
    result = dict(raw)
    profile_config = result.get("profiles", result.get("profile", {}))
    if not isinstance(profile_config, Mapping):
        raise TypeError("pilot profiles configuration must be a mapping")
    result["profiles"] = {**dict(profile_config), "device": device}
    result.pop("_profile_context", None)
    return result


def _baseline_options(raw: Mapping[str, Any]) -> dict[str, Any]:
    configured = raw.get("baselines", {})
    if not isinstance(configured, Mapping):
        raise TypeError("pilot baselines configuration must be a mapping")
    if "sigma_mid" in configured:
        raise ValueError(
            "baselines.sigma_mid is fixed per stratum by FEATURES_V1_strata.json (ESC-004 D10.1)"
        )
    allowed = {
        "profile_family",
        "replicate_id",
        "hessian_max_examples",
        "lanczos_iterations",
        "hutchinson_probes",
        "sharpness_steps",
        "adaptive_eta",
        "volume_threshold",
        "volume_pseudocount",
    }
    unknown = sorted(set(configured).difference(allowed))
    if unknown:
        raise ValueError(f"unknown baseline configuration keys: {unknown}")
    result = {str(key): value for key, value in configured.items()}
    # The first perturbation bank is the canonical baseline sample when ICC
    # replicas are present. Runs without replicas also use replicate 0.
    result.setdefault("replicate_id", 0)
    return result


@lru_cache(maxsize=4)
def _feature_spec(path: str) -> FeatureSpecV1:
    return load_feature_spec(path)


def _stratum_sigma_mid(record: RunRecord, raw: Mapping[str, Any]) -> float:
    """The run's stratum sigma_mid from the FEATURES_V1 strata constants (ESC-004 D10.1)."""

    spec = _feature_spec(str(raw.get("feature_spec_path", DEFAULT_FEATURE_SPEC)))
    try:
        return spec.stratum_constants(record.stratum).sigma_mid
    except ValueError as error:
        raise BaselineArtifactError(f"run {record.run_id}: {error}") from error


def _compute_row(
    record: RunRecord,
    raw: Mapping[str, Any],
    *,
    device: str,
) -> dict[str, str | float]:
    if record.status is not RunStatus.DONE:
        raise BaselineArtifactError(f"run {record.run_id} is {record.status.value}, not done")
    if str(record.config.get("experiment", "")) != "pilot":
        raise BaselineArtifactError(f"run {record.run_id} is not a pilot run")
    profile = _read_profile(record, raw)
    runtime = pilot_profile_runtime(record.run_id, _runtime_raw(raw, device))
    model = runtime["model"]
    train_eval = runtime["train_eval"]
    loss_spec = runtime["loss_spec"]
    options = _baseline_options(raw)
    values = compute_baselines(
        model,
        train_eval,
        probe=runtime["probe"],
        profile=profile,
        loss_spec=loss_spec,
        sigma_mid=_stratum_sigma_mid(record, raw),
        n_train=int(record.config["n_train"]),
        label_noise=float(record.config["label_noise"]),
        seed=record.derived_seeds["baselines"],
        **options,
    )
    if tuple(values) != BASELINE_COLUMNS:
        raise BaselineArtifactError(
            f"baseline computation for {record.run_id} returned an unexpected schema"
        )
    return {
        "run_id": record.run_id,
        "config_hash": record.config_hash,
        "code_sha": record.code_sha,
        "replicate_id": 0,
        **values,
    }


def _resolve_runtime_log(output: Path, runtime_log: Path | None) -> Path:
    return runtime_log or (
        DEFAULT_RUNTIME_LOG
        if output == DEFAULT_OUTPUT
        else output.with_name(f"{output.stem}_runtime.jsonl")
    )


def compute_experiment_baselines(
    raw: Mapping[str, Any],
    run_ids: Sequence[str],
    *,
    output: Path = DEFAULT_OUTPUT,
    resume: bool = False,
    device: str = "auto",
    runtime_log: Path | None = None,
    budget_base: Path | None = None,
    stale_attempt_hours: float | None = None,
    attempt_reserve_hours: float = DEFAULT_ATTEMPT_RESERVE_HOURS,
    environment: ProducerEnvironment | None = None,
) -> pd.DataFrame:
    """Compute missing rows with ledger-first, crash-safe budget accounting."""

    selected_run_ids = list(dict.fromkeys(str(run_id) for run_id in run_ids))
    if not selected_run_ids:
        raise BaselineArtifactError("at least one run id is required")
    reserve_hours = float(attempt_reserve_hours)
    if not math.isfinite(reserve_hours) or reserve_hours < MINIMUM_ATTEMPT_RESERVE_HOURS:
        raise BaselineArtifactError(
            "baseline attempt reserve must be finite and at least "
            f"{MINIMUM_ATTEMPT_RESERVE_HOURS:.1f} hour"
        )
    registry_path = Path(str(raw.get("registry_path", "artifacts/registry/runs.parquet")))
    registry = RunRegistry(registry_path)
    resolved_device = _resolve_device(device)
    resolved_runtime_log = _resolve_runtime_log(output, runtime_log)
    resolved_budget_base = budget_base or (
        DEFAULT_BUDGET_BASE
        if output == DEFAULT_OUTPUT
        else output.with_name(f"{output.stem}_registry_start.json")
    )
    canonical_registry_path = registry_path.resolve()
    budget_lock = canonical_registry_path.with_suffix(
        f"{canonical_registry_path.suffix}.pilot-budget.lock"
    )
    protocol_binding = canonical_registry_path.with_suffix(
        f"{canonical_registry_path.suffix}.baseline_protocol.json"
    )
    eligible_set: set[str] | None = None
    if raw.get("run_ids_path"):
        budget_run_ids, eligible_run_ids, _ = _validated_pilot_population(raw, registry)
        base_run_ids = budget_run_ids
        eligible_set = set(eligible_run_ids)
        outside = sorted(set(selected_run_ids).difference(eligible_set))
        if outside:
            raise BaselineArtifactError(
                f"requested baseline runs are outside the eligible pilot population: {outside[:5]}"
            )
    else:
        base_run_ids = [record.run_id for record in registry.records()]
        budget_run_ids = base_run_ids
    with _exclusive_file_lock(budget_lock), _exclusive_output_lock(output):
        _ensure_protocol_binding(
            protocol_binding,
            registry_path=registry_path,
            output=output,
            runtime_log=resolved_runtime_log,
            budget_base=resolved_budget_base,
        )
        existing = _read_existing(output)
        records = {record.run_id: record for record in registry.records()}
        base = _ensure_budget_base(
            resolved_budget_base,
            registry,
            base_run_ids,
            output=output,
            runtime_log=resolved_runtime_log,
        )
        starts, finishes, commits = _read_runtime_ledger(resolved_runtime_log, records)
        _reconcile_stale_attempt(
            resolved_runtime_log,
            starts,
            finishes,
            stale_attempt_hours,
        )
        starts, finishes, commits = _read_runtime_ledger(resolved_runtime_log, records)
        _reconcile_registry_from_ledger(
            resolved_runtime_log,
            base,
            finishes,
            commits,
            registry,
        )
        starts, finishes, commits = _read_runtime_ledger(resolved_runtime_log, records)
        records = {record.run_id: record for record in registry.records()}
        existing, recovered = _recover_committed_rows(
            existing,
            finishes,
            commits,
            records,
            eligible_run_ids=eligible_set,
        )
        if recovered:
            _write_atomic(existing, output)
        _validate_attempt_reservations(starts, finishes)
        _validate_existing_lineage(existing, records, eligible_run_ids=eligible_set)
        _validate_published_rows_have_runtime(existing, finishes, commits)
        completed = set(existing["run_id"].astype(str))
        missing = [run_id for run_id in selected_run_ids if run_id not in completed]
        if output.exists() and missing and not resume:
            raise FileExistsError(
                f"{output} exists but lacks {len(missing)} requested rows; pass --resume"
            )
        _enforce_finite_pilot_budget(
            registry,
            budget_run_ids,
            raw,
            required_headroom_hours=reserve_hours if missing else 0.0,
        )
        if not missing:
            print(f"SKIP: all {len(selected_run_ids)} requested baseline rows already exist")
            return existing

        result = existing
        for run_id in missing:
            _enforce_finite_pilot_budget(
                registry,
                budget_run_ids,
                raw,
                required_headroom_hours=reserve_hours,
            )
            record = registry.get(run_id)
            if record is None:
                raise KeyError(f"run {run_id} is absent from the configured registry")
            registry_hours_before = _finite_gpu_hours(
                record,
                context="baseline attempt start",
            )
            attempt_id = uuid.uuid4().hex
            _append_runtime(
                resolved_runtime_log,
                {
                    "schema_version": BASELINE_LEDGER_SCHEMA_VERSION,
                    "event": "baseline_attempt_started",
                    "attempt_id": attempt_id,
                    "run_id": run_id,
                    "config_hash": record.config_hash,
                    "code_sha": record.code_sha,
                    "phase": "baselines",
                    "device": resolved_device,
                    "registry_gpu_hours_before": registry_hours_before,
                    "attempt_reserve_hours": reserve_hours,
                    "started_at": _utc_timestamp(),
                    **event_numeric_fields(environment),
                },
            )
            started = time.perf_counter()
            try:
                row = _compute_row(record, raw, device=resolved_device)
                row_frame = _validate_output(pd.DataFrame([row]))
                _validate_existing_lineage(
                    row_frame,
                    {run_id: record},
                    eligible_run_ids=eligible_set,
                )
                baseline_row, baseline_row_sha256 = _canonical_baseline_row(row_frame)
            except BaseException as error:
                elapsed = time.perf_counter() - started
                accelerator_hours = elapsed / 3600.0
                _append_runtime(
                    resolved_runtime_log,
                    {
                        "schema_version": BASELINE_LEDGER_SCHEMA_VERSION,
                        "event": "baseline_attempt_finished",
                        "attempt_id": attempt_id,
                        "run_id": run_id,
                        "config_hash": record.config_hash,
                        "code_sha": record.code_sha,
                        "phase": "baselines",
                        "device": resolved_device,
                        "status": "failed",
                        "error": f"{type(error).__name__}: {error}",
                        "elapsed_seconds": elapsed,
                        "accelerator_hours": accelerator_hours,
                        "registry_gpu_hours_before": registry_hours_before,
                        "registry_gpu_hours_target": (registry_hours_before + accelerator_hours),
                        "baseline_row": None,
                        "baseline_row_sha256": None,
                        "finished_at": _utc_timestamp(),
                        **event_numeric_fields(environment),
                    },
                )
                _, finishes, commits = _read_runtime_ledger(resolved_runtime_log, records)
                _reconcile_registry_from_ledger(
                    resolved_runtime_log,
                    base,
                    finishes,
                    commits,
                    registry,
                )
                try:
                    _enforce_finite_pilot_budget(
                        registry,
                        budget_run_ids,
                        raw,
                        required_headroom_hours=0.0,
                    )
                except BaseException as budget_error:
                    raise budget_error from error
                raise
            elapsed = time.perf_counter() - started
            accelerator_hours = elapsed / 3600.0
            _append_runtime(
                resolved_runtime_log,
                {
                    "schema_version": BASELINE_LEDGER_SCHEMA_VERSION,
                    "event": "baseline_attempt_finished",
                    "attempt_id": attempt_id,
                    "run_id": run_id,
                    "config_hash": record.config_hash,
                    "code_sha": record.code_sha,
                    "phase": "baselines",
                    "device": resolved_device,
                    "status": "done",
                    "error": None,
                    "elapsed_seconds": elapsed,
                    "accelerator_hours": accelerator_hours,
                    "registry_gpu_hours_before": registry_hours_before,
                    "registry_gpu_hours_target": registry_hours_before + accelerator_hours,
                    "baseline_row": baseline_row,
                    "baseline_row_sha256": baseline_row_sha256,
                    "finished_at": _utc_timestamp(),
                    **event_numeric_fields(environment),
                },
            )
            _, finishes, commits = _read_runtime_ledger(resolved_runtime_log, records)
            _reconcile_registry_from_ledger(
                resolved_runtime_log,
                base,
                finishes,
                commits,
                registry,
            )
            _, finishes, commits = _read_runtime_ledger(resolved_runtime_log, records)
            result, recovered = _recover_committed_rows(
                result,
                finishes,
                commits,
                records,
                eligible_run_ids=eligible_set,
            )
            if not recovered:
                raise BaselineArtifactError(f"committed baseline row {run_id} was not recoverable")
            _write_atomic(result, output)
            print(f"DONE {run_id}: baselines -> {output}; device={resolved_device}")
            _enforce_finite_pilot_budget(
                registry,
                budget_run_ids,
                raw,
                required_headroom_hours=0.0,
            )
            if accelerator_hours > reserve_hours + BUDGET_RECONCILIATION_TOLERANCE_HOURS:
                raise RuntimeError(
                    f"baseline attempt {attempt_id} used {accelerator_hours:.6f} hours, "
                    f"exceeding its {reserve_hours:.6f}-hour reservation"
                )
        return _validate_output(result)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    raw = _load_experiment(args.experiment)
    registry = RunRegistry(str(raw.get("registry_path", "artifacts/registry/runs.parquet")))
    _, eligible_run_ids, _ = _validated_pilot_population(raw, registry)
    run_ids = _select_run_ids(raw, args.run_ids, eligible_run_ids=eligible_run_ids)
    _require_eligible_code_sha(registry, eligible_run_ids)
    # ESC-004 D9.2: deterministic kernels, TF32 off in matmul and cuDNN, before any GPU call.
    environment = prepare_producer_environment(
        "compute_baselines", "strict", device=_resolve_device(args.device)
    )
    compute_experiment_baselines(
        raw,
        run_ids,
        environment=environment,
        output=args.output,
        resume=args.resume,
        device=args.device,
        runtime_log=args.runtime_log,
        budget_base=args.budget_base,
        stale_attempt_hours=args.stale_attempt_hours,
        attempt_reserve_hours=args.attempt_reserve_hours,
    )
    # Phase C2: the first measured run prices the remaining baselines in the C0 projection.
    done, first_seconds = baseline_ledger_progress(
        _resolve_runtime_log(args.output, args.runtime_log)
    )
    if first_seconds is not None:
        pending = len(set(eligible_run_ids) - done)
        print(
            f"baselines done={len(done)} first_run_elapsed_seconds={first_seconds:.1f} "
            f"pending={pending} projected_pending_hours={pending * first_seconds / 3600.0:.3f}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        BaselineArtifactError,
        FileExistsError,
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        print(f"compute_baselines: {error}", file=sys.stderr)
        raise SystemExit(2) from error
