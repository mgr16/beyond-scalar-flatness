"""Outcome-blind, resume-safe execution of the frozen T17 random-label runs.

This module is deliberately write-only with respect to outcome artifacts.  It
may create an ``outcomes_*.parquet`` file and verify that the path exists, but
it never opens or reads one.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.datasets import load_training_pool
from src.evaluation.lockbox import write_outcomes
from src.evaluation.outcomes import evaluate_outcome_bundle
from src.experiments.budget import enforce_pilot_budget, pilot_budget_limit
from src.experiments.controls import (
    RANDOM_LABEL_PLAN_VERSION,
    RANDOM_LABEL_SEED_PURPOSES,
    ControlArtifactError,
    ControlSettings,
    RandomLabelControlsMissing,
    build_random_label_plan,
    canonical_records,
    load_pilot_records,
    validate_random_label_artifacts,
    validate_random_label_checkpoint,
)
from src.experiments.pilot import IndexedLabelDataset, build_run_model, reconstruct_run_data
from src.functional_metrics.fused_eval import (
    FixedBatch,
    LossSpec,
    configure_inference_numerics,
)
from src.loss_profiles.profile_builder import ProfileConfig, build_profile
from src.training.train import TrainingConfig, train
from src.utils.config import canonical_json, config_hash, make_run_id
from src.utils.environment import ProducerEnvironment, event_numeric_fields
from src.utils.provenance import require_training_code_sha
from src.utils.registry import RunRecord, RunRegistry, RunStatus
from src.utils.seeds import SeedDeriver

_REQUIRED_ARTIFACTS = ("checkpoint", "metrics", "outcomes", "runtime", "profile")
# Frozen, outcome-blind operational projection from the CUDA preflight and
# observed training runtimes: <=0.09 h training + <=0.11 h A+B/64 profiling,
# with 0.10 h reserved for outcomes, storage latency, and safety margin.
RANDOM_LABEL_RUN_RESERVE_HOURS = 0.30


@dataclass(frozen=True, slots=True)
class RandomLabelData:
    """Clean inputs plus deterministic random targets for one T17 run."""

    train_dataset: Any
    clean_train_dataset: Any
    val_dataset: Any
    train_eval: FixedBatch
    probe: FixedBatch
    clean_labels: np.ndarray[Any, np.dtype[np.int64]]
    random_labels: np.ndarray[Any, np.dtype[np.int64]]


@dataclass(frozen=True, slots=True)
class RandomLabelArtifacts:
    """The five durable artifacts required before a registry row becomes DONE."""

    checkpoint: Path
    metrics: Path
    outcomes: Path
    runtime: Path
    profile: Path
    epochs_completed: int


@contextmanager
def exclusive_grid_lock(path: str | Path) -> Iterator[None]:
    """Exclude pilot and T17 runners using the shared POSIX grid lock."""

    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another training runner holds {lock_path}") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def generate_random_labels(
    clean_labels: Sequence[int] | np.ndarray[Any, Any],
    *,
    seed: int,
    classes: int = 10,
) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Sample iid uniform class labels independently of the supplied clean labels."""

    clean = np.asarray(clean_labels)
    if clean.ndim != 1:
        raise ValueError("clean labels must be one-dimensional")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("random-label seed must be a non-negative integer")
    if classes <= 1:
        raise ValueError("classes must be greater than one")
    return np.random.default_rng(seed).integers(
        0,
        classes,
        size=clean.size,
        dtype=np.int64,
    )


def _reject_lockbox(path: str | Path) -> Path:
    candidate = Path(path)
    inspected = (candidate, candidate.resolve(strict=False))
    if any("lockbox" in part.lower() for resolved in inspected for part in resolved.parts):
        raise ControlArtifactError(f"T17 refuses LOCKBOX path: {candidate}")
    return candidate


def _load_json_mapping(path: Path) -> dict[str, Any]:
    _reject_lockbox(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a JSON mapping")
    return payload


def _validated_plan(settings: ControlSettings) -> dict[str, Any]:
    plan = _load_json_mapping(settings.outputs.random_label_plan)
    if str(plan.get("schema_version", "")) != RANDOM_LABEL_PLAN_VERSION:
        raise ControlArtifactError("random-label plan schema version is unsupported")
    plan_id = str(plan.get("control_plan_id", ""))
    if not plan_id:
        raise ControlArtifactError("random-label plan lacks control_plan_id")
    if str(plan.get("protocol", "")) != settings.random_labels.protocol:
        raise ControlArtifactError("random-label plan protocol differs from controls.yaml")
    if float(plan.get("fraction", -1.0)) != settings.random_labels.fraction:
        raise ControlArtifactError("random-label plan fraction differs from controls.yaml")

    raw_entries = plan.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) != 8:
        raise ControlArtifactError("random-label plan must contain exactly eight entries")
    core_entries: list[dict[str, Any]] = []
    sources: set[str] = set()
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, Mapping):
            raise TypeError("random-label plan entry must be a mapping")
        entry = dict(raw_entry)
        scientific_raw = entry.get("scientific_config")
        if not isinstance(scientific_raw, Mapping):
            raise TypeError("random-label plan entry lacks scientific_config")
        scientific = dict(scientific_raw)
        if str(scientific.pop("control_plan_id", "")) != plan_id:
            raise ControlArtifactError("plan entry has an incoherent control_plan_id")
        source = str(entry.get("source_run_id", ""))
        if not source or source in sources:
            raise ControlArtifactError("random-label plan source ids must be non-empty and unique")
        sources.add(source)
        entry["scientific_config"] = scientific
        core_entries.append(entry)
    expected_id = config_hash(
        {
            "schema_version": plan.get("schema_version"),
            "protocol": plan.get("protocol"),
            "fraction": plan.get("fraction"),
            "entries": core_entries,
        }
    )
    if expected_id != plan_id:
        raise ControlArtifactError(
            f"random-label control_plan_id is invalid ({plan_id} != {expected_id})"
        )

    contract = plan.get("training_contract")
    if not isinstance(contract, Mapping):
        raise ControlArtifactError("random-label plan lacks training_contract")
    if int(contract.get("master_seed", -1)) != settings.profiles.master_seed:
        raise ControlArtifactError("random-label plan master seed differs from controls.yaml")
    required = contract.get("required_artifacts")
    if not isinstance(required, list) or not {"checkpoint", "outcomes", "profile"}.issubset(
        {str(value) for value in required}
    ):
        raise ControlArtifactError("random-label plan omits required real artifacts")
    return plan


def _validate_settings_paths(settings: ControlSettings) -> None:
    paths = (
        settings.registry_path,
        settings.pilot_run_ids_path,
        settings.profile_dir,
        settings.profile_runtime_ledger,
        settings.control_runtime_ledger,
        settings.feature_spec_path,
        settings.outputs.controls,
        settings.outputs.reliability,
        settings.outputs.report,
        settings.outputs.random_label_plan,
    )
    for path in paths:
        _reject_lockbox(path)


def _read_pilot_run_ids(path: Path) -> list[str]:
    """Read either supported pilot manifest representation without outcome access."""

    _reject_lockbox(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("run_ids")
    if not isinstance(payload, list) or not payload:
        raise ControlArtifactError(f"{path} must contain a non-empty run-id list")
    values = [str(value) for value in payload]
    if len(values) != len(set(values)):
        raise ControlArtifactError("pilot run-id manifest contains duplicates")
    return values


def resolve_random_label_records(
    plan: Mapping[str, Any],
    settings: ControlSettings,
    registry: RunRegistry,
) -> list[RunRecord]:
    """Resolve and validate all registered plan rows, irrespective of lifecycle state."""

    plan_id = str(plan["control_plan_id"])
    entries = {
        str(entry["source_run_id"]): entry
        for entry in plan["entries"]
        if isinstance(entry, Mapping)
    }
    if len(entries) != 8:
        raise ControlArtifactError("random-label plan must resolve eight unique source runs")
    pilot_ids = set(_read_pilot_run_ids(settings.pilot_run_ids_path))
    found: dict[str, RunRecord] = {}
    for record in registry.records():
        if (
            str(record.config.get("population_role", "")) == "random_labels"
            and str(record.config.get("control_plan_id", "")) == plan_id
        ):
            source = str(record.config.get("control_source_run_id", ""))
            if source in found:
                raise ControlArtifactError(f"duplicate random-label row for source {source}")
            found[source] = record
    missing = sorted(set(entries) - set(found))
    extras = sorted(set(found) - set(entries))
    if missing:
        raise RandomLabelControlsMissing(
            "registered random-label rows are missing for sources: " + ", ".join(missing)
        )
    if extras:
        raise ControlArtifactError(f"unexpected random-label sources: {extras}")

    resolved: list[RunRecord] = []
    for source_id in sorted(entries):
        if source_id not in pilot_ids:
            raise ControlArtifactError(f"random-label source {source_id} is outside the pilot")
        source_record = registry.require(source_id)
        entry = entries[source_id]
        if source_record.status is not RunStatus.DONE:
            raise ControlArtifactError(f"random-label source {source_id} is not DONE")
        if str(source_record.config.get("population_role", "")) != "canonical":
            raise ControlArtifactError(f"random-label source {source_id} is not canonical")
        if source_record.config_hash != str(entry["source_config_hash"]):
            raise ControlArtifactError(f"source config hash drift for {source_id}")
        if source_record.code_sha != str(entry["source_code_sha"]):
            raise ControlArtifactError(f"source code SHA drift for {source_id}")
        if source_record.cell_id != str(entry["source_cell_id"]):
            raise ControlArtifactError(f"source cell drift for {source_id}")
        if source_record.stratum != str(entry["source_stratum"]):
            raise ControlArtifactError(f"source stratum drift for {source_id}")

        record = found[source_id]
        scientific = entry.get("scientific_config")
        if not isinstance(scientific, Mapping):
            raise TypeError("random-label scientific_config must be a mapping")
        if canonical_json(record.config) != canonical_json(scientific):
            raise ControlArtifactError(f"registered config drift for {record.run_id}")
        if (
            str(scientific.get("population_role", "")) != "random_labels"
            or str(scientific.get("control_source_run_id", "")) != source_id
            or str(scientific.get("label_protocol", "")) != settings.random_labels.protocol
            or float(scientific.get("random_label_fraction", -1.0))
            != settings.random_labels.fraction
            or float(scientific.get("label_noise", -1.0)) != 0.0
        ):
            raise ControlArtifactError(f"random-label protocol drift for {record.run_id}")
        if record.seed != int(entry["seed"]):
            raise ControlArtifactError(f"registered seed drift for {record.run_id}")
        if record.run_id != make_run_id(record.config, record.seed, record.code_sha):
            raise ControlArtifactError(f"registered run_id drift for {record.run_id}")
        if record.cell_id != f"random-label::{source_record.cell_id}":
            raise ControlArtifactError(f"registered cell drift for {record.run_id}")
        if record.stratum != source_record.stratum:
            raise ControlArtifactError(f"registered stratum drift for {record.run_id}")
        for key in ("control_source_run_id", "budget_charge_run_id"):
            if str(record.metadata.get(key, "")) != source_id:
                raise ControlArtifactError(f"{record.run_id} has invalid metadata.{key}")
        if str(record.metadata.get("control_plan_id", "")) != plan_id:
            raise ControlArtifactError(f"{record.run_id} has invalid metadata.control_plan_id")
        if (
            str(record.metadata.get("scope", "")) != "DEV"
            or str(record.metadata.get("control_type", "")) != "random_labels"
            or int(record.metadata.get("master_seed", -1)) != settings.profiles.master_seed
            or tuple(record.metadata.get("derived_seed_purposes", ())) != RANDOM_LABEL_SEED_PURPOSES
        ):
            raise ControlArtifactError(f"registered metadata drift for {record.run_id}")

        expected_seeds = SeedDeriver(record.run_id, settings.profiles.master_seed).many(
            *RANDOM_LABEL_SEED_PURPOSES
        )
        if record.derived_seeds != expected_seeds:
            raise ControlArtifactError(f"derived seed drift for {record.run_id}")
        resolved.append(record)
    return resolved


def materialize_random_label_data(record: RunRecord, dataset: Any) -> RandomLabelData:
    """Reconstruct the frozen split and replace every fitting target by an iid label."""

    if float(record.config.get("label_noise", -1.0)) != 0.0:
        raise ControlArtifactError("random-label controls require config.label_noise=0.0")
    data = reconstruct_run_data(
        record,
        root=str(dict(record.config["dataset"])["root"]),
        dataset=dataset,
    )
    selected = np.asarray(data["selected_indices"], dtype=np.int64)
    clean = np.asarray(data["clean_labels"], dtype=np.int64)
    random = generate_random_labels(
        clean,
        seed=record.derived_seeds["random_labels"],
    )
    positions = {int(index): position for position, index in enumerate(selected)}
    try:
        eval_positions = np.asarray(
            [positions[int(index)] for index in data["train_eval_indices"]],
            dtype=np.int64,
        )
    except KeyError as error:
        raise ControlArtifactError(
            "train_eval indices escaped the selected training set"
        ) from error
    return RandomLabelData(
        train_dataset=IndexedLabelDataset(dataset, selected, random),
        clean_train_dataset=IndexedLabelDataset(dataset, selected, clean),
        val_dataset=data["val_dataset"],
        train_eval=FixedBatch(
            data["train_eval"].inputs,
            torch.as_tensor(random[eval_positions], dtype=torch.long),
        ),
        probe=data["probe"],
        clean_labels=clean,
        random_labels=random,
    )


def _loader(dataset: Any, batch_size: int, *, shuffle: bool, seed: int = 0) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def _device(requested: str) -> torch.device:
    normalized = requested.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            normalized = "cuda"
        elif torch.backends.mps.is_available():
            normalized = "mps"
        else:
            normalized = "cpu"
    return torch.device(normalized)


def _array_hash(values: np.ndarray[Any, Any]) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _write_runtime(path: Path, payload: Mapping[str, Any]) -> Path:
    _reject_lockbox(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(dict(payload), sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _append_runtime_event(path: Path, payload: Mapping[str, Any]) -> None:
    """Append one fsync'd T17 audit event under an exclusive POSIX lock."""

    _reject_lockbox(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(payload), sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _read_runtime(path: Path, record: RunRecord) -> dict[str, Any]:
    """Load cumulative non-outcome runtime state and validate its lineage."""

    _reject_lockbox(path)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ControlArtifactError(f"invalid random-label runtime: {path}") from error
    if not isinstance(payload, dict):
        raise ControlArtifactError(f"random-label runtime must be a mapping: {path}")
    for field, expected in (
        ("run_id", record.run_id),
        ("config_hash", record.config_hash),
        ("code_sha", record.code_sha),
    ):
        if str(payload.get(field, "")) != expected:
            raise ControlArtifactError(f"random-label runtime {field} drift for {record.run_id}")
    cumulative_fields = {
        "cumulative_attempt_seconds": payload.get(
            "cumulative_attempt_seconds",
            payload.get("attempt_seconds", 0.0),
        ),
        "training_seconds": payload.get("training_seconds", 0.0),
        "outcomes_seconds": payload.get("outcomes_seconds", 0.0),
        "profile_seconds": payload.get("profile_seconds", 0.0),
    }
    for field, raw_value in cumulative_fields.items():
        value = float(raw_value)
        if not math.isfinite(value) or value < 0.0:
            raise ControlArtifactError(
                f"random-label runtime has invalid cumulative {field} for {record.run_id}"
            )
    attempts = int(payload.get("attempt_count", 1))
    if attempts < 0:
        raise ControlArtifactError(
            f"random-label runtime has invalid attempt_count for {record.run_id}"
        )
    return payload


def _cumulative_runtime_payload(
    prior: Mapping[str, Any],
    *,
    record: RunRecord,
    status: str,
    error: str | None,
    device: torch.device,
    epochs_completed: int,
    attempt_seconds: float,
    training_seconds: float,
    outcomes_seconds: float,
    profile_seconds: float,
    data: RandomLabelData | None,
) -> dict[str, Any]:
    """Combine one attempt with durable cumulative timing state."""

    payload: dict[str, Any] = {
        "run_id": record.run_id,
        "config_hash": record.config_hash,
        "code_sha": record.code_sha,
        "status": status,
        "error": error,
        "device": str(device),
        "attempt": record.attempt,
        "attempt_count": int(prior.get("attempt_count", 1 if prior else 0)) + 1,
        "epochs_completed": epochs_completed,
        "attempt_seconds": attempt_seconds,
        "attempt_training_seconds": training_seconds,
        "attempt_outcomes_seconds": outcomes_seconds,
        "attempt_profile_seconds": profile_seconds,
        "cumulative_attempt_seconds": float(
            prior.get("cumulative_attempt_seconds", prior.get("attempt_seconds", 0.0))
        )
        + attempt_seconds,
        "training_seconds": float(prior.get("training_seconds", 0.0)) + training_seconds,
        "outcomes_seconds": float(prior.get("outcomes_seconds", 0.0)) + outcomes_seconds,
        "profile_seconds": float(prior.get("profile_seconds", 0.0)) + profile_seconds,
        "random_label_seed": record.derived_seeds["random_labels"],
    }
    if data is not None:
        payload.update(
            {
                "random_label_sha256": _array_hash(data.random_labels),
                "clean_random_match_fraction": float(
                    np.mean(data.clean_labels == data.random_labels)
                ),
            }
        )
    return payload


def _append_attempt_event(
    settings: ControlSettings,
    record: RunRecord,
    runtime: Mapping[str, Any],
    numeric_fields: Mapping[str, Any],
) -> None:
    """Preserve every caught/successful T17 attempt even as runtime JSON advances."""

    _append_runtime_event(
        settings.control_runtime_ledger,
        {
            "event": "t17_random_label_attempt",
            "recorded_at": datetime.now(UTC).isoformat(),
            "run_id": record.run_id,
            "attempt": record.attempt,
            "status": runtime["status"],
            "error": runtime["error"],
            "epochs_completed": runtime["epochs_completed"],
            "attempt_seconds": runtime["attempt_seconds"],
            "training_seconds": runtime["attempt_training_seconds"],
            "outcomes_seconds": runtime["attempt_outcomes_seconds"],
            "profile_seconds": runtime["attempt_profile_seconds"],
            "config_hash": record.config_hash,
            "code_sha": record.code_sha,
            "random_label_seed": record.derived_seeds["random_labels"],
            **numeric_fields,
        },
    )


def _profile_direction_seeds(record: RunRecord, settings: ControlSettings) -> tuple[int, ...]:
    deriver = SeedDeriver(record.run_id, settings.profiles.master_seed)
    return tuple(
        deriver.for_purpose(f"profile_direction:r0:d{direction_idx}")
        for direction_idx in range(settings.profiles.n_directions)
    )


def _training_config(record: RunRecord, device: torch.device) -> TrainingConfig:
    config = record.config
    return TrainingConfig(
        epochs=int(config["epochs"]),
        optimizer=str(config["optimizer"]),
        lr=float(config["lr"]),
        momentum=float(config["momentum"]),
        weight_decay=float(config["weight_decay"]),
        scheduler=str(config["scheduler"]),
        loss=str(config["loss"]),
        label_smoothing=float(config["label_smoothing"]),
        amp=bool(config["amp"]),
        device=device,
        seed=record.derived_seeds["training"],
        run_id=record.run_id,
    )


def _execute_one(
    record: RunRecord,
    settings: ControlSettings,
    dataset: Any,
    *,
    resume: bool,
    device: torch.device,
    environment: ProducerEnvironment | None = None,
) -> RandomLabelArtifacts:
    """Train, evaluate, and profile one claimed random-label registry row.

    Training switches the process to deterministic, TF32-free kernels; the profile phase then
    restores the canonical P1 numeric mode (ESC-004 D9.1) so the control profile stays
    comparable with the canonical profiles.
    """

    started = time.perf_counter()
    phase = "data"
    training_seconds = 0.0
    outcomes_seconds = 0.0
    profile_seconds = 0.0
    runtime_path = Path("artifacts/metrics") / f"runtime_{record.run_id}.json"
    checkpoint_path = Path("artifacts/checkpoints") / record.run_id / "checkpoint.pt"
    prior_runtime = _read_runtime(runtime_path, record)
    epochs_completed = 0
    numerics_mode = "training"
    data: RandomLabelData | None = None
    try:
        data = materialize_random_label_data(record, dataset)
        config = record.config
        batch_size = int(config["batch_size"])
        train_loader = _loader(
            data.train_dataset,
            batch_size,
            shuffle=True,
            seed=record.derived_seeds["loader"],
        )
        train_eval_inputs = data.train_eval.inputs
        train_eval_targets = data.train_eval.targets
        if not isinstance(train_eval_inputs, torch.Tensor) or not isinstance(
            train_eval_targets, torch.Tensor
        ):
            raise TypeError("random-label train_eval must contain tensor inputs and targets")
        train_eval_loader = _loader(
            TensorDataset(train_eval_inputs, train_eval_targets),
            512,
            shuffle=False,
        )
        val_loader = _loader(data.val_dataset, 512, shuffle=False)
        model = build_run_model(record)
        training = _training_config(record, device)
        checkpoint_dir = Path("artifacts/checkpoints") / record.run_id
        checkpoint_path = checkpoint_dir / training.checkpoint_name
        resume_checkpoint = resume and checkpoint_path.is_file()
        resumed_epochs = 0
        if resume_checkpoint:
            resumed_epochs = validate_random_label_checkpoint(
                record,
                checkpoint_path,
                require_complete=False,
            )

        phase = "training"
        phase_started = time.perf_counter()
        try:
            result = train(
                model,
                train_loader,
                training,
                checkpoint_dir,
                train_eval_loader=train_eval_loader,
                val_loader=val_loader,
                resume=resume_checkpoint,
            )
        finally:
            training_seconds = time.perf_counter() - phase_started
        epochs_completed = result.epochs_completed
        if result.epochs_completed != int(config["epochs"]):
            raise RuntimeError(
                f"random-label training stopped at {result.epochs_completed}/"
                f"{int(config['epochs'])} epochs"
            )

        phase = "outcomes"
        phase_started = time.perf_counter()
        try:
            model.eval()
            clean_loader = _loader(data.clean_train_dataset, 512, shuffle=False)
            random_loader = _loader(data.train_dataset, 512, shuffle=False)
            dataset_config = dict(config["dataset"])
            bundle = evaluate_outcome_bundle(
                model,
                clean_loader,
                random_loader,
                dataset_name=str(dataset_config["name"]),
                dataset_root=str(dataset_config["root"]),
                device=device,
                download=bool(dataset_config.get("download", False)),
            )
            outcome_path = write_outcomes(
                record.run_id,
                bundle.as_record(),
                config_hash=record.config_hash,
                code_sha=record.code_sha,
                lockbox=False,
            )
        finally:
            outcomes_seconds = time.perf_counter() - phase_started

        phase = "profile"
        configure_inference_numerics("p1_legacy")
        numerics_mode = "p1_legacy"
        phase_started = time.perf_counter()
        profile_path = settings.profile_dir / f"raw_{record.run_id}.parquet"
        try:
            build_profile(
                record.run_id,
                ProfileConfig(
                    model=model,
                    train_eval=data.train_eval,
                    probe=data.probe,
                    loss_spec=LossSpec(
                        name=str(config["loss"]),
                        label_smoothing=float(config["label_smoothing"]),
                    ),
                    output_path=profile_path,
                    families=settings.profiles.families,
                    n_directions=settings.profiles.n_directions,
                    replicate_id=0,
                    n_bootstrap=0,
                    direction_seeds={0: _profile_direction_seeds(record, settings)},
                    resume=resume_checkpoint and resumed_epochs == int(config["epochs"]),
                    write_every=settings.profiles.write_every,
                    config_hash=record.config_hash,
                    code_sha=record.code_sha,
                    device=device,
                ),
            )
        finally:
            profile_seconds = time.perf_counter() - phase_started
    except BaseException as error:
        if checkpoint_path.is_file():
            # Preserve the primary failure. An incompatible checkpoint is
            # already diagnosed by that failure and must never be trusted.
            with suppress(ControlArtifactError, OSError, RuntimeError, TypeError, ValueError):
                epochs_completed = max(
                    epochs_completed,
                    validate_random_label_checkpoint(
                        record,
                        checkpoint_path,
                        require_complete=False,
                    ),
                )
        runtime_payload = _cumulative_runtime_payload(
            prior_runtime,
            record=record,
            status=f"{phase}_failed",
            error=f"{type(error).__name__}: {error}",
            device=device,
            epochs_completed=epochs_completed,
            attempt_seconds=time.perf_counter() - started,
            training_seconds=training_seconds,
            outcomes_seconds=outcomes_seconds,
            profile_seconds=profile_seconds,
            data=data,
        )
        _write_runtime(runtime_path, runtime_payload)
        _append_attempt_event(
            settings,
            record,
            runtime_payload,
            event_numeric_fields(environment, numerics_mode=numerics_mode),
        )
        raise

    assert data is not None
    runtime_payload = _cumulative_runtime_payload(
        prior_runtime,
        record=record,
        status="done",
        error=None,
        device=device,
        epochs_completed=epochs_completed,
        attempt_seconds=time.perf_counter() - started,
        training_seconds=training_seconds,
        outcomes_seconds=outcomes_seconds,
        profile_seconds=profile_seconds,
        data=data,
    )
    runtime = _write_runtime(runtime_path, runtime_payload)
    _append_attempt_event(
        settings,
        record,
        runtime_payload,
        event_numeric_fields(environment, numerics_mode=numerics_mode),
    )
    return RandomLabelArtifacts(
        checkpoint=result.checkpoint_path,
        metrics=result.metrics_path,
        outcomes=outcome_path,
        runtime=runtime,
        profile=profile_path,
        epochs_completed=epochs_completed,
    )


def _require_done_artifacts(record: RunRecord, settings: ControlSettings) -> None:
    missing = sorted(
        name
        for name in _REQUIRED_ARTIFACTS
        if not record.artifact_paths.get(name)
        or not _reject_lockbox(record.artifact_paths[name]).is_file()
    )
    if missing:
        raise RandomLabelControlsMissing(
            f"DONE random-label run {record.run_id} lacks artifacts: {missing}"
        )
    validate_random_label_artifacts(record, settings)


def _require_produced_artifacts(
    record: RunRecord,
    settings: ControlSettings,
    artifacts: RandomLabelArtifacts,
) -> None:
    """Fail before DONE when an execution did not durably materialize its contract."""

    missing = sorted(
        name
        for name in _REQUIRED_ARTIFACTS
        if not _reject_lockbox(getattr(artifacts, name)).is_file()
    )
    if missing:
        raise RandomLabelControlsMissing(
            f"random-label execution {record.run_id} did not produce artifacts: {missing}"
        )
    validate_random_label_artifacts(
        record,
        settings,
        artifact_paths={name: getattr(artifacts, name) for name in _REQUIRED_ARTIFACTS},
    )


def _stale_reconciliation_events(
    path: Path,
    *,
    run_id: str,
    attempt: int,
) -> list[dict[str, Any]]:
    """Read only T17 stale-reconciliation events for one registry attempt."""

    _reject_lockbox(path)
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ControlArtifactError(f"cannot read T17 runtime ledger: {path}") from error
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ControlArtifactError(
                f"invalid T17 runtime ledger JSON at line {line_number}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ControlArtifactError(f"T17 runtime ledger line {line_number} is not a mapping")
        if (
            str(payload.get("event", "")).startswith("t17_stale_reconciliation_")
            and str(payload.get("run_id", "")) == run_id
            and int(payload.get("attempt", -1)) == attempt
        ):
            events.append(dict(payload))
    return events


def _reconcile_stale_attempt(
    registry: RunRegistry,
    settings: ControlSettings,
    record: RunRecord,
    *,
    audited_hours: float,
    environment: ProducerEnvironment | None = None,
) -> None:
    """Idempotently charge an externally audited stale RUNNING attempt."""

    if not math.isfinite(audited_hours) or audited_hours < 0.0:
        raise ValueError("stale-attempt hours must be finite and non-negative")
    if record.status is not RunStatus.RUNNING:
        raise RuntimeError(f"stale reconciliation requires RUNNING status: {record.run_id}")
    source_id = str(record.metadata["budget_charge_run_id"])
    events = _stale_reconciliation_events(
        settings.control_runtime_ledger,
        run_id=record.run_id,
        attempt=record.attempt,
    )
    prepared = [event for event in events if event["event"] == "t17_stale_reconciliation_prepared"]
    committed = [
        event for event in events if event["event"] == "t17_stale_reconciliation_committed"
    ]
    if len(prepared) > 1 or len(committed) > 1:
        raise ControlArtifactError(
            f"duplicate stale reconciliation events for {record.run_id} attempt {record.attempt}"
        )
    if committed and not prepared:
        raise ControlArtifactError(
            f"stale reconciliation commit lacks preparation for {record.run_id}"
        )

    if prepared:
        event = prepared[0]
        if (
            str(event.get("source_run_id", "")) != source_id
            or str(event.get("config_hash", "")) != record.config_hash
            or str(event.get("code_sha", "")) != record.code_sha
            or not math.isclose(
                float(event.get("audited_hours", float("nan"))),
                audited_hours,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ControlArtifactError(
                f"stale reconciliation input drift for {record.run_id} attempt {record.attempt}"
            )
        before = float(event["source_hours_before"])
        target = float(event["source_hours_after"])
    else:
        before = registry.require(source_id).gpu_hours
        target = before + audited_hours
        _append_runtime_event(
            settings.control_runtime_ledger,
            {
                "event": "t17_stale_reconciliation_prepared",
                "recorded_at": datetime.now(UTC).isoformat(),
                "run_id": record.run_id,
                "attempt": record.attempt,
                "source_run_id": source_id,
                "config_hash": record.config_hash,
                "code_sha": record.code_sha,
                "audited_hours": audited_hours,
                "source_hours_before": before,
                "source_hours_after": target,
                **event_numeric_fields(environment),
            },
        )

    if committed:
        current_hours = registry.require(source_id).gpu_hours
        if current_hours + 1e-12 < target:
            raise ControlArtifactError(
                f"stale reconciliation ledger is ahead of registry for {record.run_id}"
            )
        return

    current_hours = registry.require(source_id).gpu_hours
    if math.isclose(current_hours, before, rel_tol=0.0, abs_tol=1e-12):
        updated = registry.add_gpu_hours(source_id, audited_hours)
        current_hours = updated.gpu_hours
    elif not math.isclose(current_hours, target, rel_tol=0.0, abs_tol=1e-12):
        raise ControlArtifactError(
            f"ambiguous stale reconciliation balance for {record.run_id}: "
            f"registry={current_hours:.12f}, expected {before:.12f} or {target:.12f}"
        )
    if current_hours + 1e-12 < target:
        raise ControlArtifactError(f"stale hours were not charged for {record.run_id}")
    _append_runtime_event(
        settings.control_runtime_ledger,
        {
            "event": "t17_stale_reconciliation_committed",
            "recorded_at": datetime.now(UTC).isoformat(),
            "run_id": record.run_id,
            "attempt": record.attempt,
            "source_run_id": source_id,
            "config_hash": record.config_hash,
            "code_sha": record.code_sha,
            "audited_hours": audited_hours,
            "source_hours_before": before,
            "source_hours_after": target,
            **event_numeric_fields(environment),
        },
    )


def _enforce_projected_budget(
    registry: RunRegistry,
    pilot_run_ids: Sequence[str],
    raw_budget: Mapping[str, object],
    records: Sequence[RunRecord],
) -> float:
    """Refuse a claim unless the frozen projection fits below the hard cap."""

    spent = enforce_pilot_budget(registry, pilot_run_ids, raw_budget)
    remaining = sum(
        registry.require(record.run_id).status is not RunStatus.DONE for record in records
    )
    reserve = remaining * RANDOM_LABEL_RUN_RESERVE_HOURS
    limit = pilot_budget_limit(raw_budget)
    projected = spent + reserve
    if projected > limit + 1e-12:
        raise RuntimeError(
            "T17 projected pilot budget would exceed the frozen cap before claim: "
            f"spent={spent:.6f}h; remaining={remaining}; reserve={reserve:.6f}h; "
            f"projected={projected:.6f}h; cap={limit:.6f}h"
        )
    return spent


def run_random_label_controls(
    settings: ControlSettings,
    *,
    resume: bool,
    requeue_running: bool = False,
    stale_attempt_hours: float | None = None,
    environment: ProducerEnvironment | None = None,
) -> list[RunRecord]:
    """Consume the registered T17 plan and complete each nonterminal run exactly once."""

    if settings.profiles.n_directions != 64 or settings.profiles.n_bootstrap != 0:
        raise ControlArtifactError(
            "T17 random-label profiles require 64 directions and no bootstrap"
        )
    _validate_settings_paths(settings)
    plan = _validated_plan(settings)
    registry = RunRegistry(settings.registry_path)
    expected_plan = build_random_label_plan(
        canonical_records(load_pilot_records(settings, registry)),
        settings,
    )
    if canonical_json(plan) != canonical_json(expected_plan):
        raise ControlArtifactError(
            "random-label plan differs from deterministic selection of the frozen pilot"
        )
    records = resolve_random_label_records(plan, settings, registry)
    for record in records:
        _reject_lockbox(dict(record.config["dataset"])["root"])
    current_records = [registry.require(record.run_id) for record in records]
    running = [record for record in current_records if record.status is RunStatus.RUNNING]
    if stale_attempt_hours is not None and not requeue_running:
        raise ValueError("--stale-attempt-hours requires --requeue-running")
    if stale_attempt_hours is not None and (
        not math.isfinite(stale_attempt_hours) or stale_attempt_hours < 0.0
    ):
        raise ValueError("stale-attempt hours must be finite and non-negative")
    if requeue_running and len(running) > 1:
        raise RuntimeError(
            "more than one T17 row is RUNNING; reconcile each attempt explicitly before requeue"
        )
    if requeue_running and running and stale_attempt_hours is None:
        raise RuntimeError("requeue of a stale T17 attempt requires audited --stale-attempt-hours")
    if stale_attempt_hours is not None and not running:
        raise RuntimeError("--stale-attempt-hours was supplied but no T17 row is RUNNING")
    pilot_run_ids = _read_pilot_run_ids(settings.pilot_run_ids_path)
    budget = {"budget": settings.budget.model_dump()}
    device = _device(settings.profiles.device)
    datasets: dict[tuple[str, str, bool], Any] = {}

    for planned in records:
        current = registry.require(planned.run_id)
        if current.status is RunStatus.DONE:
            _require_done_artifacts(current, settings)
            print(f"SKIP {current.run_id}: already done")
            continue
        if current.status is RunStatus.RUNNING:
            if not requeue_running:
                raise RuntimeError(
                    f"run {current.run_id} is marked running; audit it, then pass --requeue-running"
                )
            assert stale_attempt_hours is not None
            _reconcile_stale_attempt(
                registry,
                settings,
                current,
                audited_hours=stale_attempt_hours,
                environment=environment,
            )
            enforce_pilot_budget(registry, pilot_run_ids, budget)
            registry.requeue(current.run_id, include_running=True)
            current = registry.require(current.run_id)

        _enforce_projected_budget(registry, pilot_run_ids, budget, records)
        require_training_code_sha(current.code_sha)
        source_id = str(current.metadata["budget_charge_run_id"])
        dataset_config = dict(current.config["dataset"])
        dataset_key = (
            str(dataset_config["name"]),
            str(dataset_config["root"]),
            bool(dataset_config.get("download", False)),
        )
        if dataset_key not in datasets:
            datasets[dataset_key] = load_training_pool(
                dataset_key[0],
                dataset_key[1],
                download=dataset_key[2],
            )
        if not registry.claim(current.run_id):
            continue
        claimed = registry.require(current.run_id)

        started = time.perf_counter()
        try:
            artifacts = _execute_one(
                claimed,
                settings,
                datasets[dataset_key],
                resume=resume,
                device=device,
                environment=environment,
            )
            _require_produced_artifacts(claimed, settings, artifacts)
        except BaseException as error:
            elapsed_hours = (time.perf_counter() - started) / 3600.0
            registry.add_gpu_hours(source_id, elapsed_hours)
            registry.mark_failed(current.run_id, f"{type(error).__name__}: {error}")
            try:
                enforce_pilot_budget(registry, pilot_run_ids, budget)
            except BaseException as budget_error:
                raise budget_error from error
            raise

        elapsed_hours = (time.perf_counter() - started) / 3600.0
        charged = registry.add_gpu_hours(source_id, elapsed_hours)
        registry.mark_done(
            current.run_id,
            artifact_paths={
                "checkpoint": artifacts.checkpoint,
                "metrics": artifacts.metrics,
                "outcomes": artifacts.outcomes,
                "runtime": artifacts.runtime,
                "profile": artifacts.profile,
            },
        )
        spent = enforce_pilot_budget(registry, pilot_run_ids, budget)
        print(
            f"DONE {current.run_id}: epochs={artifacts.epochs_completed}; "
            f"attempt_hours={elapsed_hours:.6f}; source={source_id}; "
            f"source_hours={charged.gpu_hours:.6f}; pilot_hours={spent:.6f}; device={device}"
        )

    completed = [registry.require(record.run_id) for record in records]
    for record in completed:
        if record.status is RunStatus.DONE:
            _require_done_artifacts(record, settings)
    if any(record.status is not RunStatus.DONE for record in completed):
        raise RandomLabelControlsMissing("random-label runner ended without eight DONE records")
    return completed


__all__ = [
    "RANDOM_LABEL_RUN_RESERVE_HOURS",
    "RandomLabelArtifacts",
    "RandomLabelData",
    "exclusive_grid_lock",
    "generate_random_labels",
    "materialize_random_label_data",
    "resolve_random_label_records",
    "run_random_label_controls",
]
