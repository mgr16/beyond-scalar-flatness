"""Resume-safe execution of the frozen Fashion-MNIST pilot population."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, TensorDataset

from src.data.datasets import load_training_pool
from src.evaluation.lockbox import write_outcomes
from src.evaluation.outcomes import evaluate_outcome_bundle
from src.experiments.budget import enforce_pilot_budget
from src.experiments.exclusions import FROZEN_PILOT_RUN_COUNT, load_pilot_exclusions
from src.experiments.pilot import (
    PilotCell,
    build_pilot_cells,
    build_run_model,
    reconstruct_run_data,
)
from src.training.matched_loss import MatchedLossConfig, train_to_matched_loss
from src.training.train import TrainingConfig, TrainingResult, train
from src.utils.config import make_run_id
from src.utils.provenance import require_training_code_sha
from src.utils.registry import RunRecord, RunRegistry, RunStatus
from src.utils.seeds import SeedDeriver


@dataclass(frozen=True, slots=True)
class PlannedRun:
    scientific_config: dict[str, Any]
    seed: int
    cell_id: str
    stratum: str
    metadata: dict[str, Any]


def _factor_distance(left: PilotCell, right: PilotCell) -> int:
    names = (
        "optimizer",
        "lr_level",
        "weight_decay",
        "batch_size",
        "label_smoothing",
    )
    return sum(getattr(left, name) != getattr(right, name) for name in names)


def select_matched_cells(cells: Sequence[PilotCell]) -> list[tuple[PilotCell, str, int]]:
    """Select eight balanced clean/noisy pairs by minimum factor distance."""

    grouped: dict[tuple[str, int], dict[float, list[PilotCell]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for cell in cells:
        grouped[(cell.architecture, cell.n_train)][cell.label_noise].append(cell)

    selected: list[tuple[PilotCell, str, int]] = []
    pair_number = 0
    for group in sorted(grouped):
        clean = sorted(grouped[group][0.0], key=lambda item: item.cell_id)
        noisy = sorted(grouped[group][0.2], key=lambda item: item.cell_id)
        if min(len(clean), len(noisy)) < 2:
            raise RuntimeError(f"matched-loss stratum {group} lacks two clean/noisy pairs")
        costs = np.asarray(
            [[_factor_distance(left, right) for right in noisy] for left in clean],
            dtype=np.float64,
        )
        # Stable fractional tie-breaks make the frozen selection independent
        # of scipy's choice among equal-cost assignments.
        tie_break = np.arange(costs.size, dtype=np.float64).reshape(costs.shape) * 1e-9
        rows, columns = linear_sum_assignment(costs + tie_break)
        assignments = sorted(
            zip(rows.tolist(), columns.tolist(), strict=True),
            key=lambda pair: (costs[pair], clean[pair[0]].cell_id, noisy[pair[1]].cell_id),
        )[:2]
        for row, column in assignments:
            pair_id = f"matched-{pair_number:02d}"
            selected.append((clean[row], pair_id, 0))
            selected.append((noisy[column], pair_id, 1))
            pair_number += 1
    if len(selected) != 16:
        raise RuntimeError(f"expected 16 matched runs, selected {len(selected)}")
    return selected


def _scientific_config(
    dataset: Mapping[str, Any],
    cell: PilotCell,
    *,
    seed_index: int,
    epochs: int,
    role: str,
    matched_pair_id: str | None = None,
    matched_member: int | None = None,
    matched_target_ce: float | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "experiment": "pilot",
        "population_role": role,
        "dataset": dict(dataset),
        **cell.as_dict(),
        "seed_index": seed_index,
        "epochs": epochs,
        "scheduler": "cosine",
        "loss": "cross_entropy",
        "momentum": 0.9,
        "amp": False,
    }
    if matched_pair_id is not None:
        result.update(
            {
                "matched_pair_id": matched_pair_id,
                "matched_member": matched_member,
                "matched_target_ce": matched_target_ce,
            }
        )
    return result


def plan_pilot_runs(config: Mapping[str, Any]) -> tuple[list[PlannedRun], int]:
    population = dict(config["population"])
    dataset = dict(config["dataset"])
    cells, lhs_attempt = build_pilot_cells(
        count=int(population["lhs_cells"]),
        seed=int(population["lhs_seed"]),
        learning_rates=population.get("learning_rates"),
    )
    plans: list[PlannedRun] = []
    epochs = int(population["epochs"])
    for cell in cells:
        for seed_index in range(int(population["seeds_per_cell"])):
            plans.append(
                PlannedRun(
                    scientific_config=_scientific_config(
                        dataset,
                        cell,
                        seed_index=seed_index,
                        epochs=epochs,
                        role="canonical",
                    ),
                    seed=seed_index,
                    cell_id=cell.cell_id,
                    stratum=f"fmnist-{cell.architecture}",
                    metadata={"population_role": "canonical", "lhs_attempt": lhs_attempt},
                )
            )

    target = float(population["matched_target_ce"])
    max_epochs = int(population["matched_max_epochs"])
    for cell, pair_id, member in select_matched_cells(cells):
        plans.append(
            PlannedRun(
                scientific_config=_scientific_config(
                    dataset,
                    cell,
                    seed_index=3,
                    epochs=max_epochs,
                    role="matched_loss",
                    matched_pair_id=pair_id,
                    matched_member=member,
                    matched_target_ce=target,
                ),
                seed=3,
                cell_id=cell.cell_id,
                stratum=f"fmnist-{cell.architecture}",
                metadata={
                    "population_role": "matched_loss",
                    "matched_pair_id": pair_id,
                    "matched_member": member,
                    "lhs_attempt": lhs_attempt,
                },
            )
        )
    expected = int(population["lhs_cells"]) * int(population["seeds_per_cell"])
    expected += int(population["matched_runs"])
    if len(plans) != expected:
        raise RuntimeError(f"pilot plan contains {len(plans)} runs, expected {expected}")
    return plans, lhs_attempt


def _register_plans(
    registry: RunRegistry,
    plans: Sequence[PlannedRun],
    code_sha: str,
) -> list[RunRecord]:
    records: list[RunRecord] = []
    purposes = (
        "model_init",
        "training",
        "loader",
        "train_subset",
        "label_noise",
        "train_eval",
        "canonical_probe",
        "baselines",
        "profile_bootstrap",
    )
    for plan in plans:
        expected_id = make_run_id(plan.scientific_config, plan.seed, code_sha)
        direction_purposes = tuple(
            f"profile_direction:r{replicate_id}:d{direction_idx}"
            for replicate_id in range(3)
            for direction_idx in range(128)
        )
        seeds = SeedDeriver(expected_id).many(*purposes, *direction_purposes)
        records.append(
            registry.register(
                plan.scientific_config,
                seed=plan.seed,
                code_sha=code_sha,
                cell_id=plan.cell_id,
                stratum=plan.stratum,
                derived_seeds=seeds,
                metadata=plan.metadata,
            )
        )
    return records


def _write_run_ids(path: Path, records: Sequence[RunRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps([record.run_id for record in records], indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_frozen_population(
    path: Path,
    registry: RunRegistry,
) -> tuple[list[RunRecord], str, int]:
    """Load the registered population without planning, registering, or rewriting it."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"frozen pilot run-id manifest is unreadable: {path}") from error
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(
            f"frozen pilot run-id manifest must contain a non-empty JSON list: {path}"
        )
    if len(payload) != FROZEN_PILOT_RUN_COUNT:
        raise RuntimeError(
            "frozen pilot run-id manifest was tampered or is incomplete: "
            f"found {len(payload)} IDs, expected {FROZEN_PILOT_RUN_COUNT}"
        )
    run_ids: list[str] = []
    for index, value in enumerate(payload):
        if not isinstance(value, str) or not value or value != value.strip():
            raise RuntimeError(
                f"frozen pilot run-id manifest contains an invalid ID at position {index}"
            )
        run_ids.append(value)
    if len(run_ids) != len(set(run_ids)):
        raise RuntimeError("frozen pilot run-id manifest contains duplicate IDs")

    registered = {record.run_id: record for record in registry.records()}
    missing = [run_id for run_id in run_ids if run_id not in registered]
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"frozen pilot run-id manifest contains {len(missing)} unregistered IDs: {preview}"
        )
    records = [registered[run_id] for run_id in run_ids]
    foreign = [
        record.run_id
        for record in records
        if str(record.config.get("experiment", "")).lower() != "pilot"
    ]
    if foreign:
        raise RuntimeError(f"frozen pilot population contains non-pilot IDs: {foreign[:5]}")
    registered_shas = {record.code_sha for record in records}
    if len(registered_shas) != 1 or not next(iter(registered_shas), ""):
        raise RuntimeError("frozen pilot population must have exactly one registered code_sha")
    lhs_attempts = {
        int(record.metadata["lhs_attempt"])
        for record in records
        if "lhs_attempt" in record.metadata
    }
    if len(lhs_attempts) != 1 or any("lhs_attempt" not in record.metadata for record in records):
        raise RuntimeError("frozen pilot population has inconsistent lhs_attempt provenance")
    return records, next(iter(registered_shas)), next(iter(lhs_attempts))


def select_nonconverged_runs(records: Sequence[RunRecord], count: int) -> set[str]:
    """Select an outcome-blind checkpoint subset balanced by architecture and noise."""

    canonical = [
        record for record in records if record.metadata.get("population_role") == "canonical"
    ]
    groups: dict[tuple[str, float], list[RunRecord]] = defaultdict(list)
    for record in canonical:
        groups[(record.stratum, float(record.config["label_noise"]))].append(record)
    if not groups or count <= 0 or count % len(groups):
        raise ValueError("nonconverged checkpoint count must divide the architecture/noise strata")
    quota = count // len(groups)
    selected: set[str] = set()
    for group, candidates in sorted(groups.items()):
        ordered = sorted(candidates, key=lambda item: (item.seed, item.cell_id, item.run_id))
        if len(ordered) < quota:
            raise ValueError(f"nonconverged checkpoint stratum {group} has fewer than {quota} runs")
        selected.update(record.run_id for record in ordered[:quota])
    if len(selected) != count:
        raise RuntimeError(f"selected {len(selected)} nonconverged runs, expected {count}")
    return selected


def _require_done_artifacts(record: RunRecord, *, checkpoint_10pct: bool) -> None:
    required = {
        "checkpoint",
        "metrics",
        "outcomes",
        "runtime",
        "data_arrays",
        "data_provenance",
    }
    if checkpoint_10pct:
        required.add("checkpoint_10pct")
    missing = sorted(
        key
        for key in required
        if not record.artifact_paths.get(key) or not Path(record.artifact_paths[key]).is_file()
    )
    if missing:
        raise RuntimeError(f"done pilot run {record.run_id} lacks artifacts: {missing}")


def _validate_final_population(
    records: Sequence[RunRecord],
    excluded_ids: set[str],
    nonconverged_runs: set[str],
) -> tuple[int, int, float]:
    """Require every eligible run DONE, while preserving the frozen 98% denominator."""

    if not records:
        raise RuntimeError("pilot population is empty")
    population_ids = {record.run_id for record in records}
    if len(records) != FROZEN_PILOT_RUN_COUNT or len(population_ids) != FROZEN_PILOT_RUN_COUNT:
        raise RuntimeError(
            "pilot final acceptance requires the 208-run frozen population: "
            f"records={len(records)} unique_ids={len(population_ids)}"
        )
    unknown = sorted(excluded_ids - population_ids)
    if unknown:
        raise RuntimeError(f"pilot exclusions contain IDs outside the frozen population: {unknown}")
    failed_ids = {record.run_id for record in records if record.status is RunStatus.FAILED}
    if failed_ids != excluded_ids:
        raise RuntimeError(
            "pilot FAILED population does not exactly match validated exclusions: "
            f"unexpected_failed={sorted(failed_ids - excluded_ids)} "
            f"excluded_not_failed={sorted(excluded_ids - failed_ids)}"
        )
    eligible = [record for record in records if record.run_id not in excluded_ids]
    eligible_count = FROZEN_PILOT_RUN_COUNT - len(excluded_ids)
    if len(eligible) != eligible_count:
        raise RuntimeError(
            "pilot eligible population does not match its frozen exclusion boundary: "
            f"records={len(eligible)} expected={eligible_count}"
        )
    done = [record for record in eligible if record.status is RunStatus.DONE]
    for record in done:
        _require_done_artifacts(
            record,
            checkpoint_10pct=record.run_id in nonconverged_runs,
        )
    if len(done) != eligible_count:
        states: dict[str, int] = defaultdict(int)
        for record in eligible:
            states[record.status.value] += 1
        raise RuntimeError(
            f"pilot eligible population is incomplete: done={len(done)} "
            f"eligible={eligible_count} states={dict(sorted(states.items()))}"
        )
    completion = len(done) / FROZEN_PILOT_RUN_COUNT
    if completion < 0.98:
        raise RuntimeError(
            f"pilot completion is below the preregistered 98% gate: "
            f"done={len(done)} frozen={FROZEN_PILOT_RUN_COUNT} ({completion:.1%})"
        )
    return len(done), eligible_count, completion


def _write_runtime(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def _array_sha256(values: Any) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _write_data_provenance(record: RunRecord, data: Mapping[str, Any]) -> tuple[Path, Path]:
    """Persist exact split/noise arrays plus lineage hashes for one run."""

    root = Path("artifacts/metrics")
    root.mkdir(parents=True, exist_ok=True)
    arrays_path = root / f"data_{record.run_id}.npz"
    temporary = arrays_path.with_name(f".{arrays_path.name}.{uuid4().hex}.tmp")
    arrays = {
        "selected_indices": np.asarray(data["selected_indices"], dtype=np.int64),
        "clean_labels": np.asarray(data["clean_labels"], dtype=np.int64),
        "noisy_labels": np.asarray(data["noisy_labels"], dtype=np.int64),
        "noise_mask": np.asarray(data["noise_mask"], dtype=np.bool_),
        "train_eval_indices": np.asarray(data["train_eval_indices"], dtype=np.int64),
        "probe_indices": np.asarray(data["probe_indices"], dtype=np.int64),
    }
    try:
        with temporary.open("wb") as stream:
            savez: Any = np.savez_compressed
            savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, arrays_path)
    finally:
        temporary.unlink(missing_ok=True)
    manifest_path = root / f"data_{record.run_id}.json"
    _write_runtime(
        manifest_path,
        {
            "run_id": record.run_id,
            "config_hash": record.config_hash,
            "code_sha": record.code_sha,
            "replicate_id": 0,
            "archive_path": str(arrays_path),
            "archive_sha256": hashlib.sha256(arrays_path.read_bytes()).hexdigest(),
            "array_sha256": {name: _array_sha256(value) for name, value in arrays.items()},
        },
    )
    return arrays_path, manifest_path


def _read_runtime(path: Path, record: RunRecord) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"runtime {path} is not a mapping")
    for key, expected in (
        ("run_id", record.run_id),
        ("config_hash", record.config_hash),
        ("code_sha", record.code_sha),
    ):
        if str(payload.get(key)) != expected:
            raise RuntimeError(f"runtime {path} has incompatible {key}")
    return payload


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


def _checkpoint_epoch(path: Path) -> int:
    if not path.exists():
        return 0
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError(f"checkpoint {path} is not a mapping")
    return int(payload.get("epochs_completed", payload.get("epoch", 0)))


def _normal_training(
    model: torch.nn.Module,
    train_loader: DataLoader[Any],
    eval_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    training: TrainingConfig,
    checkpoint_dir: Path,
    *,
    resume: bool,
    keep_ten_percent: bool,
) -> tuple[TrainingResult, Path | None]:
    checkpoint = checkpoint_dir / training.checkpoint_name
    control_path = checkpoint_dir / "checkpoint_epoch004.pt" if keep_ten_percent else None
    if keep_ten_percent and control_path is not None and not control_path.exists():
        completed = _checkpoint_epoch(checkpoint)
        if completed > 4:
            raise RuntimeError(
                f"{checkpoint} passed epoch 4 without the required nonconverged snapshot"
            )
        if completed < 4:
            train(
                model,
                train_loader,
                training,
                checkpoint_dir,
                train_eval_loader=eval_loader,
                val_loader=val_loader,
                resume=resume and checkpoint.exists(),
                max_epochs_this_call=4 - completed,
            )
        shutil.copy2(checkpoint, control_path)
        resume = True
    result = train(
        model,
        train_loader,
        training,
        checkpoint_dir,
        train_eval_loader=eval_loader,
        val_loader=val_loader,
        resume=resume and checkpoint.exists(),
    )
    return result, control_path


def _train_one(
    record: RunRecord,
    dataset: Any,
    dataset_config: Mapping[str, Any],
    population: Mapping[str, Any],
    *,
    resume: bool,
    device: str,
    keep_ten_percent: bool,
) -> tuple[TrainingResult, Path, Path | None, Path, Path, Path]:
    data = reconstruct_run_data(
        record,
        root=str(dataset_config["root"]),
        dataset=dataset,
    )
    data_arrays, data_manifest = _write_data_provenance(record, data)
    config = record.config
    batch_size = int(config["batch_size"])
    train_loader = _loader(
        data["train_dataset"],
        batch_size,
        shuffle=True,
        seed=record.derived_seeds["loader"],
    )
    fixed_eval_loader = _loader(
        TensorDataset(data["train_eval"].inputs, data["train_eval"].targets),
        512,
        shuffle=False,
    )
    val_loader = _loader(data["val_dataset"], 512, shuffle=False)
    model = build_run_model(record)
    training = TrainingConfig(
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
    checkpoint_dir = Path("artifacts/checkpoints") / record.run_id
    control_path: Path | None = None
    runtime = Path("artifacts/metrics") / f"runtime_{record.run_id}.json"
    prior_runtime = _read_runtime(runtime, record)
    prior_training = float(prior_runtime.get("training_seconds", 0.0))
    prior_outcomes = float(prior_runtime.get("outcomes_seconds", 0.0))
    training_started = time.perf_counter()
    try:
        if str(config["population_role"]) == "matched_loss":
            full_noisy_eval = _loader(data["train_dataset"], 512, shuffle=False)
            result = train_to_matched_loss(
                model,
                train_loader,
                training,
                checkpoint_dir,
                matched_config=MatchedLossConfig(
                    target_ce=float(population["matched_target_ce"]),
                    max_epochs=int(population["matched_max_epochs"]),
                ),
                train_eval_loader=full_noisy_eval,
                val_loader=val_loader,
                resume=resume and (checkpoint_dir / "checkpoint.pt").exists(),
            )
        else:
            result, control_path = _normal_training(
                model,
                train_loader,
                fixed_eval_loader,
                val_loader,
                training,
                checkpoint_dir,
                resume=resume,
                keep_ten_percent=keep_ten_percent,
            )
    except BaseException as error:
        _write_runtime(
            runtime,
            {
                "run_id": record.run_id,
                "config_hash": record.config_hash,
                "code_sha": record.code_sha,
                "training_seconds": prior_training + time.perf_counter() - training_started,
                "outcomes_seconds": prior_outcomes,
                "epochs_completed": _checkpoint_epoch(checkpoint_dir / "checkpoint.pt"),
                "device": device,
                "status": "training_failed",
                "error": f"{type(error).__name__}: {error}",
            },
        )
        raise
    training_seconds = prior_training + time.perf_counter() - training_started
    base_runtime: dict[str, Any] = {
        "run_id": record.run_id,
        "config_hash": record.config_hash,
        "code_sha": record.code_sha,
        "training_seconds": training_seconds,
        "outcomes_seconds": prior_outcomes,
        "epochs_completed": result.epochs_completed,
        "device": device,
        "status": "training_complete",
        "error": None,
    }
    _write_runtime(runtime, base_runtime)

    outcomes_started = time.perf_counter()
    try:
        clean_loader = _loader(data["clean_train_dataset"], 512, shuffle=False)
        if float(config["label_noise"]) == 0.0:
            noisy_loader = clean_loader
        else:
            noisy_loader = _loader(data["train_dataset"], 512, shuffle=False)
        bundle = evaluate_outcome_bundle(
            model,
            clean_loader,
            noisy_loader,
            dataset_name=str(dataset_config["name"]),
            dataset_root=str(dataset_config["root"]),
            device=device,
            download=bool(dataset_config.get("download", False)),
        )
        outcome = write_outcomes(
            record.run_id,
            bundle.as_record(),
            config_hash=record.config_hash,
            code_sha=record.code_sha,
            lockbox=False,
        )
    except BaseException as error:
        _write_runtime(
            runtime,
            {
                **base_runtime,
                "outcomes_seconds": prior_outcomes + time.perf_counter() - outcomes_started,
                "status": "outcomes_failed",
                "error": f"{type(error).__name__}: {error}",
            },
        )
        raise
    _write_runtime(
        runtime,
        {
            **base_runtime,
            "outcomes_seconds": prior_outcomes + time.perf_counter() - outcomes_started,
            "status": "done",
        },
    )
    return result, outcome, control_path, runtime, data_arrays, data_manifest


def run_pilot(
    config: Mapping[str, Any],
    *,
    code_sha: str,
    resume: bool,
    requeue_running: bool = False,
    register_only: bool = False,
) -> None:
    """Register once, or resume the exact registry-backed frozen population."""

    registry = RunRegistry(str(config.get("registry_path", "artifacts/registry/runs.parquet")))
    run_ids_path = Path(str(config["run_ids_path"]))
    if run_ids_path.is_file():
        records, registered_sha, lhs_attempt = _load_frozen_population(run_ids_path, registry)
        require_training_code_sha(registered_sha)
    else:
        require_training_code_sha(code_sha)
        plans, lhs_attempt = plan_pilot_runs(config)
        if len(plans) != FROZEN_PILOT_RUN_COUNT:
            raise RuntimeError(
                f"pilot first launch must plan the 208-run frozen population: planned={len(plans)}"
            )
        records = _register_plans(registry, plans, code_sha)
        _write_run_ids(run_ids_path, records)

    exclusions_path = Path(
        str(config.get("exclusions_path", "artifacts/registry/pilot_exclusions.json"))
    )
    exclusions = load_pilot_exclusions(exclusions_path, registry)
    excluded_ids = set(exclusions)
    population_run_ids = [record.run_id for record in records]
    unknown_exclusions = sorted(excluded_ids - set(population_run_ids))
    if unknown_exclusions:
        raise RuntimeError(
            "pilot exclusions contain IDs outside the frozen run-id manifest: "
            + ", ".join(unknown_exclusions)
        )
    eligible_count = FROZEN_PILOT_RUN_COUNT - len(excluded_ids)
    if register_only:
        counts = registry.status_counts()
        print(
            f"PILOT REGISTERED population={len(records)} eligible={eligible_count} "
            f"excluded={len(excluded_ids)}; lhs_attempt={lhs_attempt}; "
            f"status_counts={counts}"
        )
        return
    population = dict(config["population"])
    dataset_config = dict(config["dataset"])
    dataset = load_training_pool(
        str(dataset_config["name"]),
        str(dataset_config["root"]),
        download=bool(dataset_config.get("download", False)),
    )
    requested_device = str(population.get("device", "auto"))
    if requested_device == "auto":
        if torch.cuda.is_available():
            requested_device = "cuda"
        elif torch.backends.mps.is_available():
            requested_device = "mps"
        else:
            requested_device = "cpu"

    nonconverged_runs = select_nonconverged_runs(
        records,
        int(dict(config["controls"])["nonconverged_checkpoint_runs"]),
    )
    excluded_nonconverged = sorted(nonconverged_runs & excluded_ids)
    if excluded_nonconverged:
        raise RuntimeError(
            "frozen nonconverged subset contains excluded pilot runs: "
            + ", ".join(excluded_nonconverged)
        )
    for record in records:
        current = registry.require(record.run_id)
        if record.run_id in excluded_ids:
            print(
                f"SKIP-EXCLUDED {record.run_id}: status={current.status.value}; "
                f"attempts={current.attempt}"
            )
            continue
        role = str(record.config["population_role"])
        keep_ten_percent = record.run_id in nonconverged_runs
        if current.status is RunStatus.DONE:
            _require_done_artifacts(current, checkpoint_10pct=keep_ten_percent)
            print(f"SKIP {record.run_id}: already done")
            continue
        if current.status is RunStatus.RUNNING:
            if not requeue_running:
                raise RuntimeError(
                    f"run {record.run_id} is marked running; audit it, then pass --requeue-running"
                )
            registry.requeue(record.run_id, include_running=True)
        enforce_pilot_budget(registry, population_run_ids, config)
        if not registry.claim(record.run_id):
            continue
        started = time.perf_counter()
        try:
            result, outcome, control_path, runtime, data_arrays, data_manifest = _train_one(
                record,
                dataset,
                dataset_config,
                population,
                resume=resume,
                device=requested_device,
                keep_ten_percent=keep_ten_percent,
            )
        except BaseException as error:
            elapsed_hours = (time.perf_counter() - started) / 3600.0
            registry.add_gpu_hours(record.run_id, elapsed_hours)
            registry.mark_failed(record.run_id, f"{type(error).__name__}: {error}")
            raise
        elapsed_hours = (time.perf_counter() - started) / 3600.0
        paths: dict[str, str | Path] = {
            "checkpoint": result.checkpoint_path,
            "metrics": result.metrics_path,
            "outcomes": outcome,
            "runtime": runtime,
            "data_arrays": data_arrays,
            "data_provenance": data_manifest,
        }
        if control_path is not None:
            paths["checkpoint_10pct"] = control_path
        cumulative = registry.add_gpu_hours(record.run_id, elapsed_hours)
        registry.mark_done(
            record.run_id,
            artifact_paths=paths,
        )
        print(
            f"DONE {record.run_id}: role={role}; epochs={result.epochs_completed}; "
            f"attempt_hours={elapsed_hours:.6f}; "
            f"cumulative_hours={cumulative.gpu_hours:.6f}; device={requested_device}"
        )

    final_records = [registry.require(record.run_id) for record in records]
    done, eligible, completion = _validate_final_population(
        final_records,
        excluded_ids,
        nonconverged_runs,
    )
    spent = enforce_pilot_budget(registry, population_run_ids, config)
    print(
        f"PILOT population={len(records)} eligible={eligible} excluded={len(excluded_ids)} "
        f"done={done} ({completion:.1%} of frozen); "
        f"accelerator_hours={spent:.6f}; lhs_attempt={lhs_attempt}"
    )


__all__ = [
    "plan_pilot_runs",
    "run_pilot",
    "select_matched_cells",
    "select_nonconverged_runs",
]
