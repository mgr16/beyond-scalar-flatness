"""Outcome-blind, resume-safe pilot controls and reliability artifacts (T17).

The module never reads a path containing ``LOCKBOX``.  Individual control
profiles are durable checkpoints; the three public T17 artifacts are replaced
atomically only after every preregistered component is complete.  In
particular, missing random-label runs are a hard error after a deterministic
training plan has been written -- no placeholder measurements are emitted.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from torch import Tensor, nn

from src.data.datasets import load_training_pool
from src.experiments.budget import (
    DEFAULT_BASELINE_SECONDS_PER_RUN,
    BudgetProjection,
    baseline_ledger_progress,
    enforce_pilot_budget,
    median_canonical_profile_seconds,
    project_pilot_budget,
    require_budget_projection,
)
from src.experiments.exclusions import (
    FROZEN_PILOT_RUN_COUNT,
    PilotExclusion,
    load_pilot_exclusions,
)
from src.experiments.pilot import build_run_model, reconstruct_run_data
from src.functional_metrics.fused_eval import FixedBatch, LossSpec
from src.loss_profiles.features_v1 import (
    FeatureSpecV1,
    extract_features_frame,
    load_feature_spec,
)
from src.loss_profiles.profile_builder import ProfileConfig, build_profile
from src.perturbations.symmetry import permute_neurons, relu_rescale
from src.statistics.power_sim import (
    PowerReportLineage,
    load_reliability_evidence,
    parse_power_report_lineage,
    validate_final_power_report,
)
from src.statistics.reliability import icc_2_1
from src.utils.config import canonical_json, config_hash, load_yaml, make_run_id
from src.utils.environment import ProducerEnvironment, event_numeric_fields
from src.utils.registry import RunRecord, RunRegistry, RunStatus
from src.utils.seeds import MASTER_SEED, SeedDeriver, derive_seed

CONTROLS_SCHEMA_VERSION = "1.1.0"
RANDOM_LABEL_PLAN_VERSION = "1.0.0"
RANDOM_LABEL_SEED_PURPOSES = (
    "model_init",
    "training",
    "loader",
    "train_subset",
    "random_labels",
    "label_noise",
    "train_eval",
    "canonical_probe",
)
# ESC-004 D3: the named family-B features in quantile form at the stratum's sigma_mid.
PRIMARY_TOP_FEATURES = frozenset(
    {
        "feature_joint__b__strat__si_q",
        "feature_joint__b__strat__pd_q",
    }
)
FAMILY_B_ROW_FRACTION = 0.5


class ControlArtifactError(RuntimeError):
    """Raised when T17 input artifacts are incomplete or inconsistent."""


class RandomLabelControlsMissing(ControlArtifactError):
    """Raised when the reproducible random-label plan has not been trained."""


class _FrozenSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OutputSettings(_FrozenSettings):
    controls: Path
    reliability: Path
    report: Path
    random_label_plan: Path


class ProfileSettings(_FrozenSettings):
    families: tuple[str, ...]
    n_directions: int
    n_bootstrap: int
    write_every: int
    master_seed: int
    device: str

    @model_validator(mode="after")
    def _frozen_profile(self) -> ProfileSettings:
        if tuple(family.upper() for family in self.families) != ("A", "B"):
            raise ValueError("T17 control profiles require families [A, B]")
        if self.n_directions <= 0 or self.write_every <= 0:
            raise ValueError("profile direction/write counts must be positive")
        if self.n_bootstrap < 0 or self.n_bootstrap == 1:
            raise ValueError("profile n_bootstrap must be zero or at least two")
        if self.master_seed != MASTER_SEED:
            raise ValueError(f"T17 master_seed must be frozen at {MASTER_SEED}")
        return self


class SelectionSettings(_FrozenSettings):
    probe_models: int
    symmetry_models_per_stratum: int
    nonconverged_models: int
    reliability_models_per_stratum: int
    random_label_cells: int

    @field_validator("*")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("control selection counts must be positive")
        return value


class ShuffleSettings(_FrozenSettings):
    population_role: str


class ProbeSettings(_FrozenSettings):
    random_distribution: Literal["uniform_0_1"]
    pixel_permutation: Literal["shared_across_examples"]


class RandomLabelSettings(_FrozenSettings):
    protocol: Literal["iid_uniform_10"]
    fraction: float
    require_checkpoint: bool
    require_outcomes: bool
    require_profile: bool

    @field_validator("fraction")
    @classmethod
    def _all_labels(cls, value: float) -> float:
        if not math.isclose(value, 1.0, rel_tol=0.0, abs_tol=0.0):
            raise ValueError("random-label control fraction must be exactly 1.0")
        return value


class SymmetrySettings(_FrozenSettings):
    relu_alphas: tuple[float, ...]
    max_logit_drift: float

    @model_validator(mode="after")
    def _frozen_attacks(self) -> SymmetrySettings:
        if self.relu_alphas != (0.5, 2.0, 10.0):
            raise ValueError("T17 ReLU alphas must be [0.5, 2, 10]")
        if self.max_logit_drift <= 0.0:
            raise ValueError("max_logit_drift must be positive")
        return self


class ReliabilitySettings(_FrozenSettings):
    replicate_ids: tuple[int, ...]
    n_bootstrap: int

    @model_validator(mode="after")
    def _frozen_replicates(self) -> ReliabilitySettings:
        if self.replicate_ids != (0, 1, 2):
            raise ValueError("T17 reliability requires replicate ids [0, 1, 2]")
        if self.n_bootstrap < 0 or self.n_bootstrap == 1:
            raise ValueError("reliability n_bootstrap must be zero or at least two")
        return self


class DriftSettings(_FrozenSettings):
    relative_floor: float
    formula: Literal["absolute_over_max_magnitude"]

    @field_validator("relative_floor")
    @classmethod
    def _positive_floor(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("relative drift floor must be finite and positive")
        return value


class B0Settings(_FrozenSettings):
    fields: tuple[str, ...]

    @field_validator("fields")
    @classmethod
    def _nonempty_fields(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("B0 fields must be non-empty and unique")
        return value


class BudgetSettings(_FrozenSettings):
    accelerator_hours: float
    allowance_fraction: float

    @model_validator(mode="after")
    def _valid_budget(self) -> BudgetSettings:
        if self.accelerator_hours <= 0.0 or not 0.0 <= self.allowance_fraction <= 1.0:
            raise ValueError("invalid pilot accelerator budget")
        return self


class ControlSettings(_FrozenSettings):
    experiment: Literal["pilot_controls"]
    registry_path: Path
    pilot_run_ids_path: Path
    profile_dir: Path
    profile_runtime_ledger: Path
    control_runtime_ledger: Path
    feature_spec_path: Path
    budget: BudgetSettings
    outputs: OutputSettings
    profiles: ProfileSettings
    selection: SelectionSettings
    shuffle: ShuffleSettings
    probes: ProbeSettings
    random_labels: RandomLabelSettings
    symmetry: SymmetrySettings
    reliability: ReliabilitySettings
    drift: DriftSettings
    b0: B0Settings
    pilot_exclusions_path: Path = Path("artifacts/registry/pilot_exclusions.json")


def _reject_lockbox(path: str | Path) -> Path:
    candidate = Path(path)
    inspected = (candidate, candidate.resolve(strict=False))
    if any("lockbox" in part.lower() for resolved in inspected for part in resolved.parts):
        raise ControlArtifactError(f"T17 refuses LOCKBOX path: {candidate}")
    return candidate


def load_control_settings(path: str | Path = "experiments/controls.yaml") -> ControlSettings:
    """Load and strictly validate the frozen T17 configuration."""

    return ControlSettings.model_validate(load_yaml(_reject_lockbox(path)))


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    _reject_lockbox(path)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == rendered:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(rendered, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(contents: str, path: Path) -> None:
    _reject_lockbox(path)
    if path.is_file() and path.read_text(encoding="utf-8") == contents:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(contents, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    _reject_lockbox(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        current = pd.read_parquet(path)
        if list(current.columns) == list(frame.columns) and current.equals(frame):
            return
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_runtime_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    """Durably append one control attempt under an exclusive POSIX lock."""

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


@contextmanager
def _exclusive_artifact_lock(path: Path) -> Iterator[None]:
    """Serialize immutable artifact creation across concurrent CLI processes."""

    _reject_lockbox(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _parquet_rows(path: Path) -> int:
    return 0 if not path.is_file() else len(pd.read_parquet(path, columns=["run_id"]))


def _frame_hash(frame: pd.DataFrame) -> str:
    columns = sorted(str(column) for column in frame.columns)
    ordered = frame.loc[:, columns]
    digest = hashlib.sha256("\x1f".join(columns).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def _load_run_ids(path: Path) -> list[str]:
    _reject_lockbox(path)
    if not path.is_file():
        raise ControlArtifactError(f"pilot run-id manifest is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("run_ids")
    if not isinstance(payload, list):
        raise ControlArtifactError(f"{path} must contain a JSON run-id list")
    if len(payload) != FROZEN_PILOT_RUN_COUNT:
        raise ControlArtifactError(
            f"pilot run-id manifest must contain exactly {FROZEN_PILOT_RUN_COUNT} IDs, "
            f"found {len(payload)}"
        )
    values: list[str] = []
    for index, value in enumerate(payload):
        if not isinstance(value, str) or not value or value != value.strip():
            raise ControlArtifactError(
                f"pilot run-id manifest contains an invalid ID at position {index}"
            )
        values.append(value)
    if len(values) != len(set(values)):
        raise ControlArtifactError("pilot run-id manifest contains duplicates")
    return values


def _record_role(record: RunRecord) -> str:
    return str(record.config.get("population_role", record.metadata.get("population_role", "")))


def _frozen_nonconverged_ids(records: Sequence[RunRecord], count: int) -> set[str]:
    """Mirror the outcome-blind pilot selection without shifting past exclusions."""

    grouped: dict[tuple[str, float], list[RunRecord]] = defaultdict(list)
    for record in records:
        if _record_role(record) == "canonical":
            grouped[(record.stratum, float(record.config["label_noise"]))].append(record)
    if not grouped or count % len(grouped):
        raise ControlArtifactError(
            "frozen nonconverged count must divide the architecture/noise strata"
        )
    quota = count // len(grouped)
    selected: set[str] = set()
    for group, candidates in grouped.items():
        ordered = sorted(candidates, key=lambda item: (item.seed, item.cell_id, item.run_id))
        if len(ordered) < quota:
            raise ControlArtifactError(
                f"frozen nonconverged stratum {group} has fewer than {quota} runs"
            )
        selected.update(record.run_id for record in ordered[:quota])
    if len(selected) != count:
        raise ControlArtifactError(
            f"frozen nonconverged selection has {len(selected)} runs, expected {count}"
        )
    return selected


def _assert_frozen_subsets_exclude_no_run(
    records: Sequence[RunRecord],
    excluded_run_ids: set[str],
    settings: ControlSettings,
) -> None:
    """Protect the preregistered ICC, family-C, and nonconverged windows."""

    first_global = {record.run_id for record in records[:30]}
    per_stratum_counts: dict[str, int] = defaultdict(int)
    first_per_stratum: set[str] = set()
    for record in records:
        if per_stratum_counts[record.stratum] < 30:
            first_per_stratum.add(record.run_id)
        per_stratum_counts[record.stratum] += 1
    short_strata = {stratum: count for stratum, count in per_stratum_counts.items() if count < 30}
    if short_strata:
        raise ControlArtifactError(
            f"frozen ICC selection requires 30 runs per stratum; available={short_strata}"
        )
    frozen = {
        "family-C first-30": first_global,
        "ICC first-30-per-stratum": first_per_stratum,
        "matched": {record.run_id for record in records if _record_role(record) == "matched_loss"},
        "nonconverged": _frozen_nonconverged_ids(
            records,
            settings.selection.nonconverged_models,
        ),
    }
    for name, run_ids in frozen.items():
        overlap = sorted(run_ids.intersection(excluded_run_ids))
        if overlap:
            raise ControlArtifactError(
                f"frozen {name} subset contains excluded pilot runs: {overlap[:5]}"
            )


def _validated_pilot_manifest(
    settings: ControlSettings,
    registry: RunRegistry,
) -> tuple[list[RunRecord], dict[str, PilotExclusion]]:
    manifest_run_ids = _load_run_ids(settings.pilot_run_ids_path)
    records = [registry.require(run_id) for run_id in manifest_run_ids]
    exclusions = load_pilot_exclusions(
        _reject_lockbox(settings.pilot_exclusions_path),
        registry,
    )
    outside = sorted(set(exclusions).difference(manifest_run_ids))
    if outside:
        raise ControlArtifactError(
            f"pilot exclusions are absent from the frozen run-id manifest: {outside[:5]}"
        )
    for record in records:
        if str(record.config.get("experiment", "")).lower() != "pilot":
            raise ControlArtifactError(f"run {record.run_id} is not experiment=pilot")
        if record.run_id not in exclusions and record.status is not RunStatus.DONE:
            raise ControlArtifactError(
                f"eligible pilot run {record.run_id} is {record.status.value}; T17 requires DONE"
            )
    _assert_frozen_subsets_exclude_no_run(records, set(exclusions), settings)
    return records, exclusions


def load_pilot_records(settings: ControlSettings, registry: RunRegistry) -> list[RunRecord]:
    """Return manifest-ordered DONE pilot records after validated exclusions."""

    records, exclusions = _validated_pilot_manifest(settings, registry)
    return [record for record in records if record.run_id not in exclusions]


def canonical_records(records: Sequence[RunRecord]) -> list[RunRecord]:
    """Return the primary three-seed population, excluding matched-loss runs."""

    selected = [
        record for record in records if str(record.config.get("population_role", "")) == "canonical"
    ]
    if not selected:
        raise ControlArtifactError("pilot manifest contains no canonical population")
    return sorted(selected, key=lambda item: (item.cell_id, item.seed, item.run_id))


def eligible_training_code_sha(records: Sequence[RunRecord]) -> str:
    """Return the single training SHA of the control source population (ESC-004 D8)."""

    shas = {record.code_sha for record in records}
    if len(shas) != 1:
        raise ControlArtifactError(
            f"control source population spans {len(shas)} training code SHAs; expected one"
        )
    return shas.pop()


def stratified_select(records: Sequence[RunRecord], count: int) -> list[RunRecord]:
    """Select an equal deterministic prefix from every architecture stratum."""

    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[record.stratum].append(record)
    if not grouped or count % len(grouped):
        raise ControlArtifactError(
            f"selection count {count} is not divisible across {len(grouped)} strata"
        )
    per_stratum = count // len(grouped)
    result: list[RunRecord] = []
    for stratum in sorted(grouped):
        ordered = sorted(grouped[stratum], key=lambda item: (item.cell_id, item.seed, item.run_id))
        if len(ordered) < per_stratum:
            raise ControlArtifactError(f"stratum {stratum} has fewer than {per_stratum} runs")
        result.extend(ordered[:per_stratum])
    return sorted(result, key=lambda item: (item.cell_id, item.seed, item.run_id))


def stratified_select_per_stratum(
    records: Sequence[RunRecord], count_per_stratum: int
) -> list[RunRecord]:
    """Select ``count_per_stratum`` deterministic runs from every stratum."""

    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[record.stratum].append(record)
    if not grouped:
        raise ControlArtifactError("cannot stratify an empty run population")
    result: list[RunRecord] = []
    for stratum in sorted(grouped):
        ordered = sorted(grouped[stratum], key=lambda item: (item.cell_id, item.seed, item.run_id))
        if len(ordered) < count_per_stratum:
            raise ControlArtifactError(f"stratum {stratum} has fewer than {count_per_stratum} runs")
        result.extend(ordered[:count_per_stratum])
    return sorted(result, key=lambda item: (item.cell_id, item.seed, item.run_id))


def deterministic_within_cell_shuffle(
    records: Sequence[RunRecord], seed: int
) -> list[tuple[RunRecord, RunRecord]]:
    """Create a deterministic cyclic derangement separately inside every HP cell."""

    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[record.cell_id].append(record)
    pairs: list[tuple[RunRecord, RunRecord]] = []
    for cell_id in sorted(grouped):
        group = sorted(grouped[cell_id], key=lambda item: (item.seed, item.run_id))
        if len(group) < 2:
            raise ControlArtifactError(f"cell {cell_id} has fewer than two signatures to shuffle")
        offset = derive_seed(seed, cell_id, "signature-shuffle") % (len(group) - 1) + 1
        pairs.extend(
            (record, group[(index + offset) % len(group)]) for index, record in enumerate(group)
        )
    if any(left.run_id == right.run_id or left.cell_id != right.cell_id for left, right in pairs):
        raise RuntimeError("within-cell signature derangement invariant failed")
    return pairs


def random_probe(probe: FixedBatch, *, seed: int) -> FixedBatch:
    """Replace the canonical probe by deterministic iid Uniform[0,1] inputs."""

    if not isinstance(probe.inputs, Tensor):
        raise TypeError("pilot random-probe control requires tensor inputs")
    generator = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63 - 1))
    values = torch.rand(
        tuple(probe.inputs.shape),
        dtype=probe.inputs.dtype,
        device="cpu",
        generator=generator,
    )
    return FixedBatch(values, None)


def pixel_destroyed_probe(probe: FixedBatch, *, seed: int) -> FixedBatch:
    """Apply one deterministic shared pixel permutation to every probe example."""

    if not isinstance(probe.inputs, Tensor) or probe.inputs.ndim < 2:
        raise TypeError("pixel-destroyed probe requires a batched tensor")
    inputs = probe.inputs.detach().to(device="cpu")
    flattened = inputs.reshape(inputs.shape[0], -1)
    generator = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63 - 1))
    permutation = torch.randperm(flattened.shape[1], generator=generator)
    return FixedBatch(flattened.index_select(1, permutation).reshape_as(inputs), None)


def _source_per_cell(records: Sequence[RunRecord]) -> list[RunRecord]:
    selected: dict[str, RunRecord] = {}
    for record in sorted(records, key=lambda item: (item.cell_id, item.seed, item.run_id)):
        selected.setdefault(record.cell_id, record)
    return list(selected.values())


def build_random_label_plan(
    canonical: Sequence[RunRecord], settings: ControlSettings
) -> dict[str, Any]:
    """Build eight balanced, training-ready iid-label control specifications."""

    sources = stratified_select(_source_per_cell(canonical), settings.selection.random_label_cells)
    entries: list[dict[str, Any]] = []
    for source in sources:
        scientific = dict(source.config)
        scientific.update(
            {
                "experiment": "pilot_controls",
                "population_role": "random_labels",
                "control_source_run_id": source.run_id,
                "label_protocol": settings.random_labels.protocol,
                "random_label_fraction": settings.random_labels.fraction,
                # The protocol above, not symmetric flip noise, owns these labels.
                "label_noise": 0.0,
            }
        )
        entries.append(
            {
                "source_run_id": source.run_id,
                "source_cell_id": source.cell_id,
                "source_stratum": source.stratum,
                "source_config_hash": source.config_hash,
                "source_code_sha": source.code_sha,
                "seed": derive_seed(
                    settings.profiles.master_seed,
                    source.run_id,
                    "random-label-control-run",
                ),
                "scientific_config": scientific,
            }
        )
    plan_core = {
        "schema_version": RANDOM_LABEL_PLAN_VERSION,
        "protocol": settings.random_labels.protocol,
        "fraction": settings.random_labels.fraction,
        "entries": entries,
    }
    plan_id = config_hash(plan_core)
    for entry in entries:
        scientific = dict(entry["scientific_config"])
        scientific["control_plan_id"] = plan_id
        entry["scientific_config"] = scientific
    return {
        **plan_core,
        "control_plan_id": plan_id,
        "training_contract": {
            "labels": "iid integers in [0, 10), sampled independently of clean labels",
            "required_artifacts": ["checkpoint", "outcomes", "profile"],
            "placeholder_results_forbidden": True,
            "master_seed": settings.profiles.master_seed,
            "derived_seed_purposes": list(RANDOM_LABEL_SEED_PURPOSES),
        },
    }


def register_random_label_records(
    plan: Mapping[str, Any],
    registry: RunRegistry,
    *,
    code_sha: str,
    master_seed: int = MASTER_SEED,
) -> list[RunRecord]:
    """Materialize the eight plan entries as reproducible PENDING RunRecords."""

    if master_seed != MASTER_SEED:
        raise ValueError(f"random-label master seed must be {MASTER_SEED}")
    raw_entries = plan.get("entries")
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
        raise TypeError("random-label plan entries must be a sequence")
    purposes = RANDOM_LABEL_SEED_PURPOSES
    records: list[RunRecord] = []
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, Mapping):
            raise TypeError("random-label plan entry must be a mapping")
        scientific_raw = raw_entry.get("scientific_config")
        if not isinstance(scientific_raw, Mapping):
            raise TypeError("random-label plan entry lacks scientific_config")
        scientific = dict(scientific_raw)
        seed = int(raw_entry["seed"])
        expected_id = make_run_id(scientific, seed, code_sha)
        seeds = SeedDeriver(expected_id, master_seed).many(*purposes)
        source_cell = str(raw_entry["source_cell_id"])
        source_run = str(raw_entry["source_run_id"])
        records.append(
            registry.register(
                scientific,
                seed=seed,
                code_sha=code_sha,
                cell_id=f"random-label::{source_cell}",
                stratum=str(raw_entry["source_stratum"]),
                derived_seeds=seeds,
                metadata={
                    "scope": "DEV",
                    "control_type": "random_labels",
                    "control_plan_id": str(plan["control_plan_id"]),
                    "control_source_run_id": source_run,
                    "budget_charge_run_id": source_run,
                    "master_seed": master_seed,
                    "derived_seed_purposes": list(purposes),
                },
            )
        )
    if len(records) != 8 or len({record.run_id for record in records}) != 8:
        raise ControlArtifactError("random-label registration must materialize eight unique runs")
    return records


def _profile_path(record: RunRecord, profile_dir: Path) -> Path:
    registered = record.artifact_paths.get("profile")
    candidate = Path(registered) if registered else profile_dir / f"raw_{record.run_id}.parquet"
    _reject_lockbox(candidate)
    if not candidate.is_file():
        raise ControlArtifactError(f"profile is missing for {record.run_id}: {candidate}")
    return candidate


def _canonical_random_label_artifact_paths(
    record: RunRecord, settings: ControlSettings
) -> dict[str, Path]:
    checkpoint_dir = Path("artifacts/checkpoints") / record.run_id
    return {
        "checkpoint": checkpoint_dir / "checkpoint.pt",
        "metrics": checkpoint_dir / "metrics.json",
        "outcomes": Path("artifacts/metrics") / f"outcomes_{record.run_id}.parquet",
        "runtime": Path("artifacts/metrics") / f"runtime_{record.run_id}.json",
        "profile": settings.profile_dir / f"raw_{record.run_id}.parquet",
    }


def _load_json_artifact(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RandomLabelControlsMissing(f"invalid {label} artifact: {path}") from error
    if not isinstance(payload, dict):
        raise RandomLabelControlsMissing(f"{label} artifact must contain a JSON mapping: {path}")
    return payload


def _require_finite_checkpoint_tensors(value: Any, *, label: str) -> None:
    if isinstance(value, float | np.floating) and not math.isfinite(float(value)):
        raise RandomLabelControlsMissing(f"random-label checkpoint has non-finite value in {label}")
    if isinstance(value, Tensor):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise RandomLabelControlsMissing(
                f"random-label checkpoint has non-finite tensor in {label}"
            )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _require_finite_checkpoint_tensors(item, label=f"{label}.{key}")
        return
    if isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _require_finite_checkpoint_tensors(item, label=f"{label}[{index}]")


def validate_random_label_checkpoint(
    record: RunRecord,
    checkpoint: str | Path,
    *,
    require_complete: bool,
) -> int:
    """Validate checkpoint identity before resume or publication."""

    path = _reject_lockbox(checkpoint)
    if not path.is_file() or path.is_symlink():
        raise RandomLabelControlsMissing(f"random-label checkpoint is not a regular file: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError, EOFError) as error:
        raise RandomLabelControlsMissing(f"invalid random-label checkpoint: {path}") from error
    if not isinstance(payload, Mapping):
        raise RandomLabelControlsMissing("random-label checkpoint root must be a mapping")
    saved_config = payload.get("config")
    if not isinstance(saved_config, Mapping):
        raise RandomLabelControlsMissing("random-label checkpoint lacks training config")
    config = record.config
    expected_epochs = int(config["epochs"])
    expected = {
        "run_id": record.run_id,
        "epochs": expected_epochs,
        "optimizer": str(config["optimizer"]),
        "lr": float(config["lr"]),
        "learning_rate": float(config.get("learning_rate", config["lr"])),
        "momentum": float(config["momentum"]),
        "weight_decay": float(config["weight_decay"]),
        "adamw_betas": tuple(config.get("adamw_betas", (0.9, 0.999))),
        "adamw_eps": float(config.get("adamw_eps", 1e-8)),
        "scheduler": str(config["scheduler"]),
        "min_lr": float(config.get("min_lr", 0.0)),
        "loss": str(config["loss"]),
        "label_smoothing": float(config["label_smoothing"]),
        "amp": bool(config["amp"]),
        "seed": int(record.derived_seeds["training"]),
        "deterministic": bool(config.get("deterministic", True)),
        "target_train_ce": config.get("target_train_ce"),
    }
    for field, value in expected.items():
        if field not in saved_config or canonical_json(saved_config[field]) != canonical_json(
            value
        ):
            raise RandomLabelControlsMissing(
                f"random-label checkpoint {field} drift for {record.run_id}"
            )
    epochs_completed = int(payload.get("epochs_completed", payload.get("epoch", -1)))
    if not 0 <= epochs_completed <= expected_epochs:
        raise RandomLabelControlsMissing("random-label checkpoint has invalid epoch count")
    if require_complete and epochs_completed != expected_epochs:
        raise RandomLabelControlsMissing(
            f"random-label checkpoint is incomplete ({epochs_completed}/{expected_epochs})"
        )
    history = payload.get("history")
    if not isinstance(history, list) or len(history) != epochs_completed:
        raise RandomLabelControlsMissing("random-label checkpoint history is inconsistent")
    for expected_epoch, row in enumerate(history, start=1):
        if not isinstance(row, Mapping) or int(row.get("epoch", -1)) != expected_epoch:
            raise RandomLabelControlsMissing(
                "random-label checkpoint history epochs are not sequential"
            )

    model_state = payload.get("model_state_dict")
    if not isinstance(model_state, Mapping) or not model_state:
        raise RandomLabelControlsMissing("random-label checkpoint lacks nonempty model_state_dict")
    _require_finite_checkpoint_tensors(model_state, label="model_state_dict")
    try:
        model = build_run_model(record)
        model.load_state_dict(dict(model_state), strict=True)
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        raise RandomLabelControlsMissing(
            f"random-label checkpoint model state is incompatible for {record.run_id}"
        ) from error

    optimizer_state = payload.get("optimizer_state_dict")
    if not isinstance(optimizer_state, Mapping) or not optimizer_state:
        raise RandomLabelControlsMissing("random-label checkpoint lacks optimizer_state_dict")
    parameter_state = optimizer_state.get("state")
    param_groups = optimizer_state.get("param_groups")
    if (
        not isinstance(parameter_state, Mapping)
        or (epochs_completed > 0 and not parameter_state)
        or not isinstance(param_groups, Sequence)
        or isinstance(param_groups, str | bytes)
        or not param_groups
        or not all(isinstance(group, Mapping) for group in param_groups)
    ):
        raise RandomLabelControlsMissing("random-label optimizer state is structurally invalid")
    scheduler_state = payload.get("scheduler_state_dict")
    if not isinstance(scheduler_state, Mapping) or "last_epoch" not in scheduler_state:
        raise RandomLabelControlsMissing("random-label checkpoint lacks scheduler_state_dict")
    if not isinstance(payload.get("scaler_state_dict"), Mapping):
        raise RandomLabelControlsMissing("random-label checkpoint lacks scaler_state_dict")
    rng_state = payload.get("rng_state")
    if not isinstance(rng_state, Mapping) or not {"python", "numpy", "torch"}.issubset(rng_state):
        raise RandomLabelControlsMissing("random-label checkpoint lacks complete rng_state")
    numpy_rng = rng_state.get("numpy")
    torch_rng = rng_state.get("torch")
    if (
        not isinstance(rng_state.get("python"), tuple)
        or not isinstance(numpy_rng, Mapping)
        or not {
            "algorithm",
            "keys",
            "position",
            "has_gauss",
            "cached_gaussian",
        }.issubset(numpy_rng)
        or not isinstance(torch_rng, Tensor)
        or torch_rng.dtype is not torch.uint8
        or torch_rng.numel() == 0
    ):
        raise RandomLabelControlsMissing("random-label checkpoint rng_state is malformed")
    cuda_rng = rng_state.get("cuda")
    if cuda_rng is not None and (
        not isinstance(cuda_rng, list)
        or not cuda_rng
        or not all(
            isinstance(state, Tensor) and state.dtype is torch.uint8 and state.numel() > 0
            for state in cuda_rng
        )
    ):
        raise RandomLabelControlsMissing("random-label checkpoint CUDA rng_state is malformed")
    loader_states = payload.get("loader_generator_states")
    train_loader_state = loader_states.get("train") if isinstance(loader_states, Mapping) else None
    if (
        not isinstance(train_loader_state, Tensor)
        or train_loader_state.dtype is not torch.uint8
        or train_loader_state.numel() == 0
    ):
        raise RandomLabelControlsMissing(
            "random-label checkpoint lacks train loader_generator_states"
        )
    for label, state in (
        ("optimizer_state_dict", optimizer_state),
        ("scheduler_state_dict", scheduler_state),
        ("scaler_state_dict", payload["scaler_state_dict"]),
    ):
        _require_finite_checkpoint_tensors(state, label=label)
    try:
        optimizer_name = str(config["optimizer"]).strip().lower()
        optimizer: torch.optim.Optimizer
        if optimizer_name in {"sgd", "sgd_momentum", "sgd-momentum"}:
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=float(config["lr"]),
                momentum=float(config["momentum"]),
                weight_decay=float(config["weight_decay"]),
            )
        elif optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(config["lr"]),
                betas=tuple(config.get("adamw_betas", (0.9, 0.999))),
                eps=float(config.get("adamw_eps", 1e-8)),
                weight_decay=float(config["weight_decay"]),
            )
        else:
            raise ValueError(f"unsupported optimizer {optimizer_name}")
        optimizer.load_state_dict(dict(optimizer_state))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=expected_epochs,
            eta_min=float(config.get("min_lr", 0.0)),
        )
        scheduler.load_state_dict(dict(scheduler_state))
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        raise RandomLabelControlsMissing(
            f"random-label checkpoint optimizer/scheduler state is incompatible for {record.run_id}"
        ) from error

    embedded_metrics = payload.get("metrics")
    if (
        not isinstance(embedded_metrics, Mapping)
        or str(embedded_metrics.get("run_id", "")) != record.run_id
        or int(embedded_metrics.get("epochs_completed", -1)) != epochs_completed
    ):
        raise RandomLabelControlsMissing("random-label checkpoint metrics have invalid lineage")
    return epochs_completed


def validate_random_label_artifacts(
    record: RunRecord,
    settings: ControlSettings,
    *,
    artifact_paths: Mapping[str, str | Path] | None = None,
) -> None:
    """Validate five real T17 artifacts without ever opening the outcomes file."""

    supplied = record.artifact_paths if artifact_paths is None else artifact_paths
    expected = _canonical_random_label_artifact_paths(record, settings)
    resolved: dict[str, Path] = {}
    for name, canonical in expected.items():
        raw = supplied.get(name)
        if raw is None:
            raise RandomLabelControlsMissing(
                f"random-label run {record.run_id} lacks artifact path {name}"
            )
        path = _reject_lockbox(raw)
        if path.resolve() != canonical.resolve():
            raise RandomLabelControlsMissing(
                f"random-label run {record.run_id} has noncanonical {name} path: {path}"
            )
        if not path.is_file() or path.is_symlink():
            raise RandomLabelControlsMissing(
                f"random-label run {record.run_id} lacks regular {name} artifact"
            )
        if name == "outcomes" and path.stat().st_size <= 0:
            raise RandomLabelControlsMissing(
                f"random-label run {record.run_id} has an empty outcomes artifact"
            )
        resolved[name] = path

    # Outcomes remain write-only until their authorized phase.  Canonical
    # routing, regular-file identity, and nonzero size are the only checks.
    validate_random_label_checkpoint(record, resolved["checkpoint"], require_complete=True)
    metrics = _load_json_artifact(resolved["metrics"], label="random-label metrics")
    if (
        str(metrics.get("run_id", "")) != record.run_id
        or int(metrics.get("epochs_completed", -1)) != int(record.config["epochs"])
        or str(metrics.get("status", "")) != "done"
    ):
        raise RandomLabelControlsMissing("random-label metrics are incomplete or have bad lineage")
    runtime = _load_json_artifact(resolved["runtime"], label="random-label runtime")
    if (
        str(runtime.get("run_id", "")) != record.run_id
        or str(runtime.get("config_hash", "")) != record.config_hash
        or str(runtime.get("code_sha", "")) != record.code_sha
        or int(runtime.get("epochs_completed", -1)) != int(record.config["epochs"])
        or str(runtime.get("status", "")) != "done"
    ):
        raise RandomLabelControlsMissing("random-label runtime is incomplete or has bad lineage")
    profile = pd.read_parquet(resolved["profile"])
    if "replicate_id" not in profile or "family" not in profile:
        raise RandomLabelControlsMissing("random-label profile lacks key columns")
    replicate_ids = set(pd.to_numeric(profile["replicate_id"], errors="coerce").dropna())
    families = set(profile["family"].astype(str).str.upper())
    if replicate_ids != {0} or families != {"A", "B"} or len(profile) != 2 * 8 * 64:
        raise RandomLabelControlsMissing("random-label profile key space is not exact A+B/64/r0")
    features = extract_features_frame(
        profile, load_feature_spec(settings.feature_spec_path), stratum=record.stratum
    )
    _require_feature_lineage(record, features)


def require_random_label_records(
    plan: Mapping[str, Any], settings: ControlSettings, registry: RunRegistry
) -> list[RunRecord]:
    """Resolve the plan's eight real runs or raise an actionable hard error."""

    plan_id = str(plan["control_plan_id"])
    entries = {
        str(entry["source_run_id"]): entry
        for entry in plan["entries"]
        if isinstance(entry, Mapping)
    }
    expected = set(entries)
    found: dict[str, RunRecord] = {}
    for record in registry.records():
        config = record.config
        if (
            str(config.get("population_role", "")) == "random_labels"
            and str(config.get("control_plan_id", "")) == plan_id
        ):
            source = str(config.get("control_source_run_id", ""))
            if source in found:
                raise ControlArtifactError(f"duplicate random-label run for source {source}")
            found[source] = record
    missing = sorted(expected - set(found))
    if missing:
        raise RandomLabelControlsMissing(
            "T17 random-label controls are not trained. Consume "
            f"{settings.outputs.random_label_plan} with a runner implementing "
            "label_protocol=iid_uniform_10; missing source cells: " + ", ".join(missing)
        )
    extras = sorted(set(found) - expected)
    if extras:
        raise ControlArtifactError(f"unexpected random-label source runs: {extras}")
    resolved = [found[source] for source in sorted(expected)]
    for record in resolved:
        source = str(record.config.get("control_source_run_id", ""))
        entry = entries[source]
        scientific = entry.get("scientific_config")
        if not isinstance(scientific, Mapping):
            raise ControlArtifactError("random-label plan entry lacks scientific_config")
        if canonical_json(record.config) != canonical_json(dict(scientific)):
            raise ControlArtifactError(f"registered random-label config drift for {record.run_id}")
        if record.seed != int(entry["seed"]):
            raise ControlArtifactError(f"registered random-label seed drift for {record.run_id}")
        expected_run_id = make_run_id(record.config, record.seed, record.code_sha)
        if record.run_id != expected_run_id:
            raise ControlArtifactError(f"registered random-label run_id drift for {record.run_id}")
        expected_seeds = SeedDeriver(record.run_id, settings.profiles.master_seed).many(
            *RANDOM_LABEL_SEED_PURPOSES
        )
        if canonical_json(record.derived_seeds) != canonical_json(expected_seeds):
            raise ControlArtifactError(
                f"registered random-label derived seeds drift for {record.run_id}"
            )
        if record.cell_id != f"random-label::{entry['source_cell_id']}":
            raise ControlArtifactError(f"registered random-label cell drift for {record.run_id}")
        if record.stratum != str(entry["source_stratum"]):
            raise ControlArtifactError(f"registered random-label stratum drift for {record.run_id}")
        for key in ("control_source_run_id", "budget_charge_run_id"):
            if str(record.metadata.get(key, "")) != source:
                raise ControlArtifactError(f"registered random-label metadata.{key} drift")
        if str(record.metadata.get("control_plan_id", "")) != plan_id:
            raise ControlArtifactError("registered random-label metadata.control_plan_id drift")
        if int(record.metadata.get("master_seed", -1)) != settings.profiles.master_seed:
            raise ControlArtifactError("registered random-label metadata.master_seed drift")
        if tuple(record.metadata.get("derived_seed_purposes", ())) != RANDOM_LABEL_SEED_PURPOSES:
            raise ControlArtifactError(
                "registered random-label metadata.derived_seed_purposes drift"
            )
        if record.status is not RunStatus.DONE:
            raise RandomLabelControlsMissing(
                f"random-label run {record.run_id} is {record.status.value}, not DONE"
            )
        validate_random_label_artifacts(record, settings)
    return resolved


def _feature_family(name: str) -> str:
    parts = name.split("__")
    if len(parts) < 2 or parts[0] not in {
        "feature_marginal",
        "feature_joint",
        "feature_multiscale",
    }:
        raise ValueError(f"unrecognized FEATURES_V1 name: {name}")
    if parts[1] not in {"a", "b"}:
        raise ValueError(f"feature lacks A/B family token: {name}")
    return parts[1].upper()


def _feature_group(name: str) -> str:
    return name.removeprefix("feature_").split("__", maxsplit=1)[0]


def feature_drift_rows(
    original: Mapping[str, Any],
    controlled: Mapping[str, Any],
    *,
    source: RunRecord,
    control_run_id: str,
    control_type: str,
    attack: str,
    floor: float,
    control_config_hash: str,
    control_code_sha: str,
    seed: int,
    seed_purpose: str,
    n_directions: int,
    master_seed: int = MASTER_SEED,
    data_seed: int | None = None,
    data_seed_purpose: str | None = None,
    function_logit_max_abs_drift: float | None = None,
) -> list[dict[str, Any]]:
    """Return finite long-form feature drift under one negative control."""

    original_names = {name for name in original if name.startswith("feature_")}
    controlled_names = {name for name in controlled if name.startswith("feature_")}
    if original_names != controlled_names or not original_names:
        raise ControlArtifactError("control and source use different FEATURES_V1 dictionaries")
    rows: list[dict[str, Any]] = []
    for name in sorted(original_names):
        before = float(original[name])
        after = float(controlled[name])
        if not math.isfinite(before) or not math.isfinite(after):
            raise ControlArtifactError(f"non-finite feature drift input for {name}")
        absolute = abs(after - before)
        relative = absolute / max(abs(before), abs(after), floor)
        rows.append(
            {
                "controls_schema_version": CONTROLS_SCHEMA_VERSION,
                "controls_complete": True,
                "scope": "DEV",
                "control_type": control_type,
                "attack": attack,
                "run_id": source.run_id,
                "replicate_id": 0,
                "source_run_id": source.run_id,
                "control_run_id": control_run_id,
                "cell_id": source.cell_id,
                "stratum": source.stratum,
                "family": _feature_family(name),
                "feature_group": _feature_group(name),
                "feature": name,
                "is_top_feature": name in PRIMARY_TOP_FEATURES,
                "original_value": before,
                "control_value": after,
                "absolute_drift": absolute,
                "relative_drift": relative,
                "relative_drift_floor": floor,
                "function_logit_max_abs_drift": function_logit_max_abs_drift,
                "config_hash": source.config_hash,
                "code_sha": source.code_sha,
                "control_config_hash": control_config_hash,
                "control_code_sha": control_code_sha,
                "source_profile_hash": str(original["profile_hash"]),
                "control_profile_hash": str(controlled["profile_hash"]),
                "master_seed": master_seed,
                "seed": seed,
                "seed_purpose": seed_purpose,
                "data_seed": data_seed,
                "data_seed_purpose": data_seed_purpose,
                "n_directions": n_directions,
            }
        )
    return rows


def _replicate_profile(
    profile: pd.DataFrame, replicate_id: int, *, renumber: Sequence[int] | None = None
) -> pd.DataFrame:
    selected = profile.loc[
        (pd.to_numeric(profile["replicate_id"], errors="coerce") == replicate_id)
        & profile["family"].astype(str).str.upper().isin(("A", "B"))
    ].copy()
    if selected.empty:
        raise ControlArtifactError(f"profile lacks replicate_id={replicate_id} for A/B")
    if renumber is not None:
        pieces: list[pd.DataFrame] = []
        for family, family_frame in selected.groupby("family", sort=True, observed=True):
            for sigma, cell in family_frame.groupby("sigma", sort=True, observed=True):
                indexed = cell.set_index("delta_idx", drop=False)
                try:
                    sampled = indexed.loc[list(renumber)].copy()
                except KeyError as error:
                    raise ControlArtifactError(
                        f"profile cell {family}/{sigma} lacks a sampled direction"
                    ) from error
                sampled["delta_idx"] = np.arange(len(sampled), dtype=np.int64)
                pieces.append(sampled.reset_index(drop=True))
        selected = pd.concat(pieces, ignore_index=True)
    selected["replicate_id"] = 0
    return selected


def feature_bootstrap_standard_errors(
    profile: pd.DataFrame,
    spec: FeatureSpecV1,
    *,
    stratum: str,
    n_directions: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float]:
    """Bootstrap all FEATURES_V1 jointly over common direction indices."""

    if n_bootstrap < 2:
        raise ValueError("feature bootstrap requires at least two replicates")
    canonical = _replicate_profile(profile, 0)
    observed = sorted(
        name
        for name in extract_features_frame(canonical, spec, stratum=stratum)
        if name.startswith("feature_")
    )
    rng = np.random.default_rng(seed)
    values = np.empty((n_bootstrap, len(observed)), dtype=np.float64)
    for index in range(n_bootstrap):
        directions = rng.integers(0, n_directions, size=n_directions).tolist()
        record = extract_features_frame(
            _replicate_profile(profile, 0, renumber=directions), spec, stratum=stratum
        )
        values[index] = [float(record[name]) for name in observed]
    standard_errors = np.std(values, axis=0, ddof=1)
    if not np.isfinite(standard_errors).all():
        raise ControlArtifactError("direction bootstrap produced non-finite feature SEs")
    return dict(zip(observed, standard_errors.tolist(), strict=True))


def canonical_profile_seconds(
    events: Sequence[Mapping[str, Any]], *, run_id: str, n_directions: int
) -> float:
    """Sum measured canonical A/B attempts and reject unlabeled mixed timing."""

    expected_rows = 2 * 8 * n_directions
    total = 0.0
    covered = 0
    for event in events:
        added = int(event["rows_added"])
        if added == 0:
            continue
        phase = str(event.get("phase", ""))
        if phase == "canonical_ab":
            total += float(event["elapsed_seconds"])
            covered += added
        elif not phase:
            raise ControlArtifactError(
                f"G6 runtime for {run_id} has no phase label; "
                "canonical A/B must be measured separately from addons"
            )
    if covered < expected_rows or total <= 0.0:
        raise ControlArtifactError(
            f"G6 lacks a complete measured A/B replicate-0 runtime for {run_id}"
        )
    return total


def _require_feature_lineage(record: RunRecord, features: Mapping[str, Any]) -> None:
    """Bind extracted FEATURES_V1 values to the registry row that requested them."""

    expected = {
        "run_id": record.run_id,
        "config_hash": record.config_hash,
        "code_sha": record.code_sha,
    }
    for field, value in expected.items():
        if str(features.get(field, "")) != value:
            raise ControlArtifactError(
                f"profile {field} does not match registry lineage for {record.run_id}"
            )


DEGENERATE_ICC_REPLICATES = "icc_replicates_constant"
DEGENERATE_CANONICAL_DEV = "canonical_dev_constant"


def _is_constant(values: np.ndarray) -> bool:
    flat = np.asarray(values, dtype=np.float64).ravel()
    return bool(flat.size and np.allclose(flat, flat[0], rtol=1e-12, atol=1e-14))


def canonical_constant_features(
    records: Sequence[RunRecord],
    settings: ControlSettings,
    *,
    spec: FeatureSpecV1,
) -> tuple[dict[str, frozenset[str]], dict[str, list[str]]]:
    """Return, per stratum, the FEATURES_V1 predictors constant over its canonical DEV runs.

    ESC-004 D6.1: replicate-0 features of every canonical run of the stratum. Also returns the
    run ids used, for lineage.
    """

    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    run_ids: dict[str, list[str]] = defaultdict(list)
    for record in sorted(records, key=lambda item: item.run_id):
        profile = pd.read_parquet(_profile_path(record, settings.profile_dir))
        features = extract_features_frame(
            _replicate_profile(profile, 0), spec, stratum=record.stratum
        )
        _require_feature_lineage(record, features)
        rows[record.stratum].append(
            {name: float(value) for name, value in features.items() if name.startswith("feature_")}
        )
        run_ids[record.stratum].append(record.run_id)
    constant: dict[str, frozenset[str]] = {}
    for stratum, stratum_rows in rows.items():
        frame = pd.DataFrame.from_records(stratum_rows)
        constant[stratum] = frozenset(
            str(column) for column in frame.columns if _is_constant(frame[column].to_numpy())
        )
    return constant, dict(run_ids)


def profile_path(record: RunRecord, profile_dir: Path) -> Path:
    """The run's registered (or conventional) raw profile, refusing LOCKBOX paths."""

    return _profile_path(record, profile_dir)


def reliability_sources(
    records: Sequence[RunRecord], settings: ControlSettings
) -> list[tuple[RunRecord, Path]]:
    """The ICC models (30 per stratum) and their profiles, exactly as G1 selects them."""

    return [
        (record, _profile_path(record, settings.profile_dir))
        for record in stratified_select_per_stratum(
            records, settings.selection.reliability_models_per_stratum
        )
    ]


def build_reliability_table(
    records: Sequence[RunRecord],
    settings: ControlSettings,
    *,
    spec: FeatureSpecV1,
    control_code_sha: str = "unknown",
) -> pd.DataFrame:
    """Compute ICC(2,1), direction-bootstrap feature SE and degeneracy (D6.1) by stratum."""

    canonical_constant, canonical_ids = canonical_constant_features(records, settings, spec=spec)
    sources = reliability_sources(records, settings)
    selected_by_id = {record.run_id: record for record, _ in sources}
    wide_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    for record, path in sources:
        profile = pd.read_parquet(path)
        for replicate_id in settings.reliability.replicate_ids:
            features = extract_features_frame(
                _replicate_profile(profile, replicate_id), spec, stratum=record.stratum
            )
            _require_feature_lineage(record, features)
            wide_rows.append(
                {
                    "run_id": record.run_id,
                    "stratum": record.stratum,
                    "replicate_id": replicate_id,
                    **{
                        name: float(value)
                        for name, value in features.items()
                        if name.startswith("feature_")
                    },
                }
            )
        if settings.reliability.n_bootstrap:
            errors = feature_bootstrap_standard_errors(
                profile,
                spec,
                stratum=record.stratum,
                n_directions=settings.profiles.n_directions,
                n_bootstrap=settings.reliability.n_bootstrap,
                seed=derive_seed(
                    settings.profiles.master_seed, record.run_id, "feature-direction-bootstrap"
                ),
            )
            bootstrap_rows.extend(
                {"run_id": record.run_id, "stratum": record.stratum, "feature": name, "se": value}
                for name, value in errors.items()
            )
    wide = pd.DataFrame.from_records(wide_rows)
    feature_names = sorted(name for name in wide if name.startswith("feature_"))
    if not feature_names:
        raise ControlArtifactError("reliability extraction produced no FEATURES_V1 columns")
    bootstrap = pd.DataFrame.from_records(bootstrap_rows)
    rows: list[dict[str, Any]] = []
    for stratum, frame in wide.groupby("stratum", sort=True, observed=True):
        stratum_ids = sorted(frame["run_id"].astype(str).unique())
        stratum_records = [selected_by_id[run_id] for run_id in stratum_ids]
        bootstrap_seeds = {
            run_id: derive_seed(
                settings.profiles.master_seed,
                run_id,
                "feature-direction-bootstrap",
            )
            for run_id in stratum_ids
        }
        for feature in feature_names:
            matrix = frame.pivot(index="run_id", columns="replicate_id", values=feature)
            if matrix.shape[1] != 3 or matrix.isna().any().any():
                raise ControlArtifactError(f"incomplete ICC matrix for {stratum}::{feature}")
            matrix_values = matrix.to_numpy(dtype=np.float64)
            replicates_constant = _is_constant(matrix_values)
            reasons = [
                reason
                for reason, flagged in (
                    (DEGENERATE_ICC_REPLICATES, replicates_constant),
                    (
                        DEGENERATE_CANONICAL_DEV,
                        feature in canonical_constant.get(str(stratum), frozenset()),
                    ),
                )
                if flagged
            ]
            if replicates_constant:
                # There is exactly zero Monte Carlo disagreement. ICC's variance
                # ratio is 0/0, so record the limiting perfect-agreement value
                # and keep the degeneracy explicit for downstream variance filters.
                result = icc_2_1(matrix_values + np.arange(3, dtype=np.float64) * 0.0)
                icc_value = 1.0
                icc_raw = 1.0
                icc_status = "constant_exact_agreement"
            else:
                result = icc_2_1(matrix)
                icc_raw = result.icc
                # Finite-sample ICC estimates are unbounded below.  The gate's
                # reliability scale is [-1, 1], so retain the raw estimate and
                # use the conservative lower bound only for that frozen API.
                icc_value = max(result.icc, -1.0)
                icc_status = "estimated" if result.icc >= -1.0 else "bounded_below_for_gate"
            if not math.isfinite(icc_value) or not -1.0 <= icc_value <= 1.0:
                raise ControlArtifactError(f"invalid ICC for {stratum}::{feature}: {icc_value}")
            se_values = np.asarray([], dtype=np.float64)
            if not bootstrap.empty:
                se_values = bootstrap.loc[
                    (bootstrap["stratum"] == stratum) & (bootstrap["feature"] == feature), "se"
                ].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "reliability_schema_version": CONTROLS_SCHEMA_VERSION,
                    "reliability_complete": True,
                    "scope": "DEV",
                    "stratum": str(stratum),
                    "feature": feature,
                    "replicate_id": 0,
                    "icc": icc_value,
                    "icc_raw": icc_raw,
                    "icc_status": icc_status,
                    "is_degenerate": bool(reasons),
                    "degenerate_reason": ",".join(reasons),
                    "n_canonical_runs": len(canonical_ids.get(str(stratum), ())),
                    "canonical_run_ids_hash": hashlib.sha256(
                        "\n".join(sorted(canonical_ids.get(str(stratum), ()))).encode("utf-8")
                    ).hexdigest(),
                    "n_targets": result.n_targets,
                    "n_raters": result.n_raters,
                    "replicate_ids": "0,1,2",
                    "n_directions": settings.profiles.n_directions,
                    "direction_bootstrap_replicates": settings.reliability.n_bootstrap,
                    "median_direction_bootstrap_se": (
                        float(np.median(se_values)) if se_values.size else None
                    ),
                    "q90_direction_bootstrap_se": (
                        float(np.quantile(se_values, 0.9)) if se_values.size else None
                    ),
                    "features_version": spec.version,
                    "features_spec_hash": spec.spec_hash,
                    "source_run_ids_hash": hashlib.sha256(
                        "\n".join(sorted(matrix.index.astype(str))).encode("utf-8")
                    ).hexdigest(),
                    "source_config_hashes_hash": hashlib.sha256(
                        "\n".join(sorted(record.config_hash for record in stratum_records)).encode(
                            "utf-8"
                        )
                    ).hexdigest(),
                    "source_code_shas_hash": hashlib.sha256(
                        "\n".join(sorted(record.code_sha for record in stratum_records)).encode(
                            "utf-8"
                        )
                    ).hexdigest(),
                    "control_code_sha": control_code_sha,
                    "master_seed": settings.profiles.master_seed,
                    "seed_purpose": "feature-direction-bootstrap",
                    "derived_seeds_json": canonical_json(bootstrap_seeds),
                }
            )
    result = pd.DataFrame.from_records(rows).sort_values(["stratum", "feature"], kind="stable")
    if result.duplicated(["stratum", "feature"]).any():
        raise RuntimeError("reliability table contains duplicate feature/stratum rows")
    return result.reset_index(drop=True)


def _load_frozen_reliability_table(
    records: Sequence[RunRecord],
    settings: ControlSettings,
    *,
    spec: FeatureSpecV1,
) -> pd.DataFrame:
    """Load and validate the immutable pre-T15 reliability artifact.

    Reliability is materialized before T15 and its exact file digest is embedded
    in the FINAL power report.  T17 may be executed from a later code revision,
    so it must consume that artifact without rewriting it merely to stamp a new
    ``control_code_sha``.  The checks below bind the existing table to the frozen
    source population, feature dictionary, direction protocol, and seed schedule.
    """

    path = _reject_lockbox(settings.outputs.reliability)
    if not path.is_file():
        raise ControlArtifactError(
            f"frozen reliability artifact is missing; run --reliability-only before T15: {path}"
        )
    frame = pd.read_parquet(path)
    required = {
        "reliability_schema_version",
        "reliability_complete",
        "scope",
        "stratum",
        "feature",
        "replicate_id",
        "icc",
        "icc_raw",
        "icc_status",
        "is_degenerate",
        "degenerate_reason",
        "n_canonical_runs",
        "canonical_run_ids_hash",
        "n_targets",
        "n_raters",
        "replicate_ids",
        "n_directions",
        "direction_bootstrap_replicates",
        "median_direction_bootstrap_se",
        "q90_direction_bootstrap_se",
        "features_version",
        "features_spec_hash",
        "source_run_ids_hash",
        "source_config_hashes_hash",
        "source_code_shas_hash",
        "control_code_sha",
        "master_seed",
        "seed_purpose",
        "derived_seeds_json",
    }
    missing = sorted(required - set(frame))
    if missing:
        raise ControlArtifactError(f"frozen reliability artifact lacks columns: {missing}")
    if frame.empty:
        raise ControlArtifactError("frozen reliability artifact is empty")
    if (
        frame["reliability_complete"].isna().any()
        or not frame["reliability_complete"].eq(True).all()
    ):
        raise ControlArtifactError("frozen reliability artifact contains incomplete rows")
    if set(frame["reliability_schema_version"].astype(str)) != {CONTROLS_SCHEMA_VERSION}:
        raise ControlArtifactError("frozen reliability schema version is inconsistent")
    if set(frame["scope"].astype(str).str.upper()) != {"DEV"}:
        raise ControlArtifactError("frozen reliability artifact must be DEV-only")
    if frame.duplicated(["stratum", "feature"]).any():
        raise ControlArtifactError("frozen reliability artifact has duplicate stratum/features")
    if not frame["feature"].astype(str).str.startswith("feature_").all():
        raise ControlArtifactError("frozen reliability artifact contains non-FEATURES_V1 rows")

    selected = stratified_select_per_stratum(
        records, settings.selection.reliability_models_per_stratum
    )
    selected_by_stratum: dict[str, list[RunRecord]] = defaultdict(list)
    for record in selected:
        selected_by_stratum[record.stratum].append(record)
    observed_strata = set(frame["stratum"].astype(str))
    if observed_strata != set(selected_by_stratum):
        raise ControlArtifactError(
            "frozen reliability strata do not match the preregistered source population"
        )

    first_profile = pd.read_parquet(_profile_path(selected[0], settings.profile_dir))
    expected_features = {
        name
        for name in extract_features_frame(
            _replicate_profile(first_profile, 0), spec, stratum=selected[0].stratum
        )
        if name.startswith("feature_")
    }
    if not expected_features:
        raise ControlArtifactError("FEATURES_V1 extraction produced no reliability features")

    numeric_protocol = {
        "replicate_id": 0,
        "n_targets": settings.selection.reliability_models_per_stratum,
        "n_raters": len(settings.reliability.replicate_ids),
        "n_directions": settings.profiles.n_directions,
        "direction_bootstrap_replicates": settings.reliability.n_bootstrap,
        "master_seed": settings.profiles.master_seed,
    }
    for column, expected_protocol_value in numeric_protocol.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not values.eq(expected_protocol_value).all():
            raise ControlArtifactError(
                f"frozen reliability {column} does not match the preregistered protocol"
            )
    expected_replicate_ids = ",".join(str(value) for value in settings.reliability.replicate_ids)
    if set(frame["replicate_ids"].astype(str)) != {expected_replicate_ids}:
        raise ControlArtifactError(
            "frozen reliability replicate ids do not match the preregistered protocol"
        )
    if set(frame["features_version"].astype(str)) != {spec.version} or set(
        frame["features_spec_hash"].astype(str)
    ) != {spec.spec_hash}:
        raise ControlArtifactError("frozen reliability FEATURES_V1 lineage is inconsistent")
    if set(frame["seed_purpose"].astype(str)) != {"feature-direction-bootstrap"}:
        raise ControlArtifactError("frozen reliability seed purpose is inconsistent")
    control_code_shas = set(frame["control_code_sha"].dropna().astype(str))
    if len(control_code_shas) != 1 or not next(iter(control_code_shas), ""):
        raise ControlArtifactError("frozen reliability control_code_sha is inconsistent")

    icc = pd.to_numeric(frame["icc"], errors="coerce").to_numpy(dtype=np.float64)
    icc_raw = pd.to_numeric(frame["icc_raw"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(icc).all() or np.any((icc < -1.0) | (icc > 1.0)):
        raise ControlArtifactError("frozen reliability ICC values are invalid")
    if not np.isfinite(icc_raw).all():
        raise ControlArtifactError("frozen reliability raw ICC values are invalid")
    if settings.reliability.n_bootstrap:
        for column in ("median_direction_bootstrap_se", "q90_direction_bootstrap_se"):
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
            if not np.isfinite(values).all() or np.any(values < 0.0):
                raise ControlArtifactError(f"frozen reliability {column} values are invalid")

    for stratum, stratum_records in selected_by_stratum.items():
        group = frame.loc[frame["stratum"].astype(str) == stratum]
        if set(group["feature"].astype(str)) != expected_features:
            raise ControlArtifactError(
                f"frozen reliability feature coverage is incomplete for {stratum}"
            )
        ordered_ids = sorted(record.run_id for record in stratum_records)
        expected_lineage = {
            "source_run_ids_hash": hashlib.sha256(
                "\n".join(ordered_ids).encode("utf-8")
            ).hexdigest(),
            "source_config_hashes_hash": hashlib.sha256(
                "\n".join(sorted(record.config_hash for record in stratum_records)).encode("utf-8")
            ).hexdigest(),
            "source_code_shas_hash": hashlib.sha256(
                "\n".join(sorted(record.code_sha for record in stratum_records)).encode("utf-8")
            ).hexdigest(),
            "derived_seeds_json": canonical_json(
                {
                    run_id: derive_seed(
                        settings.profiles.master_seed,
                        run_id,
                        "feature-direction-bootstrap",
                    )
                    for run_id in ordered_ids
                }
            ),
        }
        for column, expected_lineage_value in expected_lineage.items():
            if set(group[column].astype(str)) != {expected_lineage_value}:
                raise ControlArtifactError(
                    f"frozen reliability {column} does not match sources for {stratum}"
                )

    # Recompute in memory only.  This binds the frozen ICC values to the
    # current, lineage-validated profile contents without changing the exact
    # Parquet bytes whose digest T15 commits.
    recomputed = build_reliability_table(
        records,
        settings,
        spec=spec,
        control_code_sha=next(iter(control_code_shas)),
    )
    observed = frame.sort_values(["stratum", "feature"], kind="stable").reset_index(drop=True)
    expected = recomputed.sort_values(["stratum", "feature"], kind="stable").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            observed.loc[:, expected.columns],
            expected,
            check_dtype=False,
            check_exact=True,
        )
    except (AssertionError, KeyError) as error:
        raise ControlArtifactError(
            "frozen reliability values no longer match their source profiles"
        ) from error
    return frame


def _power_report_path(settings: ControlSettings) -> Path:
    return settings.outputs.reliability.with_name("power_report.md")


def _power_report_state(settings: ControlSettings) -> Literal["absent", "provisional", "final"]:
    """Classify the canonical T15 report without weakening malformed-state handling."""

    report = _reject_lockbox(_power_report_path(settings))
    if not report.is_file():
        return "absent"
    try:
        lineage = parse_power_report_lineage(report.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ControlArtifactError(
            f"canonical T15 report is legacy or unreadable: {report}; verify that it is not "
            "the committed FINAL report, then archive it outside the canonical path before "
            "running --reliability-only"
        ) from error
    if lineage.status == "FINAL" and lineage.reliability_mode == "measured_artifact":
        return "final"
    if lineage.status == "PROVISIONAL" and lineage.reliability_mode == "explicit_value":
        return "provisional"
    raise ControlArtifactError(
        f"canonical T15 report has an unsupported {lineage.status}/"
        f"{lineage.reliability_mode} state: {report}; verify and archive it outside the "
        "canonical path before running --reliability-only"
    )


def _require_final_reliability_evidence(settings: ControlSettings) -> PowerReportLineage:
    """Require the exact frozen ICC bytes committed by the FINAL T15 report."""

    report = _reject_lockbox(_power_report_path(settings))
    try:
        lineage = validate_final_power_report(
            report,
            repository=Path.cwd(),
            reliability_path=settings.outputs.reliability,
        )
        evidence = load_reliability_evidence(settings.outputs.reliability)
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        raise ControlArtifactError(
            f"T17 requires a FINAL T15 report matching frozen reliability bytes: {error}"
        ) from error
    if evidence.artifact_sha256 != lineage.reliability_artifact_sha256:
        raise ControlArtifactError(
            "FINAL T15 reliability artifact SHA does not match recomputed evidence"
        )
    if evidence.lineage_sha256 != lineage.reliability_lineage_sha256:
        raise ControlArtifactError(
            "FINAL T15 reliability lineage SHA does not match recomputed evidence"
        )
    if dict(evidence.by_stratum) != lineage.reliability_by_stratum:
        raise ControlArtifactError(
            "FINAL T15 reliability-by-stratum values do not match recomputed evidence"
        )
    return lineage


def _load_checkpoint(model: nn.Module, path: Path) -> None:
    _reject_lockbox(path)
    if not path.is_file():
        raise ControlArtifactError(f"checkpoint is missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state: Mapping[str, Any] | None = None
    if isinstance(payload, Mapping):
        for key in ("model_state_dict", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                state = candidate
                break
        if state is None:
            state = payload
    if state is None:
        raise ControlArtifactError(f"checkpoint {path} lacks a state mapping")
    model.load_state_dict(state)


def _device(value: str) -> torch.device:
    normalized = value.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            normalized = "cuda"
        elif torch.backends.mps.is_available():
            normalized = "mps"
        else:
            normalized = "cpu"
    return torch.device(normalized)


class ControlOrchestrator:
    """Materialize all T17 controls from a completed pilot population."""

    # ESC-004 D9.3: the process capture each ledger event references (set by run_controls).
    environment: ProducerEnvironment | None = None

    def __init__(
        self,
        settings: ControlSettings,
        *,
        control_code_sha: str,
        environment: ProducerEnvironment | None = None,
    ) -> None:
        if not control_code_sha:
            raise ValueError("control_code_sha must be non-empty")
        self.settings = settings
        self.control_code_sha = control_code_sha
        self.environment = environment
        self.registry = RunRegistry(settings.registry_path)
        manifest_records, exclusions = _validated_pilot_manifest(settings, self.registry)
        self.pilot_run_ids = [record.run_id for record in manifest_records]
        self.records = [record for record in manifest_records if record.run_id not in exclusions]
        self.canonical = canonical_records(self.records)
        self.spec = load_feature_spec(settings.feature_spec_path)
        self._features: dict[str, dict[str, Any]] = {}
        self._dataset: Any | None = None

    def _dataset_for(self, record: RunRecord) -> Any:
        if self._dataset is None:
            dataset = dict(record.config["dataset"])
            self._dataset = load_training_pool(
                str(dataset["name"]), str(dataset["root"]), download=False
            )
        return self._dataset

    def run_reliability_only(self) -> Path:
        """Publish the outcome-blind ICC plug-in required before T15."""

        reliability_path = self.settings.outputs.reliability
        lock_path = reliability_path.with_suffix(reliability_path.suffix + ".lock")
        with _exclusive_artifact_lock(lock_path):
            report_state = _power_report_state(self.settings)
            if report_state == "final":
                # Once T15 exists, missing bytes must be restored from backup;
                # they must never be silently regenerated.
                _require_final_reliability_evidence(self.settings)
            if reliability_path.is_file():
                _load_frozen_reliability_table(
                    self.canonical,
                    self.settings,
                    spec=self.spec,
                )
                return reliability_path
            reliability = build_reliability_table(
                self.canonical,
                self.settings,
                spec=self.spec,
                control_code_sha=self.control_code_sha,
            )
            _atomic_write_parquet(reliability, reliability_path)
            _load_frozen_reliability_table(
                self.canonical,
                self.settings,
                spec=self.spec,
            )
            return reliability_path

    def register_random_labels(self) -> list[RunRecord]:
        """Write the plan and atomically register its eight pending runs."""

        plan = build_random_label_plan(self.canonical, self.settings)
        _atomic_write_json(plan, self.settings.outputs.random_label_plan)
        return register_random_label_records(
            plan,
            self.registry,
            code_sha=self.control_code_sha,
            master_seed=self.settings.profiles.master_seed,
        )

    def _source_profile(self, record: RunRecord) -> pd.DataFrame:
        return pd.read_parquet(_profile_path(record, self.settings.profile_dir))

    def _source_features(self, record: RunRecord) -> dict[str, Any]:
        if record.run_id not in self._features:
            features = dict(
                extract_features_frame(
                    self._source_profile(record), self.spec, stratum=record.stratum
                )
            )
            _require_feature_lineage(record, features)
            self._features[record.run_id] = features
        return self._features[record.run_id]

    def _model(self, record: RunRecord, checkpoint: Path | None = None) -> nn.Module:
        model = build_run_model(record)
        source = checkpoint or Path(record.artifact_paths.get("checkpoint", ""))
        _load_checkpoint(model, source)
        return model.eval()

    def _variant_profile(
        self,
        source: RunRecord,
        model: nn.Module,
        train_eval: FixedBatch,
        probe: FixedBatch,
        *,
        control_type: str,
        attack: str,
        seed: int,
        seed_purpose: str,
    ) -> tuple[str, dict[str, Any]]:
        payload = {
            "experiment": "pilot_controls",
            "source_run_id": source.run_id,
            "control_type": control_type,
            "attack": attack,
            "features_spec_hash": self.spec.spec_hash,
            "families": self.settings.profiles.families,
            "n_directions": self.settings.profiles.n_directions,
        }
        control_id = make_run_id(payload, seed, self.control_code_sha)
        path = self.settings.profile_dir / "controls" / f"raw_{control_id}.parquet"
        profile_config = ProfileConfig(
            model=model.to(_device(self.settings.profiles.device)),
            train_eval=train_eval,
            probe=probe,
            loss_spec=LossSpec(
                name=str(source.config.get("loss", "cross_entropy")),
                label_smoothing=float(source.config["label_smoothing"]),
            ),
            output_path=path,
            families=self.settings.profiles.families,
            n_directions=self.settings.profiles.n_directions,
            replicate_ids=(0,),
            master_seed=self.settings.profiles.master_seed,
            n_bootstrap=self.settings.profiles.n_bootstrap,
            write_every=self.settings.profiles.write_every,
            config_hash=config_hash(payload),
            code_sha=self.control_code_sha,
            device=_device(self.settings.profiles.device),
            resume=True,
        )
        before = _parquet_rows(path)
        started = time.perf_counter()
        status = "failed"
        error_text: str | None = None
        try:
            build_profile(control_id, profile_config)
            status = "done"
        except BaseException as error:
            error_text = f"{type(error).__name__}: {error}"
            raise
        finally:
            elapsed = time.perf_counter() - started
            after = _parquet_rows(path)
            _append_runtime_jsonl(
                self.settings.control_runtime_ledger,
                {
                    "source_run_id": source.run_id,
                    "control_run_id": control_id,
                    "control_type": control_type,
                    "attack": attack,
                    "phase": "t17_control_profile",
                    "families": list(self.settings.profiles.families),
                    "replicate_ids": [0],
                    "elapsed_seconds": elapsed,
                    "accelerator_hours": elapsed / 3_600.0,
                    "rows_before": before,
                    "rows_after": after,
                    "rows_added": max(0, after - before),
                    "status": status,
                    "error": error_text,
                    "profile_path": str(path),
                    "config_hash": source.config_hash,
                    "code_sha": source.code_sha,
                    "control_config_hash": profile_config.config_hash,
                    "control_code_sha": self.control_code_sha,
                    "master_seed": self.settings.profiles.master_seed,
                    "seed": seed,
                    "seed_purpose": seed_purpose,
                    **event_numeric_fields(self.environment),
                },
            )
            self.registry.add_gpu_hours(source.run_id, elapsed / 3_600.0)
            enforce_pilot_budget(
                self.registry,
                self.pilot_run_ids,
                {"budget": self.settings.budget.model_dump(mode="python")},
            )
        return control_id, dict(
            extract_features_frame(pd.read_parquet(path), self.spec, stratum=source.stratum)
        )

    def _shuffle_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for target, donor in deterministic_within_cell_shuffle(
            self.canonical, self.settings.profiles.master_seed
        ):
            shuffle_seed = derive_seed(
                self.settings.profiles.master_seed,
                target.cell_id,
                "signature-shuffle",
            )
            rows.extend(
                feature_drift_rows(
                    self._source_features(target),
                    self._source_features(donor),
                    source=target,
                    control_run_id=donor.run_id,
                    control_type="signature_shuffle",
                    attack="within_cell_derangement",
                    floor=self.settings.drift.relative_floor,
                    control_config_hash=donor.config_hash,
                    control_code_sha=donor.code_sha,
                    seed=shuffle_seed,
                    seed_purpose="signature-shuffle",
                    n_directions=self.settings.profiles.n_directions,
                )
            )
        return rows

    def _probe_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for record in stratified_select(self.canonical, self.settings.selection.probe_models):
            data = reconstruct_run_data(
                record,
                dataset=self._dataset_for(record),
                root=dict(record.config["dataset"])["root"],
            )
            model = self._model(record)
            random_seed = derive_seed(
                self.settings.profiles.master_seed, record.run_id, "random-probe"
            )
            pixel_seed = derive_seed(
                self.settings.profiles.master_seed, record.run_id, "pixel-permutation"
            )
            controls = {
                "random_probe": (
                    random_probe(data["probe"], seed=random_seed),
                    random_seed,
                    "random-probe",
                ),
                "pixel_destroyed_probe": (
                    pixel_destroyed_probe(data["probe"], seed=pixel_seed),
                    pixel_seed,
                    "pixel-permutation",
                ),
            }
            for attack, (probe, data_seed, data_purpose) in controls.items():
                seed_purpose = f"{attack}-profile"
                seed = derive_seed(
                    self.settings.profiles.master_seed,
                    record.run_id,
                    seed_purpose,
                )
                control_id, features = self._variant_profile(
                    record,
                    model,
                    data["train_eval"],
                    probe,
                    control_type="probe_control",
                    attack=attack,
                    seed=seed,
                    seed_purpose=seed_purpose,
                )
                rows.extend(
                    feature_drift_rows(
                        self._source_features(record),
                        features,
                        source=record,
                        control_run_id=control_id,
                        control_type="probe_control",
                        attack=attack,
                        floor=self.settings.drift.relative_floor,
                        control_config_hash=str(features["config_hash"]),
                        control_code_sha=self.control_code_sha,
                        seed=seed,
                        seed_purpose=seed_purpose,
                        n_directions=self.settings.profiles.n_directions,
                        master_seed=self.settings.profiles.master_seed,
                        data_seed=data_seed,
                        data_seed_purpose=data_purpose,
                    )
                )
        return rows

    def _logit_drift(self, original: nn.Module, transformed: nn.Module, probe: FixedBatch) -> float:
        if not isinstance(probe.inputs, Tensor):
            raise TypeError("symmetry validation requires tensor probe inputs")
        device = _device(self.settings.profiles.device)
        sample = probe.inputs[: min(len(probe), 256)].to(device)
        original.to(device).eval()
        transformed.to(device).eval()
        with torch.no_grad():
            left = original(sample).detach().to("cpu", dtype=torch.float64)
            right = transformed(sample).detach().to("cpu", dtype=torch.float64)
        return float((left - right).abs().max())

    def _symmetry_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for record in stratified_select_per_stratum(
            self.canonical, self.settings.selection.symmetry_models_per_stratum
        ):
            data = reconstruct_run_data(
                record,
                dataset=self._dataset_for(record),
                root=dict(record.config["dataset"])["root"],
            )
            original = self._model(record)
            permutation_seed = derive_seed(
                self.settings.profiles.master_seed,
                record.run_id,
                "neuron-permutation",
            )
            attacks: list[tuple[str, str, nn.Module, int]] = [
                (
                    "neuron_permutation",
                    "neuron-permutation",
                    permute_neurons(original, seed=permutation_seed),
                    permutation_seed,
                )
            ]
            attacks.extend(
                (
                    f"relu_rescale_alpha_{format(alpha, 'g').replace('.', 'p')}",
                    f"relu-rescale-{alpha:g}",
                    relu_rescale(original, alpha),
                    derive_seed(
                        self.settings.profiles.master_seed,
                        record.run_id,
                        f"relu-rescale-{alpha:g}",
                    ),
                )
                for alpha in self.settings.symmetry.relu_alphas
            )
            for attack, seed_purpose, transformed, seed in attacks:
                logit_drift = self._logit_drift(original, transformed, data["probe"])
                if logit_drift > self.settings.symmetry.max_logit_drift:
                    raise ControlArtifactError(
                        f"exact symmetry {attack} drifted logits by {logit_drift:.6g} "
                        f"for {record.run_id}"
                    )
                control_id, features = self._variant_profile(
                    record,
                    transformed,
                    data["train_eval"],
                    data["probe"],
                    control_type="exact_symmetry",
                    attack=attack,
                    seed=seed,
                    seed_purpose=seed_purpose,
                )
                rows.extend(
                    feature_drift_rows(
                        self._source_features(record),
                        features,
                        source=record,
                        control_run_id=control_id,
                        control_type="exact_symmetry",
                        attack=attack,
                        floor=self.settings.drift.relative_floor,
                        control_config_hash=str(features["config_hash"]),
                        control_code_sha=self.control_code_sha,
                        seed=seed,
                        seed_purpose=seed_purpose,
                        n_directions=self.settings.profiles.n_directions,
                        master_seed=self.settings.profiles.master_seed,
                        function_logit_max_abs_drift=logit_drift,
                    )
                )
        return rows

    def _nonconverged_rows(self) -> list[dict[str, Any]]:
        candidates = [
            record
            for record in self.canonical
            if Path(record.artifact_paths.get("checkpoint_10pct", "")).is_file()
        ]
        expected = self.settings.selection.nonconverged_models
        if len(candidates) != expected:
            raise ControlArtifactError(
                f"expected exactly {expected} epoch004 checkpoints, found {len(candidates)}"
            )
        rows: list[dict[str, Any]] = []
        for record in sorted(candidates, key=lambda item: (item.cell_id, item.seed, item.run_id)):
            data = reconstruct_run_data(
                record,
                dataset=self._dataset_for(record),
                root=dict(record.config["dataset"])["root"],
            )
            checkpoint = Path(record.artifact_paths["checkpoint_10pct"])
            model = self._model(record, checkpoint)
            seed = derive_seed(
                self.settings.profiles.master_seed, record.run_id, "nonconverged-profile"
            )
            control_id, features = self._variant_profile(
                record,
                model,
                data["train_eval"],
                data["probe"],
                control_type="nonconverged_checkpoint",
                attack="epoch004_of_040",
                seed=seed,
                seed_purpose="nonconverged-profile",
            )
            rows.extend(
                feature_drift_rows(
                    self._source_features(record),
                    features,
                    source=record,
                    control_run_id=control_id,
                    control_type="nonconverged_checkpoint",
                    attack="epoch004_of_040",
                    floor=self.settings.drift.relative_floor,
                    control_config_hash=str(features["config_hash"]),
                    control_code_sha=self.control_code_sha,
                    seed=seed,
                    seed_purpose="nonconverged-profile",
                    n_directions=self.settings.profiles.n_directions,
                    master_seed=self.settings.profiles.master_seed,
                )
            )
        return rows

    def _random_label_rows(
        self, plan: Mapping[str, Any], controls: Sequence[RunRecord]
    ) -> list[dict[str, Any]]:
        sources = {record.run_id: record for record in self.canonical}
        rows: list[dict[str, Any]] = []
        for controlled_record in controls:
            source_id = str(controlled_record.config["control_source_run_id"])
            source = sources[source_id]
            seed = controlled_record.derived_seeds["random_labels"]
            rows.extend(
                feature_drift_rows(
                    self._source_features(source),
                    self._source_features(controlled_record),
                    source=source,
                    control_run_id=controlled_record.run_id,
                    control_type="random_labels",
                    attack=str(plan["protocol"]),
                    floor=self.settings.drift.relative_floor,
                    control_config_hash=controlled_record.config_hash,
                    control_code_sha=controlled_record.code_sha,
                    seed=seed,
                    seed_purpose="random_labels",
                    n_directions=self.settings.profiles.n_directions,
                    master_seed=self.settings.profiles.master_seed,
                )
            )
        return rows

    def _b0_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for record in self.records:
            for field in self.settings.b0.fields:
                if field == "augmentation":
                    value: Any = record.config.get(field, "none")
                elif field == "dataset":
                    dataset = record.config.get(field)
                    value = dataset.get("name") if isinstance(dataset, Mapping) else dataset
                else:
                    if field not in record.config:
                        raise ControlArtifactError(
                            f"B0 field {field} is missing for {record.run_id}"
                        )
                    value = record.config[field]
                rows.append(
                    {
                        "controls_schema_version": CONTROLS_SCHEMA_VERSION,
                        "controls_complete": True,
                        "scope": "DEV",
                        "control_type": "b0_predictor",
                        "attack": "frozen_hyperparameter",
                        "run_id": record.run_id,
                        "replicate_id": 0,
                        "source_run_id": record.run_id,
                        "control_run_id": record.run_id,
                        "cell_id": record.cell_id,
                        "stratum": record.stratum,
                        "family": "B0",
                        "feature_group": "b0",
                        "feature": f"b0_{field}",
                        "is_top_feature": False,
                        "value_json": canonical_json(value),
                        "config_hash": record.config_hash,
                        "code_sha": record.code_sha,
                    }
                )
        return rows

    def _profile_runtime_events(self) -> dict[str, list[dict[str, Any]]]:
        path = _reject_lockbox(self.settings.profile_runtime_ledger)
        if not path.is_file():
            raise ControlArtifactError(f"profile runtime ledger is missing: {path}")
        result: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ControlArtifactError(
                    f"invalid profile runtime JSON at line {line_number}"
                ) from error
            if not isinstance(payload, Mapping):
                raise ControlArtifactError(f"runtime line {line_number} is not a mapping")
            required = {"run_id", "elapsed_seconds", "rows_before", "rows_after", "rows_added"}
            missing = sorted(required - set(payload))
            if missing:
                raise ControlArtifactError(f"runtime line {line_number} lacks fields {missing}")
            event = dict(payload)
            elapsed = float(event["elapsed_seconds"])
            rows_added = int(event["rows_added"])
            if not math.isfinite(elapsed) or elapsed < 0.0 or rows_added < 0:
                raise ControlArtifactError(f"invalid runtime values at line {line_number}")
            result[str(event["run_id"])].append(event)
        return result

    def _canonical_profile_seconds(
        self, record: RunRecord, events: Sequence[Mapping[str, Any]]
    ) -> float:
        return canonical_profile_seconds(
            events,
            run_id=record.run_id,
            n_directions=self.settings.profiles.n_directions,
        )

    def _training_seconds(self, record: RunRecord) -> tuple[float, str]:
        runtime_path = record.artifact_paths.get("runtime")
        if runtime_path:
            path = _reject_lockbox(runtime_path)
            if path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, Mapping):
                    raise ControlArtifactError(f"training runtime {path} is not a mapping")
                for field, expected in (
                    ("run_id", record.run_id),
                    ("config_hash", record.config_hash),
                    ("code_sha", record.code_sha),
                ):
                    if str(payload.get(field, "")) != expected:
                        raise ControlArtifactError(
                            f"training runtime {field} mismatch for {record.run_id}"
                        )
                seconds = float(payload.get("training_seconds", float("nan")))
                if math.isfinite(seconds) and seconds > 0.0:
                    return seconds, "training_runtime_json"
        fallback = record.gpu_hours * 3_600.0
        if not math.isfinite(fallback) or fallback <= 0.0:
            raise ControlArtifactError(f"run {record.run_id} has no measured training duration")
        return fallback, "registry_gpu_hours_fallback"

    def profile_cost_rows(self) -> pd.DataFrame:
        """G6-piloto inputs per pilot run (outcome-blind; also used by the GNG-1 preflight)."""

        return pd.DataFrame.from_records(self._cost_rows())

    def _cost_rows(self) -> list[dict[str, Any]]:
        events = self._profile_runtime_events()
        rows: list[dict[str, Any]] = []
        for record in self.records:
            profile_seconds = self._canonical_profile_seconds(record, events.get(record.run_id, ()))
            training_seconds, denominator = self._training_seconds(record)
            ratio = profile_seconds / training_seconds
            rows.append(
                {
                    "controls_schema_version": CONTROLS_SCHEMA_VERSION,
                    "controls_complete": True,
                    "scope": "DEV",
                    "control_type": "profile_cost",
                    "attack": "canonical_A_B_replicate0",
                    "run_id": record.run_id,
                    "replicate_id": 0,
                    "source_run_id": record.run_id,
                    "control_run_id": record.run_id,
                    "cell_id": record.cell_id,
                    "stratum": record.stratum,
                    "family": "COST",
                    "feature_group": "cost",
                    "feature": "profile_training_cost_ratio",
                    "is_top_feature": False,
                    "profile_seconds": profile_seconds,
                    # ESC-004 D1.1: until ledgers separate families, family B is the B share
                    # of the canonical_ab rows (512/1024) of the measured A+B time.
                    "profile_seconds_family_b": profile_seconds * FAMILY_B_ROW_FRACTION,
                    "family_b_seconds_source": "half_of_canonical_ab_rows",
                    "n_train": float(record.config.get("n_train", float("nan"))),
                    "training_seconds": training_seconds,
                    "profile_training_cost_ratio": ratio,
                    "cost_denominator_source": denominator,
                    "config_hash": record.config_hash,
                    "code_sha": record.code_sha,
                }
            )
        return rows

    def _render_report(
        self,
        controls: pd.DataFrame,
        reliability: pd.DataFrame,
        plan: Mapping[str, Any],
    ) -> str:
        counts = controls.groupby("control_type", sort=True).size().to_dict()
        symmetry = controls.loc[
            (controls["control_type"] == "exact_symmetry") & (controls["family"] == "B")
        ]
        top = symmetry.loc[symmetry["is_top_feature"].astype(bool)]
        logit = pd.to_numeric(symmetry["function_logit_max_abs_drift"], errors="coerce").dropna()
        icc = reliability["icc"].to_numpy(dtype=np.float64)
        ratios = pd.to_numeric(controls["profile_training_cost_ratio"], errors="coerce").dropna()
        fallbacks = int(
            (
                controls.loc[controls["control_type"] == "profile_cost", "cost_denominator_source"]
                == "registry_gpu_hours_fallback"
            ).sum()
        )
        return f"""# Pilot negative controls and reliability (T17)

Status: **COMPLETE**, schema `{CONTROLS_SCHEMA_VERSION}`, scope **DEV only**.
No LOCKBOX path or outcome-selected feature ranking was read.

## Frozen population and lineage

- Pilot runs: {len(self.records)} total; {len(self.canonical)} canonical.
- Random-label control plan: `{plan["control_plan_id"]}`; real trained runs:
  {self.settings.selection.random_label_cells}.
- Profile lineage uses `config_hash`, training `code_sha`, control `control_code_sha`,
  and source/control profile hashes.
- Relative drift is `|control-original| / max(|control|, |original|,
  {self.settings.drift.relative_floor:g})`.
- Top-feature marker is outcome-blind and restricted to the preregistered P2 endpoints:
  the named quantile-form SI/PD at the stratum's sigma_mid (ESC-004 D3).

## Control coverage

| Control | Long rows |
|---|---:|
{os.linesep.join(f"| {name} | {int(value)} |" for name, value in counts.items())}

- Signature shuffle is a deterministic derangement inside each HP cell.
- Probe controls use iid Uniform[0,1] inputs and a shared per-run pixel permutation.
- Exact symmetries cover {self.settings.selection.symmetry_models_per_stratum} models
  per stratum, neuron permutation, and ReLU alphas 0.5/2/10.
- Maximum exact-symmetry logit drift: {float(logit.max()):.6g}
  (limit {self.settings.symmetry.max_logit_drift:g}).
- Median family-B top-feature relative drift:
  {float(top["relative_drift"].median()):.6g} across {len(top)} rows.
- Nonconverged controls use exactly
  {self.settings.selection.nonconverged_models} epoch004 checkpoints.
- B0 hooks contain: {", ".join(self.settings.b0.fields)}.

## Reliability

- Models: {self.settings.selection.reliability_models_per_stratum} per stratum.
- Independent direction banks: 0, 1, 2; n_delta={self.settings.profiles.n_directions}.
- ICC estimator: ICC(2,1), absolute agreement, per stratum x FEATURES_V1.
- Median ICC: {float(np.median(icc)):.6g}; proportion ICC >= 0.8: {float(np.mean(icc >= 0.8)):.6g}.
- Direction bootstrap: {self.settings.reliability.n_bootstrap} resamples over common
  delta indices; feature SE summaries are stored in `reliability.parquet`.

## Measured cost hook (G6)

- Canonical A/B replicate-0 profile time is summed from positive-row append attempts
  only; no-op attempts are excluded.
- Training denominator prefers per-run `training_seconds`; registry accelerator time
  is an explicit fallback for {fallbacks} runs.
- Ratios: n={len(ratios)}, median={float(ratios.median()):.6g}, max={float(ratios.max()):.6g}.
- C/Fisher and ICC replica time is excluded; mixed timing attempts are rejected instead of prorated.

## Integrity boundary

All eight random-label rows require DONE registry records plus real checkpoints,
DEV outcomes, and profiles. Missing artifacts stop materialization; placeholders
and fabricated measurements are forbidden.
"""

    def planned_control_profiles(self) -> int:
        """Control profiles T17 builds: probes x 2, symmetry x (1 + alphas), non-converged."""

        strata = {record.stratum for record in self.canonical}
        return (
            self.settings.selection.probe_models * 2
            + self.settings.selection.symmetry_models_per_stratum
            * len(strata)
            * (1 + len(self.settings.symmetry.relu_alphas))
            + self.settings.selection.nonconverged_models
        )

    def _completed_control_profiles(self) -> int:
        ledger = self.settings.control_runtime_ledger
        if not ledger.is_file():
            return 0
        done: set[str] = set()
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("status") == "done":
                done.add(str(event.get("control_run_id", "")))
        return len(done)

    def preflight_budget(self) -> BudgetProjection:
        """Phase C0 before any control GPU work (fails closed above the cap)."""

        strata_by_run = {record.run_id: record.stratum for record in self.canonical}
        events = [
            event for run_events in self._profile_runtime_events().values() for event in run_events
        ]
        medians = median_canonical_profile_seconds(events, strata_by_run)
        random_records = [
            record
            for record in self.registry.records()
            if str(record.config.get("population_role", "")) == "random_labels"
        ]
        pending_random = sum(record.status != RunStatus.DONE for record in random_records)
        canonical_hours = [record.gpu_hours for record in self.canonical if record.gpu_hours > 0]
        random_seconds = float(np.median(canonical_hours)) * 3_600.0 if canonical_hours else 0.0
        baselines_done, first_baseline_seconds = baseline_ledger_progress()
        pending_baselines = sum(record.run_id not in baselines_done for record in self.canonical)
        projection = project_pilot_budget(
            self.registry,
            self.pilot_run_ids,
            {"budget": self.settings.budget.model_dump(mode="python")},
            median_profile_seconds=medians,
            pending_profiles=max(
                0, self.planned_control_profiles() - self._completed_control_profiles()
            ),
            pending_random_label_runs=pending_random,
            random_label_seconds_per_run=random_seconds,
            pending_baseline_runs=pending_baselines,
            baseline_seconds_per_run=first_baseline_seconds or DEFAULT_BASELINE_SECONDS_PER_RUN,
        )
        return require_budget_projection(projection)

    def run(self) -> tuple[Path, Path, Path]:
        """Execute every T17 component and atomically publish complete outputs."""

        initial_t15_lineage = _require_final_reliability_evidence(self.settings)
        plan = build_random_label_plan(self.canonical, self.settings)
        _atomic_write_json(plan, self.settings.outputs.random_label_plan)
        random_controls = require_random_label_records(plan, self.settings, self.registry)

        # T15 already committed the reliability file's exact digest to its FINAL
        # report.  Validate and reuse that immutable evidence; T17 may run from a
        # newer code SHA but must never restamp or rewrite the pre-T15 artifact.
        for record in self.records:
            self._source_features(record)
        reliability = _load_frozen_reliability_table(
            self.canonical,
            self.settings,
            spec=self.spec,
        )

        # Phase C0: every check above is CPU-only; nothing below may start GPU work
        # unless the projected pilot budget stays within the cap.
        self.preflight_budget()
        rows: list[dict[str, Any]] = []
        rows.extend(self._shuffle_rows())
        rows.extend(self._probe_rows())
        rows.extend(self._symmetry_rows())
        rows.extend(self._nonconverged_rows())
        rows.extend(self._random_label_rows(plan, random_controls))
        rows.extend(self._b0_rows())
        rows.extend(self._cost_rows())
        controls = pd.DataFrame.from_records(rows)
        if controls.empty:
            raise RuntimeError("T17 produced no control rows")
        required = {
            "controls_schema_version",
            "controls_complete",
            "scope",
            "control_type",
            "run_id",
            "replicate_id",
            "family",
            "feature",
            "config_hash",
            "code_sha",
        }
        missing = sorted(required - set(controls))
        if missing:
            raise RuntimeError(f"controls table lacks columns: {missing}")
        if set(controls["controls_complete"].astype(bool)) != {True}:
            raise RuntimeError("controls table contains an incomplete row")
        controls = controls.sort_values(
            ["control_type", "run_id", "control_run_id", "attack", "feature"],
            kind="stable",
        ).reset_index(drop=True)
        controls["controls_table_hash"] = _frame_hash(
            controls.drop(columns=["controls_table_hash"], errors="ignore")
        )
        report = self._render_report(controls, reliability, plan)
        reliability_path = self.settings.outputs.reliability
        lock_path = reliability_path.with_suffix(reliability_path.suffix + ".lock")
        with _exclusive_artifact_lock(lock_path):
            final_t15_lineage = _require_final_reliability_evidence(self.settings)
            if final_t15_lineage != initial_t15_lineage:
                raise ControlArtifactError("FINAL T15 evidence changed while T17 was running")
            _atomic_write_parquet(controls, self.settings.outputs.controls)
            _atomic_write_text(report, self.settings.outputs.report)
        return (
            self.settings.outputs.controls,
            self.settings.outputs.reliability,
            self.settings.outputs.report,
        )


__all__ = [
    "CONTROLS_SCHEMA_VERSION",
    "PRIMARY_TOP_FEATURES",
    "RANDOM_LABEL_PLAN_VERSION",
    "RANDOM_LABEL_SEED_PURPOSES",
    "ControlArtifactError",
    "ControlOrchestrator",
    "ControlSettings",
    "RandomLabelControlsMissing",
    "build_random_label_plan",
    "build_reliability_table",
    "canonical_constant_features",
    "canonical_profile_seconds",
    "canonical_records",
    "deterministic_within_cell_shuffle",
    "eligible_training_code_sha",
    "feature_bootstrap_standard_errors",
    "feature_drift_rows",
    "load_control_settings",
    "load_pilot_records",
    "pixel_destroyed_probe",
    "profile_path",
    "random_probe",
    "register_random_label_records",
    "reliability_sources",
    "require_random_label_records",
    "stratified_select",
    "stratified_select_per_stratum",
    "validate_random_label_artifacts",
    "validate_random_label_checkpoint",
]
