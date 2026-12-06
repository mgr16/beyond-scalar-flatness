#!/usr/bin/env python3
"""Resume-safe CLI for multiscale profile construction."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import inspect
import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.experiments.budget import enforce_pilot_budget  # noqa: E402
from src.experiments.exclusions import (  # noqa: E402
    FROZEN_PILOT_RUN_COUNT,
    load_pilot_exclusions,
)
from src.loss_profiles.profile_builder import ProfileConfig, build_profile  # noqa: E402
from src.utils.environment import (  # noqa: E402
    DEFAULT_CAPTURE_DIR,
    event_numeric_fields,
    prepare_producer_environment,
)
from src.utils.provenance import require_training_code_sha  # noqa: E402
from src.utils.registry import RunRegistry, RunStatus  # noqa: E402

DEFAULT_PILOT_EXCLUSIONS = Path("artifacts/registry/pilot_exclusions.json")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build missing long-form perturbation profile rows."
    )
    parser.add_argument("--experiment", help="experiment name or YAML path")
    parser.add_argument("--config", type=Path, help="explicit YAML configuration")
    parser.add_argument(
        "--factory",
        help="dotted callable (module:function) returning ProfileConfig/runtime mapping",
    )
    parser.add_argument("--run-id", action="append", dest="run_ids")
    parser.add_argument("--families", help="comma-separated subset, e.g. A,B")
    parser.add_argument("--n-directions", type=int)
    parser.add_argument("--replicate-id", action="append", type=int, dest="replicate_ids")
    parser.add_argument(
        "--replicates",
        help="ICC selection NxM: N banks for M runs per registry stratum (e.g. 3x30)",
    )
    parser.add_argument(
        "--precond-subset",
        type=int,
        default=0,
        help="also evaluate family C for the first N runs",
    )
    parser.add_argument("--output", help="Parquet path; may contain {run_id}")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="compute only missing idempotence keys (default: true)",
    )
    parser.add_argument(
        "--runtime-log",
        type=Path,
        default=Path("artifacts/metrics/profile_runtime.jsonl"),
        help="append-only timing ledger used by cost gate G6",
    )
    parser.add_argument(
        "--environment-dir",
        type=Path,
        default=DEFAULT_CAPTURE_DIR,
        help="per-process environment captures referenced by the ledger (ESC-004 D9.3)",
    )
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
    raise FileNotFoundError(
        f"cannot find experiment {value!r}; checked "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, Mapping):
        raise TypeError(f"configuration {path} must contain a mapping")
    return dict(value)


def _load_callable(reference: str) -> Callable[..., Any]:
    module_name, separator, attribute = reference.partition(":")
    if not separator:
        module_name, separator, attribute = reference.rpartition(".")
    if not module_name or not attribute:
        raise ValueError(f"invalid callable reference {reference!r}")
    value = getattr(importlib.import_module(module_name), attribute)
    if not callable(value):
        raise TypeError(f"{reference!r} does not resolve to a callable")
    return cast(Callable[..., Any], value)


def _discover_run_ids(raw: Mapping[str, Any], explicit: list[str] | None) -> list[str]:
    if explicit:
        return list(dict.fromkeys(explicit))
    configured = raw.get("run_ids")
    if configured:
        if isinstance(configured, str):
            return [configured]
        return list(dict.fromkeys(str(value) for value in configured))
    run_ids_path = raw.get("run_ids_path")
    if run_ids_path:
        path = Path(str(run_ids_path))
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            payload = payload.get("run_ids")
        if not isinstance(payload, list):
            raise TypeError(f"{path} must contain a JSON list or a run_ids list")
        return list(dict.fromkeys(str(value) for value in payload))
    registry_path = raw.get("registry_path")
    if registry_path:
        registry = pd.read_parquet(registry_path)
        if "run_id" not in registry:
            raise ValueError("registry_path has no run_id column")
        if "status" in registry:
            registry = registry.loc[registry["status"].astype(str) == "done"]
        return list(dict.fromkeys(registry["run_id"].astype(str)))
    raise ValueError("no run ids supplied (use --run-id, run_ids, run_ids_path, or registry_path)")


def _exclusions_path(raw: Mapping[str, Any]) -> Path:
    configured = raw.get("pilot_exclusions_path", raw.get("exclusions_path"))
    return DEFAULT_PILOT_EXCLUSIONS if configured is None else Path(str(configured))


def _frozen_pilot_run_ids(raw: Mapping[str, Any]) -> list[str]:
    configured_path = raw.get("run_ids_path")
    if configured_path is None:
        raise ValueError("pilot profiling requires the frozen run_ids_path manifest")
    path = Path(str(configured_path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("run_ids")
    if not isinstance(payload, list):
        raise TypeError(f"{path} must contain a JSON run-id list")
    if len(payload) != FROZEN_PILOT_RUN_COUNT:
        raise ValueError(
            f"pilot run-id manifest must contain exactly {FROZEN_PILOT_RUN_COUNT} IDs, "
            f"found {len(payload)}"
        )
    values: list[str] = []
    for index, value in enumerate(payload):
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError(f"pilot run-id manifest has an invalid ID at position {index}")
        values.append(value)
    if len(values) != len(set(values)):
        raise ValueError("pilot run-id manifest contains duplicate IDs")
    return values


def _resolve_population(
    raw: Mapping[str, Any],
    explicit: list[str] | None,
    registry: RunRegistry,
) -> tuple[list[str], list[str], list[str], set[str]]:
    """Resolve manifest, eligible population, requested queue, and exclusions.

    Pilot population membership is always anchored to ``run_ids_path``.  An
    explicit ``--run-id`` may narrow that population, but can never add or
    revive an excluded/non-DONE record.
    """

    is_pilot = str(raw.get("experiment", "")).lower() == "pilot"
    manifest_run_ids = _frozen_pilot_run_ids(raw) if is_pilot else _discover_run_ids(raw, None)
    excluded_run_ids: set[str] = set()
    if is_pilot:
        excluded_run_ids = set(load_pilot_exclusions(_exclusions_path(raw), registry))
        outside = sorted(excluded_run_ids.difference(manifest_run_ids))
        if outside:
            raise RuntimeError(f"pilot exclusions are absent from run_ids_path: {outside[:5]}")

    eligible_run_ids = [run_id for run_id in manifest_run_ids if run_id not in excluded_run_ids]
    for run_id in eligible_run_ids:
        record = registry.require(run_id)
        if record.status is not RunStatus.DONE:
            raise RuntimeError(f"profile-eligible run {run_id} is {record.status.value}, not done")
        if is_pilot and str(record.config.get("experiment", "")).lower() != "pilot":
            raise RuntimeError(f"profile-eligible run {run_id} is not experiment=pilot")

    if explicit:
        requested = list(dict.fromkeys(explicit))
        unknown = sorted(set(requested).difference(manifest_run_ids))
        if unknown:
            raise ValueError(f"requested run ids are absent from run_ids_path: {unknown[:5]}")
        excluded = sorted(set(requested).intersection(excluded_run_ids))
        if excluded:
            raise RuntimeError(f"requested profile runs are excluded: {excluded[:5]}")
        queue_run_ids = requested
    else:
        queue_run_ids = eligible_run_ids
    if not queue_run_ids:
        raise RuntimeError("profile queue contains no eligible runs")
    return manifest_run_ids, eligible_run_ids, queue_run_ids, excluded_run_ids


def _require_eligible_code_sha(registry: RunRegistry, eligible_run_ids: list[str]) -> str:
    registered_shas = {registry.require(run_id).code_sha for run_id in eligible_run_ids}
    if len(registered_shas) != 1:
        raise RuntimeError("eligible profile population spans more than one registered code SHA")
    return require_training_code_sha(registered_shas.pop())


def _frozen_profile_subsets(
    manifest_run_ids: list[str],
    excluded_run_ids: set[str],
    registry: RunRegistry | None,
    *,
    precond_subset: int,
    replicate_selection: tuple[int, int] | None,
) -> tuple[set[str], set[str]]:
    """Resolve frozen add-on windows on the unfiltered manifest and assert disjointness."""

    precondition_run_ids = set(manifest_run_ids[:precond_subset])
    excluded_precondition = sorted(precondition_run_ids.intersection(excluded_run_ids))
    if excluded_precondition:
        raise RuntimeError(
            f"frozen global precondition subset contains excluded runs: {excluded_precondition[:5]}"
        )

    replicate_run_ids: set[str] = set()
    if replicate_selection is not None:
        if registry is None:
            raise ValueError("--replicates requires registry_path for stratified selection")
        stratum_by_run = {record.run_id: record.stratum for record in registry.records()}
        replicate_run_ids = _stratified_subset(
            manifest_run_ids,
            stratum_by_run,
            per_stratum=replicate_selection[1],
        )
        excluded_replicates = sorted(replicate_run_ids.intersection(excluded_run_ids))
        if excluded_replicates:
            raise RuntimeError(
                "frozen per-stratum replicate subset contains excluded runs: "
                f"{excluded_replicates[:5]}"
            )
    return precondition_run_ids, replicate_run_ids


def _profile_mapping(raw: Mapping[str, Any]) -> dict[str, Any]:
    nested = raw.get("profiles", raw.get("profile", {}))
    result: dict[str, Any] = dict(nested) if isinstance(nested, Mapping) else {}
    valid = {field.name for field in fields(ProfileConfig)}
    for key, value in raw.items():
        if key in valid and key not in result:
            result[key] = value
    # Runtime objects cannot come from YAML; these keys are resolved by factory.
    for key in ("model", "train_eval", "probe", "base_outputs", "runtime_resolver"):
        if isinstance(result.get(key), str):
            result.pop(key)
    return {key: value for key, value in result.items() if key in valid}


def _parse_replicates(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    left, separator, right = value.lower().partition("x")
    if not separator:
        raise ValueError("--replicates must use NxM syntax, e.g. 3x30")
    banks, models = int(left), int(right)
    if banks <= 0 or models <= 0:
        raise ValueError("--replicates values must be positive")
    return banks, models


def _stratified_subset(
    run_ids: list[str],
    stratum_by_run: Mapping[str, str],
    *,
    per_stratum: int,
) -> set[str]:
    """Select the first frozen run IDs within each stratum, preserving queue order."""

    selected: set[str] = set()
    counts: dict[str, int] = {}
    for run_id in run_ids:
        if run_id not in stratum_by_run:
            raise ValueError(f"registry lacks stratum provenance for {run_id}")
        stratum = stratum_by_run[run_id]
        if not stratum:
            raise ValueError(f"registry has an empty stratum for {run_id}")
        count = counts.get(stratum, 0)
        if count < per_stratum:
            selected.add(run_id)
        counts[stratum] = count + 1
    short = {stratum: count for stratum, count in counts.items() if count < per_stratum}
    if short:
        raise ValueError(
            f"replicate selection requires {per_stratum} runs per stratum; available={short}"
        )
    return selected


def _factory_config(
    factory: Callable[..., Any] | None,
    run_id: str,
    raw: Mapping[str, Any],
    defaults: Mapping[str, Any],
) -> ProfileConfig:
    if factory is None:
        return ProfileConfig(**defaults)
    try:
        inspect.signature(factory).bind(run_id, raw)
    except TypeError:
        inspect.signature(factory).bind(run_id)
        resolved = factory(run_id)
    else:
        resolved = factory(run_id, raw)
    if isinstance(resolved, ProfileConfig):
        cfg = resolved
    elif isinstance(resolved, Mapping):
        cfg = ProfileConfig(**{**defaults, **resolved})
    elif isinstance(resolved, tuple) and len(resolved) in {3, 4}:
        runtime = {
            "model": resolved[0],
            "train_eval": resolved[1],
            "probe": resolved[2],
        }
        if len(resolved) == 4:
            runtime["loss_spec"] = resolved[3]
        cfg = ProfileConfig(**{**defaults, **runtime})
    else:
        raise TypeError("profile factory must return ProfileConfig, mapping, or 3/4-tuple")
    return cfg


def _profile_row_count(path: Path) -> int:
    return 0 if not path.is_file() else len(pd.read_parquet(path, columns=["run_id"]))


def _append_runtime(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(record), sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config_path = args.config
    if config_path is None and args.experiment:
        config_path = _experiment_path(args.experiment)
    raw = _load_yaml(config_path)
    registry_path = raw.get("registry_path")
    registry = RunRegistry(str(registry_path)) if registry_path else None
    if str(raw.get("experiment", "")).lower() == "pilot" and registry is None:
        raise ValueError("pilot profiling requires registry_path")
    if registry is not None:
        manifest_run_ids, eligible_run_ids, run_ids, excluded_run_ids = _resolve_population(
            raw,
            args.run_ids,
            registry,
        )
    else:
        run_ids = _discover_run_ids(raw, args.run_ids)
        manifest_run_ids = run_ids
        eligible_run_ids = run_ids
        excluded_run_ids = set()
    defaults = _profile_mapping(raw)
    if args.families:
        defaults["families"] = tuple(
            family.strip().upper() for family in args.families.split(",") if family.strip()
        )
    if args.n_directions is not None:
        defaults["n_directions"] = args.n_directions
    if args.output is not None:
        defaults["output_path"] = args.output
    defaults["resume"] = args.resume
    factory_reference = args.factory or raw.get("profile_factory") or raw.get("runtime_factory")
    factory = _load_callable(str(factory_reference)) if factory_reference else None
    replicate_selection = _parse_replicates(args.replicates)
    precondition_run_ids, replicate_run_ids = _frozen_profile_subsets(
        manifest_run_ids,
        excluded_run_ids,
        registry,
        precond_subset=args.precond_subset,
        replicate_selection=replicate_selection,
    )
    if registry is not None:
        _require_eligible_code_sha(registry, eligible_run_ids)
    # ESC-004 D9.1/D9.3: remaining P1 profiles keep the canonical numeric mode, and every
    # runtime event references this process's environment capture.
    environment = prepare_producer_environment(
        "build_profiles",
        "p1_legacy",
        device=str(defaults.get("device", "auto")),
        directory=args.environment_dir,
    )

    for index, run_id in enumerate(run_ids):
        include_family_c = run_id in precondition_run_ids
        fallback = Path(
            str(defaults.get("output_path", f"artifacts/profiles/raw_{run_id}.parquet")).format(
                run_id=run_id
            )
        )
        path = fallback
        stages: list[tuple[str, tuple[int, ...], bool, tuple[str, ...] | None]] = []
        if args.replicate_ids:
            stages.append(("explicit", tuple(args.replicate_ids), False, None))
        else:
            stages.append(("canonical_ab", (0,), False, None))
            if replicate_selection is not None and run_id in replicate_run_ids:
                extra_replicates = tuple(range(1, replicate_selection[0]))
                if extra_replicates:
                    stages.append(("icc_replicates", extra_replicates, False, None))
        if include_family_c:
            stages.append(("family_c", (0,), True, ("C",)))

        for phase, replicate_ids, needs_fisher, families_override in stages:
            started = time.perf_counter()
            started_at = datetime.now(UTC).isoformat()
            raw_for_run = dict(raw)
            raw_for_run["_profile_context"] = {
                "run_index": index,
                "phase": phase,
                "include_family_c": needs_fisher,
            }
            before = _profile_row_count(path)
            status = "failed"
            error_text: str | None = None
            family_names = families_override or tuple(
                str(value).upper() for value in defaults.get("families", ("A", "B"))
            )
            try:
                cfg = _factory_config(factory, run_id, raw_for_run, defaults)
                updates: dict[str, Any] = {
                    "resume": args.resume,
                    "replicate_ids": replicate_ids,
                }
                if families_override is not None:
                    updates["families"] = families_override
                cfg = replace(cfg, **updates)
                family_names = tuple(
                    str(item if isinstance(item, str) else item.name).upper()
                    for item in cfg.families
                )
                path = cfg.resolved_output_path(run_id)
                before = _profile_row_count(path)
                path = build_profile(run_id, cfg)
                status = "done"
            except BaseException as error:
                error_text = f"{type(error).__name__}: {error}"
                raise
            finally:
                elapsed = time.perf_counter() - started
                after = _profile_row_count(path)
                _append_runtime(
                    args.runtime_log,
                    {
                        "run_id": run_id,
                        "started_at": started_at,
                        "elapsed_seconds": elapsed,
                        "accelerator_hours": elapsed / 3600.0,
                        "phase": phase,
                        "families": list(family_names),
                        "replicate_ids": list(replicate_ids),
                        "status": status,
                        "rows_before": before,
                        "rows_after": after,
                        "rows_added": max(0, after - before),
                        "profile_path": str(path),
                        "error": error_text,
                        **event_numeric_fields(environment),
                    },
                )
                if registry is not None:
                    registry.add_gpu_hours(run_id, elapsed / 3600.0)
                    enforce_pilot_budget(registry, manifest_run_ids, raw)
        if registry is not None:
            current = registry.require(run_id)
            registry.update_status(
                run_id,
                current.status,
                artifact_paths={"profile": path},
            )
        print(f"{run_id}\t{path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"build_profiles: {error}", file=sys.stderr)
        raise SystemExit(2) from error
