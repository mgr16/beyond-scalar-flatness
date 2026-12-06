#!/usr/bin/env python3
"""Assemble the leakage-safe, one-row-per-run DEV meta-dataset (T13)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.loss_profiles.features_v1 import load_feature_spec, write_feature_table  # noqa: E402
from src.statistics.pilot_analysis import (  # noqa: E402
    AnalysisInputError,
    verify_power_report_precommit,
)

META_SCHEMA_VERSION = "1.0.0"
LINEAGE_COLUMNS: tuple[str, ...] = ("run_id", "config_hash", "code_sha", "replicate_id")
# Lineage an artifact may carry (FEATURES_V1 v1.1 records the stratum whose constants it used);
# when present it must equal the registry value and is dropped before the join.
OPTIONAL_LINEAGE_COLUMNS: tuple[str, ...] = ("stratum",)
_SCOPE_COLUMNS: tuple[str, ...] = ("scope", "split", "partition", "data_scope")
_SCOPE_CONTROL_COLUMNS: frozenset[str] = frozenset(
    {*_SCOPE_COLUMNS, "is_lockbox", "lockbox", "meta_scope"}
)
_NULLABLE_REGISTRY_COLUMNS: frozenset[str] = frozenset({"started_at", "finished_at", "error"})
PILOT_RUN_IDS_PATH = Path("artifacts/registry/pilot_run_ids.json")
CONSTANT_COLUMNS_SCHEMA = "meta_constant_columns/v1"
PREDICTOR_PREFIXES: tuple[str, ...] = ("feature_", "baseline_", "sens__")
# Same constancy tolerance as the reliability degenerate flag (ESC-004 D6.1).
CONSTANT_RTOL = 1e-12
CONSTANT_ATOL = 1e-14

FrameSource: TypeAlias = pd.DataFrame | str | Path | Sequence[str | Path]


class MetaAssemblyError(ValueError):
    """Raised when a source violates frozen meta-dataset invariants."""


def _path_is_protected(path: Path) -> bool:
    return "lockbox" in {part.lower() for part in path.parts} or "lockbox" in path.name.lower()


def _paths(source: str | Path | Sequence[str | Path], label: str) -> list[Path]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            paths = sorted(path.glob(f"{label}*.parquet"))
        elif path.exists():
            paths = [path]
        else:
            paths = sorted(path.parent.glob(f"{path.stem}_*.parquet"))
    else:
        paths = [Path(item) for item in source]
    if not paths:
        raise FileNotFoundError(f"no {label} Parquet source found")
    protected = [str(path) for path in paths if _path_is_protected(path)]
    if protected:
        raise MetaAssemblyError(
            f"DEV assembly refuses protected LOCKBOX paths: {', '.join(protected)}"
        )
    return paths


def _read(source: FrameSource, label: str) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    paths = _paths(source, label)
    frames = [pd.read_parquet(path) for path in paths]
    return pd.concat(frames, ignore_index=True)


def _normalize_scope(value: object) -> str | None:
    if value is None or bool(pd.isna(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return "LOCKBOX" if value else "DEV"
    normalized = str(value).strip().upper().replace("-", "_")
    if not normalized:
        return None
    if normalized in {"DEV", "DEVELOPMENT", "PILOT", "TRAIN", "DESIGN"}:
        return "DEV"
    if normalized in {"LOCKBOX", "LOCK_BOX", "CONFIRMATORY", "CONFIRMATION"}:
        return "LOCKBOX"
    raise MetaAssemblyError(f"unrecognized population scope marker {value!r}")


def _scope_from_mapping(value: object, *, context: str) -> str | None:
    mapping: Mapping[str, object]
    if value is None or bool(pd.isna(value)):
        return None
    if isinstance(value, Mapping):
        mapping = value
    else:
        try:
            parsed = json.loads(str(value))
        except (TypeError, json.JSONDecodeError) as error:
            raise MetaAssemblyError(f"invalid metadata JSON for {context}") from error
        if not isinstance(parsed, Mapping):
            raise MetaAssemblyError(f"metadata for {context} must be a mapping")
        mapping = parsed
    markers: list[str] = []
    for key in _SCOPE_COLUMNS:
        if key in mapping:
            marker = _normalize_scope(mapping[key])
            if marker is not None:
                markers.append(marker)
    for key in ("is_lockbox", "lockbox"):
        if key in mapping:
            raw = mapping[key]
            if not isinstance(raw, (bool, np.bool_)):
                raise MetaAssemblyError(f"{key} marker for {context} must be boolean")
            markers.append("LOCKBOX" if raw else "DEV")
    if len(set(markers)) > 1:
        raise MetaAssemblyError(f"conflicting scope markers for {context}")
    return markers[0] if markers else None


def _row_scope(row: pd.Series, *, context: str) -> str | None:
    markers: list[str] = []
    for column in (*_SCOPE_COLUMNS, "meta_scope"):
        if column in row.index:
            marker = _normalize_scope(row[column])
            if marker is not None:
                markers.append(marker)
    for column in ("is_lockbox", "lockbox"):
        if column in row.index and not bool(pd.isna(row[column])):
            value = row[column]
            if not isinstance(value, (bool, np.bool_)):
                raise MetaAssemblyError(f"{column} marker for {context} must be boolean")
            markers.append("LOCKBOX" if value else "DEV")
    if "metadata_json" in row.index:
        metadata_scope = _scope_from_mapping(row["metadata_json"], context=context)
        if metadata_scope is not None:
            markers.append(metadata_scope)
    if len(set(markers)) > 1:
        raise MetaAssemblyError(f"conflicting scope markers for {context}")
    return markers[0] if markers else None


def _validate_run_key(frame: pd.DataFrame, label: str) -> None:
    missing = sorted(set(LINEAGE_COLUMNS) - set(frame.columns))
    if missing:
        raise MetaAssemblyError(f"{label} lacks mandatory lineage columns: {missing}")
    if frame.empty:
        raise MetaAssemblyError(f"{label} is empty")
    if frame["run_id"].isna().any() or (frame["run_id"].astype(str).str.len() == 0).any():
        raise MetaAssemblyError(f"{label} contains an empty run_id")
    duplicates = sorted(
        frame.loc[frame["run_id"].duplicated(keep=False), "run_id"].astype(str).unique()
    )
    if duplicates:
        raise MetaAssemblyError(f"{label} has more than one row per run: {duplicates[:5]}")


def _split_scope_map(split_cells: pd.DataFrame | None) -> dict[str, str]:
    if split_cells is None:
        return {}
    if "cell_id" not in split_cells:
        raise MetaAssemblyError("split_cells lacks cell_id")
    if split_cells["cell_id"].duplicated().any():
        raise MetaAssemblyError("split_cells contains duplicate cell_id rows")
    result: dict[str, str] = {}
    for _, row in split_cells.iterrows():
        cell_id = str(row["cell_id"])
        marker = _row_scope(row, context=f"split cell {cell_id}")
        if marker is None:
            raise MetaAssemblyError(f"split cell {cell_id} has no scope marker")
        result[cell_id] = marker
    return result


def _is_pilot_run(row: pd.Series, pilot_run_ids: Collection[str]) -> bool:
    if str(row["run_id"]) in pilot_run_ids:
        return True
    raw = row.get("config_json")
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return False
    try:
        config = json.loads(str(raw))
    except json.JSONDecodeError as error:
        raise MetaAssemblyError(f"invalid config_json for run {row['run_id']}") from error
    return isinstance(config, Mapping) and str(config.get("experiment", "")).lower() == "pilot"


def _select_dev_registry(
    registry: pd.DataFrame,
    split_cells: pd.DataFrame | None,
    *,
    pilot_run_ids: Collection[str] = (),
) -> pd.DataFrame:
    _validate_run_key(registry, "registry")
    selected = registry.copy()
    if "status" in selected:
        selected = selected.loc[selected["status"].astype(str).str.lower() == "done"].copy()
    if selected.empty:
        raise MetaAssemblyError("registry contains no completed runs")
    split_map = _split_scope_map(split_cells)
    scopes: list[str] = []
    for _, row in selected.iterrows():
        run_id = str(row["run_id"])
        direct = _row_scope(row, context=f"registry run {run_id}")
        from_split = split_map.get(str(row.get("cell_id", "")))
        if direct is not None and from_split is not None and direct != from_split:
            raise MetaAssemblyError(f"registry/split scope conflict for run {run_id}")
        marker = direct or from_split
        if marker is None:
            # Only the pilot predates the population split and is entirely DEV (FROZEN-09);
            # any other run without a scope marker is refused rather than assumed DEV.
            if not _is_pilot_run(row, pilot_run_ids):
                raise MetaAssemblyError(
                    f"run {run_id} has no scope marker and is not a pilot run "
                    "(experiment != 'pilot' and absent from pilot_run_ids.json)"
                )
            marker = "DEV"
        scopes.append(marker)
    selected["meta_scope"] = scopes
    selected = selected.loc[selected["meta_scope"] == "DEV"].copy()
    if selected.empty:
        raise MetaAssemblyError("DEV selection contains no completed runs")
    selected = selected.drop(
        columns=[
            column
            for column in (*_NULLABLE_REGISTRY_COLUMNS, *_SCOPE_CONTROL_COLUMNS - {"meta_scope"})
            if column in selected
        ],
        errors="ignore",
    )
    return selected.reset_index(drop=True)


def _validate_artifact_scope(frame: pd.DataFrame, label: str) -> None:
    for _, row in frame.iterrows():
        marker = _row_scope(row, context=f"{label} run {row['run_id']}")
        if marker == "LOCKBOX":
            raise MetaAssemblyError(f"{label} marks run {row['run_id']} as LOCKBOX")


def _ensure_complete_and_finite(frame: pd.DataFrame, label: str) -> None:
    null_columns = sorted(column for column in frame if frame[column].isna().any())
    if null_columns:
        raise MetaAssemblyError(f"{label} contains unexpected NaN/null columns: {null_columns}")
    nonfinite: list[str] = []
    for column in frame.select_dtypes(include="number"):
        values = frame[column].to_numpy()
        if any(not math.isfinite(float(value)) for value in values):
            nonfinite.append(str(column))
    if nonfinite:
        raise MetaAssemblyError(f"{label} contains non-finite numeric columns: {nonfinite}")


def _frame_hash(frame: pd.DataFrame) -> str:
    columns = sorted(str(column) for column in frame.columns)
    ordered = frame.sort_values("run_id", kind="stable").loc[:, columns]
    digest = hashlib.sha256("\x1f".join(columns).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def _artifact_for_runs(
    source: pd.DataFrame,
    registry: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    _validate_run_key(source, label)
    wanted = set(registry["run_id"].astype(str))
    subset = source.loc[source["run_id"].astype(str).isin(wanted)].copy()
    present = set(subset["run_id"].astype(str))
    missing = sorted(wanted - present)
    if missing:
        raise MetaAssemblyError(f"{label} is missing DEV runs: {missing[:5]}")
    _validate_artifact_scope(subset, label)
    subset = subset.drop(
        columns=[column for column in _SCOPE_CONTROL_COLUMNS if column in subset],
        errors="ignore",
    )
    _ensure_complete_and_finite(subset, label)

    expected = registry.set_index(registry["run_id"].astype(str))
    actual = subset.set_index(subset["run_id"].astype(str))
    for run_id in sorted(wanted):
        for column in (
            *LINEAGE_COLUMNS[1:],
            *(column for column in OPTIONAL_LINEAGE_COLUMNS if column in actual),
        ):
            if str(expected.loc[run_id, column]) != str(actual.loc[run_id, column]):
                raise MetaAssemblyError(f"{label} {column} mismatch for run {run_id}")
    return subset.sort_values("run_id", kind="stable").reset_index(drop=True)


def _drop_artifact_lineage(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(
        columns=[
            column
            for column in (
                "config_hash",
                "code_sha",
                "replicate_id",
                *OPTIONAL_LINEAGE_COLUMNS,
                *_SCOPE_CONTROL_COLUMNS,
            )
            if column in frame
        ]
    )


def assemble_meta(
    registry: FrameSource,
    outcomes: FrameSource,
    baselines: FrameSource,
    features: FrameSource,
    *,
    scope: str = "dev",
    split_cells: pd.DataFrame | str | Path | None = None,
    pilot_run_ids: Collection[str] = (),
) -> pd.DataFrame:
    """Join registry/outcomes/baselines/features under the DEV-only boundary."""

    if scope.strip().lower() != "dev":
        raise MetaAssemblyError("assemble_meta is DEV-only; LOCKBOX is owned by final_eval.py")
    registry_frame = _read(registry, "registry")
    split_frame: pd.DataFrame | None
    if split_cells is None:
        split_frame = None
    elif isinstance(split_cells, pd.DataFrame):
        split_frame = split_cells.copy()
    else:
        split_path = Path(split_cells)
        if _path_is_protected(split_path):
            raise MetaAssemblyError("split registry path cannot cross the LOCKBOX boundary")
        split_frame = pd.read_parquet(split_path)
    dev = _select_dev_registry(registry_frame, split_frame, pilot_run_ids=pilot_run_ids)

    outcome_frame = _artifact_for_runs(_read(outcomes, "outcomes"), dev, "outcomes")
    baseline_frame = _artifact_for_runs(_read(baselines, "baselines"), dev, "baselines")
    feature_frame = _artifact_for_runs(_read(features, "features"), dev, "features")
    if not any(column.startswith("baseline_") for column in baseline_frame):
        raise MetaAssemblyError("baselines contains no baseline_* metrics")
    if not any(column.startswith("feature_") for column in feature_frame):
        raise MetaAssemblyError("features contains no feature_* predictors")

    source_frames = {
        "outcomes": outcome_frame,
        "baselines": baseline_frame,
        "features": feature_frame,
    }
    seen = set(dev.columns)
    for label, frame in source_frames.items():
        additions = (
            set(frame.columns)
            - set(LINEAGE_COLUMNS)
            - set(OPTIONAL_LINEAGE_COLUMNS)
            - _SCOPE_CONTROL_COLUMNS
        )
        overlaps = sorted(seen & additions)
        if overlaps:
            raise MetaAssemblyError(f"{label} columns collide in meta join: {overlaps}")
        seen.update(additions)

    _ensure_complete_and_finite(dev, "DEV registry")
    meta = dev.sort_values("run_id", kind="stable").reset_index(drop=True)
    for frame in source_frames.values():
        meta = meta.merge(
            _drop_artifact_lineage(frame),
            on="run_id",
            how="left",
            validate="one_to_one",
            sort=False,
        )
    meta["meta_schema_version"] = META_SCHEMA_VERSION
    meta["meta_registry_hash"] = _frame_hash(dev)
    meta["meta_outcomes_hash"] = _frame_hash(outcome_frame)
    meta["meta_baselines_hash"] = _frame_hash(baseline_frame)
    meta["meta_features_hash"] = _frame_hash(feature_frame)
    _ensure_complete_and_finite(meta, "assembled DEV meta-dataset")
    if meta["run_id"].duplicated().any() or len(meta) != len(dev):
        raise RuntimeError("meta join violated one-row-per-run")
    if (meta["meta_scope"] != "DEV").any():
        raise RuntimeError("meta join crossed the DEV boundary")
    return meta.sort_values("run_id", kind="stable").reset_index(drop=True)


def constant_columns_by_stratum(meta: pd.DataFrame) -> dict[str, list[str]]:
    """Predictor columns (feature_/baseline_/sens__) constant within each stratum."""

    if "stratum" not in meta:
        raise MetaAssemblyError("meta-dataset lacks the stratum column")
    predictors = [column for column in meta if column.startswith(PREDICTOR_PREFIXES)]
    result: dict[str, list[str]] = {}
    for stratum, group in meta.groupby("stratum", sort=True):
        constant: list[str] = []
        for column in predictors:
            values = pd.to_numeric(group[column], errors="coerce").to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size == 0 or np.allclose(
                finite, finite[0], rtol=CONSTANT_RTOL, atol=CONSTANT_ATOL
            ):
                constant.append(column)
        result[str(stratum)] = sorted(constant)
    return result


def write_constant_columns(meta: pd.DataFrame, meta_path: Path) -> Path:
    """Write ``<meta stem>_constant_columns.json`` next to the meta-dataset."""

    by_stratum = constant_columns_by_stratum(meta)
    shared = sorted(set.intersection(*(set(columns) for columns in by_stratum.values())))
    payload = {
        "schema": CONSTANT_COLUMNS_SCHEMA,
        "meta_path": meta_path.as_posix(),
        "predictor_prefixes": list(PREDICTOR_PREFIXES),
        "rtol": CONSTANT_RTOL,
        "atol": CONSTANT_ATOL,
        "n_rows_by_stratum": {
            str(stratum): int(count) for stratum, count in meta["stratum"].value_counts().items()
        },
        "constant_in_every_stratum": shared,
        "by_stratum": by_stratum,
    }
    destination = meta_path.with_name(f"{meta_path.stem}_constant_columns.json")
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", "utf-8")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_meta_dataset(
    meta: pd.DataFrame,
    output_path: str | Path = "artifacts/metrics/meta.parquet",
    *,
    resume: bool = True,
) -> Path:
    """Atomically write an idempotent meta table without duplicate resume rows."""

    destination = Path(output_path)
    _validate_run_key(meta, "meta-dataset")
    _ensure_complete_and_finite(meta, "meta-dataset")
    ordered = meta.sort_values("run_id", kind="stable").reset_index(drop=True)
    if resume and destination.exists():
        existing = pd.read_parquet(destination)
        _validate_run_key(existing, "existing meta-dataset")
        shared = set(existing["run_id"].astype(str)) & set(ordered["run_id"].astype(str))
        for run_id in shared:
            old = existing.loc[existing["run_id"].astype(str) == run_id].iloc[0]
            new = ordered.loc[ordered["run_id"].astype(str) == run_id].iloc[0]
            if any(str(old[column]) != str(new[column]) for column in LINEAGE_COLUMNS[1:]):
                raise MetaAssemblyError(f"resume lineage conflict for meta run {run_id}")
        if list(existing.columns) == list(ordered.columns) and existing.equals(ordered):
            return destination
    _atomic_write(ordered, destination)
    return destination


def _read_run_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("run_ids")
    if not isinstance(payload, list):
        raise MetaAssemblyError(f"{path} must contain a JSON list or run_ids list")
    values = list(dict.fromkeys(str(value) for value in payload))
    if not values or any(not value for value in values):
        raise MetaAssemblyError(f"{path} contains no valid run ids")
    return values


def _restrict_registry(registry: pd.DataFrame, run_ids: Sequence[str]) -> pd.DataFrame:
    wanted = set(run_ids)
    selected = registry.loc[registry["run_id"].astype(str).isin(wanted)].copy()
    present = set(selected["run_id"].astype(str))
    missing = sorted(wanted - present)
    if missing:
        raise MetaAssemblyError(f"registry is missing configured runs: {missing[:5]}")
    return selected


def _pilot_profile_paths(registry: pd.DataFrame) -> list[Path]:
    registered: dict[str, Path] = {}
    if "artifact_paths_json" in registry:
        for _, row in registry.iterrows():
            try:
                artifacts = json.loads(str(row["artifact_paths_json"]))
            except json.JSONDecodeError as error:
                raise MetaAssemblyError(
                    f"invalid artifact_paths_json for run {row['run_id']}"
                ) from error
            if isinstance(artifacts, Mapping) and artifacts.get("profile"):
                registered[str(row["run_id"])] = Path(str(artifacts["profile"]))
    paths = [
        registered.get(run_id, Path("artifacts/profiles") / f"raw_{run_id}.parquet")
        for run_id in registry["run_id"].astype(str)
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing DEV profiles: {missing[:5]}")
    return paths


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Join validated registry, outcomes, baselines and FEATURES_V1 for DEV."
    )
    parser.add_argument("--scope", default="dev", choices=("dev",))
    parser.add_argument("--registry", type=Path, default=Path("artifacts/registry/runs.parquet"))
    parser.add_argument(
        "--run-ids-path",
        type=Path,
        default=Path("artifacts/registry/pilot_run_ids.json"),
        help="ordered population boundary; defaults to the frozen pilot list",
    )
    parser.add_argument(
        "--pilot-run-ids",
        type=Path,
        default=PILOT_RUN_IDS_PATH,
        help="runs that may default to DEV without a scope marker (FROZEN-09)",
    )
    parser.add_argument(
        "--split-cells", type=Path, default=Path("artifacts/registry/split_cells.parquet")
    )
    parser.add_argument("--outcomes", type=Path, default=Path("artifacts/metrics/outcomes.parquet"))
    parser.add_argument(
        "--baselines", type=Path, default=Path("artifacts/metrics/baselines.parquet")
    )
    parser.add_argument("--features", type=Path, default=Path("artifacts/metrics/features.parquet"))
    parser.add_argument("--profiles", type=Path, nargs="*")
    parser.add_argument("--feature-spec", type=Path, default=Path("configs/FEATURES_V1.yaml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metrics/meta.parquet"))
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="idempotently replace matching runs and refuse lineage conflicts",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # Hard ordering boundary: the FINAL T15 report must be committed before any Parquet read.
    try:
        verify_power_report_precommit()
    except AnalysisInputError as error:
        raise MetaAssemblyError(str(error)) from error
    if _path_is_protected(args.registry) or _path_is_protected(args.output):
        raise MetaAssemblyError("DEV inputs/outputs cannot use a LOCKBOX path")
    pilot_run_ids = (
        set(_read_run_ids(args.pilot_run_ids)) if args.pilot_run_ids.is_file() else set()
    )
    registry = pd.read_parquet(args.registry)
    if not args.run_ids_path.is_file():
        raise FileNotFoundError(f"population run-id list does not exist: {args.run_ids_path}")
    registry = _restrict_registry(registry, _read_run_ids(args.run_ids_path))
    split_cells = args.split_cells if args.split_cells.exists() else None
    split_frame = pd.read_parquet(split_cells) if split_cells is not None else None
    dev_registry = _select_dev_registry(registry, split_frame, pilot_run_ids=pilot_run_ids)
    profile_paths = list(args.profiles or _pilot_profile_paths(dev_registry))
    if profile_paths:
        write_feature_table(
            profile_paths,
            args.features,
            spec=load_feature_spec(args.feature_spec),
            strata=dict(
                zip(
                    registry["run_id"].astype(str),
                    registry["stratum"].astype(str),
                    strict=True,
                )
            ),
            resume=args.resume,
        )
    elif not args.features.exists():
        raise FileNotFoundError(
            "features.parquet is absent and no DEV profile paths were supplied or registered"
        )
    meta = assemble_meta(
        registry,
        args.outcomes,
        args.baselines,
        args.features,
        scope=args.scope,
        split_cells=split_cells,
        pilot_run_ids=pilot_run_ids,
    )
    destination = write_meta_dataset(meta, args.output, resume=args.resume)
    constants = write_constant_columns(meta, destination)
    predictors = sum(column.startswith("feature_") for column in meta)
    counts = json.loads(constants.read_text(encoding="utf-8"))["by_stratum"]
    constant_text = ",".join(f"{stratum}:{len(columns)}" for stratum, columns in counts.items())
    print(
        f"{destination}\trows={len(meta)}\tfeatures={predictors}\t"
        f"constant_by_stratum={constant_text}\t{constants}\tscope=DEV"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, MetaAssemblyError, RuntimeError, TypeError) as error:
        print(f"assemble_meta: {error}", file=sys.stderr)
        raise SystemExit(2) from error
