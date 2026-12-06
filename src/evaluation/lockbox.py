"""Write-only routing for confirmatory outcomes until final evaluation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import pandas as pd


def outcome_path(run_id: str, *, lockbox: bool, artifact_root: str | Path = "artifacts") -> Path:
    root = Path(artifact_root)
    directory = root / ("lockbox" if lockbox else "metrics")
    return directory / f"outcomes_{run_id}.parquet"


def write_outcomes(
    run_id: str,
    values: Mapping[str, object],
    *,
    config_hash: str,
    code_sha: str,
    lockbox: bool,
    artifact_root: str | Path = "artifacts",
) -> Path:
    """Atomically persist one outcome row with mandatory lineage fields."""

    if not run_id or not config_hash or not code_sha:
        raise ValueError("run_id, config_hash, and code_sha are mandatory")
    path = outcome_path(run_id, lockbox=lockbox, artifact_root=artifact_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(values)
    record.update(
        {"run_id": run_id, "config_hash": config_hash, "code_sha": code_sha, "replicate_id": 0}
    )
    frame = pd.DataFrame([record])
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)
    return path
