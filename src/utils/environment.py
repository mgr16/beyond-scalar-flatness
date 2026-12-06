"""Per-process environment captures and ledger numeric fields (ESC-004 D9.3)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from src.functional_metrics.fused_eval import configure_inference_numerics, numerics_flags
from src.utils.provenance import ProvenanceError, current_clean_code_sha

DEFAULT_CAPTURE_DIR = Path("environment/captures")
ENVIRONMENT_CAPTURE_SCHEMA = "environment_capture/v1"


def resolve_device(value: str | torch.device) -> torch.device:
    """Resolve ``auto`` exactly as the profile producers do (CUDA, then MPS, then CPU)."""

    if isinstance(value, torch.device):
        return value
    normalized = str(value).lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            normalized = "cuda"
        elif torch.backends.mps.is_available():
            normalized = "mps"
        else:
            normalized = "cpu"
    return torch.device(normalized)


@lru_cache(maxsize=1)
def nvidia_driver_version() -> str | None:
    """NVIDIA driver version from ``nvidia-smi``; ``None`` where no NVIDIA driver exists."""

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    versions = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
    return ",".join(versions) or None


def device_name(device: str | torch.device) -> str:
    resolved = resolve_device(device)
    if resolved.type == "cuda":
        return str(torch.cuda.get_device_name(resolved.index or 0))
    if resolved.type == "mps":
        return f"mps:{platform.machine()}"
    return f"cpu:{platform.machine()}"


def producer_code_sha(root: str | Path = ".") -> str:
    """HEAD of the producing checkout; ``+dirty`` marks uncommitted state, never hidden."""

    try:
        return current_clean_code_sha(root)
    except ProvenanceError:
        try:
            head = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(root),
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"
        return f"{head}+dirty" if head else "unknown"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def write_environment_capture(
    phase: str,
    payload: Mapping[str, Any],
    *,
    directory: Path = DEFAULT_CAPTURE_DIR,
) -> tuple[Path, str]:
    """Atomically write ``<phase>_<utc>.json`` and return its path and SHA-256."""

    if not phase or any(character in phase for character in "/\\ "):
        raise ValueError(f"invalid capture phase {phase!r}")
    stamp = _utc_now().strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"{phase}_{stamp}.json"
    encoded = (json.dumps(dict(payload), sort_keys=True, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    directory.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return path, hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ProducerEnvironment:
    """The process-level environment every ledger event of one producer references."""

    phase: str
    numerics: Mapping[str, bool | str]
    device_name: str
    driver: str | None
    producer_sha: str
    capture_path: Path
    capture_sha256: str

    def ledger_fields(self) -> dict[str, Any]:
        return {
            **dict(self.numerics),
            "device_name": self.device_name,
            "driver": self.driver,
            "producer_sha": self.producer_sha,
            "environment_capture": str(self.capture_path),
            "environment_capture_sha256": self.capture_sha256,
        }

    def with_numerics(self, numerics: Mapping[str, bool | str]) -> ProducerEnvironment:
        return replace(self, numerics=dict(numerics))


def event_numeric_fields(
    environment: ProducerEnvironment | None, *, numerics_mode: str | None = None
) -> dict[str, Any]:
    """D9.3 fields for one ledger event: live Torch flags plus the process capture reference."""

    fields = environment.ledger_fields() if environment is not None else {}
    if numerics_mode is None:
        numerics_mode = (
            str(environment.numerics.get("numerics_mode", "unconfigured"))
            if environment is not None
            else "unconfigured"
        )
    return {**fields, **numerics_flags(), "numerics_mode": numerics_mode}


def prepare_producer_environment(
    phase: str,
    mode: str,
    *,
    device: str | torch.device,
    root: str | Path = ".",
    directory: Path = DEFAULT_CAPTURE_DIR,
) -> ProducerEnvironment:
    """Configure numerics before any GPU call, then capture the process environment once."""

    numerics = configure_inference_numerics(mode)
    from src.training.train import capture_environment  # heavy import, deferred

    resolved = resolve_device(device)
    name = device_name(resolved)
    driver = nvidia_driver_version()
    sha = producer_code_sha(root)
    path, digest = write_environment_capture(
        phase,
        {
            "schema": ENVIRONMENT_CAPTURE_SCHEMA,
            "phase": phase,
            "captured_at": _utc_now().isoformat(),
            "producer_sha": sha,
            "device": str(resolved),
            "device_name": name,
            "driver": driver,
            "numerics": numerics,
            "environment": capture_environment(),
        },
        directory=directory,
    )
    return ProducerEnvironment(
        phase=phase,
        numerics=numerics,
        device_name=name,
        driver=driver,
        producer_sha=sha,
        capture_path=path,
        capture_sha256=digest,
    )


__all__ = [
    "DEFAULT_CAPTURE_DIR",
    "ENVIRONMENT_CAPTURE_SCHEMA",
    "ProducerEnvironment",
    "device_name",
    "event_numeric_fields",
    "nvidia_driver_version",
    "prepare_producer_environment",
    "producer_code_sha",
    "resolve_device",
    "write_environment_capture",
]
