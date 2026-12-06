"""Outcome-blind validation of the frozen P1 exclusion manifest."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from src.utils.registry import RunRecord, RunRegistry, RunStatus

PILOT_EXCLUSION_SCHEMA_VERSION = 1
FROZEN_PILOT_RUN_COUNT = 208
MAX_PILOT_EXCLUSIONS = 4

_MANIFEST_FIELDS = frozenset({"schema_version", "exclusions"})
_EXCLUSION_FIELDS = frozenset(
    {
        "run_id",
        "cell_id",
        "seed_index",
        "stratum",
        "error_class",
        "attempts",
        "evidence",
        "decided_by",
    }
)
_EVIDENCE_FIELDS = frozenset({"hosts", "reproduction"})


class ExclusionManifestError(ValueError):
    """Raised when a P1 exclusion is malformed or unsupported by the registry."""


@dataclass(frozen=True, slots=True)
class ExclusionEvidence:
    """Operational evidence for one persistent, outcome-blind failure."""

    hosts: tuple[str, ...]
    reproduction: str


@dataclass(frozen=True, slots=True)
class PilotExclusion:
    """One validated run-level exclusion authorized by ESC-003."""

    run_id: str
    cell_id: str
    seed_index: int
    stratum: str
    error_class: str
    attempts: int
    evidence: ExclusionEvidence
    decided_by: str


def _mapping_with_exact_fields(
    value: object,
    *,
    expected: frozenset[str],
    context: str,
) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ExclusionManifestError(f"{context} must be a JSON object with string keys")
    mapping = cast(dict[str, object], value)
    missing = sorted(expected.difference(mapping))
    extra = sorted(set(mapping).difference(expected))
    if missing or extra:
        raise ExclusionManifestError(
            f"{context} has invalid fields; missing={missing}, extra={extra}"
        )
    return mapping


def _nonempty_string(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ExclusionManifestError(f"{field} must be a non-empty, trimmed string")
    return value


def _integer(value: object, *, field: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ExclusionManifestError(f"{field} must be an integer >= {minimum}")
    return value


def _parse_evidence(value: object, *, entry_index: int) -> ExclusionEvidence:
    context = f"exclusions[{entry_index}].evidence"
    mapping = _mapping_with_exact_fields(value, expected=_EVIDENCE_FIELDS, context=context)
    raw_hosts = mapping["hosts"]
    if not isinstance(raw_hosts, list) or not raw_hosts:
        raise ExclusionManifestError(f"{context}.hosts must be a non-empty JSON list")
    hosts = tuple(
        _nonempty_string(host, field=f"{context}.hosts[{index}]")
        for index, host in enumerate(raw_hosts)
    )
    if len(set(hosts)) != len(hosts):
        raise ExclusionManifestError(f"{context}.hosts must not contain duplicates")
    reproduction = _nonempty_string(mapping["reproduction"], field=f"{context}.reproduction")
    return ExclusionEvidence(hosts=hosts, reproduction=reproduction)


def _parse_exclusion(value: object, *, entry_index: int) -> PilotExclusion:
    context = f"exclusions[{entry_index}]"
    mapping = _mapping_with_exact_fields(value, expected=_EXCLUSION_FIELDS, context=context)
    error_class = _nonempty_string(mapping["error_class"], field=f"{context}.error_class")
    if not error_class.isidentifier():
        raise ExclusionManifestError(
            f"{context}.error_class must be an unqualified exception class name"
        )
    decided_by = _nonempty_string(mapping["decided_by"], field=f"{context}.decided_by")
    if decided_by != "ESC-003":
        raise ExclusionManifestError(f"{context}.decided_by must be exactly 'ESC-003'")
    return PilotExclusion(
        run_id=_nonempty_string(mapping["run_id"], field=f"{context}.run_id"),
        cell_id=_nonempty_string(mapping["cell_id"], field=f"{context}.cell_id"),
        seed_index=_integer(mapping["seed_index"], field=f"{context}.seed_index", minimum=0),
        stratum=_nonempty_string(mapping["stratum"], field=f"{context}.stratum"),
        error_class=error_class,
        attempts=_integer(mapping["attempts"], field=f"{context}.attempts", minimum=3),
        evidence=_parse_evidence(mapping["evidence"], entry_index=entry_index),
        decided_by=decided_by,
    )


def _observed_error_class(record: RunRecord) -> str | None:
    if record.error is None:
        return None
    class_name, separator, _ = record.error.partition(":")
    if not separator:
        return None
    return class_name.strip() or None


def _validate_registry_evidence(exclusion: PilotExclusion, registry: RunRegistry) -> None:
    record = registry.get(exclusion.run_id)
    if record is None:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} does not exist in the registry"
        )
    if record.status is not RunStatus.FAILED:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} must be FAILED, found {record.status.value}"
        )
    if record.attempt < 3:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} has only {record.attempt} registry attempts"
        )
    if record.attempt != exclusion.attempts:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} attempts disagree: "
            f"manifest={exclusion.attempts}, registry={record.attempt}"
        )
    observed_error_class = _observed_error_class(record)
    if observed_error_class != exclusion.error_class:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} error class disagrees: "
            f"manifest={exclusion.error_class!r}, registry={observed_error_class!r}"
        )
    if record.cell_id != exclusion.cell_id:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} cell_id disagrees: "
            f"manifest={exclusion.cell_id!r}, registry={record.cell_id!r}"
        )
    if record.seed != exclusion.seed_index:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} seed_index disagrees: "
            f"manifest={exclusion.seed_index}, registry={record.seed}"
        )
    if record.stratum != exclusion.stratum:
        raise ExclusionManifestError(
            f"excluded run {exclusion.run_id!r} stratum disagrees: "
            f"manifest={exclusion.stratum!r}, registry={record.stratum!r}"
        )


def load_pilot_exclusions(path: Path, registry: RunRegistry) -> dict[str, PilotExclusion]:
    """Load a versioned manifest and prove every exclusion against registry state.

    The loader fails closed: a missing or malformed manifest, a fifth exclusion, or an exclusion
    of any run not persistently ``FAILED`` is rejected before callers can skip work.
    """

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ExclusionManifestError(f"pilot exclusion manifest does not exist: {path}") from error
    except OSError as error:
        raise ExclusionManifestError(f"could not read pilot exclusion manifest: {path}") from error
    except json.JSONDecodeError as error:
        raise ExclusionManifestError(f"pilot exclusion manifest is invalid JSON: {path}") from error

    manifest = _mapping_with_exact_fields(
        raw, expected=_MANIFEST_FIELDS, context="pilot exclusion manifest"
    )
    schema_version = _integer(manifest["schema_version"], field="schema_version", minimum=1)
    if schema_version != PILOT_EXCLUSION_SCHEMA_VERSION:
        raise ExclusionManifestError(
            f"unsupported pilot exclusion schema_version: {schema_version}"
        )
    raw_exclusions = manifest["exclusions"]
    if not isinstance(raw_exclusions, list):
        raise ExclusionManifestError("exclusions must be a JSON list")
    if len(raw_exclusions) > MAX_PILOT_EXCLUSIONS:
        raise ExclusionManifestError(
            f"at most {MAX_PILOT_EXCLUSIONS} pilot exclusions are authorized; "
            "a fifth exclusion requires escalation"
        )

    result: dict[str, PilotExclusion] = {}
    for index, raw_exclusion in enumerate(raw_exclusions):
        exclusion = _parse_exclusion(raw_exclusion, entry_index=index)
        if exclusion.run_id in result:
            raise ExclusionManifestError(f"duplicate excluded run_id {exclusion.run_id!r}")
        _validate_registry_evidence(exclusion, registry)
        result[exclusion.run_id] = exclusion
    return result


__all__ = [
    "FROZEN_PILOT_RUN_COUNT",
    "MAX_PILOT_EXCLUSIONS",
    "PILOT_EXCLUSION_SCHEMA_VERSION",
    "ExclusionEvidence",
    "ExclusionManifestError",
    "PilotExclusion",
    "load_pilot_exclusions",
]
