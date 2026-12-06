"""Configuration loading and canonical serialization.

Configuration files are plain YAML mappings. A file may declare ``include`` or ``includes``
as a path (or ordered list of paths). Included files are resolved relative to the including
file, merged from left to right, and finally overridden by the local mapping.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar, cast, overload

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError


class ConfigError(ValueError):
    """Raised when configuration input cannot be loaded or canonicalized."""


class ProjectConfig(BaseModel):
    """Generic validated configuration with attribute access for arbitrary top-level keys."""

    model_config = ConfigDict(extra="allow", frozen=True)

    def __getitem__(self, key: str) -> Any:
        """Return a top-level configuration value."""

        data = self.model_dump(mode="python", round_trip=True)
        try:
            return data[key]
        except KeyError as exc:
            raise KeyError(key) from exc

    def to_dict(self) -> dict[str, Any]:
        """Return a Python representation suitable for canonical serialization."""

        return self.model_dump(mode="python", round_trip=True)


ConfigModelT = TypeVar("ConfigModelT", bound=BaseModel)
_INCLUDE_KEYS = ("include", "includes", "_include_", "_includes_")


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; lists and scalar values are replaced, not concatenated."""

    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _include_paths(raw: Any, *, source: Path) -> list[Path]:
    if raw is None:
        return []
    if isinstance(raw, (str, Path)):
        values: Sequence[str | Path] = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        values = raw
    else:
        raise ConfigError(f"Includes in {source} must be a path or a list of paths")

    paths: list[Path] = []
    for value in values:
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"Invalid include {value!r} in {source}; expected a path")
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = source.parent / candidate
        paths.append(candidate.resolve())
    return paths


def _load_yaml_mapping(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ConfigError(f"Circular YAML include detected: {chain}")
    if not resolved.is_file():
        raise ConfigError(f"Configuration file does not exist: {resolved}")

    try:
        parsed = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {resolved}: {exc}") from exc

    if parsed is None:
        parsed = {}
    if not isinstance(parsed, Mapping):
        raise ConfigError(f"Top-level YAML value in {resolved} must be a mapping")

    local = dict(parsed)
    includes: list[Path] = []
    for key in _INCLUDE_KEYS:
        if key in local:
            includes.extend(_include_paths(local.pop(key), source=resolved))

    merged: dict[str, Any] = {}
    next_stack = (*stack, resolved)
    for include_path in includes:
        merged = _deep_merge(merged, _load_yaml_mapping(include_path, next_stack))
    return _deep_merge(merged, local)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping with deterministic, recursive include semantics."""

    return _load_yaml_mapping(Path(path), ())


@overload
def load_config(path: str | Path) -> ProjectConfig: ...


@overload
def load_config(path: str | Path, model_type: type[ConfigModelT]) -> ConfigModelT: ...


def load_config(
    path: str | Path,
    model_type: type[ConfigModelT] | None = None,
) -> ProjectConfig | ConfigModelT:
    """Load YAML and validate it with a Pydantic v2 model.

    When no model is supplied, :class:`ProjectConfig` accepts arbitrary fields while still
    providing Pydantic validation and serialization behavior.
    """

    target: type[BaseModel] = ProjectConfig if model_type is None else model_type
    try:
        validated = target.model_validate(load_yaml(path))
        return cast(ProjectConfig | ConfigModelT, validated)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed for {Path(path)}: {exc}") from exc


def _canonicalize(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonicalize(value.model_dump(mode="python", round_trip=True))
    if is_dataclass(value) and not isinstance(value, type):
        return _canonicalize(asdict(value))
    if isinstance(value, Enum):
        return _canonicalize(value.value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError("Configuration contains a non-finite float")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigError(f"Configuration mapping key must be a string, got {key!r}")
            normalized[key] = _canonicalize(item)
        return {key: normalized[key] for key in sorted(normalized)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
    raise ConfigError(f"Unsupported configuration value of type {type(value).__name__}")


def canonical_data(config: Any) -> Any:
    """Convert a configuration into JSON-compatible data with sorted mapping keys."""

    return _canonicalize(config)


def canonical_json(config: Any) -> str:
    """Serialize configuration deterministically for hashing and provenance."""

    return json.dumps(
        canonical_data(config),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def config_hash(config: Any) -> str:
    """Return the full SHA-256 digest of a canonical configuration."""

    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def make_run_id(config: Any, seed: int, code_sha: str) -> str:
    """Return the frozen 16-hex run identifier for config, seed, and source revision."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError("Run seed must be an integer")
    if not code_sha:
        raise ConfigError("code_sha must be non-empty")
    payload = {"code_sha": code_sha, "config": canonical_data(config), "seed": seed}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


# Explicit aliases make call sites read naturally without duplicating implementations.
hash_config = config_hash
run_id_for = make_run_id


__all__ = [
    "ConfigError",
    "ProjectConfig",
    "canonical_data",
    "canonical_json",
    "config_hash",
    "hash_config",
    "load_config",
    "load_yaml",
    "make_run_id",
    "run_id_for",
]
