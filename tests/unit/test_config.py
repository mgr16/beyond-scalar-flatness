from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from src.utils.config import (
    ConfigError,
    ProjectConfig,
    canonical_json,
    config_hash,
    load_config,
    load_yaml,
    make_run_id,
)


def test_yaml_includes_merge_in_order_and_local_values_win(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "model:\n  width: 128\n  activation: relu\ntraining:\n  epochs: 40\n",
        encoding="utf-8",
    )
    (tmp_path / "second.yaml").write_text(
        "model:\n  width: 256\nseed: 7\n",
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        "includes: [base.yaml, second.yaml]\nmodel:\n  activation: gelu\n",
        encoding="utf-8",
    )

    assert load_yaml(child) == {
        "model": {"width": 256, "activation": "gelu"},
        "seed": 7,
        "training": {"epochs": 40},
    }


def test_yaml_include_cycle_is_rejected(tmp_path: Path) -> None:
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("include: second.yaml\n", encoding="utf-8")
    second.write_text("include: first.yaml\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Circular YAML include"):
        load_yaml(first)


def test_generic_config_and_canonical_round_trip_are_stable(tmp_path: Path) -> None:
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("beta: 2\nalpha:\n  z: 3\n  a: 1\n", encoding="utf-8")
    second.write_text("alpha: {a: 1, z: 3}\nbeta: 2\n", encoding="utf-8")

    left = load_config(first)
    right = load_config(second)

    assert isinstance(left, ProjectConfig)
    assert left["alpha"] == {"z": 3, "a": 1}
    assert canonical_json(left) == canonical_json(right)
    assert json.loads(canonical_json(left)) == left.to_dict()
    assert config_hash(left) == config_hash(right)
    assert make_run_id(left, 11, "deadbeef") == make_run_id(right, 11, "deadbeef")


def test_custom_pydantic_model_is_validated(tmp_path: Path) -> None:
    class TypedConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")

        epochs: int

    path = tmp_path / "config.yaml"
    path.write_text("epochs: not-an-int\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="validation failed"):
        load_config(path, TypedConfig)


def test_hash_rejects_non_finite_values_and_run_id_tracks_provenance() -> None:
    with pytest.raises(ConfigError, match="non-finite"):
        canonical_json({"bad": float("nan")})

    config = {"dataset": "fmnist", "lr": 0.01}
    base = make_run_id(config, 1, "abc")
    assert len(base) == 16
    assert base != make_run_id(config, 2, "abc")
    assert base != make_run_id(config, 1, "def")
