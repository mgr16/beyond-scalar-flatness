"""ESC-004 D9 numeric modes and per-process environment captures (AMD-003, B6)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from src.functional_metrics.fused_eval import (
    P1_LEGACY_NUMERICS,
    STRICT_NUMERICS,
    configure_inference_numerics,
    numerics_flags,
)
from src.utils import environment as environment_module
from src.utils.environment import (
    event_numeric_fields,
    prepare_producer_environment,
    write_environment_capture,
)


@pytest.fixture(autouse=True)
def _restore_numerics() -> Iterator[None]:
    before = numerics_flags()
    yield
    cudnn = cast(Any, torch.backends.cudnn)
    torch.set_float32_matmul_precision(str(before["float32_matmul_precision"]))
    torch.use_deterministic_algorithms(bool(before["deterministic"]))
    cudnn.deterministic = before["cudnn_deterministic"]
    cudnn.benchmark = before["cudnn_benchmark"]
    cudnn.allow_tf32 = before["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = bool(before["matmul_allow_tf32"])


def test_modes_set_the_d9_flags_and_legacy_restores_after_training_state() -> None:
    strict = configure_inference_numerics("strict")
    assert strict["numerics_mode"] == "strict"
    assert {key: strict[key] for key in STRICT_NUMERICS} == dict(STRICT_NUMERICS)
    # A training run leaves deterministic kernels on; p1_legacy restores the canonical state.
    legacy = configure_inference_numerics("p1_legacy")
    assert {key: legacy[key] for key in P1_LEGACY_NUMERICS} == dict(P1_LEGACY_NUMERICS)
    assert legacy["cudnn_allow_tf32"] is True and legacy["deterministic"] is False
    with pytest.raises(ValueError, match="numerics mode"):
        configure_inference_numerics("fast")


def test_strict_mode_refuses_to_start_after_cuda_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="before the first CUDA call"):
        configure_inference_numerics("strict")
    assert configure_inference_numerics("p1_legacy")["numerics_mode"] == "p1_legacy"


def test_capture_is_written_once_and_referenced_by_hash_in_every_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(environment_module, "nvidia_driver_version", lambda: "550.54.15")
    monkeypatch.setattr(environment_module, "producer_code_sha", lambda root=".": "a" * 40)
    produced = prepare_producer_environment(
        "build_profiles", "p1_legacy", device="cpu", directory=tmp_path
    )
    captures = list(tmp_path.glob("build_profiles_*.json"))
    assert captures == [produced.capture_path]
    content = produced.capture_path.read_bytes()
    assert hashlib.sha256(content).hexdigest() == produced.capture_sha256
    payload = json.loads(content)
    assert payload["numerics"]["numerics_mode"] == "p1_legacy"
    assert payload["driver"] == "550.54.15"
    assert payload["environment"]["torch"]["version"] == str(torch.__version__)
    fields = event_numeric_fields(produced)
    assert fields["environment_capture_sha256"] == produced.capture_sha256
    assert fields["producer_sha"] == "a" * 40
    assert fields["numerics_mode"] == "p1_legacy"
    expected = {
        "cudnn_allow_tf32",
        "matmul_allow_tf32",
        "deterministic",
        "float32_matmul_precision",
        "device_name",
        "driver",
        "producer_sha",
    }
    assert expected <= set(fields)
    assert set(event_numeric_fields(None)) >= {"deterministic", "numerics_mode"}
    with pytest.raises(ValueError, match="invalid capture phase"):
        write_environment_capture("bad/phase", {}, directory=tmp_path)
