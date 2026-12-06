from __future__ import annotations

import random

import pytest

from src.utils.seeds import SeedDeriver, SeedError, derive_seed, seed_everything


def test_seed_derivation_has_a_stable_reference_vector() -> None:
    assert derive_seed(20260716, "0123456789abcdef", "training") == 4075719976
    assert derive_seed(20260716, "0123456789abcdef", "training", bits=64) == 16561927237900602664


def test_seed_derivation_is_reproducible_and_namespaced() -> None:
    deriver = SeedDeriver("run-1", master_seed=123)
    assert deriver.for_purpose("data_split") == deriver.for_purpose("data_split")
    assert deriver.for_purpose("data_split") != deriver.for_purpose("training")
    assert deriver.many("data_split", "training") == {
        "data_split": deriver.for_purpose("data_split"),
        "training": deriver.for_purpose("training"),
    }


def test_invalid_seed_requests_fail_loudly() -> None:
    with pytest.raises(SeedError, match="run_id"):
        derive_seed(1, "", "training")
    with pytest.raises(SeedError, match="purpose"):
        derive_seed(1, "run", "")
    with pytest.raises(SeedError, match="bits"):
        derive_seed(1, "run", "training", bits=65)
    with pytest.raises(SeedError, match="unique"):
        SeedDeriver("run").many("training", "training")


def test_seed_everything_without_optional_numeric_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_optional_module(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr("src.utils.seeds.importlib.import_module", missing_optional_module)
    first = seed_everything(123)
    draw = random.random()
    second = seed_everything(123)

    assert first == second == {"python": True, "numpy": False, "torch": False}
    assert draw == random.random()
