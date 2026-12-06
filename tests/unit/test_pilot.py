from __future__ import annotations

import json
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from scripts import build_profiles, train_grid
from scripts.build_profiles import _append_runtime, _discover_run_ids, _stratified_subset
from src.evaluation.outcomes import _binned_smooth_accuracy, smooth_ece
from src.experiments.pilot import build_pilot_cells
from src.experiments.pilot_runner import (
    plan_pilot_runs,
    select_matched_cells,
    select_nonconverged_runs,
)
from src.utils.registry import RunStatus


def test_pilot_lhs_is_unique_and_balanced() -> None:
    cells, attempt = build_pilot_cells()
    rows = [
        tuple(value for key, value in cell.as_dict().items() if key != "cell_id") for cell in cells
    ]
    assert len(cells) == len(set(rows)) == 64
    assert attempt == 282
    for name in (
        "architecture",
        "optimizer",
        "lr_level",
        "weight_decay",
        "batch_size",
        "label_smoothing",
        "label_noise",
        "n_train",
    ):
        assert sorted(Counter(getattr(cell, name) for cell in cells).values()) == [32, 32]


def test_pilot_plan_has_frozen_population_and_matched_pairs() -> None:
    raw = yaml.safe_load(Path("experiments/pilot.yaml").read_text(encoding="utf-8"))
    plans, attempt = plan_pilot_runs(raw)
    roles = Counter(plan.metadata["population_role"] for plan in plans)
    assert roles == {"canonical": 192, "matched_loss": 16}
    assert attempt == 282
    assert (
        len({(plan.cell_id, plan.seed, plan.metadata["population_role"]) for plan in plans}) == 208
    )

    cells, _ = build_pilot_cells()
    matched = select_matched_cells(cells)
    pairs: dict[str, set[float]] = {}
    for cell, pair_id, _ in matched:
        pairs.setdefault(pair_id, set()).add(cell.label_noise)
    assert len(pairs) == 8
    assert all(levels == {0.0, 0.2} for levels in pairs.values())


def test_register_only_is_forwarded_to_pilot_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_run_pilot(config: dict[str, Any], **kwargs: Any) -> None:
        calls.append({"config": config, **kwargs})

    monkeypatch.setattr(sys, "argv", ["train_grid.py", "--experiment", "pilot", "--register-only"])
    monkeypatch.setattr(train_grid, "_load_experiment", lambda _: {"experiment": "pilot"})
    monkeypatch.setattr(train_grid, "_exclusive_grid_lock", lambda _: nullcontext())
    monkeypatch.setattr(train_grid, "_code_sha", lambda: "test-sha")
    monkeypatch.setattr(train_grid, "run_pilot", fake_run_pilot)

    train_grid.main()

    assert calls == [
        {
            "config": {"experiment": "pilot"},
            "code_sha": "test-sha",
            "resume": False,
            "requeue_running": False,
            "register_only": True,
        }
    ]


def test_nonconverged_control_is_balanced_by_architecture_and_noise() -> None:
    records = []
    for architecture in ("mlp", "cnn_small"):
        for noise in (0.0, 0.2):
            for index in range(8):
                records.append(
                    SimpleNamespace(
                        run_id=f"{architecture}-{noise}-{index}",
                        stratum=f"fmnist-{architecture}",
                        seed=index % 3,
                        cell_id=f"cell-{index}",
                        config={"label_noise": noise},
                        metadata={"population_role": "canonical"},
                    )
                )
    selected = select_nonconverged_runs(records, 16)
    assert len(selected) == 16
    for architecture in ("mlp", "cnn_small"):
        for noise in (0.0, 0.2):
            prefix = f"{architecture}-{noise}-"
            assert sum(run_id.startswith(prefix) for run_id in selected) == 4


def test_profile_run_ids_path_is_ordered_and_deduplicated(tmp_path: Path) -> None:
    path = tmp_path / "ids.json"
    path.write_text('["b", "a", "b"]', encoding="utf-8")
    assert _discover_run_ids({"run_ids_path": str(path)}, None) == ["b", "a"]


def test_profile_population_is_frozen_before_exclusion_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_ids = [f"run-{index:03d}" for index in range(208)]
    excluded = run_ids[150]
    path = tmp_path / "pilot_run_ids.json"
    path.write_text(json.dumps(run_ids), encoding="utf-8")
    raw = {
        "experiment": "pilot",
        "run_ids_path": str(path),
        "pilot_exclusions_path": str(tmp_path / "pilot_exclusions.json"),
    }
    records = {
        run_id: SimpleNamespace(
            run_id=run_id,
            status=RunStatus.FAILED if run_id == excluded else RunStatus.DONE,
            config={"experiment": "pilot"},
            code_sha="excluded-sha" if run_id == excluded else "eligible-sha",
            stratum="cnn" if index % 2 else "mlp",
        )
        for index, run_id in enumerate(run_ids)
    }

    class FakeRegistry:
        def require(self, run_id: str) -> Any:
            return records[run_id]

        def records(self) -> list[Any]:
            return list(records.values())

    registry = FakeRegistry()
    monkeypatch.setattr(
        build_profiles,
        "load_pilot_exclusions",
        lambda *_args: {excluded: object()},
    )
    manifest, eligible, queue, exclusions = build_profiles._resolve_population(
        raw,
        None,
        registry,  # type: ignore[arg-type]
    )

    assert manifest == run_ids
    assert queue == eligible
    assert excluded not in eligible
    assert exclusions == {excluded}
    observed: list[str] = []
    monkeypatch.setattr(
        build_profiles,
        "require_training_code_sha",
        lambda sha: observed.append(sha) or sha,
    )
    assert (
        build_profiles._require_eligible_code_sha(
            registry,  # type: ignore[arg-type]
            eligible,
        )
        == "eligible-sha"
    )
    assert observed == ["eligible-sha"]

    with pytest.raises(RuntimeError, match="global precondition subset"):
        build_profiles._frozen_profile_subsets(
            manifest,
            {manifest[0]},
            registry,  # type: ignore[arg-type]
            precond_subset=30,
            replicate_selection=None,
        )
    with pytest.raises(RuntimeError, match="per-stratum replicate subset"):
        build_profiles._frozen_profile_subsets(
            manifest,
            {manifest[0]},
            registry,  # type: ignore[arg-type]
            precond_subset=0,
            replicate_selection=(3, 30),
        )

    path.write_text(json.dumps([*run_ids[:-1], run_ids[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        build_profiles._frozen_pilot_run_ids(raw)

    path.write_text(json.dumps(run_ids), encoding="utf-8")
    records[run_ids[10]].status = RunStatus.PENDING
    with pytest.raises(RuntimeError, match="not done"):
        build_profiles._resolve_population(
            raw,
            None,
            registry,  # type: ignore[arg-type]
        )


def test_icc_replicate_selection_is_per_stratum() -> None:
    run_ids = ["m0", "c0", "m1", "c1", "m2", "c2"]
    strata = {run_id: ("mlp" if run_id.startswith("m") else "cnn") for run_id in run_ids}
    assert _stratified_subset(run_ids, strata, per_stratum=2) == {"m0", "m1", "c0", "c1"}


def test_profile_runtime_ledger_is_append_only_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "runtime.jsonl"
    _append_runtime(path, {"run_id": "a", "rows_added": 4, "elapsed_seconds": 1.5})
    _append_runtime(path, {"run_id": "a", "rows_added": 0, "elapsed_seconds": 0.1})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert '"rows_added": 4' in lines[0]
    assert '"rows_added": 0' in lines[1]


def test_large_smooth_ece_uses_bounded_grid_approximation() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(4_097, 4))
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    labels = rng.integers(0, 4, size=probabilities.shape[0])
    value = smooth_ece(probabilities, labels)
    assert np.isfinite(value)
    assert 0.0 <= value <= 1.0


def test_binned_smooth_ece_matches_exact_estimator() -> None:
    rng = np.random.default_rng(19)
    logits = rng.normal(size=(1_000, 5))
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    labels = rng.integers(0, 5, size=probabilities.shape[0])
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == labels).astype(np.float64)
    bandwidth = 0.05
    exact = smooth_ece(probabilities, labels, bandwidth=bandwidth)
    approximate_accuracy = _binned_smooth_accuracy(confidence, correct, bandwidth)
    approximate = float(np.mean(np.abs(approximate_accuracy - confidence)))
    assert abs(approximate - exact) < 2e-3
