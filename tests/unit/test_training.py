from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from src.models import MLP  # noqa: E402
from src.training import (  # noqa: E402
    LossSpec,
    MatchedLossConfig,
    TrainingConfig,
    classification_loss,
    train,
    train_to_matched_loss,
)
from src.training.train import _restore_rng_state  # noqa: E402


def _dataset() -> TensorDataset:
    generator = torch.Generator().manual_seed(91)
    inputs = torch.randn(32, 4, generator=generator)
    targets = (inputs[:, 0] + 0.5 * inputs[:, 1] > 0).long()
    return TensorDataset(inputs, targets)


def _loader(seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(_dataset(), batch_size=8, shuffle=True, generator=generator)


def _tiny_model(seed: int = 12) -> MLP:
    return MLP(input_dim=4, num_classes=2, hidden_dims=(8, 8), seed=seed)


def _config(*, optimizer: str = "sgd", epochs: int = 2) -> TrainingConfig:
    return TrainingConfig(
        epochs=epochs,
        optimizer=optimizer,
        lr=0.05 if optimizer == "sgd" else 0.01,
        momentum=0.9,
        weight_decay=1e-3,
        seed=88,
        device="cpu",
        deterministic=True,
    )


@pytest.mark.torch
def test_ce_label_smoothing_and_brier() -> None:
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0]])
    targets = torch.tensor([0, 1])
    ce = classification_loss(logits, targets, "ce")
    smoothed = classification_loss(logits, targets, LossSpec("ls", 0.1))
    brier = classification_loss(logits, targets, "brier")
    probabilities = logits.softmax(dim=-1)
    expected_brier = (
        (probabilities - torch.nn.functional.one_hot(targets, 2).float())
        .square()
        .sum(dim=-1)
        .mean()
    )
    assert smoothed > ce
    assert torch.allclose(brier, expected_brier)


@pytest.mark.torch
@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
def test_two_epoch_cpu_run_is_bitwise_reproducible(tmp_path: Path, optimizer: str) -> None:
    first = _tiny_model()
    second = _tiny_model()
    first_result = train(first, _loader(4), _config(optimizer=optimizer), tmp_path / "first")
    second_result = train(second, _loader(4), _config(optimizer=optimizer), tmp_path / "second")

    assert torch.equal(first.param_vector(), second.param_vector())
    assert first_result.history == second_result.history
    assert first_result.metrics["status"] == "done"
    assert second_result.metrics["amp_enabled"] is False


@pytest.mark.torch
def test_resume_matches_uninterrupted_run_bit_for_bit(tmp_path: Path) -> None:
    config = _config(epochs=2)
    full_model = _tiny_model()
    full = train(full_model, _loader(17), config, tmp_path / "full")

    resumed_model = _tiny_model()
    partial = train(
        resumed_model,
        _loader(17),
        config,
        tmp_path / "resumed",
        max_epochs_this_call=1,
    )
    assert partial.epochs_completed == 1
    assert partial.metrics["status"] == "paused"
    resumed = train(
        resumed_model,
        _loader(17),
        config,
        tmp_path / "resumed",
        resume=True,
    )

    assert resumed.resumed
    assert resumed.epochs_completed == 2
    assert resumed.history == full.history
    assert torch.equal(resumed_model.param_vector(), full_model.param_vector())
    rows = [json.loads(line) for line in resumed.log_path.read_text().splitlines()]
    assert sum(row["event"] == "environment" for row in rows) == 1
    epoch_rows = [row for row in rows if row["event"] == "epoch_end"]
    assert [row["epoch"] for row in epoch_rows] == [1, 2]


@pytest.mark.torch
def test_cuda_rng_restore_normalizes_checkpoint_tensors_to_cpu_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    restored: list[torch.Tensor] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.extend)

    _restore_rng_state({"cuda": [torch.tensor([1, 2, 3], dtype=torch.int64)]})

    assert len(restored) == 1
    assert restored[0].device.type == "cpu"
    assert restored[0].dtype == torch.uint8
    assert restored[0].tolist() == [1, 2, 3]


@pytest.mark.torch
def test_checkpoint_and_metrics_are_fp32_and_structured(tmp_path: Path) -> None:
    model = _tiny_model()
    result = train(model, _loader(2), _config(epochs=1), tmp_path)
    checkpoint = torch.load(result.checkpoint_path, map_location="cpu", weights_only=False)
    floating_tensors = [
        value for value in checkpoint["model_state_dict"].values() if value.is_floating_point()
    ]
    assert floating_tensors
    assert all(value.dtype == torch.float32 for value in floating_tensors)
    assert {"python", "platform", "torch", "pip_freeze"} <= checkpoint["environment"].keys()
    metrics = json.loads(result.metrics_path.read_text())
    assert metrics["epochs_completed"] == 1
    assert {"train_loss", "train_ce", "train_accuracy"} <= metrics.keys()


@pytest.mark.torch
def test_matched_loss_stops_on_unsmoothed_ce_threshold(tmp_path: Path) -> None:
    result = train_to_matched_loss(
        _tiny_model(),
        _loader(9),
        TrainingConfig(
            epochs=99,
            lr=0.01,
            loss="brier",
            label_smoothing=0.1,
            seed=5,
        ),
        tmp_path,
        matched_config=MatchedLossConfig(target_ce=10.0, max_epochs=5),
    )
    assert result.epochs_completed == 1
    assert result.stopped_early
    assert result.metrics["target_reached"] is True
    assert result.metrics["train_ce"] <= 10.0
