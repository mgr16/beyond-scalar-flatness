from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.functional_metrics.distances import all_distances, jensen_shannon_divergence
from src.functional_metrics.fused_eval import (
    FixedBatch,
    LossSpec,
    compute_base_outputs,
    evaluate_perturbation,
    fp64_sum_cpu,
)
from src.perturbations.direction_bank import DirectionBank
from src.perturbations.families import RelativeLayerwise


class CountingClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 3)
        self.forward_calls = 0

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return self.linear(inputs)


def test_identical_outputs_make_all_six_distances_zero() -> None:
    logits = torch.tensor([[100.0, -100.0, 0.0], [0.0, 0.0, 0.0]])
    metrics = all_distances(logits, logits.clone()).as_floats()
    assert set(metrics) == {"jsd", "l2_logits", "cos", "dmargin", "disagree", "kl_sym"}
    assert all(value == 0.0 for value in metrics.values())


def test_jsd_is_symmetric_and_bounded() -> None:
    generator = torch.Generator().manual_seed(4)
    first = 50.0 * torch.randn(32, 7, generator=generator)
    second = 50.0 * torch.randn(32, 7, generator=generator)
    forward = float(jensen_shannon_divergence(first, second))
    reverse = float(jensen_shannon_divergence(second, first))
    assert forward == pytest.approx(reverse, abs=2e-7)
    assert 0.0 <= forward <= math.log(2.0)


def test_fused_evaluator_uses_one_forward_and_fp64_aggregation() -> None:
    model = CountingClassifier()
    model.train()
    train_eval = FixedBatch(torch.randn(9, 4), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2]))
    probe = FixedBatch(torch.randn(5, 4))
    loss_spec = LossSpec(name="cross_entropy", label_smoothing=0.1)
    base = compute_base_outputs(model, train_eval, probe, loss_spec, run_id="tiny")
    assert model.forward_calls == 1
    assert base.train_losses.dtype == torch.float32
    assert model.training

    zero = RelativeLayerwise().sample(model, 0.0, 0, DirectionBank(seed=1, n_directions=1))
    row = evaluate_perturbation(model, zero, train_eval, probe, base, loss_spec)
    assert model.forward_calls == 2
    assert model.training
    assert row.delta_loss == 0.0
    distance_names = ("jsd", "l2_logits", "cos", "dmargin", "disagree", "kl_sym")
    assert all(row.as_dict()[name] == 0.0 for name in distance_names)


def test_brier_loss_is_per_example_fp32() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
    targets = torch.tensor([0, 1])
    losses = LossSpec(name="brier", label_smoothing=0.1).per_example(logits, targets)
    assert losses.shape == (2,)
    assert losses.dtype == torch.float32
    assert bool((losses >= 0).all())


def test_fp64_reduction_is_explicitly_on_cpu() -> None:
    values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    total = fp64_sum_cpu(values)
    assert total.device.type == "cpu"
    assert total.dtype == torch.float64
    assert float(total) == 6.0
