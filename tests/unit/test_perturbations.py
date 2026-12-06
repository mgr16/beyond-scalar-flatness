from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.perturbations.direction_bank import DirectionBank, cpu_l2_norm, parameter_groups
from src.perturbations.families import (
    AbsoluteIsotropic,
    DiagonalFisher,
    RelativeLayerwise,
    applied,
)


class TinyBNNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 5)
        self.bn1 = nn.BatchNorm1d(5)
        self.fc2 = nn.Linear(5, 3)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.bn1(self.fc1(inputs))))


def test_direction_bank_and_crn_are_reproducible() -> None:
    model = TinyBNNet()
    first = DirectionBank(run_id="same", n_directions=3)
    second = DirectionBank(run_id="same", n_directions=3)
    other = DirectionBank(run_id="other", n_directions=3)

    first_direction = first.direction(model, 1)
    second_direction = second.direction(model, 1)
    other_direction = other.direction(model, 1)
    assert all(
        torch.equal(first_direction[name], second_direction[name]) for name in first_direction
    )
    assert any(
        not torch.equal(first_direction[name], other_direction[name]) for name in first_direction
    )

    low = RelativeLayerwise().sample(model, 0.03, 1, first)
    high = RelativeLayerwise().sample(model, 0.3, 1, first)
    for name in low:
        torch.testing.assert_close(high[name], 10.0 * low[name], rtol=1e-6, atol=1e-8)


def test_direction_bank_honours_registered_direction_seeds() -> None:
    model = TinyBNNet()
    registered = DirectionBank(run_id="run", n_directions=2, direction_seeds=(11, 22))
    same = DirectionBank(run_id="different", n_directions=2, direction_seeds=(11, 22))
    assert registered.direction_seed(1) == 22
    first = registered.direction(model, 1)
    second = same.direction(model, 1)
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_family_b_layer_norms_are_exact() -> None:
    model = TinyBNNet()
    delta = RelativeLayerwise().sample(model, 0.1, 0, DirectionBank(seed=9, n_directions=1))
    parameters = dict(model.named_parameters())
    for layer, names in parameter_groups(model).items():
        theta_norm = math.sqrt(
            sum(float(parameters[name].detach().double().square().sum()) for name in names)
        )
        assert delta.layer_norms(model)[layer] == pytest.approx(
            0.1 * theta_norm, rel=1e-6, abs=1e-12
        )


def test_trainable_bn_affines_included_but_buffers_excluded() -> None:
    model = TinyBNNet().eval()
    delta = AbsoluteIsotropic().sample(model, 0.01, 0, DirectionBank(seed=3, n_directions=1))
    assert {"bn1.weight", "bn1.bias"} <= set(delta)
    assert not ({"bn1.running_mean", "bn1.running_var"} & set(delta))
    buffers = {name: value.clone() for name, value in model.named_buffers()}
    with applied(model, delta):
        assert all(torch.equal(value, buffers[name]) for name, value in model.named_buffers())
    assert all(torch.equal(value, buffers[name]) for name, value in model.named_buffers())


def test_applied_restores_bit_exactly_after_exception() -> None:
    model = TinyBNNet()
    original = {name: value.clone() for name, value in model.state_dict().items()}
    delta = RelativeLayerwise().sample(model, 0.3, 0, DirectionBank(seed=7, n_directions=1))
    with pytest.raises(RuntimeError, match="deliberate"), applied(model, delta):
        assert any(
            not torch.equal(value, original[name])
            for name, value in model.state_dict().items()
            if name in delta
        )
        raise RuntimeError("deliberate")
    assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())


def test_fisher_family_matches_expected_b_norm() -> None:
    model = TinyBNNet()
    fisher = {
        name: torch.linspace(0.0, 1.0, parameter.numel()).reshape_as(parameter)
        for name, parameter in model.named_parameters()
    }
    delta = DiagonalFisher(fisher).sample(model, 0.2, 0, DirectionBank(seed=11, n_directions=1))
    theta_norm = math.sqrt(
        sum(float(parameter.detach().double().square().sum()) for parameter in model.parameters())
    )
    assert delta.total_norm() == pytest.approx(0.2 * theta_norm, rel=1e-6)


def test_parameter_norm_reduction_uses_cpu_fp64() -> None:
    value = torch.tensor([3.0, 4.0], dtype=torch.float32)
    assert cpu_l2_norm([value]) == 5.0
