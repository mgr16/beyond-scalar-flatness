from __future__ import annotations

import math

import pandas as pd
import pytest
import torch
from torch import nn

from src.baselines import BASELINE_COLUMNS, compute_baselines
from src.baselines.hessian import (
    estimate_diagonal_fisher,
    hessian_trace_hutchinson,
    hessian_vector_product,
    lanczos,
    lanczos_largest_eigenvalue,
)
from src.baselines.norms import l2_path_norm, median_normalized_margin
from src.baselines.scalar_stability import (
    expected_functional_stability,
    functional_disagreement,
    functional_kl,
    local_entropy,
    local_volume,
)
from src.baselines.sharpness import (
    expected_sharpness,
    pac_bayes_sigma_from_profile,
    worst_case_sharpness,
)
from src.functional_metrics.fused_eval import FixedBatch, LossSpec


def test_double_backward_hvp_and_lanczos_match_analytic_hessian() -> None:
    hessian = torch.tensor(
        [[4.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, -1.0]],
        dtype=torch.float64,
    )
    parameter = nn.Parameter(torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64))

    def closure() -> torch.Tensor:
        return 0.5 * parameter @ hessian @ parameter

    vector = torch.tensor([0.2, -0.1, 0.7], dtype=torch.float64)
    product = hessian_vector_product(closure, (parameter,), vector)
    assert isinstance(product, torch.Tensor)
    torch.testing.assert_close(product, hessian @ vector, rtol=1e-12, atol=1e-12)

    expected = float(torch.linalg.eigvalsh(hessian)[-1])
    direct = lanczos(lambda value: hessian @ value, 3, iterations=20, seed=9)
    through_double_backward = lanczos_largest_eigenvalue(
        closure, (parameter,), iterations=20, seed=9
    )
    assert direct == pytest.approx(expected, rel=1e-11, abs=1e-11)
    assert through_double_backward == pytest.approx(expected, rel=1e-11, abs=1e-11)


def test_hutchinson_trace_is_exact_for_diagonal_quadratic() -> None:
    diagonal = torch.tensor([1.5, -0.25, 4.0, 2.25], dtype=torch.float64)
    parameter = nn.Parameter(torch.ones(4, dtype=torch.float64))

    def closure() -> torch.Tensor:
        return 0.5 * (diagonal * parameter.square()).sum()

    estimate = hessian_trace_hutchinson(closure, (parameter,), num_probes=16, seed=3)
    assert estimate == pytest.approx(float(diagonal.sum()), abs=1e-12)


def test_squared_weight_path_norm_is_exact_for_linear_network() -> None:
    model = nn.Sequential(
        nn.Linear(3, 2, bias=False),
        nn.ReLU(),
        nn.Linear(2, 1, bias=False),
    ).double()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, -2.0, 0.5], [3.0, 0.25, -1.0]]))
        model[2].weight.copy_(torch.tensor([[2.0, -0.5]]))
    first_mass = model[0].weight.square() @ torch.ones(3, dtype=torch.float64)
    expected = float(torch.sqrt((model[2].weight.square() @ first_mass).sum()).detach())
    assert l2_path_norm(model) == pytest.approx(expected, rel=1e-12)

    scalar_chain = nn.Sequential(
        nn.Linear(1, 1, bias=False),
        nn.ReLU(),
        nn.Linear(1, 1, bias=False),
    )
    with torch.no_grad():
        scalar_chain[0].weight.fill_(2.0)
        scalar_chain[2].weight.fill_(-3.0)
    product_of_layer_norms = float(
        (
            torch.linalg.vector_norm(scalar_chain[0].weight)
            * torch.linalg.vector_norm(scalar_chain[2].weight)
        ).detach()
    )
    assert l2_path_norm(scalar_chain) == pytest.approx(product_of_layer_norms)


def _profile() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "family": ["B"] * 6,
            "sigma": [0.01, 0.01, 0.03, 0.03, 0.1, 0.1],
            "replicate_id": [0] * 6,
            "delta_loss": [0.0, 0.02, 0.08, 0.12, 0.35, 0.45],
            "jsd": [0.001, 0.002, 0.01, 0.03, 0.1, 0.2],
            "kl_sym": [0.002, 0.004, 0.02, 0.06, 0.2, 0.4],
            "disagree": [0.0, 0.0, 0.25, 0.75, 0.5, 1.0],
        }
    )


def test_profile_scalar_baselines_reuse_middle_scale_samples() -> None:
    profile = _profile()
    assert expected_sharpness(profile) == pytest.approx(0.1)
    assert expected_functional_stability(profile) == pytest.approx(0.02)
    assert functional_kl(profile) == pytest.approx(0.04)
    assert functional_disagreement(profile) == pytest.approx(0.5)
    assert functional_disagreement(profile, sigma_mid=0.1) == pytest.approx(0.75)
    assert local_entropy([0.2, 0.2], beta=10.0) == pytest.approx(0.2)
    assert local_volume([0.0, 0.2], threshold=0.1) == pytest.approx(math.log(0.5))
    assert local_volume([0.2, 0.3], threshold=0.1, pseudocount=0.5) == pytest.approx(
        math.log(1.0 / 6.0)
    )
    assert pac_bayes_sigma_from_profile(profile) == pytest.approx(0.03, abs=2e-4)


def test_worst_case_sharpness_restores_parameters_and_mode() -> None:
    model = nn.Linear(1, 1, bias=False).double()
    model.train()
    with torch.no_grad():
        model.weight.fill_(1.0)
    pristine = model.weight.detach().clone()

    def closure() -> torch.Tensor:
        return 0.5 * model.weight.square().sum()

    value = worst_case_sharpness(model, closure, 0.05, steps=3)
    expected = 0.5 * (1.05**2 - 1.0)
    assert value == pytest.approx(expected, rel=1e-12)
    torch.testing.assert_close(model.weight, pristine, rtol=0.0, atol=0.0)
    assert model.training


def test_diagonal_fisher_matches_explicit_per_example_gradients() -> None:
    model = nn.Linear(2, 2, bias=False).double()
    inputs = torch.tensor([[1.0, -0.5], [0.25, 2.0]], dtype=torch.float64)
    targets = torch.tensor([0, 1])
    estimate = estimate_diagonal_fisher(model, inputs, targets, LossSpec(), max_examples=2)
    explicit = torch.zeros_like(model.weight)
    for index in range(2):
        loss = torch.nn.functional.cross_entropy(
            model(inputs[index : index + 1]).float(), targets[index : index + 1]
        )
        (gradient,) = torch.autograd.grad(loss, (model.weight,))
        explicit += gradient.square()
    explicit /= 2
    torch.testing.assert_close(estimate["weight"], explicit)
    assert estimate["weight"].device == model.weight.device
    assert estimate["weight"].dtype == model.weight.dtype


def test_complete_baseline_schema_and_normalized_margin() -> None:
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0]]))
    train_eval = FixedBatch(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        torch.tensor([0, 1, 0]),
    )
    values = compute_baselines(
        model,
        train_eval,
        profile=_profile(),
        sigma_mid=0.03,
        hessian_max_examples=3,
        lanczos_iterations=4,
        hutchinson_probes=2,
        sharpness_steps=1,
        seed=5,
    )
    assert tuple(values) == BASELINE_COLUMNS
    assert values["baseline_functional_disagreement_sigma_mid"] == pytest.approx(0.5)
    at_stratum_mid = compute_baselines(
        model,
        train_eval,
        profile=_profile(),
        sigma_mid=0.1,
        hessian_max_examples=3,
        lanczos_iterations=4,
        hutchinson_probes=2,
        sharpness_steps=1,
        seed=5,
    )
    assert at_stratum_mid["baseline_expected_sharpness_sigma_mid"] == pytest.approx(0.4)
    assert at_stratum_mid["baseline_functional_stability_jsd_sigma_mid"] == pytest.approx(0.15)
    assert all(name.startswith("baseline_") for name in values)
    assert all(math.isfinite(value) for value in values.values())

    logits = torch.tensor([[3.0, 1.0], [1.0, 3.0]])
    targets = torch.tensor([0, 0])
    assert median_normalized_margin(logits, targets) == pytest.approx(0.0, abs=1e-7)
