from __future__ import annotations

import pytest
import torch

from src.models import MLP, ResNetCIFAR, SmallCNN, SmallCNNBN
from src.perturbations.symmetry import (
    bn_consistent_rescale,
    permute_neurons,
    relu_rescale,
)


@pytest.mark.parametrize("alpha", [0.5, 2.0, 10.0])
def test_mlp_relu_rescaling_preserves_logits(alpha: float) -> None:
    model = MLP(input_dim=12, num_classes=4, hidden_dims=(9, 7), seed=4).eval()
    inputs = torch.randn(11, 12)
    baseline = model(inputs)
    transformed = relu_rescale(model, alpha).eval()
    torch.testing.assert_close(transformed(inputs), baseline, rtol=0.0, atol=1e-5)


def test_mlp_neuron_permutation_preserves_logits() -> None:
    model = MLP(input_dim=12, num_classes=4, hidden_dims=(9, 7), seed=4).eval()
    inputs = torch.randn(11, 12)
    baseline = model(inputs)
    transformed = permute_neurons(model, seed=19).eval()
    torch.testing.assert_close(transformed(inputs), baseline, rtol=0.0, atol=1e-5)


def test_cnn_channel_symmetries_preserve_logits() -> None:
    model = SmallCNN(in_channels=1, num_classes=4, seed=5).eval()
    inputs = torch.randn(3, 1, 16, 16)
    baseline = model(inputs)
    permuted = permute_neurons(model, seed=20).eval()
    rescaled = relu_rescale(model, 10.0).eval()
    torch.testing.assert_close(permuted(inputs), baseline, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(rescaled(inputs), baseline, rtol=0.0, atol=1e-5)


def test_bn_cnn_permutation_preserves_logits() -> None:
    model = SmallCNNBN(in_channels=1, num_classes=4, seed=5).eval()
    inputs = torch.randn(3, 1, 16, 16)
    transformed = permute_neurons(model, seed=22).eval()
    torch.testing.assert_close(transformed(inputs), model(inputs), rtol=0.0, atol=1e-5)


def test_resnet_permutation_and_bn_scaling_preserve_logits() -> None:
    model = ResNetCIFAR(num_classes=4, seed=6).eval()
    inputs = torch.randn(2, 3, 8, 8)
    baseline = model(inputs)
    permuted = permute_neurons(model, seed=23).eval()
    bn_rescaled = bn_consistent_rescale(model, 10.0).eval()
    torch.testing.assert_close(permuted(inputs), baseline, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(bn_rescaled(inputs), baseline, rtol=0.0, atol=1e-5)
