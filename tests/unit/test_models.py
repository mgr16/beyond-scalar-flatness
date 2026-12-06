from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from src.models import MLP, ResNetCIFAR, SmallCNN, SmallCNNBN, create_model  # noqa: E402


@pytest.mark.torch
@pytest.mark.parametrize(
    ("factory", "shape", "classes"),
    [
        (lambda seed: MLP(seed=seed), (3, 1, 28, 28), 10),
        (lambda seed: SmallCNN(seed=seed), (3, 1, 28, 28), 10),
        (lambda seed: SmallCNNBN(seed=seed), (3, 1, 28, 28), 10),
        (lambda seed: ResNetCIFAR(seed=seed), (2, 3, 32, 32), 10),
    ],
)
def test_shapes_seeded_initialization_and_forward(factory, shape, classes) -> None:
    first = factory(41).eval()
    second = factory(41).eval()
    different = factory(42).eval()

    assert torch.equal(first.param_vector(), second.param_vector())
    assert not torch.equal(first.param_vector(), different.param_vector())
    inputs = torch.linspace(-1.0, 1.0, torch.tensor(shape).prod().item()).reshape(shape)
    with torch.no_grad():
        first_output = first(inputs)
        second_output = first(inputs)
    assert first_output.shape == (shape[0], classes)
    assert torch.equal(first_output, second_output)
    assert not any(isinstance(module, nn.Dropout) for module in first.modules())


@pytest.mark.torch
def test_parameter_vector_round_trip_and_layer_masks() -> None:
    model = MLP(input_dim=12, num_classes=3, hidden_dims=(7, 5), seed=7)
    original = model.param_vector()
    replacement = torch.linspace(-0.5, 0.5, original.numel(), dtype=torch.float64)
    returned = model.load_vector(replacement)

    assert returned is model
    assert torch.equal(model.param_vector(), replacement.float())
    masks = model.layer_masks()
    assert tuple(masks) == ("fc1", "fc2", "classifier")
    stacked = torch.stack(list(masks.values()))
    assert torch.all(stacked.sum(dim=0) == 1)
    assert int(stacked.sum().item()) == model.parameter_count()

    model.load_vector(original)
    assert torch.equal(model.param_vector(), original)
    with pytest.raises(ValueError, match="expected"):
        model.load_vector(original[:-1])


@pytest.mark.torch
def test_batchnorm_buffers_are_not_in_parameter_vector_or_masks() -> None:
    model = SmallCNNBN(seed=3)
    parameter_values = model.parameter_count()
    buffer_values = sum(buffer.numel() for buffer in model.buffers())
    assert buffer_values > 0
    assert model.param_vector().numel() == parameter_values
    assert sum(int(mask.sum().item()) for mask in model.layer_masks().values()) == parameter_values


@pytest.mark.torch
def test_registry_accepts_input_shapes_and_aliases() -> None:
    mlp = create_model("mlp-512", input_shape=(1, 28, 28), n_classes=4, seed=2)
    cnn = create_model("small-cnn", input_shape=(3, 32, 32), num_classes=6, seed=2)
    assert isinstance(mlp, MLP)
    assert mlp.input_dim == 784
    assert mlp.num_classes == 4
    assert isinstance(cnn, SmallCNN)
    assert cnn.in_channels == 3
    assert cnn.num_classes == 6


@pytest.mark.torch
def test_seeded_construction_does_not_consume_caller_rng() -> None:
    torch.manual_seed(123)
    expected = torch.rand(4)
    torch.manual_seed(123)
    MLP(input_dim=4, num_classes=2, hidden_dims=(3, 3), seed=999)
    observed = torch.rand(4)
    assert torch.equal(observed, expected)
