"""Two-hidden-layer MLP used for Fashion-MNIST and tabular controls."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

from torch import Tensor, nn

from src.models.base import ModelBase, seeded_initialization


class MLP(ModelBase):
    """A dropout-free ``512 x 512`` ReLU multilayer perceptron."""

    def __init__(
        self,
        input_dim: int = 28 * 28,
        num_classes: int = 10,
        *,
        hidden_dims: Sequence[int] = (512, 512),
        seed: int = 0,
    ) -> None:
        super().__init__(seed=seed)
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if num_classes <= 1:
            raise ValueError("num_classes must be at least two")
        if len(hidden_dims) != 2 or any(width <= 0 for width in hidden_dims):
            raise ValueError("hidden_dims must contain exactly two positive widths")

        first_width, second_width = (int(width) for width in hidden_dims)
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dims = (first_width, second_width)

        with seeded_initialization(seed):
            self.fc1 = nn.Linear(self.input_dim, first_width)
            self.fc2 = nn.Linear(first_width, second_width)
            self.classifier = nn.Linear(second_width, self.num_classes)
            self.reset_parameters()

    @property
    def hidden_layers(self) -> tuple[nn.Linear, nn.Linear]:
        """Hidden layers in forward order (without duplicate registration)."""

        return self.fc1, self.fc2

    def reset_parameters(self) -> None:
        """Apply PyTorch's deterministic default linear initialization."""

        for module in (self.fc1, self.fc2, self.classifier):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            if module.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(module.bias, -bound, bound)

    def forward(self, inputs: Tensor) -> Tensor:
        flattened = inputs.flatten(start_dim=1)
        if flattened.shape[1] != self.input_dim:
            raise ValueError(f"expected {self.input_dim} input features, got {flattened.shape[1]}")
        hidden = nn.functional.relu(self.fc1(flattened), inplace=False)
        hidden = nn.functional.relu(self.fc2(hidden), inplace=False)
        return cast(Tensor, self.classifier(hidden))


MLP512 = MLP


__all__ = ["MLP", "MLP512"]
