"""Small four-convolution image classifier, with an optional BN sensitivity."""

from __future__ import annotations

import math
from typing import cast

from torch import Tensor, nn

from src.models.base import ModelBase, seeded_initialization


class SmallCNN(ModelBase):
    """Four convolutions followed by global average pooling.

    The canonical model has no BatchNorm.  Passing ``batch_norm=True`` creates
    the preregistered sensitivity variant while retaining identical channel
    widths and control flow.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        *,
        batch_norm: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__(seed=seed)
        if in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if num_classes <= 1:
            raise ValueError("num_classes must be at least two")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.batch_norm = bool(batch_norm)

        with seeded_initialization(seed):
            # Bias is unnecessary immediately before BN, but retaining it in
            # both variants makes their parameterization directly comparable.
            self.conv1 = nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
            self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
            if self.batch_norm:
                self.bn1: nn.Module = nn.BatchNorm2d(64)
                self.bn2: nn.Module = nn.BatchNorm2d(128)
                self.bn3: nn.Module = nn.BatchNorm2d(128)
                self.bn4: nn.Module = nn.BatchNorm2d(256)
            else:
                self.bn1 = nn.Identity()
                self.bn2 = nn.Identity()
                self.bn3 = nn.Identity()
                self.bn4 = nn.Identity()
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Linear(256, self.num_classes)
            self.reset_parameters()

    @property
    def convolutional_layers(self) -> tuple[nn.Conv2d, nn.Conv2d, nn.Conv2d, nn.Conv2d]:
        return self.conv1, self.conv2, self.conv3, self.conv4

    def reset_parameters(self) -> None:
        for convolution in self.convolutional_layers:
            nn.init.kaiming_normal_(convolution.weight, mode="fan_out", nonlinearity="relu")
            if convolution.bias is not None:
                nn.init.zeros_(convolution.bias)
        for normalization in (self.bn1, self.bn2, self.bn3, self.bn4):
            if isinstance(normalization, nn.BatchNorm2d):
                nn.init.ones_(normalization.weight)
                nn.init.zeros_(normalization.bias)
                normalization.reset_running_stats()
        nn.init.kaiming_uniform_(self.classifier.weight, a=math.sqrt(5))
        if self.classifier.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.classifier.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.classifier.bias, -bound, bound)

    @staticmethod
    def _activation(inputs: Tensor, normalization: nn.Module) -> Tensor:
        return nn.functional.relu(normalization(inputs), inplace=False)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"SmallCNN expects NCHW input, got shape {tuple(inputs.shape)}")
        if inputs.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {inputs.shape[1]}")

        hidden = self._activation(self.conv1(inputs), self.bn1)
        hidden = self.pool(self._activation(self.conv2(hidden), self.bn2))
        hidden = self._activation(self.conv3(hidden), self.bn3)
        hidden = self.pool(self._activation(self.conv4(hidden), self.bn4))
        hidden = self.avgpool(hidden).flatten(start_dim=1)
        return cast(Tensor, self.classifier(hidden))


class SmallCNNBN(SmallCNN):
    """Named constructor for the preregistered BatchNorm sensitivity model."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10, *, seed: int = 0) -> None:
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            batch_norm=True,
            seed=seed,
        )


CNNSmall = SmallCNN


__all__ = ["CNNSmall", "SmallCNN", "SmallCNNBN"]
