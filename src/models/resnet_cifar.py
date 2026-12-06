"""A standard ResNet-18 stem adapted to CIFAR-sized images."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from torch import Tensor, nn

from src.models.base import ModelBase, seeded_initialization


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    """Two-convolution residual block used by ResNet-18."""

    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        *,
        stride: int = 1,
        norm_layer: Callable[[int], nn.BatchNorm2d] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        self.conv1 = _conv3x3(in_planes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        if stride != 1 or in_planes != planes * self.expansion:
            self.downsample: nn.Module | None = nn.Sequential(
                _conv1x1(in_planes, planes * self.expansion, stride),
                norm_layer(planes * self.expansion),
            )
        else:
            self.downsample = None
        self.stride = stride

    def forward(self, inputs: Tensor) -> Tensor:
        identity = inputs
        hidden = self.relu(self.bn1(self.conv1(inputs)))
        hidden = self.bn2(self.conv2(hidden))
        if self.downsample is not None:
            identity = self.downsample(inputs)
        return cast(Tensor, self.relu(hidden + identity))


class ResNetCIFAR(ModelBase):
    """ResNet-18 with a 3x3 stride-1 stem and no ImageNet max-pool."""

    def __init__(
        self,
        num_classes: int = 10,
        *,
        in_channels: int = 3,
        layers: tuple[int, int, int, int] = (2, 2, 2, 2),
        zero_init_residual: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__(seed=seed)
        if num_classes <= 1:
            raise ValueError("num_classes must be at least two")
        if in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if len(layers) != 4 or any(blocks <= 0 for blocks in layers):
            raise ValueError("layers must contain four positive block counts")

        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self._in_planes = 64

        with seeded_initialization(seed):
            self.conv1 = nn.Conv2d(
                self.in_channels,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=False)
            self.layer1 = self._make_layer(64, layers[0], stride=1)
            self.layer2 = self._make_layer(128, layers[1], stride=2)
            self.layer3 = self._make_layer(256, layers[2], stride=2)
            self.layer4 = self._make_layer(512, layers[3], stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * BasicBlock.expansion, self.num_classes)
            self.reset_parameters(zero_init_residual=zero_init_residual)

    @property
    def classifier(self) -> nn.Linear:
        """Uniform classifier accessor shared with the smaller architectures."""

        return self.fc

    def _make_layer(self, planes: int, blocks: int, *, stride: int) -> nn.Sequential:
        layers: list[nn.Module] = [BasicBlock(self._in_planes, planes, stride=stride)]
        self._in_planes = planes * BasicBlock.expansion
        layers.extend(BasicBlock(self._in_planes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def reset_parameters(self, *, zero_init_residual: bool = False) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                if isinstance(module, nn.BatchNorm2d):
                    module.reset_running_stats()
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        if zero_init_residual:
            for module in self.modules():
                if isinstance(module, BasicBlock) and module.bn2.weight is not None:
                    nn.init.zeros_(module.bn2.weight)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"ResNetCIFAR expects NCHW input, got shape {tuple(inputs.shape)}")
        if inputs.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {inputs.shape[1]}")
        hidden = self.relu(self.bn1(self.conv1(inputs)))
        hidden = self.layer1(hidden)
        hidden = self.layer2(hidden)
        hidden = self.layer3(hidden)
        hidden = self.layer4(hidden)
        hidden = self.avgpool(hidden).flatten(start_dim=1)
        return cast(Tensor, self.fc(hidden))


def resnet18_cifar(*, num_classes: int = 10, in_channels: int = 3, seed: int = 0) -> ResNetCIFAR:
    """Build the canonical CIFAR ResNet-18."""

    return ResNetCIFAR(num_classes=num_classes, in_channels=in_channels, seed=seed)


ResNet18CIFAR = ResNetCIFAR


__all__ = ["BasicBlock", "ResNet18CIFAR", "ResNetCIFAR", "resnet18_cifar"]
