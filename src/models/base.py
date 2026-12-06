"""Shared model utilities.

The perturbation code treats a model's trainable parameters as one stable
vector.  :class:`ModelBase` owns that contract and deliberately ignores
buffers (in particular BatchNorm running statistics).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypeVar

import torch
from torch import Tensor, nn

ModelT = TypeVar("ModelT", bound="ModelBase")


@contextmanager
def seeded_initialization(seed: int) -> Iterator[None]:
    """Run module construction/reset with a local, reproducible CPU RNG.

    ``fork_rng`` restores the caller's RNG state on exit.  Model creation is
    therefore deterministic without unexpectedly consuming randomness that a
    data split or a sampler may rely on later.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be a non-negative integer")
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    with torch.random.fork_rng(devices=[], enabled=True):
        torch.manual_seed(seed)
        yield


class ModelBase(nn.Module):
    """Base class exposing the canonical parameter-vector API."""

    init_seed: int

    def __init__(self, *, seed: int = 0) -> None:
        super().__init__()
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be a non-negative integer")
        if seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.init_seed = seed

    def _selected_named_parameters(
        self, *, trainable_only: bool = True
    ) -> list[tuple[str, nn.Parameter]]:
        parameters = list(self.named_parameters())
        if trainable_only:
            parameters = [
                (name, parameter) for name, parameter in parameters if parameter.requires_grad
            ]
        return parameters

    def param_vector(self, *, trainable_only: bool = True) -> Tensor:
        """Return a detached copy of parameters in ``named_parameters`` order.

        The copy cannot alias model storage, which makes it safe to retain as
        the unperturbed reference while parameters are modified in-place.
        """

        parameters = self._selected_named_parameters(trainable_only=trainable_only)
        if not parameters:
            return torch.empty(0)
        return torch.cat([parameter.detach().reshape(-1) for _, parameter in parameters]).clone()

    def load_vector(self: ModelT, vector: Tensor, *, trainable_only: bool = True) -> ModelT:
        """Copy a flat parameter vector into the model and return ``self``.

        Shape is checked before any parameter is changed, so a bad vector
        cannot leave a partially updated model behind.  Source dtype/device
        may differ; every slice is converted to its destination parameter.
        """

        if not isinstance(vector, Tensor):
            raise TypeError("vector must be a torch.Tensor")
        if vector.ndim != 1:
            raise ValueError(f"vector must be one-dimensional, got shape {tuple(vector.shape)}")

        parameters = self._selected_named_parameters(trainable_only=trainable_only)
        expected = sum(parameter.numel() for _, parameter in parameters)
        if vector.numel() != expected:
            raise ValueError(f"parameter vector has {vector.numel()} values; expected {expected}")

        offset = 0
        with torch.no_grad():
            for _, parameter in parameters:
                next_offset = offset + parameter.numel()
                value = vector[offset:next_offset].view_as(parameter)
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
                offset = next_offset
        return self

    def parameter_count(self, *, trainable_only: bool = True) -> int:
        """Count model parameters, excluding buffers."""

        return sum(
            parameter.numel()
            for _, parameter in self._selected_named_parameters(trainable_only=trainable_only)
        )

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        """Compatibility alias for :meth:`parameter_count`."""

        return self.parameter_count(trainable_only=trainable_only)

    def num_params(self, *, trainable_only: bool = True) -> int:
        """Short compatibility alias for :meth:`parameter_count`."""

        return self.parameter_count(trainable_only=trainable_only)

    @property
    def num_parameters(self) -> int:
        """Number of trainable scalar parameters."""

        return self.parameter_count()

    def named_parameter_slices(self, *, trainable_only: bool = True) -> OrderedDict[str, slice]:
        """Map every parameter name to its half-open slice in ``param_vector``."""

        result: OrderedDict[str, slice] = OrderedDict()
        offset = 0
        for name, parameter in self._selected_named_parameters(trainable_only=trainable_only):
            next_offset = offset + parameter.numel()
            result[name] = slice(offset, next_offset)
            offset = next_offset
        return result

    def parameter_slices(self, *, trainable_only: bool = True) -> OrderedDict[str, slice]:
        """Map owning module/layer names to contiguous vector slices.

        Weight and bias belonging to the same module form one layer.  All
        architectures in this repository register those tensors contiguously.
        A clear error is raised for a custom model that violates that property.
        """

        named_slices = self.named_parameter_slices(trainable_only=trainable_only)
        grouped: OrderedDict[str, list[slice]] = OrderedDict()
        for parameter_name, parameter_slice in named_slices.items():
            module_name, separator, _ = parameter_name.rpartition(".")
            layer_name = module_name if separator else f"<root>:{parameter_name}"
            grouped.setdefault(layer_name, []).append(parameter_slice)

        result: OrderedDict[str, slice] = OrderedDict()
        for layer_name, slices in grouped.items():
            start = slices[0].start
            stop = slices[-1].stop
            if start is None or stop is None:
                raise RuntimeError("internal error: open parameter slice")
            expected_start = start
            for parameter_slice in slices:
                if parameter_slice.start != expected_start or parameter_slice.stop is None:
                    raise RuntimeError(
                        f"parameters owned by layer {layer_name!r} are not contiguous"
                    )
                expected_start = parameter_slice.stop
            result[layer_name] = slice(start, stop)
        return result

    def layer_masks(
        self, *, trainable_only: bool = True, device: torch.device | str | None = None
    ) -> OrderedDict[str, Tensor]:
        """Return boolean flat-vector masks, one per parameterized layer.

        This explicit representation is convenient for tests and small models;
        production perturbation code can use :meth:`parameter_slices` to avoid
        allocating dense masks for a large ResNet.
        """

        total = self.parameter_count(trainable_only=trainable_only)
        if device is None:
            parameters = self._selected_named_parameters(trainable_only=trainable_only)
            resolved_device: torch.device | str | None = (
                parameters[0][1].device if parameters else None
            )
        else:
            resolved_device = device
        masks: OrderedDict[str, Tensor] = OrderedDict()
        for layer_name, parameter_slice in self.parameter_slices(
            trainable_only=trainable_only
        ).items():
            mask = torch.zeros(total, dtype=torch.bool, device=resolved_device)
            mask[parameter_slice] = True
            masks[layer_name] = mask
        return masks

    def get_layer_masks(
        self, *, trainable_only: bool = True, device: torch.device | str | None = None
    ) -> OrderedDict[str, Tensor]:
        """Compatibility alias for :meth:`layer_masks`."""

        return self.layer_masks(trainable_only=trainable_only, device=device)


# A descriptive alias kept for downstream code that prefers this name.
VectorizedModel = ModelBase
BaseModel = ModelBase


__all__ = ["BaseModel", "ModelBase", "VectorizedModel", "seeded_initialization"]
