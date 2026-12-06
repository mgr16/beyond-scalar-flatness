"""Frozen perturbation families A, B and C.

Only trainable ``nn.Parameter`` objects are represented.  In particular,
BatchNorm affine parameters are included while running statistics (buffers)
are structurally impossible to perturb through :class:`PerturbationVector`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from .direction_bank import (
    DirectionBank,
    cpu_l2_norm,
    parameter_groups,
    trainable_named_parameters,
)


@dataclass(slots=True)
class PerturbationVector(Mapping[str, Tensor]):
    """Named parameter displacement plus immutable sampling provenance."""

    tensors: OrderedDict[str, Tensor]
    family: str
    sigma: float
    direction_idx: int
    replicate_id: int = 0
    expected_layer_norms: dict[str, float] = field(default_factory=dict)
    expected_total_norm: float | None = None

    def __getitem__(self, name: str) -> Tensor:
        return self.tensors[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.tensors)

    def __len__(self) -> int:
        return len(self.tensors)

    def total_norm(self) -> float:
        return cpu_l2_norm(self.values())

    def layer_norms(self, model: nn.Module) -> dict[str, float]:
        result: dict[str, float] = {}
        for layer, names in parameter_groups(model).items():
            result[layer] = cpu_l2_norm(self[name] for name in names)
        return result

    def verify(
        self,
        model: nn.Module,
        *,
        rtol: float = 1e-6,
        atol: float = 1e-12,
    ) -> None:
        """Validate names, shapes, finiteness and any promised family norms."""

        parameters = trainable_named_parameters(model)
        if set(self) != set(parameters):
            missing = sorted(set(parameters) - set(self))
            extra = sorted(set(self) - set(parameters))
            raise ValueError(f"perturbation/parameter mismatch; missing={missing}, extra={extra}")
        for name, tensor in self.items():
            parameter = parameters[name]
            if tensor.shape != parameter.shape:
                raise ValueError(
                    f"shape mismatch for {name}: {tuple(tensor.shape)} != {tuple(parameter.shape)}"
                )
            if tensor.device != parameter.device:
                raise ValueError(f"device mismatch for {name}")
            if tensor.dtype != parameter.dtype:
                raise ValueError(f"dtype mismatch for {name}")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"non-finite perturbation for {name}")

        if self.expected_total_norm is not None and not math.isclose(
            self.total_norm(), self.expected_total_norm, rel_tol=rtol, abs_tol=atol
        ):
            raise ValueError(
                f"total perturbation norm {self.total_norm():.12g} does not match "
                f"expected {self.expected_total_norm:.12g}"
            )
        if self.expected_layer_norms:
            actual = self.layer_norms(model)
            for layer, expected in self.expected_layer_norms.items():
                if layer not in actual or not math.isclose(
                    actual[layer], expected, rel_tol=rtol, abs_tol=atol
                ):
                    raise ValueError(
                        f"layer {layer!r} perturbation norm {actual.get(layer)} "
                        f"does not match expected {expected:.12g}"
                    )

    def scaled(self, factor: float, *, sigma: float | None = None) -> PerturbationVector:
        """Return a scaled copy without altering the underlying bank direction."""

        return PerturbationVector(
            tensors=OrderedDict((name, tensor * factor) for name, tensor in self.items()),
            family=self.family,
            sigma=float(self.sigma * factor if sigma is None else sigma),
            direction_idx=self.direction_idx,
            replicate_id=self.replicate_id,
            expected_layer_norms={
                name: abs(factor) * value for name, value in self.expected_layer_norms.items()
            },
            expected_total_norm=(
                None if self.expected_total_norm is None else abs(factor) * self.expected_total_norm
            ),
        )


@runtime_checkable
class PerturbationFamily(Protocol):
    @property
    def name(self) -> str: ...

    def sample(
        self,
        model: nn.Module,
        sigma: float,
        direction_idx: int,
        bank: DirectionBank,
    ) -> PerturbationVector: ...


def _validate_sigma(sigma: float) -> float:
    value = float(sigma)
    if not math.isfinite(value) or value < 0:
        raise ValueError("sigma must be finite and non-negative")
    return value


def _l2_norm(tensors: Mapping[str, Tensor], names: tuple[str, ...] | None = None) -> float:
    selected = names if names is not None else tuple(tensors)
    if not selected:
        raise ValueError("cannot calculate the norm of an empty tensor mapping")
    return cpu_l2_norm(tensors[name] for name in selected)


def _zeros_like_parameters(model: nn.Module) -> OrderedDict[str, Tensor]:
    return OrderedDict(
        (name, torch.zeros_like(parameter, memory_format=torch.preserve_format))
        for name, parameter in trainable_named_parameters(model).items()
    )


@dataclass(frozen=True, slots=True)
class AbsoluteIsotropic:
    """Family A: absolute isotropic perturbations with per-coordinate RMS sigma.

    A bank direction is globally normalized, then placed on the sphere of
    radius ``sigma * sqrt(d)``.  This implements CRN directions while retaining
    the absolute Gaussian family's conventional coordinate scale.
    """

    name: str = "A"

    def sample(
        self,
        model: nn.Module,
        sigma: float,
        direction_idx: int,
        bank: DirectionBank,
    ) -> PerturbationVector:
        sigma = _validate_sigma(sigma)
        parameters = trainable_named_parameters(model)
        dimension = sum(parameter.numel() for parameter in parameters.values())
        if dimension == 0:
            raise ValueError("model has no trainable parameters")
        target = sigma * math.sqrt(dimension)
        if sigma == 0:
            tensors = _zeros_like_parameters(model)
        else:
            unit = bank.direction(model, direction_idx)
            tensors = OrderedDict((name, tensor * target) for name, tensor in unit.items())
        result = PerturbationVector(
            tensors=tensors,
            family=self.name,
            sigma=sigma,
            direction_idx=direction_idx,
            replicate_id=bank.replicate_id,
            expected_total_norm=target,
        )
        result.verify(model)
        return result


@dataclass(frozen=True, slots=True)
class RelativeLayerwise:
    """Family B: layer-relative perturbations (the canonical family).

    Within layer ``l``, raw Gaussian noise is normalized to ``sqrt(d_l)``.
    Consequently the frozen formula gives exactly
    ``||delta_l||_2 = sigma * ||theta_l||_2`` rather than only in expectation.
    """

    name: str = "B"

    def sample(
        self,
        model: nn.Module,
        sigma: float,
        direction_idx: int,
        bank: DirectionBank,
    ) -> PerturbationVector:
        sigma = _validate_sigma(sigma)
        parameters = trainable_named_parameters(model)
        if not parameters:
            raise ValueError("model has no trainable parameters")
        raw = bank.raw_direction(model, direction_idx) if sigma else _zeros_like_parameters(model)
        tensors = _zeros_like_parameters(model)
        expected: dict[str, float] = {}
        for layer, names in parameter_groups(model).items():
            theta_norm = _l2_norm(parameters, names)
            target = sigma * theta_norm
            expected[layer] = target
            if target == 0.0:
                continue
            raw_norm = _l2_norm(raw, names)
            if not math.isfinite(raw_norm) or raw_norm == 0.0:
                raise RuntimeError(f"invalid random direction norm for layer {layer!r}")
            scale = target / raw_norm
            for name in names:
                tensors[name] = raw[name] * scale
        result = PerturbationVector(
            tensors=tensors,
            family=self.name,
            sigma=sigma,
            direction_idx=direction_idx,
            replicate_id=bank.replicate_id,
            expected_layer_norms=expected,
            expected_total_norm=sigma * cpu_l2_norm(parameters.values()),
        )
        result.verify(model)
        return result


FisherLike = Mapping[str, Tensor] | Tensor


@dataclass(slots=True)
class DiagonalFisher:
    """Family C: diagonal-Fisher preconditioning, norm-matched to family B."""

    fisher_diag: FisherLike | None = None
    name: str = "C"
    damping_floor: float = 1e-8
    relative_damping: float = 1e-3
    _cached_key: tuple[object, ...] | None = field(default=None, init=False, repr=False)
    _cached_fisher: OrderedDict[str, Tensor] | None = field(default=None, init=False, repr=False)
    _cached_damping: float | None = field(default=None, init=False, repr=False)

    def _resolve_fisher(self, model: nn.Module) -> tuple[OrderedDict[str, Tensor], float]:
        fisher: FisherLike | None = self.fisher_diag
        if fisher is None:
            fisher = getattr(model, "fisher_diag", None)
        if fisher is None:
            fisher = getattr(model, "diagonal_fisher", None)
        if fisher is None:
            raise ValueError(
                "family C requires fisher_diag (mapping, flat tensor, or model attribute)"
            )
        parameters = trainable_named_parameters(model)
        cache_key = (
            id(model),
            id(fisher),
            tuple(
                (name, tuple(parameter.shape), str(parameter.device), str(parameter.dtype))
                for name, parameter in parameters.items()
            ),
        )
        if (
            cache_key == self._cached_key
            and self._cached_fisher is not None
            and self._cached_damping is not None
        ):
            return self._cached_fisher, self._cached_damping
        if isinstance(fisher, Tensor):
            flat = fisher.detach().reshape(-1)
            expected_size = sum(parameter.numel() for parameter in parameters.values())
            if flat.numel() != expected_size:
                raise ValueError(f"flat fisher has {flat.numel()} values, expected {expected_size}")
            result: OrderedDict[str, Tensor] = OrderedDict()
            offset = 0
            for name, parameter in parameters.items():
                count = parameter.numel()
                result[name] = flat[offset : offset + count].reshape_as(parameter).to(parameter)
                offset += count
        else:
            if set(fisher) != set(parameters):
                raise ValueError("fisher keys must exactly match trainable parameter names")
            result = OrderedDict(
                (name, fisher[name].detach().to(parameter).reshape_as(parameter))
                for name, parameter in parameters.items()
            )
        for name, value in result.items():
            if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
                raise ValueError(f"fisher diagonal for {name} must be finite and non-negative")
        all_fisher = torch.cat(
            [
                value.detach().to(device="cpu").to(dtype=torch.float64).reshape(-1)
                for value in result.values()
            ]
        )
        median = float(all_fisher.median())
        damping = self.damping_floor + self.relative_damping * median
        self._cached_key = cache_key
        self._cached_fisher = result
        self._cached_damping = damping
        return result, damping

    def sample(
        self,
        model: nn.Module,
        sigma: float,
        direction_idx: int,
        bank: DirectionBank,
    ) -> PerturbationVector:
        sigma = _validate_sigma(sigma)
        parameters = trainable_named_parameters(model)
        if not parameters:
            raise ValueError("model has no trainable parameters")
        fisher, damping = self._resolve_fisher(model)
        target = sigma * cpu_l2_norm(parameters.values())
        if target == 0.0:
            tensors = _zeros_like_parameters(model)
        else:
            raw = bank.raw_direction(model, direction_idx)
            preconditioned = OrderedDict(
                (
                    name,
                    raw[name] / torch.sqrt(fisher[name].to(dtype=raw[name].dtype) + damping),
                )
                for name in parameters
            )
            norm = _l2_norm(preconditioned)
            if not math.isfinite(norm) or norm == 0.0:
                raise RuntimeError("Fisher-preconditioned direction has invalid norm")
            scale = target / norm
            tensors = OrderedDict((name, value * scale) for name, value in preconditioned.items())
        result = PerturbationVector(
            tensors=tensors,
            family=self.name,
            sigma=sigma,
            direction_idx=direction_idx,
            replicate_id=bank.replicate_id,
            expected_total_norm=target,
        )
        result.verify(model)
        return result


# Descriptive and compact aliases are both public to keep configs readable.
AbsoluteIsotropicFamily = AbsoluteIsotropic
RelativeLayerwiseFamily = RelativeLayerwise
DiagonalFisherFamily = DiagonalFisher
FamilyA = AbsoluteIsotropic
FamilyB = RelativeLayerwise
FamilyC = DiagonalFisher


def make_family(name: str, *, fisher_diag: FisherLike | None = None) -> PerturbationFamily:
    normalized = name.strip().upper()
    if normalized in {"A", "ABSOLUTE", "ISOTROPIC", "ABSOLUTE_ISOTROPIC"}:
        return AbsoluteIsotropic()
    if normalized in {"B", "RELATIVE", "LAYERWISE", "RELATIVE_LAYERWISE"}:
        return RelativeLayerwise()
    if normalized in {"C", "FISHER", "DIAGONAL_FISHER"}:
        return DiagonalFisher(fisher_diag=fisher_diag)
    raise ValueError(f"unknown perturbation family {name!r}")


@contextmanager
def applied(model: nn.Module, delta: PerturbationVector) -> Iterator[nn.Module]:
    """Apply ``delta`` in-place and restore parameters exactly, even on error.

    Restoration uses pristine clones rather than subtraction, avoiding floating
    point drift and also covering exceptions raised midway through application.
    Model buffers and its train/eval state are never changed.
    """

    if isinstance(delta, PerturbationVector):
        delta.verify(model)
    parameters = trainable_named_parameters(model)
    unknown = sorted(set(delta) - set(parameters))
    if unknown:
        buffer_names = {name for name, _ in model.named_buffers()}
        buffers = sorted(set(unknown) & buffer_names)
        if buffers:
            raise ValueError(f"buffers cannot be perturbed: {buffers}")
        raise ValueError(f"unknown/non-trainable parameter names: {unknown}")
    originals = OrderedDict(
        (name, parameters[name].detach().clone(memory_format=torch.preserve_format))
        for name in delta
    )
    try:
        with torch.no_grad():
            for name, displacement in delta.items():
                parameters[name].add_(displacement)
        yield model
    finally:
        with torch.no_grad():
            for name, original in originals.items():
                parameters[name].copy_(original)


__all__ = [
    "AbsoluteIsotropic",
    "AbsoluteIsotropicFamily",
    "DiagonalFisher",
    "DiagonalFisherFamily",
    "FamilyA",
    "FamilyB",
    "FamilyC",
    "PerturbationFamily",
    "PerturbationVector",
    "RelativeLayerwise",
    "RelativeLayerwiseFamily",
    "applied",
    "make_family",
]
