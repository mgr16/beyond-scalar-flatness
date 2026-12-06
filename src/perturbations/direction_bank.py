"""Deterministic common-random-number banks for parameter perturbations.

The bank deliberately stores *directions*, not perturbation scales.  A family
can therefore request direction ``j`` repeatedly at every value of sigma and
obtain bit-identical base noise.  Seeds are derived with SHA-256 so they do not
depend on Python's randomized ``hash()`` implementation.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from src.utils.seeds import derive_seed

if TYPE_CHECKING:
    from collections.abc import Sequence


DEFAULT_N_DIRECTIONS = 64
DEFAULT_MASTER_SEED = 20260716


def trainable_named_parameters(model: nn.Module) -> OrderedDict[str, nn.Parameter]:
    """Return every and only trainable parameter, preserving module order.

    BatchNorm affine parameters naturally appear here.  Running mean/variance
    are buffers, so they cannot enter a perturbation vector through this API.
    """

    return OrderedDict(
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    )


def parameter_signature(model: nn.Module) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Shape-only signature used to bind a bank to a model parameterization."""

    return tuple(
        (name, tuple(parameter.shape))
        for name, parameter in trainable_named_parameters(model).items()
    )


def parameter_groups(model: nn.Module) -> OrderedDict[str, tuple[str, ...]]:
    """Group direct parameters of the same module as one layer.

    Thus a Linear/Conv/BatchNorm weight and bias are normalized together for
    family B.  Parameters registered directly on the root module each receive
    their own unambiguous group.
    """

    groups: OrderedDict[str, list[str]] = OrderedDict()
    for name in trainable_named_parameters(model):
        module_name, separator, _ = name.rpartition(".")
        group_name = module_name if separator else f"<root>:{name}"
        groups.setdefault(group_name, []).append(name)
    return OrderedDict((name, tuple(members)) for name, members in groups.items())


def cpu_l2_norm(tensors: Iterable[Tensor]) -> float:
    """Compute an L2 norm in CPU fp64 (also valid for MPS source tensors)."""

    squared_norm = 0.0
    count = 0
    for tensor in tensors:
        values = tensor.detach().to(device="cpu").to(dtype=torch.float64)
        squared_norm += float(values.square().sum())
        count += values.numel()
    if count == 0:
        raise ValueError("cannot calculate the norm of an empty tensor collection")
    return math.sqrt(squared_norm)


@dataclass(slots=True)
class DirectionBank:
    """A reproducible bank of Gaussian directions keyed by ``run_id``.

    ``seed`` is an explicit testing/replication override.  Independent ICC
    banks are obtained by changing ``replicate_id`` while keeping ``run_id``.
    Raw tensors are generated on CPU in fp32 and only the most recently used
    direction is cached, keeping ResNet-scale memory bounded.
    """

    run_id: str = ""
    n_directions: int = DEFAULT_N_DIRECTIONS
    replicate_id: int = 0
    master_seed: int = DEFAULT_MASTER_SEED
    seed: int | None = None
    direction_seeds: Sequence[int] | None = None
    _cached_key: tuple[object, ...] | None = field(default=None, init=False, repr=False)
    _cached_raw: OrderedDict[str, Tensor] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_directions <= 0:
            raise ValueError("n_directions must be positive")
        if self.replicate_id < 0:
            raise ValueError("replicate_id must be non-negative")
        if self.direction_seeds is not None:
            if len(self.direction_seeds) < self.n_directions:
                raise ValueError("direction_seeds must cover every requested direction")
            if any(int(value) < 0 for value in self.direction_seeds):
                raise ValueError("direction_seeds must be non-negative")

    @property
    def resolved_seed(self) -> int:
        if self.seed is not None:
            return int(self.seed) % (2**63 - 1)
        return derive_seed(
            self.master_seed,
            self.run_id,
            f"profile_direction_bank:r{self.replicate_id}",
            bits=64,
        )

    def direction_seed(self, direction_idx: int) -> int:
        """Return the registered or canonically derived seed for one direction."""

        self._check_index(direction_idx)
        if self.direction_seeds is not None:
            return int(self.direction_seeds[direction_idx])
        master = self.master_seed if self.seed is None else int(self.seed)
        run_id = self.run_id or "explicit-direction-bank"
        return derive_seed(
            master,
            run_id,
            f"profile_direction:r{self.replicate_id}:d{direction_idx}",
            bits=64,
        )

    def __len__(self) -> int:
        return self.n_directions

    def indices(self) -> range:
        return range(self.n_directions)

    def _check_index(self, direction_idx: int) -> None:
        if not isinstance(direction_idx, int):
            raise TypeError("direction_idx must be an int")
        if not 0 <= direction_idx < self.n_directions:
            raise IndexError(f"direction_idx {direction_idx} outside [0, {self.n_directions})")

    def raw_direction(self, model: nn.Module, direction_idx: int) -> OrderedDict[str, Tensor]:
        """Return deterministic unnormalised N(0, I) tensors.

        Returned tensors match each parameter's device and dtype.  Callers get
        fresh tensor objects, so modifying a result cannot corrupt the bank.
        """

        self._check_index(direction_idx)
        parameters = trainable_named_parameters(model)
        if not parameters:
            raise ValueError("model has no trainable parameters")
        signature = parameter_signature(model)
        generator_seed = self.direction_seed(direction_idx)
        cache_key = (generator_seed, direction_idx, signature)
        if cache_key != self._cached_key or self._cached_raw is None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(generator_seed % (2**63 - 1))
            self._cached_raw = OrderedDict(
                (
                    name,
                    torch.randn(
                        parameter.shape,
                        generator=generator,
                        dtype=torch.float32,
                        device="cpu",
                    ),
                )
                for name, parameter in parameters.items()
            )
            self._cached_key = cache_key
        return OrderedDict(
            (
                name,
                self._cached_raw[name].to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                    copy=True,
                ),
            )
            for name, parameter in parameters.items()
        )

    def direction(self, model: nn.Module, direction_idx: int) -> OrderedDict[str, Tensor]:
        """Return the corresponding global unit-L2 direction."""

        raw = self.raw_direction(model, direction_idx)
        norm = cpu_l2_norm(raw.values())
        if not math.isfinite(norm) or norm == 0.0:
            raise RuntimeError("sampled direction has invalid norm")
        return OrderedDict((name, tensor / norm) for name, tensor in raw.items())

    # A concise alias useful in mathematical tests.
    unit_direction = direction

    def fork(self, replicate_id: int) -> DirectionBank:
        """Create an independent bank with otherwise identical provenance."""

        return DirectionBank(
            run_id=self.run_id,
            n_directions=self.n_directions,
            replicate_id=replicate_id,
            master_seed=self.master_seed,
            seed=self.seed,
            direction_seeds=self.direction_seeds,
        )


def flatten_direction(
    direction: Mapping[str, Tensor], names: Sequence[str] | None = None
) -> Tensor:
    """Flatten a named direction in a deterministic order (primarily for QA)."""

    ordered_names: Iterator[str] = iter(names if names is not None else direction.keys())
    tensors = [direction[name].reshape(-1) for name in ordered_names]
    if not tensors:
        return torch.empty(0)
    return torch.cat(tensors)


__all__ = [
    "DEFAULT_MASTER_SEED",
    "DEFAULT_N_DIRECTIONS",
    "DirectionBank",
    "cpu_l2_norm",
    "flatten_direction",
    "parameter_groups",
    "parameter_signature",
    "trainable_named_parameters",
]
