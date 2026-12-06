"""Hessian-vector products and stochastic spectral baselines.

The public estimators never create fp64 tensors on the model device.  Model
forwards and double-backward HVPs retain the parameter dtype/device (including
MPS), while scalar dot products and the small Lanczos matrix are accumulated
on CPU in fp64.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias, overload

import torch
from torch import Tensor, nn

from src.functional_metrics.fused_eval import BatchInputs, LossSpec
from src.perturbations.direction_bank import trainable_named_parameters

LossClosure: TypeAlias = Callable[[], Tensor]
HvpOperator: TypeAlias = Callable[[Tensor], Tensor]
VectorLike: TypeAlias = Tensor | Sequence[Tensor]


def _model_device(model: nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(model.buffers(), None)
    return torch.device("cpu") if buffer is None else buffer.device


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device=device)
    if isinstance(value, Mapping):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    return value


def _slice_inputs(value: Any, stop: int, start: int = 0) -> Any:
    if isinstance(value, Tensor):
        return value[start:stop]
    if isinstance(value, Mapping):
        return {key: _slice_inputs(item, stop, start) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_inputs(item, stop, start) for item in value)
    if isinstance(value, list):
        return [_slice_inputs(item, stop, start) for item in value]
    return value


def _forward_logits(model: nn.Module, inputs: Any) -> Tensor:
    if isinstance(inputs, Mapping):
        output = model(**inputs)
    elif isinstance(inputs, (tuple, list)):
        output = model(*inputs)
    else:
        output = model(inputs)
    if isinstance(output, Tensor):
        return output
    if isinstance(output, Mapping):
        for key in ("logits", "output", "predictions"):
            candidate = output.get(key)
            if isinstance(candidate, Tensor):
                return candidate
    logits = getattr(output, "logits", None)
    if isinstance(logits, Tensor):
        return logits
    if isinstance(output, Sequence) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError("model output does not expose a logits Tensor")


def empirical_loss(
    model: nn.Module,
    inputs: BatchInputs,
    targets: Tensor,
    loss_spec: LossSpec | None = None,
    *,
    max_examples: int | None = None,
) -> Tensor:
    """Return the differentiable mean data loss on a deterministic prefix."""

    if targets.ndim == 0 or targets.shape[0] == 0:
        raise ValueError("targets must contain at least one example")
    if max_examples is not None:
        if max_examples <= 0:
            raise ValueError("max_examples must be positive")
        count = min(int(targets.shape[0]), int(max_examples))
        inputs = _slice_inputs(inputs, count)
        targets = targets[:count]
    device = _model_device(model)
    moved_inputs = _to_device(inputs, device)
    moved_targets = targets.to(device=device)
    logits = _forward_logits(model, moved_inputs)
    losses = (loss_spec or LossSpec()).per_example(logits, moved_targets)
    return losses.mean()


def make_loss_closure(
    model: nn.Module,
    inputs: BatchInputs,
    targets: Tensor,
    loss_spec: LossSpec | None = None,
    *,
    max_examples: int = 2048,
) -> LossClosure:
    """Bind a fixed empirical-loss batch for repeated Hessian evaluations."""

    if max_examples <= 0:
        raise ValueError("max_examples must be positive")

    def closure() -> Tensor:
        return empirical_loss(
            model,
            inputs,
            targets,
            loss_spec,
            max_examples=max_examples,
        )

    return closure


def _parameters(parameters: Sequence[Tensor]) -> tuple[Tensor, ...]:
    result = tuple(parameter for parameter in parameters if parameter.requires_grad)
    if not result:
        raise ValueError("at least one trainable parameter is required")
    devices = {parameter.device for parameter in result}
    dtypes = {parameter.dtype for parameter in result}
    if len(devices) != 1 or len(dtypes) != 1:
        raise ValueError("Hessian estimators require one common parameter device and dtype")
    return result


def _as_tensor_vector(
    vector: VectorLike,
    parameters: tuple[Tensor, ...],
) -> tuple[tuple[Tensor, ...], bool]:
    if isinstance(vector, Tensor):
        flat = vector.reshape(-1)
        expected = sum(parameter.numel() for parameter in parameters)
        if flat.numel() != expected:
            raise ValueError(f"vector has {flat.numel()} entries, expected {expected}")
        flat_pieces: list[Tensor] = []
        offset = 0
        for parameter in parameters:
            count = parameter.numel()
            flat_pieces.append(
                flat[offset : offset + count]
                .reshape_as(parameter)
                .to(device=parameter.device, dtype=parameter.dtype)
            )
            offset += count
        return tuple(flat_pieces), True
    pieces = tuple(vector)
    if len(pieces) != len(parameters):
        raise ValueError(f"vector has {len(pieces)} tensors, expected {len(parameters)}")
    result = []
    for index, (piece, parameter) in enumerate(zip(pieces, parameters, strict=True)):
        if piece.shape != parameter.shape:
            raise ValueError(
                f"vector tensor {index} has shape {tuple(piece.shape)}, "
                f"expected {tuple(parameter.shape)}"
            )
        result.append(piece.to(device=parameter.device, dtype=parameter.dtype))
    return tuple(result), False


@overload
def hessian_vector_product(
    loss: Tensor | LossClosure,
    parameters: Sequence[Tensor],
    vector: Tensor,
    *,
    retain_graph: bool = False,
) -> Tensor: ...


@overload
def hessian_vector_product(
    loss: Tensor | LossClosure,
    parameters: Sequence[Tensor],
    vector: Sequence[Tensor],
    *,
    retain_graph: bool = False,
) -> tuple[Tensor, ...]: ...


def hessian_vector_product(
    loss: Tensor | LossClosure,
    parameters: Sequence[Tensor],
    vector: VectorLike,
    *,
    retain_graph: bool = False,
) -> Tensor | tuple[Tensor, ...]:
    """Compute ``H @ vector`` with a genuine double backward.

    ``loss`` may be a scalar tensor or a zero-argument closure.  A flat input
    vector produces a flat output; a tensor sequence preserves parameter
    shapes.  Unused parameters correctly contribute zero curvature.
    """

    params = _parameters(parameters)
    vectors, was_flat = _as_tensor_vector(vector, params)
    scalar_loss = loss() if callable(loss) else loss
    if scalar_loss.numel() != 1:
        raise ValueError("loss must be scalar")
    first = torch.autograd.grad(
        scalar_loss,
        params,
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )
    terms = [
        (gradient * direction).sum()
        for gradient, direction in zip(first, vectors, strict=True)
        if gradient is not None and gradient.requires_grad
    ]
    if terms:
        directional_derivative = torch.stack(terms).sum()
        second = torch.autograd.grad(
            directional_derivative,
            params,
            retain_graph=retain_graph,
            allow_unused=True,
        )
        result = tuple(
            torch.zeros_like(parameter) if value is None else value.detach()
            for parameter, value in zip(params, second, strict=True)
        )
    else:
        result = tuple(torch.zeros_like(parameter) for parameter in params)
    if was_flat:
        return torch.cat([value.reshape(-1) for value in result])
    return result


def _cpu_dot(left: Tensor, right: Tensor) -> float:
    if left.numel() != right.numel():
        raise ValueError("dot-product vectors differ in length")
    left_cpu = left.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
    right_cpu = right.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
    # This must remain out-of-place: ``Tensor.to`` can alias an existing CPU
    # fp64 input, and mutating that temporary would corrupt the Lanczos basis.
    return float((left_cpu * right_cpu).sum())


def _cpu_norm(vector: Tensor) -> float:
    return math.sqrt(max(_cpu_dot(vector, vector), 0.0))


def _random_normal_like(reference: Tensor, dimension: int, seed: int) -> Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    values = torch.randn(dimension, generator=generator, device="cpu", dtype=torch.float32)
    return values.to(device=reference.device, dtype=reference.dtype)


def _rademacher_like(reference: Tensor, dimension: int, generator: torch.Generator) -> Tensor:
    values = torch.randint(0, 2, (dimension,), generator=generator, device="cpu")
    values = values.mul(2).sub(1)
    return values.to(device=reference.device, dtype=reference.dtype)


def _lanczos(
    operator: HvpOperator,
    initial: Tensor,
    *,
    iterations: int,
    tolerance: float,
) -> float:
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be finite and non-negative")
    norm = _cpu_norm(initial)
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("Lanczos initial vector has invalid norm")
    q = initial / norm
    previous = torch.zeros_like(q)
    beta_previous = 0.0
    basis: list[Tensor] = []
    alphas: list[float] = []
    betas: list[float] = []
    maximum = min(iterations, initial.numel())
    for step in range(maximum):
        basis.append(q)
        hq = operator(q).detach().to(device=q.device, dtype=q.dtype).reshape_as(q)
        if not bool(torch.isfinite(hq).all()):
            raise FloatingPointError("HVP returned non-finite values")
        residual = hq - beta_previous * previous
        alpha = _cpu_dot(q, residual)
        residual = residual - alpha * q
        # Full reorthogonalization costs little for 20 vectors and keeps the
        # tridiagonal estimate trustworthy on ill-conditioned toy checks.
        for old_q in basis:
            residual = residual - _cpu_dot(old_q, residual) * old_q
        beta = _cpu_norm(residual)
        alphas.append(alpha)
        if step + 1 >= maximum or beta <= tolerance:
            break
        betas.append(beta)
        previous, q = q, residual / beta
        beta_previous = beta
    tridiagonal = torch.diag(torch.tensor(alphas, dtype=torch.float64, device="cpu"))
    if betas:
        off_diagonal = torch.tensor(betas, dtype=torch.float64, device="cpu")
        tridiagonal += torch.diag(off_diagonal, diagonal=1)
        tridiagonal += torch.diag(off_diagonal, diagonal=-1)
    return float(torch.linalg.eigvalsh(tridiagonal)[-1])


def lanczos(
    operator: HvpOperator,
    dimension: int,
    *,
    iterations: int = 20,
    seed: int = 0,
    tolerance: float = 1e-7,
    reference: Tensor | None = None,
) -> float:
    """Estimate the algebraically largest eigenvalue of a symmetric operator."""

    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if reference is None:
        reference = torch.empty((), dtype=torch.float64, device="cpu")
    initial = _random_normal_like(reference, dimension, seed)
    return _lanczos(operator, initial, iterations=iterations, tolerance=tolerance)


def lanczos_largest_eigenvalue(
    loss_closure: LossClosure,
    parameters: Sequence[Tensor],
    *,
    iterations: int = 20,
    seed: int = 0,
    tolerance: float = 1e-7,
) -> float:
    """Estimate ``lambda_max(H)`` using 20 Lanczos iterations by default."""

    params = _parameters(parameters)
    dimension = sum(parameter.numel() for parameter in params)
    reference = params[0]

    def operator(vector: Tensor) -> Tensor:
        return hessian_vector_product(loss_closure, params, vector)

    return lanczos(
        operator,
        dimension,
        iterations=iterations,
        seed=seed,
        tolerance=tolerance,
        reference=reference,
    )


def hutchinson_trace(
    operator: HvpOperator,
    dimension: int,
    *,
    num_probes: int = 16,
    seed: int = 0,
    reference: Tensor | None = None,
) -> float:
    """Estimate ``tr(H)`` with Rademacher Hutchinson probes."""

    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if num_probes <= 0:
        raise ValueError("num_probes must be positive")
    if reference is None:
        reference = torch.empty((), dtype=torch.float64, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    estimates = []
    for _ in range(num_probes):
        vector = _rademacher_like(reference, dimension, generator)
        product = operator(vector).detach().to(device=vector.device, dtype=vector.dtype)
        if not bool(torch.isfinite(product).all()):
            raise FloatingPointError("HVP returned non-finite values")
        estimates.append(_cpu_dot(vector, product))
    return float(torch.tensor(estimates, dtype=torch.float64).mean())


def hessian_trace_hutchinson(
    loss_closure: LossClosure,
    parameters: Sequence[Tensor],
    *,
    num_probes: int = 16,
    seed: int = 0,
) -> float:
    """Apply the 16-probe Hutchinson trace estimator to a loss Hessian."""

    params = _parameters(parameters)
    dimension = sum(parameter.numel() for parameter in params)

    def operator(vector: Tensor) -> Tensor:
        return hessian_vector_product(loss_closure, params, vector)

    return hutchinson_trace(
        operator,
        dimension,
        num_probes=num_probes,
        seed=seed,
        reference=params[0],
    )


@dataclass(frozen=True, slots=True)
class HessianEstimates:
    lambda_max: float
    trace: float


def estimate_hessian(
    loss_closure: LossClosure,
    parameters: Sequence[Tensor],
    *,
    lanczos_iterations: int = 20,
    hutchinson_probes: int = 16,
    seed: int = 0,
) -> HessianEstimates:
    """Compute the two mandatory Hessian baselines with deterministic seeds."""

    params = _parameters(parameters)
    return HessianEstimates(
        lambda_max=lanczos_largest_eigenvalue(
            loss_closure,
            params,
            iterations=lanczos_iterations,
            seed=seed,
        ),
        trace=hessian_trace_hutchinson(
            loss_closure,
            params,
            num_probes=hutchinson_probes,
            seed=seed + 1,
        ),
    )


def estimate_diagonal_fisher(
    model: nn.Module,
    inputs: BatchInputs,
    targets: Tensor,
    loss_spec: LossSpec | None = None,
    *,
    max_examples: int = 256,
) -> OrderedDict[str, Tensor]:
    """Estimate the empirical diagonal Fisher from per-example gradients.

    The robust microbatch-of-one implementation costs ``O(max_examples)``
    forward/backward passes.  It avoids assumptions needed by ``vmap`` for
    arbitrary model forwards and returns tensors matching each parameter's
    device and dtype, so the result feeds directly into perturbation family C.
    Existing ``.grad`` buffers are never read or modified.
    """

    if max_examples <= 0:
        raise ValueError("max_examples must be positive")
    parameters = trainable_named_parameters(model)
    if not parameters:
        raise ValueError("model has no trainable parameters")
    count = min(int(targets.shape[0]), int(max_examples))
    if count <= 0:
        raise ValueError("targets must contain at least one example")
    accumulators = OrderedDict(
        (name, torch.zeros_like(parameter)) for name, parameter in parameters.items()
    )
    was_training = model.training
    try:
        model.eval()
        for index in range(count):
            loss = empirical_loss(
                model,
                _slice_inputs(inputs, index + 1, index),
                targets[index : index + 1],
                loss_spec,
            )
            gradients = torch.autograd.grad(
                loss,
                tuple(parameters.values()),
                allow_unused=True,
            )
            with torch.no_grad():
                for (name, _), gradient in zip(parameters.items(), gradients, strict=True):
                    if gradient is not None:
                        accumulators[name].add_(gradient.detach().square())
        with torch.no_grad():
            for value in accumulators.values():
                value.div_(count)
    finally:
        model.train(was_training)
    if any(not bool(value.isfinite().all()) for value in accumulators.values()):
        raise FloatingPointError("diagonal Fisher contains non-finite values")
    return accumulators


# Readable aliases used by downstream scripts and experimental notebooks.
hvp = hessian_vector_product
lambda_max_hessian = lanczos_largest_eigenvalue
trace_hessian = hessian_trace_hutchinson


__all__ = [
    "HessianEstimates",
    "HvpOperator",
    "LossClosure",
    "empirical_loss",
    "estimate_diagonal_fisher",
    "estimate_hessian",
    "hessian_trace_hutchinson",
    "hessian_vector_product",
    "hutchinson_trace",
    "hvp",
    "lambda_max_hessian",
    "lanczos",
    "lanczos_largest_eigenvalue",
    "make_loss_closure",
    "trace_hessian",
]
