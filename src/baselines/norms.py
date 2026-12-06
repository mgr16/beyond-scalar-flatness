"""Margin, parameter-norm, and squared-weight L2 path-norm baselines."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.func import functional_call

from src.perturbations.direction_bank import cpu_l2_norm, trainable_named_parameters


def normalized_logit_margins(
    logits: Tensor,
    targets: Tensor,
    *,
    eps: float | None = None,
) -> Tensor:
    """Return true-vs-best-other logit margins normalized per example.

    Dividing by the classwise logit L2 norm removes arbitrary global logit
    scale while preserving the sign of misclassification margins.
    """

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [examples, classes>=2]")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError("targets must have one entry per logit row")
    if logits.shape[0] == 0:
        raise ValueError("cannot compute margins on an empty batch")
    if not bool(logits.isfinite().all()):
        raise ValueError("logits must be finite")
    targets = targets.to(device=logits.device, dtype=torch.long)
    if bool(((targets < 0) | (targets >= logits.shape[1])).any()):
        raise ValueError("targets contain an invalid class index")
    rows = torch.arange(logits.shape[0], device=logits.device)
    true_logits = logits[rows, targets]
    masked = logits.clone()
    masked[rows, targets] = -torch.inf
    best_other = masked.max(dim=1).values
    minimum = torch.finfo(logits.dtype).eps if eps is None else float(eps)
    if minimum <= 0 or not math.isfinite(minimum):
        raise ValueError("eps must be finite and positive")
    scale = torch.linalg.vector_norm(logits, dim=1).clamp_min(minimum)
    return cast(Tensor, (true_logits - best_other) / scale)


def median_normalized_margin(logits: Tensor, targets: Tensor) -> float:
    """Median of the normalized true-class logit margin."""

    margins = normalized_logit_margins(logits, targets)
    cpu_margins = margins.detach().to(device="cpu", dtype=torch.float64)
    return float(torch.quantile(cpu_margins, 0.5))


def parameter_l2_norm(model: nn.Module) -> float:
    """Global L2 norm of all and only trainable parameters, accumulated fp64/CPU."""

    parameters = trainable_named_parameters(model)
    if not parameters:
        raise ValueError("model has no trainable parameters")
    return cpu_l2_norm(parameters.values())


def parameter_count(model: nn.Module) -> int:
    """Number of trainable scalar parameters."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _first_device_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError("model has no parameters")
    return parameter.device, parameter.dtype


def _inferred_ones(model: nn.Module) -> Tensor:
    device, dtype = _first_device_dtype(model)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            return torch.ones((1, module.in_features), device=device, dtype=dtype)
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            raise ValueError("CNN path norm requires representative inputs to fix spatial shape")
    raise ValueError("could not infer model input shape; pass representative inputs")


def _ones_like_batch(value: Any) -> Any:
    if isinstance(value, Tensor):
        if value.ndim == 0 or value.shape[0] == 0:
            raise ValueError("representative input tensors need a non-empty batch dimension")
        shape = (1, *value.shape[1:])
        if value.is_floating_point() or value.is_complex():
            return torch.ones(shape, device=value.device, dtype=value.dtype)
        return torch.ones(shape, device=value.device, dtype=value.dtype)
    if isinstance(value, Mapping):
        return {key: _ones_like_batch(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_ones_like_batch(item) for item in value)
    if isinstance(value, list):
        return [_ones_like_batch(item) for item in value]
    return value


def _call_model(model: nn.Module, inputs: Any, state: dict[str, Tensor]) -> Any:
    if isinstance(inputs, Mapping):
        return functional_call(model, state, (), dict(inputs), strict=True)
    if isinstance(inputs, tuple):
        return functional_call(model, state, inputs, strict=True)
    if isinstance(inputs, list):
        return functional_call(model, state, tuple(inputs), strict=True)
    return functional_call(model, state, (inputs,), strict=True)


def _extract_tensor(output: Any) -> Tensor:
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
    raise TypeError("model output does not expose a Tensor")


def l2_path_norm(
    model: nn.Module,
    inputs: Any | None = None,
    *,
    include_bias: bool = False,
) -> float:
    """Compute the squared-weight forward-trick L2 path norm.

    Every trainable edge weight is squared, a single all-ones input is passed
    through the unchanged graph, output path masses are summed, and the square
    root is returned.  Bias edges are excluded by default, matching the frozen
    scientific baseline; ``include_bias=True`` treats them as constant-input
    edges.  The original model, buffers, and train/eval state remain untouched.
    """

    parameters = trainable_named_parameters(model)
    if not parameters:
        raise ValueError("model has no trainable parameters")
    ones = _inferred_ones(model) if inputs is None else _ones_like_batch(inputs)
    device, _ = _first_device_dtype(model)

    def move(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.to(device=device)
        if isinstance(value, Mapping):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        if isinstance(value, list):
            return [move(item) for item in value]
        return value

    state: dict[str, Tensor] = {}
    for name, parameter in model.named_parameters():
        if name.endswith("bias") and not include_bias:
            state[name] = torch.zeros_like(parameter)
        else:
            state[name] = parameter.detach().square()
    for name, buffer in model.named_buffers():
        value = buffer.detach().clone()
        if name.endswith("running_mean"):
            value.zero_()
        elif name.endswith("running_var"):
            value.fill_(1.0)
        state[name] = value
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            output = _extract_tensor(_call_model(model, move(ones), state))
    finally:
        model.train(was_training)
    total = float(output.detach().to(device="cpu", dtype=torch.float64).sum())
    tolerance = 100.0 * torch.finfo(torch.float64).eps
    if not math.isfinite(total) or total < -tolerance:
        raise FloatingPointError(
            "squared-weight path forward produced a negative/non-finite mass; "
            "the model contains an unsupported non-positive graph operation"
        )
    return math.sqrt(max(total, 0.0))


# Conventional short names.
logit_margin = median_normalized_margin
path_norm = l2_path_norm


__all__ = [
    "l2_path_norm",
    "logit_margin",
    "median_normalized_margin",
    "normalized_logit_margins",
    "parameter_count",
    "parameter_l2_norm",
    "path_norm",
]
