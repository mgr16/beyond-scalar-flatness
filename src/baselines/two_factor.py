"""Two-factor baselines of Cheng et al. (arXiv:2606.29043), added by AMD-004 (ESC-005 D1).

Both quantities are literal reproductions of the paper's best-performing pair:

* the function norm ``||Z Pi_c||_F`` of the class-centred logits on a fixed reference set
  (their Eq. 4), with the canonical probe (FROZEN-03) as the reference set;
* the finite-scale adaptive Hessian trace
  ``E[L(w + sigma * |w| * eps) - L(w)] / sigma**2`` with ``eps ~ N(0, I)`` at their main scale
  ``sigma = 0.5``, estimated with 64 Monte Carlo directions on the FROZEN-01 ``train_eval`` loss.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from src.functional_metrics.fused_eval import BatchInputs, FixedBatch, LossSpec, fp64_sum_cpu
from src.perturbations.direction_bank import trainable_named_parameters
from src.utils.seeds import derive_seed

from .hessian import _forward_logits, _model_device, _to_device

FUNCTION_NORM_COLUMN = "baseline_function_norm_probe"
FINITE_TRACE_COLUMN = "baseline_adaptive_finite_trace_sigma_0p5"
TWO_FACTOR_COLUMNS: tuple[str, str] = (FUNCTION_NORM_COLUMN, FINITE_TRACE_COLUMN)
FINITE_TRACE_SIGMA = 0.5
FINITE_TRACE_SAMPLES = 64
FINITE_TRACE_SEED_PURPOSE = "adaptive_finite_trace_sigma_0p5"


def class_centered_function_norm(logits: Tensor) -> float:
    """Frobenius norm of the logits after centring every example across classes."""

    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("logits must be a non-empty (examples, classes>=2) matrix")
    values = logits.detach().to(device="cpu", dtype=torch.float64)
    centered = values - values.mean(dim=1, keepdim=True)
    result = float(torch.linalg.matrix_norm(centered))
    if not math.isfinite(result):
        raise FloatingPointError("function norm is not finite")
    return result


def function_norm(model: nn.Module, probe: FixedBatch | BatchInputs) -> float:
    """Class-centred function norm of ``model`` on the probe inputs (labels are never used)."""

    inputs = probe.inputs if isinstance(probe, FixedBatch) else probe
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            logits = _forward_logits(model, _to_device(inputs, _model_device(model)))
    finally:
        model.train(was_training)
    return class_centered_function_norm(logits.to(dtype=torch.float32))


def finite_trace_seed(baseline_seed: int) -> int:
    """Seed of the finite-trace directions, independent of the Hutchinson and profile seeds."""

    return derive_seed(int(baseline_seed), "baselines", FINITE_TRACE_SEED_PURPOSE, bits=63)


def adaptive_finite_trace(
    model: nn.Module,
    inputs: BatchInputs,
    targets: Tensor,
    loss_spec: LossSpec | None = None,
    *,
    seed: int,
    sigma: float = FINITE_TRACE_SIGMA,
    n_samples: int = FINITE_TRACE_SAMPLES,
) -> float:
    """Monte Carlo ``E[L(w + sigma |w| eps) - L(w)] / sigma**2`` over trainable parameters.

    Every trainable parameter (BatchNorm affine weights included, running statistics never) is
    perturbed elementwise by ``sigma * |w| * eps``. Noise is drawn on the CPU from a generator
    seeded with ``seed``, so the estimate does not depend on the device. Parameters and the
    training mode are restored from exact clones even when an evaluation fails.
    """

    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError("sigma must be finite and positive")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if targets.ndim == 0 or targets.shape[0] == 0:
        raise ValueError("targets must contain at least one example")
    named = trainable_named_parameters(model)
    if not named:
        raise ValueError("model has no trainable parameters")
    parameters = tuple(named.values())
    originals = tuple(parameter.detach().clone() for parameter in parameters)
    spec = loss_spec or LossSpec()
    device = _model_device(model)
    moved_inputs = _to_device(inputs, device)
    moved_targets = targets.to(device=device)
    count = int(targets.shape[0])

    def mean_loss() -> float:
        with torch.no_grad():
            logits = _forward_logits(model, moved_inputs)
            losses = spec.per_example(logits, moved_targets)
        value = float(fp64_sum_cpu(losses)) / count
        if not math.isfinite(value):
            raise FloatingPointError("finite-trace loss is not finite")
        return value

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) % (2**63 - 1))
    was_training = model.training
    try:
        model.eval()
        clean = mean_loss()
        increases: list[float] = []
        for _ in range(n_samples):
            with torch.no_grad():
                for parameter, original in zip(parameters, originals, strict=True):
                    noise = torch.randn(
                        original.shape, generator=generator, dtype=torch.float32, device="cpu"
                    ).to(device=original.device, dtype=original.dtype)
                    parameter.copy_(original + sigma * original.abs() * noise)
            increases.append(mean_loss() - clean)
        return math.fsum(increases) / (n_samples * sigma**2)
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals, strict=True):
                parameter.copy_(original)
        model.train(was_training)


__all__ = [
    "FINITE_TRACE_COLUMN",
    "FINITE_TRACE_SAMPLES",
    "FINITE_TRACE_SEED_PURPOSE",
    "FINITE_TRACE_SIGMA",
    "FUNCTION_NORM_COLUMN",
    "TWO_FACTOR_COLUMNS",
    "adaptive_finite_trace",
    "class_centered_function_norm",
    "finite_trace_seed",
    "function_norm",
]
