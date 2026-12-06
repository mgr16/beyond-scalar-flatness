"""Mandatory scientific and control generalization baselines (T11)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.functional_metrics.fused_eval import BatchInputs, FixedBatch, LossSpec, fp64_sum_cpu

from .hessian import (
    HessianEstimates,
    empirical_loss,
    estimate_diagonal_fisher,
    estimate_hessian,
    hessian_trace_hutchinson,
    hessian_vector_product,
    hutchinson_trace,
    lanczos,
    lanczos_largest_eigenvalue,
    make_loss_closure,
)
from .norms import (
    l2_path_norm,
    median_normalized_margin,
    normalized_logit_margins,
    parameter_count,
    parameter_l2_norm,
)
from .scalar_stability import (
    expected_functional_stability,
    functional_disagreement,
    functional_kl,
    functional_logit_l2,
    local_entropy,
    local_volume,
    scalar_stability_baselines,
)
from .sharpness import (
    ProfileLike,
    expected_sharpness,
    pac_bayes_sigma,
    pac_bayes_sigma_bisection,
    pac_bayes_sigma_from_profile,
    worst_case_sharpness,
    worst_case_sharpness_grid,
)
from .two_factor import (
    FINITE_TRACE_COLUMN,
    FUNCTION_NORM_COLUMN,
    TWO_FACTOR_COLUMNS,
    adaptive_finite_trace,
    finite_trace_seed,
    function_norm,
)

MANDATORY_SHARPNESS_RADII: tuple[float, float] = (0.01, 0.05)

BASELINE_CONTROL_COLUMNS: tuple[str, ...] = (
    "baseline_train_loss",
    "baseline_train_accuracy",
    "baseline_train_nll",
    "baseline_parameter_l2_norm",
    "baseline_num_params",
    "baseline_n_train",
    "baseline_label_noise",
)
BASELINE_B1_COLUMNS: tuple[str, ...] = (
    *BASELINE_CONTROL_COLUMNS,
    "baseline_margin",
    "baseline_l2_path_norm",
)
BASELINE_B2_ADDITIONS: tuple[str, ...] = (
    "baseline_hessian_lambda_max",
    "baseline_hessian_trace",
    "baseline_sharpness_absolute_rho_0p01",
    "baseline_sharpness_absolute_rho_0p05",
    "baseline_sharpness_adaptive_rho_0p01",
    "baseline_sharpness_adaptive_rho_0p05",
    "baseline_expected_sharpness_sigma_mid",
    "baseline_pac_bayes_sigma",
    "baseline_local_entropy_beta_1",
    "baseline_local_entropy_beta_10",
    "baseline_local_volume",
    # AMD-004 (ESC-005 D1): the two-factor pair of Cheng et al. (arXiv:2606.29043).
    FUNCTION_NORM_COLUMN,
    FINITE_TRACE_COLUMN,
)
BASELINE_B2_COLUMNS: tuple[str, ...] = (*BASELINE_B1_COLUMNS, *BASELINE_B2_ADDITIONS)
BASELINE_B3_ADDITIONS: tuple[str, ...] = (
    "baseline_functional_stability_jsd_sigma_mid",
    "baseline_functional_kl_sigma_mid",
    # ESC-004 D10.1: prediction-stability proxy derived from the profile rows (no GPU).
    "baseline_functional_disagreement_sigma_mid",
    # AMD-004 (ESC-005 D2): centred-logit L2 change, analogue of FSFP's logit variance (no GPU).
    "baseline_functional_logit_l2_sigma_mid",
)
BASELINE_B3_COLUMNS: tuple[str, ...] = (*BASELINE_B2_COLUMNS, *BASELINE_B3_ADDITIONS)
BASELINE_COLUMNS: tuple[str, ...] = BASELINE_B3_COLUMNS
BASELINE_SCIENTIFIC_COLUMNS: tuple[str, ...] = tuple(
    column for column in BASELINE_COLUMNS if column not in BASELINE_CONTROL_COLUMNS
)

# Concise cumulative aliases used by the meta-dataset feature-set registry.
B1_COLUMNS = BASELINE_B1_COLUMNS
B2_COLUMNS = BASELINE_B2_COLUMNS
B3_COLUMNS = BASELINE_B3_COLUMNS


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


def _coerce_train_eval(
    train_eval: FixedBatch | tuple[BatchInputs, Tensor],
) -> tuple[BatchInputs, Tensor]:
    if isinstance(train_eval, FixedBatch):
        if train_eval.targets is None:
            raise ValueError("train_eval targets are required")
        inputs, targets = train_eval.inputs, train_eval.targets
    elif isinstance(train_eval, tuple) and len(train_eval) == 2:
        inputs, targets = train_eval
    else:
        raise TypeError("train_eval must be FixedBatch or an (inputs, targets) tuple")
    if targets.ndim == 0 or targets.shape[0] == 0:
        raise ValueError("train_eval must contain at least one example")
    return inputs, targets


def _clean_controls(
    model: nn.Module,
    inputs: BatchInputs,
    targets: Tensor,
    loss_spec: LossSpec,
) -> tuple[Tensor, dict[str, float]]:
    device = _model_device(model)
    moved_inputs = _to_device(inputs, device)
    moved_targets = targets.to(device=device)
    with torch.no_grad():
        logits = _forward_logits(model, moved_inputs).to(dtype=torch.float32)
        losses = loss_spec.per_example(logits, moved_targets)
        nll = F.cross_entropy(logits, moved_targets.long(), reduction="none")
        accuracy = (logits.argmax(dim=-1) == moved_targets.long()).to(torch.float32)
    count = int(targets.shape[0])
    if logits.shape[0] != count:
        raise ValueError("model output and train targets differ in length")
    controls = {
        "baseline_train_loss": float(fp64_sum_cpu(losses) / count),
        "baseline_train_accuracy": float(fp64_sum_cpu(accuracy) / count),
        "baseline_train_nll": float(fp64_sum_cpu(nll) / count),
        "baseline_margin": median_normalized_margin(logits, moved_targets),
    }
    return logits, controls


def compute_baselines(
    model: nn.Module,
    train_eval: FixedBatch | tuple[BatchInputs, Tensor],
    *,
    probe: FixedBatch | BatchInputs,
    profile: ProfileLike,
    loss_spec: LossSpec | None = None,
    sigma_mid: float,
    profile_family: str = "B",
    replicate_id: int | None = None,
    n_train: int | None = None,
    label_noise: float = 0.0,
    hessian_max_examples: int = 2048,
    lanczos_iterations: int = 20,
    hutchinson_probes: int = 16,
    sharpness_steps: int = 3,
    adaptive_eta: float = 0.01,
    volume_threshold: float = 0.1,
    volume_pseudocount: float = 0.0,
    seed: int = 0,
) -> dict[str, float]:
    """Compute the complete frozen §4.8 baseline battery.

    The returned mapping contains exactly :data:`BASELINE_COLUMNS`, all with a
    stable ``baseline_`` prefix.  Profile-derived quantities reuse the supplied
    long-form marginal rows rather than drawing any new perturbations.  ``sigma_mid`` is the
    stratum's constant from ``configs/FEATURES_V1_strata.json`` (ESC-004 D3/D10.1) and has no
    default: every sigma_mid quantity (expected sharpness, local entropy/volume, functional
    JSD/KL/disagreement/logit L2) is evaluated at it. ``probe`` is the canonical probe (FROZEN-03,
    labels never used) on which the AMD-004 function norm is evaluated; the AMD-004 finite-scale
    trace uses the full ``train_eval`` batch and directions seeded from ``seed``.
    """

    if not 0.0 <= label_noise <= 1.0:
        raise ValueError("label_noise must lie in [0, 1]")
    inputs, targets = _coerce_train_eval(train_eval)
    count = int(targets.shape[0])
    resolved_n_train = count if n_train is None else int(n_train)
    if resolved_n_train <= 0:
        raise ValueError("n_train must be positive")
    spec = loss_spec or LossSpec()
    was_training = model.training
    try:
        model.eval()
        _, result = _clean_controls(model, inputs, targets, spec)
        result.update(
            {
                "baseline_l2_path_norm": l2_path_norm(model, inputs),
                "baseline_parameter_l2_norm": parameter_l2_norm(model),
                "baseline_num_params": float(parameter_count(model)),
                "baseline_n_train": float(resolved_n_train),
                "baseline_label_noise": float(label_noise),
            }
        )
        closure = make_loss_closure(
            model,
            inputs,
            targets,
            spec,
            max_examples=hessian_max_examples,
        )
        parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
        hessian = estimate_hessian(
            closure,
            parameters,
            lanczos_iterations=lanczos_iterations,
            hutchinson_probes=hutchinson_probes,
            seed=seed,
        )
        result.update(
            {
                "baseline_hessian_lambda_max": hessian.lambda_max,
                "baseline_hessian_trace": hessian.trace,
            }
        )
        sharpness = worst_case_sharpness_grid(
            model,
            closure,
            rhos=MANDATORY_SHARPNESS_RADII,
            steps=sharpness_steps,
            adaptive_eta=adaptive_eta,
        )
        result.update(
            {
                "baseline_sharpness_absolute_rho_0p01": sharpness[("absolute", 0.01)],
                "baseline_sharpness_absolute_rho_0p05": sharpness[("absolute", 0.05)],
                "baseline_sharpness_adaptive_rho_0p01": sharpness[("adaptive", 0.01)],
                "baseline_sharpness_adaptive_rho_0p05": sharpness[("adaptive", 0.05)],
            }
        )
        result[FUNCTION_NORM_COLUMN] = function_norm(model, probe)
        result[FINITE_TRACE_COLUMN] = adaptive_finite_trace(
            model,
            inputs,
            targets,
            spec,
            seed=finite_trace_seed(seed),
        )
        result.update(
            scalar_stability_baselines(
                profile,
                sigma_mid=sigma_mid,
                family=profile_family,
                replicate_id=replicate_id,
                volume_threshold=volume_threshold,
                volume_pseudocount=volume_pseudocount,
            )
        )
        result["baseline_pac_bayes_sigma"] = pac_bayes_sigma_from_profile(
            profile,
            target=0.1,
            family=profile_family,
            replicate_id=replicate_id,
        )
    finally:
        model.train(was_training)
    if set(result) != set(BASELINE_COLUMNS):
        missing = sorted(set(BASELINE_COLUMNS) - set(result))
        extra = sorted(set(result) - set(BASELINE_COLUMNS))
        raise RuntimeError(f"baseline schema mismatch; missing={missing}, extra={extra}")
    return {column: float(result[column]) for column in BASELINE_COLUMNS}


__all__ = [
    "B1_COLUMNS",
    "B2_COLUMNS",
    "B3_COLUMNS",
    "BASELINE_B1_COLUMNS",
    "BASELINE_B2_ADDITIONS",
    "BASELINE_B2_COLUMNS",
    "BASELINE_B3_ADDITIONS",
    "BASELINE_B3_COLUMNS",
    "BASELINE_COLUMNS",
    "BASELINE_CONTROL_COLUMNS",
    "BASELINE_SCIENTIFIC_COLUMNS",
    "FINITE_TRACE_COLUMN",
    "FUNCTION_NORM_COLUMN",
    "MANDATORY_SHARPNESS_RADII",
    "TWO_FACTOR_COLUMNS",
    "HessianEstimates",
    "adaptive_finite_trace",
    "compute_baselines",
    "empirical_loss",
    "estimate_diagonal_fisher",
    "estimate_hessian",
    "expected_functional_stability",
    "expected_sharpness",
    "finite_trace_seed",
    "function_norm",
    "functional_disagreement",
    "functional_kl",
    "functional_logit_l2",
    "hessian_trace_hutchinson",
    "hessian_vector_product",
    "hutchinson_trace",
    "l2_path_norm",
    "lanczos",
    "lanczos_largest_eigenvalue",
    "local_entropy",
    "local_volume",
    "make_loss_closure",
    "median_normalized_margin",
    "normalized_logit_margins",
    "pac_bayes_sigma",
    "pac_bayes_sigma_bisection",
    "pac_bayes_sigma_from_profile",
    "parameter_count",
    "parameter_l2_norm",
    "scalar_stability_baselines",
    "worst_case_sharpness",
    "worst_case_sharpness_grid",
]
