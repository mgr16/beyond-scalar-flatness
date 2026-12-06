"""Worst-case, expected, and PAC-Bayes-sigma sharpness baselines."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TypeAlias, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from src.perturbations.direction_bank import trainable_named_parameters

from .hessian import LossClosure

ProfileLike: TypeAlias = (
    pd.DataFrame | Mapping[str, Sequence[object]] | Sequence[Mapping[str, object]]
)


def _records(profile: ProfileLike) -> list[Mapping[str, object]]:
    if isinstance(profile, pd.DataFrame):
        return cast(list[Mapping[str, object]], profile.to_dict(orient="records"))
    if isinstance(profile, Mapping):
        lengths = {len(values) for values in profile.values()}
        if len(lengths) != 1:
            raise ValueError("profile columns differ in length")
        length = lengths.pop() if lengths else 0
        return [
            {name: values[index] for name, values in profile.items()} for index in range(length)
        ]
    return list(profile)


def profile_column(
    profile: ProfileLike,
    column: str,
    *,
    sigma: float | None = None,
    family: str | None = None,
    replicate_id: int | None = None,
) -> np.ndarray:
    """Select one finite numeric profile column with frozen-key filters."""

    if not column:
        raise ValueError("column must be non-empty")
    selected: list[float] = []
    normalized_family = None if family is None else family.strip().upper()
    for row in _records(profile):
        if column not in row:
            raise ValueError(f"profile lacks column {column!r}")
        if normalized_family is not None:
            if "family" not in row:
                raise ValueError("family filtering requires a family column")
            if str(row["family"]).strip().upper() != normalized_family:
                continue
        if sigma is not None:
            if "sigma" not in row:
                raise ValueError("sigma filtering requires a sigma column")
            row_sigma = float(cast(float, row["sigma"]))
            if not math.isclose(row_sigma, sigma, rel_tol=1e-9, abs_tol=1e-12):
                continue
        if replicate_id is not None:
            if "replicate_id" not in row:
                raise ValueError("replicate filtering requires a replicate_id column")
            if int(cast(int, row["replicate_id"])) != replicate_id:
                continue
        selected.append(float(cast(float, row[column])))
    result = np.asarray(selected, dtype=np.float64)
    if result.size == 0:
        filters = f"family={family!r}, sigma={sigma!r}, replicate_id={replicate_id!r}"
        raise ValueError(f"profile selection is empty ({filters})")
    if not np.isfinite(result).all():
        raise ValueError(f"profile column {column!r} contains non-finite values")
    return result


def expected_sharpness(
    profile: ProfileLike,
    *,
    sigma_mid: float = 0.03,
    family: str = "B",
    replicate_id: int | None = None,
) -> float:
    """Compute ``E[delta-L]`` at the preregistered middle scale."""

    values = profile_column(
        profile,
        "delta_loss",
        sigma=sigma_mid,
        family=family,
        replicate_id=replicate_id,
    )
    return float(values.mean(dtype=np.float64))


def _cpu_norm(tensors: Sequence[Tensor]) -> float:
    squared = 0.0
    for tensor in tensors:
        values = tensor.detach().to(device="cpu", dtype=torch.float64)
        squared += float(values.square().sum())
    return math.sqrt(max(squared, 0.0))


def _loss_float(loss: Tensor) -> float:
    if loss.numel() != 1:
        raise ValueError("loss closure must return a scalar")
    value = float(loss.detach().to(device="cpu", dtype=torch.float64))
    if not math.isfinite(value):
        raise FloatingPointError("loss closure returned a non-finite value")
    return value


def worst_case_sharpness(
    model: nn.Module,
    loss_closure: LossClosure,
    rho: float,
    *,
    steps: int = 3,
    adaptive: bool = False,
    adaptive_eta: float = 0.01,
) -> float:
    """Three-step projected gradient-ascent worst-case ``delta-L``.

    In absolute mode the constraint is ``||epsilon||_2 <= rho``.  Adaptive
    mode uses the ASAM ellipsoid
    ``||epsilon / (abs(theta) + adaptive_eta)||_2 <= rho`` and its associated
    steepest-ascent direction.  Parameters are restored from exact clones even
    when evaluation raises.
    """

    if rho <= 0 or not math.isfinite(rho):
        raise ValueError("rho must be finite and positive")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if adaptive_eta <= 0 or not math.isfinite(adaptive_eta):
        raise ValueError("adaptive_eta must be finite and positive")
    named = trainable_named_parameters(model)
    if not named:
        raise ValueError("model has no trainable parameters")
    parameters = tuple(named.values())
    originals = tuple(parameter.detach().clone() for parameter in parameters)
    displacements = [torch.zeros_like(parameter) for parameter in parameters]
    scales = [original.abs().add(adaptive_eta) for original in originals]
    step_size = rho / steps
    was_training = model.training
    try:
        model.eval()
        current_loss = loss_closure()
        clean_loss = _loss_float(current_loss)
        worst_loss = clean_loss
        for _ in range(steps):
            gradients = torch.autograd.grad(
                current_loss,
                parameters,
                allow_unused=True,
            )
            filled = [
                torch.zeros_like(parameter) if gradient is None else gradient.detach()
                for parameter, gradient in zip(parameters, gradients, strict=True)
            ]
            if adaptive:
                denominator = _cpu_norm(
                    [scale * gradient for scale, gradient in zip(scales, filled, strict=True)]
                )
                directions = [
                    scale.square() * gradient
                    for scale, gradient in zip(scales, filled, strict=True)
                ]
            else:
                denominator = _cpu_norm(filled)
                directions = filled
            if denominator == 0.0:
                break
            with torch.no_grad():
                for displacement, direction in zip(displacements, directions, strict=True):
                    displacement.add_(direction, alpha=step_size / denominator)
                constraint_vector = (
                    [
                        displacement / scale
                        for displacement, scale in zip(displacements, scales, strict=True)
                    ]
                    if adaptive
                    else displacements
                )
                constraint_norm = _cpu_norm(constraint_vector)
                if constraint_norm > rho:
                    projection = rho / constraint_norm
                    for displacement in displacements:
                        displacement.mul_(projection)
                for parameter, original, displacement in zip(
                    parameters, originals, displacements, strict=True
                ):
                    parameter.copy_(original + displacement)
            current_loss = loss_closure()
            worst_loss = max(worst_loss, _loss_float(current_loss))
        return max(0.0, worst_loss - clean_loss)
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals, strict=True):
                parameter.copy_(original)
        model.train(was_training)


def worst_case_sharpness_grid(
    model: nn.Module,
    loss_closure: LossClosure,
    *,
    rhos: Sequence[float] = (0.01, 0.05),
    steps: int = 3,
    adaptive_eta: float = 0.01,
) -> dict[tuple[str, float], float]:
    """Evaluate both absolute and adaptive sharpness at every requested radius."""

    result: dict[tuple[str, float], float] = {}
    for rho in rhos:
        radius = float(rho)
        result[("absolute", radius)] = worst_case_sharpness(
            model,
            loss_closure,
            radius,
            steps=steps,
            adaptive=False,
            adaptive_eta=adaptive_eta,
        )
        result[("adaptive", radius)] = worst_case_sharpness(
            model,
            loss_closure,
            radius,
            steps=steps,
            adaptive=True,
            adaptive_eta=adaptive_eta,
        )
    return result


def pac_bayes_sigma_bisection(
    expected_delta_loss: Callable[[float], float],
    *,
    lower: float,
    upper: float,
    target: float = 0.1,
    sigma_tolerance: float = 1e-5,
    loss_tolerance: float = 1e-4,
    max_iterations: int = 40,
) -> float:
    """Bisect for the largest sigma whose expected ``delta-L`` reaches target.

    Boundary clipping is intentional: ``lower`` is returned when it already
    exceeds the target and ``upper`` when the target is not reached within the
    measured range.
    """

    if lower < 0 or upper <= lower or not math.isfinite(lower + upper):
        raise ValueError("require finite 0 <= lower < upper")
    if not math.isfinite(target):
        raise ValueError("target must be finite")
    if sigma_tolerance <= 0 or loss_tolerance < 0:
        raise ValueError("bisection tolerances are invalid")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    def evaluate(sigma: float) -> float:
        value = float(expected_delta_loss(sigma))
        if not math.isfinite(value):
            raise FloatingPointError("expected delta-loss evaluator returned non-finite value")
        return value

    low_value = evaluate(lower)
    if low_value >= target:
        return float(lower)
    high_value = evaluate(upper)
    if high_value < target:
        return float(upper)
    low, high = float(lower), float(upper)
    for _ in range(max_iterations):
        midpoint = 0.5 * (low + high)
        value = evaluate(midpoint)
        if abs(value - target) <= loss_tolerance or high - low <= sigma_tolerance:
            return midpoint
        if value < target:
            low = midpoint
        else:
            high = midpoint
    return 0.5 * (low + high)


def pac_bayes_sigma_from_profile(
    profile: ProfileLike,
    *,
    target: float = 0.1,
    family: str = "B",
    replicate_id: int | None = None,
    sigma_tolerance: float = 1e-5,
    loss_tolerance: float = 1e-4,
    max_iterations: int = 40,
) -> float:
    """Derive PAC-Bayes sigma from the existing marginal samples.

    Means are computed independently at each measured scale.  A cumulative
    maximum makes the Monte Carlo curve monotone, then linear interpolation is
    queried by the same bisection used for an online evaluator.
    """

    grouped: dict[float, list[float]] = {}
    normalized_family = family.strip().upper()
    for row in _records(profile):
        required = {"family", "sigma", "delta_loss"}
        missing = required - set(row)
        if missing:
            raise ValueError(f"profile lacks columns {sorted(missing)}")
        if str(row["family"]).strip().upper() != normalized_family:
            continue
        if replicate_id is not None and (
            "replicate_id" not in row or int(cast(int, row["replicate_id"])) != replicate_id
        ):
            continue
        sigma = float(cast(float, row["sigma"]))
        value = float(cast(float, row["delta_loss"]))
        if sigma < 0 or not math.isfinite(sigma + value):
            raise ValueError(
                "profile sigma/delta_loss values must be finite and sigma non-negative"
            )
        grouped.setdefault(sigma, []).append(value)
    if len(grouped) < 2:
        raise ValueError("PAC-Bayes sigma requires at least two measured scales")
    sigmas = np.asarray(sorted(grouped), dtype=np.float64)
    means = np.asarray(
        [np.mean(grouped[float(sigma)], dtype=np.float64) for sigma in sigmas],
        dtype=np.float64,
    )
    monotone = np.maximum.accumulate(means)

    def interpolated(sigma: float) -> float:
        return float(np.interp(sigma, sigmas, monotone))

    return pac_bayes_sigma_bisection(
        interpolated,
        lower=float(sigmas[0]),
        upper=float(sigmas[-1]),
        target=target,
        sigma_tolerance=sigma_tolerance,
        loss_tolerance=loss_tolerance,
        max_iterations=max_iterations,
    )


def pac_bayes_sigma(
    source: ProfileLike | Callable[[float], float],
    *,
    lower: float | None = None,
    upper: float | None = None,
    target: float = 0.1,
    family: str = "B",
    replicate_id: int | None = None,
) -> float:
    """Unified PAC-Bayes-sigma entry point for a profile or online evaluator."""

    if callable(source):
        if lower is None or upper is None:
            raise ValueError("callable PAC-Bayes source requires lower and upper")
        return pac_bayes_sigma_bisection(source, lower=lower, upper=upper, target=target)
    return pac_bayes_sigma_from_profile(
        source,
        target=target,
        family=family,
        replicate_id=replicate_id,
    )


__all__ = [
    "ProfileLike",
    "expected_sharpness",
    "pac_bayes_sigma",
    "pac_bayes_sigma_bisection",
    "pac_bayes_sigma_from_profile",
    "profile_column",
    "worst_case_sharpness",
    "worst_case_sharpness_grid",
]
