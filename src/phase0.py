"""CPU-fast mathematical validation suite for GNG-0."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

MASTER_SEED = 20_260_716


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    details: str


def quadratic_analytic_check(seed: int = MASTER_SEED) -> CheckResult:
    """Verify E and Var of delta-L for a known 1,000-D diagonal Hessian."""

    dimension, samples, sigma = 1_000, 4_096, 1.0
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((samples, dimension))
    delta_loss = 0.5 * sigma**2 * np.square(directions).sum(axis=1, dtype=np.float64)
    expected_mean = 0.5 * sigma**2 * dimension
    expected_variance = 0.5 * sigma**4 * dimension
    mean_error = abs(float(delta_loss.mean()) - expected_mean) / expected_mean
    variance_error = abs(float(delta_loss.var(ddof=1)) - expected_variance) / expected_variance
    passed = mean_error < 1e-3 and variance_error < 0.06
    return CheckResult(
        "quadratic_analytic",
        passed,
        (
            f"mean_relative_error={mean_error:.6g}; "
            f"variance_relative_error={variance_error:.6g}; n_delta={samples}"
        ),
    )


def monte_carlo_rate_check(seed: int = MASTER_SEED) -> CheckResult:
    """Estimate RMSE across independent banks and recover the n^-1/2 rate."""

    rng = np.random.default_rng(seed)
    sample_counts = np.array([8, 16, 32, 64, 128, 256, 512])
    dimension, replicates = 128, 128
    target = 0.5 * dimension
    errors: list[float] = []
    for count in sample_counts:
        estimates = np.empty(replicates, dtype=np.float64)
        for replicate in range(replicates):
            values = rng.standard_normal((int(count), dimension))
            estimates[replicate] = 0.5 * np.square(values).sum(axis=1).mean()
        errors.append(float(np.sqrt(np.mean(np.square(estimates - target)))))
    slope = float(np.polyfit(np.log(sample_counts), np.log(errors), 1)[0])
    return CheckResult(
        "monte_carlo_rate",
        abs(slope + 0.5) <= 0.1,
        f"log_log_slope={slope:.6g}; expected=-0.5+/-0.1; rmse={errors}",
    )


def logistic_profile_check(seed: int = MASTER_SEED) -> CheckResult:
    """A convex logistic model must yield a smooth monotone median profile."""

    rng = np.random.default_rng(seed)
    examples, dimension = 512, 5
    features = rng.normal(size=(examples, dimension))
    truth = rng.normal(size=dimension)
    labels = rng.binomial(1, 1.0 / (1.0 + np.exp(-(features @ truth))))

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        signed = 2 * labels - 1
        margins = signed * (features @ weights)
        loss = np.logaddexp(0.0, -margins).mean()
        gradient = -(features * (signed / (1.0 + np.exp(margins)))[:, None]).mean(axis=0)
        return float(loss), gradient

    optimum = minimize(
        lambda weights: objective(weights),
        np.zeros(dimension),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-11, "maxiter": 1_000},
    ).x
    base_loss = objective(optimum)[0]
    directions = rng.normal(size=(512, dimension))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    sigmas = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1])
    medians = []
    for sigma in sigmas:
        losses = np.array([objective(optimum + sigma * direction)[0] for direction in directions])
        medians.append(float(np.median(losses - base_loss)))
    differences = np.diff(medians)
    monotone = bool(np.all(differences >= -1e-11))
    finite = bool(np.all(np.isfinite(medians)))
    return CheckResult(
        "logistic_convex_profile",
        monotone and finite,
        f"monotone={monotone}; median_delta_loss={medians}",
    )


def deep_linear_symmetry_check(seed: int = MASTER_SEED) -> CheckResult:
    """Separate exact function preservation from parameterization-sensitive sharpness."""

    rng = np.random.default_rng(seed)
    inputs = rng.normal(size=(64, 4))
    targets = rng.normal(size=(64, 2))
    w1 = rng.normal(size=(5, 4))
    w2 = rng.normal(size=(3, 5))
    w3 = rng.normal(size=(2, 3))

    def output(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.asarray(inputs @ a.T @ b.T @ c.T)

    transformed_w1, transformed_w2 = w1.copy(), w2.copy()
    alpha = 10.0
    transformed_w1[0] *= alpha
    transformed_w2[:, 0] /= alpha
    baseline = output(w1, w2, w3)
    transformed = output(transformed_w1, transformed_w2, w3)
    function_drift = float(np.max(np.abs(baseline - transformed)))

    epsilon = rng.normal(scale=1e-3, size=w1.shape)

    def loss(predictions: np.ndarray) -> float:
        return float(np.square(predictions - targets).mean())

    delta_original = loss(output(w1 + epsilon, w2, w3)) - loss(baseline)
    delta_reparameterized = loss(output(transformed_w1 + epsilon, transformed_w2, w3)) - loss(
        transformed
    )
    sharpness_difference = abs(delta_original - delta_reparameterized)
    passed = function_drift < 1e-10 and sharpness_difference > 1e-8
    return CheckResult(
        "deep_linear_symmetry",
        passed,
        (
            f"max_output_drift={function_drift:.6g}; "
            f"absolute_delta_loss_difference={sharpness_difference:.6g}"
        ),
    )


def relu_symmetry_check(seed: int = MASTER_SEED) -> CheckResult:
    """Permutation and compensated positive rescaling preserve ReLU logits."""

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(128, 7))
    w1, b1 = rng.normal(size=(11, 7)), rng.normal(size=11)
    w2, b2 = rng.normal(size=(4, 11)), rng.normal(size=4)

    def relu(values: np.ndarray) -> np.ndarray:
        return np.asarray(np.maximum(values, 0.0))

    def logits(a: np.ndarray, c: np.ndarray, d: np.ndarray, e: np.ndarray) -> np.ndarray:
        return np.asarray(relu(x @ a.T + c) @ d.T + e)

    base = logits(w1, b1, w2, b2)

    permutation = rng.permutation(w1.shape[0])
    permuted = logits(w1[permutation], b1[permutation], w2[:, permutation], b2)
    alpha = 10.0
    scaled_w1, scaled_b1, scaled_w2 = w1.copy(), b1.copy(), w2.copy()
    scaled_w1[3] *= alpha
    scaled_b1[3] *= alpha
    scaled_w2[:, 3] /= alpha
    scaled = logits(scaled_w1, scaled_b1, scaled_w2, b2)
    drift = max(float(np.max(np.abs(base - permuted))), float(np.max(np.abs(base - scaled))))
    return CheckResult("relu_exact_symmetries", drift < 1e-10, f"max_logits_drift={drift:.6g}")


def multiscale_synthetic_check(seed: int = MASTER_SEED) -> CheckResult:
    """Recover the planted narrow scale in a two-dimensional nested basin."""

    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((4_096, 2))
    sigmas = np.logspace(-4, 0, 13)
    planted_scale = 1e-2
    medians: list[float] = []
    for sigma in sigmas:
        radius_squared = np.square(sigma * directions).sum(axis=1)
        values = 0.5 * radius_squared + 0.02 * (
            1.0 - np.exp(-radius_squared / (2.0 * planted_scale**2))
        )
        medians.append(float(np.median(values)))
    low_slope = float(np.polyfit(np.log(sigmas[:5]), np.log(medians[:5]), 1)[0])
    high_slope = float(np.polyfit(np.log(sigmas[-5:]), np.log(medians[-5:]), 1)[0])
    knee_index = int(np.argmax(np.asarray(medians) >= 0.01))
    recovered_scale = float(sigmas[knee_index])
    passed = (
        abs(low_slope - high_slope) > 0.5
        and planted_scale / 3 <= recovered_scale <= planted_scale * 3
    )
    return CheckResult(
        "synthetic_multiscale",
        passed,
        (
            f"planted_scale={planted_scale}; recovered_scale={recovered_scale:.6g}; "
            f"slopes=({low_slope:.6g},{high_slope:.6g})"
        ),
    )


def cdf_properties_check(seed: int = MASTER_SEED) -> CheckResult:
    rng = np.random.default_rng(seed)
    delta_loss = rng.lognormal(mean=-3.0, sigma=1.0, size=1_024)
    function_distance = rng.beta(1.5, 8.0, size=1_024)
    loss_thresholds = np.array([0.01, 0.05, 0.1, 0.5])
    distance_thresholds = np.array([0.005, 0.01, 0.05, 0.2])
    cdf = np.array(
        [
            [
                np.mean((delta_loss <= loss_limit) & (function_distance <= distance_limit))
                for distance_limit in distance_thresholds
            ]
            for loss_limit in loss_thresholds
        ]
    )
    bounded = bool(np.all((cdf >= 0.0) & (cdf <= 1.0)))
    monotone = bool(np.all(np.diff(cdf, axis=0) >= 0.0) and np.all(np.diff(cdf, axis=1) >= 0.0))
    return CheckResult(
        "joint_cdf_properties", bounded and monotone, f"bounded={bounded}; monotone={monotone}"
    )


def fp64_cancellation_check() -> CheckResult:
    base, exact_delta = np.float64(10_000.0), np.float64(1e-6)
    measured64 = np.float64(base + exact_delta) - base
    measured32 = np.float32(base + exact_delta) - np.float32(base)
    relative_error64 = abs(float(measured64 - exact_delta)) / float(exact_delta)
    passed = bool(relative_error64 < 1e-6 and measured32 == 0.0 and measured64 > 0.0)
    return CheckResult(
        "fp64_cancellation",
        passed,
        (
            f"delta64={measured64:.12g}; delta32={float(measured32):.12g}; "
            f"relative_error64={relative_error64:.6g}"
        ),
    )


CHECKS: tuple[Callable[[], CheckResult], ...] = (
    quadratic_analytic_check,
    monte_carlo_rate_check,
    logistic_profile_check,
    deep_linear_symmetry_check,
    relu_symmetry_check,
    multiscale_synthetic_check,
    cdf_properties_check,
    fp64_cancellation_check,
)


def run_phase0(
    output: str | Path = "artifacts/metrics/phase0_report.md",
) -> tuple[CheckResult, ...]:
    results = tuple(check() for check in CHECKS)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    overall = all(result.passed for result in results)
    lines = [
        "# Phase 0 validation report",
        "",
        f"**GNG-0: {'PASS' if overall else 'FAIL'}**",
        "",
        "| Check | Status | Details |",
        "|---|---:|---|",
    ]
    lines.extend(
        (
            f"| `{result.name}` | {'PASS' if result.passed else 'FAIL'} | "
            f"{result.details.replace('|', '/')} |"
        )
        for result in results
    )
    lines.extend(["", "Generated deterministically with master seed `20260716`.", ""])
    destination.write_text("\n".join(lines), encoding="utf-8")
    return results
