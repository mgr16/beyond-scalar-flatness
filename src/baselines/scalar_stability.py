"""Scalar loss- and function-stability baselines derived from profile samples."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .sharpness import ProfileLike, expected_sharpness, profile_column


def _finite_values(values: Sequence[float] | np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if result.size == 0:
        raise ValueError("at least one sample is required")
    if not np.isfinite(result).all():
        raise ValueError("samples must be finite")
    return result


def local_entropy(delta_losses: Sequence[float] | np.ndarray, beta: float) -> float:
    """Compute ``-(1/beta) log E[exp(-beta delta-L)]`` stably."""

    if beta <= 0 or not math.isfinite(beta):
        raise ValueError("beta must be finite and positive")
    losses = _finite_values(delta_losses)
    exponents = -beta * losses
    maximum = float(exponents.max())
    log_mean_exp = maximum + math.log(float(np.exp(exponents - maximum).mean()))
    return -log_mean_exp / beta


def local_volume(
    delta_losses: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.1,
    pseudocount: float = 0.0,
) -> float:
    """Compute ``log P[delta-L <= threshold]`` from empirical samples.

    The default is the exact empirical proxy (and therefore returns ``-inf``
    when the event is absent).  A non-negative symmetric pseudocount is
    available to downstream finite-only analyses without silently changing the
    frozen definition.
    """

    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if pseudocount < 0 or not math.isfinite(pseudocount):
        raise ValueError("pseudocount must be finite and non-negative")
    losses = _finite_values(delta_losses)
    successes = int(np.count_nonzero(losses <= threshold))
    probability = (successes + pseudocount) / (losses.size + 2.0 * pseudocount)
    return -math.inf if probability == 0.0 else math.log(probability)


def expected_functional_stability(
    profile: ProfileLike,
    *,
    sigma_mid: float = 0.03,
    family: str = "B",
    replicate_id: int | None = None,
) -> float:
    """Critical FSFP-like scalar baseline ``E[JSD]`` at ``sigma_mid``."""

    values = profile_column(
        profile,
        "jsd",
        sigma=sigma_mid,
        family=family,
        replicate_id=replicate_id,
    )
    result = float(values.mean(dtype=np.float64))
    if not 0.0 <= result <= math.log(2.0) + 1e-7:
        raise ValueError("profile JSD mean lies outside [0, ln(2)]")
    return result


def functional_kl(
    profile: ProfileLike,
    *,
    sigma_mid: float = 0.03,
    family: str = "B",
    replicate_id: int | None = None,
) -> float:
    """Mean symmetric functional KL at the preregistered middle scale."""

    values = profile_column(
        profile,
        "kl_sym",
        sigma=sigma_mid,
        family=family,
        replicate_id=replicate_id,
    )
    result = float(values.mean(dtype=np.float64))
    if result < -1e-8:
        raise ValueError("functional KL must be non-negative")
    return max(0.0, result)


def functional_disagreement(
    profile: ProfileLike,
    *,
    sigma_mid: float = 0.03,
    family: str = "B",
    replicate_id: int | None = None,
) -> float:
    """Mean top-1 disagreement rate at ``sigma_mid`` from the profile rows (ESC-004 D10.1).

    A prediction-stability proxy for the FSFP-like comparison; it draws no new perturbations.
    """

    values = profile_column(
        profile,
        "disagree",
        sigma=sigma_mid,
        family=family,
        replicate_id=replicate_id,
    )
    result = float(values.mean(dtype=np.float64))
    if not -1e-12 <= result <= 1.0 + 1e-12:
        raise ValueError("profile disagreement mean lies outside [0, 1]")
    return min(1.0, max(0.0, result))


def functional_logit_l2(
    profile: ProfileLike,
    *,
    sigma_mid: float = 0.03,
    family: str = "B",
    replicate_id: int | None = None,
) -> float:
    """Mean centred-logit L2 change at ``sigma_mid`` from the profile rows (AMD-004, ESC-005 D2).

    The scalar analogue of the logit-variance indicator of FSFP's appendix C.8; it draws no new
    perturbations and reuses the samples of every other ``sigma_mid`` baseline.
    """

    values = profile_column(
        profile,
        "l2_logits",
        sigma=sigma_mid,
        family=family,
        replicate_id=replicate_id,
    )
    result = float(values.mean(dtype=np.float64))
    if not math.isfinite(result) or result < -1e-12:
        raise ValueError("profile centred-logit L2 mean must be finite and non-negative")
    return max(0.0, result)


def scalar_stability_baselines(
    profile: ProfileLike,
    *,
    sigma_mid: float = 0.03,
    family: str = "B",
    replicate_id: int | None = None,
    volume_threshold: float = 0.1,
    volume_pseudocount: float = 0.0,
) -> dict[str, float]:
    """Derive every mandatory scalar profile baseline from the same samples."""

    losses = profile_column(
        profile,
        "delta_loss",
        sigma=sigma_mid,
        family=family,
        replicate_id=replicate_id,
    )
    return {
        "baseline_expected_sharpness_sigma_mid": expected_sharpness(
            profile,
            sigma_mid=sigma_mid,
            family=family,
            replicate_id=replicate_id,
        ),
        "baseline_local_entropy_beta_1": local_entropy(losses, 1.0),
        "baseline_local_entropy_beta_10": local_entropy(losses, 10.0),
        "baseline_local_volume": local_volume(
            losses,
            threshold=volume_threshold,
            pseudocount=volume_pseudocount,
        ),
        "baseline_functional_stability_jsd_sigma_mid": expected_functional_stability(
            profile,
            sigma_mid=sigma_mid,
            family=family,
            replicate_id=replicate_id,
        ),
        "baseline_functional_kl_sigma_mid": functional_kl(
            profile,
            sigma_mid=sigma_mid,
            family=family,
            replicate_id=replicate_id,
        ),
        "baseline_functional_disagreement_sigma_mid": functional_disagreement(
            profile,
            sigma_mid=sigma_mid,
            family=family,
            replicate_id=replicate_id,
        ),
        "baseline_functional_logit_l2_sigma_mid": functional_logit_l2(
            profile,
            sigma_mid=sigma_mid,
            family=family,
            replicate_id=replicate_id,
        ),
    }


# Compact aliases useful in tables.
local_entropy_proxy = local_entropy
local_volume_proxy = local_volume
functional_stability = expected_functional_stability


__all__ = [
    "expected_functional_stability",
    "functional_disagreement",
    "functional_kl",
    "functional_logit_l2",
    "functional_stability",
    "local_entropy",
    "local_entropy_proxy",
    "local_volume",
    "local_volume_proxy",
    "scalar_stability_baselines",
]
