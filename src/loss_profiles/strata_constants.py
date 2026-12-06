"""Fix the per-stratum constants of FEATURES_V1 v1.1 by rule (ESC-004 D3).

All statistics are pooled over every direction of every canonical eligible DEV run of the
stratum, family B, replicate 0. Inputs are perturbation profiles only (outcome-blind).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.loss_profiles.features_v1 import FeatureSpecV1

STRATA_CONSTANTS_RULE = "ESC-004 D3"


@dataclass(frozen=True)
class StratumFixation:
    """Constants of one stratum plus the evidence the rule used to choose them."""

    stratum: str
    n_runs: int
    q50_loss_by_sigma: dict[str, float]
    sigma_mid: float
    tau_d: float
    sens_epsilon_loss: float
    sens_tau_distance: float
    sens_tau_support: int
    median_disagreement_by_sigma: dict[str, float]
    destruction_sigmas: tuple[float, ...]
    knee_sigma: float

    def as_json(self) -> dict[str, object]:
        return {
            "n_runs": self.n_runs,
            "q50_loss_by_sigma": self.q50_loss_by_sigma,
            "median_disagreement_by_sigma": self.median_disagreement_by_sigma,
            "destruction_sigmas": list(self.destruction_sigmas),
            "knee_sigma": self.knee_sigma,
            "sigma_mid": self.sigma_mid,
            "tau_d": self.tau_d,
            "sens_epsilon_loss": self.sens_epsilon_loss,
            "sens_tau_distance": self.sens_tau_distance,
            "sens_tau_support": self.sens_tau_support,
        }


def _sigma_key(sigma: float) -> str:
    return format(float(sigma), ".12g")


def _family_b_rows(profile: pd.DataFrame, family: str) -> pd.DataFrame:
    replicate = pd.to_numeric(profile["replicate_id"], errors="coerce")
    mask = (profile["family"].astype(str).str.upper() == family) & (replicate == 0)
    return profile.loc[mask, ["run_id", "sigma", "delta_loss", "jsd", "disagree"]]


def fix_stratum_constants(
    stratum: str, profiles: Iterable[pd.DataFrame], spec: FeatureSpecV1
) -> StratumFixation:
    """Apply ESC-004 D3.1-D3.3 to the canonical eligible profiles of one stratum.

    - sigma_mid: grid sigma whose pooled q50 of delta_loss is closest, in log scale, to the
      target (0.05 nats); ties keep the first sigma of the grid.
    - tau_d: pooled median of JSD at sigma_mid.
    - sensitivity: epsilon = pooled q50 of delta_loss at sigma_mid; tau = pooled q25 of JSD over
      the directions with delta_loss > epsilon.
    - D4.1 destruction anchors: grid sigmas whose pooled median top-1 disagreement >= 0.5 or
      pooled q50 of delta_loss >= 1.0 nat.
    - D4.2 knee: median across runs of the first sigma with q50_run(delta_loss) > knee_loss
      (the largest sigma when never reached, as in the multiscale knee feature).
    """

    rules = spec.strata
    family = rules.family
    frames = [_family_b_rows(profile, family) for profile in profiles]
    if not frames:
        raise ValueError(f"stratum {stratum} has no canonical eligible profiles")
    pooled = pd.concat(frames, ignore_index=True)
    grid = spec.families[family]
    floor = spec.multiscale.log_floor
    target = math.log(rules.sigma_mid_target_q50_loss)
    q50_by_sigma: dict[str, float] = {}
    disagreement_by_sigma: dict[str, float] = {}
    anchors: list[float] = []
    best: tuple[float, float] | None = None
    for sigma in grid:
        cell = pooled.loc[np.isclose(pooled["sigma"].to_numpy(dtype=np.float64), sigma, atol=0.0)]
        loss = cell["delta_loss"].to_numpy(dtype=np.float64)
        loss = loss[np.isfinite(loss)]
        if loss.size == 0:
            raise ValueError(f"stratum {stratum} has no finite delta_loss at sigma={sigma:g}")
        q50 = float(np.quantile(loss, 0.5, method="linear"))
        q50_by_sigma[_sigma_key(sigma)] = q50
        disagree = cell["disagree"].to_numpy(dtype=np.float64)
        disagree = disagree[np.isfinite(disagree)]
        median_disagree = float(np.median(disagree)) if disagree.size else float("nan")
        disagreement_by_sigma[_sigma_key(sigma)] = median_disagree
        if (
            median_disagree >= rules.destruction_median_disagreement
            or q50 >= rules.destruction_q50_loss
        ):
            anchors.append(float(sigma))
        distance = abs(math.log(max(q50, floor)) - target)
        if best is None or distance < best[0]:
            best = (distance, float(sigma))
    assert best is not None
    sigma_mid = best[1]
    cell = pooled.loc[np.isclose(pooled["sigma"].to_numpy(dtype=np.float64), sigma_mid, atol=0.0)]
    loss_values = cell["delta_loss"].to_numpy(dtype=np.float64)
    jsd_values = cell["jsd"].to_numpy(dtype=np.float64)
    finite = np.isfinite(loss_values) & np.isfinite(jsd_values)
    loss_values, jsd_values = loss_values[finite], jsd_values[finite]
    tau_d = float(np.quantile(jsd_values, rules.tau_d_quantile, method="linear"))
    epsilon = float(
        np.quantile(loss_values, rules.sensitivity.epsilon_loss_quantile, method="linear")
    )
    above = jsd_values[loss_values > epsilon]
    if above.size == 0:
        raise ValueError(f"stratum {stratum} has no direction with delta_loss above epsilon")
    tau = float(np.quantile(above, rules.sensitivity.tau_distance_quantile, method="linear"))
    knees: list[float] = []
    for _, run in pooled.groupby("run_id", sort=True):
        reached = None
        for sigma in grid:
            cell_loss = run.loc[
                np.isclose(run["sigma"].to_numpy(dtype=np.float64), sigma, atol=0.0), "delta_loss"
            ].to_numpy(dtype=np.float64)
            cell_loss = cell_loss[np.isfinite(cell_loss)]
            if cell_loss.size and float(np.median(cell_loss)) > spec.multiscale.knee_loss:
                reached = float(sigma)
                break
        knees.append(float(grid[-1]) if reached is None else reached)
    return StratumFixation(
        stratum=stratum,
        n_runs=len(frames),
        q50_loss_by_sigma=q50_by_sigma,
        sigma_mid=sigma_mid,
        tau_d=tau_d,
        sens_epsilon_loss=epsilon,
        sens_tau_distance=tau,
        sens_tau_support=int(above.size),
        median_disagreement_by_sigma=disagreement_by_sigma,
        destruction_sigmas=tuple(anchors),
        knee_sigma=float(np.median(np.asarray(knees, dtype=np.float64))),
    )


def build_strata_constants(
    profiles_by_stratum: Mapping[str, Iterable[pd.DataFrame]],
    spec: FeatureSpecV1,
    *,
    population: Mapping[str, object],
) -> dict[str, object]:
    """Return the JSON payload read by ``load_feature_spec`` (schema FEATURES_V1_strata)."""

    strata = {
        stratum: fix_stratum_constants(stratum, profiles, spec).as_json()
        for stratum, profiles in sorted(profiles_by_stratum.items())
    }
    return {
        "schema": "FEATURES_V1_strata",
        "rule": STRATA_CONSTANTS_RULE,
        "features_version": spec.version,
        "family": spec.strata.family,
        "population": dict(population),
        "strata": strata,
    }


__all__ = [
    "STRATA_CONSTANTS_RULE",
    "StratumFixation",
    "build_strata_constants",
    "fix_stratum_constants",
]
