"""Outcome-blind GNG-1 pre-evaluation (AMD-003 B11; ``analyze.py --preflight-outcome-blind``).

Evaluates everything GNG-1 needs that does not touch outcomes: G1 and the D6 exclusions from the
reliability table, G2 from the FEATURES_V1 table, G6-piloto from the T17 cost rows, and the D3/D4
stratum constants. It never reads ``meta.parquet`` nor any outcome artifact. The report also
compares the recomputed values with the ESC-004 pre-evaluation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.loss_profiles.features_v1 import FeatureSpecV1, StratumConstants
from src.statistics.pilot_analysis import (
    G2_MIN_PAIRS,
    G6_ABSOLUTE_MAX_SECONDS,
    G6_FAMILY_B_AGGREGATE_MAX,
    P2_PROFILE_COUNT,
    CostSummary,
    ReliabilitySummary,
    analyze_scale_redundancy_tables,
    summarize_cost,
    summarize_reliability,
)

NAMED_FEATURES: tuple[str, ...] = (
    "feature_joint__b__strat__si_q",
    "feature_joint__b__strat__pd_q",
    "feature_joint__b__strat__rho_jsd",
)
# ESC-004 pre-evaluation on the snapshot and the B11 tolerances (P1 resumption plan §3, B11).
ESC004_G2_PAIRS: Mapping[str, tuple[int, int]] = {
    "fmnist-cnn_small": (18, 21),
    "fmnist-mlp": (21, 28),
}
ESC004_G2_TOLERANCE = 2
ESC004_G6_MAX_SECONDS = 163.9
ESC004_G6_FAMILY_B: Mapping[str, float] = {"fmnist-cnn_small": 0.285, "fmnist-mlp": 0.208}
ESC004_G6_TOLERANCE = 0.01
# D3/D4 constants (sigma_mid, destruction anchors, knee), compared exactly.
ESC004_CONSTANTS: Mapping[str, tuple[float, tuple[float, ...], float]] = {
    "fmnist-cnn_small": (0.1, (1.0,), 0.3),
    "fmnist-mlp": (0.5, (), 1.0),
}
# D6.3: G1 on non-degenerate entries (median, share >= 0.8), then informative after-exclusion
# values and the joint block. ESC-004 measured that block on the v1.0 joint features, i.e.
# without the stratified quantile block (``__strat__``) that v1.1 adds.
ESC004_G1: tuple[float, float] = (0.991, 0.829)
ESC004_AFTER_EXCLUSION: Mapping[str, tuple[float, float]] = {
    "fmnist-cnn_small": (0.991, 0.947),
    "fmnist-mlp": (0.995, 0.931),
}
ESC004_JOINT_BLOCK_V10: Mapping[str, float] = {"fmnist-cnn_small": 0.914, "fmnist-mlp": 0.912}
ESC004_G1_TOLERANCE = 0.01
PD_Q_MIN_SPEARMAN = 0.99


@dataclass(frozen=True)
class PreflightResult:
    """All outcome-blind GNG-1 ingredients."""

    n_runs: Mapping[str, int]
    constants: Mapping[str, StratumConstants]
    reliability: ReliabilitySummary
    named_icc: pd.DataFrame
    scale_redundancy: pd.DataFrame
    cost: CostSummary
    pd_q_alignment: pd.DataFrame
    concordance: pd.DataFrame

    @property
    def g2_pairs(self) -> dict[str, tuple[int, int]]:
        rows = self.scale_redundancy.loc[
            self.scale_redundancy["feature_filter"] == "joint_nondegenerate"
        ]
        return {
            str(scope): (int(group["nonredundant"].astype(bool).sum()), len(group))
            for scope, group in rows.groupby("scope", sort=True)
        }

    @property
    def g2_passed(self) -> bool:
        return self.g2_pairs.get("pooled", (0, 0))[0] >= G2_MIN_PAIRS


def _sigma_column(sigma: float) -> str:
    token = f"{sigma:g}".replace(".", "p").replace("-", "m")
    return f"feature_marginal__b__sigma_{token}__jsd__q10"


def pd_q_alignment(
    features: pd.DataFrame, constants: Mapping[str, StratumConstants]
) -> pd.DataFrame:
    """Spearman of the named PD_Q with q10(JSD) at the stratum's sigma_mid (ESC-004 H/D3)."""

    rows: list[dict[str, object]] = []
    for stratum, group in features.groupby("stratum", sort=True):
        reference = _sigma_column(constants[str(stratum)].sigma_mid)
        if reference not in group or "feature_joint__b__strat__pd_q" not in group:
            rho = float("nan")
        else:
            rho = float(
                spearmanr(group["feature_joint__b__strat__pd_q"], group[reference]).statistic
            )
        rows.append(
            {
                "stratum": str(stratum),
                "reference": reference,
                "n_runs": len(group),
                "spearman": rho,
                "passed": math.isfinite(rho) and rho >= PD_Q_MIN_SPEARMAN,
            }
        )
    return pd.DataFrame(rows)


def _named_icc(reliability: pd.DataFrame) -> pd.DataFrame:
    rows = reliability.loc[reliability["feature"].isin(NAMED_FEATURES)]
    columns = [
        column for column in ("stratum", "feature", "icc", "is_degenerate") if column in rows
    ]
    return rows.loc[:, columns].sort_values(["feature", "stratum"]).reset_index(drop=True)


def joint_block_v10(summary: ReliabilitySummary) -> dict[str, float]:
    """Median ICC of the kept joint features without the v1.1 stratified block, per stratum."""

    kept: dict[str, list[float]] = defaultdict(list)
    for key, value in summary.values.items():
        stratum, _, feature = key.rpartition("::")
        if (
            feature.startswith("feature_joint")
            and "__strat__" not in feature
            and feature not in summary.excluded.get(stratum, frozenset())
        ):
            kept[stratum].append(value)
    return {stratum: float(np.median(values)) for stratum, values in sorted(kept.items())}


def _close(observed: float, expected: float, tolerance: float) -> bool:
    return math.isfinite(observed) and abs(observed - expected) <= tolerance + 1e-12


def _reliability_concordance(summary: ReliabilitySummary) -> list[dict[str, object]]:
    tolerance = f"+-{ESC004_G1_TOLERANCE}"
    checks: list[tuple[str, float, float]] = [
        ("G1 median ICC (non-degenerate)", ESC004_G1[0], summary.median_icc),
        ("G1 share ICC>=0.8 (non-degenerate)", ESC004_G1[1], summary.proportion_at_least_0_8),
    ]
    for stratum, (median, share) in ESC004_AFTER_EXCLUSION.items():
        observed = summary.after_exclusion.get(stratum, (float("nan"), float("nan")))
        checks.append((f"after exclusion median ICC {stratum}", median, observed[0]))
        checks.append((f"after exclusion share >=0.8 {stratum}", share, observed[1]))
    joint = joint_block_v10(summary)
    for stratum, expected in ESC004_JOINT_BLOCK_V10.items():
        checks.append(
            (
                f"joint block median ICC, v1.0 features {stratum}",
                expected,
                joint.get(stratum, math.nan),
            )
        )
    return [
        {
            "check": check,
            "esc004": f"{expected:.3f}",
            "recomputed": f"{observed:.4f}",
            "tolerance": tolerance,
            "within": _close(observed, expected, ESC004_G1_TOLERANCE),
        }
        for check, expected, observed in checks
    ]


def _constants_concordance(constants: Mapping[str, StratumConstants]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for stratum, (sigma_mid, anchors, knee) in ESC004_CONSTANTS.items():
        value = constants.get(stratum)
        for label, expected, observed in (
            ("sigma_mid", f"{sigma_mid:g}", None if value is None else f"{value.sigma_mid:g}"),
            (
                "destruction anchors",
                ",".join(f"{sigma:g}" for sigma in anchors) or "none",
                None
                if value is None
                else ",".join(f"{sigma:g}" for sigma in value.destruction_sigmas) or "none",
            ),
            ("knee_sigma", f"{knee:g}", None if value is None else f"{value.knee_sigma:g}"),
        ):
            rows.append(
                {
                    "check": f"{label} {stratum}",
                    "esc004": expected,
                    "recomputed": observed or "n/a",
                    "tolerance": "exact",
                    "within": observed == expected,
                }
            )
    return rows


def _concordance(
    g2: Mapping[str, tuple[int, int]],
    cost: CostSummary,
    alignment: pd.DataFrame,
    *,
    summary: ReliabilitySummary,
    constants: Mapping[str, StratumConstants],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = [
        *_constants_concordance(constants),
        *_reliability_concordance(summary),
    ]
    for stratum, (reference, total) in ESC004_G2_PAIRS.items():
        observed = g2.get(stratum)
        rows.append(
            {
                "check": f"G2 pairs {stratum}",
                "esc004": f"{reference}/{total}",
                "recomputed": "n/a" if observed is None else f"{observed[0]}/{observed[1]}",
                "tolerance": f"+-{ESC004_G2_TOLERANCE} pairs",
                "within": observed is not None
                and observed[1] == total
                and abs(observed[0] - reference) <= ESC004_G2_TOLERANCE,
            }
        )
    maximum = cost.absolute_max_seconds
    rows.append(
        {
            "check": "G6 max A+B profile seconds",
            "esc004": f"{ESC004_G6_MAX_SECONDS:.1f}",
            "recomputed": f"{maximum:.1f}",
            "tolerance": "<= 180 s (gate)",
            "within": math.isfinite(maximum) and maximum <= G6_ABSOLUTE_MAX_SECONDS,
        }
    )
    aggregates = cost.family_b_aggregate_by_stratum
    for stratum, expected in ESC004_G6_FAMILY_B.items():
        value = aggregates.get(stratum, float("nan"))
        rows.append(
            {
                "check": f"G6 family-B aggregate {stratum}",
                "esc004": f"{expected:.3f}",
                "recomputed": f"{value:.3f}",
                "tolerance": f"+-{ESC004_G6_TOLERANCE}",
                "within": math.isfinite(value) and abs(value - expected) <= ESC004_G6_TOLERANCE,
            }
        )
    for row in alignment.itertuples(index=False):
        rows.append(
            {
                "check": f"Spearman(PD_Q, q10 JSD at sigma_mid) {row.stratum}",
                "esc004": f">= {PD_Q_MIN_SPEARMAN}",
                "recomputed": f"{row.spearman:.4f}",
                "tolerance": "-",
                "within": bool(row.passed),
            }
        )
    return pd.DataFrame(rows)


def run_preflight(
    features: pd.DataFrame,
    reliability: pd.DataFrame,
    cost_rows: pd.DataFrame,
    spec: FeatureSpecV1,
) -> PreflightResult:
    """Pre-evaluate G1/G2/G6-piloto and the D3/D4 constants without any outcome."""

    if "stratum" not in features:
        raise ValueError("FEATURES_V1 table lacks the stratum column (v1.1)")
    strata = sorted(str(stratum) for stratum in features["stratum"].unique())
    constants = {stratum: spec.stratum_constants(stratum) for stratum in strata}
    summary = summarize_reliability(reliability)
    degenerate: dict[str, set[str]] = defaultdict(set)
    for key in summary.degenerate:
        stratum, _, feature = key.rpartition("::")
        degenerate[stratum].add(feature)
    redundancy = analyze_scale_redundancy_tables(
        features,
        ordinary_sigmas={stratum: value.ordinary_sigmas for stratum, value in constants.items()},
        degenerate=degenerate,
    )
    cost = summarize_cost(features[["run_id"]], cost_rows)
    alignment = pd_q_alignment(features, constants)
    result = PreflightResult(
        n_runs={str(k): int(v) for k, v in features["stratum"].value_counts().sort_index().items()},
        constants=constants,
        reliability=summary,
        named_icc=_named_icc(reliability),
        scale_redundancy=redundancy,
        cost=cost,
        pd_q_alignment=alignment,
        concordance=pd.DataFrame(),
    )
    return replace(
        result,
        concordance=_concordance(
            result.g2_pairs, cost, alignment, summary=summary, constants=constants
        ),
    )


def _status(value: bool | None) -> str:
    return "n/a" if value is None else ("PASS" if value else "FAIL")


def _table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(empty)_"
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, float | np.floating):
                cells.append("n/a" if not math.isfinite(float(value)) else f"{float(value):.4g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_preflight_report(result: PreflightResult, *, inputs: Mapping[str, str]) -> str:
    """Markdown ``gng1_preflight.md``."""

    reliability = result.reliability
    constant_rows = pd.DataFrame(
        [
            {
                "stratum": stratum,
                "sigma_mid": value.sigma_mid,
                "tau_d": value.tau_d,
                "sens_epsilon": value.sens_epsilon_loss,
                "sens_tau": value.sens_tau_distance,
                "knee_sigma": value.knee_sigma,
                "destruction_sigmas": ",".join(f"{s:g}" for s in value.destruction_sigmas)
                or "none",
                "ordinary_sigmas": ",".join(f"{s:g}" for s in value.ordinary_sigmas),
            }
            for stratum, value in result.constants.items()
        ]
    )
    exclusion_rows = pd.DataFrame(
        [
            {
                "stratum": stratum,
                "excluded (degenerate or ICC<0.70)": reliability.excluded_count(stratum),
                "after exclusion median ICC": reliability.after_exclusion.get(
                    stratum, (float("nan"), float("nan"))
                )[0],
                "after exclusion share >=0.8": reliability.after_exclusion.get(
                    stratum, (float("nan"), float("nan"))
                )[1],
                "joint block median ICC": reliability.joint_after_exclusion.get(
                    stratum, float("nan")
                ),
                "joint block median ICC, v1.0 features": joint_block_v10(reliability).get(
                    stratum, float("nan")
                ),
            }
            for stratum in result.constants
        ]
    )
    g2_rows = pd.DataFrame(
        [
            {"scope": scope, "non-redundant pairs": pairs, "pairs": total}
            for scope, (pairs, total) in result.g2_pairs.items()
        ]
    )
    other_filters = (
        result.scale_redundancy.loc[result.scale_redundancy["scope"] == "pooled"]
        .groupby("feature_filter", sort=True)["nonredundant"]
        .agg(lambda values: f"{int(values.astype(bool).sum())}/{len(values)}")
        .reset_index()
        .rename(columns={"nonredundant": "pooled non-redundant pairs"})
    )
    cost = result.cost
    family_b = ", ".join(
        f"{stratum}={value:.3f}" for stratum, value in cost.family_b_aggregate_by_stratum.items()
    )
    projection = ", ".join(
        f"{stratum}={hours:.1f} h" for stratum, hours in cost.p2_projection_hours().items()
    )
    input_lines = "\n".join(f"- {name}: `{value}`" for name, value in inputs.items())
    within = bool(result.concordance["within"].astype(bool).all())
    return f"""# GNG-1 outcome-blind pre-evaluation (AMD-003, B11)

Scope **DEV**, outcome-blind: no `meta.parquet`, outcome or LOCKBOX artifact was read. This is
not the GNG-1 report: G3, G4 and G5 need outcomes or T17 controls and are evaluated by T18.

## Inputs

{input_lines}

Population: {", ".join(f"{s}={n}" for s, n in result.n_runs.items())} canonical runs.

## Stratum constants (ESC-004 D3/D4)

{_table(constant_rows)}

## G1 and D6 exclusions

- G1 (non-degenerate entries, D6.3): median ICC={reliability.median_icc:.4f}; share ICC>=0.8=
  {reliability.proportion_at_least_0_8:.4f} -> **{_status(reliability.passed)}**.
- Literal (all entries): median={reliability.literal_median_icc:.4f}; share=
  {reliability.literal_proportion_at_least_0_8:.4f}.
- Degenerate entries: {len(reliability.degenerate)}.

{_table(exclusion_rows)}

Named features:

{_table(result.named_icc)}

## G2 (joint non-degenerate block, ordinary scales; ESC-004 D2)

{_table(g2_rows)}

Gate (pooled, >= {G2_MIN_PAIRS} pairs): **{_status(result.g2_passed)}**. Other filters:

{_table(other_filters)}

## G6-piloto (ESC-004 D1)

- Max A+B profile seconds per model: {cost.absolute_max_seconds:.1f} (limit
  {G6_ABSOLUTE_MAX_SECONDS:.0f} s).
- Family-B aggregate sum(profile_B)/sum(training) by stratum: {family_b} (limit
  {G6_FAMILY_B_AGGREGATE_MAX:.2f}); family-B seconds source: `{cost.family_b_source}`.
- Gate: **{_status(cost.passed)}**. Literal per-model A+B ratio <= 0.30:
  **{_status(cost.literal_passed)}** (reported only); median={cost.median_ratio:.3f},
  p90={cost.p90_ratio:.3f}, max={cost.maximum_ratio:.3f}.
- P2 projection ({P2_PROFILE_COUNT} A+B profiles at the pilot median): {projection}.

{_table(cost.literal_table())}

## PD_Q alignment

{_table(result.pd_q_alignment)}

## Concordance with the ESC-004 pre-evaluation

{_table(result.concordance)}

All checks within tolerance: **{"yes" if within else "NO"}**.
"""


__all__ = [
    "ESC004_CONSTANTS",
    "ESC004_G1",
    "ESC004_G2_PAIRS",
    "ESC004_G6_FAMILY_B",
    "ESC004_JOINT_BLOCK_V10",
    "NAMED_FEATURES",
    "PreflightResult",
    "joint_block_v10",
    "pd_q_alignment",
    "render_preflight_report",
    "run_preflight",
]
