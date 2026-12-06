"""ESC-004 D1/D2/D4/D7 gate logic of the GNG-1 analysis (AMD-003)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.loss_profiles.features_v1 import StratumConstants, load_feature_spec
from src.statistics.nested_cv import kendall_delta
from src.statistics.partial_corr import partial_spearman_arrays
from src.statistics.pilot_analysis import (
    AGGREGATE_STRATUM,
    CostSummary,
    G3Assessment,
    G5Assessment,
    PilotAnalysisConfig,
    PowerReportEvidence,
    ReliabilitySummary,
    ReparameterizationSummary,
    analyze_pilot_frame,
    analyze_scale_redundancy,
    assess_g3,
    evaluate_gates,
    parse_power_at,
    pre_knee_feature_sets,
)


def _reliability(passed: bool = True, n_directions: int = 64) -> ReliabilitySummary:
    median = 0.95 if passed else 0.85
    return ReliabilitySummary(
        values={"s::feature_x": median},
        median_icc=median,
        proportion_at_least_0_8=0.9,
        n_directions=n_directions,
        action="pass",
        literal_median_icc=median,
        literal_proportion_at_least_0_8=0.9,
    )


def _cost(passed: bool = True) -> CostSummary:
    profile = 90.0 if passed else 200.0
    return CostSummary(
        ratios=(0.3, 0.3),
        source="test",
        profile_seconds=(profile, profile),
        training_seconds=(300.0, 300.0),
        strata=("a", "b"),
        n_train=(5_000.0, 5_000.0),
        family_b_seconds=(profile / 2, profile / 2),
    )


def _g3(
    *,
    route_1a: bool = False,
    margin: bool = False,
    upper: float | None = 0.08,
) -> G3Assessment:
    return G3Assessment(
        route_1a=route_1a,
        route_1b=False if upper is not None else None,
        route_2=False,
        strong_strata=("a",) if route_1a else (),
        margin_1a=margin,
        margin_1b=False,
        margin_2=False,
        aggregate_delta_tau=0.0 if upper is not None else None,
        aggregate_lower=-0.05 if upper is not None else None,
        aggregate_upper=upper,
        literal_passed=route_1a,
        literal_value="literal",
    )


def _redundancy(pairs: int, median: float = 0.5) -> pd.DataFrame:
    rows = []
    for feature_filter in ("joint_nondegenerate", "all_literal"):
        for index in range(3):
            rows.append(
                {
                    "feature_filter": feature_filter,
                    "scope": "pooled",
                    "sigma_left": 0.001 * (index + 1),
                    "sigma_right": 1.0,
                    "median_abs_rho": median if index < pairs else 0.95,
                    "n_homologous_correlations": 5,
                    "nonredundant": index < pairs and median < 0.7,
                }
            )
    return pd.DataFrame(rows)


def _signal() -> pd.DataFrame:
    return pd.DataFrame(
        {"rho": [0.2, 0.05], "nominal_destruction_anchor": [False, True]},
    )


def _gates(
    *,
    g3: G3Assessment,
    g5: G5Assessment | None = None,
    redundancy: pd.DataFrame | None = None,
    drift: float | None = None,
    reliability: ReliabilitySummary | None = None,
    cost: CostSummary | None = None,
    pivot_power: float | None = 0.9,
) -> tuple[str, dict[str, object]]:
    gates, recommendation, _ = evaluate_gates(
        g3=g3,
        g5=g5 or G5Assessment(None, None, "N/A", pd.DataFrame()),
        scale_signal=_signal(),
        scale_redundancy=_redundancy(0) if redundancy is None else redundancy,
        reliability=reliability or _reliability(),
        reparameterization=ReparameterizationSummary(drift, 0 if drift is None else 10),
        cost=cost or _cost(),
        power=PowerReportEvidence(Path("p.md"), "sha", 0.6, pivot_power),
    )
    return recommendation, {gate.gate: gate for gate in gates}


def test_mandatory_gates_come_first_in_the_d7_order() -> None:
    passing_g3 = _g3(route_1a=True, margin=True)
    assert _gates(g3=passing_g3, reliability=_reliability(False))[0] == "HOLD-RELIABILITY-128"
    assert (
        _gates(g3=passing_g3, reliability=_reliability(False, n_directions=128))[0]
        == "STOP-TECNICO"
    )
    assert _gates(g3=passing_g3, cost=_cost(False))[0] == "HOLD-COST"


def test_go_requires_g3_an_optional_gate_and_a_ten_percent_margin() -> None:
    strong_g2 = _redundancy(2, median=0.5)
    assert _gates(g3=_g3(route_1a=True, margin=True), redundancy=strong_g2)[0] == "GO"
    # G3 passes without any optional gate -> HOLD.
    assert _gates(g3=_g3(route_1a=True, margin=True))[0] == "HOLD"
    # Optional gate passes but only within 10 % of its threshold (0.65 > 0.63) -> HOLD.
    thin_g2 = _redundancy(2, median=0.65)
    recommendation, gates = _gates(g3=_g3(route_1a=True, margin=True), redundancy=thin_g2)
    assert gates["G2"].passed and gates["G2"].margin_ok is False
    assert recommendation == "HOLD"
    # G3 margin below 10 % -> HOLD even with a strong optional gate.
    assert _gates(g3=_g3(route_1a=True, margin=False), redundancy=strong_g2)[0] == "HOLD"
    # G4 with margin can support GO as well.
    assert _gates(g3=_g3(route_1a=True, margin=True), drift=0.1)[0] == "GO"


def test_optional_gates_never_make_go_without_g3() -> None:
    passing_g5 = G5Assessment(True, True, "forced", pd.DataFrame())
    recommendation, gates = _gates(
        g3=_g3(route_1a=False),
        g5=passing_g5,
        redundancy=_redundancy(3),
        drift=0.05,
        pivot_power=None,
    )
    assert recommendation == "HOLD"
    assert gates["G2"].passed and gates["G4"].passed


def test_pivot_neg_needs_a_tight_aggregate_bound_and_final_power() -> None:
    assert _gates(g3=_g3(upper=0.04))[0] == "PIVOT-NEG"
    assert _gates(g3=_g3(upper=0.06))[0] == "HOLD"
    assert _gates(g3=_g3(upper=0.04), pivot_power=0.79)[0] == "HOLD"
    assert _gates(g3=_g3(upper=None))[0] == "HOLD"


def test_literal_columns_keep_the_original_section_12_readings() -> None:
    _, gates = _gates(g3=_g3())
    assert gates["G6"].literal_passed is True  # max ratio 0.30
    assert gates["G5"].literal_passed is True  # max non-anchor |rho| 0.2 >= 0.15
    assert gates["G5"].passed is None  # N/A because G3 fails


def _chain(deltas: dict[str, tuple[float, float]], aggregate: tuple[float, float, float] | None):
    rows = [
        {
            "stratum": stratum,
            "outcome": "gap_acc",
            "model": "ridge",
            "transition": "M->J",
            "delta_tau": delta,
            "ci_lower": lower,
            "ci_upper": delta + 0.05,
        }
        for stratum, (delta, lower) in deltas.items()
    ]
    if aggregate is not None:
        rows.append(
            {
                "stratum": AGGREGATE_STRATUM,
                "outcome": "gap_acc",
                "model": "ridge",
                "transition": "M->J",
                "delta_tau": aggregate[0],
                "ci_lower": aggregate[1],
                "ci_upper": aggregate[2],
            }
        )
    return pd.DataFrame(rows)


def _p2(rhos: dict[str, float], q: float = 0.01) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variant": "named",
                "stratum": stratum,
                "feature_kind": "SI",
                "outcome": "gap_acc",
                "rho": rho,
                "passes_effect_and_fdr": abs(rho) >= 0.15 and q < 0.05,
            }
            for stratum, rho in rhos.items()
        ]
    )


def test_g3_routes_and_margins() -> None:
    no_p2 = _p2({"a": 0.0, "b": 0.0})
    route_1a = assess_g3(_chain({"a": (0.054, 0.01), "b": (0.0, -0.05)}, None), no_p2)
    assert route_1a.route_1a and route_1a.passed and not route_1a.margin_ok
    assert route_1a.route_1b is None
    negative_other = assess_g3(_chain({"a": (0.08, 0.01), "b": (-0.01, -0.05)}, None), no_p2)
    assert not negative_other.route_1a
    route_1b = assess_g3(
        _chain({"a": (0.04, -0.01), "b": (0.07, -0.01)}, (0.056, 0.01, 0.10)), no_p2
    )
    assert route_1b.route_1b is True and route_1b.margin_ok and not route_1b.route_1a
    route_2 = assess_g3(
        _chain({"a": (0.0, -0.1), "b": (0.0, -0.1)}, None), _p2({"a": 0.2, "b": 0.16})
    )
    assert route_2.route_2 and not route_2.margin_ok  # 0.16 < 0.165
    reversed_sign = assess_g3(
        _chain({"a": (0.0, -0.1), "b": (0.0, -0.1)}, None), _p2({"a": 0.2, "b": -0.2})
    )
    assert not reversed_sign.passed


def test_pre_knee_sets_keep_only_localizable_family_b_scales() -> None:
    constants = StratumConstants(
        sigma_mid=0.1,
        tau_d=0.01,
        sens_epsilon_loss=0.01,
        sens_tau_distance=0.01,
        knee_sigma=0.3,
        destruction_sigmas=(1.0,),
    )
    sets = {
        "M": (
            "baseline_x",
            "feature_marginal__b__sigma_0p1__jsd__q50",
            "feature_marginal__b__sigma_0p3__jsd__q50",
            "feature_marginal__a__sigma_0p01__jsd__q50",
            "feature_multiscale__b__loss_knee_sigma",
        ),
        "J": (
            "baseline_x",
            "feature_marginal__b__sigma_0p1__jsd__q50",
            "feature_marginal__b__sigma_0p3__jsd__q50",
            "feature_marginal__a__sigma_0p01__jsd__q50",
            "feature_multiscale__b__loss_knee_sigma",
            "feature_joint__b__sigma_0p03__rho__jsd",
            "feature_joint__b__sigma_0p5__rho__jsd",
            "feature_joint__b__strat__si_q",
        ),
    }
    base, full = pre_knee_feature_sets(sets, constants)
    assert base == ("baseline_x", "feature_marginal__b__sigma_0p1__jsd__q50")
    assert full == (
        *base,
        "feature_joint__b__sigma_0p03__rho__jsd",
        "feature_joint__b__strat__si_q",
    )
    assert constants.ordinary_sigmas == (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5)


def test_g2_uses_the_stratum_ordinary_scales_and_drops_degenerate_features() -> None:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"stratum": ["s"] * 40})
    shared = rng.normal(size=40)
    for token in ("0p1", "0p3", "1"):
        frame[f"feature_joint__b__sigma_{token}__cell"] = rng.normal(size=40)
        frame[f"feature_marginal__b__sigma_{token}__jsd__q50"] = shared + rng.normal(
            scale=0.01, size=40
        )
        frame[f"feature_joint__b__sigma_{token}__const"] = 0.0
    joint = analyze_scale_redundancy(
        frame,
        ordinary_sigmas={"s": (0.1, 0.3, 1.0)},
        degenerate={"s": {"feature_joint__b__sigma_0p1__cell"}},
    )
    pooled = joint.loc[joint["scope"] == "pooled"]
    assert {(row.sigma_left, row.sigma_right) for row in pooled.itertuples()} == {(0.3, 1.0)}
    assert pooled["nonredundant"].all()
    literal = analyze_scale_redundancy(frame, feature_filter="all_literal")
    assert set(literal["sigma_right"]) == {0.3}  # nominal anchors 0.5/1.0 removed
    marginal = analyze_scale_redundancy(
        frame, feature_filter="marginal", ordinary_sigmas={"s": (0.1, 0.3, 1.0)}
    )
    assert not marginal["nonredundant"].any()


def test_undefined_tau_and_zero_variance_rho_are_nan() -> None:
    delta, tau_base, _ = kendall_delta([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    assert math.isnan(tau_base) and math.isnan(delta)
    controls = np.random.default_rng(0).normal(size=(30, 3))
    result = partial_spearman_arrays(np.zeros(30), np.arange(30.0), controls)
    assert result.degenerate and math.isnan(result.rho) and math.isnan(result.pvalue)


def test_t15_power_at_delta_tau_0_10_is_parsed() -> None:
    sentence = "At N=192, simulated power is 0.912 for Delta tau=0.10\n(aggregate)"
    assert parse_power_at(sentence, n_total=192, delta_tau=0.10) == pytest.approx(0.912)
    table = (
        "| Scope | Stratum | N total | N analysis | Delta tau=0.05 | Delta tau=0.10 |\n"
        "|---|---|---:|---:|---:|---:|\n"
        "| stratum | fmnist-mlp | 192 | 96 | 0.300 | 0.700 |\n"
        "| aggregate | aggregate | 192 | 192 | 0.640 | 0.998 |\n"
    )
    assert parse_power_at(table, n_total=192, delta_tau=0.10) == pytest.approx(0.998)
    assert parse_power_at("no table", n_total=192, delta_tau=0.10) is None


def _null_meta(seed: int) -> pd.DataFrame:
    from tests.unit.test_pilot_analysis import _synthetic_meta

    meta = _synthetic_meta(seed)
    rng = np.random.default_rng(seed + 1)
    for outcome in ("gap_acc", "test_ece"):
        meta[outcome] = rng.normal(size=len(meta))
    return meta


@pytest.mark.parametrize("seed", [5, 11])
def test_null_outcomes_never_map_to_go(seed: int) -> None:
    reliability = pd.DataFrame(
        {
            "stratum": ["fmnist-mlp", "fmnist-cnn_small"],
            "feature": ["feature_joint__b__strat__si_q"] * 2,
            "icc": [0.99, 0.98],
            "n_directions": [64, 64],
        }
    )
    result = analyze_pilot_frame(
        _null_meta(seed),
        reliability,
        None,
        feature_spec=load_feature_spec(),
        power=PowerReportEvidence(Path("power_report.md"), "abc", 0.6, 0.95),
        config=PilotAnalysisConfig(
            n_bootstrap=50,
            outer_splits=2,
            inner_splits=2,
            models=("ridge",),
            n_permutations=19,
            n_simex=0,
            seed=seed,
        ),
    )
    assert result.recommendation in {"HOLD", "PIVOT-NEG"}
    assert (result.chain["stratum"] == AGGREGATE_STRATUM).any()
