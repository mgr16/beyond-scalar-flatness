#!/usr/bin/env python3
"""Run T15 using synthetic data only and write the preregistered report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.statistics.power_sim import (  # noqa: E402
    ClusterStructure,
    PowerSimulationConfig,
    explicit_reliability_evidence,
    load_reliability_evidence,
    run_power_simulation,
    write_power_report,
)


def _comma_separated_ints(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not parsed:
        raise argparse.ArgumentTypeError("at least one sample size is required")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic, outcome-blind power simulation for preregistered Delta tau"
    )
    parser.add_argument("--output", default="artifacts/metrics/power_report.md")
    parser.add_argument(
        "--sample-sizes",
        type=_comma_separated_ints,
        default=(96, 144, 192, 216, 288, 432),
    )
    reliability = parser.add_mutually_exclusive_group()
    reliability.add_argument(
        "--reliability-artifact",
        type=Path,
        help="complete outcome-blind ICC artifact; produces a FINAL T15 report",
    )
    reliability.add_argument(
        "--reliability",
        type=float,
        default=0.90,
        help="explicit design assumption; produces a PROVISIONAL report (default: 0.90)",
    )
    parser.add_argument("--mean-cluster-size", type=int, default=3)
    parser.add_argument("--cluster-size-jitter", type=int, default=0)
    parser.add_argument("--outcome-icc", type=float, default=0.10)
    parser.add_argument("--simulations", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--outer-folds", type=int, default=10)
    parser.add_argument("--inner-folds", type=int, default=5)
    args = parser.parse_args()
    reliability_evidence = (
        load_reliability_evidence(args.reliability_artifact)
        if args.reliability_artifact is not None
        else explicit_reliability_evidence(args.reliability)
    )
    config = PowerSimulationConfig(
        sample_sizes=args.sample_sizes,
        reliability=reliability_evidence,
        cluster=ClusterStructure(
            mean_cluster_size=args.mean_cluster_size,
            cluster_size_jitter=args.cluster_size_jitter,
            outcome_icc=args.outcome_icc,
        ),
        n_simulations=args.simulations,
        n_bootstrap=args.bootstrap,
        outer_splits=args.outer_folds,
        inner_splits=args.inner_folds,
    )
    result = run_power_simulation(config)
    output = write_power_report(result, args.output)
    print(f"wrote outcome-blind power report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
