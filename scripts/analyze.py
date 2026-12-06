#!/usr/bin/env python3
"""Run the preregistered DEV-only pilot analysis and render GNG-1 (T18)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from uuid import uuid4

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.experiments.controls import (  # noqa: E402
    ControlOrchestrator,
    load_control_settings,
    profile_path,
)
from src.loss_profiles.features_v1 import load_feature_spec, write_feature_table  # noqa: E402
from src.statistics.feature_exclusions import (  # noqa: E402
    DEFAULT_FEATURE_EXCLUSIONS_PATH,
    FeatureExclusionError,
    load_feature_exclusions,
    sha256_file,
)
from src.statistics.gng1_preflight import render_preflight_report, run_preflight  # noqa: E402
from src.statistics.pilot_analysis import (  # noqa: E402
    AnalysisInputError,
    PilotAnalysisConfig,
    analyze_pilot_frame,
    load_pilot_meta,
    persist_analysis_tables,
    render_gng1_report,
    verify_power_report_precommit,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze the all-DEV Fashion-MNIST pilot and evaluate numerical GNG-1 gates."
    )
    parser.add_argument("--phase", required=True, choices=("pilot",))
    parser.add_argument(
        "--preflight-outcome-blind",
        action="store_true",
        help="AMD-003 B11: evaluate G1/G2/G6-piloto and the D3/D4 constants from features, "
        "reliability and cost ledgers only; never reads meta.parquet or outcomes",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("artifacts/metrics/features.parquet"),
        help="preflight: FEATURES_V1 v1.1 table (extracted from the pilot profiles if absent)",
    )
    parser.add_argument(
        "--controls-config",
        type=Path,
        default=Path("experiments/controls.yaml"),
        help="preflight: T17 configuration (population, profiles, runtime ledger)",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--meta", type=Path, default=Path("artifacts/metrics/meta.parquet"))
    parser.add_argument(
        "--reliability",
        type=Path,
        default=Path("artifacts/metrics/reliability.parquet"),
    )
    parser.add_argument(
        "--controls",
        type=Path,
        default=Path("artifacts/metrics/controls.parquet"),
        help="optional machine-readable T17 rows; G4 is unavailable when absent",
    )
    parser.add_argument("--feature-spec", type=Path, default=Path("configs/FEATURES_V1.yaml"))
    parser.add_argument(
        "--feature-exclusions",
        type=Path,
        default=DEFAULT_FEATURE_EXCLUSIONS_PATH,
        help="pre-outcome exclusion list (ESC-004 D6); must re-derive from --reliability",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("artifacts/metrics/analysis/pilot"),
        help="where the auditable T18 tables are written as Parquet",
    )
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--outer-folds", type=int, default=10)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--simex", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20_260_716)
    return parser


def _atomic_write(text: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _reject_lockbox_path(path: Path, label: str) -> None:
    if "lockbox" in {part.lower() for part in path.parts}:
        raise AnalysisInputError(f"T18 refuses {label} paths under LOCKBOX")


def _sha256(path: Path) -> str:
    return sha256_file(path) if path.is_file() else "absent"


def preflight(args: argparse.Namespace) -> Path:
    """Outcome-blind GNG-1 pre-evaluation; never opens meta.parquet or any outcome artifact."""

    out = args.out or Path("artifacts/metrics/gng1_preflight.md")
    for path, label in (
        (args.features, "features"),
        (args.reliability, "reliability"),
        (args.controls_config, "controls config"),
        (out, "output"),
    ):
        _reject_lockbox_path(path, label)
    if not args.reliability.is_file():
        raise AnalysisInputError(f"preflight needs a reliability table: {args.reliability}")
    settings = load_control_settings(args.controls_config)
    spec = load_feature_spec(args.feature_spec)
    orchestrator = ControlOrchestrator(settings, control_code_sha="gng1-preflight")
    if not args.features.is_file():
        write_feature_table(
            [profile_path(record, settings.profile_dir) for record in orchestrator.records],
            args.features,
            spec=spec,
            strata={record.run_id: record.stratum for record in orchestrator.records},
        )
    features = pd.read_parquet(args.features)
    canonical = {record.run_id for record in orchestrator.canonical}
    features = features.loc[features["run_id"].astype(str).isin(canonical)].reset_index(drop=True)
    if len(features) != len(canonical):
        raise AnalysisInputError(
            f"features table covers {len(features)} of {len(canonical)} canonical runs"
        )
    result = run_preflight(
        features,
        pd.read_parquet(args.reliability),
        orchestrator.profile_cost_rows(),
        spec,
    )
    report = render_preflight_report(
        result,
        inputs={
            "features": f"{args.features} sha256={_sha256(args.features)}",
            "reliability": f"{args.reliability} sha256={_sha256(args.reliability)}",
            "profile runtime ledger": (
                f"{settings.profile_runtime_ledger} "
                f"sha256={_sha256(settings.profile_runtime_ledger)}"
            ),
            "FEATURES_V1": f"{spec.version} spec_hash={spec.spec_hash}",
        },
    )
    _atomic_write(report, out)
    return out


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.preflight_outcome_blind:
        out = preflight(args)
        print(f"{out}\tmode=preflight-outcome-blind\tscope=DEV")
        return 0
    args.out = args.out or Path("artifacts/metrics/gng1_report.md")
    # Hard ordering boundary: do not move any meta/outcome-adjacent read above this call.
    power = verify_power_report_precommit()
    _reject_lockbox_path(args.reliability, "reliability")
    _reject_lockbox_path(args.controls, "controls")
    _reject_lockbox_path(args.out, "output")
    _reject_lockbox_path(args.tables_dir, "tables")
    if not args.reliability.is_file():
        raise AnalysisInputError(
            f"G1 reliability artifact is missing: {args.reliability}; T18 cannot evaluate GNG-1"
        )
    if not args.feature_exclusions.is_file():
        raise AnalysisInputError(
            f"pre-outcome feature exclusions are missing: {args.feature_exclusions}; "
            "run scripts/make_feature_exclusions.py and commit it before T18"
        )
    reliability = pd.read_parquet(args.reliability)
    try:
        exclusions = load_feature_exclusions(
            args.feature_exclusions,
            reliability=reliability,
            reliability_path=args.reliability,
        )
    except FeatureExclusionError as error:
        raise AnalysisInputError(str(error)) from error
    meta = load_pilot_meta(args.meta)
    controls = pd.read_parquet(args.controls) if args.controls.is_file() else None
    spec = load_feature_spec(args.feature_spec)
    result = analyze_pilot_frame(
        meta,
        reliability,
        controls,
        feature_exclusions=exclusions,
        feature_spec=spec,
        power=power,
        config=PilotAnalysisConfig(
            n_bootstrap=args.bootstrap,
            outer_splits=args.outer_folds,
            inner_splits=args.inner_folds,
            n_simex=args.simex,
            seed=args.seed,
        ),
    )
    report = render_gng1_report(result, power, meta_path=args.meta)
    persist_analysis_tables(
        result,
        args.tables_dir,
        lineage={
            "power_report_commit": power.commit_sha,
            "meta_sha256": sha256_file(args.meta),
            "reliability_sha256": sha256_file(args.reliability),
            "feature_exclusions_sha256": sha256_file(args.feature_exclusions),
            "features_version": spec.version,
            "features_spec_hash": spec.spec_hash,
        },
    )
    _atomic_write(report, args.out)
    print(f"{args.out}\trecommendation={result.recommendation}\trows={len(result.meta)}\tscope=DEV")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        AnalysisInputError,
        FileNotFoundError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"analyze: {error}", file=sys.stderr)
        raise SystemExit(2) from error
