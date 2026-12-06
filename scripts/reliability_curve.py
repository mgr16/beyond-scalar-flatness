#!/usr/bin/env python3
"""Compute ICC as a function of the number of directions k (AMD-003 B9, figure F3).

Outcome-blind: reads the registry, the frozen pilot manifest and the replicate profiles of the
G1 reliability models (30 per stratum). Writes ``artifacts/metrics/reliability_curve.parquet``.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import pandas as pd  # noqa: E402

from src.experiments.controls import (  # noqa: E402
    ControlArtifactError,
    canonical_records,
    load_control_settings,
    load_pilot_records,
    reliability_sources,
)
from src.loss_profiles.features_v1 import load_feature_spec  # noqa: E402
from src.statistics.reliability_curve import (  # noqa: E402
    DEFAULT_DIRECTION_COUNTS,
    CurveSource,
    reliability_curve,
    summarize_curve,
)
from src.utils.registry import RunRegistry  # noqa: E402

DEFAULT_OUTPUT = Path("artifacts/metrics/reliability_curve.parquet")


def _reject_lockbox(path: Path, label: str) -> Path:
    if any(part.lower() == "lockbox" for part in path.parts):
        raise ValueError(f"{label} cannot use a LOCKBOX path: {path}")
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, default=Path("experiments/controls.yaml"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_DIRECTION_COUNTS))
    parser.add_argument(
        "--reliability",
        type=Path,
        default=None,
        help="frozen reliability table: drops degenerate features from the summary and checks "
        "that k=64 reproduces its ICC (default: the controls config output)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_control_settings(_reject_lockbox(args.config, "config"))
    _reject_lockbox(args.out, "output")
    spec = load_feature_spec(settings.feature_spec_path)
    registry = RunRegistry(settings.registry_path)
    records = canonical_records(load_pilot_records(settings, registry))
    sources = [
        CurveSource(record.run_id, record.stratum, pd.read_parquet(path))
        for record, path in reliability_sources(records, settings)
    ]
    curve = reliability_curve(
        sources,
        spec,
        direction_counts=args.k,
        replicate_ids=tuple(settings.reliability.replicate_ids),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(f".{args.out.name}.{uuid.uuid4().hex}.tmp")
    try:
        curve.to_parquet(temporary, index=False)
        os.replace(temporary, args.out)
    finally:
        temporary.unlink(missing_ok=True)

    reliability_path = _reject_lockbox(
        args.reliability or settings.outputs.reliability, "reliability"
    )
    degenerate = None
    if reliability_path.is_file():
        frozen = pd.read_parquet(reliability_path)
        if "is_degenerate" in frozen:
            degenerate = frozen[["stratum", "feature", "is_degenerate"]]
        full = curve.loc[curve["n_directions"] == max(args.k), ["stratum", "feature", "icc"]]
        joined = full.merge(frozen[["stratum", "feature", "icc"]], on=["stratum", "feature"])
        if not joined.empty and max(args.k) == settings.profiles.n_directions:
            drift = (joined["icc_x"] - joined["icc_y"]).abs().max()
            print(
                f"k={max(args.k)} vs {reliability_path}: {len(joined)} features, "
                f"max |dICC|={drift:.3g}"
            )
    summary = summarize_curve(curve, degenerate)
    print(summary.to_string(index=False))
    print(f"{args.out}\trows={len(curve)}\tmodels={len(sources)}\tscope=DEV")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ControlArtifactError, FileNotFoundError, KeyError, ValueError) as error:
        print(f"reliability_curve: {error}", file=sys.stderr)
        raise SystemExit(2) from error
