#!/usr/bin/env python3
"""Run T17 controls, with an outcome-blind reliability-only ordering gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.experiments.controls import (  # noqa: E402
    ControlArtifactError,
    ControlOrchestrator,
    RandomLabelControlsMissing,
    eligible_training_code_sha,
    load_control_settings,
)
from src.utils.environment import prepare_producer_environment  # noqa: E402
from src.utils.provenance import (  # noqa: E402
    current_clean_code_sha,
    require_training_code_sha,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Materialize frozen pilot controls (T17).")
    parser.add_argument("--config", type=Path, default=Path("experiments/controls.yaml"))
    parser.add_argument(
        "--code-sha",
        help="control implementation revision; must equal the clean HEAD (default: HEAD)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reliability-only",
        action="store_true",
        help="read profiles only and publish ICC/feature-SE before T15 power analysis",
    )
    mode.add_argument(
        "--register-random-labels",
        action="store_true",
        help="write the frozen plan and register eight PENDING runs without training",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_control_settings(args.config)
    # Controls must run from a clean, approved code state (ESC-004 D8 / DEC-017) before any GPU.
    head = current_clean_code_sha()
    if args.code_sha and args.code_sha != head:
        raise RuntimeError(f"--code-sha {args.code_sha} differs from the clean HEAD {head}")
    orchestrator = ControlOrchestrator(settings, control_code_sha=head)
    require_training_code_sha(eligible_training_code_sha(orchestrator.canonical))
    # ESC-004 D9.1: control profiles keep the canonical P1 numeric mode (DEV-005).
    orchestrator.environment = prepare_producer_environment(
        "run_controls", "p1_legacy", device=settings.profiles.device
    )
    if args.reliability_only:
        path = orchestrator.run_reliability_only()
        print(f"{path}\tmode=reliability-only\tscope=DEV")
        return 0
    if args.register_random_labels:
        records = orchestrator.register_random_labels()
        print(
            f"{settings.outputs.random_label_plan}\t"
            f"registered={len(records)}\tstatus=pending\tscope=DEV"
        )
        return 0
    controls, reliability, report = orchestrator.run()
    print(f"{controls}\t{reliability}\t{report}\tcontrols_complete=true\tscope=DEV")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ControlArtifactError,
        FileNotFoundError,
        KeyError,
        RandomLabelControlsMissing,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"run_controls: {error}", file=sys.stderr)
        raise SystemExit(2) from error
