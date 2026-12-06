#!/usr/bin/env python3
"""Train the eight preregistered T17 iid-random-label controls."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.experiments.controls import (  # noqa: E402
    ControlArtifactError,
    RandomLabelControlsMissing,
    load_control_settings,
)
from src.experiments.random_label_runner import (  # noqa: E402
    exclusive_grid_lock,
    run_random_label_controls,
)
from src.utils.environment import prepare_producer_environment  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resume-safe training and profiling of frozen T17 random-label controls."
    )
    parser.add_argument("--config", type=Path, default=Path("experiments/controls.yaml"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an existing per-run checkpoint and any partial profile rows",
    )
    parser.add_argument(
        "--requeue-running",
        action="store_true",
        help="requeue RUNNING rows only after confirming that their prior process is stale",
    )
    parser.add_argument(
        "--stale-attempt-hours",
        type=float,
        help=(
            "audited accelerator hours consumed by the one stale RUNNING attempt; "
            "required with --requeue-running when such a row exists"
        ),
    )
    return parser


def _validated_config_path(path: Path) -> Path:
    """Reject LOCKBOX configuration paths before the CLI reads any bytes."""

    inspected = (path, path.resolve(strict=False))
    if any("lockbox" in part.lower() for candidate in inspected for part in candidate.parts):
        raise ControlArtifactError(f"T17 refuses LOCKBOX config path: {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_control_settings(_validated_config_path(args.config))
    with exclusive_grid_lock(Path("artifacts/registry/train_grid.lock")):
        # ESC-004 D9: one capture per process; profiles restore the canonical P1 mode.
        environment = prepare_producer_environment(
            "random_label_controls", "p1_legacy", device=settings.profiles.device
        )
        records = run_random_label_controls(
            settings,
            resume=bool(args.resume),
            requeue_running=bool(args.requeue_running),
            stale_attempt_hours=args.stale_attempt_hours,
            environment=environment,
        )
    print(f"T17 random-label controls done={len(records)}/8 scope=DEV")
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
        print(f"train_random_label_controls: {error}", file=sys.stderr)
        raise SystemExit(2) from error
