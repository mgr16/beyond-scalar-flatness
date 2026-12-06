#!/usr/bin/env python3
"""Execute the GNG-0 validation suite and write its auditable report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.phase0 import run_phase0  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/metrics/phase0_report.md")
    args = parser.parse_args()
    results = run_phase0(args.output)
    for result in results:
        print(f"{'PASS' if result.passed else 'FAIL'} {result.name}: {result.details}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
