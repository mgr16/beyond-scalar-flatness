#!/usr/bin/env python3
"""Materialize the pre-outcome FEATURES_V1 exclusion list from reliability.parquet (ESC-004 D6).

Outcome-blind: reads only the reliability table. Commit the output with ``git add -f``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import pandas as pd  # noqa: E402

from src.statistics.feature_exclusions import (  # noqa: E402
    DEFAULT_FEATURE_EXCLUSIONS_PATH,
    build_feature_exclusions_payload,
    sha256_file,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--reliability", type=Path, default=Path("artifacts/metrics/reliability.parquet")
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_FEATURE_EXCLUSIONS_PATH)
    args = parser.parse_args(argv)
    if any(part == "lockbox" for path in (args.reliability, args.out) for part in path.parts):
        raise SystemExit("feature exclusions are derived from DEV reliability only")
    reliability = pd.read_parquet(args.reliability)
    payload = build_feature_exclusions_payload(
        reliability, reliability_sha256=sha256_file(args.reliability)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for stratum, counts in payload["counts"].items():  # type: ignore[union-attr]
        print(f"{stratum}: {counts}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
