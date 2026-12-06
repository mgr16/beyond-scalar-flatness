#!/usr/bin/env python3
"""Print deterministic split hashes without touching official test data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data.splits import canonical_split  # noqa: E402

DEFAULT_POOL_SIZES = {"fmnist": 60_000, "cifar10": 50_000, "covertype": 464_809}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DEFAULT_POOL_SIZES), required=True)
    parser.add_argument("--pool-size", type=int)
    parser.add_argument("--seed", type=int, default=20_260_716)
    args = parser.parse_args()
    split = canonical_split(args.pool_size or DEFAULT_POOL_SIZES[args.dataset], args.seed)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "pool_size": args.pool_size or DEFAULT_POOL_SIZES[args.dataset],
                "seed": args.seed,
                "sha256": split.digest,
                "sizes": {
                    "train_fit": split.train_fit.size,
                    "probe_pool": split.probe_pool.size,
                    "val_sanity": split.val_sanity.size,
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
