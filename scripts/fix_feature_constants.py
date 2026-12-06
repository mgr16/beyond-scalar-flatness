#!/usr/bin/env python3
"""Fix the FEATURES_V1 v1.1 stratum constants by rule from DEV profiles (ESC-004 D3).

Reads only the registry, the frozen pilot population, the exclusion manifest and the raw
perturbation profiles (outcome-blind). Writes ``configs/FEATURES_V1_strata.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import pandas as pd  # noqa: E402

from src.experiments.exclusions import load_pilot_exclusions  # noqa: E402
from src.loss_profiles.features_v1 import load_feature_spec  # noqa: E402
from src.loss_profiles.strata_constants import build_strata_constants  # noqa: E402
from src.utils.registry import RunRecord, RunRegistry, RunStatus  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _role(record: RunRecord) -> str:
    return str(record.config.get("population_role", record.metadata.get("population_role", "")))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--registry", type=Path, default=Path("artifacts/registry/runs.parquet"))
    parser.add_argument(
        "--run-ids", type=Path, default=Path("artifacts/registry/pilot_run_ids.json")
    )
    parser.add_argument(
        "--exclusions", type=Path, default=Path("artifacts/registry/pilot_exclusions.json")
    )
    parser.add_argument("--profiles", type=Path, default=Path("artifacts/profiles"))
    parser.add_argument("--spec", type=Path, default=Path("configs/FEATURES_V1.yaml"))
    parser.add_argument("--out", type=Path, default=Path("configs/FEATURES_V1_strata.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if any(part == "lockbox" for path in (args.registry, args.profiles) for part in path.parts):
        raise SystemExit("constants are fixed from DEV inputs only")
    spec = load_feature_spec(args.spec, with_constants=False)
    registry = RunRegistry(args.registry)
    run_ids = json.loads(args.run_ids.read_text(encoding="utf-8"))
    if not isinstance(run_ids, list) or len(set(run_ids)) != len(run_ids):
        raise SystemExit(f"{args.run_ids} must list unique run ids")
    excluded = set(load_pilot_exclusions(args.exclusions, registry))
    selected: dict[str, list[RunRecord]] = defaultdict(list)
    for run_id in sorted(str(value) for value in run_ids):
        if run_id in excluded:
            continue
        record = registry.require(run_id)
        if record.status != RunStatus.DONE:
            raise SystemExit(f"eligible run {run_id} is {record.status.value}, not done")
        if _role(record) == "canonical":
            selected[record.stratum].append(record)
    profile_hashes: dict[str, str] = {}
    profiles_by_stratum: dict[str, list[pd.DataFrame]] = {}
    for stratum, records in selected.items():
        frames = []
        for record in records:
            path = args.profiles / f"raw_{record.run_id}.parquet"
            frame = pd.read_parquet(path)
            if set(frame["run_id"].astype(str)) != {record.run_id}:
                raise SystemExit(f"{path} does not belong to {record.run_id}")
            profile_hashes[record.run_id] = _sha256(path)
            frames.append(frame)
        profiles_by_stratum[stratum] = frames
    canonical_ids = sorted(profile_hashes)
    population = {
        "selection": (
            "registry DONE, not excluded, population_role=canonical; family B; replicate 0"
        ),
        "registry_sha256": _sha256(args.registry),
        "run_ids_sha256": _sha256(args.run_ids),
        "exclusions_sha256": _sha256(args.exclusions),
        "canonical_run_ids_sha256": hashlib.sha256(
            "\n".join(canonical_ids).encode("utf-8")
        ).hexdigest(),
        "profiles_sha256": hashlib.sha256(
            "\n".join(f"{run_id} {profile_hashes[run_id]}" for run_id in canonical_ids).encode(
                "utf-8"
            )
        ).hexdigest(),
        "n_runs_by_stratum": {
            stratum: len(records) for stratum, records in sorted(selected.items())
        },
    }
    payload = build_strata_constants(profiles_by_stratum, spec, population=population)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for stratum, values in payload["strata"].items():  # type: ignore[union-attr]
        print(
            f"{stratum}: n={values['n_runs']} sigma_mid={values['sigma_mid']:g} "
            f"tau_d={values['tau_d']:.6g} sens_epsilon={values['sens_epsilon_loss']:.6g} "
            f"sens_tau={values['sens_tau_distance']:.6g}"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
