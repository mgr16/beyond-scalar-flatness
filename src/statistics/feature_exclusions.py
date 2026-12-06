"""Pre-outcome exclusion of degenerate and unreliable FEATURES_V1 predictors (ESC-004 D6).

The list is derived only from the outcome-blind reliability table and is materialized in
``artifacts/registry/pilot_feature_exclusions.json`` before any outcome is read. Analysis code
re-derives it from the reliability table and refuses a list that does not match.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

FEATURE_EXCLUSIONS_SCHEMA = "pilot_feature_exclusions/v1"
FEATURE_EXCLUSIONS_RULE = "ESC-004 D6"
ICC_EXCLUSION_THRESHOLD = 0.70
RULE_DEGENERATE = "degenerate"
RULE_LOW_ICC = "icc_below_0.70"
DEFAULT_FEATURE_EXCLUSIONS_PATH = Path("artifacts/registry/pilot_feature_exclusions.json")

FeatureExclusions = Mapping[str, frozenset[str]]


class FeatureExclusionError(ValueError):
    """Raised when an exclusion list is malformed or disagrees with its reliability table."""


def _bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def degenerate_mask(reliability: pd.DataFrame) -> pd.Series:
    """Return the D6.1 flag; a table without the column has no degenerate rows."""

    if "is_degenerate" not in reliability:
        return pd.Series(False, index=reliability.index)
    return reliability["is_degenerate"].map(_bool).astype(bool)


def derive_feature_exclusions(reliability: pd.DataFrame) -> list[dict[str, object]]:
    """Apply D6.1 (degenerate) and D6.2 (estimated ICC(2,1) < 0.70) per stratum."""

    required = {"stratum", "feature", "icc", "is_degenerate"}
    missing = sorted(required - set(reliability.columns))
    if missing:
        raise FeatureExclusionError(f"reliability table lacks columns for D6: {missing}")
    rows: list[dict[str, object]] = []
    degenerate = degenerate_mask(reliability)
    for index, row in reliability.iterrows():
        feature = str(row["feature"])
        if not feature.startswith("feature_"):
            continue
        icc = float(row["icc"])
        if not math.isfinite(icc):
            raise FeatureExclusionError(f"non-finite ICC for {row['stratum']}::{feature}")
        rule = None
        if degenerate.loc[index]:
            rule = RULE_DEGENERATE
        elif icc < ICC_EXCLUSION_THRESHOLD:
            rule = RULE_LOW_ICC
        if rule is not None:
            rows.append(
                {"stratum": str(row["stratum"]), "feature": feature, "icc": icc, "rule": rule}
            )
    return sorted(rows, key=lambda item: (str(item["stratum"]), str(item["feature"])))


def exclusions_by_stratum(rows: list[dict[str, object]]) -> dict[str, frozenset[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        grouped[str(row["stratum"])].add(str(row["feature"]))
    return {stratum: frozenset(features) for stratum, features in sorted(grouped.items())}


def build_feature_exclusions_payload(
    reliability: pd.DataFrame, *, reliability_sha256: str
) -> dict[str, object]:
    """Return the JSON document written to ``pilot_feature_exclusions.json``."""

    rows = derive_feature_exclusions(reliability)
    lineage = {
        column: sorted(reliability[column].astype(str).unique().tolist())
        for column in ("features_version", "features_spec_hash")
        if column in reliability
    }
    counts: dict[str, dict[str, int]] = {}
    for stratum, group in reliability.groupby("stratum", sort=True, observed=True):
        stratum_rows = [row for row in rows if row["stratum"] == str(stratum)]
        counts[str(stratum)] = {
            "features": int(group["feature"].astype(str).str.startswith("feature_").sum()),
            RULE_DEGENERATE: sum(row["rule"] == RULE_DEGENERATE for row in stratum_rows),
            RULE_LOW_ICC: sum(row["rule"] == RULE_LOW_ICC for row in stratum_rows),
        }
    return {
        "schema": FEATURE_EXCLUSIONS_SCHEMA,
        "rule": FEATURE_EXCLUSIONS_RULE,
        "icc_threshold": ICC_EXCLUSION_THRESHOLD,
        "reliability_sha256": reliability_sha256,
        "lineage": lineage,
        "counts": counts,
        "exclusions": rows,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_feature_exclusions(
    path: str | Path,
    *,
    reliability: pd.DataFrame | None = None,
    reliability_path: str | Path | None = None,
) -> dict[str, frozenset[str]]:
    """Load the exclusion list; with a reliability table, prove that it re-derives exactly."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema") != FEATURE_EXCLUSIONS_SCHEMA:
        raise FeatureExclusionError(f"{source} is not a {FEATURE_EXCLUSIONS_SCHEMA} document")
    rows = payload.get("exclusions")
    if not isinstance(rows, list):
        raise FeatureExclusionError(f"{source} has no exclusion list")
    if reliability_path is not None and payload.get("reliability_sha256") != sha256_file(
        reliability_path
    ):
        raise FeatureExclusionError(f"{source} was not derived from {reliability_path}")
    if reliability is not None:
        expected = derive_feature_exclusions(reliability)
        observed = sorted(
            (
                {
                    "stratum": str(row["stratum"]),
                    "feature": str(row["feature"]),
                    "icc": float(row["icc"]),
                    "rule": str(row["rule"]),
                }
                for row in rows
            ),
            key=lambda item: (item["stratum"], item["feature"]),
        )
        if observed != expected:
            raise FeatureExclusionError(f"{source} does not match its reliability table")
    return exclusions_by_stratum(rows)


__all__ = [
    "DEFAULT_FEATURE_EXCLUSIONS_PATH",
    "FEATURE_EXCLUSIONS_RULE",
    "FEATURE_EXCLUSIONS_SCHEMA",
    "ICC_EXCLUSION_THRESHOLD",
    "RULE_DEGENERATE",
    "RULE_LOW_ICC",
    "FeatureExclusionError",
    "FeatureExclusions",
    "build_feature_exclusions_payload",
    "degenerate_mask",
    "derive_feature_exclusions",
    "exclusions_by_stratum",
    "load_feature_exclusions",
    "sha256_file",
]
