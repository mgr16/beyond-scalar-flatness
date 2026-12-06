"""ICC as a function of the number of perturbation directions (AMD-003 B9, figure F3).

For every k in {8, 16, 32, 64} the replicate profiles of the G1 reliability models are truncated
to ``delta_idx < k`` and FEATURES_V1 is re-extracted per replicate, so the ICC(2,1) of each
feature can be read against k. Outcome-blind: it reads profiles only. It informs F3 and the
n_delta decision of T21.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.loss_profiles.features_v1 import (
    FROZEN_N_DIRECTIONS,
    FeatureSpecV1,
    extract_features_frame,
)
from src.statistics.reliability import icc_2_1

RELIABILITY_CURVE_SCHEMA = "reliability_curve/v1"
DEFAULT_DIRECTION_COUNTS: tuple[int, ...] = (8, 16, 32, 64)
DEFAULT_REPLICATE_IDS: tuple[int, ...] = (0, 1, 2)
# Same constancy tolerance as the reliability degenerate flag (ESC-004 D6.1).
_CONSTANT_RTOL = 1e-12
_CONSTANT_ATOL = 1e-14


@dataclass(frozen=True)
class CurveSource:
    """One reliability model: its stratum and full replicate profile."""

    run_id: str
    stratum: str
    profile: pd.DataFrame


def truncated_replicate(profile: pd.DataFrame, replicate_id: int, k: int) -> pd.DataFrame:
    """Rows of families A/B, one replicate bank, ``delta_idx < k``, as replicate 0."""

    if not 1 <= k <= FROZEN_N_DIRECTIONS:
        raise ValueError(f"k must lie in 1..{FROZEN_N_DIRECTIONS}")
    replicate = pd.to_numeric(profile["replicate_id"], errors="coerce")
    delta_idx = pd.to_numeric(profile["delta_idx"], errors="coerce")
    mask = (
        (replicate == replicate_id)
        & profile["family"].astype(str).str.upper().isin(("A", "B"))
        & (delta_idx < k)
    )
    selected = profile.loc[mask].copy()
    if selected.empty:
        raise ValueError(f"profile lacks replicate_id={replicate_id} for families A/B")
    # Feature extraction reads the canonical bank; each replicate is scored as its own bank.
    selected["replicate_id"] = 0
    return selected


def _is_constant(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    return finite.size == values.size and bool(
        np.allclose(finite, finite.flat[0], rtol=_CONSTANT_RTOL, atol=_CONSTANT_ATOL)
    )


def replicate_feature_table(
    sources: Sequence[CurveSource],
    spec: FeatureSpecV1,
    *,
    k: int,
    replicate_ids: Sequence[int] = DEFAULT_REPLICATE_IDS,
) -> pd.DataFrame:
    """Wide FEATURES_V1 rows per (run, replicate) from the first ``k`` directions."""

    rows: list[dict[str, object]] = []
    for source in sources:
        for replicate_id in replicate_ids:
            record = extract_features_frame(
                truncated_replicate(source.profile, replicate_id, k),
                spec,
                stratum=source.stratum,
                n_directions=k,
            )
            if record["run_id"] != source.run_id:
                raise ValueError(f"profile run_id differs from its source {source.run_id}")
            rows.append(
                {
                    "run_id": source.run_id,
                    "stratum": source.stratum,
                    "replicate_id": replicate_id,
                    **{
                        name: float(value)
                        for name, value in record.items()
                        if name.startswith("feature_")
                    },
                }
            )
    return pd.DataFrame.from_records(rows)


def reliability_curve(
    sources: Sequence[CurveSource],
    spec: FeatureSpecV1,
    *,
    direction_counts: Sequence[int] = DEFAULT_DIRECTION_COUNTS,
    replicate_ids: Sequence[int] = DEFAULT_REPLICATE_IDS,
) -> pd.DataFrame:
    """ICC(2,1) per (stratum, feature, k) with the G1 conventions for constant matrices."""

    if not sources:
        raise ValueError("reliability curve requires at least one source profile")
    counts = sorted({int(k) for k in direction_counts})
    if len(replicate_ids) < 2:
        raise ValueError("ICC requires at least two replicate banks")
    rows: list[dict[str, object]] = []
    for k in counts:
        wide = replicate_feature_table(sources, spec, k=k, replicate_ids=replicate_ids)
        features = sorted(name for name in wide if name.startswith("feature_"))
        for stratum, frame in wide.groupby("stratum", sort=True):
            n_models = int(frame["run_id"].nunique())
            for feature in features:
                matrix = frame.pivot(index="run_id", columns="replicate_id", values=feature)
                if matrix.isna().any().any() or matrix.shape[1] != len(replicate_ids):
                    raise ValueError(f"incomplete ICC matrix for {stratum}::{feature} at k={k}")
                values = matrix.to_numpy(dtype=np.float64)
                constant = _is_constant(values)
                if constant:
                    icc, icc_raw, status = 1.0, 1.0, "constant_exact_agreement"
                else:
                    raw = icc_2_1(values).icc
                    icc_raw = raw
                    icc = max(raw, -1.0) if math.isfinite(raw) else float("nan")
                    status = "estimated" if raw >= -1.0 else "bounded_below_for_gate"
                rows.append(
                    {
                        "reliability_curve_schema": RELIABILITY_CURVE_SCHEMA,
                        "scope": "DEV",
                        "stratum": str(stratum),
                        "feature": feature,
                        "n_directions": k,
                        "icc": icc,
                        "icc_raw": icc_raw,
                        "icc_status": status,
                        "replicates_constant": constant,
                        "n_models": n_models,
                        "n_replicates": len(replicate_ids),
                        "features_version": spec.version,
                        "features_spec_hash": spec.spec_hash,
                    }
                )
    return pd.DataFrame.from_records(rows)


def summarize_curve(curve: pd.DataFrame, degenerate: pd.DataFrame | None = None) -> pd.DataFrame:
    """Median ICC and share >= 0.8 per (stratum, k), excluding degenerate features if given."""

    frame = curve.loc[~curve["replicates_constant"]]
    if degenerate is not None and not degenerate.empty:
        flagged = degenerate.loc[degenerate["is_degenerate"], ["stratum", "feature"]]
        keys = set(map(tuple, flagged.to_numpy()))
        frame = frame.loc[
            [
                (stratum, feature) not in keys
                for stratum, feature in zip(frame["stratum"], frame["feature"], strict=True)
            ]
        ]
    grouped = frame.groupby(["stratum", "n_directions"], sort=True)["icc"]
    return grouped.agg(
        n_features="size",
        median_icc="median",
        share_at_least_0_8=lambda values: float(np.mean(values >= 0.8)),
    ).reset_index()


__all__ = [
    "DEFAULT_DIRECTION_COUNTS",
    "DEFAULT_REPLICATE_IDS",
    "RELIABILITY_CURVE_SCHEMA",
    "CurveSource",
    "reliability_curve",
    "replicate_feature_table",
    "summarize_curve",
    "truncated_replicate",
]
