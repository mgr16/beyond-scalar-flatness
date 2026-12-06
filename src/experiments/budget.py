"""Fail-closed accelerator-budget accounting for the pilot."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.registry import RunRegistry

DEFAULT_BASELINE_SECONDS_PER_RUN = 60.0
DEFAULT_BASELINE_LEDGER = Path("artifacts/metrics/baseline_runtime.jsonl")


def baseline_ledger_progress(path: Path = DEFAULT_BASELINE_LEDGER) -> tuple[set[str], float | None]:
    """Runs with a completed baseline attempt and the measured seconds of the first one.

    Phase C0/C2 charge pending baselines at the first run's ``elapsed_seconds`` (or 60 s
    before any measurement).
    """

    if not path.is_file():
        return set(), None
    done: set[str] = set()
    first: float | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") != "baseline_attempt_finished" or event.get("status") != "done":
            continue
        done.add(str(event["run_id"]))
        if first is None:
            first = float(event["elapsed_seconds"])
    return done, first


def pilot_budget_limit(raw: Mapping[str, object]) -> float:
    """Return the preregistered pilot allowance, including the escalation margin."""

    configured = raw.get("budget", {})
    if not isinstance(configured, Mapping):
        raise TypeError("pilot budget configuration must be a mapping")
    base = float(configured.get("accelerator_hours", 30.0))
    allowance = float(configured.get("allowance_fraction", 0.20))
    if base <= 0.0 or not 0.0 <= allowance <= 1.0:
        raise ValueError("pilot budget requires positive hours and allowance_fraction in [0,1]")
    return base * (1.0 + allowance)


def pilot_accelerator_hours(registry: RunRegistry, run_ids: Sequence[str]) -> float:
    """Sum cumulative time for exactly the frozen pilot population."""

    wanted = set(run_ids)
    records = {record.run_id: record for record in registry.records()}
    missing = sorted(wanted.difference(records))
    if missing:
        raise KeyError(f"pilot budget registry is missing run ids: {missing[:5]}")
    return sum(records[run_id].gpu_hours for run_id in wanted)


def enforce_pilot_budget(
    registry: RunRegistry,
    run_ids: Sequence[str],
    raw: Mapping[str, object],
) -> float:
    """Raise immediately once cumulative training/profile/baseline time exceeds the cap."""

    spent = pilot_accelerator_hours(registry, run_ids)
    limit = pilot_budget_limit(raw)
    if spent > limit:
        raise RuntimeError(
            f"pilot spent {spent:.6f} accelerator-hours, exceeding the {limit:.6f}-hour cap"
        )
    return spent


def median_canonical_profile_seconds(
    events: Iterable[Mapping[str, object]], strata_by_run: Mapping[str, str]
) -> dict[str, float]:
    """Median ``canonical_ab`` seconds per stratum from runtime events with rows added (C0)."""

    seconds: dict[str, float] = defaultdict(float)
    for event in events:
        if str(event.get("phase", "")) != "canonical_ab":
            continue
        if int(str(event.get("rows_added", 0))) <= 0:
            continue
        run_id = str(event.get("run_id", ""))
        if run_id in strata_by_run:
            seconds[run_id] += float(str(event["elapsed_seconds"]))
    by_stratum: dict[str, list[float]] = defaultdict(list)
    for run_id, value in seconds.items():
        by_stratum[strata_by_run[run_id]].append(value)
    return {stratum: float(np.median(values)) for stratum, values in sorted(by_stratum.items())}


@dataclass(frozen=True)
class BudgetProjection:
    """Phase C0 projection of the pilot accelerator budget before a GPU phase."""

    spent_hours: float
    pending_profile_hours: float
    random_label_hours: float
    baseline_hours: float
    limit_hours: float
    median_profile_seconds: Mapping[str, float]

    @property
    def total_hours(self) -> float:
        return (
            self.spent_hours
            + self.pending_profile_hours
            + self.random_label_hours
            + self.baseline_hours
        )

    @property
    def passed(self) -> bool:
        return math.isfinite(self.total_hours) and self.total_hours <= self.limit_hours

    def describe(self) -> str:
        medians = ", ".join(
            f"{stratum}={value:.1f}s" for stratum, value in self.median_profile_seconds.items()
        )
        return (
            f"projected {self.total_hours:.3f} h = spent {self.spent_hours:.3f} + pending "
            f"profiles {self.pending_profile_hours:.3f} + random labels "
            f"{self.random_label_hours:.3f} + baselines {self.baseline_hours:.3f} "
            f"(limit {self.limit_hours:.3f} h; canonical_ab medians: {medians})"
        )


def project_pilot_budget(
    registry: RunRegistry,
    run_ids: Sequence[str],
    raw: Mapping[str, object],
    *,
    median_profile_seconds: Mapping[str, float],
    pending_profiles: int = 0,
    pending_random_label_runs: int = 0,
    random_label_seconds_per_run: float = 0.0,
    pending_baseline_runs: int = 0,
    baseline_seconds_per_run: float = DEFAULT_BASELINE_SECONDS_PER_RUN,
) -> BudgetProjection:
    """Phase C0: spent registry hours plus the conservative cost of the pending work.

    Pending profiles are charged at the largest stratum median, random-label runs at
    ``training + profile`` seconds each, and baselines at the measured (or default 60 s) cost.
    """

    if not median_profile_seconds:
        raise ValueError("C0 requires measured canonical_ab profile seconds")
    for count in (pending_profiles, pending_random_label_runs, pending_baseline_runs):
        if count < 0:
            raise ValueError("pending counts must be non-negative")
    profile_seconds = max(median_profile_seconds.values())
    return BudgetProjection(
        spent_hours=pilot_accelerator_hours(registry, run_ids),
        pending_profile_hours=pending_profiles * profile_seconds / 3_600.0,
        random_label_hours=pending_random_label_runs * random_label_seconds_per_run / 3_600.0,
        baseline_hours=pending_baseline_runs * baseline_seconds_per_run / 3_600.0,
        limit_hours=pilot_budget_limit(raw),
        median_profile_seconds=dict(median_profile_seconds),
    )


def require_budget_projection(projection: BudgetProjection) -> BudgetProjection:
    """Fail closed when the C0 projection exceeds the cap (escalate via ESC-002, then wait)."""

    if not projection.passed:
        raise RuntimeError(
            f"C0 budget pre-flight fails: {projection.describe()}; escalate (ESC-002) and wait"
        )
    return projection


__all__ = [
    "DEFAULT_BASELINE_LEDGER",
    "DEFAULT_BASELINE_SECONDS_PER_RUN",
    "BudgetProjection",
    "baseline_ledger_progress",
    "enforce_pilot_budget",
    "median_canonical_profile_seconds",
    "pilot_accelerator_hours",
    "pilot_budget_limit",
    "project_pilot_budget",
    "require_budget_projection",
]
