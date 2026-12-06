"""DEV-only pilot analysis and numerical GNG-1 evaluation (T18).

The public entry points in this module deliberately accept an already assembled
one-row-per-run meta-dataset.  They never discover or read individual outcome
files.  The CLI must call :func:`verify_power_report_precommit` before loading
that meta-dataset, preserving the T15-before-T18 ordering constraint.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections import OrderedDict, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from src.baselines import (
    BASELINE_B1_COLUMNS,
    BASELINE_B2_ADDITIONS,
    BASELINE_B3_ADDITIONS,
    FINITE_TRACE_COLUMN,
    FUNCTION_NORM_COLUMN,
    TWO_FACTOR_COLUMNS,
)
from src.loss_profiles.features_v1 import (
    FEATURE_GROUP_PREFIXES,
    STRATUM_FEATURE_TOKEN,
    FeatureSpecV1,
    StratumConstants,
    feature_groups,
)
from src.statistics.feature_exclusions import ICC_EXCLUSION_THRESHOLD, degenerate_mask
from src.statistics.nested_cv import (
    DeltaTauResult,
    ModelKind,
    aggregate_inverse_variance,
    compare_sigma_grid,
    incremental_chain,
    incremental_delta_tau,
)
from src.statistics.partial_corr import (
    PartialCorrelationResult,
    benjamini_hochberg,
    cluster_bootstrap_partial_spearman,
    partial_spearman,
)
from src.statistics.permutation import permutation_test_partial_spearman
from src.statistics.power_sim import validate_final_power_report
from src.statistics.reliability import (
    apply_reliability_gate,
    attenuation_corrected_spearman,
    icc_2_1,
    simex_partial_spearman,
)
from src.utils.seeds import derive_seed

PILOT_OUTCOMES: tuple[str, str] = ("gap_acc", "test_ece")
# AMD-004 (ESC-005 D3): secondary head-to-head comparators. Each base is B1 plus the named
# scalar battery; the full model adds every non-excluded FEATURES_V1 profile feature.
COMPARATORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("C-2F", TWO_FACTOR_COLUMNS),
    ("C-FS", BASELINE_B3_ADDITIONS),
)
COMPARATOR_PRIMARY_MODEL = "ridge"
P2_KINDS: tuple[str, str] = ("si", "pd")
# Nominal anchors of the original G2/G5 reading, kept for the literal columns and as
# sensitivity; the gates use per-stratum anchors and knee fixed by rule (ESC-004 D4).
DESTRUCTION_SIGMAS: frozenset[float] = frozenset({0.5, 1.0})
AGGREGATE_STRATUM = "aggregate_iv"
NAMED_P2_FEATURES: dict[str, str] = {
    "SI": f"feature_joint__b__{STRATUM_FEATURE_TOKEN}__si_q",
    "PD": f"feature_joint__b__{STRATUM_FEATURE_TOKEN}__pd_q",
}
THRESHOLD_SENSITIVITY_P2_FEATURES: dict[str, str] = {
    "SI": f"sens__joint__b__{STRATUM_FEATURE_TOKEN}__si_threshold",
    "PD": f"sens__joint__b__{STRATUM_FEATURE_TOKEN}__pd_threshold",
}
P2_VARIANTS: tuple[str, ...] = ("named", "original_constants", "threshold_sensitivity")
REDUNDANCY_FILTERS: tuple[str, ...] = ("joint_nondegenerate", "marginal", "all_literal")
GATE_MARGIN = 0.10
G2_MAX_MEDIAN_RHO = 0.70
G2_MIN_PAIRS = 2
G3_MIN_DELTA_TAU = 0.05
P2_MIN_ABS_RHO = 0.15
P2_MAX_Q = 0.05
G4_MAX_DRIFT = 0.20
G5_MIN_RATIO = 0.50
G6_ABSOLUTE_MAX_SECONDS = 180.0
G6_FAMILY_B_AGGREGATE_MAX = 0.30
G6_LITERAL_MAX_RATIO = 0.30
FAMILY_B_ROW_FRACTION = 0.5
P2_PROFILE_COUNT = 432
PIVOT_NEG_MIN_POWER = 0.80

_B0_FIELDS: OrderedDict[str, tuple[str, ...]] = OrderedDict(
    (
        ("analysis_b0_optimizer", ("optimizer",)),
        ("analysis_b0_lr", ("lr", "learning_rate")),
        ("analysis_b0_weight_decay", ("weight_decay", "wd")),
        ("analysis_b0_batch_size", ("batch_size", "batch")),
        ("analysis_b0_label_smoothing", ("label_smoothing", "ls")),
        ("analysis_b0_augmentation", ("augmentation", "aug")),
        ("analysis_b0_architecture", ("architecture", "arch", "model")),
        ("analysis_b0_dataset", ("dataset", "dataset_name")),
    )
)

_E1_CONTROLS: tuple[str, ...] = (
    "baseline_train_loss",
    "baseline_train_accuracy",
    "baseline_margin",
    "analysis_log_parameter_l2_norm",
    "analysis_log_num_params",
    "baseline_n_train",
    "baseline_label_noise",
)


class AnalysisInputError(RuntimeError):
    """Raised when a T18 input violates a frozen analysis boundary or schema."""


@dataclass(frozen=True)
class PowerReportEvidence:
    """Commit evidence proving that T15 predates the pilot analysis."""

    path: Path
    commit_sha: str
    pilot_power_at_mde: float | None
    power_at_0_10_n192: float | None = None

    @property
    def adequate_for_mde(self) -> bool | None:
        """Return whether simulated power at N=192, Delta-tau=0.05 reaches 0.80."""

        if self.pilot_power_at_mde is None:
            return None
        return self.pilot_power_at_mde >= 0.80

    @property
    def adequate_for_pivot(self) -> bool | None:
        """ESC-004 D7.5: FINAL T15 power at Delta-tau=0.10 and N=192 reaches 0.80."""

        if self.power_at_0_10_n192 is None:
            return None
        return self.power_at_0_10_n192 >= PIVOT_NEG_MIN_POWER


@dataclass(frozen=True)
class PilotAnalysisConfig:
    """Implementation controls that do not alter the frozen estimands."""

    n_bootstrap: int = 2_000
    outer_splits: int = 10
    inner_splits: int = 5
    models: tuple[ModelKind, ...] = ("ridge", "gbm")
    n_permutations: int = 1_000
    n_simex: int = 200
    seed: int = 20_260_716

    def __post_init__(self) -> None:
        if self.n_bootstrap not in {0} and self.n_bootstrap < 2:
            raise ValueError("n_bootstrap must be zero or at least two")
        if self.outer_splits < 2 or self.inner_splits < 2:
            raise ValueError("outer_splits and inner_splits must be at least two")
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError("models must contain unique ridge/gbm entries")
        if any(model not in {"ridge", "gbm"} for model in self.models):
            raise ValueError("models may contain only ridge and gbm")
        if "ridge" not in self.models:
            raise ValueError("ridge is the preregistered primary model and cannot be omitted")
        if self.n_permutations < 1:
            raise ValueError("n_permutations must be positive")
        if self.n_simex < 0:
            raise ValueError("n_simex must be non-negative")


@dataclass(frozen=True)
class ReliabilitySummary:
    """Numerical ingredients of mandatory gate G1 (ESC-004 D6).

    ``values`` holds every ``stratum::feature`` ICC. The gate uses non-degenerate entries before
    the ICC exclusion (D6.3); ``literal_*`` keeps the original all-entries definition, and the
    post-exclusion figures are informative ("G1 bloque conjunto").
    """

    values: dict[str, float]
    median_icc: float
    proportion_at_least_0_8: float
    n_directions: int
    action: str
    literal_median_icc: float = float("nan")
    literal_proportion_at_least_0_8: float = float("nan")
    degenerate: frozenset[str] = frozenset()
    excluded: Mapping[str, frozenset[str]] = field(default_factory=dict)
    after_exclusion: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    joint_after_exclusion: Mapping[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.median_icc >= 0.9 and self.proportion_at_least_0_8 >= 0.8

    def excluded_count(self, stratum: str) -> int:
        return len(self.excluded.get(stratum, frozenset()))


@dataclass(frozen=True)
class CostSummary:
    """Profile and training runtimes for mandatory gate G6-piloto (ESC-004 D1).

    ``ratios`` are the literal per-model A+B profile/training ratios. G6-piloto requires the
    full A+B profile of every model to take at most 180 s and, per stratum, the family-B
    aggregate sum(profile_B)/sum(training) to be at most 0.30.
    """

    ratios: tuple[float, ...]
    source: str
    profile_seconds: tuple[float, ...] = ()
    training_seconds: tuple[float, ...] = ()
    strata: tuple[str, ...] = ()
    n_train: tuple[float, ...] = ()
    family_b_seconds: tuple[float, ...] = ()
    family_b_source: str = "half_of_canonical_ab_rows"

    @property
    def median_ratio(self) -> float:
        return float(np.median(np.asarray(self.ratios, dtype=np.float64)))

    @property
    def p90_ratio(self) -> float:
        return float(np.quantile(np.asarray(self.ratios, dtype=np.float64), 0.9))

    @property
    def maximum_ratio(self) -> float:
        return max(self.ratios)

    @property
    def fraction_above_literal(self) -> float:
        return float(np.mean(np.asarray(self.ratios, dtype=np.float64) > G6_LITERAL_MAX_RATIO))

    @property
    def literal_passed(self) -> bool:
        """Original section-12 reading: every per-model A+B ratio <= 0.30 (reported only)."""

        return self.maximum_ratio <= G6_LITERAL_MAX_RATIO

    @property
    def absolute_max_seconds(self) -> float:
        if not self.profile_seconds:
            return float("nan")
        return max(self.profile_seconds)

    @property
    def family_b_aggregate_by_stratum(self) -> dict[str, float]:
        totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for stratum, profile_b, training in zip(
            self.strata, self.family_b_seconds, self.training_seconds, strict=True
        ):
            totals[stratum][0] += profile_b
            totals[stratum][1] += training
        return {
            stratum: profile_b / training
            for stratum, (profile_b, training) in sorted(totals.items())
            if training > 0.0
        }

    @property
    def passed(self) -> bool:
        aggregates = self.family_b_aggregate_by_stratum
        return (
            math.isfinite(self.absolute_max_seconds)
            and self.absolute_max_seconds <= G6_ABSOLUTE_MAX_SECONDS
            and bool(aggregates)
            and all(value <= G6_FAMILY_B_AGGREGATE_MAX for value in aggregates.values())
        )

    def literal_table(self) -> pd.DataFrame:
        """Per-model A+B ratios by stratum x n_train (ESC-004 D1.2)."""

        frame = pd.DataFrame(
            {
                "stratum": self.strata or ("all",) * len(self.ratios),
                "n_train": self.n_train or (float("nan"),) * len(self.ratios),
                "ratio": self.ratios,
            }
        )
        rows: list[dict[str, object]] = []
        for (stratum, n_train), group in frame.groupby(
            ["stratum", "n_train"], sort=True, dropna=False
        ):
            values = group["ratio"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "stratum": str(stratum),
                    "n_train": n_train,
                    "n": int(values.size),
                    "median": float(np.median(values)),
                    "p90": float(np.quantile(values, 0.9)),
                    "max": float(values.max()),
                    "fraction_above_0_30": float(np.mean(values > G6_LITERAL_MAX_RATIO)),
                }
            )
        return pd.DataFrame(rows)

    def p2_projection_hours(self, n_profiles: int = P2_PROFILE_COUNT) -> dict[str, float]:
        """D1.3: hours for ``n_profiles`` A+B profiles at each pilot stratum's median cost."""

        by_stratum: dict[str, list[float]] = defaultdict(list)
        for stratum, seconds in zip(self.strata, self.profile_seconds, strict=True):
            by_stratum[stratum].append(seconds)
        return {
            stratum: n_profiles * float(np.median(values)) / 3_600.0
            for stratum, values in sorted(by_stratum.items())
        }


@dataclass(frozen=True)
class ReparameterizationSummary:
    """Family-B exact-symmetry drift used for optional gate G4."""

    median_relative_drift: float | None
    n_observations: int

    @property
    def passed(self) -> bool | None:
        if self.median_relative_drift is None:
            return None
        return self.median_relative_drift <= 0.20


@dataclass(frozen=True)
class GateEvaluation:
    """One numerical GNG-1 gate decision with its ESC-004 margin and literal reading."""

    gate: str
    passed: bool | None
    value: str
    criterion: str
    margin_ok: bool | None = None
    literal_value: str = ""
    literal_passed: bool | None = None

    @property
    def status(self) -> str:
        if self.passed is None:
            return "NOT AVAILABLE"
        return "PASS" if self.passed else "FAIL"

    @property
    def literal_status(self) -> str:
        if self.literal_passed is None:
            return "n/a"
        return "PASS" if self.literal_passed else "FAIL"


@dataclass(frozen=True)
class G3Assessment:
    """ESC-004 D7.2: G3 passes by route 1a, 1b or 2."""

    route_1a: bool
    route_1b: bool | None
    route_2: bool
    strong_strata: tuple[str, ...]
    margin_1a: bool
    margin_1b: bool
    margin_2: bool
    aggregate_delta_tau: float | None
    aggregate_lower: float | None
    aggregate_upper: float | None
    literal_passed: bool
    literal_value: str

    @property
    def passed(self) -> bool:
        return self.route_1a or self.route_1b is True or self.route_2

    @property
    def margin_ok(self) -> bool:
        return (
            (self.route_1a and self.margin_1a)
            or (self.route_1b is True and self.margin_1b)
            or (self.route_2 and self.margin_2)
        )

    @property
    def routes(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, passed in (
                ("1a", self.route_1a),
                ("1b", self.route_1b is True),
                ("2", self.route_2),
            )
            if passed
        )


@dataclass(frozen=True)
class G5Assessment:
    """ESC-004 D7.3: pre-knee localization, evaluated only when G3 passes."""

    passed: bool | None
    margin_ok: bool | None
    value: str
    rows: pd.DataFrame


@dataclass(frozen=True)
class PilotAnalysisResult:
    """All auditable intermediate tables and final GNG-1 recommendation."""

    meta: pd.DataFrame
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]]
    chain: pd.DataFrame
    p2: pd.DataFrame
    p3: pd.DataFrame
    scale_signal: pd.DataFrame
    scale_redundancy: pd.DataFrame
    reliability: ReliabilitySummary
    reparameterization: ReparameterizationSummary
    cost: CostSummary
    controls: pd.DataFrame | None
    population_counts: Mapping[str, int]
    gates: tuple[GateEvaluation, ...]
    recommendation: str
    recommendation_reason: str
    strata_constants: Mapping[str, StratumConstants] = field(default_factory=dict)
    g3: G3Assessment | None = None
    g5: G5Assessment | None = None
    comparators: pd.DataFrame = field(default_factory=pd.DataFrame)
    two_factor: pd.DataFrame = field(default_factory=pd.DataFrame)


def _git(
    repository: Path,
    arguments: Sequence[str],
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown git error"
        raise AnalysisInputError(f"git {' '.join(arguments)} failed: {detail}")
    return result


def verify_power_report_precommit(
    report_path: str | Path = "artifacts/metrics/power_report.md",
    *,
    repository: str | Path = ".",
) -> PowerReportEvidence:
    """Prove that the exact T15 report exists unchanged in an ancestor of HEAD.

    This check must run before the caller opens ``meta.parquet``.  A merely
    present, staged, untracked, or post-commit-modified report is rejected.
    """

    repository_path = Path(repository).resolve()
    root_result = _git(repository_path, ("rev-parse", "--show-toplevel"))
    root = Path(root_result.stdout.strip()).resolve()
    candidate = Path(report_path)
    absolute = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    try:
        relative = absolute.relative_to(root)
    except ValueError as error:
        raise AnalysisInputError(
            "power_report.md must be inside the current Git repository"
        ) from error
    if relative.as_posix() != "artifacts/metrics/power_report.md":
        raise AnalysisInputError(
            "T18 requires the canonical artifacts/metrics/power_report.md path"
        )
    if not absolute.is_file():
        raise AnalysisInputError(
            "T18 blocked: artifacts/metrics/power_report.md does not exist; run and commit T15"
        )

    path_token = relative.as_posix()
    history = _git(root, ("log", "-1", "--format=%H", "--", path_token))
    commit_sha = history.stdout.strip()
    if not commit_sha:
        raise AnalysisInputError(
            "T18 blocked: power_report.md exists but is not contained in any commit"
        )
    ancestor = _git(root, ("merge-base", "--is-ancestor", commit_sha, "HEAD"), check=False)
    if ancestor.returncode != 0:
        raise AnalysisInputError("T18 blocked: the power-report commit is not an ancestor of HEAD")
    contained = _git(root, ("cat-file", "-e", f"{commit_sha}:{path_token}"), check=False)
    if contained.returncode != 0:
        raise AnalysisInputError(
            "T18 blocked: the recorded ancestor does not contain power_report.md"
        )
    unchanged = _git(root, ("diff", "--quiet", commit_sha, "--", path_token), check=False)
    if unchanged.returncode != 0:
        raise AnalysisInputError(
            "T18 blocked: power_report.md differs from its committed preregistration"
        )

    try:
        validate_final_power_report(absolute, repository=root)
    except (FileNotFoundError, ValueError) as error:
        raise AnalysisInputError(f"T18 blocked: invalid FINAL T15 evidence: {error}") from error

    contents = absolute.read_text(encoding="utf-8")
    match = re.search(
        r"At N=192, simulated power is\s+([0-9]*\.?[0-9]+|n/a)\s+"
        r"for Delta tau=0\.05",
        contents,
        flags=re.IGNORECASE,
    )
    parsed_power = None
    if match is not None and match.group(1).lower() != "n/a":
        parsed_power = float(match.group(1))
    return PowerReportEvidence(
        path=absolute,
        commit_sha=commit_sha,
        pilot_power_at_mde=parsed_power,
        power_at_0_10_n192=parse_power_at(contents, n_total=192, delta_tau=0.10),
    )


def parse_power_at(contents: str, *, n_total: int, delta_tau: float) -> float | None:
    """Read aggregate power at (N, Delta tau) from a T15 report (ESC-004 D7.5).

    Prefers the explicit sentence; falls back to the aggregate row of the power-curve table.
    """

    sentence = re.search(
        rf"At N={n_total}, simulated power is\s+([0-9]*\.?[0-9]+|n/a)\s+"
        rf"for Delta tau={delta_tau:.2f}",
        contents,
        flags=re.IGNORECASE,
    )
    if sentence is not None:
        return None if sentence.group(1).lower() == "n/a" else float(sentence.group(1))
    header: list[str] | None = None
    for line in contents.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Scope":
            header = cells
            continue
        if header is None or len(cells) != len(header) or cells[0] != "aggregate":
            continue
        try:
            if int(cells[2]) != n_total:
                continue
            return float(cells[header.index(f"Delta tau={delta_tau:.2f}")])
        except (ValueError, IndexError):
            return None
    return None


def _protected_path(path: Path) -> bool:
    return "lockbox" in {part.lower() for part in path.parts}


def _config_records(meta: pd.DataFrame) -> list[Mapping[str, object]]:
    if "config_json" not in meta:
        return [{} for _ in range(len(meta))]
    records: list[Mapping[str, object]] = []
    for run_id, raw in zip(meta["run_id"], meta["config_json"], strict=True):
        try:
            parsed = json.loads(str(raw))
        except json.JSONDecodeError as error:
            raise AnalysisInputError(f"invalid config_json for pilot run {run_id}") from error
        if not isinstance(parsed, Mapping):
            raise AnalysisInputError(f"config_json for pilot run {run_id} is not a mapping")
        records.append(parsed)
    return records


def _dataset_name(value: object) -> object:
    if isinstance(value, Mapping):
        for key in ("name", "dataset", "id"):
            if key in value:
                return value[key]
    return value


def _architecture_name(value: object) -> object:
    if isinstance(value, Mapping):
        for key in ("name", "architecture", "arch"):
            if key in value:
                return value[key]
    return value


def _materialize_b0(meta: pd.DataFrame, configs: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    result = meta.copy()
    for output, aliases in _B0_FIELDS.items():
        values: list[object] = []
        for position, config in enumerate(configs):
            value: object | None = None
            for alias in aliases:
                if alias in result and not bool(pd.isna(result.iloc[position][alias])):
                    value = result.iloc[position][alias]
                    break
                if alias in config:
                    value = config[alias]
                    break
            if output == "analysis_b0_augmentation" and value is None:
                value = "none"
            if output == "analysis_b0_dataset" and value is not None:
                value = _dataset_name(value)
            if output == "analysis_b0_architecture" and value is not None:
                value = _architecture_name(value)
            values.append(value)
        if any(value is None or bool(pd.isna(value)) for value in values):
            raise AnalysisInputError(
                f"assembled pilot meta cannot materialize frozen B0 field {output}"
            )
        result[output] = values
    return result


def validate_pilot_meta(meta: pd.DataFrame) -> pd.DataFrame:
    """Validate and enrich an assembled pilot meta-dataset without external reads."""

    required = {"run_id", "cell_id", "stratum", "meta_scope", *PILOT_OUTCOMES}
    missing = sorted(required - set(meta.columns))
    if missing:
        raise AnalysisInputError(f"assembled pilot meta lacks columns: {missing}")
    if meta.empty:
        raise AnalysisInputError("assembled pilot meta is empty")
    if meta["run_id"].isna().any() or meta["run_id"].astype(str).duplicated().any():
        raise AnalysisInputError("assembled pilot meta must contain one unique non-null run_id")
    scopes = meta["meta_scope"].astype(str).str.upper().unique()
    if set(scopes) != {"DEV"}:
        raise AnalysisInputError(
            f"T18 is pilot DEV-only; observed meta_scope values {sorted(scopes.tolist())}"
        )

    configs = _config_records(meta)
    if "experiment" in meta:
        experiments = meta["experiment"].astype(str).str.lower().tolist()
    elif "config_json" in meta:
        experiments = [str(config.get("experiment", "")).lower() for config in configs]
    else:
        raise AnalysisInputError(
            "assembled meta must expose experiment or config_json to prove pilot-only scope"
        )
    if set(experiments) != {"pilot"}:
        raise AnalysisInputError(
            f"T18 accepts only experiment=pilot; observed {sorted(set(experiments))}"
        )
    if meta["cell_id"].isna().any() or meta["stratum"].isna().any():
        raise AnalysisInputError("pilot cell_id and stratum must be complete")
    if meta["stratum"].nunique() < 2:
        raise AnalysisInputError("pilot GNG-1 requires both preregistered architecture strata")
    for outcome in PILOT_OUTCOMES:
        values = pd.to_numeric(meta[outcome], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise AnalysisInputError(f"pilot outcome {outcome} must be finite")

    enriched = _materialize_b0(meta, configs)
    if "population_role" in enriched:
        roles = enriched["population_role"].astype(str).str.lower()
    elif "config_json" in enriched:
        roles = pd.Series(
            [str(config.get("population_role", "canonical")).lower() for config in configs],
            index=enriched.index,
        )
    else:
        roles = pd.Series("canonical", index=enriched.index)
    allowed_roles = {"canonical", "matched_loss"}
    if not set(roles).issubset(allowed_roles):
        raise AnalysisInputError(
            f"pilot meta has unknown population roles: {sorted(set(roles) - allowed_roles)}"
        )
    enriched["analysis_population_role"] = roles.to_numpy()
    for source, destination in (
        ("baseline_parameter_l2_norm", "analysis_log_parameter_l2_norm"),
        ("baseline_num_params", "analysis_log_num_params"),
    ):
        if source not in enriched:
            raise AnalysisInputError(f"assembled pilot meta lacks mandatory baseline {source}")
        values = pd.to_numeric(enriched[source], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
            raise AnalysisInputError(f"{source} must be finite and strictly positive")
        enriched[destination] = np.log(values)
    return enriched.reset_index(drop=True)


def load_pilot_meta(path: str | Path) -> pd.DataFrame:
    """Read the assembled meta artifact after the caller has passed the T15 guard."""

    source = Path(path)
    if _protected_path(source):
        raise AnalysisInputError("T18 refuses any meta path under LOCKBOX")
    if not source.is_file():
        raise AnalysisInputError(f"assembled pilot meta is missing: {source}")
    return validate_pilot_meta(pd.read_parquet(source))


def build_feature_sets(
    meta: pd.DataFrame, excluded: Collection[str] = ()
) -> OrderedDict[str, tuple[str, ...]]:
    """Build the cumulative frozen B0->B1->B2->B3->M->J predictor chain.

    ``excluded`` holds the stratum's degenerate and unreliable features (ESC-004 D6), which
    never enter M or J. ``sens__*`` sensitivity columns are never predictors.
    """

    required_baselines = {
        *BASELINE_B1_COLUMNS,
        *BASELINE_B2_ADDITIONS,
        *BASELINE_B3_ADDITIONS,
    }
    missing = sorted(required_baselines - set(meta.columns))
    if missing:
        raise AnalysisInputError(f"assembled pilot meta lacks mandatory baselines: {missing}")
    dropped = frozenset(excluded)
    groups = {
        name: tuple(column for column in columns if column not in dropped)
        for name, columns in feature_groups(meta.columns).items()
    }
    if not groups["marginal"] or not groups["multiscale"] or not groups["joint"]:
        counts = {name: len(columns) for name, columns in groups.items()}
        raise AnalysisInputError(f"FEATURES_V1 blocks are incomplete: {counts}")

    b0 = tuple(_B0_FIELDS)
    b1_additions = (
        *(
            column
            for column in BASELINE_B1_COLUMNS
            if column not in {"baseline_parameter_l2_norm", "baseline_num_params"}
        ),
        "analysis_log_parameter_l2_norm",
        "analysis_log_num_params",
    )
    b1 = (*b0, *b1_additions)
    b2 = (*b1, *BASELINE_B2_ADDITIONS)
    b3 = (*b2, *BASELINE_B3_ADDITIONS)
    marginal = (*groups["marginal"], *groups["multiscale"])
    m = (*b3, *marginal)
    j = (*m, *groups["joint"])
    return OrderedDict(
        (name, tuple(dict.fromkeys(columns)))
        for name, columns in (
            ("B0", b0),
            ("B1", b1),
            ("B2", b2),
            ("B3", b3),
            ("M", m),
            ("J", j),
        )
    )


def _sigma_token(value: float) -> str:
    return format(float(value), ".12g").lower().replace("-", "m").replace("+", "").replace(".", "p")


def _p2_feature(kind: str, sigma: float) -> str:
    return f"feature_joint__b__sigma_{_sigma_token(sigma)}__{kind}"


def _partial_result(
    frame: pd.DataFrame,
    feature: str,
    outcome: str,
    *,
    config: PilotAnalysisConfig,
    seed: int,
) -> PartialCorrelationResult:
    if config.n_bootstrap:
        return cluster_bootstrap_partial_spearman(
            frame,
            feature,
            outcome,
            _E1_CONTROLS,
            cluster_col="cell_id",
            n_bootstrap=config.n_bootstrap,
            seed=seed,
        )
    return partial_spearman(frame, feature, outcome, _E1_CONTROLS)


def _feature_reliability(
    summary: ReliabilitySummary,
    stratum: object,
    feature: str,
) -> float | None:
    key = f"{stratum}::{feature}"
    if key in summary.degenerate or feature in summary.degenerate:
        return None
    exact = summary.values.get(key)
    value = summary.values.get(feature) if exact is None else exact
    if value is None or not 0.0 < value <= 1.0:
        return None
    return float(value)


def _p2_variant_features(variant: str, spec: FeatureSpecV1) -> dict[str, tuple[str, str | None]]:
    """Return {kind: (feature, support column)} for a P2 variant (ESC-004 D3)."""

    if variant == "named":
        return {kind: (feature, None) for kind, feature in NAMED_P2_FEATURES.items()}
    if variant == "original_constants":
        sigma_mid = float(spec.multiscale.sigma_mid)
        return {kind.upper(): (_p2_feature(kind, sigma_mid), None) for kind in P2_KINDS}
    if variant == "threshold_sensitivity":
        return {
            kind: (feature, f"{feature}_support")
            for kind, feature in THRESHOLD_SENSITIVITY_P2_FEATURES.items()
        }
    raise ValueError(f"unknown P2 variant: {variant}")


def analyze_p2(
    meta: pd.DataFrame,
    spec: FeatureSpecV1,
    reliability: ReliabilitySummary,
    config: PilotAnalysisConfig,
    *,
    variants: Sequence[str] = P2_VARIANTS,
) -> pd.DataFrame:
    """Compute P2 with frozen block permutations and BH within each stratum and variant.

    ``named`` (ESC-004 D3.2: quantile-form SI/PD at the stratum's sigma_mid) drives G3 route 2;
    ``original_constants`` and ``threshold_sensitivity`` are the mandatory D3.3 sensitivity
    readings. A feature with zero variance in a stratum is ``degenerate``: rho and p are NaN
    and it never passes (ESC-004 H1). The threshold form drops runs without support and
    reports how many.
    """

    rows: list[dict[str, object]] = []
    for variant in variants:
        features = _p2_variant_features(variant, spec)
        missing = sorted(
            column
            for feature, support in features.values()
            for column in (feature, support)
            if column is not None and column not in meta
        )
        if missing:
            raise AnalysisInputError(f"pilot meta lacks P2 {variant} features: {missing}")
        signature = [feature for feature, _ in features.values()]
        for stratum_index, (stratum, frame) in enumerate(
            meta.groupby("stratum", sort=True, observed=True)
        ):
            start = len(rows)
            for kind_index, (kind, (feature, support)) in enumerate(features.items()):
                subset = frame
                n_unsupported = 0
                if support is not None:
                    supported = pd.to_numeric(frame[support], errors="coerce") > 0
                    n_unsupported = int((~supported).sum())
                    subset = frame.loc[supported]
                for outcome_index, outcome in enumerate(PILOT_OUTCOMES):
                    endpoint = f"{variant}|{stratum}|{feature}|{outcome}"
                    base_row: dict[str, object] = {
                        "variant": variant,
                        "stratum": str(stratum),
                        "feature_kind": kind,
                        "feature": feature,
                        "outcome": outcome,
                        "n_unsupported": n_unsupported,
                    }
                    values = subset[feature].to_numpy(dtype=np.float64)
                    if len(subset) < len(_E1_CONTROLS) + 3 or np.ptp(values) == 0.0:
                        rows.append(
                            {
                                **base_row,
                                "status": "degenerate",
                                "rho": float("nan"),
                                "feature_reliability": None,
                                "rho_attenuation_corrected": None,
                                "rho_simex": None,
                                "pvalue": float("nan"),
                                "asymptotic_pvalue": float("nan"),
                                "n_permutations": config.n_permutations,
                                "permutation_seed": None,
                                "ci_lower": None,
                                "ci_upper": None,
                                "n_obs": len(subset),
                            }
                        )
                        continue
                    permutation_seed = derive_seed(
                        config.seed, "p2-permutation", f"{variant}|{stratum}"
                    )
                    result = _partial_result(
                        subset,
                        feature,
                        outcome,
                        config=config,
                        seed=derive_seed(config.seed, "p2-bootstrap", endpoint),
                    )
                    permutation = permutation_test_partial_spearman(
                        subset,
                        feature,
                        outcome,
                        _E1_CONTROLS,
                        strata="stratum",
                        cluster_col="cell_id",
                        within_cluster_order="seed" if "seed" in subset else None,
                        signature_columns=signature if support is None else [feature],
                        n_permutations=config.n_permutations,
                        alternative="two-sided",
                        seed=permutation_seed,
                    )
                    feature_reliability = _feature_reliability(reliability, stratum, feature)
                    corrected: float | None = None
                    simex: float | None = None
                    if feature_reliability is not None and math.isfinite(result.rho):
                        corrected = attenuation_corrected_spearman(result.rho, feature_reliability)
                        if config.n_simex and variant == "named":
                            try:
                                simex = simex_partial_spearman(
                                    subset[feature].to_numpy(dtype=np.float64),
                                    subset[outcome].to_numpy(dtype=np.float64),
                                    subset.loc[:, list(_E1_CONTROLS)].to_numpy(dtype=np.float64),
                                    reliability=feature_reliability,
                                    n_simulations=config.n_simex,
                                    seed=(
                                        config.seed
                                        + 50_000
                                        + stratum_index * 100
                                        + kind_index * 10
                                        + outcome_index
                                    ),
                                ).corrected
                            except (ValueError, np.linalg.LinAlgError):
                                simex = None
                    rows.append(
                        {
                            **base_row,
                            "status": "degenerate" if result.degenerate else "estimated",
                            "rho": result.rho,
                            "feature_reliability": feature_reliability,
                            "rho_attenuation_corrected": corrected,
                            "rho_simex": simex,
                            "pvalue": permutation.pvalue,
                            "asymptotic_pvalue": result.pvalue,
                            "n_permutations": permutation.n_permutations,
                            "permutation_seed": permutation_seed,
                            "ci_lower": result.lower,
                            "ci_upper": result.upper,
                            "n_obs": result.n_obs,
                        }
                    )
            block = rows[start:]
            finite = [
                index
                for index, row in enumerate(block)
                if math.isfinite(float(str(row["pvalue"])))
                and math.isfinite(float(str(row["rho"])))
            ]
            qvalues = (
                benjamini_hochberg([float(str(block[index]["pvalue"])) for index in finite])
                if finite
                else np.empty(0, dtype=np.float64)
            )
            for row in block:
                row["qvalue"] = float("nan")
                row["passes_effect_and_fdr"] = False
            for index, qvalue in zip(finite, qvalues, strict=True):
                row = block[index]
                row["qvalue"] = float(qvalue)
                row["passes_effect_and_fdr"] = bool(
                    abs(float(str(row["rho"]))) >= P2_MIN_ABS_RHO and qvalue < P2_MAX_Q
                )
    return pd.DataFrame(rows)


def analyze_scale_signal(
    meta: pd.DataFrame,
    spec: FeatureSpecV1,
    anchors: Mapping[str, Collection[float]] | None = None,
) -> pd.DataFrame:
    """Map outcome-adjusted SI/PD signal across every frozen family-B scale (exploratory).

    ``destruction_anchor`` uses the stratum anchors of ESC-004 D4; ``nominal_destruction_anchor``
    keeps the original {0.5, 1.0} used by the literal G5 statistic.
    """

    rows: list[dict[str, object]] = []
    for stratum, frame in meta.groupby("stratum", sort=True, observed=True):
        start = len(rows)
        stratum_anchors = (
            DESTRUCTION_SIGMAS if anchors is None else frozenset(anchors.get(str(stratum), ()))
        )
        for sigma in spec.families["B"]:
            for kind in P2_KINDS:
                feature = _p2_feature(kind, sigma)
                if feature not in frame:
                    raise AnalysisInputError(
                        f"pilot meta lacks scale-localization feature {feature}"
                    )
                for outcome in PILOT_OUTCOMES:
                    result = partial_spearman(frame, feature, outcome, _E1_CONTROLS)
                    rows.append(
                        {
                            "stratum": str(stratum),
                            "sigma": float(sigma),
                            "destruction_anchor": float(sigma) in stratum_anchors,
                            "nominal_destruction_anchor": float(sigma) in DESTRUCTION_SIGMAS,
                            "feature_kind": kind.upper(),
                            "outcome": outcome,
                            "rho": result.rho,
                            "pvalue": result.pvalue,
                            "degenerate": result.degenerate,
                            "n_obs": result.n_obs,
                        }
                    )
        block = rows[start:]
        finite = [
            index for index, row in enumerate(block) if math.isfinite(float(str(row["pvalue"])))
        ]
        qvalues = (
            benjamini_hochberg([float(str(block[index]["pvalue"])) for index in finite])
            if finite
            else np.empty(0, dtype=np.float64)
        )
        for row in block:
            row["qvalue_exploratory"] = float("nan")
        for index, qvalue in zip(finite, qvalues, strict=True):
            block[index]["qvalue_exploratory"] = float(qvalue)
    return pd.DataFrame(rows)


def _scale_columns(columns: Sequence[str]) -> dict[float, dict[str, str]]:
    result: dict[float, dict[str, str]] = {}
    for column in columns:
        parts = column.split("__")
        if len(parts) < 4 or parts[0] not in {"feature_marginal", "feature_joint"}:
            continue
        if parts[1] != "b" or not parts[2].startswith("sigma_"):
            continue
        token = parts[2].removeprefix("sigma_").replace("m", "-").replace("p", ".")
        try:
            sigma = float(token)
        except ValueError:
            continue
        suffix = "__".join((parts[0], *parts[3:]))
        result.setdefault(sigma, {})[suffix] = column
    return result


def analyze_scale_redundancy(
    meta: pd.DataFrame,
    *,
    feature_filter: str = "joint_nondegenerate",
    ordinary_sigmas: Mapping[str, Collection[float]] | None = None,
    degenerate: Mapping[str, Collection[str]] | None = None,
) -> pd.DataFrame:
    """Correlate homologous family-B features between pairs of ordinary scales (G2).

    Filters (ESC-004 D2): ``joint_nondegenerate`` (the gate: joint block, non-degenerate
    features, the stratum's ordinary scales), ``marginal`` (marginal block, same scales) and
    ``all_literal`` (the original reading: both blocks, nominal anchors {0.5, 1.0} removed).
    Correlations are taken within each stratum; a ``pooled`` row aggregates them as the median
    over features x strata, and per-stratum rows are reported too. Outcome-blind.
    """

    if feature_filter not in REDUNDANCY_FILTERS:
        raise ValueError(f"unknown redundancy filter: {feature_filter}")
    prefixes = {
        "joint_nondegenerate": ("feature_joint",),
        "marginal": ("feature_marginal",),
        "all_literal": ("feature_marginal", "feature_joint"),
    }[feature_filter]
    pooled: dict[tuple[float, float], list[float]] = defaultdict(list)
    rows: list[dict[str, object]] = []
    for stratum, frame in meta.groupby("stratum", sort=True, observed=True):
        dropped = (
            frozenset()
            if feature_filter == "all_literal" or degenerate is None
            else frozenset(degenerate.get(str(stratum), ()))
        )
        columns = tuple(
            str(column)
            for column in frame.columns
            if str(column).split("__", 1)[0] in prefixes and str(column) not in dropped
        )
        by_scale = _scale_columns(columns)
        if feature_filter == "all_literal" or ordinary_sigmas is None:
            allowed = {sigma for sigma in by_scale if sigma not in DESTRUCTION_SIGMAS}
        else:
            allowed = {float(sigma) for sigma in ordinary_sigmas.get(str(stratum), ())}
        scales = sorted(sigma for sigma in by_scale if sigma in allowed)
        for left, right in combinations(scales, 2):
            correlations: list[float] = []
            for suffix in sorted(set(by_scale[left]) & set(by_scale[right])):
                rho = float(
                    frame[by_scale[left][suffix]].corr(
                        frame[by_scale[right][suffix]], method="spearman"
                    )
                )
                if math.isfinite(rho):
                    correlations.append(abs(rho))
            pooled[(left, right)].extend(correlations)
            if correlations:
                median = float(np.median(np.asarray(correlations, dtype=np.float64)))
                rows.append(
                    {
                        "feature_filter": feature_filter,
                        "scope": str(stratum),
                        "sigma_left": left,
                        "sigma_right": right,
                        "median_abs_rho": median,
                        "n_homologous_correlations": len(correlations),
                        "nonredundant": median < G2_MAX_MEDIAN_RHO,
                    }
                )
    for (left, right), correlations in sorted(pooled.items()):
        if correlations:
            median = float(np.median(np.asarray(correlations, dtype=np.float64)))
            rows.append(
                {
                    "feature_filter": feature_filter,
                    "scope": "pooled",
                    "sigma_left": left,
                    "sigma_right": right,
                    "median_abs_rho": median,
                    "n_homologous_correlations": len(correlations),
                    "nonredundant": median < G2_MAX_MEDIAN_RHO,
                }
            )
    if not rows:
        raise AnalysisInputError(
            f"no homologous family-B scale pairs are available for G2 ({feature_filter})"
        )
    return pd.DataFrame(rows).sort_values(
        ["feature_filter", "scope", "sigma_left", "sigma_right"], ignore_index=True
    )


def analyze_scale_redundancy_tables(
    meta: pd.DataFrame,
    *,
    ordinary_sigmas: Mapping[str, Collection[float]],
    degenerate: Mapping[str, Collection[str]],
) -> pd.DataFrame:
    """All three D2 redundancy tables; the gate reads the pooled ``joint_nondegenerate`` rows."""

    return pd.concat(
        [
            analyze_scale_redundancy(
                meta,
                feature_filter=feature_filter,
                ordinary_sigmas=ordinary_sigmas,
                degenerate=degenerate,
            )
            for feature_filter in REDUNDANCY_FILTERS
        ],
        ignore_index=True,
    )


def _chain_seed(config: PilotAnalysisConfig, stratum_index: int, outcome: str, model: str) -> int:
    return (
        config.seed
        + stratum_index * 1_000
        + PILOT_OUTCOMES.index(outcome) * 100
        + config.models.index(cast(ModelKind, model)) * 10
    )


def analyze_chain_detailed(
    meta: pd.DataFrame,
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
    config: PilotAnalysisConfig,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], DeltaTauResult]]:
    """Run the B0->J chain per stratum; also return the M->J results and their IV aggregate.

    The aggregate rows (``stratum == AGGREGATE_STRATUM``) feed G3 route 1b and PIVOT-NEG
    (ESC-004 D7.2 and D7.5); they need ``n_bootstrap > 0``.
    """

    rows: list[dict[str, object]] = []
    m_to_j: dict[tuple[str, str, str], DeltaTauResult] = {}
    for stratum_index, (stratum, frame) in enumerate(
        meta.groupby("stratum", sort=True, observed=True)
    ):
        if frame["cell_id"].nunique() < 2:
            raise AnalysisInputError(f"stratum {stratum} has fewer than two pilot cells")
        for outcome in PILOT_OUTCOMES:
            for model in config.models:
                results = incremental_chain(
                    frame,
                    feature_sets[str(stratum)],
                    group_col="cell_id",
                    outcome=outcome,
                    model=model,
                    n_outer_splits=config.outer_splits,
                    n_inner_splits=config.inner_splits,
                    n_bootstrap=config.n_bootstrap,
                    seed=_chain_seed(config, stratum_index, outcome, model),
                )
                for transition, result in results.items():
                    if transition == "M->J":
                        m_to_j[(str(stratum), outcome, model)] = result
                    rows.append(
                        {
                            "stratum": str(stratum),
                            "outcome": outcome,
                            "model": model,
                            "transition": transition,
                            "tau_base": result.tau_base,
                            "tau_full": result.tau_full,
                            "delta_tau": result.delta_tau,
                            "ci_lower": result.lower,
                            "ci_upper": result.upper,
                            "standard_error": result.standard_error,
                            "n_obs": result.n_obs,
                            "n_groups": result.n_groups,
                            "outer_splits": result.outer_splits,
                        }
                    )
    if config.n_bootstrap:
        for outcome in PILOT_OUTCOMES:
            for model in config.models:
                parts = {
                    stratum: result
                    for (stratum, part_outcome, part_model), result in m_to_j.items()
                    if part_outcome == outcome and part_model == model
                }
                if len(parts) < 2:
                    continue
                aggregate = aggregate_inverse_variance(parts)
                rows.append(
                    {
                        "stratum": AGGREGATE_STRATUM,
                        "outcome": outcome,
                        "model": model,
                        "transition": "M->J",
                        "tau_base": None,
                        "tau_full": None,
                        "delta_tau": aggregate.estimate,
                        "ci_lower": aggregate.lower,
                        "ci_upper": aggregate.upper,
                        "standard_error": aggregate.standard_error,
                        "n_obs": sum(result.n_obs for result in parts.values()),
                        "n_groups": sum(result.n_groups for result in parts.values()),
                        "outer_splits": None,
                    }
                )
    return pd.DataFrame(rows), m_to_j


def analyze_chain(
    meta: pd.DataFrame,
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
    config: PilotAnalysisConfig,
) -> pd.DataFrame:
    """Run the complete B0->J nested group-CV chain with each stratum's feature sets."""

    return analyze_chain_detailed(meta, feature_sets, config)[0]


def _p3_sigma_feature_sets(
    meta: pd.DataFrame,
    spec: FeatureSpecV1,
) -> tuple[dict[float, tuple[str, ...]], tuple[str, ...]]:
    """Return frozen family-B single-scale blocks and grid-only summaries."""

    sigma_sets: dict[float, tuple[str, ...]] = {}
    for raw_sigma in spec.families["B"]:
        sigma = float(raw_sigma)
        token = _sigma_token(sigma)
        prefixes = (
            f"feature_marginal__b__sigma_{token}__",
            f"feature_joint__b__sigma_{token}__",
        )
        columns = tuple(
            sorted(str(column) for column in meta.columns if str(column).startswith(prefixes))
        )
        if not columns:
            raise AnalysisInputError(f"pilot meta lacks P3 family-B features at sigma={sigma:g}")
        sigma_sets[sigma] = columns
    grid_only = tuple(
        sorted(
            str(column)
            for column in meta.columns
            if str(column).startswith("feature_multiscale__b__")
        )
    )
    if not grid_only:
        raise AnalysisInputError("pilot meta lacks family-B multiscale summaries for P3")
    return sigma_sets, grid_only


def analyze_p3(
    meta: pd.DataFrame,
    spec: FeatureSpecV1,
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
    config: PilotAnalysisConfig,
) -> pd.DataFrame:
    """Run provisional P3: full family-B grid vs inner-selected single sigma."""

    sigma_sets, grid_only = _p3_sigma_feature_sets(meta, spec)
    rows: list[dict[str, object]] = []
    for stratum, frame in meta.groupby("stratum", sort=True, observed=True):
        for outcome in PILOT_OUTCOMES:
            for model in config.models:
                endpoint = f"{stratum}|{outcome}|{model}"
                result = compare_sigma_grid(
                    frame,
                    feature_sets[str(stratum)]["B3"],
                    sigma_sets,
                    grid_only_cols=grid_only,
                    group_col="cell_id",
                    outcome=outcome,
                    model=model,
                    n_outer_splits=config.outer_splits,
                    n_inner_splits=config.inner_splits,
                    n_bootstrap=config.n_bootstrap,
                    seed=derive_seed(config.seed, "p3-nested-cv", endpoint),
                )
                counts = {
                    format(sigma, ".12g"): result.selected_sigmas.count(sigma)
                    for sigma in sorted(set(result.selected_sigmas))
                }
                rows.append(
                    {
                        "stratum": str(stratum),
                        "outcome": outcome,
                        "model": model,
                        "family": "B",
                        "tau_single_scale": result.tau_single_scale,
                        "tau_full_grid": result.tau_full_grid,
                        "delta_tau": result.delta_tau,
                        "ci_lower": result.lower,
                        "ci_upper": result.upper,
                        "passes_effect_and_ci": bool(
                            result.delta_tau >= 0.02
                            and result.lower is not None
                            and result.lower > 0.0
                        ),
                        "selected_sigma_counts": json.dumps(counts, sort_keys=True),
                        "n_obs": result.n_obs,
                        "n_groups": result.n_groups,
                        "outer_splits": result.outer_splits,
                        "inner_splits_min": min(result.inner_splits),
                    }
                )
    return pd.DataFrame(rows)


def comparator_feature_sets(
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
) -> dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    """Base and added columns of the AMD-004 comparators (ESC-005 D3), per stratum.

    The base is the stratum's B1 set plus the comparator's scalar battery; the additions are the
    FEATURES_V1 profile features that survive the pre-outcome exclusions (J minus B3).
    """

    output: dict[str, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {}
    for stratum, sets in feature_sets.items():
        scalar = set(sets["B3"])
        profile_features = tuple(column for column in sets["J"] if column not in scalar)
        if not profile_features:
            raise AnalysisInputError(f"stratum {stratum} has no profile features for AMD-004")
        output[str(stratum)] = {
            name: (tuple(dict.fromkeys((*sets["B1"], *extra))), profile_features)
            for name, extra in COMPARATORS
        }
    return output


def _bootstrap_p_value(replicates: np.ndarray) -> float:
    """Two-sided percentile-bootstrap p-value of ``delta_tau = 0``, with the +1 correction."""

    finite = np.asarray(replicates, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return math.nan
    tail = min(int(np.count_nonzero(finite <= 0.0)), int(np.count_nonzero(finite >= 0.0)))
    return float(min(1.0, 2.0 * (tail + 1) / (finite.size + 1)))


def _delta_tau_row(
    comparator: str, stratum: str, outcome: str, model: str, result: DeltaTauResult
) -> dict[str, object]:
    return {
        "comparator": comparator,
        "stratum": stratum,
        "outcome": outcome,
        "model": model,
        "tau_base": result.tau_base,
        "tau_full": result.tau_full,
        "delta_tau": result.delta_tau,
        "ci_lower": result.lower,
        "ci_upper": result.upper,
        "standard_error": result.standard_error,
        "p_value": None,
        "q_value": None,
        "n_obs": result.n_obs,
        "n_groups": result.n_groups,
    }


def analyze_comparators(
    meta: pd.DataFrame,
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
    config: PilotAnalysisConfig,
) -> pd.DataFrame:
    """AMD-004 secondary contrasts C-2F and C-FS (ESC-005 D3); they never enter GNG-1.

    Each stratum uses the E2 estimator. The inverse-variance aggregate of the primary model
    carries a percentile-bootstrap p-value; BH runs over those comparator x outcome tests only.
    """

    sets = comparator_feature_sets(feature_sets)
    rows: list[dict[str, object]] = []
    parts: dict[tuple[str, str, str], dict[str, DeltaTauResult]] = defaultdict(dict)
    for stratum, frame in meta.groupby("stratum", sort=True, observed=True):
        for name, (base, additions) in sets[str(stratum)].items():
            for outcome in PILOT_OUTCOMES:
                for model in config.models:
                    result = incremental_delta_tau(
                        frame,
                        base,
                        additions,
                        group_col="cell_id",
                        outcome=outcome,
                        model=model,
                        n_outer_splits=config.outer_splits,
                        n_inner_splits=config.inner_splits,
                        n_bootstrap=config.n_bootstrap,
                        seed=derive_seed(
                            config.seed, "amd004-comparator", f"{name}|{stratum}|{outcome}|{model}"
                        ),
                    )
                    parts[(name, outcome, model)][str(stratum)] = result
                    rows.append(_delta_tau_row(name, str(stratum), outcome, model, result))
    if config.n_bootstrap:
        aggregates: list[dict[str, object]] = []
        for (name, outcome_name, model_name), by_stratum in parts.items():
            if len(by_stratum) < 2:
                continue
            aggregate = aggregate_inverse_variance(by_stratum)
            aggregates.append(
                {
                    "comparator": name,
                    "stratum": AGGREGATE_STRATUM,
                    "outcome": outcome_name,
                    "model": model_name,
                    "tau_base": None,
                    "tau_full": None,
                    "delta_tau": aggregate.estimate,
                    "ci_lower": aggregate.lower,
                    "ci_upper": aggregate.upper,
                    "standard_error": aggregate.standard_error,
                    # ESC-005 D3: only the primary model's aggregate carries inference.
                    "p_value": (
                        _bootstrap_p_value(aggregate.bootstrap_replicates)
                        if model_name == COMPARATOR_PRIMARY_MODEL
                        else None
                    ),
                    "q_value": None,
                    "n_obs": sum(result.n_obs for result in by_stratum.values()),
                    "n_groups": sum(result.n_groups for result in by_stratum.values()),
                }
            )
        primary = [
            index
            for index, row in enumerate(aggregates)
            if row["model"] == COMPARATOR_PRIMARY_MODEL
        ]
        if primary:
            adjusted = benjamini_hochberg(
                [cast(float, aggregates[index]["p_value"]) for index in primary]
            )
            for index, value in zip(primary, adjusted, strict=True):
                aggregates[index]["q_value"] = float(value)
        rows.extend(aggregates)
    return pd.DataFrame(rows)


def pareto_contradiction_rate(
    sharpness: Sequence[float] | np.ndarray,
    complexity: Sequence[float] | np.ndarray,
    gap: Sequence[float] | np.ndarray,
) -> tuple[float, int]:
    """Cheng et al.'s Pareto contradiction rate and its number of candidate pairs.

    A candidate pair has strictly lower sharpness and strictly lower complexity in one model;
    it is contradictory when that model nevertheless has the larger gap.
    """

    s = np.asarray(sharpness, dtype=np.float64)
    c = np.asarray(complexity, dtype=np.float64)
    g = np.asarray(gap, dtype=np.float64)
    if not s.shape == c.shape == g.shape or s.ndim != 1:
        raise ValueError("sharpness, complexity and gap must be one-dimensional and aligned")
    candidate = (s[:, None] < s[None, :]) & (c[:, None] < c[None, :])
    contradictory = candidate & (g[:, None] > g[None, :])
    count = int(np.count_nonzero(candidate))
    if count == 0:
        return math.nan, 0
    return float(np.count_nonzero(contradictory)) / count, count


def analyze_two_factor_descriptive(meta: pd.DataFrame) -> pd.DataFrame:
    """Descriptive replication of Cheng et al.'s two-factor model on the accuracy gap (D3).

    Reports the Pareto contradiction rate and the in-sample R^2 of ``gap ~ S + C`` per stratum;
    no inference is attached.
    """

    rows: list[dict[str, object]] = []
    for stratum, frame in meta.groupby("stratum", sort=True, observed=True):
        values = frame.loc[:, [FINITE_TRACE_COLUMN, FUNCTION_NORM_COLUMN, "gap_acc"]]
        values = values.apply(pd.to_numeric, errors="coerce")
        finite = values.loc[np.isfinite(values.to_numpy(dtype=np.float64)).all(axis=1)]
        sharpness = finite[FINITE_TRACE_COLUMN].to_numpy(dtype=np.float64)
        complexity = finite[FUNCTION_NORM_COLUMN].to_numpy(dtype=np.float64)
        gap = finite["gap_acc"].to_numpy(dtype=np.float64)
        rate, candidates = pareto_contradiction_rate(sharpness, complexity, gap)
        r_squared = math.nan
        coefficients = (math.nan, math.nan)
        if gap.size > 3:
            design = np.column_stack((np.ones_like(gap), sharpness, complexity))
            solution, *_ = np.linalg.lstsq(design, gap, rcond=None)
            residual = gap - design @ solution
            total = float(np.sum((gap - gap.mean()) ** 2))
            if total > 0.0:
                r_squared = 1.0 - float(residual @ residual) / total
            coefficients = (float(solution[1]), float(solution[2]))
        rows.append(
            {
                "stratum": str(stratum),
                "outcome": "gap_acc",
                "n_obs": int(gap.size),
                "pareto_contradiction_rate": rate,
                "candidate_pairs": candidates,
                "r_squared_in_sample": r_squared,
                "coef_finite_trace": coefficients[0],
                "coef_function_norm": coefficients[1],
            }
        )
    return pd.DataFrame(rows)


def _column(frame: pd.DataFrame, names: Sequence[str]) -> str | None:
    return next((name for name in names if name in frame), None)


def _assert_dev_artifact(frame: pd.DataFrame, label: str) -> None:
    for column in ("meta_scope", "scope", "split", "partition", "data_scope"):
        if column not in frame:
            continue
        markers = frame[column].dropna().astype(str).str.upper()
        if not markers.empty and not markers.isin({"DEV", "PILOT", "DEVELOPMENT"}).all():
            observed = sorted(markers.unique().tolist())
            raise AnalysisInputError(f"{label} crosses the DEV boundary via {column}: {observed}")
    for column in ("is_lockbox", "lockbox"):
        if column in frame and frame[column].fillna(False).astype(bool).any():
            raise AnalysisInputError(f"{label} contains LOCKBOX-marked rows")


def summarize_reliability(reliability: pd.DataFrame) -> ReliabilitySummary:
    """Accept summary-long or replicate-wide reliability artifacts."""

    if reliability.empty:
        raise AnalysisInputError("reliability.parquet is empty")
    _assert_dev_artifact(reliability, "reliability.parquet")
    feature_name = _column(reliability, ("feature", "feature_name"))
    icc_name = _column(reliability, ("icc", "icc_2_1", "reliability"))
    values: dict[str, float] = {}
    degenerate: set[str] = set()
    if feature_name is not None and icc_name is not None:
        stratum_name = _column(reliability, ("stratum", "architecture"))
        flags = degenerate_mask(reliability).to_numpy(dtype=bool)
        for row, flagged in zip(reliability.itertuples(index=False), flags, strict=True):
            mapping = row._asdict()
            feature = str(mapping[feature_name])
            if not feature.startswith("feature_"):
                continue
            key = feature
            if stratum_name is not None:
                key = f"{mapping[stratum_name]}::{feature}"
            if key in values:
                raise AnalysisInputError(f"duplicate reliability summary row for {key}")
            values[key] = float(mapping[icc_name])
            if flagged:
                degenerate.add(key)
    elif {"run_id", "replicate_id"}.issubset(reliability.columns):
        feature_columns = sorted(
            str(column) for column in reliability if str(column).startswith("feature_")
        )
        if not feature_columns:
            raise AnalysisInputError("replicate-wide reliability has no feature_* columns")
        strata: list[tuple[object, pd.DataFrame]]
        if "stratum" in reliability:
            strata = list(reliability.groupby("stratum", sort=True, observed=True))
        else:
            strata = [("all", reliability)]
        for stratum, frame in strata:
            for feature in feature_columns:
                matrix = frame.pivot(index="run_id", columns="replicate_id", values=feature)
                if matrix.isna().any().any():
                    raise AnalysisInputError(
                        f"reliability matrix is incomplete for {stratum}::{feature}"
                    )
                matrix_values = matrix.to_numpy(dtype=np.float64)
                key = f"{stratum}::{feature}"
                if np.allclose(matrix_values, matrix_values.flat[0], rtol=1e-12, atol=1e-14):
                    values[key] = 1.0
                    degenerate.add(key)
                else:
                    values[key] = icc_2_1(matrix).icc
    else:
        raise AnalysisInputError(
            "reliability.parquet needs summary columns feature+icc, or "
            "replicate-wide run_id+replicate_id+feature_*"
        )
    if not values:
        raise AnalysisInputError("reliability.parquet contains no FEATURES_V1 ICC estimates")
    array = np.asarray(list(values.values()), dtype=np.float64)
    if np.any(~np.isfinite(array)) or np.any((array < -1.0) | (array > 1.0)):
        raise AnalysisInputError("ICC estimates must be finite values in [-1, 1]")
    direction_name = _column(reliability, ("n_directions", "n_delta"))
    n_directions = 64
    if direction_name is not None:
        directions = pd.to_numeric(reliability[direction_name], errors="coerce")
        if directions.isna().any() or (directions <= 0).any():
            raise AnalysisInputError("reliability n_directions must be positive integers")
        n_directions = int(directions.min())
    estimated = {key: value for key, value in values.items() if key not in degenerate}
    if not estimated:
        raise AnalysisInputError("every reliability entry is degenerate; G1 is undefined")
    estimated_array = np.asarray(list(estimated.values()), dtype=np.float64)
    api_gate = apply_reliability_gate(estimated, n_directions=n_directions)
    action = api_gate.action
    median = float(np.median(estimated_array))
    proportion = float(np.mean(estimated_array >= 0.8))
    if median >= 0.9 and proportion < 0.8:
        action = "increase_directions" if n_directions < 128 else "exclude_unreliable"

    excluded: dict[str, set[str]] = defaultdict(set)
    kept: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for key, value in values.items():
        stratum_label, _, feature = key.rpartition("::")
        stratum_label = stratum_label or "all"
        if key in degenerate or value < ICC_EXCLUSION_THRESHOLD:
            excluded[stratum_label].add(feature)
        else:
            kept[stratum_label].append((feature, value))
    after_exclusion: dict[str, tuple[float, float]] = {}
    joint_after_exclusion: dict[str, float] = {}
    for stratum_label, entries in sorted(kept.items()):
        kept_values = np.asarray([value for _, value in entries], dtype=np.float64)
        after_exclusion[stratum_label] = (
            float(np.median(kept_values)),
            float(np.mean(kept_values >= 0.8)),
        )
        joint = [
            value
            for feature, value in entries
            if feature.startswith(FEATURE_GROUP_PREFIXES["joint"])
        ]
        if joint:
            joint_after_exclusion[stratum_label] = float(np.median(joint))
    return ReliabilitySummary(
        values=values,
        median_icc=median,
        proportion_at_least_0_8=proportion,
        n_directions=n_directions,
        action=action,
        literal_median_icc=float(np.median(array)),
        literal_proportion_at_least_0_8=float(np.mean(array >= 0.8)),
        degenerate=frozenset(degenerate),
        excluded={label: frozenset(features) for label, features in sorted(excluded.items())},
        after_exclusion=after_exclusion,
        joint_after_exclusion=joint_after_exclusion,
    )


def summarize_reparameterization(controls: pd.DataFrame | None) -> ReparameterizationSummary:
    """Extract top-feature family-B exact-symmetry drift from flexible control rows."""

    if controls is None or controls.empty:
        return ReparameterizationSummary(None, 0)
    _assert_dev_artifact(controls, "controls.parquet")
    drift_name = _column(
        controls,
        ("relative_drift", "feature_relative_drift", "drift_relative", "value"),
    )
    if drift_name is None:
        return ReparameterizationSummary(None, 0)
    selected = controls.copy()
    metric_name = _column(selected, ("metric", "control_metric"))
    if drift_name == "value" and metric_name is not None:
        selected = selected.loc[
            selected[metric_name].astype(str).str.lower().str.contains("drift", na=False)
        ]
    family_name = _column(selected, ("family", "perturbation_family"))
    if family_name is not None:
        selected = selected.loc[selected[family_name].astype(str).str.upper() == "B"]
    control_name = _column(selected, ("control", "control_type", "attack"))
    if control_name is not None:
        marker = selected[control_name].astype(str).str.lower()
        symmetry = marker.str.contains("symmetr|reparam|permut|rescal", regex=True, na=False)
        if symmetry.any():
            selected = selected.loc[symmetry]
    if "is_top_feature" in selected:
        top = selected["is_top_feature"].astype(bool)
        if top.any():
            selected = selected.loc[top]
    rank_name = _column(selected, ("feature_rank", "rank"))
    if rank_name is not None and "is_top_feature" not in selected:
        ranks = pd.to_numeric(selected[rank_name], errors="coerce")
        if (ranks <= 10).any():
            selected = selected.loc[ranks <= 10]
    values = pd.to_numeric(selected[drift_name], errors="coerce").to_numpy(dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return ReparameterizationSummary(None, 0)
    if np.any(values < 0.0):
        raise AnalysisInputError("relative symmetry drift cannot be negative")
    return ReparameterizationSummary(float(np.median(values)), int(values.size))


def _cost_frame(meta: pd.DataFrame, controls: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    if controls is not None and not controls.empty:
        _assert_dev_artifact(controls, "controls.parquet")
        if {"profile_seconds", "training_seconds"}.issubset(controls.columns):
            rows = controls
            if "control_type" in controls:
                rows = controls.loc[controls["control_type"].astype(str) == "profile_cost"]
            if not rows.empty and "run_id" in rows and "run_id" in meta and not meta.empty:
                # G6-piloto is measured on the analysed (canonical) population, as ESC-004 D1
                # pre-evaluated it; T17 cost rows also cover the matched-loss runs.
                population = set(meta["run_id"].astype(str))
                missing = sorted(population - set(rows["run_id"].astype(str)))
                if missing:
                    raise AnalysisInputError(
                        f"controls profile_cost rows lack analysed runs: {missing[:5]}"
                    )
                rows = rows.loc[rows["run_id"].astype(str).isin(population)]
            if not rows.empty:
                return rows.copy(), "controls profile_cost rows"
    if {"profile_seconds", "training_seconds"}.issubset(meta.columns):
        return meta.copy(), "meta profile_seconds/training_seconds"
    raise AnalysisInputError(
        "G6-piloto requires per-run profile_seconds and training_seconds "
        "(controls profile_cost rows or meta columns)"
    )


def summarize_cost(meta: pd.DataFrame, controls: pd.DataFrame | None) -> CostSummary:
    """Resolve per-run profile and training runtimes for G6-piloto (ESC-004 D1)."""

    frame, source = _cost_frame(meta, controls)
    profile = pd.to_numeric(frame["profile_seconds"], errors="coerce").to_numpy(dtype=np.float64)
    training = pd.to_numeric(frame["training_seconds"], errors="coerce").to_numpy(dtype=np.float64)
    if (
        profile.size == 0
        or not np.isfinite(profile).all()
        or not np.isfinite(training).all()
        or np.any(profile <= 0.0)
        or np.any(training <= 0.0)
    ):
        raise AnalysisInputError("G6 runtimes must be finite positive seconds for every run")
    strata = tuple(frame["stratum"].astype(str)) if "stratum" in frame else ("all",) * profile.size
    if "n_train" in frame:
        n_train = pd.to_numeric(frame["n_train"], errors="coerce")
    elif "run_id" in frame and {"run_id", "baseline_n_train"}.issubset(meta.columns):
        lookup = meta.set_index(meta["run_id"].astype(str))["baseline_n_train"]
        n_train = pd.to_numeric(frame["run_id"].astype(str).map(lookup), errors="coerce")
    elif "baseline_n_train" in frame:
        n_train = pd.to_numeric(frame["baseline_n_train"], errors="coerce")
    else:
        n_train = pd.Series(float("nan"), index=frame.index)
    if "profile_seconds_family_b" in frame:
        family_b = pd.to_numeric(frame["profile_seconds_family_b"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        family_b_source = "measured_family_b_seconds"
        if "family_b_seconds_source" in frame:
            # The cost rows declare how their family-B seconds were obtained (ESC-004 D1.1).
            declared = sorted(set(frame["family_b_seconds_source"].astype(str)))
            family_b_source = "+".join(declared)
        if not np.isfinite(family_b).all() or np.any(family_b < 0.0):
            raise AnalysisInputError("family-B profile seconds must be finite and non-negative")
    else:
        family_b = profile * FAMILY_B_ROW_FRACTION
        family_b_source = "half_of_canonical_ab_rows"
    return CostSummary(
        ratios=tuple(float(value) for value in profile / training),
        source=source,
        profile_seconds=tuple(float(value) for value in profile),
        training_seconds=tuple(float(value) for value in training),
        strata=strata,
        n_train=tuple(float(value) for value in n_train.to_numpy(dtype=np.float64)),
        family_b_seconds=tuple(float(value) for value in family_b),
        family_b_source=family_b_source,
    )


def _p2_success(p2: pd.DataFrame, *, variant: str = "named", min_abs_rho: float = 0.0) -> bool:
    """G3 route 2: SI or PD passes |rho|/FDR in every stratum without sign reversal."""

    selected = p2.loc[p2["variant"] == variant] if "variant" in p2 else p2
    n_strata = selected["stratum"].nunique()
    for _, frame in selected.groupby(["feature_kind", "outcome"], sort=True, observed=True):
        passing = frame.loc[
            frame["passes_effect_and_fdr"].astype(bool)
            & (pd.to_numeric(frame["rho"], errors="coerce").abs() >= min_abs_rho)
        ]
        if n_strata < 2 or passing["stratum"].nunique() < n_strata:
            continue
        signs = np.sign(passing["rho"].to_numpy(dtype=np.float64))
        if len(set(signs.tolist())) == 1:
            return True
    return False


def _p2_passing_groups(p2: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    selected = p2.loc[p2["variant"] == "named"] if "variant" in p2 else p2
    n_strata = selected["stratum"].nunique()
    groups: list[tuple[str, str, pd.DataFrame]] = []
    for (kind, outcome), frame in selected.groupby(
        ["feature_kind", "outcome"], sort=True, observed=True
    ):
        passing = frame.loc[frame["passes_effect_and_fdr"].astype(bool)]
        signs = set(np.sign(passing["rho"].to_numpy(dtype=np.float64)).tolist())
        if n_strata >= 2 and passing["stratum"].nunique() == n_strata and len(signs) == 1:
            groups.append((str(kind), str(outcome), passing))
    return groups


def _m_to_j_rows(chain: pd.DataFrame, *, aggregate: bool) -> pd.DataFrame:
    rows = chain.loc[
        (chain["outcome"] == "gap_acc")
        & (chain["model"] == "ridge")
        & (chain["transition"] == "M->J")
    ]
    mask = rows["stratum"] == AGGREGATE_STRATUM
    return rows.loc[mask if aggregate else ~mask].copy()


def assess_g3(chain: pd.DataFrame, p2: pd.DataFrame) -> G3Assessment:
    """ESC-004 D7.2 and its 10 % margin (D7.4); also the original literal reading."""

    strata_rows = _m_to_j_rows(chain, aggregate=False)
    if strata_rows["stratum"].nunique() < 2:
        raise AnalysisInputError("G3 requires M->J estimates for both pilot architectures")
    delta = pd.to_numeric(strata_rows["delta_tau"], errors="coerce")
    lower = pd.to_numeric(strata_rows["ci_lower"], errors="coerce")
    strong = (delta >= G3_MIN_DELTA_TAU) & (lower > 0.0)
    strong_margin = (delta >= G3_MIN_DELTA_TAU * (1.0 + GATE_MARGIN)) & (lower > 0.0)
    nonnegative = delta >= 0.0
    route_1a = bool(strong.any() and nonnegative.all())
    margin_1a = bool(strong_margin.any() and nonnegative.all())

    aggregate = _m_to_j_rows(chain, aggregate=True)
    route_1b: bool | None = None
    margin_1b = False
    aggregate_delta = aggregate_lower = aggregate_upper = None
    if not aggregate.empty:
        aggregate_delta = float(aggregate["delta_tau"].iloc[0])
        aggregate_lower = float(aggregate["ci_lower"].iloc[0])
        aggregate_upper = float(aggregate["ci_upper"].iloc[0])
        route_1b = aggregate_delta >= G3_MIN_DELTA_TAU and aggregate_lower > 0.0
        margin_1b = (
            aggregate_delta >= G3_MIN_DELTA_TAU * (1.0 + GATE_MARGIN) and aggregate_lower > 0.0
        )
    route_2 = _p2_success(p2, variant="named")
    margin_2 = _p2_success(p2, variant="named", min_abs_rho=P2_MIN_ABS_RHO * (1.0 + GATE_MARGIN))
    literal_p2 = (
        _p2_success(p2, variant="original_constants")
        if "variant" in p2 and (p2["variant"] == "original_constants").any()
        else False
    )
    literal_passed = route_1a or literal_p2
    return G3Assessment(
        route_1a=route_1a,
        route_1b=route_1b,
        route_2=route_2,
        strong_strata=tuple(sorted(strata_rows.loc[strong, "stratum"].astype(str))),
        margin_1a=margin_1a,
        margin_1b=margin_1b,
        margin_2=margin_2,
        aggregate_delta_tau=aggregate_delta,
        aggregate_lower=aggregate_lower,
        aggregate_upper=aggregate_upper,
        literal_passed=literal_passed,
        literal_value=(
            f"strong strata={int(strong.sum())}; all nonnegative={bool(nonnegative.all())}; "
            f"P2 with original constants={literal_p2}"
        ),
    )


def _feature_sigma(column: str) -> float | None:
    parts = column.split("__")
    if len(parts) < 4 or parts[1] != "b" or not parts[2].startswith("sigma_"):
        return None
    token = parts[2].removeprefix("sigma_").replace("m", "-").replace("p", ".")
    try:
        return float(token)
    except ValueError:
        return None


def pre_knee_feature_sets(
    sets: Mapping[str, tuple[str, ...]], constants: StratumConstants
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """M and J restricted to family-B features at pre-knee scales (ESC-004 D7.3, D4.2).

    Grid-spanning multiscale summaries and family-A features are not localizable at a family-B
    scale and are left out; the named stratum features enter J when sigma_mid is pre-knee.
    """

    pre_knee = set(constants.pre_knee_sigmas)

    def localized(columns: Sequence[str]) -> tuple[str, ...]:
        kept: list[str] = []
        for column in columns:
            if not column.startswith("feature_"):
                kept.append(column)
                continue
            if not column.startswith(("feature_marginal__", "feature_joint__")):
                continue
            if column.startswith(f"feature_joint__b__{STRATUM_FEATURE_TOKEN}__"):
                if constants.sigma_mid in pre_knee:
                    kept.append(column)
                continue
            sigma = _feature_sigma(column)
            if sigma is not None and sigma in pre_knee:
                kept.append(column)
        return tuple(kept)

    base = localized(sets["M"])
    full = localized(sets["J"])
    return base, full


def assess_g5(
    meta: pd.DataFrame,
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
    constants: Mapping[str, StratumConstants],
    chain: pd.DataFrame,
    m_to_j: Mapping[tuple[str, str, str], DeltaTauResult],
    p2: pd.DataFrame,
    g3: G3Assessment,
    config: PilotAnalysisConfig,
) -> G5Assessment:
    """ESC-004 D7.3: evaluated only when G3 passes; N/A otherwise."""

    columns = [
        "route",
        "stratum",
        "delta_tau_full",
        "delta_tau_pre_knee",
        "ratio",
        "abs_rho",
        "passed",
        "margin_ok",
    ]
    if not g3.passed:
        return G5Assessment(None, None, "N/A (G3 does not pass)", pd.DataFrame(columns=columns))
    rows: list[dict[str, object]] = []
    pre_results: dict[str, DeltaTauResult] = {}
    needed = set(g3.strong_strata) if g3.route_1a else set()
    if g3.route_1b is True:
        needed |= {str(stratum) for stratum in meta["stratum"].unique()}
    strata_order = sorted(str(stratum) for stratum in meta["stratum"].unique())
    for stratum in sorted(needed):
        frame = meta.loc[meta["stratum"].astype(str) == stratum]
        base, full = pre_knee_feature_sets(feature_sets[stratum], constants[stratum])
        additions = [column for column in full if column not in base]
        pre_results[stratum] = incremental_delta_tau(
            frame,
            base,
            additions,
            group_col="cell_id",
            outcome="gap_acc",
            model="ridge",
            n_outer_splits=config.outer_splits,
            n_inner_splits=config.inner_splits,
            n_bootstrap=config.n_bootstrap,
            seed=_chain_seed(config, strata_order.index(stratum), "gap_acc", "ridge"),
        )
    threshold = G5_MIN_RATIO
    if g3.route_1a:
        for stratum in g3.strong_strata:
            full_delta = m_to_j[(stratum, "gap_acc", "ridge")].delta_tau
            pre_delta = pre_results[stratum].delta_tau
            ratio = pre_delta / full_delta if full_delta > 0.0 else float("nan")
            rows.append(
                {
                    "route": "1a",
                    "stratum": stratum,
                    "delta_tau_full": full_delta,
                    "delta_tau_pre_knee": pre_delta,
                    "ratio": ratio,
                    "abs_rho": None,
                    "passed": bool(math.isfinite(ratio) and ratio >= threshold),
                    "margin_ok": bool(
                        math.isfinite(ratio) and ratio >= threshold * (1.0 + GATE_MARGIN)
                    ),
                }
            )
    if g3.route_1b is True and g3.aggregate_delta_tau is not None:
        aggregate = aggregate_inverse_variance(pre_results)
        ratio = (
            aggregate.estimate / g3.aggregate_delta_tau
            if g3.aggregate_delta_tau > 0.0
            else float("nan")
        )
        rows.append(
            {
                "route": "1b",
                "stratum": AGGREGATE_STRATUM,
                "delta_tau_full": g3.aggregate_delta_tau,
                "delta_tau_pre_knee": aggregate.estimate,
                "ratio": ratio,
                "abs_rho": None,
                "passed": bool(math.isfinite(ratio) and ratio >= threshold),
                "margin_ok": bool(
                    math.isfinite(ratio) and ratio >= threshold * (1.0 + GATE_MARGIN)
                ),
            }
        )
    if g3.route_2:
        for kind, outcome, passing in _p2_passing_groups(p2):
            abs_rho = float(pd.to_numeric(passing["rho"], errors="coerce").abs().min())
            pre_knee = all(
                constants[str(stratum)].sigma_mid in constants[str(stratum)].pre_knee_sigmas
                for stratum in passing["stratum"]
            )
            rows.append(
                {
                    "route": "2",
                    "stratum": f"{kind}|{outcome}",
                    "delta_tau_full": None,
                    "delta_tau_pre_knee": None,
                    "ratio": None,
                    "abs_rho": abs_rho,
                    "passed": bool(pre_knee and abs_rho >= P2_MIN_ABS_RHO),
                    "margin_ok": bool(pre_knee and abs_rho >= P2_MIN_ABS_RHO * (1.0 + GATE_MARGIN)),
                }
            )
    table = pd.DataFrame(rows, columns=columns)
    passed = bool(table["passed"].astype(bool).any()) if not table.empty else False
    margin_ok = bool(table["margin_ok"].astype(bool).any()) if not table.empty else False
    detail = "; ".join(
        f"route {row.route} {row.stratum}: "
        + (
            f"pre-knee/full={float(row.ratio):.3f}"
            if row.ratio is not None and not pd.isna(row.ratio)
            else f"|rho|={float(row.abs_rho):.3f}"
            if row.abs_rho is not None and not pd.isna(row.abs_rho)
            else "n/a"
        )
        for row in table.itertuples(index=False)
    )
    return G5Assessment(passed, margin_ok, detail or "no localizable route", table)


def evaluate_gates(
    *,
    g3: G3Assessment,
    g5: G5Assessment,
    scale_signal: pd.DataFrame,
    scale_redundancy: pd.DataFrame,
    reliability: ReliabilitySummary,
    reparameterization: ReparameterizationSummary,
    cost: CostSummary,
    power: PowerReportEvidence,
) -> tuple[tuple[GateEvaluation, ...], str, str]:
    """Apply ESC-004 D1/D2/D6/D7 gates and the D7 mapping; report literal readings too.

    Order (D7.1): G1 -> (HOLD-RELIABILITY-128 / STOP-TECNICO) -> G6-piloto -> G3 ->
    {GO | PIVOT-NEG | HOLD}. The recommendation is not authoritative: GNG-1 is decided by
    scientific control with the report in hand.
    """

    def pooled(feature_filter: str) -> pd.DataFrame:
        return scale_redundancy.loc[
            (scale_redundancy["feature_filter"] == feature_filter)
            & (scale_redundancy["scope"] == "pooled")
        ]

    joint = pooled("joint_nondegenerate")
    nonredundant = int(joint["nonredundant"].astype(bool).sum())
    g2 = nonredundant >= G2_MIN_PAIRS
    g2_margin = (
        int((joint["median_abs_rho"] < G2_MAX_MEDIAN_RHO * (1.0 - GATE_MARGIN)).sum())
        >= G2_MIN_PAIRS
    )
    literal = pooled("all_literal")
    literal_pairs = int(literal["nonredundant"].astype(bool).sum())

    literal_signal = scale_signal.loc[
        ~scale_signal["nominal_destruction_anchor"].astype(bool), "rho"
    ].abs()
    literal_peak = float(literal_signal.max()) if literal_signal.notna().any() else float("nan")

    drift = reparameterization.median_relative_drift
    g4_margin = None if drift is None else drift <= G4_MAX_DRIFT * (1.0 - GATE_MARGIN)
    family_b = ", ".join(
        f"{stratum}={value:.3f}" for stratum, value in cost.family_b_aggregate_by_stratum.items()
    )

    gates = (
        GateEvaluation(
            "G1",
            reliability.passed,
            f"non-degenerate median ICC={reliability.median_icc:.3f}; "
            f"proportion ICC>=0.8={reliability.proportion_at_least_0_8:.3f}; "
            f"n_delta={reliability.n_directions}",
            "median ICC >= 0.90 and >= 80% of non-degenerate features >= 0.80 (D6.3)",
            literal_value=(
                f"median={reliability.literal_median_icc:.3f}; "
                f"proportion={reliability.literal_proportion_at_least_0_8:.3f}"
            ),
            literal_passed=(
                reliability.literal_median_icc >= 0.9
                and reliability.literal_proportion_at_least_0_8 >= 0.8
            ),
        ),
        GateEvaluation(
            "G2",
            g2,
            f"pooled non-redundant joint pairs={nonredundant}/{len(joint)}",
            "at least 2 ordinary family-B scale pairs whose non-degenerate joint features have "
            "median |rho| < 0.70 (D2)",
            margin_ok=g2_margin,
            literal_value=f"pairs={literal_pairs}/{len(literal)} (all features, anchors 0.5/1.0)",
            literal_passed=literal_pairs >= G2_MIN_PAIRS,
        ),
        GateEvaluation(
            "G3",
            g3.passed,
            f"routes={','.join(g3.routes) or 'none'}; strong strata="
            f"{','.join(g3.strong_strata) or 'none'}; IV aggregate="
            + (
                "n/a"
                if g3.aggregate_delta_tau is None
                else f"{g3.aggregate_delta_tau:.3f} "
                f"[{g3.aggregate_lower:.3f}, {g3.aggregate_upper:.3f}]"
            ),
            "1a: Delta tau(M->J)>=0.05 with CI95>0 in >=1 stratum and >=0 in the other; "
            "1b: IV aggregate >=0.05 with CI95>0; 2: named SI or PD |rho|>=0.15, q<0.05 in "
            "both strata without sign reversal (D7.2)",
            margin_ok=g3.margin_ok,
            literal_value=g3.literal_value,
            literal_passed=g3.literal_passed,
        ),
        GateEvaluation(
            "G4",
            reparameterization.passed,
            "n=0; median family-B top-feature drift=n/a"
            if drift is None
            else (
                f"n={reparameterization.n_observations}; median family-B top-feature drift="
                f"{drift:.3f}"
            ),
            "median relative drift of top family-B features <= 0.20 under exact symmetries",
            margin_ok=g4_margin,
            literal_value="same statistic",
            literal_passed=reparameterization.passed,
        ),
        GateEvaluation(
            "G5",
            g5.passed,
            g5.value,
            "only if G3 passes: pre-knee Delta tau(M->J) >= 50% of the full-grid value in the "
            "stratum that passed G3 (route 2: named feature keeps |rho|>=0.15 pre-knee) (D7.3)",
            margin_ok=g5.margin_ok,
            literal_value=f"max non-anchor |rho| of 48 tests={literal_peak:.3f}",
            literal_passed=math.isfinite(literal_peak) and literal_peak >= P2_MIN_ABS_RHO,
        ),
        GateEvaluation(
            "G6",
            cost.passed,
            f"max A+B profile={cost.absolute_max_seconds:.1f}s; family-B aggregate: {family_b}",
            "A+B profile <= 180 s for every model and family-B sum(profile)/sum(training) "
            "<= 0.30 per stratum (D1.1)",
            literal_value=(
                f"median={cost.median_ratio:.3f}; p90={cost.p90_ratio:.3f}; "
                f"max={cost.maximum_ratio:.3f}; >0.30={cost.fraction_above_literal:.1%}"
            ),
            literal_passed=cost.literal_passed,
        ),
    )

    by_name = {gate.gate: gate for gate in gates}
    supporting = [by_name[name] for name in ("G2", "G4", "G5") if by_name[name].passed is True]
    if not reliability.passed and reliability.n_directions < 128:
        recommendation = "HOLD-RELIABILITY-128"
        reason = "G1 is not met at n_delta<128; the frozen escalation is a reliability-only rerun"
    elif not reliability.passed:
        recommendation = "STOP-TECNICO"
        reason = "G1 remains below threshold after n_delta=128"
    elif not cost.passed:
        recommendation = "HOLD-COST"
        reason = (
            "mandatory gate G6-piloto fails; scientific control must decide any scope or "
            "estimator change"
        )
    elif g3.passed:
        if not supporting:
            recommendation = "HOLD"
            reason = "G3 passes but none of G2/G4/G5 passes"
        elif g3.margin_ok and any(gate.margin_ok is True for gate in supporting):
            recommendation = "GO"
            reason = (
                f"G1, G6-piloto and G3 (routes {','.join(g3.routes)}) pass with "
                f"{', '.join(gate.gate for gate in supporting)} and a >=10% margin"
            )
        else:
            recommendation = "HOLD"
            reason = "GO conditions hold but the relative margin is below 10% (D7.4)"
    elif (
        g3.aggregate_upper is not None
        and g3.aggregate_upper < G3_MIN_DELTA_TAU
        and power.adequate_for_pivot is True
    ):
        recommendation = "PIVOT-NEG"
        reason = (
            "G1/G6-piloto pass, G3 fails, the IV aggregate CI95 upper bound is below 0.05 and "
            "FINAL T15 power at Delta tau=0.10, N=192 is >= 0.80 (D7.5)"
        )
    else:
        recommendation = "HOLD"
        reason = "the formal GO/PIVOT-NEG conditions are not met (D7.6)"
    return gates, recommendation, reason


def analyze_pilot_frame(
    meta: pd.DataFrame,
    reliability_frame: pd.DataFrame,
    controls: pd.DataFrame | None,
    *,
    feature_spec: FeatureSpecV1,
    power: PowerReportEvidence,
    config: PilotAnalysisConfig | None = None,
    feature_exclusions: Mapping[str, Collection[str]] | None = None,
) -> PilotAnalysisResult:
    """Run T18 on synthetic or persisted DEV-only pilot inputs."""

    resolved = config or PilotAnalysisConfig()
    validated_all = validate_pilot_meta(meta)
    counts = {
        str(role): int(count)
        for role, count in validated_all["analysis_population_role"].value_counts().items()
    }
    validated = validated_all.loc[
        validated_all["analysis_population_role"] == "canonical"
    ].reset_index(drop=True)
    if validated.empty:
        raise AnalysisInputError("pilot meta contains no canonical 64-cell x 3-seed population")
    if validated["stratum"].nunique() < 2:
        raise AnalysisInputError("canonical pilot population lacks an architecture stratum")
    strata = sorted(str(stratum) for stratum in validated["stratum"].unique())
    try:
        constants = {stratum: feature_spec.stratum_constants(stratum) for stratum in strata}
    except ValueError as error:
        raise AnalysisInputError(str(error)) from error
    reliability = summarize_reliability(reliability_frame)
    if feature_exclusions is not None:
        provided = {
            str(stratum): frozenset(features) for stratum, features in feature_exclusions.items()
        }
        derived = dict(reliability.excluded.items())
        if {k: v for k, v in provided.items() if v} != {k: v for k, v in derived.items() if v}:
            raise AnalysisInputError(
                "pilot_feature_exclusions.json does not match the reliability table (ESC-004 D6)"
            )
    sets = {
        stratum: build_feature_sets(
            validated.loc[validated["stratum"].astype(str) == stratum],
            reliability.excluded.get(stratum, frozenset()),
        )
        for stratum in strata
    }
    degenerate: dict[str, set[str]] = defaultdict(set)
    for key in reliability.degenerate:
        stratum_label, _, feature = key.rpartition("::")
        degenerate[stratum_label].add(feature)
    reparameterization = summarize_reparameterization(controls)
    cost = summarize_cost(validated, controls)
    chain, m_to_j = analyze_chain_detailed(validated, sets, resolved)
    comparators = analyze_comparators(validated, sets, resolved)
    two_factor = analyze_two_factor_descriptive(validated)
    p2 = analyze_p2(validated, feature_spec, reliability, resolved)
    p3 = analyze_p3(validated, feature_spec, sets, resolved)
    scale_signal = analyze_scale_signal(
        validated,
        feature_spec,
        {stratum: value.destruction_sigmas for stratum, value in constants.items()},
    )
    scale_redundancy = analyze_scale_redundancy_tables(
        validated,
        ordinary_sigmas={stratum: value.ordinary_sigmas for stratum, value in constants.items()},
        degenerate=degenerate,
    )
    g3 = assess_g3(chain, p2)
    g5 = assess_g5(validated, sets, constants, chain, m_to_j, p2, g3, resolved)
    gates, recommendation, reason = evaluate_gates(
        g3=g3,
        g5=g5,
        scale_signal=scale_signal,
        scale_redundancy=scale_redundancy,
        reliability=reliability,
        reparameterization=reparameterization,
        cost=cost,
        power=power,
    )
    return PilotAnalysisResult(
        meta=validated,
        feature_sets=sets,
        chain=chain,
        p2=p2,
        p3=p3,
        scale_signal=scale_signal,
        scale_redundancy=scale_redundancy,
        reliability=reliability,
        reparameterization=reparameterization,
        cost=cost,
        controls=controls,
        population_counts=counts,
        gates=gates,
        recommendation=recommendation,
        recommendation_reason=reason,
        strata_constants=constants,
        g3=g3,
        g5=g5,
        comparators=comparators,
        two_factor=two_factor,
    )


def persist_analysis_tables(
    result: PilotAnalysisResult,
    directory: str | Path,
    *,
    lineage: Mapping[str, str],
) -> dict[str, Path]:
    """Write the auditable T18 tables as Parquet with lineage columns (DEV only)."""

    destination = Path(directory)
    if "lockbox" in {part.lower() for part in destination.parts}:
        raise AnalysisInputError("analysis tables cannot be written under LOCKBOX")
    gates = pd.DataFrame(
        [
            {
                "gate": gate.gate,
                "status": gate.status,
                "value": gate.value,
                "criterion": gate.criterion,
                "margin_ok": gate.margin_ok,
                "literal_value": gate.literal_value,
                "literal_status": gate.literal_status,
                "recommendation": result.recommendation,
            }
            for gate in result.gates
        ]
    )
    cost = result.cost.literal_table()
    tables = {
        "chain": result.chain,
        "p2": result.p2,
        "p3": result.p3,
        "scale_signal": result.scale_signal,
        "scale_redundancy": result.scale_redundancy,
        "gates": gates,
        "cost": cost,
        "g5": result.g5.rows if result.g5 is not None else pd.DataFrame(),
        "comparators": result.comparators,
        "two_factor": result.two_factor,
    }
    destination.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, frame in tables.items():
        table = frame.copy()
        for column, value in sorted(lineage.items()):
            table[f"lineage_{column}"] = str(value)
        table["analysis_scope"] = "DEV"
        path = destination / f"{name}.parquet"
        temporary = path.with_name(f".{path.name}.tmp")
        table.to_parquet(temporary, index=False)
        temporary.replace(path)
        written[name] = path
    return written


def _format_float(value: object) -> str:
    if value is None or bool(pd.isna(value)):
        return "n/a"
    return f"{float(str(value)):.3f}"


def _frame_markdown(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    rows = [header, separator]
    for record in frame.loc[:, list(columns)].itertuples(index=False, name=None):
        rendered = []
        for value in record:
            if isinstance(value, (float, np.floating)):
                rendered.append(_format_float(value))
            else:
                rendered.append(str(value).replace("|", "\\|").replace("\n", " "))
        rows.append("| " + " | ".join(rendered) + " |")
    return "\n".join(rows)


def _controls_markdown(controls: pd.DataFrame | None) -> str:
    if controls is None or controls.empty:
        return "No machine-readable T17 control rows were available."
    preferred = (
        "control_type",
        "control",
        "attack",
        "metric",
        "family",
        "feature",
        "is_top_feature",
        "relative_drift",
        "delta_tau",
        "estimate",
        "value",
        "ci_lower",
        "ci_upper",
    )
    columns = tuple(column for column in preferred if column in controls)
    if not columns:
        columns = tuple(str(column) for column in controls.columns[:10])
    return _frame_markdown(controls, columns)


def _reliability_lines(
    reliability: ReliabilitySummary,
    feature_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
) -> str:
    """ESC-004 D6.3: G1 on non-degenerate features, its literal value and the exclusions."""

    lines = [
        f"- G1 (non-degenerate, before ICC exclusion): median={reliability.median_icc:.3f}; "
        f"proportion>=0.8={reliability.proportion_at_least_0_8:.3f}.",
        f"- G1 literal (all entries, constants as ICC=1): "
        f"median={reliability.literal_median_icc:.3f}; "
        f"proportion>=0.8={reliability.literal_proportion_at_least_0_8:.3f}.",
    ]
    for stratum in sorted(set(reliability.excluded) | set(reliability.after_exclusion)):
        degenerate = sum(key.startswith(f"{stratum}::") for key in reliability.degenerate)
        excluded = reliability.excluded_count(stratum)
        median, proportion = reliability.after_exclusion.get(stratum, (float("nan"), float("nan")))
        joint = reliability.joint_after_exclusion.get(stratum, float("nan"))
        sets = feature_sets.get(stratum, {})
        sizes = f"; |M|={len(sets.get('M', ()))}, |J|={len(sets.get('J', ()))}" if sets else ""
        lines.append(
            f"- {stratum}: excluded={excluded} (degenerate={degenerate}, "
            f"ICC<{ICC_EXCLUSION_THRESHOLD:.2f}={excluded - degenerate}); after exclusion "
            f"median={median:.3f}, proportion>=0.8={proportion:.3f}; "
            f"G1 joint block={joint:.3f}{sizes}."
        )
    return "\n".join(lines)


def render_gng1_report(
    result: PilotAnalysisResult,
    power: PowerReportEvidence,
    *,
    meta_path: str | Path,
) -> str:
    """Render all preregistered T18 endpoints and controls without omission."""

    gate_rows = pd.DataFrame(
        [
            {
                "Gate": gate.gate,
                "Status": gate.status,
                "Numeric evaluation": gate.value,
                "Criterion (ESC-004)": gate.criterion,
                "Margin >=10%": "n/a" if gate.margin_ok is None else str(gate.margin_ok),
                "Literal definition": gate.literal_value,
                "Literal status": gate.literal_status,
            }
            for gate in result.gates
        ]
    )
    chain = result.chain.copy()
    for column in ("tau_base", "tau_full", "delta_tau", "ci_lower", "ci_upper"):
        chain[column] = chain[column].map(_format_float)
    p2 = result.p2.copy()
    for column in (
        "rho",
        "feature_reliability",
        "rho_attenuation_corrected",
        "rho_simex",
        "pvalue",
        "asymptotic_pvalue",
        "qvalue",
        "ci_lower",
        "ci_upper",
    ):
        p2[column] = p2[column].map(_format_float)
    p3 = result.p3.copy()
    for column in (
        "tau_single_scale",
        "tau_full_grid",
        "delta_tau",
        "ci_lower",
        "ci_upper",
    ):
        p3[column] = p3[column].map(_format_float)
    permutation_counts = sorted(set(result.p2["n_permutations"].to_numpy(dtype=np.int64).tolist()))
    permutation_description = ", ".join(str(value) for value in permutation_counts)
    scale_signal = result.scale_signal.copy()
    for column in ("rho", "qvalue_exploratory"):
        scale_signal[column] = scale_signal[column].map(_format_float)
    redundancy = result.scale_redundancy.copy()
    redundancy["median_abs_rho"] = redundancy["median_abs_rho"].map(_format_float)
    power_value = "n/a" if power.pilot_power_at_mde is None else f"{power.pilot_power_at_mde:.3f}"
    controls_note = (
        "No machine-readable controls artifact was available; G4 is NOT AVAILABLE."
        if result.controls is None or result.controls.empty
        else f"Loaded {len(result.controls)} machine-readable control rows."
    )
    stages = " -> ".join(next(iter(result.feature_sets.values()), {}))
    reliability_lines = _reliability_lines(result.reliability, result.feature_sets)
    lineage = (
        f"- Assembled meta: `{Path(meta_path)}`; canonical rows={len(result.meta)}; "
        f"all-role rows={sum(result.population_counts.values())}; "
        f"cells={result.meta['cell_id'].nunique()}; "
        f"strata={result.meta['stratum'].nunique()}."
    )
    population = ", ".join(
        f"{role}={count}" for role, count in sorted(result.population_counts.items())
    )
    gate_table = _frame_markdown(
        gate_rows,
        (
            "Gate",
            "Status",
            "Numeric evaluation",
            "Criterion (ESC-004)",
            "Margin >=10%",
            "Literal definition",
            "Literal status",
        ),
    )
    constants_lines = "\n".join(
        f"- {stratum}: sigma_mid={value.sigma_mid:g}; tau_d={value.tau_d:.6g}; "
        f"destruction anchors={list(value.destruction_sigmas) or 'none'}; "
        f"knee sigma*={value.knee_sigma:g}; pre-knee={list(value.pre_knee_sigmas)}."
        for stratum, value in sorted(result.strata_constants.items())
    )
    cost = result.cost
    cost_table = _frame_markdown(
        cost.literal_table(),
        ("stratum", "n_train", "n", "median", "p90", "max", "fraction_above_0_30"),
    )
    projection = "; ".join(
        f"{stratum}: {hours:.1f} h" for stratum, hours in cost.p2_projection_hours().items()
    )
    family_b = ", ".join(
        f"{stratum}={value:.3f}" for stratum, value in cost.family_b_aggregate_by_stratum.items()
    )
    g5_table = (
        _frame_markdown(
            result.g5.rows,
            (
                "route",
                "stratum",
                "delta_tau_full",
                "delta_tau_pre_knee",
                "ratio",
                "abs_rho",
                "passed",
                "margin_ok",
            ),
        )
        if result.g5 is not None and not result.g5.rows.empty
        else "G5 is N/A: it is evaluated only when G3 passes (ESC-004 D7.3)."
    )
    chain_table = _frame_markdown(
        chain,
        (
            "stratum",
            "outcome",
            "model",
            "transition",
            "tau_base",
            "tau_full",
            "delta_tau",
            "ci_lower",
            "ci_upper",
            "n_obs",
            "n_groups",
        ),
    )
    comparator_table = (
        _frame_markdown(
            result.comparators,
            (
                "comparator",
                "stratum",
                "outcome",
                "model",
                "tau_base",
                "tau_full",
                "delta_tau",
                "ci_lower",
                "ci_upper",
                "p_value",
                "q_value",
                "n_obs",
            ),
        )
        if not result.comparators.empty
        else "No comparator rows."
    )
    two_factor_table = (
        _frame_markdown(
            result.two_factor,
            (
                "stratum",
                "outcome",
                "n_obs",
                "pareto_contradiction_rate",
                "candidate_pairs",
                "r_squared_in_sample",
                "coef_finite_trace",
                "coef_function_norm",
            ),
        )
        if not result.two_factor.empty
        else "No two-factor rows."
    )
    p2_table = _frame_markdown(
        p2,
        (
            "variant",
            "stratum",
            "feature_kind",
            "outcome",
            "status",
            "n_unsupported",
            "rho",
            "feature_reliability",
            "rho_attenuation_corrected",
            "rho_simex",
            "pvalue",
            "qvalue",
            "n_permutations",
            "permutation_seed",
            "ci_lower",
            "ci_upper",
            "n_obs",
            "passes_effect_and_fdr",
        ),
    )
    p3_table = _frame_markdown(
        p3,
        (
            "stratum",
            "outcome",
            "model",
            "family",
            "tau_single_scale",
            "tau_full_grid",
            "delta_tau",
            "ci_lower",
            "ci_upper",
            "selected_sigma_counts",
            "n_obs",
            "n_groups",
            "passes_effect_and_ci",
        ),
    )
    scale_table = _frame_markdown(
        scale_signal,
        (
            "stratum",
            "sigma",
            "destruction_anchor",
            "nominal_destruction_anchor",
            "feature_kind",
            "outcome",
            "rho",
            "qvalue_exploratory",
            "n_obs",
        ),
    )
    redundancy_table = _frame_markdown(
        redundancy,
        (
            "feature_filter",
            "scope",
            "sigma_left",
            "sigma_right",
            "median_abs_rho",
            "n_homologous_correlations",
            "nonredundant",
        ),
    )
    controls_table = _controls_markdown(result.controls)
    return f"""# GNG-1 pilot report (T18)

Status: **DEV-only pilot analysis**. No LOCKBOX population is present or read.
The recommendation below is advisory; **scientific control retains the GO/PIVOT/STOP decision**.

## Preregistration ordering and lineage

- T15 power report: `{power.path}`.
- Containing ancestor commit: `{power.commit_sha}`.
- Simulated power at N=192 and Delta tau=0.05: {power_value}.
{lineage}
- Predictor chain: {stages}.
- Population roles: {population}. Only `canonical` runs enter E1/E2; matched-loss
  runs remain a negative-control subpopulation.

## Numerical GNG-1 gates

{gate_table}

Mapping (ESC-004 D7): G1 -> (HOLD-RELIABILITY-128 / STOP-TECNICO) -> G6-piloto -> G3 ->
{{GO | PIVOT-NEG | HOLD}}. GO := G1 and G6-piloto and G3 and at least one of G2/G4/G5, with a
relative margin of at least 10% in G3 and in the supporting optional gate. PIVOT-NEG := G1 and
G6-piloto, G3 fails, the IV-aggregate CI95 upper bound of Delta tau(M->J) is below 0.05 and FINAL
T15 power at Delta tau=0.10, N=192 is at least 0.80 (here: {power.power_at_0_10_n192}). The
"Literal" columns give each gate under its original section-12 definition (D7.7).

## Stratum constants fixed by rule (ESC-004 D3/D4)

{constants_lines}

## Cost (G6-piloto, ESC-004 D1)

- Absolute A+B profile cost: max {cost.absolute_max_seconds:.1f} s over {len(cost.ratios)} models
  (limit 180 s). Source: {cost.source}.
- Family-B aggregate sum(profile_B)/sum(training) by stratum: {family_b} (limit 0.30;
  family-B time: {cost.family_b_source}).
- Literal per-model A+B ratio (reported, not blocking): median {cost.median_ratio:.3f},
  p90 {cost.p90_ratio:.3f}, max {cost.maximum_ratio:.3f}, fraction >0.30
  {cost.fraction_above_literal:.1%}.
- P2 projection: {P2_PROFILE_COUNT} A+B profiles at each pilot stratum's median cost: {projection}
  (RESEARCH_PLAN section 6, tier 2: ~60 GPU-h of profiles and ~75 GPU-h of training for 640
  runs; P2 architectures differ from the pilot's).

{cost_table}

## G5 localization (pre-knee, ESC-004 D7.3)

{g5_table}

## Advisory recommendation

**{result.recommendation}** — {result.recommendation_reason}.

This is not the scientific-control decision and does not unlock P2 by itself.

## Complete B0->B1->B2->B3->M->J chain

Ridge is primary; GBM (depth <=3) is the preregistered sensitivity model.

{chain_table}

## AMD-004 secondary comparators (ESC-005 D3)

Each comparator's base is B1 plus a scalar battery: `C-2F` adds the two-factor pair of
Cheng et al. (function norm on the probe and adaptive finite-scale trace at sigma=0.5);
`C-FS` adds the scalar functional stability baselines at sigma_mid (JSD, KL, top-1
disagreement, centred-logit L2). The full model adds every FEATURES_V1 profile feature that
survives the pre-outcome exclusions. These contrasts are secondary: they do not enter GNG-1
or P1-P3. The q-values apply BH to the aggregate primary-model rows only.

{comparator_table}

### Two-factor model of Cheng et al. (descriptive, accuracy gap)

Pareto contradiction rate and in-sample R^2 of `gap ~ finite trace + function norm`;
no inference is attached.

{two_factor_table}

## P2: named SI/PD (quantile form at sigma_mid) and D3.3 sensitivities

Each confirmatory p-value uses {permutation_description} whole-cell signature permutations within
stratum, preserving repeated-seed blocks. BH correction is applied to the four
SI/PD x gap/ECE combinations separately within each stratum and variant. `named` drives
G3 route 2; `original_constants` (sigma=0.03, epsilon 0.1/0.05, tau 0.01) and
`threshold_sensitivity` (pooled epsilon/tau; runs without support are dropped and counted)
are sensitivity readings. `degenerate` marks a feature with no variance in the stratum.
Attenuation-corrected and SIMEX coefficients are sensitivity estimates; gate
decisions use the observed preregistered rho and q-values.

{p2_table}

## Provisional P3 multiscale comparison

The full frozen family-B sigma grid (including grid-derived multiscale
summaries) is compared with the best single sigma. Every single-sigma choice
is made exclusively in the five-fold inner group CV of its corresponding
outer fold; ridge is primary and GBM is sensitivity.

{p3_table}

## Signal by scale

These are exploratory partial Spearman estimates using the frozen E1 controls.
The displayed q-values correct the full SI/PD x scale x outcome family within
each stratum; they do not replace P2.

{scale_table}

## Homologous scale redundancy (family B)

Absolute within-stratum Spearman correlations between homologous features at two scales.
`joint_nondegenerate` (pooled rows) is the G2 population of ESC-004 D2: joint block,
non-degenerate features, the stratum's ordinary scales. `marginal` and `all_literal`
(both blocks, nominal anchors 0.5/1.0) are reported for comparison: in the quadratic regime
marginal quantiles are rank-identical across scales.

{redundancy_table}

## Reliability and controls

- Reliability estimates: {len(result.reliability.values)} feature/stratum values;
  action={result.reliability.action}; n_delta={result.reliability.n_directions}.
{reliability_lines}
- Cost source: {result.cost.source}.
- Controls: {controls_note}

### Machine-readable negative controls

{controls_table}

## Interpretation boundary

All quantities are associations or out-of-sample predictive increments. They
are not causal effects. No endpoint, threshold, feature family, or outcome was
selected after seeing this pilot analysis.
"""


__all__ = [
    "AnalysisInputError",
    "CostSummary",
    "GateEvaluation",
    "PilotAnalysisConfig",
    "PilotAnalysisResult",
    "PowerReportEvidence",
    "ReliabilitySummary",
    "ReparameterizationSummary",
    "analyze_comparators",
    "analyze_p2",
    "analyze_p3",
    "analyze_pilot_frame",
    "analyze_two_factor_descriptive",
    "build_feature_sets",
    "comparator_feature_sets",
    "load_pilot_meta",
    "pareto_contradiction_rate",
    "render_gng1_report",
    "summarize_cost",
    "summarize_reliability",
    "validate_pilot_meta",
    "verify_power_report_precommit",
]
