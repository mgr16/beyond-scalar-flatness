"""Outcome-blind, multi-stratum power simulation for incremental Kendall tau-b.

T15 deliberately accepts reliability as an explicit input.  A numeric value is
useful for provisional design exploration, but only a validated ICC artifact can
produce a FINAL report.  This module never reads pilot outcomes or ``meta.parquet``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

from src.statistics.bootstrap import inverse_variance_weights, percentile_interval
from src.statistics.feature_exclusions import degenerate_mask
from src.statistics.nested_cv import kendall_delta
from src.utils.seeds import MASTER_SEED, derive_seed

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ReportStatus = Literal["PROVISIONAL", "FINAL"]
ReliabilityMode = Literal["explicit_value", "measured_artifact"]

PREREGISTERED_EFFECTS: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
RIDGE_ALPHAS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
POWER_REPORT_SCHEMA = "BSF_POWER_REPORT_V2"
POWER_ANALYSIS_ID = "t15-power-v2"
_REPORT_MARKER = "BSF_POWER_REPORT_EVIDENCE"
_REPORT_PATTERN = re.compile(rf"<!--\s*{_REPORT_MARKER}\s+(\{{[^\n]+\}})\s*-->", re.MULTILINE)


@dataclass(frozen=True)
class ClusterStructure:
    """Synthetic analogue of the hyperparameter-cell sampling structure."""

    mean_cluster_size: int = 3
    cluster_size_jitter: int = 0
    outcome_icc: float = 0.10
    predictor_icc: float = 0.35

    def __post_init__(self) -> None:
        if self.mean_cluster_size < 1:
            raise ValueError("mean_cluster_size must be positive")
        if not 0 <= self.cluster_size_jitter < self.mean_cluster_size:
            raise ValueError("cluster_size_jitter must lie in [0, mean_cluster_size)")
        for name, value in (
            ("outcome_icc", self.outcome_icc),
            ("predictor_icc", self.predictor_icc),
        ):
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must lie in [0, 1)")


@dataclass(frozen=True)
class PredictorBlockStructure:
    """Nominal and effective dimensionality of the frozen M-to-J comparison.

    The defaults mirror the current dictionary: M has 8 B0 variables, 22 B1-B3
    variables, 336 marginal features, and 18 multiscale features (384 total); J
    then adds 288 joint features.  Low-rank shared variance makes the effective
    dimension explicit without pretending the hundreds of columns are iid.
    """

    base_dimension: int = 384
    joint_dimension: int = 288
    base_effective_dimension: int = 24
    joint_effective_dimension: int = 16
    shared_variance: float = 0.85
    cross_block_correlation: float = 0.25

    def __post_init__(self) -> None:
        if self.base_dimension < 1 or self.joint_dimension < 1:
            raise ValueError("predictor block dimensions must be positive")
        if not 1 <= self.base_effective_dimension <= self.base_dimension:
            raise ValueError("base_effective_dimension must lie in [1, base_dimension]")
        if not 1 <= self.joint_effective_dimension <= self.joint_dimension:
            raise ValueError("joint_effective_dimension must lie in [1, joint_dimension]")
        if not 0.0 <= self.shared_variance <= 1.0:
            raise ValueError("shared_variance must lie in [0, 1]")
        if not -0.95 <= self.cross_block_correlation <= 0.95:
            raise ValueError("cross_block_correlation must lie in [-0.95, 0.95]")


@dataclass(frozen=True)
class StratumSpec:
    """One analysis stratum and its share of a requested total sample size."""

    name: str
    proportion: float

    def __post_init__(self) -> None:
        if not self.name.strip() or self.name == "aggregate":
            raise ValueError("stratum name must be non-empty and cannot be 'aggregate'")
        if not math.isfinite(self.proportion) or self.proportion <= 0.0:
            raise ValueError("stratum proportion must be finite and positive")


DEFAULT_STRATA: tuple[StratumSpec, ...] = (
    StratumSpec("fmnist-mlp", 0.5),
    StratumSpec("fmnist-cnn_small", 0.5),
)


@dataclass(frozen=True)
class ReliabilityEvidence:
    """Outcome-blind reliability plug-in and its auditable provenance."""

    status: ReportStatus
    mode: ReliabilityMode
    by_stratum: tuple[tuple[str, float], ...]
    source_path: str | None = None
    artifact_sha256: str | None = None
    lineage_sha256: str | None = None
    n_feature_rows: int = 0
    n_directions: tuple[int, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        names = [name for name, _ in self.by_stratum]
        values = np.asarray([value for _, value in self.by_stratum], dtype=np.float64)
        if not names or len(names) != len(set(names)):
            raise ValueError("reliability evidence needs unique stratum values")
        if np.any(~np.isfinite(values)) or np.any((values <= 0.0) | (values > 1.0)):
            raise ValueError("reliability values must lie in (0, 1]")
        if self.mode == "measured_artifact":
            if self.status != "FINAL":
                raise ValueError("measured reliability must produce FINAL evidence")
            lineage = (self.source_path, self.artifact_sha256, self.lineage_sha256)
            if any(value is None or not str(value) for value in lineage):
                raise ValueError("FINAL reliability evidence requires artifact lineage")
            if self.n_feature_rows < 1 or not self.n_directions:
                raise ValueError("FINAL reliability evidence requires measured feature rows")
        elif self.status != "PROVISIONAL":
            raise ValueError("an explicit reliability value can only be PROVISIONAL")

    def value_for(self, stratum: str) -> float:
        try:
            return dict(self.by_stratum)[stratum]
        except KeyError as error:
            raise KeyError(f"reliability has no value for stratum {stratum!r}") from error

    @property
    def median(self) -> float:
        return float(np.median([value for _, value in self.by_stratum]))


def explicit_reliability_evidence(
    value: float,
    strata: tuple[StratumSpec, ...] = DEFAULT_STRATA,
) -> ReliabilityEvidence:
    """Create explicitly PROVISIONAL evidence from an outcome-blind numeric assumption."""

    return ReliabilityEvidence(
        status="PROVISIONAL",
        mode="explicit_value",
        by_stratum=tuple((stratum.name, float(value)) for stratum in strata),
        description="explicit outcome-blind assumption; no pilot ICC artifact was measured",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _replicate_ids(value: object) -> tuple[int, ...]:
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(parsed, np.ndarray):
        parsed = parsed.tolist()
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("replicate_ids must encode a list")
    return tuple(int(item) for item in parsed)


def load_reliability_evidence(
    path: str | Path,
    *,
    strata: tuple[StratumSpec, ...] = DEFAULT_STRATA,
) -> ReliabilityEvidence:
    """Validate a complete ICC artifact and derive per-stratum median reliability.

    The artifact is outcome-blind and must contain exactly 30 targets and three
    raters for every stratum-feature ICC, as required by FROZEN-05 and section 5.5.
    The plug-in is the per-stratum median over non-degenerate features (ESC-004 D6.4).
    """

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"reliability artifact does not exist: {source}")
    frame = pd.read_parquet(source)
    required = {
        "reliability_schema_version",
        "reliability_complete",
        "scope",
        "stratum",
        "feature",
        "icc",
        "is_degenerate",
        "n_targets",
        "n_raters",
        "replicate_ids",
        "n_directions",
        "features_version",
        "features_spec_hash",
        "source_run_ids_hash",
        "source_config_hashes_hash",
        "source_code_shas_hash",
        "control_code_sha",
        "master_seed",
        "seed_purpose",
        "derived_seeds_json",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"reliability artifact lacks FINAL lineage columns: {missing}")
    if frame.empty:
        raise ValueError("reliability artifact is empty")
    if not all(value is True or value == 1 for value in frame["reliability_complete"]):
        raise ValueError("reliability artifact is not marked complete")
    if set(frame["scope"].astype(str).str.upper()) != {"DEV"}:
        raise ValueError("reliability artifact must be DEV-only")
    if frame.duplicated(["stratum", "feature"]).any():
        raise ValueError("reliability artifact has duplicate stratum-feature rows")
    if not frame["feature"].astype(str).str.startswith("feature_").all():
        raise ValueError("reliability artifact contains non-FEATURES_V1 rows")

    targets = pd.to_numeric(frame["n_targets"], errors="coerce")
    raters = pd.to_numeric(frame["n_raters"], errors="coerce")
    directions = pd.to_numeric(frame["n_directions"], errors="coerce")
    if targets.isna().any() or not (targets == 30).all():
        raise ValueError("FINAL T15 reliability requires 30 models per stratum")
    if raters.isna().any() or not (raters == 3).all():
        raise ValueError("FINAL T15 reliability requires three independent banks")
    if directions.isna().any() or not directions.isin([64, 128]).all():
        raise ValueError("reliability n_directions must be the frozen 64 or gated 128")
    if any(_replicate_ids(value) != (0, 1, 2) for value in frame["replicate_ids"]):
        raise ValueError("reliability artifact must use replicate_ids [0,1,2]")
    reliability_master_seeds = pd.to_numeric(frame["master_seed"], errors="coerce")
    if reliability_master_seeds.isna().any() or not (reliability_master_seeds == MASTER_SEED).all():
        raise ValueError(f"reliability artifact must use master_seed={MASTER_SEED}")
    if not (frame["seed_purpose"].astype(str) == "feature-direction-bootstrap").all():
        raise ValueError("reliability artifact has an unexpected seed purpose")
    for encoded_seeds in frame["derived_seeds_json"].astype(str).unique():
        try:
            parsed_seeds = json.loads(encoded_seeds)
        except json.JSONDecodeError as error:
            raise ValueError("reliability derived_seeds_json is invalid") from error
        if not isinstance(parsed_seeds, dict) or not parsed_seeds:
            raise ValueError("reliability derived_seeds_json must be a non-empty mapping")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in parsed_seeds.values()
        ):
            raise ValueError("reliability derived seeds must be non-negative integers")

    icc = pd.to_numeric(frame["icc"], errors="coerce")
    if icc.isna().any() or np.any((icc < -1.0) | (icc > 1.0)):
        raise ValueError("ICC values must be finite and lie in [-1, 1]")
    expected_strata = {stratum.name for stratum in strata}
    observed_strata = set(frame["stratum"].astype(str))
    if observed_strata != expected_strata:
        raise ValueError(
            f"reliability strata {sorted(observed_strata)} do not match "
            f"simulation strata {sorted(expected_strata)}"
        )
    feature_sets = {
        stratum: frozenset(group["feature"].astype(str))
        for stratum, group in frame.groupby("stratum", sort=True, observed=True)
    }
    if len(set(feature_sets.values())) != 1:
        raise ValueError("reliability strata must cover the same FEATURES_V1 dictionary")

    lineage_columns = (
        "reliability_schema_version",
        "features_version",
        "features_spec_hash",
        "source_run_ids_hash",
        "source_config_hashes_hash",
        "source_code_shas_hash",
        "control_code_sha",
        "master_seed",
        "seed_purpose",
        "derived_seeds_json",
    )
    for column in lineage_columns:
        values = frame[column].dropna().astype(str)
        if values.empty or (values.str.len() == 0).any():
            raise ValueError(f"reliability lineage column {column} contains empty values")
    lineage_payload = {
        column: sorted(frame[column].astype(str).unique().tolist()) for column in lineage_columns
    }
    degenerate = degenerate_mask(frame)
    medians: list[tuple[str, float]] = []
    for stratum in strata:
        estimated = icc.loc[(frame["stratum"].astype(str) == stratum.name) & ~degenerate]
        if estimated.empty:
            raise ValueError(f"stratum {stratum.name} has no non-degenerate feature ICC")
        medians.append((stratum.name, float(np.median(estimated))))
    by_stratum = tuple(medians)
    if any(value <= 0.0 for _, value in by_stratum):
        raise ValueError("median ICC must be positive to parameterize a power simulation")
    return ReliabilityEvidence(
        status="FINAL",
        mode="measured_artifact",
        by_stratum=by_stratum,
        source_path=str(source),
        artifact_sha256=_sha256_file(source),
        lineage_sha256=_canonical_hash(lineage_payload),
        n_feature_rows=len(frame),
        n_directions=tuple(sorted({int(value) for value in directions})),
        description=(
            "median ICC(2,1) across non-degenerate FEATURES_V1 features by stratum (ESC-004 D6.4)"
        ),
    )


@dataclass(frozen=True)
class PowerSimulationConfig:
    """Frozen inputs for the synthetic power experiment."""

    reliability: ReliabilityEvidence
    sample_sizes: tuple[int, ...] = (96, 144, 192, 216, 288, 432)
    effects: tuple[float, ...] = PREREGISTERED_EFFECTS
    strata: tuple[StratumSpec, ...] = DEFAULT_STRATA
    cluster: ClusterStructure = field(default_factory=ClusterStructure)
    predictors: PredictorBlockStructure = field(default_factory=PredictorBlockStructure)
    n_simulations: int = 200
    n_bootstrap: int = 2_000
    outer_splits: int = 10
    inner_splits: int = 5
    alpha: float = 0.05
    target_power: float = 0.80
    master_seed: int = MASTER_SEED
    analysis_id: str = POWER_ANALYSIS_ID

    def __post_init__(self) -> None:
        if not self.strata or len({stratum.name for stratum in self.strata}) != len(self.strata):
            raise ValueError("strata must contain unique non-empty definitions")
        if not self.sample_sizes or any(size < 6 * len(self.strata) for size in self.sample_sizes):
            raise ValueError("each total sample size must allocate at least six rows per stratum")
        if tuple(self.effects) != PREREGISTERED_EFFECTS:
            raise ValueError(f"effects are frozen at {PREREGISTERED_EFFECTS}")
        evidence_strata = {name for name, _ in self.reliability.by_stratum}
        configured_strata = {stratum.name for stratum in self.strata}
        if evidence_strata != configured_strata:
            raise ValueError("reliability evidence must cover every configured stratum exactly")
        if self.n_simulations < 1:
            raise ValueError("n_simulations must be positive")
        if self.n_bootstrap < 2:
            raise ValueError("n_bootstrap must be at least two")
        if self.outer_splits < 2 or self.inner_splits < 2:
            raise ValueError("outer_splits and inner_splits must be at least two")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie strictly between zero and one")
        if not 0.0 < self.target_power < 1.0:
            raise ValueError("target_power must lie strictly between zero and one")
        if self.master_seed != MASTER_SEED:
            raise ValueError(f"T15 master_seed is frozen at {MASTER_SEED}")
        if not self.analysis_id.strip() or "/" in self.analysis_id:
            raise ValueError("analysis_id must be a non-empty path component")
        for size in self.sample_sizes:
            allocated = allocate_stratum_sizes(size, self.strata)
            if any(value < 2 * self.cluster.mean_cluster_size for value in allocated.values()):
                raise ValueError(
                    "sample size allocation leaves a stratum with fewer than two cells"
                )


@dataclass(frozen=True)
class PowerSimulationResult:
    """Power curves and all frozen assumptions needed to reproduce them."""

    config: PowerSimulationConfig
    curve: pd.DataFrame
    calibrated_signal_coefficients: dict[str, dict[float, float]]
    derived_seeds: dict[str, int]

    def power_at(
        self,
        total_sample_size: int,
        effect: float,
        *,
        stratum: str = "aggregate",
    ) -> float:
        row = self.curve.loc[
            (self.curve["total_sample_size"] == total_sample_size)
            & (self.curve["stratum"].astype(str) == stratum)
            & np.isclose(self.curve["target_delta_tau"], effect)
        ]
        if len(row) != 1:
            raise KeyError(
                f"no unique curve point for N_total={total_sample_size}, "
                f"effect={effect}, stratum={stratum}"
            )
        return float(row.iloc[0]["power"])


@dataclass(frozen=True)
class PowerReportLineage:
    """Machine-readable T15 evidence consumed by the T18 ordering guard."""

    schema: str
    status: ReportStatus
    reliability_mode: ReliabilityMode
    reliability_artifact: str | None
    reliability_artifact_sha256: str | None
    reliability_lineage_sha256: str | None
    simulation_config_sha256: str
    reliability_by_stratum: dict[str, float]
    master_seed: int
    analysis_id: str
    derived_seed_count: int
    derived_seeds_sha256: str


def derive_power_seed(
    master_seed: int,
    analysis_id: str,
    stratum: str,
    purpose: str,
) -> int:
    """Derive one T15 seed with the exact section-10 namespace contract."""

    if not analysis_id.strip() or "/" in analysis_id:
        raise ValueError("analysis_id must be a non-empty path component")
    if not stratum.strip() or "/" in stratum:
        raise ValueError("stratum must be a non-empty path component")
    return derive_seed(master_seed, f"{analysis_id}/{stratum}", purpose)


def _registered_seed(
    config: PowerSimulationConfig,
    stratum: str,
    purpose: str,
    registry: dict[str, int],
) -> int:
    namespace = f"{config.analysis_id}/{stratum}"
    key = f"{namespace}::{purpose}"
    seed = derive_power_seed(config.master_seed, config.analysis_id, stratum, purpose)
    previous = registry.setdefault(key, seed)
    if previous != seed:
        raise RuntimeError(f"derived seed collision for {key}")
    return seed


def allocate_stratum_sizes(
    total: int,
    strata: tuple[StratumSpec, ...] = DEFAULT_STRATA,
) -> dict[str, int]:
    """Allocate a total N by largest remainder while preserving the exact total."""

    if total < len(strata):
        raise ValueError("total sample size is smaller than the number of strata")
    weights = np.asarray([stratum.proportion for stratum in strata], dtype=np.float64)
    exact = total * weights / weights.sum()
    counts = np.floor(exact).astype(np.int64)
    remainder = int(total - counts.sum())
    order = np.argsort(-(exact - counts), kind="stable")
    for index in order[:remainder]:
        counts[index] += 1
    return {stratum.name: int(count) for stratum, count in zip(strata, counts, strict=True)}


def _cluster_sizes(n_obs: int, structure: ClusterStructure, rng: np.random.Generator) -> IntArray:
    sizes: list[int] = []
    remaining = n_obs
    while remaining:
        if structure.cluster_size_jitter:
            size = int(
                rng.integers(
                    structure.mean_cluster_size - structure.cluster_size_jitter,
                    structure.mean_cluster_size + structure.cluster_size_jitter + 1,
                )
            )
        else:
            size = structure.mean_cluster_size
        size = min(size, remaining)
        sizes.append(size)
        remaining -= size
    return np.asarray(sizes, dtype=np.int64)


def _clustered_normal(
    n_obs: int,
    n_columns: int,
    groups: IntArray,
    icc: float,
    rng: np.random.Generator,
) -> FloatArray:
    if n_columns < 1:
        return np.empty((n_obs, 0), dtype=np.float64)
    run_noise = rng.normal(size=(n_obs, n_columns))
    if icc == 0.0:
        return np.asarray(run_noise, dtype=np.float64)
    group_noise = rng.normal(size=(int(groups.max()) + 1, n_columns))[groups]
    return np.asarray(
        np.sqrt(icc) * group_noise + np.sqrt(1.0 - icc) * run_noise,
        dtype=np.float64,
    )


def _normalized_columns(values: FloatArray) -> FloatArray:
    centered = values - values.mean(axis=0)
    scale = centered.std(axis=0)
    scale[scale == 0.0] = 1.0
    return np.asarray(centered / scale, dtype=np.float64)


def _loading_matrix(rank: int, dimension: int, seed: int) -> FloatArray:
    rng = np.random.default_rng(seed)
    loadings = rng.normal(size=(rank, dimension))
    norms = np.linalg.norm(loadings, axis=0)
    norms[norms == 0.0] = 1.0
    return np.asarray(loadings / norms, dtype=np.float64)


def _materialize_block(
    latent: FloatArray,
    *,
    dimension: int,
    shared_variance: float,
    groups: IntArray,
    predictor_icc: float,
    loading_seed: int,
    rng: np.random.Generator,
) -> FloatArray:
    loadings = _loading_matrix(latent.shape[1], dimension, loading_seed)
    low_rank = _normalized_columns(latent @ loadings)
    idiosyncratic = _clustered_normal(latent.shape[0], dimension, groups, predictor_icc, rng)
    values = np.sqrt(shared_variance) * low_rank + np.sqrt(1.0 - shared_variance) * idiosyncratic
    return _normalized_columns(values)


def _latent_components(
    n_obs: int,
    *,
    cluster: ClusterStructure,
    predictors: PredictorBlockStructure,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray, IntArray]:
    sizes = _cluster_sizes(n_obs, cluster, rng)
    groups = np.repeat(np.arange(sizes.size, dtype=np.int64), sizes)
    base = _clustered_normal(
        n_obs,
        predictors.base_effective_dimension,
        groups,
        cluster.predictor_icc,
        rng,
    )
    innovation = _clustered_normal(
        n_obs,
        predictors.joint_effective_dimension,
        groups,
        cluster.predictor_icc,
        rng,
    )
    joint = innovation.copy()
    shared_rank = min(base.shape[1], joint.shape[1])
    correlation = predictors.cross_block_correlation
    joint[:, :shared_rank] = (
        correlation * base[:, :shared_rank]
        + np.sqrt(1.0 - correlation**2) * innovation[:, :shared_rank]
    )
    return _normalized_columns(base), _normalized_columns(joint), groups


def generate_synthetic_meta(
    n_obs: int,
    target_delta_tau: float,
    *,
    reliability: float,
    cluster: ClusterStructure | None = None,
    predictors: PredictorBlockStructure | None = None,
    stratum: str = "synthetic",
    signal_coefficient: float | None = None,
    generation_seed: int,
    base_loading_seed: int,
    joint_loading_seed: int,
) -> pd.DataFrame:
    """Generate one high-dimensional clustered stratum with no empirical outcomes."""

    if target_delta_tau not in PREREGISTERED_EFFECTS:
        raise ValueError(f"target_delta_tau must be one of {PREREGISTERED_EFFECTS}")
    if not 0.0 < reliability <= 1.0:
        raise ValueError("reliability must lie in (0, 1]")
    resolved_cluster = cluster if cluster is not None else ClusterStructure()
    resolved_predictors = predictors if predictors is not None else PredictorBlockStructure()
    coefficient = (
        calibrate_signal_coefficient(
            target_delta_tau,
            reliability,
            resolved_cluster,
            resolved_predictors,
        )
        if signal_coefficient is None
        else float(signal_coefficient)
    )
    rng = np.random.default_rng(generation_seed)
    base_latent, joint_latent, groups = _latent_components(
        n_obs,
        cluster=resolved_cluster,
        predictors=resolved_predictors,
        rng=rng,
    )
    base = _materialize_block(
        base_latent,
        dimension=resolved_predictors.base_dimension,
        shared_variance=resolved_predictors.shared_variance,
        groups=groups,
        predictor_icc=resolved_cluster.predictor_icc,
        loading_seed=base_loading_seed,
        rng=rng,
    )
    joint_true = _materialize_block(
        joint_latent,
        dimension=resolved_predictors.joint_dimension,
        shared_variance=resolved_predictors.shared_variance,
        groups=groups,
        predictor_icc=resolved_cluster.predictor_icc,
        loading_seed=joint_loading_seed,
        rng=rng,
    )
    measurement_error = rng.normal(size=joint_true.shape)
    joint_observed = _normalized_columns(
        np.sqrt(reliability) * joint_true + np.sqrt(max(1.0 - reliability, 0.0)) * measurement_error
    )

    base_coefficients = np.zeros(base_latent.shape[1], dtype=np.float64)
    template = np.asarray([0.70, -0.45, 0.30], dtype=np.float64)
    base_coefficients[: min(template.size, base_coefficients.size)] = template[
        : min(template.size, base_coefficients.size)
    ]
    residual = _clustered_normal(
        n_obs,
        1,
        groups,
        resolved_cluster.outcome_icc,
        rng,
    )[:, 0]
    outcome = base_latent @ base_coefficients + coefficient * joint_latent[:, 0] + residual
    data: dict[str, object] = {
        **{
            f"baseline_{index:03d}": base[:, index]
            for index in range(resolved_predictors.base_dimension)
        },
        **{
            f"feature_joint_{index:03d}": joint_observed[:, index]
            for index in range(resolved_predictors.joint_dimension)
        },
        "gap_synthetic": outcome,
        "cell_id": groups,
        "stratum": stratum,
        "target_delta_tau": target_delta_tau,
    }
    return pd.DataFrame(data)


_CALIBRATION_CACHE: dict[
    tuple[float, float, ClusterStructure, PredictorBlockStructure, int], float
] = {}


def calibrate_signal_coefficient(
    target_delta_tau: float,
    reliability: float,
    cluster: ClusterStructure | None = None,
    predictors: PredictorBlockStructure | None = None,
    *,
    seed: int = 7_310_991,
) -> float:
    """Calibrate latent signal strength to the requested asymptotic delta tau."""

    if target_delta_tau not in PREREGISTERED_EFFECTS:
        raise ValueError(f"target_delta_tau must be one of {PREREGISTERED_EFFECTS}")
    if not 0.0 < reliability <= 1.0:
        raise ValueError("reliability must lie in (0, 1]")
    resolved_cluster = cluster if cluster is not None else ClusterStructure()
    resolved_predictors = predictors if predictors is not None else PredictorBlockStructure()
    key = (target_delta_tau, reliability, resolved_cluster, resolved_predictors, seed)
    cached = _CALIBRATION_CACHE.get(key)
    if cached is not None:
        return cached
    if target_delta_tau == 0.0:
        _CALIBRATION_CACHE[key] = 0.0
        return 0.0

    rng = np.random.default_rng(seed)
    base, joint, groups = _latent_components(
        30_000,
        cluster=resolved_cluster,
        predictors=resolved_predictors,
        rng=rng,
    )
    observed_joint = np.sqrt(reliability) * joint[:, 0] + np.sqrt(1.0 - reliability) * rng.normal(
        size=joint.shape[0]
    )
    base_coefficients = np.zeros(base.shape[1], dtype=np.float64)
    template = np.asarray([0.70, -0.45, 0.30], dtype=np.float64)
    base_coefficients[: min(template.size, base_coefficients.size)] = template[
        : min(template.size, base_coefficients.size)
    ]
    base_component = base @ base_coefficients
    noise = _clustered_normal(
        base.shape[0],
        1,
        groups,
        resolved_cluster.outcome_icc,
        rng,
    )[:, 0]
    base_design = np.column_stack([np.ones(base.shape[0]), base])
    full_design = np.column_stack([base_design, observed_joint])

    def population_delta(coefficient: float) -> float:
        outcome = base_component + coefficient * joint[:, 0] + noise
        base_fit, _, _, _ = np.linalg.lstsq(base_design, outcome, rcond=None)
        full_fit, _, _, _ = np.linalg.lstsq(full_design, outcome, rcond=None)
        return kendall_delta(outcome, base_design @ base_fit, full_design @ full_fit)[0]

    lower = 0.0
    upper = 0.5
    while population_delta(upper) < target_delta_tau and upper < 16.0:
        upper *= 2.0
    if population_delta(upper) < target_delta_tau:
        raise RuntimeError("requested delta tau is outside the synthetic calibration range")
    for _ in range(24):
        midpoint = (lower + upper) / 2.0
        if population_delta(midpoint) < target_delta_tau:
            lower = midpoint
        else:
            upper = midpoint
    calibrated = float((lower + upper) / 2.0)
    _CALIBRATION_CACHE[key] = calibrated
    return calibrated


def _ridge_predict(
    train_x: FloatArray,
    train_y: FloatArray,
    test_x: FloatArray,
    alpha: float,
) -> FloatArray:
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0.0] = 1.0
    standardized_train = (train_x - mean) / scale
    standardized_test = (test_x - mean) / scale
    outcome_mean = float(train_y.mean())
    centered_outcome = train_y - outcome_mean
    if standardized_train.shape[1] <= standardized_train.shape[0]:
        gram = standardized_train.T @ standardized_train
        right = standardized_train.T @ centered_outcome
        try:
            coefficients = np.linalg.solve(
                gram + alpha * np.eye(gram.shape[0], dtype=np.float64), right
            )
        except np.linalg.LinAlgError:
            coefficients = (
                np.linalg.pinv(gram + alpha * np.eye(gram.shape[0], dtype=np.float64)) @ right
            )
        prediction = standardized_test @ coefficients
    else:
        kernel = standardized_train @ standardized_train.T
        regularized = kernel + alpha * np.eye(kernel.shape[0], dtype=np.float64)
        try:
            dual = np.linalg.solve(regularized, centered_outcome)
        except np.linalg.LinAlgError:
            dual = np.linalg.pinv(regularized) @ centered_outcome
        prediction = standardized_test @ standardized_train.T @ dual
    return np.asarray(outcome_mean + prediction, dtype=np.float64)


def _nested_ridge_predictions(
    x: FloatArray,
    y: FloatArray,
    groups: IntArray,
    *,
    outer_splits: int,
    inner_splits: int,
    seed: int,
) -> FloatArray:
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("nested group CV requires at least two groups")
    outer_count = min(outer_splits, unique_groups.size)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    group_codes = np.empty(int(unique_groups.max()) + 1, dtype=np.int64)
    group_codes[shuffled] = np.arange(shuffled.size, dtype=np.int64)
    split_groups = group_codes[groups]
    predictions = np.empty(y.size, dtype=np.float64)
    outer = GroupKFold(n_splits=outer_count)
    for fold, (train, test) in enumerate(outer.split(x, groups=split_groups)):
        training_groups = split_groups[train]
        inner_count = min(inner_splits, np.unique(training_groups).size)
        if inner_count >= 2:
            losses = np.zeros(len(RIDGE_ALPHAS), dtype=np.float64)
            inner = GroupKFold(n_splits=inner_count)
            for inner_train, inner_test in inner.split(x[train], groups=training_groups):
                for alpha_index, alpha_value in enumerate(RIDGE_ALPHAS):
                    validation_prediction = _ridge_predict(
                        x[train][inner_train],
                        y[train][inner_train],
                        x[train][inner_test],
                        alpha_value,
                    )
                    losses[alpha_index] += float(
                        np.mean((y[train][inner_test] - validation_prediction) ** 2)
                    )
            selected_alpha = RIDGE_ALPHAS[int(np.argmin(losses))]
        else:
            selected_alpha = 1.0
        predictions[test] = _ridge_predict(x[train], y[train], x[test], selected_alpha)
        predictions[test] += (
            np.arange(test.size, dtype=np.float64) * np.finfo(np.float64).eps * (fold + 1)
        )
    return predictions


def _weighted_kendall_kernel(
    outcome: FloatArray,
    prediction: FloatArray,
    groups: IntArray,
) -> tuple[FloatArray, FloatArray]:
    unique_groups, group_codes = np.unique(groups, return_inverse=True)
    membership = np.zeros((outcome.size, unique_groups.size), dtype=np.float64)
    membership[np.arange(outcome.size), group_codes] = 1.0
    outcome_sign = np.sign(outcome[:, None] - outcome[None, :])
    prediction_sign = np.sign(prediction[:, None] - prediction[None, :])
    concordance = outcome_sign * prediction_sign
    comparable = np.abs(outcome_sign) * np.abs(prediction_sign)
    numerator_kernel = 0.5 * membership.T @ concordance @ membership
    denominator_kernel = 0.5 * membership.T @ comparable @ membership
    return (
        np.asarray(numerator_kernel, dtype=np.float64),
        np.asarray(denominator_kernel, dtype=np.float64),
    )


def _cluster_bootstrap_delta(
    outcome: FloatArray,
    base_prediction: FloatArray,
    full_prediction: FloatArray,
    groups: IntArray,
    *,
    n_bootstrap: int,
    seed: int,
) -> FloatArray:
    unique_groups = np.unique(groups)
    base_numerator, base_denominator = _weighted_kendall_kernel(outcome, base_prediction, groups)
    full_numerator, full_denominator = _weighted_kendall_kernel(outcome, full_prediction, groups)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        unique_groups.size,
        np.full(unique_groups.size, 1.0 / unique_groups.size),
        size=n_bootstrap,
    ).astype(np.float64)

    def quadratic_forms(kernel: FloatArray) -> FloatArray:
        return np.asarray(np.einsum("bi,ij,bj->b", weights, kernel, weights), dtype=np.float64)

    base_denominators = quadratic_forms(base_denominator)
    full_denominators = quadratic_forms(full_denominator)
    base_tau = np.divide(
        quadratic_forms(base_numerator),
        base_denominators,
        out=np.zeros_like(base_denominators),
        where=base_denominators > 0.0,
    )
    full_tau = np.divide(
        quadratic_forms(full_numerator),
        full_denominators,
        out=np.zeros_like(full_denominators),
        where=full_denominators > 0.0,
    )
    return np.asarray(full_tau - base_tau, dtype=np.float64)


@dataclass(frozen=True)
class _SimulationEstimate:
    estimate: float
    lower: float
    upper: float
    standard_error: float
    replicates: FloatArray
    n_obs: int
    weight: float = 1.0


def _analyze_synthetic_stratum(
    meta: pd.DataFrame,
    config: PowerSimulationConfig,
    *,
    cv_seed: int,
    bootstrap_seed: int,
) -> _SimulationEstimate:
    base_columns = [column for column in meta if column.startswith("baseline_")]
    joint_columns = [column for column in meta if column.startswith("feature_joint_")]
    base_x = meta[base_columns].to_numpy(dtype=np.float64)
    full_x = meta[[*base_columns, *joint_columns]].to_numpy(dtype=np.float64)
    outcome = meta["gap_synthetic"].to_numpy(dtype=np.float64)
    groups = meta["cell_id"].to_numpy(dtype=np.int64)
    base_prediction = _nested_ridge_predictions(
        base_x,
        outcome,
        groups,
        outer_splits=config.outer_splits,
        inner_splits=config.inner_splits,
        seed=cv_seed,
    )
    full_prediction = _nested_ridge_predictions(
        full_x,
        outcome,
        groups,
        outer_splits=config.outer_splits,
        inner_splits=config.inner_splits,
        seed=cv_seed,
    )
    estimate = kendall_delta(outcome, base_prediction, full_prediction)[0]
    replicates = _cluster_bootstrap_delta(
        outcome,
        base_prediction,
        full_prediction,
        groups,
        n_bootstrap=config.n_bootstrap,
        seed=bootstrap_seed,
    )
    lower, upper = percentile_interval(replicates, confidence_level=1.0 - config.alpha)
    standard_error = max(float(np.std(replicates, ddof=1)), 1e-12)
    return _SimulationEstimate(
        estimate=float(estimate),
        lower=lower,
        upper=upper,
        standard_error=standard_error,
        replicates=replicates,
        n_obs=len(meta),
    )


def _one_simulation(
    total_sample_size: int,
    effect: float,
    coefficients: dict[str, dict[float, float]],
    config: PowerSimulationConfig,
    *,
    simulation_index: int,
    seed_registry: dict[str, int],
) -> dict[str, _SimulationEstimate]:
    sizes = allocate_stratum_sizes(total_sample_size, config.strata)
    estimates: dict[str, _SimulationEstimate] = {}
    effect_token = format(effect, ".12g")
    for stratum in config.strata:
        purpose = f"n={total_sample_size}/effect={effect_token}/simulation={simulation_index}"
        generation_seed = _registered_seed(
            config, stratum.name, f"{purpose}/generation", seed_registry
        )
        base_loading_seed = _registered_seed(config, stratum.name, "base-loading", seed_registry)
        joint_loading_seed = _registered_seed(config, stratum.name, "joint-loading", seed_registry)
        cv_seed = _registered_seed(config, stratum.name, f"{purpose}/cv", seed_registry)
        bootstrap_seed = _registered_seed(
            config, stratum.name, f"{purpose}/bootstrap", seed_registry
        )
        meta = generate_synthetic_meta(
            sizes[stratum.name],
            effect,
            reliability=config.reliability.value_for(stratum.name),
            cluster=config.cluster,
            predictors=config.predictors,
            stratum=stratum.name,
            signal_coefficient=coefficients[stratum.name][effect],
            generation_seed=generation_seed,
            base_loading_seed=base_loading_seed,
            joint_loading_seed=joint_loading_seed,
        )
        estimates[stratum.name] = _analyze_synthetic_stratum(
            meta,
            config,
            cv_seed=cv_seed,
            bootstrap_seed=bootstrap_seed,
        )

    errors = [estimate.standard_error for estimate in estimates.values()]
    weights = inverse_variance_weights(errors)
    aggregate_estimate = float(
        np.dot(weights, [estimate.estimate for estimate in estimates.values()])
    )
    aggregate_replicates = np.zeros(config.n_bootstrap, dtype=np.float64)
    weighted: dict[str, _SimulationEstimate] = {}
    for (name, estimate), weight in zip(estimates.items(), weights, strict=True):
        aggregate_replicates += float(weight) * estimate.replicates
        weighted[name] = _SimulationEstimate(
            estimate=estimate.estimate,
            lower=estimate.lower,
            upper=estimate.upper,
            standard_error=estimate.standard_error,
            replicates=estimate.replicates,
            n_obs=estimate.n_obs,
            weight=float(weight),
        )
    lower, upper = percentile_interval(
        aggregate_replicates,
        confidence_level=1.0 - config.alpha,
    )
    weighted["aggregate"] = _SimulationEstimate(
        estimate=aggregate_estimate,
        lower=lower,
        upper=upper,
        standard_error=max(float(np.std(aggregate_replicates, ddof=1)), 1e-12),
        replicates=aggregate_replicates,
        n_obs=total_sample_size,
    )
    return weighted


def run_power_simulation(config: PowerSimulationConfig) -> PowerSimulationResult:
    """Run the complete multi-stratum synthetic power grid."""

    seed_registry: dict[str, int] = {}
    coefficients = {
        stratum.name: {
            effect: calibrate_signal_coefficient(
                effect,
                config.reliability.value_for(stratum.name),
                config.cluster,
                config.predictors,
                seed=_registered_seed(
                    config,
                    stratum.name,
                    f"calibration/effect={format(effect, '.12g')}",
                    seed_registry,
                ),
            )
            for effect in config.effects
        }
        for stratum in config.strata
    }
    rows: list[dict[str, float | int | str]] = []
    scope_names = (*[stratum.name for stratum in config.strata], "aggregate")
    for total_sample_size in config.sample_sizes:
        allocated = allocate_stratum_sizes(total_sample_size, config.strata)
        for effect in config.effects:
            values: dict[str, list[_SimulationEstimate]] = {scope: [] for scope in scope_names}
            for simulation_index in range(config.n_simulations):
                simulation = _one_simulation(
                    total_sample_size,
                    effect,
                    coefficients,
                    config,
                    simulation_index=simulation_index,
                    seed_registry=seed_registry,
                )
                for scope in scope_names:
                    values[scope].append(simulation[scope])
            for scope in scope_names:
                estimates = np.asarray(
                    [value.estimate for value in values[scope]], dtype=np.float64
                )
                lowers = np.asarray([value.lower for value in values[scope]], dtype=np.float64)
                uppers = np.asarray([value.upper for value in values[scope]], dtype=np.float64)
                detections = lowers > 0.0
                power = float(detections.mean())
                analysis_size = total_sample_size if scope == "aggregate" else allocated[scope]
                rows.append(
                    {
                        "total_sample_size": total_sample_size,
                        "analysis_scope": "aggregate" if scope == "aggregate" else "stratum",
                        "stratum": scope,
                        "analysis_sample_size": analysis_size,
                        "target_delta_tau": effect,
                        "power": power,
                        "mc_standard_error": float(
                            np.sqrt(power * (1.0 - power) / config.n_simulations)
                        ),
                        "mean_estimated_delta_tau": float(estimates.mean()),
                        "sd_estimated_delta_tau": float(estimates.std(ddof=1))
                        if config.n_simulations > 1
                        else 0.0,
                        "mean_ci_width": float(np.mean(uppers - lowers)),
                        "mean_inverse_variance_weight": float(
                            np.mean([value.weight for value in values[scope]])
                        ),
                        "detections": int(detections.sum()),
                        "n_simulations": config.n_simulations,
                    }
                )
    curve = pd.DataFrame(rows).sort_values(
        ["analysis_scope", "stratum", "target_delta_tau", "total_sample_size"],
        ignore_index=True,
    )
    return PowerSimulationResult(
        config=config,
        curve=curve,
        calibrated_signal_coefficients=coefficients,
        derived_seeds=dict(sorted(seed_registry.items())),
    )


def fisher_partial_correlation_sample_size(
    rho: float = 0.20,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    n_covariates: int = 0,
) -> int:
    """Conservative Fisher-z sample size for a non-zero partial correlation."""

    if not 0.0 < abs(rho) < 1.0:
        raise ValueError("abs(rho) must lie in (0, 1)")
    if not 0.0 < alpha < 1.0 or not 0.0 < power < 1.0:
        raise ValueError("alpha and power must lie in (0, 1)")
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_power = float(stats.norm.ppf(power))
    fisher_effect = abs(float(np.arctanh(rho)))
    return int(np.ceil(((z_alpha + z_power) / fisher_effect) ** 2 + n_covariates + 3))


def simulation_config_sha256(config: PowerSimulationConfig) -> str:
    """Hash every power-design choice, including reliability and block structure."""

    return _canonical_hash(asdict(config))


def _report_metadata(result: PowerSimulationResult) -> dict[str, object]:
    reliability = result.config.reliability
    return {
        "schema": POWER_REPORT_SCHEMA,
        "status": reliability.status,
        "reliability_mode": reliability.mode,
        "reliability_artifact": reliability.source_path,
        "reliability_artifact_sha256": reliability.artifact_sha256,
        "reliability_lineage_sha256": reliability.lineage_sha256,
        "reliability_by_stratum": dict(reliability.by_stratum),
        "simulation_config_sha256": simulation_config_sha256(result.config),
        "master_seed": result.config.master_seed,
        "analysis_id": result.config.analysis_id,
        "derived_seed_count": len(result.derived_seeds),
        "derived_seeds_sha256": _canonical_hash(result.derived_seeds),
    }


def parse_power_report_lineage(text: str) -> PowerReportLineage:
    """Parse and validate the stable JSON marker embedded in a T15 report."""

    match = _REPORT_PATTERN.search(text)
    if match is None:
        raise ValueError("power report lacks the BSF_POWER_REPORT_V2 evidence marker")
    try:
        metadata = json.loads(match.group(1))
    except json.JSONDecodeError as error:
        raise ValueError("power report evidence marker is invalid JSON") from error
    required = {
        "schema",
        "status",
        "reliability_mode",
        "reliability_artifact",
        "reliability_artifact_sha256",
        "reliability_lineage_sha256",
        "reliability_by_stratum",
        "simulation_config_sha256",
        "master_seed",
        "analysis_id",
        "derived_seed_count",
        "derived_seeds_sha256",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise ValueError(f"power report evidence marker lacks keys: {missing}")
    if metadata["schema"] != POWER_REPORT_SCHEMA:
        raise ValueError(f"unsupported power report schema: {metadata['schema']!r}")
    status = str(metadata["status"])
    mode = str(metadata["reliability_mode"])
    if status not in {"PROVISIONAL", "FINAL"}:
        raise ValueError(f"invalid power report status: {status!r}")
    if mode not in {"explicit_value", "measured_artifact"}:
        raise ValueError(f"invalid reliability mode: {mode!r}")
    reliability_values = metadata["reliability_by_stratum"]
    if not isinstance(reliability_values, dict) or not reliability_values:
        raise ValueError("power report reliability_by_stratum must be a non-empty mapping")
    parsed_reliability = {str(key): float(value) for key, value in reliability_values.items()}
    if any(not 0.0 < value <= 1.0 for value in parsed_reliability.values()):
        raise ValueError("power report contains an invalid reliability value")
    config_hash = str(metadata["simulation_config_sha256"])
    if re.fullmatch(r"[0-9a-f]{64}", config_hash) is None:
        raise ValueError("power report simulation_config_sha256 is invalid")
    master_seed = int(metadata["master_seed"])
    if master_seed != MASTER_SEED:
        raise ValueError(f"power report master_seed must be {MASTER_SEED}")
    analysis_id = str(metadata["analysis_id"])
    if analysis_id != POWER_ANALYSIS_ID:
        raise ValueError(f"power report analysis_id must be {POWER_ANALYSIS_ID!r}")
    derived_seed_count = int(metadata["derived_seed_count"])
    if derived_seed_count < 1:
        raise ValueError("power report derived_seed_count must be positive")
    derived_seeds_hash = str(metadata["derived_seeds_sha256"])
    if re.fullmatch(r"[0-9a-f]{64}", derived_seeds_hash) is None:
        raise ValueError("power report derived_seeds_sha256 is invalid")
    return PowerReportLineage(
        schema=POWER_REPORT_SCHEMA,
        status=status,  # type: ignore[arg-type]
        reliability_mode=mode,  # type: ignore[arg-type]
        reliability_artifact=(
            None
            if metadata["reliability_artifact"] is None
            else str(metadata["reliability_artifact"])
        ),
        reliability_artifact_sha256=(
            None
            if metadata["reliability_artifact_sha256"] is None
            else str(metadata["reliability_artifact_sha256"])
        ),
        reliability_lineage_sha256=(
            None
            if metadata["reliability_lineage_sha256"] is None
            else str(metadata["reliability_lineage_sha256"])
        ),
        simulation_config_sha256=config_hash,
        reliability_by_stratum=parsed_reliability,
        master_seed=master_seed,
        analysis_id=analysis_id,
        derived_seed_count=derived_seed_count,
        derived_seeds_sha256=derived_seeds_hash,
    )


def validate_final_power_report(
    report_path: str | Path,
    *,
    repository: str | Path = ".",
    reliability_path: str | Path | None = None,
) -> PowerReportLineage:
    """Require FINAL status and verify the current ICC artifact against report lineage.

    T18 should call this *in addition to* its existing Git-ancestor/unchanged check,
    and before opening ``meta.parquet`` or any outcome-adjacent artifact.
    """

    report = Path(report_path)
    if not report.is_file():
        raise FileNotFoundError(f"power report does not exist: {report}")
    lineage = parse_power_report_lineage(report.read_text(encoding="utf-8"))
    if lineage.status != "FINAL" or lineage.reliability_mode != "measured_artifact":
        raise ValueError("T18 requires a FINAL power report backed by measured ICC")
    if (
        lineage.reliability_artifact is None
        or lineage.reliability_artifact_sha256 is None
        or lineage.reliability_lineage_sha256 is None
    ):
        raise ValueError("FINAL power report lacks reliability artifact lineage")
    configured = Path(lineage.reliability_artifact)
    expected = Path(reliability_path) if reliability_path is not None else configured
    if not expected.is_absolute():
        expected = Path(repository).resolve() / expected
    if reliability_path is not None:
        configured_resolved = configured
        if not configured_resolved.is_absolute():
            configured_resolved = Path(repository).resolve() / configured_resolved
        if configured_resolved.resolve() != expected.resolve():
            raise ValueError("T18 reliability path differs from the T15 lineage path")
    if not expected.is_file():
        raise FileNotFoundError(f"T15 reliability artifact is missing: {expected}")
    observed_hash = _sha256_file(expected)
    if observed_hash != lineage.reliability_artifact_sha256:
        raise ValueError("T15 reliability artifact differs from the FINAL report lineage")
    return lineage


def _format_curve_table(curve: pd.DataFrame) -> str:
    pivot = curve.pivot(
        index=["analysis_scope", "stratum", "total_sample_size", "analysis_sample_size"],
        columns="target_delta_tau",
        values="power",
    )
    header = (
        "| Scope | Stratum | N total | N analysis | "
        + " | ".join(f"Delta tau={effect:.2f}" for effect in pivot)
        + " |"
    )
    separator = "|---|---|---:|---:" + "|---:" * len(pivot.columns) + "|"
    rows = [header, separator]
    for (scope, stratum, total, analysis), values in pivot.iterrows():
        formatted = " | ".join(f"{float(value):.3f}" for value in values)
        rows.append(f"| {scope} | {stratum} | {int(total)} | {int(analysis)} | {formatted} |")
    return "\n".join(rows)


def _format_diagnostics_table(curve: pd.DataFrame) -> str:
    rows = [
        "| Scope | Stratum | N total | N analysis | Delta tau | Power | MC SE | "
        "Mean estimate | SD estimate | Mean CI width | Mean IV weight |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in curve.itertuples(index=False):
        rows.append(
            f"| {record.analysis_scope} | {record.stratum} | "
            f"{int(record.total_sample_size)} | {int(record.analysis_sample_size)} | "
            f"{float(record.target_delta_tau):.2f} | {float(record.power):.3f} | "
            f"{float(record.mc_standard_error):.3f} | "
            f"{float(record.mean_estimated_delta_tau):.3f} | "
            f"{float(record.sd_estimated_delta_tau):.3f} | "
            f"{float(record.mean_ci_width):.3f} | "
            f"{float(record.mean_inverse_variance_weight):.3f} |"
        )
    return "\n".join(rows)


def render_power_report(result: PowerSimulationResult) -> str:
    """Render an auditable FINAL or PROVISIONAL T15 Markdown report."""

    config = result.config
    evidence = config.reliability
    marker = json.dumps(_report_metadata(result), sort_keys=True, separators=(",", ":"))
    fisher_n = fisher_partial_correlation_sample_size()
    allocation = allocate_stratum_sizes(192, config.strata)
    reliability_rows = "\n".join(f"| {name} | {value:.3f} |" for name, value in evidence.by_stratum)
    coefficient_rows = "\n".join(
        f"| {stratum} | {effect:.2f} | {coefficient:.5f} |"
        for stratum, mapping in result.calibrated_signal_coefficients.items()
        for effect, coefficient in mapping.items()
    )
    status_note = (
        "Measured ICC lineage is complete; this report is eligible for the T18 Git guard."
        if evidence.status == "FINAL"
        else (
            "No measured ICC artifact was supplied. This report is design-only and MUST NOT "
            "unlock T18."
        )
    )
    source = evidence.source_path or "explicit numeric assumption"
    try:
        pilot_power = result.power_at(192, 0.05, stratum="aggregate")
    except KeyError:
        pilot_power_text = "n/a"
    else:
        pilot_power_text = f"{pilot_power:.3f}"
    try:
        pivot_power_text = f"{result.power_at(192, 0.10, stratum='aggregate'):.3f}"
    except KeyError:
        pivot_power_text = "n/a"
    return f"""# Preregistered power simulation (T15)

<!-- {_REPORT_MARKER} {marker} -->

Status: **{evidence.status}**. {status_note}

This report is generated exclusively from synthetic meta-datasets. No pilot outcome,
LOCKBOX outcome, `meta.parquet`, or outcome-derived quantity is read.

## Frozen estimator and design

- Estimator: paired incremental Kendall tau-b from nested group CV, ridge with the exact
  alpha grid {RIDGE_ALPHAS}, adaptive {config.outer_splits} outer / {config.inner_splits}
  inner folds, grouped by hyperparameter cell.
- Confidence interval: two-sided {(1.0 - config.alpha) * 100:.0f}% pairs cluster bootstrap,
  B={config.n_bootstrap}; detection requires the lower bound above zero.
- Effects: {config.effects}; target power={config.target_power:.2f}.
- Strata are simulated separately and aggregate Delta tau uses inverse-bootstrap-variance
  weights. At N_total=192 the allocation is {allocation} (about 96 runs/architecture).
- Predictor blocks mirror M->J nominal dimensionality: M={config.predictors.base_dimension},
  J additions={config.predictors.joint_dimension}; effective dimensions are
  {config.predictors.base_effective_dimension} and
  {config.predictors.joint_effective_dimension}, shared variance=
  {config.predictors.shared_variance:.3f}, cross-block correlation=
  {config.predictors.cross_block_correlation:.3f}.
- Mean runs/cell={config.cluster.mean_cluster_size}, size jitter=+/-
  {config.cluster.cluster_size_jitter}, predictor ICC={config.cluster.predictor_icc:.3f},
  residual outcome ICC={config.cluster.outcome_icc:.3f}.
- Fisher-z cross-check for partial rho=0.20 gives N={fisher_n}; this does not replace the
  simulated per-stratum and aggregate Delta-tau curves.

## Outcome-blind reliability and lineage

- Source mode: `{evidence.mode}`; source: `{source}`.
- Description: {evidence.description}.
- Artifact SHA256: `{evidence.artifact_sha256 or "n/a"}`.
- Aggregated lineage SHA256: `{evidence.lineage_sha256 or "n/a"}`.
- Measured feature rows: {evidence.n_feature_rows}; n_delta values:
  {evidence.n_directions or "n/a"}.

| Stratum | Reliability plug-in |
|---|---:|
{reliability_rows}

## Calibrated latent effects

| Stratum | Target Delta tau | Signal coefficient |
|---|---:|---:|
{coefficient_rows}

## Power curves: per stratum and IV aggregate

{_format_curve_table(result.curve)}

### Monte Carlo diagnostics

{_format_diagnostics_table(result.curve)}

The largest possible binomial MC SE for this run is
{0.5 / np.sqrt(config.n_simulations):.3f}. Monte Carlo datasets per curve point:
{config.n_simulations}; master RNG seed: {config.master_seed}; analysis namespace:
`{config.analysis_id}`; {len(result.derived_seeds)} purpose-specific seeds; derived-seed
registry SHA256: `{_canonical_hash(result.derived_seeds)}`; simulation config SHA256:
`{simulation_config_sha256(config)}`.

At N=192, simulated power is {pilot_power_text} for Delta tau=0.05
(inverse-variance aggregate across the two architecture strata).
At N=192, simulated power is {pivot_power_text} for Delta tau=0.10
(inverse-variance aggregate; PIVOT-NEG condition of ESC-004 D7.5).

## Locked interpretation

Per-stratum power is the relevant operating characteristic for architecture-specific G3;
aggregate power applies only to the inverse-variance combined estimand. Neither may be
substituted for the other. The sample-size decision remains outcome-blind, and no endpoint,
feature, effect, or scale may be changed after inspecting pilot outcomes.
The main-study design remains **432 new runs** regardless of later pilot outcomes.
"""


def write_power_report(result: PowerSimulationResult, path: str | Path) -> Path:
    """Atomically write :func:`render_power_report` to ``path``."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.tmp")
    temporary.write_text(render_power_report(result), encoding="utf-8")
    temporary.replace(output)
    return output


__all__ = [
    "DEFAULT_STRATA",
    "POWER_REPORT_SCHEMA",
    "PREREGISTERED_EFFECTS",
    "RIDGE_ALPHAS",
    "ClusterStructure",
    "PowerReportLineage",
    "PowerSimulationConfig",
    "PowerSimulationResult",
    "PredictorBlockStructure",
    "ReliabilityEvidence",
    "StratumSpec",
    "allocate_stratum_sizes",
    "calibrate_signal_coefficient",
    "explicit_reliability_evidence",
    "fisher_partial_correlation_sample_size",
    "generate_synthetic_meta",
    "load_reliability_evidence",
    "parse_power_report_lineage",
    "render_power_report",
    "run_power_simulation",
    "simulation_config_sha256",
    "validate_final_power_report",
    "write_power_report",
]
