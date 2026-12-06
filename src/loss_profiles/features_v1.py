"""FEATURES_V1 extraction for long-form perturbation profiles (T12; v1.1 per ESC-004).

The public extractor deliberately produces a wide, one-row-per-run record.  All
predictors start with ``feature_``; lineage and dictionary metadata do not, so
downstream estimators can select predictors without accidentally including
identifiers or version strings.  Sensitivity variants required by ESC-004 D3.3
start with ``sens__`` and are never predictors.

Version 1.1 (ESC-004 D3/D5) adds threshold CDFs of each margin to the marginal
block and named family-B features in per-run quantile form whose constants
(``sigma_mid``, ``tau_d``) are fixed per stratum by rule from DEV profiles
(``scripts/fix_feature_constants.py``) and stored next to the YAML.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Self, TypeAlias

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.utils.config import config_hash

FROZEN_DISTANCES: tuple[str, ...] = (
    "jsd",
    "l2_logits",
    "cos",
    "dmargin",
    "disagree",
    "kl_sym",
)
FROZEN_FAMILY_SIGMAS: dict[str, tuple[float, ...]] = {
    "A": (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3),
    "B": (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0),
}
FROZEN_CDF_SIGMAS: tuple[float, ...] = (0.01, 0.03, 0.1)
FROZEN_CDF_EPSILONS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.5)
FROZEN_CDF_TAUS: tuple[float, ...] = (0.005, 0.01, 0.05, 0.2)
FROZEN_N_DIRECTIONS = 64
DEFAULT_FEATURE_SPEC_PATH = Path("configs/FEATURES_V1.yaml")
FEATURE_GROUP_PREFIXES: dict[str, str] = {
    "marginal": "feature_marginal__",
    "joint": "feature_joint__",
    "multiscale": "feature_multiscale__",
}
SENSITIVITY_PREFIX = "sens__"
STRATUM_FEATURE_TOKEN = "strat"
FEATURES_V1_VERSION = "1.1.0"
STRATA_CONSTANTS_SCHEMA = "FEATURES_V1_strata"
QUADRANT_LABELS: tuple[str, ...] = (
    "loss_le_distance_le",
    "loss_le_distance_gt",
    "loss_gt_distance_le",
    "loss_gt_distance_gt",
)

FeatureScalar: TypeAlias = str | int | float
FeatureRecord: TypeAlias = dict[str, FeatureScalar]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SISpec(_FrozenModel):
    epsilon_loss: float
    tau_distance: float


class PDSpec(_FrozenModel):
    epsilon_loss: float


class QuadrantSpec(_FrozenModel):
    epsilon_loss: float
    tau_distance: float


class CDFSpec(_FrozenModel):
    sigmas: tuple[float, ...]
    epsilon_loss: tuple[float, ...]
    tau_distance: tuple[float, ...]


class JointSpec(_FrozenModel):
    spearman_distances: tuple[str, ...]
    si: SISpec
    pd: PDSpec
    quadrants: QuadrantSpec
    cdf: CDFSpec


class LowRegimeSpec(_FrozenModel):
    max_sigma: float


class HighRegimeSpec(_FrozenModel):
    min_sigma: float


class SlopeRegimeSpec(_FrozenModel):
    low: LowRegimeSpec
    high: HighRegimeSpec


class MultiscaleSpec(_FrozenModel):
    sigma_mid: float
    slope_regimes: SlopeRegimeSpec
    knee_loss: float
    log_floor: float
    knee_not_reached: Literal["largest_sigma"]


class OptionalZSpec(_FrozenModel):
    enabled: bool
    beta: tuple[float, ...]
    gamma: tuple[float, ...]


class NanPolicySpec(_FrozenModel):
    mode: Literal["finite_observations"]
    empty_statistic: float


class MarginalCDFSpec(_FrozenModel):
    """ESC-004 D5.1: threshold CDFs of each margin, in every sigma of A and B."""

    epsilon_loss: tuple[float, ...]
    tau_distance: tuple[float, ...]


class StrataSensitivitySpec(_FrozenModel):
    """ESC-004 D3.3(ii): pooled threshold form reported as sensitivity only."""

    epsilon_loss_quantile: float
    tau_distance_quantile: float


class StrataSpec(_FrozenModel):
    """ESC-004 D3: rules that fix the per-stratum constants of the named features."""

    family: Literal["B"]
    constants_file: str
    sigma_mid_target_q50_loss: float
    high_loss_quantile: float
    low_loss_quantile: float
    quadrant_loss_quantile: float
    tau_d_quantile: float
    sensitivity: StrataSensitivitySpec
    destruction_median_disagreement: float
    destruction_q50_loss: float


class StratumConstants(_FrozenModel):
    """Constants fixed by rule for one stratum (never hand-edited)."""

    sigma_mid: float
    tau_d: float
    sens_epsilon_loss: float
    sens_tau_distance: float
    knee_sigma: float
    destruction_sigmas: tuple[float, ...] = ()

    @property
    def ordinary_sigmas(self) -> tuple[float, ...]:
        """Family-B grid scales that are not destruction anchors (ESC-004 D4.1)."""

        return tuple(
            sigma for sigma in FROZEN_FAMILY_SIGMAS["B"] if sigma not in self.destruction_sigmas
        )

    @property
    def pre_knee_sigmas(self) -> tuple[float, ...]:
        """Family-B grid scales strictly below the stratum knee (ESC-004 D4.2)."""

        return tuple(sigma for sigma in FROZEN_FAMILY_SIGMAS["B"] if sigma < self.knee_sigma)

    @model_validator(mode="after")
    def _finite_and_on_grid(self) -> Self:
        values = (
            self.sigma_mid,
            self.tau_d,
            self.sens_epsilon_loss,
            self.sens_tau_distance,
            self.knee_sigma,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("stratum constants must be finite and non-negative")
        if not any(
            math.isclose(self.sigma_mid, sigma, rel_tol=0.0, abs_tol=1e-15)
            for sigma in FROZEN_FAMILY_SIGMAS["B"]
        ):
            raise ValueError("sigma_mid must be a family-B grid sigma")
        if any(sigma not in FROZEN_FAMILY_SIGMAS["B"] for sigma in self.destruction_sigmas):
            raise ValueError("destruction anchors must be family-B grid sigmas")
        return self


def _same_grid(left: Sequence[float], right: Sequence[float]) -> bool:
    return len(left) == len(right) and bool(
        np.allclose(
            np.asarray(left, dtype=np.float64),
            np.asarray(right, dtype=np.float64),
            rtol=0.0,
            atol=1e-15,
        )
    )


class FeatureSpecV1(_FrozenModel):
    """Validated semantic-versioned representation of ``FEATURES_V1.yaml``."""

    schema_name: Literal["FEATURES_V1"] = Field(alias="schema")
    version: str
    frozen_decision: Literal["FROZEN-06"]
    status: Literal["gng1_working_dictionary"]
    families: dict[str, tuple[float, ...]]
    distances: tuple[str, ...]
    canonical_distance: str
    quantiles: dict[str, float]
    joint: JointSpec
    multiscale: MultiscaleSpec
    optional_z: OptionalZSpec
    nan_policy: NanPolicySpec
    marginal_cdf: MarginalCDFSpec
    strata: StrataSpec
    strata_constants: dict[str, StratumConstants] | None = None

    @field_validator("version")
    @classmethod
    def _semantic_version(cls, value: str) -> str:
        if re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", value) is None:
            raise ValueError("FEATURES_V1 version must be semantic MAJOR.MINOR.PATCH")
        if not value.startswith("1."):
            raise ValueError("FEATURES_V1 requires semantic major version 1")
        return value

    @model_validator(mode="after")
    def _matches_frozen_06(self) -> Self:
        if set(self.families) != set(FROZEN_FAMILY_SIGMAS):
            raise ValueError("FROZEN-06 complete-case families must be exactly A and B")
        for family, expected_grid in FROZEN_FAMILY_SIGMAS.items():
            if not _same_grid(self.families[family], expected_grid):
                raise ValueError(f"family {family} sigma grid differs from FROZEN-04/06")
        if self.distances != FROZEN_DISTANCES:
            raise ValueError("distances must be the six FROZEN-02 distances in frozen order")
        if self.canonical_distance != "jsd":
            raise ValueError("FROZEN-06 canonical joint distance is JSD")
        if set(self.quantiles) != {"q10", "q50", "q90"} or any(
            not math.isclose(self.quantiles[name], expected, rel_tol=0.0, abs_tol=1e-15)
            for name, expected in {"q10": 0.1, "q50": 0.5, "q90": 0.9}.items()
        ):
            raise ValueError("quantiles must be exactly q10/q50/q90")
        if self.joint.spearman_distances != FROZEN_DISTANCES:
            raise ValueError("Spearman features must cover all six frozen distances")
        if not _same_grid(self.joint.cdf.sigmas, FROZEN_CDF_SIGMAS):
            raise ValueError("joint CDF sigma grid differs from FROZEN-06")
        if not _same_grid(self.joint.cdf.epsilon_loss, FROZEN_CDF_EPSILONS):
            raise ValueError("joint CDF epsilon grid differs from FROZEN-06")
        if not _same_grid(self.joint.cdf.tau_distance, FROZEN_CDF_TAUS):
            raise ValueError("joint CDF tau grid differs from FROZEN-06")
        frozen_scalars = (
            (self.joint.si.epsilon_loss, 0.1, "SI epsilon"),
            (self.joint.si.tau_distance, 0.01, "SI tau"),
            (self.joint.pd.epsilon_loss, 0.05, "PD epsilon"),
            (self.joint.quadrants.epsilon_loss, 0.1, "quadrant epsilon"),
            (self.joint.quadrants.tau_distance, 0.01, "quadrant tau"),
            (self.multiscale.sigma_mid, 0.03, "sigma_mid"),
            (self.multiscale.slope_regimes.low.max_sigma, 0.03, "low regime"),
            (self.multiscale.slope_regimes.high.min_sigma, 0.03, "high regime"),
            (self.multiscale.knee_loss, 0.1, "knee threshold"),
        )
        for actual, expected_scalar, label in frozen_scalars:
            if not math.isclose(actual, expected_scalar, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"{label} differs from provisional FROZEN-06 value")
        if self.multiscale.log_floor <= 0.0:
            raise ValueError("multiscale log_floor must be positive")
        if not _same_grid(self.optional_z.beta, (1.0, 10.0, 100.0)):
            raise ValueError("optional Z beta grid differs from FROZEN-06")
        if not _same_grid(self.optional_z.gamma, (0.0, 10.0, 100.0)):
            raise ValueError("optional Z gamma grid differs from FROZEN-06")
        if not math.isfinite(self.nan_policy.empty_statistic):
            raise ValueError("empty_statistic must be finite")
        if self.version != FEATURES_V1_VERSION:
            raise ValueError(f"this extractor implements FEATURES_V1 {FEATURES_V1_VERSION}")
        if not _same_grid(self.marginal_cdf.epsilon_loss, FROZEN_CDF_EPSILONS):
            raise ValueError("marginal CDF epsilons must equal the frozen CDF grid (ESC-004 D5)")
        if not _same_grid(self.marginal_cdf.tau_distance, FROZEN_CDF_TAUS):
            raise ValueError("marginal CDF taus must equal the frozen CDF grid (ESC-004 D5)")
        strata_rules = (
            (self.strata.sigma_mid_target_q50_loss, 0.05, "sigma_mid target"),
            (self.strata.high_loss_quantile, 0.75, "SI conditioning quantile"),
            (self.strata.low_loss_quantile, 0.25, "PD conditioning quantile"),
            (self.strata.quadrant_loss_quantile, 0.5, "quadrant loss quantile"),
            (self.strata.tau_d_quantile, 0.5, "tau_d quantile"),
            (self.strata.sensitivity.epsilon_loss_quantile, 0.5, "sensitivity epsilon"),
            (self.strata.sensitivity.tau_distance_quantile, 0.25, "sensitivity tau"),
            (self.strata.destruction_median_disagreement, 0.5, "destruction disagreement"),
            (self.strata.destruction_q50_loss, 1.0, "destruction q50 loss"),
        )
        for actual, expected_rule, label in strata_rules:
            if not math.isclose(actual, expected_rule, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"{label} differs from ESC-004 D3/D4")
        return self

    @classmethod
    def from_yaml(
        cls, path: str | Path = DEFAULT_FEATURE_SPEC_PATH, *, with_constants: bool = True
    ) -> FeatureSpecV1:
        source = Path(path)
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise TypeError(f"feature specification {source} must contain a mapping")
        payload = dict(raw)
        if "strata_constants" in payload:
            raise ValueError("stratum constants are fixed by rule in their own file, not the YAML")
        strata = payload.get("strata")
        if with_constants and isinstance(strata, Mapping) and "constants_file" in strata:
            constants_path = source.parent / str(strata["constants_file"])
            if constants_path.is_file():
                payload["strata_constants"] = load_strata_constants(constants_path)
        return cls.model_validate(payload)

    def stratum_constants(self, stratum: str) -> StratumConstants:
        """Return the rule-fixed constants of ``stratum`` or fail before extraction."""

        if self.strata_constants is None:
            raise ValueError(
                "FEATURES_V1 stratum constants are not fixed; run scripts/fix_feature_constants.py"
            )
        try:
            return self.strata_constants[stratum]
        except KeyError as error:
            raise ValueError(f"no FEATURES_V1 stratum constants for {stratum!r}") from error

    @property
    def spec_hash(self) -> str:
        return config_hash(self.model_dump(mode="python", round_trip=True, by_alias=True))


def load_strata_constants(path: str | Path) -> dict[str, dict[str, object]]:
    """Read the per-stratum constants written by ``scripts/fix_feature_constants.py``."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema") != STRATA_CONSTANTS_SCHEMA:
        raise ValueError(f"{path} is not a {STRATA_CONSTANTS_SCHEMA} file")
    strata = payload.get("strata")
    if not isinstance(strata, Mapping) or not strata:
        raise ValueError(f"{path} contains no strata")
    fields = ("sigma_mid", "tau_d", "sens_epsilon_loss", "sens_tau_distance", "knee_sigma")
    constants: dict[str, dict[str, object]] = {}
    for stratum, values in strata.items():
        if not isinstance(values, Mapping):
            raise ValueError(f"{path} stratum {stratum!r} is not an object")
        entry: dict[str, object] = {name: float(values[name]) for name in fields}
        entry["destruction_sigmas"] = tuple(float(sigma) for sigma in values["destruction_sigmas"])
        constants[str(stratum)] = entry
    return constants


def load_feature_spec(
    path: str | Path = DEFAULT_FEATURE_SPEC_PATH, *, with_constants: bool = True
) -> FeatureSpecV1:
    """Load and fully validate the feature dictionary and, by default, its stratum constants.

    ``with_constants=False`` loads only the rules, as needed to (re)fix the constants.
    """

    return FeatureSpecV1.from_yaml(path, with_constants=with_constants)


def _number_token(value: float) -> str:
    rendered = format(float(value), ".12g").lower()
    return rendered.replace("-", "m").replace("+", "").replace(".", "p")


def _feature_name(group: str, *parts: str) -> str:
    return f"feature_{group}__" + "__".join(parts)


def feature_groups(columns: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Partition wide names into the three CV blocks plus the non-predictor sensitivity block."""

    names = tuple(str(column) for column in columns)
    groups = {
        group: tuple(sorted(name for name in names if name.startswith(prefix)))
        for group, prefix in FEATURE_GROUP_PREFIXES.items()
    }
    groups["sensitivity"] = tuple(
        sorted(name for name in names if name.startswith(SENSITIVITY_PREFIX))
    )
    return groups


def _finite(values: pd.Series) -> np.ndarray:
    try:
        array = values.to_numpy(dtype=np.float64, copy=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"profile metric {values.name!r} must be numeric") from error
    return np.asarray(array[np.isfinite(array)], dtype=np.float64)


def _finite_pair(left: pd.Series, right: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    try:
        left_values = left.to_numpy(dtype=np.float64, copy=False)
        right_values = right.to_numpy(dtype=np.float64, copy=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"profile metrics {left.name!r}/{right.name!r} must be numeric") from error
    mask = np.isfinite(left_values) & np.isfinite(right_values)
    return (
        np.asarray(left_values[mask], dtype=np.float64),
        np.asarray(right_values[mask], dtype=np.float64),
    )


def _quantile(values: pd.Series, probability: float, empty: float) -> float:
    finite = _finite(values)
    return empty if finite.size == 0 else float(np.quantile(finite, probability, method="linear"))


def _spearman(left: pd.Series, right: pd.Series, empty: float) -> float:
    x, y = _finite_pair(left, right)
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return empty
    rank_x = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    rank_y = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    correlation = float(np.corrcoef(rank_x, rank_y)[0, 1])
    return correlation if math.isfinite(correlation) else empty


def _sigma_mask(values: pd.Series, sigma: float) -> np.ndarray:
    numeric = values.to_numpy(dtype=np.float64, copy=False)
    return np.asarray(
        np.isclose(numeric, sigma, rtol=0.0, atol=max(1e-15, abs(sigma) * 1e-12)),
        dtype=np.bool_,
    )


def _profile_hash(frame: pd.DataFrame) -> str:
    columns = sorted(str(column) for column in frame.columns)
    sort_columns = [
        name for name in ("run_id", "family", "sigma", "delta_idx", "replicate_id") if name in frame
    ]
    ordered = frame.loc[:, columns]
    if sort_columns:
        ordered = frame.sort_values(sort_columns, kind="stable").loc[:, columns]
    digest = hashlib.sha256("\x1f".join(columns).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def _lineage_value(frame: pd.DataFrame, column: str) -> str:
    if frame[column].isna().any():
        raise ValueError(f"profile contains missing {column} lineage")
    values = frame[column].dropna().astype(str).unique()
    if len(values) != 1 or not values[0]:
        raise ValueError(f"profile must contain exactly one non-empty {column}")
    return str(values[0])


def validate_feature_profile(
    frame: pd.DataFrame, spec: FeatureSpecV1, *, n_directions: int = FROZEN_N_DIRECTIONS
) -> tuple[pd.DataFrame, str]:
    """Validate lineage and the exact canonical A/B key space (64 directions unless the
    reliability curve truncates to ``delta_idx < n_directions``)."""

    if isinstance(n_directions, bool) or not 1 <= int(n_directions) <= FROZEN_N_DIRECTIONS:
        raise ValueError(f"n_directions must lie in 1..{FROZEN_N_DIRECTIONS}")
    n_directions = int(n_directions)
    required = {
        "run_id",
        "family",
        "sigma",
        "delta_idx",
        "replicate_id",
        "delta_loss",
        "config_hash",
        "code_sha",
        *spec.distances,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"profile lacks frozen columns: {missing}")
    if frame.empty:
        raise ValueError("cannot extract features from an empty profile")
    run_id = _lineage_value(frame, "run_id")
    _lineage_value(frame, "config_hash")
    _lineage_value(frame, "code_sha")
    duplicate_key = ["run_id", "family", "sigma", "delta_idx", "replicate_id"]
    if frame.duplicated(duplicate_key).any():
        raise ValueError("profile contains duplicate perturbation keys")
    canonical = frame.loc[pd.to_numeric(frame["replicate_id"], errors="coerce") == 0].copy()
    if canonical.empty:
        raise ValueError("profile has no canonical replicate_id=0")
    canonical["family"] = canonical["family"].astype(str).str.upper()
    for family, sigmas in spec.families.items():
        family_rows = canonical.loc[canonical["family"] == family]
        if family_rows.empty:
            raise ValueError(f"profile lacks frozen family {family}")
        for sigma in sigmas:
            cell = family_rows.loc[_sigma_mask(family_rows["sigma"], sigma)]
            if cell.empty:
                raise ValueError(f"profile lacks frozen cell family={family}, sigma={sigma:g}")
            numeric_indices = pd.to_numeric(cell["delta_idx"], errors="coerce")
            if (
                numeric_indices.isna().any()
                or not np.equal(
                    numeric_indices.to_numpy(dtype=np.float64),
                    numeric_indices.to_numpy(dtype=np.int64),
                ).all()
            ):
                raise ValueError(
                    f"profile has invalid delta_idx in family={family}, sigma={sigma:g}"
                )
            observed = set(numeric_indices.astype(int))
            expected = set(range(n_directions))
            if observed != expected or len(cell) != n_directions:
                raise ValueError(
                    f"profile cell family={family}, sigma={sigma:g} must contain exactly "
                    f"delta_idx=0..{n_directions - 1}"
                )
    return canonical, run_id


def _cell(frame: pd.DataFrame, family: str, sigma: float) -> pd.DataFrame:
    family_mask = frame["family"].astype(str).str.upper() == family
    return frame.loc[family_mask & _sigma_mask(frame["sigma"], sigma)]


def _add_marginal_features(
    record: FeatureRecord,
    frame: pd.DataFrame,
    spec: FeatureSpecV1,
    medians: dict[tuple[str, float, str], float],
) -> None:
    empty = spec.nan_policy.empty_statistic
    metrics = ("delta_loss", *spec.distances)
    for family, sigmas in spec.families.items():
        family_token = family.lower()
        for sigma in sigmas:
            group = _cell(frame, family, sigma)
            sigma_token = f"sigma_{_number_token(sigma)}"
            for metric in metrics:
                for label, probability in spec.quantiles.items():
                    value = _quantile(group[metric], probability, empty)
                    record[_feature_name("marginal", family_token, sigma_token, metric, label)] = (
                        value
                    )
                    if label == "q50":
                        medians[(family, sigma, metric)] = value


def _add_marginal_cdf_features(
    record: FeatureRecord, frame: pd.DataFrame, spec: FeatureSpecV1
) -> None:
    """ESC-004 D5.1: P[delta_loss <= epsilon] and P[JSD <= tau] in every family and sigma."""

    empty = spec.nan_policy.empty_statistic
    for family, sigmas in spec.families.items():
        family_token = family.lower()
        for sigma in sigmas:
            group = _cell(frame, family, sigma)
            sigma_token = f"sigma_{_number_token(sigma)}"
            loss = _finite(group["delta_loss"])
            distance = _finite(group[spec.canonical_distance])
            for epsilon in spec.marginal_cdf.epsilon_loss:
                value = empty if loss.size == 0 else float(np.mean(loss <= epsilon))
                record[
                    _feature_name(
                        "marginal",
                        family_token,
                        sigma_token,
                        "cdf_loss",
                        f"epsilon_{_number_token(epsilon)}",
                    )
                ] = value
            for tau in spec.marginal_cdf.tau_distance:
                value = empty if distance.size == 0 else float(np.mean(distance <= tau))
                record[
                    _feature_name(
                        "marginal",
                        family_token,
                        sigma_token,
                        "cdf_distance",
                        f"tau_{_number_token(tau)}",
                    )
                ] = value


def _stratum_feature_name(*parts: str) -> str:
    return _feature_name("joint", "b", STRATUM_FEATURE_TOKEN, *parts)


def _sensitivity_name(*parts: str) -> str:
    return SENSITIVITY_PREFIX + "__".join(("joint", "b", STRATUM_FEATURE_TOKEN, *parts))


def _add_stratum_features(
    record: FeatureRecord, frame: pd.DataFrame, spec: FeatureSpecV1, stratum: str
) -> dict[str, int]:
    """ESC-004 D3.2: named family-B features at the stratum's sigma_mid in quantile form.

    SI := P[JSD <= tau_d | delta_loss >= q75_run], PD := E[JSD | delta_loss <= q25_run],
    quadrant masses with cuts (q50_run(delta_loss), tau_d), and Spearman rho(delta_loss, JSD).
    The D3.3(ii) threshold form with pooled constants is written with the ``sens__`` prefix,
    together with its support counts: an empty conditioning set yields the frozen sentinel and a
    zero support, so the report can count unsupported runs.  Returns all support counts.
    """

    constants = spec.stratum_constants(stratum)
    rules = spec.strata
    empty = spec.nan_policy.empty_statistic
    group = _cell(frame, rules.family, constants.sigma_mid)
    loss, distance = _finite_pair(group["delta_loss"], group[spec.canonical_distance])
    supports = {"si_q_support": 0, "pd_q_support": 0, "sens_si_support": 0, "sens_pd_support": 0}
    if loss.size == 0:
        record[_stratum_feature_name("si_q")] = empty
        record[_stratum_feature_name("pd_q")] = empty
        record[_stratum_feature_name("rho_jsd")] = empty
        for label in QUADRANT_LABELS:
            record[_stratum_feature_name(f"quadrant_{label}")] = empty
        record[_sensitivity_name("si_threshold")] = empty
        record[_sensitivity_name("pd_threshold")] = empty
        record[_sensitivity_name("si_threshold_support")] = 0
        record[_sensitivity_name("pd_threshold_support")] = 0
        return supports

    high = loss >= float(np.quantile(loss, rules.high_loss_quantile, method="linear"))
    low = loss <= float(np.quantile(loss, rules.low_loss_quantile, method="linear"))
    supports["si_q_support"] = int(np.count_nonzero(high))
    supports["pd_q_support"] = int(np.count_nonzero(low))
    record[_stratum_feature_name("si_q")] = float(np.mean(distance[high] <= constants.tau_d))
    record[_stratum_feature_name("pd_q")] = float(np.mean(distance[low]))
    record[_stratum_feature_name("rho_jsd")] = _spearman(
        pd.Series(loss), pd.Series(distance), empty
    )
    loss_le = loss <= float(np.quantile(loss, rules.quadrant_loss_quantile, method="linear"))
    distance_le = distance <= constants.tau_d
    masks = (
        loss_le & distance_le,
        loss_le & ~distance_le,
        ~loss_le & distance_le,
        ~loss_le & ~distance_le,
    )
    for label, mask in zip(QUADRANT_LABELS, masks, strict=True):
        record[_stratum_feature_name(f"quadrant_{label}")] = float(np.mean(mask))

    sens_high = loss > constants.sens_epsilon_loss
    sens_low = loss <= constants.sens_epsilon_loss
    supports["sens_si_support"] = int(np.count_nonzero(sens_high))
    supports["sens_pd_support"] = int(np.count_nonzero(sens_low))
    record[_sensitivity_name("si_threshold")] = (
        float(np.mean(distance[sens_high] <= constants.sens_tau_distance))
        if sens_high.any()
        else empty
    )
    record[_sensitivity_name("pd_threshold")] = (
        float(np.mean(distance[sens_low])) if sens_low.any() else empty
    )
    record[_sensitivity_name("si_threshold_support")] = supports["sens_si_support"]
    record[_sensitivity_name("pd_threshold_support")] = supports["sens_pd_support"]
    return supports


def _add_joint_summary(
    record: FeatureRecord,
    group: pd.DataFrame,
    spec: FeatureSpecV1,
    family: str,
    sigma: float,
) -> None:
    empty = spec.nan_policy.empty_statistic
    prefix = (family.lower(), f"sigma_{_number_token(sigma)}")
    loss = group["delta_loss"]
    for distance in spec.joint.spearman_distances:
        record[_feature_name("joint", *prefix, "rho", distance)] = _spearman(
            loss, group[distance], empty
        )

    distance_values = group[spec.canonical_distance]
    loss_si, distance_si = _finite_pair(loss, distance_values)
    si_denominator = loss_si > spec.joint.si.epsilon_loss
    si = (
        empty
        if not bool(si_denominator.any())
        else float(np.mean(distance_si[si_denominator] <= spec.joint.si.tau_distance))
    )
    record[_feature_name("joint", *prefix, "si")] = si

    loss_pd, distance_pd = _finite_pair(loss, distance_values)
    pd_mask = loss_pd <= spec.joint.pd.epsilon_loss
    pd_value = empty if not bool(pd_mask.any()) else float(np.mean(distance_pd[pd_mask]))
    record[_feature_name("joint", *prefix, "pd")] = pd_value

    loss_q, distance_q = _finite_pair(loss, distance_values)
    loss_low = loss_q <= spec.joint.quadrants.epsilon_loss
    distance_low = distance_q <= spec.joint.quadrants.tau_distance
    quadrants = {
        "loss_le_distance_le": loss_low & distance_low,
        "loss_le_distance_gt": loss_low & ~distance_low,
        "loss_gt_distance_le": ~loss_low & distance_low,
        "loss_gt_distance_gt": ~loss_low & ~distance_low,
    }
    for label, mask in quadrants.items():
        probability = empty if loss_q.size == 0 else float(np.mean(mask))
        record[_feature_name("joint", *prefix, "quadrant", label)] = probability


def _add_cdf_features(
    record: FeatureRecord,
    group: pd.DataFrame,
    spec: FeatureSpecV1,
    family: str,
    sigma: float,
) -> None:
    empty = spec.nan_policy.empty_statistic
    loss, distance = _finite_pair(group["delta_loss"], group[spec.canonical_distance])
    prefix = (family.lower(), f"sigma_{_number_token(sigma)}", "cdf")
    for epsilon in spec.joint.cdf.epsilon_loss:
        for tau in spec.joint.cdf.tau_distance:
            probability = (
                empty if loss.size == 0 else float(np.mean((loss <= epsilon) & (distance <= tau)))
            )
            record[
                _feature_name(
                    "joint",
                    *prefix,
                    f"epsilon_{_number_token(epsilon)}",
                    f"tau_{_number_token(tau)}",
                )
            ] = probability


def _slope(sigmas: Sequence[float], medians: Sequence[float], floor: float, empty: float) -> float:
    if len(sigmas) < 2:
        return empty
    x = np.log(np.asarray(sigmas, dtype=np.float64))
    y = np.log(np.maximum(np.asarray(medians, dtype=np.float64), floor))
    centered_x = x - x.mean()
    denominator = float(centered_x @ centered_x)
    if denominator <= 0.0:
        return empty
    value = float(centered_x @ (y - y.mean()) / denominator)
    return value if math.isfinite(value) else empty


def _add_multiscale_features(
    record: FeatureRecord,
    spec: FeatureSpecV1,
    medians: Mapping[tuple[str, float, str], float],
) -> None:
    empty = spec.nan_policy.empty_statistic
    for family, sigma_grid in spec.families.items():
        family_token = family.lower()
        loss_medians = [medians[(family, sigma, "delta_loss")] for sigma in sigma_grid]
        low_pairs = [
            (sigma, median)
            for sigma, median in zip(sigma_grid, loss_medians, strict=True)
            if sigma <= spec.multiscale.slope_regimes.low.max_sigma
        ]
        high_pairs = [
            (sigma, median)
            for sigma, median in zip(sigma_grid, loss_medians, strict=True)
            if sigma >= spec.multiscale.slope_regimes.high.min_sigma
        ]
        for label, pairs in (("low", low_pairs), ("high", high_pairs)):
            record[_feature_name("multiscale", family_token, "loss_slope", label)] = _slope(
                [pair[0] for pair in pairs],
                [pair[1] for pair in pairs],
                spec.multiscale.log_floor,
                empty,
            )
        reached = [
            sigma
            for sigma, median in zip(sigma_grid, loss_medians, strict=True)
            if median > spec.multiscale.knee_loss
        ]
        knee = reached[0] if reached else sigma_grid[-1]
        record[_feature_name("multiscale", family_token, "loss_knee_sigma")] = float(knee)

        log_sigmas = np.log(np.asarray(sigma_grid, dtype=np.float64))
        for distance in spec.distances:
            distance_medians = np.asarray(
                [medians[(family, sigma, distance)] for sigma in sigma_grid],
                dtype=np.float64,
            )
            auc = float(np.trapezoid(distance_medians, log_sigmas))
            record[_feature_name("multiscale", family_token, "auc_log_sigma", distance)] = (
                auc if math.isfinite(auc) else empty
            )


def _add_optional_z(record: FeatureRecord, frame: pd.DataFrame, spec: FeatureSpecV1) -> None:
    if not spec.optional_z.enabled:
        return
    empty = spec.nan_policy.empty_statistic
    for family, sigmas in spec.families.items():
        for sigma in sigmas:
            group = _cell(frame, family, sigma)
            loss, distance = _finite_pair(group["delta_loss"], group[spec.canonical_distance])
            for beta in spec.optional_z.beta:
                for gamma in spec.optional_z.gamma:
                    if loss.size == 0:
                        value = empty
                    else:
                        exponent = np.clip(-beta * loss - gamma * distance, -745.0, 709.0)
                        value = float(np.mean(np.exp(exponent)))
                        if not math.isfinite(value):
                            value = empty
                    record[
                        _feature_name(
                            "joint",
                            family.lower(),
                            f"sigma_{_number_token(sigma)}",
                            "z",
                            f"beta_{_number_token(beta)}",
                            f"gamma_{_number_token(gamma)}",
                        )
                    ] = value


def _availability_metadata(
    frame: pd.DataFrame, spec: FeatureSpecV1, stratum_supports: Mapping[str, int]
) -> str:
    """Record finite/support counts so the frozen zero sentinel is never ambiguous."""

    payload: dict[str, dict[str, int]] = {"B:strat": dict(stratum_supports)}
    for family, sigmas in spec.families.items():
        for sigma in sigmas:
            group = _cell(frame, family, sigma)
            loss, distance = _finite_pair(group["delta_loss"], group[spec.canonical_distance])
            key = f"{family}:sigma={format(float(sigma), '.12g')}"
            counts = {
                metric: int(_finite(group[metric]).size)
                for metric in ("delta_loss", *spec.distances)
            }
            counts["si_support"] = int(np.count_nonzero(loss > spec.joint.si.epsilon_loss))
            counts["pd_support"] = int(np.count_nonzero(loss <= spec.joint.pd.epsilon_loss))
            counts["joint_pair_support"] = int(min(loss.size, distance.size))
            payload[key] = counts
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def extract_features_frame(
    profile: pd.DataFrame,
    spec: FeatureSpecV1,
    *,
    stratum: str,
    n_directions: int = FROZEN_N_DIRECTIONS,
) -> FeatureRecord:
    """Extract one finite, wide FEATURES_V1 record from a single-run profile.

    ``stratum`` selects the rule-fixed constants of the named family-B features (ESC-004 D3).
    ``n_directions`` below 64 is only for the reliability curve (AMD-003 B9), which truncates
    the profile to ``delta_idx < n_directions``.
    """

    frame, run_id = validate_feature_profile(profile.copy(), spec, n_directions=n_directions)
    record: FeatureRecord = {
        "run_id": run_id,
        "stratum": str(stratum),
        "config_hash": _lineage_value(frame, "config_hash"),
        "code_sha": _lineage_value(frame, "code_sha"),
        "features_version": spec.version,
        "features_spec_hash": spec.spec_hash,
        "profile_hash": _profile_hash(frame),
        "replicate_id": 0,
        "profile_n_rows": len(frame),
    }
    medians: dict[tuple[str, float, str], float] = {}
    _add_marginal_features(record, frame, spec, medians)
    _add_marginal_cdf_features(record, frame, spec)
    supports = _add_stratum_features(record, frame, spec, str(stratum))
    record["features_availability_json"] = _availability_metadata(frame, spec, supports)
    for family, sigmas in spec.families.items():
        for sigma in sigmas:
            group = _cell(frame, family, sigma)
            _add_joint_summary(record, group, spec, family, sigma)
            if any(
                math.isclose(sigma, cdf_sigma, rel_tol=0.0, abs_tol=1e-15)
                for cdf_sigma in spec.joint.cdf.sigmas
            ):
                _add_cdf_features(record, group, spec, family, sigma)
    _add_multiscale_features(record, spec, medians)
    _add_optional_z(record, frame, spec)

    invalid = [
        name
        for name, value in record.items()
        if name.startswith("feature_") and not math.isfinite(float(value))
    ]
    if invalid:
        raise RuntimeError(f"FEATURES_V1 produced non-finite predictors: {invalid[:5]}")
    return record


def extract_features(
    profile_parquet: str | Path,
    spec: FeatureSpecV1 | None = None,
    *,
    stratum: str,
) -> FeatureRecord:
    """Extract FEATURES_V1 from one profile Parquet (the frozen plan API)."""

    resolved_spec = load_feature_spec() if spec is None else spec
    return extract_features_frame(pd.read_parquet(profile_parquet), resolved_spec, stratum=stratum)


def _read_profile_sources(
    sources: pd.DataFrame | str | Path | Sequence[str | Path],
) -> pd.DataFrame:
    if isinstance(sources, pd.DataFrame):
        return sources.copy()
    paths: list[Path]
    if isinstance(sources, (str, Path)):
        path = Path(sources)
        paths = sorted(path.glob("raw_*.parquet")) if path.is_dir() else [path]
    else:
        paths = [Path(path) for path in sources]
    if not paths:
        raise ValueError("no profile Parquet files were supplied")
    frames = [pd.read_parquet(path) for path in paths]
    return pd.concat(frames, ignore_index=True)


def extract_feature_table(
    sources: pd.DataFrame | str | Path | Sequence[str | Path],
    spec: FeatureSpecV1 | None = None,
    *,
    strata: Mapping[str, str],
) -> pd.DataFrame:
    """Extract one wide feature row per run; ``strata`` maps every run_id to its stratum."""

    resolved_spec = load_feature_spec() if spec is None else spec
    profiles = _read_profile_sources(sources)
    if "run_id" not in profiles:
        raise ValueError("profiles lack run_id")
    run_ids = sorted(profiles["run_id"].astype(str).unique())
    unmapped = [run_id for run_id in run_ids if run_id not in strata]
    if unmapped:
        raise ValueError(f"profiles lack a stratum mapping for runs: {unmapped[:5]}")
    records = [
        extract_features_frame(group.copy(), resolved_spec, stratum=strata[str(run_id)])
        for run_id, group in profiles.groupby("run_id", sort=True, dropna=False)
    ]
    table = pd.DataFrame.from_records(records)
    if table.empty or table["run_id"].duplicated().any():
        raise RuntimeError("feature extraction did not produce exactly one row per run")
    metadata = [
        "run_id",
        "stratum",
        "config_hash",
        "code_sha",
        "features_version",
        "features_spec_hash",
        "profile_hash",
        "replicate_id",
        "profile_n_rows",
        "features_availability_json",
    ]
    predictors = sorted(column for column in table if column.startswith("feature_"))
    sensitivity = sorted(column for column in table if column.startswith(SENSITIVITY_PREFIX))
    return (
        table.loc[:, [*metadata, *predictors, *sensitivity]]
        .sort_values("run_id")
        .reset_index(drop=True)
    )


def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_feature_table(
    sources: pd.DataFrame | str | Path | Sequence[str | Path],
    output_path: str | Path = "artifacts/metrics/features.parquet",
    *,
    spec: FeatureSpecV1 | None = None,
    strata: Mapping[str, str],
    resume: bool = True,
) -> Path:
    """Atomically materialize or resume the one-row-per-run feature table."""

    destination = Path(output_path)
    additions = extract_feature_table(sources, spec, strata=strata)
    combined = additions
    if resume and destination.exists():
        existing = pd.read_parquet(destination)
        if "run_id" not in existing or existing["run_id"].duplicated().any():
            raise ValueError("existing features table violates one-row-per-run")
        shared = set(existing["run_id"].astype(str)) & set(additions["run_id"].astype(str))
        lineage = ("stratum", "config_hash", "code_sha", "features_version", "features_spec_hash")
        for run_id in shared:
            old = existing.loc[existing["run_id"].astype(str) == run_id].iloc[0]
            new = additions.loc[additions["run_id"].astype(str) == run_id].iloc[0]
            if any(str(old[column]) != str(new[column]) for column in lineage):
                raise ValueError(f"resume lineage conflict for feature run {run_id}")
        retained = existing.loc[~existing["run_id"].astype(str).isin(shared)]
        if set(retained.columns) != set(additions.columns):
            if not retained.empty:
                raise ValueError("existing and new feature dictionaries have different columns")
            retained = retained.reindex(columns=additions.columns)
        combined = pd.concat((retained.loc[:, additions.columns], additions), ignore_index=True)
    combined = combined.sort_values("run_id", kind="stable").reset_index(drop=True)
    if combined["run_id"].duplicated().any():
        raise RuntimeError("resumed feature table contains duplicate runs")
    if destination.exists():
        current = pd.read_parquet(destination)
        if list(current.columns) == list(combined.columns) and current.equals(combined):
            return destination
    _atomic_write(combined, destination)
    return destination


__all__ = [
    "DEFAULT_FEATURE_SPEC_PATH",
    "FEATURES_V1_VERSION",
    "FEATURE_GROUP_PREFIXES",
    "FROZEN_CDF_EPSILONS",
    "FROZEN_CDF_SIGMAS",
    "FROZEN_CDF_TAUS",
    "FROZEN_DISTANCES",
    "FROZEN_FAMILY_SIGMAS",
    "FROZEN_N_DIRECTIONS",
    "QUADRANT_LABELS",
    "SENSITIVITY_PREFIX",
    "STRATA_CONSTANTS_SCHEMA",
    "STRATUM_FEATURE_TOKEN",
    "FeatureRecord",
    "FeatureSpecV1",
    "StratumConstants",
    "extract_feature_table",
    "extract_features",
    "extract_features_frame",
    "feature_groups",
    "load_feature_spec",
    "load_strata_constants",
    "validate_feature_profile",
    "write_feature_table",
]
