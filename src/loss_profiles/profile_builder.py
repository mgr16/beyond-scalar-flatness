"""Long-form, resume-safe multiscale profile construction (T08)."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from src.functional_metrics.fused_eval import (
    BaseOutputs,
    FixedBatch,
    LossSpec,
    compute_base_outputs,
    evaluate_perturbation,
)
from src.perturbations.direction_bank import DEFAULT_MASTER_SEED, DirectionBank
from src.perturbations.families import (
    AbsoluteIsotropic,
    DiagonalFisher,
    FisherLike,
    PerturbationFamily,
    RelativeLayerwise,
    make_family,
)

ABSOLUTE_SIGMAS: tuple[float, ...] = (
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    1e-1,
    3e-1,
)
RELATIVE_SIGMAS: tuple[float, ...] = (
    0.001,
    0.003,
    0.01,
    0.03,
    0.1,
    0.3,
    0.5,
    1.0,
)

PROFILE_KEY: tuple[str, ...] = (
    "run_id",
    "family",
    "sigma",
    "delta_idx",
    "replicate_id",
)
METRIC_COLUMNS: tuple[str, ...] = (
    "delta_loss",
    "jsd",
    "l2_logits",
    "cos",
    "dmargin",
    "disagree",
    "kl_sym",
)
PROFILE_COLUMNS: tuple[str, ...] = (
    *PROFILE_KEY,
    *METRIC_COLUMNS,
    "config_hash",
    "code_sha",
)

RuntimeResolver = Callable[[str, "ProfileConfig"], Mapping[str, Any] | tuple[Any, ...]]
ModelFactory = Callable[..., nn.Module]


@dataclass(slots=True)
class ProfileConfig:
    """Runtime and provenance configuration for :func:`build_profile`.

    Unit/integration callers can provide ``model`` and fixed batches directly.
    Queue/CLI callers can instead supply ``runtime_resolver`` or a
    ``model_factory`` plus checkpoint.  The scientific defaults remain the
    frozen A/B grids and 64 common-random-number directions.
    """

    model: nn.Module | None = None
    train_eval: FixedBatch | tuple[Any, Tensor] | None = None
    probe: FixedBatch | tuple[Any, None] | None = None
    loss_spec: LossSpec | Callable[[Tensor, Tensor], Tensor] | Mapping[str, Any] = field(
        default_factory=LossSpec
    )
    output_path: str | Path | None = None
    families: Sequence[str | PerturbationFamily] = ("A", "B")
    sigmas: Mapping[str, Sequence[float]] | None = None
    n_directions: int = 64
    replicate_id: int = 0
    replicate_ids: Sequence[int] | None = None
    master_seed: int = DEFAULT_MASTER_SEED
    direction_seeds: Mapping[int, Sequence[int]] | None = None
    fisher_diag: FisherLike | None = None
    base_outputs: BaseOutputs | None = None
    resume: bool = True
    write_every: int = 64
    n_bootstrap: int = 200
    bootstrap_path: str | Path | None = None
    bootstrap_seed: int | None = None
    config_hash: str | None = None
    code_sha: str | None = None
    runtime_resolver: RuntimeResolver | None = None
    model_factory: ModelFactory | None = None
    checkpoint_path: str | Path | None = None
    checkpoint_strict: bool = True
    device: str | torch.device | None = None

    def __post_init__(self) -> None:
        if isinstance(self.loss_spec, Mapping):
            self.loss_spec = LossSpec(**dict(self.loss_spec))
        if self.n_directions <= 0:
            raise ValueError("n_directions must be positive (FROZEN-05 default is 64)")
        if self.write_every <= 0:
            raise ValueError("write_every must be positive")
        if self.n_bootstrap < 0 or self.n_bootstrap == 1:
            raise ValueError("n_bootstrap must be zero (disabled) or at least 2")
        replicate_ids = self.resolved_replicate_ids()
        if len(set(replicate_ids)) != len(replicate_ids) or any(x < 0 for x in replicate_ids):
            raise ValueError("replicate ids must be unique non-negative integers")

    def resolved_replicate_ids(self) -> tuple[int, ...]:
        values = self.replicate_ids if self.replicate_ids is not None else (self.replicate_id,)
        return tuple(int(value) for value in values)

    def resolved_output_path(self, run_id: str) -> Path:
        if self.output_path is None:
            return Path("artifacts/profiles") / f"raw_{run_id}.parquet"
        rendered = str(self.output_path).format(run_id=run_id)
        return Path(rendered)

    def resolved_bootstrap_path(self, profile_path: Path) -> Path:
        if self.bootstrap_path is not None:
            return Path(str(self.bootstrap_path).format(run_id=profile_path.stem))
        return profile_path.with_name(f"{profile_path.stem}_bootstrap.parquet")


def _family_name(spec: str | PerturbationFamily) -> str:
    return spec.strip().upper() if isinstance(spec, str) else str(spec.name).upper()


def _families(cfg: ProfileConfig) -> tuple[PerturbationFamily, ...]:
    result: list[PerturbationFamily] = []
    names: set[str] = set()
    for item in cfg.families:
        family = make_family(item, fisher_diag=cfg.fisher_diag) if isinstance(item, str) else item
        name = str(family.name).upper()
        if name in names:
            raise ValueError(f"duplicate perturbation family {name}")
        names.add(name)
        result.append(family)
    if not result:
        raise ValueError("at least one perturbation family is required")
    return tuple(result)


def _sigma_grid(cfg: ProfileConfig, family_name: str) -> tuple[float, ...]:
    name = family_name.upper()
    configured: Sequence[float] | None = None
    if cfg.sigmas is not None:
        configured = cfg.sigmas.get(name)
        if configured is None:
            configured = cfg.sigmas.get(name.lower())
    if configured is None:
        configured = ABSOLUTE_SIGMAS if name == "A" else RELATIVE_SIGMAS
    values = tuple(float(value) for value in configured)
    if not values or any(not np.isfinite(value) or value < 0 for value in values):
        raise ValueError(f"invalid sigma grid for family {family_name}")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate sigma in grid for family {family_name}")
    return values


def _derived_config_hash(run_id: str, cfg: ProfileConfig) -> str:
    if cfg.config_hash:
        return str(cfg.config_hash)
    loss = cfg.loss_spec
    loss_payload = (
        {
            "name": loss.normalized_name,
            "label_smoothing": loss.label_smoothing,
            "ignore_index": loss.ignore_index,
        }
        if isinstance(loss, LossSpec)
        else {"callable": getattr(loss, "__qualname__", type(loss).__qualname__)}
    )
    payload = {
        # Sampling extent is intentionally absent: sanctioned 64->128 and
        # replica/family-C additions must resume the same trained run.
        "run_id": run_id,
        "loss": loss_payload,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _resolved_code_sha(cfg: ProfileConfig) -> str:
    return str(cfg.code_sha or os.environ.get("BSF_CODE_SHA", "unknown"))


def _empty_profile() -> pd.DataFrame:
    return pd.DataFrame(columns=PROFILE_COLUMNS)


def _read_profile(path: Path) -> pd.DataFrame:
    if not path.exists():
        return _empty_profile()
    try:
        frame = pd.read_parquet(path)
    except ImportError as error:
        raise RuntimeError("Parquet profiles require pyarrow or fastparquet") from error
    missing = set(PROFILE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"profile {path} lacks frozen columns: {sorted(missing)}")
    frame = frame.loc[:, PROFILE_COLUMNS].copy()
    if frame.duplicated(list(PROFILE_KEY)).any():
        # Repair legacy/interrupted duplicate materialization deterministically.
        frame = frame.drop_duplicates(list(PROFILE_KEY), keep="last")
        _atomic_write(_sort_profile(frame), path)
    return frame


def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    except ImportError as error:
        raise RuntimeError("Parquet profiles require pyarrow or fastparquet") from error
    finally:
        temporary.unlink(missing_ok=True)


def _sort_profile(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.loc[:, PROFILE_COLUMNS]
    return frame.sort_values(list(PROFILE_KEY), kind="stable").reset_index(drop=True)


def _append_rows(existing: pd.DataFrame, rows: list[dict[str, Any]], path: Path) -> pd.DataFrame:
    if not rows:
        return existing
    additions = pd.DataFrame.from_records(rows, columns=PROFILE_COLUMNS)
    combined = additions if existing.empty else pd.concat((existing, additions), ignore_index=True)
    combined = combined.drop_duplicates(list(PROFILE_KEY), keep="last")
    combined = _sort_profile(combined)
    _atomic_write(combined, path)
    rows.clear()
    return combined


def _load_checkpoint(model: nn.Module, path: Path, strict: bool) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state: Mapping[str, Any]
    if isinstance(checkpoint, nn.Module):
        state = checkpoint.state_dict()
    elif isinstance(checkpoint, Mapping):
        state = checkpoint
        for key in ("model_state_dict", "state_dict", "model"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, Mapping):
                state = candidate
                break
    else:
        raise TypeError(f"unsupported checkpoint type {type(checkpoint).__name__}")
    model.load_state_dict(state, strict=strict)


def _resolve_runtime(
    run_id: str, cfg: ProfileConfig
) -> tuple[nn.Module, FixedBatch | tuple[Any, Tensor], FixedBatch | tuple[Any, None], Any]:
    model = cfg.model
    train_eval = cfg.train_eval
    probe = cfg.probe
    loss_spec: Any = cfg.loss_spec
    if cfg.runtime_resolver is not None:
        resolved = cfg.runtime_resolver(run_id, cfg)
        if isinstance(resolved, Mapping):
            model = resolved.get("model", model)
            train_eval = resolved.get("train_eval", train_eval)
            probe = resolved.get("probe", probe)
            loss_spec = resolved.get("loss_spec", loss_spec)
        elif isinstance(resolved, tuple) and len(resolved) in {3, 4}:
            model, train_eval, probe = resolved[:3]
            if len(resolved) == 4:
                loss_spec = resolved[3]
        else:
            raise TypeError("runtime_resolver must return mapping or 3/4-tuple")
    if model is None and cfg.model_factory is not None:
        signature = inspect.signature(cfg.model_factory)
        try:
            signature.bind(run_id)
        except TypeError:
            signature.bind()
            model = cfg.model_factory()
        else:
            model = cfg.model_factory(run_id)
    if model is None or train_eval is None or probe is None:
        raise ValueError("profile construction requires model, train_eval and probe")
    if cfg.checkpoint_path is not None:
        checkpoint_path = Path(str(cfg.checkpoint_path).format(run_id=run_id))
        _load_checkpoint(model, checkpoint_path, cfg.checkpoint_strict)
    if cfg.device is not None:
        model.to(cfg.device)
    return model, train_eval, probe, loss_spec


def _expected_keys(
    run_id: str,
    cfg: ProfileConfig,
    families: Sequence[PerturbationFamily],
) -> set[tuple[str, str, float, int, int]]:
    return {
        (run_id, str(family.name).upper(), sigma, direction_idx, replicate_id)
        for family in families
        for sigma in _sigma_grid(cfg, str(family.name))
        for direction_idx in range(cfg.n_directions)
        for replicate_id in cfg.resolved_replicate_ids()
    }


def _frame_keys(frame: pd.DataFrame) -> set[tuple[str, str, float, int, int]]:
    if frame.empty:
        return set()
    return {
        (
            str(row.run_id),
            str(row.family),
            float(row.sigma),
            int(row.delta_idx),
            int(row.replicate_id),
        )
        for row in frame.loc[:, PROFILE_KEY].itertuples(index=False)
    }


def _target_mask(
    frame: pd.DataFrame,
    expected: set[tuple[str, str, float, int, int]],
) -> pd.Series:
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)
    return frame.apply(
        lambda row: (
            (
                str(row["run_id"]),
                str(row["family"]),
                float(row["sigma"]),
                int(row["delta_idx"]),
                int(row["replicate_id"]),
            )
            in expected
        ),
        axis=1,
    )


def _write_bootstrap_summary(
    frame: pd.DataFrame,
    cfg: ProfileConfig,
    profile_path: Path,
    run_id: str,
) -> None:
    if not cfg.n_bootstrap:
        return
    seed = (
        cfg.bootstrap_seed
        if cfg.bootstrap_seed is not None
        else int(hashlib.sha256(f"{run_id}:bootstrap".encode()).hexdigest()[:16], 16) % (2**32)
    )
    summary = bootstrap_standard_errors(
        frame,
        n_bootstrap=cfg.n_bootstrap,
        seed=seed,
    )
    _atomic_write(summary, cfg.resolved_bootstrap_path(profile_path))


def build_profile(run_id: str, cfg: ProfileConfig) -> Path:
    """Build the missing rows of a long Parquet profile and return its path.

    The idempotence key is ``(run_id, family, sigma, delta_idx, replicate_id)``.
    Buffered progress is atomically materialized even if an evaluation raises,
    so rerunning the same command computes only the missing directions.
    """

    if not run_id:
        raise ValueError("run_id must be non-empty")
    if not isinstance(cfg, ProfileConfig):
        raise TypeError("cfg must be ProfileConfig")
    families = _families(cfg)
    output_path = cfg.resolved_output_path(run_id)
    config_hash = _derived_config_hash(run_id, cfg)
    code_sha = _resolved_code_sha(cfg)
    existing = _read_profile(output_path)
    expected = _expected_keys(run_id, cfg, families)

    target_mask = _target_mask(existing, expected)
    if not cfg.resume and not existing.empty:
        existing = existing.loc[~target_mask].copy()
        _atomic_write(_sort_profile(existing), output_path)
    elif not existing.empty and bool(target_mask.any()):
        target_existing = existing.loc[target_mask]
        hashes = set(target_existing["config_hash"].astype(str))
        if hashes - {config_hash}:
            raise ValueError(
                "resume refused: existing rows use a different config_hash "
                f"({sorted(hashes)} vs {config_hash})"
            )

    present = _frame_keys(existing)
    missing = expected - present
    if not missing:
        _write_bootstrap_summary(existing.loc[target_mask], cfg, output_path, run_id)
        return output_path

    model, train_eval, probe, loss_spec = _resolve_runtime(run_id, cfg)
    base_outputs = cfg.base_outputs
    if base_outputs is None:
        base_outputs = compute_base_outputs(model, train_eval, probe, loss_spec, run_id=run_id)
    elif base_outputs.run_id != run_id:
        base_outputs = replace(base_outputs, run_id=run_id)

    rows: list[dict[str, Any]] = []
    try:
        for replicate_id in cfg.resolved_replicate_ids():
            bank = DirectionBank(
                run_id=run_id,
                n_directions=cfg.n_directions,
                replicate_id=replicate_id,
                master_seed=cfg.master_seed,
                direction_seeds=(
                    None if cfg.direction_seeds is None else cfg.direction_seeds.get(replicate_id)
                ),
            )
            for family in families:
                family_name = str(family.name).upper()
                sigmas = _sigma_grid(cfg, family_name)
                # Direction-major order reuses the bank's bounded one-direction
                # cache while retaining common random numbers across all sigma.
                for direction_idx in range(cfg.n_directions):
                    missing_sigmas = tuple(
                        sigma
                        for sigma in sigmas
                        if (
                            run_id,
                            family_name,
                            sigma,
                            direction_idx,
                            replicate_id,
                        )
                        in missing
                    )
                    if not missing_sigmas:
                        continue
                    linear_base = (
                        family.sample(model, 1.0, direction_idx, bank)
                        if isinstance(
                            family,
                            (AbsoluteIsotropic, RelativeLayerwise, DiagonalFisher),
                        )
                        else None
                    )
                    for sigma in missing_sigmas:
                        delta = (
                            linear_base.scaled(sigma, sigma=sigma)
                            if linear_base is not None
                            else family.sample(model, sigma, direction_idx, bank)
                        )
                        row = evaluate_perturbation(
                            model,
                            delta,
                            train_eval,
                            probe,
                            base_outputs,
                            loss_spec,
                        ).as_dict()
                        row.update(
                            run_id=run_id,
                            family=family_name,
                            replicate_id=replicate_id,
                            config_hash=config_hash,
                            code_sha=code_sha,
                        )
                        rows.append(row)
                        if len(rows) >= cfg.write_every:
                            existing = _append_rows(existing, rows, output_path)
    finally:
        existing = _append_rows(existing, rows, output_path)

    final_keys = _frame_keys(existing)
    absent = expected - final_keys
    if absent:
        raise RuntimeError(f"profile ended with {len(absent)} missing rows")
    if existing.duplicated(list(PROFILE_KEY)).any():
        raise RuntimeError("profile contains duplicate idempotence keys")

    _write_bootstrap_summary(
        existing.loc[_target_mask(existing, expected)], cfg, output_path, run_id
    )
    return output_path


def bootstrap_standard_errors(
    profile: pd.DataFrame,
    *,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap Monte Carlo SEs of raw metric means by family/scale/replica."""

    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be at least 2")
    required = {*PROFILE_KEY, *METRIC_COLUMNS}
    missing = required - set(profile.columns)
    if missing:
        raise ValueError(f"profile lacks columns {sorted(missing)}")
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    group_columns = ["run_id", "family", "sigma", "replicate_id"]
    for keys, group in profile.groupby(group_columns, sort=True, dropna=False):
        values = group.loc[:, METRIC_COLUMNS].to_numpy(dtype=np.float64)
        if values.shape[0] == 0:
            continue
        indices = rng.integers(0, values.shape[0], size=(n_bootstrap, values.shape[0]))
        bootstrap_means = values[indices].mean(axis=1)
        standard_errors = bootstrap_means.std(axis=0, ddof=1)
        record = dict(zip(group_columns, keys, strict=True))
        record["n_delta"] = int(values.shape[0])
        record.update(
            {
                f"se_{metric}": float(se)
                for metric, se in zip(METRIC_COLUMNS, standard_errors, strict=True)
            }
        )
        records.append(record)
    return pd.DataFrame.from_records(records)


def empirical_joint_cdf(
    profile: pd.DataFrame,
    epsilons: Sequence[float],
    taus: Sequence[float],
    *,
    distance_col: str = "jsd",
    group_cols: Sequence[str] = ("run_id", "family", "sigma", "replicate_id"),
) -> pd.DataFrame:
    """Evaluate ``P(delta_loss<=epsilon, distance<=tau)`` on a fixed grid."""

    required = {"delta_loss", distance_col, *group_cols}
    missing = required - set(profile.columns)
    if missing:
        raise ValueError(f"profile lacks columns {sorted(missing)}")
    epsilon_values = tuple(float(value) for value in epsilons)
    tau_values = tuple(float(value) for value in taus)
    if not epsilon_values or not tau_values:
        raise ValueError("CDF grids cannot be empty")
    records: list[dict[str, Any]] = []
    grouped = profile.groupby(list(group_cols), sort=True, dropna=False)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        delta_loss = group["delta_loss"].to_numpy(dtype=np.float64)
        distance = group[distance_col].to_numpy(dtype=np.float64)
        if len(delta_loss) == 0:
            continue
        prefix = dict(zip(group_cols, keys, strict=True))
        for epsilon in sorted(epsilon_values):
            for tau in sorted(tau_values):
                probability = float(np.mean((delta_loss <= epsilon) & (distance <= tau)))
                if not 0.0 <= probability <= 1.0:
                    raise RuntimeError("empirical CDF escaped [0, 1]")
                records.append(
                    {
                        **prefix,
                        "epsilon": epsilon,
                        "tau": tau,
                        "probability": probability,
                    }
                )
    return pd.DataFrame.from_records(records)


__all__ = [
    "ABSOLUTE_SIGMAS",
    "METRIC_COLUMNS",
    "PROFILE_COLUMNS",
    "PROFILE_KEY",
    "RELATIVE_SIGMAS",
    "ProfileConfig",
    "bootstrap_standard_errors",
    "build_profile",
    "empirical_joint_cdf",
]
