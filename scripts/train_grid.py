#!/usr/bin/env python3
"""Resume-safe sequential experiment runner; M0 implements the frozen smoke grid."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data.datasets import load_training_pool  # noqa: E402
from src.data.probes import select_probe_indices  # noqa: E402
from src.data.splits import canonical_split  # noqa: E402
from src.experiments.pilot_runner import run_pilot  # noqa: E402
from src.functional_metrics.fused_eval import FixedBatch, LossSpec  # noqa: E402
from src.loss_profiles.profile_builder import ProfileConfig, build_profile  # noqa: E402
from src.models.registry import create_model  # noqa: E402
from src.training.train import TrainingConfig, train  # noqa: E402
from src.utils.config import make_run_id  # noqa: E402
from src.utils.registry import RunRegistry, RunStatus  # noqa: E402
from src.utils.seeds import SeedDeriver  # noqa: E402


@contextmanager
def _exclusive_grid_lock(path: Path) -> Iterator[None]:
    """Reject concurrent grid runners; a process exit releases the POSIX lock."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another train_grid process holds {path}") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _code_sha() -> str:
    head: str | None = None
    with suppress(FileNotFoundError, subprocess.CalledProcessError):
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head is not None and not status:
        return head

    digest = hashlib.sha256()
    roots = (Path("src"), Path("scripts"), Path("configs"), Path("experiments"))
    paths = [path for root in roots if root.exists() for path in root.rglob("*") if path.is_file()]
    paths.extend(path for path in (Path("pyproject.toml"), Path("uv.lock")) if path.is_file())
    for path in sorted(paths):
        digest.update(path.as_posix().encode())
        digest.update(path.read_bytes())
    prefix = "uncommitted" if head is None else f"{head}-dirty"
    return f"{prefix}-{digest.hexdigest()[:16]}"


def _load_experiment(name: str) -> dict[str, Any]:
    candidates = (
        Path(name),
        Path("configs/experiments") / f"{name}.yaml",
        Path("experiments") / f"{name}.yaml",
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"experiment config not found: {name}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"experiment {path} must contain a YAML mapping")
    return payload


def _fixed_tensor_batch(
    dataset: Any, indices: torch.Tensor | list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = torch.as_tensor(indices, dtype=torch.long)
    if hasattr(dataset, "data") and hasattr(dataset, "targets"):
        inputs = torch.as_tensor(dataset.data)[selected]
        targets = torch.as_tensor(dataset.targets, dtype=torch.long)[selected]
        if inputs.ndim == 3:
            inputs = inputs.unsqueeze(1)
        inputs = inputs.to(dtype=torch.float32).div_(255.0)
        return inputs, targets
    examples = [dataset[int(index)] for index in selected]
    return torch.stack([item[0] for item in examples]), torch.as_tensor(
        [int(item[1]) for item in examples], dtype=torch.long
    )


def _device_name(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _run_smoke(config: dict[str, Any], *, resume: bool, requeue_running: bool = False) -> None:
    dataset_cfg = dict(config["dataset"])
    model_cfg = dict(config["model"])
    training_cfg = dict(config["training"])
    profile_cfg = dict(config["profile"])
    dataset = load_training_pool(
        str(dataset_cfg["name"]),
        str(dataset_cfg["root"]),
        download=bool(dataset_cfg.get("download", False)),
    )
    split = canonical_split(
        len(dataset),
        int(dataset_cfg["split_seed"]),
        probe_pool_size=int(dataset_cfg["probe_pool_size"]),
        val_sanity_size=int(dataset_cfg["val_sanity_size"]),
    )
    registry = RunRegistry()
    code_sha = _code_sha()
    produced_profiles: list[Path] = []

    for cell in config["cells"]:
        for seed_index in config["seeds"]:
            cell = dict(cell)
            scientific_config = {
                "experiment": "smoke",
                "dataset": dataset_cfg,
                "model": model_cfg,
                "training": {**training_cfg, "lr": float(cell["lr"])},
                "profile": profile_cfg,
                "cell_id": str(cell["cell_id"]),
                "seed_index": int(seed_index),
            }
            run_seed = int(seed_index)
            expected_id = make_run_id(scientific_config, run_seed, code_sha)
            direction_purposes = tuple(
                f"profile_direction:r0:d{direction_idx}"
                for direction_idx in range(int(profile_cfg["n_directions"]))
            )
            seeds = SeedDeriver(expected_id).many(
                "model_init",
                "training",
                "loader",
                "train_eval",
                "canonical_probe",
                "profile_bootstrap",
                *direction_purposes,
            )
            record = registry.register(
                scientific_config,
                seed=run_seed,
                code_sha=code_sha,
                cell_id=str(cell["cell_id"]),
                stratum="fmnist-mlp",
                derived_seeds=seeds,
            )
            profile_path = Path("artifacts/profiles") / f"raw_{record.run_id}.parquet"
            produced_profiles.append(profile_path)
            current = registry.require(record.run_id)
            if current.status is RunStatus.DONE and profile_path.exists():
                print(f"SKIP {record.run_id}: already done")
                continue
            if current.status is RunStatus.RUNNING:
                if not requeue_running:
                    raise RuntimeError(
                        f"run {record.run_id} is marked running; audit that it is stale, then "
                        "pass --requeue-running"
                    )
                registry.requeue(record.run_id, include_running=True)
            if not registry.claim(record.run_id):
                continue

            started = time.perf_counter()
            time_accounted = False
            checkpoint_dir = Path("artifacts/checkpoints") / record.run_id
            try:
                generator = torch.Generator().manual_seed(seeds["loader"])
                train_loader = DataLoader(
                    Subset(dataset, split.train_fit.tolist()),
                    batch_size=int(training_cfg["batch_size"]),
                    shuffle=True,
                    generator=generator,
                    num_workers=0,
                    drop_last=False,
                )
                train_eval_generator = torch.Generator().manual_seed(seeds["train_eval"])
                train_eval_indices = split.train_fit[
                    torch.randperm(len(split.train_fit), generator=train_eval_generator)[
                        : int(profile_cfg["train_eval_size"])
                    ].numpy()
                ]
                probe_indices = select_probe_indices(
                    split.probe_pool,
                    size=int(profile_cfg["probe_size"]),
                    seed=seeds["canonical_probe"],
                )
                train_inputs, train_targets = _fixed_tensor_batch(
                    dataset, train_eval_indices.tolist()
                )
                probe_inputs, _ = _fixed_tensor_batch(dataset, probe_indices.tolist())
                train_eval_loader = DataLoader(
                    torch.utils.data.TensorDataset(train_inputs, train_targets),
                    batch_size=512,
                    shuffle=False,
                )

                model = create_model(
                    str(model_cfg["name"]),
                    input_dim=int(model_cfg["input_dim"]),
                    hidden_dims=tuple(int(value) for value in model_cfg["hidden_dims"]),
                    num_classes=int(model_cfg["num_classes"]),
                    seed=seeds["model_init"],
                )
                device = _device_name(str(training_cfg.get("device", "auto")))
                result = train(
                    model,
                    train_loader,
                    TrainingConfig(
                        epochs=int(training_cfg["epochs"]),
                        optimizer=str(training_cfg["optimizer"]),
                        lr=float(cell["lr"]),
                        momentum=float(training_cfg["momentum"]),
                        weight_decay=float(training_cfg["weight_decay"]),
                        scheduler=str(training_cfg["scheduler"]),
                        loss=str(training_cfg["loss"]),
                        label_smoothing=float(training_cfg["label_smoothing"]),
                        amp=bool(training_cfg["amp"]),
                        device=device,
                        seed=seeds["training"],
                    ),
                    checkpoint_dir,
                    train_eval_loader=train_eval_loader,
                    resume=resume and (checkpoint_dir / "checkpoint.pt").exists(),
                )
                model.eval()
                profile_started = time.perf_counter()
                build_profile(
                    record.run_id,
                    ProfileConfig(
                        model=model,
                        train_eval=FixedBatch(train_inputs, train_targets),
                        probe=FixedBatch(probe_inputs, None),
                        loss_spec=LossSpec(
                            name=str(training_cfg["loss"]),
                            label_smoothing=float(training_cfg["label_smoothing"]),
                        ),
                        output_path=profile_path,
                        families=tuple(str(value) for value in profile_cfg["families"]),
                        n_directions=int(profile_cfg["n_directions"]),
                        n_bootstrap=int(profile_cfg["n_bootstrap"]),
                        bootstrap_seed=seeds["profile_bootstrap"],
                        direction_seeds={
                            0: tuple(
                                seeds[f"profile_direction:r0:d{direction_idx}"]
                                for direction_idx in range(int(profile_cfg["n_directions"]))
                            )
                        },
                        write_every=int(profile_cfg["write_every"]),
                        config_hash=record.config_hash,
                        code_sha=code_sha,
                        device=device,
                    ),
                )
                profile_seconds = time.perf_counter() - profile_started
                elapsed_hours = (time.perf_counter() - started) / 3600.0
                registry.add_gpu_hours(record.run_id, elapsed_hours)
                time_accounted = True
                registry.mark_done(
                    record.run_id,
                    artifact_paths={
                        "checkpoint": result.checkpoint_path,
                        "metrics": result.metrics_path,
                        "profile": profile_path,
                    },
                )
                accuracy = result.metrics.get(
                    "train_accuracy", result.metrics.get("train_eval_accuracy")
                )
                print(
                    f"DONE {record.run_id}: accuracy={accuracy}; "
                    f"profile_seconds={profile_seconds:.3f}; device={device}"
                )
            except BaseException as error:
                if not time_accounted:
                    registry.add_gpu_hours(record.run_id, (time.perf_counter() - started) / 3600.0)
                registry.mark_failed(record.run_id, f"{type(error).__name__}: {error}")
                raise

    existing = [path for path in produced_profiles if path.exists()]
    if len(existing) != len(produced_profiles):
        raise RuntimeError(
            f"smoke ended with {len(produced_profiles) - len(existing)} missing profiles"
        )
    combined = pd.concat((pd.read_parquet(path) for path in existing), ignore_index=True)
    combined = combined.sort_values(
        ["run_id", "family", "sigma", "delta_idx", "replicate_id"], kind="stable"
    ).reset_index(drop=True)
    combined_path = Path("artifacts/profiles/raw_smoke.parquet")
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(combined_path, index=False)
    _make_smoke_figure(combined)


def _make_smoke_figure(profile: pd.DataFrame) -> None:
    first_run = str(profile["run_id"].iloc[0])
    subset = profile[
        (profile["run_id"] == first_run)
        & (profile["family"] == "B")
        & (profile["sigma"].astype(float) == 0.03)
    ]
    figure, axis = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    axis.scatter(subset["delta_loss"], subset["jsd"], s=18, alpha=0.75)
    axis.set(xlabel="Loss change (nats)", ylabel="Functional JSD", title="M0 joint profile")
    destination = Path("artifacts/figures/smoke_joint_profile.png")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        destination, dpi=180, metadata={"Source": "artifacts/profiles/raw_smoke.parquet"}
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--requeue-running",
        action="store_true",
        help="requeue registry rows marked running only after a stale-process audit",
    )
    parser.add_argument(
        "--register-only",
        action="store_true",
        help="materialize the frozen pilot population without claiming or training runs",
    )
    args = parser.parse_args()
    config = _load_experiment(args.experiment)
    with _exclusive_grid_lock(Path("artifacts/registry/train_grid.lock")):
        experiment = str(config.get("experiment"))
        if experiment == "smoke":
            if args.register_only:
                raise ValueError("--register-only is available only for the pilot")
            _run_smoke(
                config,
                resume=args.resume,
                requeue_running=args.requeue_running,
            )
        elif experiment == "pilot":
            run_pilot(
                config,
                code_sha=_code_sha(),
                resume=args.resume,
                requeue_running=args.requeue_running,
                register_only=args.register_only,
            )
        else:
            raise NotImplementedError("main-study orchestration is implemented by T20 after GNG-1")


if __name__ == "__main__":
    main()
