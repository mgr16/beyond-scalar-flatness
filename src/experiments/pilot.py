"""Frozen Fashion-MNIST pilot population and profile reconstruction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc
from torch import Tensor, nn
from torch.utils.data import Dataset

from src.data.datasets import load_training_pool
from src.data.noise import inject_symmetric_label_noise
from src.data.probes import select_probe_indices
from src.data.splits import canonical_split
from src.functional_metrics.fused_eval import FixedBatch, LossSpec
from src.models.registry import create_model
from src.utils.registry import RunRecord, RunRegistry

PILOT_LEARNING_RATES: dict[str, dict[str, float]] = {
    "sgd": {"low": 0.03, "high": 0.15},
    "adamw": {"low": 3e-4, "high": 3e-3},
}


@dataclass(frozen=True, slots=True)
class PilotCell:
    cell_id: str
    architecture: str
    optimizer: str
    lr_level: str
    lr: float
    weight_decay: float
    batch_size: int
    label_smoothing: float
    label_noise: float
    n_train: int

    def as_dict(self) -> dict[str, str | int | float]:
        return {
            "cell_id": self.cell_id,
            "architecture": self.architecture,
            "optimizer": self.optimizer,
            "lr_level": self.lr_level,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "label_smoothing": self.label_smoothing,
            "label_noise": self.label_noise,
            "n_train": self.n_train,
        }


class IndexedLabelDataset(Dataset[tuple[Tensor, Tensor]]):
    """Input view over global dataset indices with caller-supplied aligned labels."""

    def __init__(
        self,
        dataset: Dataset[Any],
        indices: Sequence[int] | np.ndarray,
        labels: Sequence[int] | np.ndarray,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        if self.indices.ndim != 1 or self.labels.ndim != 1:
            raise ValueError("indices and labels must be one-dimensional")
        if self.indices.size != self.labels.size:
            raise ValueError("indices and labels must have equal length")

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int) -> tuple[Tensor, Tensor]:
        inputs, _ = self.dataset[int(self.indices[position])]
        if not isinstance(inputs, Tensor):
            inputs = torch.as_tensor(inputs)
        return inputs, torch.tensor(int(self.labels[position]), dtype=torch.long)


def _unique_binary_lhs(
    dimensions: int,
    count: int,
    seed: int,
    *,
    max_attempts: int = 10_000,
) -> tuple[np.ndarray, int]:
    """Find a duplicate-free discretized Latin hypercube with balanced factors."""

    if count % 2:
        raise ValueError("binary Latin hypercube count must be even")
    for attempt in range(max_attempts):
        points = qmc.LatinHypercube(d=dimensions, seed=seed + attempt).random(count)
        bits = (points >= 0.5).astype(np.int8)
        if np.unique(bits, axis=0).shape[0] == count:
            if not np.all(bits.sum(axis=0) == count // 2):
                raise RuntimeError("Latin hypercube lost binary marginal balance")
            return bits, attempt
    raise RuntimeError("could not construct a unique binary Latin hypercube")


def build_pilot_cells(
    *,
    count: int = 64,
    seed: int = 20_260_716,
    learning_rates: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[list[PilotCell], int]:
    """Materialize the frozen eight-factor pilot LHS."""

    bits, attempt = _unique_binary_lhs(8, count, seed)
    rates = learning_rates or PILOT_LEARNING_RATES
    if set(rates) != {"sgd", "adamw"} or any(
        set(rates[optimizer]) != {"low", "high"} for optimizer in rates
    ):
        raise ValueError("pilot learning_rates must define low/high for SGD and AdamW")
    cells: list[PilotCell] = []
    for index, row in enumerate(bits):
        optimizer = ("sgd", "adamw")[int(row[0])]
        lr_level = ("low", "high")[int(row[1])]
        cells.append(
            PilotCell(
                cell_id=f"pilot-{index:03d}",
                architecture=("mlp", "cnn_small")[int(row[7])],
                optimizer=optimizer,
                lr_level=lr_level,
                lr=float(rates[optimizer][lr_level]),
                weight_decay=(0.0, 5e-4)[int(row[2])],
                batch_size=(64, 256)[int(row[3])],
                label_smoothing=(0.0, 0.1)[int(row[4])],
                label_noise=(0.0, 0.2)[int(row[5])],
                n_train=(5_000, 50_000)[int(row[6])],
            )
        )
    return cells, attempt


def _dataset_labels(dataset: Any) -> np.ndarray:
    targets = getattr(dataset, "targets", None)
    if targets is None:
        raise TypeError("pilot dataset does not expose training targets")
    if isinstance(targets, Tensor):
        targets = targets.detach().cpu().numpy()
    return np.asarray(targets, dtype=np.int64)


def _fixed_inputs(dataset: Any, indices: np.ndarray) -> Tensor:
    data = getattr(dataset, "data", None)
    if data is None:
        return torch.stack([dataset[int(index)][0] for index in indices])
    # Probe/split index arrays arrive write-protected; index through a writable
    # copy so torch never aliases read-only NumPy memory.
    index = torch.from_numpy(np.array(indices, dtype=np.int64, copy=True))
    values = torch.as_tensor(data)[index]
    if values.ndim == 3:
        values = values.unsqueeze(1)
    return values.to(dtype=torch.float32).div_(255.0)


def _resolve_device(requested: str | torch.device) -> torch.device:
    if isinstance(requested, torch.device):
        return requested
    normalized = requested.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            normalized = "cuda"
        elif torch.backends.mps.is_available():
            normalized = "mps"
        else:
            normalized = "cpu"
    return torch.device(normalized)


def reconstruct_run_data(
    record: RunRecord,
    *,
    root: str | Path = "artifacts/data",
    download: bool = False,
    dataset: Any | None = None,
) -> dict[str, Any]:
    """Reconstruct selected/noisy data using only registered config and seeds."""

    config = record.config
    dataset_config = dict(config["dataset"])
    if dataset is None:
        dataset = load_training_pool("fmnist", root, download=download)
    split = canonical_split(
        len(dataset),
        int(dataset_config.get("split_seed", 20_260_716)),
        probe_pool_size=int(dataset_config.get("probe_pool_size", 2_048)),
        val_sanity_size=int(dataset_config.get("val_sanity_size", 2_048)),
    )
    n_train = int(config["n_train"])
    if n_train > split.train_fit.size:
        raise ValueError("run requests more training examples than train_fit contains")
    subset_rng = np.random.default_rng(record.derived_seeds["train_subset"])
    selected = subset_rng.choice(split.train_fit, size=n_train, replace=False).astype(np.int64)
    clean_all = _dataset_labels(dataset)
    clean_labels = clean_all[selected]
    noise = inject_symmetric_label_noise(
        clean_labels,
        float(config["label_noise"]),
        10,
        record.derived_seeds["label_noise"],
    )
    train_eval_size = min(4_096, n_train)
    eval_rng = np.random.default_rng(record.derived_seeds["train_eval"])
    eval_positions = eval_rng.choice(n_train, size=train_eval_size, replace=False)
    probe_indices = select_probe_indices(
        split.probe_pool,
        size=1_024,
        seed=record.derived_seeds["canonical_probe"],
    )
    return {
        "dataset": dataset,
        "split": split,
        "selected_indices": selected,
        "clean_labels": clean_labels,
        "noisy_labels": noise.noisy_labels,
        "noise_mask": noise.changed_mask,
        "train_eval_indices": selected[eval_positions],
        "probe_indices": probe_indices,
        "train_dataset": IndexedLabelDataset(dataset, selected, noise.noisy_labels),
        "clean_train_dataset": IndexedLabelDataset(dataset, selected, clean_labels),
        "train_eval": FixedBatch(
            _fixed_inputs(dataset, selected[eval_positions]),
            torch.as_tensor(noise.noisy_labels[eval_positions], dtype=torch.long),
        ),
        "probe": FixedBatch(_fixed_inputs(dataset, probe_indices), None),
        "val_dataset": IndexedLabelDataset(dataset, split.val_sanity, clean_all[split.val_sanity]),
    }


def build_run_model(record: RunRecord) -> nn.Module:
    config = record.config
    architecture = str(config["architecture"])
    common = {"num_classes": 10, "seed": record.derived_seeds["model_init"]}
    if architecture == "mlp":
        return create_model("mlp", input_dim=784, hidden_dims=(512, 512), **common)
    if architecture in {"cnn_small", "cnn_small_bn"}:
        return create_model(architecture, in_channels=1, **common)
    raise ValueError(f"unsupported pilot architecture: {architecture}")


def _load_checkpoint(model: nn.Module, path: str | Path) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint lacks model_state_dict")
    model.load_state_dict(state)


def pilot_profile_runtime(run_id: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Factory used by ``scripts/build_profiles.py --experiment pilot``."""

    registry = RunRegistry(raw.get("registry_path", "artifacts/registry/runs.parquet"))
    record = registry.require(run_id)
    data = reconstruct_run_data(
        record,
        root=str(dict(record.config["dataset"]).get("root", "artifacts/data")),
    )
    model = build_run_model(record)
    checkpoint_path = record.artifact_paths.get(
        "checkpoint", f"artifacts/checkpoints/{run_id}/checkpoint.pt"
    )
    _load_checkpoint(model, checkpoint_path)
    profile_raw = raw.get("profiles", raw.get("profile", {}))
    requested_device = (
        str(profile_raw.get("device", "auto")) if isinstance(profile_raw, Mapping) else "auto"
    )
    device = _resolve_device(requested_device)
    model.to(device).eval()
    loss_spec = LossSpec(
        name=str(record.config.get("loss", "cross_entropy")),
        label_smoothing=float(record.config["label_smoothing"]),
    )
    result: dict[str, Any] = {
        "model": model,
        "train_eval": data["train_eval"],
        "probe": data["probe"],
        "loss_spec": loss_spec,
        "output_path": f"artifacts/profiles/raw_{run_id}.parquet",
        "config_hash": record.config_hash,
        "code_sha": record.code_sha,
        "device": device,
        "bootstrap_seed": record.derived_seeds["profile_bootstrap"],
        "direction_seeds": {
            replicate_id: tuple(
                record.derived_seeds[f"profile_direction:r{replicate_id}:d{direction_idx}"]
                for direction_idx in range(128)
            )
            for replicate_id in range(3)
        },
    }
    # Family-C Fisher is attached by the T11 estimator when requested through
    # build_profiles' per-run context. Keeping the branch explicit prevents
    # accidental computation for the other 178 pilot models.
    context = raw.get("_profile_context", {})
    if isinstance(context, Mapping) and bool(context.get("include_family_c")):
        from src.baselines.hessian import estimate_diagonal_fisher

        result["fisher_diag"] = estimate_diagonal_fisher(
            model,
            data["train_eval"].inputs,
            data["train_eval"].targets,
            loss_spec,
            max_examples=int(profile_raw.get("family_c_fisher_examples", 256)),
        )
    return result
