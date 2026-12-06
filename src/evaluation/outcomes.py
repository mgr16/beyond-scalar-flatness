"""The sole official-test access boundary (FROZEN-07/FROZEN-09)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OutcomeMetrics:
    accuracy: float
    nll: float
    ece_15_equal_mass: float
    smece: float
    brier: float


@dataclass(frozen=True)
class OutcomeBundle:
    clean_train: OutcomeMetrics
    test: OutcomeMetrics
    noisy_train: OutcomeMetrics | None = None

    @property
    def gap_acc(self) -> float:
        return self.clean_train.accuracy - self.test.accuracy

    @property
    def gap_nll(self) -> float:
        return self.test.nll - self.clean_train.nll

    def as_record(self) -> dict[str, float]:
        record = {
            "gap_acc": self.gap_acc,
            "gap_nll": self.gap_nll,
            "test_accuracy": self.test.accuracy,
            "test_nll": self.test.nll,
            "test_ece": self.test.ece_15_equal_mass,
            "test_smece": self.test.smece,
            "test_brier": self.test.brier,
        }
        record.update(
            {f"train_clean_{key}": value for key, value in asdict(self.clean_train).items()}
        )
        if self.noisy_train is not None:
            record.update(
                {f"train_noisy_{key}": value for key, value in asdict(self.noisy_train).items()}
            )
        return record


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _probabilities(logits: Any) -> np.ndarray:
    values = _as_numpy(logits).astype(np.float64, copy=False)
    if values.ndim != 2:
        raise ValueError("logits must have shape [examples, classes]")
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return np.asarray(exponentiated / exponentiated.sum(axis=1, keepdims=True))


def equal_mass_ece(probabilities: Any, labels: Any, bins: int = 15) -> float:
    """Expected calibration error using deterministic equal-mass bins."""

    probs = _as_numpy(probabilities).astype(np.float64, copy=False)
    y = _as_numpy(labels).astype(np.int64, copy=False)
    if probs.ndim != 2 or y.ndim != 1 or probs.shape[0] != y.size:
        raise ValueError("probabilities and labels have incompatible shapes")
    if y.size == 0:
        raise ValueError("at least one example is required")
    if bins < 1:
        raise ValueError("bins must be positive")
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    order = np.argsort(confidence, kind="mergesort")
    total = 0.0
    for indices in np.array_split(order, min(bins, y.size)):
        if indices.size:
            total += (
                indices.size
                / y.size
                * abs(float(correct[indices].mean()) - float(confidence[indices].mean()))
            )
    return float(total)


def _binned_smooth_accuracy(
    confidence: np.ndarray,
    correct: np.ndarray,
    bandwidth: float,
    *,
    grid_size: int = 512,
) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, grid_size + 1)
    centers = (edges[:-1] + edges[1:]) * 0.5
    bin_index = np.minimum(
        np.searchsorted(edges, confidence, side="right") - 1,
        grid_size - 1,
    )
    counts = np.bincount(bin_index, minlength=grid_size).astype(np.float64)
    correct_counts = np.bincount(bin_index, weights=correct, minlength=grid_size).astype(np.float64)
    kernel = np.exp(-0.5 * ((centers[:, None] - centers[None, :]) / bandwidth) ** 2)
    denominator = kernel @ counts
    smoothed = (kernel @ correct_counts) / np.maximum(denominator, np.finfo(float).tiny)
    return np.asarray(smoothed[bin_index])


def smooth_ece(probabilities: Any, labels: Any, bandwidth: float | None = None) -> float:
    """Kernel-smoothed calibration error evaluated at observed confidences."""

    probs = _as_numpy(probabilities).astype(np.float64, copy=False)
    y = _as_numpy(labels).astype(np.int64, copy=False)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    if confidence.size == 0:
        raise ValueError("at least one example is required")
    h = float(bandwidth or max(0.02, confidence.size ** (-0.2) * 0.1))
    if confidence.size <= 4_096:
        distances = (confidence[:, None] - confidence[None, :]) / h
        weights = np.exp(-0.5 * distances * distances)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        calibrated_accuracy = weights @ correct
    else:
        # The exact estimator is quadratic in both time and memory.  For full
        # training populations use a deterministic fine-grid Gaussian kernel
        # approximation, retaining observed-example weighting in the final MAE.
        calibrated_accuracy = _binned_smooth_accuracy(confidence, correct, h)
    return float(np.mean(np.abs(calibrated_accuracy - confidence)))


def metrics_from_logits(logits: Any, labels: Any) -> OutcomeMetrics:
    probs = _probabilities(logits)
    y = _as_numpy(labels).astype(np.int64, copy=False)
    if y.ndim != 1 or y.size != probs.shape[0]:
        raise ValueError("labels must match the logits batch")
    if np.any(y < 0) or np.any(y >= probs.shape[1]):
        raise ValueError("label outside logits class range")
    chosen = probs[np.arange(y.size), y]
    nll = -np.log(np.clip(chosen, np.finfo(float).tiny, 1.0)).mean()
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[y]
    brier = np.square(probs - one_hot).sum(axis=1).mean()
    return OutcomeMetrics(
        accuracy=float(np.mean(probs.argmax(axis=1) == y)),
        nll=float(nll),
        ece_15_equal_mass=equal_mass_ece(probs, y, bins=15),
        smece=smooth_ece(probs, y),
        brier=float(brier),
    )


def construct_official_test_dataset(
    name: str,
    root: str | Path,
    *,
    download: bool = False,
) -> Any:
    """Construct official/frozen test data; this function must not be imported by design code."""

    normalized = name.lower().replace("-", "")
    if normalized in {"fmnist", "fashionmnist"}:
        from torchvision.datasets import FashionMNIST
        from torchvision.transforms import ToTensor

        return FashionMNIST(root=str(root), train=False, transform=ToTensor(), download=download)
    if normalized == "cifar10":
        from torchvision.datasets import CIFAR10
        from torchvision.transforms import ToTensor

        return CIFAR10(root=str(root), train=False, transform=ToTensor(), download=download)
    if normalized == "covertype":
        import torch
        from sklearn.datasets import fetch_covtype
        from torch.utils.data import TensorDataset

        from src.data.covertype import covertype_population_indices

        data = fetch_covtype(data_home=str(root), download_if_missing=download)
        labels = data.target.astype("int64") - 1
        _, test_indices = covertype_population_indices(labels)
        return TensorDataset(
            torch.as_tensor(data.data[test_indices], dtype=torch.float32),
            torch.as_tensor(labels[test_indices], dtype=torch.long),
        )
    raise ValueError(f"unsupported dataset: {name!r}")


def construct_official_test_loader(
    name: str,
    root: str | Path,
    *,
    batch_size: int = 256,
    download: bool = False,
    num_workers: int = 0,
) -> Any:
    import torch

    dataset = construct_official_test_dataset(name, root, download=download)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )


def _collect_logits(model: Any, loader: Any, device: Any) -> tuple[np.ndarray, np.ndarray]:
    """Collect fp32 logits and labels without exposing official-test construction."""

    import torch

    was_training = bool(model.training)
    model.eval()
    logits_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for batch in loader:
                if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                    raise TypeError("outcome loader must yield (inputs, labels)")
                inputs, labels = batch[0], batch[1]
                values = model(inputs.to(device=device)).detach().float().cpu().numpy()
                logits_rows.append(values)
                label_rows.append(labels.detach().long().cpu().numpy())
    finally:
        model.train(was_training)
    if not logits_rows:
        raise ValueError("outcome loader yielded no examples")
    return np.concatenate(logits_rows), np.concatenate(label_rows)


def evaluate_outcome_bundle(
    model: Any,
    clean_train_loader: Any,
    noisy_train_loader: Any | None,
    *,
    dataset_name: str,
    dataset_root: str | Path,
    device: Any,
    test_batch_size: int = 512,
    download: bool = False,
) -> OutcomeBundle:
    """Evaluate all preregistered outcomes through the sole test-data boundary."""

    clean_logits, clean_labels = _collect_logits(model, clean_train_loader, device)
    clean_metrics = metrics_from_logits(clean_logits, clean_labels)
    noisy_metrics: OutcomeMetrics | None = None
    if noisy_train_loader is clean_train_loader:
        noisy_metrics = clean_metrics
    elif noisy_train_loader is not None:
        noisy_logits, noisy_labels = _collect_logits(model, noisy_train_loader, device)
        noisy_metrics = metrics_from_logits(noisy_logits, noisy_labels)
    test_loader = construct_official_test_loader(
        dataset_name,
        dataset_root,
        batch_size=test_batch_size,
        download=download,
    )
    test_logits, test_labels = _collect_logits(model, test_loader, device)
    return OutcomeBundle(
        clean_train=clean_metrics,
        noisy_train=noisy_metrics,
        test=metrics_from_logits(test_logits, test_labels),
    )
