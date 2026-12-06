"""Deterministic, dependency-light classification training loop.

The loop intentionally keeps all scientific choices explicit: fixed epochs,
SGD with momentum or AdamW, cosine decay, CE/label smoothing/Brier data losses,
and optional CUDA AMP during the optimization pass only.  Evaluation and all
serialized floating tensors are fp32.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as functional
from torch.optim import SGD, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler

Reduction: TypeAlias = Literal["none", "mean", "sum"]
BatchIterable: TypeAlias = Iterable[object]


_LOSS_ALIASES = {
    "ce": "cross_entropy",
    "cross_entropy": "cross_entropy",
    "crossentropy": "cross_entropy",
    "label_smoothing": "cross_entropy",
    "label_smoothed_ce": "cross_entropy",
    "ls": "cross_entropy",
    "brier": "brier",
    "brier_score": "brier",
}
_OPTIMIZER_ALIASES = {
    "sgd": "sgd",
    "sgd_momentum": "sgd",
    "sgd-momentum": "sgd",
    "adamw": "adamw",
}


@dataclass(frozen=True, slots=True)
class LossSpec:
    """Data-loss definition shared by training and perturbation evaluation."""

    name: str = "cross_entropy"
    label_smoothing: float = 0.0

    def __post_init__(self) -> None:
        normalized = self.name.strip().lower().replace("-", "_")
        try:
            canonical = _LOSS_ALIASES[normalized]
        except KeyError as error:
            choices = ", ".join(sorted(set(_LOSS_ALIASES.values())))
            raise ValueError(f"unknown loss {self.name!r}; expected one of {choices}") from error
        smoothing = float(self.label_smoothing)
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        object.__setattr__(self, "name", canonical)
        object.__setattr__(self, "label_smoothing", smoothing)

    def per_example(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute unreduced fp32 data losses."""

        return classification_loss(logits, targets, self, reduction="none")


def coerce_loss_spec(
    spec: LossSpec | str | Mapping[str, object], *, label_smoothing: float | None = None
) -> LossSpec:
    """Normalize the convenient public loss representations."""

    if isinstance(spec, LossSpec):
        if label_smoothing is None or label_smoothing == spec.label_smoothing:
            return spec
        return LossSpec(spec.name, label_smoothing)
    if isinstance(spec, str):
        return LossSpec(spec, 0.0 if label_smoothing is None else label_smoothing)
    if isinstance(spec, Mapping):
        values = dict(spec)
        name = str(values.pop("name", values.pop("loss", "cross_entropy")))
        smoothing_value = values.pop("label_smoothing", 0.0)
        if values:
            unknown = ", ".join(sorted(str(key) for key in values))
            raise ValueError(f"unknown loss-spec fields: {unknown}")
        if label_smoothing is not None:
            smoothing_value = label_smoothing
        return LossSpec(name, float(cast(float, smoothing_value)))
    raise TypeError("loss spec must be a LossSpec, string, or mapping")


def classification_loss(
    logits: Tensor,
    targets: Tensor,
    spec: LossSpec | str | Mapping[str, object] = "cross_entropy",
    *,
    reduction: Reduction = "mean",
) -> Tensor:
    """Compute CE, label-smoothed CE, or multiclass Brier loss.

    Computation is explicitly fp32 even when logits came from an AMP training
    forward.  Brier is the sum over classes and supports the same optional
    smoothed categorical targets as CE.
    """

    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    loss_spec = coerce_loss_spec(spec)
    logits_fp32 = logits.float()
    targets_long = targets.long()
    if logits_fp32.ndim < 2:
        raise ValueError("logits must have a class dimension")
    if logits_fp32.shape[0] != targets_long.shape[0]:
        raise ValueError("logits and targets must have the same batch size")

    if loss_spec.name == "cross_entropy":
        return functional.cross_entropy(
            logits_fp32,
            targets_long,
            reduction=reduction,
            label_smoothing=loss_spec.label_smoothing,
        )

    classes = logits_fp32.shape[-1]
    if classes <= 1:
        raise ValueError("Brier loss requires at least two classes")
    probabilities = functional.softmax(logits_fp32, dim=-1)
    one_hot = functional.one_hot(targets_long, num_classes=classes).to(probabilities.dtype)
    if loss_spec.label_smoothing:
        one_hot = one_hot * (1.0 - loss_spec.label_smoothing)
        one_hot = one_hot + loss_spec.label_smoothing / classes
    per_example = (probabilities - one_hot).square().sum(dim=-1)
    if reduction == "none":
        return per_example
    if reduction == "sum":
        return per_example.sum()
    return per_example.mean()


@dataclass(slots=True)
class TrainingConfig:
    """All choices that affect an individual optimization run."""

    epochs: int = 40
    optimizer: str = "sgd"
    lr: float = 0.1
    learning_rate: float | None = None
    momentum: float = 0.9
    weight_decay: float = 0.0
    adamw_betas: tuple[float, float] = (0.9, 0.999)
    adamw_eps: float = 1e-8
    scheduler: str = "cosine"
    min_lr: float = 0.0
    loss: str | LossSpec = "cross_entropy"
    label_smoothing: float = 0.0
    amp: bool = False
    device: str | torch.device = "cpu"
    seed: int = 0
    deterministic: bool = True
    run_id: str | None = None
    target_train_ce: float | None = None
    checkpoint_name: str = "checkpoint.pt"
    log_name: str = "train.jsonl"
    metrics_name: str = "metrics.json"

    def __post_init__(self) -> None:
        if self.learning_rate is not None:
            self.lr = float(self.learning_rate)
        self.learning_rate = self.lr
        self.optimizer = self.optimizer.strip().lower().replace(" ", "_")
        try:
            self.optimizer = _OPTIMIZER_ALIASES[self.optimizer]
        except KeyError as error:
            raise ValueError("optimizer must be SGD/momentum or AdamW") from error
        self.scheduler = self.scheduler.strip().lower().replace("-", "_")
        if self.scheduler not in {"cosine", "cosine_annealing"}:
            raise ValueError("only cosine scheduling is supported")
        if self.epochs < 0:
            raise ValueError("epochs must be non-negative")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(self.min_lr) or not 0 <= self.min_lr <= self.lr:
            raise ValueError("min_lr must be finite and in [0, lr]")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        beta1, beta2 = self.adamw_betas
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("AdamW betas must be in [0, 1)")
        if self.adamw_eps <= 0:
            raise ValueError("adamw_eps must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be a non-negative integer")
        if self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.run_id is not None and not self.run_id.strip():
            raise ValueError("run_id must be non-empty when provided")
        if self.target_train_ce is not None and self.target_train_ce < 0:
            raise ValueError("target_train_ce must be non-negative")
        for field_name in ("checkpoint_name", "log_name", "metrics_name"):
            value = cast(str, getattr(self, field_name))
            if not value or Path(value).name != value:
                raise ValueError(f"{field_name} must be a plain file name")
        # Validate now so invalid configs fail before model/device mutation.
        self.loss_spec()

    def loss_spec(self) -> LossSpec:
        return coerce_loss_spec(self.loss, label_smoothing=self.label_smoothing)


@dataclass(slots=True)
class TrainingResult:
    """Paths and terminal state of a complete or resumable training call."""

    checkpoint_path: Path
    metrics_path: Path
    log_path: Path
    epochs_completed: int
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    resumed: bool = False
    stopped_early: bool = False

    def __getitem__(self, key: str) -> Any:
        if key in self.metrics:
            return self.metrics[key]
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_path": str(self.checkpoint_path),
            "metrics_path": str(self.metrics_path),
            "log_path": str(self.log_path),
            "epochs_completed": self.epochs_completed,
            "metrics": self.metrics,
            "history": self.history,
            "resumed": self.resumed,
            "stopped_early": self.stopped_early,
        }


def coerce_training_config(
    config: TrainingConfig | Mapping[str, object] | object | None,
) -> TrainingConfig:
    if config is None:
        return TrainingConfig()
    if isinstance(config, TrainingConfig):
        return config
    if isinstance(config, Mapping):
        values = dict(config)
    elif hasattr(config, "model_dump"):
        values = dict(config.model_dump())
    elif hasattr(config, "__dict__"):
        values = dict(vars(config))
    else:
        raise TypeError("training config must be TrainingConfig, mapping, or config object")

    aliases = {
        "max_epochs": "epochs",
        "optimizer_name": "optimizer",
        "loss_name": "loss",
        "use_amp": "amp",
    }
    for old, new in aliases.items():
        if old in values:
            if new in values and values[new] != values[old]:
                raise ValueError(f"{old} conflicts with {new}")
            values[new] = values.pop(old)
    return TrainingConfig(**values)


def configure_determinism(seed: int, *, deterministic: bool = True) -> None:
    """Seed all local RNG libraries and configure deterministic Torch kernels."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be a non-negative integer")
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False


def _resolve_device(requested: str | torch.device) -> torch.device:
    if isinstance(requested, torch.device):
        device = requested
    else:
        normalized = requested.strip().lower()
        if normalized == "auto":
            if torch.cuda.is_available():
                normalized = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                normalized = "mps"
            else:
                normalized = "cpu"
        device = torch.device(normalized)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and (
        not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def _build_optimizer(model: nn.Module, config: TrainingConfig) -> Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model has no trainable parameters")
    if config.optimizer == "sgd":
        return SGD(
            parameters,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    return AdamW(
        parameters,
        lr=config.lr,
        betas=config.adamw_betas,
        eps=config.adamw_eps,
        weight_decay=config.weight_decay,
    )


def _build_scheduler(optimizer: Optimizer, config: TrainingConfig) -> LRScheduler:
    # PyTorch requires positive T_max.  With zero requested epochs no step is
    # ever taken, so one is the harmless well-defined placeholder.
    return CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.epochs),
        eta_min=config.min_lr,
    )


def _make_grad_scaler(enabled: bool) -> Any:
    amp: Any = torch.amp
    return amp.GradScaler("cuda", enabled=enabled)


def _amp_context(enabled: bool) -> Any:
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def _unpack_batch(batch: object) -> tuple[Tensor, Tensor]:
    if isinstance(batch, Mapping):
        inputs = batch.get("inputs", batch.get("input", batch.get("x")))
        targets = batch.get("targets", batch.get("target", batch.get("labels", batch.get("y"))))
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        inputs, targets = batch[0], batch[1]
    else:
        raise TypeError("a training batch must be a mapping or (inputs, targets) sequence")
    if not isinstance(inputs, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("batch inputs and targets must be torch tensors")
    return inputs, targets


def _move_batch(batch: object, device: torch.device) -> tuple[Tensor, Tensor]:
    inputs, targets = _unpack_batch(batch)
    non_blocking = device.type == "cuda"
    return (
        inputs.to(device=device, non_blocking=non_blocking),
        targets.to(device=device, dtype=torch.long, non_blocking=non_blocking),
    )


def _train_epoch(
    model: nn.Module,
    loader: BatchIterable,
    optimizer: Optimizer,
    scaler: Any,
    loss_spec: LossSpec,
    device: torch.device,
    *,
    amp_enabled: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for batch in loader:
        inputs, targets = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with _amp_context(amp_enabled):
            logits = model(inputs)
            loss = classification_loss(logits, targets, loss_spec, reduction="mean")
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError("non-finite training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = targets.shape[0]
        total_loss += float(loss.detach().float().item()) * batch_size
        total_examples += batch_size
    if total_examples == 0:
        raise ValueError("training loader yielded no examples")
    return total_loss / total_examples


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: BatchIterable,
    loss_spec: LossSpec | str | Mapping[str, object] = "cross_entropy",
    *,
    device: str | torch.device | None = None,
) -> dict[str, float | int]:
    """Evaluate data loss, ordinary CE and accuracy entirely in fp32."""

    resolved_device = next(model.parameters()).device if device is None else _resolve_device(device)
    spec = coerce_loss_spec(loss_spec)
    was_training = model.training
    model.eval()
    total_objective = 0.0
    total_ce = 0.0
    total_correct = 0
    total_examples = 0
    try:
        for batch in loader:
            inputs, targets = _move_batch(batch, resolved_device)
            logits = model(inputs).float()
            objective = classification_loss(logits, targets, spec, reduction="sum")
            ce = functional.cross_entropy(logits, targets, reduction="sum")
            # MPS does not implement float64 tensors.  Transfer the scalar to
            # CPU before promoting it for the host-side accumulator.
            total_objective += float(objective.detach().cpu().double().item())
            total_ce += float(ce.detach().cpu().double().item())
            total_correct += int((logits.argmax(dim=-1) == targets).sum().item())
            total_examples += targets.shape[0]
    finally:
        model.train(was_training)
    if total_examples == 0:
        raise ValueError("evaluation loader yielded no examples")
    return {
        "loss": total_objective / total_examples,
        "ce": total_ce / total_examples,
        "accuracy": total_correct / total_examples,
        "correct": total_correct,
        "examples": total_examples,
    }


def _numpy_rng_state() -> dict[str, object]:
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "algorithm": algorithm,
        "keys": np.asarray(keys, dtype=np.uint32).tolist(),
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _capture_rng_state() -> dict[str, object]:
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": _numpy_rng_state(),
        "torch": torch.get_rng_state().cpu(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [item.cpu() for item in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng_state(state: Mapping[str, object]) -> None:
    python_state = state.get("python")
    if python_state is not None:
        random.setstate(cast(tuple[Any, ...], python_state))
    numpy_state = state.get("numpy")
    if isinstance(numpy_state, Mapping):
        np.random.set_state(
            (
                str(numpy_state["algorithm"]),
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(cast(int, numpy_state["position"])),
                int(cast(int, numpy_state["has_gauss"])),
                float(cast(float, numpy_state["cached_gaussian"])),
            )
        )
    torch_state = state.get("torch")
    if isinstance(torch_state, Tensor):
        torch.set_rng_state(torch_state.cpu())
    cuda_state = state.get("cuda")
    if torch.cuda.is_available() and isinstance(cuda_state, list):
        normalized_cuda_state: list[Tensor] = []
        for item in cuda_state:
            if not isinstance(item, Tensor):
                raise TypeError("CUDA RNG state must contain tensors")
            normalized_cuda_state.append(item.detach().to(device="cpu", dtype=torch.uint8))
        torch.cuda.set_rng_state_all(normalized_cuda_state)


def _loader_generator(loader: object) -> torch.Generator | None:
    candidates = [getattr(loader, "generator", None)]
    sampler = getattr(loader, "sampler", None)
    candidates.append(getattr(sampler, "generator", None))
    batch_sampler = getattr(loader, "batch_sampler", None)
    candidates.append(getattr(getattr(batch_sampler, "sampler", None), "generator", None))
    for candidate in candidates:
        if isinstance(candidate, torch.Generator):
            return candidate
    return None


def _capture_loader_states(loaders: Mapping[str, object | None]) -> dict[str, Tensor]:
    states: dict[str, Tensor] = {}
    for name, loader in loaders.items():
        generator = _loader_generator(loader)
        if generator is not None:
            states[name] = generator.get_state().cpu()
    return states


def _restore_loader_states(
    loaders: Mapping[str, object | None], states: Mapping[str, object]
) -> None:
    for name, loader in loaders.items():
        generator = _loader_generator(loader)
        state = states.get(name)
        if generator is not None and isinstance(state, Tensor):
            generator.set_state(state.cpu())


def _cpu_fp32(value: Any) -> Any:
    if isinstance(value, Tensor):
        tensor = value.detach().cpu().clone()
        if tensor.is_floating_point():
            tensor = tensor.float()
        elif tensor.is_complex():
            tensor = tensor.to(torch.complex64)
        return tensor
    if isinstance(value, Mapping):
        return {key: _cpu_fp32(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_fp32(item) for item in value)
    if isinstance(value, list):
        return [_cpu_fp32(item) for item in value]
    return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, Tensor):
        if value.numel() != 1:
            return value.detach().cpu().tolist()
        return value.detach().cpu().item()
    if isinstance(value, Path | torch.device):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def capture_environment() -> dict[str, Any]:
    """Capture Python, Torch, hardware, platform, and installed packages.

    ``pip_freeze`` is reconstructed from installed distribution metadata.  It
    captures the package/version portion of ``pip freeze`` even in execution
    environments that intentionally omit the pip executable.
    """

    installed: set[str] = set()
    for distribution in importlib_metadata.distributions():
        name = cast(str | None, distribution.metadata["Name"])
        if name:
            installed.add(f"{name}=={distribution.version}")

    cuda_driver: int | str | None = None
    driver_getter = getattr(torch.cuda, "driver_version", None)
    if callable(driver_getter):
        try:
            cuda_driver = driver_getter()
        except RuntimeError:
            cuda_driver = None

    cuda_devices: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda_devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory": int(properties.total_memory),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
            )

    mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    cudnn = cast(Any, torch.backends.cudnn)
    cudnn_version = cudnn.version() if cudnn.is_available() else None
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "description": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "torch": {
            "version": str(torch.__version__),
            "cuda_build": torch.version.cuda,
            "cuda_driver": cuda_driver,
            "cudnn": cudnn_version,
            "cuda_available": torch.cuda.is_available(),
            "cuda_devices": cuda_devices,
            "mps_available": mps_available,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "pip_freeze": sorted(installed, key=str.casefold),
    }


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    content = json.dumps(_json_safe(payload), sort_keys=True, indent=2, allow_nan=False)
    _atomic_write_text(path, content + "\n")


def _write_jsonl(
    path: Path,
    environment: Mapping[str, Any],
    history: list[dict[str, Any]],
    *,
    run_id: str,
) -> None:
    rows = [
        json.dumps(
            _json_safe({"event": "environment", "run_id": run_id, **environment}),
            sort_keys=True,
            allow_nan=False,
        )
    ]
    for metrics in history:
        row = {"event": "epoch_end", "run_id": run_id, **metrics}
        rows.append(json.dumps(_json_safe(row), sort_keys=True, allow_nan=False))
    _atomic_write_text(path, "\n".join(rows) + "\n")


def _atomic_torch_save(path: Path, checkpoint: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(checkpoint), temporary)
    os.replace(temporary, path)


def _torch_load(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        loaded = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # pragma: no cover - compatibility with older PyTorch
        loaded = torch.load(path, map_location=device)
    if not isinstance(loaded, dict):
        raise ValueError("checkpoint root must be a dictionary")
    return cast(dict[str, Any], loaded)


def _config_payload(config: TrainingConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["device"] = str(config.device)
    if isinstance(config.loss, LossSpec):
        payload["loss"] = asdict(config.loss)
    return cast(dict[str, Any], _json_safe(payload))


def _checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    scaler: Any,
    config: TrainingConfig,
    epochs_completed: int,
    history: list[dict[str, Any]],
    metrics: dict[str, Any],
    environment: Mapping[str, Any],
    loaders: Mapping[str, object | None],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "epoch": epochs_completed,
        "epochs_completed": epochs_completed,
        "model_state_dict": _cpu_fp32(model.state_dict()),
        "optimizer_state_dict": _cpu_fp32(optimizer.state_dict()),
        "scheduler_state_dict": _cpu_fp32(scheduler.state_dict()),
        "scaler_state_dict": _cpu_fp32(scaler.state_dict()),
        "config": _config_payload(config),
        "history": history,
        "metrics": metrics,
        "environment": dict(environment),
        "rng_state": _capture_rng_state(),
        "loader_generator_states": _capture_loader_states(loaders),
    }


def train(
    model: nn.Module,
    train_loader: BatchIterable,
    config: TrainingConfig | Mapping[str, object] | object | None = None,
    output_dir: str | Path = "artifacts/checkpoints/run",
    *,
    cfg: TrainingConfig | Mapping[str, object] | object | None = None,
    train_eval_loader: BatchIterable | None = None,
    val_loader: BatchIterable | None = None,
    resume: bool | str | Path = False,
    resume_from: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    max_epochs_this_call: int | None = None,
) -> TrainingResult:
    """Train a classifier and maintain one atomic, resume-safe checkpoint.

    ``max_epochs_this_call`` is an operational interruption hook used by smoke
    and resume tests.  It never changes the planned cosine horizon in
    ``config.epochs``.
    """

    if config is not None and cfg is not None:
        raise ValueError("pass either config or cfg, not both")
    training_config = coerce_training_config(config if config is not None else cfg)
    if max_epochs_this_call is not None and max_epochs_this_call < 0:
        raise ValueError("max_epochs_this_call must be non-negative")

    configure_determinism(training_config.seed, deterministic=training_config.deterministic)
    device = _resolve_device(training_config.device)
    model.to(device=device, dtype=torch.float32)
    optimizer = _build_optimizer(model, training_config)
    scheduler = _build_scheduler(optimizer, training_config)
    amp_enabled = bool(training_config.amp and device.type == "cuda")
    scaler = _make_grad_scaler(amp_enabled)
    loss_spec = training_config.loss_spec()

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    resolved_checkpoint = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else destination / training_config.checkpoint_name
    )
    metrics_path = destination / training_config.metrics_name
    log_path = destination / training_config.log_name
    run_id = training_config.run_id or destination.name
    environment = capture_environment()

    resume_path: Path | None = None
    if resume_from is not None:
        resume_path = Path(resume_from)
    elif isinstance(resume, (str, Path)):
        resume_path = Path(resume)
    elif resume:
        resume_path = resolved_checkpoint
    if resume_path is not None and checkpoint_path is None:
        # Continuing an explicitly named checkpoint should update that same
        # artifact unless the caller deliberately supplies a new destination.
        resolved_checkpoint = resume_path
    resumed = resume_path is not None and resume_path.exists()

    epochs_completed = 0
    history: list[dict[str, Any]] = []
    terminal_metrics: dict[str, Any] = {}
    loaders: dict[str, object | None] = {
        "train": train_loader,
        "train_eval": train_eval_loader,
        "val": val_loader,
    }
    if resumed:
        assert resume_path is not None
        checkpoint = _torch_load(resume_path, device)
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("model_state"))
        if not isinstance(state_dict, Mapping):
            raise ValueError("checkpoint is missing model_state_dict")
        model.load_state_dict(state_dict)
        optimizer_state = checkpoint.get("optimizer_state_dict")
        scheduler_state = checkpoint.get("scheduler_state_dict")
        scaler_state = checkpoint.get("scaler_state_dict")
        if isinstance(optimizer_state, Mapping):
            optimizer.load_state_dict(dict(optimizer_state))
        if isinstance(scheduler_state, Mapping):
            scheduler.load_state_dict(dict(scheduler_state))
        if isinstance(scaler_state, Mapping):
            scaler.load_state_dict(scaler_state)
        epochs_completed = int(checkpoint.get("epochs_completed", checkpoint.get("epoch", 0)))
        raw_history = checkpoint.get("history", [])
        if not isinstance(raw_history, list):
            raise ValueError("checkpoint history must be a list")
        history = [dict(row) for row in raw_history if isinstance(row, Mapping)]
        raw_metrics = checkpoint.get("metrics", {})
        if isinstance(raw_metrics, Mapping):
            terminal_metrics = dict(raw_metrics)
        saved_environment = checkpoint.get("environment")
        if isinstance(saved_environment, Mapping):
            environment = dict(saved_environment)
        loader_states = checkpoint.get("loader_generator_states", {})
        if isinstance(loader_states, Mapping):
            _restore_loader_states(loaders, loader_states)
        rng_state = checkpoint.get("rng_state", {})
        if isinstance(rng_state, Mapping):
            _restore_rng_state(rng_state)
        # Repair a log/metrics write interrupted immediately after the atomic
        # checkpoint replacement without duplicating epoch rows.
        _write_jsonl(log_path, environment, history, run_id=run_id)
        if terminal_metrics:
            _write_json(metrics_path, terminal_metrics)

    if epochs_completed > training_config.epochs:
        raise ValueError(
            f"checkpoint has {epochs_completed} completed epochs, "
            f"but config requests only {training_config.epochs}"
        )
    stop_epoch = training_config.epochs
    if max_epochs_this_call is not None:
        stop_epoch = min(stop_epoch, epochs_completed + max_epochs_this_call)

    previous_train_ce = terminal_metrics.get("train_ce")
    matched = bool(
        training_config.target_train_ce is not None
        and isinstance(previous_train_ce, (int, float))
        and float(previous_train_ce) <= training_config.target_train_ce
    )
    if matched:
        stop_epoch = epochs_completed
    for epoch_index in range(epochs_completed, stop_epoch):
        lr_used = float(optimizer.param_groups[0]["lr"])
        optimization_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            loss_spec,
            device,
            amp_enabled=amp_enabled,
        )
        metric_loader = train_loader if train_eval_loader is None else train_eval_loader
        train_metrics = evaluate_classifier(model, metric_loader, loss_spec, device=device)
        epoch_metrics: dict[str, Any] = {
            "epoch": epoch_index + 1,
            "lr": lr_used,
            "optimization_loss": optimization_loss,
            "train_loss": train_metrics["loss"],
            "train_ce": train_metrics["ce"],
            "train_accuracy": train_metrics["accuracy"],
            "train_examples": train_metrics["examples"],
            "amp_enabled": amp_enabled,
        }
        if val_loader is not None:
            val_metrics = evaluate_classifier(model, val_loader, loss_spec, device=device)
            epoch_metrics.update(
                {
                    "val_loss": val_metrics["loss"],
                    "val_ce": val_metrics["ce"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_examples": val_metrics["examples"],
                }
            )
        scheduler.step()
        epochs_completed = epoch_index + 1
        matched = bool(
            training_config.target_train_ce is not None
            and float(train_metrics["ce"]) <= training_config.target_train_ce
        )
        history.append(epoch_metrics)

        if matched:
            status = "matched"
        elif epochs_completed >= training_config.epochs:
            status = "done"
        elif epochs_completed >= stop_epoch:
            status = "paused"
        else:
            status = "running"
        terminal_metrics = {
            **epoch_metrics,
            "epochs_completed": epochs_completed,
            "run_id": run_id,
            "status": status,
            "target_train_ce": training_config.target_train_ce,
            "target_reached": matched,
            "amp_requested": bool(training_config.amp),
            "amp_enabled": amp_enabled,
            "device": str(device),
            "optimizer": training_config.optimizer,
            "loss": loss_spec.name,
            "label_smoothing": loss_spec.label_smoothing,
        }
        payload = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=training_config,
            epochs_completed=epochs_completed,
            history=history,
            metrics=terminal_metrics,
            environment=environment,
            loaders=loaders,
        )
        _atomic_torch_save(resolved_checkpoint, payload)
        _write_jsonl(log_path, environment, history, run_id=run_id)
        _write_json(metrics_path, terminal_metrics)
        if matched:
            break

    if not terminal_metrics:
        status = "done" if epochs_completed >= training_config.epochs else "paused"
        terminal_metrics = {
            "epochs_completed": epochs_completed,
            "run_id": run_id,
            "status": status,
            "target_train_ce": training_config.target_train_ce,
            "target_reached": False,
            "amp_requested": bool(training_config.amp),
            "amp_enabled": amp_enabled,
            "device": str(device),
            "optimizer": training_config.optimizer,
            "loss": loss_spec.name,
            "label_smoothing": loss_spec.label_smoothing,
        }

    incomplete = epochs_completed < training_config.epochs and not matched
    if incomplete and terminal_metrics.get("status") == "running":
        terminal_metrics["status"] = "paused"
        # Persist the operational status outside the scientific checkpoint;
        # resume uses epochs/history and remains unaffected by this label.
        _write_json(metrics_path, terminal_metrics)

    # Zero-epoch runs still produce a valid fp32 checkpoint and empty JSONL.
    if not resolved_checkpoint.exists():
        payload = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=training_config,
            epochs_completed=epochs_completed,
            history=history,
            metrics=terminal_metrics,
            environment=environment,
            loaders=loaders,
        )
        _atomic_torch_save(resolved_checkpoint, payload)
        _write_jsonl(log_path, environment, history, run_id=run_id)
        _write_json(metrics_path, terminal_metrics)

    return TrainingResult(
        checkpoint_path=resolved_checkpoint,
        metrics_path=metrics_path,
        log_path=log_path,
        epochs_completed=epochs_completed,
        metrics=terminal_metrics,
        history=history,
        resumed=resumed,
        stopped_early=matched and epochs_completed < training_config.epochs,
    )


train_model = train
run_training = train
fit = train
TrainConfig = TrainingConfig


__all__ = [
    "LossSpec",
    "TrainConfig",
    "TrainingConfig",
    "TrainingResult",
    "capture_environment",
    "classification_loss",
    "coerce_loss_spec",
    "coerce_training_config",
    "configure_determinism",
    "evaluate_classifier",
    "fit",
    "run_training",
    "train",
    "train_model",
]
