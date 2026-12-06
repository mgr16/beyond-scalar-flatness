"""Fused evaluation of loss change and all frozen function distances."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.perturbations.families import PerturbationVector, applied

from .distances import all_distances

BatchInputs = Tensor | tuple[Any, ...] | list[Any] | Mapping[str, Any]
PerExampleLoss = Callable[[Tensor, Tensor], Tensor]

NumericsMode = Literal["p1_legacy", "strict"]
NUMERICS_MODES: tuple[NumericsMode, ...] = ("p1_legacy", "strict")
STRICT_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
# ESC-004 D9.1: the canonical P1 profiles ran in a fresh process with PyTorch defaults (cuDNN
# TF32 on for convolutions, matmul TF32 off, no deterministic algorithms).  Remaining P1
# profiles must reproduce exactly this state, including after an in-process training run that
# switched to deterministic kernels (random-label controls).
P1_LEGACY_NUMERICS: Mapping[str, bool | str] = {
    "cudnn_allow_tf32": True,
    "matmul_allow_tf32": False,
    "deterministic": False,
    "cudnn_deterministic": False,
    "cudnn_benchmark": False,
    "float32_matmul_precision": "highest",
}
# ESC-004 D9.2/D9.4: baselines (and every P2 producer) run deterministically without TF32.
STRICT_NUMERICS: Mapping[str, bool | str] = {
    "cudnn_allow_tf32": False,
    "matmul_allow_tf32": False,
    "deterministic": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "float32_matmul_precision": "highest",
}


def numerics_flags() -> dict[str, bool | str]:
    """Current process-wide Torch numeric flags recorded by every ledger event (D9.3)."""

    cudnn = cast(Any, torch.backends.cudnn)
    return {
        "cudnn_allow_tf32": bool(cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(cudnn.deterministic),
        "cudnn_benchmark": bool(cudnn.benchmark),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }


def configure_inference_numerics(mode: str) -> dict[str, bool | str]:
    """Set the ESC-004 D9 numeric mode and return the resulting flags with ``numerics_mode``.

    ``p1_legacy`` restores the canonical P1 profile state (a no-op in a fresh process).
    ``strict`` enables deterministic kernels and disables TF32 in matmul and cuDNN; it must be
    called before the first CUDA call of the process (D9.2), otherwise it fails closed.
    """

    if mode not in NUMERICS_MODES:
        raise ValueError(f"numerics mode must be one of {NUMERICS_MODES}, got {mode!r}")
    target = P1_LEGACY_NUMERICS if mode == "p1_legacy" else STRICT_NUMERICS
    if mode == "strict":
        if cast(Any, torch.cuda).is_initialized():
            raise RuntimeError(
                "strict numerics must be configured before the first CUDA call (ESC-004 D9.2)"
            )
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", STRICT_CUBLAS_WORKSPACE_CONFIG)
    cudnn = cast(Any, torch.backends.cudnn)
    torch.set_float32_matmul_precision(str(target["float32_matmul_precision"]))
    torch.use_deterministic_algorithms(bool(target["deterministic"]))
    cudnn.deterministic = bool(target["cudnn_deterministic"])
    cudnn.benchmark = bool(target["cudnn_benchmark"])
    cudnn.allow_tf32 = bool(target["cudnn_allow_tf32"])
    torch.backends.cuda.matmul.allow_tf32 = bool(target["matmul_allow_tf32"])
    state = numerics_flags()
    drift = sorted(key for key, value in target.items() if state[key] != value)
    if drift:
        raise RuntimeError(f"Torch did not accept the {mode} numeric flags: {drift}")
    return {"numerics_mode": mode, **state}


def fp64_sum_cpu(values: Tensor) -> Tensor:
    """Accumulate values in CPU fp64, including when their source is MPS."""

    return values.detach().to(device="cpu").to(dtype=torch.float64).sum()


@dataclass(frozen=True, slots=True)
class FixedBatch:
    """An immutable logical batch used for every perturbation of one run."""

    inputs: BatchInputs
    targets: Tensor | None = None

    def __len__(self) -> int:
        return _batch_size(self.inputs)


@dataclass(frozen=True, slots=True)
class LossSpec:
    """Data-loss objective, explicitly excluding optimizer weight decay."""

    name: str = "cross_entropy"
    label_smoothing: float = 0.0
    class_weights: Tensor | None = None
    ignore_index: int = -100
    loss_fn: PerExampleLoss | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must lie in [0, 1)")

    @property
    def normalized_name(self) -> str:
        return self.name.strip().lower().replace("-", "_").replace(" ", "_")

    def per_example(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Evaluate examples in fp32 without any reduction."""

        logits32 = logits.to(dtype=torch.float32)
        targets = targets.to(device=logits32.device)
        if self.loss_fn is not None:
            losses = self.loss_fn(logits32, targets)
        elif self.normalized_name in {
            "ce",
            "cross_entropy",
            "crossentropy",
            "ce_ls",
            "cross_entropy_label_smoothing",
        }:
            weights = (
                None
                if self.class_weights is None
                else self.class_weights.to(device=logits32.device, dtype=torch.float32)
            )
            losses = F.cross_entropy(
                logits32,
                targets.long(),
                weight=weights,
                ignore_index=self.ignore_index,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
        elif self.normalized_name in {"brier", "brier_score"}:
            if logits32.ndim != 2:
                raise ValueError("Brier loss expects [batch, classes] logits")
            probabilities = logits32.softmax(dim=-1)
            target_probabilities = F.one_hot(targets.long(), num_classes=logits32.shape[-1]).to(
                torch.float32
            )
            if self.label_smoothing:
                target_probabilities = (
                    1.0 - self.label_smoothing
                ) * target_probabilities + self.label_smoothing / logits32.shape[-1]
            losses = (probabilities - target_probabilities).square().sum(dim=-1)
        else:
            raise ValueError(f"unsupported data loss {self.name!r}")
        if losses.ndim != 1 or losses.shape[0] != logits32.shape[0]:
            raise ValueError(
                "loss objective must return one fp32 value per example; "
                f"got shape {tuple(losses.shape)}"
            )
        return losses.to(dtype=torch.float32)

    def fingerprint(self) -> str:
        payload = {
            "name": self.normalized_name,
            "label_smoothing": self.label_smoothing,
            "ignore_index": self.ignore_index,
            "has_class_weights": self.class_weights is not None,
            "custom": self.loss_fn is not None,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class BaseOutputs:
    """Clean outputs cached once and reused for all perturbations."""

    train_losses: Tensor
    probe_logits: Tensor
    train_size: int
    probe_size: int
    loss_fingerprint: str
    run_id: str = ""

    @property
    def train_loss(self) -> float:
        # Per-example values remain fp32; only this aggregation is fp64.
        return float(fp64_sum_cpu(self.train_losses) / self.train_size)


@dataclass(frozen=True, slots=True)
class PerturbationRow:
    run_id: str
    family: str
    sigma: float
    delta_idx: int
    delta_loss: float
    jsd: float
    l2_logits: float
    cos: float
    dmargin: float
    disagree: float
    kl_sym: float
    replicate_id: int = 0
    config_hash: str = "unknown"
    code_sha: str = "unknown"

    def as_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def _tensor_leaves(value: Any) -> list[Tensor]:
    if isinstance(value, Tensor):
        return [value]
    if isinstance(value, Mapping):
        leaves: list[Tensor] = []
        for item in value.values():
            leaves.extend(_tensor_leaves(item))
        return leaves
    if isinstance(value, (tuple, list)):
        leaves = []
        for item in value:
            leaves.extend(_tensor_leaves(item))
        return leaves
    return []


def _batch_size(inputs: BatchInputs) -> int:
    leaves = _tensor_leaves(inputs)
    if not leaves:
        raise TypeError("batch inputs must contain at least one Tensor")
    if any(leaf.ndim == 0 for leaf in leaves):
        raise ValueError("batch tensors must have a leading example dimension")
    sizes = {int(leaf.shape[0]) for leaf in leaves}
    if len(sizes) != 1:
        raise ValueError(f"inconsistent leading batch dimensions: {sorted(sizes)}")
    return sizes.pop()


def _concat_inputs(first: Any, second: Any) -> Any:
    if isinstance(first, Tensor) and isinstance(second, Tensor):
        if first.shape[1:] != second.shape[1:]:
            raise ValueError("train_eval and probe input shapes are incompatible")
        return torch.cat((first, second), dim=0)
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        if tuple(first) != tuple(second):
            raise ValueError("train_eval and probe mappings have different keys/order")
        return {key: _concat_inputs(first[key], second[key]) for key in first}
    if isinstance(first, tuple) and isinstance(second, tuple):
        if len(first) != len(second):
            raise ValueError("train_eval and probe tuples differ in length")
        return tuple(_concat_inputs(left, right) for left, right in zip(first, second, strict=True))
    if isinstance(first, list) and isinstance(second, list):
        if len(first) != len(second):
            raise ValueError("train_eval and probe lists differ in length")
        return [_concat_inputs(left, right) for left, right in zip(first, second, strict=True)]
    if first == second:
        # Permit shared non-tensor metadata in structured model inputs.
        return first
    raise TypeError("train_eval and probe input structures differ")


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device=device)
    if isinstance(value, Mapping):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    return value


def _slice_inputs(value: Any, start: int, stop: int) -> Any:
    if isinstance(value, Tensor):
        return value[start:stop]
    if isinstance(value, Mapping):
        return {key: _slice_inputs(item, start, stop) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_inputs(item, start, stop) for item in value)
    if isinstance(value, list):
        return [_slice_inputs(item, start, stop) for item in value]
    return value


def _model_device(model: nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(model.buffers(), None)
    return torch.device("cpu") if buffer is None else buffer.device


def _forward(model: nn.Module, inputs: Any) -> Any:
    if isinstance(inputs, Mapping):
        return model(**inputs)
    if isinstance(inputs, (tuple, list)):
        return model(*inputs)
    return model(inputs)


def _extract_logits(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, Mapping):
        for key in ("logits", "output", "predictions"):
            value = output.get(key)
            if isinstance(value, Tensor):
                return value
    logits = getattr(output, "logits", None)
    if isinstance(logits, Tensor):
        return logits
    if isinstance(output, Sequence) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError("model output does not expose a logits Tensor")


def _coerce_batch(batch: FixedBatch | tuple[BatchInputs, Tensor | None]) -> FixedBatch:
    if isinstance(batch, FixedBatch):
        return batch
    if isinstance(batch, tuple) and len(batch) == 2:
        return FixedBatch(inputs=batch[0], targets=batch[1])
    raise TypeError("expected FixedBatch or an (inputs, targets) tuple")


def _coerce_loss_spec(loss_spec: LossSpec | PerExampleLoss | Any) -> LossSpec:
    if isinstance(loss_spec, LossSpec):
        return loss_spec
    if callable(loss_spec):
        return LossSpec(name="custom", loss_fn=loss_spec)
    name = getattr(loss_spec, "name", getattr(loss_spec, "kind", None))
    if name is None:
        raise TypeError("loss_spec must be LossSpec, callable, or expose name/kind")
    return LossSpec(
        name=str(name),
        label_smoothing=float(getattr(loss_spec, "label_smoothing", 0.0)),
        class_weights=getattr(loss_spec, "class_weights", None),
        ignore_index=int(getattr(loss_spec, "ignore_index", -100)),
    )


def _fused_logits(
    model: nn.Module, train_eval: FixedBatch, probe: FixedBatch
) -> tuple[Tensor, Tensor]:
    train_size = len(train_eval)
    combined = _concat_inputs(train_eval.inputs, probe.inputs)
    expected = train_size + len(probe)
    # Keep train/probe logically fused while bounding activation memory for
    # convolutional models.  Outputs are concatenated on the accelerator; only
    # model-forward batch boundaries change, never examples or reductions.
    batch_size = int(getattr(model, "profile_batch_size", 1_024))
    if batch_size <= 0:
        raise ValueError("profile_batch_size must be positive")
    device = _model_device(model)
    rows: list[Tensor] = []
    for start in range(0, expected, batch_size):
        chunk = _slice_inputs(combined, start, min(start + batch_size, expected))
        chunk = _to_device(chunk, device)
        rows.append(_extract_logits(_forward(model, chunk)).to(dtype=torch.float32))
    logits = torch.cat(rows, dim=0)
    if logits.ndim < 2 or logits.shape[0] != expected:
        raise ValueError(f"model returned logits shape {tuple(logits.shape)} for {expected} inputs")
    return logits[:train_size], logits[train_size:]


def compute_base_outputs(
    model: nn.Module,
    train_eval: FixedBatch | tuple[BatchInputs, Tensor],
    probe: FixedBatch | tuple[BatchInputs, None],
    loss_spec: LossSpec | PerExampleLoss | Any,
    *,
    run_id: str = "",
) -> BaseOutputs:
    """Cache clean train losses and probe logits using one fused forward pass."""

    train_eval = _coerce_batch(train_eval)
    probe = _coerce_batch(probe)
    spec = _coerce_loss_spec(loss_spec)
    if train_eval.targets is None:
        raise ValueError("train_eval targets are required for delta-L")
    if len(train_eval) != int(train_eval.targets.shape[0]):
        raise ValueError("train_eval inputs/targets differ in length")
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            train_logits, probe_logits = _fused_logits(model, train_eval, probe)
            losses = spec.per_example(
                train_logits,
                train_eval.targets.to(device=train_logits.device),
            )
    finally:
        model.train(was_training)
    return BaseOutputs(
        train_losses=losses.detach().to(dtype=torch.float32).clone(),
        probe_logits=probe_logits.detach().to(dtype=torch.float32).clone(),
        train_size=len(train_eval),
        probe_size=len(probe),
        loss_fingerprint=spec.fingerprint(),
        run_id=run_id,
    )


def evaluate_perturbation(
    model: nn.Module,
    delta: PerturbationVector,
    train_eval: FixedBatch | tuple[BatchInputs, Tensor],
    probe: FixedBatch | tuple[BatchInputs, None],
    base_outputs: BaseOutputs,
    loss_spec: LossSpec | PerExampleLoss | Any,
) -> PerturbationRow:
    """Evaluate one perturbation in one logical fused train+probe pass.

    Loss values are generated per example in fp32.  Both sums and their
    subtraction are performed in fp64, as required by FROZEN-01.
    """

    train_eval = _coerce_batch(train_eval)
    probe = _coerce_batch(probe)
    spec = _coerce_loss_spec(loss_spec)
    if train_eval.targets is None:
        raise ValueError("train_eval targets are required for delta-L")
    if base_outputs.train_size != len(train_eval) or base_outputs.probe_size != len(probe):
        raise ValueError("base_outputs were computed for different fixed batches")
    if base_outputs.loss_fingerprint != spec.fingerprint():
        raise ValueError("base_outputs were computed with a different loss objective")
    was_training = model.training
    try:
        model.eval()
        with applied(model, delta), torch.no_grad():
            train_logits, perturbed_probe_logits = _fused_logits(model, train_eval, probe)
            perturbed_losses = spec.per_example(
                train_logits,
                train_eval.targets.to(device=train_logits.device),
            )
    finally:
        model.train(was_training)

    perturbed_sum = fp64_sum_cpu(perturbed_losses)
    base_sum = fp64_sum_cpu(base_outputs.train_losses)
    delta_loss = float((perturbed_sum - base_sum) / base_outputs.train_size)
    distances = all_distances(base_outputs.probe_logits, perturbed_probe_logits).as_floats()
    return PerturbationRow(
        run_id=base_outputs.run_id,
        family=delta.family,
        sigma=float(delta.sigma),
        delta_idx=int(delta.direction_idx),
        delta_loss=delta_loss,
        jsd=distances["jsd"],
        l2_logits=distances["l2_logits"],
        cos=distances["cos"],
        dmargin=distances["dmargin"],
        disagree=distances["disagree"],
        kl_sym=distances["kl_sym"],
        replicate_id=int(delta.replicate_id),
    )


__all__ = [
    "NUMERICS_MODES",
    "P1_LEGACY_NUMERICS",
    "STRICT_NUMERICS",
    "BaseOutputs",
    "BatchInputs",
    "FixedBatch",
    "LossSpec",
    "NumericsMode",
    "PerturbationRow",
    "compute_base_outputs",
    "configure_inference_numerics",
    "evaluate_perturbation",
    "fp64_sum_cpu",
    "numerics_flags",
]
