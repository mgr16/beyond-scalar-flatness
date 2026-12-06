"""Training wrapper for the preregistered matched-train-CE population."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from torch import nn

from src.training.train import (
    BatchIterable,
    TrainingConfig,
    TrainingResult,
    coerce_training_config,
    train,
)


@dataclass(frozen=True, slots=True)
class MatchedLossConfig:
    """Stopping rule frozen for matched-loss runs."""

    target_ce: float = 0.05
    max_epochs: int = 120

    def __post_init__(self) -> None:
        if self.target_ce < 0:
            raise ValueError("target_ce must be non-negative")
        if self.max_epochs <= 0:
            raise ValueError("max_epochs must be positive")


def train_to_matched_loss(
    model: nn.Module,
    train_loader: BatchIterable,
    training_config: TrainingConfig | Mapping[str, object] | object | None = None,
    output_dir: str | Path = "artifacts/checkpoints/matched_loss",
    *,
    matched_config: MatchedLossConfig | None = None,
    target_ce: float | None = None,
    max_epochs: int | None = None,
    train_eval_loader: BatchIterable | None = None,
    val_loader: BatchIterable | None = None,
    resume: bool | str | Path = False,
    resume_from: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    max_epochs_this_call: int | None = None,
) -> TrainingResult:
    """Train until ordinary train CE reaches the target, capped by epochs.

    The stopping metric is unsmoothed CE even when the optimization objective
    is label-smoothed CE or Brier.  This makes matched-loss pairs comparable
    across the preregistered objective families.
    """

    if matched_config is not None and (target_ce is not None or max_epochs is not None):
        raise ValueError("pass matched_config or target_ce/max_epochs overrides, not both")
    if matched_config is None:
        rule = MatchedLossConfig(
            target_ce=0.05 if target_ce is None else target_ce,
            max_epochs=120 if max_epochs is None else max_epochs,
        )
    else:
        rule = matched_config

    base = coerce_training_config(training_config)
    config = replace(base, epochs=rule.max_epochs, target_train_ce=rule.target_ce)
    return train(
        model,
        train_loader,
        config,
        output_dir,
        train_eval_loader=train_eval_loader,
        val_loader=val_loader,
        resume=resume,
        resume_from=resume_from,
        checkpoint_path=checkpoint_path,
        max_epochs_this_call=max_epochs_this_call,
    )


train_matched_loss = train_to_matched_loss
matched_loss_train = train_to_matched_loss


__all__ = [
    "MatchedLossConfig",
    "matched_loss_train",
    "train_matched_loss",
    "train_to_matched_loss",
]
