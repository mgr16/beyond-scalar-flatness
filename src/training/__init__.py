"""Training loops and loss definitions."""

from src.training.matched_loss import MatchedLossConfig, train_matched_loss, train_to_matched_loss
from src.training.train import (
    LossSpec,
    TrainConfig,
    TrainingConfig,
    TrainingResult,
    capture_environment,
    classification_loss,
    configure_determinism,
    evaluate_classifier,
    fit,
    run_training,
    train,
    train_model,
)

__all__ = [
    "LossSpec",
    "MatchedLossConfig",
    "TrainConfig",
    "TrainingConfig",
    "TrainingResult",
    "capture_environment",
    "classification_loss",
    "configure_determinism",
    "evaluate_classifier",
    "fit",
    "run_training",
    "train",
    "train_matched_loss",
    "train_model",
    "train_to_matched_loss",
]
