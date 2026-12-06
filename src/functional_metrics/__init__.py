"""Function-space distances and fused perturbation evaluation."""

from .distances import DistanceMetrics, all_distances
from .fused_eval import (
    BaseOutputs,
    FixedBatch,
    LossSpec,
    PerturbationRow,
    compute_base_outputs,
    evaluate_perturbation,
)

__all__ = [
    "BaseOutputs",
    "DistanceMetrics",
    "FixedBatch",
    "LossSpec",
    "PerturbationRow",
    "all_distances",
    "compute_base_outputs",
    "evaluate_perturbation",
]
