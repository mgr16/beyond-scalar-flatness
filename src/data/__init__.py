"""Dataset preparation with explicit train/probe/validation boundaries."""

from .noise import LabelNoiseResult, inject_symmetric_label_noise
from .probes import ProbeBatch, UnlabeledProbeDataset, select_probe_indices
from .splits import SplitIndices, canonical_split, split_digest

__all__ = [
    "LabelNoiseResult",
    "ProbeBatch",
    "SplitIndices",
    "UnlabeledProbeDataset",
    "canonical_split",
    "inject_symmetric_label_noise",
    "select_probe_indices",
    "split_digest",
]
