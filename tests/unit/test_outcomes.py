from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.lockbox import write_outcomes
from src.evaluation.outcomes import equal_mass_ece, metrics_from_logits


def test_equal_mass_ece_is_zero_for_exactly_calibrated_group() -> None:
    # All predictions have confidence .8 and exactly 80% are correct.
    probs = np.tile(np.array([0.8, 0.2]), (10, 1))
    labels = np.array([0] * 8 + [1] * 2)
    assert equal_mass_ece(probs, labels, bins=1) < 1e-12


def test_metrics_from_logits_are_finite_and_bounded() -> None:
    logits = np.array([[9.0, -2.0], [-1.0, 4.0], [0.0, 0.0]])
    metrics = metrics_from_logits(logits, np.array([0, 1, 0]))
    assert 0.0 <= metrics.accuracy <= 1.0
    assert metrics.nll >= 0.0
    assert 0.0 <= metrics.ece_15_equal_mass <= 1.0
    assert metrics.brier >= 0.0


def test_lockbox_outcomes_are_routed_with_lineage(tmp_path) -> None:
    path = write_outcomes(
        "run-1",
        {"gap_acc": 0.1, "test_ece": 0.02},
        config_hash="config-hash",
        code_sha="code-sha",
        lockbox=True,
        artifact_root=tmp_path,
    )
    assert path.parent == tmp_path / "lockbox"
    frame = pd.read_parquet(path)
    assert frame.loc[0, "run_id"] == "run-1"
    assert frame.loc[0, "config_hash"] == "config-hash"
    assert frame.loc[0, "code_sha"] == "code-sha"
    assert frame.loc[0, "replicate_id"] == 0
