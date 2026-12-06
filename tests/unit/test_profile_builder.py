from __future__ import annotations

import pandas as pd
import pytest
import torch
from torch import nn

from src.functional_metrics.fused_eval import FixedBatch, LossSpec
from src.loss_profiles.profile_builder import (
    PROFILE_KEY,
    ProfileConfig,
    build_profile,
    empirical_joint_cdf,
)


def _runtime() -> tuple[nn.Module, FixedBatch, FixedBatch]:
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    train_eval = FixedBatch(torch.randn(8, 4), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1]))
    probe = FixedBatch(torch.randn(5, 4))
    return model, train_eval, probe


@pytest.mark.parquet
def test_profile_row_count_and_resume_are_idempotent(tmp_path) -> None:
    model, train_eval, probe = _runtime()
    output = tmp_path / "raw.parquet"
    cfg = ProfileConfig(
        model=model,
        train_eval=train_eval,
        probe=probe,
        loss_spec=LossSpec(),
        output_path=output,
        families=("A", "B"),
        sigmas={"A": (0.0, 0.01), "B": (0.0, 0.03)},
        n_directions=3,
        write_every=2,
        n_bootstrap=0,
    )
    assert build_profile("run", cfg) == output
    frame = pd.read_parquet(output)
    assert len(frame) == 2 * 2 * 3
    assert not frame.duplicated(list(PROFILE_KEY)).any()

    # Simulate an interrupted artifact, then verify only the absent key returns.
    frame.iloc[:-1].to_parquet(output, index=False)
    build_profile("run", cfg)
    resumed = pd.read_parquet(output)
    assert len(resumed) == 2 * 2 * 3
    assert not resumed.duplicated(list(PROFILE_KEY)).any()
    before = output.read_bytes()
    build_profile("run", cfg)
    assert output.read_bytes() == before


def test_joint_cdf_is_monotone_and_in_unit_interval() -> None:
    profile = pd.DataFrame(
        {
            "run_id": ["r"] * 4,
            "family": ["B"] * 4,
            "sigma": [0.03] * 4,
            "replicate_id": [0] * 4,
            "delta_loss": [-0.1, 0.0, 0.1, 0.2],
            "jsd": [0.2, 0.1, 0.05, 0.0],
        }
    )
    cdf = empirical_joint_cdf(profile, (-0.2, 0.0, 0.3), (0.0, 0.1, 0.3))
    assert cdf["probability"].between(0.0, 1.0).all()
    grid = cdf.pivot(index="epsilon", columns="tau", values="probability")
    assert bool((grid.diff(axis=0).dropna() >= 0).all().all())
    assert bool((grid.diff(axis=1).dropna(axis=1) >= 0).all().all())
