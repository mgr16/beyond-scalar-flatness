from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.functional_metrics.fused_eval import (
    FixedBatch,
    LossSpec,
    compute_base_outputs,
    evaluate_perturbation,
    fp64_sum_cpu,
)
from src.perturbations.direction_bank import DirectionBank, cpu_l2_norm
from src.perturbations.families import AbsoluteIsotropic, RelativeLayerwise

pytestmark = pytest.mark.torch


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_mps_training_side_reductions_and_profile_row() -> None:
    device = torch.device("mps")
    tensor = torch.tensor([3.0, 4.0], device=device)
    assert cpu_l2_norm([tensor]) == 5.0
    assert float(fp64_sum_cpu(tensor)) == 7.0

    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 3)).to(device)
    inputs = torch.arange(32, dtype=torch.float32).reshape(8, 1, 2, 2).div(32)
    targets = torch.arange(8) % 3
    train_eval = FixedBatch(inputs, targets)
    probe = FixedBatch(inputs[:4], None)
    loss = LossSpec()
    base = compute_base_outputs(model, train_eval, probe, loss, run_id="mps-test")
    bank = DirectionBank(run_id="mps-test", n_directions=1)

    for family in (AbsoluteIsotropic(), RelativeLayerwise()):
        delta = family.sample(model, 0.01, 0, bank)
        row = evaluate_perturbation(model, delta, train_eval, probe, base, loss)
        assert math.isfinite(row.delta_loss)
        assert 0.0 <= row.jsd <= math.log(2.0)
