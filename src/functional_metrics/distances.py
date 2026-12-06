"""The six preregistered function-space distances (FROZEN-02).

All computations are explicitly performed in fp32 and averaged over examples.
Jensen--Shannon and KL use natural logarithms, hence JSD is bounded by ln(2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor


def _logits_pair(base_logits: Tensor, perturbed_logits: Tensor) -> tuple[Tensor, Tensor]:
    if base_logits.shape != perturbed_logits.shape:
        raise ValueError(
            f"logit shapes differ: {tuple(base_logits.shape)} vs {tuple(perturbed_logits.shape)}"
        )
    if base_logits.ndim < 2 or base_logits.shape[-1] < 2:
        raise ValueError("classification logits must have at least two classes")
    base = base_logits.detach().to(dtype=torch.float32)
    perturbed = perturbed_logits.detach().to(device=base.device, dtype=torch.float32)
    base = base.reshape(-1, base.shape[-1])
    perturbed = perturbed.reshape(-1, perturbed.shape[-1])
    if base.shape[0] == 0:
        raise ValueError("cannot compute a distance on an empty probe batch")
    if not bool(torch.isfinite(base).all()) or not bool(torch.isfinite(perturbed).all()):
        raise ValueError("logits must be finite")
    return base, perturbed


def _zero(reference: Tensor) -> Tensor:
    return torch.zeros((), device=reference.device, dtype=torch.float32)


def jensen_shannon_divergence(base_logits: Tensor, perturbed_logits: Tensor) -> Tensor:
    """Mean JSD between the two categorical softmax distributions."""

    base, perturbed = _logits_pair(base_logits, perturbed_logits)
    if torch.equal(base, perturbed):
        return _zero(base)
    log_p = F.log_softmax(base, dim=-1)
    log_q = F.log_softmax(perturbed, dim=-1)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
    p = log_p.exp()
    q = log_q.exp()
    jsd_per_example = 0.5 * ((p * (log_p - log_m)).sum(dim=-1) + (q * (log_q - log_m)).sum(dim=-1))
    # Roundoff can produce values a few ulps outside the analytic interval.
    return jsd_per_example.mean().clamp(min=0.0, max=math.log(2.0))


def centered_logit_l2(base_logits: Tensor, perturbed_logits: Tensor) -> Tensor:
    """Mean Euclidean distance after removing each logit's classwise mean."""

    base, perturbed = _logits_pair(base_logits, perturbed_logits)
    if torch.equal(base, perturbed):
        return _zero(base)
    centered_base = base - base.mean(dim=-1, keepdim=True)
    centered_perturbed = perturbed - perturbed.mean(dim=-1, keepdim=True)
    return cast(
        Tensor,
        torch.linalg.vector_norm(centered_perturbed - centered_base, dim=-1).mean(),
    )


def cosine_logit_distance(base_logits: Tensor, perturbed_logits: Tensor) -> Tensor:
    """Mean ``1-cosine`` distance between (uncentred) logit vectors."""

    base, perturbed = _logits_pair(base_logits, perturbed_logits)
    if torch.equal(base, perturbed):
        return _zero(base)
    numerator = (base * perturbed).sum(dim=-1)
    base_norm = torch.linalg.vector_norm(base, dim=-1)
    perturbed_norm = torch.linalg.vector_norm(perturbed, dim=-1)
    denominator = base_norm * perturbed_norm
    both_zero = (base_norm == 0) & (perturbed_norm == 0)
    one_zero = (base_norm == 0) ^ (perturbed_norm == 0)
    similarity = torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny),
        torch.zeros_like(numerator),
    ).clamp(-1.0, 1.0)
    distance = 1.0 - similarity
    distance = torch.where(both_zero, torch.zeros_like(distance), distance)
    distance = torch.where(one_zero, torch.ones_like(distance), distance)
    return distance.mean().clamp(0.0, 2.0)


def mean_margin_change(base_logits: Tensor, perturbed_logits: Tensor) -> Tensor:
    """Mean absolute change of the top-1 minus runner-up logit margin."""

    base, perturbed = _logits_pair(base_logits, perturbed_logits)
    if torch.equal(base, perturbed):
        return _zero(base)
    base_top2 = torch.topk(base, k=2, dim=-1).values
    perturbed_top2 = torch.topk(perturbed, k=2, dim=-1).values
    base_margin = base_top2[:, 0] - base_top2[:, 1]
    perturbed_margin = perturbed_top2[:, 0] - perturbed_top2[:, 1]
    return (perturbed_margin - base_margin).abs().mean()


def top1_disagreement(base_logits: Tensor, perturbed_logits: Tensor) -> Tensor:
    """Fraction of examples whose top-1 prediction changes."""

    base, perturbed = _logits_pair(base_logits, perturbed_logits)
    return (base.argmax(dim=-1) != perturbed.argmax(dim=-1)).to(torch.float32).mean()


def symmetric_kl_divergence(base_logits: Tensor, perturbed_logits: Tensor) -> Tensor:
    """Mean half-sum KL(p||q)+KL(q||p), using natural logarithms."""

    base, perturbed = _logits_pair(base_logits, perturbed_logits)
    if torch.equal(base, perturbed):
        return _zero(base)
    log_p = F.log_softmax(base, dim=-1)
    log_q = F.log_softmax(perturbed, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    per_example = 0.5 * ((p * (log_p - log_q)).sum(dim=-1) + (q * (log_q - log_p)).sum(dim=-1))
    return per_example.mean().clamp_min(0.0)


@dataclass(frozen=True, slots=True)
class DistanceMetrics:
    jsd: Tensor
    l2_logits: Tensor
    cos: Tensor
    dmargin: Tensor
    disagree: Tensor
    kl_sym: Tensor

    def as_floats(self) -> dict[str, float]:
        return {
            "jsd": float(self.jsd),
            "l2_logits": float(self.l2_logits),
            "cos": float(self.cos),
            "dmargin": float(self.dmargin),
            "disagree": float(self.disagree),
            "kl_sym": float(self.kl_sym),
        }


def all_distances(base_logits: Tensor, perturbed_logits: Tensor) -> DistanceMetrics:
    """Compute exactly the six frozen distances, with no post-pilot additions."""

    return DistanceMetrics(
        jsd=jensen_shannon_divergence(base_logits, perturbed_logits),
        l2_logits=centered_logit_l2(base_logits, perturbed_logits),
        cos=cosine_logit_distance(base_logits, perturbed_logits),
        dmargin=mean_margin_change(base_logits, perturbed_logits),
        disagree=top1_disagreement(base_logits, perturbed_logits),
        kl_sym=symmetric_kl_divergence(base_logits, perturbed_logits),
    )


# Stable short aliases used by configs and older analysis snippets.
jsd = jensen_shannon_divergence
l2_logits = centered_logit_l2
cosine_distance = cosine_logit_distance
dmargin = mean_margin_change
disagreement = top1_disagreement
kl_sym = symmetric_kl_divergence


__all__ = [
    "DistanceMetrics",
    "all_distances",
    "centered_logit_l2",
    "cosine_distance",
    "cosine_logit_distance",
    "disagreement",
    "dmargin",
    "jensen_shannon_divergence",
    "jsd",
    "kl_sym",
    "l2_logits",
    "mean_margin_change",
    "symmetric_kl_divergence",
    "top1_disagreement",
]
