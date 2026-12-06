"""Deterministic seed derivation and optional global RNG initialization."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
from dataclasses import dataclass
from typing import Any

MASTER_SEED = 20260716


class SeedError(ValueError):
    """Raised for an invalid seed derivation request."""


def derive_seed(
    master_seed: int,
    run_id: str,
    purpose: str,
    *,
    bits: int = 32,
) -> int:
    """Derive a stable integer seed as SHA-256(master, run_id, purpose).

    The JSON tuple makes component boundaries unambiguous. ``bits=32`` is compatible with
    NumPy's legacy global RNG; callers that need a larger seed may request up to 64 bits.
    """

    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise SeedError("master_seed must be an integer")
    if not run_id:
        raise SeedError("run_id must be non-empty")
    if not purpose:
        raise SeedError("purpose must be non-empty")
    if not 1 <= bits <= 64:
        raise SeedError("bits must be between 1 and 64")

    payload = json.dumps(
        [master_seed, run_id, purpose],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") & ((1 << bits) - 1)


@dataclass(frozen=True, slots=True)
class SeedDeriver:
    """Namespace deterministic purpose-specific seeds for one run."""

    run_id: str
    master_seed: int = MASTER_SEED

    def for_purpose(self, purpose: str, *, bits: int = 32) -> int:
        """Derive the seed assigned to ``purpose`` for this run."""

        return derive_seed(self.master_seed, self.run_id, purpose, bits=bits)

    def many(self, *purposes: str, bits: int = 32) -> dict[str, int]:
        """Derive a purpose-to-seed mapping, rejecting duplicate purposes."""

        if len(set(purposes)) != len(purposes):
            raise SeedError("purposes must be unique")
        return {purpose: self.for_purpose(purpose, bits=bits) for purpose in purposes}


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> dict[str, bool]:
    """Seed available Python, NumPy, and PyTorch RNGs.

    NumPy and PyTorch are imported lazily, so configuration and registry tools remain usable in
    lightweight environments. Setting ``PYTHONHASHSEED`` only affects child interpreters; Python
    hash randomization for the already-running interpreter cannot be changed retroactively.
    """

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise SeedError("seed must be a non-negative integer")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    seeded = {"python": True, "numpy": False, "torch": False}

    try:
        numpy: Any = importlib.import_module("numpy")
    except ImportError:
        pass
    else:
        numpy.random.seed(seed % (1 << 32))
        seeded["numpy"] = True

    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
        seeded["torch"] = True

    return seeded


# Short alias used by training and perturbation call sites.
seed_for = derive_seed


__all__ = [
    "MASTER_SEED",
    "SeedDeriver",
    "SeedError",
    "derive_seed",
    "seed_everything",
    "seed_for",
]
