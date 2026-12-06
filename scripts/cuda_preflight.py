#!/usr/bin/env python3
"""Run a bounded CUDA/profile preflight before spending the pilot budget."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pandas as pd
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.functional_metrics.fused_eval import FixedBatch, LossSpec  # noqa: E402
from src.loss_profiles.profile_builder import ProfileConfig, build_profile  # noqa: E402
from src.models.registry import create_model  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a CUDA runner with the frozen 4096+1024 SmallCNN profile path."
    )
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--physical-batch-size", type=int, default=1_024)
    parser.add_argument("--minimum-vram-gb", type=float, default=23.0)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional retained Parquet; by default the preflight uses temporary storage",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.directions < 1:
        raise ValueError("--directions must be positive")
    if args.physical_batch_size < 1:
        raise ValueError("--physical-batch-size must be positive")
    if not math.isfinite(args.minimum_vram_gb) or args.minimum_vram_gb <= 0.0:
        raise ValueError("--minimum-vram-gb must be finite and positive")
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"preflight refuses to overwrite {args.output}")


def _run_profile(output: Path, args: argparse.Namespace) -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(20_260_716)
    model = create_model("cnn_small", seed=20_260_716).to("cuda")
    model.profile_batch_size = args.physical_batch_size

    with torch.inference_mode():
        warmup_inputs = torch.rand((32, 1, 28, 28), generator=generator).to("cuda")
        model(warmup_inputs)
    torch.cuda.synchronize()

    inputs = torch.rand((5_120, 1, 28, 28), generator=generator)
    targets = torch.randint(0, 10, (4_096,), generator=generator)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    path = build_profile(
        "cuda-preflight",
        ProfileConfig(
            model=model,
            train_eval=FixedBatch(inputs[:4_096], targets),
            probe=FixedBatch(inputs[4_096:], None),
            loss_spec=LossSpec(),
            output_path=output,
            families=("B",),
            sigmas={"B": (0.03,)},
            n_directions=args.directions,
            n_bootstrap=0,
            write_every=args.directions,
            config_hash="cuda-preflight",
            code_sha="cuda-preflight",
            device="cuda",
        ),
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    profile = pd.read_parquet(path)
    metric_columns = ("delta_loss", "jsd", "l2_logits", "cos", "dmargin", "disagree", "kl_sym")
    if len(profile) != args.directions:
        raise RuntimeError(
            f"CUDA preflight expected {args.directions} rows and produced {len(profile)}"
        )
    if not all(profile[column].map(math.isfinite).all() for column in metric_columns):
        raise RuntimeError("CUDA preflight produced non-finite profile metrics")
    return {
        "elapsed_seconds": elapsed,
        "seconds_per_profile_row_upper_bound": elapsed / args.directions,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "rows": len(profile),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _validate_args(args)
    if not torch.cuda.is_available():
        print("CUDA preflight failed: torch.cuda.is_available() is false", file=sys.stderr)
        return 2
    properties = torch.cuda.get_device_properties(0)
    total_vram_gb = properties.total_memory / 1e9
    if total_vram_gb < args.minimum_vram_gb:
        print(
            f"CUDA preflight failed: {total_vram_gb:.2f} GB VRAM is below "
            f"{args.minimum_vram_gb:.2f} GB",
            file=sys.stderr,
        )
        return 3

    temporary = tempfile.TemporaryDirectory(prefix="bsf-cuda-preflight-")
    context = temporary if args.output is None else nullcontext()
    with context:
        output = (
            Path(temporary.name) / "profile.parquet"
            if args.output is None
            else args.output.resolve()
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        measurements = _run_profile(output, args)

    summary = {
        "status": "PASS",
        "device_name": properties.name,
        "cuda_runtime": torch.version.cuda,
        "torch_version": torch.__version__,
        "total_vram_gb": total_vram_gb,
        "physical_batch_size": args.physical_batch_size,
        "train_eval_size": 4_096,
        "probe_size": 1_024,
        **measurements,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
