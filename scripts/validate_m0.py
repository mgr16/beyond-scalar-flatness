#!/usr/bin/env python3
"""Validate the complete M0 artifact contract and emit a concise gate report."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.utils.registry import RunRegistry, RunStatus  # noqa: E402


def _head_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the complete M0 artifact contract.")
    parser.parse_args(argv)
    head = _head_sha()
    registry = RunRegistry()
    profile_path = Path("artifacts/profiles/raw_smoke.parquet")
    figure_path = Path("artifacts/figures/smoke_joint_profile.png")
    phase0_path = Path("artifacts/metrics/phase0_report.md")
    profile = pd.read_parquet(profile_path) if profile_path.exists() else pd.DataFrame()
    artifact_shas = set(profile["code_sha"].astype(str)) if not profile.empty else set()
    artifact_sha = next(iter(artifact_shas)) if len(artifact_shas) == 1 else ""
    records = [record for record in registry.records() if record.code_sha == artifact_sha]
    done = [record for record in records if record.status is RunStatus.DONE]
    current_failures = [record for record in records if record.status is not RunStatus.DONE]
    noncanonical = [record for record in registry.records() if record.code_sha != artifact_sha]
    ancestor = bool(
        artifact_sha
        and subprocess.run(
            ["git", "merge-base", "--is-ancestor", artifact_sha, head],
            check=False,
        ).returncode
        == 0
    )
    key = ["run_id", "family", "sigma", "delta_idx", "replicate_id"]
    metric_columns = [
        "delta_loss",
        "jsd",
        "l2_logits",
        "cos",
        "dmargin",
        "disagree",
        "kl_sym",
    ]
    metrics = []
    for record in done:
        path = Path(record.artifact_paths.get("metrics", ""))
        metrics.append(json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {})

    group_sizes = (
        profile.groupby(["run_id", "family", "sigma"]).size().tolist() if not profile.empty else []
    )
    finite = bool(not profile.empty and profile[metric_columns].map(math.isfinite).all(axis=None))
    max_total_seconds = max((record.gpu_hours * 3_600 for record in done), default=math.inf)
    checks = {
        "single_artifact_code_sha": len(artifact_shas) == 1,
        "artifact_code_is_ancestor": ancestor,
        "four_current_runs_done": len(done) == 4 and not current_failures,
        "ten_epochs_each": len(metrics) == 4
        and all(int(item.get("epochs_completed", -1)) == 10 for item in metrics),
        "accuracy_above_085": len(metrics) == 4
        and all(float(item.get("train_accuracy", 0.0)) > 0.85 for item in metrics),
        "profile_has_4096_unique_rows": len(profile) == 4_096
        and len(profile.drop_duplicates(key)) == 4_096,
        "profile_grid_complete": profile["run_id"].nunique() == 4
        and set(profile["family"]) == {"A", "B"}
        and bool(group_sizes)
        and set(group_sizes) == {64},
        "profile_metrics_finite": finite,
        "profile_under_three_minutes": max_total_seconds < 180.0,
        "joint_figure_exists": figure_path.is_file() and figure_path.stat().st_size > 0,
        "phase0_report_passes": phase0_path.is_file()
        and "GNG-0: PASS" in phase0_path.read_text(encoding="utf-8"),
    }
    passed = all(checks.values())
    destination = Path("artifacts/metrics/m0_report.md")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# M0 acceptance report",
        "",
        f"**M0 / GNG-0: {'PASS' if passed else 'FAIL'}**",
        "",
        f"- Artifact code SHA: `{artifact_sha}`",
        f"- Validation HEAD: `{head}`",
        f"- Artifact-code completed runs: {len(done)}",
        f"- Profile rows: {len(profile)}",
        f"- Maximum complete run time: {max_total_seconds:.3f} s (upper bound on profile time)",
        f"- Total recorded accelerator time: {sum(record.gpu_hours for record in done):.6f} h",
        f"- Noncanonical attempts retained for audit: {len(noncanonical)}",
        "",
        "| Acceptance check | Status |",
        "|---|---:|",
    ]
    lines.extend(f"| `{name}` | {'PASS' if value else 'FAIL'} |" for name, value in checks.items())
    lines.append("")
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(destination.read_text(encoding="utf-8"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
