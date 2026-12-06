from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DIRECT_ENTRYPOINTS = (
    "analyze.py",
    "assemble_meta.py",
    "build_profiles.py",
    "compute_baselines.py",
    "cuda_preflight.py",
    "fix_feature_constants.py",
    "make_feature_exclusions.py",
    "novelty_audit.py",
    "power_sim.py",
    "print_splits.py",
    "reliability_curve.py",
    "run_controls.py",
    "run_phase0.py",
    "train_random_label_controls.py",
    "train_grid.py",
    "validate_m0.py",
)


@pytest.mark.parametrize("script_name", DIRECT_ENTRYPOINTS)
def test_direct_script_help_resolves_project_imports(
    script_name: str,
    tmp_path: Path,
) -> None:
    environment = os.environ.copy()
    environment["MPLCONFIGDIR"] = str(tmp_path / "matplotlib")
    environment["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    result = subprocess.run(
        [sys.executable, str(REPOSITORY_ROOT / "scripts" / script_name), "--help"],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
