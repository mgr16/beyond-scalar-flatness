from __future__ import annotations

from src.phase0 import CHECKS, run_phase0


def test_every_phase0_check_passes() -> None:
    results = [check() for check in CHECKS]
    failures = [f"{result.name}: {result.details}" for result in results if not result.passed]
    assert not failures, "\n".join(failures)


def test_phase0_report_is_written(tmp_path) -> None:
    destination = tmp_path / "phase0_report.md"
    results = run_phase0(destination)
    assert all(result.passed for result in results)
    assert "GNG-0: PASS" in destination.read_text(encoding="utf-8")
