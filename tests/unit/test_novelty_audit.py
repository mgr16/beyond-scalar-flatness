"""Frozen novelty re-audit, replayed offline (AMD-003 B10; ESC-004 D10)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.novelty_audit as audit

QUERIES = Path("configs/novelty_queries.yaml")


def _fixture(tmp_path: Path, extra: list[dict[str, str]] | None = None) -> Path:
    config = audit.load_queries(QUERIES)
    payload: dict[str, list[dict[str, str]]] = {str(q["id"]): [] for q in config["queries"]}
    payload["seed-functional-sam"] = [
        {
            "id": "http://arxiv.org/abs/2502.02407v2",
            "title": "Avoiding spurious sharpness minimization broadens applicability of SAM",
            "abstract": "Weight perturbation, functional change and generalization at scales.",
            "url": "http://arxiv.org/abs/2502.02407v2",
            "published": "2025-02-04",
        }
    ]
    payload["attack-prediction-stability"] = [
        {
            "id": "http://arxiv.org/abs/2699.00001v1",
            "title": "Unrelated optimizer study",
            "abstract": "Learning rate schedules for transformers.",
            "url": "http://arxiv.org/abs/2699.00001v1",
            "published": "2026-11-01",
        },
        *(extra or []),
    ]
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_offline_audit_without_candidates_appends_one_dated_section(tmp_path: Path) -> None:
    out = tmp_path / "novelty_recheck.md"
    out.write_text("# Re-auditorías de novedad\n\n## 2026-09-01\n\nSin hit directo.\n", "utf-8")
    argv = ["--offline", str(_fixture(tmp_path)), "--out", str(out), "--date", "2026-12-05"]
    assert audit.main(argv) == 0
    first = out.read_text(encoding="utf-8")
    assert "## 2026-09-01" in first
    assert "Sin candidatos a hit directo" in first and "2502.02407" in first
    assert audit.main(argv) == 0
    assert out.read_text(encoding="utf-8") == first


def test_unknown_result_matching_every_term_group_is_a_candidate(tmp_path: Path) -> None:
    hit = {
        "id": "http://arxiv.org/abs/2699.12345v1",
        "title": "Joint distribution of loss and function change under weight perturbation",
        "abstract": "We measure multiscale joint statistics that predict generalization.",
        "url": "http://arxiv.org/abs/2699.12345v1",
        "published": "2026-11-20",
    }
    out = tmp_path / "novelty_recheck.md"
    code = audit.main(
        ["--offline", str(_fixture(tmp_path, [hit])), "--out", str(out), "--date", "2026-12-05"]
    )
    assert code == audit.EXIT_CANDIDATES
    assert "| 2699.12345 |" in out.read_text(encoding="utf-8")


def test_fixture_must_cover_every_frozen_query(tmp_path: Path) -> None:
    fixture = tmp_path / "partial.json"
    fixture.write_text(json.dumps({"attack-joint-multiscale": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="offline fixture lacks query"):
        audit.main(["--offline", str(fixture), "--out", str(tmp_path / "out.md")])
    assert audit.normalize_id("http://arxiv.org/abs/2106.04765v3") == "2106.04765"
    assert audit.normalize_id("openreview:CgwJ12dkiT") == "openreview:CgwJ12dkiT"
