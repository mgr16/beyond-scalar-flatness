from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.jsonl_log import JSONLLogError, JSONLLogger, append_jsonl, iter_jsonl


def test_logger_writes_one_structured_record_per_line(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "run.jsonl"
    logger = JSONLLogger(path, run_id="abc", context={"phase": "P0"})

    first = logger.info("started", step=1)
    second = logger.bind(component="trainer").warning("slow", seconds=2.5)
    records = list(iter_jsonl(path))

    assert records == [first, second]
    assert records[0]["run_id"] == "abc"
    assert records[1]["component"] == "trainer"
    assert path.read_text(encoding="utf-8").count("\n") == 2


def test_append_jsonl_is_canonical_and_rejects_nan(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    append_jsonl(path, {"z": 1, "a": 2})
    assert path.read_text(encoding="utf-8") == '{"a":2,"z":1}\n'

    with pytest.raises(JSONLLogError, match="serializable"):
        append_jsonl(path, {"loss": float("nan")})


def test_context_manager_records_failures_without_suppressing_them(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with pytest.raises(RuntimeError, match="boom"), JSONLLogger(path, run_id="abc"):
        raise RuntimeError("boom")

    record = next(iter_jsonl(path))
    assert record["event"] == "context_failed"
    assert record["exception_type"] == "RuntimeError"


def test_corrupt_jsonl_reports_the_line_number(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"ok": True}) + "\nnot-json\n", encoding="utf-8")

    with pytest.raises(JSONLLogError, match=r"events\.jsonl:2"):
        list(iter_jsonl(path))
