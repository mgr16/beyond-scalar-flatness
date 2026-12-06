"""Small dependency-free structured JSONL logger."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.utils.config import canonical_data


class JSONLLogError(ValueError):
    """Raised when a JSONL log record is invalid or unreadable."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def append_jsonl(path: str | Path, record: Mapping[str, Any], *, fsync: bool = False) -> None:
    """Append one canonical JSON object as one physical line.

    The file is opened with ``O_APPEND`` and the encoded record is issued in one write. This
    prevents partial line interleaving for the small records emitted by the experiment runner.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        normalized = canonical_data(record)
        if not isinstance(normalized, dict):
            raise JSONLLogError("A JSONL record must be a mapping")
        payload = (
            json.dumps(
                normalized,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        if isinstance(exc, JSONLLogError):
            raise
        raise JSONLLogError(f"Record is not JSON serializable: {exc}") from exc

    descriptor = os.open(destination, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        written = os.write(descriptor, payload)
        if written != len(payload):
            raise OSError(f"Short JSONL write: wrote {written} of {len(payload)} bytes")
        if fsync:
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield validated objects from a JSONL file, reporting corrupt line numbers."""

    source = Path(path)
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise JSONLLogError(f"Invalid JSON at {source}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise JSONLLogError(f"Expected an object at {source}:{line_number}")
            yield record


class JSONLLogger:
    """Append-only event logger with immutable context fields."""

    def __init__(
        self,
        path: str | Path,
        *,
        run_id: str | None = None,
        context: Mapping[str, Any] | None = None,
        fsync: bool = False,
    ) -> None:
        self.path = Path(path)
        self.fsync = fsync
        self._context = dict(context or {})
        if run_id is not None:
            self._context["run_id"] = run_id
        self._lock = threading.Lock()

    def bind(self, **context: Any) -> JSONLLogger:
        """Return a logger sharing the path with additional context."""

        merged = {**self._context, **context}
        return type(self)(self.path, context=merged, fsync=self.fsync)

    def log(self, event: str, *, level: str = "info", **fields: Any) -> dict[str, Any]:
        """Append an event and return the exact logical record written."""

        if not event:
            raise JSONLLogError("event must be non-empty")
        if not level:
            raise JSONLLogError("level must be non-empty")

        record = {**self._context, **fields}
        record.update({"event": event, "level": level, "timestamp": _utc_now()})
        with self._lock:
            append_jsonl(self.path, record, fsync=self.fsync)
        return record

    def info(self, event: str, **fields: Any) -> dict[str, Any]:
        """Log an informational event."""

        return self.log(event, level="info", **fields)

    def warning(self, event: str, **fields: Any) -> dict[str, Any]:
        """Log a warning event."""

        return self.log(event, level="warning", **fields)

    def error(self, event: str, **fields: Any) -> dict[str, Any]:
        """Log an error event."""

        return self.log(event, level="error", **fields)

    def __enter__(self) -> JSONLLogger:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc is not None:
            self.error(
                "context_failed",
                exception_type=type(exc).__name__,
                exception=str(exc),
            )


__all__ = ["JSONLLogError", "JSONLLogger", "append_jsonl", "iter_jsonl"]
