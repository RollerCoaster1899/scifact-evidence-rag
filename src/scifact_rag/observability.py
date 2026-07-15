"""Observability: run ID, JSON logging, and structured metadata."""

import json
import logging
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from threading import Lock
from typing import Any

_RUN_ID: ContextVar[str] = ContextVar("run_id", default="")


class JsonLogFormatter(logging.Formatter):
    """Emit JSON logs with timestamp, level, logger, message, runId, and exception info."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "runId": _RUN_ID.get() or None,
        }
        if record.exc_info and record.exc_info[1]:
            entry["exception"] = {
                "type": type(record.exc_info[1]).__name__,
                "message": str(record.exc_info[1]),
            }
        return json.dumps(entry, default=str)


def setRunId(runId: str | None = None) -> str:
    """Set or generate a run ID and return it."""
    rid = runId or uuid.uuid4().hex[:12]
    _RUN_ID.set(rid)
    return rid


def getRunId() -> str:
    """Return the current run ID or empty string."""
    return _RUN_ID.get()


_JSON_CONFIGURED = False
_JSON_CONFIG_LOCK = Lock()


def configureJsonLogging(level: int = logging.INFO) -> None:
    """Configure root logger to output JSON via the JsonLogFormatter (idempotent)."""
    global _JSON_CONFIGURED
    with _JSON_CONFIG_LOCK:
        if _JSON_CONFIGURED:
            return
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root = logging.getLogger()
        for handlerToRemove in list(root.handlers):
            root.removeHandler(handlerToRemove)
        root.addHandler(handler)
        root.setLevel(level)
        _JSON_CONFIGURED = True
