"""Tests for structured run-correlated logging."""

import json
import logging

from scifact_rag.observability import JsonLogFormatter, getRunId, setRunId


def test_json_formatter_includes_run_id_and_exception():
    setRunId("run-123")
    formatter = JsonLogFormatter()
    try:
        raise ValueError("bad input")
    except ValueError:
        record = logging.LogRecord(
            "test.logger",
            logging.ERROR,
            __file__,
            1,
            "failed %s",
            ("stage",),
            exc_info=__import__("sys").exc_info(),
        )
    payload = json.loads(formatter.format(record))
    assert payload["runId"] == "run-123"
    assert payload["message"] == "failed stage"
    assert payload["exception"]["type"] == "ValueError"
    assert getRunId() == "run-123"


def test_set_run_id_generates_value():
    assert len(setRunId()) == 12
