"""Tests for CLI success and error contracts."""

import sys

import pytest

from scifact_rag import cli, pipeline


def test_cli_success(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["scifact-rag", "--smoke"])
    monkeypatch.setattr(pipeline, "run", lambda **_kwargs: {"testQueryCount": 10})
    assert cli.main() == 0
    assert "10 queries" in capsys.readouterr().out


def test_cli_expected_failure_is_actionable(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["scifact-rag"])

    def fail(**_kwargs):
        raise ValueError("invalid config key retrieval.topK")

    monkeypatch.setattr(pipeline, "run", fail)
    assert cli.main() == 1
    assert "retrieval.topK" in capsys.readouterr().err


def test_cli_unexpected_failure_propagates(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["scifact-rag"])

    def fail(**_kwargs):
        raise KeyError("programming defect")

    monkeypatch.setattr(pipeline, "run", fail)
    with pytest.raises(KeyError, match="programming defect"):
        cli.main()
