"""Tests for pipeline module.

These tests verify pipeline logic without network calls.
Network-dependent tests are in tests/integration/.
"""

import pytest

from scifact_rag.pipeline import _raiseOnErrors, _updateReadmeResults


class TestRaiseOnErrors:
    def test_no_errors(self):
        """No errors should not raise."""
        _raiseOnErrors([], "test")  # should not raise

    def test_with_errors(self):
        """Errors should raise ValueError."""
        with pytest.raises(ValueError, match="Validation failed in stage 'test'"):
            _raiseOnErrors(["error1", "error2"], "test")


def test_update_readme_results_replaces_marker_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("before\n<!-- RESULTS:START -->old<!-- RESULTS:END -->\nafter\n")
    summary = {
        "no_retrieval": {"nDCG@10": 0.0, "recall@10": 0.0, "retrievalLatencyMs": 0.0},
        "bm25": {"nDCG@10": 0.5, "recall@10": 0.7, "retrievalLatencyMs": 2.0},
    }
    bootstrap = [
        {"retriever": "bm25", "ci95_lower": 0.4, "ci95_upper": 0.6},
    ]
    metadata = {"timestamp": "2026-01-01", "configHash": "abc", "runId": "run-1"}

    _updateReadmeResults(summary, bootstrap, metadata, str(readme))
    content = readme.read_text()
    assert "old" not in content
    assert "| nDCG@10 | 0.0000 | 0.5000 |" in content
    assert "run-1" in content
