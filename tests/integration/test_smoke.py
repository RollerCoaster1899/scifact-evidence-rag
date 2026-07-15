"""Integration/smoke test that verifies the full pipeline produces expected artifacts.

This test downloads the actual SciFact archive (2.8 MB) and runs the smoke pipeline.
Marked 'slow' so it is skipped by default in unit test runs.
"""

import os

import pytest


@pytest.fixture(scope="module")
def smokeResult():
    """Run the network-backed smoke pipeline once for this module."""
    from scifact_rag.pipeline import run

    return run(smoke=True)


@pytest.mark.slow
def test_smoke_pipeline(smokeResult):
    """Run the full smoke pipeline and verify all artifacts."""
    result = smokeResult

    assert result is not None
    assert len(result["summary"]) == 4
    assert result["testQueryCount"] <= 10

    for key in ["metricsJson", "tableCsv"]:
        path = result["artifacts"].get(key)
        assert os.path.exists(path), f"Missing artifact: {key} at {path}"


@pytest.mark.slow
def test_no_retrieval_zero(smokeResult):
    """Verify no_retrieval yields zeros."""
    result = smokeResult
    nr = result["summary"]["no_retrieval"]
    assert nr["nDCG@10"] == 0.0


@pytest.mark.slow
def test_bootstrap_data(smokeResult):
    """Verify bootstrap CIs contain valid values."""
    result = smokeResult
    bd = result.get("bootstrap", [])
    assert len(bd) > 0
    for entry in bd:
        assert entry["mean"] >= 0.0
        if entry["ci95_upper"] > 0:
            assert entry["ci95_lower"] <= entry["mean"] <= entry["ci95_upper"]


@pytest.mark.slow
def test_context_bundles_generated(smokeResult):
    """Verify context bundles JSONL is created."""
    result = smokeResult
    bundlePath = result["artifacts"].get("contextBundles")
    assert bundlePath and os.path.exists(bundlePath), f"Missing context bundles at {bundlePath}"


@pytest.mark.slow
def test_run_metadata(smokeResult):
    """Verify run metadata is saved."""
    result = smokeResult
    metaPath = result["artifacts"].get("runMetadataJson")
    assert metaPath and os.path.exists(metaPath), f"Missing metadata at {metaPath}"
