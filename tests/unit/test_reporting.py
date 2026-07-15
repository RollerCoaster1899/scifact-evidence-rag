"""Tests for reporting module."""

import json
import os

import pytest

from scifact_rag.reporting import (
    _atomicWriteText,
    _derivePackageVersions,
    generateContextBundles,
    generateFigures,
    generateReport,
    saveMetrics,
    saveRunMetadata,
    saveTable,
)


def _dummySummary():
    return {
        "no_retrieval": {
            "nDCG@10": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "precision@5": 0.0,
            "precision@10": 0.0,
            "MRR@10": 0.0,
            "MAP@10": 0.0,
            "hitRate@5": 0.0,
            "contextEvidenceCoverage@5": 0.0,
            "citationPrecision@5": 0.0,
            "contextCharacters": 0.0,
            "retrievalLatencyMs": 0.01,
        },
        "bm25": {
            "nDCG@10": 0.35,
            "recall@5": 0.25,
            "recall@10": 0.30,
            "precision@5": 0.15,
            "precision@10": 0.10,
            "MRR@10": 0.40,
            "MAP@10": 0.30,
            "hitRate@5": 0.50,
            "contextEvidenceCoverage@5": 0.25,
            "citationPrecision@5": 0.15,
            "contextCharacters": 1200.0,
            "retrievalLatencyMs": 2.5,
        },
    }


def test_save_metrics(tmp_path):
    summary = _dummySummary()
    bootstrapData = [
        {
            "retriever": "bm25",
            "metric": "nDCG@10",
            "mean": 0.35,
            "ci95_lower": 0.30,
            "ci95_upper": 0.40,
        }
    ]
    pairedData = []
    path = os.path.join(tmp_path, "metrics.json")
    saveMetrics(summary, bootstrapData, pairedData, path)
    assert os.path.exists(path)
    with open(path) as f:
        data = json.load(f)
    assert "summary" in data
    assert "bootstrap" in data


def test_save_table(tmp_path):
    summary = _dummySummary()
    path = os.path.join(tmp_path, "results.csv")
    saveTable(summary, path)
    assert os.path.exists(path)
    with open(path) as f:
        content = f.read()
    assert "no_retrieval" in content
    assert "bm25" in content


def test_generate_figures(tmp_path):
    summary = _dummySummary()
    bootstrapData = [
        {
            "retriever": "bm25",
            "metric": "nDCG@10",
            "mean": 0.35,
            "ci95_lower": 0.30,
            "ci95_upper": 0.40,
        },
        {
            "retriever": "no_retrieval",
            "metric": "nDCG@10",
            "mean": 0.0,
            "ci95_lower": 0.0,
            "ci95_upper": 0.0,
        },
    ]
    latenciesMs = {"no_retrieval": [0.01], "bm25": [2.5, 3.0]}
    ndcgPath = os.path.join(tmp_path, "ndcg.png")
    latPath = os.path.join(tmp_path, "latency.png")
    generateFigures(summary, bootstrapData, latenciesMs, ndcgPath, latPath)
    assert os.path.exists(ndcgPath)
    assert os.path.exists(latPath)


def test_save_run_metadata(tmp_path):
    config = {
        "data": {"archiveMd5": "abc", "archiveUrl": "https://example.com"},
        "evaluation": {"bootstrapReps": 100, "bootstrapSeed": 42},
    }
    metadata = saveRunMetadata(config, "testhash", isSmoke=True)
    assert "timestamp" in metadata
    assert metadata["configHash"] == "testhash"
    assert metadata["smoke"] is True
    assert metadata["datasetVersion"] == "unknown"


def test_atomic_write_cleans_temporary_file_on_replace_error(tmp_path, monkeypatch):
    target = tmp_path / "artifact.txt"

    def failReplace(_source, _target):
        raise OSError("disk failure")

    monkeypatch.setattr(os, "replace", failReplace)
    with pytest.raises(OSError, match="disk failure"):
        _atomicWriteText(str(target), "content")
    assert list(tmp_path.glob(".atomic_*")) == []


def test_derive_package_versions_reads_runtime_dependencies():
    versions = _derivePackageVersions()
    assert versions["numpy"]
    assert versions["scikit-learn"]


def test_generate_report(tmp_path):
    summary = _dummySummary()
    bootstrapData = []
    pairedData = []
    metadata = {
        "timestamp": "2026-01-01",
        "smoke": True,
        "configHash": "abc",
        "pythonVersion": "3.11",
        "platform": "linux",
        "packageVersions": {"numpy": "1.25"},
        "archiveMd5": "abc",
        "archiveUrl": "https://example.com",
        "peakMemoryBytes": None,
        "gitCommit": None,
    }
    queryIds = ["q1", "q2"]
    path = os.path.join(tmp_path, "report.md")
    sensitivity = {
        "dimensionTable": [
            {
                "dimension": 128,
                "seed": 42,
                "nDCG@10": 0.3,
                "Recall@10": 0.4,
                "indexSeconds": 1.0,
                "meanQueryLatencyMs": 2.0,
            }
        ],
        "seedStability": {"dimension": 128, "nDCG_mean": 0.3, "nDCG_std": 0.01},
    }
    failures = [
        {
            "queryId": "q1",
            "queryText": "claim | text",
            "relevantDocIds": "d1",
            "relevantTitles": "Relevant title",
            "retrievedDocIds": "d2",
            "retrievedTitles": "Retrieved title",
        }
    ]
    generateReport(
        summary,
        bootstrapData,
        pairedData,
        metadata,
        queryIds,
        path,
        sensitivity,
        failures,
    )
    assert os.path.exists(path)
    with open(path) as f:
        content = f.read()
    assert "No Retrieval" in content
    assert "BM25" in content
    assert "nDCG@10" in content
    for section in [
        "## Methodology",
        "## Experimental Design",
        "## Baseline",
        "## Advanced Methods",
        "## Metrics",
        "## Results",
        "## Uncertainty",
        "## Sensitivity Analysis",
        "## Error Analysis",
        "## Operational Considerations",
        "## Ethical and Safety Considerations",
        "## Conclusions",
        "## Recommended Next Steps",
        "## Reproduction Instructions",
    ]:
        assert section in content
    assert "Seed stability at dimension 128" in content
    assert "claim \\| text" in content


def test_generate_context_bundles(tmp_path):
    results = [
        [(0, 0.9), (1, 0.5)],
        [(2, 0.8)],
    ]
    queryTexts = ["query one", "query two"]
    corpus = [
        {"_id": "d1", "title": "Doc 1", "text": "Text 1"},
        {"_id": "d2", "title": "Doc 2", "text": "Text 2"},
        {"_id": "d3", "title": "Doc 3", "text": "Text 3"},
    ]
    queryIds = ["q1", "q2"]
    path = os.path.join(tmp_path, "bundles.jsonl")
    generateContextBundles(
        results, queryTexts, corpus, queryIds, path, topK=2, retrieverName="bm25"
    )
    assert os.path.exists(path)
    with open(path) as f:
        lines = f.readlines()
    assert len(lines) == 2
    bundle = json.loads(lines[0])
    assert bundle["queryId"] == "q1"
    assert bundle["retriever"] == "bm25"
    assert len(bundle["citations"]) == 2
    assert bundle["citations"][0]["docId"] == "d1"
    assert bundle["citations"][0]["rank"] == 1
