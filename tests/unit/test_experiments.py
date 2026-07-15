"""Tests for experiments module (sensitivity, failure examples)."""

import os

from scifact_rag.experiments import generateFailureExamples, runLsaSensitivity


def test_run_lsa_sensitivity_tiny():
    """Test sensitivity runs on a tiny corpus and returns expected structure."""
    corpusTexts = ["the cat sat on the mat", "dogs play in the yard", "birds fly high"]
    queryTexts = ["cat mat", "dogs"]
    qrelsByIndex = {0: {0: 1}, 1: {1: 1}}
    result = runLsaSensitivity(corpusTexts, queryTexts, qrelsByIndex, [2], [42], topK=3)
    assert "dimensionTable" in result
    assert "seedStability" in result
    assert len(result["dimensionTable"]) >= 1
    row = result["dimensionTable"][0]
    assert row["dimension"] == 2
    assert row["seed"] == 42
    assert isinstance(row["nDCG@10"], float)


def test_run_lsa_sensitivity_multiple_dims():
    """Test multiple dimensions produce separate rows (including stable dim 128 for seed stability)."""
    corpusTexts = ["the cat sat on the mat", "dogs play in the yard", "birds fly high"]
    queryTexts = ["cat mat", "dogs"]
    qrelsByIndex = {0: {0: 1}, 1: {1: 1}}
    result = runLsaSensitivity(corpusTexts, queryTexts, qrelsByIndex, [2, 3], [42], topK=3)
    dims = {r["dimension"] for r in result["dimensionTable"]}
    # Results include requested dims plus stable dim 128 for seed stability
    assert 2 in dims
    assert 3 in dims
    assert 128 in dims


def test_failure_examples(tmp_path):
    """Test failure examples CSV has correct columns and at least one row."""
    results = [[(2, 0.5), (3, 0.3)], [(0, 0.9)]]
    queryIds = ["q1", "q2"]
    queryTexts = ["cat mat", "dogs"]
    qrelsByIndex = {0: {0: 1}, 1: {1: 1}}
    corpus = [
        {"_id": "d0", "title": "Doc0", "text": "cats"},
        {"_id": "d1", "title": "Doc1", "text": "dogs"},
        {"_id": "d2", "title": "Doc2", "text": "birds"},
        {"_id": "d3", "title": "Doc3", "text": "fish"},
    ]
    path = os.path.join(tmp_path, "failures.csv")
    failures = generateFailureExamples(
        results,
        queryIds,
        queryTexts,
        qrelsByIndex,
        corpus,
        path,
        topK=2,
        maxExamples=3,
    )
    assert os.path.exists(path)
    with open(path) as f:
        import csv

        reader = csv.reader(f)
        rows = list(reader)
    assert len(rows) > 1  # header + at least one failure
    assert rows[0][0] == "queryId"
    assert rows[0][5] == "retrievedTitles"
    assert failures[0]["relevantDocIds"] == "d0"
    assert failures[0]["relevantTitles"] == "Doc0"
