"""Tests for metrics module.

Uses hand-computed expected values for simple cases.
"""

import pytest

from scifact_rag.metrics import (
    MAP,
    MRR,
    bootstrapCI,
    citationPrecision,
    computeAllMetrics,
    contextCharacters,
    contextEvidenceCoverage,
    hitRate,
    nDCG,
    pairedDifferenceCI,
    perQueryWinRate,
    precision,
    recall,
    retrievalLatency,
)


def _makeRetrieved(indices):
    """Convert doc indices to (index, score) pairs with descending scores."""
    return [(i, float(len(indices) - idx)) for idx, i in enumerate(indices)]


class TestNDCG:
    def test_perfect_ranking(self):
        retrieved = _makeRetrieved([0, 1, 2])
        qrels = {0: 2, 1: 2, 2: 2}
        val = nDCG(retrieved, qrels, 3)
        assert val == pytest.approx(1.0, abs=1e-6)

    def test_no_relevant(self):
        retrieved = _makeRetrieved([0, 1])
        qrels = {0: 0, 1: 0}
        val = nDCG(retrieved, qrels, 2)
        assert val == pytest.approx(0.0)

    def test_non_ideal_ranking(self):
        retrieved = _makeRetrieved([3, 0, 1])
        qrels = {0: 1, 1: 1}
        val = nDCG(retrieved, qrels, 3)
        expected = 1.1309 / 1.6309
        assert val == pytest.approx(expected, abs=1e-3)


class TestRecall:
    def test_all_relevant(self):
        retrieved = _makeRetrieved([0, 1, 2])
        qrels = {0: 1, 1: 1}
        val = recall(retrieved, qrels, 3)
        assert val == pytest.approx(1.0)

    def test_partial(self):
        retrieved = _makeRetrieved([2, 3, 4])
        qrels = {0: 1, 1: 1, 2: 1}
        val = recall(retrieved, qrels, 3)
        assert val == pytest.approx(1.0 / 3.0)


class TestPrecision:
    def test_all_relevant(self):
        retrieved = _makeRetrieved([0, 1])
        qrels = {0: 1, 1: 1}
        val = precision(retrieved, qrels, 2)
        assert val == pytest.approx(1.0)

    def test_k_zero(self):
        val = precision(_makeRetrieved([0]), {}, 0)
        assert val == pytest.approx(0.0)


class TestMRR:
    def test_first_relevant(self):
        retrieved = _makeRetrieved([0, 1])
        qrels = {0: 1}
        val = MRR(retrieved, qrels, 5)
        assert val == pytest.approx(1.0)

    def test_second_rank(self):
        retrieved = _makeRetrieved([2, 0])
        qrels = {0: 1}
        val = MRR(retrieved, qrels, 5)
        assert val == pytest.approx(0.5)


class TestMAP:
    def test_perfect_ranking(self):
        retrieved = _makeRetrieved([0, 1])
        qrels = {0: 1, 1: 1}
        val = MAP(retrieved, qrels, 5)
        assert val == pytest.approx(1.0)


class TestHitRate:
    def test_hit(self):
        retrieved = _makeRetrieved([0, 1])
        qrels = {1: 1}
        val = hitRate(retrieved, qrels, 5)
        assert val == 1.0

    def test_miss(self):
        retrieved = _makeRetrieved([2, 3])
        qrels = {0: 1, 1: 1}
        val = hitRate(retrieved, qrels, 2)
        assert val == 0.0


class TestContextEvidenceCoverage:
    def test_equals_recall_not_precision(self):
        """ContextEvidenceCoverage@5 is recall@5, not precision."""
        retrieved = _makeRetrieved([0, 1, 2])
        qrels = {0: 1, 2: 1}
        # Total relevant = 2 (docs 0 and 2), found = 2 (docs 0 and 2 at positions 0 and 2)
        # recall@3 = 2/2 = 1.0
        # precision@3 = 2/3 = 0.667
        val = contextEvidenceCoverage(retrieved, qrels, 3)
        assert val == pytest.approx(1.0), "Should equal recall, not precision"


class TestCitationPrecision:
    def test_equals_precision(self):
        retrieved = _makeRetrieved([0, 1])
        qrels = {0: 1}
        val = citationPrecision(retrieved, qrels, 2)
        assert val == pytest.approx(0.5)


class TestContextCharacters:
    def test_count(self):
        retrieved = _makeRetrieved([0, 2])
        corpus = [{"text": "hello"}, {"text": "world"}, {"text": "!"}]
        val = contextCharacters(retrieved, corpus, 3)
        assert val == 6


class TestRetrievalLatency:
    def test_conversion(self):
        val = retrievalLatency(1.0)
        assert val == pytest.approx(1000.0)


class TestBootstrapCI:
    def test_constant_scores(self):
        scores = [0.5, 0.5, 0.5, 0.5]
        meanVal, lo, hi = bootstrapCI(scores, nReps=500, seed=42)
        assert meanVal == pytest.approx(0.5)
        assert lo <= meanVal <= hi


class TestPerQueryWinRate:
    def test_a_wins_all(self):
        assert perQueryWinRate([1.0, 1.0], [0.0, 0.0]) == 1.0

    def test_a_wins_none(self):
        assert perQueryWinRate([0.0, 0.0], [1.0, 1.0]) == 0.0

    def test_ties_not_counted(self):
        assert perQueryWinRate([0.5, 0.5], [0.5, 0.5]) == 0.0

    def test_mixed(self):
        assert perQueryWinRate([1.0, 0.0, 1.0], [0.0, 1.0, 0.0]) == pytest.approx(2.0 / 3.0)

    def test_empty(self):
        assert perQueryWinRate([], []) == 0.0

    def test_mismatched_lengths(self):
        with pytest.raises(ValueError, match="equal lengths"):
            perQueryWinRate([1.0], [])


class TestPairedDifferenceCI:
    def test_identical_scores(self):
        a = [0.5, 0.6, 0.7]
        b = [0.5, 0.6, 0.7]
        diff, lo, hi, winRate = pairedDifferenceCI(a, b, nReps=500, seed=42)
        assert diff == pytest.approx(0.0, abs=0.001)
        # Ties yield 0 win rate
        assert winRate == 0.0

    def test_a_better(self):
        a = [0.9, 0.8, 0.7]
        b = [0.5, 0.4, 0.3]
        diff, lo, hi, winRate = pairedDifferenceCI(a, b, nReps=500, seed=42)
        assert diff > 0
        assert winRate == 1.0

    def test_empty_rejected(self):
        with pytest.raises(ValueError, match="at least one"):
            pairedDifferenceCI([], [])


class TestComputeAllMetrics:
    def test_basic(self):
        allResults = {
            "testRet": [
                _makeRetrieved([0, 1]),
                _makeRetrieved([2, 0]),
            ],
        }
        qrelsDict = {
            0: {0: 1, 1: 1},
            1: {0: 1},
        }
        corpusDocs = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        queryIds = ["q1", "q2"]
        metricsConfig = ["nDCG@10", "recall@5", "precision@5"]
        latenciesMs = {"testRet": [5.0, 3.0]}

        summary = computeAllMetrics(
            allResults, qrelsDict, corpusDocs, queryIds, metricsConfig, latenciesMs
        )
        assert "testRet" in summary
        assert summary["testRet"]["retrievalLatencyMs"] == pytest.approx(4.0)

    def test_missing_result_counts_as_empty_query(self):
        summary = computeAllMetrics(
            {"testRet": [_makeRetrieved([0])]},
            {0: {0: 1}, 1: {1: 1}},
            [{"text": "a"}, {"text": "b"}],
            ["q1", "q2"],
            ["recall@5"],
            {"testRet": [1.0]},
        )
        assert summary["testRet"]["recall@5"] == pytest.approx(0.5)
