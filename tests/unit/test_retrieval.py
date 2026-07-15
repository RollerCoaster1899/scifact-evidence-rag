"""Tests for retrieval module."""

import pytest

from scifact_rag.retrieval import BM25, LSA, HybridRRF, NoRetrieval, createRetrievers


class TestNoRetrieval:
    def testReturnsEmpty(self):
        ret = NoRetrieval()
        ret.index(["some text"])
        assert ret.retrieve("query", 10) == []
        assert ret.name() == "no_retrieval"


class TestBM25:
    def testUnindexedRaises(self):
        with pytest.raises(RuntimeError, match="before index"):
            BM25().retrieve("query", 5)

    def testBasicRetrieval(self):
        corpus = [
            "the cat sat on the mat",
            "the dog played in the yard",
            "birds fly in the sky",
        ]
        ret = BM25(k1=1.5, b=0.75)
        ret.index(corpus)
        results = ret.retrieve("cat mat", 2)
        assert len(results) <= 2
        assert len(results) > 0
        # First result should be the most relevant
        indices = [r[0] for r in results]
        assert 0 in indices  # doc 0 contains both cat and mat

    def testEmptyQuery(self):
        ret = BM25()
        ret.index(["some text"])
        results = ret.retrieve("", 5)
        assert results == []

    def testDeterministic(self):
        corpus = [
            "machine learning is fun",
            "deep learning is also fun",
            "statistics is important",
        ]
        ret = BM25()
        ret.index(corpus)
        r1 = ret.retrieve("learning", 5)
        r2 = ret.retrieve("learning", 5)
        assert r1 == r2


class TestLSA:
    def testUnindexedRaises(self):
        with pytest.raises(RuntimeError, match="before index"):
            LSA().retrieve("query", 5)

    def testBasicRetrieval(self):
        corpus = [
            "the cat sat on the mat",
            "the dog played in the yard",
            "birds fly high in the sky",
        ]
        ret = LSA(dim=2, randomState=42)
        ret.index(corpus)
        results = ret.retrieve("cat mat", 3)
        assert len(results) <= 3
        assert len(results) > 0

    def testDeterministicSeed(self):
        corpus = [
            "machine learning is fun",
            "deep learning is great",
            "statistics is important for science",
        ]
        ret1 = LSA(dim=2, randomState=42)
        ret2 = LSA(dim=2, randomState=42)
        ret1.index(corpus)
        ret2.index(corpus)
        r1 = ret1.retrieve("machine learning", 3)
        r2 = ret2.retrieve("machine learning", 3)
        assert r1 == r2

    def testDifferentSeed(self):
        corpus = [
            "machine learning is fun" * 10,
            "deep learning is great" * 10,
            "statistics is important for science" * 10,
        ]
        ret1 = LSA(dim=2, randomState=1)
        ret2 = LSA(dim=2, randomState=999)
        ret1.index(corpus)
        ret2.index(corpus)
        r1 = ret1.retrieve("machine learning", 3)
        r2 = ret2.retrieve("machine learning", 3)
        # Results may differ with different seeds; just verify both return results
        assert len(r1) > 0
        assert len(r2) > 0


class TestHybridRRF:
    def testHybridReturnsResults(self):
        corpus = [
            "the cat sat on the mat",
            "the dog played in the yard",
            "birds fly in the sky",
        ]
        bm25 = BM25(k1=1.5, b=0.75)
        lsa = LSA(dim=2, randomState=42)
        hybrid = HybridRRF(bm25, lsa, rrfK=60)
        hybrid.index(corpus)
        results = hybrid.retrieve("cat mat", 2)
        assert len(results) > 0

    def testHybridWithNoQueryTerms(self):
        corpus = ["aaaa bbbb cccc"]
        bm25 = BM25()
        lsa = LSA(dim=1, randomState=42)
        hybrid = HybridRRF(bm25, lsa, rrfK=60)
        hybrid.index(corpus)
        results = hybrid.retrieve("zzzz", 5)
        assert isinstance(results, list)


class TestCreateRetrievers:
    def testCreateFourRetrievers(self):
        config = {
            "retrieval": {
                "topK": 10,
                "bm25": {"k1": 1.5, "b": 0.75},
                "lsa": {"dim": 128, "randomState": 42},
                "rrf": {"k": 60},
            }
        }
        rets = createRetrievers(config)
        assert len(rets) == 4
        names = [r.name() for r in rets]
        assert "no_retrieval" in names
        assert "bm25" in names
        assert "lsa" in names
        assert "hybrid_rrf" in names

    def testHybridSharesStandaloneRetrievers(self):
        config = {
            "retrieval": {
                "topK": 10,
                "bm25": {"k1": 1.5, "b": 0.75},
                "lsa": {"dim": 2, "randomState": 42},
                "rrf": {"k": 60},
            }
        }
        _, bm25, lsa, hybrid = createRetrievers(config)
        assert isinstance(hybrid, HybridRRF)
        assert hybrid.bm25 is bm25
        assert hybrid.lsa is lsa
