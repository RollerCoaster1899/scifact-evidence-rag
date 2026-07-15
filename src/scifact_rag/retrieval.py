"""Retrieval methods for evidence retrieval benchmark.

Implements:
- NoRetrieval: empty result baseline.
- BM25: Okapi BM25 with numpy/scipy.
- LSA: TF-IDF + TruncatedSVD semantic retriever.
- Hybrid: reciprocal-rank fusion of BM25 and LSA.
"""

import logging
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class Retriever(ABC):
    """Abstract base class for retrievers."""

    @abstractmethod
    def index(self, corpusTexts: list[str]) -> None:
        """Build the retrieval index from a list of document texts."""

    @abstractmethod
    def retrieve(self, query: str, topK: int) -> list[tuple[int, float]]:
        """Return list of (docIndex, score) for the given query, sorted descending by score."""

    @abstractmethod
    def name(self) -> str:
        """Human-readable retriever name."""


class NoRetrieval(Retriever):
    """Baseline retriever that returns no documents."""

    def index(self, corpusTexts: list[str]) -> None:
        pass

    def retrieve(self, query: str, topK: int) -> list[tuple[int, float]]:
        return []

    def name(self) -> str:
        return "no_retrieval"


class BM25(Retriever):
    """Okapi BM25 retrieval implemented with numpy/scipy.

    Uses counting of term frequencies from the corpus.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._vectorizer: TfidfVectorizer | None = None
        self._corpusMatrix: csr_matrix | None = None
        self._avgDocLen: float = 0.0
        self._docLens: np.ndarray = np.array([])
        self._nDocs: int = 0
        self._idf: np.ndarray = np.array([])

    def index(self, corpusTexts: list[str]) -> None:
        """Build BM25 index using binary term-frequency matrix from TfidfVectorizer."""
        # Use a count-based vectorizer (binary=False, use_idf=False, norm=None)
        self._vectorizer = TfidfVectorizer(
            analyzer="word",
            lowercase=True,
            stop_words="english",
            use_idf=False,
            norm=None,
            binary=False,
            dtype=np.float64,
        )
        termDocMatrix = self._vectorizer.fit_transform(corpusTexts)
        self._corpusMatrix = termDocMatrix

        self._nDocs = termDocMatrix.shape[0]
        self._docLens = np.array(termDocMatrix.sum(axis=1)).ravel()
        self._avgDocLen = float(self._docLens.mean()) if self._nDocs > 0 else 0.0

        # Compute IDF: log(1 + (N - df + 0.5) / (df + 0.5))
        docFreq = np.array((termDocMatrix > 0).sum(axis=0)).ravel()
        self._idf = np.log(1.0 + (self._nDocs - docFreq + 0.5) / (docFreq + 0.5))

        logger.info("BM25 indexed %d docs, vocab size=%d", self._nDocs, len(self._idf))

    def retrieve(self, query: str, topK: int) -> list[tuple[int, float]]:
        """Retrieve top-K documents using BM25 scoring."""
        if self._vectorizer is None or self._corpusMatrix is None:
            raise RuntimeError(
                f"{self.name()}.retrieve() called before index(). Call index(corpusTexts) first."
            )

        queryVec = self._vectorizer.transform([query])
        queryTerms = queryVec.indices

        if len(queryTerms) == 0:
            return []

        scores = np.zeros(self._nDocs, dtype=np.float64)

        # For each query term, compute BM25 contribution
        for termIdx in queryTerms:
            idfVal = self._idf[termIdx]
            if idfVal <= 0:
                continue

            termFreqs = self._corpusMatrix[:, termIdx].toarray().ravel()
            numer = termFreqs * (self.k1 + 1.0)
            denom = termFreqs + self.k1 * (1.0 - self.b + self.b * self._docLens / self._avgDocLen)
            termScores = np.divide(numer, denom, out=np.zeros_like(numer), where=denom != 0)
            scores += idfVal * termScores

        topIndices = np.argsort(scores)[::-1][:topK]
        results = [(int(idx), float(scores[idx])) for idx in topIndices if scores[idx] > 0]
        return results

    def name(self) -> str:
        return "bm25"


class LSA(Retriever):
    """LSA semantic retriever using TF-IDF + TruncatedSVD."""

    def __init__(self, dim: int = 128, randomState: int = 42):
        self.dim = dim
        self.randomState = randomState
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._corpusLsa: np.ndarray | None = None

    def index(self, corpusTexts: list[str]) -> None:
        """Build LSA index from corpus texts."""
        self._vectorizer = TfidfVectorizer(
            analyzer="word",
            lowercase=True,
            stop_words="english",
            max_features=5000,
            dtype=np.float64,
        )
        tfidfMatrix = self._vectorizer.fit_transform(corpusTexts)

        actualDim = min(self.dim, tfidfMatrix.shape[1] - 1, tfidfMatrix.shape[0] - 1)
        if actualDim < 1:
            actualDim = 1

        self._svd = TruncatedSVD(
            n_components=actualDim,
            random_state=self.randomState,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in divide",
                category=RuntimeWarning,
            )
            self._corpusLsa = self._svd.fit_transform(tfidfMatrix)

        logger.info(
            "LSA indexed %d docs, vocab=%d, dim=%d, explained_var=%.3f",
            tfidfMatrix.shape[0],
            tfidfMatrix.shape[1],
            actualDim,
            self._svd.explained_variance_ratio_.sum()
            if hasattr(self._svd, "explained_variance_ratio_")
            else 0.0,
        )

    def retrieve(self, query: str, topK: int) -> list[tuple[int, float]]:
        """Retrieve top-K documents using cosine similarity in LSA space."""
        if self._vectorizer is None or self._svd is None or self._corpusLsa is None:
            raise RuntimeError(
                f"{self.name()}.retrieve() called before index(). Call index(corpusTexts) first."
            )

        queryVec = self._vectorizer.transform([query])
        queryLsa = self._svd.transform(queryVec)

        # Cosine similarity
        qNorm = np.linalg.norm(queryLsa, axis=1)
        if qNorm[0] == 0:
            return []

        docNorms = np.linalg.norm(self._corpusLsa, axis=1)
        denom = docNorms * qNorm[0]
        similarities = np.divide(
            self._corpusLsa @ queryLsa.T.ravel(),
            denom,
            out=np.zeros_like(denom),
            where=denom > 0,
        )

        topIndices = np.argsort(similarities)[::-1][:topK]
        results = [
            (int(idx), float(similarities[idx])) for idx in topIndices if similarities[idx] > 0
        ]
        return results

    def name(self) -> str:
        return "lsa"


class HybridRRF(Retriever):
    """Hybrid retriever that fuses BM25 and LSA scores using reciprocal-rank fusion."""

    def __init__(self, bm25Retriever: BM25, lsaRetriever: LSA, rrfK: int = 60):
        self.bm25 = bm25Retriever
        self.lsa = lsaRetriever
        self.rrfK = rrfK

    def index(self, corpusTexts: list[str]) -> None:
        self.bm25.index(corpusTexts)
        self.lsa.index(corpusTexts)

    def retrieve(self, query: str, topK: int) -> list[tuple[int, float]]:
        """Fuse BM25 and LSA results via RRF."""
        bm25Results = self.bm25.retrieve(query, topK * 2)
        lsaResults = self.lsa.retrieve(query, topK * 2)

        # Build RRF scores
        rrfScores: dict[int, float] = {}

        for rank, (docIdx, _) in enumerate(bm25Results):
            rrfScores[docIdx] = rrfScores.get(docIdx, 0.0) + 1.0 / (self.rrfK + rank + 1)

        for rank, (docIdx, _) in enumerate(lsaResults):
            rrfScores[docIdx] = rrfScores.get(docIdx, 0.0) + 1.0 / (self.rrfK + rank + 1)

        sortedDocs = sorted(rrfScores.items(), key=lambda x: x[1], reverse=True)
        return sortedDocs[:topK]

    def name(self) -> str:
        return "hybrid_rrf"


def createRetrievers(config: dict[str, Any]) -> list[Retriever]:
    """Create the list of retrievers based on configuration."""
    retConfig = config["retrieval"]

    bm25 = BM25(k1=retConfig["bm25"]["k1"], b=retConfig["bm25"]["b"])
    lsa = LSA(dim=retConfig["lsa"]["dim"], randomState=retConfig["lsa"]["randomState"])
    retrievers = [
        NoRetrieval(),
        bm25,
        lsa,
    ]

    hybrid = HybridRRF(bm25, lsa, rrfK=retConfig["rrf"]["k"])
    retrievers.append(hybrid)

    return retrievers
