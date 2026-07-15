"""Evaluation metrics for evidence retrieval.

All metrics operate on:
- retrieved: list of (docIndex, score) per query, ordered descending by score.
- qrels: dict of {docIndex: relevanceScore} per query.
- corpusDocuments: list of document dicts with 'text' field.

Metrics implemented:
- nDCG@k, recall@k, precision@k, MRR@k, MAP@k, hitRate@k
- contextEvidenceCoverage@k, citationPrecision@k
- contextCharacters, retrievalLatencyMs
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _relevanceAtK(
    retrieved: list[tuple[int, float]],
    qrels: dict[int, int],
    k: int,
) -> np.ndarray:
    """Return binary relevance array of length k (0 or 1)."""
    rel = np.zeros(k, dtype=np.float64)
    for i, (docIdx, _) in enumerate(retrieved[:k]):
        rel[i] = 1.0 if qrels.get(docIdx, 0) > 0 else 0.0
    return rel


def _gradedRelevanceAtK(
    retrieved: list[tuple[int, float]],
    qrels: dict[int, int],
    k: int,
) -> np.ndarray:
    """Return graded relevance array of length k."""
    rel = np.zeros(k, dtype=np.float64)
    for i, (docIdx, _) in enumerate(retrieved[:k]):
        rel[i] = float(qrels.get(docIdx, 0))
    return rel


def nDCG(retrieved: list[tuple[int, float]], qrels: dict[int, int], k: int) -> float:
    """Compute normalized Discounted Cumulative Gain at k."""
    rel = _gradedRelevanceAtK(retrieved, qrels, k)
    dcg = np.sum((2**rel - 1) / np.log2(np.arange(2, k + 2)))

    # Ideal DCG
    idealList = sorted([v for v in qrels.values() if v > 0], reverse=True)
    idealArr = np.array(idealList[:k] + [0] * max(0, k - len(idealList)))
    idcg = np.sum((2**idealArr - 1) / np.log2(np.arange(2, k + 2)))

    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def recall(retrieved: list[tuple[int, float]], qrels: dict[int, int], k: int) -> float:
    """Compute recall at k."""
    rel = _relevanceAtK(retrieved, qrels, k)
    totalRelevant = sum(1 for v in qrels.values() if v > 0)
    if totalRelevant == 0:
        return 0.0
    return float(rel.sum() / totalRelevant)


def precision(retrieved: list[tuple[int, float]], qrels: dict[int, int], k: int) -> float:
    """Compute precision at k."""
    rel = _relevanceAtK(retrieved, qrels, k)
    if k == 0:
        return 0.0
    return float(rel.sum() / k)


def MRR(retrieved: list[tuple[int, float]], qrels: dict[int, int], k: int) -> float:
    """Compute Mean Reciprocal Rank at k."""
    for i, (docIdx, _) in enumerate(retrieved[:k]):
        if qrels.get(docIdx, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def MAP(retrieved: list[tuple[int, float]], qrels: dict[int, int], k: int) -> float:
    """Compute Mean Average Precision at k."""
    rel = _relevanceAtK(retrieved, qrels, k)
    totalRelevant = sum(1 for v in qrels.values() if v > 0)
    if totalRelevant == 0:
        return 0.0

    cumPrecision = 0.0
    relevantSeen = 0
    for i in range(k):
        if rel[i] > 0:
            relevantSeen += 1
            cumPrecision += relevantSeen / (i + 1)

    return cumPrecision / totalRelevant


def hitRate(retrieved: list[tuple[int, float]], qrels: dict[int, int], k: int) -> float:
    """Compute hit rate at k (binary: at least one relevant doc found)."""
    for i, (docIdx, _) in enumerate(retrieved[:k]):
        if qrels.get(docIdx, 0) > 0:
            return 1.0
    return 0.0


def contextEvidenceCoverage(
    retrieved: list[tuple[int, float]],
    qrels: dict[int, int],
    k: int,
) -> float:
    """Compute the fraction of known relevant evidence documents available in top-k.

    This measures what proportion of all relevant evidence for a query is present
    in the retrieved context. Equivalent to recall at k.
    """
    return recall(retrieved, qrels, k)


def citationPrecision(
    retrieved: list[tuple[int, float]],
    qrels: dict[int, int],
    k: int,
) -> float:
    """Compute citation precision at k.

    Measures whether top-k documents are correctly citable sources
    for the query. Equivalent to precision at k with binary relevance
    when the qrels indicate whether a document supports/contradicts the query.
    """
    return precision(retrieved, qrels, k)


def contextCharacters(
    retrieved: list[tuple[int, float]],
    corpusDocs: list[dict],
    k: int,
) -> int:
    """Compute total character count of text fields in top-k retrieved docs."""
    totalChars = 0
    for docIdx, _ in retrieved[:k]:
        if 0 <= docIdx < len(corpusDocs):
            text = corpusDocs[docIdx].get("text", "")
            totalChars += len(text)
    return totalChars


def retrievalLatency(seconds: float) -> float:
    """Convert raw seconds to milliseconds."""
    return seconds * 1000.0


def computeAllMetrics(
    allResults: dict[str, list[list[tuple[int, float]]]],
    qrelsDict: dict[int, dict[int, int]],
    corpusDocs: list[dict],
    queryIds: list[str],
    metricsConfig: list[str],
    latenciesMs: dict[str, list[float]],
) -> dict[str, dict[str, float]]:
    """Compute all requested metrics across retrievers.

    Args:
        allResults: {retrieverName: [[(docIdx, score), ...] for each query]}
        qrelsDict: {queryIndex: {docIndex: relevanceScore}}
        corpusDocs: List of corpus documents.
        queryIds: List of query IDs corresponding to the results order.
        metricsConfig: List of metric specifiers, e.g. ["nDCG@10", "recall@5"].
        latenciesMs: {retrieverName: [latency_ms_per_query]}.

    Returns:
        {retrieverName: {metricName: value}} averaged across all queries.
    """
    summary: dict[str, dict[str, float]] = {}

    for retName, results in allResults.items():
        metrics: dict[str, float] = {}
        nActual = len(queryIds)

        for spec in metricsConfig:
            spec = spec.strip()
            if spec in {"contextCharacters", "retrievalLatencyMs"}:
                continue
            if "@" in spec:
                baseName, kStr = spec.rsplit("@", 1)
                k = int(kStr)
            else:
                baseName = spec
                k = 10

            values: list[float] = []
            for qIdx in range(nActual):
                qrels = qrelsDict.get(qIdx, {})
                retrieved = results[qIdx] if qIdx < len(results) else []

                if baseName == "nDCG":
                    val = nDCG(retrieved, qrels, k)
                elif baseName == "recall":
                    val = recall(retrieved, qrels, k)
                elif baseName == "precision":
                    val = precision(retrieved, qrels, k)
                elif baseName == "MRR":
                    val = MRR(retrieved, qrels, k)
                elif baseName == "MAP":
                    val = MAP(retrieved, qrels, k)
                elif baseName == "hitRate":
                    val = hitRate(retrieved, qrels, k)
                elif baseName == "contextEvidenceCoverage":
                    val = contextEvidenceCoverage(retrieved, qrels, k)
                elif baseName == "citationPrecision":
                    val = citationPrecision(retrieved, qrels, k)
                else:
                    val = 0.0
                values.append(val)

            avgVal = float(np.mean(values)) if values else 0.0
            metrics[spec] = avgVal

        # contextCharacters: average across queries
        charVals: list[int] = []
        for qIdx in range(nActual):
            retrieved = results[qIdx] if qIdx < len(results) else []
            charVals.append(contextCharacters(retrieved, corpusDocs, 10))
        metrics["contextCharacters"] = float(np.mean(charVals)) if charVals else 0.0

        # retrievalLatencyMs: average across queries
        latencies = latenciesMs.get(retName, [0.0])
        metrics["retrievalLatencyMs"] = float(np.mean(latencies)) if latencies else 0.0

        summary[retName] = metrics

    return summary


def bootstrapCI(
    scores: list[float],
    nReps: int = 1000,
    seed: int = 42,
    ciAlpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute bootstrap 95% CI for a list of per-query scores.

    Returns (mean, lower, upper).
    """
    if not scores:
        raise ValueError("bootstrapCI requires at least one score")
    if nReps < 1:
        raise ValueError("bootstrapCI requires nReps >= 1")
    rng = np.random.default_rng(seed)
    means = np.zeros(nReps)
    for i in range(nReps):
        indices = rng.integers(0, len(scores), size=len(scores))
        means[i] = np.mean([scores[j] for j in indices])

    meanVal = float(np.mean(scores))
    lower = float(np.percentile(means, 100 * ciAlpha / 2))
    upper = float(np.percentile(means, 100 * (1 - ciAlpha / 2)))
    return meanVal, lower, upper


def perQueryWinRate(scoresA: list[float], scoresB: list[float]) -> float:
    """Compute the direct per-query win rate: mean(scoresA > scoresB).

    This is the fraction of queries where method A outperforms method B.
    Ties (A == B) do not count as wins for either side.
    """
    if len(scoresA) != len(scoresB):
        raise ValueError("Per-query score lists must have equal lengths")
    if len(scoresA) == 0:
        return 0.0
    wins = sum(1 for a, b in zip(scoresA, scoresB) if a > b)
    return wins / len(scoresA)


def pairedDifferenceCI(
    scoresA: list[float],
    scoresB: list[float],
    nReps: int = 1000,
    seed: int = 42,
    ciAlpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Compute bootstrap CI for the paired difference (A - B).

    Returns (meanDiff, lower, upper, perQueryWinRate) where perQueryWinRate
    is the direct fraction of queries where A > B (not a bootstrap statistic).
    """
    if len(scoresA) != len(scoresB):
        raise ValueError("Paired score lists must have equal lengths")
    if not scoresA:
        raise ValueError("pairedDifferenceCI requires at least one score pair")
    if nReps < 1:
        raise ValueError("pairedDifferenceCI requires nReps >= 1")
    rng = np.random.default_rng(seed)
    n = len(scoresA)
    diffs = np.zeros(nReps)
    for i in range(nReps):
        indices = rng.integers(0, n, size=n)
        sampleA = [scoresA[j] for j in indices]
        sampleB = [scoresB[j] for j in indices]
        diffs[i] = np.mean(sampleA) - np.mean(sampleB)

    diffMean = float(np.mean(np.asarray(scoresA) - np.asarray(scoresB)))
    lower = float(np.percentile(diffs, 100 * ciAlpha / 2))
    upper = float(np.percentile(diffs, 100 * (1 - ciAlpha / 2)))

    # Per-query win rate: direct count, not bootstrapped
    winRate = perQueryWinRate(scoresA, scoresB)
    return diffMean, lower, upper, winRate
