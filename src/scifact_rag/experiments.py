"""Diagnostic experiments: LSA sensitivity analysis and failure examples."""

import csv
import io
import logging
import time
from typing import Any

import numpy as np

from scifact_rag.metrics import nDCG, recall, retrievalLatency
from scifact_rag.reporting import _atomicWriteText
from scifact_rag.retrieval import LSA

logger = logging.getLogger(__name__)


def runLsaSensitivity(
    corpusTexts: list[str],
    queryTexts: list[str],
    qrelsByIndex: dict[int, dict[int, int]],
    lsaDimensions: list[int],
    lsaSeeds: list[int],
    topK: int,
    stableDimension: int = 128,
) -> dict[str, Any]:
    """Evaluate LSA across dimensions and seeds for stability analysis.

    Returns a dict with keys 'dimensionTable', 'seedStability', and 'rawResults'.
    This is a diagnostic; no test labels influenced parameter selection.
    """
    dimResults: list[dict] = []
    seenCombos: set[tuple[int, int]] = set()

    # Dimensions at primary seed
    primarySeed = lsaSeeds[0] if lsaSeeds else 42
    for dim in sorted(lsaDimensions):
        combo = (dim, primarySeed)
        if combo in seenCombos:
            continue
        seenCombos.add(combo)
        ndcgVals, recVals, idxTime, latAvg = _evalLsa(
            corpusTexts, queryTexts, qrelsByIndex, dim, primarySeed, topK
        )
        dimResults.append(
            {
                "dimension": dim,
                "seed": primarySeed,
                "nDCG@10": round(float(np.mean(ndcgVals)), 5),
                "Recall@10": round(float(np.mean(recVals)), 5),
                "indexSeconds": round(idxTime, 3),
                "meanQueryLatencyMs": round(latAvg, 2),
            }
        )

    # Seed stability at the primary configured LSA dimension.
    stableDim = stableDimension
    seedRuns: list[dict] = []
    for seed in lsaSeeds:
        combo = (stableDim, seed)
        if combo in seenCombos:
            # Already computed above as part of primary dims
            for dr in dimResults:
                if dr["dimension"] == stableDim and dr["seed"] == seed:
                    seedRuns.append(dr)
                    break
            continue
        seenCombos.add(combo)
        ndcgVals, recVals, idxTime, latAvg = _evalLsa(
            corpusTexts, queryTexts, qrelsByIndex, stableDim, seed, topK
        )
        dr = {
            "dimension": stableDim,
            "seed": seed,
            "nDCG@10": round(float(np.mean(ndcgVals)), 5),
            "Recall@10": round(float(np.mean(recVals)), 5),
            "indexSeconds": round(idxTime, 3),
            "meanQueryLatencyMs": round(latAvg, 2),
        }
        seedRuns.append(dr)
        # Only add to dimResults if not already present
        if not any(r["dimension"] == stableDim and r["seed"] == seed for r in dimResults):
            dimResults.append(dr)

    seedNdcg = [r["nDCG@10"] for r in seedRuns]
    seedSummary = {
        "dimension": stableDim,
        "seeds": lsaSeeds,
        "nDCG_mean": round(float(np.mean(seedNdcg)), 5),
        "nDCG_std": round(float(np.std(seedNdcg, ddof=1)), 5) if len(seedNdcg) > 1 else 0.0,
        "Recall_mean": round(float(np.mean([r["Recall@10"] for r in seedRuns])), 5),
        "Recall_std": round(float(np.std([r["Recall@10"] for r in seedRuns], ddof=1)), 5)
        if len(seedRuns) > 1
        else 0.0,
    }

    return {
        "dimensionTable": dimResults,
        "seedStability": seedSummary,
    }


def _evalLsa(
    corpusTexts: list[str],
    queryTexts: list[str],
    qrelsByIndex: dict[int, dict[int, int]],
    dim: int,
    seed: int,
    topK: int,
) -> tuple[list[float], list[float], float, float]:
    """Evaluate LSA with given dimension and seed, returning per-query metrics."""
    lsa = LSA(dim=dim, randomState=seed)
    t0 = time.perf_counter()
    lsa.index(corpusTexts)
    idxTime = time.perf_counter() - t0

    latencies: list[float] = []
    ndcgVals: list[float] = []
    recVals: list[float] = []
    for qIdx, qText in enumerate(queryTexts):
        t1 = time.perf_counter()
        results = lsa.retrieve(qText, topK)
        latMs = retrievalLatency(time.perf_counter() - t1)
        latencies.append(latMs)
        qrels = qrelsByIndex.get(qIdx, {})
        ndcgVals.append(nDCG(results, qrels, 10))
        recVals.append(recall(results, qrels, 10))

    latAvg = float(np.mean(latencies)) if latencies else 0.0
    return ndcgVals, recVals, idxTime, latAvg


def generateFailureExamples(
    results: list[list[tuple[int, float]]],
    queryIds: list[str],
    queryTexts: list[str],
    qrelsByIndex: dict[int, dict[int, int]],
    corpus: list[dict],
    outputPath: str,
    topK: int = 5,
    maxExamples: int = 5,
) -> list[dict[str, str]]:
    """Write failure examples CSV for queries where best retriever has no relevant top-K.

    Columns: queryId, queryText (truncated), relevantDocIds, relevantTitles,
    retrievedDocIds, retrievedTitles. No full abstracts are included.
    """
    failureRows: list[dict[str, str]] = []

    for qIdx, (qId, qText, retrieved) in enumerate(zip(queryIds, queryTexts, results)):
        if len(failureRows) >= maxExamples:
            break
        qrels = qrelsByIndex.get(qIdx, {})
        if not qrels:
            continue
        # Check if any relevant doc is in topK
        foundRelevant = any(qrels.get(docIdx, 0) > 0 for docIdx, _ in retrieved[:topK])
        if foundRelevant:
            continue

        relevantDocs = [
            corpus[docIdx]
            for docIdx, score in qrels.items()
            if score > 0 and 0 <= docIdx < len(corpus)
        ]
        relevantDocIds = [str(doc.get("_id", "")) for doc in relevantDocs]
        relevantTitles = [str(doc.get("title", ""))[:80] for doc in relevantDocs]

        retrievedDocIds = []
        retrievedTitles = []
        for docIdx, _ in retrieved[:topK]:
            if 0 <= docIdx < len(corpus):
                doc = corpus[docIdx]
                retrievedDocIds.append(doc.get("_id", ""))
                retrievedTitles.append(doc.get("title", "")[:80])

        failureRows.append(
            {
                "queryId": qId,
                "queryText": qText[:120],
                "relevantDocIds": "; ".join(relevantDocIds),
                "relevantTitles": "; ".join(relevantTitles),
                "retrievedDocIds": "; ".join(retrievedDocIds),
                "retrievedTitles": "; ".join(retrievedTitles),
            }
        )

    output = io.StringIO(newline="")
    fieldNames = [
        "queryId",
        "queryText",
        "relevantDocIds",
        "relevantTitles",
        "retrievedDocIds",
        "retrievedTitles",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldNames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(failureRows)
    _atomicWriteText(outputPath, output.getvalue())

    logger.info("Wrote %d failure examples to %s", len(failureRows), outputPath)
    return failureRows
