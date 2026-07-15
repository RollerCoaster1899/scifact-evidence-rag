"""Pipeline orchestrator for the evidence retrieval benchmark."""

import logging
import os
import time
import tracemalloc
from datetime import UTC, datetime
from typing import Any

from scifact_rag.config import configHash, getProjectRoot, loadConfig
from scifact_rag.data import (
    buildCorpusIndex,
    buildQueryIndex,
    checkForDuplicateIds,
    checkLeakage,
    downloadArchive,
    extractArchive,
    findCorpusQueries,
    findSplitQrels,
    loadCorpus,
    loadQrels,
    loadQueries,
    validateExpectedCounts,
    validateQrelQueryIdsExist,
    validateSchema,
)
from scifact_rag.experiments import generateFailureExamples, runLsaSensitivity
from scifact_rag.metrics import (
    bootstrapCI,
    computeAllMetrics,
    nDCG,
    pairedDifferenceCI,
    retrievalLatency,
)
from scifact_rag.observability import setRunId
from scifact_rag.reporting import (
    _atomicWriteJson,
    _atomicWriteText,
    _displayName,
    generateContextBundles,
    generateFigures,
    generateReport,
    saveMetrics,
    saveRunMetadata,
    saveTable,
)
from scifact_rag.retrieval import HybridRRF, NoRetrieval, createRetrievers

logger = logging.getLogger(__name__)


def _raiseOnErrors(errors: list[str], stage: str) -> None:
    if errors:
        msg = f"Validation failed in stage '{stage}':\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(msg)


def run(smoke: bool = False, configPath: str | None = None) -> dict[str, Any]:
    """Run the full evidence retrieval benchmark pipeline."""
    # Set run ID before any other operations
    startedAt = datetime.now(UTC)
    runId = setRunId()
    tracemalloc.start()
    pipelineStartTime = time.perf_counter()

    config = loadConfig(configPath, smoke=smoke)
    cfgHash = configHash(config)

    logger.info("Pipeline starting (smoke=%s, configHash=%s)", smoke, cfgHash)

    root = getProjectRoot()

    # Smoke artifacts isolated; full run writes to reports/
    reportsDir = root / "reports"
    runReportsDir = reportsDir / "smoke" if smoke else reportsDir
    metricsDir = runReportsDir / "metrics"
    tablesDir = runReportsDir / "tables"
    figuresDir = runReportsDir / "figures"
    for d in [metricsDir, tablesDir, figuresDir]:
        os.makedirs(d, exist_ok=True)

    artifactPaths = {
        "metricsJson": str(metricsDir / "metrics.json"),
        "runMetadataJson": str(metricsDir / "run_metadata.json"),
        "tableCsv": str(tablesDir / "results.csv"),
        "nDCGPlot": str(figuresDir / "ndcg_comparison.png"),
        "latencyPlot": str(figuresDir / "latency_comparison.png"),
        "reportMd": str(runReportsDir / "final_report.md"),
        "contextBundles": str(metricsDir / "context_bundles.jsonl"),
        "sensitivityJson": str(metricsDir / "sensitivity.json"),
        "sensitivityCsv": str(tablesDir / "sensitivity.csv"),
        "failureCsv": str(tablesDir / "failure_examples.csv"),
    }

    # ------------------------------------------------------------------
    # 1. Data acquisition and validation
    # ------------------------------------------------------------------
    rawDir = config["data"]["rawDir"]
    interimDir = config["data"]["interimDir"]
    os.makedirs(rawDir, exist_ok=True)
    os.makedirs(interimDir, exist_ok=True)

    zipPath = downloadArchive(config["data"]["archiveUrl"], rawDir, config["data"]["archiveMd5"])
    extractArchive(zipPath, interimDir)

    corpusPath, queriesPath = findCorpusQueries(interimDir, interimDir)
    trainQrelsPath, testQrelsPath = findSplitQrels(interimDir, interimDir)

    corpus = loadCorpus(corpusPath)
    queries = loadQueries(queriesPath)
    trainQrels = loadQrels(trainQrelsPath)
    testQrels = loadQrels(testQrelsPath)

    # ------------------------------------------------------------------
    # 2. Comprehensive validation (fail loudly)
    # ------------------------------------------------------------------
    allQrels = {**trainQrels, **testQrels}
    _raiseOnErrors(validateSchema(corpus, queries, allQrels), "schema")
    _raiseOnErrors(validateExpectedCounts(corpus, queries, trainQrels, testQrels), "counts")
    _raiseOnErrors(checkLeakage(trainQrels, testQrels), "leakage")
    _raiseOnErrors(checkForDuplicateIds(corpus, "corpus"), "duplicate corpus IDs")
    _raiseOnErrors(checkForDuplicateIds(queries, "query"), "duplicate query IDs")
    queryIdsSet = {q["_id"] for q in queries}
    _raiseOnErrors(validateQrelQueryIdsExist(allQrels, queryIdsSet), "unknown qrel query IDs")

    # ------------------------------------------------------------------
    # 3. Build indices
    # ------------------------------------------------------------------
    corpusIndex = buildCorpusIndex(corpus)
    queryIndex = buildQueryIndex(queries)

    testQueryIds = sorted(testQrels.keys())
    if smoke:
        testQueryIds = testQueryIds[: config["smoke"]["queryCount"]]

    logger.info("Using %d test queries", len(testQueryIds))

    qrelsByIndex: dict[int, dict[int, int]] = {}
    for pos, qId in enumerate(testQueryIds):
        qrelsByIndex[pos] = {}
        for cId, score in testQrels.get(qId, {}).items():
            cIdx = corpusIndex.get(cId)
            if cIdx is not None:
                qrelsByIndex[pos][cIdx] = score

    corpusTexts = [doc.get("text", "") for doc in corpus]

    if smoke:
        relevantDocIds: set = set()
        for qId in testQueryIds:
            for cId in testQrels.get(qId, {}):
                relevantDocIds.add(cId)
        selectedIds = sorted(relevantDocIds)[: config["smoke"]["corpusSize"]]
        selectedIndices = {corpusIndex[cId] for cId in selectedIds if cId in corpusIndex}
        for corpusIdx in range(len(corpus)):
            if len(selectedIndices) >= config["smoke"]["corpusSize"]:
                break
            selectedIndices.add(corpusIdx)
        corpus = [corpus[i] for i in sorted(selectedIndices)]
        corpusTexts = [corpusTexts[i] for i in sorted(selectedIndices)]
        newQrelsByIndex: dict[int, dict[int, int]] = {}
        oldToNew = {oldIdx: newIdx for newIdx, oldIdx in enumerate(sorted(selectedIndices))}
        for qIdx, docs in qrelsByIndex.items():
            newQrelsByIndex[qIdx] = {}
            for oldIdx, score in docs.items():
                if oldIdx in oldToNew:
                    newQrelsByIndex[qIdx][oldToNew[oldIdx]] = score
        qrelsByIndex = newQrelsByIndex
        corpusIndex = {doc["_id"]: i for i, doc in enumerate(corpus)}
        logger.info("Smoke mode: reduced corpus to %d docs", len(corpusTexts))

    # ------------------------------------------------------------------
    # 4. Create retrievers and index
    # ------------------------------------------------------------------
    retrievers = createRetrievers(config)
    for ret in retrievers:
        if isinstance(ret, (NoRetrieval, HybridRRF)):
            continue
        try:
            ret.index(corpusTexts)
        except (ValueError, RuntimeError, OSError) as e:
            raise RuntimeError(f"Indexing failed for {ret.name()}: {e}") from e

    # ------------------------------------------------------------------
    # 5. Run retrieval
    # ------------------------------------------------------------------
    topK = config["retrieval"]["topK"]
    allResults: dict[str, list[list[tuple[int, float]]]] = {}
    latenciesMs: dict[str, list[float]] = {}

    queryTexts = []
    for qId in testQueryIds:
        qIdxRaw = queryIndex.get(qId)
        if qIdxRaw is not None and qIdxRaw < len(queries):
            queryTexts.append(queries[qIdxRaw].get("text", ""))
        else:
            queryTexts.append("")

    for ret in retrievers:
        retName = ret.name()
        results = []
        latencies = []
        for qText in queryTexts:
            if isinstance(ret, NoRetrieval):
                results.append(ret.retrieve(qText, topK))
                latencies.append(0.0)
                continue
            t0 = time.perf_counter()
            res = ret.retrieve(qText, topK)
            t1 = time.perf_counter()
            latencies.append(retrievalLatency(t1 - t0))
            results.append(res)
        allResults[retName] = results
        latenciesMs[retName] = latencies
        logger.info("Retrieval done for %s: %d queries", retName, len(results))

    # ------------------------------------------------------------------
    # 6. Compute metrics
    # ------------------------------------------------------------------
    metricsConfig = config["evaluation"]["metrics"]
    summary = computeAllMetrics(
        allResults, qrelsByIndex, corpus, testQueryIds, metricsConfig, latenciesMs
    )

    bootstrapReps = config["evaluation"]["bootstrapReps"]
    bootstrapSeed = config["evaluation"]["bootstrapSeed"]

    bootstrapData: list[dict] = []
    nDCGScoresByRetriever: dict[str, list[float]] = {}
    for retName in summary:
        results = allResults.get(retName, [])
        scores = [
            nDCG(results[qIdx] if qIdx < len(results) else [], qrelsByIndex.get(qIdx, {}), 10)
            for qIdx in range(len(testQueryIds))
        ]
        nDCGScoresByRetriever[retName] = scores
        if scores:
            meanVal, lo, hi = bootstrapCI(scores, nReps=bootstrapReps, seed=bootstrapSeed)
            bootstrapData.append(
                {
                    "retriever": retName,
                    "metric": "nDCG@10",
                    "mean": meanVal,
                    "ci95_lower": lo,
                    "ci95_upper": hi,
                }
            )

    pairedData: list[dict] = []
    bm25Scores = nDCGScoresByRetriever.get("bm25", [])
    for retName in allResults:
        if retName == "bm25":
            continue
        otherScores = nDCGScoresByRetriever.get(retName, [])
        if otherScores:
            diff, lo, hi, winRate = pairedDifferenceCI(
                otherScores, bm25Scores, nReps=bootstrapReps, seed=bootstrapSeed
            )
            pairedData.append(
                {
                    "retriever": retName,
                    "vs": "bm25",
                    "meanDiff": round(diff, 5),
                    "ci95_lower": round(lo, 5),
                    "ci95_upper": round(hi, 5),
                    "perQueryWinRate": round(winRate, 4),
                }
            )

    # ------------------------------------------------------------------
    # 7. Generate artifacts
    # ------------------------------------------------------------------
    saveMetrics(summary, bootstrapData, pairedData, artifactPaths["metricsJson"])
    saveTable(summary, artifactPaths["tableCsv"])
    generateFigures(
        summary, bootstrapData, latenciesMs, artifactPaths["nDCGPlot"], artifactPaths["latencyPlot"]
    )

    # Context bundles for best non-empty retriever
    bestRetName = None
    bestNDCG = -1.0
    for retName in summary:
        if retName == "no_retrieval":
            continue
        ndcgVal = summary[retName].get("nDCG@10", 0.0)
        if ndcgVal > bestNDCG:
            bestNDCG = ndcgVal
            bestRetName = retName
    bestRetNameSafe = bestRetName or "none"
    generateContextBundles(
        allResults.get(bestRetNameSafe, []),
        queryTexts,
        corpus,
        testQueryIds,
        artifactPaths["contextBundles"],
        topK=5,
        retrieverName=bestRetNameSafe,
    )

    # Sensitivity analysis (full run only)
    sensitivityData: dict[str, Any] = {}
    sensCfg = config["evaluation"]["sensitivity"]
    if not smoke and isinstance(sensCfg, dict) and sensCfg.get("enabled", False):
        lsaDims = sensCfg.get("lsaDimensions", [64, 128, 256])
        lsaSeeds = sensCfg.get("lsaSeeds", [42, 43, 44])
        logger.info("Running LSA sensitivity analysis: dims=%s seeds=%s", lsaDims, lsaSeeds)
        sensitivityData = runLsaSensitivity(
            corpusTexts,
            queryTexts,
            qrelsByIndex,
            lsaDims,
            lsaSeeds,
            topK,
            stableDimension=config["retrieval"]["lsa"]["dim"],
        )
        _atomicWriteJson(artifactPaths["sensitivityJson"], sensitivityData)
        # Write sensitivity CSV
        dimTable = sensitivityData.get("dimensionTable", [])
        csvLines = ["dimension,seed,nDCG@10,Recall@10,indexSeconds,meanQueryLatencyMs"]
        for row in dimTable:
            csvLines.append(
                f"{row['dimension']},{row['seed']},{row['nDCG@10']},{row['Recall@10']},{row['indexSeconds']},{row['meanQueryLatencyMs']}"
            )
        _atomicWriteText(artifactPaths["sensitivityCsv"], "\n".join(csvLines) + "\n")
        logger.info("Sensitivity analysis complete")

    # Failure examples (full run only, using best retriever)
    failureExamples: list[dict[str, str]] = []
    if not smoke:
        failureExamples = generateFailureExamples(
            allResults.get(bestRetNameSafe, []),
            testQueryIds,
            queryTexts,
            qrelsByIndex,
            corpus,
            artifactPaths["failureCsv"],
            topK=5,
            maxExamples=5,
        )

    # Finalize metadata after every experiment and artifact-producing analysis.
    _, peakMemBytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wallClockSeconds = time.perf_counter() - pipelineStartTime
    finishedAt = datetime.now(UTC)
    randomSeeds = [config["retrieval"]["lsa"]["randomState"]]
    if sensCfg.get("enabled", False) and not smoke:
        randomSeeds.extend(sensCfg["lsaSeeds"])
    configFiles = ["configs/base.yaml"]
    if configPath is not None:
        configFiles.append(configPath)
    if smoke:
        configFiles.append("configs/smoke.yaml")

    metadata = saveRunMetadata(config, cfgHash, smoke)
    metadata.update(
        {
            "runId": runId,
            "schemaVersion": "1.0",
            "startedAt": startedAt.isoformat(),
            "finishedAt": finishedAt.isoformat(),
            "status": "completed",
            "mode": "smoke" if smoke else "full",
            "randomSeeds": sorted(set(randomSeeds)),
            "configFiles": configFiles,
            "peakMemoryBytes": float(peakMemBytes),
            "wallClockSeconds": round(wallClockSeconds, 2),
        }
    )
    _atomicWriteJson(artifactPaths["runMetadataJson"], metadata)

    # Generate final report
    generateReport(
        summary,
        bootstrapData,
        pairedData,
        metadata,
        testQueryIds,
        artifactPaths["reportMd"],
        sensitivityData,
        failureExamples,
    )

    # Update README (full run only)
    if not smoke:
        _updateReadmeResults(summary, bootstrapData, metadata)

    logger.info("Pipeline complete. Artifacts written to %s", runReportsDir)

    return {
        "summary": summary,
        "bootstrap": bootstrapData,
        "paired": pairedData,
        "metadata": metadata,
        "artifacts": artifactPaths,
        "testQueryCount": len(testQueryIds),
        "sensitivity": sensitivityData,
    }


def _updateReadmeResults(
    summary: dict[str, dict[str, float]],
    bootstrapData: list[dict],
    metadata: dict[str, Any],
    readmePath: str | None = None,
) -> None:
    """Update the README.md with verified results from the current run, atomically."""
    root = getProjectRoot()
    targetPath = root / "README.md" if readmePath is None else getProjectRoot() / readmePath
    if not targetPath.exists():
        return

    retrieverNames = list(summary.keys())
    ndcgLine = "| nDCG@10 |"
    recallLine = "| Recall@10 |"
    latLine = "| Latency (ms) |"
    for rn in retrieverNames:
        ndcg = summary.get(rn, {}).get("nDCG@10", 0.0)
        rec = summary.get(rn, {}).get("recall@10", 0.0)
        lat = summary.get(rn, {}).get("retrievalLatencyMs", 0.0)
        ndcgLine += f" {ndcg:.4f} |"
        recallLine += f" {rec:.4f} |"
        latLine += f" {lat:.2f} |"

    bm25CI = ""
    for bd in bootstrapData:
        if bd["retriever"] == "bm25":
            bm25CI = f"BM25 nDCG@10 95% CI: [{bd['ci95_lower']:.4f}, {bd['ci95_upper']:.4f}]"
            break

    header = (
        "<!-- RESULTS:START -->\n"
        "Results below are automatically generated from the latest full run.\n"
        "NOTE: Running `make smoke` or `python scripts/reproduce.py --smoke` will NOT overwrite this block.\n\n"
        f"- Timestamp: {metadata.get('timestamp', 'unknown')}\n"
        f"- Config hash: {metadata.get('configHash', 'unknown')}\n"
        f"- Run ID: {metadata.get('runId', 'N/A')}\n\n"
        f"| Metric | {' | '.join(_displayName(rn) for rn in retrieverNames)} |\n"
        f"|{'-' * 10}|{'|'.join('-' * 15 for _ in retrieverNames)}|\n"
        f"{ndcgLine}\n{recallLine}\n{latLine}\n\n"
        f"Bootstrap 95% CI: {bm25CI}\n"
        "<!-- RESULTS:END -->"
    )

    with open(targetPath) as f:
        content = f.read()

    if "<!-- RESULTS:START -->" in content and "<!-- RESULTS:END -->" in content:
        start = content.index("<!-- RESULTS:START -->")
        end = content.index("<!-- RESULTS:END -->") + len("<!-- RESULTS:END -->")
        newContent = content[:start] + header + content[end:]
    else:
        newContent = content + "\n\n## Verified Results\n\n" + header + "\n"

    _atomicWriteText(str(targetPath), newContent)
    logger.info("Updated README with verified results")
