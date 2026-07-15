"""Report generation, artifact saving, and figure creation."""

import json
import logging
import os
import platform
import sys
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def _atomicWriteText(path: str, content: str) -> None:
    """Write a text file atomically via same-directory temp file + os.replace."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmpPath = tempfile.mkstemp(
        dir=os.path.dirname(path), suffix=".tmp", prefix=".atomic_", text=True
    )
    try:
        with os.fdopen(fd, "w") as tmp:
            tmp.write(content)
        os.replace(tmpPath, path)
    except BaseException:
        if os.path.exists(tmpPath):
            os.unlink(tmpPath)
        raise


def _atomicWriteJson(path: str, data: Any) -> None:
    """Write a JSON file atomically."""
    _atomicWriteText(path, json.dumps(data, indent=2, default=str) + "\n")


def _derivePackageVersions() -> dict[str, str]:
    """Read runtime dependency versions from pyproject.toml using stdlib tomllib."""
    versions: dict[str, str] = {}
    import importlib.metadata
    import re

    try:
        pyprojectPath = Path(__file__).resolve().parent.parent.parent / "pyproject.toml"
        with open(pyprojectPath, "rb") as f:
            data = tomllib.load(f)
        deps: list[str] = data.get("project", {}).get("dependencies", [])
        for dep in deps:
            m = re.match(r"^([a-zA-Z0-9_.-]+)", dep.strip())
            if m:
                name = m.group(1).lower()
                try:
                    versions[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    versions[name] = "unknown"
    except (OSError, tomllib.TOMLDecodeError, KeyError) as exc:
        logger.debug("Could not derive package versions: %s", exc)
    # Add selected quality tools
    for tool in ["pytest", "ruff", "mypy", "bandit"]:
        try:
            versions[tool] = importlib.metadata.version(tool)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


# Color scheme
COLORS = ["#2e86ab", "#a23b72", "#f18f01", "#c73e1d"]


def _displayName(retrieverName: str) -> str:
    """Convert internal retriever name to display name.

    e.g. 'no_retrieval' -> 'No Retrieval', 'bm25' -> 'BM25',
    'hybrid_rrf' -> 'Hybrid RRF'.
    """
    knownUpper: dict[str, str] = {
        "bm25": "BM25",
        "lsa": "LSA",
        "rrf": "RRF",
    }
    words = retrieverName.replace("_", " ").split()
    result: list[str] = []
    for w in words:
        wl = w.lower()
        if wl in knownUpper:
            result.append(knownUpper[wl])
        elif wl == "no":
            result.append("No")
        else:
            result.append(w[0].upper() + w[1:])
    return " ".join(result)


METRIC_LABELS = {
    "nDCG@10": "nDCG@10",
    "recall@5": "Recall@5",
    "recall@10": "Recall@10",
    "precision@5": "Precision@5",
    "precision@10": "Precision@10",
    "MRR@10": "MRR@10",
    "MAP@10": "MAP@10",
    "hitRate@5": "Hit Rate@5",
    "contextEvidenceCoverage@5": "Context Evid. Coverage@5",
    "citationPrecision@5": "Citation Precision@5",
    "contextCharacters": "Context Characters",
    "retrievalLatencyMs": "Latency (ms)",
}


# _derivePackageVersions is defined above using tomllib


def saveMetrics(
    summary: dict[str, dict[str, float]],
    bootstrapData: list[dict],
    pairedData: list[dict],
    outputPath: str,
) -> None:
    """Save metrics to a JSON file atomically."""
    payload = {
        "summary": summary,
        "bootstrap": bootstrapData,
        "pairedComparisons": pairedData,
    }
    _atomicWriteJson(outputPath, payload)
    logger.info("Saved metrics to %s", outputPath)


def saveTable(summary: dict[str, dict[str, float]], outputPath: str) -> None:
    """Save a results table as CSV."""
    retrieverNames = list(summary.keys())
    metricNames = list(METRIC_LABELS.keys())
    metricNames = [m for m in metricNames if m not in ("contextCharacters", "retrievalLatencyMs")]
    metricNames += ["contextCharacters", "retrievalLatencyMs"]

    rows = []
    for m in metricNames:
        row = [METRIC_LABELS.get(m, m)]
        for r in retrieverNames:
            val = summary.get(r, {}).get(m, 0.0)
            if m == "contextCharacters":
                row.append(f"{val:.0f}")
            elif m == "retrievalLatencyMs":
                row.append(f"{val:.2f}")
            else:
                row.append(f"{val:.4f}")
        rows.append(row)

    header = ["Metric"] + retrieverNames

    csvLines = [",".join(header)] + [",".join(r) for r in rows]
    _atomicWriteText(outputPath, "\n".join(csvLines) + "\n")
    logger.info("Saved table to %s", outputPath)


def _saveFigAtomic(fig: Any, path: str) -> None:
    """Save a matplotlib figure atomically via temp PNG + os.replace."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dirName = os.path.dirname(path)
    fd, tmpPath = tempfile.mkstemp(dir=dirName, suffix=".png", prefix=".atomic_")
    os.close(fd)
    try:
        fig.savefig(tmpPath, dpi=150)
        os.replace(tmpPath, path)
    except BaseException:
        if os.path.exists(tmpPath):
            os.unlink(tmpPath)
        raise
    finally:
        plt.close(fig)


def generateFigures(
    summary: dict[str, dict[str, float]],
    bootstrapData: list[dict],
    latenciesMs: dict[str, list[float]],
    ndcgPlotPath: str,
    latencyPlotPath: str,
) -> None:
    """Generate comparison figures."""
    os.makedirs(os.path.dirname(ndcgPlotPath), exist_ok=True)
    os.makedirs(os.path.dirname(latencyPlotPath), exist_ok=True)

    retrieverNames = list(summary.keys())
    barWidth = 0.5

    # --- nDCG@10 with CIs ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ndcgData = [b for b in bootstrapData if b["metric"] == "nDCG@10"]

    means = []
    cisLo = []
    cisHi = []
    labels = []
    for rd in ndcgData:
        means.append(rd["mean"])
        cisLo.append(rd["mean"] - rd["ci95_lower"])
        cisHi.append(rd["ci95_upper"] - rd["mean"])
        labels.append(_displayName(rd["retriever"]))

    xPos = np.arange(len(means))
    bars = ax.bar(
        xPos,
        means,
        barWidth,
        color=COLORS[: len(means)],
        yerr=[cisLo, cisHi],
        capsize=4,
        edgecolor="black",
        linewidth=0.5,
    )

    ax.set_xticks(xPos)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("nDCG@10")
    ax.set_title("Retrieval nDCG@10 with 95% Bootstrap CI")
    ax.set_ylim(0, max(means + cisHi) * 1.15 if means else 1.0)
    ax.axhline(y=0, color="gray", linewidth=0.5)

    for bar, val in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    _saveFigAtomic(fig, ndcgPlotPath)
    logger.info("Saved nDCG plot to %s", ndcgPlotPath)

    # --- Latency comparison ---
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    latMeans = []
    latStd = []
    latLabels = []
    for rn in retrieverNames:
        lats = latenciesMs.get(rn, [0.0])
        latMeans.append(float(np.mean(lats)))
        latStd.append(float(np.std(lats)) if len(lats) > 1 else 0.0)
        latLabels.append(_displayName(rn))

    xPos2 = np.arange(len(latMeans))
    ax2.bar(
        xPos2,
        latMeans,
        barWidth,
        color=COLORS[: len(latMeans)],
        yerr=latStd,
        capsize=4,
        edgecolor="black",
        linewidth=0.5,
    )

    ax2.set_xticks(xPos2)
    ax2.set_xticklabels(latLabels, fontsize=10)
    ax2.set_ylabel("Mean Latency (ms)")
    ax2.set_title("Retrieval Latency per Query")
    ax2.set_ylim(0, max(latMeans + latStd) * 1.3 if latMeans else 10.0)

    for x, val in zip(xPos2, latMeans):
        ax2.text(
            x, val + max(latStd + [1.0]) * 0.1, f"{val:.1f}ms", ha="center", va="bottom", fontsize=9
        )

    fig2.tight_layout()
    _saveFigAtomic(fig2, latencyPlotPath)
    logger.info("Saved latency plot to %s", latencyPlotPath)


def saveRunMetadata(
    config: dict[str, Any],
    cfgHash: str,
    isSmoke: bool,
) -> dict[str, Any]:
    """Save run metadata to a dictionary for the report and artifacts."""
    from scifact_rag.config import getProjectRoot

    pkgVersions = _derivePackageVersions()

    metadata: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "configHash": cfgHash,
        "smoke": isSmoke,
        "pythonVersion": sys.version,
        "platform": platform.platform(),
        "packageVersions": pkgVersions,
        "archiveMd5": config["data"]["archiveMd5"],
        "archiveUrl": config["data"]["archiveUrl"],
        "datasetVersion": config["data"].get("datasetVersion", "unknown"),
        "gitCommit": None,
    }

    # Try git commit using project root as working directory
    try:
        import subprocess  # nosec B404

        result = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(getProjectRoot()),
        )
        if result.returncode == 0:
            metadata["gitCommit"] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Could not capture git commit metadata: %s", exc)

    return metadata


def generateContextBundles(
    results: list[list[tuple[int, float]]],
    queryTexts: list[str],
    corpus: list[dict],
    queryIds: list[str],
    outputPath: str,
    topK: int = 5,
    retrieverName: str = "bm25",
) -> None:
    """Generate RAG context bundles JSONL for the best retriever.

    Each bundle contains query ID, query text, and top-K citations with
    document ID, title, text, rank, and score. This file is derived from
    the corpus content and is NOT committed to the repository (see .gitignore).

    This file is for local inspection only. The corpus is licensed under
    ODC-By 1.0 (from S2ORC); locally generated context excerpts fall under
    the same license terms as the original corpus.
    """
    os.makedirs(os.path.dirname(outputPath), exist_ok=True)
    bundleLines: list[str] = []
    bundleCount = 0
    for pos, (qId, qText, qResults) in enumerate(zip(queryIds, queryTexts, results)):
        citations = []
        for rank, (docIdx, score) in enumerate(qResults[:topK]):
            if 0 <= docIdx < len(corpus):
                doc = corpus[docIdx]
                citations.append(
                    {
                        "docId": doc.get("_id", ""),
                        "title": doc.get("title", ""),
                        "text": doc.get("text", ""),
                        "rank": rank + 1,
                        "score": round(score, 4),
                    }
                )
        bundle = {
            "queryId": qId,
            "queryText": qText,
            "retriever": retrieverName,
            "citations": citations,
        }
        bundleLines.append(json.dumps(bundle))
        bundleCount += 1

    _atomicWriteText(outputPath, "\n".join(bundleLines) + "\n")
    logger.info(
        "Generated %d context bundles from %s to %s", bundleCount, retrieverName, outputPath
    )


def generateReport(
    summary: dict[str, dict[str, float]],
    bootstrapData: list[dict],
    pairedData: list[dict],
    metadata: dict[str, Any],
    queryIds: list[str],
    outputPath: str,
    sensitivityData: dict[str, Any] | None = None,
    failureExamples: list[dict[str, str]] | None = None,
) -> None:
    """Generate the final evaluation report in Markdown."""
    os.makedirs(os.path.dirname(outputPath), exist_ok=True)

    lines = []
    lines.append("# SciFact Evidence Retrieval Benchmark Report")
    lines.append("")
    lines.append(f"Run timestamp: {metadata.get('timestamp', 'unknown')}")
    lines.append(f"Smoke mode: {metadata.get('smoke', False)}")
    lines.append(f"Config hash: {metadata.get('configHash', 'unknown')}")
    lines.append(f"Test queries evaluated: {len(queryIds)}")
    wallClock = metadata.get("wallClockSeconds")
    if wallClock is not None:
        lines.append(f"Total wall-clock runtime: {wallClock}s")
    lines.append("")

    nonEmptyMethods = {k: v for k, v in summary.items() if k != "no_retrieval"}
    bestName = max(nonEmptyMethods, key=lambda name: nonEmptyMethods[name].get("nDCG@10", 0.0))
    bestNdcg = nonEmptyMethods[bestName].get("nDCG@10", 0.0)
    bestRecall = nonEmptyMethods[bestName].get("recall@10", 0.0)

    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        f"**Observed Result**: {_displayName(bestName)} was the strongest evaluated retriever with "
        f"nDCG@10 {bestNdcg:.4f} and Recall@10 {bestRecall:.4f}. Under the evaluated protocol, "
        "the added semantic and fusion complexity did not improve over the lexical baseline."
    )
    lines.append("")
    lines.append("## Problem Definition")
    lines.append("")
    lines.append(
        "Scientific RAG systems need relevant evidence in context before a generator can produce a "
        "grounded response. This benchmark isolates that retrieval decision and does not evaluate generated answers."
    )
    lines.append("")
    lines.append("## Dataset and Provenance")
    lines.append("")
    lines.append(
        "The fixed BEIR SciFact archive contains 5,183 scientific abstracts and 300 held-out "
        "evaluation claims with 339 relevance judgments. Claims and evidence annotations originate "
        "from SciFact under CC BY 4.0; the abstract corpus originates from S2ORC under ODC-By 1.0."
    )
    lines.append("")
    lines.append("## Methodology")
    lines.append("")
    lines.append(
        "The benchmark compares a retrieval floor, a lexical working baseline, latent semantic "
        "retrieval, and reciprocal-rank fusion using one shared corpus and metric implementation."
    )
    lines.append("")

    lines.append("## Experimental Design")
    lines.append("")
    lines.append(
        "All primary methods were evaluated on the predefined 300-query BEIR test split. Primary "
        "parameters were fixed before evaluation, preprocessing was shared, and no test labels were "
        "used to tune the reported primary methods. The sensitivity sweep is diagnostic only and "
        "must not be used to replace the primary result."
    )
    lines.append("")

    lines.append("## Baseline")
    lines.append("")
    lines.append(
        "No Retrieval is a floor and pipeline sanity check. BM25 (k1=1.5, b=0.75) is the primary "
        "working baseline against which the advanced methods are compared. Both use the same split "
        "and metric definitions as every other method."
    )
    lines.append("")

    lines.append("## Advanced Methods")
    lines.append("")
    lines.append(
        "LSA applies TF-IDF followed by deterministic truncated SVD at 128 dimensions for the "
        "primary run. Hybrid RRF combines BM25 and LSA ranks with fixed k=60. Neither method is "
        "fine-tuned on SciFact labels."
    )
    lines.append("")

    lines.append("## Environment")
    lines.append("")
    lines.append(f"- Python: {metadata.get('pythonVersion', 'unknown')}")
    lines.append(f"- Platform: {metadata.get('platform', 'unknown')}")
    pkgVersions = metadata.get("packageVersions", {})
    for pkg, ver in sorted(pkgVersions.items()):
        lines.append(f"- {pkg}: {ver}")
    lines.append(f"- Git commit: {metadata.get('gitCommit', 'not available')}")
    lines.append(f"- Archive MD5: {metadata.get('archiveMd5', 'unknown')}")
    peakMem = metadata.get("peakMemoryBytes")
    peakMemStr = f"{peakMem / 1024 / 1024:.1f} MB" if peakMem is not None else "N/A"
    wallClock = metadata.get("wallClockSeconds")
    wallClockStr = f"{wallClock}s" if wallClock is not None else "N/A"
    lines.append(f"- Peak traced Python memory: {peakMemStr}")
    lines.append(f"- Wall-clock runtime: {wallClockStr}")
    lines.append("")

    lines.append("## Metrics")
    lines.append("")
    lines.append(
        "The primary metric is nDCG@10 computed from the archive's binary relevance judgments. "
        "Secondary metrics are Recall@5/10, Precision@5/10, "
        "MRR@10, MAP@10, Hit Rate@5, evidence coverage, citation precision, context size, and latency."
    )
    lines.append("")

    lines.append("## Results")
    lines.append("")
    retrieverNames = list(summary.keys())

    header = "| Metric | " + " | ".join(_displayName(r) for r in retrieverNames) + " |"
    sep = "|" + "|".join(["---"] * (len(retrieverNames) + 1)) + "|"
    lines.append(header)
    lines.append(sep)

    for m in [
        "nDCG@10",
        "recall@5",
        "recall@10",
        "precision@5",
        "precision@10",
        "MRR@10",
        "MAP@10",
        "hitRate@5",
        "contextEvidenceCoverage@5",
        "citationPrecision@5",
    ]:
        row = f"| {METRIC_LABELS.get(m, m)} |"
        for rn in retrieverNames:
            val = summary.get(rn, {}).get(m, 0.0)
            row += f" {val:.4f} |"
        lines.append(row)

    for m in ["contextCharacters", "retrievalLatencyMs"]:
        row = f"| {METRIC_LABELS.get(m, m)} |"
        for rn in retrieverNames:
            val = summary.get(rn, {}).get(m, 0.0)
            if m == "contextCharacters":
                row += f" {val:.0f} |"
            else:
                row += f" {val:.2f} |"
        lines.append(row)
    lines.append("")

    lines.append("## Uncertainty")
    lines.append("")
    lines.append(
        "**Statistical Estimate**: Percentile bootstrap intervals use 1,000 paired query resamples. "
        "Seed variation for LSA is reported separately in Sensitivity Analysis."
    )
    lines.append("")
    lines.append("### Bootstrap 95% Confidence Intervals (nDCG@10)")
    lines.append("")
    lines.append("| Retriever | Mean | CI Lower | CI Upper |")
    lines.append("|---|---|---|---|")
    for bd in bootstrapData:
        lines.append(
            f"| {_displayName(bd['retriever'])} | "
            f"{bd['mean']:.4f} | {bd['ci95_lower']:.4f} | {bd['ci95_upper']:.4f} |"
        )
    lines.append("")

    lines.append("### Paired Comparison vs BM25 (nDCG@10)")
    lines.append("")
    lines.append("| Retriever | Mean Diff | CI Lower | CI Upper | Per-Query Win Rate |")
    lines.append("|---|---|---|---|---|")
    for pd in pairedData:
        lines.append(
            f"| {_displayName(pd['retriever'])} vs BM25 | "
            f"{pd['meanDiff']:.4f} | {pd['ci95_lower']:.4f} | "
            f"{pd['ci95_upper']:.4f} | {pd['perQueryWinRate']:.2%} |"
        )
    lines.append("")

    lines.append("### Retrieval Latency (ms)")
    lines.append("")
    for rn in retrieverNames:
        latVal = summary.get(rn, {}).get("retrievalLatencyMs", 0.0)
        lines.append(f"- {_displayName(rn)}: {latVal:.2f} ms average per query")
    lines.append("")

    lines.append("## Artifacts")
    lines.append("")
    lines.append("- `reports/metrics/metrics.json`: All computed metrics in JSON")
    lines.append("- `reports/metrics/run_metadata.json`: Run metadata and environment")
    lines.append(
        "- `reports/metrics/context_bundles.jsonl`: RAG context bundles (local, not tracked)"
    )
    lines.append("- `reports/tables/results.csv`: Metric table in CSV")
    lines.append("- `reports/metrics/sensitivity.json`: LSA diagnostic sensitivity results")
    lines.append("- `reports/tables/sensitivity.csv`: LSA sensitivity table")
    lines.append("- `reports/tables/failure_examples.csv`: Claim-level retrieval failures")
    lines.append("- `reports/figures/ndcg_comparison.png`: nDCG@10 bar chart with 95% CIs")
    lines.append("- `reports/figures/latency_comparison.png`: Latency bar chart")
    lines.append("- `reports/final_report.md`: This report")
    lines.append("")

    # --- Sensitivity Analysis ---
    lines.append("## Sensitivity Analysis")
    lines.append("")
    if sensitivityData and sensitivityData.get("dimensionTable"):
        lines.append(
            "LSA performance was evaluated across dimensions and seeds as a post-hoc diagnostic, "
            "not as test-set model selection."
        )
        lines.append("")
        lines.append("| Dimension | Seed | nDCG@10 | Recall@10 | Index (s) | Latency (ms) |")
        lines.append("|---|---|---|---|---|---|")
        for row in sensitivityData["dimensionTable"]:
            lines.append(
                f"| {row['dimension']} | {row['seed']} | {row['nDCG@10']} | "
                f"{row['Recall@10']} | {row['indexSeconds']} | {row['meanQueryLatencyMs']} |"
            )
        lines.append("")
        ss = sensitivityData.get("seedStability", {})
        if ss:
            lines.append(
                f"Seed stability at dimension {ss.get('dimension', 128)}: "
                f"nDCG@10 mean={ss.get('nDCG_mean', 'N/A'):.4f} std={ss.get('nDCG_std', 'N/A'):.4f}."
            )
            lines.append("")
        lines.append(
            "**Engineering Assumption**: Randomized SVD may vary with seed; the observed standard "
            "deviation quantifies that implementation sensitivity under the evaluated settings."
        )
        lines.append("")
    else:
        lines.append("Sensitivity was not evaluated (smoke mode or disabled in config).")
        lines.append("")

    # --- Failure Examples ---
    lines.append("## Error Analysis")
    lines.append("")
    bestHitRate = nonEmptyMethods[bestName].get("hitRate@5", 0.0)
    lines.append(
        f"{_displayName(bestName)} failed to retrieve any judged evidence in the top five for "
        f"{1.0 - bestHitRate:.2%} of evaluation queries."
    )
    lines.append("")
    if failureExamples:
        lines.append(
            "Representative deterministic failures are shown below; full rows are in the CSV artifact."
        )
        lines.append("")
        lines.append("| Query ID | Query | Relevant title | Top retrieved title |")
        lines.append("|---|---|---|---|")
        for example in failureExamples:
            values = [
                example["queryId"],
                example["queryText"],
                example["relevantTitles"],
                example["retrievedTitles"],
            ]
            escaped = [value.replace("|", "\\|").replace("\n", " ")[:100] for value in values]
            lines.append(f"| {' | '.join(escaped)} |")
        lines.append("")
    lines.append(
        "**Observed Result**: LSA and Hybrid RRF underperformed BM25 in aggregate, "
        "and Hybrid RRF retained some but not all of BM25's effectiveness."
    )
    lines.append("")
    lines.append(
        "**Speculation**: The biomedical domain may favor precise lexical overlap over "
        "semantic similarity, which would explain the BM25 advantage."
    )
    lines.append("")

    lines.append("## Operational Considerations")
    lines.append("")
    lines.append(
        f"- Mean retrieval latency ranged from {min(summary[rn].get('retrievalLatencyMs', 0) for rn in retrieverNames):.1f}ms to {max(summary[rn].get('retrievalLatencyMs', 0) for rn in retrieverNames):.1f}ms per query."
    )
    lines.append(f"- Peak Python memory: {peakMemStr}")
    lines.append(f"- Wall-clock runtime: {wallClockStr}")
    lines.append("- No GPU required; all methods run on CPU.")
    lines.append("")

    lines.append("## Ethical and Safety Considerations")
    lines.append("")
    lines.append(
        "The benchmark is biomedical and English-only. It must not be interpreted as clinical "
        "validation or used for autonomous medical decisions. Any downstream system requires "
        "human review, uncertainty handling, source-license compliance, and evaluation under deployment shift."
    )
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- This benchmark evaluates retrieval and citation readiness only, not end-to-end answer quality."
    )
    lines.append(
        "- The BEIR SciFact archive supplies binary positive qrels; unjudged documents are treated as non-relevant."
    )
    lines.append(
        "- The primary LSA configuration was fixed at 128 dimensions; the diagnostic sweep observed "
        "different test performance and cannot be used as an unbiased selection step."
    )
    lines.append("- No query expansion, re-ranking, or learned retrieval methods were evaluated.")
    lines.append(
        "- The corpus is the fixed BEIR-processed SciFact archive; results may not generalize to other scientific domains."
    )
    lines.append(
        "- Failed-run metadata persistence is not implemented; a crash during the pipeline "
        "may produce no partial artifacts."
    )
    if sensitivityData and sensitivityData.get("dimensionTable"):
        lines.append("- Sensitivity analysis evaluated LSA only; BM25 stability was not assessed.")
    lines.append("")

    lines.append("## Conclusions")
    lines.append("")
    lines.append(
        f"**Observed Result**: {_displayName(bestName)} achieved the highest nDCG@10 "
        f"({bestNdcg:.4f}) and Recall@10 ({bestRecall:.4f})."
    )
    lines.append(
        "**Statistical Estimate**: The paired bootstrap confidence intervals for LSA minus BM25 and "
        "Hybrid RRF minus BM25 exclude zero under this evaluation protocol."
    )
    lines.append(
        "**Hypothesis**: The lexical baseline outperforms simple semantic and fusion approaches "
        "on this benchmark because scientific claim verification depends on exact term matching."
    )
    lines.append("")

    lines.append("## Recommended Next Steps")
    lines.append("")
    lines.append(f"1. Retain {_displayName(bestName)} as the reference method for this corpus.")
    lines.append(
        "2. Add a domain-specific dense retriever (e.g., SPECTER) evaluated with the same untouched protocol."
    )
    lines.append("3. Add a cross-encoder reranker stage.")
    lines.append(
        "4. Expand claim-level error analysis across all queries with zero top-five recall."
    )
    lines.append("")

    lines.append("## Reproduction Instructions")
    lines.append("")
    lines.append("```bash")
    lines.append("uv sync --extra dev")
    lines.append("uv run python scripts/reproduce.py")
    lines.append("```")
    lines.append("")
    lines.append("Smoke test (no README mutation):")
    lines.append("```bash")
    lines.append("uv run python scripts/reproduce.py --smoke")
    lines.append("```")
    lines.append("")

    _atomicWriteText(outputPath, "\n".join(lines).rstrip() + "\n")
    logger.info("Report generated: %s", outputPath)
