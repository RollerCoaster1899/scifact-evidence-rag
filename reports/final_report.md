# SciFact Evidence Retrieval Benchmark Report

Run timestamp: 2026-07-15T01:11:36.845306+00:00
Smoke mode: False
Config hash: 52bb103ae4994ad9
Test queries evaluated: 300
Total wall-clock runtime: 53.75s

## Executive Summary

**Observed Result**: BM25 was the strongest evaluated retriever with nDCG@10 0.6479 and Recall@10 0.7714. Under the evaluated protocol, the added semantic and fusion complexity did not improve over the lexical baseline.

## Problem Definition

Scientific RAG systems need relevant evidence in context before a generator can produce a grounded response. This benchmark isolates that retrieval decision and does not evaluate generated answers.

## Dataset and Provenance

The fixed BEIR SciFact archive contains 5,183 scientific abstracts and 300 held-out evaluation claims with 339 relevance judgments. Claims and evidence annotations originate from SciFact under CC BY 4.0; the abstract corpus originates from S2ORC under ODC-By 1.0.

## Methodology

The benchmark compares a retrieval floor, a lexical working baseline, latent semantic retrieval, and reciprocal-rank fusion using one shared corpus and metric implementation.

## Experimental Design

All primary methods were evaluated on the predefined 300-query BEIR test split. Primary parameters were fixed before evaluation, preprocessing was shared, and no test labels were used to tune the reported primary methods. The sensitivity sweep is diagnostic only and must not be used to replace the primary result.

## Baseline

No Retrieval is a floor and pipeline sanity check. BM25 (k1=1.5, b=0.75) is the primary working baseline against which the advanced methods are compared. Both use the same split and metric definitions as every other method.

## Advanced Methods

LSA applies TF-IDF followed by deterministic truncated SVD at 128 dimensions for the primary run. Hybrid RRF combines BM25 and LSA ranks with fixed k=60. Neither method is fine-tuned on SciFact labels.

## Environment

- Python: 3.12.6 (main, Sep  9 2024, 22:11:19) [Clang 18.1.8 ]
- Platform: Linux-6.5.6-76060506-generic-x86_64-with-glibc2.35
- bandit: 1.9.4
- matplotlib: 3.11.0
- mypy: 2.3.0
- numpy: 1.26.4
- pytest: 9.1.1
- pyyaml: 6.0.3
- ruff: 0.15.21
- scikit-learn: 1.9.0
- scipy: 1.17.1
- Git commit: None
- Archive MD5: 5f7d1de60b170fc8027bb7898e2efca1
- Peak traced Python memory: 86.7 MB
- Wall-clock runtime: 53.75s

## Metrics

The primary metric is nDCG@10 computed from the archive's binary relevance judgments. Secondary metrics are Recall@5/10, Precision@5/10, MRR@10, MAP@10, Hit Rate@5, evidence coverage, citation precision, context size, and latency.

## Results

| Metric | No Retrieval | BM25 | LSA | Hybrid RRF |
|---|---|---|---|---|
| nDCG@10 | 0.0000 | 0.6479 | 0.2579 | 0.4981 |
| Recall@5 | 0.0000 | 0.7159 | 0.3137 | 0.5655 |
| Recall@10 | 0.0000 | 0.7714 | 0.3861 | 0.7328 |
| Precision@5 | 0.0000 | 0.1547 | 0.0700 | 0.1233 |
| Precision@10 | 0.0000 | 0.0860 | 0.0450 | 0.0813 |
| MRR@10 | 0.0000 | 0.6131 | 0.2236 | 0.4315 |
| MAP@10 | 0.0000 | 0.6028 | 0.2129 | 0.4196 |
| Hit Rate@5 | 0.0000 | 0.7367 | 0.3333 | 0.5933 |
| Context Evid. Coverage@5 | 0.0000 | 0.7159 | 0.3137 | 0.5655 |
| Citation Precision@5 | 0.0000 | 0.1547 | 0.0700 | 0.1233 |
| Context Characters | 0 | 14560 | 14016 | 14355 |
| Latency (ms) | 0.00 | 11.22 | 7.94 | 23.77 |

## Uncertainty

**Statistical Estimate**: Percentile bootstrap intervals use 1,000 paired query resamples. Seed variation for LSA is reported separately in Sensitivity Analysis.

### Bootstrap 95% Confidence Intervals (nDCG@10)

| Retriever | Mean | CI Lower | CI Upper |
|---|---|---|---|
| No Retrieval | 0.0000 | 0.0000 | 0.0000 |
| BM25 | 0.6479 | 0.6015 | 0.6909 |
| LSA | 0.2579 | 0.2186 | 0.2976 |
| Hybrid RRF | 0.4981 | 0.4551 | 0.5363 |

### Paired Comparison vs BM25 (nDCG@10)

| Retriever | Mean Diff | CI Lower | CI Upper | Per-Query Win Rate |
|---|---|---|---|---|
| No Retrieval vs BM25 | -0.6479 | -0.6909 | -0.6015 | 0.00% |
| LSA vs BM25 | -0.3900 | -0.4408 | -0.3419 | 8.67% |
| Hybrid RRF vs BM25 | -0.1498 | -0.1825 | -0.1134 | 10.67% |

### Retrieval Latency (ms)

- No Retrieval: 0.00 ms average per query
- BM25: 11.22 ms average per query
- LSA: 7.94 ms average per query
- Hybrid RRF: 23.77 ms average per query

## Artifacts

- `reports/metrics/metrics.json`: All computed metrics in JSON
- `reports/metrics/run_metadata.json`: Run metadata and environment
- `reports/metrics/context_bundles.jsonl`: RAG context bundles (local, not tracked)
- `reports/tables/results.csv`: Metric table in CSV
- `reports/metrics/sensitivity.json`: LSA diagnostic sensitivity results
- `reports/tables/sensitivity.csv`: LSA sensitivity table
- `reports/tables/failure_examples.csv`: Claim-level retrieval failures
- `reports/figures/ndcg_comparison.png`: nDCG@10 bar chart with 95% CIs
- `reports/figures/latency_comparison.png`: Latency bar chart
- `reports/final_report.md`: This report

## Sensitivity Analysis

LSA performance was evaluated across dimensions and seeds as a post-hoc diagnostic, not as test-set model selection.

| Dimension | Seed | nDCG@10 | Recall@10 | Index (s) | Latency (ms) |
|---|---|---|---|---|---|
| 64 | 42 | 0.20745 | 0.325 | 3.688 | 6.11 |
| 128 | 42 | 0.25795 | 0.38606 | 3.332 | 7.58 |
| 256 | 42 | 0.32171 | 0.46211 | 4.287 | 10.77 |
| 128 | 43 | 0.25824 | 0.39772 | 3.316 | 7.0 |
| 128 | 44 | 0.2544 | 0.38222 | 2.967 | 8.38 |

Seed stability at dimension 128: nDCG@10 mean=0.2569 std=0.0021.

**Engineering Assumption**: Randomized SVD may vary with seed; the observed standard deviation quantifies that implementation sensitivity under the evaluated settings.

## Error Analysis

BM25 failed to retrieve any judged evidence in the top five for 26.33% of evaluation queries.

Representative deterministic failures are shown below; full rows are in the CSV artifact.

| Query ID | Query | Relevant title | Top retrieved title |
|---|---|---|---|
| 1 | 0-dimensional biomaterials show inductive properties. | New opportunities: the use of nanotechnologies to manipulate and track stem cell | Periosteal bone formation--a neglected determinant of bone strength.; Large deformation of red blood |
| 1041 | Replacement of histone H2A with H2A.Z slows gene activation in yeasts by stabilizing +1 nucleosomes. | Nucleosome stability mediated by histone variants H3.3 and H2A.Z.; Genome-Wide Dynamics of Htz1, a H | Stepwise Histone Replacement by SWR1 Requires Dual Activation with Histone H2A.Z; Crystal structure  |
| 1049 | Ribosomopathies have a low degree of cell and tissue specific pathology. | Ribosome-Mediated Specificity in Hox mRNA Translation and Vertebrate Tissue Patt | Growth control and ribosomopathies.; Review article; Innate lymphoid cells: emerging insights in dev |
| 1088 | Silencing of Bcl2 is important for the maintenance and progression of tumors. | Antiapoptotic BCL-2 is required for maintenance of a model leukemia. | Suppression of intestinal neoplasia by deletion of Dnmt3b; Reactive oxygen species, DNA damage, and  |
| 1099 | Statins decrease blood cholesterol. | A Century of Cholesterol and Coronaries: From Plaques to Genes to Statins | Pleiotropic effects of statins.; Statin use and risk of gallstone disease followed by cholecystectom |

**Observed Result**: LSA and Hybrid RRF underperformed BM25 in aggregate, and Hybrid RRF retained some but not all of BM25's effectiveness.

**Speculation**: The biomedical domain may favor precise lexical overlap over semantic similarity, which would explain the BM25 advantage.

## Operational Considerations

- Mean retrieval latency ranged from 0.0ms to 23.8ms per query.
- Peak Python memory: 86.7 MB
- Wall-clock runtime: 53.75s
- No GPU required; all methods run on CPU.

## Ethical and Safety Considerations

The benchmark is biomedical and English-only. It must not be interpreted as clinical validation or used for autonomous medical decisions. Any downstream system requires human review, uncertainty handling, source-license compliance, and evaluation under deployment shift.

## Limitations

- This benchmark evaluates retrieval and citation readiness only, not end-to-end answer quality.
- The BEIR SciFact archive supplies binary positive qrels; unjudged documents are treated as non-relevant.
- The primary LSA configuration was fixed at 128 dimensions; the diagnostic sweep observed different test performance and cannot be used as an unbiased selection step.
- No query expansion, re-ranking, or learned retrieval methods were evaluated.
- The corpus is the fixed BEIR-processed SciFact archive; results may not generalize to other scientific domains.
- Failed-run metadata persistence is not implemented; a crash during the pipeline may produce no partial artifacts.
- Sensitivity analysis evaluated LSA only; BM25 stability was not assessed.

## Conclusions

**Observed Result**: BM25 achieved the highest nDCG@10 (0.6479) and Recall@10 (0.7714).
**Statistical Estimate**: The paired bootstrap confidence intervals for LSA minus BM25 and Hybrid RRF minus BM25 exclude zero under this evaluation protocol.
**Hypothesis**: The lexical baseline outperforms simple semantic and fusion approaches on this benchmark because scientific claim verification depends on exact term matching.

## Recommended Next Steps

1. Retain BM25 as the reference method for this corpus.
2. Add a domain-specific dense retriever (e.g., SPECTER) evaluated with the same untouched protocol.
3. Add a cross-encoder reranker stage.
4. Expand claim-level error analysis across all queries with zero top-five recall.

## Reproduction Instructions

```bash
uv sync --extra dev
uv run python scripts/reproduce.py
```

Smoke test (no README mutation):
```bash
uv run python scripts/reproduce.py --smoke
```
