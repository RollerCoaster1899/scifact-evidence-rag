# SciFact Evidence Retrieval Benchmark for Scientific RAG

A CPU-only, reproducible benchmark of the evidence retrieval layer for
scientific Retrieval-Augmented Generation (RAG) using the BEIR SciFact archive.
Evaluates four retrieval strategies: no retrieval (baseline), BM25, LSA, and
hybrid reciprocal-rank fusion.

**This benchmark evaluates retrieval only, not generated answer quality.**
It answers: how well do different methods surface relevant scientific documents
for a given claim?

## Key Results

<!-- RESULTS:START -->
Results below are automatically generated from the latest full run.
NOTE: Running `make smoke` or `python scripts/reproduce.py --smoke` will NOT overwrite this block.

- Timestamp: 2026-07-15T01:11:36.845306+00:00
- Config hash: 52bb103ae4994ad9
- Run ID: d1405b618d10

| Metric | No Retrieval | BM25 | LSA | Hybrid RRF |
|----------|---------------|---------------|---------------|---------------|
| nDCG@10 | 0.0000 | 0.6479 | 0.2579 | 0.4981 |
| Recall@10 | 0.0000 | 0.7714 | 0.3861 | 0.7328 |
| Latency (ms) | 0.00 | 11.22 | 7.94 | 23.77 |

Bootstrap 95% CI: BM25 nDCG@10 95% CI: [0.6015, 0.6909]
<!-- RESULTS:END -->

BM25 was the strongest method in this run. The semantic and hybrid methods did
not improve retrieval quality on this corpus. Run `make reproduce` to regenerate
the table from the machine-readable metrics.

## Why This Project Matters

RAG systems depend critically on the retrieval layer. If relevant documents
are not surfaced, the generator cannot produce grounded answers. This benchmark
isolates retrieval performance from generation quality, enabling researchers to
understand and improve the retrieval component independently.

## Project Architecture

```text
raw data (SciFact.zip) --> validate --> index corpus --> retrieve per query
                                                          |
                                                    compute metrics
                                                          |
                                              generate report + figures
```

## Repository Structure

```text
scifact-evidence-rag/
├── configs/             # YAML configuration files
├── data/                # Raw, interim, processed data (see data/README.md)
├── docs/                # Methodology, data card, model card, limitations
├── reports/             # Generated artifacts (metrics, tables, figures)
├── scripts/             # download_data.py, reproduce.py
├── src/scifact_rag/     # Python package (config, data, retrieval, metrics, pipeline, reporting, cli)
├── tests/               # Unit and integration tests
├── .github/workflows/   # CI configuration
├── Makefile             # Build, test, and reproduce commands
├── pyproject.toml       # Dependencies and tool configuration
└── README.md            # This file
```

## Dataset

**BEIR SciFact** (Thakur et al., 2021): 5,183 scientific abstracts (corpus),
1,109 claims (queries), train/test qrels (339 test judgments). Claims and
evidence annotations are CC BY 4.0 (from SciFact, Wadden et al. 2020);
corpus is ODC-By 1.0 (from S2ORC, Lo et al. 2020).

Download: `uv run python scripts/download_data.py`

## Methodology

Four retrieval methods:

1. **no_retrieval**: Empty results (floor baseline)
2. **BM25** (k1=1.5, b=0.75): Classical lexical retrieval
3. **LSA** (128-dim): TF-IDF + TruncatedSVD semantic retrieval
4. **Hybrid RRF** (k=60): Reciprocal-rank fusion of BM25 and LSA

Metrics: nDCG@10 (primary), recall@5/10, precision@5/10, MRR@10, MAP@10,
hit rate@5, context evidence coverage@5, citation precision@5, context
characters, retrieval latency. Bootstrap 95% CIs and paired comparisons.

## Installation

Requires Python >= 3.11 and `uv`.

```bash
# Clone the repository
git clone <repository-url>
cd scifact-evidence-rag

# Install runtime and quality-check dependencies
uv sync --extra dev

# Or with pip
pip install -e .
```

## Reproduce the Results

```bash
# Smoke test (fast, 10 queries, ~50 corpus docs)
make smoke

# Full evaluation (300 test queries, full corpus)
make reproduce

# Or directly:
uv run python scripts/reproduce.py         # full
uv run python scripts/reproduce.py --smoke # smoke
```

The full reproduction command atomically refreshes the generated results block
in this README. Smoke runs write only under `reports/smoke/` and do not modify it.

## Tests and Quality Checks

```bash
# Run all tests
make test

# Lint and format check
make lint
make format-check

# Type, security, and branch-coverage checks
make quality
make coverage

# Format code
make format
```

## Results

See `reports/final_report.md` for the complete evaluation. Key artifacts:

- `reports/metrics/metrics.json` -- All computed metrics
- `reports/metrics/run_metadata.json` -- Environment, runtime, and configuration
- `reports/metrics/sensitivity.json` -- Multi-seed and dimension diagnostics
- `reports/tables/results.csv` -- Metric table
- `reports/tables/sensitivity.csv` -- Sensitivity results
- `reports/tables/failure_examples.csv` -- Claim-level retrieval failures
- `reports/figures/ndcg_comparison.png` -- nDCG@10 bar chart with 95% CIs
- `reports/figures/latency_comparison.png` -- Latency bar chart

## Error Analysis

BM25 found no judged evidence in its top five documents for 26.33% of evaluation
queries. The tracked failure table provides representative query and title-level
examples without redistributing abstract text. Most secondary metrics use binary
relevance, as do the source archive's qrels used by nDCG.

See `docs/limitations.md` for detailed analysis.

## Deployment or Usage

```bash
# CLI usage
python -m scifact_rag.cli --help
scifact-rag --smoke
```

## Limitations

- Retrieval-only: does not evaluate answer generation
- Fixed 5k-document corpus, biomedical domain only
- No learned retrieval or dense passage methods
- LSA limited to 128 dimensions
- English-only, publication bias in source corpus

See `docs/limitations.md` for full details.

## License

Code in this repository is licensed under the MIT License. See `LICENSE`.
The BEIR SciFact dataset has its own licenses (CC BY 4.0, ODC-By 1.0).
