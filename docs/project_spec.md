# Project Specification: scifact-evidence-rag

## Project Title

SciFact Evidence Retrieval Benchmark for Scientific RAG

## Problem Statement

Retrieval-Augmented Generation (RAG) systems for scientific claim verification
depend critically on the retrieval layer providing relevant evidence documents.
Current benchmarks often evaluate end-to-end answer quality, conflating retrieval
failures with generation failures. This project isolates and benchmarks the
evidence retrieval layer using the fixed BEIR SciFact archive, measuring how
well different retrieval methods surface relevant scientific documents given a
scientific claim.

## Target User or Stakeholder

Researchers and practitioners building scientific RAG systems who need to
understand retrieval-layer performance independently of generator quality.

## Primary Output

A repeatable benchmark that reports nDCG@10, recall, precision, MRR, MAP,
hit rate, context evidence coverage, citation precision, context character
counts, and retrieval latency for each of four retrieval strategies:
no retrieval (baseline), BM25, LSA, and hybrid reciprocal-rank fusion.

## Dataset or Simulation Source

BEIR SciFact archive (Thakur et al., 2021):
- 5,183 corpus documents from S2ORC
- 1,109 queries (scientific claims)
- Train/test qrels split (919 training judgments, 339 test judgments, 300 test queries)

## Prediction, Optimization, or Decision Target

The target is retrieval quality: for each query (scientific claim), return
a ranked list of relevant evidence documents. Relevance is defined by the
BEIR qrels (binary positive judgments; unjudged documents are treated as non-relevant).
The benchmark does not evaluate answer generation.

## Baseline Method

`no_retrieval`: returns an empty list for every query. Provides a floor
reference for all metrics.

## Candidate Advanced Methods

1. BM25 (Okapi BM25, k1=1.5, b=0.75) -- classical lexical retrieval
2. LSA (TF-IDF + TruncatedSVD, 128 dimensions) -- simple semantic retrieval
3. Hybrid (reciprocal-rank fusion of BM25 and LSA, RRF k=60)

## Primary Evaluation Metric

nDCG@10 (normalized Discounted Cumulative Gain at rank 10)

## Secondary Metrics

- Recall@5, Recall@10
- Precision@5, Precision@10
- MRR@10 (Mean Reciprocal Rank)
- MAP@10 (Mean Average Precision)
- Hit Rate@5
- Context Evidence Coverage@5
- Citation Precision@5
- Context Characters (average characters in top-10 context)
- Retrieval Latency per query (ms)

## Validation Strategy

- Schema validation (required fields present, non-blank text)
- Duplicate ID checks
- Qrel reference validation (all referenced corpus IDs exist)
- Score positivity check
- Train/test query-ID disjointness (leakage check)
- Expected count validation (5183 corpus docs, 1109 queries, etc.)
- Bootstrap 95% CIs for nDCG@10
- Paired difference bootstrap vs BM25

## Expected Repository Deliverables

- `src/scifact_rag/` -- reusable Python package
- `scripts/download_data.py`, `scripts/reproduce.py`
- Automated tests (unit, integration)
- Generated metrics, tables, figures
- Final report in Markdown
- CI workflow
- Complete documentation

## Known Constraints

- CPU-only (no GPU)
- No LLM/API calls
- Dataset is fixed; no external augmentation
- BM25 uses numpy/scipy without `rank_bm25` dependency
- LSA limited to 128 dimensions with deterministic seed

## Major Risks

- Archive URL or checksum changes (mitigated by documentation of source)
- Dataset host unavailable during CI (the smoke job fails visibly; source and checksum are documented)
- LSA memory on full corpus (mitigated by 128-dim limit and scipy sparse matrices)

---

## Quality Gate Score

| Dimension | Score | Justification |
|-----------|-------|---------------|
| Problem value | 5 | Isolates retrieval from generation in RAG; a real engineering need |
| Technical depth | 4 | Multiple retrievers, bootstrapped CIs, paired comparisons; no default-params fitting |
| Data credibility | 5 | BEIR SciFact is widely used, documented, CC BY 4.0 / ODC-By 1.0 |
| Evaluation quality | 5 | 12 metrics, bootstrap CIs, paired differences, leakage checks, schema validation |
| Engineering depth | 5 | Full Python package, unit/integration/smoke tests, CLI, CI, generated artifacts |
| Differentiation | 4 | Focus on retrieval layer isolation rather than end-to-end RAG; novel metric suite |
| Feasibility | 5 | 2.8 MB archive, CPU-only, deterministic methods, full pipeline runs in minutes |

**Total Score: 33/35** (all dimensions >= 4)
