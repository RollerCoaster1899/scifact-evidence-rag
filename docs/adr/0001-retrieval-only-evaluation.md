# ADR 0001: Retrieval-Only Evaluation for Scientific RAG

## Context

Scientific claim verification using RAG pipelines combines a retrieval step
(find relevant evidence documents) with a generation step (verify the claim
using retrieved evidence). End-to-end benchmarks conflate failures from
both stages, making it hard to isolate retrieval quality.

## Decision

Evaluate the retrieval layer independently of any generator. The benchmark
reports retrieval metrics (nDCG, recall, precision, etc.) using the BEIR
SciFact qrels as ground truth. No LLM or answer-generation component is
involved.

## Alternatives Considered

- **End-to-end evaluation**: Would measure combined retrieval+generation
  quality, but introduces confounders (model size, prompt sensitivity,
  hallucination rates).
- **Human evaluation of retrieved evidence**: More ecologically valid but
  expensive and not reproducible.
- **Dense retriever fine-tuning**: Appropriate for a model development
  project, not for a fixed benchmark.

## Consequences

- Results diagnose retrieval layer performance independently.
- Metrics are fully automated and reproducible.
- The benchmark does not measure whether a downstream system can
  correctly answer using the retrieved evidence.
- All claims are limited to retrieval effectiveness; no end-to-end
  RAG quality claims are made.
