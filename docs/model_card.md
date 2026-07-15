# Model Card: SciFact Evidence Retrievers

## Model Purpose

This project evaluates four retrieval models for scientific evidence retrieval.
The models surface relevant scientific abstracts given a claim-like query.
They are NOT generative models and do not produce answers or summaries.

## Models

### BM25

- **Type**: Lexical retrieval (Okapi BM25)
- **Parameters**: k1=1.5, b=0.75
- **Training**: Unsupervised; no labeled data used
- **Architecture**: Term frequency counts with IDF weighting and document length normalization
- **Output**: Ranked list of document indices with BM25 scores

### LSA

- **Type**: Semantic retrieval (Latent Semantic Analysis)
- **Parameters**: 128 dimensions, random_state=42
- **Training**: Unsupervised; no labeled data used
- **Architecture**: TF-IDF vectorization (5000 features) + TruncatedSVD
- **Output**: Ranked list of document indices with cosine similarity scores

### Hybrid (RRF)

- **Type**: Ensemble fusion of BM25 and LSA
- **Parameters**: RRF k=60
- **Training**: No training; fixed fusion rule
- **Architecture**: Reciprocal-rank fusion of two independent rankers
- **Output**: Ranked list of document indices with RRF scores

## Training Data

- Corpus: BEIR SciFact corpus (5183 scientific abstracts)
- No relevance labels used for training (all methods are unsupervised)

## Evaluation Data

- BEIR SciFact test split: 300 queries, 339 query-document relevance judgments
- The BEIR archive contains binary positive relevance judgments; unjudged
  query-document pairs are treated as non-relevant during evaluation.

## Metrics

See the benchmark report for per-method performance on nDCG@10, recall,
precision, MRR, MAP, hit rate, context coverage, latency, etc.

## Intended Use

- Benchmarking scientific evidence retrieval
- Comparing lexical, semantic, and hybrid retrieval strategies
- Understanding retrieval layer behavior in scientific RAG pipelines

## Out-of-Scope Use

- Answer generation or claim verification (these models retrieve only)
- Deployment in clinical or high-stakes decision-making
- Evaluation on non-scientific domains
- Real-time retrieval without latency optimization

## Limitations

- Fixed corpus size (5183 documents); results may not scale to larger corpora
- No query expansion or relevance feedback
- LSA limited to 128 dimensions
- BM25 uses English stop words; may not generalize to other languages
- No learned retrieval or dense passage retrieval methods included

## Bias and Fairness Observations

- All methods rely on term overlap or co-occurrence patterns in the corpus,
  which may reflect publication biases in biomedical literature.
- No systematic bias audit has been performed.

## Operational Requirements

- Python >= 3.11
- numpy, scipy, scikit-learn, matplotlib, PyYAML
- Approximately 2.8 MB disk for the archive. Peak traced Python allocation is
  generated in `reports/metrics/run_metadata.json`; it excludes some native-library allocations.
- No GPU required

## Monitoring Recommendations

- Track nDCG@10 and recall@10 over time if the corpus or qrels are updated.
- Monitor latency distribution (p50, p95, p99) per retriever.
- For production deployment, instrument retrieval with query-level logging
  to detect distribution shift (e.g., queries with zero relevant results).
- Compare against the BM25 baseline on a held-out query set periodically.

## Failure Modes

- BM25: fails on queries with no term overlap with relevant documents
- LSA: limited by low-dimensional projection; may conflate distinct topics
- Hybrid: inherits failure modes of both components; RRF parameters not tuned
- All: perform poorly if the relevant document is not in the corpus
