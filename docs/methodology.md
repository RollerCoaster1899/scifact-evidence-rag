# Methodology

## Overview

This project evaluates four retrieval strategies on the BEIR SciFact evidence
retrieval task. The evaluation isolates retrieval performance from generation,
measuring whether relevant evidence documents are surfaced in the top-k results.

## Retrieval Methods

### No Retrieval (Floor Baseline)

Returns an empty list for every query. All metrics are zero, providing a
sanity/floor reference. Any retrievable method should outperform this by a
large margin; if not, the evaluation pipeline has a defect.

### BM25 (Primary Working Baseline)

Okapi BM25 is the primary baseline representing classical lexical retrieval.
All advanced methods are compared against BM25 using paired difference
analysis with per-query win rates.

### BM25 (Okapi BM25)

A classical probabilistic lexical retrieval model. Term frequency and inverse
document frequency are combined with saturation and length normalization.

- k1 = 1.5 (term frequency saturation)
- b = 0.75 (length normalization)
- Stop words: English (scikit-learn default list)
- IDF: log(1 + (N - df + 0.5) / (df + 0.5))

Implementation uses scikit-learn `TfidfVectorizer` to obtain term-document
counts, then computes BM25 scores manually with numpy/scipy.

### LSA (Latent Semantic Analysis)

A simple semantic retrieval method that applies truncated singular value
decomposition (TruncatedSVD) to the TF-IDF matrix.

- TF-IDF with max 5000 features, English stop words
- 128 latent dimensions
- Random state = 42 for deterministic behavior
- Cosine similarity between query and document vectors in latent space

### Hybrid (Reciprocal-Rank Fusion)

Combines BM25 and LSA rankings using Reciprocal Rank Fusion (RRF):

- RRF score for document d = sum over systems S of 1 / (k + rank_S(d))
- k = 60 (fixed, no tuning on test data)
- Top-k from both systems (k=20 each) are fused; final top-k returned

## Evaluation Protocol

### Data Split

The BEIR SciFact dataset provides predefined train/test splits. Only the test
split qrels are used for final evaluation. The train split is checked for
leakage (overlapping query IDs).

### Metrics

Each metric is computed per query and then averaged. For nDCG@10, bootstrap
95% confidence intervals are computed with 1000 resamples.

See `metrics.py` for exact formulas. Key points:

- nDCG@10 uses the archive's binary positive relevance judgments; unjudged
  documents are treated as non-relevant.
- Recall, precision, MRR, MAP, hit rate use binary relevance (score > 0)
- Context evidence coverage = recall at k with binary relevance. It is reported as a
  RAG-oriented alias for the fraction of known evidence available in context.
- Citation precision = precision at k with binary relevance. It is reported as a
  RAG-oriented alias for the fraction of retrieved citations judged relevant.

### Bootstrapped Confidence Intervals

For nDCG@10:

1. Draw N=1000 bootstrap samples (with replacement) from per-query scores
2. Compute mean for each sample
3. 95% CI = 2.5th and 97.5th percentiles of bootstrap means

### Paired Comparison

For each advanced method vs BM25:

1. Compute per-query nDCG@10 difference (method - BM25)
2. Bootstrap the mean difference (1000 resamples) and report 95% CI
3. Report the per-query win rate: the direct fraction of queries where the
   method achieves higher nDCG@10 than BM25. This is NOT a bootstrapped
   statistic: it counts actual query-level wins divided by total queries.
   Ties (equal nDCG) are not counted as wins for either side.

## Reproducibility

- The primary LSA run uses random_state=42 and bootstrap resampling uses seed=42.
- Diagnostic seed stability uses LSA seeds 42, 43, and 44 at 128 dimensions.
- Diagnostic dimension sensitivity uses 64, 128, and 256 dimensions at seed 42.
- Sensitivity results use test labels only for post-hoc measurement, never to replace
  or select the primary configuration.
- Configuration is YAML-based and hashed for tracking
- Config hash is included in every report
- Data archive checksum is verified before use
- Environment, platform, and package versions are recorded
