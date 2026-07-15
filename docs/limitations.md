# Limitations

## Technical Limitations

- **No generative model**: This benchmark evaluates retrieval only. It does not
  measure whether the retrieved documents are actually used correctly to
  generate an answer or verify a claim.
- **Fixed corpus**: The BEIR SciFact corpus contains 5,183 documents from the
  biomedical domain. Results may not generalize to larger corpora, other
  scientific domains, or full-text retrieval scenarios.
- **CPU-only**: All methods run on CPU. No learned dense retrieval or neural
  reranking is evaluated.
- **LSA dimension limit**: The LSA retriever uses 128 dimensions, which is a
  fixed primary choice. The post-hoc dimension sweep is diagnostic and cannot
  be used as an unbiased test-set selection step.
- **No query expansion**: Methods do not use pseudo-relevance feedback, query
  rewriting, or any form of query expansion.

## Methodological Limitations

- **Binary judgments**: The BEIR SciFact qrels contain positive binary judgments.
  Unjudged documents are treated as non-relevant, so potentially relevant but
  unjudged documents can be counted as retrieval errors.
- **Static RRF parameter**: The hybrid RRF k=60 was chosen as a default and
  not tuned. Performance may improve with an optimized k.
- **No statistical power analysis**: Bootstrap CIs are provided but formal
  power analysis was not performed.
- **Single split evaluation**: The BEIR predefined test split is used.
  No cross-validation or multiple test splits are employed.
- **Partial failure evidence**: Completed runs persist comprehensive metadata,
  but a process crash before finalization may not produce failed-run metadata.
- **Sensitivity scope**: Seed and dimension sensitivity is evaluated for LSA;
  BM25 and RRF parameter sensitivity is not measured.

## Data Limitations

- **Annotation quality**: Relevance judgments are expert-annotated but may
  contain errors or omissions. The qrels represent a single gold standard
  rather than a distribution.
- **Temporal scope**: The corpus draws from papers published through ~2019.
  More recent scientific findings are not represented.
- **Language bias**: All content is in English.
- **Domain bias**: Biomedical and life sciences only. Methods may perform
  differently on physics, computer science, or social science literature.

## Ethical and Operational Limitations

- **Not for clinical use**: This benchmark does not support clinical decision-
  making. Retrieval errors could lead to incorrect evidence being presented.
- **No human oversight evaluation**: The benchmark does not assess how well
  a human-in-the-loop would perform with the retrieved evidence.
- **Reproducibility dependence**: Full reproducibility depends on the
  continued availability of the BEIR SciFact archive at the documented URL.

## Known Failure Cases

- **Lexical gap**: BM25 fails when relevant documents use different terminology
  than the query.
- **Semantic collapse**: LSA may conflate distinct topics that share similar
  vocabulary patterns.
- **Hybrid dilution**: The hybrid may rank moderately relevant documents from
  both systems above highly relevant documents from one system alone.

## Future Work

- Add dense passage retrieval (DPR, Contriever) for comparison
- Evaluate with query expansion and relevance feedback
- Test on additional BEIR subsets
- Include reranking stage after initial retrieval
- Add human evaluation of evidence sufficiency for claim verification
