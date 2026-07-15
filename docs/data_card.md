# Data Card: BEIR SciFact

## Dataset Name

BEIR SciFact

## Source

- URL: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
- MD5: `5f7d1de60b170fc8027bb7898e2efca1`
- Archive size: ~2.8 MB (compressed)
- Version: BEIR SciFact archive dated 2021-04-20; original SciFact by Wadden et al. (2020).
- Retrieval/validation date: 2026-07-14
- Dataset version identifier: `BEIR SciFact archive 2021-04-20`

## License

- Claims and evidence annotations: CC BY 4.0 (SciFact, Wadden et al. 2020)
- Corpus documents: ODC-By 1.0 (derived from S2ORC, Lo et al. 2020)
- BEIR formatting: Thakur et al. (2021)

## Collection Process

The SciFact dataset was created by Wadden et al. (2020) for scientific claim
verification. Expert annotators wrote claims based on abstract conclusions and
identified supporting or refuting evidence sentences. BEIR (Thakur et al. 2021)
reformatted the data for information retrieval evaluation by treating claims as
queries and scientific abstracts as corpus documents.

## Population or Domain

Biomedical and life sciences research papers from the S2ORC corpus.

## Time Period

Original papers published through approximately 2018-2019.

## Feature Definitions

### Corpus Documents (corpus.jsonl)

| Field | Type | Description |
|-------|------|-------------|
| `_id` | string | Unique document identifier |
| `title` | string | Paper title |
| `text` | string | Abstract text |

### Queries (queries.jsonl)

| Field | Type | Description |
|-------|------|-------------|
| `_id` | string | Unique query identifier |
| `text` | string | Scientific claim |

### Qrels (qrels/test.tsv, qrels/train.tsv)

Format: `query-id`, `corpus-id`, `relevance-score`

The BEIR files contain rows for positively judged query-document pairs with
score 1. Unjudged pairs are absent and treated as non-relevant by the benchmark.

## Known Quality Issues

- The corpus is a processed subset of S2ORC; some original formatting may be lost.
- Relevance judgments are based on expert annotation but may contain noise.
- The dataset is static and may not reflect current scientific consensus.

## Biases

- Domain bias: biomedical and life sciences only.
- Language bias: English-language papers only.
- Selection bias: only papers that were cited or deemed relevant to the
  annotation task.

## Sensitive Information

The dataset contains publicly available scientific titles and abstracts rather
than personal records. It has not been independently audited for incidental
mentions of individuals.

## Permitted Uses

- Research on information retrieval, claim verification, and scientific RAG.
- Benchmarking retrieval methods.

## Prohibited or Discouraged Uses

- Clinical decision-making without human oversight.
- Automated claim verification without expert review.
- Use in high-stakes settings without understanding retrieval limitations.

## References

- Wadden, D., et al. (2020). Fact or Fiction: Verifying Scientific Claims.
  In EMNLP 2020. https://aclanthology.org/2020.emnlp-main.609/
- Thakur, N., et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot
  Evaluation of Information Retrieval Models. In NeurIPS 2021 Datasets and
  Benchmarks Track. https://arxiv.org/abs/2104.08663
- Lo, K., et al. (2020). S2ORC: The Semantic Scholar Open Research Corpus.
  In ACL 2020. https://aclanthology.org/2020.acl-main.447/
