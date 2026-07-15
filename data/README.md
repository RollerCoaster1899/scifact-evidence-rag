# Data Directory

This directory stores the BEIR SciFact archive used for the evidence retrieval
benchmark.

## Directory Structure

- `raw/` -- Downloaded zip archive (`scifact.zip`). Not committed.
- `interim/` -- Extracted JSONL and TSV files. Not committed.

Evaluation artifacts are written under `reports/`, not this data directory.

## Data Source

The dataset is the BEIR-processed version of SciFact:

- URL: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
- MD5: `5f7d1de60b170fc8027bb7898e2efca1`
- License: Claims and evidence under CC BY 4.0 (from SciFact);
  Corpus derived from S2ORC under ODC-By 1.0.
- BEIR formatting by Thakur et al. (2021).

Run `uv run python scripts/download_data.py` to download and extract after installation.
