#!/usr/bin/env python3
"""Reproduce the full evidence retrieval benchmark.

Usage:
    python scripts/reproduce.py          # full pipeline
    python scripts/reproduce.py --smoke  # reduced smoke test
"""

from scifact_rag.cli import main as cliMain


def main() -> int:
    return cliMain()


if __name__ == "__main__":
    raise SystemExit(main())
