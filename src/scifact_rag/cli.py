"""Command-line interface for scifact-evidence-rag."""

import argparse
import sys

from scifact_rag.observability import configureJsonLogging


def setupLogging(verbose: bool = False) -> None:
    """Configure JSON logging via observability module."""
    import logging

    level = logging.DEBUG if verbose else logging.INFO
    configureJsonLogging(level=level)


def main() -> int:
    """Entry point for the CLI. Returns 0 on success, 1 on known failure."""
    parser = argparse.ArgumentParser(
        description="SciFact Evidence Retrieval Benchmark for Scientific RAG"
    )
    parser.add_argument("--smoke", action="store_true", help="Run a reduced smoke test")
    parser.add_argument(
        "--config", type=str, default=None, help="Path to a YAML configuration file"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setupLogging(verbose=args.verbose)

    from scifact_rag.pipeline import run

    try:
        result = run(smoke=args.smoke, configPath=args.config)
        print(f"Pipeline completed: {result['testQueryCount']} queries, artifacts in reports/")
        return 0
    except (OSError, ValueError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
