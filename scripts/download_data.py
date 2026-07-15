#!/usr/bin/env python3
"""Download the BEIR SciFact archive and verify its checksum."""

import argparse
import logging
import sys

from scifact_rag.config import loadConfig
from scifact_rag.data import downloadArchive, extractArchive
from scifact_rag.observability import configureJsonLogging, setRunId

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download BEIR SciFact data")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--smoke", action="store_true", help="Use smoke config")
    args = parser.parse_args()
    configureJsonLogging()
    setRunId()

    try:
        config = loadConfig(args.config, smoke=args.smoke)
        rawDir = config["data"]["rawDir"]
        interimDir = config["data"]["interimDir"]

        logger.info("Downloading SciFact archive...")
        zipPath = downloadArchive(
            config["data"]["archiveUrl"],
            rawDir,
            config["data"]["archiveMd5"],
        )
        logger.info("Extracting...")
        extractArchive(zipPath, interimDir)
        logger.info("Done. Archive at: %s", zipPath)
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Data acquisition failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
