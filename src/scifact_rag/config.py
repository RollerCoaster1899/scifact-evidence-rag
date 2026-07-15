"""Configuration management for scifact-evidence-rag."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

ARCHIVE_MD5_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _resolveProjectRoot() -> Path:
    """Return the absolute path of the project root (two levels up from src/scifact_rag)."""
    return Path(__file__).resolve().parent.parent.parent


_PROJECT_ROOT = _resolveProjectRoot()


def loadConfig(configPath: str | None = None, smoke: bool = False) -> dict[str, Any]:
    """Load and merge configuration from YAML files.

    Args:
        configPath: Optional explicit path to a config file.
        smoke: If True, load smoke.yaml and merge over base.yaml.

    Returns:
        A dictionary with the merged, validated configuration.
    """
    basePath = _PROJECT_ROOT / "configs" / "base.yaml"

    with open(basePath) as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Base configuration must be a YAML mapping: {basePath}")

    if configPath is not None:
        with open(configPath) as f:
            overrides = yaml.safe_load(f)
        if not isinstance(overrides, dict):
            raise ValueError(f"Configuration override must be a YAML mapping: {configPath}")
        config = _deepMerge(config, overrides)

    if smoke:
        smokePath = _PROJECT_ROOT / "configs" / "smoke.yaml"
        if smokePath.exists():
            with open(smokePath) as f:
                smokeConfig = yaml.safe_load(f)
            if not isinstance(smokeConfig, dict):
                raise ValueError(f"Smoke configuration must be a YAML mapping: {smokePath}")
            config = _deepMerge(config, smokeConfig)

    # Resolve paths relative to project root
    config = _resolveDataPaths(config, _PROJECT_ROOT)

    # Validate
    errors = _validateConfig(config)
    if errors:
        raise ValueError(
            "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )

    return config


def _validateConfig(config: dict[str, Any]) -> list[str]:
    """Validate configuration keys, types, and ranges."""
    errors: list[str] = []
    sections: dict[str, dict[str, Any]] = {}
    for sectionName in ("data", "retrieval", "evaluation", "smoke"):
        section = config.get(sectionName)
        if not isinstance(section, dict):
            errors.append(f"{sectionName} must be a mapping")
            sections[sectionName] = {}
        else:
            sections[sectionName] = section
    data = sections["data"]
    retrieval = sections["retrieval"]
    evaluation = sections["evaluation"]
    smokeCfg = sections["smoke"]

    # --- data section ---
    url = data.get("archiveUrl", "")
    if not isinstance(url, str) or not url.startswith("https://"):
        errors.append(f"data.archiveUrl must be an HTTPS URL, got {url!r}")

    md5 = data.get("archiveMd5", "")
    if not isinstance(md5, str) or not ARCHIVE_MD5_PATTERN.match(md5):
        errors.append(f"data.archiveMd5 must be a 32-char hex string, got {md5!r}")

    dsVer = data.get("datasetVersion")
    if not isinstance(dsVer, str) or not dsVer.strip():
        errors.append(f"data.datasetVersion must be a non-empty string, got {dsVer!r}")

    for dirKey in ("rawDir", "interimDir"):
        val = data.get(dirKey)
        if not isinstance(val, Path):
            errors.append(f"data.{dirKey} must resolve to a Path, got {type(val).__name__}")

    # --- retrieval section ---
    topK = retrieval.get("topK", 0)
    if not isinstance(topK, int) or topK <= 0:
        errors.append(f"retrieval.topK must be a positive integer, got {topK!r}")

    bm25 = retrieval.get("bm25", {})
    k1 = bm25.get("k1", 0)
    if not isinstance(k1, (int, float)) or k1 <= 0:
        errors.append(f"retrieval.bm25.k1 must be > 0, got {k1!r}")
    b = bm25.get("b", -1)
    if not isinstance(b, (int, float)) or not (0 <= b <= 1):
        errors.append(f"retrieval.bm25.b must be in [0, 1], got {b!r}")

    lsa = retrieval.get("lsa", {})
    lsaDim = lsa.get("dim", 0)
    if not isinstance(lsaDim, int) or lsaDim <= 0:
        errors.append(f"retrieval.lsa.dim must be a positive integer, got {lsaDim!r}")
    lsaSeed = lsa.get("randomState")
    if not isinstance(lsaSeed, int):
        errors.append(f"retrieval.lsa.randomState must be an integer, got {lsaSeed!r}")

    rrfK = retrieval.get("rrf", {}).get("k", 0)
    if not isinstance(rrfK, int) or rrfK <= 0:
        errors.append(f"retrieval.rrf.k must be a positive integer, got {rrfK!r}")

    # --- evaluation section ---
    metrics = evaluation.get("metrics", [])
    if not isinstance(metrics, list) or len(metrics) == 0:
        errors.append("evaluation.metrics must be a non-empty list")

    bootReps = evaluation.get("bootstrapReps", 0)
    if not isinstance(bootReps, int) or bootReps <= 0:
        errors.append(f"evaluation.bootstrapReps must be a positive integer, got {bootReps!r}")

    bootSeed = evaluation.get("bootstrapSeed")
    if not isinstance(bootSeed, int):
        errors.append(f"evaluation.bootstrapSeed must be an integer, got {bootSeed!r}")

    # --- sensitivity section ---
    sens = evaluation.get("sensitivity", {})
    if not isinstance(sens, dict):
        errors.append("evaluation.sensitivity must be a mapping")
    else:
        sensEnabled = sens.get("enabled", False)
        if not isinstance(sensEnabled, bool):
            errors.append("evaluation.sensitivity.enabled must be a bool")

        lsaDims = sens.get("lsaDimensions", [])
        if not isinstance(lsaDims, list) or len(lsaDims) == 0:
            errors.append(
                "evaluation.sensitivity.lsaDimensions must be a non-empty list of positive ints"
            )
        else:
            if any(not isinstance(d, int) or d <= 0 for d in lsaDims):
                errors.append(
                    "evaluation.sensitivity.lsaDimensions must contain only positive ints"
                )
            if len(set(lsaDims)) != len(lsaDims):
                errors.append("evaluation.sensitivity.lsaDimensions must have unique values")

        lsaSeeds = sens.get("lsaSeeds", [])
        if not isinstance(lsaSeeds, list) or len(lsaSeeds) == 0:
            errors.append("evaluation.sensitivity.lsaSeeds must be a non-empty list of ints")
        else:
            if any(not isinstance(s, int) for s in lsaSeeds):
                errors.append("evaluation.sensitivity.lsaSeeds must contain only ints")
            if len(set(lsaSeeds)) != len(lsaSeeds):
                errors.append("evaluation.sensitivity.lsaSeeds must have unique values")

    # --- smoke section ---
    corpusSize = smokeCfg.get("corpusSize", 0)
    if not isinstance(corpusSize, int) or corpusSize <= 0:
        errors.append(f"smoke.corpusSize must be a positive integer, got {corpusSize!r}")
    queryCount = smokeCfg.get("queryCount", 0)
    if not isinstance(queryCount, int) or queryCount <= 0:
        errors.append(f"smoke.queryCount must be a positive integer, got {queryCount!r}")

    return errors


def _deepMerge(base: dict, override: dict) -> dict:
    """Deep-merge override dict into base dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deepMerge(result[key], value)
        else:
            result[key] = value
    return result


def _resolveDataPaths(config: dict, root: Path) -> dict:
    """Convert relative data directory path strings to absolute Path objects."""
    for key in ("rawDir", "interimDir"):
        if key in config.get("data", {}):
            raw = config["data"][key]
            if isinstance(raw, str) and not os.path.isabs(raw):
                config["data"][key] = root / raw
    return config


def configHash(config: dict[str, Any]) -> str:
    """Compute a deterministic hash of the configuration for reproducibility tracking."""
    raw = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def getProjectRoot() -> Path:
    """Return the project root path."""
    return _PROJECT_ROOT
