"""Tests for config module."""

from copy import deepcopy

import pytest

from scifact_rag.config import _validateConfig, configHash, loadConfig


def test_loadBaseConfig():
    """Load base config and verify required keys."""
    config = loadConfig(smoke=False)
    assert "data" in config
    assert "retrieval" in config
    assert "evaluation" in config
    assert config["data"]["archiveMd5"] == "5f7d1de60b170fc8027bb7898e2efca1"
    assert config["retrieval"]["bm25"]["k1"] == 1.5
    assert config["retrieval"]["lsa"]["dim"] == 128


def test_smokeConfigOverrides():
    """Smoke config should reduce the sample and bootstrap sizes."""
    config = loadConfig(smoke=True)
    assert config["smoke"]["corpusSize"] == 50
    assert config["smoke"]["queryCount"] == 10
    assert config["evaluation"]["bootstrapReps"] == 100
    assert config["evaluation"]["sensitivity"]["enabled"] is False


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        (("data", "datasetVersion"), "", "datasetVersion"),
        (("retrieval", "topK"), 0, "topK"),
        (("retrieval", "bm25", "b"), 1.5, "bm25.b"),
        (("evaluation", "sensitivity", "enabled"), "yes", "sensitivity.enabled"),
        (("smoke", "queryCount"), 0, "queryCount"),
    ],
)
def test_config_validation_reports_invalid_values(path, value, expected):
    config = deepcopy(loadConfig())
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert any(expected in error for error in _validateConfig(config))


def test_config_validation_collects_boundary_errors():
    config = deepcopy(loadConfig())
    config["data"].update({"archiveUrl": "http://unsafe", "archiveMd5": "bad", "rawDir": "raw"})
    config["retrieval"]["bm25"]["k1"] = 0
    config["retrieval"]["lsa"].update({"dim": 0, "randomState": "seed"})
    config["retrieval"]["rrf"]["k"] = 0
    config["evaluation"].update({"metrics": [], "bootstrapReps": 0, "bootstrapSeed": "seed"})
    errors = "\n".join(_validateConfig(config))
    for field in [
        "archiveUrl",
        "archiveMd5",
        "rawDir",
        "bm25.k1",
        "lsa.dim",
        "lsa.randomState",
        "rrf.k",
        "metrics",
        "bootstrapReps",
        "bootstrapSeed",
    ]:
        assert field in errors


def test_config_validation_rejects_malformed_sections_and_sensitivity():
    config = deepcopy(loadConfig())
    config["data"] = []
    config["retrieval"] = []
    config["smoke"] = []
    config["evaluation"]["sensitivity"] = "invalid"
    errors = "\n".join(_validateConfig(config))
    assert "data must be a mapping" in errors
    assert "retrieval must be a mapping" in errors
    assert "smoke must be a mapping" in errors
    assert "sensitivity must be a mapping" in errors


def test_config_validation_rejects_bad_sensitivity_lists():
    config = deepcopy(loadConfig())
    sensitivity = config["evaluation"]["sensitivity"]
    sensitivity.update({"lsaDimensions": [0, 64, 64], "lsaSeeds": [42, "bad", 42]})
    errors = "\n".join(_validateConfig(config))
    assert "positive ints" in errors
    assert "unique values" in errors
    assert "only ints" in errors


def test_config_override_must_be_mapping(tmp_path):
    override = tmp_path / "override.yaml"
    override.write_text("- not\n- a\n- mapping\n")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        loadConfig(str(override))


def test_configHashDeterministic():
    """Config hash should be consistent for same config."""
    c1 = loadConfig(smoke=False)
    c2 = loadConfig(smoke=False)
    assert configHash(c1) == configHash(c2)


def test_configHashDiffers():
    """Different configs should produce different hashes."""
    c1 = loadConfig(smoke=False)
    c2 = loadConfig(smoke=True)
    # Smoke flag should change hash
    assert configHash(c1) != configHash(c2)


def test_getProjectRoot():
    """Project root should exist and contain pyproject.toml."""
    from scifact_rag.config import getProjectRoot

    root = getProjectRoot()
    assert root.exists()
    assert (root / "pyproject.toml").exists()
