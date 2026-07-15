"""Tests for reliable download and extraction boundaries."""

import hashlib
import io
import urllib.error
import zipfile

import pytest

from scifact_rag import data


def test_download_retries_then_succeeds(tmp_path, monkeypatch):
    payload = b"verified archive"
    expected = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    calls = 0
    sleeps: list[float] = []

    def fakeUrlopen(url, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.URLError("temporary outage")
        return io.BytesIO(payload)

    monkeypatch.setattr(data.urllib.request, "urlopen", fakeUrlopen)
    monkeypatch.setattr(data.time, "sleep", sleeps.append)
    monkeypatch.setattr(data.random, "uniform", lambda _a, _b: 0.0)
    path = data.downloadArchive("https://example.com/scifact.zip", tmp_path, expected)

    assert calls == 2
    assert path.read_bytes() == payload
    assert sleeps == [data.DOWNLOAD_BASE_DELAY]
    assert list(tmp_path.glob("*.tmp")) == []


def test_download_final_failure_cleans_temp_files(tmp_path, monkeypatch):
    def fail(_url, timeout):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    monkeypatch.setattr(data.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(data.random, "uniform", lambda _a, _b: 0.0)

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        data.downloadArchive("https://example.com/scifact.zip", tmp_path, "0" * 32)
    assert list(tmp_path.glob("*.tmp")) == []


def _writeArchive(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


def test_extract_validates_expected_files(tmp_path):
    archivePath = tmp_path / "valid.zip"
    members = {name: "content" for name in data.EXPECTED_EXTRACTED_FILES}
    _writeArchive(archivePath, members)
    target = tmp_path / "out"

    data.extractArchive(archivePath, target)
    assert (target / "scifact" / "corpus.jsonl").exists()


def test_extract_rejects_missing_expected_files(tmp_path):
    archivePath = tmp_path / "incomplete.zip"
    _writeArchive(archivePath, {"scifact/corpus.jsonl": "{}"})
    with pytest.raises(FileNotFoundError, match="Expected extracted files"):
        data.extractArchive(archivePath, tmp_path / "out")


def test_extract_rejects_path_traversal_before_existing_check(tmp_path):
    archivePath = tmp_path / "unsafe.zip"
    _writeArchive(archivePath, {"../escape.txt": "bad"})
    with pytest.raises(ValueError, match="unsafe path"):
        data.extractArchive(archivePath, tmp_path / "out")
