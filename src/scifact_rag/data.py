"""Data acquisition, validation, and schema checking for BEIR SciFact."""

import hashlib
import json
import logging
import os
import random
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Expected counts (full archive)
EXPECTED_CORPUS_DOCS = 5183
EXPECTED_TRAIN_QRELS = 919  # training judgments (actual archive)
EXPECTED_TEST_QRELS = 339  # test judgments (300 queries, 339 judgments)
EXPECTED_QUERIES = 1109

# Schema field names
CORPUS_REQUIRED_FIELDS = ["_id", "title", "text"]
QUERY_REQUIRED_FIELDS = ["_id", "text"]

DOWNLOAD_TIMEOUT_SECONDS = 120
DOWNLOAD_RETRIES = 3
DOWNLOAD_BASE_DELAY = 2.0  # seconds

# Expected extracted files within the BEIR SciFact archive
EXPECTED_EXTRACTED_FILES = [
    "scifact/corpus.jsonl",
    "scifact/queries.jsonl",
    "scifact/qrels/train.tsv",
    "scifact/qrels/test.tsv",
]


def downloadArchive(url: str, destDir: Path, expectedMd5: str) -> Path:
    """Download the BEIR SciFact archive if not already present.

    Uses an atomic temporary-file pattern, a finite timeout, bounded retries
    with exponential backoff plus small jitter, and MD5 verification.
    Reuses cached valid downloads.

    Args:
        url: Download URL.
        destDir: Directory to store the archive.
        expectedMd5: Expected MD5 checksum to verify integrity.

    Returns:
        Path to the downloaded zip file.
    """
    os.makedirs(destDir, exist_ok=True)
    zipName = "scifact.zip"
    zipPath = destDir / zipName

    if zipPath.exists():
        actualMd5 = _md5File(zipPath)
        if actualMd5 == expectedMd5:
            logger.info("Archive already exists with valid checksum: %s", zipPath)
            return zipPath
        logger.warning(
            "Checksum mismatch, re-downloading: got %s, expected %s", actualMd5, expectedMd5
        )
    if not url.startswith("https://"):
        raise ValueError(f"Archive URL must use HTTPS, got: {url}")

    lastError: Exception | None = None
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        logger.info("Download attempt %d/%d: %s", attempt, DOWNLOAD_RETRIES, url)
        tmpPath: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=destDir, suffix=".tmp", delete=False) as tmpFile:
                tmpPath = Path(tmpFile.name)
                with urllib.request.urlopen(  # nosec B310
                    url, timeout=DOWNLOAD_TIMEOUT_SECONDS
                ) as response:
                    shutil.copyfileobj(response, tmpFile)
            actualMd5 = _md5File(tmpPath)
            if actualMd5 != expectedMd5:
                raise RuntimeError(
                    f"Checksum mismatch after download: got {actualMd5}, expected {expectedMd5}. "
                    f"Archive may have changed."
                )
            os.replace(tmpPath, zipPath)
            logger.info("Downloaded and verified archive: %s", zipPath)
            return zipPath
        except (OSError, RuntimeError, urllib.error.URLError) as exc:
            lastError = exc
            logger.warning("Attempt %d failed: %s", attempt, exc)
            if tmpPath is not None and tmpPath.exists():
                tmpPath.unlink()
            if attempt < DOWNLOAD_RETRIES:
                delay = DOWNLOAD_BASE_DELAY * (2 ** (attempt - 1)) + random.uniform(0, 0.5)  # nosec B311
                logger.info("Retrying in %.1fs ...", delay)
                time.sleep(delay)

    raise RuntimeError(
        f"Failed to download archive after {DOWNLOAD_RETRIES} attempts. Last error: {lastError}"
    )


def _checkExpectedExtractedFiles(extractDir: Path) -> None:
    """Check that all expected extracted files exist. Raises FileNotFoundError if any missing."""
    missing: list[str] = []
    for relPath in EXPECTED_EXTRACTED_FILES:
        candidate = extractDir / relPath
        if not candidate.exists() and not (extractDir / Path(relPath).name).exists():
            missing.append(relPath)
    if missing:
        raise FileNotFoundError(
            f"Expected extracted files not found: {missing}. "
            f"Archive may be incomplete or corrupted."
        )


def extractArchive(zipPath: Path, extractDir: Path) -> None:
    """Extract the archive into the given directory, protecting against path traversal.

    BEIR SciFact zip contains a 'scifact' folder with:
        corpus.jsonl, queries.jsonl, qrels/test.tsv, qrels/train.tsv

    Validates expected files exist after extraction.
    """
    os.makedirs(extractDir, exist_ok=True)

    with zipfile.ZipFile(zipPath, "r") as zf:
        members = zf.namelist()
        # Validate every archive path before checking or extracting any member.
        extractRoot = extractDir.resolve()
        for memberName in members:
            memberPath = Path(memberName)
            destination = (extractDir / memberPath).resolve()
            if (
                memberPath.is_absolute()
                or ".." in memberPath.parts
                or not destination.is_relative_to(extractRoot)
            ):
                raise ValueError(f"Rejected zip member with unsafe path: {memberName}")

        allExtracted = all(
            (extractDir / m).exists() or (extractDir / Path(m).name).exists() for m in members
        )
        if allExtracted:
            logger.info("Archive already extracted.")
            _checkExpectedExtractedFiles(extractDir)
            return

        zf.extractall(extractDir)

    _checkExpectedExtractedFiles(extractDir)
    logger.info("Extracted archive to %s", extractDir)


def loadCorpus(corpusPath: Path) -> list[dict]:
    """Load the corpus JSONL file.

    Each line is a JSON object with _id, title, text.
    """
    docs = []
    with open(corpusPath) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    logger.info("Loaded %d corpus documents from %s", len(docs), corpusPath)
    return docs


def loadQueries(queriesPath: Path) -> list[dict]:
    """Load the queries JSONL file.

    Each line is a JSON object with _id, text.
    """
    queries = []
    with open(queriesPath) as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    logger.info("Loaded %d queries from %s", len(queries), queriesPath)
    return queries


def loadQrels(qrelsPath: Path) -> dict[str, dict[str, int]]:
    """Load a TSV qrels file.

    Format: query-id<TAB>corpus-id<TAB>score
    Returns dict of {queryId: {corpusId: relevanceScore}}.
    """
    qrels: dict[str, dict[str, int]] = {}
    with open(qrelsPath) as f:
        for lineNumber, line in enumerate(f, start=1):
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            # Skip TSV header if present
            if len(parts) == 3 and parts[2].strip().lower() == "score":
                continue
            if len(parts) != 3:
                raise ValueError(
                    f"Malformed qrels row at {qrelsPath}:{lineNumber}; expected 3 tab-separated fields"
                )
            qId, cId = parts[0], parts[1]
            try:
                score = int(parts[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer score at {qrelsPath}:{lineNumber}: {parts[2]!r}"
                ) from exc
            if qId not in qrels:
                qrels[qId] = {}
            qrels[qId][cId] = score
    logger.info("Loaded %d query judgments from %s", len(qrels), qrelsPath)
    return qrels


def validateSchema(
    corpus: list[dict],
    queries: list[dict],
    qrels: dict[str, dict[str, int]],
) -> list[str]:
    """Validate schemas and report all errors found.

    Checks required fields, blank text, duplicate IDs, unknown qrel references,
    and non-positive scores. Returns a list of error messages (empty if valid).
    """
    errors: list[str] = []
    corpusIds: set[str] = set()
    seenCorpusIds: set[str] = set()

    for i, doc in enumerate(corpus):
        missing = [f for f in CORPUS_REQUIRED_FIELDS if f not in doc]
        if missing:
            errors.append(f"Corpus doc {i}: missing fields {missing}")

        docId = doc.get("_id", f"__missing_{i}")
        if not isinstance(docId, str) or not docId.strip():
            errors.append(
                f"Corpus doc {i}: _id is not a non-blank string (got {type(docId).__name__})"
            )

        if docId in seenCorpusIds:
            errors.append(f"Duplicate corpus document _id: {docId}")
        seenCorpusIds.add(docId)
        corpusIds.add(docId)

        text = doc.get("text")
        if not isinstance(text, str):
            errors.append(
                f"Corpus doc {i} (_id={docId}): text is not a string (got {type(text).__name__})"
            )
        elif text.strip() == "":
            errors.append(f"Corpus doc {i} (_id={docId}): blank text")

        title = doc.get("title")
        if not isinstance(title, str):
            errors.append(
                f"Corpus doc {i} (_id={docId}): title is not a string (got {type(title).__name__})"
            )

    for i, q in enumerate(queries):
        missing = [f for f in QUERY_REQUIRED_FIELDS if f not in q]
        if missing:
            errors.append(f"Query {i}: missing fields {missing}")

        qId = q.get("_id", f"__missing_{i}")
        if not isinstance(qId, str) or not qId.strip():
            errors.append(f"Query {i}: _id is not a non-blank string")

        text = q.get("text")
        if not isinstance(text, str):
            errors.append(
                f"Query {i} (_id={qId}): text is not a string (got {type(text).__name__})"
            )
        elif text.strip() == "":
            errors.append(f"Query {i} (_id={qId}): blank text")

    queryIds = {q.get("_id") for q in queries}
    for qId, docScores in qrels.items():
        if qId not in queryIds:
            errors.append(f"Qrel references unknown query ID: {qId}")
        for cId, score in docScores.items():
            if not isinstance(score, int):
                errors.append(f"Non-integer qrel score {score} for query {qId}, doc {cId}")
            if score <= 0:
                errors.append(f"Non-positive qrel score {score} for query {qId}, doc {cId}")
            if cId not in corpusIds:
                errors.append(f"Qrel references unknown corpus doc {cId} for query {qId}")

    return errors


def validateQrelQueryIdsExist(qrels: dict[str, dict[str, int]], queryIds: set[str]) -> list[str]:
    """Check that all qrel query IDs exist in the queries set."""
    errors: list[str] = []
    for qId in qrels:
        if qId not in queryIds:
            errors.append(f"Qrel references unknown query ID: {qId}")
    return errors


def validateExpectedCounts(
    corpus: list[dict],
    queries: list[dict],
    trainQrels: dict[str, dict[str, int]],
    testQrels: dict[str, dict[str, int]],
) -> list[str]:
    """Validate expected counts for the full SciFact archive."""
    errors: list[str] = []

    if len(corpus) != EXPECTED_CORPUS_DOCS:
        errors.append(f"Expected {EXPECTED_CORPUS_DOCS} corpus documents, got {len(corpus)}")
    if len(queries) != EXPECTED_QUERIES:
        errors.append(f"Expected {EXPECTED_QUERIES} queries, got {len(queries)}")

    trainCount = sum(len(v) for v in trainQrels.values())
    if trainCount != EXPECTED_TRAIN_QRELS:
        errors.append(f"Expected {EXPECTED_TRAIN_QRELS} training judgments, got {trainCount}")

    testCount = sum(len(v) for v in testQrels.values())
    if testCount != EXPECTED_TEST_QRELS:
        errors.append(f"Expected {EXPECTED_TEST_QRELS} test judgments, got {testCount}")

    return errors


def checkLeakage(
    trainQrels: dict[str, dict[str, int]],
    testQrels: dict[str, dict[str, int]],
) -> list[str]:
    """Check that query IDs do not overlap between train and test splits."""
    errors: list[str] = []
    trainIds = set(trainQrels.keys())
    testIds = set(testQrels.keys())
    overlap = trainIds & testIds
    if overlap:
        errors.append(
            f"Train and test splits overlap in {len(overlap)} query IDs: {sorted(overlap)[:5]}"
        )
    return errors


def findSplitQrels(extractDir: Path, interimDir: Path) -> tuple[Path, Path]:
    """Locate train and test qrels files, copying from nested dirs if needed."""
    qrelsDir = extractDir / "scifact" / "qrels"
    trainSrc = qrelsDir / "train.tsv"
    testSrc = qrelsDir / "test.tsv"

    os.makedirs(interimDir, exist_ok=True)
    trainDest = interimDir / "qrels.train.tsv"
    testDest = interimDir / "qrels.test.tsv"

    if trainSrc.exists():
        if not trainDest.exists():
            shutil.copy2(trainSrc, trainDest)
    if testSrc.exists():
        if not testDest.exists():
            shutil.copy2(testSrc, testDest)

    return trainDest, testDest


def findCorpusQueries(extractDir: Path, interimDir: Path) -> tuple[Path, Path]:
    """Locate corpus.jsonl and queries.jsonl, copying to interim if needed."""
    srcDir = extractDir / "scifact"
    corpusSrc = srcDir / "corpus.jsonl"
    queriesSrc = srcDir / "queries.jsonl"

    os.makedirs(interimDir, exist_ok=True)
    corpusDest = interimDir / "corpus.jsonl"
    queriesDest = interimDir / "queries.jsonl"

    if corpusSrc.exists() and not corpusDest.exists():
        shutil.copy2(corpusSrc, corpusDest)
    if queriesSrc.exists() and not queriesDest.exists():
        shutil.copy2(queriesSrc, queriesDest)

    return corpusDest, queriesDest


def buildCorpusIndex(corpus: list[dict]) -> dict[str, int]:
    """Build a mapping from corpus doc _id to index position."""
    return {doc["_id"]: i for i, doc in enumerate(corpus)}


def buildQueryIndex(queries: list[dict]) -> dict[str, int]:
    """Build a mapping from query _id to index position."""
    return {q["_id"]: i for i, q in enumerate(queries)}


def checkForDuplicateIds(docs: list[dict], kind: str = "corpus") -> list[str]:
    """Check for duplicate _id values in a list of documents."""
    errors: list[str] = []
    seen: set[str] = set()
    duplicates: set[str] = set()
    for d in docs:
        did = d.get("_id", "")
        if did in seen:
            duplicates.add(did)
        seen.add(did)
    if duplicates:
        errors.append(f"Duplicate {kind} _id values: {sorted(duplicates)[:10]}")
    return errors


def _md5File(path: Path) -> str:
    """Compute the MD5 hex digest of a file (non-security, used only for archival integrity)."""
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
