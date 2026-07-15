"""Tests for data module."""

from scifact_rag.data import (
    buildCorpusIndex,
    buildQueryIndex,
    checkForDuplicateIds,
    checkLeakage,
    loadQrels,
    validateExpectedCounts,
    validateQrelQueryIdsExist,
    validateSchema,
)


def _makeCorpusEntry(docId: str, text: str = "sample text", title: str = "sample title") -> dict:
    return {"_id": docId, "title": title, "text": text}


def _makeQueryEntry(qId: str, text: str = "sample query") -> dict:
    return {"_id": qId, "text": text}


class TestValidateSchema:
    def test_valid(self):
        corpus = [_makeCorpusEntry("d1"), _makeCorpusEntry("d2")]
        queries = [_makeQueryEntry("q1"), _makeQueryEntry("q2")]
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 2}}
        errors = validateSchema(corpus, queries, qrels)
        assert errors == []

    def test_missing_fields_corpus(self):
        corpus = [{"_id": "d1"}]  # missing title and text
        queries = [_makeQueryEntry("q1")]
        qrels = {}
        errors = validateSchema(corpus, queries, qrels)
        assert any("missing fields" in e for e in errors)

    def test_blank_text(self):
        corpus = [_makeCorpusEntry("d1", "")]
        queries = [_makeQueryEntry("q1")]
        qrels = {}
        errors = validateSchema(corpus, queries, qrels)
        assert any("blank text" in e for e in errors)

    def test_non_string_id(self):
        corpus = [{"_id": 123, "title": "t", "text": "hello"}]
        queries = [_makeQueryEntry("q1")]
        qrels = {}
        errors = validateSchema(corpus, queries, qrels)
        assert any("not a non-blank string" in e for e in errors)

    def test_non_positive_score(self):
        corpus = [_makeCorpusEntry("d1")]
        queries = [_makeQueryEntry("q1")]
        qrels = {"q1": {"d1": 0}}
        errors = validateSchema(corpus, queries, qrels)
        assert any("Non-positive" in e for e in errors)

    def test_unknown_corpus_doc(self):
        corpus = [_makeCorpusEntry("d1")]
        queries = [_makeQueryEntry("q1")]
        qrels = {"q1": {"d99": 1}}
        errors = validateSchema(corpus, queries, qrels)
        assert any("unknown" in e.lower() for e in errors)

    def test_non_string_title(self):
        errors = validateSchema(
            [{"_id": "d1", "title": None, "text": "valid text"}],
            [_makeQueryEntry("q1")],
            {"q1": {"d1": 1}},
        )
        assert any("title is not a string" in e for e in errors)


class TestValidateExpectedCounts:
    def test_counts_mismatch_reported(self):
        errors = validateExpectedCounts([], [], {}, {})
        assert len(errors) > 0


class TestCheckLeakage:
    def test_no_overlap(self):
        train = {"q1": {}, "q2": {}}
        test = {"q3": {}, "q4": {}}
        errors = checkLeakage(train, test)
        assert errors == []

    def test_overlap(self):
        train = {"q1": {}, "q2": {}}
        test = {"q2": {}, "q3": {}}
        errors = checkLeakage(train, test)
        assert len(errors) > 0


class TestCheckForDuplicateIds:
    def test_no_duplicates(self):
        errors = checkForDuplicateIds([{"_id": "a"}, {"_id": "b"}])
        assert errors == []

    def test_duplicates(self):
        errors = checkForDuplicateIds([{"_id": "a"}, {"_id": "a"}, {"_id": "c"}])
        assert len(errors) > 0
        assert "Duplicate" in errors[0]


class TestValidateQrelQueryIdsExist:
    def test_all_exist(self):
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        queryIds = {"q1", "q2", "q3"}
        errors = validateQrelQueryIdsExist(qrels, queryIds)
        assert errors == []

    def test_missing(self):
        qrels = {"q1": {"d1": 1}, "q_unknown": {"d2": 1}}
        queryIds = {"q1", "q2"}
        errors = validateQrelQueryIdsExist(qrels, queryIds)
        assert len(errors) > 0


class TestLoadQrels:
    def test_load_tsv(self, tmp_path):
        tsvPath = tmp_path / "qrels.tsv"
        tsvPath.write_text("q1\tc1\t1\nq1\tc2\t0\nq2\tc1\t2\n")
        qrels = loadQrels(tsvPath)
        assert qrels == {"q1": {"c1": 1, "c2": 0}, "q2": {"c1": 2}}

    def test_empty_file(self, tmp_path):
        tsvPath = tmp_path / "empty.tsv"
        tsvPath.write_text("")
        qrels = loadQrels(tsvPath)
        assert qrels == {}

    def test_malformed_row(self, tmp_path):
        tsvPath = tmp_path / "bad.tsv"
        tsvPath.write_text("q1\td1\n")
        import pytest

        with pytest.raises(ValueError, match="Malformed qrels row"):
            loadQrels(tsvPath)


class TestBuildIndex:
    def test_corpus_index(self):
        idx = buildCorpusIndex([{"_id": "d1"}, {"_id": "d2"}])
        assert idx == {"d1": 0, "d2": 1}

    def test_query_index(self):
        idx = buildQueryIndex([{"_id": "q1"}, {"_id": "q2"}])
        assert idx == {"q1": 0, "q2": 1}
