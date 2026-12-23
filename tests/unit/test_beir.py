"""Unit tests for benchmark.datasets.beir (docs/architecture.md §3.2, §12 + docs/methodology.md §7).

All against the synthetic ``tests/fixtures/beir_sample`` (BEIR layout): no download, no ES, no
provider calls.
"""

from __future__ import annotations

import logging
import math
import types
from pathlib import Path

import pytest

from benchmark.common.models import Document, FieldRole, Qrel, Query
from benchmark.common.protocols import Dataset
from benchmark.config import DATASET_TARGETS, load_config, load_dataset
from benchmark.datasets.beir import BeirDataset

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "beir_sample"


@pytest.fixture
def dataset() -> BeirDataset:
    return BeirDataset({"path": str(FIXTURE)})


def test_derives_from_dataset_abc(dataset: BeirDataset) -> None:
    assert issubclass(BeirDataset, Dataset)
    assert isinstance(dataset, Dataset)


def test_name_version_and_default_split(dataset: BeirDataset) -> None:
    assert dataset.name == "beir"
    assert dataset.version == "unversioned"
    assert dataset.split == "test"
    assert BeirDataset({"path": str(FIXTURE), "version": "2018"}).version == "2018"


def test_path_required() -> None:
    with pytest.raises(ValueError, match="path"):
        BeirDataset({})


def test_queries_are_those_judged_in_the_split(dataset: BeirDataset) -> None:
    # q4 has no qrels in test.tsv, so it is not evaluated; non-ASCII text survives.
    assert list(dataset.queries()) == [
        Query(query_id="q1", text="what is an index fund?"),
        Query(query_id="q2", text="Wie hoch sind die Zinsen für 100 €?"),
        Query(query_id="q3", text="does a savings account pay interest?"),
    ]


def test_split_selects_qrels_and_queries() -> None:
    dev = BeirDataset({"path": str(FIXTURE), "split": "dev"})
    assert [q.query_id for q in dev.queries()] == ["q4"]
    assert list(dev.qrels()) == [Qrel(query_id="q4", doc_id="d2", gain=1.0)]


def test_missing_split_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        list(BeirDataset({"path": str(FIXTURE), "split": "train"}).qrels())


def test_documents_stream_the_whole_corpus(dataset: BeirDataset) -> None:
    stream = dataset.documents()
    assert isinstance(stream, types.GeneratorType)
    docs = list(stream)
    assert all(isinstance(doc, Document) for doc in docs)
    assert [doc.doc_id for doc in docs] == ["d1", "d2", "d3", "d4"]


def test_search_text_is_title_then_text(dataset: BeirDataset) -> None:
    docs = {doc.doc_id: doc for doc in dataset.documents()}
    assert docs["d1"].fields == {
        "title": "Index funds",
        "text": "An index fund tracks a market index.",
        "search_text": "Index funds\nAn index fund tracks a market index.",
    }
    assert docs["d4"].fields["search_text"] == (
        "Épargne — Zinsen\nLe taux est de 3 % ; 利息は毎月支払われます。 Überweisung in €."
    )


@pytest.mark.parametrize("doc_id", ["d2", "d3"])  # empty title / no title key
def test_document_without_title(dataset: BeirDataset, doc_id: str) -> None:
    fields = {doc.doc_id: doc for doc in dataset.documents()}[doc_id].fields
    assert fields["title"] == ""
    assert fields["search_text"] == "\n" + fields["text"]  # the §5.1 join, unmodified


def test_qrel_scores_pass_through_as_float_gains(dataset: BeirDataset) -> None:
    gains = {(q.query_id, q.doc_id): q.gain for q in dataset.qrels()}
    assert all(isinstance(gain, float) for gain in gains.values())
    assert gains[("q1", "d1")] == pytest.approx(2.0)
    assert gains[("q1", "d2")] == pytest.approx(1.0)
    assert gains[("q1", "d3")] == pytest.approx(0.0)  # judged irrelevant, kept
    assert dataset.gain_mapping() == {}


def test_qrel_naming_a_missing_document_is_kept(dataset: BeirDataset) -> None:
    # It still counts in the recall denominator R (the system could not retrieve it).
    assert Qrel("q2", "d-missing", 1.0) in list(dataset.qrels())


def test_qrel_naming_a_missing_query_is_dropped_with_a_warning(
    dataset: BeirDataset, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        qrels = list(dataset.qrels())
    assert "q-missing" not in {q.query_id for q in qrels}
    assert len(qrels) == 6
    assert "1 qrel" in caplog.text


def test_dropped_qrels_are_warned_about_once_per_run(
    dataset: BeirDataset, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        list(dataset.queries())  # the runner reads both
        list(dataset.qrels())
    assert caplog.text.count("dropped") == 1


def _write_beir(
    root: Path,
    *,
    corpus: str = '{"_id": "d1", "title": "t", "text": "x"}\n',
    queries: str = '{"_id": "q1", "text": "y"}\n',
    qrels: str = "q1\td1\t1\n",
) -> BeirDataset:
    (root / "qrels").mkdir()
    (root / "corpus.jsonl").write_text(corpus, encoding="utf-8")
    (root / "queries.jsonl").write_text(queries, encoding="utf-8")
    header = "query-id\tcorpus-id\tscore\n"
    (root / "qrels" / "test.tsv").write_text(header + qrels, encoding="utf-8")
    return BeirDataset({"path": str(root)})


def test_null_title_is_an_absent_title(tmp_path: Path) -> None:
    data = _write_beir(tmp_path, corpus='{"_id": "d1", "title": null, "text": "x"}\n')
    (doc,) = data.documents()
    assert doc.fields == {"title": "", "text": "x", "search_text": "\nx"}


def test_null_document_text_raises(tmp_path: Path) -> None:
    data = _write_beir(tmp_path, corpus='{"_id": "d7", "title": "t", "text": null}\n')
    with pytest.raises(ValueError, match="d7.*text"):
        list(data.documents())


def test_document_without_id_raises_with_file_and_line(tmp_path: Path) -> None:
    data = _write_beir(tmp_path, corpus='{"_id": "d1", "text": "x"}\n\n{"text": "y"}\n')
    with pytest.raises(ValueError, match=r"corpus\.jsonl:3: record has no _id"):
        list(data.documents())


def test_document_without_text_raises_naming_it(tmp_path: Path) -> None:
    data = _write_beir(tmp_path, corpus='{"_id": "d7", "title": "t"}\n')
    with pytest.raises(ValueError, match=r"corpus\.jsonl: record 'd7' has no text"):
        list(data.documents())


def test_duplicate_document_id_raises(tmp_path: Path) -> None:
    row = '{"_id": "d7", "text": "x"}\n'
    data = _write_beir(tmp_path, corpus=row + row)
    with pytest.raises(ValueError, match="duplicate.*d7"):
        list(data.documents())


@pytest.mark.parametrize("method", ["queries", "qrels"])
def test_duplicate_query_id_raises(tmp_path: Path, method: str) -> None:
    row = '{"_id": "q1", "text": "y"}\n'
    data = _write_beir(tmp_path, queries=row + row)
    with pytest.raises(ValueError, match="duplicate.*q1"):
        list(getattr(data, method)())


@pytest.mark.parametrize("method", ["queries", "qrels"])
def test_non_string_query_id_raises(tmp_path: Path, method: str) -> None:
    data = _write_beir(tmp_path, queries='{"_id": 1, "text": "y"}\n', qrels="1\td1\t1\n")
    with pytest.raises(ValueError, match="_id"):
        list(getattr(data, method)())


def test_non_string_document_id_raises(tmp_path: Path) -> None:
    data = _write_beir(tmp_path, corpus='{"_id": 1, "text": "x"}\n')
    with pytest.raises(ValueError, match="_id"):
        list(data.documents())


def test_blank_qrels_lines_are_skipped(tmp_path: Path) -> None:
    data = _write_beir(tmp_path, qrels="\nq1\td1\t1\n\n")
    assert list(data.qrels()) == [Qrel("q1", "d1", 1.0)]


@pytest.mark.parametrize("row", ["q1\td1\n", "q1\td1\thigh\n", "q1\td1\tnan\n", "q1\td1\tinf\n"])
def test_bad_qrels_row_raises_with_file_and_line(tmp_path: Path, row: str) -> None:
    data = _write_beir(tmp_path, qrels=row)
    with pytest.raises(ValueError, match=r"test\.tsv:2"):
        list(data.qrels())


def test_quotes_in_ids_are_literal(tmp_path: Path) -> None:
    data = _write_beir(tmp_path, qrels='q1\t"d5"\t1\n')
    assert [q.doc_id for q in data.qrels()] == ['"d5"']


@pytest.mark.parametrize("content", ["q1\td1\t1\n", "query-id\tscore\tcorpus-id\n", ""])
def test_unexpected_qrels_header_raises(tmp_path: Path, content: str) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels" / "test.tsv").write_text(content, encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text('{"_id": "q1", "text": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        list(BeirDataset({"path": str(tmp_path)}).qrels())


def test_blank_jsonl_lines_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id": "d1", "title": "t", "text": "x"}\n\n', encoding="utf-8"
    )
    assert [d.doc_id for d in BeirDataset({"path": str(tmp_path)}).documents()] == ["d1"]


def test_field_schema(dataset: BeirDataset) -> None:
    schema = dataset.field_schema()
    assert [(spec.name, spec.role) for spec in schema.fields] == [
        ("_id", FieldRole.ID),
        ("title", FieldRole.SEMANTIC_SOURCE),
        ("text", FieldRole.SEMANTIC_SOURCE),
    ]
    assert schema.search_text_field == schema.rerank_field == "search_text"


def test_config_dispatch() -> None:
    assert DATASET_TARGETS["beir"] == "benchmark.datasets.beir:BeirDataset"
    assert isinstance(load_dataset({"name": "beir", "path": str(FIXTURE)}), BeirDataset)


def test_shipped_fiqa_config(monkeypatch: pytest.MonkeyPatch, repo_root: Path) -> None:
    monkeypatch.setenv("COHERE_KEY", "co-test")
    monkeypatch.setenv("ES_URL", "http://localhost:9200")
    cfg = load_config(repo_root / "config.fiqa.yaml")
    wands = load_config(repo_root / "config.yaml")

    dataset = load_dataset(cfg.dataset)
    assert isinstance(dataset, BeirDataset)
    assert (dataset.split, dataset.version) == ("test", "2018")
    # FiQA is expected to judge positives only: condensing would then drop every non-relevant result
    # (methodology.md §7).
    assert cfg.metrics.unjudged == "irrelevant"
    assert math.isclose(cfg.metrics.relevance_threshold, 0.5, abs_tol=1e-6)
    # Its own index, and otherwise the same experiment as the WANDS one.
    assert cfg.indexer["index"] != wands.indexer["index"]
    assert cfg.services == wands.services
    assert cfg.pipelines() == wands.pipelines()
    assert cfg.stats == wands.stats
    assert (cfg.cutoff, cfg.top_k, cfg.cache) == (wands.cutoff, wands.top_k, wands.cache)
    assert cfg.indexer["provider"] == wands.indexer["provider"]
    assert cfg.indexer["settings"] == wands.indexer["settings"]
