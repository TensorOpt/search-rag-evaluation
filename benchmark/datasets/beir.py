"""BeirDataset adapter for BEIR-format datasets (docs/architecture.md §3.2, §12 + docs/methodology.md §7).

Adapter deriving from the ``Dataset`` ABC (§3.2) over the BEIR on-disk layout: ``corpus.jsonl``
(``_id``, ``title``, ``text``), ``queries.jsonl`` (``_id``, ``text``) and ``qrels/<split>.tsv``
(header ``query-id``, ``corpus-id``, ``score``). FiQA is its first use; nothing here is specific to
it. Qrel scores are numeric and pass through as float gains (no label map).

Imports ``benchmark.common`` + stdlib (``csv``/``json``/``pathlib``); no backend/search (§11).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from benchmark.common.logging_setup import get_logger
from benchmark.common.models import (
    Document,
    FieldRole,
    FieldSchema,
    FieldSpec,
    Qrel,
    Query,
)
from benchmark.common.protocols import Dataset

logger = get_logger(__name__)

#: The split evaluated when the config names none: the one BEIR reports its results on.
DEFAULT_SPLIT = "test"
#: ``Dataset.version`` when the config names none (BEIR files carry no version).
DEFAULT_VERSION = "unversioned"

_QRELS_HEADER = ["query-id", "corpus-id", "score"]

#: BEIR field roles (§12): title and text both feed search_text, in this order.
_FIELD_SCHEMA = FieldSchema(
    fields=[
        FieldSpec("_id", FieldRole.ID),
        FieldSpec("title", FieldRole.SEMANTIC_SOURCE),
        FieldSpec("text", FieldRole.SEMANTIC_SOURCE),
    ],
    search_text_field="search_text",
    rerank_field="search_text",
)


def _read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line number, object)`` per non-blank line."""
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                yield line_number, json.loads(line)


def _read_records(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(_id, row)``; a missing, non-string or repeated ``_id`` raises ``ValueError``.

    A number would match no qrel (the TSV yields strings), and a repeated document id would make
    the index hold fewer documents than the corpus (``IndexNotReadyError``, §6).
    """
    seen: set[str] = set()
    for line_number, row in _read_jsonl(path):
        if "_id" not in row:
            raise ValueError(f"{path}:{line_number}: record has no _id")
        record_id = row["_id"]
        if not isinstance(record_id, str):
            # ValueError, not TypeError: a bad value in the file, like every other parse error.
            raise ValueError(f"{path}: _id {record_id!r} is not a string")  # noqa: TRY004
        if record_id in seen:
            raise ValueError(f"{path}: duplicate _id {record_id!r}")
        seen.add(record_id)
        yield record_id, row


def _string_field(row: Mapping[str, Any], name: str, path: Path) -> str:
    """``row[name]``, which must be a string (a ``null`` would be ranked as the word "None")."""
    if name not in row:
        raise ValueError(f"{path}: record {row['_id']!r} has no {name}")
    value = row[name]
    if not isinstance(value, str):
        # ValueError, not TypeError: a bad value in the file, like every other parse error.
        raise ValueError(f"{path}: record {row['_id']!r}: {name} is {value!r}, not a string")  # noqa: TRY004
    return value


class BeirDataset(Dataset):
    """BEIR-format dataset adapter deriving from the ``Dataset`` ABC (§3.2)."""

    def __init__(self, dataset_cfg: Mapping[str, Any]) -> None:
        if "path" not in dataset_cfg:
            raise ValueError("beir dataset config requires a 'path'")
        self._dir = Path(dataset_cfg["path"])
        self.split = str(dataset_cfg.get("split", DEFAULT_SPLIT))
        self.name = "beir"
        self.version = str(dataset_cfg.get("version", DEFAULT_VERSION))

    def queries(self) -> Iterable[Query]:
        """Yield the queries the split judges; ``queries.jsonl`` holds those of every split.

        An unjudged query has no ideal ranking to score against, and under the ``irrelevant``
        policy it would enter the nDCG mean as ``0`` (methodology.md §7).
        """
        judged = {qrel.query_id for qrel in self._read_qrels()[0]}
        path = self._dir / "queries.jsonl"
        for query_id, row in _read_records(path):
            if query_id in judged:
                yield Query(query_id=query_id, text=_string_field(row, "text", path))

    def documents(self) -> Iterator[Document]:
        """Stream one ``Document`` per corpus line, with the computed ``search_text`` (§5.1).

        An absent or ``null`` title is empty; a ``text`` that is not a string raises.
        """
        path = self._dir / "corpus.jsonl"
        for doc_id, row in _read_records(path):
            title = "" if row.get("title") is None else _string_field(row, "title", path)
            fields: dict[str, Any] = {"title": title, "text": _string_field(row, "text", path)}
            fields["search_text"] = self.build_search_text(fields, _FIELD_SCHEMA)
            yield Document(doc_id=doc_id, fields=fields)

    def qrels(self) -> Iterable[Qrel]:
        """Yield the split's judgements, ``gain = float(score)``.

        A judgement for a query that ``queries.jsonl`` lacks can never be evaluated: it is dropped,
        with a warning. One for a document that the corpus lacks is kept, so it still counts in the
        recall denominator.
        """
        qrels, dropped = self._read_qrels()
        if dropped:
            logger.warning(
                "split %r of %s: dropped %d qrel(s) naming a query that queries.jsonl lacks",
                self.split, self._dir, dropped,
            )
        yield from qrels

    def _read_qrels(self) -> tuple[list[Qrel], int]:
        """The split's qrels and the number dropped; silent, so only ``qrels()`` warns."""
        known = {query_id for query_id, _row in _read_records(self._dir / "queries.jsonl")}
        path = self._dir / "qrels" / f"{self.split}.tsv"
        qrels: list[Qrel] = []
        dropped = 0
        with path.open(encoding="utf-8", newline="") as handle:
            rows = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = next(rows, None)
            if header != _QRELS_HEADER:
                raise ValueError(f"{path}: header is {header!r}, expected {_QRELS_HEADER!r}")
            for row in rows:
                if not "".join(row).strip():
                    continue
                where = f"{path}:{rows.line_num}"
                if len(row) != len(_QRELS_HEADER):
                    raise ValueError(f"{where}: expected {len(_QRELS_HEADER)} columns, got {row!r}")
                query_id, doc_id, score = row
                try:
                    gain = float(score)
                except ValueError as error:
                    raise ValueError(f"{where}: score {score!r} is not a number") from error
                # NaN is the evaluator's "unjudged" (methodology.md §7), so it cannot be a grade.
                if not math.isfinite(gain):
                    raise ValueError(f"{where}: score {score!r} is not finite")
                if query_id not in known:
                    dropped += 1
                    continue
                qrels.append(Qrel(query_id=query_id, doc_id=doc_id, gain=gain))
        return qrels, dropped

    def field_schema(self) -> FieldSchema:
        return _FIELD_SCHEMA
