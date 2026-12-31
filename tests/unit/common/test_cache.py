"""Persistent inference/result cache tests (docs/architecture.md §5.5).

The DIRECT wrapper unit tests here are the real key-correctness guards (§11): they use COUNTING
FAKES whose output is DERIVED from the keyed fields — an embedder vector from
``sha256(provider|model_id|endpoint|mode|dims|text)``, a rerank score from
``sha256(provider|model_id|endpoint|query|doc)``, a searcher list from ``query`` + ``top_k`` — so a
dropped key field changes a returned number and the key-sensitivity tests actually BITE. We do NOT
reuse the position-dependent ``test_runner.FakeEmbedder`` / input-ignoring conftest ``FakeSearcher``
(they violate the pure-function-of-input premise the cache relies on).

Float assertions use ``np.isclose``/``np.allclose`` with a NAMED tolerance (CLAUDE.md).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Self, Sequence
from unittest.mock import MagicMock

import numpy as np
import pytest

from benchmark import config
from benchmark.common import cache as cache_module
from benchmark.common.cache import (
    CachingEmbedder,
    CachingRerankClient,
    CachingSearcher,
    DiskCache,
    embedding_key,
)
from benchmark.common.models import ScoredDoc
from benchmark.common.protocols import Embedder, RerankClient, Searcher
from benchmark.io_csv import write_run_config
from benchmark.providers import inference as providers
from benchmark.providers.inference import ProviderError
from tests.unit.fake_proxy import FakeProxy

#: Named tolerance for exact-round-trip float assertions (CLAUDE.md — never test float ==).
ZERO_ABS_TOL = 1e-6


# --- counting fakes (output derived from the keyed fields) ------------------------------------


class CountingEmbedder(Embedder):
    """Vectors derived from provider|model_id|endpoint|mode|dims|text; ``calls`` per computed item."""

    def __init__(
        self, *, provider: str, model_id: str, endpoint: str | None, dims: int | None, dim: int = 4
    ) -> None:
        self.id = "fake"
        self.calls = 0
        self._provider, self._model_id = provider, model_id
        self._endpoint, self._dims, self._dim = endpoint, dims, dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "query")

    def _embed(self, texts: Sequence[str], mode: str) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            self.calls += 1
            material = "|".join(
                [self._provider, self._model_id, str(self._endpoint), mode, str(self._dims), text]
            )
            digest = hashlib.sha256(material.encode("utf-8")).digest()
            out.append([digest[i] / 255.0 for i in range(self._dim)])
        return out


def _make_embedder(
    cache: DiskCache,
    *,
    provider: str = "cohere",
    model_id: str = "m",
    endpoint: str | None = None,
    dims: int | None = None,
    dim: int = 4,
) -> tuple[CachingEmbedder, CountingEmbedder]:
    """A (CachingEmbedder, inner CountingEmbedder) pair sharing the SAME keyed fields."""
    inner = CountingEmbedder(provider=provider, model_id=model_id, endpoint=endpoint, dims=dims, dim=dim)
    wrapped = CachingEmbedder(
        inner, cache, provider=provider, model_id=model_id, endpoint=endpoint, dims=dims
    )
    return wrapped, inner


class CountingReranker(RerankClient):
    """Scores derived from provider|model_id|endpoint|query|doc; records the docs each call saw."""

    def __init__(self, *, provider: str, model_id: str, endpoint: str | None) -> None:
        self.seen: list[list[str]] = []
        self._provider, self._model_id, self._endpoint = provider, model_id, endpoint

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        self.seen.append(list(documents))
        return [self.score(query, doc) for doc in documents]

    def score(self, query: str, doc: str) -> float:
        material = "|".join([self._provider, self._model_id, str(self._endpoint), query, doc])
        return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:4], "big") / 2**32


class CountingSearcher(Searcher):
    """Ranked list derived from query + top_k; records each query searched."""

    def __init__(self) -> None:
        self.searched: list[str] = []

    def search(self, query: str, *, top_k: int) -> list[ScoredDoc]:
        return self.bulk_search([query], top_k=top_k)[0]

    def bulk_search(self, queries: Sequence[str], *, top_k: int) -> list[list[ScoredDoc]]:
        out: list[list[ScoredDoc]] = []
        for query in queries:
            self.searched.append(query)
            out.append([ScoredDoc(f"{query}#{i}", 1.0 / (i + 1)) for i in range(top_k)])
        return out


# --- DiskCache store tests ----------------------------------------------------------


def test_store_roundtrip(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    cache.set_many({"a": [1.0, 2.0], "b": 3.5, "c": [["d1", 0.5]]})
    got = cache.get_many(["a", "b", "c"])
    assert np.allclose(got["a"], [1.0, 2.0], rtol=0.0, atol=ZERO_ABS_TOL)
    assert np.isclose(got["b"], 3.5, rtol=0.0, atol=ZERO_ABS_TOL)
    assert got["c"][0][0] == "d1"
    assert np.isclose(got["c"][0][1], 0.5, rtol=0.0, atol=ZERO_ABS_TOL)
    cache.close()


def test_store_get_many_empty_is_noop(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    assert cache.get_many([]) == {}  # never a `WHERE k IN ()`
    cache.close()


def test_store_chunks_over_999_keys(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    items = {f"k{i}": [float(i)] for i in range(1500)}  # > the 999 SQLite var cap and > _CHUNK_SIZE
    cache.set_many(items)
    got = cache.get_many(list(items))
    assert len(got) == 1500
    assert np.allclose(got["k1234"], [1234.0], rtol=0.0, atol=ZERO_ABS_TOL)
    cache.close()


def test_stored_value_is_byte_exact_json(tmp_path) -> None:
    """The load-bearing guarantee is byte-identical persistence: the string stored for a computed
    vector is byte-for-byte ``json.dumps(vector)`` (a str ==, NOT a float ==) — so a hit re-serves
    the exact value a miss computed (the cache-on ≡ cache-off byte-identity foundation, §2/§10)."""
    cache = DiskCache(str(tmp_path))
    wrapped, _ = _make_embedder(cache)
    vector = wrapped.embed_queries(["byte-exact"])[0]
    key = embedding_key("cohere", "m", None, "query", None, "byte-exact")
    (raw,) = cache._conn.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
    assert raw == json.dumps(vector)  # exact round-trip: persisted bytes == the value's JSON
    cache.close()


# --- #1 no recompute on repeat ----------------------------------------------------------------


def test_no_recompute_on_repeat(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    wrapped, inner = _make_embedder(cache)
    first = wrapped.embed_queries(["a", "b"])
    second = wrapped.embed_queries(["a", "b"])
    assert inner.calls == 2  # each text computed ONCE, not 4
    for f, s in zip(first, second):
        assert np.allclose(f, s, rtol=0.0, atol=ZERO_ABS_TOL)
    cache.close()


# --- #2 partial-hit rerank --------------------------------------------------------------------


def test_partial_hit_rerank(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    inner = CountingReranker(provider="cohere", model_id="rr", endpoint=None)
    wrapped = CachingRerankClient(inner, cache, provider="cohere", model_id="rr", endpoint=None)
    query = "sofa"
    pre = wrapped.rerank_scores(query, ["d1", "d3"])  # pre-populate d1, d3
    inner.seen.clear()

    scores = wrapped.rerank_scores(query, ["d1", "d2", "d3"])
    assert inner.seen == [["d2"]]  # ONLY the miss reached the inner
    assert len(scores) == 3  # aligned 1:1 to input
    assert np.isclose(scores[0], pre[0], rtol=0.0, atol=ZERO_ABS_TOL)  # d1 from cache
    assert np.isclose(scores[2], pre[1], rtol=0.0, atol=ZERO_ABS_TOL)  # d3 from cache
    assert np.isclose(scores[1], inner.score(query, "d2"), rtol=0.0, atol=ZERO_ABS_TOL)  # d2 fresh
    cache.close()


# --- #3 key sensitivity — every field ---------------------------------------------------------


def test_key_sensitivity_every_field(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    text = "hello"
    base = dict(provider="cohere", model_id="m", endpoint=None, dims=None)

    w0, i0 = _make_embedder(cache, **base)
    v0 = w0.embed_queries([text])[0]
    assert i0.calls == 1  # cold miss

    # Vary one field at a time -> distinct key -> miss (both computed) -> different vector.
    for field, value in [
        ("provider", "voyage"),
        ("model_id", "other"),
        ("endpoint", "https://proxy"),
        ("dims", 256),
    ]:
        w, inner = _make_embedder(cache, **{**base, field: value})
        v = w.embed_queries([text])[0]
        assert inner.calls == 1, f"expected a miss when {field!r} changed"
        assert not np.allclose(v, v0, rtol=0.0, atol=ZERO_ABS_TOL), f"key ignored {field!r}"

    # mode: the SAME text embeds differently as document vs query (input_type is captured).
    w_doc, i_doc = _make_embedder(cache, **base)
    v_doc = w_doc.embed_documents([text])[0]
    assert i_doc.calls == 1  # query entry does not serve a document request
    assert not np.allclose(v_doc, v0, rtol=0.0, atol=ZERO_ABS_TOL)

    # dims 256 vs 512 are distinct keys (OpenAI truncation param).
    w256, i256 = _make_embedder(cache, **{**base, "dims": 256})
    w512, i512 = _make_embedder(cache, **{**base, "dims": 512})
    v256 = w256.embed_queries(["dimtext"])[0]
    v512 = w512.embed_queries(["dimtext"])[0]
    assert i256.calls == 1 and i512.calls == 1
    assert not np.allclose(v256, v512, rtol=0.0, atol=ZERO_ABS_TOL)
    cache.close()


# --- #4 alignment with duplicates -------------------------------------------------------------


def test_alignment_with_duplicates(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    wrapped, inner = _make_embedder(cache)
    result = wrapped.embed_documents(["a", "a", "b"])
    assert inner.calls == 2  # inner sees a and b ONCE each (dedup)
    assert len(result) == 3
    assert np.allclose(result[0], result[1], rtol=0.0, atol=ZERO_ABS_TOL)  # positions 0,1 identical
    assert not np.allclose(result[0], result[2], rtol=0.0, atol=ZERO_ABS_TOL)
    cache.close()


# --- #5 persistence across a fresh instance ---------------------------------------------------


def test_persistence_across_instances(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    wrapped, inner = _make_embedder(cache)
    v1 = wrapped.embed_queries(["persist"])[0]
    assert inner.calls == 1
    cache.close()

    cache2 = DiskCache(str(tmp_path))  # new instance, SAME dir (simulates a new run)
    wrapped2, inner2 = _make_embedder(cache2)
    v2 = wrapped2.embed_queries(["persist"])[0]
    assert inner2.calls == 0  # served from disk — no inner call
    assert np.allclose(v1, v2, rtol=0.0, atol=ZERO_ABS_TOL)
    cache2.close()


# --- #7 corrupt entry -> FAIL FAST (raises, never a silent miss) ------------------------------


def test_corrupt_entry_raises(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    key = embedding_key("cohere", "m", None, "query", None, "corrupt-me")
    cache._conn.execute("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (key, "not json{{"))
    cache._conn.commit()

    # The store only ever writes valid JSON, so a corrupt value is an integrity failure -> fail fast
    # (§2/§7), never a silent miss + recompute that would hide a compromised cache behind a slowdown.
    with pytest.raises(RuntimeError, match="corrupt value"):
        cache.get_many([key])
    cache.close()


# --- #8 RateLimiter untouched on a hit (zero inner calls => zero acquire) ----------------------


def test_no_inner_call_on_hit(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    wrapped, inner = _make_embedder(cache)
    wrapped.embed_queries(["warm"])  # populate
    inner.calls = 0
    wrapped.embed_queries(["warm"])  # a full hit
    assert inner.calls == 0  # inner (and thus RateLimiter.acquire) is never called (§8)
    cache.close()


# --- shared-leaf recompute-once ---------------------------------------------------------------


def test_s1_shared_leaf_recompute_once(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    inner = CountingSearcher()
    searcher = CachingSearcher(inner, cache, index_version="uuid:4", identity="match:search_text")
    first = searcher.bulk_search(["chair", "table"], top_k=3)
    second = searcher.bulk_search(["chair", "table"], top_k=3)  # mimics a second variant sharing the leaf
    assert inner.searched == ["chair", "table"]  # each query searched ONCE
    for lf, ls in zip(first, second):
        assert [d.doc_id for d in lf] == [d.doc_id for d in ls]
        for a, b in zip(lf, ls):
            assert np.isclose(a.score, b.score, rtol=0.0, atol=ZERO_ABS_TOL)
    cache.close()


# --- bulk_search partial miss -----------------------------------------------------------------


def test_s2_partial_miss(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    inner = CountingSearcher()
    searcher = CachingSearcher(inner, cache, index_version="uuid:4", identity="id")
    searcher.bulk_search(["q1", "q3"], top_k=2)  # pre-populate q1, q3
    inner.searched.clear()

    out = searcher.bulk_search(["q1", "q2", "q3"], top_k=2)
    assert inner.searched == ["q2"]  # ONLY the miss reached the inner
    assert [[d.doc_id for d in lst] for lst in out] == [
        ["q1#0", "q1#1"],
        ["q2#0", "q2#1"],
        ["q3#0", "q3#1"],
    ]  # aligned to input
    cache.close()


# --- key sensitivity — every field (the staleness guard) --------------------------------------


def test_s3_key_sensitivity(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    query = "chair"

    def run(index_version: str, identity: str, top_k: int) -> CountingSearcher:
        inner = CountingSearcher()
        CachingSearcher(inner, cache, index_version=index_version, identity=identity).bulk_search(
            [query], top_k=top_k
        )
        return inner

    assert run("uuid:4", "match:st", 3).searched == [query]  # cold miss (baseline)
    assert run("uuid:5", "match:st", 3).searched == [query]  # new doc_count -> miss
    assert run("other:4", "match:st", 3).searched == [query]  # new uuid -> miss
    assert run("uuid:4", "knn:field", 3).searched == [query]  # new identity -> miss
    assert run("uuid:4", "match:st", 5).searched == [query]  # new top_k -> miss
    assert run("uuid:4", "match:st", 3).searched == []  # identical tuple -> HIT (no search)
    cache.close()


# --- ScoredDoc round-trip ---------------------------------------------------------------------


def test_s4_scoreddoc_roundtrip(tmp_path) -> None:
    cache = DiskCache(str(tmp_path))
    first = CachingSearcher(
        CountingSearcher(), cache, index_version="uuid:4", identity="id"
    ).bulk_search(["sofa"], top_k=4)[0]

    inner2 = CountingSearcher()
    second = CachingSearcher(
        inner2, cache, index_version="uuid:4", identity="id"
    ).bulk_search(["sofa"], top_k=4)[0]

    assert inner2.searched == []  # served from cache
    assert [d.doc_id for d in first] == [d.doc_id for d in second]
    for rank, doc in enumerate(second):  # scores survive the ScoredDoc -> [id, score] -> ScoredDoc trip
        assert doc.doc_id == f"sofa#{rank}"
        assert np.isclose(doc.score, 1.0 / (rank + 1), rtol=0.0, atol=ZERO_ABS_TOL)
    cache.close()


# --- #6 disable bypasses entirely (no wrap; embed + searcher factories) ------------------------


def test_disable_bypasses_embedder_factory() -> None:
    from benchmark.config import EmbedderCfg, Services, make_embedders

    services = Services(
        embedders={"co": EmbedderCfg("co", "cohere", {"api_key": "k", "model_id": "embed-english-v3.0"})},
        rerankers={},
        searchers={},
    )
    out = make_embedders(services, cache=None)  # no cache -> bare connector, no wrapping (no store opened)
    assert not isinstance(out["co"], CachingEmbedder)


def test_disable_bypasses_searcher_factory() -> None:
    from benchmark.common.models import IndexMapping
    from benchmark.providers.elasticsearch import LexicalSearcher, build_searchers

    indexer_cfg = {"provider": "elasticsearch", "index": "x", "settings": {"url": "http://localhost:9200"}}
    mapping = IndexMapping("x", "search_text", {}, {"properties": {}})
    # cache=None -> bare LexicalSearcher, no index-fingerprint fetch (offline: the ES client is lazy).
    out = build_searchers(indexer_cfg, mapping, [("bm25", "lexical", None)], embedders={}, cache=None)
    assert isinstance(out["bm25"], LexicalSearcher)
    assert not isinstance(out["bm25"], CachingSearcher)


# --- #9 runner plumbing / no-crash (NOT a key-correctness guard, §11) --------------------------


def test_runner_plumbing_cache_enabled(monkeypatch, tmp_path) -> None:
    """open_cache -> make_*(cache=...) -> close wires up and writes artifacts without crashing.

    Under the runner fakes the wrappers are OFF the hot path (§11 caveat) — this only proves the
    plumbing: a real sqlite cache is opened, threaded through the factories, and closed.
    """
    import dataclasses

    from benchmark.config import CacheCfg, PipelineCfg
    from benchmark.runner import ExperimentRunner
    from tests.unit.test_runner import _config, patch_runner_factories

    patch_runner_factories(monkeypatch)
    ts = "20260707T120000Z"
    cache_dir = tmp_path / ".cache"
    cfg = _config(
        variants=[PipelineCfg("semantic_e5", ("semantic_e5",), None, None, None)], timestamp=ts
    )
    cfg = dataclasses.replace(cfg, cache=CacheCfg(enabled=True, dir=str(cache_dir)))

    ExperimentRunner().run(cfg, output_dir=str(tmp_path))

    assert (tmp_path / f"metrics_{ts}.csv").exists()  # completed + wrote artifacts
    assert (cache_dir / "inference.sqlite").exists()  # cache opened (and closed) without error


# --- config surface: resolve_config parsing + open_cache (docs/architecture.md §5.5) --------

_MINIMAL_RAW = {
    "dataset": {"name": "wands", "path": "./x"},
    "indexer": {"provider": "elasticsearch", "index": "x", "settings": {"url": "http://localhost:9200"}},
    "services": [{"searcher": {"name": "bm25", "provider": "elasticsearch", "kind": "lexical"}}],
    "pipelines": {"baseline": {"retriever": "bm25"}, "variants": {}},
    "stats": {"seed": 1},
    "cutoff": 10,
    "top_k": 50,
}


def test_resolve_config_parses_cache_block() -> None:
    from benchmark.config import resolve_config

    cfg = resolve_config({**_MINIMAL_RAW, "cache": {"enabled": True, "dir": "/tmp/xyz"}})
    assert cfg.cache.enabled is True
    assert cfg.cache.dir == "/tmp/xyz"


def test_resolve_config_cache_default_off_when_absent() -> None:
    from benchmark.config import resolve_config

    cfg = resolve_config(dict(_MINIMAL_RAW))  # no `cache` block -> disabled cold run
    assert cfg.cache.enabled is False
    assert cfg.cache.dir == ".cache"


def test_open_cache_disabled_returns_none() -> None:
    from benchmark.config import CacheCfg, open_cache

    assert open_cache(CacheCfg(enabled=False)) is None  # true bypass — no file opened


def test_open_cache_enabled_opens(tmp_path) -> None:
    from benchmark.config import CacheCfg, open_cache

    cache = open_cache(CacheCfg(enabled=True, dir=str(tmp_path / ".cache")))
    assert cache is not None
    cache.close()


def test_open_cache_corrupt_db_raises(tmp_path) -> None:
    from benchmark.config import CacheCfg, open_cache

    cache_dir = tmp_path / ".cache"
    cache_dir.mkdir()
    # A non-sqlite file where inference.sqlite is expected -> sqlite3.DatabaseError on open. An
    # ENABLED cache that cannot open FAILS FAST (§7) — never a silent cacheless degrade.
    (cache_dir / "inference.sqlite").write_bytes(b"this is not a sqlite database file at all")
    with pytest.raises(RuntimeError, match="unusable"):
        open_cache(CacheCfg(enabled=True, dir=str(cache_dir)))


# --- entries of a service behind a caching proxy (§5.5) ----------------------------------------

#: 2027-01-02T03:04:05Z in Unix seconds, and that text.
_DATE = 1798859045.0
_DATE_TEXT = "2027-01-02T03:04:05Z"


@pytest.fixture
def proxy(local_http: None, tmp_path: Path) -> Iterator[FakeProxy]:
    fake = FakeProxy()
    fake.layer("tok-one")
    yield fake
    fake.close()


def _embedder_cfg(proxy: FakeProxy, name: str = "p", token: str = "tok-one", **settings: Any) -> Any:
    merged = {"api_key": token, "model_id": "m", "base_url": f"{proxy.url}/v1/embeddings", **settings}
    return config.EmbedderCfg(name, "openai", merged)


def _reranker_cfg(proxy: FakeProxy, name: str = "rr", token: str = "tok-one") -> Any:
    settings = {"api_key": token, "model_id": "m", "base_url": f"{proxy.url}/v2/rerank"}
    return config.RerankerCfg(name, "cohere", settings)


def _services_of(*connectors: Any) -> Any:
    return config.Services(
        embedders={c.name: c for c in connectors if isinstance(c, config.EmbedderCfg)},
        rerankers={c.name: c for c in connectors if isinstance(c, config.RerankerCfg)},
        searchers={},
    )


class _Run:
    """One run: the cache opened once, the wrapped embedders over it."""

    def __init__(
        self, proxy: FakeProxy, directory: Path, *embedders: Any,
        offline: bool = False, proxy_url: str | None = "proxy", now: float | None = None,
    ) -> None:
        services = _services_of(*(embedders or (_embedder_cfg(proxy),)))
        cache_cfg = config.CacheCfg(
            enabled=True, dir=str(directory), proxy_url=proxy.url if proxy_url == "proxy" else proxy_url
        )
        with pytest.MonkeyPatch.context() as patch:
            if now is not None:
                patch.setattr(cache_module.time, "time", lambda: now)
            opened = config.open_cache(cache_cfg, services, offline=offline)
        assert opened is not None
        self.cache = opened
        if now is not None:
            self.cache.clock = lambda: now
        self.embedders = config.make_embedders(services, cache=self.cache)
        self.rerankers = config.make_rerankers(services, cache=self.cache)

    def embed(self, *texts: str, name: str = "p") -> list[list[float]]:
        return self.embedders[name].embed_queries(list(texts))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.cache.close()


def _rows(directory: Path, table: str) -> list[tuple[Any, ...]]:
    with contextlib.closing(sqlite3.connect(directory / "inference.sqlite")) as conn:
        return conn.execute(f"SELECT * FROM {table}").fetchall()


def test_old_cache_file_keeps_direct_entries(tmp_path: Path) -> None:
    with contextlib.closing(sqlite3.connect(tmp_path / "inference.sqlite")) as conn, conn:
        conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT NOT NULL) WITHOUT ROWID")
        conn.execute("INSERT INTO kv VALUES ('key', '[1.0]')")
    with contextlib.closing(DiskCache(str(tmp_path))) as store:
        assert store.get_many(["key"]) == {"key": [1.0]}


def test_direct_service_uses_kv_as_before(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = None
    with _Run(proxy, tmp_path, proxy_url=None) as run:
        assert run.embed("a") == run.embed("a")
    assert proxy.embedded == ["a"] and proxy.state_calls == 0
    assert len(_rows(tmp_path, "kv")) == 1 and _rows(tmp_path, "proxied") == []


def test_proxied_entry_has_namespace_and_expiry(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = _DATE_TEXT
    with _Run(proxy, tmp_path, now=_DATE - 10) as run:
        run.embed("a")
    (row,) = _rows(tmp_path, "proxied")
    assert row[:3] == (proxy.url, "ly_a", "e1") and row[5] == int(_DATE)
    assert _rows(tmp_path, "kv") == []


@pytest.mark.parametrize("header", [None, "soon"], ids=["absent", "malformed"])
def test_response_without_expiry_is_used_and_not_kept(
    proxy: FakeProxy, tmp_path: Path, header: str | None
) -> None:
    proxy.expires = header
    with _Run(proxy, tmp_path) as run:
        assert run.embed("a") == [proxy.vector("a")]
        run.embed("a")
    assert proxy.embedded == ["a", "a"] and _rows(tmp_path, "proxied") == []


def test_never_is_kept(proxy: FakeProxy, tmp_path: Path) -> None:
    for _ in range(2):
        with _Run(proxy, tmp_path) as run:
            run.embed("a")
    assert proxy.embedded == ["a"] and _rows(tmp_path, "proxied")[0][5] is None


def test_batch_gets_the_earliest_date(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = _DATE_TEXT
    embedder = _embedder_cfg(proxy, batch_size=1)
    with _Run(proxy, tmp_path, embedder, now=_DATE - 10) as run:
        original = proxy.vector

        def later_answers_never_expire(text: str) -> list[float]:
            if text == "b":
                proxy.expires = "never"
            return original(text)

        proxy.vector = later_answers_never_expire  # type: ignore[method-assign]
        run.embed("a", "b", "c")
    assert [row[5] for row in _rows(tmp_path, "proxied")] == [int(_DATE)] * 3


def test_expired_entry_is_a_miss(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = _DATE_TEXT
    with _Run(proxy, tmp_path, now=_DATE - 1) as run:
        run.embed("a")
        run.embed("a")
        assert proxy.embedded == ["a"]
        run.cache.clock = lambda: _DATE  # expired at its date
        run.embed("a")
        assert proxy.embedded == ["a", "a"]


def test_expired_entries_deleted_at_open_in_every_namespace(proxy: FakeProxy, tmp_path: Path) -> None:
    with contextlib.closing(DiskCache(str(tmp_path))) as store:
        other = cache_module.Namespace("http://elsewhere", "ly_z", "e9")
        store.set_many({"old": 1, "fresh": 2}, namespace=other, expiries={"old": _DATE, "fresh": _DATE + 9})
    with _Run(proxy, tmp_path, now=_DATE):
        pass
    assert [row[3] for row in _rows(tmp_path, "proxied")] == ["fresh"]


@pytest.mark.parametrize(
    "namespace",
    [("http://other", "ly_a", "e1"), ("http://p", "ly_b", "e1"), ("http://p", "ly_a", "e2")],
    ids=["url", "layer", "epoch"],
)
def test_namespaces_share_no_entry(tmp_path: Path, namespace: tuple[str, str, str]) -> None:
    with contextlib.closing(DiskCache(str(tmp_path))) as store:
        home = cache_module.Namespace("http://p", "ly_a", "e1")
        store.set_many({"k": 1}, namespace=home, expiries={"k": math.inf})
        assert store.get_many(["k"], namespace=home) == {"k": 1}
        assert store.get_many(["k"], namespace=cache_module.Namespace(*namespace)) == {}
        assert store.get_many(["k"]) == {}


def test_new_epoch_deletes_the_layers_old_namespace(proxy: FakeProxy, tmp_path: Path) -> None:
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
    proxy.layer("tok-one", epoch="e2")
    proxy.salt = "replaced"
    with _Run(proxy, tmp_path) as run:
        assert _rows(tmp_path, "proxied") == []
        assert run.embed("a") == [proxy.vector("a")]


def test_new_uid_for_a_token_deletes_the_old_layer(proxy: FakeProxy, tmp_path: Path) -> None:
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
    proxy.layer("tok-one", layer="ly_new")
    with _Run(proxy, tmp_path):
        pass
    assert _rows(tmp_path, "proxied") == []
    assert [row[2] for row in _rows(tmp_path, "proxy_state")] == ["ly_new"]


def test_purged_deletes_every_epoch_and_ends_the_run(proxy: FakeProxy, tmp_path: Path) -> None:
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
    with contextlib.closing(DiskCache(str(tmp_path))) as store:
        old = cache_module.Namespace(proxy.url, "ly_a", "e0")
        other = cache_module.Namespace(proxy.url, "ly_b", "e1")
        store.set_many({"k": 1}, namespace=old, expiries={"k": math.inf})
        store.set_many({"k": 1}, namespace=other, expiries={"k": math.inf})
    proxy.layer("tok-one", state="purged", epoch=None)
    with pytest.raises(cache_module.CacheStateError, match="purged"):
        _Run(proxy, tmp_path)
    assert [row[1] for row in _rows(tmp_path, "proxied")] == ["ly_b"]
    assert _rows(tmp_path, "proxy_state") == []


@pytest.mark.parametrize("how", ["closed", "401"])
def test_closed_and_401_end_the_run_and_change_nothing(
    proxy: FakeProxy, tmp_path: Path, how: str
) -> None:
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
    before = (_rows(tmp_path, "proxied"), _rows(tmp_path, "proxy_state"))
    if how == "closed":
        proxy.layer("tok-one", state="closed", epoch=None)
    else:
        proxy.state_status = 401
    with pytest.raises(cache_module.CacheStateError, match="'p'"):
        _Run(proxy, tmp_path)
    assert (_rows(tmp_path, "proxied"), _rows(tmp_path, "proxy_state")) == before


def test_failed_state_call_changes_nothing(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = _DATE_TEXT
    proxy.layer("tok-two", layer="ly_b")
    one, two = _embedder_cfg(proxy), _embedder_cfg(proxy, "q", "tok-two")
    with _Run(proxy, tmp_path, one, two, now=_DATE - 1) as run:
        run.embed("a")
    before = (_rows(tmp_path, "proxied"), _rows(tmp_path, "proxy_state"))
    proxy.layer("tok-one", epoch="e2")  # the first call would drop a namespace
    proxy.layer("tok-two", layer="ly_b", state="closed", epoch=None)
    with pytest.raises(cache_module.CacheStateError):
        _Run(proxy, tmp_path, one, two, now=_DATE + 1)  # and the entry has expired
    assert (_rows(tmp_path, "proxied"), _rows(tmp_path, "proxy_state")) == before


def test_one_state_call_per_distinct_token(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.layer("tok-two", layer="ly_b")
    with _Run(
        proxy, tmp_path, _embedder_cfg(proxy), _embedder_cfg(proxy, "q"),
        _embedder_cfg(proxy, "r", "tok-two"),
    ):
        pass
    assert proxy.state_calls == 2


def test_two_epochs_for_one_layer_end_the_run(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.layer("tok-two", epoch="e2")
    with pytest.raises(cache_module.CacheStateError, match="run again"):
        _Run(proxy, tmp_path, _embedder_cfg(proxy), _embedder_cfg(proxy, "q", "tok-two"))
    assert _rows(tmp_path, "proxy_state") == []


@pytest.mark.parametrize("enabled", [True, False], ids=["no proxy_url", "cache off"])
def test_no_state_call_without_proxy_url_or_with_cache_off(
    proxy: FakeProxy, tmp_path: Path, enabled: bool
) -> None:
    cache_cfg = config.CacheCfg(
        enabled=enabled, dir=str(tmp_path), proxy_url=None if enabled else proxy.url
    )
    opened = config.open_cache(cache_cfg, _services_of(_embedder_cfg(proxy)))
    assert (opened is None) == (not enabled)
    if opened is not None:
        opened.close()
    assert proxy.state_calls == 0


def test_token_is_in_no_file_and_no_log(
    proxy: FakeProxy, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
        files = b"".join(path.read_bytes() for path in tmp_path.iterdir())
    with _Run(proxy, tmp_path, offline=True):
        pass
    assert b"tok-one" not in files + b"".join(path.read_bytes() for path in tmp_path.iterdir())
    assert "tok-one" not in caplog.text


def test_proxied_lookup_deletes_its_old_kv_row(proxy: FakeProxy, tmp_path: Path) -> None:
    with _Run(proxy, tmp_path, proxy_url=None) as run:
        proxy.expires = None
        run.embed("a", "b")
    proxy.expires = "never"
    proxy.salt = "new"
    with _Run(proxy, tmp_path) as run:
        assert run.embed("a") == [proxy.vector("a")]  # not the old row
    assert len(_rows(tmp_path, "kv")) == 1  # the row of "b", not looked up


class _QueryLeaf(Searcher):
    """A vector leaf in small: it embeds the queries and returns a list that depends on the vectors."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder, self.calls = embedder, 0

    def search(self, query: str, *, top_k: int) -> list[ScoredDoc]:
        return self.bulk_search([query], top_k=top_k)[0]

    def bulk_search(self, queries: Sequence[str], *, top_k: int) -> list[list[ScoredDoc]]:
        self.calls += 1
        return [[ScoredDoc("d", v[0])] for v in self.embedder.embed_queries(list(queries))]


def _search(run: _Run, *, vector: bool = True) -> tuple[_QueryLeaf, CachingSearcher]:
    embedder = run.embedders["p"]
    leaf = _QueryLeaf(embedder)
    return leaf, CachingSearcher(
        leaf, run.cache, index_version="v", identity="i", query_embedder=embedder if vector else None
    )


def test_vector_search_list_is_in_the_embedders_namespace_with_the_query_expiry(
    proxy: FakeProxy, tmp_path: Path
) -> None:
    proxy.expires = _DATE_TEXT
    with _Run(proxy, tmp_path, now=_DATE - 1) as run:
        leaf, searcher = _search(run)
        searcher.search("q", top_k=1)
        searcher.search("q", top_k=1)
        assert leaf.calls == 1
    assert sorted(row[5] for row in _rows(tmp_path, "proxied")) == [int(_DATE)] * 2
    assert {row[:3] for row in _rows(tmp_path, "proxied")} == {(proxy.url, "ly_a", "e1")}
    assert _rows(tmp_path, "kv") == []


def test_search_list_not_kept_when_query_vector_not_kept(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = None
    with _Run(proxy, tmp_path) as run:
        leaf, searcher = _search(run)
        searcher.search("q", top_k=1)
        searcher.search("q", top_k=1)
        assert leaf.calls == 2
    assert _rows(tmp_path, "proxied") == [] and _rows(tmp_path, "kv") == []


def test_lexical_search_list_stays_direct(proxy: FakeProxy, tmp_path: Path) -> None:
    with _Run(proxy, tmp_path) as run:
        _, searcher = _search(run, vector=False)
        searcher.search("q", top_k=1)
    assert len(_rows(tmp_path, "kv")) == 1


@pytest.mark.parametrize("proxy_url", [None, "http://other.example"])
def test_expires_header_from_undeclared_service_ends_the_run(
    proxy: FakeProxy, tmp_path: Path, proxy_url: str | None
) -> None:
    services = _services_of(_embedder_cfg(proxy))
    with contextlib.closing(DiskCache(str(tmp_path))) as store:
        embedder = config.make_embedders(services, cache=store)["p"]
        with pytest.raises(cache_module.CacheStateError, match="cache.proxy_url"):
            embedder.embed_queries(["a"])
    assert _rows(tmp_path, "kv") == []


# --- offline runs ------------------------------------------------------------------------------


def _no_connector_calls(proxy: FakeProxy) -> Any:
    before = (proxy.state_calls, len(proxy.server.requests))
    return lambda: (proxy.state_calls, len(proxy.server.requests)) == before


def test_offline_makes_no_state_call_and_no_connector_call(proxy: FakeProxy, tmp_path: Path) -> None:
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
    unchanged = _no_connector_calls(proxy)
    with _Run(proxy, tmp_path, offline=True) as run:
        run.embed("a")
        with pytest.raises(cache_module.CacheStateError):
            run.embed("new")
        with pytest.raises(cache_module.CacheStateError, match="offline"):
            _ = run.embedders["p"].dim  # no settings.dims: it would probe
    assert unchanged()


def test_offline_uses_the_last_recorded_namespace(
    proxy: FakeProxy, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
    proxy.layer("tok-one", epoch="e2")  # not asked
    with _Run(proxy, tmp_path, offline=True, now=_DATE) as run:
        assert run.embed("a") == [proxy.vector("a")]
    assert "last checked" in caplog.text


def test_offline_without_a_record_ends_the_run(proxy: FakeProxy, tmp_path: Path) -> None:
    with pytest.raises(cache_module.CacheStateError, match="once without --offline"):
        _Run(proxy, tmp_path, offline=True)
    assert proxy.state_calls == 0


@pytest.mark.parametrize("proxy_url", ["proxy", None], ids=["proxied", "direct"])
def test_offline_miss_ends_the_run(proxy: FakeProxy, tmp_path: Path, proxy_url: str | None) -> None:
    if proxy_url is None:
        proxy.expires = None
    with _Run(proxy, tmp_path, proxy_url=proxy_url):
        pass
    with (
        _Run(proxy, tmp_path, offline=True, proxy_url=proxy_url) as run,
        pytest.raises(cache_module.CacheStateError) as excinfo,
    ):
        run.embed("SECRET PROMPT")
    assert "SECRET PROMPT" not in str(excinfo.value) and proxy.embedded == []


def test_offline_still_drops_expired(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = _DATE_TEXT
    with _Run(proxy, tmp_path, now=_DATE - 1) as run:
        run.embed("a")
    with _Run(proxy, tmp_path, offline=True, now=_DATE):
        assert _rows(tmp_path, "proxied") == []


def test_offline_needs_the_cache() -> None:
    with pytest.raises(config.ConfigError, match="offline"):
        config.open_cache(config.CacheCfg(enabled=False), offline=True)


def test_cache_on_and_off_agree_for_a_proxied_service(proxy: FakeProxy, tmp_path: Path) -> None:
    """The invariant of §5.5: the local cache replays what the proxy held at the run's check."""
    texts = ["a", "b"]
    services = _services_of(_embedder_cfg(proxy))
    bare = config.make_embedders(services, cache=None)["p"]
    for epoch, salt in [("e1", ""), ("e1", ""), ("e2", "replaced")]:
        proxy.layer("tok-one", epoch=epoch)
        proxy.salt = salt
        with _Run(proxy, tmp_path) as run:
            assert run.embed(*texts) == bare.embed_queries(texts)


def test_search_context_gives_a_vector_leaf_its_embedders_namespace(
    proxy: FakeProxy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmark.common.models import IndexMapping
    from benchmark.providers import elasticsearch as es

    client = MagicMock()
    client.indices.get.return_value = {"x": {"settings": {"index": {"uuid": "u"}}}}
    client.count.return_value = {"count": 1}
    monkeypatch.setattr(es, "_make_client", lambda cfg: client)
    es._SEARCH_CLIENTS.clear()
    mapping = IndexMapping("x", "search_text", {"p": "sem__p"}, {})
    indexer_cfg = {"provider": "elasticsearch", "index": "x", "settings": {"url": "http://es.invalid"}}
    with _Run(proxy, tmp_path) as run:
        searcher = es.build_searchers(
            indexer_cfg, mapping, [("s", "vector", "p")], embedders=run.embedders, cache=run.cache
        )["s"]
    es._SEARCH_CLIENTS.clear()
    assert isinstance(searcher, CachingSearcher)
    assert searcher._namespace == cache_module.Namespace(proxy.url, "ly_a", "e1")


def test_proxied_reranker_has_its_own_state_call_namespace_and_expiry(
    proxy: FakeProxy, tmp_path: Path
) -> None:
    proxy.expires = _DATE_TEXT
    proxy.layer("tok-two", layer="ly_b")
    with _Run(
        proxy, tmp_path, _embedder_cfg(proxy), _reranker_cfg(proxy, token="tok-two"), now=_DATE - 1
    ) as run:
        scores = run.rerankers["rr"].rerank_scores("q", ["a", "b"])
        assert run.rerankers["rr"].rerank_scores("q", ["a", "b"]) == scores
    assert proxy.state_calls == 2 and proxy.reranked == ["a", "b"]
    rows = _rows(tmp_path, "proxied")
    assert {(*row[:3], row[5]) for row in rows} == {(proxy.url, "ly_b", "e1", int(_DATE))}
    assert len(rows) == 2 and _rows(tmp_path, "kv") == []


def test_headers_of_a_failed_call_do_not_reach_the_next(proxy: FakeProxy, tmp_path: Path) -> None:
    proxy.expires = _DATE_TEXT
    proxy.bad_texts = {"bad"}
    with _Run(proxy, tmp_path, _embedder_cfg(proxy, batch_size=1), now=_DATE - 1) as run:
        with pytest.raises(ProviderError):
            run.embed("a", "bad")  # the first sub-batch answered, with the early date
        proxy.expires = "never"
        run.embed("c")
    assert [row[5] for row in _rows(tmp_path, "proxied")] == [None]


@pytest.mark.parametrize("probe_header", [None, "2000-01-01T00:00:00Z"], ids=["absent", "early"])
def test_the_dimension_probe_does_not_date_the_next_response(
    proxy: FakeProxy, tmp_path: Path, probe_header: str | None
) -> None:
    proxy.expires = probe_header
    with _Run(proxy, tmp_path) as run:
        assert run.embedders["p"].dim == 2
        proxy.expires = "never"
        run.embed("a")
    with _Run(proxy, tmp_path) as run:
        run.embed("a")
    assert proxy.embedded.count("a") == 1


@pytest.mark.parametrize("proxy_url", ["proxy", None], ids=["proxied", "direct"])
def test_offline_index_knows_the_dimension_that_was_probed(
    proxy: FakeProxy, tmp_path: Path, proxy_url: str | None
) -> None:
    if proxy_url is None:
        proxy.expires = None
    for _ in range(2):  # online, the provider is probed in every run, as before
        with _Run(proxy, tmp_path, proxy_url=proxy_url) as run:
            assert run.embedders["p"].dim == 2
            run.embed("a")
    assert len(proxy.embedded) == 3
    unchanged = _no_connector_calls(proxy)
    with _Run(proxy, tmp_path, offline=True, proxy_url=proxy_url) as run:
        assert run.embedders["p"].dim == 2
        assert run.embed("a") == [proxy.vector("a")]
    assert unchanged()
    assert len(_rows(tmp_path, "kv" if proxy_url is None else "proxied")) == 2  # "a" and the dimension


@pytest.mark.parametrize(
    ("header", "now"), [(_DATE_TEXT, _DATE), (None, _DATE - 1)], ids=["expired", "no header"]
)
def test_proxied_dimension_lives_as_long_as_the_probe_response(
    proxy: FakeProxy, tmp_path: Path, header: str | None, now: float
) -> None:
    proxy.expires = header
    with _Run(proxy, tmp_path, now=_DATE - 1) as run:
        assert run.embedders["p"].dim == 2
    with (
        _Run(proxy, tmp_path, offline=True, now=now) as run,
        pytest.raises(cache_module.CacheStateError, match="eval:index once without --offline"),
    ):
        _ = run.embedders["p"].dim


def test_an_undeclared_service_is_noticed_at_the_probe(proxy: FakeProxy, tmp_path: Path) -> None:
    with (
        _Run(proxy, tmp_path, proxy_url=None) as run,
        pytest.raises(cache_module.CacheStateError, match="cache.proxy_url"),
    ):
        _ = run.embedders["p"].dim


# --- state outcomes over several tokens --------------------------------------------------------


def _three(proxy: FakeProxy) -> list[Any]:
    return [
        _embedder_cfg(proxy),
        _embedder_cfg(proxy, "q", "tok-two"),
        _embedder_cfg(proxy, "r", "tok-three"),
    ]


def _fill(directory: Path, *namespaces: tuple[str, str]) -> None:
    with contextlib.closing(DiskCache(str(directory))) as store:
        for proxy_url, layer in namespaces:
            namespace = cache_module.Namespace(proxy_url, layer, "e1")
            store.set_many({"k": 1}, namespace=namespace, expiries={"k": math.inf})


def test_every_purged_layer_is_cleaned_also_behind_a_closed_one(
    proxy: FakeProxy, tmp_path: Path
) -> None:
    proxy.layer("tok-one", layer="ly_c", state="closed", epoch=None)
    proxy.layer("tok-two", layer="ly_a", state="purged", epoch=None)
    proxy.layer("tok-three", layer="ly_b", state="purged", epoch=None)
    _fill(tmp_path, *((proxy.url, layer) for layer in ("ly_a", "ly_b", "ly_c")), ("http://x", "ly_a"))
    with pytest.raises(cache_module.CacheStateError) as excinfo:
        _Run(proxy, tmp_path, *_three(proxy))
    assert all(f"'{name}'" in str(excinfo.value) for name in "pqr")
    assert sorted(row[:2] for row in _rows(tmp_path, "proxied")) == sorted(
        [(proxy.url, "ly_c"), ("http://x", "ly_a")]
    )


@pytest.mark.parametrize("first", [401, 403, 404, b"<html>"], ids=["401", "403", "404", "malformed"])
def test_an_answered_failure_does_not_stop_the_asking(
    proxy: FakeProxy, tmp_path: Path, first: int | bytes
) -> None:
    proxy.tokens["tok-one"] = first
    proxy.layer("tok-two", layer="ly_a", state="purged", epoch=None)
    proxy.layer("tok-three", layer="ly_b")
    _fill(tmp_path, (proxy.url, "ly_a"), (proxy.url, "ly_b"))
    with pytest.raises(cache_module.CacheStateError) as excinfo:
        _Run(proxy, tmp_path, *_three(proxy))
    assert proxy.state_calls == 3
    assert "'p'" in str(excinfo.value) and "'q'" in str(excinfo.value)
    assert "'r'" not in str(excinfo.value)  # it answered open
    assert [row[1] for row in _rows(tmp_path, "proxied")] == ["ly_b"]
    assert _rows(tmp_path, "proxy_state") == []


def test_a_call_without_an_answer_stops_the_asking(
    proxy: FakeProxy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(providers.time, "sleep", lambda seconds: None)
    proxy.layer("tok-one", layer="ly_a", state="purged", epoch=None)
    proxy.tokens["tok-two"] = None
    proxy.layer("tok-three", layer="ly_b", state="purged", epoch=None)
    _fill(tmp_path, (proxy.url, "ly_a"), (proxy.url, "ly_b"))
    with pytest.raises(cache_module.CacheStateError, match="no HTTP response"):
        _Run(proxy, tmp_path, *_three(proxy))
    assert proxy.state_tokens == ["tok-one"] + ["tok-two"] * 6
    assert [row[1] for row in _rows(tmp_path, "proxied")] == ["ly_b"]  # what was learned is deleted


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_a_status_that_fails_does_not_hide_a_later_purged_layer(
    proxy: FakeProxy, tmp_path: Path, status: int
) -> None:
    proxy.tokens["tok-one"] = status
    proxy.layer("tok-two", layer="ly_a", state="purged", epoch=None)
    proxy.layer("tok-three", layer="ly_b")
    _fill(tmp_path, (proxy.url, "ly_a"), (proxy.url, "ly_b"))
    with pytest.raises(cache_module.CacheStateError, match=str(status)):
        _Run(proxy, tmp_path, *_three(proxy))
    assert proxy.state_tokens == ["tok-one", "tok-two", "tok-three"]
    assert [row[1] for row in _rows(tmp_path, "proxied")] == ["ly_b"]


def test_no_state_record_is_written_unless_every_answer_was_open(
    proxy: FakeProxy, tmp_path: Path
) -> None:
    proxy.layer("tok-one", layer="ly_a")
    proxy.layer("tok-two", layer="ly_b")
    with _Run(proxy, tmp_path, *_three(proxy)[:2], now=_DATE):
        pass
    before = _rows(tmp_path, "proxy_state")
    proxy.layer("tok-one", layer="ly_a", epoch="e2")
    proxy.layer("tok-two", layer="ly_b", state="purged", epoch=None)
    proxy.layer("tok-three", layer="ly_c")  # a token without a record yet
    with pytest.raises(cache_module.CacheStateError):
        _Run(proxy, tmp_path, *_three(proxy), now=_DATE + 5)
    # the purged layer's record is gone, the other is untouched and no new one appeared
    assert _rows(tmp_path, "proxy_state") == [row for row in before if row[2] == "ly_a"]


def test_state_calls_follow_the_order_of_the_configuration(
    proxy: FakeProxy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("T_ONE", "tok-one")
    monkeypatch.setenv("T_TWO", "tok-two")
    proxy.layer("tok-two", layer="ly_b")
    base = {"api_key": "${T_TWO}", "model_id": "m", "base_url": f"{proxy.url}/v2/rerank"}
    cfg = config.resolve_config({
        "dataset": {}, "indexer": {},
        "services": [
            {"reranker": {"name": "rr", "provider": "cohere", "settings": base}},
            {"embedder": {"name": "p", "provider": "openai", "settings": {
                "api_key": "${T_ONE}", "model_id": "m", "base_url": f"{proxy.url}/v1/embeddings"}}},
            {"searcher": {"name": "bm25", "provider": "elasticsearch", "kind": "lexical"}},
        ],
        "pipelines": {"baseline": {"retriever": "bm25"}, "variants": {}},
        "stats": {"seed": 1}, "cutoff": 10, "top_k": 10,
        "cache": {"enabled": True, "dir": str(tmp_path), "proxy_url": proxy.url},
    })
    opened = config.open_cache(cfg.cache, cfg.services)
    assert opened is not None
    opened.close()
    assert proxy.state_tokens == ["tok-two", "tok-one"]
    write_run_config(cfg, diagnostics={}, output_dir=str(tmp_path))
    (manifest,) = tmp_path.glob("run_config_*.json")
    assert set(json.loads(manifest.read_text())["services"]) == {"embedders", "rerankers", "searchers"}


def test_every_service_of_a_token_that_was_not_open_is_named(
    proxy: FakeProxy, tmp_path: Path
) -> None:
    proxy.layer("tok-one", state="closed", epoch=None)
    with pytest.raises(cache_module.CacheStateError) as excinfo:
        _Run(proxy, tmp_path, _embedder_cfg(proxy), _reranker_cfg(proxy))
    assert "'p'" in str(excinfo.value) and "'rr'" in str(excinfo.value)
    assert proxy.state_calls == 1
    assert excinfo.value.__context__ is None


def _bytes_of(directory: Path) -> bytes:
    return b"".join(path.read_bytes() for path in directory.iterdir())


def test_the_purged_path_leaves_no_bytes_behind(proxy: FakeProxy, tmp_path: Path) -> None:
    with contextlib.closing(DiskCache(str(tmp_path))):
        pass
    with contextlib.closing(sqlite3.connect(tmp_path / "inference.sqlite")) as idle:
        idle.execute("SELECT COUNT(*) FROM proxied").fetchall()  # an open, idle connection
        with contextlib.closing(DiskCache(str(tmp_path))) as store:
            namespace = cache_module.Namespace(proxy.url, "ly_a", "e1")
            items = {f"k{i}": "PURGE-ME-0123456789" * 20 for i in range(200)}
            store.set_many(items, namespace=namespace, expiries=dict.fromkeys(items, math.inf))
        assert b"PURGE-ME" in _bytes_of(tmp_path)
        proxy.layer("tok-one", state="purged", epoch=None)
        with pytest.raises(cache_module.CacheStateError, match="purged"):
            _Run(proxy, tmp_path)
        assert b"PURGE-ME" not in _bytes_of(tmp_path)


@pytest.mark.parametrize("step", ["delete_proxied", "checkpoint"])
def test_a_held_file_does_not_replace_the_purged_message(
    proxy: FakeProxy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, step: str,
) -> None:
    def held(*args: Any, **kwargs: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    _fill(tmp_path, (proxy.url, "ly_a"))  # something to delete
    monkeypatch.setattr(DiskCache, step, held)
    proxy.layer("tok-one", state="purged", epoch=None)
    with pytest.raises(cache_module.CacheStateError, match="purged"):
        _Run(proxy, tmp_path)
    assert "eval:cache-purge" in caplog.text


def test_state_is_applied_in_one_transaction(tmp_path: Path) -> None:
    with contextlib.closing(DiskCache(str(tmp_path))) as store:
        old = cache_module.Namespace("http://p", "ly_a", "e0")
        store.set_many({"k": 1}, namespace=old, expiries={"k": math.inf})
        ticks = iter([1.0])
        store.clock = lambda: next(ticks)  # fails at the second record
        with pytest.raises(StopIteration):
            store.apply_state("http://p", {"d1": ("ly_a", "e1"), "d2": ("ly_b", "e1")})
        assert store.proxied_summary() == [("http://p", "ly_a", "e0", 1)]
    assert len(_rows(tmp_path, "proxied")) == 1 and _rows(tmp_path, "proxy_state") == []


def _statements(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every SQL statement of the connections opened from here on."""
    seen: list[str] = []
    connect = sqlite3.connect

    def traced(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(cache_module.sqlite3, "connect", traced)
    return seen


@pytest.mark.parametrize("entries", [True, False], ids=["entries", "nothing to delete"])
def test_the_purged_path_never_vacuums(
    proxy: FakeProxy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entries: bool
) -> None:
    """VACUUM holds the write lock while it rewrites the whole file, which other runs share."""
    _fill(tmp_path, *([(proxy.url, "ly_a")] if entries else [(proxy.url, "ly_other")]))
    proxy.layer("tok-one", state="purged", epoch=None)
    seen = _statements(monkeypatch)
    with pytest.raises(cache_module.CacheStateError, match="purged"):
        _Run(proxy, tmp_path)
    assert not [sql for sql in seen if "VACUUM" in sql.upper()]
    assert any("wal_checkpoint(TRUNCATE)" in sql for sql in seen) == entries
