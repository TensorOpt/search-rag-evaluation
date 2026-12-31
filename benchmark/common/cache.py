"""Persistent inference/result cache — sqlite KV store + airtight key builders + Decorators.

docs/architecture.md §5.5. A **pure-function cache** (`key -> value`, where the key captures EVERY
value-determining input, §2/§6) shared by three Decorators, each explicitly subclassing the
``common.protocols`` seam it fulfills (CLAUDE.md "declare the interface"):

- :class:`CachingEmbedder` (:class:`~benchmark.common.protocols.Embedder`) — memoize query/doc vectors.
- :class:`CachingRerankClient` (:class:`~benchmark.common.protocols.RerankClient`) — memoize per
  ``(query, doc-text)`` rerank scores (pointwise, §5/§10).
- :class:`CachingSearcher` (:class:`~benchmark.common.protocols.Searcher`) — memoize ranked lists per
  ``(index_version, identity, top_k, query)``; backend-agnostic (the two strings are opaque, §4).

All three share one :class:`DiskCache` (a single sqlite file, JSON values). A miss recomputes; a hit
never calls the inner connector (so the connector's ``RateLimiter`` budget is untouched, §8). The
store only ever writes valid JSON, so a corrupt/undecodable stored value is an unexpected integrity
failure that **fails fast** (raises with context, §2/§7) — never silently recomputed or served, and
an enabled-but-unopenable cache raises rather than degrading to a slower cacheless run.

A service behind a caching proxy (``cache.proxy_url``, §5.5) keeps its entries in a separate table,
per :class:`Namespace` (proxy URL, layer, epoch) and with the expiry the proxy sent. Table ``kv``
holds the direct services and the lexical searcher lists, and has no expiry.

Cross-cutting infra like :mod:`benchmark.common.logging_setup`: imports only **stdlib**
(:mod:`sqlite3`/:mod:`json`/:mod:`hashlib`/:mod:`pathlib`) + the ``common`` seams/models — never a
provider/backend/dataset — so it stays in ``common`` (the bottom layer) and adds no forbidden
import edge (§5/§11, enforced by ``tests/unit/test_import_graph.py``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Protocol, Sequence, TypeVar, cast, runtime_checkable

from benchmark.common.logging_setup import get_logger
from benchmark.common.models import ScoredDoc
from benchmark.common.protocols import Embedder, RerankClient, Searcher

logger = get_logger(__name__)


@runtime_checkable
class _Countable(Protocol):
    """The cost-counter surface a provider connector exposes (``inference._Connector``).

    Local to this module (common must name no provider, §11): the embed/rerank Decorators delegate
    :meth:`counters` to their inner connector so the runner can read a connector's provider
    call/doc/token counts through the caching wrapper it built.
    """

    def counters(self) -> Mapping[str, int]: ...

#: Unit-separator byte — cannot appear in text, so hashed fields cannot bleed into each other (§6).
_SEP = "\x1f"

#: The one form of a dated ``X-Cache-Expires``: RFC 3339 UTC to the second (§5.5).
_EXPIRY_DATE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

#: SQLite params-per-statement cap is 999; 500 leaves headroom.
#: ponytail: 500 < SQLite var limit (999); raise only if profiled.
_CHUNK_SIZE = 500


class CacheStateError(RuntimeError):
    """The run must end because of the cache's state (§5.5): the state call did not answer ``open``,
    an offline run lacks an entry or a record, or an undeclared service sent ``X-Cache-Expires``."""


class ProxyUnreachableError(CacheStateError):
    """The state call got no HTTP answer, so another call to the same address is not tried (§5.5)."""


@dataclass(frozen=True)
class Namespace:
    """Where the entries of a proxied service live (§5.5)."""

    proxy_url: str
    layer: str
    epoch: str


class ProxyState(NamedTuple):
    """The answer of the state call (§5.5). ``epoch`` is ``None`` unless ``state`` is ``open``."""

    layer: str
    state: str
    epoch: str | None


class StateRecord(NamedTuple):
    """The last successful state call of one token, for offline runs (§5.5)."""

    layer: str
    epoch: str
    checked_at: float


def parse_expiry(header: str | None) -> float | None:
    """``X-Cache-Expires`` -> Unix seconds, ``math.inf`` for ``never``, ``None`` for "keep nothing"
    (the header is absent, or malformed, which also warns) (§5.5)."""
    if header is None:
        return None
    if header == "never":
        return math.inf
    if _EXPIRY_DATE.fullmatch(header):
        try:
            return datetime.fromisoformat(header).timestamp()
        except ValueError:
            logger.warning("X-Cache-Expires %r is no date; the response is not kept", header)
            return None
    logger.warning("malformed X-Cache-Expires %r; the response is not kept", header)
    return None


def earliest_expiry(headers: Sequence[str | None]) -> float | None:
    """One expiry for everything that several responses answered: the earliest, ``math.inf`` only if
    all said ``never``, ``None`` if any response gave none or there was no response (§5.5)."""
    expiries = [parse_expiry(header) for header in headers]
    dated = [expiry for expiry in expiries if expiry is not None]
    return min(dated) if dated and len(dated) == len(expiries) else None


def token_digest(proxy_url: str, token: str) -> str:
    """What stands for a token on disk (§5.5)."""
    return _digest(["proxy-state", proxy_url, token])


# --- cache-key derivation (airtight, §6) -------------------------------------------------------


def _digest(parts: Sequence[str]) -> str:
    """SHA-256 hex of ``parts`` joined by the unit separator (64-hex, bounded, §6)."""
    return hashlib.sha256(_SEP.join(parts).encode("utf-8")).hexdigest()


def embedding_key(
    provider: str, model_id: str, endpoint: str | None, mode: str, dims: int | None, text: str
) -> str:
    """Key for one text's embedding (§6).

    ``endpoint`` is the resolved ``base_url`` (proxy / Azure deployment / region); ``None`` -> the
    sentinel ``"default"`` (unambiguous given ``provider`` is in the key). ``mode`` is
    ``"document"``/``"query"`` (Cohere/Voyage ``input_type`` differs, so the SAME text embeds
    differently as doc vs query). ``dims`` is OpenAI's truncation param (``None`` when unset).
    """
    return _digest(
        ["embed", provider, model_id, endpoint or "default", mode,
         "none" if dims is None else str(dims), text]
    )


def rerank_key(
    provider: str, model_id: str, endpoint: str | None, query: str, doc_text: str
) -> str:
    """Key for one ``(query, doc-text)`` rerank score — one entry per pair so partial hits across
    overlapping candidate sets are reused (§6)."""
    return _digest(["rerank", provider, model_id, endpoint or "default", query, doc_text])


def dim_key(provider: str, model_id: str, endpoint: str | None) -> str:
    """Key for the probed vector length of an embedder without ``settings.dims`` (§5.5). It is kept
    for offline runs; an online run asks the connector."""
    return _digest(["dim", provider, model_id, endpoint or "default"])


def search_key(index_version: str, identity: str, top_k: int, query: str) -> str:
    """Key for one query's ranked list (§6).

    ``index_version`` is the index fingerprint ``"uuid:doc_count"`` (what makes a result list valid);
    ``identity`` is the opaque per-leaf id (``"match:field"`` | ``"knn:field:num_candidates=N:emb=..."``);
    ``top_k`` is in the key because a list retrieved at one depth cannot serve another.
    """
    return _digest(["search", index_version, identity, str(top_k), query])


# --- disk store — sqlite (stdlib), JSON values (§7) --------------------------------------------


def _chunks(seq: Sequence[str], n: int) -> Iterator[Sequence[str]]:
    """Yield ``seq`` in slices of ``n``; range-based so ``_chunks([], n)`` yields nothing (no ``IN ()``)."""
    for start in range(0, len(seq), n):
        yield seq[start : start + n]


class DiskCache:  # NOT a Protocol — exactly one implementation (YAGNI, §7)
    """A sqlite key/value store: ``sha256-hex -> json``, WAL, one file (embed/rerank/search share it).

    Single-threaded serial harness -> one connection, a transaction per ``set_many`` batch (§7).
    ``offline`` and ``namespaces`` (service name -> :class:`Namespace`, proxied services only) are
    what :func:`benchmark.config.open_cache` decided for this run; ``clock`` gives Unix seconds.
    """

    def __init__(self, directory: str, *, offline: bool = False, read_only: bool = False) -> None:
        self.offline = offline
        self.namespaces: dict[str, Namespace] = {}
        self.clock: Callable[[], float] = time.time
        path = Path(directory)
        db_path = path / "inference.sqlite"
        self._path = db_path  # kept for a precise error message on a corrupt stored value
        if read_only:  # only to look at an existing file: no table is created, nothing is set
            self._conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
            return
        path.mkdir(parents=True, exist_ok=True)  # missing dir -> create it (§7, not an error)
        if not db_path.exists():
            logger.info("cache: created %s", db_path)
        # sqlite3.connect succeeds even on a non-DB file; the DatabaseError surfaces on the FIRST
        # statement below (WITHOUT ROWID create / WAL pragma). Set up on a LOCAL handle and adopt it
        # only after success, so a corrupt DB closes the fd here (not leaked out to open_cache, §7).
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL) WITHOUT ROWID"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS proxied (proxy_url TEXT, layer TEXT, epoch TEXT, "
                "k TEXT, v TEXT NOT NULL, expires INTEGER, "  # NULL is `never`
                "PRIMARY KEY (proxy_url, layer, epoch, k)) WITHOUT ROWID"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS proxy_state (proxy_url TEXT, token_digest TEXT, "
                "layer TEXT NOT NULL, epoch TEXT NOT NULL, checked_at REAL NOT NULL, "
                "PRIMARY KEY (proxy_url, token_digest)) WITHOUT ROWID"
            )
            conn.execute("PRAGMA journal_mode=WAL")  # atomic commit, crash-safe across a long run
            conn.execute("PRAGMA synchronous=NORMAL")  # fast + safe under WAL
            conn.execute("PRAGMA secure_delete=ON")  # deleted entries are overwritten, not only unlinked
        except sqlite3.DatabaseError:
            conn.close()  # no fd leak on the corrupt-DB path (config.open_cache re-raises with context)
            raise
        self._conn = conn

    def get_many(self, keys: Sequence[str], *, namespace: Namespace | None = None) -> dict[str, Any]:
        """Return ``{key: value}`` for the keys present in the store; absent keys are misses.

        ``get_many([])`` -> ``{}`` (no chunks, no query — never a ``WHERE k IN ()``). The store only
        ever writes valid JSON (:meth:`set_many`), so an undecodable stored value is an unexpected
        integrity failure that **raises** (fail fast, §2/§7) — it is never silently treated as a miss
        and recomputed, which would hide a compromised cache behind a spurious slowdown.

        With a ``namespace`` only its unexpired entries count, and the same keys are deleted from
        ``kv``: what is there was fetched before the service was declared proxied (§5.5).
        """
        out: dict[str, Any] = {}
        for chunk in _chunks(keys, _CHUNK_SIZE):
            placeholders = ",".join("?" * len(chunk))
            if namespace is None:
                rows = self._conn.execute(f"SELECT k, v FROM kv WHERE k IN ({placeholders})", chunk)
            else:
                with self._conn:
                    self._conn.execute(f"DELETE FROM kv WHERE k IN ({placeholders})", chunk)
                rows = self._conn.execute(
                    "SELECT k, v FROM proxied WHERE proxy_url = ? AND layer = ? AND epoch = ? "
                    f"AND (expires IS NULL OR expires > ?) AND k IN ({placeholders})",
                    (namespace.proxy_url, namespace.layer, namespace.epoch, self.clock(), *chunk),
                )
            for k, v in rows:
                try:
                    out[k] = json.loads(v)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"cache at {self._path} has a corrupt value for key {k} — the store is "
                        "compromised; delete the cache dir (`rm -rf`) and re-run"
                    ) from exc
        return out

    def expiry_of(self, keys: Sequence[str], namespace: Namespace) -> float | None:
        """The earliest expiry of ``keys`` (``math.inf``: never), ``None`` if any is not kept."""
        wanted = list(dict.fromkeys(keys))
        expiries: list[float] = []
        for chunk in _chunks(wanted, _CHUNK_SIZE):
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                "SELECT expires FROM proxied WHERE proxy_url = ? AND layer = ? AND epoch = ? "
                f"AND (expires IS NULL OR expires > ?) AND k IN ({placeholders})",
                (namespace.proxy_url, namespace.layer, namespace.epoch, self.clock(), *chunk),
            )
            expiries.extend(math.inf if expires is None else expires for (expires,) in rows)
        return min(expiries) if expiries and len(expiries) == len(wanted) else None

    def set_many(
        self,
        items: Mapping[str, Any],
        *,
        namespace: Namespace | None = None,
        expiries: Mapping[str, float | None] | None = None,
    ) -> None:
        """Store ``items`` (json-encoded) in ONE transaction; ``INSERT OR REPLACE`` is idempotent for
        a re-stored key (§7). With a ``namespace``, ``expiries`` gives each key its expiry; a key
        whose expiry is ``None`` is not kept (§5.5)."""
        with self._conn:  # atomic under WAL
            if namespace is None:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)",
                    [(k, json.dumps(v)) for k, v in items.items()],
                )
                return
            assert expiries is not None  # a proxied entry always has its expiry decided
            rows = []
            for k, v in items.items():
                expiry = expiries[k]
                if expiry is None:
                    continue
                stored = None if math.isinf(expiry) else int(expiry)
                rows.append((namespace.proxy_url, namespace.layer, namespace.epoch, k, json.dumps(v), stored))
            self._conn.executemany("INSERT OR REPLACE INTO proxied VALUES (?, ?, ?, ?, ?, ?)", rows)

    # --- the state of proxied services (§5.5) ---------------------------------------------------

    def state_record(self, proxy_url: str, digest: str) -> StateRecord | None:
        row = self._conn.execute(
            "SELECT layer, epoch, checked_at FROM proxy_state WHERE proxy_url = ? AND token_digest = ?",
            (proxy_url, digest),
        ).fetchone()
        return None if row is None else StateRecord(*row)

    def apply_state(self, proxy_url: str, answers: Mapping[str, tuple[str, str]]) -> None:
        """Take over a run's successful state calls, ``{token digest: (layer, epoch)}``, in ONE
        transaction: delete the namespaces they replace and every expired entry, record them."""
        current_layers = {layer for layer, _ in answers.values()}
        with self._conn:
            for digest, (layer, epoch) in answers.items():
                previous = self.state_record(proxy_url, digest)
                if previous is not None and previous.layer not in current_layers:
                    self._conn.execute(  # the layer was recreated under a new uid
                        "DELETE FROM proxied WHERE proxy_url = ? AND layer = ?",
                        (proxy_url, previous.layer),
                    )
                self._conn.execute(
                    "DELETE FROM proxied WHERE proxy_url = ? AND layer = ? AND epoch != ?",
                    (proxy_url, layer, epoch),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO proxy_state VALUES (?, ?, ?, ?, ?)",
                    (proxy_url, digest, layer, epoch, self.clock()),
                )
            self._delete_expired()

    def delete_expired(self) -> None:
        """Delete the expired entries of every namespace."""
        with self._conn:
            self._delete_expired()

    def _delete_expired(self) -> None:
        self._conn.execute("DELETE FROM proxied WHERE expires <= ?", (self.clock(),))

    def proxied_summary(self) -> list[tuple[str, str, str, int]]:
        """``(proxy_url, layer, epoch, entries)`` per namespace."""
        if not self._conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'proxied'").fetchone():
            return []  # a read-only look at a file from before there were proxied entries
        return self._conn.execute(
            "SELECT proxy_url, layer, epoch, COUNT(*) FROM proxied GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
        ).fetchall()

    def delete_proxied(self, *, layer: str | None = None, proxy_url: str | None = None) -> int:
        """Delete the entries and state rows of proxied services, of one ``layer`` and/or
        ``proxy_url`` if given; return the number of entries deleted. Direct entries stay."""
        where = "(?1 IS NULL OR layer = ?1) AND (?2 IS NULL OR proxy_url = ?2)"
        with self._conn:
            deleted = self._conn.execute(f"DELETE FROM proxied WHERE {where}", (layer, proxy_url))
            self._conn.execute(f"DELETE FROM proxy_state WHERE {where}", (layer, proxy_url))
        return deleted.rowcount

    def compact(self) -> None:
        """Rewrite the file and empty its write-ahead log. VACUUM holds the write lock for as long as
        rewriting the whole file takes, so only the purge command calls this."""
        self._conn.execute("VACUUM")
        self.checkpoint()

    def checkpoint(self) -> None:
        """Fold the write-ahead log into the file and empty it. ``secure_delete`` has overwritten
        what was deleted, so its bytes are then gone from disk."""
        busy, _, _ = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if busy:
            raise CacheStateError(
                f"the cache at {self._path} is in use; run the purge again when no run is going on"
            )

    def close(self) -> None:
        self._conn.close()


# --- shared serve-cached helper (§7) -----------------------------------------------------------

_Input = TypeVar("_Input")
_Value = TypeVar("_Value")


def _serve_cached(
    cache: DiskCache,
    keys: Sequence[str],
    inputs: Sequence[_Input],
    compute: Callable[[list[_Input]], tuple[list[_Value], list[float | None]]],
    *,
    namespace: Namespace | None,
) -> list[_Value]:
    """``keys[i]`` is the cache key for ``inputs[i]``. Compute ONLY unique misses, store them, and
    return the values ALIGNED to ``keys`` (the one correctness-critical path, shared by every wrapper).
    ``compute`` returns the values and, for a proxied ``namespace``, their expiries.
    """
    if not keys:
        return []  # safe no-op (also short-circuited by the callers' empty-input guards)
    cached = cache.get_many(keys, namespace=namespace)  # {key: value} for hits only
    miss_input_by_key = {k: x for k, x in zip(keys, inputs) if k not in cached}  # dedup dup inputs
    if miss_input_by_key:
        miss_keys = list(miss_input_by_key)
        values, expiries = compute([miss_input_by_key[k] for k in miss_keys])  # ONLY misses
        fresh = dict(zip(miss_keys, values))
        cache.set_many(fresh, namespace=namespace, expiries=dict(zip(miss_keys, expiries)))
        cached = {**cached, **fresh}
    return [cached[k] for k in keys]  # ALIGNED to input order


def _no_expiry_headers() -> list[str | None]:
    return []


def _call_connector(
    cache: DiskCache,
    namespace: Namespace | None,
    service: str,
    take_expiry_headers: Callable[[], list[str | None]],
    compute: Callable[[list[_Input]], list[_Value]],
) -> Callable[[list[_Input]], tuple[list[_Value], list[float | None]]]:
    """``compute``, which asks a provider connector, as :func:`_serve_cached` takes it (§5.5)."""

    def call(inputs: list[_Input]) -> tuple[list[_Value], list[float | None]]:
        if cache.offline:
            raise CacheStateError(
                f"offline run: service {service!r} has no cached value for a request; "
                "run once without --offline"
            )
        take_expiry_headers()  # discard what belongs to no call of ours (the dimension probe)
        values = compute(inputs)
        headers = take_expiry_headers()
        if namespace is None and any(header is not None for header in headers):
            raise CacheStateError(
                f"service {service!r} sent X-Cache-Expires but is not declared as behind a caching "
                "proxy: set cache.proxy_url to the proxy its base_url is under"
            )
        expiry = None if namespace is None else earliest_expiry(headers)
        return values, [expiry] * len(values)

    return call


# --- the three Decorators (§4/§5) --------------------------------------------------------------


class CachingEmbedder(Embedder):
    """Decorator: serve cached vectors, batch ONLY the misses to the inner connector (§5)."""

    def __init__(
        self,
        inner: Embedder,
        cache: DiskCache,
        *,
        provider: str,
        model_id: str,
        endpoint: str | None,
        dims: int | None,
        namespace: Namespace | None = None,
        take_expiry_headers: Callable[[], list[str | None]] = _no_expiry_headers,
    ) -> None:
        self._inner, self._cache = inner, cache
        self._provider, self._model_id = provider, model_id
        self._endpoint, self._dims = endpoint, dims
        #: Set for a service behind a caching proxy (§5.5); the vector searcher lists go there too.
        self.namespace = namespace
        self._take_expiry_headers = take_expiry_headers
        self.id = inner.id  # sem-field naming key (§3.5) — delegate
        #: Public leaf-identity fragment the ES build_searchers folds into a knn searcher's identity
        #: (§4/§5); includes dims (safe over-keying) so an OpenAI `dimensions` change can't serve a
        #: stale searcher list.
        self.cache_identity = (
            f"{provider}/{model_id}@{endpoint or 'default'}:"
            f"dims={dims if dims is not None else 'none'}"
        )

    @property
    def dim(self) -> int:
        if self._dims is not None:
            return self._inner.dim  # settings.dims: nothing is asked
        # The connector probes its provider. What it answers is recorded like an entry, for an
        # offline run, which may not probe (§5.5).
        key = dim_key(self._provider, self._model_id, self._endpoint)
        if self._cache.offline:
            recorded = self._cache.get_many([key], namespace=self.namespace)
            if key not in recorded:
                raise CacheStateError(
                    f"offline run: the dimension of embedder {self.id!r} is not in the cache; run "
                    "eval:index once without --offline"
                )
            return recorded[key]
        probe = _call_connector(
            self._cache, self.namespace, self.id, self._take_expiry_headers,
            lambda inputs: [self._inner.dim for _ in inputs],
        )
        (dim,), expiries = probe([None])
        self._cache.set_many({key: dim}, namespace=self.namespace, expiries={key: expiries[0]})
        return dim

    def query_expiry(self, texts: Sequence[str]) -> float | None:
        """The earliest expiry of the kept query vectors of ``texts``, ``None`` if one is not kept."""
        assert self.namespace is not None  # only a proxied embedder's entries expire
        return self._cache.expiry_of([self._key("query", text) for text in texts], self.namespace)

    def _key(self, mode: str, text: str) -> str:
        return embedding_key(self._provider, self._model_id, self._endpoint, mode, self._dims, text)

    def counters(self) -> dict[str, int]:
        """Delegate the cost counters to the inner connector (cache hits cost the provider
        nothing, so they are correctly NOT counted — the inner only counts real requests)."""
        return dict(cast(_Countable, self._inner).counters())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, mode="document")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, mode="query")

    def _embed(self, texts: Sequence[str], *, mode: str) -> list[list[float]]:
        if not texts:
            return []  # symmetry with the rerank empty-guard
        keys = [self._key(mode, text) for text in texts]
        compute = self._inner.embed_documents if mode == "document" else self._inner.embed_queries
        call = _call_connector(
            self._cache, self.namespace, self.id, self._take_expiry_headers, compute
        )
        return _serve_cached(self._cache, keys, texts, call, namespace=self.namespace)


class CachingRerankClient(RerankClient):
    """Decorator: cache per ``(query, doc-text)``; send ONLY missing docs to the inner (§5)."""

    def __init__(
        self,
        inner: RerankClient,
        cache: DiskCache,
        *,
        provider: str,
        model_id: str,
        endpoint: str | None,
        service: str = "reranker",
        namespace: Namespace | None = None,
        take_expiry_headers: Callable[[], list[str | None]] = _no_expiry_headers,
    ) -> None:
        self._inner, self._cache = inner, cache
        self._provider, self._model_id, self._endpoint = provider, model_id, endpoint
        self._service, self._namespace = service, namespace
        self._take_expiry_headers = take_expiry_headers

    def counters(self) -> dict[str, int]:
        """Delegate the cost counters to the inner rerank connector (cache hits are free)."""
        return dict(cast(_Countable, self._inner).counters())

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        keys = [
            rerank_key(self._provider, self._model_id, self._endpoint, query, doc)
            for doc in documents
        ]
        # ponytail: pointwise-scoring assumption (Cohere/Voyage cross-encoders) — a future LISTWISE
        # reranker would break per-(query, doc) caching and must gate this off (§5/§10/§13).
        def score(docs: list[str]) -> list[float]:
            return self._inner.rerank_scores(query, docs)

        call = _call_connector(
            self._cache, self._namespace, self._service, self._take_expiry_headers, score
        )
        # scores ALIGNED 1:1 to documents (§3.4 contract)
        return _serve_cached(self._cache, keys, documents, call, namespace=self._namespace)


class CachingSearcher(Searcher):
    """Decorator over a leaf ``Searcher``: memoize ranked lists per ``(index_version, identity,
    top_k, query)``. Backend-agnostic — ``index_version`` (index fingerprint) and ``identity``
    (leaf identity) are opaque strings the backend supplies (§4).

    ``query_embedder`` is a vector leaf's embedder. If that is behind a caching proxy, a list goes to
    its namespace with the expiry of its query vector, and is not kept when the vector is not (§5.5).
    """

    def __init__(
        self,
        inner: Searcher,
        cache: DiskCache,
        *,
        index_version: str,
        identity: str,
        query_embedder: CachingEmbedder | None = None,
    ) -> None:
        self._inner, self._cache = inner, cache
        self._index_version, self._identity = index_version, identity
        self._query_embedder = query_embedder
        self._namespace = None if query_embedder is None else query_embedder.namespace

    def search(self, query: str, *, top_k: int) -> list[ScoredDoc]:
        return self.bulk_search([query], top_k=top_k)[0]  # single-query case (DRY)

    def bulk_search(self, queries: Sequence[str], *, top_k: int) -> list[list[ScoredDoc]]:
        if not queries:
            return []
        keys = [search_key(self._index_version, self._identity, top_k, q) for q in queries]

        def compute(miss_queries: list[str]) -> tuple[list[list[list[Any]]], list[float | None]]:
            lists = self._inner.bulk_search(miss_queries, top_k=top_k)  # ONLY missing queries hit ES
            encoded_lists = [[[d.doc_id, d.score] for d in lst] for lst in lists]  # -> JSON-native
            if self._namespace is None:
                return encoded_lists, [None] * len(encoded_lists)
            assert self._query_embedder is not None  # the namespace is its
            return encoded_lists, [self._query_embedder.query_expiry([q]) for q in miss_queries]

        encoded = _serve_cached(self._cache, keys, queries, compute, namespace=self._namespace)
        return [[ScoredDoc(doc_id, score) for doc_id, score in lst] for lst in encoded]
