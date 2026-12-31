"""Direct inference-provider connectors — embeddings + rerank (docs/architecture.md §3.4, §5.4).

The harness calls Cohere / Voyage / OpenAI **directly** (ES is no longer an inference gateway,
§1.1) so we have fine-grained control over batching, rate limiting, retries, and — crucially —
**failure inspection**: every non-recoverable error surfaces as a :class:`ProviderError` carrying
the provider, HTTP status, URL, and the raw response body (never swallowed).

Two seams (§3.4), realized here as concrete connectors:

- :class:`Embedder` (``embed_documents`` / ``embed_queries`` → dense vectors; a ``dim`` property):
  :class:`OpenAIEmbedder`, :class:`CohereEmbedder`, :class:`VoyageEmbedder`. The indexer embeds the
  corpus and writes ``dense_vector`` fields; ``VectorSearch`` embeds the query and runs ES ``knn``.
- :class:`RerankClient` (``rerank_scores`` → one relevance score per document, aligned to input):
  :class:`CohereReranker`, :class:`VoyageReranker`. A backend ``Reranker`` (ES ``ESReranker``) fetches
  candidate doc-text and calls this over it. **OpenAI has no reranker** — a reranker configured with
  ``provider: openai`` is rejected by :func:`benchmark.reranking.make_reranker`.

The provider->class dispatch tables + the ``make_embedder`` / ``make_reranker`` factories live in the
``benchmark.embedding`` / ``benchmark.reranking`` layers (c/d); this module holds only the concrete
connectors.

Zero new dependencies (CLAUDE.md — favor stdlib): HTTP is stdlib :mod:`urllib.request` + :mod:`json`.
The three providers share nearly identical REST shapes, so one :func:`_request_json` (retry/backoff
on 429/5xx, honoring ``Retry-After`` and ``x-should-retry: false``) + a :class:`RateLimiter`
(``requests_per_minute``) back every connector. The state call of a caching proxy
(:func:`fetch_proxy_state`, §5.5) uses it too. Imports only ``benchmark.common`` + stdlib — never a
backend/dataset (§11).
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Sequence

from benchmark.common.cache import CacheStateError, ProxyState, ProxyUnreachableError
from benchmark.common.logging_setup import get_logger
from benchmark.common.protocols import Embedder, RerankClient

logger = get_logger(__name__)

#: Default per-request socket timeout (seconds). Embedding a full batch can be slow; generous.
_DEFAULT_TIMEOUT = 60.0
#: Socket timeout of the state call: a proxy may need about 90 seconds to answer it (§5.5).
_STATE_TIMEOUT = 120.0
#: Default retry budget for a single request on a retryable status / connection error.
_DEFAULT_MAX_RETRIES = 5
#: Base seconds for exponential backoff (``base * 2**attempt``), capped by :data:`_BACKOFF_CAP`.
_BACKOFF_BASE = 1.0
_BACKOFF_CAP = 30.0
#: HTTP statuses worth retrying: 429 (rate limit) + transient 5xx. A 4xx (auth, bad request) is a
#: hard error — surfaced immediately with its body so the cause is visible.
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

#: Per-provider default max texts per embedding request (provider batch limits, verified):
#: OpenAI 2048 inputs/req, Cohere 96 texts/req, Voyage 128 inputs/req. Overridable via
#: ``settings.batch_size``. The embedder sub-chunks any longer input to this size.
_DEFAULT_EMBED_BATCH: Mapping[str, int] = {"openai": 2048, "cohere": 96, "voyage": 128}

#: Probe text used to discover an embedder's output dimensionality once, when ``settings.dims`` is
#: absent (§3.5): the dense_vector mapping needs ``dims`` before ingest, and the authoritative source
#: is the provider itself.
_DIM_PROBE_TEXT = "dimension probe"


class ProviderError(RuntimeError):
    """A provider request failed unrecoverably — carries the raw context for inspection (§3.4).

    ``status`` is the HTTP code (``None`` for a connection-level failure with no response).
    ``body`` is the raw response body (or the connection error reason), truncated in the message but
    kept whole on the attribute so a caller can log/inspect the provider's own error payload.
    """

    def __init__(self, provider: str, status: int | None, url: str, body: str) -> None:
        self.provider = provider
        self.status = status
        self.url = url
        self.body = body
        status_str = "no HTTP response" if status is None else f"HTTP {status}"
        super().__init__(f"{provider} request to {url} failed ({status_str}): {body[:500]}")


class RateLimiter:
    """A minimal single-thread request-spacing limiter from ``requests_per_minute`` (§3.4).

    Enforces a minimum interval of ``60 / requests_per_minute`` seconds between successive
    :meth:`acquire` calls (a monotonic-clock spacing, not a burst bucket — the harness issues
    requests serially). ``None``/``0`` requests_per_minute disables limiting (a no-op).

    ponytail: serial spacing, not a token bucket — the harness embeds/reranks one request at a time.
    Swap for a concurrency-aware limiter only if requests ever go parallel.
    """

    def __init__(self, requests_per_minute: int | None) -> None:
        self._min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self._min_interval <= 0.0:
            return
        now = time.monotonic()
        if now < self._next_allowed:
            time.sleep(self._next_allowed - now)
            now = self._next_allowed
        self._next_allowed = now + self._min_interval


def _retry_delay(exc: urllib.error.HTTPError | None, attempt: int) -> float:
    """Seconds to wait before the next retry: honor ``Retry-After`` if present, else exp backoff."""
    retry_after = exc.headers.get("Retry-After") if exc is not None and exc.headers else None
    if retry_after is not None:
        try:
            return min(float(retry_after), _BACKOFF_CAP)
        except ValueError:
            # A non-numeric Retry-After (HTTP-date form) — fall back to backoff rather than parse it.
            logger.warning("non-numeric Retry-After %r; using backoff", retry_after)
    return min(_BACKOFF_BASE * (2**attempt), _BACKOFF_CAP)


def _error_body(exc: urllib.error.HTTPError) -> str:
    """The body of an error response; reading it can fail like reading any other."""
    try:
        return exc.read().decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException) as read_error:
        return f"(body not read: {type(read_error).__name__})"


def _request_json(
    url: str,
    *,
    method: str,
    data: bytes | None,
    headers: Mapping[str, str],
    provider: str,
    rate_limiter: RateLimiter,
    timeout: float,
    max_retries: int,
    open_url: Callable[..., Any] | None = None,
    retry_lost: bool = False,
    log_body: bool = True,
) -> tuple[Any, Any]:
    """Send one request, return the parsed JSON body and the response headers (§5.4).

    Retried up to ``max_retries`` with exponential backoff honoring ``Retry-After``: a status of
    :data:`_RETRYABLE_STATUS` unless the response says ``x-should-retry: false``, and a failure that
    urllib reports as :class:`~urllib.error.URLError` (refused, DNS, a timeout while connecting or
    sending). Our own timeout while waiting for the response or reading it, a dropped connection and
    a cut body are retried only with ``retry_lost``: the provider may have done, and billed, the
    work. Every failure ends as :class:`ProviderError`.
    """
    attempt = 0
    while True:
        rate_limiter.acquire()
        request = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
        http_error: urllib.error.HTTPError | None = None
        failure: Exception
        try:
            with (open_url or urllib.request.urlopen)(request, timeout=timeout) as response:
                raw = response.read()
                response_headers = response.headers
            break
        except urllib.error.HTTPError as exc:
            http_error, failure, status = exc, exc, exc.code
            body = _error_body(exc)
            final = exc.headers is not None and (
                exc.headers.get("x-should-retry", "").strip().lower() == "false"
            )
            retry = exc.code in _RETRYABLE_STATUS and not final
        except urllib.error.URLError as exc:  # connection-level, no HTTP status
            failure, status, body, retry = exc, None, str(exc.reason), True
        except (OSError, http.client.HTTPException) as exc:  # the request went out, the answer did not arrive
            failure, status, body, retry = exc, None, f"{type(exc).__name__}: {exc}", retry_lost
        if not retry or attempt >= max_retries:
            raise ProviderError(provider, status, url, body) from failure
        delay = _retry_delay(http_error, attempt)
        logger.warning(
            "%s %s (attempt %d/%d); retrying in %.1fs: %s",
            provider, "connection error" if status is None else f"HTTP {status}",
            attempt + 1, max_retries, delay, body[:200] if log_body else "",
        )
        time.sleep(delay)
        attempt += 1
    try:
        return json.loads(raw.decode("utf-8")), response_headers
    except ValueError:  # not UTF-8, or not JSON; the body stays out of the error
        raise ProviderError(provider, 200, url, "the response is not a JSON document") from None


# --- the state call of a caching proxy (§5.5) --------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect of the state call is an error: urllib would send the token to the new location."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def fetch_proxy_state(
    proxy_url: str,
    api_key: str,
    *,
    timeout: float = _STATE_TIMEOUT,
    max_retries: int = _DEFAULT_MAX_RETRIES,
) -> ProxyState:
    """``GET <proxy_url>/_proxy/state`` with the token of a service behind the proxy (§5.5).

    Raises :class:`CacheStateError`, whose message has the URL and the status, never the token or a
    response body; its subclass :class:`ProxyUnreachableError` if no HTTP answer came.
    """
    url = f"{proxy_url}/_proxy/state"
    try:
        answer, _ = _request_json(
            url,
            method="GET",
            data=None,
            headers={"Authorization": f"Bearer {api_key}"},
            provider="state",
            rate_limiter=RateLimiter(None),
            timeout=timeout,
            max_retries=max_retries,
            open_url=urllib.request.build_opener(_NoRedirect).open,
            retry_lost=True,  # the state call costs no upstream call
            log_body=False,
        )
    except ProviderError as exc:
        if exc.status == 200:
            raise CacheStateError(f"state call to {url}: the answer is not JSON") from None
        outcome = "no HTTP response" if exc.status is None else f"HTTP {exc.status}"
        if exc.status == 404:
            outcome += " (the server has no state route, or cache.proxy_url is wrong)"
        error = ProxyUnreachableError if exc.status is None else CacheStateError
        raise error(f"state call to {url} failed: {outcome}") from None
    except ValueError:  # http.client refuses a header value, and its message holds the token
        raise CacheStateError(
            f"state call to {url}: the request could not be built; check the URL and the key"
        ) from None
    malformed = CacheStateError(f"state call to {url}: malformed answer")
    if not isinstance(answer, dict) or not {"layer", "state", "epoch"} <= answer.keys():
        raise malformed
    layer, state, epoch = answer["layer"], answer["state"], answer["epoch"]
    if not isinstance(layer, str) or not layer:
        raise malformed
    if state == "open":
        if not isinstance(epoch, str) or not epoch:
            raise malformed
        return ProxyState(layer, state, epoch)
    if state in ("closed", "purged"):
        return ProxyState(layer, state, None)
    raise malformed


# --- shared settings parsing -------------------------------------------------------------------


class _Connector:
    """Shared connector plumbing: auth, model, endpoint URL, rate limiter, timeout, retries (§3.4).

    ``settings`` (an ``embedder``/``reranker`` service's ``settings`` block, §10) supplies
    ``api_key`` (required), ``model_id`` (required), optional ``rate_limit.requests_per_minute``,
    ``batch_size``, ``dims``, ``timeout``, ``max_retries``, ``base_url``.
    """

    provider: str
    default_url: str

    def __init__(self, name: str, settings: Mapping[str, Any]) -> None:
        self.id = name  # the config service name; == the embedder id used for sem-field naming (§3.5)
        self.api_key = _require_setting(settings, "api_key", self.provider, name)
        self.model = _require_setting(settings, "model_id", self.provider, name)
        rate_limit = settings.get("rate_limit") or {}
        self.rate_limiter = RateLimiter(rate_limit.get("requests_per_minute"))
        self.url = str(settings.get("base_url", self.default_url))
        self.timeout = float(settings.get("timeout", _DEFAULT_TIMEOUT))
        self.max_retries = int(settings.get("max_retries", _DEFAULT_MAX_RETRIES))
        # cost counters (the PRIMARY, rate-limit-independent cost figure): provider requests made
        # (``n_calls``), documents embedded/scored (``n_docs``), and billed tokens where the provider
        # reports them (``n_tokens``). Always on — plain int adds, they never touch the cache or a
        # metric, so a run stays byte-identical (§9.1). Surfaced through :meth:`counters`; the runner
        # snapshots per-pipeline deltas for the per-system cost/latency table.
        self.n_calls = 0
        self.n_docs = 0
        self.n_tokens = 0
        self._expiry_headers: list[str | None] = []

    def _post(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        response, headers = _request_json(
            self.url,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            provider=self.provider,
            rate_limiter=self.rate_limiter,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        self._expiry_headers.append(headers.get("X-Cache-Expires"))
        return response

    def take_expiry_headers(self) -> list[str | None]:
        """``X-Cache-Expires`` of each response since the last take, ``None`` where absent (§5.5)."""
        taken, self._expiry_headers = self._expiry_headers, []
        return taken

    def _post_counted(self, payload: Mapping[str, Any], *, n_docs: int) -> dict[str, Any]:
        """:meth:`_post` + record the cost counters for the one provider request (§3.4).

        One request = one call; ``n_docs`` is the documents embedded/scored in it; tokens are added
        only when the provider reports them (:meth:`_usage_tokens`, ``None`` otherwise). Counting sits
        HERE (not in :meth:`_post`) because only the caller knows ``n_docs``, and only the response
        carries the usage block.
        """
        response = self._post(payload)
        self.n_calls += 1
        self.n_docs += n_docs
        tokens = self._usage_tokens(response)
        if tokens is not None:
            self.n_tokens += tokens
        return response

    def _usage_tokens(self, response: Mapping[str, Any]) -> int | None:
        """Billed tokens the provider reports for one response, or ``None`` (§3.4).

        Default ``None`` (no token accounting). Embedders whose provider returns a usage block override
        this to parse it; rerankers keep the default (Cohere/Voyage rerank bill in search-units, not
        tokens, so ``n_tokens`` stays 0 for rerank).
        """
        return None

    def counters(self) -> dict[str, int]:
        """The accumulated cost counters: ``{n_calls, n_docs, n_tokens}`` (§3.4)."""
        return {"n_calls": self.n_calls, "n_docs": self.n_docs, "n_tokens": self.n_tokens}


def _require_setting(settings: Mapping[str, Any], key: str, provider: str, name: str) -> str:
    value = settings.get(key)
    if value is None:
        raise ValueError(f"{provider} service {name!r} requires settings.{key}")
    return str(value)


# --- embedders ---------------------------------------------------------------------------------


class _BaseEmbedder(_Connector, Embedder):
    """Common embedder machinery: batching + one-shot ``dim`` discovery (§3.4/§3.5).

    Subclasses implement :meth:`_embed` (one provider call for a within-limit batch, ``is_query``
    selecting the provider's document/query input mode). ``embed_documents`` / ``embed_queries``
    sub-chunk arbitrary input to ``batch_size`` so a 43K-doc corpus never exceeds a provider's
    per-request cap. ``dim`` is taken from ``settings.dims`` if given (move-with-certainty), else
    discovered once by embedding a probe text (the authoritative source is the provider).
    """

    def __init__(self, name: str, settings: Mapping[str, Any]) -> None:
        super().__init__(name, settings)
        self.batch_size = int(settings.get("batch_size", _DEFAULT_EMBED_BATCH[self.provider]))
        dims = settings.get("dims")
        self._dims: int | None = int(dims) if dims is not None else None

    @property
    def dim(self) -> int:
        if self._dims is None:
            probe = self._embed([_DIM_PROBE_TEXT], is_query=False)
            self._dims = len(probe[0])
            logger.info(
                "%s embedder %r discovered dim=%d (model=%s)",
                self.provider, self.id, self._dims, self.model,
            )
        return self._dims

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_batched(texts, is_query=False)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_batched(texts, is_query=True)

    def _embed_batched(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed(list(texts[start : start + self.batch_size]), is_query=is_query))
        _check_count(vectors, texts, self.provider, self.id)
        return vectors

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        raise NotImplementedError


def _check_count(got: Sequence[Any], texts: Sequence[str], provider: str, name: str) -> None:
    """A provider must return exactly one vector/score per input — surface a mismatch, never pad."""
    if len(got) != len(texts):
        raise ProviderError(
            provider, None, name,
            f"expected {len(texts)} results, got {len(got)} (provider returned a truncated batch)",
        )


class OpenAIEmbedder(_BaseEmbedder):
    """OpenAI ``/v1/embeddings`` (``text-embedding-3-*``). No document/query input mode.

    When ``settings.dims`` is set it is sent as the ``dimensions`` request param (OpenAI -3 models
    support output-dim truncation) AND used as the dense_vector ``dims`` — so no probe is needed.
    """

    provider = "openai"
    default_url = "https://api.openai.com/v1/embeddings"

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model, "input": list(texts), "encoding_format": "float"}
        if self._dims is not None:
            payload["dimensions"] = self._dims
        response = self._post_counted(payload, n_docs=len(texts))
        ordered = sorted(response["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in ordered]

    def _usage_tokens(self, response: Mapping[str, Any]) -> int | None:
        tokens = (response.get("usage") or {}).get("total_tokens")  # OpenAI usage block
        return int(tokens) if tokens is not None else None


class CohereEmbedder(_BaseEmbedder):
    """Cohere ``/v2/embed`` (``embed-*-v3.0``). ``input_type`` distinguishes document vs query."""

    provider = "cohere"
    default_url = "https://api.cohere.com/v2/embed"

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        payload = {
            "model": self.model,
            "texts": list(texts),
            "input_type": "search_query" if is_query else "search_document",
            "embedding_types": ["float"],
        }
        response = self._post_counted(payload, n_docs=len(texts))
        return response["embeddings"]["float"]

    def _usage_tokens(self, response: Mapping[str, Any]) -> int | None:
        # Cohere v2 embed reports billed input tokens under meta.billed_units.
        billed = (response.get("meta") or {}).get("billed_units") or {}
        tokens = billed.get("input_tokens")
        return int(tokens) if tokens is not None else None


class VoyageEmbedder(_BaseEmbedder):
    """Voyage ``/v1/embeddings`` (``voyage-3*``). ``input_type`` distinguishes document vs query."""

    provider = "voyage"
    default_url = "https://api.voyageai.com/v1/embeddings"

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": list(texts),
            "input_type": "query" if is_query else "document",
        }
        response = self._post_counted(payload, n_docs=len(texts))
        ordered = sorted(response["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in ordered]

    def _usage_tokens(self, response: Mapping[str, Any]) -> int | None:
        tokens = (response.get("usage") or {}).get("total_tokens")  # Voyage usage block
        return int(tokens) if tokens is not None else None


# --- rerankers ---------------------------------------------------------------------------------


class _BaseReranker(_Connector, RerankClient):
    """Common reranker machinery: request all documents scored, realign to input order (§5.4).

    Subclasses implement :meth:`_rerank_response` (one provider call) + :attr:`_results_key` /
    :attr:`_top_param`. The provider returns results in RELEVANCE order carrying each doc's input
    ``index`` and ``relevance_score``; :meth:`rerank_scores` places each score back at its input
    index and returns a list ALIGNED to ``documents`` (so ``rerank_local`` reorders correctly). We
    request a score for EVERY document (``top_n``/``top_k`` = ``len(documents)``); a missing index
    (a truncated response) raises rather than defaulting to 0.
    """

    _results_key: str  # response key holding the per-doc results list
    _top_param: str  # request param capping returned results ("top_n" cohere / "top_k" voyage)

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        response = self._post_counted(
            {
                "model": self.model,
                "query": query,
                "documents": list(documents),
                self._top_param: len(documents),
            },
            n_docs=len(documents),  # documents scored this rerank call (per query)
        )
        scores: list[float | None] = [None] * len(documents)
        for item in response[self._results_key]:
            scores[item["index"]] = float(item["relevance_score"])
        missing = [idx for idx, score in enumerate(scores) if score is None]
        if missing:
            raise ProviderError(
                self.provider, None, self.url,
                f"reranker returned no score for input indices {missing[:10]} "
                f"({len(missing)} of {len(documents)} documents unscored)",
            )
        return [score for score in scores if score is not None]


class CohereReranker(_BaseReranker):
    """Cohere ``/v2/rerank`` (``rerank-v3.5``). Results under ``results``; cap param ``top_n``."""

    provider = "cohere"
    default_url = "https://api.cohere.com/v2/rerank"
    _results_key = "results"
    _top_param = "top_n"


class VoyageReranker(_BaseReranker):
    """Voyage ``/v1/rerank`` (``rerank-2``/``rerank-2.5``). Results under ``data``; cap param ``top_k``."""

    provider = "voyage"
    default_url = "https://api.voyageai.com/v1/rerank"
    _results_key = "data"
    _top_param = "top_k"
