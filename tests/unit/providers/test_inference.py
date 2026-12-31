"""Offline unit tests for the provider connectors (docs/architecture.md §3.4, §5.4).

``urllib.request.urlopen`` is MOCKED — NO network. Covers, per provider: request URL + method +
bearer auth + JSON body shape; response parsing/index-alignment; document-vs-query input mode;
batching (sub-chunking beyond ``batch_size``); ``dim`` probe vs explicit ``settings.dims``; the
one-score-per-input guard; rerank index-realignment + the missing-index guard; the ``RateLimiter``
spacing; retry-on-429-then-success (+ ``Retry-After``); non-retryable + exhausted-retry surfacing as
``ProviderError``; and the ``make_embedder``/``make_reranker`` provider dispatch (openai has no
reranker).
"""

from __future__ import annotations

import io
import json
import math
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from benchmark.common import cache
from benchmark.embedding import make_embedder
from benchmark.providers import inference as providers
from benchmark.providers.inference import (
    CohereEmbedder,
    CohereReranker,
    OpenAIEmbedder,
    ProviderError,
    RateLimiter,
    VoyageEmbedder,
    VoyageReranker,
)
from benchmark.reranking import make_reranker
from tests.unit.fake_proxy import FakeServer, Handler


class _Resp:
    """A fake urlopen return: a context manager whose ``read()`` yields the JSON body bytes."""

    def __init__(self, payload: Any) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self.headers: dict[str, str] = {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


def _http_error(code: int, body: str = '{"error":"boom"}', headers: dict[str, str] | None = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.example/x", code, "msg", headers or {}, io.BytesIO(body.encode()))


def _install(monkeypatch: pytest.MonkeyPatch, responses: list[Any]) -> list[urllib.request.Request]:
    """Patch ``urlopen`` to return/raise ``responses`` in order; return the captured Request list.

    Also no-ops ``time.sleep`` so retry/backoff tests don't actually wait.
    """
    calls: list[urllib.request.Request] = []
    queue = list(responses)

    def fake_urlopen(request: urllib.request.Request, timeout: Any = None) -> Any:
        calls.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Resp(item)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(providers.time, "sleep", lambda _seconds: None)
    return calls


def _body(request: urllib.request.Request) -> dict[str, Any]:
    return json.loads(request.data)  # type: ignore[arg-type]


# --- OpenAI embedder --------------------------------------------------------------------------


def test_openai_embed_request_shape_and_index_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    # response returned OUT of index order -> must be realigned by "index".
    calls = _install(monkeypatch, [{"data": [
        {"index": 1, "embedding": [0.3, 0.4]},
        {"index": 0, "embedding": [0.1, 0.2]},
    ]}])
    embedder = OpenAIEmbedder("oai", {"api_key": "sk-test", "model_id": "text-embedding-3-small"})

    vectors = embedder.embed_documents(["a", "b"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]  # realigned by index
    request = calls[0]
    assert request.full_url == "https://api.openai.com/v1/embeddings"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer sk-test"
    assert request.get_header("Content-type") == "application/json"
    payload = _body(request)
    assert payload == {"model": "text-embedding-3-small", "input": ["a", "b"], "encoding_format": "float"}


def test_openai_dims_setting_sent_as_dimensions_and_skips_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, [{"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0]}]}])
    embedder = OpenAIEmbedder("oai", {"api_key": "k", "model_id": "text-embedding-3-small", "dims": 3})

    assert embedder.dim == 3  # from settings.dims — no probe call
    assert calls == []  # dim did NOT hit the network

    embedder.embed_queries(["q"])
    assert _body(calls[0])["dimensions"] == 3  # dims forwarded to OpenAI as the output-dim param


# --- Cohere embedder --------------------------------------------------------------------------


def test_cohere_embed_input_type_document_vs_query(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, [
        {"embeddings": {"float": [[1.0, 2.0]]}},
        {"embeddings": {"float": [[3.0, 4.0]]}},
    ])
    embedder = CohereEmbedder("co", {"api_key": "k", "model_id": "embed-english-v3.0"})

    assert embedder.embed_documents(["d"]) == [[1.0, 2.0]]
    assert embedder.embed_queries(["q"]) == [[3.0, 4.0]]

    assert calls[0].full_url == "https://api.cohere.com/v2/embed"
    doc_body = _body(calls[0])
    assert doc_body["texts"] == ["d"]
    assert doc_body["input_type"] == "search_document"
    assert doc_body["embedding_types"] == ["float"]
    assert _body(calls[1])["input_type"] == "search_query"


# --- Voyage embedder --------------------------------------------------------------------------


def test_voyage_embed_input_type_and_index_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, [{"data": [
        {"index": 0, "embedding": [1.0]},
        {"index": 1, "embedding": [2.0]},
    ]}])
    embedder = VoyageEmbedder("vo", {"api_key": "k", "model_id": "voyage-3.5"})

    assert embedder.embed_queries(["q0", "q1"]) == [[1.0], [2.0]]
    request = calls[0]
    assert request.full_url == "https://api.voyageai.com/v1/embeddings"
    payload = _body(request)
    assert payload["input"] == ["q0", "q1"]
    assert payload["input_type"] == "query"  # embed_queries -> query mode


# --- batching + dim probe + count guard -------------------------------------------------------


def test_embed_batches_sub_chunk_and_concatenate_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # batch_size 2 over 3 texts -> TWO provider calls; vectors concatenated in input order.
    calls = _install(monkeypatch, [
        {"data": [{"index": 0, "embedding": [0.0]}, {"index": 1, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [2.0]}]},
    ])
    embedder = OpenAIEmbedder("oai", {"api_key": "k", "model_id": "m", "batch_size": 2})

    vectors = embedder.embed_documents(["a", "b", "c"])

    assert vectors == [[0.0], [1.0], [2.0]]
    assert len(calls) == 2
    assert _body(calls[0])["input"] == ["a", "b"]
    assert _body(calls[1])["input"] == ["c"]


def test_dim_probe_when_no_dims_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, [{"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0, 0.0]}]}])
    embedder = OpenAIEmbedder("oai", {"api_key": "k", "model_id": "m"})

    assert embedder.dim == 4  # probed once
    assert len(calls) == 1  # one probe request
    assert _body(calls[0])["input"] == [providers._DIM_PROBE_TEXT]
    assert embedder.dim == 4  # cached — no second probe
    assert len(calls) == 1


def test_embed_count_mismatch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # provider returns fewer vectors than inputs (a truncated batch) -> surface, never pad.
    _install(monkeypatch, [{"data": [{"index": 0, "embedding": [1.0]}]}])
    embedder = OpenAIEmbedder("oai", {"api_key": "k", "model_id": "m"})
    with pytest.raises(ProviderError, match="expected 2 results, got 1"):
        embedder.embed_documents(["a", "b"])


# --- rerankers --------------------------------------------------------------------------------


def test_cohere_rerank_realigns_by_index_and_requests_all(monkeypatch: pytest.MonkeyPatch) -> None:
    # results in RELEVANCE order (not input order) -> realign to input by "index".
    calls = _install(monkeypatch, [{"results": [
        {"index": 2, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.1},
        {"index": 1, "relevance_score": 0.5},
    ]}])
    reranker = CohereReranker("co", {"api_key": "k", "model_id": "rerank-v3.5"})

    scores = reranker.rerank_scores("q", ["d0", "d1", "d2"])

    assert scores == [0.1, 0.5, 0.9]  # aligned to input order
    request = calls[0]
    assert request.full_url == "https://api.cohere.com/v2/rerank"
    payload = _body(request)
    assert payload["query"] == "q"
    assert payload["documents"] == ["d0", "d1", "d2"]
    assert payload["top_n"] == 3  # request a score for EVERY document


def test_voyage_rerank_uses_data_and_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, [{"data": [
        {"index": 0, "relevance_score": 0.2},
        {"index": 1, "relevance_score": 0.8},
    ]}])
    reranker = VoyageReranker("vo", {"api_key": "k", "model_id": "rerank-2.5"})

    assert reranker.rerank_scores("q", ["a", "b"]) == [0.2, 0.8]
    assert calls[0].full_url == "https://api.voyageai.com/v1/rerank"
    assert _body(calls[0])["top_k"] == 2


def test_rerank_missing_index_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # provider scored only 2 of 3 documents -> a missing input index must surface, not default to 0.
    _install(monkeypatch, [{"results": [
        {"index": 0, "relevance_score": 0.1},
        {"index": 2, "relevance_score": 0.9},
    ]}])
    reranker = CohereReranker("co", {"api_key": "k", "model_id": "m"})
    with pytest.raises(ProviderError, match="no score for input indices"):
        reranker.rerank_scores("q", ["d0", "d1", "d2"])


def test_rerank_empty_documents_no_request(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, [])
    reranker = CohereReranker("co", {"api_key": "k", "model_id": "m"})
    assert reranker.rerank_scores("q", []) == []
    assert calls == []  # no round trip for an empty candidate list


# --- rate limiter -----------------------------------------------------------------------------


def test_rate_limiter_spaces_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(providers.time, "monotonic", lambda: 0.0)  # clock frozen at 0
    monkeypatch.setattr(providers.time, "sleep", lambda seconds: slept.append(seconds))

    limiter = RateLimiter(requests_per_minute=60)  # min interval 1.0s
    limiter.acquire()  # first: no wait (now >= next_allowed)
    limiter.acquire()  # second: must wait the full interval
    assert slept == [pytest.approx(1.0)]


def test_rate_limiter_none_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(providers.time, "sleep", lambda seconds: slept.append(seconds))
    limiter = RateLimiter(requests_per_minute=None)
    limiter.acquire()
    limiter.acquire()
    assert slept == []  # disabled


# --- retry + error surfacing ------------------------------------------------------------------


def test_retry_on_429_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(providers.time, "sleep", lambda seconds: slept.append(seconds))
    # first attempt 429 (with Retry-After), then success.
    calls: list[urllib.request.Request] = []
    queue: list[Any] = [_http_error(429, headers={"Retry-After": "2"}), {"data": [{"index": 0, "embedding": [1.0]}]}]

    def fake_urlopen(request: urllib.request.Request, timeout: Any = None) -> Any:
        calls.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Resp(item)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    embedder = OpenAIEmbedder("oai", {"api_key": "k", "model_id": "m"})

    assert embedder.embed_documents(["a"]) == [[1.0]]
    assert len(calls) == 2  # retried once
    assert slept == [pytest.approx(2.0)]  # honored Retry-After


def test_non_retryable_status_surfaces_body(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, [_http_error(401, body='{"error":"bad key"}')])
    embedder = CohereEmbedder("co", {"api_key": "wrong", "model_id": "m"})
    with pytest.raises(ProviderError) as excinfo:
        embedder.embed_documents(["a"])
    assert excinfo.value.status == 401
    assert "bad key" in excinfo.value.body  # the raw provider body is preserved for inspection


def test_retries_exhausted_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # every attempt 503 -> after max_retries the last error surfaces as a ProviderError.
    _install(monkeypatch, [_http_error(503) for _ in range(10)])
    embedder = CohereEmbedder("co", {"api_key": "k", "model_id": "m", "max_retries": 2})
    with pytest.raises(ProviderError) as excinfo:
        embedder.embed_documents(["a"])
    assert excinfo.value.status == 503


# --- factory dispatch -------------------------------------------------------------------------


def test_make_embedder_dispatches_by_provider() -> None:
    assert isinstance(make_embedder("e", "openai", {"api_key": "k", "model_id": "m"}), OpenAIEmbedder)
    assert isinstance(make_embedder("e", "cohere", {"api_key": "k", "model_id": "m"}), CohereEmbedder)
    assert isinstance(make_embedder("e", "voyage", {"api_key": "k", "model_id": "m"}), VoyageEmbedder)


def test_make_embedder_unknown_provider_raises() -> None:
    with pytest.raises(ValueError, match="unknown embedder provider"):
        make_embedder("e", "elasticsearch", {"api_key": "k", "model_id": "m"})


def test_make_reranker_dispatches_and_rejects_openai() -> None:
    assert isinstance(make_reranker("r", "cohere", {"api_key": "k", "model_id": "m"}), CohereReranker)
    assert isinstance(make_reranker("r", "voyage", {"api_key": "k", "model_id": "m"}), VoyageReranker)
    with pytest.raises(ValueError, match="openai has no reranker"):
        make_reranker("r", "openai", {"api_key": "k", "model_id": "m"})


def test_connector_requires_api_key_and_model_id() -> None:
    with pytest.raises(ValueError, match="requires settings.api_key"):
        OpenAIEmbedder("oai", {"model_id": "m"})
    with pytest.raises(ValueError, match="requires settings.model_id"):
        CohereReranker("co", {"api_key": "k"})


# --- cost counters -----------------------------------------------------------------------


def test_embedder_counts_calls_docs_and_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    # batch_size 2 over 3 docs -> TWO provider requests; n_docs = 3; tokens summed from usage.
    _install(monkeypatch, [
        {"data": [{"index": 0, "embedding": [0.0]}, {"index": 1, "embedding": [1.0]}],
         "usage": {"total_tokens": 12}},
        {"data": [{"index": 0, "embedding": [2.0]}], "usage": {"total_tokens": 5}},
    ])
    embedder = OpenAIEmbedder("oai", {"api_key": "k", "model_id": "m", "batch_size": 2})

    assert embedder.counters() == {"n_calls": 0, "n_docs": 0, "n_tokens": 0}  # nothing yet
    embedder.embed_documents(["a", "b", "c"])
    assert embedder.counters() == {"n_calls": 2, "n_docs": 3, "n_tokens": 17}


def test_cohere_embed_counts_tokens_from_billed_units(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, [
        {"embeddings": {"float": [[1.0]]}, "meta": {"billed_units": {"input_tokens": 7}}},
    ])
    embedder = CohereEmbedder("co", {"api_key": "k", "model_id": "embed-english-v3.0"})
    embedder.embed_queries(["q"])
    assert embedder.counters() == {"n_calls": 1, "n_docs": 1, "n_tokens": 7}


def test_embedder_counts_docs_when_provider_omits_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    # No usage block reported -> n_tokens stays 0, calls/docs still counted (tokens are best-effort).
    _install(monkeypatch, [{"data": [{"index": 0, "embedding": [0.0]}]}])
    embedder = OpenAIEmbedder("oai", {"api_key": "k", "model_id": "m"})
    embedder.embed_documents(["a"])
    assert embedder.counters() == {"n_calls": 1, "n_docs": 1, "n_tokens": 0}


def test_reranker_counts_calls_and_docs_scored(monkeypatch: pytest.MonkeyPatch) -> None:
    # rerank calls (one per query) + documents scored are the PRIMARY rerank cost figure.
    _install(monkeypatch, [
        {"results": [{"index": i, "relevance_score": 1.0 / (i + 1)} for i in range(3)]},
        {"results": [{"index": i, "relevance_score": 1.0 / (i + 1)} for i in range(2)]},
    ])
    reranker = CohereReranker("co", {"api_key": "k", "model_id": "rerank-v3.5"})
    reranker.rerank_scores("q1", ["d0", "d1", "d2"])
    reranker.rerank_scores("q2", ["d0", "d1"])
    # two queries -> 2 calls, 5 docs scored; rerank reports no tokens -> n_tokens 0.
    assert reranker.counters() == {"n_calls": 2, "n_docs": 5, "n_tokens": 0}


def test_reranker_empty_documents_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, [])
    reranker = CohereReranker("co", {"api_key": "k", "model_id": "m"})
    reranker.rerank_scores("q", [])
    assert reranker.counters() == {"n_calls": 0, "n_docs": 0, "n_tokens": 0}  # no round trip, no count


# --- the failure model over a real socket (§5.4) ----------------------------------------------


@pytest.fixture
def serve(local_http: None) -> Iterator[Callable[[Callable[[Handler], None]], FakeServer]]:
    servers: list[FakeServer] = []

    def _serve(respond: Callable[[Handler], None]) -> FakeServer:
        servers.append(FakeServer(respond))
        return servers[-1]

    yield _serve
    for server in servers:
        server.close()


@pytest.fixture
def slept(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr(providers.time, "sleep", waits.append)
    return waits


def _connector(url: str, **settings: Any) -> OpenAIEmbedder:
    return OpenAIEmbedder("oai", {"api_key": "sk-secret", "model_id": "m", "base_url": url, **settings})


@pytest.mark.parametrize("status", [502, 503, 504])
def test_should_retry_false_is_final_on_502_503_504(
    serve: Any, slept: list[float], status: int
) -> None:
    server = serve(lambda h: h.reply(status, {"e": 1}, {"x-should-retry": " False "}))
    with pytest.raises(ProviderError) as excinfo:
        _connector(server.url).embed_documents(["a"])
    assert (excinfo.value.status, len(server.requests), slept) == (status, 1, [])


def test_other_should_retry_values_still_retry(serve: Any, slept: list[float]) -> None:
    server = serve(lambda h: h.reply(503, {}, {"x-should-retry": "true"}))
    with pytest.raises(ProviderError):
        _connector(server.url, max_retries=1).embed_documents(["a"])
    assert len(server.requests) == 2


def test_408_is_one_attempt(serve: Any, slept: list[float]) -> None:
    server = serve(lambda h: h.reply(408, {}))
    with pytest.raises(ProviderError) as excinfo:
        _connector(server.url).embed_documents(["a"])
    assert (excinfo.value.status, len(server.requests)) == (408, 1)


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_statuses_make_six_attempts_with_doubling_waits(
    serve: Any, slept: list[float], status: int
) -> None:
    server = serve(lambda h: h.reply(status, {}))
    with pytest.raises(ProviderError):
        _connector(server.url).embed_documents(["a"])
    assert len(server.requests) == 6
    assert slept == pytest.approx([1.0, 2.0, 4.0, 8.0, 16.0])


@pytest.mark.parametrize("after_headers", [False, True], ids=["awaiting the answer", "mid body"])
def test_own_timeout_is_one_attempt_and_a_provider_error(
    serve: Any, slept: list[float], after_headers: bool
) -> None:
    server = serve(lambda h: h.hang(after_headers=after_headers))
    with pytest.raises(ProviderError) as excinfo:
        _connector(server.url, timeout=0.2).embed_documents(["a"])
    assert (excinfo.value.status, len(server.requests), slept) == (None, 1, [])


@pytest.mark.parametrize("how", ["drop", "cut"])
def test_dropped_connection_and_cut_body_are_one_attempt_and_a_provider_error(
    serve: Any, slept: list[float], how: str
) -> None:
    server = serve(lambda h: getattr(h, how)())
    with pytest.raises(ProviderError) as excinfo:
        _connector(server.url, timeout=0.5).embed_documents(["a"])
    assert (excinfo.value.status, len(server.requests)) == (None, 1)


def test_a_200_that_is_not_json_is_a_provider_error_without_its_body(serve: Any) -> None:
    server = serve(lambda h: h.reply(200, b"<html>the prompt"))
    with pytest.raises(ProviderError) as excinfo:
        _connector(server.url).embed_documents(["a"])
    assert "the prompt" not in str(excinfo.value)


def test_refused_connection_is_retried(local_http: None, slept: list[float]) -> None:
    server = FakeServer(lambda h: h.drop())
    server.close()  # nothing listens on its port now
    with pytest.raises(ProviderError) as excinfo:
        _connector(server.url).embed_documents(["a"])
    assert excinfo.value.status is None
    assert len(slept) == 5


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ([{"X-Cache-Expires": "2027-01-02T03:04:05Z"}], 1798859045.0),
        ([{"X-Cache-Expires": "never"}], math.inf),
        ([{}], None),
        ([{"X-Cache-Expires": "tomorrow"}], None),
        ([{"X-Cache-Expires": "never"}, {"X-Cache-Expires": "2027-01-02T03:04:05Z"}], 1798859045.0),
        ([{"X-Cache-Expires": "never"}, {}], None),
    ],
    ids=["date", "never", "absent", "malformed", "earliest of several", "one absent"],
)
def test_expiry_of_responses_is_reported(
    serve: Any, headers: list[dict[str, str]], expected: float | None
) -> None:
    queue = [{"X-Cache-Expires": "2000-01-01T00:00:00Z"}, *headers]  # the first answers the probe

    def respond(handler: Handler) -> None:
        handler.reply(200, {"data": [{"index": 0, "embedding": [1.0]}]}, queue.pop(0))

    connector = _connector(serve(respond).url, batch_size=1)
    assert connector.dim == 1
    connector.take_expiry_headers()  # what the probe left
    connector.embed_documents(["a"] * len(headers))
    reported = cache.earliest_expiry(connector.take_expiry_headers())
    assert reported == (None if expected is None else pytest.approx(expected, abs=1e-6))
    assert connector.take_expiry_headers() == []


# --- the state call (§5.5) --------------------------------------------------------------------

_OPEN = {"layer": "ly_a", "state": "open", "epoch": "e1"}


def _fetch(url: str, **kwargs: Any) -> Any:
    return providers.fetch_proxy_state(url, "sk-secret", **kwargs)


def test_state_call_is_a_get_with_bearer_no_body_and_120_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[urllib.request.Request, Any]] = []

    def fake_open(self: Any, request: urllib.request.Request, data: Any = None, timeout: Any = None) -> Any:
        seen.append((request, timeout))
        return _Resp(_OPEN)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    _fetch("http://proxy.example/base")
    (request, timeout), = seen
    assert request.full_url == "http://proxy.example/base/_proxy/state"
    assert (request.get_method(), request.data, timeout) == ("GET", None, 120.0)
    assert request.get_header("Authorization") == "Bearer sk-secret"


@pytest.mark.parametrize("failure", ["503", "timeout", "dropped", "refused"])
def test_state_call_retries_503_timeout_dropped_and_refused(
    serve: Any, slept: list[float], failure: str
) -> None:
    respond: dict[str, Callable[[Handler], None]] = {
        "503": lambda h: h.reply(503, {}),
        "timeout": lambda h: h.hang(),
        "dropped": lambda h: h.drop(),
        "refused": lambda h: h.drop(),
    }
    server = serve(respond[failure])
    if failure == "refused":
        server.close()
    with pytest.raises(cache.CacheStateError):
        _fetch(server.url, timeout=0.05)
    assert len(slept) == 5
    assert len(server.requests) == (0 if failure == "refused" else 6)


def test_state_call_stops_on_should_retry_false(serve: Any, slept: list[float]) -> None:
    server = serve(lambda h: h.reply(503, {}, {"x-should-retry": "false"}))
    with pytest.raises(cache.CacheStateError, match="503"):
        _fetch(server.url)
    assert len(server.requests) == 1


@pytest.mark.parametrize("status", [401, 403, 404])
def test_state_call_401_403_404_are_one_attempt_each(
    serve: Any, slept: list[float], status: int
) -> None:
    server = serve(lambda h: h.reply(status, {}))
    with pytest.raises(cache.CacheStateError, match=str(status)) as excinfo:
        _fetch(server.url)
    assert len(server.requests) == 1
    assert ("cache.proxy_url" in str(excinfo.value)) == (status == 404)


def test_state_call_does_not_follow_a_redirect(serve: Any) -> None:
    other = serve(lambda h: h.reply(200, _OPEN))
    server = serve(lambda h: h.reply(302, {}, {"Location": other.url + "/_proxy/state"}))
    with pytest.raises(cache.CacheStateError, match="302"):
        _fetch(server.url)
    assert other.requests == []


@pytest.mark.parametrize(
    "answer",
    [_OPEN, {"layer": "ly_a", "state": "closed", "epoch": None},
     {"layer": "ly_a", "state": "purged", "epoch": None}],
    ids=["open", "closed", "purged"],
)
def test_state_answer_open_closed_purged(serve: Any, answer: dict[str, Any]) -> None:
    server = serve(lambda h: h.reply(200, answer))
    assert _fetch(server.url) == cache.ProxyState(**answer)


@pytest.mark.parametrize(
    "answer",
    [b"<html>", [], {"state": "open", "epoch": "e"}, {"layer": "ly_a", "epoch": "e"},
     {"layer": "ly_a", "state": "closed"}, {"layer": "ly_a", "state": "frozen", "epoch": "e"},
     {"layer": "ly_a", "state": "open", "epoch": None}, {"layer": "", "state": "open", "epoch": "e"}],
)
def test_malformed_state_answer_is_an_error(serve: Any, answer: Any) -> None:
    server = serve(lambda h: h.reply(200, answer))
    with pytest.raises(cache.CacheStateError):
        _fetch(server.url)
    assert len(server.requests) == 1


def _shown(error: BaseException) -> str:
    """What an uncaught ``error`` would print. The token is passed to the calls below in a variable,
    so that the quoted source lines do not hold it."""
    return "".join(traceback.format_exception(error))


@pytest.mark.parametrize("status", [500, 401, 200])
def test_state_error_holds_no_token_and_no_body(
    serve: Any, slept: list[float], caplog: pytest.LogCaptureFixture, status: int
) -> None:
    body = b"sk-secret BODYTEXT"
    server = serve(lambda h: h.reply(status, body))
    token = body.decode().split()[0]
    with pytest.raises(cache.CacheStateError) as excinfo:
        providers.fetch_proxy_state(server.url, token)
    shown = _shown(excinfo.value) + caplog.text
    assert "sk-secret" not in shown and "BODYTEXT" not in shown
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__  # the ProviderError with the body is not printed


def test_state_call_with_an_unsendable_key_does_not_show_it() -> None:
    token = "sk-secret" + chr(10)  # this line is not in the traceback: the call below is
    with pytest.raises(cache.CacheStateError) as excinfo:
        providers.fetch_proxy_state("http://127.0.0.1:1", token)
    assert "sk-secret" not in _shown(excinfo.value)  # http.client's message holds the header
    assert excinfo.value.__cause__ is None


@pytest.mark.parametrize(
    ("respond", "stops"),
    [
        (lambda h: h.reply(429, {}), False),
        (lambda h: h.reply(503, {}), False),
        (lambda h: h.reply(503, {}, {"x-should-retry": "false"}), False),
        (lambda h: h.drop(), True),
        (lambda h: h.hang(), True),
        (lambda h: h.reply(401, {}), False),
        (lambda h: h.reply(404, {}), False),
        (lambda h: h.reply(302, {}, {"Location": "/x"}), False),
        (lambda h: h.reply(200, []), False),
        (lambda h: h.reply(200, b"<html>"), False),
    ],
    ids=["429", "503", "503 final", "dropped", "timeout", "401", "404", "redirect", "malformed", "not JSON"],
)
def test_state_error_tells_whether_the_proxy_could_be_asked(
    serve: Any, slept: list[float], respond: Callable[[Handler], None], stops: bool
) -> None:
    with pytest.raises(cache.CacheStateError) as excinfo:
        _fetch(serve(respond).url, timeout=0.05)
    assert isinstance(excinfo.value, cache.ProxyUnreachableError) == stops
