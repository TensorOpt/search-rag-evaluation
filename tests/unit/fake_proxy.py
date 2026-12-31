"""Stdlib HTTP servers on 127.0.0.1 for the connector, state-call and cache tests.

A patched ``urlopen`` cannot show what a real socket does (a dropped connection, a cut body, a
redirect), so these tests talk to a real ``http.server``. :class:`FakeServer` answers with a script;
:class:`FakeProxy` behaves as the caching proxy of architecture.md §5.5 does on the wire.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class Handler(BaseHTTPRequestHandler):
    """One request. ``reply`` / ``drop`` / ``cut`` / ``hang`` are the ways to end it."""

    server: FakeServer

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self._serve()

    def do_POST(self) -> None:
        self._serve()

    def _serve(self) -> None:
        self.body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.requests.append(self)
        self.server.respond(self)

    def reply(self, status: int, payload: Any = None, headers: Mapping[str, str] | None = None) -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def drop(self) -> None:
        """Close the connection without any answer."""
        self.close_connection = True

    def cut(self) -> None:
        """Announce more body than is sent, then close."""
        self.send_response(200)
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.write(b'{"data"')
        self.close_connection = True

    def hang(self, *, after_headers: bool = False) -> None:
        """Send nothing (or only the headers) until the server closes."""
        if after_headers:
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
        self.server.released.wait(30)
        self.close_connection = True


class FakeServer(ThreadingHTTPServer):
    """Serves ``respond(handler)`` on a free port until :meth:`close`."""

    daemon_threads = True

    def __init__(self, respond: Callable[[Handler], None]) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.respond = respond
        self.requests: list[Handler] = []
        self.released = threading.Event()
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self.released.set()
        self.shutdown()
        self.server_close()


class FakeProxy:
    """A caching proxy: ``GET /_proxy/state``, OpenAI-shaped embeddings and Cohere-shaped rerank, with
    ``X-Cache-Expires``.

    ``tokens`` maps a bearer token to its state answer. ``expires`` is the header value of the
    embedding responses (``None`` sends none). ``salt`` changes every vector, as a replaced entry
    would. ``state_status`` other than 200 makes the state route fail; a token whose entry in
    ``tokens`` is a number or bytes is answered with that status or that body, and one whose entry is
    ``None`` gets no answer at all. A request that holds a text of ``bad_texts`` gets 400.
    ``state_tokens`` records who asked, in order.
    """

    def __init__(self) -> None:
        self.tokens: dict[str, dict[str, Any] | int | bytes | None] = {}
        self.state_tokens: list[str] = []
        self.bad_texts: set[str] = set()
        self.reranked: list[str] = []
        self.expires: str | None = "never"
        self.salt = ""
        self.state_status = 200
        self.state_calls = 0
        self.embedded: list[str] = []
        self.server = FakeServer(self._respond)
        self.url = self.server.url

    def layer(self, token: str, layer: str = "ly_a", epoch: str | None = "e1", state: str = "open") -> None:
        self.tokens[token] = {"layer": layer, "state": state, "epoch": epoch}

    def vector(self, text: str) -> list[float]:
        digest = hashlib.sha256((self.salt + text).encode("utf-8")).digest()
        return [digest[0] / 255.0, digest[1] / 255.0]

    def _respond(self, handler: Handler) -> None:
        token = handler.headers.get("Authorization", "").removeprefix("Bearer ")
        if handler.path == "/_proxy/state":
            self.state_calls += 1
            self.state_tokens.append(token)
            entry = self.tokens[token]
            if entry is None:
                handler.drop()
                return
            status = entry if isinstance(entry, int) else self.state_status
            if status != 200:
                handler.reply(status, {"error": "x"}, {"x-should-retry": "false"})
            else:
                handler.reply(200, entry)
            return
        payload = json.loads(handler.body)
        texts = payload.get("input", payload.get("documents"))
        if self.bad_texts.intersection(texts):
            handler.reply(400, {"error": "bad input"})
            return
        headers = {} if self.expires is None else {"X-Cache-Expires": self.expires}
        if "documents" in payload:
            self.reranked.extend(texts)
            results = [
                {"index": i, "relevance_score": self.vector(payload["query"] + t)[0]}
                for i, t in enumerate(texts)
            ]
            handler.reply(200, {"results": results}, headers)
            return
        self.embedded.extend(texts)
        handler.reply(
            200,
            {"data": [{"index": i, "embedding": self.vector(t)} for i, t in enumerate(texts)]},
            headers,
        )

    def close(self) -> None:
        self.server.close()
