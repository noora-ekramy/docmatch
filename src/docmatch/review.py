"""A small local web page for working through the review queue.

It has no login, so it only listens on this computer. Requests must also name this address
as their host and, when they change something, come from the page itself; otherwise another
website open in the same browser could read or decide lines.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, urlsplit

from docmatch.decide import Matcher
from docmatch.models import LineItem
from docmatch.queue import QueueError, ReviewQueue

MAX_BODY = 10_000


def make_server(queue: ReviewQueue, matcher: Matcher, port: int = 8765) -> ThreadingHTTPServer:
    """A server on 127.0.0.1; port 0 picks a free one. Call ``serve_forever`` to run it."""
    page = files("docmatch").joinpath("review.html").read_bytes()
    skus = {item.sku for item in matcher.index.items}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self._local():
                return
            url = urlsplit(self.path)
            if url.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif url.path == "/api/queue":
                self._json(200, {"lines": queue.pending(), "counts": queue.counts()})
            elif url.path == "/api/search":
                text = parse_qs(url.query).get("q", [""])[0][:200]
                self._json(200, {"items": search(matcher, text)})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._local(changing=True):
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= MAX_BODY:
                    raise QueueError("the request is empty or too large")
                body = json.loads(self.rfile.read(length))
                self._json(200, self._change(body))
            except QueueError as exc:
                self._json(409, {"error": str(exc)})
            except (ValueError, KeyError, TypeError):
                self._json(400, {"error": "the request is not valid"})

        def _change(self, body: dict[str, Any]) -> dict[str, Any]:
            line_id = int(body["id"])
            if self.path == "/api/undo":
                return {"line": queue.undo(line_id), "counts": queue.counts()}
            if self.path != "/api/decide":
                raise QueueError("unknown action")
            sku = body["sku"]
            if sku is not None and sku not in skus:
                raise QueueError("that SKU is not in the catalog")
            queue.decide(line_id, sku, float(body["quantity"]))
            return {"counts": queue.counts()}

        def _local(self, *, changing: bool = False) -> bool:
            port = self.server.server_port  # type: ignore[attr-defined]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            ok = self.headers.get("Host") in hosts
            if changing:
                origin = self.headers.get("Origin", "")
                ok = (
                    ok
                    and origin.removeprefix("http://") in hosts
                    and self.headers.get("Content-Type", "").startswith("application/json")
                )
            if not ok:
                self.close_connection = True
                self._json(403, {"error": "only this computer's review page can do that"})
            return ok

        def _json(self, status: int, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode()
            self._send(status, body, "application/json; charset=utf-8")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def search(matcher: Matcher, text: str, limit: int = 8) -> list[dict[str, Any]]:
    """Catalog items for what a reviewer typed: words, or a SKU."""
    if not text.strip():
        return []
    line = matcher.normaliser.line(LineItem(text, 1, "each", code=text))
    return [
        {"sku": c.item.sku, "name": c.item.name, "unit": c.item.unit, "price": c.item.price}
        for c in matcher.index.search(line, limit)
    ]
