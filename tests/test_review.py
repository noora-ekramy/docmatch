from __future__ import annotations

import csv
import http.client
import io
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from docmatch.cli import main
from docmatch.decide import Matcher
from docmatch.models import CatalogItem, LineItem
from docmatch.queue import QueueError, ReviewQueue
from docmatch.review import make_server


def item(sku: str, name: str) -> CatalogItem:
    return CatalogItem(sku, name, "", name.split()[0], "", {}, "each", 1, 1.0)


CATALOG = [
    item("OFS-10001", "Orvane Gel Pen Blue"),
    item("OFS-10002", "Teskel Gel Pen Blue"),
    item("ITA-20001", "Brevik Wireless Mouse Grey"),
]
LINES = [
    LineItem("Brevik Wireless Mouse Grey", 3, "EA"),
    LineItem("Gel Pen Blue", 2, "EA"),
    LineItem("=HYPERLINK(1)", 1, "EA"),
]


@pytest.fixture
def matcher() -> Matcher:
    return Matcher(CATALOG)


@pytest.fixture
def queue(tmp_path: Path, matcher: Matcher) -> ReviewQueue:
    queue = ReviewQueue(tmp_path / "q.db")
    queue.add("doc-1", [matcher.line(line) for line in LINES], matcher)
    return queue


def test_only_unapproved_lines_wait(queue: ReviewQueue) -> None:
    assert queue.counts() == {"lines": 3, "pending": 2, "by_rules": 1, "by_person": 0}
    first = queue.pending()[0]
    assert (first["doc_id"], first["line_no"], first["description"]) == ("doc-1", 2, "Gel Pen Blue")
    assert {c["sku"] for c in first["candidates"][:2]} == {"OFS-10001", "OFS-10002"}


def test_decide_undo_and_decide_again(queue: ReviewQueue) -> None:
    line = queue.pending()[0]["id"]
    queue.decide(line, "OFS-10002", 5)
    with pytest.raises(QueueError, match="not waiting"):
        queue.decide(line, "OFS-10001", 5)
    assert queue.undo(line)["id"] == line
    queue.decide(line, None, 2)
    assert queue.counts()["by_person"] == 1


def test_automatic_approvals_cannot_be_undone(queue: ReviewQueue) -> None:
    with pytest.raises(QueueError, match="decided by a person"):
        queue.undo(1)


@pytest.mark.parametrize("quantity", [0, -1, float("nan"), float("inf")])
def test_quantity_must_make_sense(queue: ReviewQueue, quantity: float) -> None:
    with pytest.raises(QueueError, match="positive"):
        queue.decide(queue.pending()[0]["id"], "OFS-10001", quantity)


def test_a_document_is_not_added_twice(queue: ReviewQueue, matcher: Matcher) -> None:
    with pytest.raises(QueueError, match="already in the queue"):
        queue.add("doc-1", [matcher.line(LINES[0])], matcher)
    assert queue.counts()["lines"] == 3


def test_match_refuses_a_repeated_name_before_reading_it(
    queue: ReviewQueue,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the document was read")

    monkeypatch.setattr("docmatch.ingest.ingest", never)
    monkeypatch.setattr("docmatch.models.read_catalog", lambda path: CATALOG)
    pdf, catalog = tmp_path / "doc-1.pdf", tmp_path / "catalog.csv"
    pdf.touch()
    catalog.touch()
    assert main(["match", str(pdf), "--catalog", str(catalog), "--queue", queue.path]) == 1
    assert "rename the file" in capsys.readouterr().out
    assert queue.counts()["lines"] == 3


def test_export_has_every_line_and_no_formulas(queue: ReviewQueue) -> None:
    queue.decide(queue.pending()[0]["id"], "OFS-10002", 5)
    out = io.StringIO()
    assert queue.export(out) == 3
    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert [r["status"] for r in rows] == ["matched", "matched", "pending"]
    assert [r["decided_by"] for r in rows] == ["rules", "person", ""]
    assert (rows[1]["sku"], rows[1]["quantity"]) == ("OFS-10002", "5.0")
    assert rows[2]["description"] == "'=HYPERLINK(1)"


@pytest.fixture
def port(queue: ReviewQueue, matcher: Matcher) -> Iterator[int]:
    server = make_server(queue, matcher, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()
    server.server_close()


def ask(
    port: int, path: str, body: Any = None, *, host: str | None = None, origin: str | None = None
) -> tuple[int, Any]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    host = host or f"127.0.0.1:{port}"
    headers = {"Host": host}
    if body is not None:
        headers |= {
            "Content-Type": "application/json",
            "Origin": origin if origin is not None else f"http://{host}",
        }
    connection.request("GET" if body is None else "POST", path, body and json.dumps(body), headers)
    reply = connection.getresponse()
    data = reply.read()
    connection.close()
    is_json = reply.headers["Content-Type"].startswith("application/json")
    return reply.status, json.loads(data) if is_json else data.decode()


def test_page_and_queue_are_served(port: int) -> None:
    status, page = ask(port, "/")
    assert status == 200 and "docmatch review" in page
    status, data = ask(port, "/api/queue")
    assert status == 200 and len(data["lines"]) == 2


def test_deciding_and_undoing_over_http(port: int) -> None:
    line = ask(port, "/api/queue")[1]["lines"][0]["id"]
    status, data = ask(port, "/api/decide", {"id": line, "sku": "OFS-10001", "quantity": 2})
    assert status == 200 and data["counts"]["pending"] == 1
    assert ask(port, "/api/decide", {"id": line, "sku": "OFS-10001", "quantity": 2})[0] == 409
    status, data = ask(port, "/api/undo", {"id": line})
    assert status == 200 and data["line"]["id"] == line


def test_bad_requests_change_nothing(port: int, queue: ReviewQueue) -> None:
    assert ask(port, "/api/decide", {"id": 2, "sku": "NOPE-1", "quantity": 1})[0] == 409
    assert ask(port, "/api/decide", {"id": 2})[0] == 400
    assert ask(port, "/api/decide", [1])[0] == 400
    assert ask(port, "/api/other", {"id": 2})[0] == 409
    assert ask(port, "/nothing")[0] == 404
    assert queue.counts()["pending"] == 2


def test_other_websites_are_refused(port: int, queue: ReviewQueue) -> None:
    body = {"id": 2, "sku": None, "quantity": 1}
    assert ask(port, "/api/queue", host="evil.example")[0] == 403
    assert ask(port, "/api/decide", body, origin="http://evil.example")[0] == 403
    assert ask(port, "/api/decide", body, origin="")[0] == 403
    assert queue.counts()["pending"] == 2


def test_search_finds_names_and_skus(port: int) -> None:
    assert ask(port, "/api/search?q=mouse%20grey")[1]["items"][0]["sku"] == "ITA-20001"
    assert ask(port, "/api/search?q=ofs10002")[1]["items"][0]["sku"] == "OFS-10002"
    assert ask(port, "/api/search?q=")[1]["items"] == []


def test_export_command(
    queue: ReviewQueue, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out.csv"
    assert main(["export", "--queue", queue.path, "--out", str(out)]) == 0
    assert "wrote 3 lines" in capsys.readouterr().out and out.is_file()
    assert main(["export", "--queue", str(tmp_path / "none.db")]) == 2
    assert main(["review", "--catalog", "none.csv"]) == 2
