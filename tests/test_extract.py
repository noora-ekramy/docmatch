import json
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import pytest

from docmatch.extract import (
    SCHEMA,
    ExtractionError,
    InvalidReply,
    OpenAICompatible,
    Reply,
    build_prompt,
    check_arithmetic,
    extract,
    parse_reply,
)
from docmatch.models import Document, LineItem, Party


def _reply(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "kind": "invoice",
        "number": "INV-1",
        "date": "2026-05-01",
        "currency": "sar",
        "seller": "Helio Office Mart",
        "buyer": "Acme Facilities",
        "lines": [
            {
                "code": "PLB-94372",
                "description": "ZANTOR  BALL VALVE PVC 1 IN",
                "quantity": 20,
                "unit": "EA",
                "unit_price": 8.6,
                "amount": 172.0,
            }
        ],
        "subtotal": 172.0,
        "tax_rate": 15,
        "tax": 25.8,
        "total": 197.8,
    }
    data.update(overrides)
    return data


class FakeModel:
    name = "fake"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply:
        self.prompts.append(prompt)
        return Reply(self.replies.pop(0), input_tokens=100, output_tokens=50, seconds=1.0)


def test_parse_reply_normalises_text_and_converts_the_tax_rate() -> None:
    out = parse_reply(json.dumps(_reply()))
    assert out["currency"] == "SAR"
    assert out["tax_rate"] == 0.15
    line = out["lines"][0]
    assert line.description == "ZANTOR BALL VALVE PVC 1 IN"
    assert line.quantity == 20.0
    assert line.code == "PLB-94372"


def test_parse_reply_accepts_code_fences() -> None:
    assert parse_reply("```json\n" + json.dumps(_reply()) + "\n```")["number"] == "INV-1"


def test_blank_optional_text_becomes_null() -> None:
    reply = _reply(seller=" ")
    reply["lines"][0]["code"] = ""
    out = parse_reply(json.dumps(reply))
    assert out["seller"] is None
    assert out["lines"][0].code is None


def test_code_without_digits_goes_back_into_the_description() -> None:
    reply = _reply()
    reply["lines"][0].update(code="TESKEL", description="BALL VLV BRASS 1 IN")
    line = parse_reply(json.dumps(reply))["lines"][0]
    assert line.code is None
    assert line.description == "TESKEL BALL VLV BRASS 1 IN"


def test_unreadable_date_is_kept_as_read() -> None:
    assert parse_reply(json.dumps(_reply(date="15/11/2026")))["date"] == "15/11/2026"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json", "not valid JSON"),
        ("[1]", "JSON object"),
        (json.dumps({"kind": "invoice"}), "missing fields"),
        (json.dumps(_reply(kind="receipt")), "kind"),
        (json.dumps(_reply(total="197.80")), "total must be a number"),
        (json.dumps(_reply(total=True)), "total must be a number"),
        (json.dumps(_reply(lines={})), "lines must be a list"),
        (json.dumps(_reply(lines=[{"description": "x"}])), "missing"),
    ],
)
def test_parse_reply_rejects_bad_shapes(content: str, message: str) -> None:
    with pytest.raises(InvalidReply, match=message):
        parse_reply(content)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_numbers_must_be_finite(value: float) -> None:
    with pytest.raises(InvalidReply, match="subtotal must be a finite number"):
        parse_reply(json.dumps(_reply(subtotal=value)))


def test_empty_description_is_rejected() -> None:
    reply = _reply()
    reply["lines"][0]["description"] = "  "
    with pytest.raises(InvalidReply, match="description is empty"):
        parse_reply(json.dumps(reply))


def test_schema_requires_every_field() -> None:
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"])
    line = SCHEMA["properties"]["lines"]["items"]
    assert set(line["required"]) == set(line["properties"])


def test_prompt_marks_pages() -> None:
    assert "--- page" not in build_prompt("one page")
    prompt = build_prompt("first\fsecond")
    assert "--- page 1 ---\nfirst" in prompt
    assert "--- page 2 ---\nsecond" in prompt


def _doc(lines: list[LineItem], **kw: Any) -> Document:
    fields: dict[str, Any] = {
        "doc_id": "d",
        "kind": "invoice",
        "style": "clean",
        "split": "test",
        "number": "1",
        "date": "2026-01-01",
        "currency": "SAR",
        "buyer": Party("B"),
        "lines": lines,
    }
    fields.update(kw)
    return Document(**fields)


def test_consistent_numbers_have_no_problems() -> None:
    lines = [LineItem("a", 3, "EA", 1.1, 3.3), LineItem("b", 1, "EA", 2.0, 2.0)]
    doc = _doc(lines, subtotal=5.3, tax_rate=0.15, tax=0.8, total=6.1)
    assert check_arithmetic(doc) == []


def test_arithmetic_problems_are_reported() -> None:
    lines = [
        LineItem("a", 3, "EA", 1.1, 4.85),  # OCR dropped a digit
        LineItem("b", 0, "EA", 2.0, 2.0),
    ]
    doc = _doc(lines, subtotal=59.18, tax_rate=0.05, tax=10.0, total=100.0)
    problems = check_arithmetic(doc)
    assert any("line 1: 3 x 1.10 = 3.30" in p for p in problems)
    assert any("line 2: the quantity is 0" in p for p in problems)
    assert any("lines add up to 6.85" in p for p in problems)
    assert any("subtotal + tax" in p for p in problems)
    assert any("5% of 59.18" in p for p in problems)


def test_no_prices_means_nothing_to_check() -> None:
    assert check_arithmetic(_doc([LineItem("a", 3, "EA")])) == []


def test_extract_builds_a_document() -> None:
    model = FakeModel(json.dumps(_reply()))
    result = extract("text", model, doc_id="doc-1")
    assert result.ok and result.attempts == 1
    doc = result.document
    assert doc is not None
    assert doc.doc_id == "doc-1"
    assert doc.seller is not None and doc.seller.name == "Helio Office Mart"
    assert doc.buyer.name == "Acme Facilities"
    assert doc.total == 197.8
    assert result.problems == []
    assert (result.input_tokens, result.output_tokens) == (100, 50)


def test_extract_retries_once_with_the_problem() -> None:
    model = FakeModel("oops", json.dumps(_reply(seller=None)))
    result = extract("text", model)
    assert result.ok and result.attempts == 2
    assert "rejected: not valid JSON" in model.prompts[1]
    assert result.document is not None and result.document.seller is None
    assert result.input_tokens == 200


def test_extract_gives_up_after_two_bad_replies() -> None:
    result = extract("text", FakeModel("oops", "still not json"))
    assert not result.ok
    assert result.error is not None and "not valid JSON" in result.error


# The HTTP client, against a local stand-in for an OpenAI-compatible server.


class _Handler(BaseHTTPRequestHandler):
    reply: ClassVar[dict[str, Any]] = {}
    status: ClassVar[int] = 200
    seen: ClassVar[list[tuple[dict[str, Any], str | None]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((body, self.headers.get("Authorization")))
        payload = json.dumps(type(self).reply).encode()
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.seen = []
    _Handler.status = 200
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1/"
    httpd.shutdown()


def test_client_sends_schema_and_reads_usage(server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCMATCH_API_KEY", raising=False)
    _Handler.reply = {
        "choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }
    reply = OpenAICompatible("m", server).complete("sys", "hi", {"type": "object"})
    assert reply.content == '{"a": 1}'
    assert (reply.input_tokens, reply.output_tokens) == (12, 3)
    body, auth = _Handler.seen[0]
    assert body["model"] == "m"
    assert body["temperature"] == 0.0
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert auth is None


def test_client_sends_the_key_from_the_environment(
    server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCMATCH_API_KEY", "test-key")
    _Handler.reply = {"choices": [{"message": {"content": "{}"}}]}
    OpenAICompatible("m", server).complete("sys", "hi", {})
    assert _Handler.seen[0][1] == "Bearer test-key"


def test_client_reports_cut_off_replies(server: str) -> None:
    _Handler.reply = {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
    with pytest.raises(ExtractionError, match="max_tokens"):
        OpenAICompatible("m", server).complete("sys", "hi", {})


def test_client_reports_http_errors(server: str) -> None:
    _Handler.status = 500
    _Handler.reply = {"error": "boom"}
    with pytest.raises(ExtractionError, match="HTTP 500"):
        OpenAICompatible("m", server).complete("sys", "hi", {})


def test_client_explains_an_unreachable_server() -> None:
    model = OpenAICompatible("m", "http://127.0.0.1:9/v1", timeout=2)
    with pytest.raises(ExtractionError, match="llama-server"):
        model.complete("sys", "hi", {})
