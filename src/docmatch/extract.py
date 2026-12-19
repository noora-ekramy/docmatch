"""Turn a document's text into structured data: header fields and line items.

The text from :mod:`docmatch.ingest` goes to a language model with a JSON Schema. Servers
that support constrained decoding (llama.cpp's ``llama-server``, vLLM, Ollama, OpenAI)
can only produce JSON that fits the schema; the reply is still validated here, because
not every server enforces it. A reply with the wrong shape is retried once. A reply with
the right shape but odd values (a quantity of 0) is kept and flagged, not thrown away.

The model only reads and copies. It does not look anything up in the catalog and it is
told not to fix what it reads: matching and normalisation are later steps, and keeping
the printed text lets them see exactly what the document said.

After extraction the numbers are checked against each other (quantity x price = amount,
lines add up to the subtotal, subtotal + tax = total). The checks change nothing; they
are recorded so the review step can catch documents whose numbers don't agree.

Any OpenAI-compatible chat endpoint works. The default is a local ``llama-server`` on
port 8080, so no API key or paid service is needed::

    llama-server -m Qwen3.5-9B-Q4_K_M.gguf --temp 0 --seed 0 --reasoning-budget 0
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

from docmatch.models import Document, LineItem, Party

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
PROMPT_VERSION = 2


class ExtractionError(RuntimeError):
    """The model could not be reached, or never returned usable data."""


# Schema ----------------------------------------------------------------------------------

_MONEY = {"type": ["number", "null"]}
_TEXT_OR_NULL = {"type": ["string", "null"]}

LINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": _TEXT_OR_NULL,
        "description": {"type": "string"},
        "quantity": {"type": "number"},
        "unit": {"type": "string"},
        "unit_price": _MONEY,
        "amount": _MONEY,
    },
    "required": ["code", "description", "quantity", "unit", "unit_price", "amount"],
    "additionalProperties": False,
}

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["invoice", "purchase_request"]},
        "number": {"type": "string"},
        "date": {"type": "string"},
        "currency": {"type": "string"},
        "seller": _TEXT_OR_NULL,
        "buyer": {"type": "string"},
        "lines": {"type": "array", "items": LINE_SCHEMA},
        "subtotal": _MONEY,
        "tax_rate": _MONEY,
        "tax": _MONEY,
        "total": _MONEY,
    },
    "required": [
        "kind",
        "number",
        "date",
        "currency",
        "seller",
        "buyer",
        "lines",
        "subtotal",
        "tax_rate",
        "tax",
        "total",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You read invoices and purchase requests and copy their contents into JSON.

The text comes from a PDF or from OCR of a scan, with the page layout kept: each table \
row is on one line, columns in order. OCR text can contain misread characters.

Rules:
- Copy each line item's description and code exactly as printed, including \
abbreviations, misspellings and capitals. Do not expand, correct or reformat them. If a \
description continues on the next row, join the two with a space.
- code: the item code, SKU or reference printed on the line, or null if there is none. \
Codes contain digits; a word without digits belongs to the description.
- unit: the unit of measure as printed (EA, pcs, Box, pkt, roll...).
- quantity, unit_price and amount are plain numbers: no currency symbols or thousands \
separators. Use null for prices a document doesn't show.
- OCR often misreads digits in numbers: $ or § for 5, S for 5, O for 0, l or I for 1, B \
for 8. Read such a character as the digit, never drop it. When a number looks wrong, \
use quantity x unit_price = amount to find the right reading.
- Only rows that are goods or services are line items. Subtotal, tax, total and notes \
are not.
- kind: "purchase_request" for a purchase request or requisition, otherwise "invoice".
- number: the document number as printed. date: the document date as YYYY-MM-DD.
- currency: the three-letter currency code.
- seller: the company the invoice is from, or null on a purchase request. buyer: the \
company being billed, or the organisation making the request. Names only, no address.
- tax_rate is a percentage (15 for 15%). Use null for totals a document doesn't show."""


def build_prompt(text: str) -> str:
    pages = text.split("\f")
    if len(pages) == 1:
        return f"Document text:\n\n{text}"
    parts = [f"--- page {i} ---\n{page}" for i, page in enumerate(pages, start=1)]
    return "Document text:\n\n" + "\n\n".join(parts)


# Model client ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Reply:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    seconds: float = 0.0


class ChatModel(Protocol):
    name: str

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply: ...


class OpenAICompatible:
    """Chat Completions over HTTP with a JSON Schema ``response_format``; stdlib only.

    The API key, if the server needs one, is read from the environment variable named by
    ``api_key_env`` and never stored anywhere else.
    """

    def __init__(
        self,
        model: str = "local",
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key_env: str = "DOCMATCH_API_KEY",
        max_tokens: int = 4096,
        timeout: float = 600.0,
        temperature: float = 0.0,
        seed: int | None = 0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.temperature = temperature
        self.seed = seed
        self.name = model

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "document", "strict": True, "schema": dict(schema)},
            },
        }
        if self.seed is not None:
            body["seed"] = self.seed
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise ExtractionError(f"{self.base_url}: HTTP {exc.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise ExtractionError(
                f"cannot reach a model at {self.base_url} ({exc}). Start one with "
                "llama-server, or pass --base-url"
            ) from None
        seconds = time.perf_counter() - started
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ExtractionError(f"unexpected reply from {self.base_url}: {data!r:.300}") from None
        if choice.get("finish_reason") == "length":
            raise ExtractionError(f"the reply was cut off at max_tokens={self.max_tokens}")
        usage = data.get("usage") or {}
        return Reply(
            content=content,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            seconds=seconds,
        )


# Validation ------------------------------------------------------------------------------


class InvalidReply(ValueError):
    """The reply is not JSON that fits the schema; the message says what is wrong."""


def _strip_fences(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    return match.group(1) if match else text


def _number(value: Any, where: str, *, nullable: bool) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidReply(f"{where} must be a number, got {value!r}")
    if not math.isfinite(value):  # json.loads accepts NaN and Infinity
        raise InvalidReply(f"{where} must be a finite number, got {value!r}")
    return float(value)


def _text(value: Any, where: str, *, nullable: bool) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str):
        raise InvalidReply(f"{where} must be a string, got {value!r}")
    value = " ".join(value.split())
    if nullable and not value:
        return None
    return value


def parse_reply(content: str) -> dict[str, Any]:
    """Parse and validate a reply; raise :class:`InvalidReply` on the first problem."""
    try:
        data = json.loads(_strip_fences(content))
    except json.JSONDecodeError as exc:
        raise InvalidReply(f"not valid JSON ({exc})") from None
    if not isinstance(data, dict):
        raise InvalidReply("the reply must be a JSON object")
    missing = [key for key in SCHEMA["required"] if key not in data]
    if missing:
        raise InvalidReply(f"missing fields: {', '.join(missing)}")

    out: dict[str, Any] = {}
    kind = data["kind"]
    if kind not in ("invoice", "purchase_request"):
        raise InvalidReply(f"kind must be invoice or purchase_request, got {kind!r}")
    out["kind"] = kind
    for key in ("number", "date", "currency", "buyer"):
        out[key] = _text(data[key], key, nullable=False)
    out["seller"] = _text(data["seller"], "seller", nullable=True)
    for key in ("subtotal", "tax_rate", "tax", "total"):
        out[key] = _number(data[key], key, nullable=True)

    if out["tax_rate"] is not None:
        out["tax_rate"] = round(out["tax_rate"] / 100, 6)  # printed as 15%, stored as 0.15
    out["date"] = _iso_date(out["date"])
    out["currency"] = out["currency"].upper()

    if not isinstance(data["lines"], list):
        raise InvalidReply("lines must be a list")
    lines = []
    for i, raw in enumerate(data["lines"], start=1):
        where = f"lines[{i}]"
        if not isinstance(raw, dict):
            raise InvalidReply(f"{where} must be an object")
        absent = [k for k in LINE_SCHEMA["required"] if k not in raw]
        if absent:
            raise InvalidReply(f"{where} is missing {', '.join(absent)}")
        description = _text(raw["description"], f"{where}.description", nullable=False)
        if not description:
            raise InvalidReply(f"{where}.description is empty")
        quantity = _number(raw["quantity"], f"{where}.quantity", nullable=False)
        code = _text(raw["code"], f"{where}.code", nullable=True)
        if code is not None and not any(c.isdigit() for c in code):
            # A "code" without a digit is a word of the description that the model put in
            # the wrong field, usually a brand printed left of a skewed table.
            description, code = f"{code} {description}", None
        lines.append(
            LineItem(
                description=description,
                quantity=quantity or 0.0,
                unit=_text(raw["unit"], f"{where}.unit", nullable=False) or "",
                unit_price=_number(raw["unit_price"], f"{where}.unit_price", nullable=True),
                amount=_number(raw["amount"], f"{where}.amount", nullable=True),
                code=code,
            )
        )
    out["lines"] = lines
    return out


def _iso_date(value: str) -> str:
    """Keep the date if it is a real YYYY-MM-DD date; otherwise keep it as read.

    A date the model couldn't convert is not a reason to throw the extraction away; the
    evaluation counts it as wrong and the review step sees it as printed.
    """
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return value


# Arithmetic checks -----------------------------------------------------------------------


def _close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance


def amount_agrees(quantity: float, unit_price: float, amount: float) -> bool:
    """Whether quantity x price = amount, allowing for rounding of the printed price."""
    expected = quantity * unit_price
    return _close(expected, amount, max(0.011, 0.001 * abs(expected)))


def check_arithmetic(doc: Document) -> list[str]:
    """Problems with the extracted numbers, as short sentences. Empty means consistent."""
    problems = []
    for i, line in enumerate(doc.lines, start=1):
        if line.quantity <= 0:
            problems.append(f"line {i}: the quantity is {line.quantity:g}")
            continue
        if line.unit_price is not None and line.amount is not None:
            expected = line.quantity * line.unit_price
            if not amount_agrees(line.quantity, line.unit_price, line.amount):
                problems.append(
                    f"line {i}: {line.quantity:g} x {line.unit_price:.2f} = {expected:.2f}, "
                    f"but the amount is {line.amount:.2f}"
                )
    amounts = [line.amount for line in doc.lines]
    if doc.subtotal is not None and amounts and all(a is not None for a in amounts):
        total = sum(a for a in amounts if a is not None)
        if not _close(total, doc.subtotal, 0.011 * len(amounts)):
            problems.append(f"lines add up to {total:.2f}, but the subtotal is {doc.subtotal:.2f}")
    if doc.subtotal is not None and doc.tax is not None and doc.total is not None:
        expected = doc.subtotal + doc.tax
        if not _close(expected, doc.total, 0.011):
            problems.append(f"subtotal + tax = {expected:.2f}, but the total is {doc.total:.2f}")
    if doc.subtotal is not None and doc.tax_rate is not None and doc.tax is not None:
        expected = doc.subtotal * doc.tax_rate
        if not _close(expected, doc.tax, 0.011):
            problems.append(
                f"{doc.tax_rate * 100:g}% of {doc.subtotal:.2f} is {expected:.2f}, "
                f"but the tax is {doc.tax:.2f}"
            )
    return problems


# Entry point -----------------------------------------------------------------------------


@dataclass(slots=True)
class Extraction:
    """A model's reading of one document, with what it cost to get."""

    document: Document | None
    model: str
    attempts: int
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.document is not None


def extract(
    text: str,
    model: ChatModel,
    *,
    doc_id: str = "",
    max_attempts: int = 2,
) -> Extraction:
    """Extract one document's fields and lines from its text.

    A reply that isn't valid is retried once, with the problem added to the prompt. An
    unreachable model raises :class:`ExtractionError`; a model that keeps answering badly
    gives an :class:`Extraction` with ``document=None`` and the last ``error``.
    """
    prompt = build_prompt(text)
    result = Extraction(document=None, model=model.name, attempts=0, seconds=0.0)
    error = None
    for attempt in range(1, max_attempts + 1):
        ask = prompt
        if error:
            ask += (
                f"\n\nYour previous answer was rejected: {error}. "
                "Answer again with JSON that follows the rules."
            )
        reply = model.complete(SYSTEM_PROMPT, ask, SCHEMA)
        result.attempts = attempt
        result.seconds += reply.seconds
        result.input_tokens += reply.input_tokens or 0
        result.output_tokens += reply.output_tokens or 0
        try:
            fields = parse_reply(reply.content)
        except InvalidReply as exc:
            error = str(exc)
            continue
        seller = fields.pop("seller")
        doc = Document(
            doc_id=doc_id,
            kind=fields.pop("kind"),
            style="clean",  # unknown at extraction time; not used downstream
            split="test",
            buyer=Party(fields.pop("buyer")),
            seller=Party(seller) if seller else None,
            **fields,
        )
        result.document = doc
        result.problems = check_arithmetic(doc)
        result.error = None
        return result
    result.error = error
    return result
