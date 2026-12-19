"""Last matching stage: a language model picks from the candidates, or rejects them all.

The model sees the line as printed and a numbered list of catalog items. It can only
answer with a number from that list, so it can't invent a product, and 0 means none of
them is the product on the line.

It is also asked whether several candidates fit equally well. Lines often leave the brand
out, and then the honest answer is that the document doesn't say which item was meant.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from docmatch.extract import ChatModel
from docmatch.models import CatalogItem, LineItem
from docmatch.retrieve import Candidate

SYSTEM_PROMPT = """\
You match one line of an invoice or purchase request to a product catalog.

You get the line as printed and a numbered list of catalog items. Answer with the number \
of the item that is the same product, or 0 if none is.

- The product, brand, colour, size, type and pack size must all agree. A different size, \
colour or pack size is a different product: answer 0 rather than the nearest item.
- Lines contain abbreviations, misspellings and OCR mistakes (Blk = Black, Pk12 = pack \
of 12). Those are not differences.
- A detail the line leaves out is not a difference, but if several items fit the line \
equally well because of it, set several_fit to true and answer with the first of them.
- Delivery, labour and other services are not products: answer 0."""


@dataclass(frozen=True, slots=True)
class Choice:
    """What the model picked. ``item`` is ``None`` when it rejected every candidate."""

    item: CatalogItem | None
    several_fit: bool = False
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None  # the reply was unusable; send the line to review


def schema(candidates: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "several_fit": {"type": "boolean"},
            "choice": {"type": "integer", "enum": list(range(candidates + 1))},
        },
        "required": ["several_fit", "choice"],
        "additionalProperties": False,
    }


def build_prompt(line: LineItem, candidates: Sequence[Candidate]) -> str:
    parts = [f"Line: {line.description}", f"Unit: {line.unit}"]
    if line.code:
        parts.append(f"Code: {line.code}")
    parts.append("\nCatalog items:")
    parts += [f"{n}. {c.item.name} [{c.item.sku}]" for n, c in enumerate(candidates, start=1)]
    return "\n".join(parts)


def rerank(line: LineItem, candidates: Sequence[Candidate], model: ChatModel) -> Choice:
    """Ask the model to choose. An unusable reply gives an error, never a guess."""
    if not candidates:
        return Choice(None)
    reply = model.complete(SYSTEM_PROMPT, build_prompt(line, candidates), schema(len(candidates)))
    cost = (reply.seconds, reply.input_tokens or 0, reply.output_tokens or 0)
    try:
        data = json.loads(reply.content)
        number, several = data["choice"], data["several_fit"]
    except (ValueError, KeyError, TypeError):
        return Choice(None, False, *cost, error=f"unusable reply: {reply.content!r:.200}")
    if type(number) is not int or not 0 <= number <= len(candidates) or type(several) is not bool:
        return Choice(None, False, *cost, error=f"unusable reply: {reply.content!r:.200}")
    return Choice(candidates[number - 1].item if number else None, several, *cost)
