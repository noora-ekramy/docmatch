"""Measure what each part of the matching adds, and write results/ablations/.

    uv run python scripts/eval_ablations.py --split test

Uses the extractions saved by scripts/eval_extract.py, so no model is needed. Three tables:

- built up:  start with looking the text up as it is, then add one part at a time;
- taken out: the whole pipeline without one part, since a part can look useful when added
             early and still be covered by the others;
- approval:  what happens if fewer checks have to pass before a line is approved.

Only lines whose product is in the catalog are scored in the first two. A line the extraction
missed counts as not found. Nothing is tuned here: the weights are the ones chosen on dev.
Embeddings and the model re-ranker were measured on dev and aren't in the pipeline; see
results/embedding and results/rerank.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from docmatch.decide import Decision, Matcher, number_problems
from docmatch.extract import PROMPT_VERSION
from docmatch.extract_eval import align, same
from docmatch.models import Document, LineItem, read_catalog, read_documents
from docmatch.normalise import NormalisedLine, Vocabulary
from docmatch.retrieve import Weights
from docmatch.stats import wilson

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ablations"
STYLES = ("clean", "noisy", "scan", "all")


@dataclass(frozen=True)
class Parts:
    """Which parts of the matching are switched on."""

    fuzzy: bool = True
    normalise: bool = True  # descriptions in catalog words
    pack: bool = True
    sku: str | None = "repaired"  # None, "exact" (as printed) or "repaired"


FULL = Parts()
BUILT_UP = {
    "BM25 on the text as read": Parts(fuzzy=False, normalise=False, pack=False, sku=None),
    "+ fuzzy similarity": Parts(normalise=False, pack=False, sku=None),
    "+ abbreviations and typos resolved": Parts(pack=False, sku=None),
    "+ pack size": Parts(sku=None),
    "+ printed SKU, exactly as in the catalog": Parts(sku="exact"),
    "+ printed SKU, repaired (whole pipeline)": FULL,
}
TAKEN_OUT = {
    "Whole pipeline": FULL,
    "without fuzzy similarity": replace(FULL, fuzzy=False),
    "without resolving abbreviations and typos": replace(FULL, normalise=False),
    "without pack size": replace(FULL, pack=False),
    "without repairing SKUs": replace(FULL, sku="exact"),
    "without SKUs": replace(FULL, sku=None),
}


@dataclass(frozen=True)
class Row:
    style: str
    want: LineItem | None  # None for a line the model invented
    got: LineItem | None  # None for a line it missed


def collect(truths: Sequence[Document], read: dict[str, Document | None]) -> list[Row]:
    rows = []
    for truth in truths:
        doc = read[truth.doc_id]
        lines = doc.lines if doc else []
        pairs = dict(align(truth.lines, lines))
        rows += [
            Row(truth.style, want, lines[pairs[i]] if i in pairs else None)
            for i, want in enumerate(truth.lines)
        ]
        invented = set(range(len(lines))) - set(pairs.values())
        rows += [Row(truth.style, None, lines[j]) for j in sorted(invented)]
    return rows


def prepare(line: LineItem, parts: Parts, matcher: Matcher) -> NormalisedLine:
    """The line as the search sees it with only these parts switched on."""
    norm = matcher.normaliser.line(line)
    if not parts.normalise:
        norm.description = " ".join(Vocabulary.tokens(line.description))
    if parts.sku is None:
        norm.sku = None
    elif parts.sku == "exact":
        printed = (line.code or "").strip()
        norm.sku = printed if printed in matcher.index.skus else None
    return norm


@contextmanager
def only(parts: Parts, matcher: Matcher) -> Iterator[None]:
    """Search with only these parts, then put the usual weights back."""
    full = matcher.index.weights
    matcher.index.weights = replace(
        full, fuzzy=full.fuzzy if parts.fuzzy else 0.0, pack=full.pack if parts.pack else 0.0
    )
    try:
        yield
    finally:
        matcher.index.weights = full


def ranks(rows: Sequence[Row], parts: Parts, matcher: Matcher) -> list[tuple[str, int | None]]:
    """For every line whose product is in the catalog: the right item's place in the top 5."""
    out = []
    with only(parts, matcher):
        for row in rows:
            if row.want is None or row.want.catalog_sku is None:
                continue
            place = None
            if row.got is not None:
                found = matcher.index.search(prepare(row.got, parts, matcher), 5)
                skus = [c.item.sku for c in found]
                if row.want.catalog_sku in skus:
                    place = skus.index(row.want.catalog_sku) + 1
            out.append((row.style, place))
    return out


def tally(approved: Sequence[tuple[Row, Decision]], lines: int) -> dict[str, Any]:
    """How many lines were approved, and how many of those with the right item and quantity."""
    item_right = [
        (row, d) for row, d in approved if row.want and d.item.sku == row.want.catalog_sku
    ]
    right = sum(same("quantity", row.want.quantity, d.line.quantity) for row, d in item_right)
    return {
        "lines": lines,
        "approved": len(approved),
        "share_approved": len(approved) / lines,
        "right": right,
        "precision": right / len(approved) if approved else None,
        "precision_95": wilson(right, len(approved)),
        "wrong_item": len(approved) - len(item_right),
        "wrong_quantity_only": len(item_right) - right,
    }


def approved_with(rows: Sequence[Row], parts: Parts, matcher: Matcher) -> dict[str, Any]:
    """What the usual approval rules let through when only these parts are switched on."""
    with only(parts, matcher):
        decided = [
            (row, matcher.decide(prepare(row.got, parts, matcher)))
            for row in rows
            if row.got is not None
        ]
    return tally([(row, d) for row, d in decided if d.approved], len(rows))


def matching(rows: Sequence[Row], variants: dict[str, Parts], matcher: Matcher) -> dict[str, Any]:
    result = {}
    for name, parts in variants.items():
        found = ranks(rows, parts, matcher)
        result[name] = {"approval": approved_with(rows, parts, matcher)}
        for style in STYLES:
            places = [p for s, p in found if style in (s, "all")]
            result[name][style] = {
                "lines": len(places),
                "first": sum(p == 1 for p in places) / len(places),
                "top_5": sum(p is not None for p in places) / len(places),
            }
    return result


def approval(rows: Sequence[Row], matcher: Matcher) -> dict[str, Any]:
    """Approve with fewer checks. A line is right when its item and quantity are."""
    decided = [(row, matcher.line(row.got)) for row in rows if row.got is not None]
    checks: dict[str, Callable[[Any], bool]] = {
        "Approve every best guess": lambda d: True,
        "Only if the words and the item agree": lambda d: (
            d.basis in ("words", "code", "code_and_words", "numbers")
        ),
        "Only if the numbers are consistent": lambda d: not number_problems(d.line),
        "Both (what docmatch does)": lambda d: d.approved,
    }
    result = {}
    for name, check in checks.items():
        result[name] = tally([(row, d) for row, d in decided if check(d)], len(rows))
    return result


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def matching_table(result: dict[str, Any]) -> list[str]:
    rows = [
        "| | Clean PDFs | Supplier-style PDFs | Scans | All | All, in the top 5 "
        "| Lines approved | Approved lines that were right |",
        "| --- |" + " ---: |" * 7,
    ]
    for name, by_style in result.items():
        cells = [pct(by_style[style]["first"]) for style in STYLES]
        cells.append(pct(by_style["all"]["top_5"]))
        cells += [pct(by_style["approval"][key]) for key in ("share_approved", "precision")]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return rows


def markdown(result: dict[str, Any]) -> str:
    lines = result["built_up"]["+ fuzzy similarity"]["all"]["lines"]
    rows = [
        f"# What each part of the matching adds, {result['split']} documents",
        "",
        "Written by `scripts/eval_ablations.py`, from the lines the model extracted. The first "
        f"two tables show how often the right catalog item came first, over the {lines:,} lines "
        "whose product is in the catalog. The last two columns apply the usual approval rules to "
        "every line.",
        "",
        "## Built up, one part at a time",
        "",
        *matching_table(result["built_up"]),
        "",
        "## The whole pipeline, with one part taken out",
        "",
        *matching_table(result["taken_out"]),
        "",
        "## Checks before a line is approved",
        "",
        "| | Approved | Right item and quantity | Wrong item | Wrong quantity |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    rows += [
        f"| {name} | {pct(r['share_approved'])} | {pct(r['precision'])} | {r['wrong_item']} "
        f"| {r['wrong_quantity_only']} |"
        for name, r in result["approval"].items()
    ]
    rows += [
        "",
        "Embeddings and a language-model re-ranker were measured on dev, didn't help, and aren't "
        "in the pipeline: see [embedding](../embedding/dev.json) and "
        "[rerank](../rerank/dev-qwen3.5-9b.json).",
        "",
    ]
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-9b", help="whose extractions to use")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    args = parser.parse_args()

    path = ROOT / "results" / "extraction" / args.model / f"{args.split}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    read = {
        r["doc_id"]: Document.from_dict(r["document"]) if r["document"] else None
        for r in records
        if r["prompt_version"] == PROMPT_VERSION
    }
    truths = [d for d in read_documents(ROOT / "data" / "documents.jsonl") if d.split == args.split]
    if args.split == "test" and len(read) < len(truths):
        parser.error(f"only {len(read)} of {len(truths)} test documents have been extracted")
    rows = collect([d for d in truths if d.doc_id in read], read)
    matcher = Matcher(read_catalog(ROOT / "data" / "catalog.csv"))
    assert matcher.index.weights == Weights()

    result = {
        "split": args.split,
        "model": args.model,
        "built_up": matching(rows, BUILT_UP, matcher),
        "taken_out": matching(rows, TAKEN_OUT, matcher),
        "approval": approval(rows, matcher),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.split}.json").write_text(json.dumps(result, indent=2) + "\n")
    text = markdown(result)
    (OUT / f"{args.split}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
