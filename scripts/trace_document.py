"""Show what docmatch decided for each line of one test document, and what was right.

uv run python scripts/trace_document.py doc-0015
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from docmatch.decide import Decision, Matcher
from docmatch.models import Document, LineItem, read_catalog

ROOT = Path(__file__).resolve().parents[1]


def find(path: Path, doc_id: str) -> dict:
    for row in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(row)
        if record["doc_id"] == doc_id:
            return record
    raise SystemExit(f"{doc_id} is not in {path.relative_to(ROOT)}")


def trace(doc_id: str) -> list[tuple[LineItem, Decision]]:
    """Each line's ground truth with the decision made from the saved extraction."""
    truth = Document.from_dict(find(ROOT / "data" / "documents.jsonl", doc_id))
    saved = ROOT / "results" / "extraction" / "qwen3.5-9b" / f"{truth.split}.jsonl"
    record = find(saved, doc_id)
    if not record["document"]:
        raise SystemExit(f"The model could not read {doc_id}: {record['error']}")
    read = Document.from_dict(record["document"])
    if len(read.lines) != len(truth.lines):
        raise SystemExit(f"{doc_id} has missed or extra lines, so they can't be shown side by side")
    decisions = Matcher(read_catalog(ROOT / "data" / "catalog.csv")).document(read)
    return list(zip(truth.lines, decisions, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("doc_id")
    for number, (truth, made) in enumerate(trace(parser.parse_args().doc_id), 1):
        best = f"{made.item.sku} {made.item.name}" if made.item else "nothing"
        print(f"{number}. {made.line.original.description}")
        print(f"   {'approved' if made.approved else 'review'}: {best}")
        for reason in made.reasons:
            print(f"   {reason}")
        print(f"   truth: {truth.catalog_sku or 'not in the catalog'}, quantity {truth.quantity:g}")


if __name__ == "__main__":
    main()
