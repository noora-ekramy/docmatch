"""Measure candidate retrieval and write results/retrieval/.

    uv run python scripts/eval_retrieve.py --split dev --source printed --tune

Uses the extractions saved by scripts/eval_extract.py, so no model is needed. ``printed``
uses the ground-truth text of every dev document instead, for choosing weights on more
lines than have been extracted. Weights are chosen on dev; published numbers are from test.

Only lines whose product is in the catalog are scored here. A line the extraction missed
counts as not found. "Same except brand" counts a hit when the top candidate differs from
the right item only in its brand: many lines don't print the brand, and nothing in the
description can then tell those items apart.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

from docmatch.extract import PROMPT_VERSION
from docmatch.extract_eval import align
from docmatch.models import CatalogItem, Document, read_catalog, read_documents
from docmatch.normalise import NormalisedLine, Normaliser
from docmatch.retrieve import CatalogIndex, Weights

ROOT = Path(__file__).resolve().parents[1]
STYLES = ("clean", "noisy", "scan")
CUTOFFS = (1, 5, 20)
Row = tuple[str, CatalogItem, NormalisedLine | None]


def without_brand(item: CatalogItem) -> tuple[Any, ...]:
    return item.product, tuple(sorted(item.attributes.items())), item.pack_size


def collect(
    truths: list[Document], read: dict[str, Document | None], catalog: list[CatalogItem]
) -> list[Row]:
    by_sku = {item.sku: item for item in catalog}
    normaliser = Normaliser(catalog)
    rows: list[Row] = []
    for truth in truths:
        doc = read[truth.doc_id]
        lines = doc.lines if doc else []
        pairs = dict(align(truth.lines, lines))
        for i, t in enumerate(truth.lines):
            if t.catalog_sku:
                norm = normaliser.line(lines[pairs[i]]) if i in pairs else None
                rows.append((truth.style, by_sku[t.catalog_sku], norm))
    return rows


def evaluate(index: CatalogIndex, rows: list[Row], *, use_sku: bool = True) -> dict[str, Any]:
    hits = dict.fromkeys(CUTOFFS, 0)
    same_but_brand = 0
    seconds = 0.0
    for _, want, line in rows:
        if line is None:
            continue
        if not use_sku:
            line.sku = None
        started = time.perf_counter()
        found = index.search(line, max(CUTOFFS))
        seconds += time.perf_counter() - started
        skus = [c.item.sku for c in found]
        for k in CUTOFFS:
            hits[k] += want.sku in skus[:k]
        same_but_brand += without_brand(found[0].item) == without_brand(want)
    n = len(rows)
    return {
        "lines": n,
        **{f"recall@{k}": hits[k] / n if n else None for k in CUTOFFS},
        "top_1_same_except_brand": same_but_brand / n if n else None,
        "ms_per_line": 1000 * seconds / n if n else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-9b", help="whose extractions to use")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--source", default="extracted", choices=["extracted", "printed"])
    parser.add_argument("--tune", action="store_true", help="compare weights (dev only)")
    args = parser.parse_args()
    if args.split == "test" and (args.tune or args.source == "printed"):
        parser.error("--tune and --source printed are for dev")

    catalog = read_catalog(ROOT / "data" / "catalog.csv")
    truths = [d for d in read_documents(ROOT / "data" / "documents.jsonl") if d.split == args.split]
    read: dict[str, Document | None]
    if args.source == "printed":
        read = {d.doc_id: d for d in truths}
    else:
        path = ROOT / "results" / "extraction" / args.model / f"{args.split}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        read = {
            r["doc_id"]: Document.from_dict(r["document"]) if r["document"] else None
            for r in records
            if r["prompt_version"] == PROMPT_VERSION
        }
        if args.split == "test" and len(read) < len(truths):
            parser.error(f"only {len(read)} of {len(truths)} test documents have been extracted")
        truths = [d for d in truths if d.doc_id in read]

    rows = collect(truths, read, catalog)
    index = CatalogIndex(catalog)
    no_sku = [r for r in rows if r[2] is None or r[2].sku is None]

    if args.tune:
        # Lines with a usable SKU are easy; the weights matter for the others.
        tried = []
        for fuzzy, pack in itertools.product((0.25, 0.5, 1.0, 2.0), (0.0, 0.1, 0.2, 0.4)):
            index.weights = Weights(1.0, fuzzy, pack)
            tried.append((evaluate(index, no_sku), index.weights))
        tried.sort(key=lambda t: (-t[0]["recall@1"], -t[0]["recall@20"]))
        for result, weights in tried:
            print(weights, {k: round(v, 4) for k, v in result.items()})
        return

    result: dict[str, Any] = {"split": args.split, "source": args.source, "documents": len(truths)}
    result["all"] = evaluate(index, rows)
    for style in STYLES:
        result[style] = evaluate(index, [r for r in rows if r[0] == style])
    result["without_usable_sku"] = evaluate(index, no_sku)
    # A line the extraction missed has no text, so it is in neither of these two groups.
    brands = {item.brand.casefold() for item in catalog}
    for name, printed in (("brand_printed", True), ("brand_not_printed", False)):
        group = [
            r for r in no_sku if r[2] and bool(brands & set(r[2].description.split())) == printed
        ]
        result[f"without_usable_sku_{name}"] = evaluate(index, group)
    chosen = index.weights
    for name, weights in {
        "bm25_only": Weights(1.0, 0.0, 0.0),
        "fuzzy_only": Weights(0.0, 1.0, 0.0),
        "bm25_and_fuzzy": Weights(chosen.bm25, chosen.fuzzy, 0.0),
    }.items():
        index.weights = weights
        result[f"without_usable_sku_{name}"] = evaluate(index, no_sku)
    out = ROOT / "results" / "retrieval"
    out.mkdir(parents=True, exist_ok=True)
    name = args.split if args.source == "extracted" else f"{args.split}-printed"
    (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, value in result.items():
        if isinstance(value, dict):
            print(f"{key:36}", {k: v and round(v, 3) for k, v in value.items()})


if __name__ == "__main__":
    main()
