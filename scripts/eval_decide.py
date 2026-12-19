"""Measure which lines are approved without a person, and how many of those are right.

    uv run python scripts/eval_decide.py --split dev --source printed
    uv run python scripts/eval_decide.py --split test

Uses the extractions saved by scripts/eval_extract.py, so no model is needed. An approved
line is right when both the catalog item and the quantity are right. Lines the extraction
invented count as wrong if approved; lines it missed are counted apart.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from docmatch.decide import Matcher
from docmatch.extract import PROMPT_VERSION
from docmatch.extract_eval import align, same
from docmatch.models import Document, read_catalog, read_documents

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "decisions"


def wilson(right: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a share; unlike right/n it doesn't claim certainty at 100%."""
    if not n:
        return None
    p = right / n
    middle = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def table(c: Counter[str]) -> dict[str, Any]:
    return {
        "lines": c["lines"],
        "approved": c["approved"],
        "share_approved": c["approved"] / c["lines"] if c["lines"] else None,
        "approved_right": c["right"],
        "precision": c["right"] / c["approved"] if c["approved"] else None,
        "precision_95": wilson(c["right"], c["approved"]),
        "wrong_item": c["wrong_item"],
        "wrong_quantity_only": c["wrong_quantity"],
        "not_in_catalog": c["absent"],
        "not_in_catalog_approved": c["absent_approved"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-9b", help="whose extractions to use")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--source", default="extracted", choices=["extracted", "printed"])
    args = parser.parse_args()
    if args.split == "test" and args.source == "printed":
        parser.error("--source printed is for dev")

    truths = [d for d in read_documents(ROOT / "data" / "documents.jsonl") if d.split == args.split]
    if args.source == "printed":
        read = {d.doc_id: d for d in truths}
    else:
        path = ROOT / "results" / "extraction" / args.model / f"{args.split}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        read = {
            r["doc_id"]: Document.from_dict(r["document"])
            for r in records
            if r["prompt_version"] == PROMPT_VERSION and r["document"]
        }
        truths = [d for d in truths if d.doc_id in read]

    matcher = Matcher(read_catalog(ROOT / "data" / "catalog.csv"))
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    bases: dict[str, Counter[str]] = defaultdict(Counter)
    missed = 0
    for truth in truths:
        lines = read[truth.doc_id].lines
        pairs = {j: i for i, j in align(truth.lines, lines)}
        missed += len(truth.lines) - len(pairs)
        for j, decision in enumerate(matcher.document(read[truth.doc_id])):
            want = truth.lines[pairs[j]] if j in pairs else None
            item_ok = want is not None and decision.item.sku == want.catalog_sku
            quantity_ok = want is not None and same(
                "quantity", want.quantity, decision.line.quantity
            )
            absent = want is None or want.catalog_sku is None
            c: Counter[str] = Counter(lines=1, absent=absent)
            if decision.approved:
                c["approved"] = 1
                c["right"] = item_ok and quantity_ok
                c["wrong_item"] = not item_ok
                c["wrong_quantity"] = item_ok and not quantity_ok
                c["absent_approved"] = absent
            priced = decision.line.unit_price is not None
            for group in ("all", truth.style, "with_prices" if priced else "without_prices"):
                groups[group].update(c)
            bases[decision.basis].update(lines=1, best_guess_right=item_ok)

    result = {
        "split": args.split,
        "source": args.source,
        "documents": len(truths),
        "lines_missed_by_extraction": missed,
        "groups": {name: table(groups[name]) for name in sorted(groups)},
        "bases": {
            name: {**c, "share_right": c["best_guess_right"] / c["lines"]}
            for name, c in sorted(bases.items())
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.split if args.source == "extracted" else f"{args.split}-printed"
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    for group, values in result["groups"].items():
        print(group, {k: round(v, 4) if isinstance(v, float) else v for k, v in values.items()})
    print(result["bases"])


if __name__ == "__main__":
    main()
