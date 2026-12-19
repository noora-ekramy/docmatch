"""Measure normalisation on saved extractions and write results/normalisation/.

    uv run python scripts/eval_normalise.py --split dev

Reads the extractions that scripts/eval_extract.py saved, so no model is needed, pairs
their lines with the ground truth and compares each value before and after normalisation.
Rules are developed on dev; the published numbers are from test.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from docmatch.extract import PROMPT_VERSION
from docmatch.extract_eval import align, same
from docmatch.models import Document, read_catalog, read_documents
from docmatch.normalise import Normaliser, Vocabulary, code_key

ROOT = Path(__file__).resolve().parents[1]
STYLES = ("clean", "noisy", "scan")
NUMBERS = ("quantity", "unit_price", "amount")


def overlap(a: list[str], b: list[str]) -> tuple[int, int, int]:
    """Words in common, and the number of words on each side."""
    return sum((Counter(a) & Counter(b)).values()), len(a), len(b)


def f1(c: Counter[str], name: str) -> float | None:
    total = c[f"{name}_a"] + c[f"{name}_b"]
    return 2 * c[f"{name}_common"] / total if total else None


def share(c: Counter[str], name: str, of: str) -> float | None:
    return c[name] / c[of] if c[of] else None


def measure(
    records: dict[str, dict[str, Any]], truths: list[Document], show: bool
) -> dict[str, dict[str, Any]]:
    catalog = read_catalog(ROOT / "data" / "catalog.csv")
    by_sku = {item.sku: item for item in catalog}
    normaliser = Normaliser(catalog)
    letters_only = Vocabulary(catalog, short_forms={})
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for truth in truths:
        record = records[truth.doc_id]["document"]
        if record is None:
            continue
        lines = Document.from_dict(record).lines
        for i, j in align(truth.lines, lines):
            t, read = truth.lines[i], lines[j]
            norm = normaliser.line(read)
            c: Counter[str] = Counter(lines=1)
            for name in NUMBERS:
                want, before, after = getattr(t, name), getattr(read, name), getattr(norm, name)
                if want is None:
                    continue
                ok_before, ok_after = same(name, want, before), same(name, want, after)
                c["numbers"] += 1
                c["numbers_before"] += ok_before
                c["numbers_after"] += ok_after
                c["numbers_fixed"] += ok_after and not ok_before
                c["numbers_broken"] += ok_before and not ok_after
                if show and not ok_after:
                    print(truth.doc_id, name, "read", before, "got", after, "want", want)
            item = by_sku.get(t.catalog_sku or "")
            is_sku = bool(
                item and t.code and code_key(t.code) in (code_key(item.sku), item.sku.split("-")[1])
            )
            c["sku_codes"] += is_sku
            c["sku_codes_before"] += is_sku and read.code == t.catalog_sku
            c["sku_codes_after"] += is_sku and norm.sku == t.catalog_sku
            c["sku_wrong"] += norm.sku is not None and norm.sku != t.catalog_sku
            if show and is_sku and norm.sku != t.catalog_sku:
                print(truth.doc_id, "sku read", read.code, "got", norm.sku, "want", t.catalog_sku)
            if item:
                c["matched"] += 1
                c["unit_before"] += read.unit == item.unit
                c["unit_after"] += norm.unit == item.unit
                c["pack_after"] += norm.pack_size == item.pack_size
                want_words = Vocabulary.tokens(item.name)
                versions = {
                    "words_before": Vocabulary.tokens(read.description),
                    "words_letters": letters_only.normalise(read.description)[0].split(),
                    "words_after": norm.description.split(),
                }
                for name, words in versions.items():
                    for key, n in zip(
                        ("common", "a", "b"), overlap(words, want_words), strict=True
                    ):
                        c[f"{name}_{key}"] += n
                extra = Counter(norm.description.split()) - Counter(want_words)
                if show and (extra or norm.pack_size != item.pack_size):
                    print(
                        truth.doc_id, repr(read.description), "->", norm.description,
                        norm.pack_size, "| want", item.name,
                    )  # fmt: skip
                if show and norm.unit != item.unit:
                    print(truth.doc_id, "unit read", read.unit, "got", norm.unit, "want", item.unit)
            elif show:
                print(truth.doc_id, "no match:", read.description, "->", norm.description)
            counts[truth.style] += c
            counts["all"] += c
    return {
        style: {
            "lines": c["lines"],
            "numbers_right_before": share(c, "numbers_before", "numbers"),
            "numbers_right_after": share(c, "numbers_after", "numbers"),
            "numbers_fixed": c["numbers_fixed"],
            "numbers_broken": c["numbers_broken"],
            "lines_with_sku_code": c["sku_codes"],
            "sku_found_before": share(c, "sku_codes_before", "sku_codes"),
            "sku_found_after": share(c, "sku_codes_after", "sku_codes"),
            "sku_wrong": c["sku_wrong"],
            "unit_right_before": share(c, "unit_before", "matched"),
            "unit_right_after": share(c, "unit_after", "matched"),
            "pack_size_right": share(c, "pack_after", "matched"),
            "word_f1_before": f1(c, "words_before"),
            "word_f1_without_short_forms": f1(c, "words_letters"),
            "word_f1_after": f1(c, "words_after"),
        }
        for style, c in ((s, counts[s]) for s in (*STYLES, "all"))
        if c["lines"]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-9b", help="whose extractions to use")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument(
        "--source",
        default="extracted",
        choices=["extracted", "printed"],
        help="printed: use the ground-truth text as printed, for all documents of the split",
    )
    parser.add_argument("--show", action="store_true", help="print what is still wrong (dev only)")
    args = parser.parse_args()
    if args.show and args.split == "test":
        parser.error("--show is for dev; looking at test mistakes would tune the rules on test")

    if args.source == "printed" and args.split == "test":
        parser.error("--source printed is for developing rules, on dev")

    path = ROOT / "results" / "extraction" / args.model / f"{args.split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = {r["doc_id"]: r for r in rows if r["prompt_version"] == PROMPT_VERSION}
    split = [d for d in read_documents(ROOT / "data" / "documents.jsonl") if d.split == args.split]
    if args.source == "printed":
        records = {d.doc_id: {"document": d.to_dict()} for d in split}
    truths = [d for d in split if d.doc_id in records]
    if args.split == "test" and len(truths) < len(split):
        parser.error(f"only {len(truths)} of {len(split)} test documents have been extracted")

    summary = measure(records, truths, args.show)
    print(json.dumps(summary, indent=1))
    if args.source == "printed":
        return
    out = ROOT / "results" / "normalisation"
    out.mkdir(parents=True, exist_ok=True)
    result = {"split": args.split, "extractions": args.model, "documents": len(truths)}
    (out / f"{args.split}.json").write_text(
        json.dumps({**result, "by_style": summary}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
