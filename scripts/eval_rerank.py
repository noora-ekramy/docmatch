"""Measure what the model re-ranker adds, and write results/rerank/.

    uv run python scripts/eval_rerank.py --model qwen3.5-9b

Runs on dev lines without a usable SKU, as printed: every line whose product is not in the
catalog, and one in ``--every`` of those whose product is. Each answer is saved as it
arrives, so an interrupted run continues where it stopped.

A line is *accepted* when a method names one item and doesn't say that several fit. The
useful questions are how many lines are accepted, and how many of those are right. The
re-ranker is compared with two rules on the first stage's scores, which need no model: the
top score must reach a limit, and must lead the next candidate by a margin. The limits are
the ones that accept the most lines at the re-ranker's precision or better. They are picked
on the same lines they are scored on, which flatters the rules a little.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from docmatch.extract import OpenAICompatible
from docmatch.models import read_catalog, read_documents
from docmatch.normalise import Normaliser
from docmatch.rerank import rerank
from docmatch.retrieve import CatalogIndex

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rerank"


def summary(rows: list[dict[str, Any]], accepted: list[str | None]) -> dict[str, Any]:
    """``accepted`` has the SKU a method is ready to approve for each line, or None."""
    chosen = [(r, sku) for r, sku in zip(rows, accepted, strict=True) if sku]
    right = sum(r["want"] == sku for r, sku in chosen)
    absent = [(r, sku) for r, sku in zip(rows, accepted, strict=True) if r["want"] is None]
    present = len(rows) - len(absent)
    return {
        "accepted": len(chosen),
        "accepted_right": right,
        "precision": right / len(chosen) if chosen else None,
        "share_of_catalog_lines_accepted_right": right / present if present else None,
        "not_in_catalog": len(absent),
        "not_in_catalog_accepted": sum(sku is not None for _, sku in absent),
    }


def by_rule(rows: list[dict[str, Any]], score: float, margin: float) -> list[str | None]:
    return [
        r["candidates"][0] if r["scores"][0] >= score and r["lead"] >= margin else None
        for r in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--every", type=int, default=4)
    args = parser.parse_args()

    catalog = read_catalog(ROOT / "data" / "catalog.csv")
    normaliser, index = Normaliser(catalog), CatalogIndex(catalog)
    lines = []
    in_catalog = 0
    for doc in read_documents(ROOT / "data" / "documents.jsonl"):
        for i, line in enumerate(doc.lines if doc.split == "dev" else []):
            norm = normaliser.line(line)
            if norm.sku is None:
                in_catalog += line.catalog_sku is not None
                if line.catalog_sku is None or in_catalog % args.every == 0:
                    lines.append((f"{doc.doc_id}/{i + 1}", line, norm))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"dev-{args.model}.jsonl"
    saved = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done = {r["line"]: r for r in saved}
    print(f"{len(lines)} lines, {len(done)} already done", flush=True)
    model = OpenAICompatible(args.model, args.base_url, max_tokens=64)
    started = time.perf_counter()
    with path.open("a") as f:
        for n, (name, line, norm) in enumerate(lines, start=1):
            if name in done:
                continue
            found = index.search(norm, args.candidates)
            choice = rerank(line, found, model)
            record = {
                "line": name,
                "want": line.catalog_sku,
                "candidates": [c.item.sku for c in found],
                "scores": [round(c.score, 4) for c in found],
                "lead": round(found[0].score - found[1].score, 4),
                "choice": choice.item.sku if choice.item else None,
                "several_fit": choice.several_fit,
                "seconds": round(choice.seconds, 3),
                "input_tokens": choice.input_tokens,
                "error": choice.error,
            }
            done[name] = record
            f.write(json.dumps(record) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"{n}/{len(lines)} {time.perf_counter() - started:.0f} s", flush=True)

    rows = [done[name] for name, *_ in lines]
    model_result = summary(
        rows, [None if r["several_fit"] or r["error"] else r["choice"] for r in rows]
    )
    target = model_result["precision"] or 0.0
    options = []
    for score in sorted({r["scores"][0] for r in rows}):
        for margin in (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2):
            result = summary(rows, by_rule(rows, score, margin))
            if result["accepted"] and result["precision"] >= target:
                options.append(
                    (result["accepted_right"], {"score": score, "margin": margin, **result})
                )
    tied = [r for r in rows if r["want"] and r["lead"] < 0.01]
    clear = [r for r in rows if r["want"] and r["lead"] >= 0.01]
    result = {
        "model": args.model,
        "split": "dev",
        "lines": len(rows),
        "not_in_catalog": model_result["not_in_catalog"],
        "first_candidate": summary(rows, [r["candidates"][0] for r in rows]),
        "score_rules": max(options, key=lambda o: o[0])[1] if options else None,
        "reranker": model_result,
        "reranker_says_several_fit": {
            "when_the_top_two_tie": sum(r["several_fit"] for r in tied) / max(1, len(tied)),
            "when_they_do_not": sum(r["several_fit"] for r in clear) / max(1, len(clear)),
        },
        "errors": sum(r["error"] is not None for r in rows),
        "seconds_per_line_p50": statistics.median(r["seconds"] for r in rows),
    }
    (OUT / f"dev-{args.model}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
