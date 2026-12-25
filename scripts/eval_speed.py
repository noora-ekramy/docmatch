"""Time the whole pipeline, one document at a time, on a random sample of test documents.

Start a model server that handles one request at a time, then:

    llama-server -m Qwen3.5-9B-Q4_K_M.gguf --alias qwen3.5-9b -c 16384 -np 1 \\
        --temp 0 --seed 0 --reasoning-budget 0
    uv run python scripts/eval_speed.py --model qwen3.5-9b --machine "MacBook Pro, M1 Pro, 16 GB"

The sample is drawn with a fixed seed, the same number from each style. One dev document is
read first and not counted, so loading the model isn't timed. Writes results/pipeline/speed.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from docmatch.decide import Matcher
from docmatch.extract import OpenAICompatible, extract
from docmatch.ingest import ingest
from docmatch.models import Document, read_catalog, read_documents
from docmatch.synthetic.render import render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pipeline" / "speed.json"
STYLES = ("clean", "noisy", "scan")


def time_one(doc: Document, model: OpenAICompatible, matcher: Matcher) -> dict[str, Any]:
    pdf = render(doc)  # making the PDF isn't part of the pipeline
    start = time.perf_counter()
    text = ingest(pdf).text
    read = time.perf_counter()
    result = extract(text, model, doc_id=doc.doc_id)
    extracted = time.perf_counter()
    if result.document is not None:
        matcher.document(result.document)
    end = time.perf_counter()
    return {
        "doc_id": doc.doc_id,
        "style": doc.style,
        "lines": len(doc.lines),
        "ingest_seconds": round(read - start, 3),
        "extract_seconds": round(extracted - read, 3),
        "match_seconds": round(end - extracted, 3),
        "total_seconds": round(end - start, 3),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "error": result.error,
    }


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = [r["total_seconds"] for r in rows]
    return {
        "documents": len(rows),
        "median_seconds": statistics.median(total),
        "mean_seconds": statistics.fmean(total),
        "slowest_seconds": max(total),
        "seconds_per_line": sum(total) / sum(r["lines"] for r in rows),
        "mean_ingest_seconds": statistics.fmean(r["ingest_seconds"] for r in rows),
        "mean_extract_seconds": statistics.fmean(r["extract_seconds"] for r in rows),
        "mean_match_seconds": statistics.fmean(r["match_seconds"] for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model name the server knows")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--machine", required=True, help="for the report")
    parser.add_argument("--per-style", type=int, default=5)
    args = parser.parse_args()

    documents = read_documents(ROOT / "data" / "documents.jsonl")
    rng = random.Random(0)
    sample = [
        doc
        for style in STYLES
        for doc in rng.sample(
            [d for d in documents if d.split == "test" and d.style == style], args.per_style
        )
    ]
    model = OpenAICompatible(args.model, args.base_url)
    matcher = Matcher(read_catalog(ROOT / "data" / "catalog.csv"))
    time_one(next(d for d in documents if d.split == "dev"), model, matcher)

    rows = []
    for doc in sample:
        rows.append(time_one(doc, model, matcher))
        print(rows[-1], flush=True)
    groups = {style: [r for r in rows if r["style"] == style] for style in STYLES} | {"all": rows}
    result = {
        "model": args.model,
        "machine": args.machine,
        "documents_at_a_time": 1,
        "groups": {name: summary(group) for name, group in groups.items()},
        "documents": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["groups"], indent=2))


if __name__ == "__main__":
    main()
