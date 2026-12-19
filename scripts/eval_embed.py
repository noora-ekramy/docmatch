"""Measure what embedding similarity adds to the first matching stage, on dev.

    llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf --embeddings --pooling last \\
        --port 8081 -c 8192 -b 2048 -ub 2048
    uv run python scripts/eval_embed.py --model qwen3-embedding-0.6b

Uses every dev line whose product is in the catalog and that has no usable SKU, as printed.
Lines that print a brand are also reported alone: without a brand several items fit equally
well, and any change in how ties are ordered moves the overall number by luck.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from docmatch.embed import DEFAULT_BASE_URL, EmbeddingIndex, OpenAIEmbedder
from docmatch.models import read_catalog, read_documents
from docmatch.normalise import Normaliser
from docmatch.retrieve import CatalogIndex

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "embedding"
TASK = "Given a line from an invoice, retrieve the catalog product it refers to"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--query-prefix", default=f"Instruct: {TASK}\nQuery: ")
    args = parser.parse_args()

    catalog = read_catalog(ROOT / "data" / "catalog.csv")
    normaliser, index = Normaliser(catalog), CatalogIndex(catalog)
    row_of = {item.sku: i for i, item in enumerate(catalog)}
    brands = {item.brand.casefold() for item in catalog}
    lines = []
    for doc in read_documents(ROOT / "data" / "documents.jsonl"):
        for line in doc.lines if doc.split == "dev" else []:
            norm = normaliser.line(line)
            if line.catalog_sku and norm.sku is None:
                lines.append((row_of[line.catalog_sku], norm))
    want = np.array([row for row, _ in lines])
    branded = np.array([bool(brands & set(n.description.split())) for _, n in lines])
    w = index.weights
    first = []
    for _, norm in lines:
        bm25, fuzzy, pack = index.signals(norm)
        first.append(w.bm25 * bm25 + w.fuzzy * fuzzy + w.pack * pack)
    first_stage = np.array(first)

    def score(scores: np.ndarray) -> dict[str, Any]:
        order = np.argsort(-scores, axis=1, kind="stable")
        hits = {k: (order[:, :k] == want[:, None]).any(axis=1) for k in (1, 5, 20)}
        return {
            **{f"recall@{k}": float(v.mean()) for k, v in hits.items()},
            "recall@1_brand_printed": float(hits[1][branded].mean()),
        }

    started = time.perf_counter()
    embedder = OpenAIEmbedder(args.model, args.base_url)
    embeddings = EmbeddingIndex(catalog, embedder, query_prefix=args.query_prefix)
    catalog_seconds = time.perf_counter() - started
    texts = {
        "as_printed": [n.original.description for _, n in lines],
        "normalised": [
            n.description + (f", pack of {n.pack_size}" if n.pack_size > 1 else "")
            for _, n in lines
        ],
    }
    result: dict[str, Any] = {
        "model": args.model,
        "split": "dev",
        "lines": len(lines),
        "lines_with_a_brand": int(branded.sum()),
        "catalog_seconds": round(catalog_seconds, 1),
        "first_stage": score(first_stage),
    }
    for name, queries in texts.items():
        similarity = embeddings.similarities(queries)
        result[name] = {"embedding_only": score(similarity)}
        for weight in (0.25, 0.5, 1.0, 2.0):
            result[name][f"first_stage_plus_{weight}"] = score(first_stage + weight * similarity)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
