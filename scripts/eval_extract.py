"""Measure extraction on the synthetic documents and write results/extraction/.

Start a model server first; any OpenAI-compatible endpoint works. The published numbers
use a free local model under llama.cpp:

    llama-server -m Qwen3.5-9B-Q4_K_M.gguf --alias qwen3.5-9b -c 16384 \\
        --temp 0 --seed 0 --reasoning-budget 0
    uv run python scripts/eval_extract.py --model qwen3.5-9b --split test

Each document is rendered in memory, ingested (OCR for scans), and sent to the model.
Every extraction is appended to results/extraction/<model>/<split>.jsonl as it finishes,
so an interrupted run picks up where it stopped; delete that file to start over.
``--limit-per-style N`` runs the first N documents of each style, for quick comparisons
on dev. Prompts and settings are compared on dev; the published numbers are from test.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from docmatch.extract import PROMPT_VERSION, OpenAICompatible, extract
from docmatch.extract_eval import LINE_FIELDS, score_document, summarise
from docmatch.ingest import ingest
from docmatch.models import Document, read_documents
from docmatch.synthetic.render import render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "extraction"
STYLES = ("clean", "noisy", "scan")


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def read_text(doc: Document) -> tuple[str, float]:
    started = time.perf_counter()
    text = ingest(render(doc)).text
    return text, time.perf_counter() - started


def run_one(
    doc: Document, text: str, ingest_seconds: float, model: OpenAICompatible
) -> dict[str, Any]:
    result = extract(text, model, doc_id=doc.doc_id)
    return {
        "doc_id": doc.doc_id,
        "prompt_version": PROMPT_VERSION,
        "ingest_seconds": round(ingest_seconds, 3),
        "model_seconds": round(result.seconds, 3),
        "attempts": result.attempts,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "error": result.error,
        "problems": result.problems,
        "document": None if result.document is None else result.document.to_dict(),
    }


def load_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("prompt_version") == PROMPT_VERSION:
                done[record["doc_id"]] = record
    return done


def summary_for(records: dict[str, dict[str, Any]], truths: list[Document]) -> dict[str, Any]:
    by_style: dict[str, Any] = {}
    groups = {style: [d for d in truths if d.style == style] for style in STYLES}
    groups["all"] = truths
    for name, docs in groups.items():
        if not docs:
            continue
        scores = []
        for truth in docs:
            record = records[truth.doc_id]
            predicted = record["document"]
            scores.append(
                score_document(
                    truth,
                    None if predicted is None else Document.from_dict(predicted),
                    flagged=bool(record["problems"]),
                )
            )
        result = summarise(scores)
        recs = [records[d.doc_id] for d in docs]
        model_seconds = [r["model_seconds"] for r in recs]
        result["seconds_per_document"] = statistics.fmean(
            r["model_seconds"] + r["ingest_seconds"] for r in recs
        )
        result["model_seconds_p50"] = statistics.median(model_seconds)
        result["model_seconds_p95"] = sorted(model_seconds)[
            min(len(model_seconds) - 1, round(0.95 * (len(model_seconds) - 1)))
        ]
        result["input_tokens_per_document"] = statistics.fmean(r["input_tokens"] for r in recs)
        result["output_tokens_per_document"] = statistics.fmean(r["output_tokens"] for r in recs)
        result["retried"] = sum(r["attempts"] > 1 for r in recs)
        by_style[name] = result
    return by_style


def write_markdown(model: str, split: str, summary: dict[str, Any], env: dict[str, str]) -> None:
    rows = [
        f"# Extraction results: {model}, {split} split",
        "",
        "Written by `scripts/eval_extract.py`. Each document is read by `docmatch.ingest` "
        "(Tesseract for scans) and its text is sent to the model with a JSON Schema.",
        "",
        "| Style | Documents | Line-field F1 | Lines found (F1) | Lines fully right "
        "| Header fields right | Documents fully right | Failed | Seconds per document |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for style, s in summary.items():
        header = statistics.fmean(v for v in s["header"].values() if v is not None)
        rows.append(
            f"| {style} | {s['documents']} | {pct(s['line_field_f1'])} "
            f"| {pct(s['lines']['f1'])} | {pct(s['lines_exact'])} | {pct(header)} "
            f"| {pct(s['documents_all_right'])} | {s['failed']} "
            f"| {s['seconds_per_document']:.1f} |"
        )
    rows += [
        "",
        "## Line fields, all styles",
        "",
        "| Field | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    overall = summary["all"]
    for name in LINE_FIELDS:
        c = overall["line_fields"][name]
        rows.append(f"| {name} | {pct(c['precision'])} | {pct(c['recall'])} | {pct(c['f1'])} |")
    rows += ["", "## Header fields, share right", "", "| Field | " + " | ".join(summary) + " |"]
    rows.append("| --- |" + " ---: |" * len(summary))
    for name in overall["header"]:
        rows.append(
            f"| {name} | " + " | ".join(pct(s["header"][name]) for s in summary.values()) + " |"
        )
    rows += [
        "",
        "## Arithmetic checks",
        "",
        "After extraction, docmatch checks the numbers against each other (quantity x price = "
        "amount, lines add up to the subtotal, subtotal + tax = total, rate x subtotal = tax).",
        "",
        "| Style | Documents flagged | Documents with a mistake that were flagged "
        "| Flagged documents that had a mistake |",
        "| --- | ---: | ---: | ---: |",
    ]
    for style, s in summary.items():
        rows.append(
            f"| {style} | {s['flagged']} | {pct(s['flag_recall'])} | {pct(s['flag_precision'])} |"
        )
    rows += prompt_comparison(model)
    rows += [
        "",
        "## How it is scored",
        "",
        "Predicted lines are paired with true lines by an order-preserving alignment on "
        "description similarity. Line-field F1 counts each value (description, code, "
        "quantity, unit, unit price, amount): right values are true positives, wrong or "
        "invented ones false positives, missed or wrong ones false negatives. Text is "
        "compared ignoring case and repeated spaces, numbers to within half a cent. The "
        "ground-truth description is the text as printed before any OCR, so on scans an "
        "OCR misread the model copies counts as wrong.",
        "",
        f"Model `{model}`, temperature 0, through {env['server']} on {env['machine']}. "
        f"Input {overall['input_tokens_per_document']:.0f} and output "
        f"{overall['output_tokens_per_document']:.0f} tokens per document on average; "
        f"model time p50 {overall['model_seconds_p50']:.1f} s, "
        f"p95 {overall['model_seconds_p95']:.1f} s, with {env['parallel']} documents at a time "
        "on a laptop that was also in use, so one document on an idle machine is faster. "
        "Cost: $0, running locally.",
        "",
    ]
    (OUT / slug(model) / f"{split}.md").write_text("\n".join(rows))


def prompt_comparison(model: str) -> list[str]:
    """Rows comparing prompt versions on the dev subset, from the saved dev results."""
    files = sorted((OUT / slug(model)).glob("dev-*-prompt-v*.json"))
    if not files:
        return []
    rows = [
        "",
        "## Prompt versions compared on dev",
        "",
        "Prompts were changed only on dev documents, never on test. "
        "Version 2 added the note on OCR digit misreads (`$` or `§` for 5) and that codes "
        "contain digits; after it, a code with no digits is moved back into the description "
        "in code.",
        "",
        "| Prompt | Dev documents | Line-field F1, all | Line-field F1, scans "
        "| Lines fully right, scans |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for path in files:
        data = json.loads(path.read_text())
        s = data["by_style"]
        rows.append(
            f"| v{data['prompt_version']} | {data['documents']} "
            f"| {pct(s['all']['line_field_f1'])} | {pct(s['scan']['line_field_f1'])} "
            f"| {pct(s['scan']['lines_exact'])} |"
        )
    return rows


def slug(model: str) -> str:
    return "".join(c if c.isalnum() or c in ".-" else "-" for c in model)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model name the server knows")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--server", default="llama.cpp llama-server", help="for the report")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit-per-style", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    documents = [
        d for d in read_documents(ROOT / "data" / "documents.jsonl") if d.split == args.split
    ]
    if args.limit_per_style:
        documents = [
            d
            for style in STYLES
            for d in [x for x in documents if x.style == style][: args.limit_per_style]
        ]
    out_dir = OUT / slug(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.split}.jsonl"
    done = load_done(path)
    todo = [d for d in documents if d.doc_id not in done]
    print(f"{len(documents)} documents, {len(done)} already done, {len(todo)} to go")

    model = OpenAICompatible(args.model, args.base_url)
    started = time.perf_counter()
    # pdfium is not thread-safe, so documents are read one at a time; only the model calls
    # run in parallel.
    with ThreadPoolExecutor(args.workers) as pool, path.open("a") as f:
        futures = {pool.submit(run_one, d, *read_text(d), model): d for d in todo}
        for n, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            f.write(json.dumps(record) + "\n")
            f.flush()
            done[record["doc_id"]] = record
            elapsed = time.perf_counter() - started
            print(
                f"[{n}/{len(todo)}] {record['doc_id']} {record['model_seconds']:.0f} s"
                f"{' FAILED' if record['error'] else ''}"
                f"{' flagged' if record['problems'] else ''} "
                f"(eta {elapsed / n * (len(todo) - n) / 60:.0f} min)",
                flush=True,
            )

    summary = summary_for(done, documents)
    env = {
        "server": args.server,
        "machine": f"{platform.system()} {platform.machine()}",
        "parallel": str(args.workers),
    }
    result = {
        "model": args.model,
        "split": args.split,
        "documents": len(documents),
        "limit_per_style": args.limit_per_style or None,
        "prompt_version": PROMPT_VERSION,
        "environment": env,
        "by_style": summary,
    }
    name = args.split
    if args.limit_per_style:
        name = f"{args.split}-{args.limit_per_style}-prompt-v{PROMPT_VERSION}"
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    if not args.limit_per_style:
        write_markdown(args.model, args.split, summary, env)
    for style, s in summary.items():
        print(
            f"{style:6} field F1 {pct(s['line_field_f1'])}  lines F1 {pct(s['lines']['f1'])}  "
            f"lines exact {pct(s['lines_exact'])}  docs right {pct(s['documents_all_right'])}  "
            f"{s['seconds_per_document']:.1f} s/doc"
        )


if __name__ == "__main__":
    main()
