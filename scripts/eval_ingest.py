"""Measure ingestion on the synthetic documents and write results/ingestion/.

    uv run python scripts/eval_ingest.py            # test split, default OCR settings
    uv run python scripts/eval_ingest.py --compare  # also compare OCR settings on dev scans

Documents are rendered in memory from data/documents.jsonl, so the PDFs on disk are not
needed. Settings are compared on the dev split; the published numbers are from test.
Needs Tesseract for the scans.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

from docmatch.ingest import OcrSettings, find_tesseract
from docmatch.ingest_eval import evaluate
from docmatch.models import read_documents
from docmatch.synthetic.render import build_pdf, render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ingestion"

CANDIDATES = {
    "render at 300 dpi, no cleanup, mode 6": OcrSettings(
        clean_at_scan_resolution=False, deskew=False, despeckle=False, psm=6
    ),
    "render at 300 dpi, deskew + median, mode 6": OcrSettings(
        clean_at_scan_resolution=False, psm=6
    ),
    "clean at scan dpi, then upscale, mode 6": OcrSettings(psm=6),
    "clean at scan dpi, then upscale, mode 11": OcrSettings(psm=11),
    "clean at scan dpi, then upscale, mode 4 (default)": OcrSettings(psm=4),
    "clean at scan dpi, no deskew, mode 4": OcrSettings(deskew=False, psm=4),
}


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def environment() -> dict[str, str]:
    tesseract = find_tesseract()
    version = "not installed"
    if tesseract:
        out = subprocess.run([tesseract, "--version"], capture_output=True, text=True)
        version = (out.stdout or out.stderr).splitlines()[0]
    return {"tesseract": version, "machine": f"{platform.system()} {platform.machine()}"}


def style_table(result: dict) -> list[str]:
    rows = [
        "| Style | Pages | Read by OCR | Description words | Lines fully read | Amounts exact "
        "| Doc number | Total | OCR word error rate | Seconds per page |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for style, s in [*result["by_style"].items(), ("all", result["overall"])]:
        wer = "n/a" if s["word_error_rate"] is None else pct(s["word_error_rate"])
        rows.append(
            f"| {style} | {s['pages']} | {s['ocr_pages']} | {pct(s['description_word_recall'])} "
            f"| {pct(s['lines_fully_read'])} | {pct(s['amounts_read'])} "
            f"| {pct(s['document_number_read'])} | {pct(s['total_read'])} | {wer} "
            f"| {s['seconds_per_page']:.2f} |"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    documents = read_documents(ROOT / "data" / "documents.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)
    env = environment()

    chosen = [d for d in documents if d.split == args.split]
    result = evaluate(chosen, render, build_pdf) | {"split": args.split, "environment": env}
    (OUT / f"{args.split}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{args.split}: {json.dumps(result['by_style'], indent=1)}")

    comparison_path = OUT / "ocr_settings_dev.json"
    if args.compare:
        dev_scans = [d for d in documents if d.split == "dev" and d.style == "scan"]
        comparison = {}
        for name, settings in CANDIDATES.items():
            summary = evaluate(dev_scans, render, build_pdf, settings)["overall"]
            comparison[name] = summary
            print(name, summary)
        comparison_path.write_text(
            json.dumps({"environment": env, "results": comparison}, indent=2) + "\n"
        )
    comparison = json.loads(comparison_path.read_text())["results"]

    lines = [
        "# Ingestion results",
        "",
        "Written by `scripts/eval_ingest.py`. Digital pages are read from the PDF text layer; "
        "scanned pages are read with Tesseract after straightening, speck removal and "
        "upscaling.",
        "",
        f"## {args.split.capitalize()} split",
        "",
        *style_table(result),
        "",
        "Description words and lines are counted case-insensitively, ignoring punctuation at "
        "word edges. Amounts must match exactly, decimal point included. The OCR word error "
        "rate compares the scan's text with the text layer of the same document before it "
        "was scanned.",
        "",
        "## OCR settings compared on the dev scans",
        "",
        "| Settings | Description words | Lines fully read | Amounts exact | Word error rate "
        "| Seconds per page |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in comparison.items():
        lines.append(
            f"| {name} | {pct(s['description_word_recall'])} | {pct(s['lines_fully_read'])} "
            f"| {pct(s['amounts_read'])} | {pct(s['word_error_rate'])} "
            f"| {s['seconds_per_page']:.2f} |"
        )
    lines += [
        "",
        f"Measured with {env['tesseract']} on {env['machine']}.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
