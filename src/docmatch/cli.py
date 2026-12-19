"""Command-line entry point."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from docmatch import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docmatch",
        description="Extract line items from documents and match them to a catalog.",
    )
    parser.add_argument("--version", action="version", version=f"docmatch {__version__}")
    sub = parser.add_subparsers(dest="command")

    synth = sub.add_parser(
        "synth",
        help="generate the synthetic catalog and documents",
        description="Generate a fake catalog, fake invoices and purchase requests with "
        "ground truth, and render them as clean, noisy and scan-like PDFs.",
    )
    synth.add_argument("--out", type=Path, default=Path("data"), help="output folder")
    synth.add_argument("--seed", type=int, default=7)
    synth.add_argument("--catalog-size", type=int, default=2000)
    synth.add_argument("--documents", type=int, default=300)
    synth.add_argument(
        "--no-pdfs", action="store_true", help="write the catalog and ground truth only"
    )

    ing = sub.add_parser(
        "ingest",
        help="read the text of a PDF, with OCR for scanned pages",
        description="Print each page's text with its layout kept. Pages without a text "
        "layer are read with Tesseract.",
    )
    ing.add_argument("pdf", type=Path)
    ing.add_argument(
        "--ocr",
        choices=["auto", "always", "never"],
        default="auto",
        help="auto: OCR only pages with no text layer (default)",
    )
    ing.add_argument("--json", action="store_true", help="print JSON with word boxes")

    ext = sub.add_parser(
        "extract",
        help="read a PDF and extract its header and line items with a language model",
        description="Read a PDF (with OCR for scans), send its text to an OpenAI-compatible "
        "model server and print the header fields and line items as JSON. By default it "
        "uses a local llama-server on port 8080, so no API key is needed. If the server "
        "needs a key, put it in the DOCMATCH_API_KEY environment variable.",
    )
    ext.add_argument("pdf", type=Path)
    ext.add_argument("--model", default="local", help="model name the server knows")
    ext.add_argument(
        "--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible API root"
    )
    ext.add_argument(
        "--catalog",
        type=Path,
        help="catalog CSV; adds each line in standard form: units, numbers, SKU, description",
    )
    return parser


def _extract(args: argparse.Namespace) -> int:
    import json
    from dataclasses import asdict

    from docmatch.extract import ExtractionError, OpenAICompatible, extract
    from docmatch.ingest import IngestError, ingest
    from docmatch.models import read_catalog
    from docmatch.normalise import Normaliser

    for path in (args.pdf, args.catalog):
        if path is not None and not path.is_file():
            print(f"error: {path} not found")
            return 2
    try:
        text = ingest(args.pdf).text
        result = extract(text, OpenAICompatible(args.model, args.base_url), doc_id=args.pdf.stem)
    except (IngestError, ExtractionError) as exc:
        print(f"error: {exc}")
        return 1
    if result.document is None:
        print(f"error: no usable answer after {result.attempts} attempts: {result.error}")
        return 1
    data = result.document.to_dict()
    for key in ("style", "split"):
        data.pop(key)
    for line in data["lines"]:
        line.pop("catalog_sku")
    output = {
        "document": data,
        "problems": result.problems,
        "model": result.model,
        "seconds": round(result.seconds, 2),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }
    if args.catalog is not None:
        normalised = []
        for line in Normaliser(read_catalog(args.catalog)).document(result.document):
            values = asdict(line)
            values.pop("original")
            normalised.append(values)
        output["normalised_lines"] = normalised
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def _ingest(args: argparse.Namespace) -> int:
    import json
    from dataclasses import asdict

    from docmatch.ingest import IngestError, ingest

    if not args.pdf.is_file():
        print(f"error: {args.pdf} not found")
        return 2
    try:
        doc = ingest(args.pdf, ocr=args.ocr)
    except IngestError as exc:
        print(f"error: {exc}")
        return 1
    if args.json:
        pages = []
        for page in doc.pages:
            data = asdict(page)
            data["confidence"] = page.confidence
            pages.append(data)
        print(json.dumps({"source": doc.source, "pages": pages}, indent=2))
        return 0
    for page in doc.pages:
        detail = f"{page.method}, {page.seconds:.2f} s"
        if page.confidence is not None:
            detail += f", OCR confidence {page.confidence:.0f}"
        print(f"--- page {page.number} ({detail}) ---")
        print(page.text)
    return 0


def _synth(args: argparse.Namespace) -> int:
    from docmatch.synthetic import build, write

    if args.catalog_size < 1 or args.documents < 1:
        print("error: --catalog-size and --documents must be at least 1")
        return 2
    started = time.perf_counter()
    try:
        dataset = build(args.seed, args.catalog_size, args.documents)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    summary = write(dataset, args.out, pdfs=not args.no_pdfs, seed=args.seed)
    seconds = time.perf_counter() - started
    print(
        f"{summary['catalog_items']} catalog items, {summary['documents']} documents, "
        f"{summary['lines']} lines ({summary['lines_not_in_catalog']} not in the catalog), "
        f"{summary['pages']} pages, in {seconds:.1f} s"
    )
    print(f"wrote {args.out}/catalog.csv, documents.jsonl, stats.json")
    if not args.no_pdfs:
        print(f"wrote {summary['documents']} PDFs to {args.out}/pdfs/")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "synth":
        return _synth(args)
    if args.command == "ingest":
        return _ingest(args)
    if args.command == "extract":
        return _extract(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
