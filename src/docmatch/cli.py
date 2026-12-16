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
    return parser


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
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
