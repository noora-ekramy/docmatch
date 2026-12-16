"""Command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from docmatch import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docmatch",
        description="Extract line items from documents and match them to a catalog.",
    )
    parser.add_argument("--version", action="version", version=f"docmatch {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
