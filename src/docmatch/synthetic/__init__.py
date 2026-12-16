"""Synthetic data: a fake catalog and fake documents with ground truth.

``generate`` writes everything the rest of the pipeline is evaluated on::

    data/catalog.csv        the buyer's catalog
    data/documents.jsonl    one ground-truth record per document
    data/stats.json         counts describing the dataset
    data/pdfs/<doc_id>.pdf  the rendered documents (not committed; rebuilt on demand)
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docmatch.models import CatalogItem, Document, LineItem, write_catalog, write_documents
from docmatch.synthetic.catalog import generate_catalog
from docmatch.synthetic.documents import GeneratorConfig, generate_documents

DEFAULT_SEED = 7


@dataclass
class Dataset:
    catalog: list[CatalogItem]
    documents: list[Document]


def build(seed: int = DEFAULT_SEED, catalog_size: int = 2000, documents: int = 300) -> Dataset:
    catalog = generate_catalog(catalog_size, seed)
    docs = generate_documents(catalog, seed, GeneratorConfig(documents=documents))
    return Dataset(catalog, docs)


def _normalise_code(code: str) -> str:
    return "".join(ch for ch in code.upper() if ch.isalnum())


def stats(dataset: Dataset, pages: dict[str, int] | None = None) -> dict[str, Any]:
    """Counts that describe the dataset. Every number in the data card comes from here."""
    lines = [(doc, line) for doc in dataset.documents for line in doc.lines]
    unmatched = [line for _, line in lines if line.catalog_sku is None]

    # How often the printed code alone gives the answer once punctuation and case are removed.
    def code_gives_answer(line: LineItem) -> bool:
        return bool(
            line.catalog_sku
            and line.code
            and _normalise_code(line.code) == _normalise_code(line.catalog_sku)
        )

    matched_by_style = Counter(d.style for d, line in lines if line.catalog_sku)
    code_by_style = Counter(d.style for d, line in lines if code_gives_answer(line))
    exact_name = {item.sku: item.name for item in dataset.catalog}
    exact = sum(
        1
        for _, line in lines
        if line.catalog_sku and line.description == exact_name[line.catalog_sku]
    )
    out: dict[str, Any] = {
        "catalog_items": len(dataset.catalog),
        "catalog_by_category": dict(sorted(Counter(i.category for i in dataset.catalog).items())),
        "brands": len({i.brand for i in dataset.catalog}),
        "product_types": len({i.product for i in dataset.catalog}),
        "documents": len(dataset.documents),
        "documents_by_style": dict(sorted(Counter(d.style for d in dataset.documents).items())),
        "documents_by_kind": dict(sorted(Counter(d.kind for d in dataset.documents).items())),
        "documents_by_split": dict(sorted(Counter(d.split for d in dataset.documents).items())),
        "documents_with_prices": sum(d.total is not None for d in dataset.documents),
        "lines": len(lines),
        "lines_by_split": dict(sorted(Counter(d.split for d, _ in lines).items())),
        "lines_not_in_catalog": len(unmatched),
        "share_not_in_catalog": round(len(unmatched) / len(lines), 4),
        # Share of in-catalog lines whose printed code is the catalog SKU, by style. The rest
        # have to be matched from the description.
        "share_with_catalog_code_by_style": {
            style: round(code_by_style[style] / n, 4)
            for style, n in sorted(matched_by_style.items())
        },
        "lines_with_exact_catalog_name": exact,
        "max_lines_per_document": max(len(d.lines) for d in dataset.documents),
    }
    if pages is not None:
        out["pages"] = sum(pages.values())
        out["multi_page_documents"] = sum(1 for n in pages.values() if n > 1)
    return out


def page_counts(documents: list[Document]) -> dict[str, int]:
    """Pages per document. A scan has as many pages as the digital PDF it was made from."""
    import pypdfium2 as pdfium

    from docmatch.synthetic.render import build_pdf

    counts = {}
    for doc in documents:
        pdf = pdfium.PdfDocument(build_pdf(doc))
        counts[doc.doc_id] = len(pdf)
        pdf.close()
    return counts


def write(dataset: Dataset, out_dir: Path, pdfs: bool = True, seed: int = DEFAULT_SEED) -> dict:
    """Write the dataset to ``out_dir`` and return its stats."""
    from docmatch.synthetic.render import render_all

    out_dir.mkdir(parents=True, exist_ok=True)
    write_catalog(dataset.catalog, out_dir / "catalog.csv")
    write_documents(dataset.documents, out_dir / "documents.jsonl")
    if pdfs:
        render_all(dataset.documents, out_dir / "pdfs", seed)
    summary = stats(dataset, page_counts(dataset.documents))
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
