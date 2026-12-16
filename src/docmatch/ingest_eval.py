"""Measure how much of each document's ground truth survives ingestion.

The extraction step can only find what ingestion reads, so this checks the raw text
against the ground truth, line by line:

- description word recall: the share of a line's description words found in the page text
- lines fully read: lines whose every description word was found
- amounts read: line amounts found exactly, decimal point included
- document number and total read
- word error rate of OCR text against the text layer of the same document before it
  was scanned (scans only)

Matching is case-insensitive and ignores punctuation at the edges of words, because the
later steps normalise those anyway.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from docmatch.ingest import DEFAULT_OCR, IngestedDocument, OcrSettings, ingest
from docmatch.models import Document

EDGE_PUNCTUATION = ".,:;()[]|'\"`~-_"


def tokens(text: str) -> list[str]:
    out = []
    for raw in text.split():
        word = raw.strip(EDGE_PUNCTUATION).lower()
        if word:
            out.append(word)
    return out


def money_forms(value: float) -> set[str]:
    return {f"{value:.2f}", f"{value:,.2f}"}


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    """Word-level edit distance divided by the reference length."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, start=1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp in enumerate(hypothesis, start=1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref != hyp))
        previous = current
    return previous[-1] / len(reference)


@dataclass
class DocumentScore:
    doc_id: str
    style: str
    pages: int
    ocr_pages: int
    seconds: float
    line_word_recall: list[float] = field(default_factory=list)
    lines_fully_read: int = 0
    lines: int = 0
    amounts_read: int = 0
    amounts: int = 0
    number_read: bool = False
    total_read: bool | None = None
    word_error_rate: float | None = None
    ocr_confidence: float | None = None


def score_document(
    truth: Document, ingested: IngestedDocument, reference_text: str | None = None
) -> DocumentScore:
    words = tokens(ingested.text)
    found = set(words)
    raw = {w.strip(EDGE_PUNCTUATION) for w in ingested.text.split()}
    confidences = [p.confidence for p in ingested.pages if p.confidence is not None]
    score = DocumentScore(
        doc_id=truth.doc_id,
        style=truth.style,
        pages=len(ingested.pages),
        ocr_pages=sum(1 for p in ingested.pages if p.method == "ocr"),
        seconds=sum(p.seconds for p in ingested.pages),
        number_read=truth.number.lower() in found,
        ocr_confidence=statistics.fmean(confidences) if confidences else None,
    )
    for line in truth.lines:
        line_words = tokens(line.description)
        hits = sum(w in found for w in line_words)
        score.line_word_recall.append(hits / len(line_words))
        score.lines_fully_read += hits == len(line_words)
        score.lines += 1
        if line.amount is not None:
            score.amounts += 1
            score.amounts_read += bool(money_forms(line.amount) & raw)
    if truth.total is not None:
        score.total_read = bool(money_forms(truth.total) & raw)
    if reference_text is not None:
        score.word_error_rate = word_error_rate(tokens(reference_text), words)
    return score


def _share(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarise(scores: Iterable[DocumentScore]) -> dict[str, Any]:
    scores = list(scores)
    page_seconds = [s.seconds / s.pages for s in scores if s.pages]
    totals = [s.total_read for s in scores if s.total_read is not None]
    wers = [s.word_error_rate for s in scores if s.word_error_rate is not None]
    confidences = [s.ocr_confidence for s in scores if s.ocr_confidence is not None]
    recalls = [r for s in scores for r in s.line_word_recall]
    return {
        "documents": len(scores),
        "pages": sum(s.pages for s in scores),
        "ocr_pages": sum(s.ocr_pages for s in scores),
        "lines": sum(s.lines for s in scores),
        "description_word_recall": round(statistics.fmean(recalls), 4) if recalls else None,
        "lines_fully_read": _share(sum(s.lines_fully_read for s in scores), len(recalls)),
        "amounts_read": _share(sum(s.amounts_read for s in scores), sum(s.amounts for s in scores)),
        "document_number_read": _share(sum(s.number_read for s in scores), len(scores)),
        "total_read": _share(sum(totals), len(totals)),
        "word_error_rate": round(statistics.fmean(wers), 4) if wers else None,
        "ocr_confidence": round(statistics.fmean(confidences), 1) if confidences else None,
        "seconds_per_page": round(statistics.fmean(page_seconds), 3) if page_seconds else None,
        "seconds_per_page_p95": (
            round(statistics.quantiles(page_seconds, n=20)[-1], 3)
            if len(page_seconds) >= 2
            else None
        ),
    }


def _per_document(score: DocumentScore) -> dict[str, Any]:
    row = asdict(score)
    recalls = row.pop("line_word_recall")
    row["description_word_recall"] = round(statistics.fmean(recalls), 4) if recalls else None
    row["seconds"] = round(row["seconds"], 3)
    for key in ("word_error_rate", "ocr_confidence"):
        if row[key] is not None:
            row[key] = round(row[key], 4)
    return row


def evaluate(
    documents: Iterable[Document],
    load_pdf: Callable[[Document], bytes],
    reference_pdf: Callable[[Document], bytes],
    settings: OcrSettings = DEFAULT_OCR,
) -> dict[str, Any]:
    """Ingest each document and summarise the scores overall and per style."""
    scores = []
    for doc in documents:
        ingested = ingest(load_pdf(doc), settings=settings)
        reference = ingest(reference_pdf(doc), ocr="never").text if doc.style == "scan" else None
        scores.append(score_document(doc, ingested, reference))
    by_style = {
        style: summarise(s for s in scores if s.style == style)
        for style in sorted({s.style for s in scores})
    }
    return {
        "settings": asdict(settings),
        "overall": summarise(scores),
        "by_style": by_style,
        "documents": [_per_document(s) for s in scores],
    }
