import pytest

from docmatch.ingest import IngestedDocument, Page
from docmatch.ingest_eval import money_forms, score_document, summarise, tokens, word_error_rate
from docmatch.models import Document, LineItem, Party


def _truth() -> Document:
    return Document(
        doc_id="doc-0001",
        kind="invoice",
        style="scan",
        split="test",
        number="INV-2026-00001",
        date="2026-01-01",
        currency="AED",
        buyer=Party("Acme"),
        lines=[
            LineItem("Orvane Gel Pen Blue", 2.0, "EA", 1.5, 3.0),
            LineItem("Teskel Stapler Mini", 1.0, "EA", 1234.5, 1234.5),
        ],
        subtotal=1237.5,
        tax_rate=0.0,
        tax=0.0,
        total=1237.5,
    )


def _ingested(text: str) -> IngestedDocument:
    return IngestedDocument("x", [Page(1, 595, 842, "ocr", [], text, 1.0)])


def test_tokens_ignore_case_and_edge_punctuation() -> None:
    assert tokens("Pen, (Blue) |0.7 mm.") == ["pen", "blue", "0.7", "mm"]


def test_money_forms() -> None:
    assert money_forms(1234.5) == {"1234.50", "1,234.50"}


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [("a b c", "a b c", 0.0), ("a b c", "a x c", 1 / 3), ("a b", "", 1.0), ("", "", 0.0)],
)
def test_word_error_rate(ref: str, hyp: str, expected: float) -> None:
    assert word_error_rate(ref.split(), hyp.split()) == pytest.approx(expected)


def test_perfect_reading_scores_full_marks() -> None:
    text = (
        "INV-2026-00001\n"
        "Orvane Gel Pen Blue 2 EA 1.50 3.00\n"
        "Teskel Stapler Mini 1 1,234.50\n"
        "1,237.50"
    )
    score = score_document(_truth(), _ingested(text), reference_text=text)
    summary = summarise([score])
    assert summary["description_word_recall"] == 1.0
    assert summary["lines_fully_read"] == 1.0
    assert summary["amounts_read"] == 1.0
    assert summary["document_number_read"] == 1.0
    assert summary["total_read"] == 1.0
    assert summary["word_error_rate"] == 0.0


def test_ocr_mistakes_are_counted() -> None:
    text = "INV-2026-0000l\nOrvane Gel Pen Biue 3 00\nTeskel Stapler Mini 1234.50"
    score = score_document(_truth(), _ingested(text))
    assert score.line_word_recall == [0.75, 1.0]
    assert score.lines_fully_read == 1
    assert score.amounts_read == 1  # 3.00 lost its decimal point; 1234.50 was read
    assert not score.number_read
    assert score.total_read is False
