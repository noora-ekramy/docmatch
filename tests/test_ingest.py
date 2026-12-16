import pypdfium2 as pdfium
import pytest
from PIL import Image

import docmatch.ingest as ingest_module
from docmatch.ingest import (
    IngestError,
    Segment,
    estimate_skew,
    find_tesseract,
    group_lines,
    ingest,
    layout_text,
    scan_dpi,
)
from docmatch.models import Document, LineItem, Party
from docmatch.synthetic.render import build_pdf, build_scan

needs_tesseract = pytest.mark.skipif(find_tesseract() is None, reason="Tesseract not installed")

DESCRIPTIONS = [
    "Orvane Ballpoint Pen Blue 0.7 mm, Pack of 12",
    "Teskel Nitrile Gloves L Blue, Box of 100",
    "Mirabo LED Bulb 9 W E27 4000K",
    "Plenix Copy Paper A4 80 gsm, Box of 5",
]


def _doc(style: str = "noisy", lines: int = 4) -> Document:
    items = [
        LineItem(DESCRIPTIONS[i % 4], 2.0, "EA", 12.5, 25.0, f"OFS-1000{i % 10}", None)
        for i in range(lines)
    ]
    return Document(
        doc_id="doc-0099",
        kind="invoice",
        style=style,  # type: ignore[arg-type]
        split="test",
        number="INV-2026-31337",
        date="2026-03-14",
        currency="AED",
        buyer=Party("Acme Facilities Management", ["1 Example Plaza"]),
        seller=Party("Helio Office Mart", ["7 Sample Street"]),
        lines=items,
        subtotal=25.0 * lines,
        tax_rate=0.05,
        tax=1.25 * lines,
        total=26.25 * lines,
    )


# Layout ----------------------------------------------------------------------------------


def test_group_lines_orders_rows_and_columns() -> None:
    segments = [
        Segment("20.00", 300, 52, 330, 60),
        Segment("Pen", 10, 50, 30, 60),
        Segment("Total", 10, 80, 40, 90),
        Segment("Blue", 40, 51, 60, 61),
    ]
    lines = group_lines(segments)
    assert [[s.text for s in line] for line in lines] == [["Pen", "Blue", "20.00"], ["Total"]]


def test_layout_text_keeps_columns_apart_and_trims_the_margin() -> None:
    segments = [
        Segment("Item", 50, 10, 70, 20),
        Segment("Qty", 250, 10, 265, 20),
        Segment("Pen", 50, 30, 65, 40),
        Segment("4", 260, 30, 265, 40),
    ]
    text = layout_text(segments)
    first, second = text.splitlines()
    assert first.startswith("Item") and second.startswith("Pen")
    assert first.index("Qty") > 20 and second.index("4") > 20


def test_layout_text_of_nothing_is_empty() -> None:
    assert layout_text([]) == ""


# Text layer ------------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["clean", "noisy"])
def test_digital_pdf_is_read_from_the_text_layer(style: str) -> None:
    doc = ingest(build_pdf(_doc(style)))
    assert doc.methods == ["text"]
    assert "INV-2026-31337" in doc.text
    for description in DESCRIPTIONS:
        assert description in doc.text
    assert doc.pages[0].confidence is None


def test_table_rows_stay_on_one_line() -> None:
    text = ingest(build_pdf(_doc("noisy"))).text
    row = next(line for line in text.splitlines() if "Nitrile" in line)
    assert "25.00" in row and "OFS-10001" in row


def test_every_page_is_read() -> None:
    doc = ingest(build_pdf(_doc(lines=70)))
    assert len(doc.pages) > 1
    assert "\f" in doc.text


def test_scan_without_ocr_gives_no_text() -> None:
    doc = ingest(build_scan(_doc("scan")), ocr="never")
    assert doc.methods == ["text"]
    assert doc.text.strip() == ""


def test_unreadable_input_raises() -> None:
    with pytest.raises(IngestError, match="not a readable PDF"):
        ingest(b"this is not a pdf")


def test_missing_tesseract_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest_module, "find_tesseract", lambda: None)
    with pytest.raises(IngestError, match="Tesseract is not installed"):
        ingest(build_scan(_doc("scan")))


# OCR -------------------------------------------------------------------------------------


def test_scan_resolution_is_read_from_the_image() -> None:
    pdf = pdfium.PdfDocument(build_scan(_doc("scan")))
    try:
        assert scan_dpi(pdf[0]) == pytest.approx(150, abs=1)
    finally:
        pdf.close()


@pytest.mark.parametrize("angle", [-1.5, -0.6, 0.0, 0.9, 1.7])
def test_skew_is_estimated(angle: float) -> None:
    pdf = pdfium.PdfDocument(build_pdf(_doc()))
    try:
        image = pdf[0].render(scale=150 / 72).to_pil().convert("L")
    finally:
        pdf.close()
    tilted = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    assert estimate_skew(tilted) == pytest.approx(-angle, abs=0.15)


@needs_tesseract
def test_scans_are_read_with_ocr() -> None:
    doc = ingest(build_scan(_doc("scan")))
    assert doc.methods == ["ocr"]
    page = doc.pages[0]
    assert page.confidence is not None and page.confidence > 60
    assert page.skew_degrees is not None
    words = doc.text.lower().split()
    expected = " ".join(DESCRIPTIONS).lower().replace(",", "").split()
    assert sum(w in words for w in expected) / len(expected) > 0.8
    assert "inv-2026-31337" in doc.text.lower()


@needs_tesseract
def test_ocr_can_be_forced_on_a_digital_page() -> None:
    doc = ingest(build_pdf(_doc("clean")), ocr="always")
    assert doc.methods == ["ocr"]
    assert "Nitrile" in doc.text
