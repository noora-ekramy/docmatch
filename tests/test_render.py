import pypdfium2 as pdfium
import pytest

from docmatch.models import Document, LineItem, Party
from docmatch.synthetic.render import build_pdf, render


def _doc(
    style: str = "clean", lines: int = 3, description: str = "Orvane Gel Pen Blue"
) -> Document:
    return Document(
        doc_id="doc-0042",
        kind="invoice",
        style=style,  # type: ignore[arg-type]
        split="test",
        number="INV-2026-04242",
        date="2026-03-14",
        currency="AED",
        buyer=Party("Acme Facilities Management", ["1 Example Plaza"]),
        seller=Party("Helio Office Mart", ["7 Sample Street"]),
        lines=[
            LineItem(f"{description} {i}", 2.0, "each", 1.5, 3.0, f"OFS-1000{i}", f"OFS-1000{i}")
            for i in range(lines)
        ],
        subtotal=3.0 * lines,
        tax_rate=0.05,
        tax=0.15 * lines,
        total=3.15 * lines,
    )


def _text(pdf_bytes: bytes) -> str:
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        return "".join(page.get_textpage().get_text_range() for page in pdf)
    finally:
        pdf.close()


def _pages(pdf_bytes: bytes) -> int:
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        return len(pdf)
    finally:
        pdf.close()


@pytest.mark.parametrize("style", ["clean", "noisy"])
def test_digital_pdfs_have_the_text(style: str) -> None:
    text = _text(render(_doc(style)))
    assert "INV-2026-04242" in text
    assert "Orvane Gel Pen Blue 1" in text
    assert "OFS-10002" in text


def test_scans_have_no_text_layer() -> None:
    data = render(_doc("scan"))
    assert _pages(data) == 1
    assert _text(data).strip() == ""


@pytest.mark.parametrize("style", ["clean", "noisy", "scan"])
def test_rendering_is_reproducible(style: str) -> None:
    assert render(_doc(style)) == render(_doc(style))


def test_long_documents_run_onto_more_pages() -> None:
    assert _pages(build_pdf(_doc(lines=60))) > 1
    assert _pages(render(_doc("scan", lines=60))) > 1


def test_markup_characters_in_descriptions_are_printed_literally() -> None:
    text = _text(build_pdf(_doc(description="Tape <19 mm> & PTFE")))
    assert "Tape <19 mm> & PTFE 0" in text


def test_purchase_request_without_prices() -> None:
    doc = _doc()
    doc.kind = "purchase_request"
    doc.seller = None
    for line in doc.lines:
        line.unit_price = line.amount = None
    doc.subtotal = doc.tax = doc.total = doc.tax_rate = None
    text = _text(build_pdf(doc))
    assert "PURCHASE REQUEST" in text
    assert "Total" not in text
