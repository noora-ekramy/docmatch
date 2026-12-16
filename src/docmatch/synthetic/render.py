"""Render documents as PDFs: clean digital, noisy digital, and scan-like images.

- ``clean`` documents use one tidy layout with a text layer.
- ``noisy`` documents use a supplier-specific layout (column order, fonts, labels,
  number and date formats differ), still with a text layer.
- ``scan`` documents are rendered like ``noisy`` ones, then rasterised, tilted, blurred,
  speckled and saved as JPEG pages with no text layer, so reading them needs OCR.

Output is byte-for-byte reproducible for the same document.
"""

from __future__ import annotations

import datetime as dt
import io
import random
import time
from pathlib import Path
from xml.sax.saxutils import escape

import pypdfium2 as pdfium
from PIL import Image, ImageFilter, ImageOps
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from docmatch.models import Document, LineItem

rl_config.invariant = True  # no timestamps or random IDs in the PDF

SCAN_DPI = 150
FIXED_TIME = time.gmtime(1767225600)  # 2026-01-01, so scans are reproducible


def _layout_for(doc: Document) -> str:
    if doc.style == "clean":
        return "clean"
    name = doc.seller.name if doc.seller else doc.buyer.name
    return "ledger" if sum(map(ord, name)) % 2 == 0 else "classic"


def _fmt_money(value: float | None, thousands: bool) -> str:
    if value is None:
        return ""
    return f"{value:,.2f}" if thousands else f"{value:.2f}"


def _fmt_qty(value: float, decimals: bool) -> str:
    return f"{value:.2f}" if decimals else f"{value:g}"


def _fmt_date(iso: str, layout: str) -> str:
    date = dt.date.fromisoformat(iso)
    if layout == "clean":
        return iso
    if layout == "ledger":
        return date.strftime("%d/%m/%Y")
    return f"{date.day} {date.strftime('%b %Y')}"


LAYOUTS = {
    "clean": {
        "font": "Helvetica",
        "bold": "Helvetica-Bold",
        "columns": ["#", "code", "description", "qty", "unit", "price", "amount"],
        "labels": {
            "#": "#",
            "code": "SKU",
            "description": "Description",
            "qty": "Qty",
            "unit": "Unit",
            "price": "Unit price",
            "amount": "Amount",
        },
        "grid": True,
        "thousands": True,
        "qty_decimals": False,
    },
    "ledger": {
        "font": "Courier",
        "bold": "Courier-Bold",
        "columns": ["code", "description", "qty", "unit", "price", "amount"],
        "labels": {
            "code": "ITEM CODE",
            "description": "PARTICULARS",
            "qty": "QTY",
            "unit": "UOM",
            "price": "RATE",
            "amount": "TOTAL",
        },
        "grid": False,
        "thousands": False,
        "qty_decimals": True,
    },
    "classic": {
        "font": "Times-Roman",
        "bold": "Times-Bold",
        "columns": ["description", "qty", "unit", "price", "amount", "code"],
        "labels": {
            "description": "Item",
            "qty": "Quantity",
            "unit": "Unit",
            "price": "Price",
            "amount": "Line total",
            "code": "Ref.",
        },
        "grid": False,
        "thousands": True,
        "qty_decimals": False,
    },
}

WIDTHS = {"#": 8, "code": 24, "description": 74, "qty": 14, "unit": 14, "price": 22, "amount": 24}


def _title(doc: Document, layout: str) -> str:
    if doc.kind == "invoice":
        return {"clean": "INVOICE", "ledger": "TAX INVOICE", "classic": "Invoice"}[layout]
    return {"clean": "PURCHASE REQUEST", "ledger": "PURCHASE REQUISITION"}.get(
        layout, "Purchase Request"
    )


def _cell(line: LineItem, index: int, column: str, spec: dict, style: ParagraphStyle) -> object:
    if column == "#":
        return str(index)
    if column == "code":
        return line.code or ""
    if column == "description":
        return Paragraph(escape(line.description), style)
    if column == "qty":
        return _fmt_qty(line.quantity, spec["qty_decimals"])
    if column == "unit":
        return line.unit
    if column == "price":
        return _fmt_money(line.unit_price, spec["thousands"])
    return _fmt_money(line.amount, spec["thousands"])


def build_pdf(doc: Document) -> bytes:
    """Return the digital PDF (with a text layer) for ``doc``'s layout."""
    layout = _layout_for(doc)
    spec = LAYOUTS[layout]
    font, bold = spec["font"], spec["bold"]
    body = ParagraphStyle("body", fontName=font, fontSize=9, leading=11)
    head = ParagraphStyle("head", fontName=bold, fontSize=16, leading=20)
    right = ParagraphStyle("right", parent=body, alignment=TA_RIGHT)

    priced = doc.total is not None
    columns = [
        c
        for c in spec["columns"]
        if (priced or c not in ("price", "amount"))
        and (c != "code" or any(line.code for line in doc.lines))
    ]

    story: list = [Paragraph(_title(doc, layout), head), Spacer(1, 4 * mm)]
    parties = []
    if doc.seller:
        seller = "<br/>".join(escape(x) for x in [doc.seller.name, *doc.seller.address])
        parties.append(Paragraph(f"<b>From</b><br/>{seller}", body))
    buyer = "<br/>".join(escape(x) for x in [doc.buyer.name, *doc.buyer.address])
    label = "Bill to" if doc.kind == "invoice" else "Requested for"
    parties.append(Paragraph(f"<b>{label}</b><br/>{buyer}", body))
    number_label = "Invoice No." if doc.kind == "invoice" else "Request No."
    meta = Paragraph(
        f"<b>{number_label}</b> {escape(doc.number)}<br/>"
        f"<b>Date</b> {_fmt_date(doc.date, layout)}<br/>"
        f"<b>Currency</b> {doc.currency}",
        right,
    )
    story.append(Table([[*parties, meta]], colWidths=None, hAlign="LEFT"))
    story.append(Spacer(1, 6 * mm))

    rows: list[list[object]] = [[spec["labels"][c] for c in columns]]
    for i, line in enumerate(doc.lines, start=1):
        rows.append([_cell(line, i, c, spec, body) for c in columns])
    widths = [WIDTHS[c] * mm for c in columns]
    spare = 180 * mm - sum(widths)
    widths[columns.index("description")] += spare
    table = Table(rows, colWidths=widths, repeatRows=1)
    commands = [
        ("FONT", (0, 0), (-1, 0), bold, 9),
        ("FONT", (0, 1), (-1, -1), font, 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (columns.index("qty"), 0), (-1, -1), "RIGHT"),
    ]
    if "code" in columns and columns[-1] == "code":
        commands.append(("ALIGN", (-1, 0), (-1, -1), "LEFT"))
    if spec["grid"]:
        commands += [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ]
    else:
        commands += [
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ]
    table.setStyle(TableStyle(commands))
    story.append(table)

    if priced:
        money = lambda v: _fmt_money(v, spec["thousands"])  # noqa: E731
        rate = f"{(doc.tax_rate or 0) * 100:g}%"
        totals = [
            ["Subtotal", money(doc.subtotal)],
            [f"VAT {rate}", money(doc.tax)],
            [f"Total {doc.currency}", money(doc.total)],
        ]
        t = Table(totals, colWidths=[40 * mm, 30 * mm], hAlign="RIGHT")
        t.setStyle(
            TableStyle(
                [
                    ("FONT", (0, 0), (-1, -1), font, 9),
                    ("FONT", (0, -1), (-1, -1), bold, 10),
                    ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                    ("LINEABOVE", (0, -1), (-1, -1), 0.8, colors.black),
                ]
            )
        )
        story += [Spacer(1, 4 * mm), t]

    if layout != "clean":
        story += [
            Spacer(1, 8 * mm),
            Paragraph("Goods once sold will not be taken back. E&amp;OE.", body),
            Paragraph("Payment terms: 30 days from invoice date.", body)
            if doc.kind == "invoice"
            else Paragraph("Approved by: ____________________", body),
        ]

    buf = io.BytesIO()
    SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"{_title(doc, layout).title()} {doc.number}",
        author="docmatch synthetic data",
    ).build(story)
    return buf.getvalue()


def _degrade(page: Image.Image, rng: random.Random) -> Image.Image:
    """Make a clean page image look like a photocopy or phone scan."""
    gray = page.convert("L")
    angle = rng.uniform(-1.8, 1.8)
    gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)
    gray = gray.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    # Seeded speckle noise (Pillow's own noise generator can't be seeded).
    noise = Image.frombytes("L", gray.size, rng.randbytes(gray.width * gray.height))
    noise = noise.point(lambda v: 0 if v < 1 else 255)  # about 0.4% dark specks
    gray = Image.composite(gray, noise, noise)
    # Uneven exposure: a grey cast and lower contrast.
    gray = ImageOps.autocontrast(gray, cutoff=0)
    low = rng.randint(20, 60)
    high = rng.randint(200, 240)
    return gray.point(lambda v: low + (high - low) * v // 255)


def build_scan(doc: Document, seed: int = 0) -> bytes:
    """Return an image-only PDF that looks like a scan of ``doc``."""
    rng = random.Random(f"{seed}:{doc.doc_id}")
    pdf = pdfium.PdfDocument(build_pdf(doc))
    pages = []
    try:
        for page in pdf:
            image = page.render(scale=SCAN_DPI / 72).to_pil()
            pages.append(_degrade(image, rng))
            page.close()
    finally:
        pdf.close()
    # Save each page as JPEG first so the PDF carries realistic compression artefacts.
    jpeg_pages = []
    for page in pages:
        buf = io.BytesIO()
        page.save(buf, format="JPEG", quality=rng.randint(45, 70))
        jpeg_pages.append(Image.open(io.BytesIO(buf.getvalue())))
    out = io.BytesIO()
    jpeg_pages[0].save(
        out,
        format="PDF",
        save_all=True,
        append_images=jpeg_pages[1:],
        resolution=SCAN_DPI,
        title=f"Scan {doc.number}",
        author="docmatch synthetic data",
        creationDate=FIXED_TIME,
        modDate=FIXED_TIME,
    )
    return out.getvalue()


def render(doc: Document, seed: int = 0) -> bytes:
    return build_scan(doc, seed) if doc.style == "scan" else build_pdf(doc)


def render_all(documents: list[Document], out_dir: Path, seed: int = 0) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for doc in documents:
        path = out_dir / f"{doc.doc_id}.pdf"
        path.write_bytes(render(doc, seed))
        paths.append(path)
    return paths
