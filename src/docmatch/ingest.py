"""Read the text of a PDF, page by page, with OCR for pages that have no text layer.

Digital pages are read from the PDF's text layer. Scanned pages are rendered at 300 dpi,
straightened, cleaned of speckles and passed to Tesseract. Either way the result is a list
of positioned text segments plus a layout-preserving plain-text version of the page, in
which a table row stays on one line with its columns in order, which is what the
extraction step reads.
"""

from __future__ import annotations

import csv
import io
import math
import shutil
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageFilter, ImageOps

Method = Literal["text", "ocr"]
OcrMode = Literal["auto", "always", "never"]

OCR_DPI = 300  # Tesseract reads best at about 300 dpi
MIN_SCAN_DPI = 100
# Tesseract page segmentation mode 4: one column of text of variable sizes. Of the modes
# tried on the dev scans it kept table rows together best (see docs/ingestion.md).
PSM = 4
MIN_TEXT_CHARS = 20  # a page with fewer non-space characters is treated as a scan


class IngestError(RuntimeError):
    pass


@dataclass(slots=True)
class Segment:
    """A run of text with its box, in PDF points from the page's top-left corner."""

    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    confidence: float | None = None  # OCR word confidence, 0-100

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return self.bottom - self.top


@dataclass(slots=True)
class Page:
    number: int
    width: float
    height: float
    method: Method
    segments: list[Segment]
    text: str
    seconds: float
    skew_degrees: float | None = None

    @property
    def confidence(self) -> float | None:
        """Mean OCR word confidence (0-100), or None for a text-layer page."""
        scores = [s.confidence for s in self.segments if s.confidence is not None]
        return statistics.fmean(scores) if scores else None


@dataclass(slots=True)
class IngestedDocument:
    source: str
    pages: list[Page] = field(default_factory=list)

    @property
    def text(self) -> str:
        """All pages, separated by form feeds."""
        return "\f".join(page.text for page in self.pages)

    @property
    def methods(self) -> list[Method]:
        return [page.method for page in self.pages]


# Layout ----------------------------------------------------------------------------------


def group_lines(segments: list[Segment]) -> list[list[Segment]]:
    """Group segments into visual lines, top to bottom, each sorted left to right."""
    lines: list[list[Segment]] = []
    for seg in sorted(segments, key=lambda s: (s.middle, s.x0)):
        if lines:
            line = lines[-1]
            centre = statistics.fmean(s.middle for s in line)
            tolerance = 0.5 * max(statistics.fmean(s.height for s in line), seg.height)
            if abs(seg.middle - centre) <= tolerance:
                line.append(seg)
                continue
        lines.append([seg])
    return [sorted(line, key=lambda s: s.x0) for line in lines]


def layout_text(segments: list[Segment]) -> str:
    """Plain text that keeps the page's columns: each segment starts near its x position."""
    if not segments:
        return ""
    widths = [(s.x1 - s.x0) / len(s.text) for s in segments if s.text.strip() and s.x1 > s.x0]
    char_width = statistics.median(widths) if widths else 5.0
    margin = min(s.x0 for s in segments)
    out = []
    for line in group_lines(segments):
        row = ""
        for seg in line:
            column = round((seg.x0 - margin) / char_width)
            if row:
                column = max(column, len(row) + 1)
            row = row.ljust(column) + seg.text
        out.append(row.rstrip())
    return "\n".join(out)


# Text layer ------------------------------------------------------------------------------


def _text_segments(page: pdfium.PdfPage) -> list[Segment]:
    height = page.get_height()
    textpage = page.get_textpage()
    try:
        segments = []
        for i in range(textpage.count_rects()):
            left, bottom, right, top = textpage.get_rect(i)
            text = textpage.get_text_bounded(left, bottom, right, top).strip()
            if text:
                segments.append(Segment(text, left, height - top, right, height - bottom))
        return segments
    finally:
        textpage.close()


# OCR -------------------------------------------------------------------------------------


def find_tesseract() -> str | None:
    return shutil.which("tesseract")


def estimate_skew(image: Image.Image, limit: float = 3.0) -> float:
    """Angle in degrees that makes text rows horizontal, found by projection profiles."""
    small = image.convert("L")
    scale = 1000 / small.width
    small = small.resize((1000, max(1, round(small.height * scale))))
    ink = ImageOps.invert(small).point(lambda v: 255 if v > 100 else 0)

    def score(angle: float) -> float:
        rotated = np.asarray(ink.rotate(angle, resample=Image.Resampling.NEAREST), dtype=np.float32)
        rows = rotated.sum(axis=1)
        return float(np.var(np.diff(rows)))

    best = max(np.arange(-limit, limit + 1e-9, 0.25), key=score)
    fine = np.arange(best - 0.25, best + 0.25 + 1e-9, 0.05)
    return round(float(max(fine, key=score)), 2)


def scan_dpi(page: pdfium.PdfPage) -> float:
    """Resolution of the largest image on the page, or OCR_DPI if it has none."""
    best_dpi, best_area = float(OCR_DPI), 0.0
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
        left, _, right, _ = obj.get_bounds()
        width_px, height_px = obj.get_px_size()
        if right > left and width_px * height_px > best_area:
            best_area = width_px * height_px
            best_dpi = width_px / ((right - left) / 72)
    return min(max(best_dpi, MIN_SCAN_DPI), OCR_DPI)


@dataclass(frozen=True)
class OcrSettings:
    """How scanned pages are prepared for Tesseract. The defaults were chosen on dev scans."""

    clean_at_scan_resolution: bool = True  # False: render straight at OCR_DPI
    deskew: bool = True
    despeckle: bool = True
    psm: int = PSM


DEFAULT_OCR = OcrSettings()


def prepare_for_ocr(
    image: Image.Image, dpi: float, settings: OcrSettings = DEFAULT_OCR
) -> tuple[Image.Image, float, float]:
    """Straighten, despeckle and upscale a page image rendered at ``dpi``.

    Returns the prepared image, its resolution, and the skew correction applied.
    Cleaning at the scan's own resolution matters: a 3x3 median removes single-pixel
    specks there, while after upscaling the specks are too big for it.
    """
    gray = image.convert("L")
    # Despeckle before rotating: rotation smears one-pixel specks into blobs a 3x3
    # median no longer removes.
    if settings.despeckle:
        gray = gray.filter(ImageFilter.MedianFilter(3))
    angle = estimate_skew(gray) if settings.deskew else 0.0
    if abs(angle) >= 0.1:
        gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    factor = max(1, math.ceil(OCR_DPI / dpi - 0.01))
    if factor > 1:
        gray = gray.resize((gray.width * factor, gray.height * factor), Image.Resampling.LANCZOS)
    return gray, dpi * factor, angle


def run_tesseract(image: Image.Image, dpi: float = OCR_DPI, psm: int = PSM) -> list[Segment]:
    """OCR ``image`` and return word segments in PDF points."""
    binary = find_tesseract()
    if binary is None:
        raise IngestError(
            "this page needs OCR but Tesseract is not installed: "
            "brew install tesseract (macOS) or apt install tesseract-ocr (Debian/Ubuntu)"
        )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    result = subprocess.run(
        [
            binary,
            "stdin",
            "stdout",
            "--dpi",
            str(round(dpi)),
            "--psm",
            str(psm),
            "-l",
            "eng",
            "tsv",
        ],
        input=buf.getvalue(),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise IngestError(f"tesseract failed: {result.stderr.decode(errors='replace').strip()}")
    to_points = 72 / dpi
    segments = []
    reader = csv.DictReader(
        io.StringIO(result.stdout.decode("utf-8", errors="replace")),
        delimiter="\t",
        quoting=csv.QUOTE_NONE,
    )
    for row in reader:
        text = (row.get("text") or "").strip()
        if row.get("level") != "5" or not text:
            continue
        left, top = int(row["left"]), int(row["top"])
        width, height = int(row["width"]), int(row["height"])
        segments.append(
            Segment(
                text,
                left * to_points,
                top * to_points,
                (left + width) * to_points,
                (top + height) * to_points,
                confidence=float(row["conf"]),
            )
        )
    return segments


# Entry point -----------------------------------------------------------------------------


def _has_text(segments: list[Segment]) -> bool:
    return sum(len(s.text.replace(" ", "")) for s in segments) >= MIN_TEXT_CHARS


def ingest(
    source: str | Path | bytes,
    ocr: OcrMode = "auto",
    settings: OcrSettings = DEFAULT_OCR,
) -> IngestedDocument:
    """Read every page of a PDF given as a path or as bytes.

    With ``ocr="auto"`` a page is OCRed only when it has no usable text layer.
    """
    name = "<bytes>" if isinstance(source, bytes) else str(source)
    try:
        pdf = pdfium.PdfDocument(source)
    except pdfium.PdfiumError as exc:
        raise IngestError(f"{name}: not a readable PDF ({exc})") from exc
    doc = IngestedDocument(name)
    try:
        for number, page in enumerate(pdf, start=1):
            started = time.perf_counter()
            width, height = page.get_width(), page.get_height()
            segments = [] if ocr == "always" else _text_segments(page)
            method: Method = "text"
            skew = None
            if ocr == "always" or (ocr == "auto" and not _has_text(segments)):
                dpi = scan_dpi(page) if settings.clean_at_scan_resolution else OCR_DPI
                image = page.render(scale=dpi / 72, grayscale=True).to_pil()
                image, dpi, skew = prepare_for_ocr(image, dpi, settings)
                segments = run_tesseract(image, dpi=dpi, psm=settings.psm)
                method = "ocr"
            page.close()
            doc.pages.append(
                Page(
                    number=number,
                    width=width,
                    height=height,
                    method=method,
                    segments=segments,
                    text=layout_text(segments),
                    seconds=time.perf_counter() - started,
                    skew_degrees=skew,
                )
            )
    finally:
        pdf.close()
    return doc
