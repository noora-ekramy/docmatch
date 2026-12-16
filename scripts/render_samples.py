"""Render the sample documents and the preview image shown in the README.

    uv run python scripts/render_samples.py

Writes one invoice per style to docs/samples/ and a side-by-side preview of their top
halves to docs/sample-documents.png.
"""

from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageDraw

from docmatch.models import read_documents
from docmatch.synthetic.render import render

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 620  # pixels per page in the preview
TOP = 0.5  # share of each page shown


def main() -> None:
    documents = read_documents(ROOT / "data" / "documents.jsonl")
    out = ROOT / "docs" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for style in ("clean", "noisy", "scan"):
        doc = next(
            d for d in documents if d.style == style and d.kind == "invoice" and len(d.lines) >= 6
        )
        data = render(doc)
        (out / f"{style}-{doc.doc_id}.pdf").write_bytes(data)
        pdf = pdfium.PdfDocument(data)
        page = pdf[0]
        image = page.render(scale=WIDTH / page.get_width()).to_pil().convert("RGB")
        pdf.close()
        image = image.crop((0, 0, image.width, int(image.height * TOP)))
        tiles.append((style, image))
        print(f"{style}: {doc.doc_id}, {len(doc.lines)} lines")

    gap, label = 16, 28
    height = max(t.height for _, t in tiles) + label
    sheet = Image.new("RGB", (len(tiles) * WIDTH + (len(tiles) + 1) * gap, height + gap), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (style, tile) in enumerate(tiles):
        x = gap + i * (WIDTH + gap)
        draw.text((x, 8), style, fill="black", font_size=18)
        sheet.paste(tile, (x, label))
        draw.rectangle((x, label, x + tile.width - 1, label + tile.height - 1), outline="#999999")
    sheet.save(ROOT / "docs" / "sample-documents.png", optimize=True)


if __name__ == "__main__":
    main()
