from pathlib import Path

from docmatch.models import (
    CatalogItem,
    Document,
    LineItem,
    Party,
    read_catalog,
    read_documents,
    write_catalog,
    write_documents,
)


def _item() -> CatalogItem:
    return CatalogItem(
        sku="OFS-12345",
        name="Orvane Ballpoint Pen Blue 0.7 mm, Pack of 12",
        category="Office supplies",
        brand="Orvane",
        product="Ballpoint Pen",
        attributes={"colour": "Blue", "tip": "0.7 mm"},
        unit="pack",
        pack_size=12,
        price=3.9,
    )


def _doc() -> Document:
    return Document(
        doc_id="doc-0001",
        kind="invoice",
        style="noisy",
        split="test",
        number="INV-2026-00001",
        date="2026-02-10",
        currency="AED",
        buyer=Party("Acme", ["1 Example Plaza"]),
        seller=Party("Helio Office Mart"),
        lines=[
            LineItem("B/P PEN BLU 0.7MM PK12", 2.0, "PK", 3.9, 7.8, "OFS12345", "OFS-12345"),
            LineItem("Delivery charges", 1.0, "trip", 25.0, 25.0),
        ],
        subtotal=32.8,
        tax_rate=0.05,
        tax=1.64,
        total=34.44,
    )


def test_catalog_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "catalog.csv"
    write_catalog([_item()], path)
    assert read_catalog(path) == [_item()]


def test_document_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "docs.jsonl"
    write_documents([_doc()], path)
    (loaded,) = read_documents(path)
    assert loaded == _doc()
    assert loaded.lines[1].catalog_sku is None


def test_document_without_seller_round_trips() -> None:
    doc = _doc()
    doc.seller = None
    assert Document.from_dict(doc.to_dict()) == doc
