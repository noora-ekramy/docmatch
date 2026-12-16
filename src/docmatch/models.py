"""Core data types: catalog items and documents with their line items.

The same types describe the ground truth written by the synthetic generator and, later,
what the extraction step returns, so the two can be compared field by field.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

DocumentKind = Literal["invoice", "purchase_request"]
DocumentStyle = Literal["clean", "noisy", "scan"]
Split = Literal["dev", "test"]

CATALOG_FIELDS = [
    "sku",
    "name",
    "category",
    "brand",
    "product",
    "attributes",
    "unit",
    "pack_size",
    "price",
]


@dataclass(slots=True)
class CatalogItem:
    """One product in the buyer's catalog."""

    sku: str
    name: str
    category: str
    brand: str
    product: str
    attributes: dict[str, str]
    unit: str
    pack_size: int
    price: float

    def to_row(self) -> dict[str, str]:
        return {
            "sku": self.sku,
            "name": self.name,
            "category": self.category,
            "brand": self.brand,
            "product": self.product,
            "attributes": "; ".join(f"{k}={v}" for k, v in self.attributes.items()),
            "unit": self.unit,
            "pack_size": str(self.pack_size),
            "price": f"{self.price:.2f}",
        }

    @classmethod
    def from_row(cls, row: dict[str, str]) -> CatalogItem:
        attributes: dict[str, str] = {}
        for pair in filter(None, (p.strip() for p in row["attributes"].split(";"))):
            key, _, value = pair.partition("=")
            attributes[key] = value
        return cls(
            sku=row["sku"],
            name=row["name"],
            category=row["category"],
            brand=row["brand"],
            product=row["product"],
            attributes=attributes,
            unit=row["unit"],
            pack_size=int(row["pack_size"]),
            price=float(row["price"]),
        )


@dataclass(slots=True)
class Party:
    """A seller, buyer or requester as printed on a document."""

    name: str
    address: list[str] = field(default_factory=list)


@dataclass(slots=True)
class LineItem:
    """One line of a document.

    ``description``, ``code`` and ``unit`` are the text as printed. ``catalog_sku`` is the
    ground-truth match, or ``None`` when the line is not in the catalog (a delivery charge,
    or a product the buyer doesn't stock) and should go to review instead of being matched.
    """

    description: str
    quantity: float
    unit: str
    unit_price: float | None = None
    amount: float | None = None
    code: str | None = None
    catalog_sku: str | None = None


@dataclass(slots=True)
class Document:
    """An invoice or purchase request, with header fields and line items."""

    doc_id: str
    kind: DocumentKind
    style: DocumentStyle
    split: Split
    number: str
    date: str  # ISO 8601
    currency: str
    buyer: Party
    seller: Party | None = None
    lines: list[LineItem] = field(default_factory=list)
    subtotal: float | None = None
    tax_rate: float | None = None
    tax: float | None = None
    total: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Document:
        data = dict(data)
        data["buyer"] = Party(**data["buyer"])
        if data.get("seller") is not None:
            data["seller"] = Party(**data["seller"])
        data["lines"] = [LineItem(**line) for line in data.get("lines", [])]
        return cls(**data)


def write_catalog(items: Iterable[CatalogItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CATALOG_FIELDS, lineterminator="\n")
        writer.writeheader()
        for item in items:
            writer.writerow(item.to_row())


def read_catalog(path: Path) -> list[CatalogItem]:
    with path.open(newline="", encoding="utf-8") as f:
        return [CatalogItem.from_row(row) for row in csv.DictReader(f)]


def write_documents(documents: Iterable[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")


def iter_documents(path: Path) -> Iterator[Document]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Document.from_dict(json.loads(line))


def read_documents(path: Path) -> list[Document]:
    return list(iter_documents(path))
