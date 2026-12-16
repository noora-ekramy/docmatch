"""Fake invoices and purchase requests with ground truth.

Each document lists products from the catalog, but the way a line is written depends on
the document's style:

- ``clean``: the catalog name and SKU, as a careful supplier would print them.
- ``noisy`` and ``scan``: what real documents look like. Brands are dropped, words are
  abbreviated ("Blk", "Pk12"), attributes are reordered, there are typos, SKUs are
  reformatted or replaced by the supplier's own code, and units are written many ways.

A share of lines are not in the catalog: service charges, and near-miss products (a size
or brand the buyer doesn't stock). Their ground truth is "no match", which is what the
review queue has to catch. Every name, address and number is invented.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from docmatch.models import CatalogItem, Document, DocumentStyle, LineItem, Party
from docmatch.synthetic.catalog import (
    PRODUCT_TYPES,
    Variant,
    item_name,
    make_item,
    split_variants,
)

SELLERS = [
    Party("Sandline Supplies LLC", ["Unit 4, 12 Example Road", "Industrial Area 2"]),
    Party("Corvel Trading Co.", ["PO Box 0000", "Harbour District"]),
    Party("Helio Office Mart", ["7 Sample Street", "Business Bay"]),
    Party("Qamar General Trading", ["Shop 18, Demo Market", "Old Town"]),
    Party("Northgate Facility Goods", ["Warehouse 3, Placeholder Park"]),
    Party("Tamra Technical Stores", ["21 Fictional Avenue", "Free Zone"]),
]

BUYERS = [
    Party("Acme Facilities Management", ["Procurement Department", "1 Example Plaza"]),
    Party("Bluefield Clinics Group", ["Central Stores", "45 Sample Boulevard"]),
    Party("Crescent Schools Network", ["Purchasing Office", "9 Demo Lane"]),
]

# Remarks suppliers tack onto a line.
NOTES = ["- as per quote", "(urgent)", "- new model", "/ sample approved"]

REQUESTERS = ["Facilities", "IT Support", "Housekeeping", "Maintenance", "Administration"]

CURRENCIES = [("AED", 0.05), ("SAR", 0.15), ("USD", 0.0), ("EGP", 0.14)]

SERVICE_LINES = [
    ("Delivery charges", "trip"),
    ("Installation labour", "hour"),
    ("Packing and handling", "lot"),
    ("Express delivery surcharge", "trip"),
    ("Disposal of old items", "lot"),
]

# How words get shortened on real documents.
ABBREVIATIONS: dict[str, list[str]] = {
    "Ballpoint": ["B/P", "Ball Pt", "BP"],
    "Permanent": ["Perm.", "Perm"],
    "Whiteboard": ["W/B", "WB", "White Board"],
    "Marker": ["Mkr", "Mrkr"],
    "Paper": ["Ppr"],
    "Sticky": ["Stky"],
    "Notes": ["Nts"],
    "Lever": ["Lvr"],
    "Arch": ["Arch."],
    "Liquid": ["Liq.", "Lqd"],
    "Disinfectant": ["Disinf.", "Disinfect"],
    "Garbage": ["Garb.", "Trash"],
    "Bags": ["Bgs"],
    "Microfibre": ["Microfiber", "M/F"],
    "Cloth": ["Clth"],
    "Cleaner": ["Clnr"],
    "Toilet": ["Tlt"],
    "Tissue": ["Tiss.", "Roll"],
    "Extension": ["Ext.", "Extn"],
    "Electrical": ["Elec."],
    "Cable": ["Cbl", "Cord"],
    "Circuit": ["Ckt"],
    "Breaker": ["Brkr", "MCB"],
    "Alkaline": ["Alk.", "Alk"],
    "Battery": ["Batt", "Btry"],
    "Socket": ["Skt"],
    "Outlet": ["Outlt"],
    "Flexible": ["Flex", "Flex."],
    "Valve": ["Vlv"],
    "Wireless": ["W/L", "Cordless"],
    "Keyboard": ["Kbd", "KB"],
    "Network": ["Ntwk", "LAN"],
    "Gloves": ["Glvs", "Glove"],
    "Safety": ["Sfty"],
    "Helmet": ["Hard Hat", "Hlmt"],
    "Goggles": ["Gogl", "Glasses"],
    "Bottled": ["Btl"],
    "Water": ["Wtr"],
    "Instant": ["Inst."],
    "Stirrers": ["Stirrer", "Stir Sticks"],
    "Black": ["Blk", "BLK"],
    "Blue": ["Blu", "BL"],
    "White": ["Wht", "WH"],
    "Yellow": ["Yel", "YLW"],
    "Green": ["Grn"],
    "Assorted": ["Asst", "Asstd", "Mixed"],
    "Standard": ["Std", "Std."],
    "Heavy": ["H/D", "HD"],
    "Aluminium": ["Alu", "Aluminum"],
    "Adjustable": ["Adj."],
    "Unscented": ["No Scent"],
    "Lavender": ["Lav."],
    "sheets": ["sht", "shts"],
}

UNIT_VARIANTS: dict[str, list[str]] = {
    "each": ["EA", "ea", "pcs", "PC", "Nos", "unit"],
    "pack": ["PK", "pack", "pkt", "Pkt"],
    "box": ["BX", "box", "Box", "bx"],
    "roll": ["RL", "roll", "Roll"],
    "carton": ["CTN", "ctn", "carton"],
    "bundle": ["BDL", "bundle"],
    "bag": ["BAG", "bag"],
    "ream": ["RM", "ream", "Ream"],
    "bottle": ["BTL", "btl", "bottle"],
    "pad": ["PAD", "pad"],
    "pair": ["PR", "pair", "prs"],
    "jar": ["JAR", "jar"],
    "metre": ["M", "mtr", "m"],
    "length": ["LEN", "length", "pc"],
}


@dataclass(frozen=True)
class GeneratorConfig:
    documents: int = 300
    min_lines: int = 3
    max_lines: int = 14
    long_rate: float = 0.1  # share of long documents that run onto a second page
    long_max_lines: int = 45
    unmatched_rate: float = 0.08  # share of lines with no catalog match
    dev_every: int = 3  # one document triple in three goes to the dev split


def money(value: float | Decimal) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 5 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(["swap", "drop", "double"])
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if kind == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def _pack_variant(package: str, pack: int, rng: random.Random) -> str:
    short = {"Pack": "Pk", "Box": "Bx", "Roll": "Rl", "Carton": "Ctn", "Bag": "Bag"}.get(
        package, package
    )
    return rng.choice(
        [
            f"{package} of {pack}",
            f"{pack}/{short.lower()}",
            f"{short}{pack}",
            f"({pack} pcs)",
            f"x{pack}",
            f"{pack} per {package.lower()}",
            f"{pack}s",
        ]
    )


def noisy_description(variant: Variant, rng: random.Random) -> str:
    """Write a catalog product the way a busy supplier might."""
    pt = PRODUCT_TYPES[variant.type_index]
    values = list(variant.values)
    if len(values) > 1 and rng.random() < 0.35:
        rng.shuffle(values)
    words: list[str] = []
    if rng.random() > 0.4:
        words.append(variant.brand)
    words.extend(pt.product.split())
    for value in values:
        words.extend(value.split())

    out = []
    for word in words:
        options = ABBREVIATIONS.get(word)
        if options and rng.random() < 0.5:
            word = rng.choice(options)
        out.append(word)

    if rng.random() < 0.25:
        candidates = [i for i, w in enumerate(out) if len(w) >= 5 and w.isalpha()]
        if candidates:
            i = rng.choice(candidates)
            out[i] = _typo(out[i], rng)

    text = " ".join(out)
    if variant.pack > 1:
        text = f"{text} {_pack_variant(pt.package, variant.pack, rng)}"
    roll = rng.random()
    if roll < 0.3:
        text = text.upper()
    elif roll < 0.4:
        text = text.lower()
    if rng.random() < 0.06:
        text = f"{text} {rng.choice(NOTES)}"
    return text


def _printed_code(sku: str | None, rng: random.Random, style: DocumentStyle) -> str | None:
    if style == "clean":
        return sku
    roll = rng.random()
    if sku and roll < 0.45:
        prefix, number = sku.split("-")
        return rng.choice([sku, f"{prefix}{number}", f"{prefix} {number}", sku.lower(), number])
    if roll < 0.75:
        return f"{rng.choice(['V', 'SP', 'IT', 'C'])}-{rng.randrange(1000, 99999)}"
    return None


def _unit(unit: str, rng: random.Random, style: DocumentStyle) -> str:
    if style == "clean":
        return unit
    return rng.choice(UNIT_VARIANTS.get(unit, [unit]))


def _service_line(rng: random.Random, style: DocumentStyle, with_prices: bool) -> LineItem:
    description, unit = rng.choice(SERVICE_LINES)
    qty = float(rng.choice([1, 1, 1, 2, 3]))
    price = money(rng.choice([15, 25, 40, 60, 75, 120]) * rng.uniform(0.9, 1.1))
    if style != "clean" and rng.random() < 0.5:
        description = description.upper()
    return LineItem(
        description=description,
        quantity=qty,
        unit=unit,
        unit_price=price if with_prices else None,
        amount=money(Decimal(str(price)) * Decimal(str(qty))) if with_prices else None,
        code=None,
        catalog_sku=None,
    )


def _product_line(
    item: CatalogItem | None,
    variant: Variant,
    rng: random.Random,
    style: DocumentStyle,
    with_prices: bool,
) -> LineItem:
    pt = PRODUCT_TYPES[variant.type_index]
    if item is None:  # a near-miss product the buyer doesn't stock
        item = make_item(variant, sku="", rng=rng)
    description = (
        item_name(pt, variant.brand, variant.values, variant.pack)
        if style == "clean"
        else noisy_description(variant, rng)
    )
    qty = float(rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 20, 24, 50]))
    unit_price = money(item.price * rng.uniform(0.92, 1.12))
    return LineItem(
        description=description,
        quantity=qty,
        unit=_unit(item.unit, rng, style),
        unit_price=unit_price if with_prices else None,
        amount=money(Decimal(str(unit_price)) * Decimal(str(qty))) if with_prices else None,
        code=_printed_code(item.sku or None, rng, style),
        catalog_sku=item.sku or None,
    )


def generate_documents(
    catalog: list[CatalogItem],
    seed: int = 7,
    config: GeneratorConfig | None = None,
) -> list[Document]:
    """Generate documents over ``catalog`` (as made by ``generate_catalog`` with ``seed``)."""
    config = config or GeneratorConfig()
    stocked, not_stocked = split_variants(len(catalog), seed)
    by_variant = dict(zip(stocked, catalog, strict=True))
    styles: list[DocumentStyle] = ["clean", "noisy", "scan"]
    start = dt.date(2026, 1, 5)
    documents = []
    for i in range(config.documents):
        rng = random.Random(seed * 1_000_003 + i)
        style = styles[i % 3]
        kind = "invoice" if rng.random() < 0.7 else "purchase_request"
        with_prices = kind == "invoice" or rng.random() < 0.5
        currency, tax_rate = rng.choice(CURRENCIES)
        if rng.random() < config.long_rate:
            n_lines = rng.randint(config.max_lines + 1, config.long_max_lines)
        else:
            n_lines = rng.randint(config.min_lines, config.max_lines)

        # Documents tend to stay within one or two categories, like real orders do.
        categories = rng.sample(sorted({pt.category for pt in PRODUCT_TYPES}), 2)
        pool = [v for v in stocked if PRODUCT_TYPES[v.type_index].category in categories]
        lines: list[LineItem] = []
        used: set[Variant] = set()
        for _ in range(n_lines):
            if rng.random() < config.unmatched_rate:
                if rng.random() < 0.5:
                    line = _service_line(rng, style, with_prices)
                else:
                    near = [
                        v for v in not_stocked if PRODUCT_TYPES[v.type_index].category in categories
                    ]
                    line = _product_line(None, rng.choice(near), rng, style, with_prices)
                lines.append(line)
                continue
            variant = rng.choice(pool)
            while variant in used:
                variant = rng.choice(pool)
            used.add(variant)
            lines.append(_product_line(by_variant[variant], variant, rng, style, with_prices))

        subtotal = tax = total = None
        if with_prices:
            subtotal = money(sum(Decimal(str(line.amount)) for line in lines))
            tax = money(Decimal(str(subtotal)) * Decimal(str(tax_rate)))
            total = money(Decimal(str(subtotal)) + Decimal(str(tax)))

        date = start + dt.timedelta(days=rng.randrange(0, 330))
        buyer = rng.choice(BUYERS)
        if kind == "invoice":
            seller: Party | None = rng.choice(SELLERS)
            number = f"INV-{date.year}-{rng.randrange(1000, 99999):05d}"
        else:
            seller = None
            dept = rng.choice(REQUESTERS)
            buyer = Party(buyer.name, [f"Requested by: {dept}", *buyer.address])
            number = f"PR-{rng.randrange(100, 9999):04d}"

        documents.append(
            Document(
                doc_id=f"doc-{i + 1:04d}",
                kind=kind,
                style=style,
                # Styles rotate every document, so split by triples to keep each split balanced.
                split="dev" if (i // 3) % config.dev_every == 0 else "test",
                number=number,
                date=date.isoformat(),
                currency=currency,
                buyer=buyer,
                seller=seller,
                lines=lines,
                subtotal=subtotal,
                tax_rate=tax_rate if with_prices else None,
                tax=tax,
                total=total,
            )
        )
    return documents
