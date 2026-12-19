from __future__ import annotations

import pytest

from docmatch.models import CatalogItem, LineItem
from docmatch.normalise import (
    Normaliser,
    SkuIndex,
    Vocabulary,
    clean_text,
    normalise_unit,
    repair_numbers,
)
from docmatch.synthetic.catalog import generate_catalog

CATALOG = generate_catalog(2000, seed=7)


@pytest.fixture(scope="module")
def normaliser() -> Normaliser:
    return Normaliser(CATALOG)


def line(
    q: float = 1, p: float | None = None, a: float | None = None, unit: str = "EA", **kw: str
) -> LineItem:
    return LineItem(
        description=kw.get("description", "x"),
        quantity=q,
        unit=unit,
        unit_price=p,
        amount=a,
        code=kw.get("code"),
    )


def test_clean_text_folds_arabic_digits_marks_and_spelling() -> None:
    assert clean_text("\u200f٥٠  عُلبة ١٫٥") == "50 علبه 1.5"
    assert clean_text("أزرق") == clean_text("ازرق")


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("EA", "each"),
        ("Nos", "each"),
        ("pes", "each"),  # OCR for pcs
        ("Pkt.", "pack"),
        ("CTN", "carton"),
        ("علبة", "box"),
        ("كرتونة", "carton"),
        ("قطعة", "each"),
        ("Now", None),
        ("", None),
    ],
)
def test_units(text: str, unit: str | None) -> None:
    assert normalise_unit(text) == unit


@pytest.mark.parametrize(
    ("read", "repaired"),
    [
        ((24.09, 2.0, 48.0), (24, 2.0, 48.0)),  # a trailing zero misread
        ((0, 2.0, 10.0), (5, 2.0, 10.0)),  # the digit was lost altogether
        ((8, 65.89, 27.12), (8, 65.89, 527.12)),  # a lost leading digit
        ((5, 3.35, 16.75), (5, 3.35, 16.75)),
        ((5, None, 16.75), (5, 3.35, 16.75)),
        ((5, 3.35, None), (5, 3.35, 16.75)),
    ],
)
def test_numbers_are_repaired(
    read: tuple[float, float | None, float | None], repaired: tuple[float, float, float]
) -> None:
    q, p, a, repairs = repair_numbers(line(*read))
    assert (q, p, a) == pytest.approx(repaired)
    assert bool(repairs) == (read != repaired)


@pytest.mark.parametrize(
    "read",
    [
        (1, 10.97, 4.85),  # two values are wrong; nothing explains it
        (3588, 5.0, 17.9),
        (5, 10.0, 40.0),  # a discount, not a misread 50.00
        (3, 2.0, 8.0),  # 4 x 2.00, or 3 x 2.00 = 6.00: either could be the slip
        (6.6, None, None),  # nothing to check against
        (0, None, 10.0),
        (2, 0.0, 0.0),
    ],
)
def test_unclear_numbers_are_left_alone(read: tuple[float, float | None, float | None]) -> None:
    assert repair_numbers(line(*read)) == (*read, [])


def sku_item(sku: str) -> CatalogItem:
    return CatalogItem(sku, "Pen", "", "", "", {}, "each", 1, 1.0)


def test_sku_formats() -> None:
    index = SkuIndex([sku_item("OFS-59200"), sku_item("PLB-71251")])
    for code in ("OFS-59200", "OFS59200", "ofs 59200", "59200", "OFS-S92OO", "0FS-59200"):
        assert index.find(code) == "OFS-59200", code
    assert index.find("PL8-71251") == "PLB-71251"
    for code in (None, "", "TESKEL", "SP-59200", "OFS-59201", "V-5920"):
        assert index.find(code) is None, code


def test_a_number_shared_by_two_skus_identifies_neither() -> None:
    index = SkuIndex([sku_item("OFS-59200"), sku_item("PLB-59200")])
    assert index.find("59200") is None
    assert index.find("plb59200") == "PLB-59200"


@pytest.mark.parametrize(
    ("text", "words", "pack"),
    [
        ("GEL PEN 0.5 MM GRN PK12", "gel pen 0.5 mm green", 12),
        ("ZANTOR USB-C CBL TO USB-A 1 M WHT", "zantor usb c cable to usb a 1 m white", 1),
        ("Trash Bgs 30 L Blue 20 per roll - as per quote", "trash bags 30 l blue", 20),
        ("Mirabo PTFE Tape 12 mm10m", "mirabo ptfe tape 12 mm 10 m", 1),
        ("LED BULB E27 S W 3000K (10 PCS)", "led bulb e27 5 w 3000k", 10),
        ("Mirabo LED Bulb £14 4000K 15 W", "mirabo led bulb e14 4000k 15 w", 1),
        ("lumaro led bulb gul0 3000k 5 w", "lumaro led bulb gu10 3000k 5 w", 1),
        ("Elcetrical Cable Red 6 mm2 R1100", "electrical cable red 6 mm2", 100),
        ("Sticky Notes 76 x 76 mm x6", "sticky notes 76 x 76 mm", 6),
        ("LED Bulb 9 W E14 x10 - as per quote", "led bulb 9 w e14", 10),
        ("Sticky Notes 76 x 76", "sticky notes 76 x 76", 1),
        ("Staples 24/6 (1000 pcs)", "staples 24/6", 1000),
        ("Cable - 5 m - black", "cable 5 m black", 1),
        ("Gel Pen Blue (new model)", "gel pen blue", 1),
        ("Staples 24/6 (1,000 pcs)", "staples 24/6", 1000),
        ("Ball Valve ½ in", "ball valve 1/2 in", 1),
        ("White Board Marker H/D", "whiteboard marker heavy duty", 1),
    ],
)
def test_descriptions(normaliser: Normaliser, text: str, words: str, pack: int) -> None:
    assert normaliser.vocabulary.normalise(text) == (words, pack)


@pytest.mark.parametrize("word", ["mixed", "lan", "bl", "delivery", "installation", "urgent"])
def test_unclear_words_are_left_alone(normaliser: Normaliser, word: str) -> None:
    assert normaliser.vocabulary.resolve(word) == word


def test_catalog_names_are_unchanged(normaliser: Normaliser) -> None:
    for item in CATALOG:
        words, pack = normaliser.vocabulary.normalise(item.name)
        assert words.split() == Vocabulary.tokens(item.name)
        assert pack == item.pack_size, item.name


@pytest.mark.parametrize(
    ("text", "words", "pack"),
    [
        ("قلم جاف أزرق ٠٫٧ مم عبوة ١٢", "ballpoint pen blue 0.7 mm", 12),
        ("كابل HDMI ٢ متر", "cable hdmi 2 m", 1),
        ("Orvane أكياس قمامة سوداء 60 لتر (رول 20)", "orvane garbage bags black 60 l", 20),
        ("لمبة ليد 9وات E27", "led bulb 9 w e27", 1),
        ("القفازات نيتريل", "gloves nitrile", 1),
        ("خدمة توصيل", "خدمه توصيل", 1),  # unknown words are kept
    ],
)
def test_arabic_and_mixed_text(normaliser: Normaliser, text: str, words: str, pack: int) -> None:
    assert normaliser.vocabulary.normalise(text) == (words, pack)


def test_line_keeps_the_original_and_reports_changes(normaliser: Normaliser) -> None:
    item = CATALOG[0]
    read = line(24.09, 2.0, 48.0, "pkt", description=item.name, code=item.sku.lower())
    out = normaliser.line(read)
    assert out.original is read and read.quantity == 24.09
    assert (out.quantity, out.unit, out.sku) == (24, "pack", item.sku)
    assert out.repairs == ["quantity 24.09 -> 24"]
    assert out.doubts == []


def test_values_that_cannot_be_repaired_are_doubted(normaliser: Normaliser) -> None:
    assert normaliser.line(line(12.6)).doubts == ["quantity 12.6 for unit 'EA'"]
    assert normaliser.line(line(2.5, unit="mtr")).doubts == []
    assert normaliser.line(line(1, unit="Now")).doubts == ["unknown unit 'Now'"]
