from __future__ import annotations

import pytest

from docmatch.decide import Matcher
from docmatch.models import CatalogItem, LineItem


def item(sku: str, name: str, pack: int = 1) -> CatalogItem:
    brand = name.split()[0]
    full = f"{name}, Pack of {pack}" if pack > 1 else name
    return CatalogItem(sku, full, "", brand, "", {}, "pack" if pack > 1 else "each", pack, 1.0)


CATALOG = [
    item("OFS-10001", "Orvane Gel Pen Blue 0.5 mm"),
    item("OFS-10002", "Orvane Gel Pen Blue 0.5 mm", 12),
    item("OFS-10003", "Teskel Gel Pen Blue 0.5 mm"),
    item("OFS-10004", "Orvane Gel Pen Red 0.5 mm"),
    item("ITA-20001", "Brevik Wireless Mouse Grey"),
    item("PLB-30001", "Zantor Ball Valve Brass 1 in"),
]


@pytest.fixture(scope="module")
def matcher() -> Matcher:
    return Matcher(CATALOG)


def line(text: str, code: str | None = None, q: float = 2, unit: str = "EA", **kw) -> LineItem:
    return LineItem(text, q, unit, code=code, **kw)


@pytest.mark.parametrize(
    ("read", "sku", "basis"),
    [
        (line("ORVANE GEL PEN 0.5 MM BLU"), "OFS-10001", "words"),
        (line("Orvane Gel Pen Blue 0.5 mm x12"), "OFS-10002", "words"),
        (line("Orvane Gel Pen Blue 0.5 mm", "ofs10001"), "OFS-10001", "code_and_words"),
        (line("Gel Pen Blue 0.5 mm", "OFS-10003"), "OFS-10003", "code"),  # the code says which
        (line("Brevik Mouse Wireless Grey", "V-777"), "ITA-20001", "words"),
    ],
)
def test_approved(matcher: Matcher, read: LineItem, sku: str, basis: str) -> None:
    decision = matcher.line(read)
    assert decision.approved and decision.reasons == []
    assert (decision.item.sku, decision.basis) == (sku, basis)


@pytest.mark.parametrize(
    ("read", "basis", "reason"),
    [
        (line("Gel Pen Blue 0.5 mm"), "tied", "which brand: Orvane, Teskel"),
        (line("Orvane Gel Pen Green 0.5 mm"), "partial", '"green"'),
        (line("Orvane Gel Pen Red 0.5 mm x12"), "partial", "pack size is 12"),
        (line("Zantor Ball Valve Brass"), "partial", '"1in"'),
        (line("Installation labour"), "nothing_similar", "may be a service"),
        # a code copied from the line above
        (line("Orvane Gel Pen Red 0.5 mm", "ITA-20001"), "code_conflict", "The code is for Brevik"),
        (line("Installation labour", "ITA-20001"), "code_conflict", "The code is for Brevik"),
        (line("Orvane Gel Pen Blue 0.5 mm", "OFS-10002"), "code_conflict", "pack size is 1"),
        (line("Brevik Wireless Mouse Grey", q=6.6), "numbers", "quantity 6.6"),
        (line("Brevik Wireless Mouse Grey", unit="Now"), "numbers", "unknown unit"),
        (
            line("Brevik Wireless Mouse Grey", unit_price=10.0, amount=14.0),
            "numbers",
            "2 x 10.00 is not 14.00",
        ),
    ],
)
def test_sent_to_review_with_a_reason(
    matcher: Matcher, read: LineItem, basis: str, reason: str
) -> None:
    decision = matcher.line(read)
    assert not decision.approved
    assert decision.basis == basis
    assert reason in " ".join(decision.reasons)
    assert decision.candidates


def test_a_repaired_number_can_be_approved(matcher: Matcher) -> None:
    decision = matcher.line(line("Brevik Wireless Mouse Grey", q=2.09, unit_price=5.0, amount=10.0))
    assert decision.approved and decision.line.quantity == 2
    assert decision.line.repairs == ["quantity 2.09 -> 2"]


def test_a_line_already_in_standard_form_gets_the_same_decision(matcher: Matcher) -> None:
    read = line("ORVANE GEL PEN 0.5 MM BLU")
    decision = matcher.decide(matcher.normaliser.line(read))
    assert (decision.approved, decision.item) == (True, matcher.line(read).item)
