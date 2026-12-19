from __future__ import annotations

import pytest

from docmatch.models import LineItem
from docmatch.normalise import Normaliser
from docmatch.retrieve import Candidate, CatalogIndex, index_words
from docmatch.synthetic.catalog import generate_catalog

CATALOG = generate_catalog(2000, seed=7)


@pytest.fixture(scope="module")
def index() -> CatalogIndex:
    return CatalogIndex(CATALOG)


@pytest.fixture(scope="module")
def normaliser() -> Normaliser:
    return Normaliser(CATALOG)


def search(
    index: CatalogIndex, normaliser: Normaliser, text: str, code: str | None = None, k: int = 20
) -> list[Candidate]:
    return index.search(normaliser.line(LineItem(text, 1, "EA", code=code)), k)


def test_measurements_are_one_word() -> None:
    assert index_words("hdmi cable 2.1 5 m") == ["hdmi", "cable", "2.1", "5m"]
    assert index_words("ball valve 1/2 in pvc") == ["ball", "valve", "1/2in", "pvc"]


def test_every_catalog_name_finds_its_own_item(index: CatalogIndex, normaliser: Normaliser) -> None:
    for item in CATALOG[::20]:
        assert search(index, normaliser, item.name, k=1)[0].item is item


def test_typos_and_word_order(index: CatalogIndex, normaliser: Normaliser) -> None:
    item = next(i for i in CATALOG if i.product == "Ball Valve" and "Brass" in i.name)
    size = item.attributes["size"]
    found = search(index, normaliser, f"BRASS {size} BALL VLAVE {item.brand}", k=1)
    assert found[0].item is item


def test_pack_size_separates_near_duplicates(index: CatalogIndex, normaliser: Normaliser) -> None:
    by_rest: dict[tuple[str, str, str], list] = {}
    for item in CATALOG:
        by_rest.setdefault((item.brand, item.product, str(item.attributes)), []).append(item)
    twins = next(v for v in by_rest.values() if len(v) > 1 and all(i.pack_size > 1 for i in v))
    for item in twins:
        base = item.name.rsplit(",", 1)[0]
        assert search(index, normaliser, f"{base} x{item.pack_size}", k=1)[0].item is item


def test_a_printed_sku_goes_first_once(index: CatalogIndex, normaliser: Normaliser) -> None:
    item, other = CATALOG[0], CATALOG[500]
    found = search(index, normaliser, other.name, code=item.sku.lower(), k=5)
    assert found[0].item is item and found[0].by_sku
    assert found[1].item is other and not found[1].by_sku
    assert len(found) == 5 and len({c.item.sku for c in found}) == 5


def test_text_with_no_known_word_still_returns_candidates(
    index: CatalogIndex, normaliser: Normaliser
) -> None:
    for text in ("zzzz", "!!!", "خدمة توصيل"):
        found = search(index, normaliser, text, k=3)
        assert len(found) == 3
        assert all(c.score < 0.5 for c in found)


def test_empty_catalog_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        CatalogIndex([])
