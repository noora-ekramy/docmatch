from collections import Counter
from decimal import Decimal

import pytest

from docmatch.synthetic.catalog import generate_catalog
from docmatch.synthetic.documents import GeneratorConfig, generate_documents, noisy_description


@pytest.fixture(scope="module")
def catalog():
    return generate_catalog(2000, seed=7)


@pytest.fixture(scope="module")
def documents(catalog):
    return generate_documents(catalog, seed=7)


def _d(value: float | None) -> Decimal:
    assert value is not None
    return Decimal(str(value))


def test_reproducible(catalog, documents) -> None:
    assert generate_documents(catalog, seed=7) == documents


def test_styles_kinds_and_splits(documents) -> None:
    assert Counter(d.style for d in documents) == {"clean": 100, "noisy": 100, "scan": 100}
    per_style_dev = Counter(d.style for d in documents if d.split == "dev")
    assert len(set(per_style_dev.values())) == 1  # each style is equally present in dev
    assert {d.kind for d in documents} == {"invoice", "purchase_request"}
    assert all(d.seller is not None for d in documents if d.kind == "invoice")


def test_arithmetic_adds_up(documents) -> None:
    for doc in documents:
        if doc.total is None:
            assert all(line.amount is None for line in doc.lines)
            continue
        for line in doc.lines:
            expected = (_d(line.unit_price) * _d(line.quantity)).quantize(Decimal("0.01"))
            assert _d(line.amount) == expected
        assert _d(doc.subtotal) == sum(_d(line.amount) for line in doc.lines)
        assert _d(doc.total) == _d(doc.subtotal) + _d(doc.tax)


def test_ground_truth_points_into_the_catalog(catalog, documents) -> None:
    skus = {item.sku for item in catalog}
    lines = [line for doc in documents for line in doc.lines]
    assert all(line.catalog_sku in skus for line in lines if line.catalog_sku)
    share = sum(line.catalog_sku is None for line in lines) / len(lines)
    assert 0.05 < share < 0.11


def test_clean_documents_print_the_catalog_name_and_sku(catalog, documents) -> None:
    names = {item.sku: item.name for item in catalog}
    all_names = set(names.values())
    for doc in documents:
        if doc.style != "clean":
            continue
        for line in doc.lines:
            if line.catalog_sku:
                assert line.description == names[line.catalog_sku]
                assert line.code == line.catalog_sku
            else:
                # Near misses look like catalog items but are not in the catalog.
                assert line.description not in all_names


def test_noisy_documents_rarely_print_the_exact_name(catalog, documents) -> None:
    names = {item.sku: item.name for item in catalog}
    noisy = [
        line for doc in documents if doc.style != "clean" for line in doc.lines if line.catalog_sku
    ]
    exact = sum(line.description == names[line.catalog_sku] for line in noisy)
    assert exact / len(noisy) < 0.1


def test_lines_in_a_document_are_distinct_products(documents) -> None:
    for doc in documents:
        skus = [line.catalog_sku for line in doc.lines if line.catalog_sku]
        assert len(skus) == len(set(skus))


def test_long_documents_exist(documents) -> None:
    assert max(len(doc.lines) for doc in documents) > GeneratorConfig().max_lines


def test_noisy_description_keeps_the_pack_size() -> None:
    import random

    from docmatch.synthetic.catalog import Variant

    rng = random.Random(0)
    variant = Variant(0, "Orvane", ("Blue", "0.7 mm"), 12)
    for _ in range(50):
        assert "12" in noisy_description(variant, rng)
