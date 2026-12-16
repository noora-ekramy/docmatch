import pytest

from docmatch.synthetic.catalog import PRODUCT_TYPES, all_variants, generate_catalog


@pytest.fixture(scope="module")
def catalog():
    return generate_catalog(2000, seed=7)


def test_size_and_uniqueness(catalog) -> None:
    assert len(catalog) == 2000
    assert len({item.sku for item in catalog}) == 2000
    assert len({item.name for item in catalog}) == 2000


def test_same_seed_same_catalog(catalog) -> None:
    assert generate_catalog(2000, seed=7) == catalog
    assert generate_catalog(2000, seed=8) != catalog


def test_items_are_consistent(catalog) -> None:
    prefixes = {pt.product: pt.prefix for pt in PRODUCT_TYPES}
    for item in catalog:
        assert item.price > 0
        assert item.sku.startswith(prefixes[item.product] + "-")
        assert item.name.startswith(f"{item.brand} {item.product}")
        assert all(value in item.name for value in item.attributes.values())
        if item.pack_size > 1:
            assert item.name.endswith(f" of {item.pack_size}")


def test_catalog_has_near_duplicates(catalog) -> None:
    # Matching is hard because many items differ in a single attribute.
    groups = {(item.brand, item.product) for item in catalog}
    assert len(catalog) / len(groups) > 3  # over three items per brand and product


def test_too_large_a_catalog_is_rejected() -> None:
    with pytest.raises(ValueError, match="larger than"):
        generate_catalog(len(all_variants()) + 1)
