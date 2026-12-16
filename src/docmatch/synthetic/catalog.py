"""A fake product catalog for a facilities and office-supplies buyer.

Every brand, product and SKU here is invented. Items are built from product types with
attributes (colour, size, pack size and so on) and fictional brands, so the catalog has
the near-duplicates that make matching hard in practice: the same pen in three colours,
the same cable in four lengths, the same gloves from two brands.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from docmatch.models import CatalogItem

BRANDS = [
    "Orvane",
    "Teskel",
    "Mirabo",
    "Plenix",
    "Durovan",
    "Kalvio",
    "Strenna",
    "Lumaro",
    "Brevik",
    "Zantor",
]


@dataclass(frozen=True)
class ProductType:
    category: str
    prefix: str
    product: str
    attributes: tuple[tuple[str, tuple[str, ...]], ...]
    packs: tuple[int, ...]
    package: str  # what a multi-unit item comes in: Pack, Box, Roll, Carton
    single_unit: str  # unit for pack size 1
    base_price: float


def _t(
    category: str,
    prefix: str,
    product: str,
    attributes: dict[str, list[str]],
    packs: list[int],
    package: str,
    single_unit: str,
    base_price: float,
) -> ProductType:
    return ProductType(
        category,
        prefix,
        product,
        tuple((k, tuple(v)) for k, v in attributes.items()),
        tuple(packs),
        package,
        single_unit,
        base_price,
    )


OFFICE, CLEANING, ELECTRICAL = "Office supplies", "Cleaning", "Electrical"
PLUMBING, IT, SAFETY, PANTRY = "Plumbing", "IT accessories", "Safety", "Pantry"

# fmt: off
PRODUCT_TYPES: list[ProductType] = [
    # Office supplies
    _t(OFFICE, "OFS", "Ballpoint Pen", {"colour": ["Blue", "Black", "Red"], "tip": ["0.5 mm", "0.7 mm", "1.0 mm"]}, [10, 12, 50], "Pack", "each", 0.35),
    _t(OFFICE, "OFS", "Gel Pen", {"colour": ["Blue", "Black", "Red", "Green"], "tip": ["0.5 mm", "0.7 mm"]}, [1, 12], "Pack", "each", 0.9),
    _t(OFFICE, "OFS", "Permanent Marker", {"colour": ["Black", "Blue", "Red", "Green"], "tip": ["Fine", "Chisel"]}, [1, 4, 12], "Pack", "each", 1.2),
    _t(OFFICE, "OFS", "Whiteboard Marker", {"colour": ["Black", "Blue", "Red", "Assorted"], "tip": ["Bullet", "Chisel"]}, [4, 12], "Pack", "each", 1.1),
    _t(OFFICE, "OFS", "Copy Paper", {"size": ["A4", "A3", "Letter"], "weight": ["75 gsm", "80 gsm"]}, [1, 5], "Box", "ream", 4.5),
    _t(OFFICE, "OFS", "Sticky Notes", {"size": ["76 x 76 mm", "76 x 127 mm", "38 x 51 mm"], "colour": ["Yellow", "Assorted"]}, [6, 12], "Pack", "pad", 0.8),
    _t(OFFICE, "OFS", "Stapler", {"type": ["Mini", "Standard", "Heavy Duty"], "capacity": ["20 sheets", "40 sheets", "100 sheets"]}, [1], "Box", "each", 6.0),
    _t(OFFICE, "OFS", "Staples", {"size": ["24/6", "26/6", "23/10"]}, [1000, 5000], "Box", "each", 0.002),
    _t(OFFICE, "OFS", "Lever Arch File", {"width": ["50 mm", "75 mm"], "colour": ["Black", "Blue", "Red", "Grey"]}, [1, 10], "Box", "each", 2.4),
    _t(OFFICE, "OFS", "Clear Sleeve", {"size": ["A4", "A5"], "finish": ["Glossy", "Matt"]}, [50, 100], "Pack", "each", 0.06),
    # Cleaning
    _t(CLEANING, "CLN", "Liquid Hand Soap", {"scent": ["Lemon", "Lavender", "Unscented"], "volume": ["500 ml", "1 L", "5 L"]}, [1, 6], "Carton", "bottle", 3.0),
    _t(CLEANING, "CLN", "Disinfectant", {"scent": ["Pine", "Citrus", "Original"], "volume": ["1 L", "5 L"]}, [1, 4], "Carton", "bottle", 4.0),
    _t(CLEANING, "CLN", "Garbage Bags", {"size": ["30 L", "60 L", "120 L"], "colour": ["Black", "Blue", "Clear"]}, [20, 50], "Roll", "each", 0.12),
    _t(CLEANING, "CLN", "Paper Towel Roll", {"ply": ["1 ply", "2 ply"], "sheets": ["150 sheets", "300 sheets"]}, [6, 12], "Pack", "roll", 1.3),
    _t(CLEANING, "CLN", "Microfibre Cloth", {"colour": ["Blue", "Green", "Red", "Yellow"], "size": ["30 x 30 cm", "40 x 40 cm"]}, [5, 10], "Pack", "each", 0.9),
    _t(CLEANING, "CLN", "Glass Cleaner", {"volume": ["500 ml", "750 ml", "5 L"]}, [1, 12], "Carton", "bottle", 2.5),
    _t(CLEANING, "CLN", "Toilet Tissue", {"ply": ["2 ply", "3 ply"]}, [10, 24, 48], "Pack", "roll", 0.45),
    _t(CLEANING, "CLN", "Flat Mop Refill", {"material": ["Microfibre", "Cotton"], "length": ["40 cm", "60 cm"]}, [1, 5], "Pack", "each", 5.5),
    # Electrical
    _t(ELECTRICAL, "ELE", "LED Bulb", {"power": ["5 W", "9 W", "12 W", "15 W"], "base": ["E27", "E14", "GU10"], "colour": ["3000K", "4000K", "6500K"]}, [1, 10], "Box", "each", 2.2),
    _t(ELECTRICAL, "ELE", "Extension Cord", {"outlets": ["3 way", "4 way", "6 way"], "length": ["1.5 m", "3 m", "5 m"]}, [1], "Box", "each", 8.0),
    _t(ELECTRICAL, "ELE", "Electrical Cable", {"size": ["1.5 mm2", "2.5 mm2", "4 mm2", "6 mm2"], "colour": ["Red", "Black", "Yellow/Green"]}, [100], "Roll", "metre", 0.55),
    _t(ELECTRICAL, "ELE", "Circuit Breaker", {"rating": ["10 A", "16 A", "20 A", "32 A"], "poles": ["1 pole", "2 pole", "3 pole"]}, [1], "Box", "each", 7.5),
    _t(ELECTRICAL, "ELE", "Cable Tie", {"length": ["100 mm", "200 mm", "300 mm"], "colour": ["Black", "White"]}, [100], "Pack", "each", 0.02),
    _t(ELECTRICAL, "ELE", "Alkaline Battery", {"size": ["AA", "AAA", "C", "D", "9V"]}, [2, 4, 8, 24], "Pack", "each", 0.6),
    _t(ELECTRICAL, "ELE", "Socket Outlet", {"type": ["Single", "Twin", "Twin with USB"], "colour": ["White", "Black"]}, [1], "Box", "each", 4.0),
    # Plumbing
    _t(PLUMBING, "PLB", "PVC Pipe", {"diameter": ["20 mm", "25 mm", "32 mm", "50 mm", "110 mm"], "length": ["3 m", "6 m"]}, [1], "Bundle", "length", 3.5),
    _t(PLUMBING, "PLB", "PVC Elbow", {"diameter": ["20 mm", "25 mm", "32 mm", "50 mm"], "angle": ["45 deg", "90 deg"]}, [1, 10], "Bag", "each", 0.4),
    _t(PLUMBING, "PLB", "Ball Valve", {"size": ["1/2 in", "3/4 in", "1 in"], "material": ["Brass", "PVC"]}, [1], "Box", "each", 6.0),
    _t(PLUMBING, "PLB", "PTFE Tape", {"width": ["12 mm", "19 mm"], "length": ["10 m", "15 m"]}, [1, 10], "Pack", "roll", 0.5),
    _t(PLUMBING, "PLB", "Flexible Hose", {"length": ["30 cm", "40 cm", "50 cm"], "connection": ["1/2 in", "3/8 in"]}, [1], "Bag", "each", 3.2),
    # IT accessories
    _t(IT, "ITA", "USB-C Cable", {"to": ["to USB-A", "to USB-C"], "length": ["1 m", "2 m"], "colour": ["Black", "White"]}, [1], "Box", "each", 4.0),
    _t(IT, "ITA", "HDMI Cable", {"version": ["2.0", "2.1"], "length": ["1 m", "2 m", "3 m", "5 m"]}, [1], "Box", "each", 5.0),
    _t(IT, "ITA", "Wireless Mouse", {"colour": ["Black", "Grey", "White"], "type": ["Standard", "Silent"]}, [1], "Box", "each", 9.0),
    _t(IT, "ITA", "Keyboard", {"layout": ["US English", "Arabic/English"], "connection": ["USB", "Wireless"]}, [1], "Box", "each", 14.0),
    _t(IT, "ITA", "Network Cable Cat6", {"length": ["1 m", "2 m", "3 m", "5 m", "10 m"], "colour": ["Blue", "Grey", "Yellow"]}, [1], "Box", "each", 1.8),
    _t(IT, "ITA", "USB Flash Drive", {"capacity": ["16 GB", "32 GB", "64 GB", "128 GB"]}, [1], "Box", "each", 5.5),
    _t(IT, "ITA", "Laptop Stand", {"material": ["Aluminium", "Plastic"], "type": ["Fixed", "Adjustable"]}, [1], "Box", "each", 18.0),
    # Safety
    _t(SAFETY, "PPE", "Nitrile Gloves", {"size": ["S", "M", "L", "XL"], "colour": ["Blue", "Black"]}, [100], "Box", "each", 0.07),
    _t(SAFETY, "PPE", "Safety Helmet", {"colour": ["White", "Yellow", "Blue", "Red"]}, [1], "Box", "each", 6.5),
    _t(SAFETY, "PPE", "Safety Goggles", {"lens": ["Clear", "Tinted"], "type": ["Standard", "Anti-fog"]}, [1, 10], "Box", "each", 3.0),
    _t(SAFETY, "PPE", "Hi-Vis Vest", {"size": ["M", "L", "XL", "XXL"], "colour": ["Yellow", "Orange"]}, [1, 10], "Pack", "each", 2.5),
    _t(SAFETY, "PPE", "Ear Plugs", {"type": ["Foam", "Corded"]}, [50, 200], "Box", "pair", 0.15),
    _t(SAFETY, "PPE", "Face Mask", {"type": ["3-ply", "FFP2"]}, [20, 50], "Box", "each", 0.2),
    _t(SAFETY, "PPE", "Safety Boots", {"size": ["40", "41", "42", "43", "44", "45"], "type": ["Steel toe", "Composite toe"]}, [1], "Box", "pair", 28.0),
    # Pantry
    _t(PANTRY, "KIT", "Paper Cups", {"size": ["7 oz", "12 oz"], "type": ["Single wall", "Double wall"]}, [50, 100], "Pack", "each", 0.05),
    _t(PANTRY, "KIT", "Bottled Water", {"volume": ["330 ml", "500 ml", "1.5 L"]}, [12, 24], "Carton", "bottle", 0.25),
    _t(PANTRY, "KIT", "Instant Coffee", {"weight": ["100 g", "200 g"], "type": ["Classic", "Decaf"]}, [1, 6], "Carton", "jar", 4.5),
    _t(PANTRY, "KIT", "Tea Bags", {"type": ["Black", "Green", "Chamomile"]}, [25, 100], "Box", "each", 0.04),
    _t(PANTRY, "KIT", "Sugar Sticks", {"type": ["White", "Brown"]}, [100, 500], "Box", "each", 0.02),
    _t(PANTRY, "KIT", "Wooden Stirrers", {"length": ["14 cm", "19 cm"]}, [500, 1000], "Box", "each", 0.005),
]
# fmt: on


@dataclass(frozen=True)
class Variant:
    """One concrete product: a type, a brand, attribute values and a pack size."""

    type_index: int
    brand: str
    values: tuple[str, ...]
    pack: int


def all_variants() -> list[Variant]:
    variants = []
    for i, pt in enumerate(PRODUCT_TYPES):
        value_lists = [values for _, values in pt.attributes]
        for brand in BRANDS:
            for values in itertools.product(*value_lists):
                for pack in pt.packs:
                    variants.append(Variant(i, brand, values, pack))
    return variants


def pack_phrase(pt: ProductType, pack: int) -> str:
    return f"{pt.package} of {pack}" if pack > 1 else ""


def item_name(pt: ProductType, brand: str, values: tuple[str, ...], pack: int) -> str:
    parts = [brand, pt.product, *values]
    name = " ".join(parts)
    phrase = pack_phrase(pt, pack)
    return f"{name}, {phrase}" if phrase else name


def unit_for(pt: ProductType, pack: int) -> str:
    return pt.package.lower() if pack > 1 else pt.single_unit


def _price(pt: ProductType, variant: Variant, rng: random.Random) -> float:
    # Larger attribute values cost a little more; packs get a small volume discount.
    attr_factor = 1.0
    for (_, values), value in zip(pt.attributes, variant.values, strict=True):
        attr_factor *= 1.0 + 0.15 * values.index(value)
    pack_factor = variant.pack * (0.92 if variant.pack > 1 else 1.0)
    brand_factor = 0.85 + (0.05 * BRANDS.index(variant.brand)) % 0.4
    price = pt.base_price * attr_factor * pack_factor * brand_factor * rng.uniform(0.95, 1.05)
    return max(0.25, round(price * 20) / 20)  # round to 0.05


def split_variants(size: int, seed: int) -> tuple[list[Variant], list[Variant]]:
    """Pick ``size`` variants for the catalog; return (stocked, not stocked)."""
    variants = all_variants()
    if size > len(variants):
        raise ValueError(f"catalog size {size} is larger than the {len(variants)} possible items")
    rng = random.Random(seed)
    order = list(range(len(variants)))
    rng.shuffle(order)
    stocked = sorted(order[:size])
    rest = sorted(order[size:])
    return [variants[i] for i in stocked], [variants[i] for i in rest]


def make_item(variant: Variant, sku: str, rng: random.Random) -> CatalogItem:
    pt = PRODUCT_TYPES[variant.type_index]
    return CatalogItem(
        sku=sku,
        name=item_name(pt, variant.brand, variant.values, variant.pack),
        category=pt.category,
        brand=variant.brand,
        product=pt.product,
        attributes={k: v for (k, _), v in zip(pt.attributes, variant.values, strict=True)},
        unit=unit_for(pt, variant.pack),
        pack_size=variant.pack,
        price=_price(pt, variant, rng),
    )


def generate_catalog(size: int = 2000, seed: int = 7) -> list[CatalogItem]:
    """Return ``size`` catalog items, the same for the same seed."""
    stocked, _ = split_variants(size, seed)
    rng = random.Random(seed + 1)
    numbers = rng.sample(range(10000, 100000), size)
    items = []
    for variant, number in zip(stocked, numbers, strict=True):
        prefix = PRODUCT_TYPES[variant.type_index].prefix
        items.append(make_item(variant, f"{prefix}-{number}", rng))
    return items
