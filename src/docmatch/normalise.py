"""Put extracted lines into a standard form so they can be compared with the catalog.

Extraction copies what is printed; this step interprets it:

- units: ``PK``, ``pkt`` and ``عبوة`` all become ``pack``;
- numbers: a quantity, price or amount that disagrees with the other two is repaired, but
  only when exactly one plausible misreading explains the disagreement;
- codes: ``ofs 59200`` and ``OFS59200`` become one key, looked up among the catalog's SKUs;
- descriptions: abbreviations, small typos and OCR slips are resolved against the words
  the catalog itself uses, pack sizes are pulled out, and Arabic words are translated.

Nothing is overwritten. A :class:`NormalisedLine` keeps the original line beside the
normalised values and lists every repair, so a reviewer can see what was changed and why.
Anything ambiguous is left as it was read: a wrong guess here would be hidden from the
matching and review steps that follow.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from docmatch.models import CatalogItem, Document, LineItem

# Text ------------------------------------------------------------------------------------

_INVISIBLE = re.compile("[\u0640\u064b-\u065f\u0670\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_ARABIC = re.compile("[\u0600-\u06ff]")
_ARABIC_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "٫": ".", "٬": ","})


def clean_text(text: str) -> str:
    """Unicode clean-up: presentation forms, digits, marks and Arabic spelling variants.

    Arabic-Indic digits become 0-9, short vowels, tatweel and direction marks are removed,
    and letters that are often typed interchangeably (``أ``/``ا``, ``ة``/``ه``, ``ى``/``ي``)
    are folded together.
    """
    text = re.sub("(?<=[0-9])(?=[¼½¾])", " ", text)  # 1½ is 1 1/2, not 11/2
    text = unicodedata.normalize("NFKC", text).replace("\u2044", "/")
    text = _INVISIBLE.sub("", text).translate(_ARABIC_FOLD)
    text = "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() and not c.isascii() else c for c in text
    )
    return " ".join(text.split())


# Units -----------------------------------------------------------------------------------

UNITS: dict[str, str] = {
    "each": "each ea pc pcs pce piece pieces no nos unit units قطعه قطع حبه حبات وحده عدد",
    "pack": "pack packs pk pkt pkts packet packets pck عبوه عبوات باكت باكيت",
    "box": "box boxes bx bxs علبه علب صندوق صناديق",
    "roll": "roll rolls rl rls رول رولات لفه لفات",
    "carton": "carton cartons ctn ctns كرتون كرتونه كراتين",
    "bundle": "bundle bundles bdl bdls ربطه حزمه",
    "bag": "bag bags bg كيس اكياس",
    "ream": "ream reams rm رزمه رزم",
    "bottle": "bottle bottles btl btls زجاجه زجاجات قاروره",
    "pad": "pad pads دفتر",
    "pair": "pair pairs pr prs زوج ازواج",
    "jar": "jar jars برطمان",
    "metre": "metre metres meter meters m mtr mtrs متر امتار",
    "length": "length lengths len",
    "hour": "hour hours hr hrs ساعه ساعات",
    "lot": "lot lots",
    "trip": "trip trips",
}
_UNIT_OF = {alias: unit for unit, aliases in UNITS.items() for alias in aliases.split()}

DIVISIBLE_UNITS = {"metre", "hour"}  # 2.5 of these makes sense; 2.5 boxes doesn't


def normalise_unit(text: str) -> str | None:
    """The standard name of a unit, or ``None`` if it isn't a known unit."""
    key = clean_text(text).casefold().strip(" .")
    if key in _UNIT_OF:
        return _UNIT_OF[key]
    # Tesseract reads a small "c" as "e": "pes" for "pcs".
    return _UNIT_OF.get(key.replace("e", "c"))


# Numbers ---------------------------------------------------------------------------------

_CENT = 0.011


# Digits that OCR takes for one another. Other differences are more likely real, such as a
# discount: 5 x 10.00 with an amount of 40.00.
_CONFUSED = {frozenset(pair) for pair in ("06", "08", "09", "17", "38", "56", "58", "68", "89")}


def _digits(value: float) -> str:
    return f"{value:.2f}".replace(".", "").lstrip("0")


def _one_slip(read: float, candidate: float) -> bool:
    """Could ``read`` be ``candidate`` with one digit misread or lost?"""
    a, b = _digits(read), _digits(candidate)
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    # A lost leading digit also loses the zeros after it: 50.76 is read as 0.76.
    if f"{candidate:.2f}".endswith(f"{read:.2f}"):
        return len(f"{candidate:.2f}") - len(f"{read:.2f}") == 1
    short, long = sorted((a, b), key=len)
    return len(long) - len(short) == 1 and any(
        long[:i] + long[i + 1 :] == short for i in range(len(long))
    )


def _likely_slip(read: float, candidate: float) -> bool:
    """Is the one digit that changed a pair OCR really confuses? A lost digit always is."""
    a, b = _digits(read), _digits(candidate)
    return len(a) != len(b) or all(
        x == y or frozenset((x, y)) in _CONFUSED for x, y in zip(a, b, strict=True)
    )


def repair_numbers(line: LineItem) -> tuple[float, float | None, float | None, list[str]]:
    """Return (quantity, unit price, amount, repairs) using quantity x price = amount.

    One missing value is worked out from the other two. When all three are there but
    disagree, a value is replaced only if it is one misread digit away from what the other
    two imply and no other value could be the wrong one.
    """
    q, p, a = line.quantity, line.unit_price, line.amount
    unchanged = (q, p, a, [])
    if p is not None and p <= 0:
        p = None
    if a is not None and a <= 0:
        a = None
    q_known = q > 0
    if q_known + (p is not None) + (a is not None) < 2:
        return unchanged

    whole = None
    if p and a:
        n = round(a / p)
        if n >= 1 and abs(n * p - a) <= _CENT:
            whole = float(n)
    if not q_known:
        if whole is None:
            return unchanged
        return whole, p, a, [f"quantity {q:g} -> {whole:g}"]
    if p is None and a is not None:
        price = round(a / q, 2)
        if abs(price * q - a) > _CENT:
            return unchanged
        return q, price, a, [f"unit price missing -> {price:.2f}"]
    if a is None and p is not None:
        amount = round(q * p, 2)
        return q, p, amount, [f"amount missing -> {amount:.2f}"]
    assert p is not None and a is not None
    if abs(q * p - a) <= _CENT:
        return unchanged

    # Every one-digit explanation counts as an option, so that two of them mean "unclear",
    # but the only one left is used just if OCR is likely to have made that mistake.
    options: list[tuple[float, float, float, list[str]]] = []
    likely = False
    # 24.00 is often read as 24.09 or 24.06, so the same whole part also counts as a slip.
    if whole is not None and (int(q) == whole or _one_slip(q, whole)):
        options.append((whole, p, a, [f"quantity {q:g} -> {whole:g}"]))
        likely = int(q) == whole or _likely_slip(q, whole)
    price = round(a / q, 2)
    if abs(price * q - a) <= _CENT and _one_slip(p, price):
        options.append((q, price, a, [f"unit price {p:.2f} -> {price:.2f}"]))
        likely = _likely_slip(p, price)
    amount = round(q * p, 2)
    if _one_slip(a, amount):
        options.append((q, p, amount, [f"amount {a:.2f} -> {amount:.2f}"]))
        likely = _likely_slip(a, amount)
    return options[0] if len(options) == 1 and likely else unchanged


# Codes -----------------------------------------------------------------------------------

_TO_DIGIT = str.maketrans("$§SOQDLI|ZB", "55500011128")


def code_key(code: str) -> str:
    """A code without case, spaces or punctuation: ``ofs 59200`` -> ``OFS59200``."""
    return re.sub(r"[^0-9A-Z$§]", "", clean_text(code).upper())


class SkuIndex:
    """Finds the catalog SKU a printed code stands for, if it stands for one."""

    def __init__(self, catalog: Iterable[CatalogItem]) -> None:
        self._exact: dict[str, str | None] = {}
        self._number: dict[str, str | None] = {}
        self._folded: dict[str, str | None] = {}
        for item in catalog:
            key = code_key(item.sku)
            self._add(self._exact, key, item.sku)
            self._add(self._number, re.sub(r"\D", "", key), item.sku)
            self._add(self._folded, self._fold(key), item.sku)

    @staticmethod
    def _add(index: dict[str, str | None], key: str, sku: str) -> None:
        # None marks a key shared by several items, which identifies none of them.
        index[key] = sku if index.get(key, sku) == sku else None

    @staticmethod
    def _fold(key: str) -> str:
        """Letters and digits OCR confuses become one symbol, e.g. ``PL8`` = ``PLB``."""
        return key.translate(_TO_DIGIT)

    def find(self, code: str | None) -> str | None:
        if not code:
            return None
        key = code_key(code)
        if key in self._exact:
            return self._exact[key]
        if key.isdigit():  # printed without its prefix
            return self._number.get(key)
        if not re.search(r"\d", key):
            return None
        return self._folded.get(self._fold(key))


# Descriptions ----------------------------------------------------------------------------

MEASURES = "mm2|mm|cm|ml|gsm|gb|oz|deg|ply|pole|way|m|l|w|a|v|g|in"
_GLUED = re.compile(rf"(?<![a-z0-9.])(\d+(?:[./]\d+)?)\.?({MEASURES})(?=\d|[^a-z0-9]|$)")
_GLUED_AFTER = re.compile(r"(?<=\d )(mm|cm)(?=\d\d)")
_LOST_FIVE = re.compile(rf"(?<!\S)s (?=(?:{MEASURES})(?:\s|$))")
_NOTE = re.compile(r"\s+(?:[-~/]\s+\S.*|\((?!\s*\d)[^)]*\))$")
_TOKEN = re.compile(r"\d+(?:[./]\d+)+|[^\W_]+")

_PACKAGE = "packs?|pkt|pk|box|bx|rolls?|rl|carton|ctn|bag|pcs|pc"
_COUNT = r"([0-9sol]*[0-9][0-9sol]*)"
_PACKS = [
    re.compile(rf",?\s*\b(?:{_PACKAGE}) of {_COUNT}$"),
    re.compile(rf"\s*\b{_COUNT}\s?/\s?(?:{_PACKAGE}|ri|r1)$"),
    re.compile(rf"\s*\b{_COUNT} per (?:{_PACKAGE})$"),
    re.compile(rf"\s*\(\s*{_COUNT}\s*(?:{_PACKAGE}|pes)\s*\)$"),
    re.compile(rf"\s+(?:{_PACKAGE}|ri|r1)\s?{_COUNT}$"),
    re.compile(r"\s+x([0-9]+)$"),
    re.compile(r"\s+([0-9]+)s$"),
]

# Short forms that can't be worked out from the letters alone. General trade usage, kept
# small on purpose: the catalog's own vocabulary does most of the work.
SHORT_FORMS: dict[str, str] = {
    "std": "standard",
    "asst": "assorted",
    "asstd": "assorted",
    "h/d": "heavy duty",
    "w/l": "wireless",
    "b/p": "ballpoint",
    "w/b": "whiteboard",
    "kbd": "keyboard",
    "ckt": "circuit",
    "mcb": "circuit breaker",
    "blk": "black",
    "wh": "white",
    "ylw": "yellow",
    "s/s": "stainless steel",
}

# Arabic words for common catalog terms, in the folded spelling clean_text produces.
ARABIC_TERMS: dict[str, str] = {
    "قلم": "pen",
    "اقلام": "pen",
    "قلم جاف": "ballpoint pen",
    "قلم حبر جاف": "ballpoint pen",
    "قلم جل": "gel pen",
    "ورق تصوير": "copy paper",
    "ورق": "paper",
    "دباسه": "stapler",
    "دبابيس": "staples",
    "ملف": "file",
    "صابون": "soap",
    "صابون سائل": "liquid hand soap",
    "مطهر": "disinfectant",
    "اكياس قمامه": "garbage bags",
    "اكياس زباله": "garbage bags",
    "منظف زجاج": "glass cleaner",
    "ورق تواليت": "toilet tissue",
    "لمبه ليد": "led bulb",
    "لمبه": "bulb",
    "ليد": "led",
    "كابل": "cable",
    "كيبل": "cable",
    "سلك": "cable",
    "كهرباء": "electrical",
    "وصله كهرباء": "extension cord",
    "قاطع": "circuit breaker",
    "بطاريه": "battery",
    "قلويه": "alkaline",
    "ماسوره": "pipe",
    "مواسير": "pipe",
    "كوع": "elbow",
    "محبس": "ball valve",
    "شريط تفلون": "ptfe tape",
    "خرطوم": "hose",
    "مرن": "flexible",
    "ماوس": "mouse",
    "لاسلكي": "wireless",
    "لوحه مفاتيح": "keyboard",
    "كيبورد": "keyboard",
    "شبكه": "network",
    "حامل لابتوب": "laptop stand",
    "قفازات": "gloves",
    "جوانتي": "gloves",
    "نيتريل": "nitrile",
    "خوذه": "helmet",
    "سلامه": "safety",
    "امان": "safety",
    "نظارات": "goggles",
    "كمامه": "face mask",
    "كمامات": "face mask",
    "حذاء": "boots",
    "اكواب": "cups",
    "مياه": "water",
    "قهوه": "coffee",
    "شاي": "tea",
    "سكر": "sugar",
    "اسود": "black",
    "سوداء": "black",
    "ابيض": "white",
    "بيضاء": "white",
    "ازرق": "blue",
    "زرقاء": "blue",
    "احمر": "red",
    "حمراء": "red",
    "اخضر": "green",
    "خضراء": "green",
    "اصفر": "yellow",
    "صفراء": "yellow",
    "رمادي": "grey",
    "شفاف": "clear",
    "مم": "mm",
    "سم": "cm",
    "متر": "m",
    "لتر": "l",
    "مل": "ml",
    "وات": "w",
    "امبير": "a",
    "بوصه": "in",
    "جرام": "g",
}
_LONGEST_TERM = max(len(term.split()) for term in ARABIC_TERMS)


def _translate(text: str) -> str:
    """Replace known Arabic words, longest phrase first; unknown ones are kept."""
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        for n in range(min(_LONGEST_TERM, len(words) - i), 0, -1):
            part = [w.strip("،,.()") for w in words[i : i + n]]
            bare = [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in part]
            term = ARABIC_TERMS.get(" ".join(part)) or ARABIC_TERMS.get(" ".join(bare))
            if term:
                out.append(term)
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


_ARABIC_PACK = re.compile(
    r"\s*\(?(?:عبوه|علبه|كرتون|كرتونه|باكت|رول|كيس)\s+(?:من\s+)?(\d+)(?:\s+(?:قطعه|حبه|قطع))?\)?$"
)


def _prepare(text: str) -> str:
    text = clean_text(text).casefold().replace("£", "e")
    text = re.sub(r"(?<![\d.,])(\d{1,3}),(\d{3})(?![\d.,])", r"\1\2", text)  # 1,000
    if not _ARABIC.search(text):
        return text
    pack = _ARABIC_PACK.search(text)
    if pack:
        text = f"{text[: pack.start()]}, pack of {pack.group(1)}"
    # Arabic and Latin or digits are often written with no space between them.
    text = re.sub("(?<=[\u0600-\u06ff])(?=[0-9a-z])|(?<=[0-9a-z])(?=[\u0600-\u06ff])", " ", text)
    return _translate(text)


def split_pack(text: str) -> tuple[str, int]:
    """Separate a pack size at the end of a description; the size is 1 if there is none."""
    text = text.rstrip(" .,")
    for pattern in _PACKS:
        match = pattern.search(text)
        if match:
            count = int(match.group(1).translate(str.maketrans("sol", "501")))
            if count > 0:
                return text[: match.start()].rstrip(" ,"), count
    return text, 1


def _edit_distance_one(a: str, b: str) -> bool:
    """One letter added, dropped or changed, or two neighbours swapped."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return (
        a[i + 1 :] == b[i + 1 :]
        or a[i:] == b[i + 1 :]
        or a[i + 1 :] == b[i:]
        or (a[i : i + 2] == b[i : i + 2][::-1] and a[i + 2 :] == b[i + 2 :])
    )


def _is_subsequence(short: str, long: str) -> bool:
    letters = iter(long)
    return all(c in letters for c in short)


def _skeleton(word: str) -> str:
    """The first letter and the consonants after it: ``white`` -> ``wht``."""
    return word[0] + re.sub("[aeiou]", "", word[1:])


_LOOKALIKE = str.maketrans("olisbz", "011582")
_AS_LETTERS = str.maketrans("0158", "olsb")


class Vocabulary:
    """The words a catalog uses, for resolving the short and misspelt ones documents use."""

    def __init__(
        self, catalog: Iterable[CatalogItem], short_forms: dict[str, str] | None = None
    ) -> None:
        self.short_forms = SHORT_FORMS if short_forms is None else short_forms
        self.words: set[str] = set()
        for item in catalog:
            self.words.update(self.tokens(item.name))
        self._lookalikes: dict[str, set[str]] = {}
        for word in self.words:
            self._lookalikes.setdefault(word.translate(_LOOKALIKE), set()).add(word)
        self._cache: dict[str, str] = {}

    @staticmethod
    def tokens(text: str) -> list[str]:
        """Split already catalog-style text into lower-case tokens, without its pack size."""
        text, _ = split_pack(_prepare(text))
        return _TOKEN.findall(_GLUED.sub(r"\1 \2 ", text))

    def resolve(self, token: str) -> str:
        """The catalog word ``token`` stands for, or ``token`` if that isn't clear."""
        if token not in self._cache:
            self._cache[token] = self._resolve(token)
        return self._cache[token]

    def _resolve(self, token: str) -> str:
        if token in self.words or token.isdigit():
            return token
        if token in self.short_forms:
            return self.short_forms[token]
        same_shape = self._lookalikes.get(token.translate(_LOOKALIKE), set())
        if len(same_shape) == 1:
            return next(iter(same_shape))
        if len(token) < 3:
            return token
        if not token.isalpha():  # "8gs" for "bgs"
            letters = token.translate(_AS_LETTERS)
            resolved = self._resolve(letters) if letters.isalpha() else letters
            return resolved if resolved in self.words else token
        for plural in (token + "s", token.removesuffix("s")):
            if plural in self.words:
                return plural
        words = [w for w in self.words if w.isalpha() and w[0] == token[0]]
        starts = [w for w in words if w.startswith(token)]
        if len(starts) == 1:
            return starts[0]
        if len(token) >= 5:
            close = [w for w in words if _edit_distance_one(token, w)]
            if len(close) == 1:
                return close[0]
        # "brkr" for "breaker": first the consonants alone, then any letters in order.
        tests = (
            lambda w: _skeleton(w) == token,
            lambda w: (
                w[-1] == token[-1] and _is_subsequence(token, w) and len(token) >= 0.4 * len(w)
            ),
            # Too short a form fits by chance: "lan" is not "lavender".
            lambda w: _is_subsequence(token, w) and len(token) >= 0.4 * len(w),
        )
        for test in tests:
            found = [w for w in words if test(w)]
            if found:
                return found[0] if len(found) == 1 else token
        return token

    def normalise(self, text: str) -> tuple[str, int]:
        """Return (description in catalog words, pack size)."""
        text = _prepare(text)
        note = _NOTE.search(text)
        if note and not self.words.intersection(_TOKEN.findall(note.group())):
            text = text[: note.start()]  # "- as per quote", but not "- black"
        text, pack = split_pack(text)
        text = _GLUED.sub(r"\1 \2 ", _GLUED_AFTER.sub(r"\1 ", text))
        text = _LOST_FIVE.sub("5 ", text)
        words: list[str] = []
        for chunk in text.split():
            chunk = chunk.strip(".,;:()")
            if chunk in self.short_forms:
                words.extend(self.short_forms[chunk].split())
            else:
                words.extend(_TOKEN.findall(chunk))
        out: list[str] = []
        i = 0
        while i < len(words):
            joined = "".join(words[i : i + 2])
            if i + 1 < len(words) and joined.isalpha() and joined in self.words:
                found, i = [joined], i + 2  # "white board"
            else:
                found, i = self.resolve(words[i]).split(), i + 1
            for word in found:
                if not (out and out[-1] == word and word.isalpha()):
                    out.append(word)
        return " ".join(out), pack


# Entry points ----------------------------------------------------------------------------


@dataclass(slots=True)
class NormalisedLine:
    """A line in standard form, next to the line as it was read."""

    original: LineItem
    description: str
    pack_size: int
    quantity: float
    unit: str | None
    unit_price: float | None
    amount: float | None
    sku: str | None  # the catalog SKU the printed code stands for
    repairs: list[str] = field(default_factory=list)
    doubts: list[str] = field(default_factory=list)  # looks wrong, but no safe repair


class Normaliser:
    """Normalises lines against one catalog. Build it once and reuse it."""

    def __init__(self, catalog: Iterable[CatalogItem]) -> None:
        catalog = list(catalog)
        self.vocabulary = Vocabulary(catalog)
        self.skus = SkuIndex(catalog)

    def line(self, line: LineItem) -> NormalisedLine:
        description, pack = self.vocabulary.normalise(line.description)
        quantity, price, amount, repairs = repair_numbers(line)
        unit = normalise_unit(line.unit)
        doubts = []
        if unit is None:
            doubts.append(f"unknown unit {line.unit!r}")
        if quantity <= 0 or (quantity % 1 and unit not in DIVISIBLE_UNITS):
            doubts.append(f"quantity {quantity:g} for unit {line.unit!r}")
        return NormalisedLine(
            original=line,
            description=description,
            pack_size=pack,
            quantity=quantity,
            unit=unit,
            unit_price=price,
            amount=amount,
            sku=self.skus.find(line.code),
            repairs=repairs,
            doubts=doubts,
        )

    def document(self, doc: Document) -> list[NormalisedLine]:
        return [self.line(line) for line in doc.lines]
