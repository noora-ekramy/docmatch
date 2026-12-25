"""Decide which lines can be approved without a person, and say why the others can't.

The search always has a best guess. A guess is approved only when the line and the catalog
item explain each other:

- no word on the line contradicts the item (a catalog word the item doesn't have, such as
  another size or brand), and the pack size agrees;
- nothing in the item's name is missing from the line, so no other item fits as well. A
  printed SKU can stand in for a missing word, but never for a contradicting one, because
  the model sometimes copies the code of a neighbouring line;
- the line's own numbers are usable: a known unit, a sensible quantity, and quantity x
  price = amount when prices are printed.

Everything else goes to review with its reasons in plain words and the candidates to pick
from. Each decision names its ``basis``. How far to trust a basis is measured, by how often
such lines were right (scripts/eval_decide.py), not taken from a score a model gives itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from docmatch.extract import amount_agrees
from docmatch.models import CatalogItem, Document, LineItem
from docmatch.normalise import NormalisedLine, Normaliser, Vocabulary
from docmatch.retrieve import Candidate, CatalogIndex, index_words

MAX_MISSING_WITH_SKU = 2


@dataclass(frozen=True, slots=True)
class Fit:
    """How a line's words compare with one catalog item's."""

    contradicting: tuple[str, ...]  # catalog words on the line that the item doesn't have
    unknown: tuple[str, ...]  # words on the line that no catalog item has
    missing: tuple[str, ...]  # words of the item that the line doesn't have
    pack_agrees: bool

    @property
    def exact(self) -> bool:
        return self.pack_agrees and not (self.contradicting or self.unknown or self.missing)


@dataclass(slots=True)
class Decision:
    """What to do with one line."""

    line: NormalisedLine
    approved: bool
    basis: str
    item: CatalogItem | None  # the approved item, or the best guess for the reviewer
    candidates: list[Candidate]
    reasons: list[str] = field(default_factory=list)  # why a person has to look


class Matcher:
    """Normalises, searches and decides, against one catalog. Build it once and reuse it."""

    def __init__(self, catalog: Iterable[CatalogItem]) -> None:
        catalog = list(catalog)
        self.normaliser = Normaliser(catalog)
        self.index = CatalogIndex(catalog)
        self._words = {
            item.sku: set(index_words(" ".join(Vocabulary.tokens(item.name)))) for item in catalog
        }
        self._known = set().union(*self._words.values())

    def fit(self, line: NormalisedLine, item: CatalogItem) -> Fit:
        words, wanted = set(index_words(line.description)), self._words[item.sku]
        extra = words - wanted
        return Fit(
            contradicting=tuple(sorted(extra & self._known)),
            unknown=tuple(sorted(extra - self._known)),
            missing=tuple(sorted(wanted - words)),
            pack_agrees=line.pack_size == item.pack_size,
        )

    def line(self, line: LineItem, *, candidates: int = 8) -> Decision:
        return self.decide(self.normaliser.line(line), candidates=candidates)

    def decide(self, norm: NormalisedLine, *, candidates: int = 8) -> Decision:
        """Like :meth:`line`, for a line that is already in standard form."""
        found = self.index.search(norm, candidates)
        basis, reasons = self._match(norm, found)
        matched = not reasons
        reasons += number_problems(norm)
        return Decision(
            line=norm,
            approved=not reasons,
            basis=basis if not matched or not reasons else "numbers",
            item=found[0].item,
            candidates=found,
            reasons=reasons,
        )

    def document(self, doc: Document) -> list[Decision]:
        return [self.line(line) for line in doc.lines]

    def _match(self, line: NormalisedLine, found: Sequence[Candidate]) -> tuple[str, list[str]]:
        best = found[0]
        fit = self.fit(line, best.item)
        shared = len(self._words[best.item.sku]) - len(fit.missing)
        if not best.by_sku and shared <= len(fit.unknown):
            return "nothing_similar", [
                "Nothing in the catalog looks like this. It may be a service, or a product "
                "that isn't stocked."
            ]
        disagree = []
        if fit.contradicting and fit.missing:
            disagree.append(
                f"the line says {_quoted(fit.contradicting)} where the item has "
                f"{_quoted(fit.missing)}"
            )
        elif fit.contradicting:
            disagree.append(f"the line also says {_quoted(fit.contradicting)}")
        if not fit.pack_agrees:
            disagree.append(f"the line's pack size is {line.pack_size}, not {best.item.pack_size}")

        if best.by_sku:
            if disagree or len(fit.missing) > MAX_MISSING_WITH_SKU:
                disagree = disagree or [f"the line doesn't mention {_quoted(fit.missing)}"]
                return "code_conflict", [
                    f"The code is for {best.item.name}, but {' and '.join(disagree)}."
                ]
            return ("code_and_words" if fit.exact else "code"), []

        if fit.exact:
            return "words", []
        tied = self._tied(line, found)
        if len(tied) > 1 and not disagree and not fit.unknown:
            names = sorted({c.item.brand for c in tied})
            if len(names) == len(tied):
                return "tied", [f"The line doesn't say which brand: {', '.join(names)}."]
            return "tied", [f"{len(tied)} catalog items fit equally well."]
        reasons = []
        if disagree:
            reasons.append(f"The closest item is {best.item.name}, but {' and '.join(disagree)}.")
        if fit.unknown:
            reasons.append(f"Not a word the catalog uses: {_quoted(fit.unknown)}.")
        if fit.missing and not fit.contradicting:
            reasons.append(f"The line doesn't mention {_quoted(fit.missing)}.")
        return "partial", reasons

    def _tied(self, line: NormalisedLine, found: Sequence[Candidate]) -> list[Candidate]:
        """Candidates nothing on the line speaks against, missing as little as the best."""
        fits = [(c, self.fit(line, c.item)) for c in found]
        fewest = len(fits[0][1].missing)
        return [
            c for c, f in fits if f.pack_agrees and not f.contradicting and len(f.missing) <= fewest
        ]


def number_problems(line: NormalisedLine) -> list[str]:
    """Why the line's own numbers can't be trusted; empty if they are consistent."""
    problems = [f"Check the {doubt}." for doubt in line.doubts]
    q, price, amount = line.quantity, line.unit_price, line.amount
    if price is not None and amount is not None and not amount_agrees(q, price, amount):
        problems.append(f"{q:g} x {price:.2f} is not {amount:.2f}.")
    return problems


def _quoted(words: Sequence[str]) -> str:
    return ", ".join(f'"{w}"' for w in words)
