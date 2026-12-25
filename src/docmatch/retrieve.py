"""First matching stage: find the catalog items a line most likely means, without a model.

Three signals are combined for every catalog item:

- BM25 over words, where rare words (a brand, ``chamomile``) count more than common ones;
- fuzzy similarity over letter trigrams, which survives typos BM25 can't see through;
- whether the pack size agrees.

A measurement is one word here (``5 m`` is ``5m``), so a 5 m cable doesn't look like a 5 W
bulb. A printed code that is a catalog SKU puts that item first; the other signals still
rank the rest, so a line whose code and description disagree can be noticed later.

This stage only proposes candidates. Every item gets a score, including for lines that are
not in the catalog at all, so the top candidate must not be taken as a match by itself.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from docmatch.models import CatalogItem
from docmatch.normalise import MEASURES, NormalisedLine, Vocabulary

_MEASURE = re.compile(rf"(?<!\S)(\d+(?:[./]\d+)?) ({MEASURES})(?!\S)")


@dataclass(frozen=True)
class Weights:
    """How much each signal counts. Chosen on dev by scripts/eval_retrieve.py --tune."""

    bm25: float = 1.0
    fuzzy: float = 1.0
    pack: float = 0.2
    embedding: float = 1.0  # used only when embedding similarities are given


@dataclass(frozen=True, slots=True)
class Candidate:
    item: CatalogItem
    score: float
    by_sku: bool = False  # the line's printed code is this item's SKU


def index_words(description: str) -> list[str]:
    """Words of a normalised description, with each measurement joined into one word."""
    return _MEASURE.sub(r"\1\2", description).split()


def trigrams(words: Sequence[str]) -> list[str]:
    return [f" {w} "[i : i + 3] for w in words for i in range(len(w))]


class CatalogIndex:
    """Searches one catalog. Build it once and reuse it."""

    def __init__(
        self,
        catalog: Sequence[CatalogItem],
        weights: Weights | None = None,
        *,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if not catalog:
            raise ValueError("the catalog is empty")
        self.items = list(catalog)
        self.weights = weights or Weights()
        self._row = {item.sku: i for i, item in enumerate(self.items)}
        self._packs = np.array([item.pack_size for item in self.items])
        texts = [index_words(" ".join(Vocabulary.tokens(item.name))) for item in self.items]

        counts, self._words = self._count(texts)
        n = len(self.items)
        found_in = (counts > 0).sum(axis=0)
        self._idf = np.log(1 + (n - found_in + 0.5) / (found_in + 0.5))
        lengths = counts.sum(axis=1, keepdims=True)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        self._bm25 = self._idf * counts * (k1 + 1) / (counts + norm)
        self._unseen = float(np.log(1 + (n + 0.5) / 0.5))

        grams, self._grams = self._count([trigrams(words) for words in texts])
        self._gram_idf = np.log(1 + n / (1 + (grams > 0).sum(axis=0)))
        grams = grams * self._gram_idf
        self._fuzzy = grams / np.linalg.norm(grams, axis=1, keepdims=True)

    @staticmethod
    def _count(texts: list[list[str]]) -> tuple[np.ndarray, dict[str, int]]:
        columns = {w: i for i, w in enumerate(sorted({w for text in texts for w in text}))}
        counts = np.zeros((len(texts), len(columns)), dtype=np.float32)
        for row, text in enumerate(texts):
            for word, count in Counter(text).items():
                counts[row, columns[word]] = count
        return counts, columns

    @property
    def skus(self) -> frozenset[str]:
        return frozenset(self._row)

    def signals(self, line: NormalisedLine) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The BM25, fuzzy and pack-size scores of every item, each between 0 and about 1."""
        words = index_words(line.description)
        known = sorted({self._words[w] for w in words if w in self._words})
        bm25 = self._bm25[:, known].sum(axis=1)
        # Divide by what a perfect match would roughly score, so lines are comparable. Words
        # the catalog doesn't have count too: they are evidence against every item.
        unseen = len({w for w in words if w not in self._words})
        possible = float(self._idf[known].sum()) + unseen * self._unseen
        bm25 = bm25 / possible if possible else bm25

        query = np.zeros(len(self._grams), dtype=np.float32)
        for gram, count in Counter(trigrams(words)).items():
            if gram in self._grams:
                query[self._grams[gram]] = count
        query *= self._gram_idf
        length = float(np.linalg.norm(query))
        fuzzy = self._fuzzy @ (query / length) if length else np.zeros(len(self.items))
        return bm25, fuzzy, (self._packs == line.pack_size).astype(np.float32)

    def search(
        self, line: NormalisedLine, k: int = 20, *, similarity: np.ndarray | None = None
    ) -> list[Candidate]:
        """The ``k`` most likely items, best first; ties keep catalog order.

        ``similarity`` is the line's row from :meth:`EmbeddingIndex.similarities`, over the
        same catalog, if embeddings are in use.
        """
        bm25, fuzzy, pack = self.signals(line)
        w = self.weights
        scores = w.bm25 * bm25 + w.fuzzy * fuzzy + w.pack * pack
        if similarity is not None:
            scores = scores + w.embedding * similarity
        order = np.argsort(-scores, kind="stable")[:k].tolist()
        by_sku = self._row.get(line.sku) if line.sku else None
        if by_sku is not None:
            order = [by_sku, *(i for i in order if i != by_sku)][:k]
        return [Candidate(self.items[i], float(scores[i]), i == by_sku) for i in order]
