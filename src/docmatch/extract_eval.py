"""Score extractions against the ground truth.

Lines are paired with an order-preserving alignment on description similarity, so a
missed or extra line doesn't shift every pairing after it. Two lines can pair only if
their descriptions are at least ``MIN_SIMILARITY`` alike.

Field scores are precision, recall and F1 over values, the usual way for invoice
extraction: a value the document has and the model got right is a true positive; a value
the model gave that is wrong, or that the document doesn't have, is a false positive; a
value the document has and the model missed or got wrong is a false negative. A null
where the truth is null counts as neither. Lines the model invented count all their
values as false positives, and lines it missed count all of theirs as false negatives.
"""

from __future__ import annotations

import difflib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from docmatch.models import Document, LineItem

MIN_SIMILARITY = 0.5
LINE_FIELDS = ("description", "code", "quantity", "unit", "unit_price", "amount")
HEADER_FIELDS = (
    "kind",
    "number",
    "date",
    "currency",
    "seller",
    "buyer",
    "subtotal",
    "tax_rate",
    "tax",
    "total",
)
NUMERIC = {"quantity", "unit_price", "amount", "subtotal", "tax_rate", "tax", "total"}


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b), autojunk=False).ratio()


def align(truth: Sequence[LineItem], predicted: Sequence[LineItem]) -> list[tuple[int, int]]:
    """Order-preserving pairs (truth index, predicted index) maximising total similarity."""
    n, m = len(truth), len(predicted)
    sim = [[similarity(t.description, p.description) for p in predicted] for t in truth]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            options = [best[i + 1][j], best[i][j + 1]]
            if sim[i][j] >= MIN_SIMILARITY:
                options.append(sim[i][j] + best[i + 1][j + 1])
            best[i][j] = max(options)
    pairs = []
    i = j = 0
    while i < n and j < m:
        if sim[i][j] >= MIN_SIMILARITY and best[i][j] == sim[i][j] + best[i + 1][j + 1]:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return pairs


def value(obj: Any, name: str) -> Any:
    v = getattr(obj, name)
    if name in ("seller", "buyer"):
        return None if v is None else v.name
    return v


def same(name: str, truth: Any, predicted: Any) -> bool:
    if truth is None or predicted is None:
        return truth is None and predicted is None
    if name in NUMERIC:
        return abs(float(truth) - float(predicted)) < 0.005
    if name == "code":
        return _norm(truth).replace(" ", "") == _norm(predicted).replace(" ", "")
    return _norm(str(truth)) == _norm(str(predicted))


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, name: str, truth: Any, predicted: Any) -> None:
        if truth is not None and predicted is not None and same(name, truth, predicted):
            self.tp += 1
            return
        if predicted is not None:
            self.fp += 1
        if truth is not None:
            self.fn += 1

    def __iadd__(self, other: Counts) -> Counts:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        return self

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def f1(self) -> float | None:
        total = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / total if total else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass
class DocScore:
    """How one extraction compares with its ground truth."""

    doc_id: str
    style: str
    lines: Counts = field(default_factory=Counts)  # line found or not
    line_fields: dict[str, Counts] = field(default_factory=lambda: defaultdict(Counts))
    header: dict[str, bool] = field(default_factory=dict)
    lines_exact: int = 0  # paired lines with every field right
    truth_lines: int = 0
    failed: bool = False
    flagged: bool = False  # arithmetic checks found a problem

    @property
    def lines_right(self) -> bool:
        """Every line found, none invented, every field right."""
        return (
            not self.failed
            and self.lines.fn == 0
            and self.lines.fp == 0
            and self.lines_exact == self.truth_lines
        )

    @property
    def all_right(self) -> bool:
        return self.lines_right and all(self.header.values())


def score_document(
    truth: Document, predicted: Document | None, *, flagged: bool = False
) -> DocScore:
    score = DocScore(truth.doc_id, truth.style, truth_lines=len(truth.lines), flagged=flagged)
    if predicted is None:
        score.failed = True
        predicted_lines: list[LineItem] = []
        for name in HEADER_FIELDS:
            score.header[name] = value(truth, name) is None
    else:
        predicted_lines = predicted.lines
        for name in HEADER_FIELDS:
            score.header[name] = same(name, value(truth, name), value(predicted, name))
    pairs = align(truth.lines, predicted_lines)
    paired_truth = {i for i, _ in pairs}
    paired_pred = {j for _, j in pairs}
    score.lines.tp = len(pairs)
    score.lines.fn = len(truth.lines) - len(pairs)
    score.lines.fp = len(predicted_lines) - len(pairs)
    for i, j in pairs:
        t, p = truth.lines[i], predicted_lines[j]
        right = True
        for name in LINE_FIELDS:
            score.line_fields[name].add(name, value(t, name), value(p, name))
            right &= same(name, value(t, name), value(p, name))
        score.lines_exact += right
    for i, t in enumerate(truth.lines):
        if i not in paired_truth:
            for name in LINE_FIELDS:
                score.line_fields[name].add(name, value(t, name), None)
    for j, p in enumerate(predicted_lines):
        if j not in paired_pred:
            for name in LINE_FIELDS:
                score.line_fields[name].add(name, None, value(p, name))
    return score


def _share(flags: Iterable[bool]) -> float | None:
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def summarise(scores: Iterable[DocScore]) -> dict[str, Any]:
    scores = list(scores)
    lines = Counts()
    fields: dict[str, Counts] = defaultdict(Counts)
    header: dict[str, list[bool]] = defaultdict(list)
    for s in scores:
        lines += s.lines
        for name, counts in s.line_fields.items():
            fields[name] += counts
        for name, ok in s.header.items():
            header[name].append(ok)
    all_fields = Counts()
    for counts in fields.values():
        all_fields += counts
    truth_lines = sum(s.truth_lines for s in scores)
    flagged = [s for s in scores if s.flagged]
    wrong = [s for s in scores if not s.all_right]
    flagged_wrong = [s for s in wrong if s.flagged]
    return {
        "documents": len(scores),
        "failed": sum(s.failed for s in scores),
        "line_field_f1": all_fields.f1,
        "line_fields": {name: fields[name].to_dict() for name in LINE_FIELDS if name in fields},
        "all_line_fields": all_fields.to_dict(),
        "lines": lines.to_dict(),
        "lines_exact": sum(s.lines_exact for s in scores) / truth_lines if truth_lines else None,
        "header": {name: _share(v) for name, v in header.items()},
        "documents_lines_right": _share(s.lines_right for s in scores),
        "documents_all_right": _share(s.all_right for s in scores),
        "flagged": len(flagged),
        # Of the documents with any mistake, the share the arithmetic checks flagged; and
        # of the flagged documents, the share that really had a mistake.
        "flag_recall": len(flagged_wrong) / len(wrong) if wrong else None,
        "flag_precision": len(flagged_wrong) / len(flagged) if flagged else None,
    }
