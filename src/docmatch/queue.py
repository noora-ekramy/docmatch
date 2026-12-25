"""The review queue: every line's decision, kept in one SQLite file.

Approved lines are stored too, so the export holds whole documents and it stays visible
which lines a person decided and which were approved automatically.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from docmatch.decide import Decision, Matcher

SCHEMA = """
CREATE TABLE IF NOT EXISTS lines (
    id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL,
    line_no INTEGER NOT NULL,
    detail TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'matched', 'not_in_catalog')),
    sku TEXT,
    quantity REAL NOT NULL,
    decided_by TEXT CHECK (decided_by IN ('rules', 'person')),
    decided_at TEXT,
    UNIQUE (doc_id, line_no)
);
"""
EXPORT_FIELDS = [
    "doc_id", "line_no", "description", "status", "sku", "quantity", "unit", "unit_price",
    "amount", "decided_by", "decided_at",
]  # fmt: skip


class QueueError(ValueError):
    """The request can't be applied; the message says why."""


def describe(decision: Decision, matcher: Matcher) -> dict[str, Any]:
    """Everything the review page shows about a line."""
    line = decision.line
    candidates = []
    for c in decision.candidates:
        fit = matcher.fit(line, c.item)
        candidates.append(
            {
                "sku": c.item.sku,
                "name": c.item.name,
                "unit": c.item.unit,
                "price": c.item.price,
                "by_code": c.by_sku,
                "not_on_line": list(fit.missing),
                "not_in_item": [*fit.contradicting, *fit.unknown],
                "pack_agrees": fit.pack_agrees,
            }
        )
    return {
        "description": line.original.description,
        "code": line.original.code,
        "unit": line.original.unit,
        "printed_quantity": line.original.quantity,
        "unit_price": line.unit_price,
        "amount": line.amount,
        "repairs": line.repairs,
        "basis": decision.basis,
        "reasons": decision.reasons,
        "candidates": candidates,
    }


class ReviewQueue:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        with self._open() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        # One connection per call: the web server answers from several threads.
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def check_new(self, doc_id: str) -> None:
        """Refuse a document that is already there; cheap enough to call before reading it."""
        with self._open() as db:
            if db.execute("SELECT 1 FROM lines WHERE doc_id = ?", (doc_id,)).fetchone():
                raise QueueError(
                    f"{doc_id} is already in the queue; if this is another document, "
                    "rename the file"
                )

    def add(self, doc_id: str, decisions: Sequence[Decision], matcher: Matcher) -> None:
        """Add a document. One that is already there is refused, to keep its reviews."""
        self.check_new(doc_id)
        now = _now()
        rows = [
            (
                doc_id,
                n,
                json.dumps(describe(d, matcher), ensure_ascii=False),
                "matched" if d.approved else "pending",
                d.item.sku if d.approved and d.item else None,
                d.line.quantity,
                "rules" if d.approved else None,
                now if d.approved else None,
            )
            for n, d in enumerate(decisions, start=1)
        ]
        with self._open() as db:
            db.executemany(
                "INSERT INTO lines (doc_id, line_no, detail, status, sku, quantity, "
                "decided_by, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def pending(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._open() as db:
            rows = db.execute(
                "SELECT * FROM lines WHERE status = 'pending' ORDER BY doc_id, line_no LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._public(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._open() as db:
            row = db.execute(
                "SELECT COUNT(*) AS lines, COALESCE(SUM(status = 'pending'), 0) AS pending, "
                "COALESCE(SUM(decided_by = 'rules'), 0) AS by_rules, "
                "COALESCE(SUM(decided_by = 'person'), 0) AS by_person FROM lines"
            ).fetchone()
        return dict(row)

    def decide(self, line_id: int, sku: str | None, quantity: float) -> None:
        """Record a person's decision; ``sku=None`` means the product isn't in the catalog."""
        if not 0 < quantity < 1e9:
            raise QueueError("the quantity must be a positive number")
        status = "matched" if sku else "not_in_catalog"
        with self._open() as db:
            changed = db.execute(
                "UPDATE lines SET status = ?, sku = ?, quantity = ?, decided_by = 'person', "
                "decided_at = ? WHERE id = ? AND status = 'pending'",
                (status, sku, quantity, _now(), line_id),
            ).rowcount
        if not changed:
            raise QueueError("this line is not waiting for review")

    def undo(self, line_id: int) -> dict[str, Any]:
        """Put a line a person decided back in the queue."""
        with self._open() as db:
            row = db.execute(
                "SELECT * FROM lines WHERE id = ? AND decided_by = 'person'", (line_id,)
            ).fetchone()
            if row is None:
                raise QueueError("only a line decided by a person can be undone")
            db.execute(
                "UPDATE lines SET status = 'pending', sku = NULL, decided_by = NULL, "
                "decided_at = NULL WHERE id = ?",
                (line_id,),
            )
        return self._public(row)

    def export(self, out: TextIO) -> int:
        """Write every line as CSV, waiting ones included, and return how many."""
        with self._open() as db:
            rows = db.execute("SELECT * FROM lines ORDER BY doc_id, line_no").fetchall()
        writer = csv.DictWriter(out, EXPORT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            merged = {**json.loads(row["detail"]), **dict(row)}
            writer.writerow({name: _safe_cell(merged[name]) for name in EXPORT_FIELDS})
        return len(rows)

    @staticmethod
    def _public(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "doc_id": row["doc_id"],
            "line_no": row["line_no"],
            "quantity": row["quantity"],
            **json.loads(row["detail"]),
        }


def _safe_cell(value: Any) -> Any:
    """Keep a spreadsheet from running text copied off a document as a formula."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
