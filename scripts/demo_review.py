"""Fill a review queue from saved extractions, to try the review page without a model.

uv run python scripts/demo_review.py
uv run docmatch review --catalog data/catalog.csv --queue demo-review.db
"""

from __future__ import annotations

import json
from pathlib import Path

from docmatch.decide import Matcher
from docmatch.extract import PROMPT_VERSION
from docmatch.models import Document, read_catalog
from docmatch.queue import ReviewQueue

ROOT = Path(__file__).resolve().parents[1]
QUEUE = Path("demo-review.db")


def main() -> None:
    if QUEUE.exists():
        raise SystemExit(f"{QUEUE} already exists; delete it to start over")
    matcher = Matcher(read_catalog(ROOT / "data" / "catalog.csv"))
    queue = ReviewQueue(QUEUE)
    saved = ROOT / "results" / "extraction" / "qwen3.5-9b" / "dev.jsonl"
    for row in saved.read_text().splitlines():
        record = json.loads(row)
        if record["prompt_version"] == PROMPT_VERSION and record["document"]:
            doc = Document.from_dict(record["document"])
            queue.add(record["doc_id"], matcher.document(doc), matcher)
    print(f"{QUEUE}: {queue.counts()}")


if __name__ == "__main__":
    main()
