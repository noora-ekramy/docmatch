"""The committed dataset is exactly what `docmatch synth` produces."""

import json
from pathlib import Path

from docmatch.synthetic import build, write

DATA = Path(__file__).resolve().parents[1] / "data"


def test_committed_data_matches_the_generator(tmp_path: Path) -> None:
    summary = write(build(), tmp_path, pdfs=False)
    for name in ("catalog.csv", "documents.jsonl"):
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes(), name
    assert json.loads((DATA / "stats.json").read_text()) == summary
