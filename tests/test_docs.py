"""The README and docs must match the saved results, and their links must work."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
README = (ROOT / "README.md").read_text(encoding="utf-8")
CASE_STUDY = (ROOT / "docs" / "case-study.md").read_text(encoding="utf-8")
PIPELINE = json.loads((ROOT / "results" / "pipeline" / "test.json").read_text(encoding="utf-8"))
GROUPS = PIPELINE["groups"]


def table_row(page: str, label: str) -> list[str]:
    row = re.search(rf"^\| {re.escape(label)} \|(.+)\|$", page, re.MULTILINE)
    assert row, f"no row called {label!r}"
    return [cell.strip() for cell in row[1].split("|")]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_to_files_in_the_repo_work(page: Path) -> None:
    for target in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf-8")):
        if not target.startswith("http"):
            assert (page.parent / target).exists(), target


@pytest.mark.parametrize(
    ("label", "key"),
    [
        ("Extraction F1, line fields", "extraction_f1"),
        ("Right catalog item first", "right_item_first"),
        ("Lines approved without a person", "approved"),
        ("Approved lines that were right", "approved_right"),
    ],
)
def test_the_readme_results_are_the_saved_ones(label: str, key: str) -> None:
    values = [GROUPS[group][key] for group in ("clean", "noisy", "scan", "all")]
    shares = [v["share"] if isinstance(v, dict) else v for v in values]
    assert table_row(README, label) == [f"{share:.1%}" for share in shares]


def test_the_case_study_totals_are_the_saved_ones() -> None:
    approved, right = GROUPS["all"]["approved"], GROUPS["all"]["approved_right"]

    def number(label: str) -> int:
        return int(table_row(CASE_STUDY, label)[0].replace(",", ""))

    assert number("Printed on the documents, or invented by the model") == approved["of"]
    assert number("Approved without a person") == approved["right"]
    assert number("Left for a person") == approved["of"] - approved["right"]
    wrong = number("of those, wrong catalog item") + number("of those, wrong quantity")
    assert wrong == right["of"] - right["right"]


def test_the_case_study_shows_the_real_decisions() -> None:
    script = ROOT / "scripts" / "trace_document.py"
    spec = importlib.util.spec_from_file_location("trace_document", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    traced = module.trace("doc-0015")
    assert len(traced) == 7
    for number, (truth, made) in enumerate(traced, 1):
        read, decision, _ = table_row(CASE_STUDY, str(number))
        assert read == f"`{made.line.original.description}`"
        assert decision == (f"Approved: {made.item.sku}" if made.approved else "Review")
        assert made.item.sku == truth.catalog_sku  # also the first suggestion on review lines
        assert not made.approved or made.line.quantity == truth.quantity
