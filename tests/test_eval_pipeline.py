from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
from evalwatch import compare, load_scores

from docmatch.decide import Matcher
from docmatch.models import CatalogItem, Document, LineItem, Party
from docmatch.stats import wilson

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_pipeline.py"


@pytest.fixture(scope="module")
def pipeline() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eval_pipeline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def item(sku: str, name: str) -> CatalogItem:
    return CatalogItem(sku, name, "", name.split()[0], "", {}, "each", 1, 1.0)


MATCHER = Matcher(
    [item("OFS-10001", "Orvane Gel Pen Blue"), item("ITA-20001", "Brevik Wireless Mouse Grey")]
)
PEN = LineItem("Orvane Gel Pen Blue", 2, "each", catalog_sku="OFS-10001")
MOUSE = LineItem("Brevik Wireless Mouse Grey", 1, "each", catalog_sku="ITA-20001")


def document(*lines: LineItem) -> Document:
    return Document(
        "doc-1", "invoice", "clean", "test", "1", "2026-01-01", "USD", Party("B"), None, list(lines)
    )


def scores(pipeline: ModuleType, truth: Document, read: Document | None):
    pairs = pipeline.line_cases(truth, read, MATCHER)
    return pipeline.evaluate("lines", pairs, pipeline.LINE_SCORERS)[1]


def test_a_missed_line_counts_against_the_matching(pipeline: ModuleType) -> None:
    report = scores(pipeline, document(PEN, MOUSE), document(PEN))
    assert report["doc-1/1"]["recall@1"].passed and report["doc-1/1"]["approved"].passed
    assert report["doc-1/2"]["recall@1"].value == 0
    assert not report["doc-1/2"]["approved"].passed


def test_a_document_that_could_not_be_read_finds_nothing(pipeline: ModuleType) -> None:
    report = scores(pipeline, document(PEN, MOUSE), None)
    assert [c["recall@1"].value for c in report.cases] == [0, 0]


@pytest.mark.parametrize(
    ("truth", "read", "case"),
    [
        (document(PEN), document(replace(PEN, quantity=3)), "doc-1/1"),
        (document(replace(PEN, catalog_sku=None)), document(PEN), "doc-1/1"),
        (document(PEN), document(PEN, MOUSE), "doc-1/extra-2"),
    ],
    ids=["wrong quantity", "not in the catalog", "invented line"],
)
def test_wrong_approvals_are_failures(
    pipeline: ModuleType, truth: Document, read: Document, case: str
) -> None:
    score = scores(pipeline, truth, read)[case]["not_wrongly_approved"]
    assert score.passed is False and score.reason


def test_a_line_that_starts_being_approved_wrongly_fails_the_check(
    pipeline: ModuleType, tmp_path: Path
) -> None:
    truth = document(replace(PEN, description="Gel Pen Blue", catalog_sku="ITA-20001"))
    waiting = scores(pipeline, truth, document(replace(PEN, description="Gel Pen Blue")))
    assert not waiting["doc-1/1"]["approved"].passed
    pipeline.save(waiting, tmp_path / "scores.json")
    saved = load_scores(tmp_path / "scores.json")
    gated = pipeline.GATED["lines"]
    assert compare(saved, waiting, scorers=gated, gate="any").passed
    approved = scores(pipeline, truth, document(replace(PEN, description="Orvane Gel Pen Blue")))
    assert approved["doc-1/1"]["approved"].passed
    assert not compare(saved, approved, scorers=gated, gate="any").passed


def test_wilson_interval() -> None:
    assert wilson(0, 0) is None
    assert wilson(1382, 1389) == pytest.approx((0.98963, 0.99756), abs=1e-5)
    low, high = wilson(10, 10)
    assert low < 0.75 and high == 1.0
