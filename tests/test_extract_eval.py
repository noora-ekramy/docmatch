from typing import Any

from docmatch.extract_eval import align, score_document, summarise
from docmatch.models import Document, LineItem, Party


def _doc(lines: list[LineItem], **kw: Any) -> Document:
    fields: dict[str, Any] = {
        "doc_id": "d",
        "kind": "invoice",
        "style": "noisy",
        "split": "test",
        "number": "INV-1",
        "date": "2026-01-01",
        "currency": "SAR",
        "buyer": Party("Acme", ["1 Example Plaza"]),
        "seller": Party("Helio"),
        "lines": lines,
        "subtotal": 10.0,
        "tax_rate": 0.15,
        "tax": 1.5,
        "total": 11.5,
    }
    fields.update(kw)
    return Document(**fields)


PEN = LineItem("Orvane Gel Pen Blue", 2, "EA", 1.5, 3.0, "OFS-1")
TAPE = LineItem("Teskel PTFE Tape 12 mm", 1, "PK", 7.0, 7.0)
BOOTS = LineItem("Safety Boots 45 Steel Toe", 1, "pair", 40.0, 40.0)


def test_identical_documents_score_perfectly() -> None:
    truth = _doc([PEN, TAPE])
    predicted = _doc([PEN, TAPE], buyer=Party("ACME"))  # address and case ignored
    score = score_document(truth, predicted)
    assert score.all_right
    summary = summarise([score])
    assert summary["line_field_f1"] == 1.0
    assert summary["documents_all_right"] == 1.0


def test_alignment_survives_a_missed_line() -> None:
    assert align([PEN, BOOTS, TAPE], [PEN, TAPE]) == [(0, 0), (2, 1)]


def test_alignment_needs_similar_descriptions() -> None:
    assert align([PEN], [LineItem("Hammer", 1, "EA")]) == []


def test_ocr_misread_counts_as_wrong_value() -> None:
    misread = LineItem("Orvane Gel Pen Blue", 2, "EA", 1.5, 0.0, "OFS-1")
    score = score_document(_doc([PEN]), _doc([misread]))
    assert score.lines.tp == 1
    assert score.lines_exact == 0
    amount = score.line_fields["amount"]
    assert (amount.tp, amount.fp, amount.fn) == (0, 1, 1)
    assert score.line_fields["quantity"].tp == 1


def test_codes_compare_without_spaces_and_case() -> None:
    truth = LineItem("Orvane Gel Pen Blue", 2, "EA", 1.5, 3.0, "CLN 51472")
    read = LineItem("Orvane Gel Pen Blue", 2, "EA", 1.5, 3.0, "cln51472")
    other = LineItem("Orvane Gel Pen Blue", 2, "EA", 1.5, 3.0, "CLN-51472")
    assert score_document(_doc([truth]), _doc([read])).line_fields["code"].tp == 1
    assert score_document(_doc([truth]), _doc([other])).line_fields["code"].tp == 0


def test_invented_code_is_a_false_positive() -> None:
    invented = LineItem("Teskel PTFE Tape 12 mm", 1, "PK", 7.0, 7.0, "TESKEL")
    code = score_document(_doc([TAPE]), _doc([invented])).line_fields["code"]
    assert (code.tp, code.fp, code.fn) == (0, 1, 0)


def test_missed_and_invented_lines() -> None:
    score = score_document(_doc([PEN, BOOTS]), _doc([PEN, TAPE]))
    assert (score.lines.tp, score.lines.fp, score.lines.fn) == (1, 1, 1)
    description = score.line_fields["description"]
    assert (description.tp, description.fp, description.fn) == (1, 1, 1)
    assert not score.lines_right


def test_failed_extraction_misses_everything() -> None:
    score = score_document(_doc([PEN, TAPE]), None)
    assert score.failed and score.lines.fn == 2
    assert not score.header["number"]
    summary = summarise([score])
    assert summary["failed"] == 1
    assert summary["line_field_f1"] == 0.0


def test_header_fields_and_flag_statistics() -> None:
    right = score_document(_doc([PEN]), _doc([PEN]), flagged=False)
    wrong_total = score_document(_doc([PEN]), _doc([PEN], total=1.5), flagged=True)
    false_alarm = score_document(_doc([PEN]), _doc([PEN]), flagged=True)
    assert not wrong_total.header["total"] and wrong_total.lines_right
    summary = summarise([right, wrong_total, false_alarm])
    assert summary["header"]["total"] == 2 / 3
    assert summary["documents_all_right"] == 2 / 3
    assert summary["flagged"] == 2
    assert summary["flag_recall"] == 1.0
    assert summary["flag_precision"] == 0.5
