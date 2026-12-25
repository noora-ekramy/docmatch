"""Score the whole pipeline with evalwatch, from PDF to approved lines.

    uv run python scripts/eval_pipeline.py            # writes results/pipeline/
    uv run python scripts/eval_pipeline.py --check    # fails if a case that was right is now wrong

Uses the extractions saved by scripts/eval_extract.py, so no model is needed and the result
is the same every time. There are two test sets, because the questions differ:

documents   one case per document: was it read correctly?
lines       one case per line that was printed, plus one per line the model invented: was the
            right catalog item found, and was it right to approve the line?

A line the extraction missed is a case with nothing found, so it counts against the matching.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evalwatch import (
    CaseResult,
    Dataset,
    RecallAtK,
    RunResult,
    Score,
    ScoreReport,
    TestCase,
    compare,
    load_scores,
    score,
)

from docmatch.decide import Matcher
from docmatch.extract import PROMPT_VERSION
from docmatch.extract_eval import DocScore, align, same, score_document, summarise
from docmatch.models import Document, read_catalog, read_documents
from docmatch.stats import wilson

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pipeline"
STYLES = ("clean", "noisy", "scan", "all")


class FromMetadata:
    """Score a value between 0 and 1 worked out while building the run."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, case: TestCase, result: CaseResult) -> Score:
        value = result.metadata[self.name]
        reason = result.metadata.get("reason", "") if value < 1 else ""
        return Score(self.name, float(value), value == 1, reason)


DOCUMENT_SCORERS = [FromMetadata("line_fields_f1"), FromMetadata("header_right")]
LINE_SCORERS = [
    RecallAtK(1),
    RecallAtK(5),
    FromMetadata("approved"),
    FromMetadata("not_wrongly_approved"),
]
# Approving fewer lines is a trade-off, not a mistake, so it doesn't fail the check. Every
# line gets a not_wrongly_approved score, so one that starts being approved wrongly is caught.
GATED = {
    "documents": ["line_fields_f1", "header_right"],
    "lines": ["recall@1", "recall@5", "not_wrongly_approved"],
}


def document_case(truth: Document, record: dict[str, Any]) -> tuple[TestCase, CaseResult, DocScore]:
    read = None if record["document"] is None else Document.from_dict(record["document"])
    scored = score_document(truth, read, flagged=bool(record["problems"]))
    f1 = summarise([scored])["line_field_f1"]
    wrong = [name for name, ok in scored.header.items() if not ok]
    case = TestCase(truth.doc_id, truth.doc_id, tags=(truth.style, truth.kind))
    result = CaseResult(
        truth.doc_id,
        model=None,
        input_tokens=record["input_tokens"],
        output_tokens=record["output_tokens"],
        error=record["error"],
        metadata={
            "line_fields_f1": f1,
            "header_right": 1 - len(wrong) / len(scored.header),
            "reason": f"header fields wrong: {', '.join(wrong) or 'none'}",
        },
    )
    return case, result, scored


def line_cases(
    truth: Document, read: Document | None, matcher: Matcher
) -> list[tuple[TestCase, CaseResult]]:
    lines = [] if read is None else read.lines
    decisions = [] if read is None else matcher.document(read)
    pairs = dict(align(truth.lines, lines))
    cases = []
    for i, want in enumerate(truth.lines):
        case = TestCase(
            f"{truth.doc_id}/{i + 1}",
            want.description,
            relevant_ids=(want.catalog_sku,) if want.catalog_sku else (),
            tags=(truth.style, "in_catalog" if want.catalog_sku else "not_in_catalog"),
        )
        if i not in pairs:
            meta = {"approved": 0, "not_wrongly_approved": 1, "reason": "line not found"}
            cases.append((case, CaseResult(case.id, metadata=meta)))
            continue
        got = decisions[pairs[i]]
        item_ok = got.item is not None and got.item.sku == want.catalog_sku
        quantity_ok = same("quantity", want.quantity, got.line.quantity)
        if not got.approved:
            reason = " ".join(got.reasons)
        elif not item_ok:
            reason = f"approved as {got.item.sku}, should be {want.catalog_sku}"
        else:
            reason = f"quantity read as {got.line.quantity:g}, printed {want.quantity:g}"
        meta = {
            "approved": int(got.approved),
            "not_wrongly_approved": int(not got.approved or (item_ok and quantity_ok)),
            "reason": reason,
        }
        found = tuple(c.item.sku for c in got.candidates)
        output = got.line.original.description
        cases.append((case, CaseResult(case.id, output, retrieved_ids=found, metadata=meta)))
    for j in sorted(set(range(len(lines))) - set(pairs.values())):
        case = TestCase(f"{truth.doc_id}/extra-{j + 1}", "", tags=(truth.style, "invented"))
        meta = {
            "approved": int(decisions[j].approved),
            "not_wrongly_approved": int(not decisions[j].approved),
            "reason": "this line is not on the document",
        }
        cases.append((case, CaseResult(case.id, lines[j].description, metadata=meta)))
    return cases


def evaluate(
    name: str, pairs: Sequence[tuple[TestCase, CaseResult]], scorers: Sequence[Any]
) -> tuple[Dataset, ScoreReport]:
    dataset = Dataset(f"docmatch-{name}", tuple(case for case, _ in pairs))
    # Nothing is run here, so there is no start time; a fixed one keeps the files identical.
    run = RunResult(dataset.name, "saved extractions", tuple(result for _, result in pairs))
    return dataset, score(run, dataset, scorers)


def save(report: ScoreReport, path: Path) -> None:
    """Like ``report.save``, but one case per line: a third of the size, and readable diffs."""
    data = json.loads(report.save(path).read_text())
    for case in data["cases"]:
        for s in case["scores"]:
            del s["details"]
    cases = ",\n".join(json.dumps(case, ensure_ascii=False) for case in data.pop("cases"))
    head = json.dumps(data, ensure_ascii=False)[:-1]
    path.write_text(f'{head}, "cases": [\n{cases}\n]}}\n')


def share(part: int, whole: int) -> dict[str, Any]:
    return {"right": part, "of": whole, "share": part / whole, "interval_95": wilson(part, whole)}


def summary(
    documents: Dataset,
    lines: Dataset,
    report: ScoreReport,
    scores: list[DocScore],
    records: dict[str, Any],
) -> dict[str, Any]:
    by_id = {c.case_id: c for c in report.cases}
    out = {}
    for style in STYLES:
        docs = [s for s in scores if style in (s.style, "all")]
        cases = [c for c in lines if style in (*c.tags, "all")]
        got = [by_id[c.id] for c in cases]
        found = [s for s in (g["recall@1"] for g in got) if not s.skipped]
        near = [s for s in (g["recall@5"] for g in got) if not s.skipped]
        approved = [g for g in got if g["approved"].passed]
        extraction = summarise(docs)
        touchless = [
            all(by_id[c.id]["approved"].passed for c in cases if c.id.split("/")[0] == d.doc_id)
            for d in docs
        ]
        tokens = [records[d.doc_id] for d in docs]
        out[style] = {
            "documents": len(docs),
            "lines": len(cases),
            "extraction_f1": extraction["line_field_f1"],
            "right_item_first": share(sum(s.passed for s in found), len(found)),
            "right_item_in_top_5": share(sum(s.passed for s in near), len(near)),
            "approved": share(len(approved), len(cases)),
            "approved_right": share(
                sum(g["not_wrongly_approved"].passed for g in approved), len(approved)
            ),
            "documents_fully_approved": share(sum(touchless), len(docs)),
            "input_tokens_per_document": sum(r["input_tokens"] for r in tokens) / len(docs),
            "output_tokens_per_document": sum(r["output_tokens"] for r in tokens) / len(docs),
        }
    return out


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def markdown(result: dict[str, Any], speed: dict[str, Any] | None) -> str:
    groups = [result["groups"][style] for style in STYLES]

    def row(label: str, cells: list[str]) -> str:
        return f"| {label} | " + " | ".join(cells) + " |"

    def shares(key: str) -> list[str]:
        return [pct(g[key]["share"]) for g in groups]

    low, high = groups[-1]["approved_right"]["interval_95"]
    rows = [
        f"# Pipeline results: {result['model']}, test documents",
        "",
        "Written by `scripts/eval_pipeline.py`, scored with "
        "[evalwatch](https://github.com/noora-ekramy/evalwatch). Everything starts from the PDF, "
        "so mistakes in reading count against the later steps too.",
        "",
        row("", ["Clean PDFs", "Supplier-style PDFs", "Scans", "All"]),
        "| --- |" + " ---: |" * 4,
        row("Documents", [str(g["documents"]) for g in groups]),
        row("Lines", [str(g["lines"]) for g in groups]),
        row("Extraction F1, line fields", [pct(g["extraction_f1"]) for g in groups]),
        row("Right catalog item first", shares("right_item_first")),
        row("Right catalog item in the top 5", shares("right_item_in_top_5")),
        row("Lines approved without a person", shares("approved")),
        row("Approved lines that were right", shares("approved_right")),
        row("Documents with every line approved", shares("documents_fully_approved")),
        row("Input tokens per document", [f"{g['input_tokens_per_document']:.0f}" for g in groups]),
        row(
            "Output tokens per document", [f"{g['output_tokens_per_document']:.0f}" for g in groups]
        ),
    ]
    if speed:
        timed = [speed["groups"][style] for style in STYLES]
        rows += [
            row("Median seconds per document", [f"{g['median_seconds']:.1f}" for g in timed]),
            row("Seconds per line", [f"{g['seconds_per_line']:.1f}" for g in timed]),
        ]
    rows += [
        "",
        "## Reading the table",
        "",
        "- Lines are the ones printed on the documents, plus any the model invented. A line the "
        "model missed counts as not matched and not approved. (`results/decisions` leaves missed "
        "lines out, so its approved share is slightly higher.)",
        "- *Right catalog item* covers the lines whose product is in the catalog.",
        "- *Approved lines that were right* needs both the item and the quantity to be right. "
        f"Over all documents the 95% interval is {pct(low)} to {pct(high)}.",
        "- The model runs locally, so there is no API cost. The token counts are there to work "
        "out what a hosted model would cost.",
    ]
    if speed:
        rows.append(
            f"- Speed is from {speed['groups']['all']['documents']} of the test documents, picked "
            f"at random and read one at a time on a {speed['machine']} "
            "(`scripts/eval_speed.py`). Accuracy is from all of them."
        )
    rows += [
        "",
        "The per-case scores are in `documents.scores.json` and `lines.scores.json`. "
        "CI runs `scripts/eval_pipeline.py --check`, which scores the current code on the saved "
        "extractions and fails if a case that was right is now wrong.",
        "",
    ]
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-9b", help="whose extractions to use")
    parser.add_argument("--check", action="store_true", help="compare with the saved scores")
    args = parser.parse_args()

    path = ROOT / "results" / "extraction" / args.model / "test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = {r["doc_id"]: r for r in rows if r["prompt_version"] == PROMPT_VERSION}
    truths = [d for d in read_documents(ROOT / "data" / "documents.jsonl") if d.split == "test"]
    if missing := [d.doc_id for d in truths if d.doc_id not in records]:
        parser.error(f"{len(missing)} test documents have no saved extraction in {path}")

    matcher = Matcher(read_catalog(ROOT / "data" / "catalog.csv"))
    document_pairs, line_pairs, doc_scores = [], [], []
    for truth in truths:
        record = records[truth.doc_id]
        case, result, scored = document_case(truth, record)
        document_pairs.append((case, result))
        doc_scores.append(scored)
        read = None if record["document"] is None else Document.from_dict(record["document"])
        line_pairs += line_cases(truth, read, matcher)
    documents, document_report = evaluate("documents", document_pairs, DOCUMENT_SCORERS)
    lines, line_report = evaluate("lines", line_pairs, LINE_SCORERS)
    reports = {"documents": document_report, "lines": line_report}

    if args.check:
        failed = False
        for name, report in reports.items():
            saved = load_scores(OUT / f"{name}.scores.json")
            result = compare(saved, report, scorers=GATED[name], gate="any")
            print(f"{name}\n{result.format()}\n")
            failed |= not result.passed
        return int(failed)

    result = {
        "model": args.model,
        "split": "test",
        "groups": summary(documents, lines, line_report, doc_scores, records),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, report in reports.items():
        save(report, OUT / f"{name}.scores.json")
    (OUT / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    speed_file = OUT / "speed.json"
    speed = json.loads(speed_file.read_text()) if speed_file.is_file() else None
    text = markdown(result, speed)
    (OUT / "README.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
