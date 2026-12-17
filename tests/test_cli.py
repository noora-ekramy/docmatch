import subprocess
import sys
from pathlib import Path

import pytest

from docmatch import __version__
from docmatch.cli import main

DATA = Path(__file__).resolve().parents[1] / "data"


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"docmatch {__version__}"


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: docmatch" in capsys.readouterr().out


def test_runs_as_module() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "docmatch", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.startswith("docmatch ")


def test_synth_writes_a_small_dataset(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "data"
    assert main(["synth", "--out", str(out), "--catalog-size", "200", "--documents", "6"]) == 0
    assert (out / "catalog.csv").exists()
    assert len((out / "documents.jsonl").read_text().splitlines()) == 6
    assert len(list((out / "pdfs").glob("*.pdf"))) == 6
    assert "200 catalog items, 6 documents" in capsys.readouterr().out


def test_synth_without_pdfs(tmp_path) -> None:
    out = tmp_path / "data"
    assert main(["synth", "--out", str(out), "--documents", "3", "--no-pdfs"]) == 0
    assert not (out / "pdfs").exists()


@pytest.mark.parametrize(
    "args", [["--documents", "0"], ["--catalog-size", "0"], ["--catalog-size", "999999"]]
)
def test_synth_rejects_bad_sizes(tmp_path, args, capsys) -> None:
    assert main(["synth", "--out", str(tmp_path), *args]) == 2
    assert "error:" in capsys.readouterr().out


def test_ingest_prints_each_page(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    from docmatch.models import read_documents
    from docmatch.synthetic.render import build_pdf

    doc = next(d for d in read_documents(DATA / "documents.jsonl") if d.style == "noisy")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(doc))
    assert main(["ingest", str(pdf)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("--- page 1 (text, ")
    assert doc.number in out


def test_ingest_json(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from docmatch.models import read_documents
    from docmatch.synthetic.render import build_pdf

    doc = read_documents(DATA / "documents.jsonl")[0]
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(build_pdf(doc))
    assert main(["ingest", str(pdf), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["pages"][0]["method"] == "text"
    assert data["pages"][0]["segments"][0]["text"]


def test_ingest_reports_missing_and_broken_files(tmp_path, capsys) -> None:
    assert main(["ingest", str(tmp_path / "nope.pdf")]) == 2
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    assert main(["ingest", str(broken)]) == 1
    assert "not a readable PDF" in capsys.readouterr().out


def test_extract_missing_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["extract", str(tmp_path / "nope.pdf")]) == 2
    assert "not found" in capsys.readouterr().out


def test_extract_without_a_model_server_explains(capsys: pytest.CaptureFixture[str]) -> None:
    sample = Path(__file__).resolve().parents[1] / "docs" / "samples" / "clean-doc-0013.pdf"
    assert main(["extract", str(sample), "--base-url", "http://127.0.0.1:9/v1"]) == 1
    assert "llama-server" in capsys.readouterr().out
