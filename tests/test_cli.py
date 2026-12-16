import subprocess
import sys

import pytest

from docmatch import __version__
from docmatch.cli import main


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
