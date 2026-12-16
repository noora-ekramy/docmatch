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
