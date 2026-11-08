import subprocess
import sys

import pytest

from recsysup import cli


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    assert "usage: recsysup" in capsys.readouterr().out


def test_module_entry_point_shows_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "recsysup.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage: recsysup" in result.stdout
