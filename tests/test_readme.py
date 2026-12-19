import contextlib
import io
import re
from pathlib import Path

import pytest

README = (Path(__file__).parent.parent / "README.md").read_text()


def block(section: str, language: str = "python") -> str:
    match = re.search(rf"^## {re.escape(section)}$.*?```{language}\n(.*?)```", README, re.DOTALL | re.MULTILINE)
    assert match
    return match.group(1)


def run(code: str) -> None:
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {})  # noqa: S102
    expected = [line.split("# ")[1] for line in code.splitlines() if line.startswith("print(")]
    assert expected
    assert printed.getvalue().splitlines() == expected


def test_new_core_example_prints_what_it_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    run(block("The new core"))


def test_legacy_example_prints_what_it_says(sample_glb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(sample_glb.parent)
    run(block("Quick start (`kata.legacy`)"))
