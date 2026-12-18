import contextlib
import io
import re
from pathlib import Path

import pytest

README = (Path(__file__).parent.parent / "README.md").read_text()


def block(language: str) -> str:
    match = re.search(rf"```{language}\n(.*?)```", README, re.DOTALL)
    assert match
    return match.group(1)


def test_python_example_prints_what_it_says(sample_glb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(sample_glb.parent)
    code = block("python")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {})  # noqa: S102
    expected = [line.split("# ")[1] for line in code.splitlines() if line.startswith("print(")]
    assert printed.getvalue().splitlines() == expected
