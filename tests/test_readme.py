import contextlib
import io
import os
import re
import subprocess
from pathlib import Path
from typing import Any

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


def test_shell_example_runs(sample_glb: Path, cargo_metadata: dict[str, Any]) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug"
    env = {**os.environ, "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}"}
    sample_glb.with_name("out.glb").write_bytes(sample_glb.read_bytes())
    outputs = [
        subprocess.run(  # noqa: S603
            ["bash", "-c", line],  # noqa: S607
            cwd=sample_glb.parent,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        for line in block("sh").splitlines()
    ]
    assert outputs[0].stdout.split() == ["path", "body", "hair.bangs", "hair.tail"]
    assert outputs[1].stdout.splitlines()[0] == "0.0,1.5,0.0"
