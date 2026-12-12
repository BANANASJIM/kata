import contextlib
import io
import os
import re
import shutil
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
    path = f"{binary}{os.pathsep}{os.environ['PATH']}"
    bash = shutil.which("bash", path=path)
    assert bash
    sample_glb.with_name("out.glb").write_bytes(sample_glb.read_bytes())
    outputs = [
        subprocess.run(  # noqa: S603
            [bash, "-o", "pipefail", "-c", line],
            cwd=sample_glb.parent,
            env={**os.environ, "PATH": path},
            capture_output=True,
            text=True,
            check=False,
        )
        for line in block("sh").splitlines()
    ]
    assert [(o.returncode, o.stderr) for o in outputs] == [(0, "")] * len(outputs)
    assert outputs[0].stdout.split() == ["path", "body", "hair.bangs", "hair.tail"]
    assert outputs[1].stdout.splitlines()[0] == "0.0,1.5,0.0"
