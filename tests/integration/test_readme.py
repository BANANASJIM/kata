import re
import shutil
from pathlib import Path
from typing import Any

import pytest

import kata

ROOT = Path(__file__).parents[2]


@pytest.mark.gpu
def test_the_python_in_the_readme_runs_and_does_what_it_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.DOTALL)
    assert blocks
    shutil.copytree(ROOT / "library", tmp_path / "library")  # the examples run from the root of the clone
    monkeypatch.chdir(tmp_path)
    ran: dict[str, Any] = {}
    for block in blocks:
        exec(block, ran)  # noqa: S102
    assert (tmp_path / "braid.png").stat().st_size
    assert ran["fishtail"].receipt.recomputed == ("weave", "mesh")
    assert ran["bent"].receipt.recomputed == ("draw", "weave", "mesh")
    assert (tmp_path / "face.png").stat().st_size
    library = ran["library"]
    nelly: Any = kata.Character(library).use(library.get("head.start_nelly"), id="start")
    raised = (ran["head"]["start/cage"].point["position"] - nelly["start/cage"].point["position"])[:, 1]
    assert 0.002 < raised.max() < 0.01, "the upper lids did not go up"
