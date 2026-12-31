import re
from pathlib import Path
from typing import Any

import pytest

README = Path(__file__).parents[2] / "README.md"


@pytest.mark.gpu
def test_the_python_in_the_readme_runs_and_does_what_it_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)
    assert blocks
    monkeypatch.chdir(tmp_path)
    ran: dict[str, Any] = {}
    for block in blocks:
        exec(block, ran)  # noqa: S102
    assert (tmp_path / "braid.png").stat().st_size
    assert ran["fishtail"].receipt.recomputed == ("weave", "mesh")
    assert ran["bent"].receipt.recomputed == ("draw", "weave", "mesh")
