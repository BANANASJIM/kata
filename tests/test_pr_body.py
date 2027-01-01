"""Check what `tools/dev/pr_body.py` lets through."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (ROOT / ".github" / "pull_request_template.md").read_text()
GOOD = """# What changed and why

Hair keeps its color.

## Pictures

![Brown hair](https://github.com/user-attachments/assets/1)

## Diagram

```mermaid
flowchart LR
  A --> B
```

## Checks

- **Not checked:** nothing known

## Review

- [ ] English only
"""
PICTURE = "![Brown hair](https://github.com/user-attachments/assets/1)"


def _check(body: str, folder: Path) -> str:
    path = folder / "body.md"
    path.write_text(body)
    command = [sys.executable, str(ROOT / "tools" / "dev" / "pr_body.py"), str(path)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
    assert bool(done.returncode) == bool(done.stderr)
    return done.stderr


def test_a_filled_body_passes(tmp_path: Path) -> None:
    assert not _check(GOOD, tmp_path)
    assert not _check(GOOD.replace(PICTURE, "None: only the build changed"), tmp_path)
    assert not _check(GOOD.replace(PICTURE, "- **None** - only the build changed"), tmp_path)
    assert not _check(GOOD.replace("- **Not checked:** nothing known", "**Not checked**:\n\n- the GPU tests"), tmp_path)
    (tmp_path / "hair.png").touch()
    assert not _check(GOOD.replace(PICTURE, "![Brown hair](hair.png)"), tmp_path)


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ("", '"Review" is missing or empty'),
        (TEMPLATE, '"Pictures" is missing or empty'),
        (GOOD.replace("## Diagram", "## Drawing"), '"Diagram" is missing or empty'),
        (GOOD.replace("Hair keeps its color.", "<!-- why -->"), '"What changed and why" is missing or empty'),
        (GOOD.replace(PICTURE, "N/A"), '"Pictures" needs a picture'),
        (GOOD.replace(PICTURE, "![Brown hair](hair.png)"), "hair.png is not uploaded"),
        (GOOD.replace("  A --> B\n", "").replace("flowchart LR", ""), '"Diagram" needs a mermaid block'),
        (GOOD.replace("nothing known", ""), '"Checks" needs something'),
    ],
)
def test_a_gap_is_named(body: str, said: str, tmp_path: Path) -> None:
    assert said in _check(body, tmp_path)
