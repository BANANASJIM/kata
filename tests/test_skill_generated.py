"""Verify `.agents/skills/kata/SKILL.md` stays in sync with `tools/dev/generate_skill.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import kata

if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATOR_PATH = REPO_ROOT / "tools" / "dev" / "generate_skill.py"
SKILL_PATH = REPO_ROOT / ".agents" / "skills" / "kata" / "SKILL.md"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("kata_generate_skill", GENERATOR_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_skill_matches_live_code() -> None:
    generator = _load_generator()
    expected = generator.render_skill()
    assert isinstance(expected, str)
    assert expected.startswith("---\nname: kata\n")
    assert expected.endswith("\n")
    assert "transfer_proxy_normals" in expected
    margin = kata.spec("uv_pack")["parameters"]["margin"]
    row = next(line for line in expected.splitlines() if line.startswith("| `uv_pack` |"))
    assert f"margin: {margin['type']} {margin['range']}" in row
    for mod_name in kata.algorithms.__all__:
        assert f"### `kata.algorithms.{mod_name}`" in expected

    assert SKILL_PATH.exists(), f"{SKILL_PATH} is missing; run 'pixi run generate-skill'"
    actual = SKILL_PATH.read_text(encoding="utf-8")
    assert actual == expected, "Skill file is out of date; run 'pixi run generate-skill'"


def test_sheet_strip_example_runs_as_written() -> None:
    example = SKILL_PATH.read_text(encoding="utf-8").split("## Replay a strip from two rails", 1)[1]
    code = example.split("```python\n", 1)[1].split("```", 1)[0]
    ran: dict[str, object] = {}
    exec(code, ran)  # noqa: S102
    strip = ran["strip"]
    assert isinstance(strip, kata.Geometry)
    assert len(strip.point["id"]) == 32
    assert len(strip.face["id"]) == 30
