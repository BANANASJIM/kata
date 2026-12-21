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
    for mod_name in kata.algorithms.__all__:
        assert f"### `kata.algorithms.{mod_name}`" in expected

    assert SKILL_PATH.exists(), f"{SKILL_PATH} is missing; run 'pixi run generate-skill'"
    actual = SKILL_PATH.read_text(encoding="utf-8")
    assert actual == expected, "Skill file is out of date; run 'pixi run generate-skill'"
