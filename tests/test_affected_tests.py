"""Check which tests `tools/dev/affected_tests.py` picks for a change."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("affected_tests", ROOT / "tools" / "dev" / "affected_tests.py")
assert spec is not None
assert spec.loader is not None
affected_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(affected_tests)


@pytest.mark.parametrize(
    "path",
    [
        "crates/kata-lib/src/lib.rs",
        "assets/hair.json",
        "pixi.lock",
        ".github/workflows/ci.yml",
        "tests/conftest.py",
        "python/kata/__init__.py",
        "python/kata/core/evaluate.py",
        "python/kata/view/__init__.py",
        "python/kata/not_there_any_more.py",
    ],
)
def test_what_everything_rests_on_runs_everything(path: str) -> None:
    assert affected_tests.affected(["docs/overview.md", path]) == {"tests"}


def test_documentation_runs_nothing_but_the_check_of_the_generated_page() -> None:
    assert not affected_tests.affected(["README.md", "docs/images/hero.webp", ".github/workflows/docs.yml"])
    assert affected_tests.affected([".agents/skills/kata/SKILL.md"]) == {"tests/test_skill_generated.py"}


def test_a_tool_runs_the_tests_that_name_it() -> None:
    assert "tests/test_pr_body.py" in affected_tests.affected(["tools/dev/pr_body.py"])
    assert "tests/io/test_export.py" in affected_tests.affected(["tools/vrm-validator/package.json"])


def test_an_algorithm_runs_the_tests_that_use_it() -> None:
    found = affected_tests.affected(["python/kata/algorithms/hair.py"])
    assert {"tests/algorithms/test_hair.py", "tests/integration/test_skills.py", "tests/core"} <= found
    assert "tests/algorithms/test_simulate.py" not in found
    kernel = affected_tests.affected(["python/kata/kernels/stroke/draw.py"])
    assert "tests/algorithms/test_face.py" in kernel, "through the algorithm that calls the kernel"


def test_a_test_or_a_helper_of_tests_runs_what_imports_it() -> None:
    assert "tests/algorithms/test_rig.py" in affected_tests.affected(["tests/algorithms/test_rig.py"])
    assert "tests/algorithms/test_hair.py" in affected_tests.affected(["tests/core/toy.py"])
