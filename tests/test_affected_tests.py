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
        "library/head.start/4/content.json",
        "tests/core/tool_asks.json",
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
    assert affected_tests.affected(["docs/any.md", path]) == {"tests"}


def test_a_page_runs_the_tests_that_read_it() -> None:
    docs = (path.relative_to(ROOT).as_posix() for path in (ROOT / "docs").rglob("*.*"))
    assert not affected_tests.affected([*docs])
    assert "tests/integration/test_readme.py" in affected_tests.affected(["README.md"])
    assert "tests/test_skill_generated.py" in affected_tests.affected([".agents/skills/kata/SKILL.md"])


@pytest.mark.parametrize(
    "path",
    [
        "crates/kata-uipc/worker/uipc_worker.py",
        "python/kata/_kata.pyi",
        "python/kata/core/attributes.json",
        "assets/hair.json",
        "rust-toolchain.toml",
        "pixi.lock",
        ".github/workflows/ci.yml",
    ],
)
def test_what_the_extension_is_built_from(path: str) -> None:
    assert affected_tests.is_native(path)


@pytest.mark.parametrize("path", ["python/kata/algorithms/hair.py", "crates/kata-lib/README.md", "tests/core/toy.py"])
def test_what_the_extension_is_not_built_from(path: str) -> None:
    assert not affected_tests.is_native(path)


def test_only_the_generated_page_is_code() -> None:
    assert affected_tests.is_code(".agents/skills/kata/SKILL.md")
    assert not affected_tests.is_code(".agents/skills/kata-hair/SKILL.md")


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
