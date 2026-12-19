"""The decoupling rules of the core, held by reading its source."""

import ast
from pathlib import Path
from typing import Any

import pytest

import kata

ROOT = Path(kata.__file__).parent
ALLOWED = {
    "events": set(),
    "record": {"events", "value", "packing", "kernels"},
    "error": set(),
    "standard": set(),
    "value": {"standard"},
    "packing": {"value", "standard"},
    "transfer": {"standard", "value"},
    "store": {"value"},
    "asset": {"value", "error"},
    "algorithm": {"value", "asset"},
    "recipe": {"error"},
    "evaluate": {"recipe", "algorithm", "asset", "store", "value", "error"},
    "receipt": {"value"},
    "character": {
        "events",
        "standard",
        "value",
        "store",
        "asset",
        "algorithm",
        "recipe",
        "evaluate",
        "receipt",
        "error",
    },
    "io": {"events", "value", "packing", "recipe", "store", "kernels"},
    "view": {"events", "value", "packing", "kernels"},
    "algorithms": {"algorithm", "value", "packing", "kernels", "transfer"},
    "kernels": {"_kata"},
}
ORCHESTRATION = ["events", "recipe", "evaluate", "receipt", "character", "store"]
DOMAIN_WORDS = ["bone", "muscle", "skin", "eye", "hair", "cloth", "garment", "face", "head", "body", "joint"]


def _files(component: str) -> list[Path]:
    single = ROOT / f"{component}.py"
    return [single] if single.exists() else sorted((ROOT / component).rglob("*.py"))


def _imports(file: Path) -> set[str]:
    """The kata components a file imports."""
    found = set()
    for node in ast.walk(ast.parse(file.read_text())):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] if node.module != "kata" else [f"kata.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        found |= {name.split(".")[1] for name in names if name.startswith("kata.")}
    return found


@pytest.mark.parametrize("component", ALLOWED)
def test_a_component_imports_only_what_it_may(component: str) -> None:
    for file in _files(component):
        assert _imports(file) - {component} <= ALLOWED[component], file.name


def test_every_component_is_listed() -> None:
    present = {path.stem for path in ROOT.iterdir() if path.suffix == ".py" or path.is_dir()}
    assert present - {"__init__", "__pycache__"} == set(ALLOWED)


@pytest.mark.parametrize("component", ORCHESTRATION)
def test_orchestration_names_no_algorithm_and_no_domain(component: str) -> None:
    source = _files(component)[0].read_text()
    words = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    words |= {node.attr for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Attribute)}
    strings = [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    quoted = {
        word.strip("'\"")
        for text in strings
        if not text.startswith(('"""', "The ", "A ", "One "))
        for word in text.split()
    }
    assert not (words | quoted) & ({name for name, _ in kata.algorithm.TABLE} | set(kata.algorithm.QUERIES))
    assert not {word for word in words if any(part in DOMAIN_WORDS for part in word.lower().split("_"))}


def test_every_built_in_algorithm_module_is_imported() -> None:
    init = ast.parse((ROOT / "algorithms" / "__init__.py").read_text())
    imported = {
        alias.name
        for node in ast.walk(init)
        if isinstance(node, ast.ImportFrom) and node.module == "kata.algorithms"
        for alias in node.names
    }
    present = {file.stem for file in _files("algorithms") if file.name != "__init__.py"}
    assert present == imported


def test_built_in_algorithm_files_do_not_import_each_other() -> None:
    for file in _files("algorithms"):
        if file.name != "__init__.py":
            assert "algorithms" not in _imports(file), file.name


def test_built_in_algorithms_run_their_examples() -> None:
    import doctest  # noqa: PLC0415

    entries: list[tuple[str, Any, Any]] = [
        (found.id, found.function, found) for found in kata.algorithm.TABLE.values()
    ] + [(found.id, found.function, found.function) for found in kata.algorithm.QUERIES.values()]
    for name, fn, callable_obj in entries:
        parser = doctest.DocTestParser()
        test = parser.get_doctest(fn.__doc__ or "", {fn.__name__: callable_obj}, name, None, 0)
        runner = doctest.DocTestRunner()
        runner.run(test)
        assert runner.failures == 0, name


def test_python_bindings_do_not_depend_on_kata_ops() -> None:
    crates = ROOT.parents[1] / "crates"
    assert not (crates / "kata-ops").exists()
    files = sorted((crates / "kata-py" / "src").rglob("*.rs"))
    assert files
    for file in files:
        assert "kata_ops" not in file.read_text(), file.name


def test_only_materialx_kernel_imports_materialx() -> None:
    adapter = ROOT / "kernels" / "materialx.py"
    assert adapter.exists()
    for file in sorted(ROOT.rglob("*.py")):
        modules: set[str] = set()
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
        assert "materialxgltf" not in modules, file
        if file != adapter:
            assert "MaterialX" not in modules, file
