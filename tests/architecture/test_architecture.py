"""The decoupling rules of the core, held by reading its source."""

import ast
from importlib.util import resolve_name
from pathlib import Path
from typing import Any

import pytest

import kata

ROOT = Path(kata.__file__).parent
ALLOWED = {
    "core.events": set(),
    "record": {"core.events", "core.value", "core.packing", "kernels"},
    "core.error": set(),
    "core.standard": set(),
    "core.value": {"core.standard"},
    "core.packing": {"core.value", "core.standard"},
    "core.transfer": {"core.standard", "core.value"},
    "core.store": {"core.value"},
    "core.asset": {"core.value", "core.error"},
    "core.algorithm": {"core.value", "core.asset"},
    "core.recipe": {"core.error"},
    "core.evaluate": {"core.recipe", "core.algorithm", "core.asset", "core.store", "core.value", "core.error"},
    "core.receipt": {"core.value"},
    "core.character": {
        "core.events",
        "core.standard",
        "core.value",
        "core.store",
        "core.asset",
        "core.algorithm",
        "core.recipe",
        "core.evaluate",
        "core.receipt",
        "core.error",
    },
    "io": {"core.events", "core.value", "core.packing", "core.recipe", "core.store", "kernels"},
    "view": {"core.events", "core.value", "core.packing", "kernels"},
    "algorithms": {"core.algorithm", "core.value", "core.packing", "kernels", "core.transfer"},
    "kernels": {"_kata"},
}
ORCHESTRATION = ["core.events", "core.recipe", "core.evaluate", "core.receipt", "core.character", "core.store"]
DOMAIN_WORDS = ["bone", "muscle", "skin", "eye", "hair", "cloth", "garment", "face", "head", "body", "joint"]


def _files(component: str) -> list[Path]:
    path = ROOT.joinpath(*component.split("."))
    single = path.with_suffix(".py")
    return [single] if single.exists() else sorted(path.rglob("*.py"))


def _imports(file: Path) -> set[str]:
    """The kata components a file imports."""
    package = ".".join(file.parent.relative_to(ROOT.parent).parts)
    found = set()
    for node in ast.walk(ast.parse(file.read_text())):
        names = []
        if isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            names = [module]
            if module in {"kata", "kata.core"}:
                names = [f"{module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        for name in names:
            if name.startswith("kata."):
                parts = name.split(".")
                found.add(".".join(parts[1:3]) if parts[1] == "core" else parts[1])
    return found


@pytest.mark.parametrize("component", ALLOWED)
def test_a_component_imports_only_what_it_may(component: str) -> None:
    for file in _files(component):
        assert _imports(file) - {component} <= ALLOWED[component], file.name


def test_every_component_is_listed() -> None:
    present = {path.stem for path in ROOT.iterdir() if path.suffix == ".py" or path.is_dir()}
    core = {
        f"core.{path.stem}"
        for path in (ROOT / "core").iterdir()
        if (path.suffix == ".py" or path.is_dir()) and path.stem not in {"__init__", "__pycache__"}
    }
    assert (present - {"__init__", "__pycache__", "core"}) | core == set(ALLOWED)
    assert not _imports(ROOT / "core" / "__init__.py")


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
    adapter = ROOT / "kernels" / "materialx"
    assert adapter.is_dir()
    for file in sorted(ROOT.rglob("*.py")):
        modules: set[str] = set()
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
        assert "materialxgltf" not in modules, file
        if adapter not in file.parents:
            assert "MaterialX" not in modules, file
