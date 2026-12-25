"""The decoupling rules of the core, held by reading its source."""

import ast
import importlib
import re
from importlib.util import resolve_name
from pathlib import Path
from typing import Any

import pytest

import kata

ROOT = Path(kata.__file__).parent
ALLOWED = {
    "core.events": set(),
    "record": {"core.events", "core.value", "core.packing", "kernels"},
    "search": set(),
    "core.error": set(),
    "core.material_schema": set(),
    "core.standard": set(),
    "core.value": {"core.standard"},
    "core.packing": {"core.value", "core.standard"},
    "core.selection": {"core.value", "core.packing"},
    "core.transfer": {"core.standard", "core.value"},
    "core.store": {"core.value"},
    "core.asset": {"core.value", "core.error"},
    "core.algorithm": {"core.value", "core.asset"},
    "core.recipe": {"core.error"},
    "core.evaluate": {
        "core.recipe",
        "core.algorithm",
        "core.asset",
        "core.store",
        "core.value",
        "core.error",
        "core.material_schema",
    },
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
    "io": {
        "core.events",
        "core.material_schema",
        "core.value",
        "core.packing",
        "core.recipe",
        "core.store",
        "kernels",
    },
    "view": {"core.events", "core.value", "core.packing", "kernels"},
    "inspect": {"core.value", "view"},
    "algorithms": {
        "core.algorithm",
        "core.material_schema",
        "core.value",
        "core.packing",
        "core.selection",
        "kernels",
        "core.transfer",
    },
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
    for file in _files(component):
        source = file.read_text()
        tree = ast.parse(source)
        words = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        words |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        doc_nodes = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        }
        strings = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes
        ]
        quoted = {word.strip("'\"") for text in strings for word in text.split()}
        assert not (words | quoted) & ({name for name, _ in kata.algorithm.TABLE} | set(kata.algorithm.QUERIES)), file
        domain_hits = {
            word
            for word in words | quoted
            if any(
                part in DOMAIN_WORDS for token in re.findall(r"[A-Za-z_]+", word.lower()) for part in token.split("_")
            )
        }
        assert not domain_hits, (file, sorted(domain_hits))


def test_the_shader_abi_names_no_domain() -> None:
    # Geometry.face is a polygon's index and ShadingContext.eye is the viewpoint.
    domain = set(DOMAIN_WORDS) - {"face", "eye"}
    repo = Path(__file__).resolve().parents[2]
    shaders = [*(repo / "assets" / "shading").glob("*.wgsl"), *(repo / "crates" / "kata-view" / "src").glob("*.wgsl")]
    assert {"abi.wgsl", "hybrid.wgsl", "host.wgsl", "color.wgsl"} <= {file.name for file in shaders}
    for file in shaders:
        words = {part for word in re.findall(r"[A-Za-z_]+", file.read_text().lower()) for part in word.split("_")}
        assert not words & domain, file.name


_RUST_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")


def _skip_rust_string(source: str, start: int) -> int | None:
    """Return index after a Rust string or raw-string literal starting at `start`, or None."""
    n = len(source)
    ch = source[start]
    if ch == '"':
        j = start + 1
        while j < n:
            if source[j] == "\\" and j + 1 < n:
                j += 2
            elif source[j] == '"':
                return j + 1
            else:
                j += 1
        return n
    if ch == "r" and start + 1 < n and source[start + 1] in {"#", '"'}:
        j = start + 1
        while j < n and source[j] == "#":
            j += 1
        if j < n and source[j] == '"':
            end_tok = '"' + "#" * (j - start - 1)
            end = source.find(end_tok, j + 1)
            return n if end == -1 else end + len(end_tok)
    return None


def _strip_rust_comments(source: str) -> str:
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        end = _skip_rust_string(source, i)
        if end is not None:
            out.append(source[i:end])
            i = end
        elif source.startswith("//", i):
            nl = source.find("\n", i)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
        elif source.startswith("/*", i):
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source.startswith("/*", i):
                    depth += 1
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def _strip_rust_cfg_test(code: str) -> str:
    """Strip `#[cfg(test)]` declarations (`mod foo;`) and brace-balanced blocks without truncating later code."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        match = _RUST_CFG_TEST_RE.search(code, i)
        if match is None:
            out.append(code[i:])
            break
        out.append(code[i : match.start()])
        j = match.end()
        depth = 0
        in_block = False
        while j < n:
            end = _skip_rust_string(code, j)
            if end is not None:
                j = end
                continue
            ch = code[j]
            if ch == ";" and not in_block:
                j += 1
                break
            if ch == "{":
                in_block = True
                depth += 1
            elif ch == "}" and in_block:
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        i = j
    return "".join(out)


def test_view_config_and_sources_name_no_domain() -> None:
    # Polygon face and camera eye are generic 3D geometry/view terms.
    domain = set(DOMAIN_WORDS) - {"face", "eye"}
    repo = Path(__file__).resolve().parents[2]
    recipe_file = repo / "assets" / "recipe.json"
    recipe_words = {
        part
        for word in re.findall(r"[A-Za-z_]+", recipe_file.read_text(encoding="utf-8").lower())
        for part in word.split("_")
    }
    assert not recipe_words & set(DOMAIN_WORDS), (recipe_file.name, sorted(recipe_words & set(DOMAIN_WORDS)))

    view_src = repo / "crates" / "kata-view" / "src"
    rust_files = sorted(file for file in view_src.rglob("*.rs") if not file.name.endswith("_tests.rs"))
    assert rust_files
    scanned_lib = False
    for file in rust_files:
        code = _strip_rust_cfg_test(_strip_rust_comments(file.read_text(encoding="utf-8")))
        if file.name == "lib.rs":
            # Verify out-of-line `#[cfg(test)] mod material_tests;` did not truncate production code below it.
            assert "fn render_values" in code
            scanned_lib = True
        words = {part for word in re.findall(r"[A-Za-z_]+", code.lower()) for part in word.split("_")}
        assert not words & domain, (file.relative_to(repo), sorted(words & domain))
    assert scanned_lib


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


def test_only_usd_kernel_imports_pxr() -> None:
    adapter = ROOT / "kernels" / "usd"
    assert adapter.is_dir()
    for file in sorted(ROOT.rglob("*.py")):
        modules: set[str] = set()
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
        if adapter not in file.parents:
            assert "pxr" not in modules, file


def test_only_tet_kernel_imports_gmsh() -> None:
    adapter = ROOT / "kernels" / "tet"
    assert adapter.is_dir()
    for file in sorted(ROOT.rglob("*.py")):
        modules: set[str] = set()
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
        assert "tetgen" not in modules, file
        if adapter not in file.parents:
            assert "gmsh" not in modules, file


def test_kata_py_exposure_hygiene() -> None:
    native = importlib.import_module("kata._kata")
    public = [name for name in dir(native) if not name.startswith("_")]
    allowed_classes = {"Part", "Morph", "Skeleton"}
    unexpected = [name for name in public if name not in allowed_classes and not name.startswith("kernel_")]
    assert not unexpected, unexpected
    native_sources = "\n".join(
        file.read_text(encoding="utf-8") for file in sorted((ROOT / "kernels" / "native").glob("*.py"))
    )
    unreferenced = [name for name in public if name.startswith("kernel_") and name not in native_sources]
    assert not unreferenced, unreferenced


def test_board_does_not_import_kata() -> None:
    board = ROOT.parents[1] / "board"
    assert board.is_dir()
    files = sorted(board.rglob("*.py"))
    assert files
    for file in files:
        modules: set[str] = set()
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
        assert "kata" not in modules, file


def test_no_legacy_part_specific_rendering_or_toon_tokens() -> None:
    repo = ROOT.parents[1]
    scan_dirs = [
        repo / "crates" / "kata-model",
        repo / "crates" / "kata-hair",
        repo / "crates" / "kata-view",
        repo / "crates" / "kata-lib",
        repo / "crates" / "kata-export",
        repo / "crates" / "kata-py",
        repo / "assets" / "shading",
        repo / "python" / "kata",
    ]
    forbidden = (
        "hair_occluder",
        "fringe_follow",
        "Mode::Cornea",
        "Mode::Reveal",
        "eye.layer",
        "eye.blend",
        "eye.screen",
        "eye.see_through_hair",
        "KATA_materials_toon",
        "hair_band",
        "hair_flow",
        "hair_highlight",
        "ctx.crown",
        "kata_host.crown",
        "registry(",
        "soft_rest_m",
    )
    hits: list[str] = []
    for base in scan_dirs:
        for file in sorted(base.rglob("*")):
            if not file.is_file() or file.suffix not in {".rs", ".wgsl", ".json", ".py"}:
                continue
            text = file.read_text(encoding="utf-8")
            hits.extend(f"{file.relative_to(repo)}: {token}" for token in forbidden if token in text)
    assert not hits, "\n".join(hits)
