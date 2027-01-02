"""The decoupling rules of the core, held by reading its source."""

import ast
import hashlib
import importlib
import re
from functools import cache
from graphlib import TopologicalSorter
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
    "core.buffer": set(),
    "core.value": {"core.standard", "core.buffer"},
    "core.packing": {"core.value", "core.standard", "core.buffer"},
    "core.selection": {"core.value", "core.packing"},
    "core.store": {"core.value", "core.buffer"},
    "core.code": set(),
    "core.asset": {"core.value", "core.error", "core.code"},
    "core.arguments": set(),
    "core.algorithm": {"core.arguments", "core.value", "core.asset", "core.code"},
    "core.recipe": {"core.error", "core.buffer"},
    "core.evaluate": {
        "core.recipe",
        "core.algorithm",
        "core.asset",
        "core.store",
        "core.value",
        "core.error",
        "core.standard",
    },
    "core.receipt": {"core.value", "core.error"},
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
        "system",
    },
    "view": {"core.events", "core.value", "core.packing", "core.selection", "kernels"},
    "inspect": {"core.value", "view"},
    "sheets": {"core.events", "core.packing", "core.store", "core.value", "inspect", "kernels", "view"},
    "algorithms": {
        "core.arguments",
        "core.algorithm",
        "core.material_schema",
        "core.value",
        "core.packing",
        "core.selection",
        "geometry",
        "kernels",
    },
    "geometry": {"core.standard", "core.value", "core.packing", "core.selection", "kernels"},
    "kernels": {"_kata", "system"},
    "system": set(),
}
ORCHESTRATION = ["core.events", "core.recipe", "core.evaluate", "core.receipt", "core.character", "core.store"]
DOMAIN_WORDS = ["bone", "muscle", "skin", "eye", "hair", "cloth", "garment", "face", "head", "body", "joint"]


def _files(component: str) -> list[Path]:
    path = ROOT.joinpath(*component.split("."))
    single = path.with_suffix(".py")
    return [single] if single.exists() else sorted(path.rglob("*.py"))


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT.parent).with_suffix("").parts).removesuffix(".__init__")


MODULES = {_module_name(file): file for file in ROOT.rglob("*.py")}


def _module_imports(tree: ast.Module, package: str) -> set[str]:
    """Resolve explicit imports, including submodules imported from a package and type-only edges."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                child = f"{module}.{alias.name}"
                found.add(child if child in MODULES or child == "kata._kata" else module)
    return found


@cache
def _file_imports(file: Path) -> set[str]:
    package = ".".join(file.parent.relative_to(ROOT.parent).parts)
    return _module_imports(ast.parse(file.read_text(encoding="utf-8")), package)


def _imports(file: Path) -> set[str]:
    """The kata components a file imports."""
    found = set()
    for name in _file_imports(file):
        if name == "kata":
            found.add(name)
        elif name.startswith("kata."):
            parts = name.split(".")
            found.add(".".join(parts[1:3]) if parts[1] == "core" else parts[1])
    return found


def test_no_python_import_cycles() -> None:
    graph = {name: (_file_imports(file) & MODULES.keys()) - {name} for name, file in MODULES.items()}
    TopologicalSorter(graph).prepare()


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


def test_the_core_calls_no_kernel() -> None:
    for component, allowed in ALLOWED.items():
        if component.startswith("core."):
            assert not allowed & {"kernels", "geometry"}, component


def _algorithm_files() -> list[Path]:
    return [file for file in _files("algorithms") if file.name != "__init__.py"]


def test_shared_geometry_code_needs_a_geometry_a_kernel_and_two_algorithm_files() -> None:
    assert {component for component, allowed in ALLOWED.items() if "geometry" in allowed} == {"algorithms"}
    for file in _files("geometry"):
        if file.name == "__init__.py":
            continue
        needs = _imports(file)
        assert {"core.value", "kernels"} <= needs, f"{file.name} belongs in the kernels or the core"
        users = [user.name for user in _algorithm_files() if _module_name(file) in _file_imports(user)]
        assert len(users) > 1, f"{file.name} belongs in the one algorithm file that uses it: {users}"


def test_algorithm_files_hold_no_copies_of_a_function() -> None:
    homes: dict[str, str] = {}
    for file in _algorithm_files():
        for node in ast.parse(file.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef):
                body = ast.dump(ast.Module([node.args, *node.body], []))  # type: ignore[list-item]
                here = f"{file.name}:{node.name}"
                assert body not in homes, (
                    f"{here} copies {homes[body]}; kata/geometry/__init__.py says where to share it"
                )
                homes[body] = here


@pytest.mark.parametrize("component", ORCHESTRATION)
def test_orchestration_names_no_algorithm_and_no_domain(component: str) -> None:
    for file in _files(component):
        source = file.read_text(encoding="utf-8")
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
        words = {
            part
            for word in re.findall(r"[A-Za-z_]+", file.read_text(encoding="utf-8").lower())
            for part in word.split("_")
        }
        assert not words & domain, file.name


_RUST_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*(?:all\s*\(\s*)?test\b[^\]]*\]")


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
    init = ast.parse((ROOT / "algorithms" / "__init__.py").read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(init)
        if isinstance(node, ast.ImportFrom) and node.module == "kata.algorithms"
        for alias in node.names
    }
    present = {file.stem for file in _algorithm_files()}
    assert present == imported


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def _algorithm_imports(tree: ast.Module) -> set[str]:
    package = "kata.algorithms"
    imports = _module_imports(tree, package)
    loaders = {"__import__", "import_module"}
    loaders.update(
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "importlib"
        for alias in node.names
        if alias.name == "import_module" and alias.asname
    )
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or _call_name(call) not in loaders:
            continue
        args = call.args or [kw.value for kw in call.keywords if kw.arg == "name"]
        if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
            imports.add(resolve_name(args[0].value, package))
    return {name for name in imports if name in {"kata", package} or name.startswith(f"{package}.")}


def test_built_in_algorithm_files_do_not_import_each_other() -> None:
    for file in _algorithm_files():
        assert not _algorithm_imports(ast.parse(file.read_text(encoding="utf-8"))), file.name


@pytest.mark.parametrize(
    "source",
    [
        "import kata as k",
        "from kata import algorithms",
        "from . import mesh",
        'importlib.import_module("kata.algorithms.mesh")',
        'from importlib import import_module as load\nload(".mesh", __package__)',
        '__import__("kata.algorithms")',
    ],
)
def test_algorithm_import_routes(source: str) -> None:
    assert _algorithm_imports(ast.parse(source))


class _SiblingCalls(ast.NodeVisitor):
    def __init__(self, names: set[str]) -> None:
        self.module_names = names
        self.names = names
        self.calls: list[tuple[int, str]] = []

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and self.names is not self.module_names:
            self.names.discard(node.name)
        outer = self.names
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.names = outer.copy()
            self._comprehension(node)
        else:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                self.names = outer.copy()
            super().generic_visit(node)
        self.names = outer

    def _comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        # AST field order puts the body first, but each iterable runs before its target is bound.
        for generator in node.generators:
            self.visit(generator.iter)
            self.visit(generator.target)
            for condition in generator.ifs:
                self.visit(condition)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type:
            self.visit(node.type)
        outer = self.names
        if node.name:
            self.names = outer - {node.name}
        for statement in node.body:
            self.visit(statement)
        self.names = outer

    def visit_arg(self, node: ast.arg) -> None:
        self.names.discard(node.arg)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self.names.discard(node.id)

    def _sibling(self, expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Attribute) and expr.attr == "function":
            expr = expr.value
        return expr.id if isinstance(expr, ast.Name) and expr.id in self.names else None

    def visit_Assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        if node.value is None:
            return
        self.visit(node.value)
        alias = self._sibling(node.value)
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            self.visit(target)
            if alias and isinstance(target, ast.Name):
                self.names.add(target.id)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit_Assign(node)

    def visit_Call(self, node: ast.Call) -> None:
        if name := self._sibling(node.func):
            self.calls.append((node.lineno, name))
        self.generic_visit(node)


def _sibling_calls(tree: ast.Module) -> list[tuple[int, str]]:
    decorators = {"register", "query"}
    decorators.update(
        alias.asname
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "kata.core.algorithm"
        for alias in node.names
        if alias.name in decorators and alias.asname
    )
    names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for dec in node.decorator_list
        if isinstance(dec, ast.Call) and _call_name(dec) in decorators
    }
    visitor = _SiblingCalls(names)
    # Functions see module aliases even when the assignment follows their definition.
    for node in sorted(tree.body, key=lambda n: isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))):
        visitor.visit(node)
    return visitor.calls


def test_built_in_algorithms_do_not_call_decorated_siblings() -> None:
    for file in _files("algorithms"):
        calls = _sibling_calls(ast.parse(file.read_text(encoding="utf-8")))
        assert not calls, (file.name, calls)


def test_sibling_calls_resolve_aliases_and_shadowing() -> None:
    tree = ast.parse(
        """@register(id="offset")
def offset(x): ...
@query(id="other")
def other(x):
    return offset(x)
def _helper():
    local = alias
    return local()
def transform(offset):
    return offset()
def query_alias():
    f = other
    return f(1)
def shadow():
    offset = lambda: 0
    return offset()
alias = offset
"""
    )
    assert _sibling_calls(tree) == [(5, "offset"), (8, "local"), (13, "f")]


@pytest.mark.parametrize(
    "expression",
    [
        "[offset for offset in xs]",
        "{offset() for offset in xs}",
        "{offset(): x for offset, x in xs}",
        "(offset() for offset in xs)",
    ],
)
def test_comprehension_targets_do_not_hide_sibling_calls(expression: str) -> None:
    tree = ast.parse(
        f"""@query(id="offset")
def offset(): ...
def helper(xs):
    _ = {expression}
    return offset()
"""
    )
    assert _sibling_calls(tree) == [(5, "offset")]


def test_nested_def_and_exception_target_shadow_siblings_locally() -> None:
    tree = ast.parse(
        """@register(id="offset")
def offset(): ...
def helper():
    def offset(): ...
    return offset()
def handle():
    try:
        work()
    except Exception as offset:
        return offset()
def other():
    return offset()
"""
    )
    assert _sibling_calls(tree) == [(12, "offset")]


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
        assert "kata_ops" not in file.read_text(encoding="utf-8"), file.name


def test_kernel_import_owners() -> None:
    owners = {"MaterialX": "materialx", "pxr": "usd", "gmsh": "tet"}
    assert all((ROOT / "kernels" / owner).is_dir() for owner in owners.values())
    for file in MODULES.values():
        modules = {name.split(".")[0] for name in _file_imports(file)}
        assert not modules.intersection({"materialxgltf", "tetgen"}), file
        for library in modules & owners.keys():
            assert ROOT / "kernels" / owners[library] in file.parents, (library, file)


def test_kata_py_exposure_hygiene() -> None:
    native = importlib.import_module("kata._kata")
    public = [name for name in dir(native) if not name.startswith("_")]
    allowed = {"Part", "Morph", "Skeleton", "ABI_FINGERPRINT"}
    unexpected = [name for name in public if name not in allowed and not name.startswith("kernel_")]
    assert not unexpected, unexpected


def test_native_abi_matches_python_declarations() -> None:
    stub = (ROOT / "_kata.pyi").read_text(encoding="utf-8")
    native = importlib.import_module("kata._kata")
    assert hashlib.sha256(stub.encode()).hexdigest() == native.ABI_FINGERPRINT


@pytest.mark.parametrize("missing", [True, False])
def test_native_import_refuses_stale_extension(monkeypatch: pytest.MonkeyPatch, *, missing: bool) -> None:
    native = importlib.import_module("kata._kata")
    guard = importlib.import_module("kata.kernels.native._abi")
    if missing:
        monkeypatch.delattr(native, "ABI_FINGERPRINT")
    else:
        monkeypatch.setattr(native, "ABI_FINGERPRINT", "stale")
    with pytest.raises(ImportError, match=r"ABI mismatch.*pixi run develop"):
        importlib.reload(guard)


def test_kata_py_four_way_name_parity() -> None:
    registry = ROOT.parents[1] / "crates" / "kata-py" / "src" / "kernel" / "mod.rs"
    registrations = re.findall(
        r"attach!\s*\((.*?)\)", _strip_rust_comments(registry.read_text(encoding="utf-8")), re.DOTALL
    )
    rust = set(re.findall(r"::\s*(kernel_\w+)\b", " ".join(registrations)))
    stubs = {
        node.name
        for node in ast.parse((ROOT / "_kata.pyi").read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("kernel_")
    }
    wrappers = {
        node.attr
        for file in _files("kernels.native")
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8")))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in {"native", "_kata"}
        and node.attr.startswith("kernel_")
    }
    runtime = {name for name in dir(importlib.import_module("kata._kata")) if name.startswith("kernel_")}
    assert rust
    assert stubs == rust
    assert wrappers == rust
    assert runtime == rust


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


def test_point_sources_coverage_for_topology_and_updated_algorithms() -> None:
    covered_modules = {
        "kata.algorithms.topology",
        "kata.algorithms.mesh",
        "kata.algorithms.shape",
        "kata.algorithms.curve",
    }
    required_ids = {
        "mirror",
        "cap_holes",
        "extract_faces",
        "symmetrize",
        "morph",
        "curve_resample",
    }
    missing_topology: list[str] = []
    missing_required: list[str] = []
    missing_multi: list[str] = []
    for algo in kata.algorithm.TABLE.values():
        mod = algo.function.__module__
        if mod == "kata.algorithms.topology" and algo.point_sources is None:
            missing_topology.append(algo.id)
        if mod in covered_modules and algo.id in required_ids and algo.point_sources is None:
            missing_required.append(f"{mod}.{algo.id}")
        if mod in covered_modules and algo.point_sources is None:
            geom_inputs = [name for name, kinds in algo.inputs.items() if kata.Geometry in kinds]
            has_var_geom = any(algo.signature.parameters[name].kind.name == "VAR_KEYWORD" for name in geom_inputs)
            ret = algo.spec.get("returns", "")
            if (len(geom_inputs) > 1 or has_var_geom) and "Geometry" in ret:
                missing_multi.append(f"{mod}.{algo.id}")
    assert not missing_topology, f"topology steps missing point_sources: {missing_topology}"
    assert not missing_required, f"required steps missing point_sources: {missing_required}"
    assert not missing_multi, f"multi-Geometry steps missing point_sources: {missing_multi}"
