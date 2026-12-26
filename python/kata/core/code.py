"""Source files and private imports for a published algorithm."""

from __future__ import annotations

import ast
import builtins
import contextlib
import hashlib
import importlib.util
import keyword
import os
import sys
import sysconfig
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from importlib.machinery import ModuleSpec


def _safe_import_prefixes() -> tuple[str, ...]:
    paths = sysconfig.get_paths()
    candidates = [
        paths.get("stdlib"),
        paths.get("platstdlib"),
        paths.get("purelib"),
        paths.get("platlib"),
        str(Path(os.__file__).parent),
    ]
    prefixes: list[str] = []
    for raw in candidates:
        if not raw:
            continue
        norm = os.path.normpath(raw)
        prefixes.append(f"{norm}{os.sep}")
        with contextlib.suppress(OSError):
            prefixes.append(f"{Path(norm).resolve()}{os.sep}")
    return tuple(dict.fromkeys(prefixes))


_SAFE_IMPORT_PREFIXES = _safe_import_prefixes()
_RESERVED_MODULES = sys.stdlib_module_names.union(sys.builtin_module_names, {"kata", "__future__", "__main__"})


def _is_type_checking_guard(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _iter_runtime_imports(node: ast.AST) -> Iterable[ast.Import | ast.ImportFrom]:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node
        return
    if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
        for stmt in node.orelse:
            yield from _iter_runtime_imports(stmt)
        return
    for child in ast.iter_child_nodes(node):
        yield from _iter_runtime_imports(child)


def _is_safe_origin(origin: str) -> bool:
    norm = os.path.normpath(origin)
    if f"{os.sep}site-packages{os.sep}" in norm or f"{os.sep}dist-packages{os.sep}" in norm:
        return True
    if any(f"{norm}{os.sep}".startswith(prefix) for prefix in _SAFE_IMPORT_PREFIXES):
        return True
    try:
        resolved = f"{Path(norm).resolve()}{os.sep}"
    except OSError:
        return False
    return any(resolved.startswith(prefix) for prefix in _SAFE_IMPORT_PREFIXES)


def _spec_is_local(spec: ModuleSpec | None) -> bool:
    if spec is None:
        return True
    if spec.origin in ("built-in", "frozen"):
        return False
    if spec.origin:
        return not _is_safe_origin(spec.origin)
    locations = spec.submodule_search_locations
    return not (locations and all(_is_safe_origin(str(loc)) for loc in locations))


def _is_local_module(top: str, source_dir: Path) -> bool:
    if top in _RESERVED_MODULES:
        return False
    if (source_dir / f"{top}.py").is_file() or (source_dir / top / "__init__.py").is_file():
        return True
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return True
    return _spec_is_local(spec)


def _local_helper_imports(path: Path, code: str, bundled: set[str]) -> list[str]:
    try:
        tree = ast.parse(code, filename=str(path))
    except SyntaxError:
        return []
    found: list[str] = []
    for node in _iter_runtime_imports(tree):
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            names = [node.module] if node.module else [alias.name for alias in node.names]
            found.extend("." * node.level + name for name in names if node.level != 1 or name not in bundled)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if _is_local_module(node.module.split(".")[0], path.parent):
                found.append(node.module)
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if _is_local_module(alias.name.split(".")[0], path.parent))
    return [name for name in dict.fromkeys(found) if name not in bundled]


@dataclass(frozen=True)
class Code:
    source: str
    modules: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        names = [_module_name(name) for name, _ in self.modules]
        if len(set(names)) != len(names):
            message = "duplicate module in algorithm asset"
            raise ValueError(message)


def _module_name(filename: str) -> str:
    name = filename.removesuffix(".py")
    if name == filename or not name.isidentifier() or keyword.iskeyword(name) or name == "__init__":
        message = f"invalid module {filename!r}, expected a Python identifier followed by .py"
        raise ValueError(message)
    if name in _RESERVED_MODULES:
        message = f"reserved module name {name!r}, rename {filename!r} and update its imports"
        raise ValueError(message)
    return name


def _read_module(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        message = f"module {path} must be a regular file, not missing or a symlink"
        raise ValueError(message)
    return path.read_bytes().decode("utf-8")


def _siblings(entry: Path, modules: Sequence[str | Path]) -> dict[str, str]:
    if isinstance(modules, str | bytes | os.PathLike):
        message = "modules must be a sequence of sibling paths, e.g. modules=['helper.py']"
        raise TypeError(message)
    files: dict[str, str] = {}
    for item in modules:
        if not isinstance(item, str | Path):
            message = f"expected a sibling module path, got {item!r}"
            raise TypeError(message)
        path = entry.parent / item
        if ".." in path.parts or path.parent != entry.parent:
            message = f"module {item!r} must be a sibling of {entry}"
            raise ValueError(message)
        _module_name(path.name)
        if path == entry or path.name in files:
            message = f"duplicate module {path.name!r}"
            raise ValueError(message)
        files[path.name] = _read_module(path)
    return files


def bundle(entry: Path, modules: Sequence[str | Path], id: str) -> Code:
    entry = entry.absolute()
    if entry.suffix != ".py":
        message = f"entry module {entry} must be a .py file"
        raise ValueError(message)
    source = _read_module(entry)
    files = _siblings(entry, modules)
    bundled = {Path(name).stem for name in files}
    for name, text in {entry.name: source, **files}.items():
        if local := _local_helper_imports(entry.parent / name, text, bundled):
            if name != entry.name and (entry.stem in local or f".{entry.stem}" in local):
                message = f"{name} imports entry script {entry.name}. Move shared definitions into a sibling module."
                raise ValueError(message)
            warnings.warn(
                f"published algorithm {id!r} ({name}) imports local module(s) {', '.join(local)}; "
                "edits to unbundled helpers will not change this asset's sha256. List sibling .py files in modules=.",
                UserWarning,
                stacklevel=3,
            )
    return Code(source, tuple(sorted(files.items())))


def read(entry: Path) -> Code:
    helpers = sorted(path for path in entry.parent.iterdir() if path != entry and path.name != "asset.json")
    return Code(_read_module(entry), tuple((path.name, _read_module(path)) for path in helpers))


class _Imports:
    """Each function retains its bundle's import table, including for imports inside its body."""

    def __init__(self, code: Code) -> None:
        digest = hashlib.sha256(repr(code).encode()).hexdigest()
        self.package = ModuleType(f"kata_asset_{digest[:12]}")
        self.sources = {_module_name(name): source for name, source in code.modules}
        self.loaded: dict[str, ModuleType] = {}

    def sibling(self, name: str) -> ModuleType:
        if name not in self.sources:
            message = f"missing sibling module {name!r}, include it in modules= when publishing"
            raise ImportError(message)
        if name not in self.loaded:
            module = self.loaded[name] = ModuleType(f"{self.package.__name__}.{name}")
            setattr(self.package, name, module)
            try:
                self.execute(module, self.sources[name])
            except BaseException:
                delattr(self.package, name)
                del self.loaded[name]
                raise
        return self.loaded[name]

    def __call__(
        self, name: str, global_ns: Any = None, local_ns: Any = None, fromlist: Sequence[str] = (), level: int = 0
    ) -> ModuleType:
        if level == 1 and not name:
            for requested in fromlist:
                self.sibling(requested)
            return self.package
        if level == 1 or (level == 0 and name in self.sources):
            return self.sibling(name)
        return builtins.__import__(name, global_ns, local_ns, fromlist, level)

    def execute(self, module: ModuleType, source: str) -> None:
        module.__package__ = self.package.__name__
        module.__dict__["__builtins__"] = vars(builtins) | {"__import__": self}
        # Dataclasses look up postponed annotations through the defining module during execution.
        name = module.__name__
        previous = {name: sys.modules[name]} if name in sys.modules else {}
        sys.modules[name] = module
        try:
            exec(compile(source, name, "exec", dont_inherit=True), module.__dict__)  # noqa: S102
        finally:
            sys.modules.pop(name, None)
            sys.modules.update(previous)


@cache
def load(code: Code) -> ModuleType:
    imports = _Imports(code)
    entry = ModuleType(f"{imports.package.__name__}.__main__")
    imports.execute(entry, code.source)
    return entry
