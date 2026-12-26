"""What an algorithm is to Kata: a function of values and parameters; built-ins live in TABLE, agent ones in Library."""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import importlib.util
import inspect
import os
import sys
import sysconfig
import types
import typing
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from kata.core import value

if TYPE_CHECKING:
    from collections.abc import Callable
    from importlib.machinery import ModuleSpec

    from kata.core.asset import Asset, Library


class PointRows(dict[int, int]):
    """Selected row indices and stable IDs for one named algorithm output."""

    def __init__(self, output: str, pairs: Iterable[tuple[int, int]]) -> None:
        super().__init__(pairs)
        self.output = output


type PointSources = Callable[[Mapping[str, Any], Mapping[str, Any], PointRows], Mapping[str, set[int]]]

TABLE: dict[tuple[str, int], Algorithm] = {}
QUERIES: dict[str, Query] = {}
_MODULES: dict[str, types.ModuleType] = {}
_LOADED: dict[tuple[str, str, int, str, str, frozenset[str], frozenset[tuple[str, str | None]]], Algorithm] = {}
VALUES = tuple(value.KINDS.values())


def _flatten_hint(hint: Any) -> tuple[Any, ...]:
    if isinstance(hint, typing.TypeAliasType):
        return _flatten_hint(hint.__value__)
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        return tuple(item for arg in typing.get_args(hint) for item in _flatten_hint(arg))
    return (hint,)


_SEQUENCE_ORIGINS = (Sequence, Iterable, list, tuple)


def _sequence_value_types(hint: Any) -> tuple[type, ...]:
    found: list[type] = []
    for branch in _flatten_hint(hint):
        origin = typing.get_origin(branch)
        if origin is None or origin in (str, bytes, bytearray, Mapping) or origin not in _SEQUENCE_ORIGINS:
            continue
        args = typing.get_args(branch)
        if not args:
            continue
        elem_hint = args[0]
        for elem in _flatten_hint(elem_hint):
            if elem in VALUES and elem not in found:
                found.append(elem)
    return tuple(found)


def _parameter_branches(hint: Any) -> tuple[str, ...]:
    branches = (
        typing.get_args(hint)
        if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union
        else (hint,)
    )
    found: list[str] = []
    for branch in branches:
        if branch is types.NoneType or branch in VALUES or _sequence_value_types(branch):
            continue
        label = format_annotation(branch)
        if label and label not in found:
            found.append(label)
    return tuple(found)


def _direct_value_types(hint: Any) -> tuple[type, ...]:
    return tuple(dict.fromkeys(kind for kind in _flatten_hint(hint) if kind in VALUES))


def _literal_spec(hint: Any) -> tuple[tuple[Any, ...], bool] | None:
    branches = _flatten_hint(hint)
    if not branches:
        return None
    allows_none = False
    options: list[Any] = []
    for branch in branches:
        if branch is types.NoneType:
            allows_none = True
            continue
        if typing.get_origin(branch) is not typing.Literal:
            return None
        for opt in typing.get_args(branch):
            if not any(type(existing) is type(opt) and existing == opt for existing in options):
                options.append(opt)
    return (tuple(options), allows_none) if options else None


def _collect_typeddict_schemas(hint: Any, schemas: dict[str, dict[str, Any]], seen: set[type]) -> None:
    if hint is None:
        return
    if isinstance(hint, typing.TypeAliasType):
        _collect_typeddict_schemas(hint.__value__, schemas, seen)
        return
    if typing.is_typeddict(hint):
        if hint in seen:
            return
        seen.add(hint)
        required_keys: frozenset[str] = getattr(hint, "__required_keys__", frozenset())
        field_hints = typing.get_type_hints(hint)
        fields: dict[str, Any] = {}
        for field_name, field_type in field_hints.items():
            entry: dict[str, Any] = {
                "type": format_annotation(field_type),
                "required": field_name in required_keys,
            }
            lit = _literal_spec(field_type)
            if lit is not None:
                entry["options"] = list(lit[0])
            fields[field_name] = entry
            _collect_typeddict_schemas(field_type, schemas, seen)
        schemas[hint.__name__] = fields
        return
    for arg in typing.get_args(hint):
        _collect_typeddict_schemas(arg, schemas, seen)


def _parameter_specs(
    signature: inspect.Signature,
    hints: Mapping[str, Any],
    *,
    exclude: Iterable[str] = (),
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    excluded = set(exclude)
    params: dict[str, dict[str, Any]] = {}
    schemas: dict[str, dict[str, Any]] = {}
    seen: set[type] = set()
    for name, parameter in signature.parameters.items():
        if name in excluded:
            continue
        hint = hints.get(name, parameter.annotation)
        entry: dict[str, Any] = {"type": format_annotation(parameter.annotation)}
        if parameter.default is not parameter.empty:
            entry["default"] = parameter.default
        lit = _literal_spec(hint)
        if lit is not None:
            entry["options"] = list(lit[0])
        _collect_typeddict_schemas(hint, schemas, seen)
        params[name] = entry
    return params, dict(sorted(schemas.items()))


def _collect_value_types(hint: Any) -> tuple[type, ...]:
    if isinstance(hint, typing.TypeAliasType):
        return _collect_value_types(hint.__value__)
    if hint in VALUES:
        return (hint,)
    args = typing.get_args(hint)
    if args:
        return tuple(dict.fromkeys(kind for arg in args for kind in _collect_value_types(arg)))
    return ()


def doc_summary(function: object) -> str:
    """First non-empty line of an object's docstring, or an empty string."""
    doc = inspect.getdoc(function) or ""
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def format_annotation(annotation: Any) -> str:
    """Format a callable parameter or return annotation as a readable string."""
    if annotation is inspect.Signature.empty:
        return ""
    if isinstance(annotation, str):
        return annotation
    return inspect.formatannotation(annotation)


_format_annotation = format_annotation


def _is_result_pair(given: Any) -> bool:
    match given:
        case (first, Mapping()):
            return isinstance(first, (*VALUES, Mapping))
    return False


def _var_keyword(signature: inspect.Signature) -> str | None:
    return next(
        (key for key, parameter in signature.parameters.items() if parameter.kind is parameter.VAR_KEYWORD),
        None,
    )


def _accepts_keyword(signature: inspect.Signature, name: str) -> bool:
    if _var_keyword(signature) is not None:
        return True
    parameter = signature.parameters.get(name)
    if parameter is None:
        return False
    return parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL)


def _valid_keywords(signature: inspect.Signature) -> list[str]:
    return sorted(
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind
        not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
    )


def _check_keywords(signature: inspect.Signature, label: str, kwargs: Mapping[str, Any]) -> None:
    if not kwargs:
        return
    unknown = [name for name in kwargs if not _accepts_keyword(signature, name)]
    if unknown:
        valid = _valid_keywords(signature)
        suffix = f"; valid parameters: {', '.join(valid)}" if valid else ""
        message = f"{label}() got an unexpected keyword argument {unknown[0]!r}{suffix}"
        raise TypeError(message)


@dataclass(frozen=True)
class Query:
    """A read-only query function: discoverable through `kata.spec()`, not runnable as a recipe step."""

    id: str
    function: Callable[..., Any]

    @cached_property
    def signature(self) -> inspect.Signature:
        """Cached signature of the underlying function."""
        return inspect.signature(self.function)

    @cached_property
    def _type_hints(self) -> dict[str, Any]:
        return typing.get_type_hints(self.function)

    @cached_property
    def summary(self) -> str:
        """First non-empty docstring line of the query."""
        return doc_summary(self.function)

    @cached_property
    def input_types(self) -> frozenset[type]:
        """Value types accepted by any parameter of the query."""
        hints = self._type_hints
        return frozenset(kind for name in self.signature.parameters for kind in _collect_value_types(hints.get(name)))

    @property
    def spec(self) -> dict[str, Any]:
        signature = self.signature
        params, schemas = _parameter_specs(signature, self._type_hints)
        out: dict[str, Any] = {
            "id": self.id,
            "kind": "query",
            "module": self.function.__module__,
            "summary": self.summary,
            "signature": f"{self.function.__name__}{signature}",
            "returns": _format_annotation(signature.return_annotation),
            "doc": inspect.getdoc(self.function),
            "parameters": params,
        }
        if schemas:
            out["schemas"] = schemas
        return out


@dataclass(frozen=True)
class Algorithm:
    """A registered function. Parameters annotated with a value type are data inputs; the rest are JSON parameters.

    It returns a value, or a mapping of output name to value, or either of those with a report (plain data) in a
    pair. Inputs named in `live` are read live unless a step says otherwise.
    """

    id: str
    version: int
    function: Callable[..., Any]
    sha256: str
    live: frozenset[str] = frozenset()
    parallel: bool = False
    # What each key of a mapping parameter means, its unit and its default, read when `spec` is asked.
    fields: Mapping[str, Callable[[], Mapping[str, Any]]] = field(default_factory=dict)
    origin: Literal["builtin", "library"] = "builtin"
    slot_parameters: Mapping[str, str | None] = field(default_factory=dict)
    point_sources: PointSources | None = None

    def __post_init__(self) -> None:
        # What `help` and `inspect` read. The signature leads the text because `help` prints none for an object.
        function = self.function
        doc = f"{function.__name__}{self.signature}\n\n{inspect.getdoc(function) or ''}"
        self.__dict__.update(__doc__=doc, __module__=function.__module__, __wrapped__=function)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        _check_keywords(self.signature, self.id, kwargs)
        arguments = dict(zip(self.signature.parameters, args, strict=False)) | kwargs
        for name, given in arguments.items():
            if self.takes(name) and _is_result_pair(given):
                message = (
                    f"{self.id}: {name!r} is a pair, the result of a step and its report; give its first item, as in "
                    "`result, report = step(...)`"
                )
                raise TypeError(message)
        return self.slot_results(self.function(*args, **kwargs), arguments, {})

    def slot_results(self, result: Any, arguments: Mapping[str, Any], edits: Mapping[str, str]) -> Any:
        """Match direct and grouped values to the input names used by the recipe."""
        inputs = dict(arguments)
        for name, given in arguments.items():
            if name in self.mapping_inputs and isinstance(given, Mapping):
                inputs.update({f"{name}[{key}]": item for key, item in given.items()})
            elif name in self.sequence_inputs and isinstance(given, list | tuple):
                inputs.update({f"{name}[{i}]": item for i, item in enumerate(given)})
        outputs = result[0] if isinstance(result, tuple) else result
        if isinstance(outputs, dict):
            outputs = {
                name: value.for_slot(item, inputs, inputs[edits[name]] if name in edits else None)
                for name, item in outputs.items()
            }
        else:
            previous = inputs[next(iter(edits.values()))] if edits else None
            outputs = value.for_slot(outputs, inputs, previous)
        return (outputs, result[1]) if isinstance(result, tuple) else outputs

    def __repr__(self) -> str:
        return f"<step algorithm {self.id!r} version {self.version}>"

    @cached_property
    def signature(self) -> inspect.Signature:
        """Cached signature of the underlying function."""
        return inspect.signature(self.function)

    @cached_property
    def _type_hints(self) -> dict[str, Any]:
        return typing.get_type_hints(self.function)

    @cached_property
    def _var_keyword(self) -> str | None:
        return _var_keyword(self.signature)

    @cached_property
    def direct_inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input accepting a single Value directly, mapped to its allowed Value types."""
        hints = self._type_hints
        found = {}
        for name in self.signature.parameters:
            kinds = _direct_value_types(hints.get(name))
            if kinds:
                found[name] = kinds
        return found

    @cached_property
    def mapping_inputs(self) -> dict[str, tuple[type, ...]]:
        """String-keyed parameters whose individual entries can read values."""
        found = {}
        for name in self.signature.parameters:
            for branch in _flatten_hint(self._type_hints.get(name)):
                if (
                    typing.get_origin(branch) in (Mapping, dict)
                    and (args := typing.get_args(branch))
                    and args[0] is str
                    and (kinds := _direct_value_types(args[1]))
                ):
                    found[name] = kinds
        return found

    @cached_property
    def sequence_inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input accepting a Sequence of Values, mapped to its allowed element Value types."""
        hints = self._type_hints
        found = {}
        for name in self.signature.parameters:
            kinds = _sequence_value_types(hints.get(name))
            if kinds:
                found[name] = kinds
        return found

    @cached_property
    def inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input and the value types it takes. A `**name` input takes any number of values, each by a name."""
        found: dict[str, tuple[type, ...]] = {}
        for name in self.signature.parameters:
            kinds = tuple(dict.fromkeys((*self.direct_inputs.get(name, ()), *self.sequence_inputs.get(name, ()))))
            if kinds:
                found[name] = kinds
        return found

    def _parameter_name(self, name: str) -> str:
        if name in self.signature.parameters:
            return name
        return self._var_keyword if self._var_keyword is not None else name

    def takes(self, name: str) -> tuple[tuple[type, ...], bool] | None:
        """For an argument that is a data input: the value types it takes and whether it reads live by default."""
        key = self._parameter_name(name)
        kinds = self.inputs.get(key)
        return (kinds, key in self.live) if kinds else None

    def takes_direct(self, name: str) -> tuple[type, ...] | None:
        """Value types accepted directly (non-sequence) for `name`, or None."""
        key = self._parameter_name(name)
        return self.direct_inputs.get(key)

    def takes_sequence(self, name: str) -> tuple[type, ...] | None:
        """Element Value types accepted as a sequence for `name`, or None."""
        key = self._parameter_name(name)
        return self.sequence_inputs.get(key)

    def accepts_keyword(self, name: str) -> bool:
        """Whether `name` is an accepted keyword argument of this algorithm."""
        return _accepts_keyword(self.signature, name)

    def valid_keywords(self) -> list[str]:
        """Sorted list of explicit keyword parameter names accepted by this algorithm."""
        return _valid_keywords(self.signature)

    def literal_options(self, name: str) -> tuple[tuple[Any, ...], bool] | None:
        """For `Literal[...]` (optionally `| None`) parameters, return `(options, allows_none)`."""
        parameter = self.signature.parameters.get(name)
        if parameter is None or parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return None
        spec = _literal_spec(self._type_hints.get(name))
        if spec is None:
            return None
        options, allows_none = spec
        return options, (allows_none or parameter.default is None)

    def allows_none(self, name: str) -> bool:
        """Whether a parameter accepts None (by annotation or default)."""
        key = self._parameter_name(name)
        parameter = self.signature.parameters.get(key)
        if parameter is None:
            return False
        if parameter.default is None:
            return True
        return types.NoneType in _flatten_hint(self._type_hints.get(key))

    def accepts_parameter(self, name: str) -> bool:
        """Whether a hybrid `Value | plain` input parameter also accepts a non-Value parameter branch."""
        key = self._parameter_name(name)
        hint = self._type_hints.get(key)
        if hint is None:
            return False
        for branch in _flatten_hint(hint):
            if branch is types.NoneType or branch in VALUES:
                continue
            if _sequence_value_types(branch):
                continue
            return True
        return False

    @cached_property
    def summary(self) -> str:
        """First non-empty docstring line of the algorithm."""
        return doc_summary(self.function)

    @cached_property
    def input_types(self) -> frozenset[type]:
        """Value types accepted by any parameter of the algorithm."""
        hints = self._type_hints
        return frozenset(kind for name in self.signature.parameters for kind in _collect_value_types(hints.get(name)))

    @property
    def spec(self) -> dict[str, Any]:
        """Everything an agent needs to call it, read from the function itself."""
        signature = self.signature
        inputs = self.inputs
        params, schemas = _parameter_specs(signature, self._type_hints, exclude=inputs)
        for name, read in self.fields.items():
            params[name]["fields"] = dict(read())
        out: dict[str, Any] = {
            "id": self.id,
            "kind": "step",
            "version": self.version,
            "module": self.function.__module__,
            "summary": self.summary,
            "signature": f"{self.function.__name__}{signature}",
            "returns": _format_annotation(signature.return_annotation),
            "doc": inspect.getdoc(self.function),
            "inputs": {
                name: {"type": [kind.__name__ for kind in kinds], "read": "live" if name in self.live else "at"}
                | ({"sequence": True} if name in self.sequence_inputs else {})
                | (
                    {"parameter_types": list(param_types)}
                    if (param_types := _parameter_branches(self._type_hints.get(name)))
                    else {}
                )
                | (
                    {}
                    if signature.parameters[name].default is inspect.Parameter.empty
                    else {"optional": True, "default": signature.parameters[name].default}
                )
                for name, kinds in inputs.items()
            },
            "parameters": params,
        }
        for name, kinds in self.mapping_inputs.items():
            entry = params[name] if name in params else out["inputs"][name]
            entry["value_types"] = [kind.__name__ for kind in kinds]
        if schemas:
            out["schemas"] = schemas
        return out


def points_from(name: str) -> PointSources:
    """Preserve stable IDs from one input. Guides, targets and other auxiliary inputs have independent ID spaces."""

    def sources(
        _arguments: Mapping[str, Any], _report: Mapping[str, Any], rows: Mapping[int, int]
    ) -> dict[str, set[int]]:
        return {name: set(rows.values())}

    return sources


def points_by_output(group: str | None = None) -> PointSources:
    """Pair each named output with its own input, supplied by keyword or in a keyed group."""

    def sources(arguments: Mapping[str, Any], _report: Mapping[str, Any], rows: PointRows) -> dict[str, set[int]]:
        name = rows.output
        if group is not None and name in (arguments.get(group) or {}):
            name = f"{group}[{name}]"
        return {name: set(rows.values())}

    return sources


def register[F: Callable[..., Any]](  # noqa: PLR0913
    *,
    id: str,
    version: int = 1,
    live: tuple[str, ...] = (),
    parallel: bool = False,
    fields: Mapping[str, Callable[[], Mapping[str, Any]]] | None = None,
    slot_parameters: Mapping[str, str | None] | None = None,
    point_sources: PointSources | None = None,
) -> Callable[[F], Algorithm]:
    """Register a built-in step algorithm under an id and version.

    `fields` gives, for a parameter that is a mapping, what reads the default, unit and meaning of its keys.
    `slot_parameters` names parameters that refer to slots. Use None for a path or list of paths, or a key
    whose string values name slots inside nested data.
    For derived IDs, `point_sources(arguments, report, output_rows)` returns the contributing stable point
    IDs by input name. `output_rows` maps selected row indices to stable IDs and `output_rows.output` names the
    output. Use `points_by_output()` when each output preserves IDs from the input of the same name. Source
    lookup runs only during tracing. By default, the same IDs are followed through Geometry inputs.
    """

    def registered(function: F) -> Algorithm:
        code = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
        made = TABLE[id, version] = Algorithm(
            id,
            version,
            function,
            code,
            frozenset(live),
            parallel=parallel,
            fields=fields or {},
            slot_parameters=types.MappingProxyType(dict(slot_parameters or {})),
            point_sources=point_sources,
        )
        return made

    return registered


def query[F: Callable[..., Any]](*, id: str) -> Callable[[F], F]:
    """Register a read-only query function so `kata.spec()` discovers it without making it a recipe step."""

    def registered(function: F) -> F:
        meta = QUERIES[id] = Query(id, function)

        @functools.wraps(function)
        def checked(*args: Any, **kwargs: Any) -> Any:
            _check_keywords(meta.signature, id, kwargs)
            return function(*args, **kwargs)

        return typing.cast("F", checked)

    return registered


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
    if top in ("__future__", "kata") or top in sys.stdlib_module_names or top in sys.builtin_module_names:
        return False
    if (source_dir / f"{top}.py").is_file() or (source_dir / top / "__init__.py").is_file():
        return True
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return True
    return _spec_is_local(spec)


def _local_helper_imports(path: Path, code: str) -> list[str]:
    try:
        tree = ast.parse(code, filename=str(path))
    except SyntaxError:
        return []
    found: list[str] = []
    for node in _iter_runtime_imports(tree):
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            found.append(f"{'.' * node.level}{node.module or ''}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if _is_local_module(node.module.split(".")[0], path.parent):
                found.append(node.module)
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if _is_local_module(alias.name.split(".")[0], path.parent))
    return list(dict.fromkeys(found))


def publish(  # noqa: PLR0913
    library: Library,
    function: Callable[..., Any],
    *,
    id: str,
    live: tuple[str, ...] = (),
    slot_parameters: Mapping[str, str | None] | None = None,
    point_sources: PointSources | None = None,
    **about: Any,
) -> Algorithm:
    """Store the file that defines `function` in the Library as an algorithm asset, and return it.

    The whole file is stored and loaded again by anyone who uses the asset, so give the algorithm a file of its own.
    `slot_parameters` and `point_sources` work as in `register`. Define the source lookup in the same file.
    `about` is the asset's source, author and license.
    """
    try:
        source_file = inspect.getsourcefile(function)
    except TypeError:
        source_file = None
    path = Path(source_file) if source_file else None
    if path is None or not path.is_file():
        name = getattr(function, "__qualname__", getattr(function, "__name__", repr(function)))
        message = f"cannot publish {name!r}: published algorithms must be defined in a real Python source file"
        raise ValueError(message)
    code = path.read_text(encoding="utf-8")
    if local := _local_helper_imports(path, code):
        warnings.warn(
            f"published algorithm {id!r} ({path.name}) imports local module(s) {', '.join(local)}; "
            "edits to helper modules will not change this asset's sha256 or invalidate cached steps. "
            "Keep published algorithms self-contained in one file.",
            UserWarning,
            stacklevel=2,
        )
    extra: dict[str, Any] = {"entry": function.__name__, "live": sorted(live)}
    if point_sources is not None:
        name = getattr(point_sources, "__name__", "")
        if not callable(point_sources) or function.__globals__.get(name) is not point_sources:
            message = "point_sources must be a named function in the published algorithm's file"
            raise ValueError(message)
        extra["point_sources"] = name
    if slot_parameters:
        extra["slot_parameters"] = dict(slot_parameters)
    return from_asset(library.add(id, code, kind="algorithm", extra=extra, **about))


def from_asset(asset: Asset) -> Algorithm:
    """Load an algorithm from a Library code asset, caching compiled modules by content SHA-256."""
    entry = asset.extra["entry"]
    live = frozenset(asset.extra.get("live", ()))
    slots = dict(asset.extra.get("slot_parameters", {}))
    sources = asset.extra.get("point_sources", "")
    key = (asset.sha256, asset.id, asset.version, entry, sources, live, frozenset(slots.items()))
    if key in _LOADED:
        return _LOADED[key]
    source_sha = hashlib.sha256(asset.content.encode()).hexdigest()
    module = _MODULES.get(source_sha)
    if module is None:
        module = types.ModuleType(f"kata_asset_{source_sha[:12]}")
        exec(compile(asset.content, f"{asset.id}@{asset.version}", "exec"), module.__dict__)  # noqa: S102
        _MODULES[source_sha] = module
    lookup = module.__dict__.get(sources)
    if sources and not callable(lookup):
        message = f"algorithm {asset.id!r} version {asset.version} has no callable point_sources {sources!r}"
        raise ValueError(message)
    made = _LOADED[key] = Algorithm(
        asset.id,
        asset.version,
        module.__dict__[entry],
        asset.sha256,
        live=live,
        origin="library",
        slot_parameters=types.MappingProxyType(slots),
        point_sources=lookup,
    )
    return made


def find(
    id: str,
    version: int,
    library: Library | None,
    sha256: str = "",
    *,
    origin: Literal["builtin", "library"] = "builtin",
) -> Algorithm | None:
    """Resolve built-ins at their current code and Library steps at their recorded content."""
    if origin == "builtin":
        return TABLE.get((id, version))
    if library is None or version not in library.versions(id):
        return None
    if sha256 and library.lacking({"asset": id, "version": version, "sha256": sha256}):
        return None
    found = library.get(id, version)
    return from_asset(found) if found.kind == "algorithm" and found.form == "code" else None
