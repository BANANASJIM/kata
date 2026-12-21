"""What an algorithm is to Kata: a function of values and parameters; built-ins live in TABLE, agent ones in Library."""

from __future__ import annotations

import hashlib
import inspect
import types
import typing
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kata.core import value

if TYPE_CHECKING:
    from collections.abc import Callable

    from kata.core.asset import Asset, Library

TABLE: dict[tuple[str, int], Algorithm] = {}
QUERIES: dict[str, Query] = {}
_MODULES: dict[str, types.ModuleType] = {}
_LOADED: dict[tuple[str, str, int, str, frozenset[str]], Algorithm] = {}
VALUES = tuple(value.KINDS.values())


def _flatten_hint(hint: Any) -> tuple[Any, ...]:
    if isinstance(hint, typing.TypeAliasType):
        return _flatten_hint(hint.__value__)
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        return tuple(item for arg in typing.get_args(hint) for item in _flatten_hint(arg))
    return (hint,)


def _collect_value_types(hint: Any) -> tuple[type, ...]:
    if isinstance(hint, typing.TypeAliasType):
        return _collect_value_types(hint.__value__)
    if hint in VALUES:
        return (hint,)
    args = typing.get_args(hint)
    if args:
        return tuple(dict.fromkeys(kind for arg in args for kind in _collect_value_types(arg)))
    return ()


def doc_summary(function: Callable[..., Any]) -> str:
    """First non-empty line of a callable's docstring, or an empty string."""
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
        return {
            "id": self.id,
            "kind": "query",
            "module": self.function.__module__,
            "summary": self.summary,
            "signature": f"{self.function.__name__}{signature}",
            "returns": _format_annotation(signature.return_annotation),
            "doc": inspect.getdoc(self.function),
            "parameters": {
                name: {"type": str(parameter.annotation)}
                | ({} if parameter.default is parameter.empty else {"default": parameter.default})
                for name, parameter in signature.parameters.items()
            },
        }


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

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)

    @cached_property
    def signature(self) -> inspect.Signature:
        """Cached signature of the underlying function."""
        return inspect.signature(self.function)

    @cached_property
    def _type_hints(self) -> dict[str, Any]:
        return typing.get_type_hints(self.function)

    @cached_property
    def _var_keyword(self) -> str | None:
        return next(
            (key for key, parameter in self.signature.parameters.items() if parameter.kind is parameter.VAR_KEYWORD),
            None,
        )

    @cached_property
    def inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input and the value types it takes. A `**name` input takes any number of values, each by a name."""
        hints = self._type_hints
        found = {}
        for name in self.signature.parameters:
            kinds = tuple(dict.fromkeys(kind for kind in _flatten_hint(hints.get(name)) if kind in VALUES))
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

    def allows_none(self, name: str) -> bool:
        """Whether a parameter accepts None (by annotation or default)."""
        key = self._parameter_name(name)
        parameter = self.signature.parameters.get(key)
        if parameter is None:
            return False
        if parameter.default is None:
            return True
        return types.NoneType in _flatten_hint(self._type_hints.get(key))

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
        return {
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
                | (
                    {}
                    if signature.parameters[name].default is inspect.Parameter.empty
                    else {"optional": True, "default": signature.parameters[name].default}
                )
                for name, kinds in inputs.items()
            },
            "parameters": {
                name: {"type": str(parameter.annotation)}
                | ({} if parameter.default is parameter.empty else {"default": parameter.default})
                for name, parameter in signature.parameters.items()
                if name not in inputs
            },
        }


def register[F: Callable[..., Any]](
    *, id: str, version: int = 1, live: tuple[str, ...] = (), parallel: bool = False
) -> Callable[[F], Algorithm]:
    """Register a built-in step algorithm under an id and version."""

    def registered(function: F) -> Algorithm:
        code = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
        made = TABLE[id, version] = Algorithm(id, version, function, code, frozenset(live), parallel=parallel)
        return made

    return registered


def query[F: Callable[..., Any]](*, id: str) -> Callable[[F], F]:
    """Register a read-only query function so `kata.spec()` discovers it without making it a recipe step."""

    def registered(function: F) -> F:
        QUERIES[id] = Query(id, function)
        return function

    return registered


def publish(
    library: Library, function: Callable[..., Any], *, id: str, live: tuple[str, ...] = (), **about: Any
) -> Algorithm:
    """Store the file that defines `function` in the Library as an algorithm asset, and return it.

    The whole file is stored and loaded again by anyone who uses the asset, so give the algorithm a file of its own.
    `about` is the asset's source, author and license.
    """
    code = Path(inspect.getsourcefile(function) or "").read_text()
    extra = {"entry": function.__name__, "live": list(live)}
    return from_asset(library.add(id, code, kind="algorithm", extra=extra, **about))


def from_asset(asset: Asset) -> Algorithm:
    """Load an algorithm from a Library code asset, caching compiled modules by content SHA-256."""
    entry = str(asset.extra["entry"])
    live = frozenset(asset.extra["live"])
    key = (asset.sha256, asset.id, asset.version, entry, live)
    if key in _LOADED:
        return _LOADED[key]
    module = _MODULES.get(asset.sha256)
    if module is None:
        module = types.ModuleType(f"kata_asset_{asset.sha256[:12]}")
        exec(compile(asset.content, f"{asset.id}@{asset.version}", "exec"), module.__dict__)  # noqa: S102
        _MODULES[asset.sha256] = module
    function = module.__dict__[entry]
    made = _LOADED[key] = Algorithm(asset.id, asset.version, function, asset.sha256, live)
    return made


def find(id: str, version: int, library: Library) -> Algorithm | None:
    """The algorithm a step names, from the built-in table or else from the Library; None when its code is nowhere."""
    if (id, version) in TABLE:
        return TABLE[id, version]
    if version not in library.versions(id):
        return None
    found = library.get(id, version)
    return from_asset(found) if found.kind == "algorithm" and found.form == "code" else None
