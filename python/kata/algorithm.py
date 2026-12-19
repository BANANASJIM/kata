"""What an algorithm is to Kata: a function of values and parameters, one table for built-in and agent ones."""

from __future__ import annotations

import hashlib
import inspect
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kata import value

if TYPE_CHECKING:
    from collections.abc import Callable

    from kata.asset import Asset, Library

TABLE: dict[tuple[str, int], Algorithm] = {}
VALUES = tuple(value.KINDS.values())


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

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)

    @property
    def inputs(self) -> dict[str, tuple[type, ...]]:
        """Each data input and the value types it takes. A `**name` input takes any number of values, each by a name."""
        hints = typing.get_type_hints(self.function)
        found = {}
        for name in inspect.signature(self.function).parameters:
            kinds = tuple(kind for kind in typing.get_args(hints.get(name)) or (hints.get(name),) if kind in VALUES)
            if kinds:
                found[name] = kinds
        return found

    def takes(self, name: str) -> tuple[tuple[type, ...], bool] | None:
        """For an argument that is a data input: the value types it takes and whether it reads live by default."""
        parameters = inspect.signature(self.function).parameters
        if name not in parameters:
            name = next((key for key, parameter in parameters.items() if parameter.kind is parameter.VAR_KEYWORD), name)
        kinds = self.inputs.get(name)
        return (kinds, name in self.live) if kinds else None

    @property
    def spec(self) -> dict[str, Any]:
        """Everything an agent needs to call it, read from the function itself."""
        signature = inspect.signature(self.function)
        inputs = self.inputs
        return {
            "id": self.id,
            "version": self.version,
            "signature": f"{self.function.__name__}{signature}",
            "doc": inspect.getdoc(self.function),
            "inputs": {
                name: {"type": [kind.__name__ for kind in kinds], "read": "live" if name in self.live else "at"}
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
    *, id: str, version: int = 1, live: tuple[str, ...] = ()
) -> Callable[[F], Algorithm]:
    """Register a function under an id and version."""

    def registered(function: F) -> Algorithm:
        code = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
        made = TABLE[id, version] = Algorithm(id, version, function, code, frozenset(live))
        return made

    return registered


def publish(
    library: Library, function: Callable[..., Any], *, id: str, live: tuple[str, ...] = (), **about: Any
) -> Algorithm:
    """Store the file that defines `function` in the Library as an algorithm asset, and register it.

    The whole file is stored and loaded again by anyone who uses the asset, so give the algorithm a file of its own.
    `about` is the asset's source, author and license.
    """
    code = Path(inspect.getsourcefile(function) or "").read_text()
    extra = {"entry": function.__name__, "live": list(live)}
    return _loaded(library.add(id, code, kind="algorithm", extra=extra, **about))


def _loaded(asset: Asset) -> Algorithm:
    module = types.ModuleType(f"kata_asset_{asset.sha256[:12]}")
    exec(compile(asset.content, f"{asset.id}@{asset.version}", "exec"), module.__dict__)  # noqa: S102
    function = module.__dict__[asset.extra["entry"]]
    made = TABLE[asset.id, asset.version] = Algorithm(
        asset.id, asset.version, function, asset.sha256, frozenset(asset.extra["live"])
    )
    return made


def find(id: str, version: int, library: Library) -> Algorithm | None:
    """The algorithm a step names, from the table or else from the Library; None when its code is nowhere."""
    if (id, version) in TABLE:
        return TABLE[id, version]
    return _loaded(library.get(id, version)) if version in library.versions(id) else None
