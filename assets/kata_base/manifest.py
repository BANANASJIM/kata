import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

type F = NDArray[np.float64]
type Params = dict[str, float]


class Data:
    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = raw

    def __getitem__(self, key: str) -> "Data":
        return Data(self._raw[key])

    def __contains__(self, key: str) -> bool:
        return key in self._raw

    def get(self, key: str) -> "Data":
        return Data(self._raw.get(key, {}))

    def __iter__(self) -> Iterator[str]:
        return iter(self._raw)

    def f(self, key: str) -> float:
        return float(self._raw[key])

    def s(self, key: str) -> str:
        return str(self._raw[key])

    def v(self, key: str) -> F:
        return np.asarray(self._raw[key], dtype=np.float64)

    def names(self, key: str) -> list[str]:
        return [str(item) for item in self._raw[key]]

    def raw(self) -> dict[str, Any]:
        return self._raw


def load(path: Path) -> Data:
    return Data(json.loads(path.read_text(encoding="utf-8")))


def resolve(manifest: Data, given: Params) -> Params:
    spec = manifest["params"]
    unknown = sorted(set(given) - set(spec))
    if unknown:
        msg = f"unknown params {unknown}; params: {', '.join(spec)}"
        raise ValueError(msg)
    return {name: given.get(name, spec[name].f("default")) for name in spec}


def hints(manifest: Data, params: Params) -> list[str]:
    spec = manifest["params"]
    return [
        f"{name}={value} is outside the typical range {spec[name].f('min')}..{spec[name].f('max')}"
        for name, value in params.items()
        if not spec[name].f("min") <= value <= spec[name].f("max")
    ]


def curve(table: Data, value: float) -> float:
    knots = table.v("knots")
    return float(np.interp(value, knots[:, 0], knots[:, 1]))
