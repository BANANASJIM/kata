"""The four kinds of value. A value never changes: an edit returns a new value that shares what stayed the same."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from kata import standard

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

type Arrays = Mapping[str, Any]


def _frozen(arrays: Mapping[str, Any], registered: Mapping[str, Mapping[str, Any]] = MappingProxyType({})) -> Arrays:
    out = {}
    for name, given in arrays.items():
        array = np.asarray(given, dtype=registered.get(name, {}).get("type"))
        if array.flags.writeable:
            array = array.copy()
            array.flags.writeable = False
        out[name] = array
    return MappingProxyType(out)


def _merged(old: Arrays, changes: Mapping[str, Any]) -> dict[str, Any]:
    kept = {name: array for name, array in old.items() if name not in changes}
    return kept | {name: array for name, array in changes.items() if array is not None}


@dataclass(frozen=True, eq=False)
class Geometry:
    """Points, corners, faces and edges, each with named attribute columns, and attributes of the whole.

    A face is `size` consecutive corners; a corner names its `point`. Points and faces carry a stable `id`.
    """

    point: Arrays = field(default_factory=dict)
    corner: Arrays = field(default_factory=dict)
    face: Arrays = field(default_factory=dict)
    edge: Arrays = field(default_factory=dict)
    whole: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for element in standard.ELEMENTS:
            object.__setattr__(self, element, _frozen(getattr(self, element), standard.ATTRIBUTES[element]))
        object.__setattr__(self, "whole", MappingProxyType(dict(self.whole)))

    @classmethod
    def polygons(
        cls,
        positions: Any,
        corners: Any,
        sizes: Any = 3,
        *,
        point_ids: Any = None,
        face_ids: Any = None,
    ) -> Geometry:
        """A polygon mesh. IDs default to row numbers."""
        positions = np.asarray(positions)
        corners = np.asarray(corners).reshape(-1)
        sizes = np.asarray(sizes)
        if sizes.ndim == 0:
            sizes = np.full(len(corners) // int(sizes), sizes)
        return cls(
            point={"id": np.arange(len(positions)) if point_ids is None else point_ids, "position": positions},
            corner={"point": corners},
            face={"id": np.arange(len(sizes)) if face_ids is None else face_ids, "size": sizes},
        )

    def replace(self, **changes: Mapping[str, Any]) -> Geometry:
        """A geometry with some attributes set; an attribute given as None is removed."""
        return Geometry(
            **{name: _merged(getattr(self, name), change) for name, change in changes.items()},
            **{name: getattr(self, name) for name in (*standard.ELEMENTS, "whole") if name not in changes},
        )

    def triangles(self) -> NDArray[np.uint32]:
        """Point rows of each triangle, polygons fanned from their first corner."""
        size, point = self.face["size"].astype(np.int64), self.corner["point"]
        count = size - 2
        first = np.repeat(np.cumsum(size) - size, count)
        step = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count)
        return np.stack([point[first], point[first + step + 1], point[first + step + 2]], axis=1)

    def mesh(self) -> dict[str, NDArray[Any]]:
        """The arrays a numeric kernel takes: positions, fanned triangles, polygon sizes and stable IDs."""
        return {
            "positions": self.point["position"],
            "indices": self.triangles(),
            "polygon_sizes": self.face["size"],
            "point_ids": self.point["id"],
            "face_ids": self.face["id"],
        }

    def _pack(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        arrays = {
            f"{element}/{name}": array
            for element in standard.ELEMENTS
            for name, array in getattr(self, element).items()
        }
        return {"whole": dict(self.whole)}, arrays

    @classmethod
    def _unpack(cls, meta: Mapping[str, Any], arrays: Arrays) -> Geometry:
        columns: dict[str, dict[str, Any]] = {element: {} for element in standard.ELEMENTS}
        for key, array in arrays.items():
            element, name = key.split("/", 1)
            columns[element][name] = array
        return cls(**columns, whole=meta["whole"])


@dataclass(frozen=True, eq=False)
class Skeleton:
    """A table of joints: names, and a column per property (parent, rest translation and rotation, ...)."""

    names: tuple[str, ...] = ()
    joint: Arrays = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "joint", _frozen(self.joint))

    def _pack(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        return {"names": list(self.names)}, dict(self.joint)

    @classmethod
    def _unpack(cls, meta: Mapping[str, Any], arrays: Arrays) -> Skeleton:
        return cls(meta["names"], arrays)


@dataclass(frozen=True, eq=False)
class Image:
    """Pixels as height by width by channels, in a named color space."""

    pixels: NDArray[Any]
    colorspace: str = "srgb"

    def __post_init__(self) -> None:
        object.__setattr__(self, "pixels", _frozen({"pixels": self.pixels})["pixels"])

    def _pack(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        return {"colorspace": self.colorspace}, {"pixels": self.pixels}

    @classmethod
    def _unpack(cls, meta: Mapping[str, Any], arrays: Arrays) -> Image:
        return cls(arrays["pixels"], meta["colorspace"])


@dataclass(frozen=True, eq=False)
class Data:
    """Plain data that JSON can hold, with named arrays beside it."""

    value: Any = None
    arrays: Arrays = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "arrays", _frozen(self.arrays))

    def _pack(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        return {"value": self.value}, dict(self.arrays)

    @classmethod
    def _unpack(cls, meta: Mapping[str, Any], arrays: Arrays) -> Data:
        return cls(meta["value"], arrays)


type Value = Geometry | Skeleton | Image | Data
KINDS: dict[str, type[Geometry | Skeleton | Image | Data]] = {
    "geometry": Geometry,
    "skeleton": Skeleton,
    "image": Image,
    "data": Data,
}


def pack(value: Value) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """A value as plain data and named arrays; `unpack` reverses it."""
    meta, arrays = value._pack()  # noqa: SLF001
    return {"kind": next(kind for kind, cls in KINDS.items() if cls is type(value)), **meta}, arrays


def unpack(meta: Mapping[str, Any], arrays: Arrays) -> Value:
    return KINDS[meta["kind"]]._unpack(meta, arrays)  # noqa: SLF001


def digest(value: Value) -> str:
    """The content check of a value: SHA-256 over its plain data and arrays."""
    meta, arrays = pack(value)
    sha = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for name in sorted(arrays):
        array = arrays[name]
        sha.update(f"{name}:{array.dtype.str}:{array.shape}".encode())
        sha.update(np.ascontiguousarray(array).tobytes())
    return sha.hexdigest()


def save(file: Path, values: Mapping[str, Value], extra: Any = None) -> None:
    """Write named values, and plain data beside them, as one NumPy archive."""
    metas: dict[str, Any] = {}
    columns: dict[str, Any] = {}
    for name, item in values.items():
        metas[name], arrays = pack(item)
        columns |= {f"{name}|{key}": array for key, array in arrays.items()}
    columns["|"] = np.array(json.dumps({"values": metas, "extra": extra}))
    np.savez(file, **columns)


def load(file: Path) -> tuple[dict[str, Value], Any]:
    with np.load(file, allow_pickle=False) as archive:
        header = json.loads(str(archive["|"]))
        arrays: dict[str, dict[str, NDArray[Any]]] = {name: {} for name in header["values"]}
        for key in archive.files:
            name, _, column = key.rpartition("|")
            if column:
                arrays[name][column] = archive[key]
    return {name: unpack(meta, arrays[name]) for name, meta in header["values"].items()}, header["extra"]


def _point_rows(held: Value | None, wanted: tuple[int, ...]) -> dict[int, int]:
    if not isinstance(held, Geometry) or "id" not in held.point:
        return {}
    ids = held.point["id"]
    return {int(ids[row]): int(row) for row in np.flatnonzero(np.isin(ids, wanted))}


def points_differ(before: Value | None, after: Value | None, wanted: tuple[int, ...]) -> bool:
    """Whether any of `wanted` point IDs was created, removed or changed in any point attribute."""
    old, new = _point_rows(before, wanted), _point_rows(after, wanted)
    if old.keys() != new.keys():
        return True
    if not new or not isinstance(before, Geometry) or not isinstance(after, Geometry):
        return False
    if before.point.keys() != after.point.keys():
        return True
    old_rows, new_rows = [old[pid] for pid in new], [new[pid] for pid in new]
    return any(
        not (old_rows == new_rows and before.point[name] is after.point[name])
        and not np.array_equal(before.point[name][old_rows], after.point[name][new_rows])
        for name in before.point
    )
