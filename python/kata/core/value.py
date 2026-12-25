"""The four kinds of value. A value never changes: an edit returns a new value that shares what stayed the same."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import standard

if TYPE_CHECKING:
    from pathlib import Path
    from typing import IO

    from numpy.typing import NDArray

type Arrays = Mapping[str, Any]
_UINT64_MAX = (1 << 64) - 1


def _frozen(arrays: Mapping[str, Any], table: dict[str, dict[str, Any]] | None = None) -> Arrays:
    out = {}
    for name, given in arrays.items():
        array = np.asarray(given, dtype=standard.attribute(table or {}, name).get("type"))
        if array.dtype.hasobject:
            message = f"attribute {name!r} cannot have object dtype"
            raise TypeError(message)
        if array.flags.writeable:
            array = array.copy()
            array.flags.writeable = False
        out[name] = array
    return MappingProxyType(out)


def _freeze_plain(item: Any) -> Any:
    if isinstance(item, Mapping):
        return MappingProxyType({key: _freeze_plain(val) for key, val in item.items()})
    if isinstance(item, (list, tuple)):
        return tuple(_freeze_plain(val) for val in item)
    if isinstance(item, (set, frozenset)):
        message = f"{type(item).__name__} is not allowed in plain data; convert to a sorted list or tuple"
        raise TypeError(message)
    if isinstance(item, (bytes, bytearray, memoryview)):
        message = f"{type(item).__name__} is not allowed in plain data; store binary data in Data.arrays"
        raise TypeError(message)
    if isinstance(item, np.ndarray):
        message = "NumPy arrays are not allowed in plain data; store them in Data.arrays or convert via .tolist()"
        raise TypeError(message)
    if isinstance(item, np.generic):
        return item.item()
    return item


def _thaw_plain(item: Any) -> Any:
    if isinstance(item, Mapping):
        return {key: _thaw_plain(val) for key, val in item.items()}
    if isinstance(item, tuple):
        return [_thaw_plain(val) for val in item]
    return item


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
            object.__setattr__(self, element, _frozen(getattr(self, element), standard.GEOMETRY[element]))
        object.__setattr__(self, "whole", _freeze_plain(dict(self.whole)))

    def __repr__(self) -> str:
        # Printing a value lists what it has, not thousands of numbers.
        columns = [
            f"{name}={list(getattr(self, name))}" for name in (*standard.ELEMENTS, "whole") if getattr(self, name)
        ]
        points, faces = len(self.point.get("position", ())), len(self.face.get("size", ()))
        return f"Geometry({points} points, {faces} faces, {', '.join(columns)})"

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
        """Build a polygon `Geometry` from `(N, 3)` `positions`, flat or nested `corners` indices, and `sizes`.

        `sizes` may be a scalar (default `3` for triangles, `4` for quads) or a per-face corner-count sequence.
        `point_ids` and `face_ids` default to `0..N-1` `uint64` row numbers.
        """
        positions = np.asarray(positions)
        if positions.size > 0:
            pos_f32 = np.asarray(positions, dtype=np.float32)
            if not bool(np.isfinite(pos_f32).all()):
                message = "positions must be finite"
                raise ValueError(message)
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

    def _pack(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        arrays = {
            f"{element}/{name}": array
            for element in standard.ELEMENTS
            for name, array in getattr(self, element).items()
        }
        return {"whole": _thaw_plain(self.whole)}, arrays

    @classmethod
    def _unpack(cls, meta: Mapping[str, Any], arrays: Arrays) -> Geometry:
        columns: dict[str, dict[str, Any]] = {element: {} for element in standard.ELEMENTS}
        for key, array in arrays.items():
            element, name = key.split("/", 1)
            columns[element][name] = array
        return cls(**columns, whole=meta["whole"])


@dataclass(frozen=True, eq=False)
class Skeleton:
    """A table of joints: names, and a column per property, as the standard's `joint` table lists them.

    `parent` and `follow` are rows of other joints, -1 for none; `translation`, `rotation` (quaternion) and `scale`
    are the rest pose relative to the parent.
    """

    names: tuple[str, ...] = ()
    joint: Arrays = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "joint", _frozen(self.joint, standard.JOINT))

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
        object.__setattr__(self, "value", _freeze_plain(self.value))
        object.__setattr__(self, "arrays", _frozen(self.arrays))

    def to_plain(self) -> Any:
        """Return a mutable plain-Python copy of `self.value` (dicts and lists) safe for JSON and export APIs."""
        return _thaw_plain(self.value)

    def _pack(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        return {"value": _thaw_plain(self.value)}, dict(self.arrays)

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


def only_values(slots: Mapping[str, Any]) -> Mapping[str, Value]:
    """The mapping as it is; TypeError when a slot holds anything but one of the four kinds."""
    for slot, held in slots.items():
        if isinstance(held, tuple(KINDS.values())):
            continue
        message = f"{slot!r} holds a {type(held).__name__}, not a Geometry, Skeleton, Image or Data"
        if isinstance(held, tuple):
            message = f"{slot!r} holds a pair, a value with its report as the step returned them; give its first item"
        elif isinstance(held, Mapping):
            message += "; wrap plain data as kata.Data(...)"
        raise TypeError(message)
    return slots


def digest(value: Value) -> str:
    """The content check of a value: SHA-256 over its plain data and arrays."""
    meta, arrays = pack(value)
    sha = hashlib.sha256(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
    for name in sorted(arrays):
        array = arrays[name]
        sha.update(f"{name}:{array.dtype.str}:{array.shape}".encode())
        sha.update(np.ascontiguousarray(array).tobytes())
    return sha.hexdigest()


def digests(values: Mapping[str, Value], report: Any = None) -> str:
    """The content check of named values and a report; ValueError when a value would read back from a file changed."""
    named = {}
    for name, item in values.items():
        meta, _ = pack(item)
        if json.loads(json.dumps(meta, allow_nan=False)) != meta:
            message = f"{name!r} holds plain data that JSON does not give back as it was"
            raise ValueError(message)
        named[name] = digest(item)
    told = json.loads(json.dumps(report, allow_nan=False))
    return hashlib.sha256(json.dumps([named, told], sort_keys=True).encode()).hexdigest()


def nbytes(item: Value) -> int:
    """Total byte footprint of NumPy arrays held by `item`."""
    if isinstance(item, Geometry):
        return sum(int(arr.nbytes) for element in standard.ELEMENTS for arr in getattr(item, element).values())
    if isinstance(item, Skeleton):
        return sum(int(arr.nbytes) for arr in item.joint.values())
    if isinstance(item, Image):
        return int(item.pixels.nbytes)
    return sum(int(arr.nbytes) for arr in item.arrays.values())


def save(file: Path | IO[bytes], values: Mapping[str, Value], extra: Any = None) -> None:
    """Write named values, and plain data beside them, as one compressed NumPy archive."""
    metas: dict[str, Any] = {}
    columns: dict[str, Any] = {}
    for name, item in values.items():
        metas[name], arrays = pack(item)
        columns |= {f"{name}|{key}": array for key, array in arrays.items()}
    columns["|"] = np.array(json.dumps({"values": metas, "extra": extra}, allow_nan=False))
    np.savez_compressed(file, **columns)


def load(file: Path) -> tuple[dict[str, Value], Any]:
    with np.load(file, allow_pickle=False) as archive:
        header = json.loads(str(archive["|"]))
        arrays: dict[str, dict[str, NDArray[Any]]] = {name: {} for name in header["values"]}
        for key in archive.files:
            name, _, column = key.partition("|")
            if column:
                arrays[name][column] = archive[key]
    return {name: unpack(meta, arrays[name]) for name, meta in header["values"].items()}, header["extra"]


def _point_rows(held: Value | None, wanted: tuple[int, ...]) -> dict[int, int]:
    if not isinstance(held, Geometry) or "id" not in held.point:
        return {}
    wanted_u64 = np.array(
        [x for x in wanted if not isinstance(x, bool | np.bool_) and 0 <= x <= _UINT64_MAX],
        dtype=np.uint64,
    )
    if len(wanted_u64) == 0:
        return {}
    ids = held.point["id"]
    return {int(ids[row]): int(row) for row in np.flatnonzero(np.isin(ids, wanted_u64))}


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
        and not np.array_equal(
            before.point[name][old_rows],
            after.point[name][new_rows],
            equal_nan=bool(
                np.issubdtype(before.point[name].dtype, np.floating)
                and np.issubdtype(after.point[name].dtype, np.floating)
            ),
        )
        for name in before.point
    )
