"""The four kinds of value. A value never changes: an edit returns a new value that shares what stayed the same."""

from __future__ import annotations

import hashlib
import json
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import standard

if TYPE_CHECKING:
    from pathlib import Path
    from typing import IO

    from numpy.typing import NDArray

type Arrays = Mapping[str, Any]
ARCHIVE_ERRORS = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error)
_ARCHIVE_FORMAT = "kata.values.v2"
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1
_POSITION_COLS = 3
_MIN_FACE_SIZE = 3
_NDIM_2D = 2
_REPR_JOINT_LIMIT = 6
_REPR_KEY_LIMIT = 8
_REPR_ARRAY_LIMIT = 6
_REPR_SEQ_INLINE_LIMIT = 8
_REPR_STR_LIMIT = 60
_REPR_ITEM_LIMIT = 32
_REPR_QUOTE_PAD = 2
_REPR_FIELD_CHARS = 120
_REPR_ARRAY_FIELD_CHARS = 140
_REPR_INT_BITS = 256
_SLOT_ATTRIBUTES = {key for key, spec in standard.GEOMETRY["whole"].items() if spec["transfer"] == "slot"}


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


def _short_str(text: str, limit: int) -> str:
    rendered = repr(text[:limit])
    if len(text) <= limit and len(rendered) <= limit + _REPR_QUOTE_PAD:
        return rendered
    trimmed = rendered if len(rendered) <= limit + _REPR_QUOTE_PAD else f"{rendered[: limit + 1]}{rendered[0]}"
    return f"{trimmed}... ({len(text)} chars)"


def _short_repr(item: Any, limit: int) -> str:
    if isinstance(item, str):
        return _short_str(item, limit)
    if isinstance(item, Mapping):
        noun = "key" if len(item) == 1 else "keys"
        return f"Mapping({len(item)} {noun})"
    if isinstance(item, Sequence):
        noun = "item" if len(item) == 1 else "items"
        return f"{type(item).__name__}({len(item)} {noun})"
    if isinstance(item, int) and not isinstance(item, bool) and item.bit_length() > _REPR_INT_BITS:
        return f"int({item.bit_length()} bits)"
    try:
        rendered = repr(item)
    except ValueError:
        rendered = f"<{type(item).__name__}>"
    return rendered if len(rendered) <= limit else f"{rendered[:limit]}..."


def _format_preview(
    items: Sequence[str],
    total: int,
    *,
    max_chars: int,
    brackets: tuple[str, str] = ("[", "]"),
    show_total: bool = False,
) -> str:
    shown: list[str] = []
    used = 0
    for text in items:
        extra = len(text) + (2 if shown else 0)
        if shown and used + extra > max_chars:
            break
        shown.append(text)
        used += extra
    open_b, close_b = brackets
    if len(shown) < total:
        body = f"{open_b}{', '.join([*shown, '...'])}{close_b}"
        return f"{body} ({total} total)" if show_total else body
    return f"{open_b}{', '.join(shown)}{close_b}"


def _is_short_scalar(item: Any) -> bool:
    if item is None or isinstance(item, (bool, float)):
        return True
    if isinstance(item, int):
        return item.bit_length() <= _REPR_INT_BITS
    return isinstance(item, str) and len(item) <= _REPR_STR_LIMIT


def _summarize_plain(item: Any) -> str:
    if isinstance(item, Mapping):
        keys = [_short_repr(key, _REPR_ITEM_LIMIT) for key in islice(item, _REPR_KEY_LIMIT)]
        preview = _format_preview(keys, len(item), max_chars=_REPR_FIELD_CHARS, show_total=True)
        return f"keys={preview}"
    if isinstance(item, (list, tuple)):
        if len(item) <= _REPR_SEQ_INLINE_LIMIT and all(_is_short_scalar(elem) for elem in item):
            rendered = repr(item)
            if len(rendered) <= _REPR_STR_LIMIT:
                return rendered
        noun = "item" if len(item) == 1 else "items"
        return f"{type(item).__name__}({len(item)} {noun})"
    return _short_repr(item, _REPR_STR_LIMIT)


def _summarize_arrays(arrays: Arrays) -> str:
    entries = [
        f"{_short_repr(name, _REPR_ITEM_LIMIT)}: {arr.shape} {arr.dtype}"
        for name, arr in islice(arrays.items(), _REPR_ARRAY_LIMIT)
    ]
    return _format_preview(
        entries,
        len(arrays),
        max_chars=_REPR_ARRAY_FIELD_CHARS,
        brackets=("{", "}"),
        show_total=True,
    )


def _is_int_dtype(dtype: np.dtype[Any]) -> bool:
    return dtype.kind in ("i", "u")


def _is_valid_empty_int_dtype(dtype: np.dtype[Any]) -> bool:
    # Accept integer arrays and float64 (NumPy's default dtype for empty Python lists like `[]`).
    return _is_int_dtype(dtype) or dtype == np.float64


def _is_int_element(elem: Any) -> bool:
    return isinstance(elem, int | np.integer) and not isinstance(elem, bool | np.bool_ | np.timedelta64)


def _validate_positions(positions: Any) -> NDArray[np.float32]:
    try:
        arr = np.asarray(positions)
    except ValueError as exc:
        message = "positions must be a 2D numeric array of shape (N, 3)"
        raise ValueError(message) from exc
    if arr.ndim != _NDIM_2D or arr.shape[1] != _POSITION_COLS:
        message = f"positions must have shape (N, 3), got shape {arr.shape}"
        raise ValueError(message)
    if arr.dtype.kind not in ("i", "u", "f"):
        message = f"positions must have numeric dtype, got {arr.dtype}"
        raise ValueError(message)
    pos_f32 = np.asarray(arr, dtype=np.float32)
    if pos_f32.size > 0 and not bool(np.isfinite(pos_f32).all()):
        message = "positions must be finite"
        raise ValueError(message)
    return pos_f32


def _resolve_scalar_size(corners_arr: NDArray[Any], size: int) -> NDArray[np.uint32]:
    if size < _MIN_FACE_SIZE or size > _UINT32_MAX:
        size_text = _short_repr(size, _REPR_ITEM_LIMIT)
        message = f"sizes must be in [{_MIN_FACE_SIZE}, {_UINT32_MAX}], got {size_text}"
        raise ValueError(message)
    if corners_arr.ndim == _NDIM_2D:
        faces, width = corners_arr.shape
        if width < _MIN_FACE_SIZE:
            message = (
                f"corners has shape ({faces}, {width}) ({width} corners per face), "
                f"which is less than minimum face size {_MIN_FACE_SIZE}"
            )
            raise ValueError(message)
        if width != size:
            message = (
                f"corners has shape ({faces}, {width}) ({width} corners per face), "
                f"which does not match sizes={size}; pass sizes={width}"
            )
            raise ValueError(message)
        return np.full(faces, size, dtype=np.uint32)
    if len(corners_arr) % size != 0:
        message = f"len(corners)={len(corners_arr)} is not divisible by sizes={size}"
        raise ValueError(message)
    return np.full(len(corners_arr) // size, size, dtype=np.uint32)


def _resolve_sequence_sizes(corners_arr: NDArray[Any], sizes_arr: NDArray[Any]) -> NDArray[np.uint32]:
    if (sizes_arr.size > 0 and not _is_int_dtype(sizes_arr.dtype)) or (
        sizes_arr.size == 0 and not _is_valid_empty_int_dtype(sizes_arr.dtype)
    ):
        message = f"sizes must contain integers >= {_MIN_FACE_SIZE}, got dtype {sizes_arr.dtype}"
        raise ValueError(message)
    if sizes_arr.size > 0:
        min_size = int(sizes_arr.min())
        if min_size < _MIN_FACE_SIZE:
            message = f"every face size in sizes must be >= {_MIN_FACE_SIZE}, got {min_size}"
            raise ValueError(message)
        max_size = int(sizes_arr.max())
        if max_size > _UINT32_MAX:
            message = f"every face size in sizes must be <= {_UINT32_MAX}, got {max_size}"
            raise ValueError(message)
        total = int(sizes_arr.sum(dtype=np.int64))
    else:
        total = 0
    if corners_arr.ndim == _NDIM_2D:
        faces, width = corners_arr.shape
        if width < _MIN_FACE_SIZE:
            message = (
                f"corners has shape ({faces}, {width}) ({width} corners per face), "
                f"which is less than minimum face size {_MIN_FACE_SIZE}"
            )
            raise ValueError(message)
        if len(sizes_arr) != faces or (faces > 0 and not bool(np.all(sizes_arr == width))):
            message = (
                f"2D corners with shape ({faces}, {width}) requires {faces} face size(s) all equal to {width}; "
                "for mixed polygon sizes, pass flat 1D corners"
            )
            raise ValueError(message)
    if total != corners_arr.size:
        message = f"sum(sizes)={total} does not match len(corners)={corners_arr.size}"
        raise ValueError(message)
    return np.asarray(sizes_arr, dtype=np.uint32)


def _resolve_sizes(corners_arr: NDArray[Any], sizes: Any) -> NDArray[np.uint32]:
    if _is_int_element(sizes):
        return _resolve_scalar_size(corners_arr, int(sizes))
    try:
        sizes_arr = np.asarray(sizes)
    except ValueError as exc:
        message = f"sizes must be a scalar or 1D sequence of integers >= {_MIN_FACE_SIZE}"
        raise ValueError(message) from exc
    if sizes_arr.ndim == 0:
        if not _is_int_dtype(sizes_arr.dtype):
            message = f"sizes must be an integer >= {_MIN_FACE_SIZE}, got {_short_repr(sizes, _REPR_ITEM_LIMIT)}"
            raise ValueError(message)
        return _resolve_scalar_size(corners_arr, int(sizes_arr.item()))
    if sizes_arr.ndim == 1:
        return _resolve_sequence_sizes(corners_arr, sizes_arr)
    message = f"sizes must be a scalar or 1D sequence of integers >= {_MIN_FACE_SIZE}, got shape {sizes_arr.shape}"
    raise ValueError(message)


def _validate_corner_indices(flat_corners: NDArray[Any], num_points: int) -> NDArray[np.uint32]:
    if len(flat_corners) == 0:
        return np.empty(0, dtype=np.uint32)
    if num_points == 0:
        message = f"corner point index {int(flat_corners[0])} is out of bounds for 0 positions"
        raise ValueError(message)
    min_idx = int(flat_corners.min())
    if min_idx < 0:
        message = (
            f"corner point index {min_idx} is out of bounds for {num_points} positions (expected [0, {num_points - 1}])"
        )
        raise ValueError(message)
    max_idx = int(flat_corners.max())
    if max_idx >= num_points:
        message = (
            f"corner point index {max_idx} is out of bounds for {num_points} positions (expected [0, {num_points - 1}])"
        )
        raise ValueError(message)
    return np.asarray(flat_corners, dtype=np.uint32)


def _validate_corners_and_sizes(
    corners: Any,
    sizes: Any,
    num_points: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    try:
        corners_arr = np.asarray(corners)
    except ValueError as exc:
        message = (
            "corners must be a 1D flat sequence or rectangular 2D (F, K) array; "
            "for mixed polygon sizes, pass flat 1D corners with a per-face sizes sequence"
        )
        raise ValueError(message) from exc
    if corners_arr.ndim not in (1, _NDIM_2D):
        message = f"corners must be 1D (flat) or 2D (F, K), got shape {corners_arr.shape}"
        raise ValueError(message)
    if (corners_arr.size > 0 and not _is_int_dtype(corners_arr.dtype)) or (
        corners_arr.size == 0 and not _is_valid_empty_int_dtype(corners_arr.dtype)
    ):
        message = f"corners must contain integer point indices, got dtype {corners_arr.dtype}"
        raise ValueError(message)
    sizes_out = _resolve_sizes(corners_arr, sizes)
    return _validate_corner_indices(corners_arr.reshape(-1), num_points), sizes_out


def _is_nested_sequence(elem: Any) -> bool:
    return isinstance(elem, (Sequence, np.ndarray)) and not isinstance(elem, (str, bytes, bytearray))


def _ids_from_sequence(ids: Sequence[Any], expected: int, label: str, kind: str) -> NDArray[np.uint64]:
    for elem in ids:
        if _is_nested_sequence(elem):
            message = f"{label} must be 1D, got nested sequence"
            raise ValueError(message)
        if not _is_int_element(elem):
            message = f"{label} must contain non-negative uint64 integers, got {type(elem).__name__}"
            raise ValueError(message)
        val = int(elem)
        if val < 0:
            message = f"{label} must be non-negative, got {val}"
            raise ValueError(message)
        if val > _UINT64_MAX:
            message = f"{label} must contain non-negative uint64 integers, got {_short_repr(val, _REPR_ITEM_LIMIT)}"
            raise ValueError(message)
    if len(ids) != expected:
        message = f"{label} has length {len(ids)}, expected {expected} (matching {kind} count)"
        raise ValueError(message)
    return np.asarray(ids, dtype=np.uint64)


def _ids_from_array(arr: NDArray[Any], expected: int, label: str, kind: str) -> NDArray[np.uint64]:
    if arr.ndim != 1:
        message = f"{label} must be 1D, got shape {arr.shape}"
        raise ValueError(message)
    if len(arr) != expected:
        message = f"{label} has length {len(arr)}, expected {expected} (matching {kind} count)"
        raise ValueError(message)
    if arr.size == 0:
        if not _is_valid_empty_int_dtype(arr.dtype):
            message = f"{label} must contain non-negative uint64 integers, got dtype {arr.dtype}"
            raise ValueError(message)
        return np.empty(0, dtype=np.uint64)
    if not _is_int_dtype(arr.dtype):
        message = f"{label} must contain non-negative uint64 integers, got dtype {arr.dtype}"
        raise ValueError(message)
    if arr.dtype.kind == "i":
        min_id = int(arr.min())
        if min_id < 0:
            message = f"{label} must be non-negative, got {min_id}"
            raise ValueError(message)
    return np.asarray(arr, dtype=np.uint64)


def _validate_ids(
    ids: Any,
    expected: int,
    label: str,
    kind: str,
    *,
    unique: bool = False,
) -> NDArray[np.uint64]:
    if isinstance(ids, Sequence) and not isinstance(ids, (str, bytes, bytearray, range)):
        out = _ids_from_sequence(ids, expected, label, kind)
    else:
        out = _ids_from_array(np.asarray(ids), expected, label, kind)
    if unique and len(out) > 1:
        vals, counts = np.unique(out, return_counts=True)
        if len(vals) != len(out):
            dup = int(vals[counts > 1][0])
            message = f"{label} contains duplicate ID {dup}"
            raise ValueError(message)
    return out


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
        pos_f32 = _validate_positions(positions)
        flat_corners, sizes_out = _validate_corners_and_sizes(corners, sizes, len(pos_f32))
        p_ids = (
            np.arange(len(pos_f32), dtype=np.uint64)
            if point_ids is None
            else _validate_ids(point_ids, len(pos_f32), "point_ids", "point")
        )
        f_ids = (
            np.arange(len(sizes_out), dtype=np.uint64)
            if face_ids is None
            else _validate_ids(face_ids, len(sizes_out), "face_ids", "face", unique=True)
        )
        return cls(
            point={"id": p_ids, "position": pos_f32},
            corner={"point": flat_corners},
            face={"id": f_ids, "size": sizes_out},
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

    def __repr__(self) -> str:
        # Printing a value lists what it has, not thousands of numbers.
        count = len(self.names)
        noun = "joint" if count == 1 else "joints"
        if count == 0:
            parts = ["0 joints"]
        else:
            name_items = [_short_repr(name, _REPR_ITEM_LIMIT) for name in self.names[:_REPR_JOINT_LIMIT]]
            names_preview = _format_preview(name_items, count, max_chars=_REPR_FIELD_CHARS)
            parts = [f"{count} {noun}: {names_preview}"]
        if self.joint:
            col_items = [_short_repr(name, _REPR_ITEM_LIMIT) for name in islice(self.joint, _REPR_KEY_LIMIT)]
            cols_preview = _format_preview(col_items, len(self.joint), max_chars=_REPR_FIELD_CHARS)
            parts.append(f"joint={cols_preview}")
        return f"Skeleton({', '.join(parts)})"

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

    def __repr__(self) -> str:
        dims = "x".join(str(dim) for dim in self.pixels.shape) if self.pixels.ndim > 0 else "()"
        colorspace = _short_repr(self.colorspace, _REPR_ITEM_LIMIT)
        return f"Image({dims} {self.pixels.dtype}, colorspace={colorspace})"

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

    def __repr__(self) -> str:
        parts: list[str] = []
        if self.value is not None or not self.arrays:
            parts.append(_summarize_plain(self.value))
        if self.arrays:
            parts.append(f"arrays={_summarize_arrays(self.arrays)}")
        return f"Data({', '.join(parts)})"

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


def _unchanged(part: Geometry, source: Geometry) -> bool:
    if part is source:
        return True
    if part.whole != source.whole:
        return False
    for level in standard.ELEMENTS:
        a, b = getattr(part, level), getattr(source, level)
        if a.keys() != b.keys() or any(a[k] is not b[k] and not np.array_equal(a[k], b[k]) for k in a):
            return False
    return True


def for_slot(result: Any, arguments: Mapping[str, Any], previous: Any) -> Any:
    """Slot attributes stay on edits and exact copies. A new mesh has its own marks."""
    if not isinstance(result, Geometry) or not len(result.face.get("size", ())):
        return result
    changes = {}
    for key in _SLOT_ATTRIBUTES:
        if isinstance(arguments.get(key), bool):
            continue
        if isinstance(previous, Geometry) and key in previous.whole:
            if result.whole.get(key) != previous.whole[key]:
                changes[key] = previous.whole[key]
        elif key in result.whole:
            sources = [
                part
                for part in arguments.values()
                if isinstance(part, Geometry) and part.whole.get(key) == result.whole[key]
            ]
            if sources and not any(_unchanged(result, part) for part in sources):
                changes[key] = None
    return result.replace(whole=changes) if changes else result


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


def file_digest(path: Path) -> str:
    """The content check of one file on disk: SHA-256 over its raw bytes."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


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


def pack_named(values: Mapping[str, Value]) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Keep both the output and column name in each array key. Either may contain delimiters."""
    metas: dict[str, Any] = {}
    columns: dict[str, NDArray[Any]] = {}
    for name, item in values.items():
        metas[name], arrays = pack(item)
        for column, array in arrays.items():
            columns[json.dumps((name, column))] = array
    return metas, columns


def unpack_named(metas: Mapping[str, Any], columns: Arrays) -> dict[str, Value]:
    arrays: dict[str, dict[str, NDArray[Any]]] = {name: {} for name in metas}
    for key, array in columns.items():
        match json.loads(key):
            case [str(name), str(column)] if name in arrays:
                arrays[name][column] = array
            case _:
                message = f"unexpected array key {key!r}"
                raise ValueError(message)
    return {name: unpack(meta, arrays[name]) for name, meta in metas.items()}


def save(file: Path | IO[bytes], values: Mapping[str, Value], extra: Any = None) -> None:
    """Write named values, and plain data beside them, as one compressed NumPy archive."""
    metas, columns = pack_named(values)
    header = {"format": _ARCHIVE_FORMAT, "values": metas, "extra": extra}
    columns["|"] = np.array(json.dumps(header, allow_nan=False))
    np.savez_compressed(file, allow_pickle=False, **columns)


def _header(archive: Any) -> tuple[dict[str, Any], Any]:
    header = json.loads(str(archive["|"]))
    if not isinstance(header, dict) or header.get("format") != _ARCHIVE_FORMAT:
        message = f"unsupported value archive. Rebuild it with this version of Kata ({_ARCHIVE_FORMAT})"
        raise ValueError(message)
    match header:
        case {"values": dict(metas), "extra": extra} if all(isinstance(meta, dict) for meta in metas.values()):
            return metas, extra
        case _:
            message = "archive header requires a mapping of names to value descriptions and an extra field"
            raise ValueError(message)


def metadata(file: Path) -> dict[str, Any]:
    """Read the named value descriptions without materializing any of their arrays."""
    with file.open("rb") as stream, np.lib.npyio.NpzFile(stream) as archive:
        return _header(archive)[0]


def load(file: Path) -> tuple[dict[str, Value], Any]:
    with file.open("rb") as stream, np.lib.npyio.NpzFile(stream) as archive:
        metas, extra = _header(archive)
        columns = {key: archive[key] for key in archive.files if key != "|"}
    return unpack_named(metas, columns), extra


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
