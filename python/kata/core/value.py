"""The four kinds of value. A value never changes: an edit returns a new value that shares what stayed the same."""

from __future__ import annotations

import hashlib
import json
import math
import os
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from kata.core import standard
from kata.core.buffer import _ArrayTable, _Slot, check_storage_dtype, plain_scalar, snapshot

if TYPE_CHECKING:
    from typing import IO

    from numpy.typing import NDArray

type Arrays = Mapping[str, Any]
ARCHIVE_ERRORS = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error)
_ARCHIVE_FORMAT = "kata.values.v2"
_UINT32_MAX = (1 << 32) - 1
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


def _inferred_array(given: Any, name: str) -> NDArray[Any]:
    if isinstance(given, (list, tuple)):
        items = np.asarray(given, dtype=object)
        for i, item in enumerate(items.flat):
            if isinstance(item, np.ndarray) and item.ndim == 0:
                items.flat[i] = item[()]
        if items.size and all(is_int_element(x) for x in items.flat):
            dtype = np.uint64 if int(items.max()) > np.iinfo(np.int64).max else np.int64
            return checked_int_array(items, np.dtype(dtype), name=name)
        booleans = sum(isinstance(x, (bool, np.bool_)) for x in items.flat)
        if 0 < booleans < items.size:
            message = f"array {name!r} mixes booleans with other values"
            raise ValueError(message)
    return np.asarray(given)


type _Schema = dict[str, dict[str, Any]]


def point_maximum(ids: NDArray[np.uint64], values: NDArray[Any]) -> NDArray[Any]:
    """Give every copy of a stable point ID its strongest value."""
    if np.all(ids[:-1] < ids[1:]):
        return values
    _, first, groups = np.unique(ids, return_index=True, return_inverse=True)
    if len(first) == len(ids):
        return values
    strongest = values[first]
    np.maximum.at(strongest, groups, values)
    return strongest[groups]


def point_scalar(name: str, given: Any, positions: Any, ids: Any) -> NDArray[Any]:
    """Validate every source row before reducing seam copies, including rows that will be discarded."""
    spec = standard.GEOMETRY["point"][name]
    raw = np.asarray(given)
    check_storage_dtype(raw.dtype, path=name)
    if raw.dtype.kind not in "fiu":
        message = f"{name} requires real numbers"
        raise TypeError(message)
    if positions is None or raw.shape != (len(positions),):
        message = f"{name} needs one scalar per point"
        raise ValueError(message)
    lower = spec.get("minimum", np.finfo(spec["type"]).min)
    upper = spec.get("maximum", np.finfo(spec["type"]).max)
    if not (np.isfinite(raw).all() and (raw >= lower).all() and (raw <= upper).all()):
        message = f"{name} must be finite and in [{lower}, {upper}]"
        raise ValueError(message)
    array = np.asarray(raw, dtype=spec["type"])
    if spec.get("seam") == "max" and ids is not None:
        id_array = (
            ids
            if isinstance(ids, np.ndarray) and ids.dtype == np.uint64
            else checked_int_array(ids, np.dtype(np.uint64), name="id")
        )
        return point_maximum(id_array, array)
    return array


def _cast_column(given: Any, dtype: np.dtype[Any], name: str) -> NDArray[Any]:
    # A single-field record can silently cast to its numeric field, even inside an object array.
    raw = _inferred_array(given, name) if name == "position" else np.asarray(given)
    check_storage_dtype(raw.dtype, path=name)
    if raw.dtype.hasobject:
        for item in raw.flat:
            if isinstance(item, (np.generic, np.ndarray)):
                check_storage_dtype(item.dtype, path=name)
    if name == "position" and raw.dtype.kind not in "fiu":
        message = f"position must have numeric dtype, got {raw.dtype}"
        raise TypeError(message)
    return np.asarray(raw, dtype=dtype)


def _column(name: str, given: Any, table: _Schema | None = None) -> _Slot:
    target = standard.attribute(table or {}, name).get("type")
    if isinstance(given, np.ndarray) and (target is None or given.dtype == target):
        array = given
    elif target is None:
        array = _inferred_array(given, name)
    elif is_int_dtype(dtype := np.dtype(target)):
        if isinstance(given, (np.ndarray, np.generic)):
            check_storage_dtype(given.dtype, path=name)
        array = checked_int_array(given, dtype, name=name)
    else:
        array = _cast_column(given, dtype, name)
    if array.dtype.hasobject:
        message = f"attribute {name!r} cannot have object dtype"
        raise TypeError(message)
    return snapshot(array)


def _bounded(table: _Schema | None, name: str) -> bool:
    spec = standard.attribute(table or {}, name)
    return "minimum" in spec or bool(spec.get("finite"))


def _bounded_column(slots: Mapping[str, _Slot], name: str, given: Any) -> _Slot:
    positions = slots["position"].view() if "position" in slots else None
    ids = slots["id"].view() if "id" in slots else None
    return snapshot(point_scalar(name, given, positions, ids))


@dataclass(frozen=True, slots=True, eq=False)
class _Columns(_ArrayTable):
    schema: _Schema | None = field(repr=False)

    def updated(self, changes: Arrays) -> _Columns:
        slots = dict(self.slots)
        bounded: list[tuple[str, Any]] = []
        for name, given in changes.items():
            if given is None:
                slots.pop(name, None)
            elif _bounded(self.schema, name):
                bounded.append((name, given))
            else:
                slots[name] = _column(name, given, self.schema)
        for name, given in bounded:
            slots[name] = _bounded_column(slots, name, given)
        if "id" in changes or "position" in changes:
            touched = {name for name, _ in bounded}
            point_count = slots["position"].shape[0] if "position" in slots else None
            for name in list(slots):
                if name in touched or not _bounded(self.schema, name):
                    continue
                if "id" in changes or point_count is None or slots[name].shape != (point_count,):
                    slots[name] = _bounded_column(slots, name, slots[name].view())
        return _Columns(MappingProxyType(slots), self.schema)


def _frozen(arrays: Arrays, table: _Schema | None = None) -> _Columns:
    if isinstance(arrays, _Columns) and arrays.schema is table:
        return arrays
    slots: dict[str, _Slot] = {}
    bounded: list[tuple[str, Any]] = []
    for name, given in arrays.items():
        if _bounded(table, name):
            bounded.append((name, given))
        else:
            slots[name] = _column(name, given, table)
    for name, given in bounded:
        slots[name] = _bounded_column(slots, name, given)
    return _Columns(MappingProxyType(slots), table)


def _shared(a: Arrays, b: Arrays, name: str) -> bool:
    return isinstance(a, _Columns) and isinstance(b, _Columns) and a.slots[name] is b.slots[name]


def _freeze_mapping(item: Mapping[Any, Any], path: str, *, report: bool = False) -> Mapping[str, Any]:
    if not isinstance(item, Mapping):
        message = f"{path}: expected a mapping with str keys, got {type(item).__name__}"
        raise TypeError(message)
    frozen = {}
    for key, val in item.items():
        if not isinstance(key, str):
            message = f"{path}[{_short_repr(key, _REPR_ITEM_LIMIT)}]: plain data keys must be str"
            raise TypeError(message)
        frozen[key] = _freeze_plain(val, path=f"{path}.{key}", report=report)
    return MappingProxyType(frozen)


def _freeze_plain(item: Any, *, path: str = "$", report: bool = False) -> Any:
    # Direct calls can expose typed arrays. Receipts store their values as JSON numbers.
    if report and isinstance(item, np.ndarray):
        item = item.tolist()
    if isinstance(item, np.generic):
        item = plain_scalar(item, path=path)
    if item is None or isinstance(item, (bool, int, str)):
        return item
    if isinstance(item, float):
        if not report and not math.isfinite(item):
            message = f"{path}: plain data requires finite numbers, got {item}"
            raise ValueError(message)
        return item
    if isinstance(item, Mapping):
        return _freeze_mapping(item, path, report=report)
    if isinstance(item, (list, tuple)):
        return tuple(_freeze_plain(val, path=f"{path}[{i}]", report=report) for i, val in enumerate(item))
    if isinstance(item, np.ndarray):
        message = f"{path}: NumPy arrays are not allowed in plain data; store them in Data.arrays or use .tolist()"
    else:
        message = f"{path}: {type(item).__name__} is not allowed in plain data"
    raise TypeError(message)


def report_warnings(report: Any) -> tuple[str, ...]:
    if report is None:
        return ()
    if not isinstance(report, Mapping):
        message = "report must be a mapping or None"
        raise TypeError(message)
    raw = report.get("warnings")
    if raw is None:
        return ()
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, (str, bytes, bytearray))
        or not all(isinstance(item, str) for item in raw)
    ):
        message = "report.warnings must be a sequence of strings"
        raise TypeError(message)
    return tuple(raw)


def public_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Expose an empty list even for cached and frozen reports, without changing their stored content."""
    return {**report, "warnings": list(report_warnings(report))}


def freeze_report(report: Any) -> Any:
    # Non-finite diagnostics are readable in memory. Saving or freezing a step requires finite JSON.
    return _freeze_plain(report, path="report", report=True)


def _thaw_plain(item: Any) -> Any:
    if isinstance(item, Mapping):
        return {key: _thaw_plain(val) for key, val in item.items()}
    if isinstance(item, tuple):
        return [_thaw_plain(val) for val in item]
    return item


def _merged(old: Arrays, changes: Mapping[str, Any]) -> Arrays:
    if isinstance(old, _Columns):
        return old.updated(changes)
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


def is_int_dtype(dtype: np.dtype[Any]) -> bool:
    return dtype.kind in ("i", "u")


def is_int_element(elem: Any) -> bool:
    return isinstance(elem, int | np.integer) and not isinstance(elem, bool | np.bool_ | np.timedelta64)


def contains_bool(value: Any) -> bool:
    """Whether a number, array or nested sequence holds a bool, which NumPy would read as 0 or 1."""
    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == np.dtype(bool) or (
            value.dtype == np.dtype(object) and any(contains_bool(v) for v in value.ravel())
        )
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(contains_bool(v) for v in value)
    return False


def _integer_input(given: Any, expected: str) -> NDArray[Any]:
    if isinstance(given, np.ndarray):
        array = np.asarray(given)
        if is_int_dtype(array.dtype) or (not array.size and array.dtype == np.float64):
            return array
        if array.dtype != object or not array.size:
            message = f"{expected}, got dtype {array.dtype}"
            raise ValueError(message)
    else:
        # Inference can round mixed integers to float64 or hide a bool among integers.
        array = np.asarray(given, dtype=object)
    for item in array.flat:
        if not is_int_element(item):
            message = f"{expected}, got {type(item).__name__}"
            raise ValueError(message)
    return array


def checked_int_array(given: Any, target_dtype: np.dtype[Any], *, name: str) -> NDArray[Any]:
    """Check every integer before casting, preserving the input shape and full integer range."""
    if isinstance(given, np.ndarray) and given.dtype == target_dtype:
        return np.asarray(given)
    limits = np.iinfo(target_dtype)
    kind = f"non-negative {target_dtype}" if limits.min == 0 else str(target_dtype)
    expected = f"{name} must contain {kind} integers"
    array = _integer_input(given, expected)
    if array.size:
        low, high = int(array.min()), int(array.max())
        if limits.min == 0 and low < 0:
            message = f"{name} must be non-negative, got {_short_repr(low, _REPR_ITEM_LIMIT)}"
            raise ValueError(message)
        if low < limits.min or high > limits.max:
            bad = low if low < limits.min else high
            message = f"{expected} in [{limits.min}, {limits.max}], got {_short_repr(bad, _REPR_ITEM_LIMIT)}"
            raise ValueError(message)
    return np.asarray(array, dtype=target_dtype)


def _validate_positions(positions: Any) -> NDArray[np.float32]:
    try:
        arr = _inferred_array(positions, "position")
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
    if isinstance(sizes, np.ndarray) and sizes.ndim == 0:
        sizes = sizes[()]
    if is_int_element(sizes):
        return _resolve_scalar_size(corners_arr, int(sizes))
    if np.isscalar(sizes):
        message = f"sizes must be an integer >= {_MIN_FACE_SIZE}, got {_short_repr(sizes, _REPR_ITEM_LIMIT)}"
        raise ValueError(message)
    sizes_arr = _integer_input(sizes, f"sizes must contain integers >= {_MIN_FACE_SIZE} as a scalar or 1D sequence")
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
    corners_arr = _integer_input(
        corners,
        "corners must contain integer point indices. For mixed polygon sizes, pass flat corners and a sizes sequence",
    )
    if corners_arr.ndim not in (1, _NDIM_2D):
        message = f"corners must be 1D (flat) or 2D (F, K), got shape {corners_arr.shape}"
        raise ValueError(message)
    sizes_out = _resolve_sizes(corners_arr, sizes)
    return _validate_corner_indices(corners_arr.reshape(-1), num_points), sizes_out


def _is_nested_sequence(elem: Any) -> bool:
    return isinstance(elem, (Sequence, np.ndarray)) and not isinstance(elem, (str, bytes, bytearray))


def _validate_ids(
    ids: Any,
    expected: int,
    label: str,
    kind: str,
    *,
    unique: bool = False,
) -> NDArray[np.uint64]:
    if (
        isinstance(ids, Sequence)
        and not isinstance(ids, (str, bytes, bytearray, range))
        and any(_is_nested_sequence(elem) for elem in ids)
    ):
        message = f"{label} must be 1D, got nested sequence"
        raise ValueError(message)
    out = checked_int_array(ids, np.dtype(np.uint64), name=label)
    if out.ndim != 1:
        message = f"{label} must be 1D, got shape {out.shape}"
        raise ValueError(message)
    if len(out) != expected:
        message = f"{label} has length {len(out)}, expected {expected} (matching {kind} count)"
        raise ValueError(message)
    if unique and len(out) > 1:
        vals, counts = np.unique(out, return_counts=True)
        if len(vals) != len(out):
            dup = int(vals[counts > 1][0])
            message = f"{label} contains duplicate ID {dup}"
            raise ValueError(message)
    return out


@dataclass(frozen=True, eq=False)
class Geometry:
    """The data type of a mesh or curve: points, corners, polygon faces and edges, with columns of attributes on each.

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
        object.__setattr__(self, "whole", _freeze_mapping(self.whole, "$"))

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
        """Make a mesh from arrays: `(N, 3)` `positions`, flat or nested `corners` indices, and `sizes`.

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
        """Set or remove attributes of a mesh, such as positions, colors or UVs; None removes one."""
        return Geometry(
            **{name: _merged(getattr(self, name), change) for name, change in changes.items()},
            **{name: getattr(self, name) for name in (*standard.ELEMENTS, "whole") if name not in changes},
        )

    def _pack(self) -> tuple[dict[str, Any], Mapping[str, _Slot]]:
        arrays = {
            f"{element}/{name}": array
            for element in standard.ELEMENTS
            for name, array in getattr(self, element).slots.items()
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
    """How bones are stored: joint names, and a column per property, as the standard's `joint` table lists them.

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

    def _pack(self) -> tuple[dict[str, Any], Mapping[str, _Slot]]:
        return {"names": list(self.names)}, cast("_Columns", self.joint).slots

    @classmethod
    def _unpack(cls, meta: Mapping[str, Any], arrays: Arrays) -> Skeleton:
        return cls(meta["names"], arrays)


@dataclass(frozen=True, eq=False, init=False)
class Image:
    """How a texture or picture is stored: an array of pixels, height by width by channels, in a named color space."""

    _pixels: _Slot
    colorspace: str

    def __init__(self, pixels: NDArray[Any], colorspace: str = "srgb") -> None:
        object.__setattr__(self, "_pixels", _column("pixels", pixels))
        object.__setattr__(self, "colorspace", colorspace)

    @property
    def pixels(self) -> NDArray[Any]:
        return self._pixels.view()

    def __repr__(self) -> str:
        dims = "x".join(str(dim) for dim in self._pixels.shape) if self._pixels.shape else "()"
        colorspace = _short_repr(self.colorspace, _REPR_ITEM_LIMIT)
        return f"Image({dims} {self._pixels.dtype}, colorspace={colorspace})"

    def _pack(self) -> tuple[dict[str, Any], Mapping[str, _Slot]]:
        return {"colorspace": self.colorspace}, {"pixels": self._pixels}

    @classmethod
    def _unpack(cls, meta: Mapping[str, Any], arrays: Arrays) -> Image:
        return cls(arrays["pixels"], meta["colorspace"])


@dataclass(frozen=True, eq=False)
class Data:
    """Settings and other plain data that JSON can hold, with named arrays beside it, such as a material or a pose."""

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
        """Get the content of a `Data` as plain dicts and lists that you may change or write as JSON."""
        return _thaw_plain(self.value)

    def _pack(self) -> tuple[dict[str, Any], Mapping[str, _Slot]]:
        return {"value": _thaw_plain(self.value)}, cast("_Columns", self.arrays).slots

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


def require_geometry(value: Any, label: str) -> Geometry:
    if not isinstance(value, Geometry):
        message = f"{label} must be a Geometry, got {type(value).__name__}"
        raise TypeError(message)
    return value


def packed_slots(value: Value) -> tuple[dict[str, Any], Mapping[str, _Slot]]:
    """The same column names as pack, without creating mutable NumPy descriptors."""
    meta, slots = value._pack()  # noqa: SLF001
    return {"kind": next(kind for kind, cls in KINDS.items() if cls is type(value)), **meta}, slots


def pack(value: Value) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """A value as plain data and named arrays; `unpack` reverses it."""
    meta, slots = packed_slots(value)
    return meta, {name: slot.view() for name, slot in slots.items()}


def unpack(meta: Mapping[str, Any], arrays: Arrays) -> Value:
    return KINDS[meta["kind"]]._unpack(meta, arrays)  # noqa: SLF001


def named_slots(plain: Any) -> frozenset[str]:
    """Every material or image slot that plain data names, such as the `materials` in what `pack` tells of a part."""
    if isinstance(plain, str):
        return frozenset({plain} if plain.startswith(standard.SLOT_NAMESPACES) else ())
    held = plain.values() if isinstance(plain, Mapping) else plain if isinstance(plain, (list, tuple)) else ()
    return frozenset().union(*map(named_slots, held))


def _renamed(plain: Any, names: Mapping[str, str]) -> Any:
    if isinstance(plain, str):
        return names.get(plain, plain)
    if isinstance(plain, Mapping):
        return {key: _renamed(item, names) for key, item in plain.items()}
    if isinstance(plain, (list, tuple)):
        return [_renamed(item, names) for item in plain]
    return plain


def rename_slots(value: Value, names: Mapping[str, str]) -> Value:
    """The value with the slots it names called otherwise; `names` maps what `named_slots` finds."""
    meta, arrays = pack(value)
    return unpack(_renamed(meta, names), arrays)


def _unchanged(part: Geometry, source: Geometry) -> bool:
    if part is source:
        return True
    if part.whole != source.whole:
        return False
    return all(getattr(part, level) == getattr(source, level) for level in standard.ELEMENTS)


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


def fs_path(path: Path) -> Path:
    """Extended-length Win32 path so deep content-addressed trees work above MAX_PATH."""
    if os.name != "nt":
        return path
    raw = os.path.normpath(str(path.absolute()))
    if raw.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(raw)
    return Path(f"\\\\?\\UNC\\{raw.removeprefix('\\\\')}" if raw.startswith("\\\\") else f"\\\\?\\{raw}")


def file_digest(path: Path) -> str:
    """The content check of one file on disk: SHA-256 over its raw bytes."""
    with fs_path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value: Value) -> str:
    """The content check of a value: SHA-256 over its plain data and arrays."""
    meta, slots = packed_slots(value)
    sha = hashlib.sha256(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
    for name in sorted(slots):
        slot = slots[name]
        sha.update(f"{name}:{slot.dtype.str}:{slot.shape}".encode())
        sha.update(slot.data)
    return sha.hexdigest()


def digests(values: Mapping[str, Value], report: Any = None) -> str:
    """The content check of named values and a report; ValueError when a value would read back from a file changed."""
    named = {}
    for name, item in values.items():
        meta, _ = packed_slots(item)
        if json.loads(json.dumps(meta, allow_nan=False)) != meta:
            message = f"{name!r} holds plain data that JSON does not give back as it was"
            raise ValueError(message)
        named[name] = digest(item)
    told = json.loads(json.dumps(_thaw_plain(report), allow_nan=False))
    return hashlib.sha256(json.dumps([named, told], sort_keys=True).encode()).hexdigest()


def nbytes(item: Value) -> int:
    """Total byte footprint of NumPy arrays held by `item`."""
    if isinstance(item, Geometry):
        return sum(len(slot.data) for element in standard.ELEMENTS for slot in getattr(item, element).slots.values())
    if isinstance(item, Image):
        return len(item._pixels.data)  # noqa: SLF001
    columns = item.joint if isinstance(item, Skeleton) else item.arrays
    return sum(len(slot.data) for slot in cast("_Columns", columns).slots.values())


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
    report_warnings(extra)
    metas, columns = pack_named(values)
    header = {
        "format": _ARCHIVE_FORMAT,
        "values": metas,
        "extra": _thaw_plain(extra),
        "columns": sorted(columns),
        "digest": digests(values, extra),
    }
    columns["|"] = np.array(json.dumps(header, allow_nan=False))
    target: Path | IO[bytes] = file
    if isinstance(file, Path):
        target = fs_path(file if file.name.endswith(".npz") else file.with_name(file.name + ".npz"))
    # Windows zipfile treats JSON escapes inside NPZ member names as path separators.
    with zipfile.ZipFile(target, "w") as archive:
        for key, array in columns.items():
            member = zipfile.ZipInfo(key + ".npy")
            member.filename = member.orig_filename
            member.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(member, "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)


def _check_description(name: str, meta: Any) -> None:
    match meta:
        case (
            {"kind": "geometry", "whole": dict()}
            | {"kind": "data", "value": _}
            | {"kind": "image", "colorspace": str()}
        ):
            return
        case {"kind": "skeleton", "names": list(names)} if all(isinstance(item, str) for item in names):
            return
    message = f"invalid value archive description for {name!r}"
    raise ValueError(message)


def _members(archive: zipfile.ZipFile) -> list[tuple[str, zipfile.ZipInfo]]:
    return [(m.orig_filename.removesuffix(".npy"), m) for m in archive.infolist() if m.orig_filename != "|.npy"]


def _read_array(archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> NDArray[Any]:
    # Two different JSON keys can normalize to the same filename. Open the original directory entry.
    with archive.open(member) as stream:
        return np.lib.format.read_array(stream, allow_pickle=False)


def _header(archive: zipfile.ZipFile) -> tuple[dict[str, Any], Any, str | None]:
    header = json.loads(str(_read_array(archive, archive.getinfo("|.npy"))))
    if not isinstance(header, dict) or header.get("format") != _ARCHIVE_FORMAT:
        message = f"unsupported value archive. Rebuild it with this version of Kata ({_ARCHIVE_FORMAT})"
        raise ValueError(message)
    metas = header.get("values")
    if not isinstance(metas, dict) or "extra" not in header:
        message = "archive header requires a mapping of names to value descriptions and an extra field"
        raise ValueError(message)
    for name, meta in metas.items():
        _check_description(name, meta)
    try:
        report_warnings(header["extra"])
    except TypeError as err:
        message = f"invalid archive extra: {err}"
        raise ValueError(message) from err
    if "columns" in header or "digest" in header:
        columns = sorted(key for key, _ in _members(archive))
        if header.get("columns") != columns or not isinstance(header.get("digest"), str):
            message = "incomplete value archive. Rebuild it from its source"
            raise ValueError(message)
    return metas, header["extra"], header.get("digest")


def metadata(file: Path) -> dict[str, Any]:
    """Read the named value descriptions without materializing any of their arrays."""
    with zipfile.ZipFile(fs_path(file)) as archive:
        return _header(archive)[0]


def load(file: Path) -> tuple[dict[str, Value], Any]:
    with zipfile.ZipFile(fs_path(file)) as archive:
        metas, extra, expected = _header(archive)
        columns = {key: _read_array(archive, member) for key, member in _members(archive)}
    try:
        values = unpack_named(metas, columns)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as err:
        message = f"invalid value archive columns: {err}"
        raise ValueError(message) from err
    if expected is not None and digests(values, extra) != expected:
        message = "value archive content digest mismatch"
        raise ValueError(message)
    return values, extra


def _point_rows(held: Value | None, wanted: NDArray[np.uint64]) -> NDArray[np.intp]:
    if not isinstance(held, Geometry) or "id" not in held.point:
        return np.empty(0, dtype=np.intp)
    ids = held.point["id"]
    rows = np.flatnonzero(np.isin(ids, wanted))
    # Preserve the order of split rows within each ID, independent of other points moving in the table.
    return rows[np.argsort(ids[rows], kind="stable")]


def points_differ(before: Value | None, after: Value | None, wanted: tuple[int, ...]) -> bool:
    """Whether any of `wanted` point IDs was created, removed or changed in any point attribute."""
    ids = checked_int_array(wanted, np.dtype(np.uint64), name="wanted")
    old_rows, new_rows = _point_rows(before, ids), _point_rows(after, ids)
    if len(old_rows) != len(new_rows):
        return True
    if not len(new_rows) or not isinstance(before, Geometry) or not isinstance(after, Geometry):
        return False
    if before.point.keys() != after.point.keys():
        return True
    same_rows = np.array_equal(old_rows, new_rows)
    return any(
        not (same_rows and _shared(before.point, after.point, name))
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
