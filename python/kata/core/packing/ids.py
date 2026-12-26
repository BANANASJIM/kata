"""Stable uint64 ID parsing, lookup, deduplication, and edge-key helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core.value import checked_int_array, is_int_dtype, is_int_element

if TYPE_CHECKING:
    from numpy.typing import NDArray

EDGE_PAIR = np.dtype([("a", np.uint64), ("b", np.uint64)])
_UINT64_MAX = (1 << 64) - 1


def _checked_int_id(item: Any, name: str) -> int:
    if not is_int_element(item):
        message = f"{name} must be a 1D sequence of integer IDs"
        raise TypeError(message)
    return int(item)


def _check_id_ndim(arr: NDArray[Any], name: str, *, allow_scalar: bool) -> None:
    if arr.ndim > 1 or (arr.ndim == 0 and not allow_scalar):
        message = f"{name} must be a 1D sequence of integer IDs"
        raise ValueError(message)


def _extract_id_sequence(values: Any, name: str, *, allow_scalar: bool) -> list[int]:
    if isinstance(values, str | bytes | bytearray):
        message = f"{name} must be a 1D sequence of integer IDs"
        raise TypeError(message)
    if not isinstance(values, Sequence):
        if allow_scalar:
            return [_checked_int_id(values, name)]
        message = f"{name} must be a 1D sequence of integer IDs"
        raise TypeError(message)
    return [_checked_int_id(item, name) for item in values]


def _pack_int_items(items: list[int]) -> tuple[NDArray[Any], NDArray[np.bool_], NDArray[np.uint64]]:
    in_range: NDArray[np.bool_] = np.array([0 <= item <= _UINT64_MAX for item in items], dtype=bool)
    raw: NDArray[Any] = np.array(items, dtype=object)
    pos_ids: NDArray[np.uint64] = np.array(
        [item for item, ok in zip(items, in_range, strict=True) if ok],
        dtype=np.uint64,
    )
    return raw, in_range, pos_ids


def split_uint64_ids(
    values: Any,
    *,
    name: str = "ids",
    allow_empty: bool = True,
    allow_scalar: bool = False,
) -> tuple[Any, NDArray[np.bool_], NDArray[np.uint64]]:
    """Validate integer IDs and return `(raw, in_range, uint64_ids)` without float64 rounding."""
    if isinstance(values, np.ndarray):
        _check_id_ndim(values, name, allow_scalar=allow_scalar)
        if is_int_dtype(values.dtype):
            flat = values.reshape(-1)
            in_range: NDArray[np.bool_] = np.asarray(flat >= 0, dtype=bool)
            raw: Any = flat
            pos_ids: NDArray[np.uint64] = np.asarray(
                flat if bool(in_range.all()) else flat[in_range],
                dtype=np.uint64,
            )
        elif values.dtype == np.dtype(object):
            raw, in_range, pos_ids = _pack_int_items([_checked_int_id(item, name) for item in values.reshape(-1)])
        else:
            message = f"{name} must be a 1D sequence of integer IDs"
            raise TypeError(message)
    else:
        raw, in_range, pos_ids = _pack_int_items(_extract_id_sequence(values, name, allow_scalar=allow_scalar))
    if not allow_empty and len(raw) == 0:
        message = f"{name} must not be empty"
        raise ValueError(message)
    return raw, in_range, pos_ids


def parse_uint64_ids(
    values: Any,
    *,
    name: str = "ids",
    allow_empty: bool = True,
    allow_scalar: bool = False,
) -> NDArray[np.uint64]:
    """Validate non-negative uint64 IDs and return a 1D `uint64` array without float64 rounding."""
    if (
        isinstance(values, np.ndarray)
        and values.ndim == 1
        and values.dtype == np.uint64
        and (allow_empty or values.size)
    ):
        return values
    _, in_range, pos_ids = split_uint64_ids(values, name=name, allow_empty=allow_empty, allow_scalar=allow_scalar)
    if not bool(in_range.all()):
        message = f"{name} must contain non-negative integers fitting in uint64"
        raise ValueError(message)
    return pos_ids


def first_unique(ids: NDArray[Any]) -> NDArray[Any]:
    """Row index of the first occurrence of each unique stable ID, in first-seen order."""
    return np.sort(np.unique(ids, return_index=True)[1])


def id_rows(
    ids: NDArray[Any],
    wanted: NDArray[Any],
    *,
    order: NDArray[np.intp] | None = None,
) -> NDArray[np.intp]:
    """The row index in `ids` of each ID in `wanted` (every wanted ID must exist in `ids`)."""
    paired = isinstance(ids, np.ndarray) and isinstance(wanted, np.ndarray) and ids.dtype == wanted.dtype == EDGE_PAIR
    if not paired:
        ids = parse_uint64_ids(ids)
        wanted = checked_int_array(wanted, np.dtype(np.uint64), name="wanted")
    if wanted.size == 0:
        return np.empty(wanted.shape, dtype=np.intp)
    n = len(ids)
    if n == 0:
        message = "wanted IDs are missing from empty ids array"
        raise ValueError(message)
    if (
        order is None
        and not paired
        and int(ids[0]) == 0
        and int(ids[-1]) == n - 1
        and (n == 1 or bool(np.all(ids[:-1] < ids[1:])))
    ):
        if bool(np.any(wanted >= n)):
            message = "wanted ID(s) not found in ids"
            raise ValueError(message)
        return np.asarray(wanted, dtype=np.intp)
    if order is None and not paired and (n == 1 or bool(np.all(ids[:-1] <= ids[1:]))):
        pos = np.searchsorted(ids, wanted)
        rows = np.asarray(np.clip(pos, 0, n - 1), dtype=np.intp)
    else:
        sorter = np.argsort(ids) if order is None else order
        pos = np.searchsorted(ids, wanted, sorter=sorter)
        rows = np.asarray(sorter[np.clip(pos, 0, n - 1)], dtype=np.intp)
    if not bool(np.all(ids[rows] == wanted)):
        message = "wanted ID(s) not found in ids"
        raise ValueError(message)
    return rows


def rows_by_id(ids: NDArray[Any]) -> dict[int, list[int]]:
    """Map each integer ID in `ids` to all row indices where it occurs."""
    table: dict[int, list[int]] = {}
    for row, pid in enumerate(parse_uint64_ids(ids)):
        table.setdefault(int(pid), []).append(row)
    return table


def merge_points(ids: NDArray[Any], corner: NDArray[Any]) -> tuple[slice | NDArray[np.intp], NDArray[Any]]:
    """First vertex row per unique point ID (in first-seen order) and merged corner point indices."""
    if len(ids) <= 1 or bool(np.all(ids[:-1] < ids[1:])):
        return slice(None), corner
    if bool(np.all(ids[:-1] <= ids[1:])):
        is_first = np.empty(len(ids), dtype=bool)
        is_first[0] = True
        is_first[1:] = ids[1:] != ids[:-1]
        first: NDArray[np.intp] = np.flatnonzero(is_first)
        return first, (np.cumsum(is_first, dtype=np.intp) - 1)[corner]
    _, first_idx, inv = np.unique(ids, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    first_ordered: NDArray[np.intp] = np.asarray(first_idx[order], dtype=np.intp)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order), dtype=order.dtype)
    return first_ordered, rank[inv][corner]


def edge_keys(edges: NDArray[Any]) -> NDArray[Any]:
    """View `(E, 2)` uint64 edge pairs as a 1D structured key array."""
    checked = checked_int_array(edges, np.dtype(np.uint64), name="edge IDs")
    return np.ascontiguousarray(checked).view(EDGE_PAIR).ravel()
