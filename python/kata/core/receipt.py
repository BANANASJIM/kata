"""The report of a change: what differs between two results, what ran, what is pending."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class Receipt:
    """`changed` maps a slot to its attributes that differ: the rows that differ and the largest difference."""

    created: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    recomputed: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    reports: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def _row_count(array: Any) -> int | None:
    if array is None:
        return None
    return 1 if array.ndim == 0 else len(array)


def _same_bytes(a: Any, b: Any) -> bool:
    if (
        a.dtype != b.dtype
        or a.dtype.hasobject
        or a.dtype.kind not in ("b", "i", "u", "f", "U", "S")
        or not (a.flags.c_contiguous and b.flags.c_contiguous)
    ):
        return False
    if a.nbytes == 0:
        return True
    if a.__array_interface__["data"][0] == b.__array_interface__["data"][0]:
        return True
    return memoryview(a.reshape(-1)).cast("B") == memoryview(b.reshape(-1)).cast("B")


def _difference(before: value.Value, after: value.Value) -> dict[str, Any]:
    (meta, old), (now, new) = value.pack(before), value.pack(after)
    found: dict[str, Any] = {"data": True} if meta != now else {}
    for name in old.keys() | new.keys():
        a, b = old.get(name), new.get(name)
        if a is b:
            continue
        if a is None or b is None or a.shape != b.shape:
            found[name] = {"rows": [_row_count(a), _row_count(b)]}
            continue
        if _same_bytes(a, b):
            continue
        is_float = np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating)
        if not np.array_equal(a, b, equal_nan=is_float):
            diff = (a != b) & ~(np.isnan(a) & np.isnan(b)) if is_float else (a != b)
            if a.ndim == 0:
                found[name] = {"rows": 1}
            else:
                rows = np.flatnonzero(diff.reshape(len(a), -1).any(axis=1))
                found[name] = {"rows": len(rows)}
            if is_float:
                delta = np.abs(b[diff] - a[diff])
                if len(delta):
                    found[name]["largest"] = float(delta.max())
    return found


def compare(
    before: Mapping[str, value.Value],
    after: Mapping[str, value.Value],
    *,
    recomputed: tuple[str, ...] = (),
    pending: Mapping[str, str] | None = None,
    reports: Mapping[str, Any] | None = None,
) -> Receipt:
    """The receipt of a change; `pending` maps each step passed over to why."""
    changed = {}
    for slot in before.keys() & after.keys():
        if before[slot] is not after[slot] and (found := _difference(before[slot], after[slot])):
            changed[slot] = found
    reports, pending = reports or {}, pending or {}
    warnings = [
        f"{step}: {warning}"
        for step, report in reports.items()
        if isinstance(report, dict)
        for warning in report.get("warnings", ())
    ]
    warnings += [f"{step}: pending, the slot keeps its earlier value: {why}" for step, why in pending.items()]
    return Receipt(
        tuple(sorted(after.keys() - before.keys())),
        tuple(sorted(before.keys() - after.keys())),
        dict(sorted(changed.items())),
        recomputed,
        tuple(pending),
        reports,
        tuple(warnings),
    )
