"""The report of a change: what differs between two results, what ran, what is pending."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence


type StepWarnings = dict[str, tuple[str, ...] | None]


@dataclass(frozen=True, repr=False)
class Receipt:
    """`changed` maps a slot to its attributes that differ: the rows that differ and the largest difference.

    `warnings` are those on the steps whose result changed and on every pending step, each led by its step ID;
    `warnings_added` are the ones that were not there before, `warnings_removed` the ones no longer there, and
    `warnings_unsure` the ones on a step whose earlier warnings are not known, so they may be either. `warnings_unknown`
    names those steps: what is gone from them is not in `warnings_removed`. Printing it gives an outline; the fields
    hold everything.
    """

    created: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    recomputed: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    reports: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    warnings_added: tuple[str, ...] = ()
    warnings_removed: tuple[str, ...] = ()
    warnings_unsure: tuple[str, ...] = ()
    warnings_unknown: tuple[str, ...] = ()

    def news(self) -> list[str]:
        """The warnings the change brought, and those it may have, in outline."""
        return [f"new: {line}" for line in outline(self.warnings_added)] + [
            f"new or not: {line}" for line in outline(self.warnings_unsure)
        ]

    def __repr__(self) -> str:
        added, removed, unsure = self.warnings_added, self.warnings_removed, self.warnings_unsure
        unknown = self.warnings_unknown
        lines = [*self.news(), *(f"gone: {line}" for line in outline(removed))]
        if unknown:
            named = ", ".join(outline(unknown))
            lines.append(f"gone or not: earlier warnings not known of {counted(len(unknown), 'step')}: {named}")
        changed = tuple(f"{slot} ({', '.join(outline(_told(found)))})" for slot, found in self.changed.items())
        slots = {"created": self.created, "removed": self.removed, "changed": changed}
        steps = {"recomputed": self.recomputed, "pending": self.pending, "reports": tuple(self.reports)}
        for unit, lists in (("slot", slots), ("step", steps)):
            for label, names in lists.items():
                if names:
                    lines.append(f"{label}: {counted(len(names), unit)}: {', '.join(outline(names))}")
        told = f"{counted(len(self.warnings), 'warning')} on the steps that changed"
        told = f"Receipt: {told}, {len(added)} new, {'at least ' if unknown else ''}{len(removed)} gone"
        return "\n  ".join([f"{told}, {len(unsure)} not known to be either" if unsure else told, *lines])


def _told(found: Mapping[str, Any]) -> list[str]:
    """Each attribute that differs, positions first, with its largest difference or its rows before and after."""
    told = []
    for name, how in sorted(found.items(), key=lambda item: (item[0] != "point/position", item[0])):
        if how is True:
            told.append(name)
        elif "largest" in how:
            told.append(f"{name} by up to {how['largest']:.3g}")
        else:
            told.append(f"{name} {how['rows']} rows")
    return told


_SHOWN = 8
_WIDTH = 320


def outline(lines: Sequence[str]) -> list[str]:
    """The first lines, each cut to a width, then how many more there are."""
    cut = [line if len(line) <= _WIDTH else f"{line[:_WIDTH]}..." for line in lines[:_SHOWN]]
    return [*cut, f"{len(lines) - _SHOWN} more"] if len(lines) > _SHOWN else cut


def counted(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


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


def _sort_warnings(then: StepWarnings, now: StepWarnings, touched: Collection[str]) -> tuple[tuple[str, ...], ...]:
    """The warnings on the touched steps, the added, the removed and the unsure ones, and the steps not known before."""
    here: list[str] = []
    added: list[str] = []
    removed: list[str] = []
    unsure: list[str] = []
    silent: list[str] = []
    unknown = [step for step, lines in then.items() if lines is None and step in touched]
    for step in now | then:
        old, new = then.get(step, ()), now.get(step, ())
        if step in touched:
            here += new or ()
        if old is not None and new is not None:
            added += [line for line in new if line not in old]
            removed += [line for line in old if line not in new]
        elif step in touched and new is None:
            silent.append(step)
        elif step in touched:
            unsure += new or ()
    if silent:
        whose = f"{counted(len(silent), 'step')} ({', '.join(outline(silent))})"
        unsure.append(f"{whose} took results from a cache without their warnings; Character.warnings works them out")
    return tuple(here), tuple(added), tuple(removed), tuple(unsure), tuple(unknown)


def compare(  # noqa: PLR0913
    before: Mapping[str, value.Value],
    after: Mapping[str, value.Value],
    *,
    recomputed: tuple[str, ...] = (),
    pending: tuple[str, ...] = (),
    reports: Mapping[str, Any] | None = None,
    warnings: tuple[StepWarnings, StepWarnings] | None = None,
    moved: Collection[str] = (),
) -> Receipt:
    """The receipt of a change; `warnings` are those of the steps it may affect, as they were and as they are."""
    changed = {}
    for slot in before.keys() & after.keys():
        if before[slot] is not after[slot] and (found := _difference(before[slot], after[slot])):
            changed[slot] = found
    return Receipt(
        tuple(sorted(after.keys() - before.keys())),
        tuple(sorted(before.keys() - after.keys())),
        dict(sorted(changed.items())),
        recomputed,
        pending,
        reports or {},
        *_sort_warnings(*(warnings or ({}, {})), {*moved, *pending}),
    )
