"""The report of a change: what differs between two results, what ran, what is pending."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import value
from kata.core.error import Failed, Refused

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Sequence


type Prior = value.Value | Callable[[], value.Value]
type StepWarnings = dict[str, tuple[str, ...] | None]


@dataclass(frozen=True, repr=False)
class Receipt:
    """Tell what the last change to a character did: slots made, removed and changed, steps run again, new warnings.

    `changed` maps a slot to its attributes that differ: the rows that differ and the largest difference.

    Reading a difference can run an earlier step whose result was never needed. Printing the receipt reads them all.
    When that step fails, the slot has only `"earlier value"`, with the `"error"`.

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
    cached: int = field(default=0, compare=False)
    sources: Mapping[str, tuple[str, ...]] = field(default_factory=dict, compare=False)
    note: str = field(default="", compare=False)

    @property
    def touched(self) -> tuple[str, ...]:
        """The slots created, changed and removed, and those that may differ from a value not computed; runs nothing."""
        changed = self.changed.slots() if isinstance(self.changed, _Changes) else self.changed
        return (*self.created, *changed, *self.removed)

    def news(self) -> list[str]:
        """The warnings the change brought, and those it may have, in outline."""
        return [f"new: {line}" for line in outline_warnings(self.warnings_added, self.sources)] + [
            f"new or not: {line}" for line in outline_warnings(self.warnings_unsure, self.sources)
        ]

    def _step_lines(self) -> list[str]:
        lines: list[str] = []
        if self.recomputed:
            tagged = tuple(_tag_step(step, self.sources) for step in self.recomputed)
            from_cache = f" ({self.cached} from cache)" if self.cached else ""
            lines.append(
                f"recomputed: {counted(len(self.recomputed), 'step')}{from_cache}: {', '.join(outline(tagged))}"
            )
        elif self.cached:
            lines.append(f"recomputed: 0 steps ({self.cached} from cache)")
        if self.pending:
            tagged_pending = tuple(_tag_step(step, self.sources) for step in self.pending)
            lines.append(f"pending: {counted(len(self.pending), 'step')}: {', '.join(outline(tagged_pending))}")
        if self.reports:
            report_names = tuple(self.reports)
            lines.append(f"reports: {counted(len(report_names), 'step')}: {', '.join(outline(report_names))}")
        return lines

    def __repr__(self) -> str:
        added, removed, unsure = self.warnings_added, self.warnings_removed, self.warnings_unsure
        unknown = self.warnings_unknown
        lines = [*self.news(), *(f"gone: {line}" for line in outline_warnings(removed, self.sources))]
        if unknown:
            named = ", ".join(outline([_tag_step(step, self.sources) for step in unknown]))
            lines.append(f"gone or not: earlier warnings not known of {counted(len(unknown), 'step')}: {named}")
        if self.note:
            lines.append(f"note: {self.note}")
        changed = tuple(f"{slot} ({', '.join(outline(_told(found)))})" for slot, found in self.changed.items())
        for label, names in (("created", self.created), ("removed", self.removed), ("changed", changed)):
            if names:
                lines.append(f"{label}: {counted(len(names), 'slot')}: {', '.join(outline(names))}")
        lines.extend(self._step_lines())
        told = f"{counted(len(self.warnings), 'warning')} on the steps that changed"
        told = f"Receipt: {told}, {len(added)} new, {'at least ' if unknown else ''}{len(removed)} gone"
        return "\n  ".join([f"{told}, {len(unsure)} not known to be either" if unsure else told, *lines])


def _told(found: Mapping[str, Any]) -> list[str]:
    """Each attribute that differs, positions first, with its largest difference or its rows before and after."""
    told = []
    for name, how in sorted(found.items(), key=lambda item: (item[0] != "point/position", item[0])):
        if how is True:
            told.append(name)
        elif "error" in how:
            told.append(f"{name} cannot be rebuilt: {how['error']}")
        elif "largest" in how:
            told.append(f"{name} by up to {how['largest']:.3g}")
        else:
            told.append(f"{name} {how['rows']} rows")
    return told


_SHOWN = 8
_WIDTH = 320


def _step_source(step_id: str, sources: Mapping[str, tuple[str, ...]]) -> str:
    frames = sources.get(step_id)
    return f" ({frames[0]})" if frames else ""


def _tag_step(step_id: str, sources: Mapping[str, tuple[str, ...]]) -> str:
    return f"{step_id}{_step_source(step_id, sources)}"


def _cut_with_suffix(line: str, suffix: str) -> str:
    if not suffix:
        return line if len(line) <= _WIDTH else f"{line[:_WIDTH]}..."
    budget = max(0, _WIDTH - len(suffix))
    if len(line) <= budget:
        return f"{line}{suffix}"
    return f"{line[:budget]}...{suffix}"


def outline(lines: Sequence[str]) -> list[str]:
    """The first lines, each cut to a width, then how many more there are."""
    cut = [line if len(line) <= _WIDTH else f"{line[:_WIDTH]}..." for line in lines[:_SHOWN]]
    return [*cut, f"{len(lines) - _SHOWN} more"] if len(lines) > _SHOWN else cut


def outline_warnings(lines: Sequence[str], sources: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Outline warning lines with trailing `(file:line)` provenance when known for the leading step ID."""
    if not sources:
        return outline(lines)
    cut = []
    for line in lines[:_SHOWN]:
        step_id, sep, _ = line.partition(": ")
        suffix = _step_source(step_id, sources) if sep else ""
        cut.append(_cut_with_suffix(line, suffix))
    return [*cut, f"{len(lines) - _SHOWN} more"] if len(lines) > _SHOWN else cut


def counted(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _row_count(array: Any) -> int | None:
    if array is None:
        return None
    return 1 if array.ndim == 0 else len(array)


def _difference(before: value.Value, after: value.Value) -> dict[str, Any]:
    (meta, old), (now, new) = value.packed_slots(before), value.packed_slots(after)
    found: dict[str, Any] = {"data": True} if meta != now else {}
    for name in old.keys() | new.keys():
        left, right = old.get(name), new.get(name)
        if left is not None and right is not None and left.same_content(right):
            continue
        a = None if left is None else left.view()
        b = None if right is None else right.view()
        if a is None or b is None or a.shape != b.shape:
            found[name] = {"rows": [_row_count(a), _row_count(b)]}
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


@dataclass(eq=False)
class _Changes(Mapping[str, Mapping[str, Any]]):
    """Compare a cold slot once, when its difference is requested."""

    _found: dict[str, dict[str, Any]]
    _pending: dict[str, tuple[Callable[[], value.Value], value.Value]]

    def __getitem__(self, slot: str) -> Mapping[str, Any]:
        if slot in self._pending:
            read, now = self._pending[slot]
            try:
                found = _difference(read(), now)
            except (Failed, Refused) as error:
                found = {"earlier value": {"error": str(error)}}
            if found:
                self._found[slot] = found
            del self._pending[slot]
        return self._found[slot]

    def slots(self) -> list[str]:
        return sorted(self._found.keys() | self._pending.keys())

    def __iter__(self) -> Iterator[str]:
        return (slot for slot in self.slots() if slot in self)

    def __len__(self) -> int:
        return sum(1 for _ in self) if self._pending else len(self._found)

    def __repr__(self) -> str:
        return repr(dict(self))


def _sort_warnings(
    then: StepWarnings, now: StepWarnings, touched: Collection[str]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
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
    before: Mapping[str, Prior],
    after: Mapping[str, value.Value],
    *,
    recomputed: tuple[str, ...] = (),
    pending: tuple[str, ...] = (),
    reports: Mapping[str, Any] | None = None,
    warnings: tuple[StepWarnings, StepWarnings] | None = None,
    moved: Collection[str] = (),
    cached: int = 0,
    sources: Mapping[str, tuple[str, ...]] | None = None,
    note: str = "",
) -> Receipt:
    """The receipt of a change; `warnings` are those of the steps it may affect, as they were and as they are."""
    changed = {}
    deferred = {}
    for slot in before.keys() & after.keys():
        old, new = before[slot], after[slot]
        if callable(old):
            deferred[slot] = (old, new)
        elif old is not new and (found := _difference(old, new)):
            changed[slot] = found
    here, added, removed, unsure, unknown = _sort_warnings(*(warnings or ({}, {})), {*moved, *pending})
    return Receipt(
        tuple(sorted(after.keys() - before.keys())),
        tuple(sorted(before.keys() - after.keys())),
        _Changes(changed, deferred) if deferred else dict(sorted(changed.items())),
        recomputed,
        pending,
        reports or {},
        here,
        added,
        removed,
        unsure,
        unknown,
        cached=cached,
        sources=dict(sources) if sources else {},
        note=note,
    )
