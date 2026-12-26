"""From a recipe, a store and a Library to values, by one rule.

A step reads a slot it writes as it was just before the step (`previous`), another slot as it was after a named
step (`at`), or a slot as it is now (`live`). Its fingerprint comes from its algorithm, parameters and the
fingerprints of what it reads, so it is known without running anything; a step whose fingerprint is in the cache
does not run. A frozen step gives the kept value its recipe names, and that name is its fingerprint.
"""

from __future__ import annotations

import functools
import os
import time
from bisect import bisect_right
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from kata.core import algorithm, asset, recipe, value
from kata.core.error import Failed, Refused
from kata.core.material_schema import IMAGE_PREFIX, MATERIAL_PREFIX
from kata.core.store import Entry, array_digest, refs, unpack_kept
from kata.core.value import Data

_MAX_WAVE_WORKERS = 8
_MIN_PARALLEL_BATCH = 2
_LOOKS = (MATERIAL_PREFIX, IMAGE_PREFIX)


def _wave_worker_limit(workers: int | None) -> int:
    limit = _MAX_WAVE_WORKERS if workers is None else max(1, workers)
    return min(limit, os.cpu_count() or 4)


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable, Iterator

    from numpy.typing import NDArray

    from kata.core.asset import Library
    from kata.core.store import Store
    from kata.core.value import Value


def _check_shared_refs(shared: Mapping[str, Any], bundled: Mapping[str, NDArray[Any]], label: str) -> None:
    for item in shared.get("entries", ()):
        entry_id = item.get("id", "<unknown>")
        for name, given in item.get("parameters", {}).items():
            if absent := [sha for sha in refs(given) if sha not in bundled]:
                message = (
                    f"{label} entry {entry_id!r} parameter {name!r} references store array(s) "
                    f"missing from its 'arrays' asset: {absent}"
                )
                raise Refused(message)
        if absent := [sha for sha in refs(item.get("changes", ())) if sha not in bundled]:
            message = (
                f"{label} entry {entry_id!r} changes reference store array(s) missing from its 'arrays' asset: {absent}"
            )
            raise Refused(message)
    for name, parameter in shared.get("parameters", {}).items():
        if absent := [sha for sha in refs(parameter) if sha not in bundled]:
            message = f"{label} parameter {name!r} references store array(s) missing from its 'arrays' asset: {absent}"
            raise Refused(message)


def _shared_arrays(shared: Mapping[str, Any], library: Library, label: str) -> dict[str, NDArray[Any]]:
    bundled: dict[str, NDArray[Any]] = {}
    if "arrays" in shared:
        ref = shared["arrays"]
        if not asset.is_ref(ref):
            message = f"{label} has an invalid 'arrays' reference: {ref!r}"
            raise Refused(message)
        if lacking := library.lacking(ref):
            message = f"{label} needs its arrays: {lacking}"
            raise Refused(message)
        resolved = library.resolve(ref)
        if not isinstance(resolved, Data):
            message = (
                f"{label} 'arrays' asset {ref['asset']} version {ref['version']} is {type(resolved).__name__}, not Data"
            )
            raise Refused(message)
        for sha, array in resolved.arrays.items():
            actual = array_digest(array)
            if actual != sha:
                message = (
                    f"{label} arrays asset {ref['asset']} version {ref['version']} "
                    f"has array {sha!r} whose sha256 is {actual!r}"
                )
                raise Refused(message)
            bundled[sha] = array
    _check_shared_refs(shared, bundled, label)
    return bundled


def _shared_kept(shared: Mapping[str, Any], library: Library, label: str) -> dict[str, dict[str, Any]]:
    raw = shared.get("kept")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        message = f"{label} has an invalid 'kept' table: {raw!r}"
        raise Refused(message)
    kept_refs: dict[str, dict[str, Any]] = {}
    for kept_sha, ref in raw.items():
        if not isinstance(kept_sha, str) or not asset.is_ref(ref):
            message = f"{label} has an invalid 'kept' reference for {kept_sha!r}: {ref!r}"
            raise Refused(message)
        if lacking := library.lacking(ref):
            message = f"{label} needs kept value {kept_sha}: {lacking}"
            raise Refused(message)
        info = library.meta(ref[asset.MARK], ref["version"])
        if info.sha256 != ref["sha256"]:
            message = (
                f"{label} kept asset {ref[asset.MARK]} version {ref['version']} has sha256 {info.sha256}, "
                f"not {ref['sha256']} recorded in the recipe"
            )
            raise Refused(message)
        if info.form != "value":
            message = (
                f"{label} 'kept' asset {ref[asset.MARK]} version {ref['version']} has form {info.form!r}, not 'value'"
            )
            raise Refused(message)
        kept_refs[kept_sha] = dict(ref)
    return kept_refs


def _entry_freeze_refs(shared: Mapping[str, Any]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for item in shared.get("entries", ()):
        entry_id = str(item.get("id", "<unknown>"))
        if freeze := item.get("freeze"):
            found.append((entry_id, str(freeze)))
        for change in item.get("changes", ()):
            if "freeze" in change and (kept := change.get("kept")):
                found.append((f"{entry_id}/{change['freeze']}", str(kept)))
            elif (
                "replace" in change
                and isinstance(change.get("step"), Mapping)
                and (freeze := change["step"].get("freeze"))
            ):
                found.append((f"{entry_id}/{change['replace']}", str(freeze)))
            elif "add" in change and isinstance(change.get("add"), Mapping) and (freeze := change["add"].get("freeze")):
                found.append((f"{entry_id}/{change['add'].get('id', '<added>')}", str(freeze)))
    return found


def _check_shared_kept(
    shared: Mapping[str, Any],
    covered_kept: Mapping[str, Mapping[str, Any]],
    label: str,
) -> None:
    for entry_id, sha in _entry_freeze_refs(shared):
        if sha not in covered_kept:
            message = f"{label} entry {entry_id!r} freezes to {sha!r}, which is missing from its 'kept' assets"
            raise Refused(message)


def _src_suffix(source: tuple[str, ...]) -> str:
    return f" ({source[0]})" if source else ""


def _step_ref(step: recipe.Step) -> str:
    return f"step {step.id!r} ({step.source[0]})" if step.source else f"step {step.id!r}"


def _use_ref(item: recipe.Use) -> str:
    return f"use {item.id!r} ({item.source[0]})" if item.source else f"use {item.id!r}"


def _check_stored(
    steps: Iterable[recipe.Step],
    store: Store,
    shared_arrays: Mapping[str, NDArray[Any]],
    shared_kept: Mapping[str, Mapping[str, Any]],
) -> None:
    """A recipe is whole only with its kept values and large parameters, whatever is cached."""
    lost: list[str] = []
    lost_steps: list[recipe.Step] = []
    for step in steps:
        if step.freeze:
            if step.freeze not in store.kept and step.freeze not in shared_kept:
                lost.append(f"step {step.id!r}: the value it is frozen to, {step.freeze}")
                lost_steps.append(step)
            continue
        for name, given in step.parameters.items():
            if absent := store.missing(given, extra=shared_arrays):
                lost.append(f"step {step.id!r}: its large parameter {name!r}, {', '.join(absent)}")
                lost_steps.append(step)
    if lost:
        where = [f"{step.id} ({step.source[0]})" for step in lost_steps if step.source]
        tail = f"\nDefined at: {', '.join(dict.fromkeys(where))}" if where else ""
        message = (
            "the store lacks what the recipe rests on:\n" + "\n".join(lost) + "\nOpen the character from the whole "
            "folder it was saved to, with store=... when it shares one, or go on from the character it came from. "
            f"recipe.json is text and can be read as it is{tail}"
        )
        raise Refused(message)


def _check_unique_step_ids(steps: Iterable[recipe.Step]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for step in steps:
        if step.id in seen:
            duplicates.append(step.id)
        else:
            seen.add(step.id)
    if duplicates:
        colliding = list(dict.fromkeys(duplicates))
        message = f"duplicate expanded step id(s) across recipe entries: {colliding}"
        raise Refused(message)


def expand(given: recipe.Recipe, library: Library, trail: tuple[tuple[str, int], ...] = ()) -> tuple[recipe.Step, ...]:
    """The recipe as steps alone, each use replaced in place by the steps of its shared recipe."""
    steps, _, _ = expand_with_store(given, library, trail)
    return steps


def overwrites(given: recipe.Recipe, library: Library) -> list[str]:
    """A line for each use that writes a slot of its own over one an earlier entry wrote, led by the use's ID."""
    writer: dict[str, str] = {}
    lines = []
    for entry in given.entries:
        steps = (entry,) if isinstance(entry, recipe.Step) else expand(replace(given, entries=(entry,)), library)
        slots = list(dict.fromkeys(slot for step in steps for slot in step.writes.values()))
        if isinstance(entry, recipe.Use):
            outer = library.get(entry.recipe, entry.version).content.get("outer", {})
            shared = {entry.outer.get(path, about.get("default")) for path, about in outer.items()}
            for by in dict.fromkeys(writer[slot] for slot in slots if slot in writer and slot not in shared):
                lost = ", ".join(slot for slot in slots if writer.get(slot) == by and slot not in shared)
                lines.append(f"{entry.id}: writes {lost} over what {by!r} wrote there; give the use another prefix")
        writer |= dict.fromkeys(slots, entry.id)
    return lines


def _rewrite_sequence_reads(
    entries: tuple[tuple[str, Any], ...],
    use_id: str,
    slot_fn: Callable[[str], str],
) -> tuple[tuple[str, Any], ...]:
    out: list[tuple[str, Any]] = []
    for kind, target in entries:
        if kind == "at":
            path, at = target
            out.append(("at", (slot_fn(path), at and f"{use_id}/{at}")))
        elif kind == "live":
            out.append(("live", slot_fn(target)))
        else:
            out.append((kind, target))
    return tuple(out)


def _prefixed(path: str, prefix: str) -> str:
    """A slot of a use. `material/` and `image/` stay in front, where everything that reads a slot by kind looks."""
    kind = next((kind for kind in _LOOKS if path.startswith(kind)), "")
    return f"{kind}{prefix}/{path.removeprefix(kind)}" if prefix else path


def _with_looks(given: Any, moved: Mapping[str, str]) -> Any:
    """Parameters with every material and image slot they name where the use puts it."""
    if isinstance(given, str):
        return moved.get(given, given)
    if isinstance(given, Mapping):
        return {key: _with_looks(item, moved) for key, item in given.items()}
    if isinstance(given, (list, tuple)):
        return [_with_looks(item, moved) for item in given]
    return given


def _expand_use(
    item: recipe.Use,
    library: Library,
    trail: tuple[tuple[str, int], ...],
) -> tuple[list[recipe.Step], dict[str, NDArray[Any]], dict[str, dict[str, Any]]]:
    if (item.recipe, item.version) in trail:
        message = f"shared recipes use each other in a circle: {[*trail, (item.recipe, item.version)]}"
        raise Refused(message)
    ref = {asset.MARK: item.recipe, "version": item.version, "sha256": item.sha256}
    if lacking := library.lacking(ref):
        message = f"use {item.id!r} needs a shared recipe that is not here: {lacking}{_src_suffix(item.source)}"
        raise Refused(message)
    loaded = library.get(item.recipe, item.version)
    if loaded.form != "recipe":
        message = (
            f"{_use_ref(item)} references {item.recipe} version {item.version} with form {loaded.form!r}, not 'recipe'"
        )
        raise Refused(message)
    shared = loaded.content
    label = f"shared recipe {item.recipe} version {item.version}"
    arrays = _shared_arrays(shared, library, label)
    own_kept = _shared_kept(shared, library, label)
    outer = shared.get("outer", {})
    if unknown := sorted(item.outer.keys() - outer.keys()):
        message = f"{_use_ref(item)} of {item.recipe} gives unknown outer slot(s) {unknown}; declared: {sorted(outer)}"
        raise Refused(message)

    def slot(path: str) -> str:
        if path not in outer:
            return _prefixed(path, item.prefix)
        target = item.outer.get(path, outer[path].get("default"))
        if target is None:
            message = f"{_use_ref(item)} of {item.recipe} must say where its outer slot {path!r} points"
            raise Refused(message)
        return str(target)

    inner_steps, inner_arrays, inner_kept = inside_with_store(
        shared, library, item, (*trail, (item.recipe, item.version))
    )
    covered_kept = inner_kept | own_kept
    _check_shared_kept(shared, covered_kept, label)
    arrays |= inner_arrays
    given_outside = [path for path in outer if item.outer.get(path, outer[path].get("default")) is not None]
    written = [path for step in inner_steps for path in step.writes.values()]
    looks = {path for path in (*written, *given_outside) if path.startswith(_LOOKS)}
    rewritten = [
        replace(
            step,
            id=f"{item.id}/{step.id}",
            parameters=_with_looks(step.parameters, {path: slot(path) for path in looks}),
            writes={name: slot(path) for name, path in step.writes.items()},
            previous={name: slot(path) for name, path in step.previous.items()},
            at={name: (slot(path), at and f"{item.id}/{at}") for name, (path, at) in step.at.items()},
            live={name: slot(path) for name, path in step.live.items()},
            sequences={
                name: _rewrite_sequence_reads(entries, item.id, slot) for name, entries in step.sequences.items()
            },
            source=step.source or item.source,
        )
        for step in inner_steps
    ]
    return rewritten, arrays, covered_kept


def expand_with_store(
    given: recipe.Recipe,
    library: Library,
    trail: tuple[tuple[str, int], ...] = (),
) -> tuple[tuple[recipe.Step, ...], dict[str, NDArray[Any]], dict[str, dict[str, Any]]]:
    """The recipe expanded into steps, alongside store arrays and kept refs carried by its shared recipes."""
    steps: list[recipe.Step] = []
    arrays: dict[str, NDArray[Any]] = {}
    kept_refs: dict[str, dict[str, Any]] = {}
    for item in given.entries:
        if isinstance(item, recipe.Step):
            steps.append(item)
            continue
        rewritten, use_arrays, use_kept = _expand_use(item, library, trail)
        steps.extend(rewritten)
        arrays |= use_arrays
        kept_refs |= use_kept
    _check_unique_step_ids(steps)
    return tuple(steps), arrays, kept_refs


def inside(
    shared: Mapping[str, Any],
    library: Library,
    use: recipe.Use | None = None,
    trail: tuple[tuple[str, int], ...] = (),
) -> tuple[recipe.Step, ...]:
    """The steps of a shared recipe as a use changes and sets them, before their slots and ids get the use's.

    Refused when a parameter names a step the shared recipe lacks, or a step reads a slot that neither an earlier
    step inside nor a declared outer slot gives.
    """
    steps, _, _ = inside_with_store(shared, library, use, trail)
    return steps


def inside_with_store(
    shared: Mapping[str, Any],
    library: Library,
    use: recipe.Use | None = None,
    trail: tuple[tuple[str, int], ...] = (),
) -> tuple[tuple[recipe.Step, ...], dict[str, NDArray[Any]], dict[str, dict[str, Any]]]:
    algorithms = shared.get("algorithms")
    entries = [recipe.entry(data, algorithms=algorithms) for data in shared["entries"]]
    entries = _changed(entries, use, algorithms=algorithms) if use else entries
    ids, chosen = [entry.id for entry in entries], use.parameters if use else {}
    declared = shared.get("parameters", {})
    if use is not None and (unknown := sorted(chosen.keys() - declared.keys())):
        message = f"{_use_ref(use)} of {use.recipe} gives unknown parameter(s) {unknown}; declared: {sorted(declared)}"
        raise Refused(message)
    for name, parameter in declared.items():
        for target, field in parameter["targets"]:
            if target not in ids:
                message = f"parameter {name!r} sets {field!r} of step {target!r}, which the shared recipe lacks"
                raise Refused(message)
            index = ids.index(target)
            given = {field: chosen.get(name, parameter["default"])}
            entries[index] = replace(entries[index], parameters=entries[index].parameters | given)
    steps, arrays, kept_refs = expand_with_store(
        recipe.Recipe(shared["attributes"], shared["protocol"], tuple(entries)), library, trail
    )
    if bad := unreadable(steps, shared.get("outer", {})):
        raise Refused("the shared recipe does not hold together:\n" + "\n".join(bad))
    return (_frozen(steps, use) if use else steps), arrays, kept_refs


def _frozen(steps: tuple[recipe.Step, ...], use: recipe.Use) -> tuple[recipe.Step, ...]:
    kept = {change["freeze"]: change for change in use.changes if "freeze" in change}
    if gone := sorted(kept.keys() - {step.id for step in steps}):
        message = (
            f"{_use_ref(use)} freezes step(s) {gone}, which {use.recipe} version {use.version} does not have; "
            "unfreeze them before taking them away"
        )
        raise Refused(message)
    return tuple(
        replace(step, freeze=change["kept"], note=change.get("note", step.note))
        if (change := kept.get(step.id))
        else step
        for step in steps
    )


def _changed(
    entries: list[recipe.Entry],
    use: recipe.Use,
    *,
    algorithms: Mapping[str, str] | None = None,
) -> list[recipe.Entry]:
    def where(target: str) -> int:
        for index, inner in enumerate(entries):
            if inner.id == target:
                return index
        message = f"{_use_ref(use)} changes step {target!r}, which {use.recipe} version {use.version} does not have"
        raise Refused(message)

    for change in use.changes:
        if "revise" in change:
            index = where(change["revise"])
            entries[index] = replace(entries[index], parameters=entries[index].parameters | change["parameters"])
        elif "remove" in change:
            del entries[where(change["remove"])]
        elif "replace" in change:
            entries[where(change["replace"])] = recipe.entry(change["step"], algorithms=algorithms)
        elif "freeze" not in change:
            entries.insert(
                where(change["after"]) + 1 if "after" in change else len(entries),
                recipe.entry(change["add"], algorithms=algorithms),
            )
    return entries


def _sequence_read_cuts(
    step: recipe.Step,
    number: int,
    index: Mapping[str, int],
) -> tuple[list[tuple[str, str, int]], list[str]]:
    reads: list[tuple[str, str, int]] = []
    bad: list[str] = []
    where = _src_suffix(step.source)
    for name, entries in step.sequences.items():
        for pos, (kind, target) in enumerate(entries):
            label = f"{name}[{pos}]"
            if kind == "live":
                reads.append((label, target, number - 1))
            elif kind == "at":
                slot, at = target
                if at is not None and index.get(at, number) >= number:
                    bad.append(
                        f"step {step.id!r} reads {slot!r} at step {at!r}, which is not in the recipe before it{where}"
                    )
                else:
                    reads.append((label, slot, number - 1 if at is None else index[at]))
    return reads, bad


def unreadable(steps: tuple[recipe.Step, ...], present: Collection[str] = ()) -> list[str]:
    """Every read that cannot hold together: at a step that is not before the reader, or of a slot no step writes
    before the point it reads. Slots in `present` count as written before the first step.
    """
    index = {step.id: number for number, step in enumerate(steps)}
    first = dict.fromkeys(present, -1)
    for number, step in enumerate(steps):
        for slot in step.writes.values():
            first.setdefault(slot, number)
    found = []
    for number, step in enumerate(steps):
        where = _src_suffix(step.source)
        reads = [(name, slot, number - 1) for name, slot in (step.previous | step.live).items()]
        for name, (slot, at) in step.at.items():
            if at is not None and index.get(at, number) >= number:
                found.append(
                    f"step {step.id!r} reads {slot!r} at step {at!r}, which is not in the recipe before it{where}"
                )
            else:
                reads.append((name, slot, number - 1 if at is None else index[at]))
        seq_reads, seq_bad = _sequence_read_cuts(step, number, index)
        reads.extend(seq_reads)
        found.extend(seq_bad)
        found += [
            f"step {step.id!r} reads slot {slot!r} as {name!r}, and no step before that point writes it{where}"
            for name, slot, cut in reads
            if first.get(slot, number) > cut
        ]
    return found


class Read(NamedTuple):
    """Where a read lands: the fingerprint of the value, and the step, horizon and output that give it."""

    fingerprint: str
    step: int | None = None
    horizon: int = 0
    output: str = ""


def _nothing() -> None:
    return None


class Making(NamedTuple):
    """One writing of a slot: the step, a call for the value it wrote, and one for each slot's value it read."""

    step: recipe.Step
    value: Callable[[], Value | None]
    reads: Mapping[str, Callable[[], Value | None]]


@dataclass(frozen=True)
class Mark:
    """A step's fingerprint, what it reads, and why it is passed over (empty when it is not)."""

    fingerprint: str
    pending: str
    reads: Mapping[str, Read]


type Visit = Callable[..., Generator[Any, Any, Any]]


class Evaluation:
    """One list of steps being evaluated. Fingerprints are worked out on demand and remembered; values run on demand."""

    def __init__(
        self,
        steps: tuple[recipe.Step, ...],
        library: Library,
        store: Store,
        shared_arrays: Mapping[str, NDArray[Any]] | None = None,
        shared_kept: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        _check_unique_step_ids(steps)
        self.steps, self.library, self.store = steps, library, store
        self.shared_arrays: Mapping[str, NDArray[Any]] = dict(shared_arrays) if shared_arrays else {}
        self.shared_kept: Mapping[str, dict[str, Any]] = {sha: dict(ref) for sha, ref in (shared_kept or {}).items()}
        self._kept_cache: dict[str, Entry] = {}
        self.index = {step.id: index for index, step in enumerate(steps)}
        self.algorithms = [algorithm.find(step.algorithm, step.version, library, step.sha256) for step in steps]
        self.writers: dict[str, list[int]] = {}
        for index, step in enumerate(steps):
            for slot in step.writes.values():
                self.writers.setdefault(slot, []).append(index)
        if bad := unreadable(steps):
            raise Refused("the recipe does not hold together:\n" + "\n".join(bad))
        _check_stored(steps, store, self.shared_arrays, self.shared_kept)
        self._live_sensitive: list[bool] = []
        self._first_live_writer: dict[str, int] = {}
        for index, step in enumerate(steps):
            if step.freeze:
                sensitive = False
            elif step.live or any(kind == "live" for entries in step.sequences.values() for kind, _ in entries):
                sensitive = True
            else:
                sensitive = any(slot in self._first_live_writer for slot in step.previous.values())
            self._live_sensitive.append(sensitive)
            if sensitive:
                for slot in step.writes.values():
                    self._first_live_writer.setdefault(slot, index)
        self.executed: dict[str, Any] = {}
        self._marks: dict[Any, Any] = {}
        self._entries: dict[Any, Any] = {}
        for slot in self.writers:
            self._final(slot)
        # Taken before any other step is asked about: asking marks steps no slot rests on.
        self.pending: dict[str, str] = {
            steps[key[1]].id: f"pending, the slot keeps its earlier value: {mark.pending}"
            for key, mark in self._marks.items()
            if key[0] == "step" and mark.pending
        }

    def _horizon(self, index: int, horizon: int) -> int:
        return horizon if self._live_sensitive[index] else index

    def _slot_key(self, slot: str, cut: int, horizon: int) -> tuple[str, str, int, int] | None:
        writer = self._writer(slot, cut)
        if writer is None:
            return None
        first_live = self._first_live_writer.get(slot)
        seen = horizon if first_live is not None and first_live <= writer else writer
        return ("slot", slot, writer, seen)

    def _writer(self, slot: str, cut: int) -> int | None:
        writers = self.writers.get(slot, [])
        count = bisect_right(writers, cut)
        return writers[count - 1] if count else None

    def _drive(self, memo: dict[Any, Any], visit: Visit, key: tuple[Any, ...]) -> Any:
        """Run `visit(*key)`, a generator that yields the keys it needs, without recursing.

        A key that needs itself is a cycle.
        """
        if key in memo:
            return memo[key]
        stack, active, reply = [(key, visit(*key))], {key}, None
        while stack:
            current, visitor = stack[-1]
            try:
                need = visitor.send(reply)
            except StopIteration as done:
                memo[current] = reply = done.value
                active.discard(current)
                stack.pop()
                continue
            if need in memo:
                reply = memo[need]
            elif need in active:
                keys = [k for k, _ in stack]
                loop = [self.steps[k[1]].id for k in keys[keys.index(need) :] if k[0] == "step"]
                tagged = [
                    f"{sid}: {src[0]}" for sid in dict.fromkeys(loop) if (src := self.steps[self.index[sid]].source)
                ]
                where = f" ({', '.join(tagged)})" if tagged else ""
                message = f"steps read each other live in a circle: {' -> '.join([*loop, loop[0]])}{where}"
                raise Refused(message)
            else:
                stack.append((need, visit(*need)))
                active.add(need)
                reply = None
        return memo[key]

    def _visit(self, kind: str, *key: Any) -> Generator[Any, Any, Any]:
        return self._slot(*key) if kind == "slot" else self._step(*key)

    def _slot(self, slot: str, cut: int, horizon: int) -> Generator[Any, Mark, Read | None]:
        """The read of a slot after its steps up to `cut`, live reads seeing `horizon`. Pending steps are skipped."""
        index = self._writer(slot, cut)
        while index is not None:
            step_horizon = self._horizon(index, horizon)
            mark = yield ("step", index, step_horizon)
            if not mark.pending:
                output = next(name for name, path in self.steps[index].writes.items() if path == slot)
                return Read(f"{mark.fingerprint}:{output}", index, step_horizon, output)
            index = self._writer(slot, index - 1)
        return None

    def _step(self, index: int, horizon: int) -> Generator[Any, Read | None, Mark]:
        step = self.steps[index]
        if step.freeze:
            return Mark(step.freeze, pending="", reads={})
        wanted = step.wanted_reads(self.index, horizon)
        reads: dict[str, Read] = {}
        empty = []
        for name, (slot, cut, seen) in wanted.items():
            key = self._slot_key(slot, cut, seen)
            read = None if key is None else (yield key)
            if read is None:
                empty.append(slot)
            else:
                reads[name] = read
        found = self.algorithms[index]
        code = found.sha256 if found else step.sha256
        fingerprint, text = step.fingerprint(code, {name: read.fingerprint for name, read in reads.items()}, self.index)
        return Mark(fingerprint, self._pending(index, empty, text), reads)

    def _pending(self, index: int, empty: list[str], text: str) -> str:
        """Why a step cannot run here, or "". The cache has no say: it may go at any time.

        `text` is the step as JSON. Looking there for a reference first spares walking long parameters that hold none.
        """
        step = self.steps[index]
        seq_assets = [target for entries in step.sequences.values() for kind, target in entries if kind == "asset"]
        if empty:
            why = f"it reads {empty}, left empty by an earlier pending step; fill that one"
        elif self.algorithms[index] is None:
            why = (
                f"its algorithm {step.algorithm} version {step.version} has no code here; "
                "add a folder that holds it to the Library"
            )
            if step.version in self.library.versions(step.algorithm):
                why = (
                    f"its algorithm {step.algorithm} version {step.version} has other content here than the recipe "
                    "records; use the folder the recipe was made with instead"
                )
        elif f'"{asset.MARK}"' in text and (lacking := self.library.lacking([step.parameters, seq_assets])):
            why = lacking
        else:
            return ""
        return f"{why}, or give this step's value with freeze({step.id!r}, value)"

    def _cuts(self, index: int) -> dict[str, int]:
        """The slots a step reads and after which step, as the recipe says it, also of a frozen step."""
        return {slot: cut for slot, (cut, _) in self.steps[index].latest_reads(self.index).items()}

    def made_into(self) -> dict[str, dict[str, str]]:
        """For each slot, the other slots that steps wrote from its final value, each with the step's ID."""
        found: dict[str, dict[str, str]] = {}
        for index, step in enumerate(self.steps):
            for slot, cut in self._cuts(index).items():
                if self.writers[slot][-1] <= cut:
                    found.setdefault(slot, {}).update({out: step.id for out in step.writes.values() if out != slot})
        return found

    def making(self, slot: str) -> Iterator[Making]:
        """How a slot came to its value: the step that wrote it last, then each before it whose value that one read."""
        cut: int | None = len(self.steps) - 1
        kept = False
        while cut is not None:
            index = self._writer(slot, cut)
            while index is not None and self.steps[index].id in self.pending:
                index = self._writer(slot, index - 1)
            if index is None:
                return
            cuts = self._cuts(index)
            value = _nothing if kept else functools.partial(self.value, slot, index)
            # A frozen step needs nothing before it, so a value the character has no more is not computed again.
            kept = kept or bool(self.steps[index].freeze)
            reads = {
                name: functools.partial(self.value, name, at) if not kept or self.writers[name][-1] <= at else _nothing
                for name, at in cuts.items()
            }
            yield Making(self.steps[index], value, reads)
            cut = cuts.get(slot)

    def _kept_entry(self, sha: str) -> Entry:
        if sha in self.store.kept:
            return self.store.kept[sha]
        if sha in self._kept_cache:
            return self._kept_cache[sha]
        ref = self.shared_kept.get(sha)
        if ref is None:
            message = f"kept value {sha} is missing from the store and shared recipes"
            raise Refused(message)
        if lacking := self.library.lacking(ref):
            message = f"kept value {sha} is not available in the Library: {lacking}"
            raise Refused(message)
        resolved = self.library.resolve(ref)
        if not isinstance(resolved, Data):
            message = f"kept asset {ref[asset.MARK]} version {ref['version']} is {type(resolved).__name__}, not Data"
            raise Refused(message)
        try:
            entry = unpack_kept(resolved)
            actual = value.digests(entry.outputs, entry.report)
        except (KeyError, TypeError, ValueError) as err:
            message = f"kept asset {ref[asset.MARK]} version {ref['version']} is corrupt or unreadable: {err}"
            raise Refused(message) from err
        if actual != sha:
            message = (
                f"kept asset {ref[asset.MARK]} version {ref['version']} has content digest {actual!r}, expected {sha!r}"
            )
            raise Refused(message)
        self._kept_cache[sha] = entry
        return entry

    def _kept_warnings(self, sha: str) -> tuple[str, ...]:
        if sha in self.store.kept:
            return self.store.kept[sha].warnings
        if sha in self._kept_cache:
            return self._kept_cache[sha].warnings
        ref = self.shared_kept[sha]
        info = self.library.meta(ref[asset.MARK], ref["version"])
        if info.sha256 == ref["sha256"] and isinstance(info.extra.get("warnings"), list):
            return tuple(str(line) for line in info.extra["warnings"])
        return self._kept_entry(sha).warnings

    def _has_result(self, index: int, fingerprint: str) -> bool:
        """Whether a step's result is already held without computing or unpacking shared kept blobs."""
        if frozen := self.steps[index].freeze:
            return frozen in self.store.kept or frozen in self._kept_cache or frozen in self.shared_kept
        return fingerprint in self.store.cache

    def _lookup_entry(self, index: int, fingerprint: str) -> Entry | None:
        """Resolve a frozen step's kept value or a cached step's entry."""
        if frozen := self.steps[index].freeze:
            return self._kept_entry(frozen)
        entry = self.store.cache.get(fingerprint)
        if entry is not None:
            self.store.warnings.setdefault(fingerprint, entry.warnings)
        return entry

    def _resolve_sequence_args(
        self,
        step: recipe.Step,
        found: algorithm.Algorithm,
        mark: Mark,
        resolved_inputs: Mapping[str, Entry],
    ) -> dict[str, tuple[Any, ...]]:
        resolved: dict[str, tuple[Any, ...]] = {}
        for name, entries in step.sequences.items():
            allowed = found.takes_sequence(name)
            seq_items: list[Any] = []
            for pos, (kind, target) in enumerate(entries):
                if kind == "asset":
                    item = self.library.resolve(target)
                    from_slot = ""
                else:
                    rkey = f"{name}[{pos}]"
                    read = mark.reads[rkey]
                    item = resolved_inputs[rkey].outputs[read.output]
                    slot_name = target[0] if kind == "at" else target
                    from_slot = f" from slot {slot_name!r}"
                if allowed and not isinstance(item, allowed):
                    wanted = " or ".join(cls.__name__ for cls in allowed)
                    message = (
                        f"{_step_ref(step)} takes a {wanted} as {name!r}[{pos}] and was given a "
                        f"{type(item).__name__}{from_slot}"
                    )
                    raise Refused(message)
                seq_items.append(item)
            resolved[name] = tuple(seq_items)
        return resolved

    def _prepare_call(
        self,
        index: int,
        mark: Mark,
        resolved_inputs: Mapping[str, Entry],
    ) -> tuple[algorithm.Algorithm, dict[str, Any]]:
        step = self.steps[index]
        found = cast("algorithm.Algorithm", self.algorithms[index])
        arguments = self.store.resolve(self.library.resolve(step.parameters), extra=self.shared_arrays)
        seq_read_keys = {
            f"{name}[{pos}]"
            for name, entries in step.sequences.items()
            for pos, (kind, _) in enumerate(entries)
            if kind != "asset"
        }
        for name, read in mark.reads.items():
            if name not in seq_read_keys:
                item = resolved_inputs[name].outputs[read.output]
                group, bracket, key = name.removesuffix("]").partition("[")
                if bracket and name.endswith("]") and group in found.mapping_inputs:
                    kinds = found.mapping_inputs[group]
                    if key in arguments[group]:
                        message = f"{_step_ref(step)} sets {name!r} both as a parameter and as a slot read"
                        raise Refused(message)
                    arguments[group][key] = item
                else:
                    arguments[name] = item
                    taken = found.takes(name)
                    kinds = taken[0] if taken else ()
                if kinds and not isinstance(item, kinds):
                    wanted = " or ".join(kind.__name__ for kind in kinds)
                    slot = _read_slot(step, name)
                    from_slot = "" if slot is None else f" from slot {slot!r}"
                    message = (
                        f"{_step_ref(step)} takes a {wanted} as {name!r} and was given a "
                        f"{type(item).__name__}{from_slot}"
                    )
                    raise Refused(message)
        # Fingerprints treat a mapping as keyed data, independent of how literals, At and Live were interleaved.
        for name in found.mapping_inputs:
            if isinstance(grouped := arguments.get(name), Mapping):
                arguments[name] = dict(sorted(grouped.items()))
        arguments.update(self._resolve_sequence_args(step, found, mark, resolved_inputs))
        return found, arguments

    def _invoke(self, step: recipe.Step, found: algorithm.Algorithm, arguments: dict[str, Any]) -> tuple[Any, float]:
        start = time.perf_counter()
        try:
            out = found.slot_results(found.function(**arguments), arguments, step.edits(self.index))
        except Exception as error:
            where = f"{step.source[0]}, " if step.source else ""
            message = f"step {step.id!r} ({where}{step.algorithm} version {step.version}) raised {error!r}"
            raise Failed(message) from error
        return out, time.perf_counter() - start

    def _run(self, index: int, horizon: int) -> Generator[Any, Entry, Entry]:
        step = self.steps[index]
        mark: Mark = self._drive(self._marks, self._visit, ("step", index, horizon))
        if mark.pending:
            message = f"step {step.id!r} is pending and has no value{_src_suffix(step.source)}: {mark.pending}"
            raise Refused(message)
        entry = self._lookup_entry(index, mark.fingerprint)
        if entry is not None:
            return entry
        resolved_inputs: dict[str, Entry] = {}
        for name, read in mark.reads.items():
            resolved_inputs[name] = yield (read.step, read.horizon)
        found, arguments = self._prepare_call(index, mark, resolved_inputs)
        result, elapsed_s = self._invoke(step, found, arguments)
        result, report = result if isinstance(result, tuple) else (result, None)
        outputs = check_outputs(step, result)
        entry = self.store.put(mark.fingerprint, Entry(outputs, report), elapsed_s=elapsed_s)
        self.executed[step.id] = report
        return entry

    def _final(self, slot: str) -> Read | None:
        last = len(self.steps) - 1
        key = self._slot_key(slot, last, last)
        return None if key is None else self._drive(self._marks, self._visit, key)

    def _reached(self) -> list[tuple[int, Mark]]:
        """Every step the final slots need, in recipe order; reads behind a step the store holds are not followed."""
        seen: dict[tuple[int, int], Mark] = {}
        todo = [read for slot in self.writers if (read := self._final(slot))]
        while todo:
            read = todo.pop()
            if read.step is None or (read.step, read.horizon) in seen:
                continue
            mark = seen[read.step, read.horizon] = self._marks["step", read.step, read.horizon]
            if not self._has_result(read.step, mark.fingerprint):
                todo += mark.reads.values()
        return sorted(((index, mark) for (index, _), mark in seen.items()), key=lambda item: item[0])

    @cached_property
    def reachable(self) -> dict[tuple[str, str], tuple[int, int]]:
        """Every result the final slots rest on, by mark graph alone: (step ID, fingerprint) to (index, horizon).

        In recipe order. A step read as of an earlier step can give more than one.
        """
        seen: dict[tuple[int, int], str] = {}
        todo = [read for slot in self.writers if (read := self._final(slot))]
        while todo:
            read = todo.pop()
            if read.step is None or (read.step, read.horizon) in seen:
                continue
            mark: Mark = self._marks["step", read.step, read.horizon]
            seen[read.step, read.horizon] = mark.fingerprint
            todo += mark.reads.values()
        return {(self.steps[index].id, seen[index, horizon]): (index, horizon) for index, horizon in sorted(seen)}

    def result(self, node: tuple[int | None, int]) -> Entry:
        """What a step gives, by its (index, horizon), running whatever that needs."""
        return self._drive(self._entries, self._run, node)  # type: ignore[no-any-return]

    def reachable_fingerprints(self) -> set[str]:
        return {fingerprint for _, fingerprint in self.reachable}

    def warned(self, id: str, fingerprint: str) -> tuple[str, ...] | None:
        """What a result of a step warned of; None when that is not known here."""
        frozen = self.steps[self.index[id]].freeze
        return self._kept_warnings(frozen) if frozen else self.store.warned(fingerprint)

    def warnings(self, only: Collection[str] | None = None) -> dict[str, tuple[str, ...] | None]:
        """What the results of each reachable step warn of and why a step is pending, each line led by the step ID.

        None for a step with a result whose warnings are not known here. Nothing runs to find out, but a result still
        on disk is read, so give `only` the steps you need.
        """
        found: dict[str, tuple[str, ...] | None] = {}
        for id, fingerprint in self.reachable:
            if only is not None and id not in only:
                continue
            said, before = self.warned(id, fingerprint), found.get(id, ())
            known = None if said is None or before is None else (*before, *(f"{id}: {line}" for line in said))
            found[id] = None if known is None else tuple(dict.fromkeys(known))
        for id, why in self.pending.items():
            found[id] = (*(found.get(id) or ()), f"{id}: {why}")
        return found

    def plan(self) -> list[str]:
        """The steps that would run, found by fingerprint alone."""
        ids = [self.steps[index].id for index, mark in self._reached() if not self._has_result(index, mark.fingerprint)]
        return list(dict.fromkeys(ids))

    def mark(self, id: str) -> Mark:
        """The mark of a step with live reads seeing the whole recipe."""
        index = self.index[id]
        return self._drive(self._marks, self._visit, ("step", index, self._horizon(index, len(self.steps) - 1)))  # type: ignore[no-any-return]

    def fingerprint(self, id: str) -> str:
        """The fingerprint of a step with live reads seeing the whole recipe."""
        return self.mark(id).fingerprint

    def entry(self, id: str) -> Entry:
        """What a step gives with live reads seeing the whole recipe."""
        index = self.index[id]
        return self.result((index, self._horizon(index, len(self.steps) - 1)))

    def value(self, slot: str, cut: int | None = None) -> Value | None:
        """The value in a slot after its steps up to `cut` (every step when None), live reads seeing the whole recipe.

        None for a slot nothing has filled by that point.
        """
        last = len(self.steps) - 1
        key = self._slot_key(slot, last if cut is None else cut, last)
        if key is None:
            return None
        read: Read | None = self._drive(self._marks, self._visit, key)
        if read is None:
            return None
        return self.result((read.step, read.horizon)).outputs[read.output]

    def _uncached_dag(
        self, finals: Mapping[str, Read | None]
    ) -> tuple[dict[tuple[int, int], Mark], dict[tuple[int, int], list[tuple[int, int]]], dict[tuple[int, int], int]]:
        marks: dict[tuple[int, int], Mark] = {}
        deps: dict[tuple[int, int], list[tuple[int, int]]] = {}
        order_rank: dict[tuple[int, int], int] = {}
        for read in finals.values():
            if read is None or read.step is None:
                continue
            root = (read.step, read.horizon)
            if root in self._entries or root in order_rank:
                continue
            stack: list[tuple[tuple[int, int], bool]] = [(root, False)]
            while stack:
                node, expanded = stack.pop()
                if node in self._entries or node in order_rank:
                    continue
                index, horizon = node
                mark: Mark = self._drive(self._marks, self._visit, ("step", index, horizon))
                if not expanded:
                    cached = self._lookup_entry(index, mark.fingerprint)
                    if cached is not None:
                        self._entries[node] = cached
                        continue
                    stack.append((node, True))
                    children = [
                        (r.step, r.horizon)
                        for r in mark.reads.values()
                        if r.step is not None
                        and (r.step, r.horizon) not in self._entries
                        and (r.step, r.horizon) not in order_rank
                    ]
                    stack.extend((child, False) for child in reversed(children))
                else:
                    marks[node] = mark
                    deps[node] = list(
                        dict.fromkeys(
                            (r.step, r.horizon)
                            for r in mark.reads.values()
                            if r.step is not None and (r.step, r.horizon) not in self._entries
                        )
                    )
                    order_rank[node] = len(order_rank)
        return marks, deps, order_rank

    def _dedup_wave(
        self,
        ready: list[tuple[int, int]],
        marks: Mapping[tuple[int, int], Mark],
    ) -> tuple[list[tuple[int, int]], dict[str, list[tuple[int, int]]]]:
        primary_nodes: list[tuple[int, int]] = []
        same_fp: dict[str, list[tuple[int, int]]] = {}
        for node in ready:
            mark = marks[node]
            cached = self._lookup_entry(node[0], mark.fingerprint)
            if cached is not None:
                self._entries[node] = cached
                continue
            fp = mark.fingerprint
            if fp in same_fp:
                same_fp[fp].append(node)
            else:
                same_fp[fp] = [node]
                primary_nodes.append(node)
        return primary_nodes, same_fp

    def _execute_batches(
        self,
        prepared: list[tuple[tuple[int, int], algorithm.Algorithm, dict[str, Any]]],
        order_rank: Mapping[tuple[int, int], int],
        pool_limit: int,
        pool: ThreadPoolExecutor | None,
    ) -> tuple[ThreadPoolExecutor | None, dict[tuple[int, int], Any]]:
        concurrent_batch = [item for item in prepared if item[1].parallel]
        serial_batch = [item for item in prepared if not item[1].parallel]
        raw_results: dict[tuple[int, int], Any] = {}
        errors: dict[tuple[int, int], Failed] = {}

        if pool_limit >= _MIN_PARALLEL_BATCH and len(concurrent_batch) >= _MIN_PARALLEL_BATCH:
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=pool_limit)
            futures = {
                node: pool.submit(self._invoke, self.steps[node[0]], found, arguments)
                for node, found, arguments in concurrent_batch
            }
            for node, _, _ in concurrent_batch:
                try:
                    raw_results[node] = futures[node].result()
                except Failed as err:
                    errors[node] = err
        else:
            serial_batch = [*concurrent_batch, *serial_batch]

        earliest_err = min((order_rank[n] for n in errors), default=None)
        for node, found, arguments in sorted(serial_batch, key=lambda item: order_rank[item[0]]):
            if earliest_err is not None and order_rank[node] > earliest_err:
                break
            try:
                raw_results[node] = self._invoke(self.steps[node[0]], found, arguments)
            except Failed as err:
                errors[node] = err
                earliest_err = order_rank[node]
                break

        if errors:
            raise errors[min(errors, key=order_rank.__getitem__)]
        return pool, raw_results

    def _run_wave(
        self,
        ready: list[tuple[int, int]],
        marks: Mapping[tuple[int, int], Mark],
        order_rank: Mapping[tuple[int, int], int],
        pool_limit: int,
        pool: ThreadPoolExecutor | None,
    ) -> tuple[ThreadPoolExecutor | None, list[tuple[int, str, Any]]]:
        primary_nodes, same_fp = self._dedup_wave(ready, marks)
        prepared = [
            (
                node,
                *self._prepare_call(
                    node[0],
                    marks[node],
                    {
                        name: self._entries[read.step, read.horizon]
                        for name, read in marks[node].reads.items()
                        if read.step is not None
                    },
                ),
            )
            for node in primary_nodes
        ]
        pool, raw_results = self._execute_batches(prepared, order_rank, pool_limit, pool)
        wave_records: list[tuple[int, str, Any]] = []
        for node, _, _ in prepared:
            step = self.steps[node[0]]
            mark = marks[node]
            result, elapsed_s = raw_results[node]
            result, report = result if isinstance(result, tuple) else (result, None)
            outputs = check_outputs(step, result)
            entry = self.store.put(mark.fingerprint, Entry(outputs, report), elapsed_s=elapsed_s)
            for alias in same_fp[mark.fingerprint]:
                self._entries[alias] = entry
            wave_records.append((order_rank[node], step.id, report))
        return pool, wave_records

    def values(self, *, workers: int | None = None) -> dict[str, Value]:
        finals = {slot: self._final(slot) for slot in self.writers}
        marks, deps, order_rank = self._uncached_dag(finals)
        if marks:
            dependents: dict[tuple[int, int], list[tuple[int, int]]] = {node: [] for node in marks}
            indegree: dict[tuple[int, int], int] = {}
            for node, node_deps in deps.items():
                indegree[node] = len(node_deps)
                for parent in node_deps:
                    dependents[parent].append(node)
            ready = sorted((node for node, deg in indegree.items() if deg == 0), key=order_rank.__getitem__)
            pool_limit = _wave_worker_limit(workers)
            pool: ThreadPoolExecutor | None = None
            executed_records: list[tuple[int, str, Any]] = []
            try:
                while ready:
                    pool, wave_records = self._run_wave(ready, marks, order_rank, pool_limit, pool)
                    executed_records.extend(wave_records)
                    next_ready: list[tuple[int, int]] = []
                    for node in ready:
                        for child in dependents[node]:
                            indegree[child] -= 1
                            if indegree[child] == 0:
                                next_ready.append(child)
                    ready = sorted(next_ready, key=order_rank.__getitem__)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)
            executed_records.sort(key=lambda item: item[0])
            for _, step_id, report in executed_records:
                self.executed[step_id] = report

        return {
            slot: self._entries[read.step, read.horizon].outputs[read.output]
            for slot, read in finals.items()
            if read is not None and read.step is not None
        }


def check_outputs(
    step: recipe.Step,
    result: Any,
    *,
    source: str = "its algorithm returned",
) -> dict[str, Value]:
    """Validate outputs against `step.writes` keys and Value types, raising Refused on mismatch."""
    if isinstance(result, dict):
        outputs = result
    elif len(step.writes) == 1:
        outputs = {next(iter(step.writes)): result}
    else:
        message = (
            f"{_step_ref(step)} writes {sorted(step.writes)} and needs a dict of those outputs, "
            f"but {source} {_described(result)}"
        )
        raise Refused(message)
    if outputs.keys() != step.writes.keys() or not all(isinstance(item, algorithm.VALUES) for item in outputs.values()):
        message = f"{_step_ref(step)} writes {sorted(step.writes)} and {source} {_described(outputs)}"
        raise Refused(message)
    return outputs


def _read_slot(step: recipe.Step, name: str) -> str | None:
    if name in step.previous:
        return step.previous[name]
    if name in step.live:
        return step.live[name]
    if name in step.at:
        return step.at[name][0]
    return None


def _described(outputs: Any) -> str:
    if isinstance(outputs, dict):
        return str({name: type(item).__name__ for name, item in outputs.items()})
    return type(outputs).__name__


def _same_param(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same_param(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same_param(x, y) for x, y in zip(left, right, strict=True))
    return bool(left == right)


def _raw_producers(evaluation: Evaluation, index: int) -> set[int]:
    step = evaluation.steps[index]
    last = len(evaluation.steps) - 1
    reads: list[tuple[str, int]] = [(slot, index - 1) for slot in step.previous.values()]
    reads.extend((slot, index - 1 if at is None else evaluation.index[at]) for slot, at in step.at.values())
    reads.extend((slot, last) for slot in step.live.values())
    for entries in step.sequences.values():
        for kind, target in entries:
            if kind == "at":
                slot, at = target
                reads.append((slot, index - 1 if at is None else evaluation.index[at]))
            elif kind == "live":
                reads.append((target, last))
    producers: set[int] = set()
    for slot, cut in reads:
        writer = evaluation._writer(slot, cut)  # noqa: SLF001
        while writer is not None and evaluation.steps[writer].id in evaluation.pending:
            writer = evaluation._writer(slot, writer - 1)  # noqa: SLF001
        if writer is not None and writer != index:
            producers.add(writer)
    return producers


def _unfrozen_reachability(evaluation: Evaluation) -> tuple[set[int], dict[int, set[int]]]:
    last = len(evaluation.steps) - 1
    can_reach_final: set[int] = set()
    todo: list[int] = []
    for slot in evaluation.writers:
        writer = evaluation._writer(slot, last)  # noqa: SLF001
        while writer is not None and evaluation.steps[writer].id in evaluation.pending:
            writer = evaluation._writer(slot, writer - 1)  # noqa: SLF001
        if writer is not None and writer not in can_reach_final:
            can_reach_final.add(writer)
            todo.append(writer)
    raw_children: dict[int, set[int]] = {}
    while todo:
        cur = todo.pop()
        for parent in _raw_producers(evaluation, cur):
            raw_children.setdefault(parent, set()).add(cur)
            if parent not in can_reach_final:
                can_reach_final.add(parent)
                todo.append(parent)
    return can_reach_final, raw_children


def _resolve_target_steps(
    shared: Mapping[str, Any],
    target_id: str,
    field: str,
    library: Library,
    prefix: str,
) -> list[str]:
    by_id = {item.get("id"): item for item in shared.get("entries", ())}
    entry = by_id.get(target_id)
    if entry is None:
        return []
    if "recipe" not in entry:
        return [f"{prefix}{target_id}"]
    inner = library.get(entry["recipe"], entry.get("version", 1)).content
    param_spec = inner.get("parameters", {}).get(field)
    if not isinstance(param_spec, Mapping):
        return []
    out: list[str] = []
    for inner_target, inner_field in param_spec.get("targets", ()):
        out.extend(_resolve_target_steps(inner, inner_target, inner_field, library, f"{prefix}{target_id}/"))
    return list(dict.fromkeys(out))


def _format_shadowed(
    use_id: str,
    subject: str,
    target_step: str,
    blockers: list[str],
) -> str:
    unfreeze_hint = ", ".join(f"c.unfreeze({step_id!r})" for step_id in blockers)
    if blockers == [target_step]:
        return (
            f"{use_id}: {subject} targets frozen step {target_step!r}, "
            f"so it has no effect until you call {unfreeze_hint}"
        )
    frozen_desc = ", ".join(repr(step_id) for step_id in blockers)
    return (
        f"{use_id}: {subject} targets step {target_step!r}, which is unreachable behind frozen step(s) {frozen_desc}; "
        f"call {unfreeze_hint} to recompute"
    )


@dataclass(frozen=True)
class _ShadowGraph:
    evaluation: Evaluation
    can_reach_final: set[int]
    raw_children: Mapping[int, set[int]]
    reachable_ids: set[str]

    def blockers(self, target_step: str, *, allow_self: bool) -> list[str]:
        idx = self.evaluation.index.get(target_step)
        if idx is None or idx not in self.can_reach_final:
            return []
        is_self_frozen = bool(self.evaluation.steps[idx].freeze)
        if target_step in self.reachable_ids and not (allow_self and is_self_frozen):
            return []
        found: set[int] = set()
        seen: set[int] = {idx}
        queue: list[int] = [idx]
        while queue:
            cur = queue.pop()
            if self.evaluation.steps[cur].freeze and (allow_self or cur != idx):
                found.add(cur)
            for child in self.raw_children.get(cur, ()):
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
        return [self.evaluation.steps[i].id for i in sorted(found)]


def _shadowed_param_lines(
    use: recipe.Use,
    shared: Mapping[str, Any],
    library: Library,
    graph: _ShadowGraph,
) -> list[str]:
    lines: list[str] = []
    declared = shared.get("parameters", {})
    for param_name, given_value in use.parameters.items():
        param_spec = declared.get(param_name)
        if param_spec is None or _same_param(given_value, param_spec["default"]):
            continue
        targets = [
            step_id
            for target_id, field in param_spec["targets"]
            for step_id in _resolve_target_steps(shared, target_id, field, library, f"{use.id}/")
        ]
        lines.extend(
            _format_shadowed(use.id, f"parameter {param_name!r}", target_step, blockers)
            for target_step in dict.fromkeys(targets)
            if (blockers := graph.blockers(target_step, allow_self=True))
        )
    return lines


def _shadowed_change_lines(
    use: recipe.Use,
    shared: Mapping[str, Any],
    library: Library,
    graph: _ShadowGraph,
) -> list[str]:
    lines: list[str] = []
    for change in use.changes:
        if "revise" in change:
            target_id = change["revise"]
            by_step: dict[str, list[str]] = {}
            for field in change.get("parameters", {}):
                resolved = _resolve_target_steps(shared, target_id, field, library, f"{use.id}/")
                for target_step in resolved or [f"{use.id}/{target_id}"]:
                    by_step.setdefault(target_step, []).append(field)
            lines.extend(
                _format_shadowed(
                    use.id,
                    f"change revising {', '.join(repr(name) for name in sorted(fields))}",
                    target_step,
                    blockers,
                )
                for target_step, fields in by_step.items()
                if (blockers := graph.blockers(target_step, allow_self=True))
            )
        elif "replace" in change and isinstance(change.get("step"), Mapping):
            target_step = f"{use.id}/{change['step'].get('id', change['replace'])}"
            if blockers := graph.blockers(target_step, allow_self=False):
                lines.append(_format_shadowed(use.id, "change (replace)", target_step, blockers))
        elif "add" in change and isinstance(change.get("add"), Mapping):
            target_step = f"{use.id}/{change['add'].get('id', '')}"
            if blockers := graph.blockers(target_step, allow_self=False):
                lines.append(_format_shadowed(use.id, "change (add)", target_step, blockers))
    return lines


def shadowed(given: recipe.Recipe, library: Library, evaluation: Evaluation) -> list[str]:
    """A line for each Use parameter or edit targeting a step shadowed by active frozen step(s)."""
    if not any(step.freeze for step in evaluation.steps):
        return []
    uses = [entry for entry in given.entries if isinstance(entry, recipe.Use)]
    if not uses:
        return []
    can_reach_final, raw_children = _unfrozen_reachability(evaluation)
    graph = _ShadowGraph(
        evaluation,
        can_reach_final,
        raw_children,
        {step_id for step_id, _ in evaluation.reachable},
    )
    lines: list[str] = []
    for entry in uses:
        shared = library.get(entry.recipe, entry.version).content
        lines.extend(_shadowed_param_lines(entry, shared, library, graph))
        lines.extend(_shadowed_change_lines(entry, shared, library, graph))
    return list(dict.fromkeys(lines))
