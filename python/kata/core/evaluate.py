"""From a recipe, a store and a Library to values, by one rule.

A step reads a slot it writes as it was just before the step (`previous`), another slot as it was after a named
step (`at`), or a slot as it is now (`live`). Its fingerprint comes from its algorithm, parameters and the
fingerprints of what it reads, so it is known without running anything; a step whose fingerprint is in the cache
does not run. A frozen step gives the kept value its recipe names, and that name is its fingerprint.
"""

from __future__ import annotations

import difflib
import functools
import heapq
import os
import time
from bisect import bisect_right
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

from kata.core import algorithm, asset, recipe, standard, value
from kata.core.error import Failed, Refused
from kata.core.store import Entry, array_digest, kept_outputs, refs, unpack_kept
from kata.core.store import is_ref as is_store_ref
from kata.core.value import Data

_MAX_WAVE_WORKERS = 8
_MIN_PARALLEL_BATCH = 2
# Step names that the refusal of an unknown one gives.
_LIKE = 3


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


@dataclass(frozen=True)
class Kept:
    """A companion reference with the archive and warning checks recorded in the recipe."""

    ref: dict[str, Any]
    file_sha256: str
    warnings: tuple[str, ...]
    outputs: frozenset[str]
    slots: frozenset[str]

    def checks(self) -> dict[str, Any]:
        return {"file_sha256": self.file_sha256, "warnings": list(self.warnings)}


def kept_id(sha: str) -> str:
    return f"kept/{sha}"


def kept_asset(library: Library, sha: str, ref: Mapping[str, Any]) -> Kept:
    info, file_sha256, meta = library.inspect_value(ref[asset.MARK], ref["version"])
    if info.id != kept_id(sha):
        message = f"kept asset {info.id!r} names a different content digest, expected {sha!r}"
        raise Refused(message)
    warnings = info.extra.get("warnings")
    try:
        outputs = kept_outputs(meta.get("value"))
    except (TypeError, ValueError) as err:
        message = f"kept asset {info.id} version {info.version} has invalid metadata: {err}"
        raise Refused(message) from err
    if (
        info.ref != ref
        or meta.get("kind") != "data"
        or info.kind != "kept"
        or info.uses
        or not isinstance(warnings, list)
        or not all(isinstance(line, str) for line in warnings)
    ):
        message = f"kept asset {info.id} version {info.version} has invalid metadata"
        raise Refused(message)
    return Kept(info.ref, file_sha256, tuple(warnings), frozenset(outputs), value.named_slots(outputs))


def _shared_kept(
    shared: Mapping[str, Any], library: Library, label: str, entries: Iterable[recipe.Entry]
) -> dict[str, Kept]:
    raw = shared.get("kept", {})
    checks = shared.get("kept_checks", {})
    if not isinstance(raw, Mapping) or not isinstance(checks, Mapping):
        message = f"{label} has an invalid 'kept' table"
        raise Refused(message)
    kept_refs: dict[str, Kept] = {}
    for kept_sha, ref in raw.items():
        if not isinstance(kept_sha, str) or not asset.is_ref(ref):
            message = f"{label} has an invalid 'kept' reference for {kept_sha!r}: {ref!r}"
            raise Refused(message)
        if lacking := library.lacking(ref):
            message = f"{label} needs kept value {kept_sha}: {lacking}"
            raise Refused(message)
        kept = kept_asset(library, kept_sha, ref)
        if kept.checks() != checks.get(kept_sha):
            message = (
                f"{label} kept asset {ref[asset.MARK]} version {ref['version']} is corrupt or unreadable: "
                "archive or warnings differ from recipe"
            )
            raise Refused(message)
        kept_refs[kept_sha] = kept
    for entry_id, sha in recipe.local_freezes(entries).items():
        if sha not in kept_refs:
            message = f"{label} entry {entry_id!r} freezes to {sha!r}, which is missing from its 'kept' assets"
            raise Refused(message)
    return kept_refs


def _src_suffix(source: tuple[str, ...]) -> str:
    return f" ({source[0]})" if source else ""


def _step_ref(step: recipe.Step) -> str:
    return f"step {step.id!r} ({step.source[0]})" if step.source else f"step {step.id!r}"


def _step_failed(step: recipe.Step, error: BaseException) -> Failed:
    where = f"{step.source[0]}, " if step.source else ""
    message = f"step {step.id!r} ({where}{step.algorithm} version {step.version}) raised {error!r}"
    failed = Failed(message)
    failed.__cause__ = error
    return failed


def _use_ref(item: recipe.Use) -> str:
    return f"use {item.id!r} ({item.source[0]})" if item.source else f"use {item.id!r}"


def kept_name(id: str, entry: Entry, *, source: tuple[str, ...] = ()) -> str:
    try:
        return value.digests(entry.outputs, entry.report)
    except (TypeError, ValueError) as error:
        message = (
            f"the value of step {id!r} cannot be saved: {error}; "
            f"in Data and in a report use only finite numbers, and text for every key{_src_suffix(source)}"
        )
        raise Refused(message) from error


def _check_kept_outputs(step: recipe.Step, outputs: Collection[str]) -> None:
    if step.writes.keys() != outputs:
        message = f"{_step_ref(step)} writes {sorted(step.writes)} but its kept value has outputs {sorted(outputs)}"
        raise Refused(message)


def checked_kept(steps: Iterable[recipe.Step], store: Store) -> dict[str, Entry]:
    """Check each local result against its recipe name before cache lookup or sharing."""
    checked: dict[str, Entry] = {}
    for step in steps:
        sha = step.freeze
        if not sha:
            continue
        entry = store.kept.get(sha)
        if entry is None:
            message = f"{_step_ref(step)} freezes to {sha!r}, which is not in the store"
            raise Refused(message)
        _check_kept_outputs(step, entry.outputs.keys())
        if sha in checked:
            continue
        actual = kept_name(step.id, entry, source=step.source)
        if actual != sha:
            message = f"{_step_ref(step)} records kept digest {sha!r}, but store entry hashes to {actual!r}"
            raise Refused(message)
        checked[sha] = entry
    return checked


def _check_stored(
    steps: Iterable[recipe.Step],
    store: Store,
    shared_arrays: Mapping[str, NDArray[Any]],
    shared_by_step: Mapping[str, Kept],
) -> None:
    """A recipe is whole only with its kept values and large parameters, whatever is cached."""
    lost: list[str] = []
    lost_steps: list[recipe.Step] = []
    local: list[recipe.Step] = []
    for step in steps:
        if step.freeze:
            if step.id in shared_by_step:
                _check_kept_outputs(step, shared_by_step[step.id].outputs)
                continue
            local.append(step)
            if step.freeze not in store.kept:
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
    checked_kept(local, store)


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
    library: Library,
) -> tuple[tuple[str, Any], ...]:
    out: list[tuple[str, Any]] = []
    for kind, target in entries:
        if kind == "at":
            path, at = target
            out.append(("at", (slot_fn(path), at and f"{use_id}/{at}")))
        elif kind == "live":
            out.append(("live", slot_fn(target)))
        else:
            out.append((kind, _rename_loaded(target, slot_fn, library)))
    return tuple(out)


def _prefixed(path: str, prefix: str) -> str:
    """Keep the slot's namespace ahead of the use prefix."""
    kind = next((kind for kind in standard.SLOT_NAMESPACES if path.startswith(kind)), "")
    return f"{kind}{prefix}/{path.removeprefix(kind)}" if prefix else path


def resolve_step(
    step: recipe.Step, library: Library | None, invalid: dict[str, str] | None = None
) -> algorithm.Algorithm | None:
    try:
        return algorithm.find(step.algorithm, step.version, library, step.sha256, origin=step.origin)
    except algorithm.InvalidSignatureError as error:
        if invalid is not None:
            invalid[step.id] = str(error)
        return None


def _rewrite_paths(given: Any, slot: Callable[[str], str], nested_key: str | None) -> Any:
    if asset.is_ref(given) or is_store_ref(given):
        return given
    if isinstance(given, (list, tuple)):
        return [_rewrite_paths(item, slot, nested_key) for item in given]
    if nested_key is None and isinstance(given, str):
        return slot(given)
    if nested_key is not None and isinstance(given, Mapping):
        return {
            key: slot(item) if key == nested_key and isinstance(item, str) else _rewrite_paths(item, slot, nested_key)
            for key, item in given.items()
        }
    return given


def _rewrite_slot_parameters(step: recipe.Step, slot: Callable[[str], str], library: Library) -> Mapping[str, Any]:
    found = resolve_step(step, library)
    given = _rename_loaded(step.parameters, slot, library) if asset.refs(step.parameters) else step.parameters
    if found is None or not found.slot_parameters:
        return given
    rewritten = {
        name: _rewrite_paths(given[name], slot, key) for name, key in found.slot_parameters.items() if name in given
    }
    return {**given, **rewritten}


def _names(found: Iterable[str], so_far: Mapping[str, str], slot: Callable[[str], str]) -> dict[str, str]:
    """What the slots a value names are called outside a use, from what they are called inside it."""
    outside = {name: slot(so_far.get(name, name)) for name in sorted(found)}
    return {name: path for name, path in outside.items() if path != name}


def _rename_loaded(given: Any, slot: Callable[[str], str], library: Library) -> Any:
    """The parameter with the slots that its assets name called as they are outside the use."""
    if asset.is_ref(given):
        plain = {key: item for key, item in given.items() if key != asset.NAMES}
        names = _names(library.named_slots(given), given.get(asset.NAMES, {}), slot)
        return {**plain, asset.NAMES: names} if names else plain
    if isinstance(given, Mapping):
        return {key: _rename_loaded(item, slot, library) for key, item in given.items()}
    if isinstance(given, (list, tuple)):
        return [_rename_loaded(item, slot, library) for item in given]
    return given


def _slot_outside(item: recipe.Use, outer: Mapping[str, Any], written: Collection[str]) -> Callable[[str], str]:
    """What a slot of a shared recipe is called where the use stands."""

    def slot(path: str) -> str:
        if path not in outer:
            return _prefixed(path, item.prefix) if path in written else path
        target = item.outer.get(path, outer[path].get("default"))
        if target is None:
            message = f"{_use_ref(item)} of {item.recipe} must say where its outer slot {path!r} points"
            raise Refused(message)
        return str(target)

    return slot


def names_inside(item: recipe.Use, library: Library, found: Collection[str]) -> dict[str, str]:
    """What slots named out here are called in the shared recipe of a use, for those that are its own or outer ones."""
    shared = library.get(item.recipe, item.version).content
    outer = shared.get("outer", {})
    written = {path for step in inside(shared, library, item) for path in step.writes.values()}
    slot = _slot_outside(item, outer, written)
    pointed = {path for path, about in outer.items() if path in item.outer or about.get("default")}
    return {slot(path): path for path in sorted((written - outer.keys()) | pointed) if slot(path) in found}


def _expand_use(
    item: recipe.Use,
    library: Library,
    trail: tuple[tuple[str, int], ...],
) -> tuple[list[recipe.Step], dict[str, NDArray[Any]], dict[str, Kept]]:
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
    outer = shared.get("outer", {})
    if unknown := sorted(item.outer.keys() - outer.keys()):
        message = f"{_use_ref(item)} of {item.recipe} gives unknown outer slot(s) {unknown}; declared: {sorted(outer)}"
        raise Refused(message)

    inner_steps, inner_arrays, inner_kept = inside_with_store(
        shared, library, item, (*trail, (item.recipe, item.version))
    )
    arrays |= inner_arrays
    slot = _slot_outside(item, outer, {path for step in inner_steps for path in step.writes.values()})
    kept_here = recipe.local_freezes((item,))
    rewritten = [
        replace(
            step,
            id=f"{item.id}/{step.id}",
            parameters=_rewrite_slot_parameters(step, slot, library),
            writes={name: slot(path) for name, path in step.writes.items()},
            previous={name: slot(path) for name, path in step.previous.items()},
            at={name: (slot(path), at and f"{item.id}/{at}") for name, (path, at) in step.at.items()},
            live={name: slot(path) for name, path in step.live.items()},
            sequences={
                name: _rewrite_sequence_reads(entries, item.id, slot, library)
                for name, entries in step.sequences.items()
            },
            # A value that the use itself keeps was made or given out here: only the names it was kept with are inside.
            freeze_names=_names(
                step.freeze_names
                if not step.freeze or f"{item.id}/{step.id}" in kept_here
                else inner_kept[step.freeze].slots,
                step.freeze_names,
                slot,
            ),
            source=step.source or item.source,
        )
        for step in inner_steps
    ]
    return rewritten, arrays, inner_kept


def expand_with_store(
    given: recipe.Recipe,
    library: Library,
    trail: tuple[tuple[str, int], ...] = (),
) -> tuple[tuple[recipe.Step, ...], dict[str, NDArray[Any]], dict[str, Kept]]:
    """The recipe expanded into steps, alongside store arrays and kept refs carried by its shared recipes."""
    steps: list[recipe.Step] = []
    arrays: dict[str, NDArray[Any]] = {}
    kept_refs: dict[str, Kept] = {}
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
) -> tuple[tuple[recipe.Step, ...], dict[str, NDArray[Any]], dict[str, Kept]]:
    original = recipe.Recipe.from_json(shared)
    own_kept: dict[str, Kept] = {}
    if use is not None:
        label = f"shared recipe {use.recipe} version {use.version}"
        own_kept = _shared_kept(shared, library, label, original.entries)
    effective = _effective_entries(original, shared, use)
    changed = replace(original, entries=tuple(item.entry for item in effective))
    steps, arrays, kept_refs = expand_with_store(changed, library, trail)
    if bad := unreadable(steps, shared.get("outer", {})):
        raise Refused("the shared recipe does not hold together:\n" + "\n".join(bad))
    return (_frozen(steps, use) if use else steps), arrays, kept_refs | own_kept


def _frozen(steps: tuple[recipe.Step, ...], use: recipe.Use) -> tuple[recipe.Step, ...]:
    kept = {change["freeze"]: change for change in use.changes if "freeze" in change}
    if gone := sorted(kept.keys() - {step.id for step in steps}):
        message = (
            f"{_use_ref(use)} freezes step(s) {gone}, which {use.recipe} version {use.version} does not have; "
            "unfreeze them before taking them away"
        )
        raise Refused(message)
    return tuple(
        replace(step, freeze=change["kept"], freeze_names=change.get("names", {}), note=change.get("note", step.note))
        if (change := kept.get(step.id))
        else step
        for step in steps
    )


@dataclass
class _EffectiveEntry:
    """Keep explicit targets even when a direct revision (source None) becomes the last writer."""

    entry: recipe.Entry
    action: str = ""
    sources: dict[str, str | None] = field(default_factory=dict)
    explicit_targets: list[tuple[str, str]] = field(default_factory=list)

    def assign(self, values: Mapping[str, Any], source: str | None) -> None:
        self.entry = replace(self.entry, parameters={**self.entry.parameters, **values})
        self.sources.update(dict.fromkeys(values, source))

    def revise(self, change: Mapping[str, Any], use: recipe.Use) -> None:
        self.assign(change["parameters"], None)
        if nested := change.get("changes"):
            if not isinstance(self.entry, recipe.Use):
                message = f"{_use_ref(use)} changes steps inside {self.entry.id!r}, which is a step itself"
                raise Refused(message)
            self.entry = replace(self.entry, changes=(*self.entry.changes, *nested))


def _effective_entries(
    original: recipe.Recipe, shared: Mapping[str, Any], use: recipe.Use | None
) -> list[_EffectiveEntry]:
    entries = [_EffectiveEntry(item) for item in original.entries]
    declared = shared.get("parameters", {})
    chosen = use.parameters if use else {}
    if use is not None and (unknown := sorted(chosen.keys() - declared.keys())):
        message = f"{_use_ref(use)} of {use.recipe} gives unknown parameter(s) {unknown}; declared: {sorted(declared)}"
        raise Refused(message)
    by_id = {item.entry.id: item for item in entries}
    for name, parameter in declared.items():
        for target, key in parameter["targets"]:
            if target not in by_id:
                message = f"parameter {name!r} sets {key!r} of step {target!r}, which the shared recipe lacks"
                raise Refused(message)
            item = by_id[target]
            item.assign({key: chosen.get(name, parameter["default"])}, name)
            if name in chosen:
                item.explicit_targets.append((name, key))
    if use is not None:
        _apply_changes(entries, use, shared.get("algorithms"))
    return entries


def _apply_changes(entries: list[_EffectiveEntry], use: recipe.Use, algorithms: Mapping[str, str] | None) -> None:
    def where(target: str) -> int:
        index = next((i for i, item in enumerate(entries) if item.entry.id == target), None)
        if index is None:
            message = f"{_use_ref(use)} changes step {target!r}, which {use.recipe} version {use.version} does not have"
            raise Refused(message)
        return index

    for change in use.changes:
        if "revise" in change:
            entries[where(change["revise"])].revise(change, use)
        elif "remove" in change or "replace" in change:
            action = "remove" if "remove" in change else "replace"
            target = change[action]
            index = where(target)
            if explicit := entries[index].explicit_targets:
                name, _ = explicit[0]
                message = f"{_use_ref(use)} sets parameter {name!r} and cannot {action} its target step {target!r}"
                raise Refused(message)
            if action == "remove":
                del entries[index]
            else:
                entries[index] = _EffectiveEntry(recipe.entry(change["step"], algorithms=algorithms), action)
        elif "freeze" not in change:
            index = where(change["after"]) + 1 if "after" in change else len(entries)
            entries.insert(index, _EffectiveEntry(recipe.entry(change["add"], algorithms=algorithms), "add"))


def _unknown_at(steps: tuple[recipe.Step, ...], number: int, slot: str, at: str) -> str:
    """A read at a step that is not before the reader, with the ones most like it that it can name."""
    writers = [step.id for step in steps[:number] if slot in step.writes.values()]
    # A use puts its ID before those of its steps.
    inside = [id for id in writers if id.endswith(f"/{at}")]
    like = inside[:_LIKE] or difflib.get_close_matches(at, writers, n=_LIKE, cutoff=0)
    return (
        f"step {steps[number].id!r} reads {slot!r} at step {at!r}, which is not in the recipe before it; "
        f"of the {len(writers)} steps before it that write {slot!r}, these are named most like it: {like}"
        f"{_src_suffix(steps[number].source)}"
    )


def _sequence_read_cuts(
    steps: tuple[recipe.Step, ...],
    number: int,
    index: Mapping[str, int],
) -> tuple[list[tuple[str, str, int]], list[str]]:
    reads: list[tuple[str, str, int]] = []
    bad: list[str] = []
    for name, entries in steps[number].sequences.items():
        for pos, (kind, target) in enumerate(entries):
            label = f"{name}[{pos}]"
            if kind == "live":
                reads.append((label, target, number - 1))
            elif kind == "at":
                slot, at = target
                if at is not None and index.get(at, number) >= number:
                    bad.append(_unknown_at(steps, number, slot, at))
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
        reads = [(name, slot, number - 1) for name, slot in {**step.previous, **step.live}.items()]
        for name, (slot, at) in step.at.items():
            if at is not None and index.get(at, number) >= number:
                found.append(_unknown_at(steps, number, slot, at))
            else:
                reads.append((name, slot, number - 1 if at is None else index[at]))
        seq_reads, seq_bad = _sequence_read_cuts(steps, number, index)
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
    step: int
    horizon: int
    output: str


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


class _MarkGraph:
    """Resolve dependencies and fingerprints without loading results or running steps."""

    def __init__(self, steps: tuple[recipe.Step, ...], library: Library | None) -> None:
        _check_unique_step_ids(steps)
        self.steps, self.library = steps, library
        self.index = {step.id: index for index, step in enumerate(steps)}
        self._invalid: dict[str, str] = {}
        self.algorithms = [resolve_step(step, library, self._invalid) for step in steps]
        if bad := unreadable(steps):
            raise Refused("the recipe does not hold together:\n" + "\n".join(bad))
        self.writers: dict[str, list[int]] = {}
        self._live_sensitive: list[bool] = []
        self._first_live_writer: dict[str, int] = {}
        self._index_writers()
        self._marks: dict[Any, Any] = {}
        self.finals = {slot: read for slot in self.writers if (read := self._final(slot))}
        # Taken before any other step is asked about: asking marks steps no slot rests on.
        self.pending: dict[str, str] = {
            steps[key[1]].id: f"pending, the slot keeps its earlier value: {mark.pending}"
            for key, mark in self._marks.items()
            if key[0] == "step" and mark.pending
        }

    def _index_writers(self) -> None:
        """Track which writers can give different results at different live horizons."""
        for index, step in enumerate(self.steps):
            sensitive = not step.freeze and (
                bool(step.live)
                or any(kind == "live" for entries in step.sequences.values() for kind, _ in entries)
                or any(slot in self._first_live_writer for slot in step.previous.values())
            )
            self._live_sensitive.append(sensitive)
            for slot in step.writes.values():
                self.writers.setdefault(slot, []).append(index)
                if sensitive:
                    self._first_live_writer.setdefault(slot, index)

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
            return Mark(step.kept_fingerprint(), pending="", reads={})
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
        if empty:
            why = f"it reads {empty}, left empty by an earlier pending step; fill that one"
        elif self.algorithms[index] is None:
            name = f"its algorithm {step.algorithm} version {step.version}"
            if step.id in self._invalid:
                why = f"{name} has an invalid signature: {self._invalid[step.id]}"
            elif step.origin == "builtin":
                why = f"{name} is missing from this build. Use a Kata build that includes it"
            elif self.library is not None and step.version in self.library.versions(step.algorithm):
                why = (
                    f"{name} has other content here than the recipe records. "
                    "Use the folder the recipe was made with instead"
                )
            else:
                why = f"{name} has no code here, add a folder that holds it to the Library"
        elif (
            self.library is not None
            and f'"{asset.MARK}"' in text
            and (lacking := self.library.lacking((step.parameters, step.sequences)))
        ):
            why = lacking
        else:
            return ""
        return f"{why}, or give this step's value with freeze({step.id!r}, value)"

    def _final(self, slot: str) -> Read | None:
        last = len(self.steps) - 1
        key = self._slot_key(slot, last, last)
        return None if key is None else self._drive(self._marks, self._visit, key)

    def _required(self, has_result: Callable[[int, str], bool] | None = None) -> Iterator[tuple[tuple[int, int], str]]:
        """Walk dependencies of final slots, stopping at usable results when planning."""
        seen: set[tuple[int, int]] = set()
        todo = list(self.finals.values())
        while todo:
            read = todo.pop()
            if read.step is None or (read.step, read.horizon) in seen:
                continue
            node = read.step, read.horizon
            seen.add(node)
            mark: Mark = self._marks["step", *node]
            if has_result is None or not has_result(read.step, mark.fingerprint):
                yield node, mark.fingerprint
                todo += mark.reads.values()

    @cached_property
    def reachable(self) -> dict[tuple[str, str], tuple[int, int]]:
        """Map each reachable (step ID, fingerprint) to its (index, horizon), in recipe order."""
        return {(self.steps[node[0]].id, fp): node for node, fp in sorted(self._required())}

    def reachable_fingerprints(self) -> set[str]:
        return {fingerprint for _, fingerprint in self.reachable}


def reachable_fingerprints_for_gc(given: recipe.Recipe, library: Library | None) -> set[str] | None:
    """Return None when a root cannot be resolved safely enough to prune the cache."""
    try:
        if library is None:
            steps = tuple(item for item in given.entries if isinstance(item, recipe.Step))
            if len(steps) != len(given.entries) or any(
                step.origin == "library" or (not step.freeze and asset.refs((step.parameters, step.sequences)))
                for step in steps
            ):
                return None
        else:
            steps = expand(given, library)
        graph = _MarkGraph(steps, library)
        if library is None and None in graph.algorithms:
            return None
        return graph.reachable_fingerprints()
    except Refused:
        return None


class Evaluation(_MarkGraph):
    """One list of steps being evaluated. Fingerprints are worked out on demand and remembered; values run on demand."""

    library: Library

    def __init__(
        self,
        steps: tuple[recipe.Step, ...],
        library: Library,
        store: Store,
        shared_arrays: Mapping[str, NDArray[Any]] | None = None,
        shared_by_step: Mapping[str, Kept] | None = None,
    ) -> None:
        super().__init__(steps, library)
        self.store = store
        self.shared_arrays: Mapping[str, NDArray[Any]] = dict(shared_arrays) if shared_arrays else {}
        self.shared_by_step = dict(shared_by_step or {})
        self._kept_cache: dict[str, Entry] = {}
        _check_stored(steps, store, self.shared_arrays, self.shared_by_step)
        self.executed: dict[str, Any] = {}
        self._entries: dict[Any, Any] = {}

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

    def _point_inputs(self, read: Read, mark: Mark, entry: Entry, wanted: set[int]) -> Iterator[tuple[Read, set[int]]]:
        found = self.algorithms[read.step]
        if (
            found
            and not found.point_sources
            and len(mark.reads) == 1
            and read.output in self.steps[read.step].edits(self.index)
        ):
            return
        output = entry.outputs[read.output]
        if not isinstance(output, value.Geometry) or "id" not in output.point:
            return
        ids = output.point["id"]
        rows = np.flatnonzero(np.isin(ids, np.fromiter(wanted, dtype=np.uint64)))
        if not len(rows):
            return
        inputs = {name: self.result((r.step, r.horizon)) for name, r in mark.reads.items()}
        if found and found.point_sources:
            _, arguments = self._prepare_call(read.step, mark, inputs)
            selected = algorithm.PointRows(read.output, zip(rows.tolist(), ids[rows].tolist(), strict=True))
            sources = found.point_sources(arguments, entry.report or {}, selected)
        else:
            surviving = set(ids[rows].tolist())
            sources = dict.fromkeys(inputs, surviving)
        for name, parent in mark.reads.items():
            held = inputs[name].outputs[parent.output]
            if isinstance(held, value.Geometry) and "id" in held.point and (points := sources.get(name)):
                candidates = np.fromiter(points, dtype=np.uint64)
                matched = candidates[np.isin(candidates, held.point["id"])]
                if len(matched):
                    yield parent, set(matched.tolist())

    def _prior_write(self, read: Read, mark: Mark) -> Read | None:
        step = self.steps[read.step]
        if step.freeze:
            return None
        if (name := step.edits(self.index).get(read.output)) is not None:
            return mark.reads[name]
        # A replacement can remove points without reading the value it replaces.
        key = self._slot_key(step.writes[read.output], read.step - 1, read.horizon)
        prior: Read | None = None if key is None else self._drive(self._marks, self._visit, key)
        return prior

    def point_history(self, slot: str, wanted: set[int], *, follow_inputs: bool) -> list[tuple[str, recipe.Step]]:
        """Walk evaluated reads, keeping historical live horizons distinct even for the same step."""
        last = self.finals.get(slot)
        todo = [(last, wanted)] if last else []
        visited: dict[Read, set[int]] = {}
        changed: set[tuple[int, str]] = set()
        while todo:
            read, points = todo.pop()
            seen = visited.setdefault(read, set())
            if not (fresh := points - seen):
                continue
            seen.update(fresh)
            step = self.steps[read.step]
            path = step.writes[read.output]
            node = read.step, read.horizon
            mark: Mark = self._marks["step", *node]
            entry = self.result(node)
            before = None
            if previous := self._prior_write(read, mark):
                before = self.result((previous.step, previous.horizon)).outputs[previous.output]
                # Keep walking the edited slot even for a point removed here.
                todo.append((previous, fresh))
            after = entry.outputs[read.output]
            if before is not after and value.points_differ(before, after, tuple(fresh)):
                changed.add((read.step, path))
            if follow_inputs and mark.reads:
                todo.extend(self._point_inputs(read, mark, entry, fresh))
        return [(path, self.steps[index]) for index, path in sorted(changed)]

    def _kept_entry(self, id: str, sha: str) -> Entry:
        if id not in self.shared_by_step:
            return self.store.kept[sha]
        if sha in self._kept_cache:
            return self._kept_cache[sha]
        ref = self.shared_by_step[id].ref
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

    def _has_result(self, index: int, fingerprint: str) -> bool:
        step = self.steps[index]
        return bool(step.freeze) or self.store.has_cached(fingerprint, step.writes.keys())

    def _lookup_entry(self, index: int, fingerprint: str) -> Entry | None:
        """Resolve a frozen step's kept value or a cached step's entry."""
        step = self.steps[index]
        if step.freeze:
            kept = self._kept_entry(step.id, step.freeze)
            if not step.freeze_names:
                return kept
            outputs = {name: value.rename_slots(held, step.freeze_names) for name, held in kept.outputs.items()}
            return replace(kept, outputs=outputs)
        entry = self.store.cached(fingerprint, step.writes.keys())
        if entry is not None:
            self.store.remember(fingerprint, entry)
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
            out = found.slot_results(found.invoke(**arguments), arguments, step.edits(self.index))
        except Exception as error:
            raise _step_failed(step, error) from error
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

    def plan(self) -> list[str]:
        """The steps needed for final slots, stopping at each usable result."""
        missing = {node[0] for node, _ in self._required(self._has_result)}
        return [self.steps[index].id for index in sorted(missing)]

    def result(self, node: tuple[int | None, int]) -> Entry:
        """What a step gives, by its (index, horizon), running whatever that needs."""
        if node in self._entries:
            return self._entries[node]  # type: ignore[no-any-return]
        return self._drive(dict(self._entries), self._run, node)  # type: ignore[no-any-return]

    def was_computed(self, id: str, fingerprint: str) -> bool:
        return self.store.computed.get(fingerprint) == frozenset(self.steps[self.index[id]].writes)

    def was_cached(self, id: str, fingerprint: str) -> bool:
        index = self.index[id]
        return (
            not self.steps[index].freeze
            and not self.was_computed(id, fingerprint)
            and self._has_result(index, fingerprint)
        )

    def warned(self, id: str, fingerprint: str, *, read_cache: bool = True) -> tuple[str, ...] | None:
        """What a result of a step warned of; None when that is not known here."""
        if id in self.shared_by_step:
            return self.shared_by_step[id].warnings
        index = self.index[id]
        if frozen := self.steps[index].freeze:
            return self.store.kept[frozen].warnings
        key = fingerprint, frozenset(self.steps[index].writes)
        if read_cache and key not in self.store.warnings:
            self._lookup_entry(index, fingerprint)
        return self.store.warnings.get(key)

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

    def written_over(self) -> dict[tuple[str, str], dict[str, list[str]]]:
        """The results, as in `reachable`, that are the final value of none of the slots their step writes.

        Each with the steps that wrote each slot after it. A step with a live read can write over its own earlier
        result.
        """
        final = {
            (self.steps[read.step].id, self._marks["step", read.step, read.horizon].fingerprint)
            for read in self.finals.values()
        }
        found = {}
        for result, (index, _) in self.reachable.items():
            if result not in final:
                found[result] = {
                    slot: [
                        id
                        for writer in self.writers[slot]
                        if writer > index and (id := self.steps[writer].id) not in self.pending
                    ]
                    or [result[0]]
                    for slot in self.steps[index].writes.values()
                }
        return found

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
        return None if read is None else self._output(read)

    def _output(self, read: Read) -> Value:
        return self.result((read.step, read.horizon)).outputs[read.output]

    def _known(self, read: Read) -> Value | None:
        node = read.step, read.horizon
        entry = self._entries.get(node)
        if entry is None:
            with suppress(Refused):
                entry = self._lookup_entry(read.step, self._marks["step", *node].fingerprint)
        return None if entry is None else entry.outputs[read.output]

    def known_values(self) -> dict[str, Value]:
        """The slots whose value is held or cached, so that no step has to run."""
        return {slot: known for slot, read in self.finals.items() if (known := self._known(read)) is not None}

    def prior_values(self, now: Evaluation) -> dict[str, Value | Callable[[], Value]]:
        """Known outputs for a comparison; the ones a step would have to run for wait until their difference is read."""
        prior: dict[str, Value | Callable[[], Value]] = {}
        for slot, read in self.finals.items():
            if (read.step, read.horizon) in self._entries:
                prior[slot] = self._output(read)
            elif slot in now.finals and read.fingerprint == now.finals[slot].fingerprint:
                prior[slot] = now._output(now.finals[slot])
            elif (known := self._known(read)) is not None:
                prior[slot] = known
            else:
                prior[slot] = functools.partial(self._output, read)
        return prior

    def _uncached_dag(
        self,
        working: dict[tuple[int, int], Entry],
    ) -> tuple[dict[tuple[int, int], Mark], dict[tuple[int, int], list[tuple[int, int]]], dict[tuple[int, int], int]]:
        marks: dict[tuple[int, int], Mark] = {}
        deps: dict[tuple[int, int], list[tuple[int, int]]] = {}
        order_rank: dict[tuple[int, int], int] = {}
        for read in self.finals.values():
            root = (read.step, read.horizon)
            if root in working or root in order_rank:
                continue
            stack: list[tuple[tuple[int, int], bool]] = [(root, False)]
            while stack:
                node, expanded = stack.pop()
                if node in working or node in order_rank:
                    continue
                index, horizon = node
                mark: Mark = self._drive(self._marks, self._visit, ("step", index, horizon))
                if not expanded:
                    cached = self._lookup_entry(index, mark.fingerprint)
                    if cached is not None:
                        working[node] = cached
                        continue
                    stack.append((node, True))
                    children = [
                        (r.step, r.horizon)
                        for r in mark.reads.values()
                        if r.step is not None
                        and (r.step, r.horizon) not in working
                        and (r.step, r.horizon) not in order_rank
                    ]
                    stack.extend((child, False) for child in reversed(children))
                else:
                    marks[node] = mark
                    deps[node] = list(
                        dict.fromkeys(
                            (r.step, r.horizon)
                            for r in mark.reads.values()
                            if r.step is not None and (r.step, r.horizon) not in working
                        )
                    )
                    order_rank[node] = len(order_rank)
        return marks, deps, order_rank

    def values(self, *, workers: int | None = None) -> dict[str, Value]:
        final_nodes = {(read.step, read.horizon) for read in self.finals.values()}
        working: dict[tuple[int, int], Entry] = dict(self._entries)
        marks, deps, order_rank = self._uncached_dag(working)
        if marks:
            scheduler = _DagScheduler(
                self,
                marks=marks,
                deps=deps,
                order_rank=order_rank,
                working=working,
                final_nodes=final_nodes,
                pool_limit=_wave_worker_limit(workers),
            )
            executed_records = scheduler.run()
            executed_records.sort(key=lambda item: item[0])
            for _, step_id, report in executed_records:
                self.executed[step_id] = report

        self._entries = {node: working[node] for node in final_nodes if node in working}
        return {slot: self._entries[read.step, read.horizon].outputs[read.output] for slot, read in self.finals.items()}


class _DagScheduler:
    """Dynamic ready-queue DAG runner that frees intermediate entries once their last consumer prepares."""

    def __init__(  # noqa: PLR0913
        self,
        evaluation: Evaluation,
        *,
        marks: Mapping[tuple[int, int], Mark],
        deps: Mapping[tuple[int, int], list[tuple[int, int]]],
        order_rank: Mapping[tuple[int, int], int],
        working: dict[tuple[int, int], Entry],
        final_nodes: set[tuple[int, int]],
        pool_limit: int,
    ) -> None:
        self._ev = evaluation
        self._marks = marks
        self._order_rank = order_rank
        self._working = working
        self._pool_limit = pool_limit
        self._dependents: dict[tuple[int, int], list[tuple[int, int]]] = {node: [] for node in marks}
        self._indegree: dict[tuple[int, int], int] = {}
        self._parents: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
        self._remaining: dict[tuple[int, int], int] = dict.fromkeys(final_nodes, 1)
        for node, mark in marks.items():
            node_parents = tuple(dict.fromkeys((r.step, r.horizon) for r in mark.reads.values() if r.step is not None))
            self._parents[node] = node_parents
            for parent in node_parents:
                self._remaining[parent] = self._remaining.get(parent, 0) + 1
        for node, node_deps in deps.items():
            self._indegree[node] = len(node_deps)
            for parent in node_deps:
                self._dependents[parent].append(node)
        self._ready_parallel: list[tuple[int, tuple[int, int]]] = []
        self._ready_serial: list[tuple[int, tuple[int, int]]] = []
        self._in_flight: dict[Future[tuple[Any, float]], tuple[tuple[int, int], str]] = {}
        self._in_flight_fp: dict[str, list[tuple[int, int]]] = {}
        self._executed: list[tuple[int, str, Any]] = []
        self._errors: dict[tuple[int, int], Failed | Refused] = {}
        self._earliest_err: int | None = None
        for node, deg in self._indegree.items():
            if deg == 0:
                self._enqueue(node)

    def _enqueue(self, node: tuple[int, int]) -> None:
        rank = self._order_rank[node]
        if self._earliest_err is not None and rank >= self._earliest_err:
            return
        found = cast("algorithm.Algorithm", self._ev.algorithms[node[0]])
        heap = (
            self._ready_parallel if (self._pool_limit >= _MIN_PARALLEL_BATCH and found.parallel) else self._ready_serial
        )
        heapq.heappush(heap, (rank, node))

    def _pop_ready(self, heap: list[tuple[int, tuple[int, int]]]) -> tuple[int, int] | None:
        while heap:
            rank, node = heapq.heappop(heap)
            if self._earliest_err is None or rank < self._earliest_err:
                return node
        return None

    def _release_parents(self, node: tuple[int, int]) -> None:
        for parent in self._parents[node]:
            rem = self._remaining[parent] - 1
            self._remaining[parent] = rem
            if rem == 0:
                self._working.pop(parent, None)

    def _complete(self, node: tuple[int, int], entry: Entry) -> None:
        if self._remaining.get(node, 0) > 0:
            self._working[node] = entry
        for child in self._dependents[node]:
            self._indegree[child] -= 1
            if self._indegree[child] == 0:
                self._enqueue(child)

    def _record_error(self, node: tuple[int, int], err: Failed | Refused) -> None:
        self._errors[node] = err
        rank = self._order_rank[node]
        if self._earliest_err is None or rank < self._earliest_err:
            self._earliest_err = rank

    def _prepare(self, node: tuple[int, int]) -> tuple[algorithm.Algorithm, dict[str, Any]] | None:
        mark = self._marks[node]
        fp = mark.fingerprint
        cached = self._ev._lookup_entry(node[0], fp)  # noqa: SLF001
        if cached is not None:
            self._release_parents(node)
            self._complete(node, cached)
            return None
        if fp in self._in_flight_fp:
            self._release_parents(node)
            self._in_flight_fp[fp].append(node)
            return None
        inputs = {name: self._working[r.step, r.horizon] for name, r in mark.reads.items() if r.step is not None}
        prepared = self._ev._prepare_call(node[0], mark, inputs)  # noqa: SLF001
        self._release_parents(node)
        return prepared

    def _store_result(self, node: tuple[int, int], fp: str, result: Any, elapsed_s: float) -> Entry:
        step = self._ev.steps[node[0]]
        output_val, report = result if isinstance(result, tuple) else (result, None)
        outputs = check_outputs(step, output_val)
        entry = self._ev.store.put(fp, Entry(outputs, report), elapsed_s=elapsed_s)
        self._executed.append((self._order_rank[node], step.id, report))
        return entry

    def _harvest(self, done_futures: Iterable[Future[tuple[Any, float]]]) -> None:
        for fut in sorted(
            done_futures,
            key=lambda f: min(self._order_rank[a] for a in self._in_flight_fp[self._in_flight[f][1]]),
        ):
            primary, fp = self._in_flight.pop(fut)
            aliases = self._in_flight_fp.pop(fp)
            earliest = min(aliases, key=self._order_rank.__getitem__)
            try:
                result, elapsed_s = fut.result()
            except (Failed, Refused) as err:
                if earliest != primary and isinstance(err, Failed) and err.__cause__ is not None:
                    err = _step_failed(self._ev.steps[earliest[0]], err.__cause__)
                self._record_error(earliest, err)
                continue
            if self._earliest_err is not None and self._order_rank[earliest] >= self._earliest_err:
                continue
            try:
                entry = self._store_result(earliest, fp, result, elapsed_s)
            except Refused as err:
                self._record_error(earliest, err)
                continue
            for alias in aliases:
                self._complete(alias, entry)

    def _submit_ready_parallel(self, pool: ThreadPoolExecutor | None) -> ThreadPoolExecutor | None:
        while self._ready_parallel and len(self._in_flight) < self._pool_limit:
            solo_parallel = (
                pool is None
                and not self._in_flight
                and not self._ready_serial
                and len(self._ready_parallel) < _MIN_PARALLEL_BATCH
            )
            if solo_parallel:
                break
            node = self._pop_ready(self._ready_parallel)
            if node is None:
                break
            try:
                prepared = self._prepare(node)
            except (Failed, Refused) as err:
                self._record_error(node, err)
                continue
            if prepared is None:
                continue
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=self._pool_limit)
            found, arguments = prepared
            fp = self._marks[node].fingerprint
            self._in_flight_fp[fp] = [node]
            fut = pool.submit(self._ev._invoke, self._ev.steps[node[0]], found, arguments)  # noqa: SLF001
            self._in_flight[fut] = (node, fp)
        return pool

    def _run_inline(self, node: tuple[int, int]) -> None:
        try:
            prepared = self._prepare(node)
        except (Failed, Refused) as err:
            self._record_error(node, err)
            return
        if prepared is None:
            return
        found, arguments = prepared
        try:
            result, elapsed_s = self._ev._invoke(self._ev.steps[node[0]], found, arguments)  # noqa: SLF001
            entry = self._store_result(node, self._marks[node].fingerprint, result, elapsed_s)
        except (Failed, Refused) as err:
            self._record_error(node, err)
            return
        self._complete(node, entry)

    def run(self) -> list[tuple[int, str, Any]]:
        pool: ThreadPoolExecutor | None = None
        try:
            while self._ready_parallel or self._ready_serial or self._in_flight:
                if done_now := [fut for fut in self._in_flight if fut.done()]:
                    self._harvest(done_now)
                pool = self._submit_ready_parallel(pool)
                inline_node = self._pop_ready(self._ready_serial)
                if inline_node is None and pool is None and not self._in_flight:
                    inline_node = self._pop_ready(self._ready_parallel)
                if inline_node is not None:
                    self._run_inline(inline_node)
                    continue
                if self._in_flight:
                    done, _ = wait(self._in_flight, return_when=FIRST_COMPLETED)
                    self._harvest(done)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        if self._errors:
            raise self._errors[min(self._errors, key=self._order_rank.__getitem__)]
        return self._executed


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

    def _entry_targets(self, parent: str, item: _EffectiveEntry, lines: list[str]) -> dict[str, list[str]]:
        inner = item.entry
        path = f"{parent}/{inner.id}"
        lines.extend(
            f"{parent}: parameter {name!r} is overridden by the change revising {key!r} of step {path!r}"
            for name, key in item.explicit_targets
            if item.sources[key] is None
        )
        if isinstance(inner, recipe.Use):
            return self.trace_use(replace(inner, id=path), lines, item.sources)
        if item.action and (blocked := self.blockers(path, allow_self=False)):
            lines.append(_format_shadowed(parent, f"change ({item.action})", path, blocked))
        return {key: [path] for key in item.sources}

    def trace_use(self, use: recipe.Use, lines: list[str], assigned: Collection[str] = ()) -> dict[str, list[str]]:
        """Follow the effective assignments to leaf steps, returning targets to the forwarding use."""
        shared = self.evaluation.library.get(use.recipe, use.version).content
        targets: dict[str, list[str]] = {}
        revisions: dict[str, set[str]] = {}
        for item in _effective_entries(recipe.Recipe.from_json(shared), shared, use):
            leaves = self._entry_targets(use.id, item, lines)
            for key, source in item.sources.items():
                for step in leaves.get(key, ()):
                    if source is None:
                        revisions.setdefault(step, set()).add(key)
                    else:
                        targets.setdefault(source, []).append(step)
        for name, given in use.parameters.items():
            if name in assigned or recipe.same_parameter(given, shared["parameters"][name]["default"]):
                continue
            lines.extend(
                _format_shadowed(use.id, f"parameter {name!r}", target, blocked)
                for target in dict.fromkeys(targets.get(name, ()))
                if (blocked := self.blockers(target, allow_self=True))
            )
        lines.extend(
            _format_shadowed(use.id, f"change revising {', '.join(map(repr, sorted(keys)))}", target, blocked)
            for target, keys in revisions.items()
            if (blocked := self.blockers(target, allow_self=True))
        )
        return targets


def shadowed(given: recipe.Recipe, evaluation: Evaluation) -> list[str]:
    """A line for each use parameter or edit shadowed by a revision or a frozen step."""
    uses = [entry for entry in given.entries if isinstance(entry, recipe.Use)]
    if not uses:
        return []
    frozen = any(step.freeze for step in evaluation.steps)
    can_reach_final, raw_children = _unfrozen_reachability(evaluation) if frozen else (set(), {})
    graph = _ShadowGraph(
        evaluation,
        can_reach_final,
        raw_children,
        {step_id for step_id, _ in evaluation.reachable} if frozen else set(),
    )
    lines: list[str] = []
    for entry in uses:
        graph.trace_use(entry, lines)
    return list(dict.fromkeys(lines))
