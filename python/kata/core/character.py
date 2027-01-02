"""The character an agent holds: a recipe, a store and a Library. Every change gives a new character."""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect
import json
import os
import sys
import sysconfig
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import algorithm, asset, evaluate, events, standard, value
from kata.core import receipt as receipts
from kata.core.error import Failed, Refused, StepWarning
from kata.core.recipe import Recipe, Step, Use, frozen_notes, local_freezes, thaw
from kata.core.store import Entry, Store, make_cache, pack_kept
from kata.core.store import refs as store_refs

if TYPE_CHECKING:
    import types
    from collections.abc import Collection, Iterable, Iterator

    from numpy.typing import NDArray

    from kata.core.algorithm import Algorithm

_PACKAGE = f"{Path(__file__).parents[1]}{os.sep}"
_MAX_SOURCE_FRAMES = 3
_SKIP_MODULES = frozenset(
    {
        "kata",
        "pytest",
        "_pytest",
        "pluggy",
        "doctest",
        "unittest",
        "importlib",
        "runpy",
    }
)


def _is_internal_module(module_name: str) -> bool:
    return module_name.split(".", 1)[0] in _SKIP_MODULES


def _skip_prefixes() -> tuple[str, ...]:
    paths = sysconfig.get_paths()
    candidates = [
        _PACKAGE,
        paths.get("stdlib"),
        paths.get("platstdlib"),
        paths.get("purelib"),
        paths.get("platlib"),
        str(Path(os.__file__).parent),
    ]
    prefixes: list[str] = []
    for raw in candidates:
        if not raw:
            continue
        norm = os.path.normpath(raw)
        prefixes.append(f"{norm}{os.sep}")
        with contextlib.suppress(OSError):
            prefixes.append(f"{Path(norm).resolve()}{os.sep}")
    return tuple(dict.fromkeys(prefixes))


_SKIP_PREFIXES = _skip_prefixes()


@functools.lru_cache(maxsize=512)
def _is_internal_file(filename: str) -> bool:
    if not filename or filename.startswith("<"):
        return True
    norm = os.path.normpath(filename)
    if f"{os.sep}site-packages{os.sep}" in norm or f"{os.sep}dist-packages{os.sep}" in norm:
        return True
    if any(f"{norm}{os.sep}".startswith(prefix) for prefix in _SKIP_PREFIXES):
        return True
    try:
        resolved = f"{Path(norm).resolve()}{os.sep}"
    except OSError:
        return False
    return any(resolved.startswith(prefix) for prefix in _SKIP_PREFIXES)


@functools.lru_cache(maxsize=512)
def _format_file(filename: str, cwd: str) -> str:
    path = Path(filename)
    if cwd:
        cwd_path = Path(cwd)
        abs_path = path if path.is_absolute() else cwd_path / path
        with contextlib.suppress(ValueError):
            return Path(os.path.normpath(str(abs_path))).relative_to(cwd_path).as_posix()
        with contextlib.suppress(OSError, ValueError):
            return path.resolve().relative_to(cwd_path.resolve()).as_posix()
    return path.name


def _capture_source() -> tuple[str, ...]:
    try:
        cwd = str(Path.cwd())
    except OSError:
        cwd = ""
    frames: list[str] = []
    frame: types.FrameType | None = sys._getframe(1)  # noqa: SLF001
    while frame is not None and len(frames) < _MAX_SOURCE_FRAMES:
        filename = frame.f_code.co_filename
        module_name = str(frame.f_globals.get("__name__", ""))
        if not _is_internal_module(module_name) and not _is_internal_file(filename):
            frames.append(f"{_format_file(filename, cwd)}:{frame.f_lineno}")
        frame = frame.f_back
    return tuple(frames)


type StepSpec = (
    Step
    | tuple[Algorithm | asset.Asset, str | Mapping[str, str]]
    | tuple[Algorithm | asset.Asset, str | Mapping[str, str], Mapping[str, Any]]
    | tuple[asset.Asset, Mapping[str, Any]]
)


@dataclass(frozen=True)
class At:
    """Read a slot as an earlier step left it, untouched by later changes: after `step`, or just before the reader.

    Use `At(slot, prev_step)` rather than `Live(slot)` when overwriting a slot from an earlier step.
    """

    slot: str
    step: str | None = None


@dataclass(frozen=True)
class Live:
    """Keep an input up to date with a slot: the step that reads it runs again whenever the slot changes."""

    slot: str


def _dot_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "\\r").replace("\n", "\\n")


def _dot_node(step: Step, *, is_pending: bool) -> str:
    tags: list[str] = []
    if step.freeze:
        tags.append("[frozen]")
    if is_pending:
        tags.append("[pending]")
    writes = ", ".join(sorted(step.writes.values()))
    parts = [_dot_escape(step.id), _dot_escape(f"{step.algorithm}@{step.version}")]
    if writes:
        parts.append(_dot_escape(writes))
    if step.source:
        parts.append(_dot_escape(step.source[0]))
    if tags:
        parts.append(" ".join(tags))
    node_label = "\\n".join(parts)
    attrs = [f'label="{node_label}"']
    if is_pending:
        attrs.append('style="filled,dashed",fillcolor="#fee2e2",color="#b91c1c"')
    elif step.freeze:
        attrs.append('style="filled,dashed",fillcolor="#e0f2fe",color="#0369a1"')
    return f'  "{_dot_escape(step.id)}" [{", ".join(attrs)}];'


def _dot_edge(step: Step, input_name: str, producer: str) -> str:
    if input_name in step.live:
        edge_label = f"{input_name} (live)"
        edge_attrs = [f'label="{_dot_escape(edge_label)}"', 'style=bold,color="#1d4ed8"']
    elif input_name in step.at:
        edge_label = f"{input_name} (at)"
        edge_attrs = [f'label="{_dot_escape(edge_label)}"', "style=dashed"]
    elif "[" in input_name and input_name.endswith("]"):
        seq_name, _, tail = input_name[:-1].partition("[")
        entries = step.sequences.get(seq_name, ())
        kind = entries[int(tail)][0] if tail.isdigit() and int(tail) < len(entries) else "at"
        if kind == "live":
            edge_label = f"{input_name} (live)"
            edge_attrs = [f'label="{_dot_escape(edge_label)}"', 'style=bold,color="#1d4ed8"']
        else:
            edge_label = f"{input_name} (at)"
            edge_attrs = [f'label="{_dot_escape(edge_label)}"', "style=dashed"]
    else:
        edge_label = step.previous.get(input_name, input_name)
        edge_attrs = [f'label="{_dot_escape(edge_label)}"']
    return f'  "{_dot_escape(producer)}" -> "{_dot_escape(step.id)}" [{", ".join(edge_attrs)}];'


def _validate_argument(found: Algorithm, name: str, given: Any) -> None:
    if not found.accepts_keyword(name):
        valid = found.valid_keywords()
        message = f"algorithm {found.id!r} has no parameter {name!r}; valid parameters: {valid}"
        raise Refused(message)
    try:
        found.check_argument(name, given)
    except (TypeError, ValueError) as error:
        raise Refused(str(error)) from error


def _record_sequence_input(
    found: Algorithm,
    name: str,
    given: list[Any] | tuple[Any, ...],
    *,
    default_live: bool,
) -> tuple[tuple[str, Any], ...]:
    recorded: list[tuple[str, Any]] = []
    for idx, item in enumerate(given):
        if isinstance(item, Live):
            recorded.append(("live", item.slot))
        elif isinstance(item, At):
            recorded.append(("at", (item.slot, item.step)))
        elif isinstance(item, str):
            recorded.append(("live", item) if default_live else ("at", (item, None)))
        elif isinstance(item, asset.Asset):
            recorded.append(("asset", item.ref))
        else:
            message = (
                f"input {name!r}[{idx}] of {found.id!r} takes a slot path, At, Live or Asset, not {type(item).__name__}"
            )
            raise Refused(message)
    return tuple(recorded)


def _record_direct_input(
    found: Algorithm,
    fields: dict[str, dict[str, Any]],
    name: str,
    given: Any,
    *,
    written_slots: Collection[str] = (),
) -> None:
    if found.takes_direct(name) is None and found.takes_sequence(name) is not None:
        message = f"input {name!r} of {found.id!r} expects a sequence of slot reads (e.g. [At(...)])"
        raise Refused(message)
    taken = found.takes(name)
    default_live = taken is not None and taken[1]
    if isinstance(given, Live):
        fields["live"][name] = given.slot
    elif isinstance(given, At):
        fields["at"][name] = (given.slot, given.step)
    elif isinstance(given, str):
        if default_live:
            fields["live"][name] = given
        elif given in written_slots:
            fields["previous"][name] = given
        else:
            fields["at"][name] = (given, None)
    else:
        message = f"input {name!r} of {found.id!r} takes a slot path, At, Live or Asset, not {type(given).__name__}"
        raise Refused(message)


def _is_hybrid_parameter(found: Algorithm, name: str, given: Any) -> bool:
    if (
        given is None
        or isinstance(given, (str, At, Live, asset.Asset, *value.KINDS.values()))
        or not found.accepts_parameter(name)
    ):
        return False
    if isinstance(given, (list, tuple)) and found.takes_sequence(name) is not None:
        return not all(isinstance(item, (str, At, Live, asset.Asset)) for item in given)
    return True


def _record_input(
    found: Algorithm,
    fields: dict[str, dict[str, Any]],
    name: str,
    given: Any,
    *,
    written_slots: Collection[str] = (),
) -> None:
    if given is None:
        if not found.allows_none(name):
            message = f"input {name!r} of {found.id!r} is required and cannot be None"
            raise Refused(message)
        parameter = found.signature.parameters.get(name)
        if parameter is None or parameter.default is not None:
            fields["parameters"][name] = None
        return
    if isinstance(given, (list, tuple)):
        if found.takes_sequence(name) is None:
            message = f"input {name!r} of {found.id!r} takes a slot path, At, Live or Asset, not {type(given).__name__}"
            raise Refused(message)
        taken = found.takes(name)
        default_live = taken is not None and taken[1]
        fields["sequences"][name] = _record_sequence_input(found, name, given, default_live=default_live)
        return
    _record_direct_input(found, fields, name, given, written_slots=written_slots)


def _mapping_reads(found: Algorithm, fields: dict[str, dict[str, Any]], arguments: Mapping[str, Any], name: str) -> Any:
    """Name each keyed read like a sequence read. Only literal entries go into the parameters."""
    given = arguments[name]
    if not isinstance(given, Mapping) or name not in found.mapping_inputs:
        return given
    plain = {}
    for key, item in given.items():
        if not isinstance(key, str) or not isinstance(item, At | Live):
            plain[key] = item
            continue
        label = f"{name}[{key}]"
        if label in arguments:
            message = f"input {label!r} conflicts with a read in {name!r}"
            raise Refused(message)
        if isinstance(item, At):
            fields["at"][label] = (item.slot, item.step)
        else:
            fields["live"][label] = item.slot
    return plain


def _loaded(found: asset.Asset) -> Algorithm:
    if found.kind == "algorithm" and found.form == "code":
        return algorithm.from_asset(found)
    how = "append it with Character.use" if found.form == "recipe" else "put it in a slot with source.load(value=asset)"
    message = f"asset {found.id!r} is a {found.kind}, not an algorithm; {how}"
    raise Refused(message)


def _validate_note(note: Any) -> None:
    if note is None:
        return
    try:
        json.dumps(thaw(note), allow_nan=False)
    except (TypeError, ValueError) as err:
        message = f"The note must be JSON-serializable with finite numbers: {err}"
        raise Refused(message) from err


def _has_slot_read(given: Any) -> bool:
    stack = [given]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if isinstance(item, (At, Live)):
            return True
        if isinstance(item, Mapping):
            obj_id = id(item)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            obj_id = id(item)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            stack.extend(item)
    return False


def _prepare_parameter(given: Any, label: str, *, reads: bool = False) -> Any:
    """What a recipe stores of a parameter. `reads` says that the entries of this mapping may also be slot reads."""
    if isinstance(given, asset.Asset):
        return given.ref
    if isinstance(given, (At, Live, *value.KINDS.values())):
        kind = type(given).__name__
        if reads:
            message = (
                f"{label} takes At, Live or Asset, not {kind}: a recipe names the slot that holds a value, "
                "as kata.Live('slot')"
            )
        else:
            message = f"{label} is kept in the recipe as plain data or an Asset, and cannot be {kind}"
        raise Refused(message)
    if isinstance(given, Mapping):
        out: dict[str, Any] = {}
        for key, item in given.items():
            if not isinstance(key, str):
                message = f"step parameter mapping keys must be str, got {type(key).__name__} ({key!r})"
                raise Refused(message)
            out[key] = _prepare_parameter(item, f"{label}[{key!r}]", reads=reads and not isinstance(item, Mapping))
        return out
    if isinstance(given, (list, tuple)):
        return [_prepare_parameter(item, f"{label}[{index}]") for index, item in enumerate(given)]
    return given


def tell(what: str, news: Iterable[str]) -> None:
    """Warn the caller outside Kata of what a change or an opened file newly warns of."""
    if not news:
        return
    frame = sys._getframe()  # noqa: SLF001
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        frame = frame.f_back
    message = "\n  ".join([f"{what}; Character.warnings and Character.earlier_warnings list all there are", *news])
    # Every change is news. `warnings.warn` would show the same words from the same line only once.
    warnings.warn_explicit(
        message, StepWarning, frame.f_code.co_filename, frame.f_lineno, frame.f_globals.get("__name__") or ""
    )


def _holding(entries: Iterable[Step | Use], id: str) -> Use | None:
    """The use that the step `id` is inside of, by the ID in front of it."""
    return next((entry for entry in entries if isinstance(entry, Use) and id.startswith(f"{entry.id}/")), None)


@dataclass(frozen=True, eq=False, init=False)
class Character:
    """Start and edit a character: a recipe of steps that you add to, change or undo. Each edit gives a new Character.

    Immutable character holding a recipe, store, Library and receipt; every edit returns a new Character.

    `receipt` reports the change that made it; an earlier character is still whole, so undo is keeping the old one
    and a branch is two variables. `cache` configures persistent disk caching (`"auto"`, a folder path, or `False`/
    `None` for in-memory LRU only).
    """

    library: asset.Library
    recipe: Recipe
    store: Store
    receipt: receipts.Receipt
    upto: str | None = None

    def __init__(  # noqa: PLR0913
        self,
        library: asset.Library,
        recipe: Recipe | None = None,
        store: Store | None = None,
        receipt: receipts.Receipt | None = None,
        upto: str | None = None,
        *,
        cache: str | Path | bool | None = "auto",
    ) -> None:
        if store is not None and cache != "auto":
            message = "pass either store or cache to Character, not both"
            raise Refused(message)
        object.__setattr__(self, "library", library)
        object.__setattr__(
            self,
            "recipe",
            Recipe(standard.ATTRIBUTES_VERSION, standard.PROTOCOL_VERSION) if recipe is None else recipe,
        )
        object.__setattr__(self, "store", Store(cache=make_cache(cache)) if store is None else store)
        object.__setattr__(self, "receipt", receipts.Receipt() if receipt is None else receipt)
        object.__setattr__(self, "upto", upto)

    @cached_property
    def _expanded(self) -> tuple[tuple[Step, ...], dict[str, NDArray[Any]], dict[str, evaluate.Kept]]:
        steps, arrays, kept = evaluate.expand_with_store(self.recipe, self.library)
        if self.upto is not None:
            steps = steps[: next(index for index, step in enumerate(steps) if step.id == self.upto) + 1]
        return steps, arrays, kept

    @cached_property
    def steps(self) -> tuple[Step, ...]:
        """List everything that was done to build a character: all steps in order, with shared recipes expanded."""
        return self._expanded[0]

    @cached_property
    def _evaluation(self) -> evaluate.Evaluation:
        steps, arrays, kept = self._expanded
        local = local_freezes(self.recipe.entries)
        shared = {step.id: kept[step.freeze] for step in steps if step.freeze and step.id not in local}
        return evaluate.Evaluation(steps, self.library, self.store, shared_arrays=arrays, shared_by_step=shared)

    @cached_property
    def values(self) -> Mapping[str, value.Value]:
        """Get all meshes and other results of a character: every slot and its value."""
        computed = MappingProxyType(self._evaluation.values())
        events.emit("values.computed", {"character": self})
        return computed

    def __getitem__(self, slot: str) -> value.Value:
        return self.values[slot]

    @property
    def sources(self) -> dict[str, tuple[str, ...]]:
        """Tell which line of your script made each step (`step id -> (file:line, ...)`), where recorded."""
        return {step.id: step.source for step in self.steps if step.source}

    @property
    def pending(self) -> list[str]:
        """Tell which steps could not run and were skipped: code or an asset is missing here, and no value was given.

        The Library and the recipe alone decide it. `warnings` says what each one lacks.
        """
        return list(self._evaluation.pending)

    def _require_editable(self, op: str) -> None:
        if self.upto is not None:
            message = (
                f"Character.at({self.upto!r}) is a read-only time slice inside a Use (cannot perform {op!r}); "
                "branch at a top-level step with .at(<step>) or edit the Use's changes"
            )
            raise Refused(message)

    def _step(self, id: str) -> Step:
        """A step by its ID, `use id/step id` for one inside a use."""
        if (found := next((step for step in self.steps if step.id == id), None)) is None:
            inside = [step.id for step in self.steps if step.id.startswith(f"{id}/")]
            message = f"{id!r} is a use; name a step inside it: {inside}"
            if not inside:
                message = f"no step {id!r} in the recipe; steps are {[step.id for step in self.steps]}"
            raise Refused(message)
        return found

    def at(self, step: str) -> Character:
        """Go back to an earlier state: the character as it was after `step`.

        For a top-level `Step`, returns a branched character whose recipe is truncated at `step` so later edits and
        `kata.save` build from that point. For an expanded step inside a `Use`, returns a read-only time slice.
        """
        self._step(step)
        if any(isinstance(item, Step) and item.id == step for item in self.recipe.entries):
            return replace(self, recipe=self.recipe.truncate(step), upto=None, receipt=receipts.Receipt())
        return replace(self, upto=step, receipt=receipts.Receipt())

    def changed(self, changed: Recipe, *, op: str = "changed", **summary: Any) -> Character:
        """Apply a whole edited recipe to a character, with a receipt of the difference; raises if it cannot build."""
        known = {id(entry) for entry in self.recipe.entries}
        entries = tuple(
            entry if id(entry) in known else replace(entry, parameters=self._stored(entry.parameters))
            for entry in changed.entries
        )
        return self._commit(replace(changed, entries=entries), op=op, summary=summary)

    def _stored(self, held: Any) -> Any:
        """Parameters of a recipe put together by hand: its arrays and assets as a recipe holds them."""
        if isinstance(held, Mapping):
            return {name: self._stored(item) for name, item in held.items()}
        if isinstance(held, (list, tuple)):
            return [self._stored(item) for item in held]
        return self._parameter(held)

    def _tell_shadowed(self, result: Character) -> None:
        after = evaluate.shadowed(result.recipe, result._evaluation)
        if not after:
            return
        before = set(evaluate.shadowed(self.recipe, self._evaluation))
        before_uses = {entry.id: entry for entry in self.recipe.entries if isinstance(entry, Use)}
        after_uses = {entry.id: entry for entry in result.recipe.entries if isinstance(entry, Use)}
        news: list[str] = []
        for line in after:
            if line not in before:
                news.append(line)
                continue
            use_id, _, rest = line.partition(": ")
            old_use, new_use = before_uses.get(use_id), after_uses.get(use_id)
            if old_use is None or new_use is None:
                continue
            if any(
                rest.startswith(f"parameter {name!r} ") and val != old_use.parameters.get(name)
                for name, val in new_use.parameters.items()
            ) or (rest.startswith("change ") and new_use.changes != old_use.changes):
                news.append(line)
        if not news:
            return
        use_sources = {entry.id: entry.source for entry in after_uses.values() if entry.source}
        tell("a use edit is shadowed", receipts.outline_warnings(news, use_sources))

    def _commit(
        self,
        changed: Recipe,
        *,
        store: Store | None = None,
        op: str = "changed",
        summary: Mapping[str, Any] | None = None,
    ) -> Character:
        self._require_editable(op)
        if not events.has_listeners():
            result = self._evaluate(changed, store=store)
        else:
            token = object()
            events.emit("change.started", {"token": token, "op": op, "args": dict(summary or {}), "before": self})
            try:
                result = self._evaluate(changed, store=store)
            except BaseException as error:
                events.emit("change.ended", {"token": token, "error": error})
                raise
            events.emit("change.ended", {"token": token, "after": result})
        tell("a change brought step warnings", result.receipt.news())
        self._tell_shadowed(result)
        return result

    def _receipt_since(self, before: Character, ran: Mapping[str, Any], *, cached: int = 0) -> receipts.Receipt:
        was, now = before._evaluation, self._evaluation
        moved = {step for step, _ in was.reachable.keys() ^ now.reachable.keys()}
        told = {*moved, *was.pending, *now.pending}
        sources = {**before.sources, **self.sources}
        after = self.values
        return receipts.compare(
            was.prior_values(now),
            after,
            recomputed=tuple(ran),
            pending=tuple(now.pending),
            reports={step: value.public_report(thaw(report)) for step, report in ran.items() if report is not None},
            warnings=(was.warnings(told), now.warnings(told)),
            moved=moved,
            cached=cached,
            sources=sources,
        )

    def _evaluate(self, changed: Recipe, *, store: Store | None = None) -> Character:
        made = replace(self, recipe=changed, store=self.store if store is None else store, upto=None)
        _ = made.values
        object.__setattr__(made, "receipt", made._receipt_since(self, dict(made._evaluation.executed)))  # noqa: SLF001
        return made

    def plan(self, changed: Recipe) -> list[str]:
        """Tell which steps would rerun if you change something, before you wait for it: those of another recipe."""
        return replace(self, recipe=changed, upto=None)._evaluation.plan()  # noqa: SLF001

    def _id(self, wanted: str, *, taken: set[str] | None = None) -> str:
        used = {item.id for item in self.recipe.entries} if taken is None else taken
        names = (wanted, *(f"{wanted}.{count}" for count in range(2, len(used) + 3)))
        return next(name for name in names if name not in used)

    def _parameter(self, given: Any, label: str = "a parameter", *, reads: bool = False) -> Any:
        try:
            return self.store.intern(_prepare_parameter(given, label, reads=reads))
        except RecursionError as error:
            message = "step parameters must not be cyclic or too deeply nested"
            raise Refused(message) from error

    def _reads(
        self,
        found: Algorithm,
        writes: Mapping[str, str],
        arguments: Mapping[str, Any],
        *,
        step: str,
        written: set[str] | None = None,
    ) -> dict[str, Any]:
        """The fields of a step that say what it reads, from arguments given by parameter name."""
        fields: dict[str, dict[str, Any]] = {
            "parameters": {},
            "previous": {},
            "at": {},
            "live": {},
            "sequences": {},
        }
        parameters = found.signature.parameters
        for name, given in arguments.items():
            _validate_argument(found, name, given)
            taken = found.takes(name)
            if taken is None or _is_hybrid_parameter(found, name, given):
                label = f"step {step!r}: {found.id!r} input {name}"
                plain = _mapping_reads(found, fields, arguments, name)
                fields["parameters"][name] = self._parameter(plain, label, reads=name in found.mapping_inputs)
            elif isinstance(given, asset.Asset):
                if found.takes_direct(name) is None and found.takes_sequence(name) is not None:
                    message = f"input {name!r} of {found.id!r} expects a sequence of slot reads or Assets"
                    raise Refused(message)
                fields["parameters"][name] = self._parameter(given)
            else:
                _record_input(found, fields, name, given, written_slots=writes.values())
        available = {slot for step in self.steps for slot in step.writes.values()} if written is None else written
        required = [
            name
            for name in found.inputs
            if parameters[name].kind is not parameters[name].VAR_KEYWORD
            and parameters[name].default is inspect.Parameter.empty
        ]
        omitted = [name for name in required if name not in arguments]
        if len(writes) == 1 and len(omitted) > 1:
            message = f"{found.id!r} has several required inputs left out ({omitted}); name each one explicitly"
            raise Refused(message)
        for name in omitted:
            if found.takes_direct(name) is None and found.takes_sequence(name) is not None:
                message = f"{found.id!r} requires sequence input {name!r}; pass it explicitly"
                raise Refused(message)
            slot = next(iter(writes.values())) if len(writes) == 1 else writes.get(name)
            if slot is None:
                message = f"{found.id!r} requires input {name!r}; pass it explicitly"
                raise Refused(message)
            if slot not in available:
                message = (
                    f"{found.id!r} requires input {name!r}; "
                    f"pass it explicitly or write slot {slot!r} in an earlier step"
                )
                raise Refused(message)
            fields["previous"][name] = slot
        return fields

    def _make_step(  # noqa: PLR0913
        self,
        found: Algorithm | asset.Asset,
        writes: str | Mapping[str, str],
        *,
        id: str | None = None,
        note: Any = None,
        source: tuple[str, ...] = (),
        arguments: Mapping[str, Any],
        taken: set[str] | None = None,
        written: set[str] | None = None,
    ) -> Step:
        if isinstance(found, asset.Asset):
            found = _loaded(found)
        if not isinstance(found, algorithm.Algorithm):
            message = (
                f"step expects an Algorithm, got {type(found).__name__} ({found!r}); "
                "pass the imported Algorithm object (inspect via kata.spec(search=...))"
            )
            raise Refused(message)
        _validate_note(note)
        mapped = {"value": writes} if isinstance(writes, str) else dict(writes)
        step = self._id(id or found.id, taken=taken)
        return Step(
            step,
            found.id,
            found.version,
            found.sha256,
            mapped,
            origin=found.origin,
            note=note,
            source=source,
            **self._reads(found, mapped, arguments, step=step, written=written),
        )

    def _spec_to_step(
        self,
        item: StepSpec,
        *,
        taken: set[str],
        written: set[str],
        source: tuple[str, ...],
    ) -> Step:
        if isinstance(item, Step):
            return item
        if isinstance(item, tuple):
            match item:
                case (found, writes):
                    raw_args: Any = {}
                case (found, writes, raw_args):
                    pass
                case _:
                    message = (
                        "apply_steps expects Step items or (algorithm, writes[, arguments]) tuples, "
                        f"got tuple of length {len(item)}"
                    )
                    raise Refused(message)
        else:
            message = (
                f"apply_steps expects Step items or (algorithm, writes[, arguments]) tuples, got {type(item).__name__}"
            )
            raise Refused(message)
        if not isinstance(raw_args, Mapping):
            message = f"apply_steps tuple arguments must be a mapping, got {type(raw_args).__name__}"
            raise Refused(message)
        args = dict(raw_args)
        step_id = args.pop("id", None)
        if step_id is not None and not isinstance(step_id, str):
            message = f"step id must be a str or None, got {type(step_id).__name__}"
            raise Refused(message)
        note = args.pop("note", None)
        return self._make_step(
            found,
            writes,
            id=step_id,
            note=note,
            source=source,
            arguments=args,
            taken=taken,
            written=written,
        )

    def step(
        self,
        found: Algorithm | asset.Asset,
        writes: str | Mapping[str, str],
        *,
        id: str | None = None,
        note: Any = None,
        **arguments: Any,
    ) -> Step:
        """Create a step without running it, for `apply_steps` or `insert`, from an algorithm or `library.get(id)`.

        `writes` is a slot, or a mapping of output name to slot. Each argument goes by the algorithm's parameter
        name. A data input takes a slot path, `At`, `Live` or an asset; a bare path reads live where the
        algorithm says so, as an in-place (`previous`) edit preserving upstream live updates when it names a slot
        written by this step, and otherwise as the slot is just before the step (pass `At(slot)` explicitly to pin
        the live horizon). A required data input left out reads the written slot as it was before the step. An
        optional one keeps its default. For a mapping parameter with `value_types` in its spec, use `At` or `Live`
        for individual entries alongside literal values. The algorithm receives these entries in key order,
        independent of the read mode.
        """
        return self._make_step(found, writes, id=id, note=note, source=_capture_source(), arguments=arguments)

    def apply(
        self,
        found: Algorithm | asset.Asset,
        writes: str | Mapping[str, str],
        *,
        id: str | None = None,
        note: Any = None,
        **arguments: Any,
    ) -> Character:
        """Run a tool on a character: add a step that calls `found`, and get the changed character with a receipt.

        `found` is a built-in algorithm, one from `kata.algorithm.publish`, or its asset from `library.get(id)`.

        `writes` is a slot path or `{output_name: slot}` mapping. Each keyword argument matches a parameter of
        `found`: a data input takes a slot path, `At(slot, step)`, `Live(slot)`, or an `Asset` (a bare path reads
        live when the algorithm declares it live, as an in-place `previous` edit preserving upstream live updates
        when it names a written slot, and otherwise as the slot was just before this step; pass `At(slot)` to pin
        the live horizon). An omitted required data input reads the written slot as it was just before this step;
        pass `At(slot, prev_step)` to overwrite a slot from a specific earlier step. Mapping parameters with
        `value_types` in their spec accept individual `At` and `Live` entries alongside JSON values (see also
        `Character.step`).
        """
        self._require_editable("apply")
        made = self.step(found, writes, id=id, note=note, **arguments)
        return self.changed(
            self.recipe.append(made),
            op="apply",
            algorithm=made.algorithm,
            writes=writes,
        )

    def apply_steps(self, steps: Iterable[StepSpec]) -> Character:
        """Run several operations in one go: add many steps or presets with a single evaluation and receipt.

        Each item is a `Step` (from `step()`) or an `(algorithm, writes[, arguments])` tuple where `arguments` is
        a mapping of `id`, `note` and algorithm inputs or parameters. A shared recipe goes in as `(asset, arguments)`,
        with what `use` takes, as `(library.get("rig.on_head"), {"id": "hat", "outer": {"part": "hat"}})`.
        In-flight step IDs and written slots are tracked across the batch so later items infer implicit `previous`
        reads and distinct IDs without intermediate evaluations.

        >>> import tempfile
        >>> from kata import Character, Geometry, Library
        >>> from kata.algorithms.source import load
        >>> with tempfile.TemporaryDirectory() as root:
        ...     lib = Library(root)
        ...     tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
        ...     mesh = lib.add("tri", tri, kind="geometry", source="test", author="test", license="MIT")
        ...     c = Character(lib).apply_steps([(load, "a", {"value": mesh}), (load, "b", {"value": mesh})])
        ...     [step.id for step in c.steps]
        ['load', 'load.2']
        """
        self._require_editable("apply_steps")
        batch_source = _capture_source()
        taken = {item.id for item in self.recipe.entries}
        written = {slot for step in self.steps for slot in step.writes.values()}
        built: list[Step | Use] = []
        for item in steps:
            entry: Step | Use
            match item:
                case (asset.Asset(form="recipe") as shared, Mapping() as given):
                    given = dict(given)
                    entry_id = self._id(given.pop("id", shared.id), taken=taken)
                    entry = self._make_use(shared, entry_id, given, source=batch_source)
                    inside = evaluate.expand(replace(self.recipe, entries=(entry,)), self.library)
                    written.update(slot for step in inside for slot in step.writes.values())
                case _:
                    entry = self._spec_to_step(item, taken=taken, written=written, source=batch_source)
                    written.update(entry.writes.values())
            taken.add(entry.id)
            built.append(entry)
        made = self.changed(self.recipe.extend(built), op="apply_steps", count=len(built))
        for entry in built:
            if isinstance(entry, Use):
                self._tell_use_overwrites(made, entry)
        return made

    def use(
        self,
        shared: asset.Asset,
        *,
        id: str | None = None,
        prefix: str = "",
        outer: Mapping[str, str] | None = None,
        **parameters: Any,
    ) -> Character:
        """Reuse a preset: append a use of a shared recipe from the Library.

        `shared` is a recipe asset, as from `library.get("ear")`, and `parameters` are those that it declares. `prefix`
        goes before the names of its own slots, and `outer` maps the slots it shares with the character to slots here.

        The character stays with the version it was given. Once the Library has a newer one,
        `c.replace(id, library.get("ear"))` takes it over, for each character that uses it. That keeps `prefix`, `outer`
        and `changes`; give `parameters` again.
        """
        self._require_editable("use")
        if shared.form != "recipe":
            message = f"asset {shared.id} version {shared.version} has form {shared.form!r}, not 'recipe'"
            raise Refused(message)
        item = Use(
            self._id(id or shared.id),
            shared.id,
            shared.version,
            shared.sha256,
            self._parameter(parameters),
            prefix,
            dict(outer or {}),
            source=_capture_source(),
        )
        made = self.changed(self.recipe.append(item), op="use", id=item.id)
        lines = evaluate.overwrites(made.recipe, self.library)
        use_sources = {item.id: item.source} if item.source else {}
        tell(
            "a use writes over earlier work",
            receipts.outline_warnings([line for line in lines if line.startswith(f"{item.id}: ")], use_sources),
        )
        return made

    def _bundle_arrays(self, id: str, content: Mapping[str, Any]) -> dict[str, NDArray[Any]]:
        targets = [
            *(entry.get("parameters", {}) for entry in content["entries"]),
            *(entry.get("changes", ()) for entry in content["entries"]),
            content["parameters"],
        ]
        digests = store_refs(targets)
        if not digests:
            return {}
        fallback = self._expanded[1] if any(sha not in self.store.arrays for sha in digests) else {}
        if missing := [sha for sha in digests if sha not in self.store.arrays and sha not in fallback]:
            message = f"shared recipe {id!r} references store array(s) not in the store: {missing}"
            raise Refused(message)
        return {sha: self.store.arrays[sha] if sha in self.store.arrays else fallback[sha] for sha in digests}

    def _prepare_kept(
        self,
        target: Recipe,
        expanded: tuple[Step, ...],
        inherited_kept: Mapping[str, evaluate.Kept],
    ) -> tuple[dict[str, evaluate.Kept], list[tuple[str, value.Data, list[str]]]]:
        local = local_freezes(target.entries)
        active = {step.freeze for step in expanded if step.freeze}
        reused = {sha: item for sha, item in inherited_kept.items() if sha in active}
        # A supplied recipe can contain the expanded steps of a use without the use itself.
        if target is not self.recipe:
            for item in target.entries:
                if isinstance(item, Step) and item.freeze and item.freeze not in self.store.kept:
                    shared = self._evaluation.shared_by_step.get(item.id)
                    if shared is not None and self._step(item.id).freeze == item.freeze:
                        reused[item.freeze] = shared
                        del local[item.id]
        entries = evaluate.checked_kept((step for step in expanded if step.id in local), self.store)
        publish = [(sha, pack_kept(entry), list(entry.warnings)) for sha, entry in entries.items() if sha not in reused]
        return reused, publish

    def _publish_kept(
        self,
        reused_kept: Mapping[str, evaluate.Kept],
        to_publish_kept: list[tuple[str, value.Data, list[str]]],
        about: Mapping[str, Any],
    ) -> dict[str, evaluate.Kept]:
        kept_refs = dict(reused_kept)
        kept_about = {key: item for key, item in about.items() if key not in {"uses", "extra"}}
        for sha, packed, kept_warnings in to_publish_kept:
            kept_asset = self.library.add(
                evaluate.kept_id(sha),
                packed,
                kind="kept",
                extra={"warnings": kept_warnings},
                **kept_about,
            )
            kept_refs[sha] = evaluate.kept_asset(self.library, sha, kept_asset.ref)
        return dict(sorted(kept_refs.items()))

    def share(
        self,
        id: str,
        recipe: Recipe | None = None,
        *,
        outer: Mapping[str, Mapping[str, Any]] | None = None,
        parameters: Mapping[str, Mapping[str, Any]] | None = None,
        include_frozen: bool = False,
        **about: Any,
    ) -> asset.Asset:
        """Save the steps of a character as a preset for other characters: a shared recipe in the Library.

        `outer` declares the slots it reads or writes outside itself, each {"default": path, "doc": text} with
        both optional; `parameters` declares its parameters, each {"default": value, "targets": [[step id,
        parameter name], ...], "doc": text}. `about` is the asset's source, author and license. Refused, naming
        each step and slot, when a step reads a slot that neither an earlier step inside nor an outer slot gives,
        or when active frozen steps exist unless `include_frozen=True` is passed to publish them as content-addressed
        `kept/<sha>` companion assets.
        """
        self._require_editable("share")
        if not isinstance(include_frozen, bool):
            message = f"include_frozen must be a bool, got {type(include_frozen).__name__}"
            raise Refused(message)
        target = self.recipe if recipe is None else recipe
        declared = self._parameter(parameters) if parameters else {}
        content = target.to_json(include_source=False) | {
            "outer": outer or {},
            "parameters": declared,
        }
        expanded, _, inherited_kept = evaluate.inside_with_store(content, self.library)
        reused_kept: dict[str, evaluate.Kept] = {}
        to_publish_kept: list[tuple[str, value.Data, list[str]]] = []
        frozen = frozen_notes(expanded)
        if frozen or any(isinstance(entry, Use) for entry in target.entries):
            content["frozen"] = frozen
        if frozen:
            if not include_frozen:
                message = (
                    f"cannot share recipe {id!r} with frozen step(s) {list(frozen)}; "
                    "unfreeze them first or pass include_frozen=True to bundle their kept values in the Library"
                )
                raise Refused(message)
            reused_kept, to_publish_kept = self._prepare_kept(target, expanded, inherited_kept)
        bundled = self._bundle_arrays(id, content)
        uses = list(about.get("uses", ()))
        if bundled:
            arrays_about = {key: item for key, item in about.items() if key != "uses"}
            arrays_asset = self.library.add(f"{id}/arrays", value.Data(None, bundled), kind="data", **arrays_about)
            content["arrays"] = arrays_asset.ref
            uses.append((arrays_asset.id, arrays_asset.version))
        if reused_kept or to_publish_kept:
            kept = self._publish_kept(reused_kept, to_publish_kept, about)
            content["kept"] = {sha: item.ref for sha, item in kept.items()}
            content["kept_checks"] = {sha: item.checks() for sha, item in kept.items()}
            uses.extend((ref[asset.MARK], ref["version"]) for ref in content["kept"].values())
        if uses:
            about = {**about, "uses": tuple(dict.fromkeys(uses))}
        return self.library.add(id, content, kind="recipe", **about)

    def revise(self, id: str | Mapping[str, Mapping[str, Any]], **parameters: Any) -> Character:
        """Change the parameters of an earlier step; what depends on it is made again. Several at once as a mapping:
        `c.revise({"shell": {"curves": curves}, "locks": {"strips": strips}})`.

        A step that came with a shared recipe goes by the ID of its use and its own, as `"body/smooth"`, or those of all
        the uses it is inside of, and only this character changes. `kata.spec("body.start", library=c.library)` lists
        the steps of a recipe, `c.steps` all of a character with their whole IDs, and `c.parameters(id)` the settings of
        one. A parameter is replaced as a whole. To change one entry of a mapping, give all of it:
        `rows={**c.parameters("arms")["rows"], "forearm.L": 4}`.
        """
        self._require_editable("revise")
        changes = {id: parameters} if isinstance(id, str) else id
        if not isinstance(changes, Mapping) or not all(isinstance(given, Mapping) for given in changes.values()):
            message = "revise takes a step and its parameters, or {step: {parameter: value}} for several steps"
            raise Refused(message)
        if parameters and changes is id:
            message = f"give the parameters {sorted(parameters)} beside the step they belong to: {{step: {{...}}}}"
            raise Refused(message)
        recipe = self.recipe
        for name, given in changes.items():
            own = any(entry.id == name for entry in recipe.entries)
            used = None if own else _holding(recipe.entries, name)
            if used is None:
                recipe = recipe.revise(name, parameters=self._revised(name, given))
            else:
                step = next((step for step in self.steps if step.id == name), None)
                if step is not None:
                    self._check_revision(name, step, given)
                updates = {key: self._parameter(value) for key, value in given.items()}
                inside = self._changes_inside(used, name.removeprefix(f"{used.id}/"), updates)
                recipe = recipe.revise(used.id, changes=inside)
        try:
            return self.changed(recipe, op="revise", id=", ".join(changes))
        except Failed as error:
            if any(str(error).startswith(f"step {name!r} ") for name in changes):
                raise
            together = "".join(f"{name!r}: {{...}}, " for name in changes)
            message = (
                f"{error}\nOnly {', '.join(map(repr, changes))} changed. If that step has to change as well, do it in "
                f"the same call: c.revise({{{together}other: {{...}}}})"
            )
            raise Failed(message) from error

    def _written_before(self, entry_index: int) -> set[str]:
        prior = self.recipe.entries[:entry_index]
        if not prior:
            return set()
        if any(isinstance(item, Use) for item in prior):
            steps = evaluate.expand(replace(self.recipe, entries=prior), self.library)
        else:
            steps = tuple(item for item in prior if isinstance(item, Step))
        return {slot for step in steps for slot in step.writes.values()}

    def _make_use(
        self,
        shared: asset.Asset,
        entry_id: str,
        arguments: Mapping[str, Any],
        *,
        defaults: Use | None = None,
        source: tuple[str, ...],
    ) -> Use:
        params = dict(arguments)
        prefix = params.pop("prefix", defaults.prefix if defaults is not None else "")
        outer = params.pop("outer", defaults.outer if defaults is not None else None)
        has_changes = "changes" in params
        raw_changes = params.pop("changes", defaults.changes if defaults is not None else ())
        if not isinstance(prefix, str):
            message = f"use 'prefix' must be a str, got {type(prefix).__name__}"
            raise Refused(message)
        if outer is not None and (
            not isinstance(outer, Mapping)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in outer.items())
        ):
            message = f"use 'outer' must be a mapping of str to str or None, got {type(outer).__name__}"
            raise Refused(message)
        if _has_slot_read(params):
            message = f"use {entry_id!r} parameters cannot contain At/Live slot reads"
            raise Refused(message)
        if has_changes:
            if not isinstance(raw_changes, (list, tuple)):
                message = f"use 'changes' must be a sequence of change mappings, got {type(raw_changes).__name__}"
                raise Refused(message)
            validated_changes: list[Mapping[str, Any]] = []
            for item in raw_changes:
                if not isinstance(item, Mapping):
                    message = f"use 'changes' entries must be mappings, got {type(item).__name__}"
                    raise Refused(message)
                if _has_slot_read(item):
                    message = f"use {entry_id!r} 'changes' cannot contain At/Live slot reads"
                    raise Refused(message)
                validated_changes.append(self._parameter(item))
            changes: tuple[Mapping[str, Any], ...] = tuple(validated_changes)
        else:
            changes = tuple(raw_changes)
        return Use(
            entry_id,
            shared.id,
            shared.version,
            shared.sha256,
            self._parameter(params),
            prefix,
            dict(outer or {}),
            changes,
            source=source,
        )

    def _tell_use_overwrites(self, made: Character, item: Use) -> None:
        lines = evaluate.overwrites(made.recipe, self.library)
        use_sources = {item.id: item.source} if item.source else {}
        tell(
            "a use writes over earlier work",
            receipts.outline_warnings([line for line in lines if line.startswith(f"{item.id}: ")], use_sources),
        )

    def replace(
        self,
        id: str,
        found: Algorithm | asset.Asset,
        writes: str | Mapping[str, str] | None = None,
        *,
        note: Any = ...,
        **arguments: Any,
    ) -> Character:
        """Swap a step or use for another one in the same place, with the same `id`.

        Available slots for implicit `previous` reads are checked strictly against entries before `id`.
        When replacing a step, `writes` defaults to the replaced step's outputs and `note` is preserved
        unless passed. Pass a recipe `Asset` to replace an entry with (or upgrade) a `Use`.
        """
        self._require_editable("replace")
        old = self.recipe.get(id)
        entry_idx = self.recipe._index(id)  # noqa: SLF001
        source = _capture_source()
        if isinstance(found, asset.Asset) and found.form == "recipe":
            if writes is not None:
                message = "replace with a recipe asset does not take 'writes'; pass prefix= or outer= instead"
                raise Refused(message)
            if note is not ...:
                message = "replace with a recipe asset does not take 'note'"
                raise Refused(message)
            item = self._make_use(
                found,
                id,
                arguments,
                defaults=old if isinstance(old, Use) else None,
                source=source,
            )
            made = self.changed(self.recipe.replace(id, item), op="replace", id=id)
            self._tell_use_overwrites(made, item)
            return made
        if writes is None:
            if not isinstance(old, Step):
                message = f"cannot infer 'writes' when replacing use {id!r} with a step; pass writes explicitly"
                raise Refused(message)
            resolved_writes: str | Mapping[str, str] = dict(old.writes)
        else:
            resolved_writes = writes
        resolved_note = (old.note if isinstance(old, Step) else None) if note is ... else note
        taken = {entry.id for entry in self.recipe.entries} - {id}
        step = self._make_step(
            found,
            resolved_writes,
            id=id,
            note=resolved_note,
            source=source,
            arguments=arguments,
            taken=taken,
            written=self._written_before(entry_idx),
        )
        return self.changed(self.recipe.replace(id, step), op="replace", id=id, algorithm=step.algorithm)

    def insert(  # noqa: PLR0913
        self,
        found: Algorithm | asset.Asset,
        writes: str | Mapping[str, str] | None = None,
        *,
        before: str | None = None,
        after: str | None = None,
        id: str | None = None,
        note: Any = None,
        **arguments: Any,
    ) -> Character:
        """Add a step or shared-recipe use in the middle of the recipe, `before` or `after` an existing entry.

        Available slots for implicit `previous` reads are checked strictly against entries before the insertion
        point. Pass a recipe `Asset` (omitting `writes`) to insert a `Use`.
        """
        self._require_editable("insert")
        if before is None and after is None:
            message = "insert requires either 'before' or 'after'; use apply or use to append at the end"
            raise Refused(message)
        if before is not None and after is not None:
            message = "pass either 'before' or 'after' to insert, not both"
            raise Refused(message)
        if id is not None and any(entry.id == id for entry in self.recipe.entries):
            message = f"the recipe already has an entry {id!r}; give this one another id"
            raise Refused(message)
        insert_idx = self.recipe._index(before) if before is not None else self.recipe._index(after) + 1  # type: ignore[arg-type]  # noqa: SLF001
        source = _capture_source()
        if isinstance(found, asset.Asset) and found.form == "recipe":
            if writes is not None:
                message = "insert with a recipe asset does not take 'writes'; pass prefix= or outer= instead"
                raise Refused(message)
            if note is not None:
                message = "insert with a recipe asset does not take 'note'"
                raise Refused(message)
            item = self._make_use(found, self._id(id or found.id), arguments, source=source)
            made = self.changed(self.recipe.insert(item, before=before, after=after), op="insert", id=item.id)
            self._tell_use_overwrites(made, item)
            return made
        if writes is None:
            message = "insert requires 'writes' when inserting a step"
            raise Refused(message)
        step = self._make_step(
            found,
            writes,
            id=id,
            note=note,
            source=source,
            arguments=arguments,
            written=self._written_before(insert_idx),
        )
        return self.changed(
            self.recipe.insert(step, before=before, after=after),
            op="insert",
            id=step.id,
            algorithm=step.algorithm,
            writes=writes,
        )

    def _check_revision(self, id: str, entry: Step, parameters: Mapping[str, Any]) -> None:
        found = evaluate.resolve_step(entry, self.library)
        slot_inputs = entry.previous.keys() | entry.at.keys() | entry.live.keys() | entry.sequences.keys()
        for name, given in parameters.items():
            if (
                name in slot_inputs
                or _has_slot_read(given)
                or (
                    found is not None
                    and found.takes(name) is not None
                    and not (isinstance(given, asset.Asset) or asset.is_ref(given))
                    and not _is_hybrid_parameter(found, name, given)
                    and not (given is None and found.allows_none(name))
                )
            ):
                where = f" ({entry.source[0]})" if entry.source else ""
                message = (
                    f"step {id!r}{where} input {name!r} is a data input; "
                    "revise updates step parameters only (use Character.replace to edit slot inputs)"
                )
                raise Refused(message)
            if found is not None:
                _validate_argument(found, name, given)

    def _revised(self, id: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        """The parameters of a step or a use with some of them given anew."""
        entry = self.recipe.get(id)
        if isinstance(entry, Step):
            self._check_revision(id, entry, parameters)
        else:
            for name, given in parameters.items():
                if _has_slot_read(given):
                    message = (
                        f"use {id!r} parameter {name!r} cannot contain At/Live slot reads; "
                        "revise updates plain parameters only"
                    )
                    raise Refused(message)
        updates = {name: self._parameter(given, f"step {id!r}: parameter {name}") for name, given in parameters.items()}
        return {**entry.parameters, **updates}

    def _changes_inside(self, used: Use, inner: str, updates: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
        """The changes of a use with parameters of one of its steps given anew, at any depth."""
        content = self.library.get(used.recipe, used.version).content
        entries = Recipe.from_json(content).entries
        deeper = None if any(entry.id == inner for entry in entries) else _holding(entries, inner)
        target = inner if deeper is None else deeper.id
        if target not in {entry.id for entry in entries}:
            message = f"{used.recipe}, used as {used.id!r}, has no step {inner!r}; it has {[e.id for e in entries]}"
            raise Refused(message)
        before: Mapping[str, Any] = next((change for change in used.changes if change.get("revise") == target), {})
        change = {"revise": target, "parameters": before.get("parameters", {})}
        nested = before.get("changes", ())
        if deeper is None:
            change["parameters"] = {**change["parameters"], **updates}
        else:
            nested = self._changes_inside(replace(deeper, changes=nested), inner.removeprefix(f"{target}/"), updates)
        rest = tuple(item for item in used.changes if item is not before)
        return (*rest, change | ({"changes": nested} if nested else {}))

    def remove(self, id: str) -> Character:
        """Delete a step or use from the recipe of a character, as to undo one edit and keep the later ones."""
        self._require_editable("remove")
        return self.changed(self.recipe.remove(id), op="remove", id=id)

    def move(self, id: str, *, before: str | None = None) -> Character:
        """Change the order of steps: put one before another entry, or at the end."""
        self._require_editable("move")
        return self.changed(self.recipe.move(id, before=before), op="move", id=id, before=before)

    def freeze(
        self, id: str, value: value.Value | dict[str, value.Value] | None = None, *, note: Any = None
    ) -> Character:
        """Lock the result of a step so that it is not recomputed, or give a pending step its `value`.

        The steps before it can change without it running again, until `unfreeze`; the steps after it run once more,
        from the kept value. A pending step has no value of its own, so give one, such as a result computed elsewhere
        or made by hand; for a step that writes several slots give {output name: value}. Kata does not check a given
        value against what the step reads. The recipe records it, so it stays with this character when saved and
        reaches no other. A step inside a use goes by `use id/step id`. `note` says where the value comes from and
        becomes the step's note. Inside a use it goes with the value. A step of the recipe itself keeps it through
        `unfreeze` and through a later value given without one, so give a new value its own.

        To make the value of a pending step, start from what it reads, as `steps` lists it: `c.at(id)[slot]` is a slot
        as it was just before the step, `c.at(step)[slot]` one read at an earlier step and `c[slot]` one read live.

        >>> import tempfile
        >>> from kata import Character, Geometry, Library
        >>> from kata.algorithms.source import load
        >>> with tempfile.TemporaryDirectory() as root:
        ...     lib = Library(root)
        ...     tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
        ...     mesh = lib.add("tri", tri, kind="geometry", source="test", author="test", license="MIT")
        ...     c = Character(lib).apply(load, "a", value=mesh)
        ...     given = c.freeze("load", Geometry.polygons([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]]))
        ...     float(given["a"].point["position"].max()), float(given.unfreeze("load")["a"].point["position"].max())
        (2.0, 1.0)
        """
        self._require_editable("freeze")
        _validate_note(note)
        step = self._step(id)
        if value is None:
            entry = self._evaluation.entry(id)
        else:
            entry = Entry(dict(evaluate.check_outputs(step, value, source="freeze received")))
        name = evaluate.kept_name(id, entry, source=step.source)
        return self._commit(
            self._with_freeze(id, name, note, entry),
            store=replace(self.store, kept={**self.store.kept, name: entry}),
            op="freeze",
            summary={"id": id},
        )

    def unfreeze(self, id: str) -> Character:
        """Let a frozen step be computed again: it goes by its algorithm, or is pending without its code."""
        self._require_editable("unfreeze")
        self._step(id)
        return self.changed(self._with_freeze(id, None), op="unfreeze", id=id)

    def _with_freeze(self, id: str, name: str | None, note: Any = None, given: Entry | None = None) -> Recipe:
        """The recipe with one step's `freeze` set, and its note if given; inside a use that is a change of the use.

        A use remembers which of its slots each name in the value `given` is, so that the names follow when its prefix
        or its outer slots change.
        """
        noted = {} if note is None else {"note": note}
        slots = value.named_slots([value.pack(held)[0] for held in given.outputs.values()] if given else ())
        entries: list[Step | Use] = []
        for entry in self.recipe.entries:
            inner = id.removeprefix(f"{entry.id}/")
            if isinstance(entry, Step):
                entries.append(replace(entry, freeze=name, **noted) if entry.id == id else entry)
            elif inner == id:
                entries.append(entry)
            else:
                changes = tuple(change for change in entry.changes if change.get("freeze") != inner)
                same = {"freeze": inner, "kept": name}
                before = next((change for change in entry.changes if same.items() <= change.items()), same)
                alone = replace(self.recipe, entries=(replace(entry, changes=changes),))
                own = {step.id: step.freeze for step in evaluate.expand(alone, self.library)}
                if id in own and name:
                    names = evaluate.names_inside(entry, self.library, slots)
                    kept = {key: item for key, item in before.items() if key != "names"}
                    changes = (*changes, {**kept, **({"names": names} if names else {}), **noted})
                elif own.get(id):
                    changes = (*changes, {"freeze": inner, "kept": None})
                entries.append(replace(entry, changes=changes))
        return replace(self.recipe, entries=tuple(entries))

    def writers(self, slot: str) -> list[str]:
        """Tell which steps write or edit a slot, in order."""
        return [step.id for step in self.steps if slot in step.writes.values()]

    def parameters(self, step_id: str) -> dict[str, Any]:
        """See which settings a step has now, also inside a shared recipe, to change a part of them with `revise`."""
        step = self._step(step_id)
        return dict(thaw(self.store.resolve(step.parameters, extra=self._expanded[1])))

    def report(self, step_id: str) -> dict[str, Any] | None:
        """Read what one step reported: what it measured and warned about. None when that step returns none.

        `report["warnings"]` is an empty list when the step has no warnings.
        Also see `Character.reports` for all non-None step reports indexed by step id.
        """
        self._step(step_id)
        found = self._evaluation.entry(step_id).report
        return None if found is None else value.public_report(thaw(found))

    @property
    def reports(self) -> dict[str, dict[str, Any]]:
        """Read the numbers and reports of every step at once, by step id in recipe order (pending steps have none)."""
        _ = self.values
        evaluation = self._evaluation
        found = {id: evaluation.result(node).report for (id, _), node in evaluation.reachable.items()}
        return {id: value.public_report(thaw(report)) for id, report in found.items() if report is not None}

    @cached_property
    def _step_warnings(self) -> tuple[tuple[str, ...], dict[str, dict[str, list[str]]]]:
        """The warnings about the values as they are, and those about results that later steps wrote over."""
        evaluation = self._evaluation
        if any(evaluation.warned(id, fp) is None for id, fp in evaluation.reachable):
            _ = self.values
            for (id, fp), node in evaluation.reachable.items():
                if evaluation.warned(id, fp) is None:
                    self.store.remember(fp, evaluation.result(node))
        written_over = evaluation.written_over()
        now: dict[str, None] = {}
        earlier: dict[str, dict[str, list[str]]] = {}
        for id, fp in evaluation.reachable:
            lines = [f"{id}: {line}" for line in evaluation.warned(id, fp) or ()]
            if by := written_over.get((id, fp)):
                earlier |= dict.fromkeys(lines, by)
            else:
                now |= dict.fromkeys(lines)
        return tuple(now), {line: by for line, by in earlier.items() if line not in now}

    @cached_property
    def warnings(self) -> tuple[str, ...]:
        """List any warnings on the character as it is now: what its steps noticed about results still in a slot.

        Also why any step is pending, and which use writes over earlier work. Each is led by the ID of the step or use.

        The same whether the results were just computed, came from a cache or were read back by `kata.open`. A warning
        tells what an algorithm noticed about the result of its own step; whether it matters is yours to judge.
        `receipt` tells what one change added.
        """
        evaluation = self._evaluation
        return (
            *self._step_warnings[0],
            *(f"{id}: {why}" for id, why in evaluation.pending.items()),
            *evaluate.overwrites(self.recipe, self.library),
            *evaluate.shadowed(self.recipe, evaluation),
        )

    @property
    def earlier_warnings(self) -> dict[str, dict[str, list[str]]]:
        """List old problems that later edits may have fixed: `{warning: {slot: [steps that wrote it since]}}`.

        Those steps may have mended it, left it or made it worse. Kata does not know, so measure or look at the slot
        as it is now when one matters. Only the slot of the step itself is named: another part that was made from the
        result before it was written over may still show the fault.
        """
        return copy.deepcopy(self._step_warnings[1])

    def trace(self, slot: str, point_ids: Iterable[int], *, follow_inputs: bool = True) -> list[str]:
        """Find which steps made or moved given points: each step once, in recipe order, with those before it.

        Follow surviving IDs in Geometry inputs and source links for derived IDs. A frozen result is an origin.
        Set `follow_inputs=False` to see only edits in this slot. See `trace_details` for slots and call sites.
        """
        details = self.trace_details(slot, point_ids, follow_inputs=follow_inputs)
        return list(dict.fromkeys(step for _, step, _ in details))

    def trace_details(
        self, slot: str, point_ids: Iterable[int], *, follow_inputs: bool = True
    ) -> list[tuple[str, str, tuple[str, ...]]]:
        """As `trace`, also with the slot and the place in your code: (slot, step ID, source locations) for each."""
        if not isinstance(follow_inputs, bool):
            message = "follow_inputs must be a bool"
            raise TypeError(message)
        held = self.values.get(slot)
        if not isinstance(held, value.Geometry):
            kind = type(held).__name__ if held is not None else "nothing"
            message = f"slot {slot!r} holds {kind}, not a Geometry; trace only follows Geometry points"
            raise Refused(message)
        raw = point_ids if isinstance(point_ids, np.ndarray) else list(point_ids)
        ids = value.checked_int_array(raw, np.dtype(np.uint64), name="point_ids")
        if ids.ndim != 1:
            message = "point_ids must be a 1D sequence of integer IDs"
            raise ValueError(message)
        history = self._evaluation.point_history(slot, set(ids.tolist()), follow_inputs=follow_inputs)
        return [(path, step.id, step.source) for path, step in history]

    @property
    def parts(self) -> dict[str, list[dict[str, Any]]]:
        """List the parts of a character: each slot that holds a mesh, and the assets its steps name."""
        return {
            slot: [
                ref
                for step in self.steps
                if slot in step.writes.values()
                for ref in asset.refs((step.parameters, step.sequences))
            ]
            for slot, held in self.values.items()
            if isinstance(held, value.Geometry)
        }

    @property
    def made_into(self) -> dict[str, dict[str, str]]:
        """Tell which slots were derived from which, to find leftovers: `{slot: {slot made from it: step id}}`.

        Only what was made from the slot's value as it stands counts, not from one a later step replaced.
        """
        values = self.values
        kinds = {slot: type(held) for slot, held in values.items()}
        rows = {
            slot: {out: step for out, step in made.items() if kinds.get(out) is kinds.get(slot)}
            for slot, made in self._evaluation.made_into().items()
            if slot in kinds
        }
        return {slot: made for slot, made in rows.items() if made}

    def making(self, slot: str) -> Iterator[evaluate.Making]:
        """Tell how a mesh or other slot was made, last step first: each that wrote it, with calls for its values."""
        return self._evaluation.making(slot)

    @property
    def connections(self) -> list[dict[str, Any]]:
        """Tell which parts depend live on others: each step that reads another slot live, what it writes and reads."""
        rows: list[dict[str, Any]] = []
        for step in self.steps:
            live = dict(step.live)
            at = dict(step.at)
            for name, entries in step.sequences.items():
                for idx, (kind, target) in enumerate(entries):
                    if kind == "live":
                        live[f"{name}[{idx}]"] = target
                    elif kind == "at":
                        at[f"{name}[{idx}]"] = target
            if live:
                rows.append({"step": step.id, "writes": sorted(step.writes.values()), "live": live, "at": at})
        return rows

    def attributes(self, slot: str) -> dict[str, dict[str, Any]]:
        """List the attribute columns of a mesh or other slot: element, type and rows of each."""
        _, arrays = value.pack(self[slot])
        return {name: {"type": str(array.dtype), "shape": list(array.shape)} for name, array in arrays.items()}

    def to_dot(self, *, name: str = "recipe") -> str:
        """Draw a diagram of the recipe, which step feeds which, as Graphviz DOT text."""
        evaluation = self._evaluation
        lines = [
            f'digraph "{_dot_escape(name)}" {{',
            "  rankdir=LR;",
            "  node [shape=box];",
        ]
        for step in evaluation.steps:
            mark = evaluation.mark(step.id)
            lines.append(_dot_node(step, is_pending=step.id in evaluation.pending))
            for input_name, read in mark.reads.items():
                if read.step is not None:
                    lines.append(_dot_edge(step, input_name, evaluation.steps[read.step].id))
        lines.append("}")
        return "\n".join(lines) + "\n"
