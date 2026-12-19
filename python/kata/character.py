"""The character an agent holds: a recipe, a store and a Library. Every change gives a new character."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from kata import asset, evaluate, standard, value
from kata import receipt as receipts
from kata.error import Refused
from kata.recipe import Recipe, Step, Use
from kata.store import Entry, Store

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from kata.algorithm import Algorithm


@dataclass(frozen=True)
class At:
    """Read a slot as it was after a step; with no step, as it was just before the reading step."""

    slot: str
    step: str | None = None


@dataclass(frozen=True)
class Live:
    """Read a slot as it is now: the reading step runs again whenever the slot changes."""

    slot: str


@dataclass(frozen=True, eq=False)
class Character:
    """Never changes. `receipt` reports the change that made it; an earlier character is still whole, so undo is
    keeping the old one and a branch is two variables.
    """

    library: asset.Library
    recipe: Recipe = field(default_factory=lambda: Recipe(standard.VERSION))
    store: Store = field(default_factory=Store)
    receipt: receipts.Receipt = field(default_factory=receipts.Receipt)
    upto: str | None = None

    @cached_property
    def steps(self) -> tuple[Step, ...]:
        """The recipe with every use expanded."""
        steps = evaluate.expand(self.recipe, self.library)
        if self.upto is None:
            return steps
        return steps[: next(index for index, step in enumerate(steps) if step.id == self.upto) + 1]

    @cached_property
    def _evaluation(self) -> evaluate.Evaluation:
        return evaluate.Evaluation(self.steps, self.library, self.store)

    @cached_property
    def values(self) -> Mapping[str, value.Value]:
        """Every slot and its value."""
        return self._evaluation.values()

    def __getitem__(self, slot: str) -> value.Value:
        return self.values[slot]

    @property
    def pending(self) -> list[str]:
        return list(self._evaluation.pending())

    def at(self, step: str) -> Character:
        """The character as it was after a step: what running the recipe only that far gives."""
        return replace(self, upto=step, receipt=receipts.Receipt())

    def changed(self, changed: Recipe) -> Character:
        """The character with another recipe, and the receipt of the difference; raises if it cannot be built."""
        made = replace(self, recipe=changed, upto=None)
        after, evaluation = made.values, made._evaluation  # noqa: SLF001
        ran = evaluation.executed
        reports = {step: report for step, report in ran.items() if report is not None}
        report = receipts.compare(
            self.values, after, recomputed=tuple(ran), pending=evaluation.pending(), reports=reports
        )
        return replace(made, receipt=report)

    def plan(self, changed: Recipe) -> list[str]:
        """The steps another recipe would run, by fingerprint alone."""
        return replace(self, recipe=changed, upto=None)._evaluation.plan()  # noqa: SLF001

    def _id(self, wanted: str) -> str:
        taken = {item.id for item in self.recipe.entries}
        names = (wanted, *(f"{wanted}.{count}" for count in range(2, len(taken) + 3)))
        return next(name for name in names if name not in taken)

    def _parameter(self, given: Any) -> Any:
        return given.ref if isinstance(given, asset.Asset) else self.store.intern(given)

    def _reads(self, found: Algorithm, writes: Mapping[str, str], arguments: Mapping[str, Any]) -> dict[str, Any]:
        """The fields of a step that say what it reads, from arguments given by parameter name."""
        fields: dict[str, dict[str, Any]] = {"parameters": {}, "previous": {}, "at": {}, "live": {}}
        for name, given in arguments.items():
            taken = found.takes(name)
            if isinstance(given, asset.Asset) or taken is None:
                fields["parameters"][name] = self._parameter(given)
            elif isinstance(given, Live) or (isinstance(given, str) and taken[1]):
                fields["live"][name] = given if isinstance(given, str) else given.slot
            else:
                fields["at"][name] = (given, None) if isinstance(given, str) else (given.slot, given.step)
        written = {slot for step in self.steps for slot in step.writes.values()}
        parameters = inspect.signature(found.function).parameters
        named = [name for name in found.inputs if parameters[name].kind is not parameters[name].VAR_KEYWORD]
        for name in named - arguments.keys():
            slot = next(iter(writes.values())) if len(writes) == 1 else writes.get(name)
            if slot in written:
                fields["previous"][name] = slot
        return fields

    def step(
        self,
        found: Algorithm,
        writes: str | Mapping[str, str],
        *,
        id: str | None = None,
        note: Any = None,
        **arguments: Any,
    ) -> Step:
        """A step that calls an algorithm, not yet in the recipe.

        `writes` is a slot, or a mapping of output name to slot. Each argument goes by the algorithm's parameter
        name. A data input takes a slot path, `At`, `Live` or an asset; a bare path reads live where the
        algorithm says so and otherwise as the slot is just before the step. A data input left out reads the
        written slot as it was before the step. Every other argument is a parameter.
        """
        writes = {"value": writes} if isinstance(writes, str) else dict(writes)
        return Step(
            self._id(id or found.id),
            found.id,
            found.version,
            found.sha256,
            writes,
            note=note,
            **self._reads(found, writes, arguments),
        )

    def apply(
        self,
        found: Algorithm,
        writes: str | Mapping[str, str],
        *,
        id: str | None = None,
        note: Any = None,
        **arguments: Any,
    ) -> Character:
        """Append a step; see `step` for the arguments."""
        return self.changed(self.recipe.append(self.step(found, writes, id=id, note=note, **arguments)))

    def use(
        self,
        shared: asset.Asset,
        *,
        id: str | None = None,
        prefix: str = "",
        outer: Mapping[str, str] | None = None,
        **parameters: Any,
    ) -> Character:
        """Append a use of a shared recipe."""
        item = Use(
            self._id(id or shared.id),
            shared.id,
            shared.version,
            shared.sha256,
            self.store.intern(parameters),
            prefix,
            dict(outer or {}),
        )
        return self.changed(self.recipe.append(item))

    def share(
        self,
        id: str,
        recipe: Recipe | None = None,
        *,
        outer: Mapping[str, Mapping[str, Any]] | None = None,
        parameters: Mapping[str, Mapping[str, Any]] | None = None,
        **about: Any,
    ) -> asset.Asset:
        """Store a recipe, this character's unless another is given, in the Library as a shared recipe.

        `outer` declares the slots it reads or writes outside itself, each {"default": path, "doc": text} with
        both optional; `parameters` declares its parameters, each {"default": value, "targets": [[step id,
        parameter name], ...], "doc": text}. `about` is the asset's source, author and license. Refused, naming
        each step and slot, when a step reads a slot that neither an earlier step inside nor an outer slot gives.
        """
        content = (self.recipe if recipe is None else recipe).to_json() | {
            "outer": outer or {},
            "parameters": parameters or {},
        }
        evaluate.inside(content, self.library)
        return self.library.add(id, content, kind="recipe", **about)

    def revise(self, id: str, **parameters: Any) -> Character:
        """Change parameters of a step or a use."""
        merged = self.recipe.get(id).parameters | {name: self._parameter(given) for name, given in parameters.items()}
        return self.changed(self.recipe.revise(id, parameters=merged))

    def remove(self, id: str) -> Character:
        return self.changed(self.recipe.remove(id))

    def move(self, id: str, *, before: str | None = None) -> Character:
        return self.changed(self.recipe.move(id, before=before))

    def freeze(self, id: str) -> Character:
        """Keep the value a step has now: steps before it can change without it running again."""
        fingerprint = self._evaluation.fingerprint(id)
        self.store.kept[fingerprint] = self._evaluation.entry(id)
        return self.changed(self.recipe.revise(id, freeze=fingerprint))

    def unfreeze(self, id: str) -> Character:
        return self.changed(self.recipe.revise(id, freeze=None))

    def submit(self, id: str, outputs: value.Value | dict[str, value.Value]) -> Character:
        """Hand back the result of a pending step; it stands for the step while its fingerprint stays the same."""
        step = self.recipe.get(id)
        if not isinstance(step, Step):
            message = f"{id!r} is a use; hand back results for the steps inside it"
            raise Refused(message)
        given = outputs if isinstance(outputs, dict) else {next(iter(step.writes)): outputs}
        self.store.kept[self._evaluation.fingerprint(id)] = Entry(given)
        return self.changed(self.recipe)

    def writers(self, slot: str) -> list[str]:
        """The steps that write a slot, in order."""
        return [step.id for step in self.steps if slot in step.writes.values()]

    def trace(self, slot: str, point_ids: Iterable[int]) -> list[str]:
        """The steps that created, removed or changed any of `point_ids` in a Geometry slot, in order."""
        held = self.values.get(slot)
        if not isinstance(held, value.Geometry):
            kind = type(held).__name__ if held is not None else "nothing"
            message = f"slot {slot!r} holds {kind}, not a Geometry; trace only follows Geometry points"
            raise Refused(message)
        wanted = tuple({int(item) for item in point_ids})
        if not wanted:
            return []
        found = []
        for index in self._evaluation.writers.get(slot, ()):
            before = self._evaluation.value(slot, index - 1)
            after = self._evaluation.value(slot, index)
            if before is not after and _points_differ(before, after, wanted):
                found.append(self.steps[index].id)
        return found

    @property
    def parts(self) -> dict[str, list[dict[str, Any]]]:
        """Each slot that holds a Geometry, and the assets its steps name."""
        return {
            slot: [
                item
                for step in self.steps
                if slot in step.writes.values()
                for item in step.parameters.values()
                if isinstance(item, dict) and asset.MARK in item
            ]
            for slot, held in self.values.items()
            if isinstance(held, value.Geometry)
        }

    @property
    def connections(self) -> list[dict[str, Any]]:
        """Each step that reads another slot live: its id, what it writes, and what it reads."""
        return [
            {"step": step.id, "writes": sorted(step.writes.values()), "live": dict(step.live), "at": dict(step.at)}
            for step in self.steps
            if step.live
        ]

    def attributes(self, slot: str) -> dict[str, dict[str, Any]]:
        """The attributes of a slot's value: element, type and rows of each."""
        _, arrays = value.pack(self[slot])
        return {name: {"type": str(array.dtype), "shape": list(array.shape)} for name, array in arrays.items()}


def _point_rows(held: value.Value | None, wanted: tuple[int, ...]) -> dict[int, int]:
    if not isinstance(held, value.Geometry) or "id" not in held.point:
        return {}
    ids = held.point["id"]
    return {int(ids[row]): int(row) for row in np.flatnonzero(np.isin(ids, wanted))}


def _points_differ(before: value.Value | None, after: value.Value | None, wanted: tuple[int, ...]) -> bool:
    old, new = _point_rows(before, wanted), _point_rows(after, wanted)
    if old.keys() != new.keys():
        return True
    if not new or not isinstance(before, value.Geometry) or not isinstance(after, value.Geometry):
        return False
    if before.point.keys() != after.point.keys():
        return True
    old_rows, new_rows = [old[pid] for pid in new], [new[pid] for pid in new]
    return any(
        not (old_rows == new_rows and before.point[name] is after.point[name])
        and not np.array_equal(before.point[name][old_rows], after.point[name][new_rows])
        for name in before.point
    )
