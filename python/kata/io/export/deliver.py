"""Which parts and which skeleton leave Kata, worked out from the values and the recipe.

A part stays only when the file would miss nothing: it is bare, with no material, weights or morphs, and another part
was made from it, or a part made from it holds all it has. Everything else leaves, with a warning where it looks like a
step on the way. `whole["deliver"]` settles it either way for the slot it was set on.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry, Skeleton
from kata.io.export.common import (
    _MATERIAL_PREFIX,
    _canonical_material_slot,
    _manifest_entry,
    _normalize_path,
    _try_normalize_path,
)
from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from kata.core.recipe import Step
    from kata.core.value import Value

_SKELETON_SLOT = "skeleton"
# Two parts whose boxes agree within this share of the diagonal fill the same space.
_TWIN = 0.01
# A joint this far off its bind matrix is posed.
_POSED = 1e-3
# How many names a warning gives before it only counts.
_NAMED = 8
_SETTLE = "mesh.set_deliver settles it: deliver=False keeps it out, deliver=True ends this warning"


class Making(Protocol):
    """One writing of a slot, as `Character.making` tells it."""

    @property
    def step(self) -> Step: ...
    @property
    def value(self) -> Callable[[], Value | None]: ...
    @property
    def reads(self) -> Mapping[str, Callable[[], Value | None]]: ...


def _no_making(_slot: str) -> Iterator[Making]:
    return iter(())


@dataclass(frozen=True)
class Origin:
    """What a character's recipe says about its values. Values given as a plain mapping have none."""

    made_into: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    pending: Sequence[str] = ()
    making: Callable[[str], Iterator[Making]] = _no_making

    def products(self, slot: str) -> set[str]:
        """Every slot made from this one, directly or through others."""
        found: set[str] = set()
        todo = [slot]
        while todo:
            fresh = self.made_into.get(todo.pop(), {}).keys() - found
            found |= fresh
            todo += fresh
        return found - {slot}

    def told(self, slot: str) -> str:
        return _some([f"{out!r} (step {step!r})" for out, step in self.made_into[slot].items()])


NO_ORIGIN = Origin()


def _some(names: Sequence[str]) -> str:
    more = [f"{len(names) - _NAMED} more"] if len(names) > _NAMED else []
    return ", ".join([*names[:_NAMED], *more])


def _material_slots(geometry: Geometry) -> set[str]:
    slots = tuple(geometry.whole.get("materials", ()))
    if "material" in geometry.face and len(geometry.face["material"]) > 0:
        used = {int(index) for index in set(geometry.face["material"].tolist())}
        return {_canonical_material_slot(slots[i]) for i in used if 0 <= i < len(slots) and slots[i]}
    return {_canonical_material_slot(ref) for ref in slots if ref}


def _morphs(geometry: Geometry) -> set[str]:
    return {name.removeprefix(packing.MORPH) for name in geometry.point if name.startswith(packing.MORPH)}


def _finish(geometry: Geometry) -> set[str]:
    """What is put on a part to finish it: its materials, morphs and weights."""
    return _material_slots(geometry) | _morphs(geometry) | ({"skin weights"} if _skinned(geometry) else set())


def _skinned(geometry: Geometry) -> bool:
    return "skin_joint" in geometry.point


def _holds(later: Geometry, part: Geometry) -> bool:
    """Whether nothing of `part` would be missed beside `later`: every point is there in place, and all its finish."""
    if not _finish(part) <= _finish(later):
        return False
    ours, theirs = part.point["position"], later.point["position"]
    if ours.shape == theirs.shape and np.array_equal(ours, theirs):
        return True
    rows = [{place.tobytes() for place in np.ascontiguousarray(places)} for places in (ours, theirs)]
    return rows[0] <= rows[1]


def _is_standard(slot: str) -> bool:
    path = _try_normalize_path(slot)
    return path is not None and native.part_role(path) is not None


def _off_bind(skeleton: Skeleton) -> bool:
    if not skeleton.names:
        return False
    return bool(np.abs(_world(skeleton) @ skeleton.joint["inverse_bind"] - np.eye(4)).max() > _POSED)


def _world(skeleton: Skeleton) -> Any:
    return native.world_matrices(packing.from_skeleton(skeleton))


def _same_stance(one: Skeleton, other: Skeleton) -> bool:
    shared = [name for name in one.names if name in other.names]
    rows = [_world(held)[[held.names.index(name) for name in shared]] for held in (one, other)]
    return bool(np.abs(rows[0] - rows[1]).max(initial=0.0) <= _POSED)


def _covers(one: Skeleton, other: Skeleton) -> bool:
    return {*other.names} <= {*one.names} and _same_stance(other, one)


@dataclass(frozen=True)
class Delivery:
    """The values that may leave, the one skeleton, and why each other part or skeleton stays."""

    values: dict[str, Value]
    skeleton: Skeleton | None
    skeleton_slot: str | None
    skipped: dict[str, str]
    parts: dict[str, Geometry]

    @property
    def materials(self) -> set[str]:
        """The material slots the exported parts use."""
        return set().union(*(_material_slots(part) for part in self.parts.values()))

    def exported(self, parts: Mapping[str, str]) -> dict[str, str]:
        """What the file holds: each part name, and the skeleton, with the slot it comes from."""
        return dict(parts) | ({} if self.skeleton_slot is None else {_SKELETON_SLOT: self.skeleton_slot})


def _mark(slot: str, part: Geometry, origin: Origin) -> bool | None:
    """`whole["deliver"]` as it was set on this very slot. One carried over from another part says nothing here."""
    mark = part.whole.get("deliver")
    if mark is None or not len(part.face.get("size", ())):
        return mark
    for making in origin.making(slot):
        if "deliver" in making.step.parameters:
            return bool(mark)
        held = {name: read() for name, read in making.reads.items()}
        same = {name for name, item in held.items() if isinstance(item, Geometry) and item.whole.get("deliver") == mark}
        if slot not in same:
            return None if same else bool(mark)
    return bool(mark)


class _Choice:
    """The parts of one export, sorted into those that leave and those that stay."""

    def __init__(self, parts: Mapping[str, Geometry], skeleton: Skeleton | None, origin: Origin) -> None:
        self.parts, self.skeleton, self.origin = parts, skeleton, origin
        self.marks = {slot: _mark(slot, part, origin) for slot, part in parts.items()}
        self.poses = {slot: why for slot in parts if self.marks[slot] is None and (why := self._pose_of(slot))}
        self.later: dict[str, str | None] = {}
        # What is odd about a part that leaves.
        self.odd: dict[str, str] = {}

    def _pose_of(self, slot: str) -> str:
        """Why a part is only a look at another one in some pose, or ""."""
        making = next(self.origin.making(slot), None)
        if making is None or self.skeleton is None or slot in making.reads or not _skinned(self.parts[slot]):
            return ""
        held = {name: read() for name, read in making.reads.items()}
        sources = [name for name, item in held.items() if isinstance(item, Geometry) and name in self.parts]
        posed = [
            name
            for name, item in held.items()
            if isinstance(item, Skeleton) and _off_bind(item) and not _same_stance(item, self.skeleton)
        ]
        if not sources or not posed:
            return ""
        return f"{sources[0]!r} in the pose of {posed[0]!r} (step {making.step.id!r})"

    def _carried_on(self, slot: str) -> str | None:
        """The slot a step wrote with all this part has, if that slot leaves or is carried on itself.

        What the slot became by later steps of its own is the later version of the same part.
        """
        if slot not in self.later:
            self.later[slot] = next(
                (
                    out
                    for out, step in self.origin.made_into.get(slot, {}).items()
                    if _finish(self.parts[slot])
                    and self._takes_over(out, step, self.parts[slot])
                    and self._goes_on(out)
                ),
                None,
            )
        return self.later[slot]

    def _takes_over(self, out: str, step: str, part: Geometry) -> bool:
        wrote = next((making.value() for making in self.origin.making(out) if making.step.id == step), None)
        return isinstance(wrote, Geometry) and _holds(wrote, part)

    def _goes_on(self, slot: str) -> bool:
        if (mark := self.marks[slot]) is not None:
            return mark
        if slot in self.poses:
            return False
        used = slot in self.origin.made_into
        return not used or _is_standard(slot) or bool(_finish(self.parts[slot])) or self._carried_on(slot) is not None

    def why_not(self, slot: str) -> str:
        """Why a part stays in Kata, or "" when it leaves."""
        mark = self.marks[slot]
        if mark is not None:
            return "" if mark else "whole['deliver'] is False"
        made = [out for out in self.origin.made_into.get(slot, {}) if out not in self.poses]
        if slot in self.poses or not made:
            return self.poses.get(slot, "")
        later = self._carried_on(slot)
        if _is_standard(slot):
            if later is not None:
                self.odd[slot] = f"leaves for its standard name, though {later!r} holds all of it"
            return ""
        if later is not None:
            return f"{later!r} holds all of it"
        told = self.origin.told(slot)
        if not _finish(self.parts[slot]):
            return f"bare and used for {told}"
        if any(len(self.parts[out].face.get("size", ())) for out in made):
            self.odd[slot] = f"was used for {told}, so it may be a step on the way"
        return ""

    def tell_bare(self, skipped: Mapping[str, str], manifest: list[dict[str, Any]]) -> None:
        """Name the bare parts that no later one holds, the last made first: only their maker knows if one is done."""
        used = [
            slot
            for slot, why in reversed([*skipped.items()])
            if why.startswith("bare")
            and not any(_holds(self.parts[out], self.parts[slot]) for out in self.origin.made_into[slot])
        ]
        if used:
            note = f"{_some(used)}: each has no material, weights or morphs, and another part was made from it"
            fix = "mesh.set_deliver(deliver=True) exports one that is finished"
            _manifest_entry(manifest, "suspect", "left out", f"{note}; {fix}")


def _pick_skeleton(
    values: Mapping[str, Value], origin: Origin, manifest: list[dict[str, Any]]
) -> tuple[str | None, dict[str, str]]:
    found = {slot: held for slot, held in values.items() if isinstance(held, Skeleton)}
    if len(found) <= 1:
        return next(iter(found), None), {}
    posed = {slot for slot, held in found.items() if slot != _SKELETON_SLOT and _off_bind(held)}
    skipped = {slot: "a pose: its joints stand off their bind" for slot in posed if len(posed) < len(found)}
    last = [slot for slot in found if slot not in skipped]
    if _SKELETON_SLOT in found:
        chosen = _SKELETON_SLOT
        skipped |= {slot: f"{chosen!r} is the skeleton that leaves" for slot in last if slot != chosen}
        for slot in origin.products(chosen) & {*last}:
            if more := [name for name in found[slot].names if name not in found[chosen].names]:
                note = f"{slot!r} was made from it and also has {_some(more)}; write the finished one to {chosen!r}"
                _manifest_entry(manifest, "suspect", chosen, note)
        return chosen, skipped
    used = {slot for slot in last if origin.products(slot) & {*last}}
    skipped |= {slot: f"used for {origin.told(slot)}" for slot in used}
    last = [slot for slot in last if slot not in used]
    for slot in [*last]:
        if copy := next((out for out in last if out != slot and _covers(found[out], found[slot])), None):
            skipped[slot] = f"{copy!r} has the same joints in the same places"
            last.remove(slot)
    if len(last) > 1:
        message = (
            f"a file holds one skeleton and {last} are all finished; write the one to export to {_SKELETON_SLOT!r}, "
            "or join them with rig.attach_joints"
        )
        raise ValueError(message)
    return last[0], skipped


def _twins(parts: Mapping[str, Geometry]) -> dict[str, list[str]]:
    places = {slot: part.point["position"] for slot, part in parts.items()}
    boxes = {slot: np.stack([rows.min(0), rows.max(0)]) for slot, rows in places.items() if len(rows)}
    found: dict[str, list[str]] = {}
    for one, other in itertools.permutations(boxes, 2):
        if np.abs(boxes[one] - boxes[other]).max() <= _TWIN * np.linalg.norm(np.ptp(boxes[one], axis=0)):
            found.setdefault(one, []).append(other)
    return found


def _tell_odd(delivery: Delivery, choice: _Choice, manifest: list[dict[str, Any]]) -> None:
    """Warn of an exported part that looks left over from the work, or that the skeleton will not move."""
    parts = {slot: part for slot, part in delivery.parts.items() if len(part.face.get("size", ()))}
    twins = _twins(parts)
    unskinned = {slot for slot, part in parts.items() if not _skinned(part)}
    moves = delivery.skeleton is not None and len(unskinned) < len(parts)
    for slot, part in parts.items():
        odd = [choice.odd[slot]] if slot in choice.odd else []
        settled = choice.marks[slot] is True
        if delivery.materials and not _material_slots(part) and not settled:
            odd.append("has no material, though other parts do")
        if slot in twins and not settled:
            odd.append(f"fills the same space as {', '.join(twins[slot])}")
        fixes = [_SETTLE] if odd else []
        if moves and slot in unskinned:
            odd.append("has no skin weights, so it stays behind when the skeleton moves")
            fixes.append("skin.transfer_weights copies weights from the part it sits on")
        if odd:
            _manifest_entry(manifest, "suspect", f"part {slot}", "; ".join([*odd, *fixes]))


def pick(
    values: Mapping[str, Value], origin: Origin, manifest: list[dict[str, Any]], *, every_part: bool = False
) -> Delivery:
    """Choose what leaves. `every_part` takes each part whatever the recipe and `whole["deliver"]` say."""
    geometries = {slot: held for slot, held in values.items() if isinstance(held, Geometry)}
    skeleton_slot, stay = _pick_skeleton(values, origin, manifest)
    held = None if skeleton_slot is None else values[skeleton_slot]
    skeleton = held if isinstance(held, Skeleton) else None
    choice = _Choice(geometries, skeleton, origin)
    if not every_part:
        why = {slot: note for slot in geometries if (note := choice.why_not(slot))}
        # What may be missed comes first.
        stay |= dict(sorted(why.items(), key=lambda row: "holds all" in row[1]))
        choice.tell_bare(stay, manifest)
    delivery = Delivery(
        {slot: item for slot, item in values.items() if slot not in stay},
        skeleton,
        skeleton_slot,
        stay,
        {slot: part for slot, part in geometries.items() if slot not in stay},
    )
    if origin.pending:
        note = f"steps {list(origin.pending)} are pending, so what they make is missing here; see Character.warnings"
        _manifest_entry(manifest, "suspect", "recipe", note)
    if geometries and not delivery.parts:
        _manifest_entry(manifest, "suspect", "parts", f"none is exported: {stay}")
    _tell_odd(delivery, choice, manifest)
    return delivery


def material_slots(values: Mapping[str, Value], delivery: Delivery) -> list[str]:
    """Every material slot but those that only parts left out use."""
    left = [held for slot, held in values.items() if slot in delivery.skipped and isinstance(held, Geometry)]
    unwanted = set().union(*(_material_slots(part) for part in left)) - delivery.materials
    return [
        slot
        for slot, held in values.items()
        if isinstance(held, Data) and slot.startswith(_MATERIAL_PREFIX) and slot not in unwanted
    ]


def with_faces(parts: Mapping[str, Geometry], manifest: list[dict[str, Any]]) -> dict[str, Geometry]:
    """The parts a mesh-only format can hold."""
    kept: dict[str, Geometry] = {}
    for slot, part in parts.items():
        if len(part.point.get("position", ())) and len(part.face.get("size", ())):
            kept[slot] = part
            continue
        note = (
            "faceless edge-curve geometry skipped: mesh-only glTF/VRM does not support faceless curve primitives"
            if len(part.edge.get("point", ()))
            else "faceless geometry skipped: mesh-only glTF/VRM requires at least one triangle "
            "and forbids count=0 accessors"
        )
        _manifest_entry(manifest, "dropped", f"part {_normalize_path(slot)}", note)
    return kept
