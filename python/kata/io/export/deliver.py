"""Which parts, skeleton and names leave Kata, worked out from the recipe and the delivery protocol.

A part leaves unless a step made another part from it. `whole["deliver"]` settles it either way, and a slot with a
standard part name counts as finished whatever was made from it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry, Skeleton
from kata.io.export.common import _MATERIAL_PREFIX, _canonical_material_slot, _manifest_entry, _try_normalize_path
from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from kata.core.value import Value

_SKELETON_SLOT = "skeleton"
# Two parts whose boxes agree within this share of the diagonal fill the same space.
_TWIN = 0.01
# How many of the things only a left-out part has are named.
_NAMED = 3
_FINISH = "write it to a slot with a standard part name, such as head/face or hair/front, or apply mesh.set_deliver"


@dataclass(frozen=True)
class Origin:
    """What a character's recipe says about its values. Values given as a plain mapping have none."""

    made_into: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    pending: Sequence[str] = ()

    def told(self, slot: str) -> str:
        return ", ".join(f"{out!r} (step {step!r})" for out, step in self.made_into[slot].items())


NO_ORIGIN = Origin()


def _material_slots(geometry: Geometry) -> set[str]:
    slots = tuple(geometry.whole.get("materials", ()))
    if "material" in geometry.face and len(geometry.face["material"]) > 0:
        used = {int(index) for index in set(geometry.face["material"].tolist())}
        return {_canonical_material_slot(slots[i]) for i in used if 0 <= i < len(slots) and slots[i]}
    return {_canonical_material_slot(ref) for ref in slots if ref}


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


def _morphs(geometry: Geometry) -> set[str]:
    return {name.removeprefix(packing.MORPH) for name in geometry.point if name.startswith(packing.MORPH)}


def _why_kept(slot: str, part: Geometry, origin: Origin, manifest: list[dict[str, Any]]) -> str:
    """Why a part stays in Kata, or "" when it leaves."""
    asked = part.whole.get("deliver")
    if asked is not None:
        return "" if asked else "whole['deliver'] is False"
    if slot not in origin.made_into:
        return ""
    made = origin.told(slot)
    path = _try_normalize_path(slot)
    if path is not None and native.part_role(path) is not None:
        _manifest_entry(
            manifest, "defaulted", f"part {path}", f"exported for its standard name, though used for {made}"
        )
        return ""
    return f"used for {made}"


def _pick_skeleton(values: Mapping[str, Value], origin: Origin) -> tuple[str | None, dict[str, str]]:
    found = [slot for slot, held in values.items() if isinstance(held, Skeleton)]
    skipped = {slot: f"used for {origin.told(slot)}" for slot in found if slot in origin.made_into}
    last = [slot for slot in found if slot not in skipped]
    if len(last) > 1 and _SKELETON_SLOT in last:
        skipped |= {slot: f"{_SKELETON_SLOT!r} holds the skeleton to export" for slot in last if slot != _SKELETON_SLOT}
        last = [_SKELETON_SLOT]
    if len(last) > 1:
        message = (
            f"a file holds one skeleton and {last} are all finished; write the one to export to {_SKELETON_SLOT!r}, "
            "or join them with rig.attach_joints"
        )
        raise ValueError(message)
    return (last[0] if last else None), skipped


def _tell_missing(delivery: Delivery, geometries: Mapping[str, Geometry], origin: Origin, manifest: list[Any]) -> None:
    """Warn of a part left out that alone has a material or a morph: it may be the finished one."""
    held = delivery.materials.union(*map(_morphs, delivery.parts.values()))
    for slot, part in geometries.items():
        if slot not in delivery.skipped or slot not in origin.made_into or part.whole.get("deliver") is not None:
            continue
        made = [geometries[out] for out in origin.made_into[slot]]
        lost = _morphs(part).difference(held, *map(_morphs, made))
        if not any(map(_material_slots, made)):
            lost |= _material_slots(part) - held
        if lost:
            named = ", ".join(sorted(lost)[:_NAMED]) + (f" and {len(lost) - _NAMED} more" if len(lost) > _NAMED else "")
            note = f"left out as {delivery.skipped[slot]}, yet no exported part has its {named}; if it is finished"
            _manifest_entry(manifest, "suspect", f"part {slot}", f"{note}, {_FINISH}")


def _twins(parts: Mapping[str, Geometry]) -> dict[str, list[str]]:
    places = {slot: part.point["position"] for slot, part in parts.items()}
    boxes = {slot: np.stack([rows.min(0), rows.max(0)]) for slot, rows in places.items() if len(rows)}
    found: dict[str, list[str]] = {}
    for one, other in itertools.permutations(boxes, 2):
        if np.abs(boxes[one] - boxes[other]).max() <= _TWIN * np.linalg.norm(np.ptp(boxes[one], axis=0)):
            found.setdefault(one, []).append(other)
    return found


def _tell_odd(delivery: Delivery, manifest: list[dict[str, Any]]) -> None:
    """Warn of an exported part that looks left over from the work, or that the skeleton will not move."""
    parts = {slot: part for slot, part in delivery.parts.items() if len(part.face.get("size", ()))}
    twins = _twins(parts)
    unskinned = {slot for slot, part in parts.items() if "skin_joint" not in part.point}
    moves = delivery.skeleton is not None and len(unskinned) < len(parts)
    for slot, part in parts.items():
        odd = []
        if delivery.materials and not _material_slots(part):
            odd.append("has no material, though other parts do")
        if slot in twins:
            odd.append(f"fills the same space as {', '.join(twins[slot])}")
        fixes = ["if it is left over from the work, mesh.set_deliver(deliver=False) keeps it out"] if odd else []
        if moves and slot in unskinned:
            odd.append("has no skin weights, so it stays behind when the skeleton moves")
            fixes.append("skin.transfer_weights copies them from the part it sits on")
        if odd:
            _manifest_entry(manifest, "suspect", f"part {slot}", "; ".join([*odd, *fixes]))


def pick(
    values: Mapping[str, Value], origin: Origin, manifest: list[dict[str, Any]], *, every_part: bool = False
) -> Delivery:
    """Choose what leaves. `every_part` takes each part whatever the recipe and `whole["deliver"]` say."""
    geometries = {slot: held for slot, held in values.items() if isinstance(held, Geometry)}
    skeleton_slot, skipped = _pick_skeleton(values, origin)
    if not every_part:
        why = {slot: _why_kept(slot, part, origin, manifest) for slot, part in geometries.items()}
        skipped |= {slot: reason for slot, reason in why.items() if reason}
    skeleton = None if skeleton_slot is None else values[skeleton_slot]
    delivery = Delivery(
        {slot: held for slot, held in values.items() if slot not in skipped},
        skeleton if isinstance(skeleton, Skeleton) else None,
        skeleton_slot,
        skipped,
        {slot: part for slot, part in geometries.items() if slot not in skipped},
    )
    if origin.pending:
        note = f"steps {list(origin.pending)} are pending, so what they make is missing here; see Character.warnings"
        _manifest_entry(manifest, "suspect", "recipe", note)
    if geometries and not delivery.parts:
        _manifest_entry(manifest, "suspect", "parts", f"none is exported: {skipped}")
    _tell_missing(delivery, geometries, origin, manifest)
    _tell_odd(delivery, manifest)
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


def _standard_binds(name: str, sides: Iterable[str], parts: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    binds = []
    for path, part in parts.items():
        sided = [f"{name}.{side}" for side in sides]
        found = [name] if name in part["morphs"] else [morph for morph in sided if morph in part["morphs"]]
        binds += [{"part": path, "morph": morph, "weight": 1.0} for morph in found]
    return binds


def standard_mapping(
    mapping: Mapping[str, Any] | None,
    skeleton: Skeleton | None,
    parts: Mapping[str, Mapping[str, Any]],
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    """The mapping with each section it leaves out filled by standard names, which stand for themselves."""
    protocol = native.protocol()
    given = dict(mapping or {})
    if "bones" not in given:
        joints = set() if skeleton is None else set(skeleton.names)
        given["bones"] = {row["name"]: row["name"] for row in protocol["skeleton"]["joints"] if row["name"] in joints}
        note = f"{len(given['bones'])} joints with standard names are the bones of those names"
        _manifest_entry(manifest, "defaulted", "mapping.bones", note)
    if "expressions" not in given:
        controls = [name for names in protocol["expressions"]["controls"].values() for name in names]
        binds = {name: _standard_binds(name, protocol["skeleton"]["sides"], parts) for name in controls}
        given["expressions"] = {name: rows for name, rows in binds.items() if rows}
        named = ", ".join(given["expressions"]) or "none"
        _manifest_entry(manifest, "defaulted", "mapping.expressions", f"morphs with standard names: {named}")
    return given
