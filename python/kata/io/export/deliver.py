"""Which parts and which skeleton leave Kata, worked out from the values and the recipe.

A part stays only when the file would miss nothing: it is bare, with no material, weights or morphs, and another part
was made from it; or it was copied in place into a slot that is still the same part. A part and its mirror image, or a
copy of it elsewhere, leave together or not at all. Everything else leaves, with a warning where it looks like a step on
the way. `whole["deliver"]` settles it either way for the slot it was set on.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry, Skeleton, only_values
from kata.io.export.common import (
    _MATERIAL_PREFIX,
    _canonical_material_slot,
    _manifest_entry,
    _normalize_path,
    _try_normalize_path,
)
from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Sequence

    from numpy.typing import NDArray

    from kata.core.recipe import Step
    from kata.core.value import Value

_SKELETON_SLOT = "skeleton"
# Two parts whose boxes agree within this share of the diagonal fill the same space.
_TWIN = 0.01
# Two parts lie in one place when at least this share of the points of one is in the box around the other.
_MOST = 0.5
# A joint this far off its bind matrix is posed.
_POSED = 1e-3
# Points of one part turned or moved into another agree within this share of its size, and weights to this much.
_SAME = 1e-5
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


def _materials_by_face(geometry: Geometry) -> list[str]:
    slots = [_canonical_material_slot(ref) if ref else "" for ref in geometry.whole.get("materials", ())]
    if "material" in geometry.face:
        return [slots[index] if index < len(slots) else "" for index in geometry.face["material"].tolist()]
    return slots[:1] * len(geometry.face.get("size", ())) if len(slots) == 1 else []


def _material_slots(geometry: Geometry) -> set[str]:
    return set(_materials_by_face(geometry)) - {""}


def _morphs(geometry: Geometry) -> set[str]:
    return {name.removeprefix(packing.MORPH) for name in geometry.point if name.startswith(packing.MORPH)}


def _finish(geometry: Geometry) -> set[str]:
    """What is put on a part to finish it: its materials, morphs and weights."""
    return _material_slots(geometry) | _morphs(geometry) | ({"skin weights"} if _skinned(geometry) else set())


def _skinned(geometry: Geometry) -> bool:
    return "skin_joint" in geometry.point


def _in_place(later: Geometry, part: Geometry) -> bool:
    """Whether every point of `part` is also one of `later`."""
    # A mirrored zero is -0.0, which is another row of bytes.
    ours, theirs = part.point["position"] + 0.0, later.point["position"] + 0.0
    if ours.shape == theirs.shape and np.array_equal(ours, theirs):
        return True
    rows = [{place.tobytes() for place in np.ascontiguousarray(places)} for places in (ours, theirs)]
    return rows[0] <= rows[1]


def _share_inside(part: Geometry, other: Geometry) -> float:
    """How many of the points of `part` lie in the box around `other`, from 0 to 1."""
    ours, theirs = part.point["position"], other.point["position"]
    low, high = theirs.min(0), theirs.max(0)
    slack = _TWIN * np.linalg.norm(high - low)
    return float(np.all((ours >= low - slack) & (ours <= high + slack), axis=1).mean())


def _in_one_place(one: Geometry, other: Geometry) -> bool:
    """Whether the middle of each lies in the box around the other."""
    boxes = [(held.point["position"].min(0), held.point["position"].max(0)) for held in (one, other)]
    middles = [(low + high) / 2 for low, high in boxes]
    pairs = zip(middles, reversed(boxes), strict=True)
    return all(bool(np.all((low <= middle) & (middle <= high))) for middle, (low, high) in pairs)


def _overlap(one: Geometry, other: Geometry) -> bool:
    return max(_share_inside(one, other), _share_inside(other, one)) >= _MOST


def _faces_by_point(geometry: Geometry) -> tuple[NDArray[Any], NDArray[Any]]:
    """The size and the points of every face, whichever way it is wound."""
    size, point = geometry.face["size"], geometry.corner["point"]
    return size, point[np.lexsort((point, np.repeat(np.arange(len(size)), size)))]


def _same_mesh(other: Geometry, part: Geometry) -> bool:
    if not len(part.face.get("size", ())) or not len(other.face.get("size", ())):
        return False
    return len(other.point["position"]) == len(part.point["position"]) and all(
        map(np.array_equal, _faces_by_point(other), _faces_by_point(part))
    )


def _miss(later: Geometry, part: Geometry, *, mirrored: bool = False) -> tuple[NDArray[np.float64], float]:
    """The turn that brings `part` closest to `later`, mirrored or not, and by how much of its size it still misses."""
    ours, theirs = (np.asarray(held.point["position"], dtype=float) for held in (part, later))
    ours, theirs = ours - ours.mean(0), theirs - theirs.mean(0)
    left, _, right = np.linalg.svd(ours.T @ theirs)
    turn = left @ np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right)) * (-1 if mirrored else 1)]) @ right
    size = float(np.abs(ours).max(initial=0.0)) or 1.0
    return turn, float(np.abs(ours @ turn - theirs).max(initial=0.0)) / size


def is_mirrored(other: Geometry, part: Geometry) -> bool:
    """Whether `other`, which has the mesh of `part`, is its mirror image: turned inside out, or fitting only so."""
    if not np.array_equal(other.corner["point"], part.corner["point"]):
        return True
    return _miss(other, part)[1] > _SAME >= _miss(other, part, mirrored=True)[1]


def is_same(later: Geometry, part: Geometry) -> bool:
    """Whether `later` still is `part`: its faces, its points in place or turned and moved as one, its weights, the
    values of its morphs, and at least its materials.
    """
    if not (
        np.array_equal(later.face.get("size", ()), part.face.get("size", ()))
        and np.array_equal(later.corner.get("point", ()), part.corner.get("point", ()))
        and len(later.point["position"]) == len(part.point["position"])
        and _finish(part) <= _finish(later)
    ):
        return False
    turn, miss = _miss(later, part)
    if miss > _SAME:
        return False
    near = _SAME * float(np.ptp(part.point["position"], axis=0).max(initial=0.0))
    columns = [f"{packing.MORPH}{name}" for name in _morphs(part)]
    return _same_weights(later, part) and all(
        np.abs(part.point[name] @ turn - later.point[name]).max(initial=0.0) <= near for name in columns
    )


def _same_weights(later: Geometry, part: Geometry) -> bool:
    if not _skinned(part):
        return True
    ours, theirs = (_weights_by_joint(held) for held in (part, later))
    return ours.keys() == theirs.keys() and all(np.abs(ours[name] - theirs[name]).max() <= _SAME for name in ours)


def _weights_by_joint(geometry: Geometry) -> dict[Any, NDArray[np.float64]]:
    rows = len(geometry.point["position"])
    joints = np.reshape(geometry.point["skin_joint"], (rows, -1))
    weights = np.reshape(geometry.point["skin_weight"], (rows, -1)).astype(float)
    names = geometry.whole.get("joints")
    used = np.unique(joints[weights > 0]).tolist()
    return {index if names is None else names[index]: (weights * (joints == index)).sum(1) for index in used}


def _standard_role(slot: str) -> str | None:
    path = _try_normalize_path(slot)
    if path is None or native.part_role(path) is None:
        return None
    stem, _, suffix = path.rpartition(".")
    return stem if suffix.isdecimal() else path


def _off_bind(skeleton: Skeleton, bind: Skeleton | None = None) -> bool:
    """Whether any shared joint stands away from its own or the supplied rig's bind pose."""
    reference = skeleton if bind is None else bind
    if not skeleton.names or not reference.names:
        return False
    worlds = _world(skeleton)
    inverse = reference.joint["inverse_bind"]
    if reference.names != skeleton.names:
        left, right = _shared_rows(skeleton, reference)
        worlds, inverse = worlds[left], inverse[right]
    return bool(np.abs(worlds @ inverse - np.eye(4)).max(initial=0.0) > _POSED)


def _world(skeleton: Skeleton) -> Any:
    return native.world_matrices(packing.from_skeleton(skeleton))


def _shared_rows(one: Skeleton, other: Skeleton) -> tuple[list[int], list[int]]:
    shared = [name for name in one.names if name in other.names]
    return [one.names.index(name) for name in shared], [other.names.index(name) for name in shared]


def _same_stance(one: Skeleton, other: Skeleton) -> bool:
    left, right = _shared_rows(one, other)
    return bool(np.abs(_world(one)[left] - _world(other)[right]).max(initial=0.0) <= _POSED)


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


class _Choice:
    """The parts of one export, sorted into those that leave and those that stay."""

    def __init__(
        self, parts: Mapping[str, Geometry], origin: Origin, away_from_rest: Callable[[Skeleton], bool]
    ) -> None:
        self.parts, self.origin = parts, origin
        self.marks = {slot: part.whole.get("deliver") for slot, part in parts.items()}
        self.poses = {
            slot: why for slot in parts if self.marks[slot] is None and (why := self._pose_of(slot, away_from_rest))
        }
        # What is odd about a part that leaves, and the parts left out whose later one has materials on other faces.
        self.odd: dict[str, str] = {}
        self.repainted: list[str] = []
        self.mirrored: list[str] = []
        self.whys: dict[str, str] = {}

    def _pose_of(self, slot: str, away_from_rest: Callable[[Skeleton], bool]) -> str:
        """Why a part is only a look at another one in some pose, or ""."""
        making = next(self.origin.making(slot), None)
        if making is None or slot in making.reads or not _skinned(self.parts[slot]):
            return ""
        held = {name: read() for name, read in making.reads.items()}
        sources = [name for name, item in held.items() if isinstance(item, Geometry) and name in self.parts]
        posed = [
            name
            for name, item in held.items()
            if isinstance(item, Skeleton) and away_from_rest(item) and _off_bind(item)
        ]
        if not sources or not posed:
            return ""
        return f"{sources[0]!r} in the pose of {posed[0]!r} (step {making.step.id!r})"

    def _later(self, slot: str) -> str | None:
        """The slot this part was copied into in place and that still is the same part, however it was moved since.

        That slot leaves, or a later one is the same part in turn.
        """
        part = self.parts[slot]
        for out, step in self.origin.made_into.get(slot, {}).items():
            if out not in self.parts or out in self.poses or self.marks[out] is False:
                continue
            wrote = next((making.value() for making in self.origin.making(out) if making.step.id == step), None)
            if isinstance(wrote, Geometry) and _in_place(wrote, part) and is_same(self.parts[out], part):
                return out
        return None

    def _held_back(self, out: str, part: Geometry) -> bool:
        """Whether `out` is a copy that stays and stands for nothing: one elsewhere, or one made only to be marked.

        A part marked where it was made is a later stage that is not wanted, and neither is `part` then.
        """
        if self.marks[out] is not False or not _same_mesh(self.parts[out], part):
            return False
        first = [*self.origin.making(out)][-1]
        return "deliver" in first.step.parameters or not _in_place(self.parts[out], part)

    def _began(self, out: str, slot: str) -> tuple[bool, Geometry | None]:
        """Whether `out` began as something made from this part alone, and as what, if that is still known."""
        first = [*self.origin.making(out)][-1]
        # Of two parts with one mesh, such as a face and its shape for a morph, there is no telling which one it is of.
        others = [read() for name, read in first.reads.items() if name != slot]
        if slot not in first.reads or any(
            isinstance(other, Geometry) and _same_mesh(other, self.parts[slot]) for other in others
        ):
            return False, None
        wrote = first.value()
        return True, wrote if isinstance(wrote, Geometry) else None

    def _seconds(self, slot: str, made: Sequence[str]) -> dict[str, bool]:
        """Which of `made` began as a second one of this part, and whether as its mirror image."""
        part = self.parts[slot]
        found: dict[str, bool] = {}
        moved: dict[str, Geometry] = {}
        for out in made:
            alone, wrote = self._began(out, slot)
            if not alone:
                continue
            if wrote is None:
                # A step frozen later forgot it. What lies elsewhere cannot have taken this part's place.
                if not _overlap(self.parts[out], part):
                    found[out] = False
            elif _same_mesh(wrote, part) and not _in_place(wrote, part):
                if is_mirrored(wrote, part):
                    found[out] = True
                else:
                    moved[out] = wrote
        # Several copies, turned or moved, are a row of them. A single one that overlaps this part is this part, moved.
        row = [out for out, wrote in moved.items() if _miss(wrote, part)[1] <= _SAME]
        for out, wrote in moved.items():
            if (len(row) > 1 and out in row) or not _overlap(wrote, part):
                found[out] = False
        return found

    def _leaves_bare(self, slot: str, made: Sequence[str], seconds: Collection[str]) -> bool:
        """Whether a bare part leaves although others were made from it, as the file would miss it."""
        part = self.parts[slot]
        if not made:
            return True
        solid = [out for out in made if len(self.parts[out].face.get("size", ()))]
        if any(_in_place(self.parts[out], part) and not self.why_not(out) for out in solid):
            return False
        if any(_same_mesh(self.parts[out], part) and not self.why_not(out) for out in seconds):
            return True
        # Every second one went on as something else. If that came back to this place, it stands for this part too.
        last = [self.parts[out] for out in self.origin.products(slot) if out in self.parts and not self.why_not(out)]
        return len(seconds) == len(made) and not any(
            _in_one_place(other, part) for other in last if len(other.face.get("size", ()))
        )

    def _tell_used(self, slot: str, made: Sequence[str], seconds: Mapping[str, bool]) -> None:
        """Note how a part that leaves was used, unless it only has a mirror image."""
        if not made:
            self.odd[slot] = (
                f"leaves: {self.origin.told(slot)} is a copy held back by deliver=False, which holds for that slot only"
            )
            return
        made = [out for out in made if self.marks[out] is not False]
        if not made:
            return
        seconds = {out: seconds[out] for out in made if out in seconds}
        if all(seconds.get(out) for out in made):
            self.mirrored.append(slot)
            if over := [out for out in made if _overlap(self.parts[out], self.parts[slot])]:
                self.odd[slot] = f"and its mirror image {_some(over)} overlap, and both leave"
        elif seconds:
            rest = [out for out in made if out not in seconds]
            also = f", and was used for {self._steps(slot, rest)}" if rest else ""
            what = "its mirror image" if all(seconds.values()) else "a copy of it in another place"
            self.odd[slot] = f"leaves together with {self._steps(slot, [*seconds])}, {what}{also}"
        elif any(len(self.parts[out].face.get("size", ())) for out in made):
            self.odd[slot] = f"was used for {self._steps(slot, made)}, so it may be a step on the way"

    def _steps(self, slot: str, made: Sequence[str]) -> str:
        return _some([f"{out!r} (step {self.origin.made_into[slot][out]!r})" for out in made])

    def why_not(self, slot: str) -> str:
        """Why a part stays in Kata, or "" when it leaves."""
        if slot not in self.whys:
            self.whys[slot] = self._why_not(slot)
        return self.whys[slot]

    def _why_not(self, slot: str) -> str:
        mark = self.marks[slot]
        if mark is not None:
            return "" if mark else "whole['deliver'] is False"
        made = [out for out in self._made(slot) if out not in self.poses]
        if slot in self.poses or not made:
            return self.poses.get(slot, "")
        part = self.parts[slot]
        if _standard_role(slot):
            if joined := [out for out in made if self.marks[out] is not False and _in_place(self.parts[out], part)]:
                self.odd[slot] = f"leaves for its standard name, and all its points are also in {_some(joined)}"
            return ""
        made = [out for out in made if not self._held_back(out, part)]
        seconds = self._seconds(slot, made)
        if not _finish(part) and not self._leaves_bare(slot, made, seconds):
            return f"bare and used for {self.origin.told(slot)}"
        if (later := self._later(slot)) is not None:
            pairs = zip(_materials_by_face(part), _materials_by_face(self.parts[later]), strict=False)
            if any(was and was != now for was, now in pairs):
                self.repainted.append(f"{slot} (now {later})")
            return f"{later!r} is the same part"
        self._tell_used(slot, made, seconds)
        return ""

    def tell_left_out(self, skipped: Mapping[str, str], manifest: list[dict[str, Any]]) -> None:
        """Name what only its maker can judge: bare parts that were used, and parts painted differently since."""
        if self.mirrored:
            note = f"{_some(self.mirrored)}: each leaves together with the mirror image made from it"
            _manifest_entry(manifest, "defaulted", "both sides", note)
        bare = [slot for slot, why in reversed([*skipped.items()]) if why.startswith("bare") and not self._copied(slot)]
        for slot in [*bare]:
            like = [
                out
                for out in self._made(slot)
                if out not in skipped and _same_mesh(self.parts[out], self.parts[slot]) and self._began(out, slot)[0]
            ]
            if like:
                bare.remove(slot)
                note = f"{_some(like)} is exported and {slot}, which it was made from, is not, as the two overlap"
                fix = f"to export both: c.apply(mesh.set_deliver, {slot!r}, deliver=True)"
                _manifest_entry(manifest, "suspect", "left out", f"{note}; {fix}")
        if bare:
            # With nothing finished yet there is no telling which one matters, so all are named.
            named = _some(bare) if any(map(_finish, self.parts.values())) else ", ".join(bare)
            note = f"{named}: each has no material, weights or morphs, and another part was made from it"
            fix = "mesh.set_deliver(deliver=True) exports one that is finished"
            _manifest_entry(manifest, "suspect", "left out", f"{note}; {fix}")
        if self.repainted:
            note = f"{_some(self.repainted)}: each is the same part with materials on other faces"
            fix = "mesh.set_deliver(deliver=True) exports the earlier one too"
            _manifest_entry(manifest, "suspect", "left out", f"{note}; {fix}")

    def _copied(self, slot: str) -> bool:
        part = self.parts[slot]
        made = [self.parts[out] for out in self._made(slot) if self.marks[out] is not False]
        return any(_in_place(later, part) and is_same(later, part) for later in made)

    def _made(self, slot: str) -> list[str]:
        return [out for out in self.origin.made_into.get(slot, {}) if out in self.parts]


def pose_parts(values: Mapping[str, Value], origin: Origin, skeleton: Skeleton) -> dict[str, Value]:
    """Keep finished parts and all non-geometry slots for a pose, including inputs used only for hidden references."""
    parts = {slot: part for slot, part in values.items() if isinstance(part, Geometry)}
    choice = _Choice(parts, origin, lambda sample: _off_bind(sample, skeleton))

    def visible(slot: str, part: Geometry) -> bool:
        if choice.why_not(slot):
            return False
        if choice.marks[slot] is True:
            return True
        # A skinned source can lend weights to another part without becoming part of it.
        return not any(
            out not in choice.poses
            and choice.marks[out] is not False
            and (not _skinned(part) or _in_place(parts[out], part))
            for out in origin.made_into.get(slot, {})
        )

    return {slot: item for slot, item in values.items() if not isinstance(item, Geometry) or visible(slot, item)}


def _tell_restanced(
    chosen: str, earlier: Mapping[str, Skeleton], skeleton: Skeleton, manifest: list[dict[str, Any]]
) -> None:
    """Warn when the skeleton that leaves has the joints of an earlier one in another stance: a baked test pose does."""
    for slot, held in earlier.items():
        if {*held.names} <= {*skeleton.names} and not _same_stance(held, skeleton):
            note = f"stands differently from {slot!r}, which it was made from; if it is only a test pose, write the"
            _manifest_entry(manifest, "suspect", f"skeleton {chosen}", f"{note} finished one to {_SKELETON_SLOT!r}")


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
    _tell_restanced(last[0], {slot: found[slot] for slot in used}, found[last[0]], manifest)
    return last[0], skipped


def _twins(parts: Mapping[str, Geometry], values: Mapping[str, Value]) -> dict[str, list[str]]:
    def alpha_modes(part: Geometry) -> set[str]:
        return {
            (mat.value.get("draw") or {}).get("alpha_mode") or "opaque"
            for key in _material_slots(part)
            if isinstance(mat := values.get(key), Data) and isinstance(mat.value, Mapping)
        } or {"opaque"}

    roles = {slot: _standard_role(slot) for slot in parts}
    modes = {slot: alpha_modes(part) for slot, part in parts.items()}
    places = {slot: part.point["position"] for slot, part in parts.items()}
    boxes = {slot: np.stack([rows.min(0), rows.max(0)]) for slot, rows in places.items() if len(rows)}
    found: dict[str, list[str]] = {}
    for one, other in itertools.permutations(boxes, 2):
        if roles[one] and roles[other] and roles[one] != roles[other]:
            continue
        if modes[one] != modes[other]:
            continue
        if np.abs(boxes[one] - boxes[other]).max() <= _TWIN * np.linalg.norm(np.ptp(boxes[one], axis=0)):
            found.setdefault(one, []).append(other)
    return found


def _tell_odd(delivery: Delivery, choice: _Choice, manifest: list[dict[str, Any]]) -> None:
    """Warn of an exported part that looks left over from the work, or that the skeleton will not move."""
    parts = {slot: part for slot, part in delivery.parts.items() if len(part.face.get("size", ()))}
    twins = _twins(parts, delivery.values)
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
    geometries = {slot: held for slot, held in only_values(values).items() if isinstance(held, Geometry)}
    skeleton_slot, stay = _pick_skeleton(values, origin, manifest)
    held = None if skeleton_slot is None else values[skeleton_slot]
    skeleton = held if isinstance(held, Skeleton) else None
    choice = _Choice(geometries, origin, lambda sample: skeleton is not None and not _same_stance(sample, skeleton))
    if not every_part:
        why = {slot: note for slot in geometries if (note := choice.why_not(slot))}
        # What may be missed comes first.
        stay |= dict(sorted(why.items(), key=lambda row: "is the same part" in row[1]))
        choice.tell_left_out(stay, manifest)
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
