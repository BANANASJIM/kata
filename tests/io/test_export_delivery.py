"""What a character exports when nothing was marked: finished parts, the one skeleton, standard names."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata import Data, Geometry, Image, Library, Live, Skeleton
from kata.algorithms import deform, mesh, rig, shading, shape, skin, source, surface
from kata.io.export.deliver import is_mirrored, is_same

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from kata.core.value import Value

META = {"name": "test", "authors": ["test"]}
LIMBS: list[list[tuple[str, list[float]]]] = [
    [("pelvis", [0, 0.9, 0]), ("spine", [0, 1.0, 0]), ("chest", [0, 1.15, 0]), ("head", [0, 1.5, 0])],
    *(
        [(f"{bone}.{side}", [sign * x, y, 0]) for bone, x, y in row]
        for side, sign in (("L", 1), ("R", -1))
        for row in (
            [("upper_arm", 0.15, 1.4), ("forearm", 0.4, 1.4), ("hand", 0.65, 1.4)],
            [("thigh", 0.1, 0.85), ("shin", 0.1, 0.45), ("foot", 0.1, 0.08)],
        )
    ),
]


def _quad(offset: float = 0.0, size: float = 0.1) -> Geometry:
    points: list[list[float]] = [[0, 0, 0], [size, 0, 0], [size, size, 0], [0, size, 0]]
    return Geometry.polygons(np.add(points, [offset, 1.5, 0]), [[0, 1, 2, 3]], 4)


def _bones() -> Skeleton:
    bones: Skeleton = rig.append_chains(chains=[LIMBS[0]])
    for parent, chains in {"chest": [LIMBS[1], LIMBS[3]], "pelvis": [LIMBS[2], LIMBS[4]]}.items():
        bones = rig.append_chains(bones, parent=parent, chains=chains)
    return bones


def _skinned(part: Geometry, skeleton: Skeleton, joint: str = "head") -> Geometry:
    n = len(part.point["id"])
    row = np.full((n, 1), skeleton.names.index(joint), np.uint16)
    return part.replace(point={"skin_joint": row, "skin_weight": np.ones((n, 1))}, whole={"joints": skeleton.names})


def _shift(x: float) -> list[list[float]]:
    return [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def _add(lib: Library, name: str, held: Value) -> kata.Asset:
    return lib.add(name, held, kind="test", source="test", author="test", license="MIT")


def _start(tmp_path: Path, **held: Value) -> kata.Character:
    lib = Library(tmp_path / "lib")
    c = kata.Character(lib)
    for name, item in held.items():
        c = c.apply(source.load, name.replace("__", "/"), id=f"load_{name}", value=_add(lib, name, item))
    return c


def _suspects(report: dict[str, Any], slot: str) -> str:
    rows = [row["note"] for row in report["manifest"] if row["kind"] == "suspect" and row["subject"] == f"part {slot}"]
    return "\n".join(rows)


def test_bare_work_in_progress_stays_and_finished_parts_leave(tmp_path: Path) -> None:
    c = (
        _start(tmp_path, ref__raw=_quad())
        .apply(mesh.weld, "ref/head", id="weld", geometry="ref/raw")
        .apply(shape.transform, "mine/head", id="fit", geometry="ref/head", matrix=_shift(0.1))
        .apply(shape.transform, "mine/head", id="polish", matrix=_shift(0.0))
    )
    _, report = kata.export_glb(c)
    assert report["exported"] == {"mine.head": "mine/head"}
    assert report["skipped"] == {
        "ref/raw": "bare and used for 'ref/head' (step 'weld')",
        "ref/head": "bare and used for 'mine/head' (step 'fit')",
    }
    # A frozen step runs nothing, yet what it was made from is still work in progress.
    assert kata.export_glb(c.freeze("fit"))[1]["exported"] == {"mine.head": "mine/head"}
    # Every format and the preview agree.
    usd = kata.export_usd(c)[1]
    assert (usd["exported"], usd["skipped"]) == ({"mine/head": "mine/head"}, report["skipped"])
    preview, told = kata.map_for_export(c, "vrm1")
    assert (list(preview), told["skipped"]) == (["mine/head"], report["skipped"])
    # Values picked by hand are taken as picked.
    assert set(kata.export_glb(c.values)[1]["exported"].values()) == {"ref/raw", "ref/head", "mine/head"}


def test_a_bare_part_used_for_a_different_one_is_named_in_the_warnings(tmp_path: Path) -> None:
    c = _start(tmp_path, body=_quad(0.1, size=0.3)).apply(surface.subd_evaluate, "other", cage="body", level=1)
    _, report = kata.export_glb(c)
    assert report["skipped"] == {"body": "bare and used for 'other' (step 'subd_evaluate')"}
    line = next(line for line in report["warnings"] if line.startswith("left out"))
    assert "body" in line
    assert "deliver=True" in line
    drawn = kata.algorithm.publish(c.library, outline, id="agent/outline", source="t", author="t", license="MIT")
    lines = c.apply(drawn, "lines", id="draw", geometry="other")
    assert "other, body:" in "".join(kata.export_glb(lines)[1]["warnings"])
    many = _start(tmp_path / "many", **{f"p{k}": _quad(k) for k in range(10)})
    many = many.apply(deform.resolve_clearance, "p9", obstacles=[f"p{k}" for k in range(9)])
    line = next(line for line in kata.export_glb(many)[1]["warnings"] if line.startswith("left out"))
    # With nothing finished yet all are named, the last made first.
    assert "p8, p7, p6, p5, p4, p3, p2, p1, p0:" in line
    dressed = many.apply(source.load, "body", value=_add(many.library, "body", _skinned(_quad(9.0), _bones())))
    line = next(line for line in kata.export_glb(dressed)[1]["warnings"] if line.startswith("left out"))
    assert "p1, 1 more" in line


MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0]).tolist()


def _box(low: float = 0.1, high: float = 0.2) -> Geometry:
    corners = [[x, y, z] for x in (low, high) for y in (0, 0.1) for z in (0, 0.1)]
    walls = [0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]
    return Geometry.polygons(corners, walls, 4)


def _both_sides(report: dict[str, Any]) -> str:
    return "".join(line for line in report["defaults"] if line.startswith("both sides"))


@pytest.mark.parametrize(
    "how", ["mirror", "transform", "place", "moved", "frozen", "changed later", "frozen later", "across the middle"]
)
@pytest.mark.parametrize("bare", [True, False])
def test_a_part_and_the_other_side_made_from_it_both_leave(tmp_path: Path, how: str, *, bare: bool) -> None:
    left = _box(-0.02, 0.05) if how == "across the middle" else _box()
    c = _start(tmp_path, lock__left=left)
    if not bare:
        c = c.apply(shading.material_set, "material/hair", open_pbr={"base_color": [0.1, 0.1, 0.1]})
        c = c.apply(shading.assign_material, "lock/left", id="paint", material="material/hair")
    if how in ("transform", "moved"):
        matrix = MIRROR if how == "transform" else _shift(-0.4)
        c = c.apply(shape.transform, "lock/right", id="use", geometry="lock/left", matrix=matrix)
    elif how == "place":
        spots = Data({}, {"id": left.point["id"], "position": left.point["position"] * [-1, 1.02, 1]})
        c = c.apply(shape.place, "lock/right", id="use", geometry="lock/left", result=_add(c.library, "spots", spots))
    else:
        c = c.apply(mesh.mirror, "lock/right", id="use", geometry="lock/left")
        if how == "frozen":
            c = c.freeze("use")
        if "later" in how:
            c = c.apply(surface.subd_evaluate, "lock/right", id="on", level=1)
            c = c.freeze("on") if how == "frozen later" else c
    for _, report in (kata.export_glb(c), kata.export_usd(c)):
        assert set(report["exported"].values()) == {"lock/left", "lock/right"}
        assert report["skipped"] == {}
        assert not _suspects(report, "lock/right")
        if how in ("moved", "place", "frozen later"):
            assert "leaves together with 'lock/right' (step 'use')" in _suspects(report, "lock/left")
            assert "deliver=False keeps it out" in _suspects(report, "lock/left")
        else:
            told = _suspects(report, "lock/left")
            assert (
                told.startswith("and its mirror image lock/right overlap") if how == "across the middle" else not told
            )
            assert "lock/left: each leaves together with the mirror image" in _both_sides(report)


def test_many_mirrored_parts_are_told_in_one_line(tmp_path: Path) -> None:
    c = _start(tmp_path, **{f"lock{k}": _box(0.1 + k, 0.2 + k) for k in range(12)})
    for k in range(12):
        c = c.apply(mesh.mirror, f"other{k}", id=f"flip{k}", geometry=f"lock{k}")
    _, report = kata.export_glb(c)
    assert len(report["exported"]) == 24
    assert not [row for row in report["manifest"] if row["kind"] == "suspect"]
    assert "4 more: each leaves" in _both_sides(report)


@pytest.mark.parametrize("use", ["offset", "cut", "obstacle", "drawn"])
def test_a_left_side_used_for_something_else_still_leaves_with_the_right_one(tmp_path: Path, use: str) -> None:
    c = _start(tmp_path, hand__left=_box(), sleeve=_two_quads())
    c = c.apply(mesh.mirror, "hand/right", id="flip", geometry="hand/left")
    if use == "offset":
        c = c.apply(surface.surface_offset, "more", id="use", cage="hand/left", distance_m=0.02)
    elif use == "cut":
        c = c.apply(mesh.extract_faces, "more", id="use", geometry="hand/left", faces=[0])
    elif use == "obstacle":
        c = c.apply(deform.resolve_clearance, "more", id="use", geometry="sleeve", obstacles=["hand/left"])
    else:
        drawn = kata.algorithm.publish(c.library, outline, id="agent/outline", source="t", author="t", license="MIT")
        c = c.apply(drawn, "more", id="use", geometry="hand/left")
    _, report = kata.export_glb(c)
    assert {"hand.left", "hand.right"} <= report["exported"].keys()
    told = _suspects(report, "hand/left")
    assert "its mirror image, and was used for 'more' (step 'use')" in told
    # A right side that is held back takes no left one along.
    _, report = kata.export_glb(c.apply(mesh.set_deliver, "hand/right", deliver=False))
    assert "hand/left" in report["skipped"]


@pytest.mark.parametrize(
    "use",
    [
        "finer",
        "refined there",
        "joined",
        "joined with another",
        "mirrored back",
        "painted",
        "smaller",
        "moved twice and frozen",
        "other faces",
    ],
)
def test_what_went_on_as_another_part_stays(tmp_path: Path, use: str) -> None:
    c = _start(tmp_path, cage__left=_box())
    mirrored = c.apply(mesh.mirror, "cage/right", id="flip", geometry="cage/left")
    right = mirrored.apply(surface.subd_evaluate, "skin/right", id="other", cage="cage/right", level=1)
    if use == "finer":
        c = right.apply(surface.subd_evaluate, "skin/left", cage="cage/left", level=1)
    elif use == "refined there":
        c = mirrored.apply(surface.subd_evaluate, "skin/left", cage="cage/left", level=1)
        c = c.apply(surface.subd_evaluate, "cage/right", id="other", level=1)
    elif use == "joined":
        c = mirrored.apply(mesh.combine, "both", a="cage/left", b="cage/right")
    elif use == "joined with another":
        c = mirrored.apply(source.load, "cap", id="cap", value=_add(c.library, "cap", _box(5, 6)))
        c = c.apply(mesh.combine, "capped", a="cage/left", b="cap")
    elif use == "mirrored back":
        c = right.apply(mesh.mirror, "skin/left", id="back", geometry="skin/right")
    elif use == "painted":
        c = mirrored.apply(shading.material_set, "material/skin", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        c = c.apply(shading.assign_material, "skin/left", geometry="cage/left", material="material/skin")
    elif use == "moved twice and frozen":
        c = c.apply(shape.transform, "skin/left", id="fit", geometry="cage/left", matrix=_shift(0.03))
        c = c.apply(shape.transform, "skin/left", id="on", matrix=_shift(-0.01)).freeze("on")
    elif use == "other faces":
        made = kata.algorithm.publish(c.library, rewoven, id="agent/rewoven", source="t", author="t", license="MIT")
        c = c.apply(made, "other", geometry="cage/left")
    else:
        c = _start(tmp_path / "large", cage__left=_quad(size=2.0))
        c = c.apply(shape.transform, "fitted", geometry="cage/left", matrix=np.diag([0.01, 0.5, 1.0, 1.0]).tolist())
    assert "cage/left" in kata.export_glb(c)[1]["skipped"]


@pytest.mark.parametrize("into", ["teeth", "smiling"])
def test_the_shape_of_a_morph_is_no_second_part(tmp_path: Path, into: str) -> None:
    # The jaw drops the teeth by more than their height.
    low = _quad(0.1).replace(point={"position": _quad(0.1).point["position"] - [0, 0.2, 0]})
    c = _start(tmp_path, teeth=_quad(0.1), low=low).apply(shape.morph, into, geometry="teeth", smile="low")
    assert "low" in kata.export_glb(c)[1]["skipped"]


def test_a_part_only_drawn_from_stays(tmp_path: Path) -> None:
    c = _start(tmp_path, cage=_box())
    drawn = kata.algorithm.publish(c.library, outline, id="agent/outline", source="t", author="t", license="MIT")
    assert "cage" in kata.export_glb(c.apply(drawn, "line", geometry="cage"))[1]["skipped"]


def test_a_right_side_made_on_in_a_new_slot_leaves_with_the_left_one(tmp_path: Path) -> None:
    c = _start(tmp_path, lock__left=_box()).apply(mesh.mirror, "raw/right", id="flip", geometry="lock/left")
    c = c.apply(surface.subd_evaluate, "lock/right", cage="raw/right", level=1)
    assert set(kata.export_glb(c)[1]["exported"].values()) == {"lock/left", "lock/right"}


def test_a_part_that_is_its_own_mirror_image_leaves_once(tmp_path: Path) -> None:
    middle = Geometry.polygons([[x, y, 0] for y in (0, 1, 2) for x in (-1, 0, 1)], [0, 1, 4, 3, 1, 2, 5, 4], 4)
    c = _start(tmp_path, bun=middle).apply(mesh.mirror, "flipped", geometry="bun")
    assert set(kata.export_glb(c)[1]["exported"]) == {"flipped"}


def test_a_part_moved_a_little_is_told_and_a_row_of_copies_leaves_whole(tmp_path: Path) -> None:
    first = _start(tmp_path, one=_box())
    moved = first.apply(shape.transform, "two", geometry="one", matrix=_shift(0.03))
    _, report = kata.export_glb(moved)
    assert report["skipped"].keys() == {"one"}
    (line,) = [line for line in report["warnings"] if line.startswith("left out")]
    assert "two is exported and one, which it was made from, is not" in line
    assert "c.apply(mesh.set_deliver, 'one', deliver=True)" in line
    both = moved.apply(mesh.set_deliver, "one", deliver=True)
    assert set(kata.export_glb(both)[1]["exported"]) == {"one", "two"}
    row = moved.apply(shape.transform, "three", id="more", geometry="one", matrix=_shift(0.06))
    assert set(kata.export_glb(row)[1]["exported"]) == {"one", "two", "three"}
    # Less than half of it in the same place, a single copy is another part.
    fine = first.apply(surface.subd_evaluate, "one", level=2)
    dense = fine["one"]
    assert isinstance(dense, Geometry)
    width = float(np.ptp(dense.point["position"][:, 0]))
    beside = fine.apply(shape.transform, "two", geometry="one", matrix=_shift(0.7 * width))
    assert set(kata.export_glb(beside)[1]["exported"]) == {"one", "two"}
    # A shape pulled from it twice is no row of copies.
    pulled = first
    for name, width in (("two", 1.1), ("three", 1.2)):
        matrix = np.diag([width, 1.0, 1.0, 1.0]).tolist()
        pulled = pulled.apply(shape.transform, name, id=name, geometry="one", matrix=matrix)
    assert "one" in kata.export_glb(pulled)[1]["skipped"]


@pytest.mark.parametrize("bare", [True, False])
def test_a_copy_that_is_held_back_does_not_stand_for_the_part(tmp_path: Path, *, bare: bool) -> None:
    part = _box() if bare else _skinned(_box(), _bones())
    c = _start(tmp_path, part=part, skeleton=_bones()).apply(mesh.set_deliver, "try", geometry="part", deliver=False)
    _, report = kata.export_glb(c)
    assert report["exported"]["part"] == "part"
    assert "'try' (step 'set_deliver') is a copy held back by deliver=False" in _suspects(report, "part")


def test_a_right_side_that_is_held_back_leaves_the_left_one(tmp_path: Path) -> None:
    c = _start(tmp_path, left=_box()).apply(mesh.mirror, "right", id="flip", geometry="left")
    _, report = kata.export_glb(c.apply(mesh.set_deliver, "right", deliver=False))
    assert report["exported"] == {"left": "left"}
    assert "'right' (step 'flip') is a copy held back by deliver=False" in _suspects(report, "left")


def test_a_later_stage_marked_in_its_own_slot_takes_the_earlier_one_along(tmp_path: Path) -> None:
    c = _start(tmp_path, raw=_box(), hat=_skinned(_box(1, 2), _bones()), skeleton=_bones())
    c = c.apply(shading.recompute_normals, "head", geometry="raw").apply(mesh.set_deliver, "head", deliver=False)
    _, report = kata.export_glb(c)
    assert report["exported"].keys() == {"hat", "skeleton"}
    assert any(line.startswith("left out: raw: each has no material") for line in report["warnings"])


def test_a_mirror_image_is_told_from_a_moved_copy() -> None:
    points = [[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0.5], [3, 0, 1]]
    part = Geometry.polygons(points, [0, 1, 2, 3, 1, 4, 2], [4, 3])
    turned = [[0, 0, 1, 5.0], [0, 1, 0, 0.2], [-1, 0, 0, 0.1], [0, 0, 0, 1]]
    assert is_mirrored(mesh.mirror(part)[0], part)
    assert is_mirrored(part.replace(point={"position": part.point["position"] * [-1, 1, 1]}), part)
    assert not is_mirrored(shape.transform(part, matrix=turned), part)
    assert not is_mirrored(part, part)


def rewoven(geometry: Geometry) -> Geometry:
    """Another mesh through the mirrored points."""
    faces = np.roll(geometry.corner["point"], 1)
    return Geometry.polygons(geometry.point["position"] * [-1, 1, 1], faces, 4)


def outline(geometry: Geometry) -> Geometry:
    """The first edge of a part, without faces."""
    return Geometry(point=dict(geometry.point), edge={"point": [[0, 1]]})


@pytest.mark.parametrize("how", ["weights", "offset", "mirror", "moved", "list", "agent", "frozen"])
def test_a_dressed_part_never_goes_missing(tmp_path: Path, how: str) -> None:
    bones = _bones()
    body = _skinned(_quad(size=0.3), bones, "chest")
    c = (
        _start(tmp_path, body=body, hat=_quad(0.5), skeleton=bones)
        .apply(shading.material_set, "material/skin", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.assign_material, "body", id="paint", material="material/skin")
    )
    if how in ("weights", "frozen"):
        c = c.apply(skin.transfer_weights, "hat", id="use", source="body")
        c = c.freeze("use") if how == "frozen" else c
    elif how == "offset":
        c = c.apply(surface.surface_offset, "dress", id="use", cage="body", distance_m=0.02)
    elif how == "mirror":
        c = c.apply(mesh.mirror, "twin", id="use", geometry="body")
    elif how == "moved":
        c = c.apply(shape.transform, "try", id="use", geometry="body", matrix=_shift(0.05))
    elif how == "list":
        c = c.apply(deform.resolve_clearance, "hat", id="use", obstacles=["body"])
    else:
        made = kata.algorithm.publish(c.library, beside, id="agent/beside", source="t", author="t", license="MIT")
        c = c.apply(made, "hat", id="use", ref="body")
    _, report = kata.export_glb(c)
    assert report["exported"]["body"] == "body"
    if how == "mirror":
        assert "body" in _both_sides(report)
    else:
        assert "'use'" in _suspects(report, "body")
        assert "deliver=False" in _suspects(report, "body")
    # Saying so ends the warning, and a mark says nothing of what is made from the part.
    for deliver in (True, False):
        _, report = kata.export_glb(c.apply(mesh.set_deliver, "body", deliver=deliver))
        assert ("body" in report["exported"]) is deliver
        assert not _suspects(report, "body")
        assert {"hat", "skeleton"} <= report["exported"].keys()


def beside(geometry: Geometry, ref: Geometry) -> Geometry:
    """Look at another part."""
    del ref
    return geometry


def alter(geometry: Geometry, how: str) -> Geometry:
    """A part changed in one way."""
    joint, weight = (geometry.point[name] for name in ("skin_joint", "skin_weight"))
    pair = {"skin_joint": np.hstack([joint, joint + 1])}
    columns: dict[str, dict[str, Any]] = {
        "morph": {"morph/eye.blink": geometry.point["morph/eye.blink"] * 0.5},
        "weights": pair | {"skin_weight": np.hstack([weight * 0.5, weight * 0.5])},
        "padded": pair | {"skin_weight": np.hstack([weight, weight * 0.0])},
        "joint": {"skin_joint": joint + 1},
        "no weights": {"skin_joint": None, "skin_weight": None},
        "no morph": {"morph/eye.blink": None},
    }
    if how in columns:
        return geometry.replace(point=columns[how])
    corners = geometry.corner["point"]
    corners = corners[::-1] if how == "turned" else corners[:3]
    made = Geometry.polygons(geometry.point["position"], corners, len(corners))
    kept = {name: rows for name, rows in geometry.point.items() if name != "id"}
    return made.replace(point=kept, whole=dict(geometry.whole))


def _painted(tmp_path: Path) -> kata.Character:
    bones = _bones()
    bent = _quad(size=0.3).point["position"] + np.diag([0.0, 0.0, 0.1, 0.0])[:, :3]
    raw = _skinned(_quad(size=0.3), bones).replace(
        point={"position": bent, "morph/eye.blink": [[0, 0.01, 0], [0, 0.02, 0], [0.01, 0, 0], [0, 0, 0.03]]}
    )
    return (
        _start(tmp_path, raw=raw, hat=_skinned(_quad(0.5), bones), skeleton=bones)
        .apply(shading.material_set, "material/a", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.material_set, "material/b", open_pbr={"base_color": [0.1, 0.8, 0.7]})
        .apply(shading.assign_material, "painted", id="paint", geometry="raw", material="material/a")
    )


def _alter(c: kata.Character) -> kata.Algorithm:
    return kata.algorithm.publish(c.library, alter, id="agent/alter", source="t", author="t", license="MIT")


def test_a_part_stays_when_it_was_copied_and_the_copy_still_is_the_same(tmp_path: Path) -> None:
    c = _painted(tmp_path)
    _, report = kata.export_glb(c)
    assert report["skipped"] == {"raw": "'painted' is the same part"}
    # Painted for the first time, it has lost nothing.
    assert not [row for row in report["manifest"] if row["kind"] == "suspect" and "raw" in f"{row}"]
    # Turned and moved in its own slot it still is, and so is one with room for more joints.
    turned = [[0, 0, 1, 0.3], [0, 1, 0, 0.2], [-1, 0, 0, 0.1], [0, 0, 0, 1]]
    placed = c.apply(shape.transform, "painted", id="place", matrix=turned)
    assert kata.export_glb(placed)[1]["skipped"] == {"raw": "'painted' is the same part"}
    padded = c.apply(_alter(c), "painted", id="pad", how="padded")
    assert kata.export_glb(padded)[1]["skipped"] == {"raw": "'painted' is the same part"}
    # Of a chain only the last one leaves, unless a mark is against it.
    chain = c.apply(shading.recompute_normals, "last", geometry="painted")
    skipped = {"raw": "'painted' is the same part", "painted": "'last' is the same part"}
    assert kata.export_glb(chain)[1]["skipped"] == skipped
    against = c.apply(mesh.set_deliver, "painted", deliver=False)
    assert "raw" in kata.export_glb(against)[1]["exported"]


@pytest.mark.parametrize(
    "how", ["morph", "weights", "joint", "no weights", "no morph", "turned", "cut", "scaled", "mirrored", "repainted"]
)
@pytest.mark.parametrize("where", ["in the new slot", "on the way there"])
def test_a_part_leaves_when_the_copy_became_another(tmp_path: Path, how: str, where: str) -> None:
    c = _painted(tmp_path)
    if where == "in the new slot":
        c = c.apply(shading.recompute_normals, "try", id="copy", geometry="painted")
    read = {} if where == "in the new slot" else {"geometry": "painted"}
    if how == "scaled":
        c = c.apply(shape.transform, "try", id="change", matrix=np.diag([1.1, 1.1, 1.1, 1.0]).tolist(), **read)
    elif how == "mirrored":
        c = c.apply(shape.transform, "try", id="change", matrix=np.diag([1.0, 1.0, -1.0, 1.0]).tolist(), **read)
    elif how == "repainted":
        c = c.apply(shading.assign_material, "try", id="change", material="material/b", **read)
    else:
        c = c.apply(_alter(c), "try", id="change", how=how, **read)
    _, report = kata.export_glb(c)
    assert {"painted", "try"} <= report["exported"].keys()
    if how == "mirrored" and where == "on the way there":
        assert "painted" in _both_sides(report)
    else:
        assert "may be a step on the way" in _suspects(report, "painted")


def test_a_copy_moved_elsewhere_leaves_beside_the_first(tmp_path: Path) -> None:
    c = _painted(tmp_path).apply(shape.transform, "other", id="copy", geometry="painted", matrix=_shift(1.0))
    _, report = kata.export_glb(c)
    assert {"painted", "other"} <= report["exported"].keys()
    assert "'other' (step 'copy')" in _suspects(report, "painted")


def test_a_slot_written_over_holds_nothing_of_what_went_in_before(tmp_path: Path) -> None:
    c = _painted(tmp_path).apply(shape.transform, "painted", id="over", geometry="hat", matrix=_shift(1.0))
    assert "raw" in kata.export_glb(c)[1]["exported"]


def test_materials_on_other_faces_are_told(tmp_path: Path) -> None:
    coat = _skinned(_two_quads(), _bones())
    c = (
        _start(tmp_path, coat=coat, skeleton=_bones())
        .apply(shading.material_set, "material/a", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.material_set, "material/b", open_pbr={"base_color": [0.1, 0.8, 0.7]})
        .apply(shading.assign_material, "coat", id="a", material="material/a")
        .apply(shading.assign_material, "coat2", id="b", geometry="coat", material="material/b", faces=[1])
    )
    _, report = kata.export_glb(c)
    assert report["skipped"] == {"coat": "'coat2' is the same part"}
    assert any("coat (now coat2)" in line and "materials on other faces" in line for line in report["warnings"])


def test_a_mark_holds_for_its_own_slot(tmp_path: Path) -> None:
    c = (
        _start(tmp_path, scrap=_quad())
        .apply(mesh.set_deliver, "scrap", deliver=False)
        .apply(shape.transform, "made", geometry="scrap", matrix=_shift(1.0))
    )
    _, report = kata.export_glb(c)
    assert isinstance(c["made"], Geometry)
    assert "deliver" not in c["made"].whole
    assert (report["exported"], report["skipped"]) == ({"made": "made"}, {"scrap": "whole['deliver'] is False"})
    # A later change of the marked slot keeps the mark.
    later = c.apply(shape.transform, "scrap", id="later", matrix=_shift(2.0))
    assert "scrap" in kata.export_glb(later)[1]["skipped"]


def test_frozen_and_plain_values_keep_only_their_own_marks(tmp_path: Path) -> None:
    c = (
        _start(tmp_path, scrap=_quad(), hat=_quad(3.0))
        .apply(mesh.set_deliver, "scrap", deliver=False)
        .apply(shape.transform, "made", id="make", geometry="scrap", matrix=_shift(1.0))
        .freeze("make")
        .apply(shape.transform, "scrap", id="later", matrix=_shift(2.0))
    )
    assert kata.export_glb(c)[1]["exported"].keys() == {"made", "hat"}
    # Changed further in its slot, a frozen part keeps what was said of it.
    own = c.apply(mesh.set_deliver, "made", deliver=False).apply(shape.transform, "made", id="on", matrix=_shift(1.0))
    assert kata.export_glb(own.freeze("on"))[1]["exported"].keys() == {"hat"}
    _, report = kata.export_glb(c.values)
    assert report["exported"].keys() == {"made", "hat"}
    assert report["skipped"].keys() == {"scrap"}


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("current", [None, "hide"])
def test_slot_mark_uses_the_latest_read_in_either_order(tmp_path: Path, current: str | None, *, reverse: bool) -> None:
    c = _start(tmp_path, raw=_quad().replace(whole={"deliver": True}))
    c = c.apply(shape.transform, "raw", id="move", matrix=_shift(0.02))
    c = c.apply(mesh.set_deliver, "raw", id="hide", deliver=False)
    now, old = kata.At("raw", current), kata.At("raw", "load_raw")
    if reverse:
        edited = c.apply(shape.morph, "raw", old=old, geometry=now)
    else:
        edited = c.apply(shape.morph, "raw", geometry=now, old=old)
    raw = edited["raw"]
    assert isinstance(raw, Geometry)
    assert raw.whole["deliver"] is False
    assert not kata.export_glb(edited)[1]["exported"]


def test_deliver_as_a_morph_name_does_not_set_a_mark(tmp_path: Path) -> None:
    c = _start(tmp_path, raw=_quad()).apply(shape.transform, "raw", matrix=_shift(0.02))
    c = c.apply(mesh.set_deliver, "raw", deliver=False)
    made = c.apply(shape.morph, "new", geometry="raw", deliver=kata.At("raw", "load_raw"))
    assert kata.export_glb(made)[1]["exported"] == {"new": "new"}


@pytest.mark.parametrize("group", [{"g": Live("raw")}, [kata.At("raw")]])
def test_delivery_through_keyed_and_sequence_reads(tmp_path: Path, group: object) -> None:
    @kata.algorithm.register(id="test.grouped")
    def moved(*, group: dict[str, Geometry] | list[Geometry]) -> Geometry:
        part = group["g"] if isinstance(group, dict) else group[0]
        return part.replace(point={"position": part.point["position"] + [0.02, 0, 0]})

    try:
        c = _start(tmp_path, raw=_quad()).apply(mesh.set_deliver, "raw", deliver=False)
        made = c.apply(moved, "new", group=group)
        assert kata.export_glb(made)[1]["exported"] == {"new": "new"}
        edited = c.apply(moved, "raw", group={"g": kata.At("raw")} if isinstance(group, dict) else group)
        assert not kata.export_glb(edited)[1]["exported"]
    finally:
        del kata.algorithm.TABLE[moved.id, moved.version]


def test_marks_on_an_edit_and_a_copy_do_not_alias_in_the_cache(tmp_path: Path) -> None:
    c = _start(tmp_path, raw=_quad()).apply(mesh.set_deliver, "raw", deliver=False)
    c = c.apply(source.load, "copy", value="raw")
    assert isinstance(c["copy"], Geometry)
    assert c["copy"].whole["deliver"] is False
    c = c.apply(shape.transform, "fresh", geometry="raw", matrix=_shift(1))
    c = c.apply(shape.transform, "raw", geometry=kata.At("raw"), matrix=_shift(1))
    assert isinstance(c["raw"], Geometry)
    assert c["raw"].whole["deliver"] is False
    assert isinstance(c["fresh"], Geometry)
    assert "deliver" not in c["fresh"].whole
    assert kata.export_glb(c)[1]["exported"] == {"fresh": "fresh"}


def test_hidden_reference_keeps_the_finished_source_in_a_pose_without_a_warning(tmp_path: Path) -> None:
    bones = _bones()
    c = _start(tmp_path, skeleton=bones, finished=_skinned(_quad(), bones), raw=_skinned(_quad(1), bones))
    c = c.apply(mesh.combine, "ref", a="finished", b="raw")
    assert set(kata.posed(c, bones)) == {"ref", "skeleton"}
    c = c.apply(mesh.set_deliver, "ref", deliver=False).apply(mesh.set_deliver, "raw", deliver=False)
    assert not _suspects(kata.export_glb(c)[1], "finished")
    assert set(kata.posed(c, bones)) == {"finished", "skeleton"}
    other = c.apply(surface.surface_offset, "layer", cage="finished", distance_m=0.02)
    warning = _suspects(kata.export_glb(other)[1], "finished")
    assert "'layer'" in warning
    assert "'ref'" not in warning


def test_pose_keeps_the_finished_part_that_lends_weights(tmp_path: Path) -> None:
    bones = _bones()
    c = _start(tmp_path, skeleton=bones, fitted=_skinned(_quad(), bones), trim=_quad(0.2))
    c = c.apply(skin.transfer_weights, "trim", source="fitted", method="closest")
    assert set(kata.posed(c, bones)) == {"fitted", "trim", "skeleton"}


def test_a_value_used_before_it_was_changed_is_still_finished(tmp_path: Path) -> None:
    c = _start(tmp_path, body=_quad()).apply(shape.transform, "cage", geometry="body", matrix=np.eye(4).tolist())
    assert set(c.made_into) == {"body"}
    changed = c.apply(shape.transform, "body", id="later", matrix=np.eye(4).tolist())
    assert changed.made_into == {}
    # A live read sees the change, so the cage is made from the body as it stands.
    live = c.apply(shape.transform, "cage", id="live", geometry=Live("body"), matrix=np.eye(4).tolist())
    later = live.apply(shape.transform, "body", id="later", matrix=np.eye(4).tolist())
    assert later.made_into == {"body": {"cage": "live"}}


def test_a_standard_part_name_keeps_a_part_in(tmp_path: Path) -> None:
    c = _start(tmp_path, body__skin=_quad(size=0.3)).apply(mesh.mirror, "cloth/top", geometry="body/skin")
    _, report = kata.export_glb(c)
    assert set(report["exported"]) == {"body.skin", "cloth.top"}
    assert not _suspects(report, "body/skin")
    # Joined into one part it would leave twice, and the report says so.
    bones = _bones()
    parts = {"cloth__top": _skinned(_quad(), bones), "cloth__skirt": _skinned(_quad(0.3), bones)}
    joined = _start(tmp_path / "two", **parts).apply(mesh.combine, "outfit", a="cloth/top", b="cloth/skirt")
    assert "all its points are also in outfit" in _suspects(kata.export_glb(joined)[1], "cloth/top")


def test_an_exported_part_that_looks_left_over_is_named(tmp_path: Path) -> None:
    bones = _bones()
    c = (
        _start(tmp_path, head__face=_skinned(_quad(), bones), old=_quad(), hair__front=_quad(0.03), skeleton=bones)
        .apply(shading.material_set, "material/skin", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.assign_material, "head/face", id="paint_face", material="material/skin")
        .apply(shading.assign_material, "hair/front", id="paint_hair", material="material/skin")
    )
    _, report = kata.export_glb(c)
    old = _suspects(report, "old")
    assert "no material" in old
    assert "same space as head/face" in old
    assert "deliver=False keeps it out" in old
    hair = _suspects(report, "hair/front")
    assert "no skin weights" in hair
    assert "transfer_weights" in hair
    assert "no material" not in hair
    meant = _suspects(kata.export_glb(c.apply(mesh.set_deliver, "old", deliver=True))[1], "old")
    assert meant.startswith("has no skin weights")
    done = c.apply(mesh.set_deliver, "old", deliver=False).apply(
        skin.transfer_weights, "hair/front", source="head/face"
    )
    assert not [row for row in kata.export_glb(done)[1]["manifest"] if row["kind"] == "suspect"]


def test_two_parts_in_one_place_are_told(tmp_path: Path) -> None:
    # A square of 0.1 has a diagonal of 0.141, so a hundredth of it is 1.4 mm.
    for off, told in ((0.0, "same space"), (0.001, "same space"), (0.004, "")):
        _, report = kata.export_glb(_start(tmp_path / str(off), one=_quad(), two=_quad(off)))
        assert told in _suspects(report, "one")
        assert bool(told) == bool(_suspects(report, "one"))


def test_the_report_maps_every_exported_name_to_its_slot(tmp_path: Path) -> None:
    line = Geometry(point={"id": [0, 1], "position": [[0, 0, 0], [0, 1, 0]]}, edge={"point": [[0, 1]]})
    c = (
        _start(tmp_path, coat=_two_quads(), line=line)
        .apply(shading.material_set, "material/a", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.material_set, "material/b", open_pbr={"base_color": [0.1, 0.8, 0.7]})
        .apply(shading.assign_material, "coat", id="a", material="material/a")
        .apply(shading.assign_material, "coat", id="b", material="material/b", faces=[1])
    )
    _, report = kata.export_glb(c)
    assert report["exported"] == {"coat.a": "coat", "coat.b": "coat"}
    # A curve is no mesh, so neither the file nor the preview says it holds one.
    shown, told = kata.map_for_export(c, "gltf")
    assert "line" not in shown
    assert told["exported"] == {"coat": "coat"}
    assert kata.export_usd(c)[1]["exported"] == {"coat": "coat", "line": "line"}


def _two_quads() -> Geometry:
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]]
    return Geometry.polygons(points, [[0, 1, 2, 3], [1, 4, 5, 2]], 4)


def test_made_into_follows_values_of_one_kind(tmp_path: Path) -> None:
    bones = _bones()
    c = _start(tmp_path, skeleton=bones, body=_skinned(_quad(), bones), hat=_quad(0.5))
    # Reading a skeleton makes no part of it, and reading a part no material.
    c = c.apply(skin.extend_joints, "body2", id="extend", geometry="body", skeleton="skeleton")
    c = c.apply(deform.resolve_clearance, "hat2", id="clear", geometry="hat", obstacles=["body", Live("body2")])
    assert c.made_into == {
        "body": {"body2": "extend", "hat2": "clear"},
        "body2": {"hat2": "clear"},
        "hat": {"hat2": "clear"},
    }
    # A step that writes the slot it reads beside another one leaves nothing of the first value to use.
    both = _start(tmp_path / "both", hat=_quad())
    parted = kata.algorithm.publish(both.library, split, id="agent/split", source="t", author="t", license="MIT")
    both = both.apply(parted, {"geometry": "hat", "rest": "rest"}, id="split")
    assert "rest" in both.values
    assert both.made_into == {}
    # Written again right after it was read, it is another value.
    at_once = _start(tmp_path / "once", hat=_quad()).apply(shape.transform, "copy", geometry="hat", matrix=_shift(1.0))
    assert at_once.apply(shape.transform, "hat", id="move", matrix=_shift(1.0)).made_into == {}
    again = c.apply(shape.transform, "hat", id="move", matrix=_shift(1.0))
    assert "hat" not in again.made_into
    assert [making.step.id for making in again.making("hat")] == ["move", "load_hat"]
    assert next(again.making("hat2")).reads.keys() == {"hat", "body", "body2"}
    # A frozen step runs nothing upstream: the hat it read is gone, and is not computed again to tell.
    kept = next(again.freeze("clear").making("hat2")).reads
    assert [kept[slot]() is None for slot in ("hat", "body", "body2")] == [True, False, False]
    on = c.apply(shape.transform, "hat2", id="on", matrix=_shift(1.0)).freeze("on")
    assert [making.value() is None for making in on.making("hat2")] == [False, True]


def split(geometry: Geometry) -> dict[str, Geometry]:
    """A part and what is left of it."""
    return {"geometry": geometry, "rest": geometry}


def test_the_same_part_is_turned_and_moved_but_not_scaled_mirrored_or_cut() -> None:
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.5], [2, 0, 1], [0, 3, 1]], float) * 0.1
    part = Geometry.polygons(points, [0, 1, 2, 3, 4, 5], [3, 3])
    turned = [[0, 0, 1, 5.0], [0, 1, 0, 0.2], [-1, 0, 0, 0.1], [0, 0, 0, 1]]
    assert is_same(shape.transform(part, matrix=turned), part)
    for scales in ([1.001, 1.001, 1.001, 1], [-1, 1, 1, 1], [-1, -1, -1, 1]):
        other = part.replace(point={"position": points * scales[:3]})
        assert not is_same(other, part)
    assert not is_same(Geometry.polygons(points, [0, 1, 2, 3, 4, 5], [6]), part)
    assert not is_same(Geometry.polygons([*points, [9, 9, 9]], [0, 1, 2, 3, 4, 5], [3, 3]), part)


def test_one_skeleton_leaves(tmp_path: Path) -> None:
    c = _start(tmp_path, rig__raw=_bones(), part=_quad())
    c = c.apply(rig.rename_joints, "rig/final", id="rename", skeleton="rig/raw", names={"head": "skull"})
    _, report = kata.export_glb(c)
    assert report["exported"]["skeleton"] == "rig/final"
    assert report["skipped"] == {"rig/raw": "used for 'rig/final' (step 'rename')"}
    two = c.apply(rig.append_chains, "spare", chains=[[("root", [0, 0, 0])]])
    with pytest.raises(ValueError, match=r"'rig/final', 'spare'.*write the one to export to 'skeleton'"):
        kata.export_glb(two)
    # Materials need no skeleton.
    assert kata.export_mtlx(two)[1]["skipped"] == {}
    # Two pieces made on one skeleton bring it twice.
    twice = _start(tmp_path / "twice", a__rig=_bones(), b__rig=_bones(), part=_quad())
    assert kata.export_glb(twice)[1]["skipped"] == {"a/rig": "'b/rig' has the same joints in the same places"}


@pytest.mark.parametrize("saved", [False, True])
def test_pose_with_a_spare_rig_uses_the_requested_rig_only(tmp_path: Path, *, saved: bool) -> None:
    rest = _bones()
    piece = _skinned(_quad(), rest)
    c = _start(tmp_path, rig__final=rest, piece=piece)
    c = c.apply(rig.pose_skeleton, "bent", skeleton="rig/final", turns={"head": {"axis": [0, 0, 1], "degrees": 90}})
    if saved:
        c = c.apply(skin.pose_skin, "sample", geometry="piece", skeleton="bent")
    bent = c["bent"]
    assert isinstance(bent, Skeleton)
    expected = skin.pose_skin(piece, bent)
    spare = [[("foreign_root", [0, 0, 0])]]
    for slot in ("spare", "skeleton"):
        two = c.apply(rig.append_chains, slot, chains=spare)
        posed = kata.posed(two, bent)
        assert {key for key, item in posed.items() if isinstance(item, Geometry)} == {"piece"}
        assert posed[slot] is two[slot]
        assert isinstance(posed["piece"], Geometry)
        np.testing.assert_array_equal(posed["piece"].point["position"], expected.point["position"])
        assert kata.posed(dict(two.values), bent).keys() == two.values.keys()
        if slot == "spare":
            with pytest.raises(ValueError, match="a file holds one skeleton"):
                kata.export_glb(two)


def test_a_baked_pose_taken_for_the_finished_skeleton_is_told(tmp_path: Path) -> None:
    turn = {"head": {"axis": [0, 0, 1], "degrees": 60}}
    c = _start(tmp_path, rig__body=_bones(), part=_quad())
    c = c.apply(rig.pose_skeleton, "test/a", id="bake", skeleton="rig/body", turns=turn, bake=True)
    _, report = kata.export_glb(c)
    assert report["exported"]["skeleton"] == "test/a"
    assert any("stands differently from 'rig/body'" in line and "'skeleton'" in line for line in report["warnings"])
    more = _start(tmp_path / "more", rig__body=_bones(), part=_quad())
    more = more.apply(
        rig.append_chains, "rig/all", skeleton="rig/body", parent="head", chains=[[("eye.L", [0, 1.6, 0])]]
    )
    assert not [line for line in kata.export_glb(more)[1]["warnings"] if "stands differently" in line]


def test_the_slot_skeleton_leaves_whatever_else_was_made_from_it(tmp_path: Path) -> None:
    c = _start(tmp_path, skeleton=_bones(), part=_quad())
    c = c.apply(rig.append_chains, "rig/more", skeleton="skeleton", parent="head", chains=[[("eye.L", [0, 1.6, 0])]])
    _, report = kata.export_glb(c)
    assert report["exported"]["skeleton"] == "skeleton"
    assert any("'rig/more' was made from it and also has eye.L" in line for line in report["warnings"])


@pytest.mark.parametrize("slot", ["skeleton", "rig/final"])
def test_a_test_pose_is_only_a_look(tmp_path: Path, slot: str) -> None:
    bones = _bones()
    c = _start(tmp_path, body=_skinned(_quad(size=0.3), bones), **{slot.replace("/", "__"): bones})
    plain = kata.export_glb(c)[0]
    turn = {"head": {"axis": [0, 0, 1], "degrees": 60}}
    c = c.apply(rig.pose_skeleton, "test/a", skeleton=slot, turns=turn)
    c = c.apply(rig.pose_skeleton, "test/b", skeleton=slot, turns={"chest": turn["head"]})
    c = c.apply(skin.pose_skin, "test/body", id="look", geometry="body", skeleton="test/a")
    data, report = kata.export_glb(c)
    assert report["exported"] == {"body": "body", "skeleton": slot}
    assert "stand off their bind" in report["skipped"]["test/a"]
    assert report["skipped"]["test/body"] == "'body' in the pose of 'test/a' (step 'look')"
    bent = c["test/a"]
    sample = c["test/body"]
    assert isinstance(bent, Skeleton)
    assert isinstance(sample, Geometry)
    posed = kata.posed(c, bent)
    assert "test/body" not in posed
    extended = rig.append_chains(bones, parent="head", chains=[[("extra", [0, 1.6, 0])]])
    assert "test/body" not in kata.posed(c, rig.pose_skeleton(extended, turns=turn))
    assert "test/body" in kata.posed(dict(c.values), bent)
    assert isinstance(posed["body"], Geometry)
    np.testing.assert_array_equal(posed["body"].point["position"], sample.point["position"])
    assert not _suspects(report, "body")
    assert data == plain
    # A pose that happens not to move the part is still no later version of it.
    c = c.apply(rig.pose_skeleton, "test/c", skeleton=slot, turns={"hand.L": turn["head"]})
    c = c.apply(skin.pose_skin, "test/still", geometry="body", skeleton="test/c")
    assert kata.export_glb(c)[1]["exported"] == {"body": "body", "skeleton": slot}
    used = c.apply(mesh.mirror, "other", geometry="body")
    assert kata.export_glb(used)[1]["exported"] == {"body": "body", "other": "other", "skeleton": slot}
    # Posed in place there is no other one to export.
    own = c.apply(skin.pose_skin, "body", skeleton="test/a")
    assert "body" in kata.export_glb(own)[1]["exported"]
    # A pose baked into the rest is no look: the skeleton that leaves stands in it.
    baked = c.apply(rig.pose_skeleton, slot, id="bake", turns=turn, bake=True)
    _, report = kata.export_glb(baked)
    assert "test.body" in report["exported"]
    # The same sample is at rest on a rig with this pose baked into its bind matrices.
    new_rest = baked[slot]
    assert isinstance(new_rest, Skeleton)
    assert "test/body" in kata.posed(c, new_rest)


def test_a_piece_keeps_its_materials_under_a_prefix(tmp_path: Path) -> None:
    pixels = np.full((2, 2, 3), 200, np.uint8)
    uv = _quad().replace(corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 1]]})
    piece = (
        _start(tmp_path, front=uv, image__lock=Image(pixels))
        .apply(shading.material_set, "material/hair", open_pbr={"base_color": {"image": "image/lock"}})
        .apply(shading.assign_material, "front", id="paint", material="material/hair")
    )
    shared = piece.share("piece", source="t", author="t", license="MIT")
    c = kata.Character(piece.library).use(shared, id="one", prefix="a").use(shared, id="two", prefix="b/c")
    assert set(c.values) == {
        *("a/front", "material/a/hair", "image/a/lock"),
        *("b/c/front", "material/b/c/hair", "image/b/c/lock"),
    }
    for data, report in (kata.export_glb(c), kata.export_usd(c)):
        assert len(report["exported"]) == len(["a", "b"])
        assert data
    (tmp_path / "out.glb").write_bytes(kata.export_glb(c)[0])
    back = kata.io.external.read(tmp_path / "out.glb")[0]
    assert sum(isinstance(held, Image) for held in back.values()) == len(["a", "b"])
    # A nested use puts its own prefix behind.
    outer = c.share("outer", source="t", author="t", license="MIT")
    nested = kata.Character(piece.library).use(outer, id="n", prefix="n")
    front = nested["n/a/front"]
    assert isinstance(front, Geometry)
    assert front.whole["materials"] == ("material/n/a/hair",)


def test_an_outer_material_follows_where_the_use_puts_it(tmp_path: Path) -> None:
    piece = (
        _start(tmp_path, part=_quad())
        .apply(shading.material_set, "material/mine", open_pbr={"base_color": [1.0, 0.0, 0.0]})
        .apply(shading.assign_material, "part", id="paint", material="material/ext")
    )
    about: dict[str, Any] = {"source": "t", "author": "t", "license": "MIT"}
    shared = piece.share("piece", outer={"material/ext": {"default": "material/skin"}}, **about)
    host = kata.Character(piece.library).apply(
        shading.material_set, "material/skin", open_pbr={"base_color": [0, 1, 0]}
    )
    host = host.apply(shading.material_set, "material/red", id="red", open_pbr={"base_color": [1, 0, 0]})
    default = host.use(shared, prefix="a")["a/part"]
    given = host.use(shared, prefix="a", outer={"material/ext": "material/red"})["a/part"]
    assert isinstance(default, Geometry)
    assert isinstance(given, Geometry)
    assert (default.whole["materials"], given.whole["materials"]) == (("material/skin",), ("material/red",))


def test_a_part_that_arrives_with_its_look_exports_under_a_prefix(tmp_path: Path) -> None:
    part = _quad().replace(
        corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 1]]},
        face={"material": np.zeros(1, np.uint16)},
        whole={"materials": ("material/skin",)},
    )
    look = Data({"open_pbr": {"base_color": {"image": "image/skin"}}})
    pixels = Image(np.full((2, 2, 3), 200, np.uint8))
    piece = _start(tmp_path, part=part, material__skin=look, image__skin=pixels)
    shared = piece.share("own", source="t", author="t", license="MIT")
    used = kata.Character(piece.library).use(shared, prefix="left")
    (tmp_path / "out.glb").write_bytes(kata.export_glb(used)[0])
    back = kata.io.external.read(tmp_path / "out.glb")[0]
    assert [slot for slot, held in back.items() if isinstance(held, Image)]
    assert kata.export_usd(used)[1]["exported"]


def test_a_material_that_only_the_code_of_a_step_names_is_told(tmp_path: Path) -> None:
    @kata.algorithm.register(id="deliver.painted")
    def painted(geometry: Geometry) -> Geometry:
        return geometry.replace(whole={"materials": ("material/skin",)})

    piece = _start(tmp_path, part=_quad()).apply(painted, "part")
    piece = piece.apply(shading.material_set, "material/skin", open_pbr={"base_color": [1.0, 0.0, 0.0]})
    shared = piece.share("own", source="t", author="t", license="MIT")
    used = kata.Character(piece.library).use(shared, prefix="q")
    with pytest.raises(ValueError, match=r"'material/skin'; available: \['material/q/skin'\].*prefix.*slot_parameters"):
        kata.export_glb(used)


def test_a_use_that_writes_over_earlier_work_is_told(tmp_path: Path) -> None:
    piece = _start(tmp_path, part=_quad())
    about: dict[str, Any] = {"source": "t", "author": "t", "license": "MIT"}
    shared = piece.share("piece", **about)
    c = kata.Character(piece.library).use(shared, id="one", prefix="a")
    with pytest.warns(kata.StepWarning, match="two: writes a/part over what 'one' wrote there"):
        twice = c.use(shared, id="two", prefix="a")
    assert [line for line in twice.warnings if line.startswith("two: writes a/part")]
    apart = c.use(shared, id="two", prefix="b").apply(shape.transform, "a/part", matrix=_shift(1.0))
    assert not apart.warnings
    # An outer slot is meant to be written.
    outer = piece.share("outer", outer={"part": {"default": "a/part"}}, **about)
    assert not c.use(outer, id="on").warnings


def test_pending_steps_are_told(tmp_path: Path) -> None:
    c = _start(tmp_path, body=_quad(), hat=_quad(0.2))
    bare = Library(tmp_path / "bare")
    _add(bare, "body", _quad())
    with pytest.warns(kata.StepWarning):
        half = kata.Character(bare).changed(c.recipe)
    _, report = kata.export_glb(half)
    assert report["exported"] == {"body": "body"}
    assert any("load_hat" in line and "pending" in line for line in report["warnings"])


def test_vrm_reads_standard_names_as_they_are(tmp_path: Path) -> None:
    bones = _bones()
    morphs = {"morph/eye.blink": np.full((4, 3), 0.01), "morph/eye.smile.L": np.full((4, 3), 0.02)}
    face = _skinned(_quad(), bones).replace(point={**morphs, "morph/eye.smile.R": np.full((4, 3), 0.03)})
    lid = _skinned(_quad(0.2), bones).replace(point=morphs)
    values: dict[str, Value] = {"skeleton": bones, "head/face": face, "eye/lid": lid}
    data, report = kata.export_vrm(values, meta=META)
    (tmp_path / "out.vrm").write_bytes(data)
    back = kata.io.external.read(tmp_path / "out.vrm")[0]["mapping"]
    assert isinstance(back, Data)
    mapping = back.to_plain()
    assert mapping["bones"] == {name: name for name in bones.names}
    binds = {
        name: {(row["part"], row["morph"]) for row in (rows["morphs"] if isinstance(rows, dict) else rows)}
        for name, rows in mapping["expressions"].items()
    }
    assert binds["eye.blink"] == {("head.face", "eye.blink"), ("eye.lid", "eye.blink")}
    # One name stands for both sides where only the sides were made.
    assert binds["eye.smile"] == {
        ("head.face", "eye.smile.L"),
        ("head.face", "eye.smile.R"),
        ("eye.lid", "eye.smile.L"),
    }
    assert any("humanoid bones without a joint" in line and "finger.L.index.01" in line for line in report["defaults"])

    # A section that is given is taken as given.
    own: dict[str, Any] = {"expressions": {"happy": [{"part": "head.face", "morph": "eye.blink", "weight": 0.5}]}}
    data, _ = kata.export_vrm(values, meta=META, mapping=own)
    (tmp_path / "own.vrm").write_bytes(data)
    back = kata.io.external.read(tmp_path / "own.vrm")[0]["mapping"]
    assert isinstance(back, Data)
    assert list(back.to_plain()["expressions"]) == ["happy"]
    assert back.to_plain()["bones"] == mapping["bones"]

    without_chest = {name: name for name in bones.names if name != "chest"}
    data, _ = kata.export_vrm(values, meta=META, mapping={"bones": without_chest})
    (tmp_path / "bones.vrm").write_bytes(data)
    back = kata.io.external.read(tmp_path / "bones.vrm")[0]["mapping"]
    assert isinstance(back, Data)
    assert back.to_plain()["bones"] == without_chest

    other = rig.rename_joints(bones, names={"pelvis": "hips", "thigh.L": "thigh.l"})
    with pytest.raises(ValueError, match=r"pelvis \(hips\), thigh\.L.*rig\.rename_joints"):
        kata.export_vrm({"skeleton": other}, meta=META)


def _expressions(tmp_path: Path, *morphs: str, **more: Value) -> tuple[dict[str, Any], dict[str, Any]]:
    bones = _bones()
    face = _skinned(_quad(), bones).replace(point={f"morph/{name}": np.full((4, 3), 0.01) for name in morphs})
    data, report = kata.export_vrm({"skeleton": bones, "head/face": face, **more}, meta=META)
    (tmp_path / "out.vrm").write_bytes(data)
    back = kata.io.external.read(tmp_path / "out.vrm")[0]["mapping"]
    assert isinstance(back, Data)
    found = back.to_plain().get("expressions", {})
    return {
        name: {row["morph"]: row["weight"] for row in (rows["morphs"] if isinstance(rows, dict) else rows)}
        for name, rows in found.items()
    }, report


def test_the_report_names_morphs_that_nothing_drives(tmp_path: Path) -> None:
    found, report = _expressions(tmp_path, "blink", "eye.blink.L", "eye.blink_arc.L", "expression.lift", "happy")
    # One eye is no blink, and internal morphs are driven by the rig.
    assert found == {"eye.blink.L": {"eye.blink.L": 1.0}, "happy": {"happy": 1.0}}
    assert any("eye.blink is left out, as only eye.blink.L was made" in line for line in report["defaults"])
    (line,) = [line for line in report["warnings"] if "no expression drives" in line]
    assert "drives blink;" in line


def test_expressions_made_of_several_morphs(tmp_path: Path) -> None:
    half = {"morphs": [{"slot": "head.face", "morph": "eye.blink", "weight": 0.5}], "joints": {}}
    gone = {"morphs": [{"slot": "head.face", "morph": "nope", "weight": 1.0}], "joints": {"head": {}}}
    held = Data({"eye.half": half, "odd": gone, "eye.blink_arc.L": half})
    names = ("eye.blink", "brow.up", "mouth.smile", "mouth.open_smile")
    found, report = _expressions(tmp_path, *names, expression=held)
    assert found["eye.half"] == {"eye.blink": 0.5}
    assert not [name for name in found if name.endswith("eye.blink_arc.L")]
    # `relaxed` is eye.half, mouth.smile and brow.up by the protocol's shares.
    assert found["relaxed"] == pytest.approx({"eye.blink": 0.5, "mouth.smile": 0.6, "brow.up": 0.2})
    assert "happy" not in found
    told = "\n".join(report["defaults"])
    assert "happy is left out, as it also needs eye.smile" in told
    assert "odd lacks nope" in told
    assert "joint turns of odd" in told


def test_a_part_an_expression_names_moves_by_its_own_weight(tmp_path: Path) -> None:
    bones = _bones()
    moved = {"morph/eye.smile": np.full((4, 3), 0.01)}
    slots = {"head/face": 0.0, "eye/lid": 0.2, "eye/line": 0.4}
    values: dict[str, Value] = {
        "skeleton": bones,
        **{slot: _skinned(_quad(x), bones).replace(point=moved) for slot, x in slots.items()},
    }
    rows = [{"slot": slot, "morph": "eye.smile", "weight": w} for slot, w in (("head.face", 1.0), ("eye/lid", 0.25))]
    loose = [{"morph": "eye.smile", "weight": 0.5}]
    held = {"eye.smile": {"morphs": rows, "joints": {}}, "eye.half": {"morphs": loose, "joints": {}}}
    data, report = kata.export_vrm({**values, "expression": Data(held)}, meta=META)
    (tmp_path / "out.vrm").write_bytes(data)
    back = kata.io.external.read(tmp_path / "out.vrm")[0]["mapping"]
    assert isinstance(back, Data)
    found = {
        name: {row["part"]: row["weight"] for row in rows} for name, rows in back.to_plain()["expressions"].items()
    }
    # The line is not named, so it goes with the first.
    assert found["eye.smile"] == {"head.face": 1.0, "eye.lid": 0.25, "eye.line": 1.0}
    assert found["eye.half"] == {"head.face": 0.5, "eye.lid": 0.5, "eye.line": 0.5}
    assert any("mapping.expressions: from names: eye.smile, eye.half" in line for line in report["defaults"])
    with pytest.raises(ValueError, match=r"slot expression needs .* not the whole report"):
        kata.export_vrm({**values, "expression": Data({"design": {}, "expression_binds": held})}, meta=META)


def test_spec_lists_the_standard_names() -> None:
    names = kata.spec("standard")
    assert names["parts"]["head.face"] == ["head/face"]
    assert "hair/front" in names["parts"]["hair"]
    assert "body" not in [slot for slots in names["parts"].values() for slot in slots]
    assert "eye" in names["sided_parts"]
    assert "upper_arm.L" in names["joints"]
    assert "eye.blink" in names["expressions"]["eye"]
    assert "eye.L.inner" in names["landmarks"]["head"]
    assert any('kata.spec("standard")' in text for text in kata.spec("spec", search="standard names")["found"])


@pytest.mark.parametrize("export", ["glb", "vrm", "usd", "usd all", "mtlx", "map", "render"])
def test_what_is_no_value_is_refused_and_not_left_out_in_silence(export: str) -> None:
    part = _box()
    calls: dict[str, Callable[[dict[str, Any]], Any]] = {
        "glb": kata.export_glb,
        "vrm": lambda held: kata.export_vrm(held, meta=META),
        "usd": kata.export_usd,
        "usd all": lambda held: kata.export_usd(held, include_non_deliver=True),
        "mtlx": kata.export_mtlx,
        "map": lambda held: kata.map_for_export(held, "gltf"),
        "render": lambda held: kata.render(held, [0, 0]),
    }
    held: dict[str, Any] = {"left": part, "right": mesh.mirror(part)}
    with pytest.raises(TypeError, match=r"'right' holds a pair, a value with its report.*give its first item"):
        calls[export](held)
    with pytest.raises(TypeError, match="'skeleton' holds a pair"):
        calls[export]({"left": part, "skeleton": mesh.mirror(_bones())})
    with pytest.raises(TypeError, match=r"'material/skin' holds a dict.*wrap plain data as kata\.Data"):
        calls[export]({"left": part, "material/skin": {"open_pbr": {}}})


def test_clothes_made_from_a_posed_body_leave_with_it(tmp_path: Path) -> None:
    bones = _bones()
    c = _start(tmp_path, body=_skinned(_quad(size=0.3), bones), skeleton=bones)
    c = c.apply(rig.pose_skeleton, "test/a", skeleton="skeleton", turns={"head": {"z": 60}})
    c = c.apply(skin.pose_skin, "outfit/cape", id="start", geometry="body", skeleton="test/a")
    cape = c["outfit/cape"]
    assert isinstance(cape, Geometry)
    ids = cape.point["id"][:2].tolist()
    c = c.apply(shape.offset, "outfit/cape", id="shape", ids=ids, delta=[0, 0, 0.2], frame="world")
    c = c.apply(skin.bind_rigid, "outfit/cape", id="bind", skeleton=kata.Live("skeleton"), joint="head")
    assert "outfit/cape" in kata.export_glb(c)[1]["exported"].values()
    at_rest = kata.posed(c, turns={"head": {"z": 0}})
    assert "outfit/cape" in at_rest
