"""What a character exports when nothing was marked: finished parts, the one skeleton, standard names."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata import Data, Geometry, Image, Library, Live, Skeleton
from kata.algorithms import deform, mesh, rig, shading, shape, skin, source, surface

if TYPE_CHECKING:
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
    c = _start(tmp_path, body=_quad(0.1, size=0.3)).apply(mesh.mirror, "other", id="flip", geometry="body")
    _, report = kata.export_glb(c)
    assert report["skipped"] == {"body": "bare and used for 'other' (step 'flip')"}
    line = next(line for line in report["warnings"] if line.startswith("left out"))
    assert "body" in line
    assert "deliver=True" in line
    many = _start(tmp_path / "many", **{f"p{k}": _quad(k) for k in range(10)})
    many = many.apply(deform.resolve_clearance, "p9", obstacles=[f"p{k}" for k in range(9)])
    line = next(line for line in kata.export_glb(many)[1]["warnings"] if line.startswith("left out"))
    # The last made comes first.
    assert line.index("p8") < line.index("p1")
    assert "p1, 1 more" in line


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


def test_a_part_stays_when_a_later_one_holds_all_of_it(tmp_path: Path) -> None:
    bones = _bones()
    raw = _skinned(_quad(size=0.3), bones).replace(point={"morph/eye.blink": np.full((4, 3), 0.01)})
    c = (
        _start(tmp_path, raw=raw, hat=_skinned(_quad(0.5), bones), skeleton=bones)
        .apply(shading.material_set, "material/a", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.material_set, "material/b", open_pbr={"base_color": [0.1, 0.8, 0.7]})
        .apply(shading.assign_material, "painted", id="paint", geometry="raw", material="material/a")
    )
    _, report = kata.export_glb(c)
    assert report["skipped"] == {"raw": "'painted' holds all of it"}
    assert not _suspects(report, "raw")
    one = c.apply(mesh.combine, "whole", id="join", a="painted", b="hat")
    assert kata.export_glb(one)[1]["skipped"] == dict.fromkeys(["raw", "hat"], "'whole' holds all of it") | {
        "raw": "'painted' holds all of it",
        "painted": "'whole' holds all of it",
    }
    # Another material, a part of it, or a mark against the later one: something would be missed.
    other = c.apply(shading.assign_material, "again", geometry="painted", material="material/b")
    assert {"painted", "again"} <= kata.export_glb(other)[1]["exported"].keys()
    assert "painted" in kata.export_glb(c.apply(_without_weights(c), "bare", geometry="painted"))[1]["exported"]
    against = c.apply(mesh.set_deliver, "painted", deliver=False)
    assert "raw" in kata.export_glb(against)[1]["exported"]


def _without_weights(c: kata.Character) -> kata.Algorithm:
    return kata.algorithm.publish(c.library, unbind, id="agent/unbind", source="t", author="t", license="MIT")


def unbind(geometry: Geometry) -> Geometry:
    """Drop the weights."""
    return geometry.replace(point={"skin_joint": None, "skin_weight": None})


def test_a_slot_changed_further_is_the_later_version_of_what_went_into_it(tmp_path: Path) -> None:
    raw = _skinned(_quad(size=0.3), _bones())
    c = (
        _start(tmp_path, raw=raw, hat=_skinned(_quad(2.0), _bones()))
        .apply(shading.material_set, "material/a", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.assign_material, "body", id="paint", geometry="raw", material="material/a")
        .apply(shape.transform, "body", id="place", matrix=_shift(1.0))
    )
    assert kata.export_glb(c)[1]["skipped"] == {"raw": "'body' holds all of it"}
    # Written over by something else, the slot holds none of it any more.
    over = c.apply(shape.transform, "body", id="over", geometry="hat", matrix=_shift(1.0))
    assert "raw" in kata.export_glb(over)[1]["exported"]
    # Stripped bare and used up in turn, it stays, and nothing holds the first one.
    made = kata.algorithm.publish(c.library, strip, id="agent/strip", source="t", author="t", license="MIT")
    worn = c.apply(made, "body", id="strip").apply(shape.transform, "x", geometry="body", matrix=_shift(1.0))
    assert {"raw", "x"} <= kata.export_glb(worn)[1]["exported"].keys()


def strip(geometry: Geometry) -> Geometry:
    """Drop the material and the weights."""
    bare = geometry.replace(point={"skin_joint": None, "skin_weight": None}, face={"material": None})
    return Geometry(bare.point, bare.corner, bare.face, bare.edge)


def test_a_mark_holds_for_its_own_slot(tmp_path: Path) -> None:
    c = (
        _start(tmp_path, scrap=_quad())
        .apply(mesh.set_deliver, "scrap", deliver=False)
        .apply(shape.transform, "made", geometry="scrap", matrix=_shift(1.0))
    )
    _, report = kata.export_glb(c)
    assert (report["exported"], report["skipped"]) == ({"made": "made"}, {"scrap": "whole['deliver'] is False"})
    # A later change of the marked slot keeps the mark.
    later = c.apply(shape.transform, "scrap", id="later", matrix=_shift(2.0))
    assert "scrap" in kata.export_glb(later)[1]["skipped"]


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
    assert "'outfit' holds all of it" in _suspects(kata.export_glb(joined)[1], "cloth/top")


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
    # Read in the very step after it was last written, and not once it is written again.
    again = c.apply(shape.transform, "hat", id="move", matrix=_shift(1.0))
    assert "hat" not in again.made_into
    assert [making.step.id for making in again.making("hat")] == ["move", "load_hat"]
    assert next(again.making("hat2")).reads.keys() == {"hat", "body", "body2"}
    # A frozen step runs nothing upstream: the hat it read is gone, and is not computed again to tell.
    assert next(again.freeze("clear").making("hat2")).reads.keys() == {"body", "body2"}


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
    binds = {name: {(row["part"], row["morph"]) for row in rows} for name, rows in mapping["expressions"].items()}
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
    return {name: {row["morph"]: row["weight"] for row in rows} for name, rows in found.items()}, report


def test_the_report_names_morphs_that_nothing_drives(tmp_path: Path) -> None:
    found, report = _expressions(tmp_path, "blink", "eye.blink.L", "eye.blink_arc.L", "response.lift", "happy")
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


def test_spec_lists_the_standard_names() -> None:
    names = kata.spec("standard")
    assert names["parts"]["head.face"] == ["head/face"]
    assert "hair/front" in names["parts"]["hair"]
    assert "body" not in [slot for slots in names["parts"].values() for slot in slots]
    assert "eye" in names["sided_parts"]
    assert "upper_arm.L" in names["joints"]
    assert "eye.blink" in names["expressions"]["eye"]
    assert "eye.L.inner" in names["landmarks"]["head"]
    assert any(row["name"] == "kata.spec" for row in kata.spec(search="standard names")["api"])
