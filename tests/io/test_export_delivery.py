"""What a character exports when nothing was marked: finished parts, the one skeleton, standard names."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata import Data, Geometry, Library, Live, Skeleton
from kata.algorithms import mesh, rig, shading, shape, skin, source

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


def test_work_in_progress_stays_and_finished_parts_leave(tmp_path: Path) -> None:
    c = (
        _start(tmp_path, ref__raw=_quad())
        .apply(mesh.weld, "ref/head", id="weld", geometry="ref/raw")
        .apply(shape.transform, "mine/head", id="fit", geometry="ref/head", matrix=np.eye(4).tolist())
        .apply(shape.transform, "mine/head", id="polish", matrix=np.eye(4).tolist())
    )
    _, report = kata.export_glb(c)
    assert report["exported"] == {"mine.head": "mine/head"}
    assert report["skipped"] == {
        "ref/raw": "used for 'ref/head' (step 'weld')",
        "ref/head": "used for 'mine/head' (step 'fit')",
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


def test_a_value_used_before_it_was_changed_is_still_finished(tmp_path: Path) -> None:
    c = _start(tmp_path, body=_quad()).apply(shape.transform, "cage", geometry="body", matrix=np.eye(4).tolist())
    assert set(c.made_into) == {"body"}
    changed = c.apply(shape.transform, "body", id="later", matrix=np.eye(4).tolist())
    assert changed.made_into == {}
    # A live read sees the change, so the cage is made from the body as it stands.
    live = c.apply(shape.transform, "cage", id="live", geometry=Live("body"), matrix=np.eye(4).tolist())
    later = live.apply(shape.transform, "body", id="later", matrix=np.eye(4).tolist())
    assert later.made_into == {"body": {"cage": "live"}}


def test_a_standard_part_name_or_set_deliver_settles_it(tmp_path: Path) -> None:
    bones = _bones()
    body = _skinned(_quad(size=0.3), bones, "chest")
    c = _start(tmp_path, body__skin=body, cloth__top=_quad(0.01), skeleton=bones).apply(
        skin.transfer_weights, "cloth/top", id="weigh", source="body/skin"
    )
    _, report = kata.export_glb(c)
    assert set(report["exported"]) == {"body.skin", "cloth.top", "skeleton"}
    assert any("body.skin: exported for its standard name" in line and "weigh" in line for line in report["defaults"])

    off = c.apply(mesh.set_deliver, "body/skin", deliver=False)
    assert kata.export_glb(off)[1]["skipped"] == {"body/skin": "whole['deliver'] is False"}
    marked = (
        _start(tmp_path / "other", base=_quad())
        .apply(mesh.set_deliver, "base", deliver=True)
        .apply(shape.transform, "copy", geometry=Live("base"), matrix=(np.eye(4) + np.eye(4, k=3)).tolist())
    )
    assert set(kata.export_glb(marked)[1]["exported"]) == {"base", "copy"}


def test_the_report_names_a_finished_part_that_was_left_out(tmp_path: Path) -> None:
    bones = _bones()
    face = _skinned(_quad(), bones).replace(point={"morph/eye.blink": np.full((4, 3), 0.01)})
    c = (
        _start(tmp_path, raw=face, lash=_quad(0.02), skeleton=bones)
        .apply(shading.material_set, "material/skin", open_pbr={"base_color": [0.9, 0.8, 0.7]})
        .apply(shading.assign_material, "mine/face", id="paint", geometry="raw", material="material/skin")
    )
    copied = c.apply(mesh.extract_faces, "mine/layer", geometry="mine/face", faces=[0])
    assert not _suspects(kata.export_glb(copied)[1], "mine/face")
    used = c.apply(skin.transfer_weights, "mine/lash", id="weigh", geometry="lash", source="mine/face")
    _, report = kata.export_glb(used)
    assert "mine.face" not in report["exported"]
    told = _suspects(report, "mine/face")
    assert "'mine/lash' (step 'weigh')" in told
    assert "eye.blink" in told
    assert "eye.blink" in told
    assert "material/skin" in told
    assert "head/face" in told
    assert not _suspects(report, "raw")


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
    assert "set_deliver(deliver=False)" in old
    hair = _suspects(report, "hair/front")
    assert "no skin weights" in hair
    assert "transfer_weights" in hair
    assert "no material" not in hair
    done = c.apply(mesh.set_deliver, "old", deliver=False).apply(
        skin.transfer_weights, "hair/front", source="head/face"
    )
    assert not [row for row in kata.export_glb(done)[1]["manifest"] if row["kind"] == "suspect"]


def test_one_skeleton_leaves(tmp_path: Path) -> None:
    c = _start(tmp_path, rig__raw=_bones(), part=_quad())
    names = {"head": "skull"}
    c = c.apply(rig.rename_joints, "rig/final", id="rename", skeleton="rig/raw", names=names)
    _, report = kata.export_glb(c)
    assert report["exported"]["skeleton"] == "rig/final"
    assert report["skipped"] == {"rig/raw": "used for 'rig/final' (step 'rename')"}
    two = c.apply(rig.append_chains, "spare", chains=[[("root", [0, 0, 0])]])
    with pytest.raises(ValueError, match=r"'rig/final', 'spare'.*write the one to export to 'skeleton'"):
        kata.export_glb(two)
    # Materials need no skeleton.
    assert kata.export_mtlx(two)[1]["skipped"] == {}
    named = c.apply(rig.append_chains, "skeleton", chains=[[("root", [0, 0, 0])]])
    _, report = kata.export_glb(named)
    assert report["exported"]["skeleton"] == "skeleton"
    assert report["skipped"]["rig/final"] == "'skeleton' holds the skeleton to export"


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
