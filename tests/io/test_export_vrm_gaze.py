"""VRM viewers drive the lids and optics together from the four gaze presets."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata import Data, Geometry, Skeleton, _kata
from kata.algorithms import expression, face, rig, shading, skin
from kata.algorithms import mesh as mesh_algo
from tests.algorithms.face_fixtures import face_mask
from tests.io.test_export import META, TOOLS, _gltf_json, _validate_vrm
from tests.io.test_export_delivery import _bones, _quad, _skinned

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from kata.core.value import Value

LOOKS = {
    "eye.look_up": "lookUp",
    "eye.look_down": "lookDown",
    "eye.look_left": "lookLeft",
    "eye.look_right": "lookRight",
}


def _eyes() -> dict[str, Any]:
    bones = _bones()
    head = face_mask()
    head = _skinned(head.replace(point={"position": head.point["position"] + [0, 1.5, 0]}), bones)
    made, report = face.eye_rig(head, bones)
    assert report["design"]["sclera_depth"] == pytest.approx(0.105)
    layers, _ = face.eye_layers(made["face"], made["skeleton"])
    return {"head": made["face"], "skeleton": made["skeleton"], "expression": made["expressions"], **layers}


def _vrm(data: bytes) -> dict[str, Any]:
    extension: dict[str, Any] = _gltf_json(data)["extensions"]["VRMC_vrm"]
    return extension


@pytest.mark.external
@pytest.mark.parametrize("mode", ["auto", "expression", "bone"])
def test_eye_rig_gaze_validates(tmp_path: Path, mode: Literal["auto", "expression", "bone"]) -> None:
    values = _eyes()
    data, report = kata.export_vrm(values, meta=META, look_at=mode)
    root = _gltf_json(data)
    vrm = _vrm(data)
    look = vrm["lookAt"]
    bone = mode == "bone"
    assert look["type"] == ("bone" if bone else "expression")
    skeleton = values["skeleton"]
    world = rig.world_matrices(skeleton)
    left, right = (world[skeleton.names.index(name), :3, 3] for name in ("eye.L", "eye.R"))
    offset = np.linalg.inv(world[skeleton.names.index("head")]) @ np.r_[(left + right) / 2, 1.0]
    np.testing.assert_allclose(look["offsetFromHeadBone"], offset[:3], atol=2e-7)
    for key in ("HorizontalInner", "HorizontalOuter", "VerticalUp", "VerticalDown"):
        assert look[f"rangeMap{key}"] == {"inputMaxValue": 90 if bone else 15, "outputScale": 10 if bone else 1}
    for human, joint in (("leftEye", "eye.L"), ("rightEye", "eye.R")):
        assert (human in vrm["humanoid"]["humanBones"]) == bone
        assert joint in {root["nodes"][i]["name"] for i in root["skins"][0]["joints"]}
    preset = vrm["expressions"]["preset"]
    for name in ("blink", "blinkLeft", "blinkRight"):
        assert preset[name]["overrideLookAt"] == "blend"
    if not bone:
        assert any(row["subject"] == "humanBones" and "leftEye, rightEye" in row["note"] for row in report["manifest"])
        assert "joint turns of eye.look_" not in str(report)
        assert "no expression drives _vrm" not in str(report)
        assert "mid-gaze" not in str(report)
    for name in LOOKS.values():
        binds = preset[name]["morphTargetBinds"]
        assert binds
        assert all(0 <= row["weight"] <= 1 for row in binds)
    file = tmp_path / "gaze.vrm"
    file.write_bytes(data)
    assert _validate_vrm(file)["issues"]["numErrors"] == 0


def _posed_eyes(*, backward: bool) -> dict[str, Any]:
    values = _eyes()
    skeleton = values["skeleton"]
    turns = {"upper_arm.L": {"axis": [0, 0, 1], "degrees": -30}}
    if backward:
        turns["pelvis"] = {"axis": [0, 1, 0], "degrees": 180}
    posed = rig.pose_skeleton(skeleton, turns=turns)
    for slot, part in values.items():
        if isinstance(part, Geometry):
            values[slot] = skin.pose_skin(part, posed, bake=True)
    values["skeleton"] = rig.pose_skeleton(skeleton, turns=turns, bake=True)
    return values


def _viewer_normals(part: _kata.Part, skeleton: Skeleton, weights: dict[str, float]) -> NDArray[np.float64]:
    # glTF applies relative NORMAL deltas before the viewer's linear blend of joint matrices.
    assert part.normals is not None
    assert part.joints is not None
    assert part.weights is not None
    n = part.normals.astype(np.float64)
    for morph, weight in weights.items():
        delta = part.morphs[morph].normals
        # GLTFLoader uses the base normal as a relative delta when this channel is missing.
        assert delta is not None
        n += weight * delta
    matrices = rig.world_matrices(skeleton) @ skeleton.joint["inverse_bind"]
    turned = np.einsum("ni,nijk,nk->nj", part.weights, matrices[part.joints, :3, :3], n)
    return np.asarray(turned / np.linalg.norm(turned, axis=1, keepdims=True), dtype=np.float64)


@pytest.mark.parametrize("orientation", ["neutral", "A", "backward"])
@pytest.mark.parametrize("normals", ["transform", "recompute"])
def test_gaze_matches_pose_skin_after_rest_conversion(
    orientation: str, normals: Literal["transform", "recompute"]
) -> None:
    values = _eyes() if orientation == "neutral" else _posed_eyes(backward=orientation == "backward")
    skeleton = values["skeleton"]
    data, report = kata.export_vrm(values, meta=META, normals=normals)
    assert ("turned to the vrm1" in str(report)) == (orientation != "neutral")
    assert ("faces -Z" in str(report)) == (orientation == "backward")
    scene, _ = kata.io.external.read_model(data)
    mapping, exported = scene["mapping"], scene["skeleton"]
    assert isinstance(mapping, Data)
    assert isinstance(exported, Skeleton)
    # Read the native columns before the Python geometry import drops morph normals.
    parts = _kata.kernel_import(data)["parts"]
    for name, vrm in LOOKS.items():
        binds = mapping.value["expressions"][name]
        pose = Data(values["expression"].value[name])
        rotated = rig.pose_skeleton(skeleton, pose=pose)
        for slot in ("iris", "cornea", "pupil", "highlight", "lid", "head", "lid_shadow"):
            part = scene[f"part/{slot}"]
            assert isinstance(part, Geometry)
            weights = {row["morph"]: row["weight"] for row in binds if row["part"] == slot}
            if slot in ("iris", "cornea", "pupil", "highlight"):
                assert weights == {f"_vrm.{vrm}": 1.0}
            elif name in ("eye.look_up", "eye.look_down"):
                assert weights == {f"{name}.L": 1.0, f"{name}.R": 1.0, f"_vrm.{vrm}": 1.0}
                np.testing.assert_array_equal(part.point[f"morph/_vrm.{vrm}"], 0)
            actual = part.point["position"].copy()
            for morph, weight in weights.items():
                actual += part.point[f"morph/{morph}"] * weight
            expected = skin.pose_skin(values[slot], rotated, pose=pose, rest=skeleton)
            np.testing.assert_allclose(actual, expected.point["position"], atol=5e-7, rtol=0, err_msg=f"{slot} {name}")
            if slot in ("iris", "lid", "lid_shadow", "head"):
                if normals == "recompute" or "normal" not in expected.corner:
                    expected = shading.recompute_normals(expected)
                normal = _viewer_normals(parts[slot], exported, weights)
                np.testing.assert_allclose(
                    normal[expected.corner["point"]], expected.corner["normal"], atol=1e-4, err_msg=f"{slot} {name}"
                )


def test_preview_carries_the_same_binds_targets_and_midpoint_check() -> None:
    values = _eyes()
    white = values.pop("sclera")
    # The neutral gap exceeds this shift. Only the diagonal chords reach the white.
    values["socket"] = white.replace(point={"position": white.point["position"] + [0, 0, 0.0002]})
    data, report = kata.export(values, "vrm1", meta=META, look_at="expression")
    scene, _ = kata.io.external.read_model(data)
    preview, notes = kata.map_for_export(values, "vrm1", look_at="expression")
    expected, actual = scene["mapping"], preview["mapping"]
    assert isinstance(expected, Data)
    assert isinstance(actual, Data)
    assert actual.to_plain() == expected.to_plain()
    for key in ("iris", "lid", "head"):
        a, b = preview[key], scene[f"part/{key}"]
        assert isinstance(a, Geometry)
        assert isinstance(b, Geometry)
        for column in b.point:
            np.testing.assert_array_equal(a.point[column], b.point[column])
    for result in (report, notes):
        (line,) = [line for line in result["warnings"] if "mid-gaze" in line]
        assert "socket" in line
        assert " + " in line
        assert "w = 0.5" in line
        assert "clearance -" in line
    bone, notes = kata.map_for_export(values, "vrm1", look_at="bone")
    assert isinstance(bone["iris"], Geometry)
    assert "morph/_vrm.lookUp" not in bone["iris"].point
    assert "mid-gaze" not in str(notes)


def test_single_axis_midpoint_checks_the_iris_against_outer_lids() -> None:
    values = _eyes()
    lift = [{"part": "head", "morph": f"eye.look_up.{side}", "weight": 1.0} for side in ("L", "R")]
    del values["sclera"]
    head = values["head"]
    values["head"] = head.replace(point={"position": head.point["position"] - [0, 0, 0.003]})
    _, report = kata.export_vrm(values, meta=META, mapping={"expressions": {"eye.look_up": lift}})
    (line,) = [line for line in report["warnings"] if "mid-gaze" in line]
    assert "iris clips head at eye.look_up" in line
    assert "clearance -" in line


def _mixed() -> dict[str, Value]:
    skeleton = rig.append_chains(
        _bones(), parent="head", chains=[[("eye.L", [0.04, 1.5, 0])], [("eye.R", [-0.04, 1.5, 0])]]
    )
    part = _skinned(_quad(), skeleton, "eye.L")
    return {"skeleton": skeleton, "disk": part, "strip": _quad().replace(point={"morph/lift": np.full((4, 3), 0.01)})}


@pytest.mark.parametrize("case", ["rigid", "mixed", "shear", "backward"])
@pytest.mark.parametrize("convert", [False, True])
@pytest.mark.parametrize("normals", ["transform", "recompute"])
def test_rest_skin_applies_gaze_once(case: str, normals: Literal["transform", "recompute"], *, convert: bool) -> None:
    values = _mixed()
    disk, bones = values["disk"], values["skeleton"]
    assert isinstance(disk, Geometry)
    assert isinstance(bones, Skeleton)
    turns = {"eye.L": {"axis": [0, 1, 0], "degrees": 30}}
    if convert:
        turns["upper_arm.L"] = {"axis": [0, 0, 1], "degrees": -30}
    if case == "backward":
        turns["pelvis"] = {"axis": [0, 1, 0], "degrees": 180}
    if case != "rigid":
        disk = disk.replace(
            point={
                "skin_joint": np.tile([bones.names.index("eye.L"), bones.names.index("head")], (4, 1)),
                "skin_weight": np.tile([0.65, 0.35], (4, 1)),
            }
        )
    disk = shading.recompute_normals(disk)
    rest = rig.pose_skeleton(bones, turns=turns)
    if case == "shear":
        inverse = rest.joint["inverse_bind"].copy()
        inverse[rest.names.index("eye.L"), :3, :3] = [[1.2, 0.22, 0.42], [0, 0.75, -0.35], [0.09, 0.22, 1.03]]
        rest = Skeleton(rest.names, {**rest.joint, "inverse_bind": inverse})
    values["skeleton"] = rest
    poses = {
        "eye.look_left": {"joints": {"eye.L": {"axis": [0, 1, 0], "degrees": 15}}, "morphs": []},
        "eye.look_up": {
            "joints": {"eye.L": {"axis": [-1, 0, 0], "degrees": 15}},
            "morphs": [{"morph": "offset", "weight": 0.4}],
        },
    }
    disk = values["disk"] = disk.replace(point={"morph/offset": np.tile([0.003, 0.0, 0.004], (4, 1))})
    values["expression"] = Data(poses)
    data, report = kata.export_vrm(values, meta=META, look_at="expression", normals=normals)
    assert ("turned to the vrm1" in str(report)) == convert
    scene, _ = kata.io.external.read_model(data)
    exported, result = scene["skeleton"], scene["part/disk"]
    assert isinstance(exported, Skeleton)
    assert isinstance(result, Geometry)
    part = _kata.kernel_import(data)["parts"]["disk"]
    for name, pose in poses.items():
        weights = {f"_vrm.{LOOKS[name]}": 1.0}
        actual = skin.pose_skin(result, exported, morphs=weights)
        action = Data(pose)
        expected = skin.pose_skin(disk, rig.pose_skeleton(rest, pose=action), pose=action)
        np.testing.assert_allclose(actual.point["position"], expected.point["position"], atol=5e-7, rtol=0)
        if normals == "recompute":
            expected = shading.recompute_normals(expected)
        normal = _viewer_normals(part, exported, weights)
        np.testing.assert_allclose(normal[expected.corner["point"]], expected.corner["normal"], atol=1e-5)


@pytest.mark.external
@pytest.mark.parametrize("normals", ["transform", "recompute"])
def test_three_vrm_gaze_mixed_with_blink_and_smile(tmp_path: Path, normals: Literal["transform", "recompute"]) -> None:
    tools = TOOLS / "vrm-validator"
    if not (tools / "node_modules/@pixiv/three-vrm").is_dir():
        pytest.skip("run pixi run vrm-validator to install three-vrm")
    node = shutil.which("node")
    assert node is not None
    values = _eyes()
    table = values["expression"].to_plain()
    values["expression"] = Data({**table, "happy": table["eye.smile"]})
    data, _ = kata.export_vrm(values, meta=META, normals=normals)
    file = tmp_path / "combined.vrm"
    file.write_bytes(data)
    cases = [
        {"pitch": pitch, "blink": blink, "happy": happy}
        for pitch in (-15, 15)
        for blink, happy in ((0.5, 0.0), (0.0, 0.5), (0.25, 0.3))
    ]
    loaded = json.loads(
        subprocess.check_output(  # noqa: S603
            [node, str(tools / "gaze.mjs"), str(file), "lid", json.dumps(cases)], text=True
        )
    )
    raw = _kata.kernel_import(data)
    lid = raw["parts"]["lid"]
    assert raw["mapping"]["expressions"]["happy"]["override_blink"] == "block"
    for case, actual in zip(cases, loaded, strict=True):
        direction = "eye.look_up" if case["pitch"] < 0 else "eye.look_down"
        effective_blink = 0.0 if case["happy"] > 0 else case["blink"]
        weights = {direction: 1 - case["blink"], "eye.blink": effective_blink, "happy": case["happy"]}
        expected = lid.normals.astype(np.float64)
        for name, weight in weights.items():
            entry = raw["mapping"]["expressions"][name]
            binds = entry["morphs"] if isinstance(entry, dict) else entry
            for bind in binds:
                if bind["part"] == "lid":
                    delta = lid.morphs[bind["morph"]].normals
                    if delta is not None:
                        expected += weight * bind["weight"] * delta
        np.testing.assert_allclose(actual, expected, atol=1e-6, err_msg=str(case))


def test_normal_channels_are_complete_and_share_the_zero_accessor() -> None:
    data, _ = kata.export_vrm(_eyes(), meta=META)
    for mesh in _gltf_json(data)["meshes"]:
        targets = mesh["primitives"][0].get("targets", [])
        if any("NORMAL" in target for target in targets):
            assert all("NORMAL" in target for target in targets), mesh["name"]
        if mesh["name"] == "lid":
            by_name = dict(zip(mesh["extras"]["targetNames"], targets, strict=True))
            zero = by_name["_vrm.lookUp"]["POSITION"]
            for name in ("eye.blink.L", "eye.blink.R", "eye.smile.L", "eye.smile.R"):
                assert by_name[name]["NORMAL"] == zero


def test_explicit_gaze_and_auto_scale_precedence() -> None:
    values = _mixed()
    turn = {"eye.L": {"axis": [-1, 0, 0], "degrees": 23}}
    bind = {"part": "strip", "morph": "lift", "weight": 0.4}
    mapping = {"expressions": {"eye.look_up": {"joints": turn, "morphs": [bind]}}}
    before = copy.deepcopy(mapping)
    data, report = kata.export_vrm(values, meta=META, mapping=mapping)
    assert mapping == before
    assert _vrm(data)["lookAt"]["type"] == "expression"
    assert _vrm(data)["lookAt"]["rangeMapVerticalUp"]["inputMaxValue"] == 23
    assert "clearance" not in str(report)
    values["expression"] = Data({"eye.look_up": {"joints": turn, "morphs": []}})
    assert _vrm(kata.export_vrm(values, meta=META)[0])["lookAt"]["type"] == "bone"
    forced, _ = kata.export_vrm(values, meta=META, look_at="expression")
    assert _vrm(forced)["lookAt"]["type"] == "expression"
    explicit = {"expressions": {"eye.look_up": [bind]}}
    assert kata.export_vrm(values, meta=META, mapping=explicit)[0] == data
    scaled, _ = kata.export_vrm(values, meta=META, mapping=explicit, look_at_output_scale=19)
    assert _vrm(scaled)["lookAt"]["type"] == "bone"
    assert _vrm(scaled)["lookAt"]["rangeMapVerticalUp"]["outputScale"] == 19


@pytest.mark.parametrize("bad", ["", "Bone", "morph", 0, True, None, [], {}])
def test_invalid_gaze_mode_is_rejected(bad: object) -> None:
    error = ValueError if isinstance(bad, str) else TypeError
    options: dict[str, Any] = {"look_at": bad}
    with pytest.raises(error, match=r"unknown look_at|look_at must be a string"):
        kata.export_vrm({}, meta=META, **options)
    with pytest.raises(error, match=r"unknown look_at|look_at must be a string"):
        kata.map_for_export({}, "vrm1", **options)


@pytest.mark.parametrize("bad", [0, -1, 180.1, np.nan, np.inf, {"vertical": 0}, {"up": 10}])
def test_invalid_gaze_ranges_are_rejected(bad: float | dict[str, float]) -> None:
    with pytest.raises(ValueError, match="look_at_ranges"):
        kata.export_vrm({}, meta=META, look_at_ranges=bad)


@pytest.mark.parametrize("bad", [True, "15", {"horizontal": False}, {"vertical_down": None}])
def test_gaze_ranges_require_numbers(bad: object) -> None:
    options: dict[str, Any] = {"look_at_ranges": bad}
    with pytest.raises(TypeError, match="look_at_ranges"):
        kata.export_vrm({}, meta=META, **options)


def test_impossible_gaze_requests_are_rejected() -> None:
    with pytest.raises(ValueError, match="look_at_output_scale"):
        kata.export_vrm({}, meta=META, look_at="expression", look_at_output_scale=10)
    with pytest.raises(ValueError, match="both eye joints"):
        kata.export_vrm({"skeleton": _bones()}, meta=META, look_at="bone")
    with pytest.raises(ValueError, match="gaze morph"):
        kata.export_vrm(_mixed(), meta=META, look_at="expression")
    options: dict[str, Any] = {"look_at_ranges": 30}
    with pytest.raises(ValueError, match="look_at_ranges"):
        kata.export({}, "gltf", **options)


def test_imported_look_at_without_type_defaults_to_bone_in_expression_mode() -> None:
    values = _mixed()
    values["look_at"] = Data(
        {
            "rangeMapHorizontalInner": {"inputMaxValue": 40, "outputScale": 15},
            "rangeMapVerticalUp": {"inputMaxValue": 30, "outputScale": 15},
        }
    )
    mapping = {"expressions": {"eye.look_up": [{"part": "strip", "morph": "lift", "weight": 0.4}]}}
    expr_vrm, _ = kata.export_vrm(values, meta=META, mapping=mapping, look_at="expression")
    expr_look = _vrm(expr_vrm)["lookAt"]
    assert expr_look["type"] == "expression"
    for direction in ("HorizontalInner", "HorizontalOuter", "VerticalUp", "VerticalDown"):
        assert expr_look[f"rangeMap{direction}"] == {"inputMaxValue": 90, "outputScale": 1}
    bone_vrm, _ = kata.export_vrm(values, meta=META, mapping=mapping, look_at="bone")
    bone_look = _vrm(bone_vrm)["lookAt"]
    assert bone_look["type"] == "bone"
    assert bone_look["rangeMapHorizontalInner"] == {"inputMaxValue": 40, "outputScale": 15}
    assert bone_look["rangeMapVerticalUp"] == {"inputMaxValue": 30, "outputScale": 15}


@pytest.mark.parametrize(
    "bad", [{"joints": {}}, {"morphs": []}, {"joints": [], "morphs": []}, {"morphs": {}, "joints": {}}]
)
def test_bad_explicit_pose(bad: dict[str, Any]) -> None:
    with pytest.raises((ValueError, TypeError), match=r"eye.look_up.*morphs.*joints"):
        kata.export_vrm(_mixed(), meta=META, mapping={"expressions": {"eye.look_up": bad}})


def test_split_materials_keep_only_moving_targets_and_binds() -> None:
    skeleton = _mixed()["skeleton"]
    assert isinstance(skeleton, Skeleton)
    materials = ("material/a", "material/b", "material/c")
    values: dict[str, Value] = dict.fromkeys(materials, Data({"open_pbr": {}, "kata_toon": {}, "draw": {}}))
    points = np.vstack([_quad(x).point["position"][:3] for x in (0.0, 0.1, 0.2)])
    joints = np.tile([skeleton.names.index("head"), skeleton.names.index("eye.L")], (len(points), 1))
    weights = np.tile([1.0, 0.0], (len(points), 1))
    weights[[1, 4]] = [[0, 1], [0.7, 0.3]]
    delta = np.zeros_like(points)
    delta[0, 1] = 0.01
    part = Geometry.polygons(points, np.arange(len(points))).replace(
        point={"skin_joint": joints, "skin_weight": weights, "morph/lift": delta},
        face={"material": np.arange(len(materials))},
        whole={"materials": materials, "joints": skeleton.names},
    )
    turn = {"eye.L": {"axis": [0, 1, 0], "degrees": 20}}
    pose = {"joints": turn, "morphs": [{"part": "panel", "morph": "lift", "weight": 0.4}]}
    data, _ = kata.export_vrm(
        {"skeleton": skeleton, "panel": part, **values},
        meta=META,
        mapping={"expressions": {"eye.look_left": pose}},
    )
    root = _gltf_json(data)
    meshes = {mesh["name"]: mesh for mesh in root["meshes"]}
    assert "targets" not in meshes["panel.c"]["primitives"][0]
    scene, _ = kata.io.external.read_model(data)
    mapping = scene["mapping"]
    assert isinstance(mapping, Data)
    binds = mapping.value["expressions"]["eye.look_left"]
    assert {(b["part"], b["morph"]) for b in binds} == {
        ("panel.a", "lift"),
        ("panel.a", "_vrm.lookLeft"),
        ("panel.b", "_vrm.lookLeft"),
    }
    expected = skin.pose_skin(part, rig.pose_skeleton(skeleton, turns=turn), morphs={"lift": 0.4})
    for i, path in enumerate(("panel.a", "panel.b")):
        mesh = meshes[path]
        index = mesh["extras"]["targetNames"].index("_vrm.lookLeft")
        accessor = mesh["primitives"][0]["targets"][index]["POSITION"]
        assert root["accessors"][accessor]["sparse"]["count"] == 1
        result = scene[f"part/{path}"]
        assert isinstance(result, Geometry)
        xyz = result.point["position"].copy()
        for bind in binds:
            if bind["part"] == path:
                xyz += bind["weight"] * result.point[f"morph/{bind['morph']}"]
        np.testing.assert_allclose(xyz, expected.point["position"][3 * i : 3 * i + 3], atol=2e-7, rtol=0)


def test_morph_gaze_vrm_filters_internal_slide_expressions_while_keeping_look_presets() -> None:
    bones = _bones()
    head = face_mask()
    head = _skinned(head.replace(point={"position": head.point["position"] + [0, 1.5, 0]}), bones)
    made, _ = face.eye_rig(head, bones, design={"gaze_mode": "morph", "turn_deg": 12.0})
    layers, _ = face.eye_layers(made["face"], made["skeleton"])
    mixed, _ = expression.expression_mix(made["expressions"], compounds=True)
    values = {"head": made["face"], "skeleton": made["skeleton"], "expression": mixed, **layers}

    data, report = kata.export_vrm(values, meta=META, look_at="expression")
    vrm = _vrm(data)
    assert vrm["lookAt"]["type"] == "expression"

    custom = vrm["expressions"].get("custom", {})
    assert not any(name.startswith("expression.") for name in custom), sorted(custom)
    assert not any("expression.eye.slide_" in name for name in custom), sorted(custom)

    preset = vrm["expressions"]["preset"]
    root = _gltf_json(data)
    nodes = root["nodes"]
    meshes = root["meshes"]
    for direction, preset_name in (
        ("up", "lookUp"),
        ("down", "lookDown"),
        ("left", "lookLeft"),
        ("right", "lookRight"),
    ):
        binds = preset[preset_name]["morphTargetBinds"]
        target_names = {meshes[nodes[bind["node"]]["mesh"]]["extras"]["targetNames"][bind["index"]] for bind in binds}
        assert {f"expression.eye.slide_{direction}.L", f"expression.eye.slide_{direction}.R"} <= target_names

    assert not any("no expression drives expression.eye.slide_" in w for w in report["warnings"])

    scene, _ = kata.io.external.read_model(data)
    mapping = scene["mapping"]
    assert isinstance(mapping, Data)
    exported_exprs = mapping.to_plain()["expressions"]
    assert not any(name.startswith("expression.") for name in exported_exprs)
    for direction in ("up", "down", "left", "right"):
        look_binds = exported_exprs[f"eye.look_{direction}"]
        morphs = {row["morph"] for row in look_binds}
        assert {f"expression.eye.slide_{direction}.L", f"expression.eye.slide_{direction}.R"} <= morphs


def test_open_socket_rolled_inner_lid_wall_has_no_false_positive_and_clips_report_crossings() -> None:
    bones = _bones()
    head = face_mask()
    head = _skinned(head.replace(point={"position": head.point["position"] + [0, 1.5, 0]}), bones)
    made, _ = face.eye_rig(head, bones)
    layers, _ = face.eye_layers(made["face"], made["skeleton"])

    # Combine the rolled inner lid wall directly onto the face mesh (like commercial open-socket heads)
    # while keeping whole["eyes"] so export treats head as a lid surface.
    rolled_head, _ = mesh_algo.combine(face=made["face"], lid=layers["lid"])
    rolled_head = rolled_head.replace(whole={"eyes": made["face"].whole["eyes"]})

    clean_values = {
        "head": rolled_head,
        "skeleton": made["skeleton"],
        "expression": made["expressions"],
        **{k: v for k, v in layers.items() if k != "lid"},
    }
    _, clean_report = kata.export_vrm(clean_values, meta=META, look_at="expression")
    assert not any("mid-gaze" in w for w in clean_report.get("warnings", ())), clean_report.get("warnings")

    # Shifting the rolled head backward so the iris crosses the lid skin at mid-gaze must trigger Suspect.
    clipped_head = rolled_head.replace(point={"position": rolled_head.point["position"] - [0.0, 0.0, 0.003]})
    _, clipped_report = kata.export_vrm({**clean_values, "head": clipped_head}, meta=META, look_at="expression")
    (line,) = [w for w in clipped_report["warnings"] if "mid-gaze" in w]
    assert "iris clips head at " in line
    assert "w = 0.5" in line
    assert "crossing" in line
    assert "crossing clearance -" in line
    assert "signed clearance" not in line

    # Shifting sclera +5 mm forward buries the entire iris behind sclera with zero crossings; must still report Suspect.
    buried_sclera = layers["sclera"].replace(point={"position": layers["sclera"].point["position"] + [0.0, 0.0, 0.005]})
    _, buried_report = kata.export_vrm({**clean_values, "sclera": buried_sclera}, meta=META, look_at="expression")
    (buried_line,) = [w for w in buried_report["warnings"] if "mid-gaze" in w]
    assert "iris clips sclera at " in buried_line
    assert "w = 0.5" in buried_line
    assert "signed clearance -" in buried_line
