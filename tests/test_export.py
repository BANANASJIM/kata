import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import BONES, JOINTS, MATERIAL, META, PNG, gltf_json, humanoid, validate


def test_materials_round_trip_bit_identically(tmp_path: Path) -> None:
    character = humanoid()
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, report = kata.load(first)
    assert (report.defaults, report.losses) == ([], [])
    assert again.materials == character.materials
    assert again.images == {"albedo": ("image/png", PNG)}
    assert again.part("head.face").material == "skin"
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])
    again.save(second)
    assert first.read_bytes() == second.read_bytes()


def test_materials_and_images_come_and_go_without_dangling_references() -> None:
    character = humanoid()
    with pytest.raises(ValueError, match="material skin; give it another"):
        character.without_part("head.face").with_part("x", character.part("head.face")).without_material("skin")
    bare = character.with_part("head.face", character.part("head.face").replace(material=None))
    with pytest.raises(ValueError, match="material skin uses image albedo"):
        bare.without_image("albedo")
    gone = bare.without_material("skin").without_image("albedo")
    assert (gone.materials, gone.images) == ({}, {})
    assert "images/albedo/data" in kata.diff(character, gone).removed
    with pytest.raises(ValueError, match="glTF images are image/png or image/jpeg"):
        character.with_image("x", b"", "image/gif")


def test_material_edits_show_in_diff() -> None:
    character = humanoid()
    edited = character.with_material("skin", {**MATERIAL, "doubleSided": False})
    assert kata.diff(character, edited).changed == ["materials/skin/doubleSided"]
    assert kata.diff(character, character.with_image("albedo", PNG[:-1], "image/png")).changed == ["images/albedo/data"]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda c: c.with_material("m", {"pbrMetallicRoughness": {"baseColorTexture": {"image": "x"}}}), "image x"),
        (lambda c: c.with_material("m", {"colour": 1}), "unknown field `colour`"),
        (lambda c: c.with_part("p", c.part("head.face").replace(material="gold")), "materials: skin"),
    ],
)
def test_material_errors_say_what_is_valid(call: Callable[[kata.Character], object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call(humanoid())


def test_gltf_manifest_can_restore_the_source_mapping(tmp_path: Path) -> None:
    bind = {"part": "head.face", "morph": "blink", "weight": 0.5}
    mapping = {"bones": BONES, "expressions": {"eye.half": [bind]}}
    character = humanoid().with_mapping(mapping)
    plain, receipt = kata.export(character, "gltf")
    unmapped, other = kata.export(humanoid(), "gltf")
    assert plain == unmapped
    assert all("mapping" not in e for e in other["manifest"])
    path = tmp_path / "plain.glb"
    path.write_bytes(plain)
    back, _ = kata.load(path)
    assert not back.mapping
    assert "blink" in back.part("head.face").morphs
    [loss] = [e for e in receipt["manifest"] if e["subject"] == "mapping"]
    assert loss["kind"] == "dropped"
    assert loss["mapping"] == character.mapping == mapping
    _, override = kata.export(character, "gltf", mapping={"bones": BONES})
    assert loss in override["manifest"]
    restored = back.with_mapping(loss["mapping"])
    half = kata.pose(restored, {"name": "half", "expressions": {"eye.half": 1}})
    delta = kata.evaluate(half)["head.face"] - kata.evaluate(back)["head.face"]
    np.testing.assert_allclose(delta[:, 1], -0.005, atol=1e-7)


def test_vrm_export_passes_the_validator(tmp_path: Path) -> None:
    character = humanoid()
    expressions = {"eye.blink": [{"part": "head.face", "morph": "blink", "weight": 1.0}]}
    data, receipt = kata.export(character, "vrm1", {"bones": BONES, "expressions": expressions}, META)
    manifest = receipt["manifest"]
    vrm = tmp_path / "out.vrm"
    vrm.write_bytes(data)
    validate(vrm)
    kinds = {(entry["kind"], entry["subject"]) for entry in manifest}
    assert kinds >= {
        ("defaulted", "meta.licenseUrl"),
        ("dropped", "part head.face"),
        ("defaulted", "not written"),
        ("converted", "skeleton"),
        ("converted", "morphs"),
    }
    assert [e["note"] for e in manifest if e["subject"] == "part head.face"] == [
        "attributes: _face_source; regions: scalp"
    ]
    back, report = kata.load(vrm)
    assert back.mapping == {"bones": BONES, "expressions": expressions}
    assert [loss for loss in report.losses if "VRMC_vrm" in loss] == [
        "dropped VRMC_vrm meta: Kata keeps the humanoid, expressions and materials"
    ]
    outline = back.materials["skin"]["toon"]["outline"]
    assert (outline["mode"], outline["unit"], outline["width"]) == ("hull", "world_mm", pytest.approx(2.0))
    root = gltf_json(vrm)
    assert "KATA_materials_toon" not in root["extensionsUsed"]
    assert "VRMC_materials_mtoon" in root["extensionsUsed"]
    mtoon = root["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert "KATA_materials_toon" not in root["materials"][0]["extensions"]
    assert mtoon["shadeColorFactor"] == pytest.approx([0.6, 0.5, 0.5])
    assert (mtoon["outlineWidthMode"], mtoon["outlineWidthFactor"]) == ("worldCoordinates", pytest.approx(0.002))
    assert mtoon["shadingShiftTexture"]["scale"] == 0.5
    assert mtoon["shadeMultiplyTexture"]["index"] == mtoon["shadingShiftTexture"]["index"]
    assert "specVersion" in mtoon
    assert ("converted", "material skin") in kinds


def test_export_names_missing_bones_and_fixes() -> None:
    bones = {bone: joint for bone, joint in BONES.items() if bone not in {"pelvis", "hand.L"}}
    with pytest.raises(
        ValueError,
        match=r"missing required vrm1 humanoid bones: pelvis \(hips\), hand.L \(leftHand\); .*joints: Hips, Spine",
    ):
        kata.export(humanoid(), "vrm1", {"bones": bones}, META)


@pytest.mark.parametrize(
    ("mapping", "meta", "message"),
    [
        ({"bones": {**BONES, "chest": "Chest"}}, META, "joints the skeleton does not have: chest -> Chest"),
        ({"bones": {**BONES, "chest": "Spine"}}, META, "joint Spine is mapped to chest and spine"),
        ({"bones": {**BONES, "upper_chest": "UpperChest"}}, META, r"upper_chest \(upperChest\) needs its parent chest"),
        ({"bones": BONES}, {"name": "x"}, "meta needs authors"),
        (
            {"bones": BONES, "expressions": {"mouth.aa": [{"part": "head.face", "morph": "x", "weight": 1}]}},
            META,
            "morphs: blink",
        ),
        (
            {"bones": BONES, "expressions": {"mouth.aa": [{"part": "face", "morph": "x", "weight": 1}]}},
            META,
            "parts: head.face",
        ),
        ({"bones": BONES, "tail": 1}, META, "unknown field `tail`"),
    ],
)
def test_export_errors_say_what_is_valid(mapping: dict[str, Any], meta: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        kata.export(humanoid(), "vrm1", mapping, meta)


def test_profile_is_data(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="built-in profiles: vrm1"):
        kata.export(humanoid(), "vrm9", {"bones": BONES}, META)
    profile = json.loads((Path(__file__).parent.parent / "crates/kata-export/profiles/vrm1.json").read_text())
    for bone in profile["humanoid"]:
        bone["required"] |= bone["name"] == "chest"
    custom = tmp_path / "strict.json"
    custom.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match=r"missing required vrm1 humanoid bones: chest \(chest\)"):
        kata.export(humanoid(), str(custom), {"bones": BONES}, META)


def test_cli_exports_and_prints_the_manifest(
    tmp_path: Path, cli: Callable[..., subprocess.CompletedProcess[str]]
) -> None:
    glb, out = tmp_path / "in.glb", tmp_path / "out.vrm"
    humanoid().save(glb)
    (tmp_path / "mapping.json").write_text(json.dumps({"bones": BONES}))
    (tmp_path / "meta.json").write_text(json.dumps(META))
    command = ["model", "export", glb, out, "--profile=vrm1", f"--mapping={tmp_path / 'mapping.json'}"]
    result = cli(*command, f"--meta={tmp_path / 'meta.json'}", "--format=jsonl")
    assert result.returncode == 0, result.stderr
    assert {json.loads(line)["subject"] for line in result.stdout.splitlines()} >= {"not written", "skeleton"}
    validate(out)
    failed = cli(*command)
    assert failed.returncode == 2
    assert "meta needs name, authors" in json.loads(failed.stderr)["message"]


def with_skeleton_change(character: kata.Character, **changes: object) -> kata.Character:
    skeleton = character.skeleton
    assert skeleton is not None
    return character.with_skeleton(skeleton.replace(**changes))  # type: ignore[arg-type]


def test_export_checks_hierarchy_and_scale_against_the_skeleton() -> None:
    character = humanoid()
    swapped = {**BONES, "hand.L": "Hand.R", "hand.R": "Hand.L"}
    with pytest.raises(ValueError, match=r"humanoid bone hand.L \(leftHand\) .* must be below forearm.L"):
        kata.export(character, "vrm1", {"bones": swapped}, META)
    skeleton = character.skeleton
    assert skeleton is not None
    scales = skeleton.scales.copy()
    for scale in ([1, 0, 1], [1, 2, 1]):
        scales[skeleton.names.index("Head")] = scale
        with pytest.raises(ValueError, match="humanoid bones need a positive uniform scale"):
            kata.export(with_skeleton_change(character, scales=scales), "vrm1", {"bones": BONES}, META)


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({**META, "authors": "me"}, "meta.authors must be a non-empty list of strings"),
        ({**META, "allowRedistribution": "yes"}, "meta.allowRedistribution must be true or false"),
        ({**META, "commercialUsage": "free"}, "meta.commercialUsage must be one of personalNonProfit"),
    ],
)
def test_export_type_checks_meta(meta: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        kata.export(humanoid(), "vrm1", {"bones": BONES}, meta)


def test_manifest_reports_defaults_and_suspect_weights() -> None:
    expressions = {"eye.blink": [{"part": "head.face", "morph": "blink", "weight": 2.0}]}
    _, receipt = kata.export(humanoid(), "vrm1", {"bones": BONES, "expressions": expressions}, META)
    manifest = receipt["manifest"]
    by_subject = {entry["subject"]: entry for entry in manifest}
    assert by_subject["not written"]["note"].startswith("springBone, lookAt, firstPerson")
    assert by_subject["expression eye.blink"]["kind"] == "suspect"
    notes = " ".join(entry["note"] for entry in manifest if entry["subject"] == "material skin")
    assert "pbrMetallicRoughness.metallicRoughnessTexture" in notes
    assert "mtoon.giEqualizationFactor" in notes


TURN_AROUND = {"name": "turn", "bones": {"pelvis": {"axis": [0, 1, 0], "degrees": 180}}}


@pytest.mark.parametrize(("facing", "x"), [("+Z", 1), ("-Z", -1)])
def test_vrm_export_turns_an_a_pose_rest_to_the_t_pose_and_says_so(tmp_path: Path, facing: str, x: int) -> None:
    mapping = {"bones": BONES}
    down = {
        "name": "a_pose",
        "bones": {
            "upper_arm.L": {"axis": [0, 0, 1], "degrees": -40},
            "upper_arm.R": {"axis": [0, 0, 1], "degrees": 40},
        },
    }
    start = humanoid() if facing == "+Z" else kata.bake_rest_pose(humanoid(), TURN_AROUND, mapping)
    a_pose = kata.bake_rest_pose(start, down, mapping)
    data, receipt = kata.export(a_pose, "vrm1", mapping, META)
    manifest = receipt["manifest"]
    (rest,) = [entry for entry in manifest if entry["subject"] == "rest pose"]
    assert rest["kind"] == "converted"
    assert "upper_arm.L 40.0, upper_arm.R 40.0;" in rest["note"]
    assert rest["note"].endswith("not aimed, as the mapping names no bone they point toward: hand.L, hand.R")
    vrm = tmp_path / "out.vrm"
    vrm.write_bytes(data)
    validate(vrm)
    back, _ = kata.load(vrm)
    assert back.skeleton is not None
    worlds = kata.world_matrices(back)
    names = back.skeleton.names
    for side, sign in (("L", x), ("R", -x)):
        reach = worlds[names.index(f"LowerArm.{side}")][:3, 3] - worlds[names.index(f"UpperArm.{side}")][:3, 3]
        assert np.allclose(reach / np.linalg.norm(reach), [sign, 0, 0], atol=1e-5)
    assert np.allclose(kata.evaluate(back)["head.face"], kata.evaluate(start)["head.face"], atol=1e-6)
    assert all(entry["subject"] != "rest pose" for entry in kata.export(start, "vrm1", mapping, META)[1]["manifest"])


@pytest.mark.parametrize(("across", "expected"), [([0, 0, 0.02], []), ([0, 0.02, 0], ["suspect"])])
def test_vrm_export_flags_a_palm_off_the_t_pose(across: list[float], expected: list[str]) -> None:
    hand = {
        "finger.L.index.01": ("Index.L", "hand.L", [0.08 + across[0], across[1], across[2]]),
        "finger.L.little.01": ("Little.L", "hand.L", [0.08 - across[0], -across[1], -across[2]]),
    }
    bones = {**BONES, **{bone: joint for bone, (joint, _, _) in hand.items()}}
    _, receipt = kata.export(humanoid({**JOINTS, **hand}), "vrm1", {"bones": bones}, META)
    manifest = receipt["manifest"]
    palms = [entry["kind"] for entry in manifest if entry["subject"] == "rest pose left palm (toward -Y)"]
    assert palms == expected


def test_toon_values_vrm_does_not_allow_are_written_at_its_limit_and_listed(tmp_path: Path) -> None:
    channels = {
        "order.queue_offset": (30, "renderQueueOffsetNumber", 9),
        "shade": ([2, 0.5, -1], "shadeColorFactor", [1, 0.5, 0]),
        "gi_equalization": (-1, "giEqualizationFactor", 0),
        "matcap": ([2, 2, 2], "matcapFactor", [1, 1, 1]),
        "rim.color": ([0, 3, 0], "parametricRimColorFactor", [0, 1, 0]),
        "rim.lighting_mix": (4, "rimLightingMixFactor", 1),
        "rim.fresnel_power": (-2, "parametricRimFresnelPowerFactor", 0),
        "outline.color": ([0, 0, 5], "outlineColorFactor", [0, 0, 1]),
        "outline.lighting_mix": (4, "outlineLightingMixFactor", 1),
        "rim.lift": (4, "parametricRimLiftFactor", 4),
        "uv_animation.scroll_x": (-7, "uvAnimationScrollXSpeedFactor", -7),
    }
    toon = {
        "channels": {name: {"value": value} for name, (value, _, _) in channels.items()},
        "outline": {"mode": "hull", "width": -0.5, "unit": "screen_ratio"},
    }
    with pytest.warns(UserWarning, match="outside the range"):
        character = humanoid().with_material("skin", {"toon": toon})
    data, receipt = kata.export(character, "vrm1", {"bones": BONES}, META)
    file = tmp_path / "far.vrm"
    file.write_bytes(data)
    validate(file)
    mtoon = gltf_json(file)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    expected = {field: written for _, field, written in channels.values()} | {"outlineWidthFactor": 0}
    assert {field: mtoon[field] for field in expected} == expected
    notes = [e["note"] for e in receipt["manifest"] if e["kind"] == "converted" and e["subject"] == "material skin"]
    listed = {note.split()[0].removeprefix("mtoon.") for note in notes if "outside what vrm1 allows" in note}
    assert listed == expected.keys() - {"parametricRimLiftFactor", "uvAnimationScrollXSpeedFactor"}
    assert "mtoon.renderQueueOffsetNumber 30 is outside what vrm1 allows; wrote 9" in notes


def test_a_two_colour_ramp_exports_as_mtoon_shift_and_toony_and_survives_a_second_export(tmp_path: Path) -> None:
    low, high = -0.235, 0.145
    ramp = {"stops": [{"at": low, "color": "shade"}, {"at": high, "color": "base"}], "interpolation": "linear"}
    toon = {"channels": {"shade": {"value": [0.5, 0.4, 0.3]}, "studio.fuzz": {"value": 1}}, "ramp": ramp}
    character = humanoid().with_material("skin", {"toon": toon})
    data, receipt = kata.export(character, "vrm1", {"bones": BONES}, META)
    file = tmp_path / "ramp.vrm"
    file.write_bytes(data)
    validate(file)
    mtoon = gltf_json(file)["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert mtoon["shadingShiftFactor"] == pytest.approx(-(low + high) / 2, abs=1e-6)
    assert mtoon["shadingToonyFactor"] == pytest.approx(1 - (high - low) / 2, abs=1e-6)
    assert any(
        e["kind"] == "dropped" and "studio.fuzz" in e["note"]
        for e in receipt["manifest"]
        if e["subject"] == "material skin"
    )
    back, _ = kata.load(file)
    stops = back.materials["skin"]["toon"]["ramp"]["stops"]
    assert [stop["at"] for stop in stops] == pytest.approx([low, high], abs=1e-6)
    again, _ = kata.export(back, "vrm1", {"bones": BONES}, META)
    (tmp_path / "again.vrm").write_bytes(again)
    second = gltf_json(tmp_path / "again.vrm")["materials"][0]["extensions"]["VRMC_materials_mtoon"]
    assert second.keys() == mtoon.keys()
    for key in ("shadingShiftFactor", "shadingToonyFactor", "shadeColorFactor"):
        assert second[key] == pytest.approx(mtoon[key], abs=1e-6)
