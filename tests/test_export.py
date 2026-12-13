import json
import shutil
import subprocess
from base64 import b64decode
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

PNG = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==")
TOOLS = Path(__file__).parent.parent / "tools"

JOINTS = {
    "pelvis": ("Hips", None, [0.0, 1.0, 0.0]),
    "spine": ("Spine", "pelvis", [0.0, 0.2, 0.0]),
    "upper_chest": ("UpperChest", "spine", [0.0, 0.1, 0.0]),
    "head": ("Head", "spine", [0.0, 0.5, 0.0]),
    "upper_arm.L": ("UpperArm.L", "spine", [0.2, 0.4, 0.0]),
    "forearm.L": ("LowerArm.L", "upper_arm.L", [0.3, 0.0, 0.0]),
    "hand.L": ("Hand.L", "forearm.L", [0.3, 0.0, 0.0]),
    "upper_arm.R": ("UpperArm.R", "spine", [-0.2, 0.4, 0.0]),
    "forearm.R": ("LowerArm.R", "upper_arm.R", [-0.3, 0.0, 0.0]),
    "hand.R": ("Hand.R", "forearm.R", [-0.3, 0.0, 0.0]),
    "thigh.L": ("Thigh.L", "pelvis", [0.1, -0.05, 0.0]),
    "shin.L": ("Shin.L", "thigh.L", [0.0, -0.45, 0.0]),
    "foot.L": ("Foot.L", "shin.L", [0.0, -0.45, 0.0]),
    "thigh.R": ("Thigh.R", "pelvis", [-0.1, -0.05, 0.0]),
    "shin.R": ("Shin.R", "thigh.R", [0.0, -0.45, 0.0]),
    "foot.R": ("Foot.R", "shin.R", [0.0, -0.45, 0.0]),
}
BONES = {bone: joint for bone, (joint, _, _) in JOINTS.items() if bone != "upper_chest"}
META = {"name": "Synthetic", "authors": ["tests"]}

MATERIAL = {
    "pbrMetallicRoughness": {"baseColorFactor": [1, 0.9, 0.8, 1], "baseColorTexture": {"image": "albedo"}},
    "doubleSided": True,
    "mtoon": {
        "shadeColorFactor": [0.6, 0.5, 0.5],
        "shadeMultiplyTexture": {"image": "albedo"},
        "shadingShiftTexture": {"image": "albedo", "scale": 0.5},
        "outlineWidthMode": "worldCoordinates",
        "outlineWidthFactor": 0.002,
        "outlineColorFactor": [0, 0, 0],
    },
}


def humanoid(joints: dict[str, tuple[str, str | None, list[float]]] = JOINTS) -> kata.Character:
    names = [joint for joint, _, _ in joints.values()]
    parents = [-1 if parent is None else list(joints).index(parent) for _, parent, _ in joints.values()]
    offsets = np.array([offset for _, _, offset in joints.values()], dtype=np.float32)
    world = offsets.copy()
    for index, parent in enumerate(parents):
        if parent >= 0:
            world[index] += world[parent]
    binds = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    skeleton = kata.Skeleton(names, parents, offsets, [[0, 0, 0, 1]] * len(names), [[1, 1, 1]] * len(names), binds)
    face = kata.Part(
        positions=[[0, 1.6, 0], [0.1, 1.6, 0], [0, 1.7, 0], [0.1, 1.7, 0]],
        indices=[[0, 1, 2], [2, 1, 3]],
        uvs=[[0, 0], [1, 0], [0, 1], [1, 1]],
        joints=[[names.index("Head"), 0, 0, 0]] * 4,
        weights=[[1, 0, 0, 0]] * 4,
        morphs={"blink": kata.Morph([[0, -0.01, 0]] * 4)},
        attributes={"_face_source": [[1.0]] * 4},
        regions={"scalp": [0]},
        material="skin",
    )
    return (
        kata.Character()
        .with_skeleton(skeleton)
        .with_image("albedo", PNG, "image/png")
        .with_material("skin", MATERIAL)
        .with_part("head.face", face)
    )


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603


def validate(file: Path) -> dict[str, Any]:
    result = run(["node", str(TOOLS / "vrm-validator" / "validate.mjs"), str(file)])
    report: dict[str, Any] = json.loads(result.stdout)
    assert result.returncode == 0, [m for m in report["issues"]["messages"] if m["severity"] == 0]
    return report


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
    assert back.materials["skin"]["mtoon"]["outlineWidthMode"] == "worldCoordinates"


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


def test_cli_exports_and_prints_the_manifest(tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    glb, out = tmp_path / "in.glb", tmp_path / "out.vrm"
    humanoid().save(glb)
    (tmp_path / "mapping.json").write_text(json.dumps({"bones": BONES}))
    (tmp_path / "meta.json").write_text(json.dumps(META))
    binary = shutil.which("kata", path=str(Path(cargo_metadata["target_directory"]) / "debug"))
    assert binary
    command = [
        str(binary),
        "model",
        "export",
        str(glb),
        str(out),
        "--profile=vrm1",
        f"--mapping={tmp_path / 'mapping.json'}",
    ]
    result = run([*command, f"--meta={tmp_path / 'meta.json'}", "--format=jsonl"])
    assert result.returncode == 0, result.stderr
    assert {json.loads(line)["subject"] for line in result.stdout.splitlines()} >= {"not written", "skeleton"}
    validate(out)
    failed = run(command)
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
    assert "pbrMetallicRoughness.metallicFactor" in by_subject["material skin"]["note"]
    assert "mtoon.shadingToonyFactor" in by_subject["material skin"]["note"]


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
