import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.test_export import BONES, META, humanoid, validate


def skeleton(character: kata.Character) -> kata.Skeleton:
    assert character.skeleton is not None
    return character.skeleton


def test_joint_names_are_free_strings_kept_through_save(tmp_path: Path) -> None:
    character = sample()
    names = {"head": "toe1-1.L", "spine": "HairJoint-6f5e8bc3 (Instance)"}
    renamed = kata.rename_joints(character, names)
    renamed.save(tmp_path / "out.glb")
    again, report = kata.load(tmp_path / "out.glb")
    assert skeleton(again).names == ["hips", "HairJoint-6f5e8bc3 (Instance)", "toe1-1.L"]
    assert (report.defaults, report.losses) == ([], [])
    assert kata.part_path("02 Hair | Low tail.L") == "02_Hair_Low_tail.L"
    assert "unique within the skeleton" in kata.spec()["convention"]["joint_names"]
    with pytest.raises(ValueError, match="joint name hips appears twice"):
        kata.rename_joints(character, {"spine": "hips"})


def test_with_skeleton_changes_joint_count_and_parts_in_one_step() -> None:
    character = sample()
    two = skeleton(character).replace(
        names=["hips", "head"],
        parents=[-1, 0],
        translations=[[0.0, 1.0, 0.0], [0.0, 0.6, 0.0]],
        rotations=[[0, 0, 0, 1]] * 2,
        scales=[[1, 1, 1]] * 2,
        inverse_binds=[np.eye(4)] * 2,
    )
    with pytest.raises(ValueError, match="vertex 0 slot 0 names joint 2 \\(weight 1\\); the skeleton has 2 joints"):
        character.with_skeleton(two)
    parts = {path: character.part(path).replace(joints=[[1, 0, 0, 0]] * 4) for path in character.parts()}
    edited = character.with_skeleton(two, parts=parts)
    assert skeleton(edited).names == ["hips", "head"]
    assert edited.part("body").joints is not None
    with pytest.raises(ValueError, match="pad unused slots with joint 0"):
        character.with_part("body", character.part("body").replace(joints=[[2, 7, 0, 0]] * 4))


def bound(character: kata.Character) -> kata.Character:
    binds = np.linalg.inv(kata.world_matrices(character))
    return character.with_skeleton(skeleton(character).replace(inverse_binds=binds))


def test_prune_and_retarget_keep_the_bind_pose() -> None:
    character = bound(sample())
    rest = kata.evaluate(character)
    pruned, receipt = kata.prune_joints(character, ["hips", "spine"])
    assert receipt["moves"] == {"head": "spine"}
    assert skeleton(pruned).names == ["hips", "spine"]
    assert all(np.allclose(kata.evaluate(pruned)[path], points) for path, points in rest.items())
    retargeted, receipt = kata.retarget(character, skeleton(pruned))
    assert receipt["moves"] == {"hips": "hips", "spine": "spine", "head": "spine"}
    assert receipt.defaults == ["joints: joints with equal names"]
    assert kata.diff(pruned, retargeted).changed == []
    with pytest.raises(ValueError, match="carry weight"):
        kata.prune_joints(character, [])
    bare = character.with_skeleton(character.skeleton, parts={})
    for path in bare.parts():
        bare = bare.without_part(path)
    assert kata.prune_joints(bare, [])[0].skeleton is None
    with pytest.raises(ValueError, match="give None for no skeleton"):
        character.with_skeleton(skeleton(character).replace(names=[], parents=np.zeros(0, dtype=np.int32)))


def test_geometry_helpers_take_and_return_arrays() -> None:
    part = kata.Part(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]],
        indices=[[0, 1, 2], [4, 5, 3]],
        uvs=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 1.0], [1.0, 0.5]],
    )
    welded, remap, report = kata.weld(part)
    assert remap.tolist() == [0, 1, 2, 3, 2, 1]
    assert welded.indices.tolist() == [[0, 1, 2], [2, 1, 3]]
    assert report == {"vertices": [6, 4], "differing": {"uvs": 2}, "degenerate_faces": 0}
    assert np.array_equal(kata.vertex_normals(part.positions, part.indices), [[0, 0, 1]] * 6)
    assert [loop.tolist() for loop in kata.boundary_loops(part.positions, part.indices)] == [[0, 1, 3, 2]]
    with pytest.raises(ValueError, match="faces reference vertex 9"):
        kata.vertex_normals(part.positions, [[0, 1, 9]])
    joints, weights = kata.pack_weights([[0, 2, 0, 6, 1]], limit=2)
    assert (joints.tolist(), weights.tolist()) == ([[3, 1, 0, 0]], [[0.75, 0.25, 0, 0]])
    joints, weights = kata.limit_weights([[1, 1, 2, 0]], [[0.25, 0.25, 0.25, 0.25]])
    assert (joints.tolist(), weights.tolist()) == ([[1, 0, 2, 0]], [[0.5, 0.25, 0.25, 0]])
    with pytest.raises(ValueError, match="one column per joint"):
        kata.pack_weights([1.0, 0.0])


def test_cli_edits_the_skeleton(sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"

    def run(*args: str) -> Any:  # noqa: ANN401
        done = subprocess.run([binary, *args], capture_output=True, text=True, check=False, cwd=tmp_path)  # noqa: S603
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    joints = run("skeleton", "get", str(sample_glb))
    assert [(joint["name"], joint["parent"]) for joint in joints] == [
        ("hips", None),
        ("spine", "hips"),
        ("head", "spine"),
    ]
    (tmp_path / "keep.json").write_text(json.dumps(["hips", "spine"]))
    assert run("skeleton", "prune", str(sample_glb), "pruned.glb", "--keep=keep.json")["moves"] == {"head": "spine"}
    (tmp_path / "names.json").write_text(json.dumps({"spine": "Spine-1"}))
    renamed = run("skeleton", "rename", "pruned.glb", "renamed.glb", "--names=names.json")
    assert renamed["diff"]["changed"] == ["skeleton/names"]
    retargeted = run("skeleton", "retarget", str(sample_glb), "retargeted.glb", "--skeleton=pruned.glb")
    assert retargeted["moves"]["head"] == "spine"
    assert skeleton(kata.load(tmp_path / "retargeted.glb")[0]).names == ["hips", "spine"]


def test_export_sums_a_joint_named_in_two_slots(tmp_path: Path) -> None:
    character = humanoid()
    face = character.part("head.face")
    assert face.joints is not None
    head = int(face.joints[0, 0])
    twice = character.with_part(
        "head.face", face.replace(joints=[[head, head, 0, 0]] * 4, weights=[[0.5, 0.5, 0, 0]] * 4)
    )
    vrm, receipt = kata.export(twice, "vrm1", {"bones": BONES}, META)
    manifest = receipt["manifest"]
    assert {
        "kind": "converted",
        "subject": "part head.face",
        "note": "4 vertices name a joint in more than one slot; its weights are summed into one slot "
        "(glTF allows a joint once per vertex)",
    } in manifest
    (tmp_path / "out.vrm").write_bytes(vrm)
    validate(tmp_path / "out.vrm")


def test_export_says_when_the_character_faces_minus_z() -> None:
    character = humanoid()
    facing = "the character faces -Z: thigh.L lies at -X of thigh.R"
    _, receipt = kata.export(character, "vrm1", {"bones": BONES}, META)
    manifest = receipt["manifest"]
    assert not [entry for entry in manifest if entry["note"].startswith(facing)]
    bones = skeleton(character)
    turned = character.with_skeleton(bones.replace(translations=bones.translations * [-1, 1, -1]))
    _, receipt = kata.export(turned, "vrm1", {"bones": BONES}, META)
    manifest = receipt["manifest"]
    assert [entry["kind"] for entry in manifest if entry["note"].startswith(facing)] == ["suspect"]
