from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.conftest import sample
from tests.legacy.helpers import BONES, META, humanoid, validate


def skeleton(character: kata.Character) -> kata.Skeleton:
    assert character.skeleton is not None
    return character.skeleton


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


@pytest.mark.external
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
    facing = "the character faces -Z: upper_arm.L lies at -X of upper_arm.R"
    _, receipt = kata.export(character, "vrm1", {"bones": BONES}, META)
    manifest = receipt["manifest"]
    assert not [entry for entry in manifest if entry["note"].startswith(facing)]
    bones = skeleton(character)
    turned = character.with_skeleton(bones.replace(translations=bones.translations * [-1, 1, -1]))
    _, receipt = kata.export(turned, "vrm1", {"bones": BONES}, META)
    manifest = receipt["manifest"]
    assert [entry["kind"] for entry in manifest if entry["note"].startswith(facing)] == ["suspect"]
