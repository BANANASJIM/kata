import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import crossed, resolved

MAPPING = {
    "bones": {"head": "head", "neck": "spine"},
    "expressions": {"eye.blink": [{"part": "body", "morph": "blink", "weight": 1.0}]},
}


def test_bundled_poses_resolve_through_the_mapping(sample_glb: Path, cli_json: Callable[..., Any]) -> None:
    character, _ = kata.load(sample_glb)
    assert cli_json("check", "poses") == kata.default_poses()
    assert [pose["name"] for pose in resolved(character)] == ["rest"]
    mapped = resolved(character, MAPPING)
    names = ["rest", "head_turn_left", "head_turn_right", "head_down", "head_up", "eye.blink"]
    assert [pose["name"] for pose in mapped] == names
    for pose in kata.default_poses()["poses"]:
        if pose in mapped:
            kata.pose(character, pose, MAPPING)
        else:
            with pytest.raises(kata.KataError, match="which the mapping does not name"):
                kata.pose(character, pose, MAPPING)


def test_wrong_shapes_say_where(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(ValueError, match="pose: unknown field `angle`"):
        kata.pose(character, {"name": "x", "angle": 3})
    with pytest.raises(ValueError, match="zero or non-finite axis"):
        kata.pose(character, {"name": "x", "joints": {"head": {"axis": [0, 0, 0], "degrees": 3}}})


def test_a_morph_folds_a_part_through_itself_and_a_closed_seam_only_touches() -> None:
    flat: list[list[float]] = [[-1, -5, -1], [1, -5, -1], [0, -5, 1]]
    lid = [[-0.5, -4.00001, -0.2], [0.5, -3.99999, -0.2], [0, -3.99999, 0.3]]

    def lower(*drops: float) -> kata.Morph:
        return kata.Morph([[0, 0, 0]] * 3 + [[0, -drop, 0] for drop in drops])

    morphs = {"frown": lower(1.3, 0.7, 0.7), "close": lower(1, 1, 1)}
    lids = kata.Part([*flat, *lid], [[0, 1, 2], [3, 4, 5]], morphs=morphs)
    character = kata.Character().with_part("face.lids", lids)
    for name, touch, crossing in [("frown", 1e-4, 1), ("close", 1e-4, 0), ("close", 0, 1)]:
        pose = {"name": name, "morphs": [{"part": "face.lids", "morph": name, "weight": 1}]}
        hits = kata.intersecting_faces(
            kata.evaluate(kata.pose(character, pose))["face.lids"], lids.indices, touch=touch
        )
        assert (len(hits["crossing"]), len(hits["touching"])) == (crossing, 1 - crossing), (name, touch)


def test_kernel_and_intersection_are_callable_directly(sample_glb: Path) -> None:
    character = crossed(sample_glb)
    nod = {"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 90}}}
    posed = kata.pose(character, nod)
    assert kata.diff(character, posed).changed == ["skeleton/rotations"]
    rest, after = kata.evaluate(character), kata.evaluate(posed)
    assert rest["body"].shape == (4, 3)
    assert not np.allclose(rest["body"], after["body"])
    worlds = kata.world_matrices(posed)
    assert worlds.shape == (3, 4, 4)
    assert np.allclose(worlds[2] @ [0, 0, 0, 1], [0, 1.2, 0.4, 1], atol=1e-6)
    body, tail = character.part("body"), character.part("hair.tail")
    hits = kata.intersecting_faces(body.positions, body.indices, tail.positions, tail.indices)
    assert hits["crossing"].dtype == np.uint32
    assert hits["crossing"].shape[1] == 2
    assert len(hits["crossing"]) > 0
    assert hits["touching"].shape == (0, 2)
    with pytest.raises(ValueError, match="a_faces reference vertex 9"):
        kata.intersecting_faces(body.positions, [[0, 1, 9]], tail.positions, tail.indices)
    with pytest.raises(ValueError, match="joints"):
        kata.pose(character, {"name": "x", "joints": {"tail": {"axis": [1, 0, 0], "degrees": 3}}})


def test_cli_model_pose_writes_the_posed_character(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    (tmp_path / "nod.json").write_text(
        json.dumps({"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}})
    )
    done = cli_json("model", "pose", sample_glb, "posed.glb", "--pose=nod.json", cwd=tmp_path)
    assert done["diff"]["changed"] == ["skeleton/rotations"]
    posed, _ = kata.load(tmp_path / "posed.glb")
    expected = kata.pose(kata.load(sample_glb)[0], json.loads((tmp_path / "nod.json").read_text()))
    assert kata.diff(expected, posed).changed == []


def test_intersecting_faces_checks_one_mesh_and_tells_touching_from_crossing() -> None:
    flat = [[-1, 0, -1], [1, 0, -1], [0, 0, 1]]
    faces = [[0, 1, 2], [3, 4, 5]]
    shallow = np.array([*flat, [-0.5, -0.001, -0.2], [0.5, 0.001, -0.2], [0, 0.001, 0.3]])
    assert kata.intersecting_faces(shallow, faces)["crossing"].tolist() == [[0, 1]]
    hits = kata.intersecting_faces(shallow, faces, touch=0.002)
    assert (hits["crossing"].tolist(), hits["touching"].tolist()) == ([], [[0, 1]])
    fin = np.array([[0, 0, 0], [2, 0, -1], [2, 0, 1], [0, 0, 0], [1, -1, 0], [1, 1, 0]])
    assert kata.intersecting_faces(fin, faces, touch=0.01)["crossing"].tolist() == [[0, 1]]
    with pytest.raises(ValueError, match="together"):
        kata.intersecting_faces(fin, faces, fin)


def test_pose_takes_the_pose_set_shape_through_a_mapping(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    bundled = {pose["name"]: pose for pose in kata.default_poses()["poses"]}
    by_bone = kata.pose(character, bundled["head_down"], MAPPING)
    turn = bundled["head_down"]["bones"]
    by_joint = kata.pose(character, {"name": "nod", "joints": {"head": turn["head"], "spine": turn["neck"]}})
    assert kata.diff(by_bone, by_joint).changed == []
    blinked = kata.pose(character, bundled["eye.blink"], MAPPING)
    assert kata.diff(character, blinked).changed == ["body/positions"]
    with pytest.raises(ValueError, match="bone head"):
        kata.pose(character, bundled["head_down"])


def test_bake_rest_pose_keeps_the_look_and_makes_it_the_rest(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    nod = {"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}, "expressions": {"eye.blink": 1.0}}
    posed = kata.pose(character, nod, MAPPING)
    baked = kata.bake_rest_pose(character, nod, MAPPING)
    for path, positions in kata.evaluate(posed).items():
        assert np.allclose(kata.evaluate(baked)[path], positions, atol=1e-6)
        assert np.allclose(baked.part(path).positions, positions, atol=1e-6)
    assert kata.diff(posed, baked).changed == [
        *(
            f"{path}/{field}"
            for path in ["body", "hair.bangs", "hair.tail"]
            for field in ["morphs.blink.positions", "positions"]
        ),
        "skeleton/inverse_binds",
    ]


def test_cli_model_pose_and_bake_rest_take_a_mapping(
    sample_glb: Path, tmp_path: Path, cli_json: Callable[..., Any]
) -> None:
    pose = next(p for p in kata.default_poses()["poses"] if p["name"] == "head_down")
    (tmp_path / "pose.json").write_text(json.dumps(pose))
    (tmp_path / "mapping.json").write_text(json.dumps(MAPPING))
    character, _ = kata.load(sample_glb)
    for verb, op in [("pose", kata.pose), ("bake-rest", kata.bake_rest_pose)]:
        cli_json("model", verb, sample_glb, "out.glb", "--pose=pose.json", "--mapping=mapping.json", cwd=tmp_path)
        written, _ = kata.load(tmp_path / "out.glb")
        assert kata.diff(op(character, pose, MAPPING), written).changed == []
