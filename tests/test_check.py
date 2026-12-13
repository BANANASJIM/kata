import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

POSES = {
    "schema": 2,
    "poses": [{"name": "rest"}, {"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}}],
}
MAPPING = {
    "bones": {"head": "head", "neck": "spine"},
    "expressions": {"eye.blink": [{"part": "body", "morph": "blink", "weight": 1.0}]},
}
RELATIONS = {
    "allowed_contacts": [{"a": "hair", "b": "hair"}],
    "rigid_attachments": [{"part": "body", "joint": "hips", "tolerance": 0.001}],
}


def crossed(sample_glb: Path) -> kata.Character:
    character, _ = kata.load(sample_glb)
    tail = character.part("hair.tail")
    upright = [[0.04, 1.45, -0.05], [0.04, 1.45, 0.05], [0.04, 1.65, -0.05], [0.04, 1.65, 0.05]]
    return character.with_part("hair.tail", tail.replace(positions=upright))


def pairs(report: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    return [(f["pose"], f["kind"], f["a"]["path"], f["b"]["path"]) for f in report["findings"]]


def test_relations_are_data_that_save_keeps(sample_glb: Path, tmp_path: Path) -> None:
    character, _ = kata.load(sample_glb)
    edited = character.with_relations(RELATIONS)
    assert kata.diff(character, edited).created == [
        "relations/allowed_contacts",
        "relations/rigid_attachments",
    ]
    edited.save(tmp_path / "out.glb")
    reloaded, report = kata.load(tmp_path / "out.glb")
    assert (reloaded.relations, report.losses) == (RELATIONS, [])


def test_check_locates_pairs_detachments_and_deltas(sample_glb: Path) -> None:
    character = crossed(sample_glb).with_relations(RELATIONS)
    report = kata.check(character, poses=POSES)
    assert report["coverage"]["poses"] == ["rest", "nod"]
    assert pairs(report) == [
        ("rest", "intersection", "body", "hair.tail"),
        ("rest", "contact", "hair.bangs", "hair.tail"),
        ("nod", "intersection", "body", "hair.tail"),
        ("nod", "contact", "hair.bangs", "hair.tail"),
        ("nod", "detached", "body", "hips"),
    ]
    assert report["problems"] == 3
    assert report["findings"][-1]["a"]["joints"] == ["head"]
    later = kata.check(character.without_part("hair.tail"), poses=POSES, baseline=report)
    assert (later["delta"]["decreased"], later["delta"]["increased"]) == (2, 0)
    assert kata.check(character, poses=POSES, relations={})["problems"] == 4


def test_default_poses_resolve_through_the_mapping_and_say_what_was_defaulted(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    names = [pose["name"] for pose in kata.default_poses()["poses"]]
    bare = kata.check(character)
    assert bare["coverage"]["poses"] == ["rest"]
    assert [d.split(":")[0] for d in bare["defaults"]] == ["touch", "poses", "relations", "mapping"]
    mapped = kata.check(character, mapping=MAPPING, relations={})
    assert mapped["coverage"]["poses"] == [
        "rest",
        "head_turn_left",
        "head_turn_right",
        "head_down",
        "head_up",
        "eye.blink",
    ]
    skipped = [skip["what"] for skip in mapped["coverage"]["skipped_poses"]]
    assert sorted(mapped["coverage"]["poses"] + skipped) == sorted(names)
    assert [d.split(":")[0] for d in mapped["defaults"]] == ["touch", "poses"]


def test_wrong_shapes_say_where(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    with pytest.raises(ValueError, match="poses: unknown field `angle`"):
        kata.check(character, poses={"schema": 2, "poses": [{"name": "x", "angle": 3}]})
    flat = {"schema": 2, "poses": [{"name": "x", "joints": {"head": {"axis": [0, 0, 0], "degrees": 3}}}]}
    with pytest.raises(ValueError, match="zero or non-finite axis"):
        kata.check(character, poses=flat)


def test_cli_check_prints_the_report_and_exits_3_on_problems(
    sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]
) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    (tmp_path / "poses.json").write_text(json.dumps(POSES))
    crossed(sample_glb).save(tmp_path / "crossed.glb")

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([binary, *args], capture_output=True, text=True, check=False, cwd=tmp_path)  # noqa: S603

    assert run("check", "run", str(sample_glb), "--poses=poses.json").returncode == 0
    first = run("check", "run", "crossed.glb", "--poses=poses.json")
    assert first.returncode == 3, first.stderr
    (tmp_path / "base.json").write_text(first.stdout)
    report = json.loads(first.stdout)
    assert report == kata.check(kata.load(tmp_path / "crossed.glb")[0], poses=POSES)
    table = run("check", "run", "crossed.glb", "--poses=poses.json", "--baseline=base.json", "--format=csv")
    assert table.returncode == 0, "nothing rose against the baseline"
    lines = table.stdout.splitlines()
    assert lines[0].split(",")[:4] == ["pose", "kind", "a", "a_faces"]
    assert len(lines) == 1 + len(report["findings"])
    assert {len(line.split(",")) for line in lines} == {len(lines[0].split(","))}
    assert json.loads(run("check", "poses").stdout) == kata.default_poses()
    assert json.loads(run("check", "thresholds").stdout) == kata.default_thresholds()
    given = run("check", "run", "crossed.glb", "--poses=poses.json", "--touch=0.5")
    assert json.loads(given.stdout)["inputs"]["touch"] == 0.5
    missing = run("check", "run", str(sample_glb), "--baseline=nope.json")
    assert (missing.returncode, json.loads(missing.stderr)["code"]) == (1, "io")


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
    sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]
) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    (tmp_path / "nod.json").write_text(
        json.dumps({"name": "nod", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 30}}})
    )
    done = subprocess.run(  # noqa: S603
        [binary, "model", "pose", str(sample_glb), "posed.glb", "--pose=nod.json"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert (done.returncode, json.loads(done.stdout)["diff"]["changed"]) == (0, ["skeleton/rotations"])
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
    sample_glb: Path, tmp_path: Path, cargo_metadata: dict[str, Any]
) -> None:
    binary = Path(cargo_metadata["target_directory"]) / "debug" / "kata"
    pose = next(p for p in kata.default_poses()["poses"] if p["name"] == "head_down")
    (tmp_path / "pose.json").write_text(json.dumps(pose))
    (tmp_path / "mapping.json").write_text(json.dumps(MAPPING))
    character, _ = kata.load(sample_glb)
    for verb, op in [("pose", kata.pose), ("bake-rest", kata.bake_rest_pose)]:
        done = subprocess.run(  # noqa: S603
            [binary, "model", verb, str(sample_glb), "out.glb", "--pose=pose.json", "--mapping=mapping.json"],
            capture_output=True,
            text=True,
            check=False,
            cwd=tmp_path,
        )
        assert done.returncode == 0, done.stderr
        written, _ = kata.load(tmp_path / "out.glb")
        assert kata.diff(op(character, pose, MAPPING), written).changed == []
