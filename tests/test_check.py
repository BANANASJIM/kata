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
    "expressions": {"blink": [{"part": "body", "morph": "blink", "weight": 1.0}]},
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
    assert kata.diff(character, edited).created == ["relations/allowed_contacts", "relations/rigid_attachments"]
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
    assert (later["delta"]["decreased"], later["delta"]["increased"]) == (4, 0)
    assert kata.check(character, poses=POSES, relations={})["problems"] == 4


def test_default_poses_resolve_through_the_mapping_and_say_what_was_defaulted(sample_glb: Path) -> None:
    character, _ = kata.load(sample_glb)
    names = [pose["name"] for pose in kata.default_poses()["poses"]]
    bare = kata.check(character)
    assert bare["coverage"]["poses"] == ["rest"]
    assert [d.split(":")[0] for d in bare["defaults"]] == ["no mapping given", "poses", "relations"]
    mapped = kata.check(character, mapping=MAPPING, relations={})
    assert mapped["coverage"]["poses"] == ["rest", "head_turn_left", "head_turn_right", "head_down", "head_up", "blink"]
    skipped = [skip["what"] for skip in mapped["coverage"]["skipped_poses"]]
    assert sorted(mapped["coverage"]["poses"] + skipped) == sorted(names)
    assert mapped["defaults"] == ["poses: the bundled set (default_poses)"]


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
    pairs = kata.intersecting_faces(body.positions, body.indices, tail.positions, tail.indices)
    assert pairs.dtype == np.uint32
    assert pairs.shape[1] == 2
    assert len(pairs) > 0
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
    assert (done.returncode, json.loads(done.stdout)["changed"]) == (0, ["skeleton/rotations"])
    posed, _ = kata.load(tmp_path / "posed.glb")
    expected = kata.pose(kata.load(sample_glb)[0], json.loads((tmp_path / "nod.json").read_text()))
    assert kata.diff(expected, posed).changed == []
