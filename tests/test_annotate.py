import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.helpers import META, data, validate

EXPECTED = data("annotate-expected")


def within(path: str, role: str) -> bool:
    return path == role or path.startswith(role + ".")


def landmark(character: kata.Character, path: str, name: str) -> np.ndarray[Any, np.dtype[np.float32]]:
    part = character.part(path)
    face, weights = part.landmarks[name]
    point: np.ndarray[Any, np.dtype[np.float32]] = (
        np.asarray(weights, dtype=np.float32) @ part.positions[part.indices[face]]
    )
    return point


def test_annotate_names_parts_and_joints_in_the_standard_and_says_how_it_knows() -> None:
    annotated, report = kata.annotate(sample())
    assert annotated.standard == kata.default_standard()["version"] == report["standard"]
    assert annotated.parts() == ["body.skin", "hair.front", "hair.tail"]
    parts = {part["from"]: part for part in report["parts"]}
    assert (parts["body"]["status"], parts["body"]["path"]) == ("inferred", "body.skin")
    assert parts["hair.tail"]["status"] == "authored"
    assert annotated.mapping["bones"] == {"head": "head", "pelvis": "hips", "spine": "spine"}
    assert annotated.mapping["expressions"]["eye.blink"][0]["morph"] == "blink"
    assert report["summary"]["joints"]["inferred"] == 3
    assert {item["status"] for item in report["joints"]} == {"inferred", "missing"}
    assert all(set(item) >= {"name", "status", "confidence", "evidence"} for item in report["landmarks"])
    assert report["facing"]["turned"] is False
    assert annotated.part("body.skin").recipe == [{"op": "annotate", "params": {"from": "body", "source": "generic"}}]


def test_semantics_survive_an_edit_and_a_save(tmp_path: Path) -> None:
    annotated, _ = kata.annotate(sample())
    skin = annotated.part("body.skin")
    edited = annotated.with_part("body.skin", skin.replace(positions=skin.positions + 0.01))
    steps = edited.part("body.skin").recipe
    assert [(step["op"], step.get("id")) for step in steps] == [("annotate", None), ("edit", "edit#1")]
    assert steps[0]["params"] == {"from": "body", "source": "generic"}
    assert edited.mapping == annotated.mapping
    assert edited.part("body.skin").regions.keys() == skin.regions.keys()
    assert edited.part("body.skin").landmarks == skin.landmarks
    edited.save(tmp_path / "edited.glb")
    again, report = kata.load(tmp_path / "edited.glb")
    assert (report.defaults, report.losses) == ([], [])
    assert (again.mapping, again.standard) == (edited.mapping, edited.standard)
    diff = kata.diff(edited, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])
    reannotated, again_report = kata.annotate(again)
    assert reannotated.parts() == again.parts()
    assert {part["status"] for part in again_report["parts"]} == {"authored"}


def test_without_part_drops_its_expression_binds() -> None:
    annotated, _ = kata.annotate(sample())
    binds = annotated.mapping["expressions"]["eye.blink"]
    assert {bind["part"] for bind in binds} == {"body.skin", "hair.front", "hair.tail"}
    fewer = annotated.without_part("hair.front")
    assert {bind["part"] for bind in fewer.mapping["expressions"]["eye.blink"]} == {"body.skin", "hair.tail"}
    assert "mapping/expressions.eye.blink" in kata.diff(annotated, fewer).changed


def test_with_mapping_takes_kata_names_and_checks_joints_and_morphs() -> None:
    character = sample().with_mapping({"bones": {"pelvis": "hips"}})
    assert character.mapping == {"bones": {"pelvis": "hips"}}
    with pytest.raises(ValueError, match="names joint chest; joints: hips, spine, head"):
        character.with_mapping({"bones": {"chest": "chest"}})
    with pytest.raises(ValueError, match="binds morph wink of part body; morphs: blink"):
        character.with_mapping({"expressions": {"eye.wink.L": [{"part": "body", "morph": "wink", "weight": 1.0}]}})
    turned = kata.pose(character, {"name": "lean", "bones": {"pelvis": {"axis": [1, 0, 0], "degrees": 10}}})
    assert kata.diff(character, turned).changed == ["skeleton/rotations"]


def test_unknown_source_lists_the_source_maps() -> None:
    with pytest.raises(ValueError, match="source maps: generic, vroid, mmd, mixamo"):
        kata.annotate(sample(), "blender")
    assert {"generic", "vroid", "mmd", "mixamo", "vrm0", "vrm1"} <= set(kata.sources())


def test_cli_annotates_and_prints_the_report(sample_glb: Path, cli_json: Callable[..., Any]) -> None:
    out = sample_glb.with_name("out.glb")
    assert cli_json("model", "annotate", sample_glb, out, "--rest=false")["parts"][0]["path"] == "body.skin"
    assert cli_json("model", "mapping", out)["bones"]["pelvis"] == "hips"


ASSETS = sorted(EXPECTED)


def loaded(name: str) -> kata.Character:
    character, _ = kata.load(Path(os.environ["KATA_ANIME_REFS"]) / str(EXPECTED[name]["file"]))
    return character


@pytest.mark.local_resource
@pytest.mark.parametrize("name", ASSETS)
def test_local_assets_get_the_expected_roles_and_facing(name: str) -> None:
    annotated, report = kata.annotate(loaded(name))
    expected = EXPECTED[name]
    assert report["source"]["name"] == expected["source"]
    assert report["facing"]["turned"] == expected["turned"]
    paths = {part["from"]: part["path"] for part in report["parts"]}
    wrong = {source: paths[source] for source, role in expected["roles"].items() if not within(paths[source], role)}
    assert wrong == {}
    assert report["losses"] == []
    assert set(annotated.parts()) == set(paths.values())


@pytest.mark.local_resource
@pytest.mark.parametrize("name", ASSETS)
def test_local_assets_get_landmarks_on_the_right_sides_and_the_standard_rest(name: str) -> None:
    annotated, report = kata.annotate(loaded(name))
    face = next(path for path in annotated.parts("head.face") if "eye.L.inner" in annotated.part(path).landmarks)
    at = {
        mark: landmark(annotated, face, mark) for mark in ("eye.L.inner", "eye.L.outer", "eye.R.inner", "eye.R.outer")
    }
    assert 0 < at["eye.L.inner"][0] < at["eye.L.outer"][0]
    assert 0 > at["eye.R.inner"][0] > at["eye.R.outer"][0]
    mouth = next(path for path in annotated.parts("head.face") if "mouth.L" in annotated.part(path).landmarks)
    assert landmark(annotated, mouth, "mouth.L")[0] > landmark(annotated, mouth, "mouth.R")[0]
    assert landmark(annotated, mouth, "mouth.L")[1] < at["eye.L.inner"][1]
    nose = next(path for path in annotated.parts("head.face") if "nose.tip" in annotated.part(path).landmarks)
    assert landmark(annotated, nose, "nose.tip")[2] > at["eye.L.inner"][2]
    skin = next(path for path in annotated.parts("body.skin") if "elbow.L" in annotated.part(path).landmarks)
    assert landmark(annotated, skin, "elbow.L")[0] > 0 > landmark(annotated, skin, "elbow.R")[0]
    skeleton = annotated.skeleton
    assert skeleton is not None
    worlds = kata.world_matrices(annotated)
    bones = annotated.mapping["bones"]
    standard = kata.default_standard()
    for aim in standard["rest"]["aims"]:
        if aim["joint"] in report["rest"]["missing"]:
            continue
        start, end = (worlds[skeleton.names.index(bones[aim[key]])][:3, 3] for key in ("joint", "toward"))
        direction = (end - start) / np.linalg.norm(end - start)
        side = standard["skeleton"]["sides"][aim["joint"].split(".")[-1]]
        if "down" in aim:
            angle = np.radians(aim["down"])
            want = [side * np.cos(angle), -np.sin(angle), 0.0]
        else:
            angle = np.radians(aim["out"])
            want = [side * np.sin(angle), -np.cos(angle), 0.0]
        assert np.degrees(np.arccos(np.clip(direction @ want, -1, 1))) <= standard["rest"]["tolerance"], aim


@pytest.mark.local_resource
def test_local_vrm_keeps_authored_humanoid_and_expressions_and_exports_again(tmp_path: Path) -> None:
    character = loaded("shino")
    annotated, report = kata.annotate(character)
    authored = {item["name"] for item in report["joints"] if item["status"] == "authored"}
    assert authored == set(character.mapping["bones"])
    assert {item["name"] for item in report["expressions"] if item["status"] == "authored"} == set(
        character.mapping["expressions"]
    )
    blink = {bind["part"] for bind in annotated.mapping["expressions"]["eye.blink"]}
    face = {path for role in ("head.face", "eye", "brow", "mouth") for path in annotated.parts(role)}
    assert blink <= face
    assert blink & set(annotated.parts("eye.lashes"))
    vrm, _ = kata.export(annotated, "vrm1", meta=META)
    (tmp_path / "out.vrm").write_bytes(vrm)
    validate(tmp_path / "out.vrm")


def test_parallel_chains_use_the_weighted_joint_only_at_the_same_pivot() -> None:
    names = ["hips", "left_up_leg", "left_calf", "left_thigh", "left_shin"]
    offsets = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 0], [1, 0, 0], [0, -1, 0]], float)
    binds = np.tile(np.eye(4), (len(names), 1, 1))
    binds[:, :3, 3] = -offsets
    binds[[2, 4], 0, 3] = -1
    part = kata.Part(
        [[0, 0, 0], [1, 0, 0], [1, -1, 0]],
        [[0, 1, 2]],
        joints=[[i, 1, 0, 0] for i in (0, 3, 4)],
        weights=[[1, 0, 0, 0]] * 3,
    )

    def build() -> kata.Character:
        skeleton = kata.Skeleton(names, [-1, 0, 1, 0, 3], offsets, [[0, 0, 0, 1]] * 5, np.ones((5, 3)), binds)
        return kata.Character().with_skeleton(skeleton).with_part("body", part)

    subject = build()
    result = kata.annotate(subject, "generic", rest=False).value
    assert result.mapping["bones"]["thigh.L"] == names[3]
    assert result.mapping["bones"]["shin.L"] == names[4]
    given = subject.with_mapping({"bones": {"thigh.L": names[1]}})
    assert kata.annotate(given, "generic", rest=False).value.mapping["bones"]["shin.L"] == names[2]
    offsets[3, 0] += 1
    binds[3:, 0, 3] -= 1
    assert kata.annotate(build(), "generic", rest=False).value.mapping["bones"]["thigh.L"] == names[1]
