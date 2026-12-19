import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.helpers import VRM_FILES, gltf_json, local_data, validate


@pytest.mark.local_resource
def test_local_glb_round_trips_bit_identically(tmp_path: Path) -> None:
    character, report = kata.load(os.environ["KATA_LOCAL_GLB"])
    print(report)  # noqa: T201
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, again_report = kata.load(first)
    assert (again_report.defaults, again_report.losses) == ([], [])
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])
    again.save(second)
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.local_resource
@pytest.mark.parametrize("file", VRM_FILES, ids=[file.stem for file in VRM_FILES])
@pytest.mark.external
def test_local_vrm_loads_round_trips_and_exports(file: Path, tmp_path: Path) -> None:
    character, report = kata.load(file)
    assert character.skeleton is not None
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    character.save(first)
    again, again_report = kata.load(first)
    assert (again_report.defaults, again_report.losses) == ([], [])
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])
    again.save(second)
    assert first.read_bytes() == second.read_bytes()
    root = gltf_json(file)
    humanoid = root["extensions"].get("VRMC_vrm", root["extensions"].get("VRM"))["humanoid"]["humanBones"]
    assert len(character.mapping["bones"]) == len(humanoid)
    vrm, receipt = kata.export(character, "vrm1", meta={"name": file.stem, "authors": ["tests"]})
    manifest = receipt["manifest"]
    faces_back = any(entry["note"].startswith("the character faces -Z") for entry in manifest)
    assert faces_back == ("VRM" in root["extensions"]), "VRM 0.x files face -Z"
    (tmp_path / "out.vrm").write_bytes(vrm)
    validate(tmp_path / "out.vrm")
    print(file.stem, len(report.defaults), "defaults", len(report.losses), "losses")  # noqa: T201


def indexed_references() -> list[dict[str, Any]]:
    """Reference characters listed in the KATA_LOCAL_INDEX file, with optional test metadata."""
    if "KATA_LOCAL_INDEX" not in os.environ:
        return []
    listed = kata.resources()["resources"]
    overrides = local_data("local-references") or {}
    items = []
    for entry in listed:
        if entry["kind"] != "reference_character" or not entry["exists"]:
            continue
        meta = overrides.get(entry["name"], {})
        items.append({**entry, "human_scale": meta.get("human_scale", True)})
    return items


REFERENCES = indexed_references()
HUMAN_HEIGHT = (1.0, 2.5)


def arm_indices(character: kata.Character) -> list[tuple[int, int]]:
    assert character.skeleton is not None
    names = list(character.skeleton.names)
    bones = character.mapping.get("bones", {})
    if "upper_arm.L" in bones and "upper_arm.R" in bones:
        return [(names.index(bones["upper_arm.L"]), names.index(bones["upper_arm.R"]))]
    annotated = kata.annotate(character, rest=False).value
    bones = annotated.mapping.get("bones", {})
    if "upper_arm.L" in bones and "upper_arm.R" in bones:
        return [(names.index(bones["upper_arm.L"]), names.index(bones["upper_arm.R"]))]
    return []


def check_imported_character(file: Path, tmp_path: Path, *, character_expected: bool, human_scale: bool = True) -> None:
    character, report = kata.load(file)
    print(file.name, json.dumps({"defaults": report.defaults, "losses": report.losses}, ensure_ascii=False, indent=1))  # noqa: T201
    parts = [character.part(path) for path in character.parts()]
    skeleton = character.skeleton
    if character_expected or (skeleton is not None and any(part.joints is not None for part in parts)):
        assert skeleton is not None
        assert len(skeleton.names) > 0
        heights = np.concatenate([part.positions[:, 1] for part in parts])
        if human_scale:
            assert HUMAN_HEIGHT[0] < heights.max() - heights.min() < HUMAN_HEIGHT[1]
        worlds = kata.world_matrices(character)
        arms = arm_indices(character)
        assert arms or not (character_expected and human_scale), (
            "no left and right arm joints to check the side against"
        )
        for left, right in arms:
            assert worlds[left][0, 3] > worlds[right][0, 3], "the character's left arm is at +X"
        for path, positions in kata.evaluate(character).items():
            assert np.allclose(positions, character.part(path).positions, atol=1e-4), path
        load = np.zeros(len(skeleton.names))
        for part in parts:
            if part.joints is not None and part.weights is not None:
                assert np.allclose(part.weights.sum(axis=1), 1, atol=1e-4)
                np.add.at(load, part.joints.ravel(), part.weights.ravel())
        joint = skeleton.names[int(load.argmax())]
        nod = {"name": "nod", "joints": {joint: {"axis": [1, 0, 0], "degrees": 30}}}
        rest, posed = kata.evaluate(character), kata.evaluate(kata.pose(character, nod))
        assert any(not np.allclose(rest[path], posed[path]) for path in rest)
    glb = tmp_path / "again.glb"
    character.save(glb)
    again, _ = kata.load(glb)
    diff = kata.diff(character, again)
    assert (diff.created, diff.changed, diff.removed) == ([], [], [])


@pytest.mark.local_resource
@pytest.mark.parametrize("entry", REFERENCES, ids=[entry["name"] for entry in REFERENCES])
def test_local_reference_loads_poses_and_round_trips(entry: dict[str, Any], tmp_path: Path) -> None:
    file = Path(entry["path"])
    check_imported_character(
        file,
        tmp_path,
        character_expected=file.suffix.lower() == ".pmx",
        human_scale=bool(entry["human_scale"]),
    )
