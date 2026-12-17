"""Edit an articulated body at rest, independent of any specific model."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.conftest import sample
from tests.test_connections import parts, reopen, rim
from tests.test_rig import bound

CHAIN: dict[str, Any] = {
    "base": {"pivot": [0, 0, 0]},
    "link": {"parent": "base", "pivot": [0, 1, 0]},
    "tip": {"parent": "link", "pivot": [0, 2, 0]},
}


def test_pose_connections_replay_from_rest_after_save(tmp_path: Path) -> None:
    ch = parts()
    paired = ch.with_part("cap", ch.part("tile"))
    attached = kata.edit_connection(paired, "tab", rim(ch))
    objects = {"base": ["cap"], "link": ["tile"]}
    transforms = {"base": {"move": [0, 0, 1]}, "link": {"rotation": [0, 0, 90]}}
    trial = kata.joint_pose(attached, CHAIN, transforms, objects=objects, dry_run="exact")
    bent = kata.joint_pose(attached, CHAIN, transforms, objects=objects)
    assert not kata.diff(attached, trial).changed
    group = bent.receipt["selection"]
    assert group == trial.receipt["selection"]
    assert group["followed"] == ["tab"]
    assert group["direct"] == ["cap", "tile"]
    np.testing.assert_allclose(bent.part("cap").positions, paired.part("cap").positions + np.array([0, 0, 1]))
    np.testing.assert_allclose(bent.part("tile").positions[0], [1, 1, 1])
    np.testing.assert_allclose(bent.part("tab").positions[:2], [[0.9, 1.1, 1.01], [0.9, 1.4, 1.01]], atol=1e-6)
    cap = bent.part("cap")
    offset = [0.01, 0, 0]
    hand = bent.value.with_part("cap", cap.replace(positions=cap.positions + offset))
    again = reopen(hand, tmp_path)
    driver, step = group["driver"], group["step"]
    assert kata.connections(again, "tile")["groups"][0]["driver"] == driver
    with pytest.raises(ValueError, match="shared joint pose"):
        kata.revise(again, "tile", kata.recipe(again, "tile")["steps"][-1]["step"], {"targets": []})
    changes = {"transforms": {"link": None, "base": {"move": [0.5, 0, 0]}}}
    revised = kata.revise(again, driver, step, changes)
    np.testing.assert_allclose(revised.part("cap").positions, paired.part("cap").positions + np.array([0.51, 0, 0]))
    np.testing.assert_allclose(revised.part("tile").positions, paired.part("tile").positions + np.array([0.5, 0, 0]))
    np.testing.assert_allclose(
        revised.part("tab").positions[:2], paired.part("tab").positions[:2] + np.array([0.5, 0, 0])
    )
    assert revised.receipt["replay"]["notes"][f"{driver}:{step}"]["solution"]["positions_m"]["tip"] == [0.5, 2, 0]


def test_edit_axes_parent_and_scale_inheritance(tmp_path: Path) -> None:
    ch = parts()
    joints = {**CHAIN, "link": {**CHAIN["link"], "x": [0, 0, 1]}}
    original = kata.joint_pose(ch, joints, objects={"link": ["tile"]})
    assert np.array_equal(original.part("tile").positions, ch.part("tile").positions)
    transforms: dict[str, Any] = {"base": {"scale": [2, 3, 4]}, "link": {"rotation": [90, 0, 0], "local": True}}
    frames = kata.joint_frames(ch, joints, transforms)["solution"]
    np.testing.assert_allclose(frames["positions_m"]["tip"], [-2, 3, 0], atol=1e-7)
    group = original.receipt["selection"]
    driver, step = group["driver"], group["step"]
    patch = {"joints": {"link": {"inherit_scale": False}}, "transforms": transforms}
    isolated = kata.revise(reopen(original.value, tmp_path), driver, step, patch)
    np.testing.assert_allclose(isolated.part("tile").positions[0], [1, 3, 0], atol=1e-7)
    pivot = {"link": {"pivot": [0, 0.5, 0], "parent": None, "x": [1, 0, 0]}}
    detached = kata.revise(isolated, driver, step, {"joints": pivot})
    np.testing.assert_allclose(detached.part("tile").positions[0], [0, 0.5, -0.5], atol=1e-7)
    with pytest.raises(ValueError, match="cycle"):
        kata.revise(original, driver, step, {"joints": {"base": {"parent": "tip"}}})


def test_weighted_body_and_fractional_turn(tmp_path: Path) -> None:
    ch = bound(sample())
    joints = kata.joint_frames(ch)["joints"]
    joints["helper"] = {"pivot": [0, 0, 0]}
    joints["spine"]["follow"] = {"source": "helper", "weight": 0.5}
    transforms = {"helper": {"rotation": {"axis": [2, 0, 0], "degrees": 120}}}
    bent = kata.joint_pose(ch, joints, transforms)
    posed = kata.pose(ch, {"name": "reference", "joints": {"spine": {"axis": [1, 0, 0], "degrees": 60}}})
    for path, points in kata.evaluate(posed).items():
        np.testing.assert_allclose(bent.part(path).positions, points, atol=1e-6)
        np.testing.assert_array_equal(bent.part(path).weights, ch.part(path).weights)
    group = bent.receipt["selection"]
    driver, step = group["driver"], group["step"]
    restored = kata.revise(reopen(bent.value, tmp_path), driver, step, {"transforms": {"helper": None}})
    for path in ch.parts():
        np.testing.assert_array_equal(restored.part(path).positions, ch.part(path).positions)


@pytest.mark.parametrize("inherit", [False, True])
def test_reach_with_pole_compensation_and_unreachable_error(*, inherit: bool) -> None:
    joints = {**CHAIN, "link": {**CHAIN["link"], "inherit_scale": inherit}}
    transforms = {"base": {"scale": [1, 1.4, 0.8]}}
    target: dict[str, Any] = {
        "middle": "link",
        "end": "tip",
        "at": [0, 2, 0],
        "pole": [2, 0, 0],
        "orient": [0, 0, 0, 1],
    }
    solution = kata.joint_frames(parts(), joints, transforms, targets=[target])["solution"]
    assert "pole" in solution["warnings"][0]
    assert "normal" in solution["warnings"][0]
    np.testing.assert_allclose(solution["positions_m"]["tip"], target["at"], atol=1e-7)
    assert solution["positions_m"]["link"][0] > 0
    if not inherit:
        np.testing.assert_allclose(np.array(solution["matrices"]["tip"])[:3, :3], np.eye(3), atol=1e-6)
    far = dict(target, at=[0, 5, 0])
    solution = kata.joint_frames(parts(), CHAIN, targets=[far])["solution"]
    assert solution["errors_m"]["tip"] == pytest.approx(3)


def test_invalid_pose_inputs_name_the_problem() -> None:
    bad: list[tuple[dict[str, Any], str]] = [
        ({"scale": 0}, "positive"),
        ({"rotation": [0, 0, 0, 0]}, "quaternion"),
        ({"rotation": {"axis": [0, 0, 0], "degrees": 45}}, "nonzero"),
        ({"scales": 0}, "scales"),
    ]
    for turn, problem in bad:
        with pytest.raises(ValueError, match=problem):
            kata.joint_frames(parts(), CHAIN, {"link": turn})
    with pytest.raises(ValueError, match="once"):
        kata.joint_pose(parts(), CHAIN, objects={"base": ["tile"], "link": ["tile"]})
    with pytest.raises(ValueError, match="unknown joint"):
        kata.joint_pose(parts(), CHAIN, objects={"wrong": ["tile"]})


def test_reach_preserves_the_requested_plane_normal_and_replays(tmp_path: Path) -> None:
    ch = parts()
    target: dict[str, Any] = {"middle": "link", "end": "tip", "at": [0, 1.5, 0], "pole": [1, 0, 0], "normal": [0, 0, 1]}
    bent = kata.joint_pose(ch, CHAIN, objects={"base": ["tile"]}, targets=[target])
    matrix = np.array(bent.receipt["solution"]["matrices"]["base"])
    np.testing.assert_allclose(matrix[:3, 2], [0, 0, 1], atol=1e-7)
    group = bent.receipt["selection"]
    driver, step = group["driver"], group["step"]
    patch = {"targets": [dict(target, at=[0, 1, 0], pole=[-1, 0, 0])]}
    changed = kata.revise(reopen(bent.value, tmp_path), driver, step, patch)
    solution = changed.receipt["replay"]["notes"][f"{driver}:{step}"]["solution"]
    assert solution["positions_m"]["link"][0] < 0
    np.testing.assert_allclose(solution["positions_m"]["tip"], [0, 1, 0], atol=1e-7)


def test_owner_replacement_and_part_reassignment(tmp_path: Path) -> None:
    ch = parts()
    e = kata.joint_pose(ch, CHAIN, {"link": {"scale": 2}}, objects={"base": ["tab"], "link": ["tile"]})
    saved = e.part("tab")
    with pytest.warns(UserWarning, match="joint_pose"):
        smaller = e.value.without_part("tab")
    group = kata.connections(smaller, "tile")["groups"][0]
    assert group["driver"] == "tile"
    back = reopen(smaller, tmp_path).with_part("tab", saved)
    group = kata.connections(back, "tile")["groups"][0]
    changes = {"objects": {"base": ["tile"], "link": ["tab"]}}
    revised = kata.revise(back, group["driver"], group["step"], changes)
    np.testing.assert_array_equal(revised.part("tile").positions, ch.part("tile").positions)
    np.testing.assert_allclose(revised.part("tab").positions, 2 * ch.part("tab").positions - np.array([0, 1, 0]))


def test_cli_frames_and_exact_preview(tmp_path: Path, cli_json: Callable[..., Any]) -> None:
    ch = parts()
    src, out = tmp_path / "objects.kata", tmp_path / "posed.kata"
    ch.save(src)
    settings = (f"--joints={json.dumps(CHAIN)}", '--transforms={"base":{"move":[0,0,1]}}')
    info = cli_json("joint", "frames", src, *settings)
    command = ("joint", "pose", src, out, *settings, '--objects={"link":["tile"]}')
    preview = cli_json(*command, "--dry_run=exact")
    assert preview["solution"] == info["solution"]
    assert not out.exists()
    report = cli_json(*command)
    assert report["solution"] == preview["solution"]
    np.testing.assert_array_equal(kata.load(out)[0].part("tile").positions[:, 2], np.ones(4))


def test_weights_added_outside_the_geometry_recipe_survive_replay(tmp_path: Path) -> None:
    ch = bound(sample())
    sheet = kata.sheets({"patch": {"rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]}})
    part = kata.Part(
        sheet.positions,
        sheet.indices,
        recipe=sheet.recipe,
        point_ids=sheet.point_ids,
        joints=[[0, 1]] * 4,
        weights=[[0.25, 0.75]] * 4,
    )
    source = ch.with_skeleton(ch.skeleton, parts={"sheet": part})
    posed = kata.joint_pose(source, transforms={"spine": {"move": [0, 0, 1]}}, skin=["sheet"])
    group = posed.receipt["selection"]
    opened = reopen(posed.value, tmp_path)
    changes = {"transforms": {"spine": {"move": [0, 0, 2]}}}
    revised = kata.revise(opened, group["driver"], group["step"], changes, freeze=False)
    np.testing.assert_array_equal(revised.part("sheet").positions[:, 2], np.full(4, 1.5))
    np.testing.assert_array_equal(revised.part("sheet").weights, part.weights)
