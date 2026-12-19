"""A joint frame travels with its part, including across changes earlier in a recipe."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_body_proportion import layout
from tests.legacy.test_connections import reopen

pytestmark = pytest.mark.gpu

NAMES = ["a", "b", "c"]
PARTS = ["lower", "upper", "spare"]
TURN: dict[str, Any] = {"a": {"rotation": [0, 0, 90]}}
BEND: dict[str, Any] = {"b": {"rotation": [90, 0, 0], "local": True}}


def assembly() -> kata.Character:
    binds = np.tile(np.eye(4), (3, 1, 1))
    binds[:, 1, 3] = [0, -2, -3]
    sk = kata.Skeleton(
        names=NAMES,
        parents=[-1, 0, 1],
        translations=[[0, 0, 0], [0, 2, 0], [0, 1, 0]],
        rotations=[[0, 0, 0, 1]] * 3,
        scales=[[1, 1, 1]] * 3,
        inverse_binds=binds,
    )
    c = kata.Character().with_skeleton(sk)
    for i, (path, y) in enumerate(zip(PARTS, [0, 2, 3], strict=True)):
        p = kata.Part([[0, y, 0], [0, y + 1, 0], [1, y, 0]], [[0, 1, 2]], joints=[[i]] * 3, weights=[[1.0]] * 3)
        c = c.with_part(path, p)
    return c


def bar_layout() -> dict[str, Any]:
    spec = layout()
    spec["segments"][0]["parts"].append("spare")
    spec["segments"].pop()
    del spec["landmarks"]["other"]
    return spec


def test_two_turns_reopen_and_revise_first(tmp_path: Path) -> None:
    base = assembly()
    first = kata.joint_pose(base, transforms=TURN)
    g = first.receipt["selection"]
    opened = reopen(first.value, tmp_path)
    joints = kata.joint_frames(opened)["joints"]
    np.testing.assert_allclose(joints["b"]["pivot"], [-2, 0, 0], atol=1e-6)
    np.testing.assert_allclose(joints["b"]["x"], [0, 1, 0], atol=1e-6)
    second = kata.joint_pose(opened, transforms=BEND)
    combined = kata.joint_pose(base, transforms={**TURN, **BEND})
    np.testing.assert_allclose(second.part("spare").positions[0], [-2, 0, 1], atol=1e-6)
    unturned = kata.revise(reopen(second.value, tmp_path), g["driver"], g["step"], {"transforms": None})
    fresh = kata.joint_pose(base, transforms=BEND)
    for part in base.parts():
        np.testing.assert_allclose(second.part(part).positions, combined.part(part).positions, atol=1e-6)
        np.testing.assert_allclose(unturned.part(part).positions, fresh.part(part).positions, atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(unturned), kata.world_matrices(fresh), atol=1e-6)


def test_target_agrees_with_rigid_endpoint_after_pose() -> None:
    first = kata.joint_pose(assembly(), transforms=TURN)
    target: dict[str, Any] = {"middle": "b", "end": "c", "pole": [0, 0, 1], "at": [-1.5, 1, 0]}
    reached = kata.joint_pose(first, targets=[target])
    assert reached.receipt["solution"]["errors_m"]["c"] < 1e-6
    np.testing.assert_allclose(kata.evaluate(reached)["spare"][0], target["at"], atol=1e-6)
    np.testing.assert_allclose(kata.world_matrices(reached)[2, :3, 3], target["at"], atol=1e-6)


def test_pose_and_joint_pose_share_the_pivot() -> None:
    c = assembly()
    rig = kata.pose(c, {"name": "turn", "joints": {"a": {"axis": [0, 0, 1], "degrees": 90}}})
    result = kata.joint_pose(rig, transforms=BEND)
    np.testing.assert_allclose(kata.evaluate(result)["spare"][0], [-2, 0, 1], atol=1e-6)
    posed = kata.joint_pose(c, transforms=TURN)
    again = kata.pose(posed, {"name": "bend", "joints": {"b": {"axis": [0, 1, 0], "degrees": 90}}})
    np.testing.assert_allclose(kata.evaluate(again)["spare"][0], [-2, 0, 1], atol=1e-6)


@pytest.mark.parametrize("skin", [True, False])
def test_length_change_carries_a_pose_in_either_order(tmp_path: Path, *, skin: bool) -> None:
    c = assembly()
    params: dict[str, Any] = {}
    if not skin:
        params["joints"] = kata.joint_frames(c)["joints"]
        params["objects"] = {k: [v] for k, v in zip(NAMES, PARTS, strict=True)}
        other = kata.Character()
        for path in c.parts():
            mesh = c.part(path)
            other = other.with_part(path, kata.Part(mesh.positions, mesh.indices))
        c = other
    spec = bar_layout()
    base = kata.body_proportion(c, "lower", spec)
    step = base.receipt["selection"]["step"]
    edit = {"controls": {"length_scale": {"bar": 1.25}}}
    bent = kata.joint_pose(base, transforms=BEND, **params)
    edited = kata.revise(reopen(bent.value, tmp_path), "lower", step, edit)
    np.testing.assert_allclose(edited.part("upper").positions[0], [0, 2.5, 0], atol=1e-6)
    np.testing.assert_allclose(edited.part("spare").positions[0], [0, 2.5, 1], atol=1e-6)
    placed = kata.joint_pose(c, transforms=BEND, **params)
    installed = kata.body_proportion(placed, "lower", spec, edit["controls"])
    for path in c.parts():
        np.testing.assert_allclose(installed.part(path).positions, edited.part(path).positions, atol=1e-6)
    if skin:
        long = kata.revise(base, "lower", step, edit)
        np.testing.assert_allclose(kata.joint_frames(long)["joints"]["b"]["pivot"], [0, 2.5, 0])
        later = kata.joint_pose(long, transforms=BEND)
        for path in c.parts():
            np.testing.assert_allclose(edited.part(path).positions, later.part(path).positions, atol=1e-6)
    else:
        after = kata.joint_pose(edited, transforms={"a": {"move": [0, 0, 1]}})
        np.testing.assert_allclose(after.part("spare").positions[0], [0, 2.5, 2], atol=1e-6)


def test_explicit_normal_corrects_a_backwards_input_bend() -> None:
    joints: dict[str, Any] = {
        "a": {"pivot": [0, 0, 0]},
        "b": {"parent": "a", "pivot": [0, -1, -0.03]},
        "c": {"parent": "b", "pivot": [0, -2, 0]},
    }
    goal: dict[str, Any] = {"middle": "b", "end": "c", "at": [0, -1.5, 0.25], "pole": [0, 0, 1]}
    default = kata.joint_frames(kata.Character(), joints, targets=[goal])["solution"]
    assert default["matrices"]["c"][2][2] < 0
    assert "normal" in default["warnings"][0]
    goal["normal"] = [1, 0, 0]
    result = kata.joint_frames(kata.Character(), joints, targets=[goal])["solution"]
    assert "warnings" not in result
    assert result["positions_m"]["b"][2] > 0
    assert result["matrices"]["c"][2][2] > 0
    assert result["errors_m"]["c"] < 1e-6


def test_static_move_carries_rigid_pivots_on_next_pose(tmp_path: Path) -> None:
    c = assembly()
    term: dict[str, Any] = {"at": {"point": [0, 0, 0]}, "move": [0, 0.25, 0], "extent": 8, "falloff": [1, 2]}
    field: dict[str, Any] = {"parts": ["upper", "spare"], "joints": [], "terms": [term]}
    longer = kata.deform(c, field)
    np.testing.assert_array_equal(kata.world_matrices(longer), kata.world_matrices(c))
    posed = kata.joint_pose(longer, transforms=BEND)
    np.testing.assert_allclose(posed.part("spare").positions[0], [0, 2.25, 1], atol=1e-6)
    g = longer.receipt["selection"]
    term["move"] = [0, 0, 0]
    reset = kata.revise(reopen(posed.value, tmp_path), g["driver"], g["step"], {"field": field})
    np.testing.assert_allclose(reset.part("spare").positions[0], [0, 2, 1], atol=1e-6)


def test_full_revolutions_survive_fractional_follow_and_revision(tmp_path: Path) -> None:
    c = assembly()
    joints = kata.joint_frames(c)["joints"]
    joints["driver"] = {"pivot": [0, 0, 0]}
    joints["a"]["follow"] = {"source": "driver", "weight": 0.5}
    turn: dict[str, Any] = {"axis": [0, 0, 1], "degrees": 450}
    first = kata.joint_pose(c, joints, {"driver": {"rotation": turn}})
    g = first.receipt["selection"]
    saved = reopen(first.value, tmp_path)
    row = next(r for r in kata.recipe(saved, g["driver"])["steps"] if r["step"] == g["step"])
    assert row["turns"]["driver"]["degrees"] == pytest.approx(450)
    assert row["turns"]["a"]["degrees"] == pytest.approx(225)
    np.testing.assert_allclose(saved.part("lower").positions[2], [-(2**-0.5), -(2**-0.5), 0], atol=1e-6)
    patch = {"transforms": {"driver": {"rotation": {"degrees": -360}}}}
    changed = kata.revise(saved, g["driver"], g["step"], patch)
    np.testing.assert_allclose(changed.part("lower").positions[2], [-1, 0, 0], atol=1e-6)
    zero = kata.revise(changed, g["driver"], g["step"], {"transforms": None})
    np.testing.assert_allclose(zero.part("lower").positions, c.part("lower").positions, atol=1e-6)


def test_reach_across_half_turn_keeps_the_helper_on_the_saved_arc(tmp_path: Path) -> None:
    c = assembly()
    joints = kata.joint_frames(c)["joints"]
    joints["helper"] = {"pivot": [0, 0, 0], "follow": {"source": "c", "weight": 0.5}}
    target: dict[str, Any] = {"middle": "b", "end": "c", "at": [0, 3, 0], "pole": [1, 0, 0], "orient": [0, 0, 179]}
    first = kata.joint_pose(c, joints, objects={"helper": ["lower"]}, targets=[target])
    g = first.receipt["selection"]
    target["orient"] = [0, 0, -179]
    second = kata.revise(reopen(first.value, tmp_path), g["driver"], g["step"], {"targets": [target]})
    row = kata.recipe(second, g["driver"])["steps"][-1]
    assert row["turns"]["c"]["degrees"] == pytest.approx(181)
    assert row["turns"]["helper"]["degrees"] == pytest.approx(90.5)
    assert np.linalg.norm(first.part("lower").positions[2] - second.part("lower").positions[2]) < 0.02
    hint = {"transforms": {"c": {"near": {"axis": [0, 0, 1], "degrees": -179}}}}
    other = kata.revise(second, g["driver"], g["step"], hint)
    assert other.part("lower").positions[2, 1] < -0.99
    assert second.part("lower").positions[2, 1] > 0.99


def test_layout_after_an_earlier_edit_replays_the_rig_once(tmp_path: Path) -> None:
    c = assembly()
    field: dict[str, Any] = {
        "parts": ["lower"],
        "joints": [],
        "terms": [{"at": {"point": [0, 0, 0]}, "move": [0, 0, 0], "extent": 8, "falloff": [1, 2]}],
    }
    before = kata.deform(c, field)
    base = kata.body_proportion(before, "lower", layout())
    step = base.receipt["selection"]["step"]
    bent = kata.joint_pose(base, transforms=BEND)
    for scale in (1.1, 1.2, 1):
        patch = {"controls": {"length_scale": {"bar": scale}}}
        bent = kata.revise(reopen(bent.value, tmp_path), "lower", step, patch)
        expected = [0, 2 * scale, 0]
        np.testing.assert_allclose(bent.part("upper").positions[0], expected, atol=1e-6)
        np.testing.assert_allclose(kata.world_matrices(bent)[1, :3, 3], expected, atol=1e-6)
