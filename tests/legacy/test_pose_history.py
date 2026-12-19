"""Rig writes share the replay order with mesh edits, including after reopening."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_connections import reopen
from tests.legacy.test_pose_sequence import BEND, TURN, assembly, bar_layout

pytestmark = pytest.mark.gpu

LIVE: dict[str, Any] = {"name": "tilt", "joints": {"b": {"axis": [0, 1, 0], "degrees": 60}}}


def same_pose(a: kata.Character, b: kata.Character) -> None:
    np.testing.assert_allclose(kata.world_matrices(a), kata.world_matrices(b), atol=1e-6)
    assert a.skeleton is not None
    assert b.skeleton is not None
    np.testing.assert_allclose(a.skeleton.inverse_binds, b.skeleton.inverse_binds, atol=1e-6)
    v, w = kata.evaluate(a), kata.evaluate(b)
    for p in a.parts():
        np.testing.assert_allclose(v[p], w[p], atol=1e-6)
        np.testing.assert_allclose(a.part(p).positions, b.part(p).positions, atol=1e-6)


@pytest.mark.parametrize("bake", [True, False])
def test_live_turn_between_poses_survives_replay_and_tracks_revisions(tmp_path: Path, *, bake: bool) -> None:
    c = assembly()

    def follow(x: kata.Character) -> kata.Character:
        live = kata.bake_rest_pose(x, LIVE) if bake else kata.pose(x, LIVE)
        return kata.joint_pose(live, transforms={"c": {"rotation": [0, 0, -35], "local": True}}).value

    first = kata.joint_pose(c, transforms=TURN)
    g = first.receipt["selection"]
    posed = follow(first.value)
    np.testing.assert_allclose(kata.evaluate(posed)["spare"][0], [-2.5, 0, 3**0.5 / 2], atol=1e-6)
    saved = reopen(posed, tmp_path)
    same_pose(posed, kata.revise(saved, g["driver"], g["step"], {}).value)
    updated = kata.revise(saved, g["driver"], g["step"], {"transforms": None})
    same_pose(follow(c), updated.value)


def test_joints_and_mesh_survive_a_refill_around_independent_rig_changes(tmp_path: Path) -> None:
    c = assembly()
    posed = kata.joint_pose(c, transforms=TURN)
    g = posed.receipt["selection"]
    assert posed.value.skeleton is not None
    s = posed.value.skeleton
    t = s.translations.copy()
    t[2, 1] += 0.25
    direct = posed.value.with_skeleton(s.replace(translations=t))
    assert direct.skeleton is not None
    direct = direct.with_skeleton(direct.skeleton.replace(inverse_binds=np.linalg.inv(kata.world_matrices(direct))))
    edited = kata.joint_pose(direct, transforms=BEND)
    refit = kata.rig_refit(edited, {"c": {"point": [-2, 0, 1.1]}})
    field: dict[str, Any] = {
        "parts": ["spare"],
        "terms": [{"at": {"point": [0, 0, 0]}, "move": [0, 0.03, 0], "extent": 8, "falloff": [1, 2]}],
    }
    moved = kata.deform(refit, field)
    np.testing.assert_allclose(kata.world_matrices(moved)[2, :3, 3], [-2, 0.03, 1.1], atol=1e-6)
    restored = kata.revise(reopen(moved.value, tmp_path), g["driver"], g["step"], {})
    same_pose(moved.value, restored.value)
    turn: dict[str, Any] = {"c": {"rotation": [45, 0, 0]}}
    same_pose(kata.joint_pose(moved, transforms=turn).value, kata.joint_pose(restored, transforms=turn).value)


def test_reach_keeps_the_input_hinge_for_a_sideways_pole() -> None:
    joints: dict[str, Any] = {
        "root": {"pivot": [0, 0, 0]},
        "mid": {"parent": "root", "pivot": [0, 1, 0]},
        "tip": {"parent": "mid", "pivot": [0, 2, 0.3]},
    }
    target: dict[str, Any] = {"middle": "mid", "end": "tip", "at": [0, 1.5, 0], "pole": [1, 0, -0.1]}
    sol = kata.joint_frames(kata.Character(), joints, targets=[target])["solution"]
    assert sol["errors_m"]["tip"] < 1e-6
    assert sol["positions_m"]["mid"][0] > 0
    # The first link swings to face the pole. The relative bend still fixes X.
    a, b = (np.array(sol["matrices"][name])[:3, :3] for name in ("root", "mid"))
    np.testing.assert_allclose((a.T @ b)[:, 0], [1, 0, 0], atol=1e-6)


def test_chain_added_between_two_turns_keeps_its_place(tmp_path: Path) -> None:
    c = assembly()
    first = kata.joint_pose(c, transforms=TURN)
    g = first.receipt["selection"]
    extra = kata.append_chains(first, "c", [[("extra", [-3, 0, 1])]])
    second = kata.joint_pose(extra, transforms=BEND)
    restored = kata.revise(reopen(second.value, tmp_path), g["driver"], g["step"], {})
    same_pose(second.value, restored.value)
    changed = kata.revise(restored, g["driver"], g["step"], {"transforms": None})
    fresh = kata.joint_pose(kata.append_chains(c, "c", [[("extra", [0, 3, 1])]]), transforms=BEND)
    same_pose(fresh.value, changed.value)


def test_direct_rebind_then_scale_uses_the_current_skin_on_revision(tmp_path: Path) -> None:
    def later(c: kata.Character) -> kata.Character:
        assert c.skeleton is not None
        t = c.skeleton.translations.copy()
        t[2] += [0.1, 0.02, 0.03]
        moved = c.with_skeleton(c.skeleton.replace(translations=t))
        assert moved.skeleton is not None
        bound = moved.with_skeleton(moved.skeleton.replace(inverse_binds=np.linalg.inv(kata.world_matrices(moved))))
        assert bound.skeleton is not None
        scales = bound.skeleton.scales.copy()
        scales[1] *= 1.1
        scaled = bound.with_skeleton(bound.skeleton.replace(scales=scales))
        return kata.joint_pose(scaled, transforms=BEND).value

    c = assembly()
    first = kata.joint_pose(c, transforms=TURN)
    g = first.receipt["selection"]
    new: dict[str, Any] = {"a": {"rotation": [0, 0, -51]}}
    revised = kata.revise(reopen(later(first.value), tmp_path), g["driver"], g["step"], {"transforms": new})
    same_pose(later(kata.joint_pose(c, transforms=new).value), revised.value)


def test_zero_euler_clears_a_full_turn_and_its_follower() -> None:
    c = assembly()
    joints = kata.joint_frames(c)["joints"]
    joints["source"] = {"pivot": [0, 0, 0]}
    joints["a"]["follow"] = {"source": "source", "weight": 0.5}
    first = kata.joint_pose(c, joints, {"source": {"rotation": {"axis": [0, 0, 1], "degrees": 400}}})
    g = first.receipt["selection"]
    reset = kata.revise(first, g["driver"], g["step"], {"transforms": {"source": {"rotation": [0, 0, 0]}}})
    same_pose(c, reset.value)


@pytest.mark.parametrize("op", ["pose", "bake_rest_pose"])
def test_saved_morph_can_change_from_zero_after_a_turn(tmp_path: Path, op: str) -> None:
    face = kata.Part(
        [[0, 0, 0], [0, 1, 0], [1, 0, 0]],
        [[0, 1, 2]],
        morphs={"lift": kata.Morph(np.array([[0, 0, 0], [0, 0.2, 0], [0, 0, 0]]))},
    )
    first = kata.joint_pose(assembly().with_part("face", face), transforms=TURN)
    bind = {"part": "face", "morph": "lift", "weight": 0}
    pose = {**LIVE, "morphs": [bind]}
    live = kata.pose(first, pose) if op == "pose" else kata.bake_rest_pose(first, pose)
    saved = reopen(live.value, tmp_path)
    driver, step = next(
        (path, row["step"])
        for path in saved.parts()
        for row in kata.recipe(saved, path)["steps"]
        if row["step"].startswith(f"{op}#") and "pose" in row["params"]
    )
    changed = kata.revise(saved, driver, step, {"pose": {"morphs": [{**bind, "weight": 0.5}]}})
    np.testing.assert_allclose(changed.part("face").positions[1], [0, 1.1, 0], atol=1e-6)
    g = first.receipt["selection"]
    same_pose(changed.value, kata.revise(changed, g["driver"], g["step"], {}).value)


def test_attached_chain_and_refitted_point_carry_their_offsets_through_earlier_edits(tmp_path: Path) -> None:
    layout_edit = kata.body_proportion(assembly(), "lower", bar_layout())
    length = layout_edit.receipt["selection"]["step"]
    turn = kata.joint_pose(layout_edit, transforms=TURN)
    g = turn.receipt["selection"]
    fitted = kata.rig_refit(turn, {"c": {"point": [-3, 0.1, 0]}})
    added = kata.append_chains(fitted, "c", [[("pin", [-3.1, 0.1, 0]), ("tip", [-3.1, 0.2, 0])]])
    longer = kata.revise(reopen(added.value, tmp_path), "lower", length, {"controls": {"length_scale": {"bar": 1.25}}})
    expected = [[-3.5, 0.1, 0], [-3.6, 0.1, 0], [-3.6, 0.2, 0]]
    np.testing.assert_allclose(kata.world_matrices(longer)[2:, :3, 3], expected, atol=1e-6)
    straight = kata.revise(reopen(longer.value, tmp_path), g["driver"], g["step"], {"transforms": None})
    expected = [[0.1, 3.5, 0], [0.1, 3.6, 0], [0.2, 3.6, 0]]
    np.testing.assert_allclose(kata.world_matrices(straight)[2:, :3, 3], expected, atol=1e-6)
    assert straight.value.skeleton is not None
    np.testing.assert_allclose(
        straight.value.skeleton.inverse_binds[3:], np.linalg.inv(kata.world_matrices(straight)[3:]), atol=1e-6
    )
    shorter = kata.revise(straight, "lower", length, {"controls": {"length_scale": {"bar": 1}}})
    again = kata.revise(shorter, g["driver"], g["step"], {"transforms": TURN})
    same_pose(added.value, again.value)
