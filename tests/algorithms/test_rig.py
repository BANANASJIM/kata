from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import rig
from kata.value import Data, Geometry, Skeleton

CHAIN = [("root", [0, 0, 0]), ("mid", [1, 0, 0]), ("tip", [2, 0, 0])]
TURN = {"root": {"axis": [0, 0, 1], "degrees": 90}}


def triangle() -> Geometry:
    return Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])


def test_prune_and_rebind_reordered_palette() -> None:
    s = rig.append_chains(chains=[CHAIN])
    g = triangle().replace(
        point={"skin_joint": [[0, 1, 2]] * 3, "skin_weight": [[0.25, 0.5, 0.25]] * 3},
        whole={"joints": ["mid", "root", "tip"]},
    )
    out = rig.prune_joints(s, keep=["root", "tip"])
    np.testing.assert_allclose(rig.world_matrices(out), rig.world_matrices(s)[[0, 2]])
    updated = rig.retarget(g, s, out)
    assert updated.whole["joints"] == out.names
    np.testing.assert_allclose(updated.point["skin_weight"][:, 0], 0.75)
    renamed = rig.rename_joints(out, names={"tip": "end"})
    changed = rig.retarget(updated, out, renamed, joints={"root": "root", "tip": "end"})
    assert changed.whole["joints"] == ("root", "end")
    np.testing.assert_array_equal(changed.point["skin_weight"], updated.point["skin_weight"])
    assert rig.prune_joints(s, keep=[]).names == ()
    with pytest.raises(ValueError, match="missing"):
        rig.prune_joints(s, keep=["missing"])
    with pytest.raises(ValueError, match="ancestor"):
        rig.retarget(g, s, rig.prune_joints(s, keep=["tip"]))
    with pytest.raises(ValueError, match="duplicate"):
        rig.rename_joints(s, names={"tip": "root"})


def test_refit_landmark_and_preserve_columns() -> None:
    g = triangle()
    g = g.replace(
        whole={"landmarks": {"pivot": {"face": int(g.face["id"][0]), "triangle": 0, "barycentric": [0, 0, 1]}}}
    )
    s = rig.append_chains(chains=[CHAIN])
    s = Skeleton(s.names, dict(s.joint) | {"inherit_scale": [False, True, True], "follow": [-1, -1, 0]})
    out = rig.rig_refit(s, anchors={"mid": {"landmark": ["body", "pivot"]}}, body=g)
    np.testing.assert_allclose(rig.world_matrices(out)[:, :3, 3], [[0, 0, 0], [0, 1, 0], [2, 0, 0]])
    np.testing.assert_allclose(rig.world_matrices(out) @ out.joint["inverse_bind"], np.tile(np.eye(4), (3, 1, 1)))
    for key in ("inherit_scale", "follow"):
        np.testing.assert_array_equal(out.joint[key], s.joint[key])


def test_pose_bake_and_rigid_motion() -> None:
    s = rig.append_chains(chains=[CHAIN])
    posed = rig.pose_skeleton(s, turns=TURN)
    np.testing.assert_array_equal(posed.joint["inverse_bind"], s.joint["inverse_bind"])
    moved = rig.pose_rigid(triangle(), posed, joint="tip")
    np.testing.assert_allclose(moved.point["position"][1], [0.0, 1.0, 0.0], atol=1e-6)
    baked = rig.pose_skeleton(s, pose=Data({"joints": TURN}), bake=True)
    np.testing.assert_allclose(
        rig.world_matrices(baked) @ baked.joint["inverse_bind"], np.tile(np.eye(4), (3, 1, 1)), atol=1e-6
    )
    translated = rig.pose_skeleton(s, transforms={"root": {"move": [0, 1, 0]}})
    np.testing.assert_allclose(rig.joint_frames(translated)["joints"]["tip"]["pivot"], [2, 1, 0])
    with pytest.raises(ValueError, match="Choose"):
        rig.pose_skeleton(s, pose=Data({}), turns=TURN)
    with pytest.raises(ValueError, match="Choose"):
        rig.pose_skeleton(s, targets=[], turns=TURN)


def test_coupling_recomputes_and_optional_inputs_are_explicit(tmp_path: Path) -> None:
    link = {"joint": "root", "axes": np.eye(3).tolist(), "angles": [[0, 0, 0], [0, 0, 90]]}
    rules = {"lift": {"bind": [0, 0], "grid": [[0, 1], [0]], "chain": [link]}}
    c = kata.Character(kata.Library(tmp_path)).apply(rig.append_chains, "rig", id="build", chains=[CHAIN])
    c = c.apply(rig.rig_pose, "pose", id="lift", skeleton="rig", couplings=rules, controls={"lift": [1, 0]})
    c = c.apply(rig.pose_skeleton, "rig", id="turn", pose="pose")
    assert c.steps[0].previous == {}
    assert c.steps[-1].previous == {"skeleton": "rig"}
    assert rig.pose_rigid.live == {"skeleton"}
    original = c["rig"]
    assert isinstance(original, Skeleton)
    np.testing.assert_allclose(rig.world_matrices(original)[2, :3, 3], [0.0, 2.0, 0.0], atol=1e-6)
    changed = c.revise("build", chains=[CHAIN[:2]])
    assert "lift" in changed.receipt.recomputed
    revised = changed["rig"]
    assert isinstance(revised, Skeleton)
    np.testing.assert_allclose(rig.world_matrices(revised)[1, :3, 3], [0.0, 1.0, 0.0], atol=1e-6)


@pytest.mark.gpu
def test_glide_preserves_bind() -> None:
    s = rig.append_chains(chains=[CHAIN])
    chain = [
        {"joint": name, "axes": np.eye(3).tolist(), "angles": [[0, 0, 0], [0, 0, angle]]}
        for name, angle in (("root", 20), ("mid", 60))
    ]
    glide = {
        "positions": [[-1, -2, -1], [-1, 2, -1], [-1, 0, 2]],
        "indices": [[0, 1, 2]],
        "markers": [[2, 0, 0]],
        "prior_m": 0.1,
        "iterations": 10,
    }
    rule = {"bind": [0, 0], "grid": [[0, 1], [0]], "chain": chain, "glide": glide}
    pose = rig.rig_pose(s, couplings={"lift": rule}, controls={"lift": [0, 0]})
    np.testing.assert_allclose(rig.world_matrices(rig.pose_skeleton(s, pose=pose)), rig.world_matrices(s), atol=1e-6)


def test_reach_matches_explicit_frames_and_driver_turns() -> None:
    s = rig.append_chains(chains=[CHAIN])
    frames = rig.joint_frames(s)["joints"]
    target = {"middle": "mid", "end": "tip", "at": [0, 1.5, 0], "pole": [1, 0, 0], "normal": [0, 0, 1]}
    solution = rig.joint_frames(joints=frames, targets=[target])["solution"]
    assert solution["errors_m"]["tip"] < 1e-6
    reached = rig.pose_skeleton(s, targets=[target])
    np.testing.assert_allclose(
        rig.world_matrices(reached)[:, :3, 3], [solution["positions_m"][n] for n in s.names], atol=1e-6
    )
    driven = rig.pose_skeleton(s, turns=TURN, drivers={"mid": {"source": "root", "weight": 0.5}})
    assert driven.joint["rotation"][1, 2] == pytest.approx(np.sin(np.radians(22.5)))


def test_refit_resolves_all_anchors_before_moving_joints() -> None:
    s = rig.append_chains(chains=[CHAIN])
    mix = {"mix": [[{"joint": "mid"}, 0.5], [{"point": [1, 2, 0]}, 0.5]]}
    result = rig.rig_refit(s, anchors=Data({"mid": {"joint": "tip"}, "root": mix}).value)
    np.testing.assert_allclose(rig.world_matrices(result)[:, :3, 3], [[1, 1, 0], [2, 0, 0], [2, 0, 0]])
    with pytest.raises(ValueError, match="sum"):
        rig.rig_refit(s, anchors={"mid": {"mix": [[{"joint": "tip"}, 0.5]]}})
