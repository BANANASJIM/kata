from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import rig
from kata.core.value import Data, Geometry, Skeleton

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


def test_rigid_pose_transforms_deltas_and_normals_relative_to_explicit_rest() -> None:
    rest = rig.append_chains(chains=[[("root", [1, 0, 0])]])
    posed = rig.pose_skeleton(rest, turns=TURN, bake=True)
    posed = Skeleton(posed.names, dict(posed.joint) | {"scale": [[2, 1, 1]]})
    normals = [[1, 1, 0], [0, 0, 0], [0, 0, 2]]
    g = triangle().replace(
        point={"outline_normal": normals, "morph/lift": [[1, 0, 0]] * 3, "morph/slide": [[0, 1, 0]] * 3},
        corner={"normal": normals},
    )
    out = rig.pose_rigid(g, posed, joint="root", rest=rest)
    np.testing.assert_allclose(out.point["position"][0], [1, -2, 0], atol=1e-6)
    np.testing.assert_allclose(out.point["morph/lift"], [[0, 2, 0]] * 3, atol=1e-6)
    np.testing.assert_allclose(out.point["morph/slide"], [[-1, 0, 0]] * 3, atol=1e-6)
    expected = [[-2 / np.sqrt(5), 1 / np.sqrt(5), 0], [0, 0, 0], [0, 0, 1]]
    for rows in (out.corner["normal"], out.point["outline_normal"]):
        np.testing.assert_allclose(rows, expected, atol=1e-6)


def test_empty_skeleton_round_trips_and_rejects_stranded_weights() -> None:
    s = rig.append_chains(chains=[CHAIN])
    empty = rig.prune_joints(s, keep=[])
    for bare in (empty, Skeleton()):
        assert rig.world_matrices(bare).shape == (0, 4, 4)
        assert rig.joint_frames(bare)["joints"] == {}
        assert rig.rig_pose(bare, couplings={}, controls={}).value["name"] == ""
        assert rig.rig_refit(bare, anchors={}).names == ()
        assert rig.prune_joints(bare, keep=[]).names == ()
        assert rig.pose_skeleton(bare, bake=True).names == ()
        assert rig.append_chains(bare, chains=[CHAIN]).names == s.names
    g = triangle().replace(point={"skin_joint": [[0]] * 3, "skin_weight": [[1.0]] * 3}, whole={"joints": ["tip"]})
    with pytest.raises(ValueError, match="weighted joint tip has no mapped ancestor"):
        rig.retarget(g, s, empty)
    with pytest.raises(ValueError, match="unknown joint tip"):
        rig.retarget(g, empty, s)


def test_prune_preserves_inheritance_and_remaps_follow_rows() -> None:
    s = rig.append_chains(chains=[[*CHAIN, ("end", [3, 0, 0])]])
    s = Skeleton(s.names, dict(s.joint) | {"inherit_scale": [False, False, True, False], "follow": [-1, -1, 1, 2]})
    out = rig.prune_joints(s, keep=["root", "tip", "end"])
    np.testing.assert_array_equal(out.joint["inherit_scale"], [False, True, False])
    np.testing.assert_array_equal(out.joint["follow"], [-1, -1, 1])


def test_refit_centers_of_surface_and_region() -> None:
    g = Geometry.polygons([[0, 0, 0], [3, 0, 0], [3, 3, 0], [0, 3, 0]], [0, 1, 2, 0, 2, 3], sizes=[3, 3]).replace(
        face={"region/upper": [False, True]}
    )
    s = rig.append_chains(chains=[CHAIN])
    out = rig.rig_refit(s, anchors={"root": {"center": "body"}, "tip": {"region": ["body", "upper"]}}, body=g)
    np.testing.assert_allclose(rig.world_matrices(out)[[0, 2], :3, 3], [[1.5, 1.5, 0.0], [1.0, 2.0, 0.0]])


def test_frame_sources_are_exclusive_and_pose_rejects_scale() -> None:
    s = rig.append_chains(chains=[CHAIN])
    with pytest.raises(ValueError, match="skeleton or explicit joints"):
        rig.joint_frames()
    with pytest.raises(ValueError, match="skeleton or explicit joints"):
        rig.joint_frames(s, joints={})
    with pytest.raises(ValueError, match="scale"):
        rig.pose_skeleton(s, transforms={"mid": {"scale": 2}})


def test_rig_pose_morph_binds_use_slot() -> None:
    s = rig.append_chains(chains=[CHAIN])
    rules = {
        "lift": {
            "bind": [0, 0],
            "grid": [[0, 1], [0]],
            "chain": [{"joint": "root", "axes": np.eye(3).tolist(), "angles": [[0, 0, 0], [0, 0, 90]]}],
            "shapes": [{"part": "face", "grid": [[0, 1], [0]], "keys": [None, "smile"]}],
        }
    }
    pose = rig.rig_pose(s, couplings=rules, controls={"lift": [0.5, 0]})
    assert len(pose.value["morphs"]) == 1
    assert pose.value["morphs"][0] == {"slot": "face", "morph": "smile", "weight": 0.5}


def test_pose_skeleton_from_sample_preserves_scale_and_bakes() -> None:
    s = rig.append_chains(chains=[CHAIN])
    scaled = Skeleton(s.names, dict(s.joint) | {"scale": [[1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 1.0]]})
    scaled = rig.pose_skeleton(scaled, bake=True)
    moved = rig.pose_skeleton(scaled, transforms={"root": {"move": [0.2, 0.3, -0.1]}})
    posed = rig.pose_skeleton(moved, turns={"mid": {"axis": [0, 0, 1], "degrees": 45}})
    rel_mats = rig.world_matrices(posed) @ scaled.joint["inverse_bind"]
    sample = Data({"names": list(scaled.names)}, {"matrices": rel_mats})

    reconstructed = rig.pose_skeleton(scaled, sample=sample)
    np.testing.assert_allclose(rig.world_matrices(reconstructed), rig.world_matrices(posed), atol=1e-5)
    np.testing.assert_array_equal(reconstructed.joint["scale"], scaled.joint["scale"])
    np.testing.assert_array_equal(reconstructed.joint["inverse_bind"], scaled.joint["inverse_bind"])

    baked = rig.pose_skeleton(scaled, sample=sample, bake=True)
    np.testing.assert_allclose(
        rig.world_matrices(baked) @ baked.joint["inverse_bind"],
        np.tile(np.eye(4), (len(scaled.names), 1, 1)),
        atol=1e-5,
    )

    with pytest.raises(ValueError, match="Choose"):
        rig.pose_skeleton(scaled, sample=sample, turns=TURN)
    with pytest.raises(ValueError, match="Choose"):
        rig.pose_skeleton(scaled, sample=sample, pose=Data({}))
    with pytest.raises(ValueError, match="drivers"):
        rig.pose_skeleton(scaled, sample=sample, drivers={"mid": {"source": "root", "weight": 0.5}})
    bad_sample = Data({"names": list(scaled.names)}, {"matrices": np.zeros((1, 4, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match="shape"):
        rig.pose_skeleton(scaled, sample=bad_sample)


def test_pose_skeleton_bake_keeps_exact_affine_inverse_bind_row() -> None:
    s = rig.append_chains(chains=[[("root", [0, 0, 0]), ("mid", [1, 0, 0])]])
    turns = {
        "root": {"axis": [1, 2, 3], "degrees": 2},
        "mid": {"axis": [2, 1, 0], "degrees": 2},
    }
    affine_bits = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32).view(np.uint32)

    baked = rig.pose_skeleton(s, turns=turns, bake=True)
    expected = np.tile(affine_bits, (len(s.names), 1))
    np.testing.assert_array_equal(baked.joint["inverse_bind"].view(np.uint32)[:, 3, :], expected)

    posed = rig.pose_skeleton(s, turns=turns)
    sample = Data({"names": list(s.names)}, {"matrices": rig.world_matrices(posed) @ s.joint["inverse_bind"]})
    sample_baked = rig.pose_skeleton(s, sample=sample, bake=True)
    np.testing.assert_array_equal(sample_baked.joint["inverse_bind"].view(np.uint32)[:, 3, :], expected)

    extended = rig.append_chains(baked, parent="mid", chains=[[("tip", [2, 0, 0])]])
    expected_ext = np.tile(affine_bits, (len(extended.names), 1))
    np.testing.assert_array_equal(extended.joint["inverse_bind"].view(np.uint32)[:, 3, :], expected_ext)


def test_pose_rigid_transforms_tangents_and_refit_uses_anchor_rows() -> None:
    rest = rig.append_chains(chains=[[("root", [0, 0, 0])]])
    # Positive-det transform: 90-deg Z rotation + non-uniform scale [2, 1, 1] re-normalizes tangent xyz and keeps w.
    rotated = rig.pose_skeleton(rest, turns=TURN, bake=True)
    rotated = Skeleton(rotated.names, dict(rotated.joint) | {"scale": [[2, 1, 1]]})
    tangents_4 = np.array([[1, 1, 0, 1], [0, 1, 0, -1], [0, 0, 0, 1]], dtype=np.float32)
    g4 = triangle().replace(corner={"tangent": tangents_4})
    out4 = rig.pose_rigid(g4, rotated, joint="root", rest=rest)
    # linear = R_z(90) @ diag(2, 1, 1) -> [1, 1, 0] maps to [-1, 2, 0] (normalized), [0, 1, 0] maps to [-1, 0, 0].
    expected_pos_det = np.array(
        [[-1 / np.sqrt(5), 2 / np.sqrt(5), 0.0, 1.0], [-1.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out4.corner["tangent"], expected_pos_det, atol=1e-6)

    # Negative-det reflection flips tangent handedness w and reverses corner winding.
    mirrored = Skeleton(rest.names, dict(rest.joint) | {"scale": [[-1, 1, 1]]})
    out_mirror = rig.pose_rigid(g4, mirrored, joint="root", rest=rest)
    # Winding flips corners [0, 1, 2] -> [0, 2, 1]; X is negated and w is negated.
    expected_mirror = np.array(
        [[-1 / np.sqrt(2), 1 / np.sqrt(2), 0.0, -1.0], [0.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out_mirror.corner["tangent"], expected_mirror, atol=1e-6)

    # 3-component tangents re-normalize cleanly without crashing on missing w.
    g3 = triangle().replace(corner={"tangent": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)})
    out3 = rig.pose_rigid(g3, mirrored, joint="root", rest=rest)
    np.testing.assert_allclose(out3.corner["tangent"], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], atol=1e-6)

    # rig_refit landmark resolution handles quad meshes with large uint64 face IDs and rejects invalid anchors.
    big_face = (1 << 63) + 7
    quad = Geometry.polygons(
        [[0, 0, 0], [2, 0, 0], [2, 4, 0], [0, 4, 0]],
        [0, 1, 2, 3],
        4,
        face_ids=[big_face],
    ).replace(whole={"landmarks": {"corner_top": {"face": big_face, "triangle": 1, "barycentric": [0, 0, 1]}}})
    s = rig.append_chains(chains=[CHAIN])
    refit_out = rig.rig_refit(s, anchors={"mid": {"landmark": ["body", "corner_top"]}}, body=quad)
    np.testing.assert_allclose(rig.world_matrices(refit_out)[1, :3, 3], [0.0, 4.0, 0.0], atol=1e-6)

    bad_quad = quad.replace(whole={"landmarks": {"bad": {"face": big_face, "triangle": 5, "barycentric": [1, 0, 0]}}})
    with pytest.raises(ValueError, match="unknown face"):
        rig.rig_refit(s, anchors={"mid": {"landmark": ["body", "bad"]}}, body=bad_quad)
