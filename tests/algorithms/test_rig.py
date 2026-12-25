from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import rig, skin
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


def test_attach_joints_hangs_a_branch_as_it_stands_under_the_joint() -> None:
    body = rig.append_chains(chains=[[("spine", [0, 0, 0]), ("neck", [0, 1, 0]), ("head", [0, 1.5, 0])]])
    body = rig.pose_skeleton(body, turns={"head": {"axis": [0, 1, 0], "degrees": 90}}, bake=True)
    branch = rig.append_chains(
        chains=[[("base", [0, 0, 0]), ("head", [0, 0.1, 0]), ("eye", [0, 0.2, 0.3]), ("lid", [0, 0.2, 0.4])]]
    )
    branch = Skeleton(branch.names, dict(branch.joint) | {"follow": [-1, -1, -1, 2]})
    whole, report = rig.attach_joints(body, branch, joint="head")
    assert report == {"added": ["eye", "lid"], "warnings": []}
    assert whole.names == ("spine", "neck", "head", "eye", "lid")
    np.testing.assert_array_equal(whole.joint["parent"], [-1, 0, 1, 2, 3])
    np.testing.assert_array_equal(whole.joint["follow"], [-1, -1, -1, -1, 3])
    # The quarter turn of the head carries +Z of the branch to +X.
    np.testing.assert_allclose(rig.world_matrices(whole)[3:, :3, 3], [[0.3, 1.6, 0], [0.4, 1.6, 0]], atol=1e-6)
    np.testing.assert_allclose(rig.world_matrices(whole) @ whole.joint["inverse_bind"], [np.eye(4)] * 5, atol=1e-6)

    # A part made on the branch comes along and moves with the joint it was weighted to.
    part = triangle().replace(
        point={"skin_joint": [[2]] * 3, "skin_weight": [[1.0]] * 3}, whole={"joints": branch.names}
    )
    placed = rig.pose_rigid(part, whole, joint="head", rest=branch)
    turn = {"eye": {"axis": [1, 0, 0], "degrees": 30}}
    there = skin.pose_skin(placed, rig.pose_skeleton(whole, turns=turn), rest=whole).point["position"]
    np.testing.assert_allclose(placed.point["position"][0], [0, 1.4, 0], atol=1e-6)
    pivot = np.array([0.3, 1.6, 0])
    np.testing.assert_allclose(
        np.linalg.norm(there - pivot, axis=1), np.linalg.norm(placed.point["position"] - pivot, axis=1), atol=1e-6
    )
    assert np.abs(there - placed.point["position"]).max() > 0.1

    wide = rig.append_chains(branch, parent="base", chains=[[("jaw", [0, 0, 0.1])]])
    assert "jaw of the branch" in rig.attach_joints(body, wide, joint="head")[1]["warnings"][0]
    with pytest.raises(ValueError, match=r"both skeletons have \['eye', 'lid'\] below 'head'"):
        rig.attach_joints(whole, branch, joint="head")
    with pytest.raises(ValueError, match="'jaw' in branch skeleton"):
        rig.attach_joints(rig.rename_joints(body, names={"head": "jaw"}), branch, joint="jaw")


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


def _limb(offset: list[float], *, scale: float = 1.0) -> Skeleton:
    """A turned forearm with a hand along `offset` in its frame, so no bone lies on a model axis by chance."""
    s = rig.append_chains(
        chains=[[("forearm", [0.2, 1.0, 0.1]), ("hand", (np.array([0.2, 1.0, 0.1]) + offset).tolist())]]
    )
    s = Skeleton(s.names, dict(s.joint) | {"scale": [[scale] * 3, [1.0] * 3]})
    turned = rig.pose_skeleton(s, turns={"forearm": {"axis": [1, 2, 3], "degrees": 50}}, bake=True)
    assert isinstance(turned, Skeleton)
    return turned


def _limb_line(s: Skeleton) -> np.ndarray:
    pivots = rig.world_matrices(s)[:2, :3, 3].astype(float)
    line = pivots[1] - pivots[0]
    return np.asarray(line / np.linalg.norm(line))


def _turned(rest: Skeleton, posed: Skeleton) -> list[np.ndarray]:
    """Each joint's model-space turn from rest."""
    before, after = (rig.world_matrices(s)[:, :3, :3].astype(float) for s in (rest, posed))
    return [b @ np.linalg.inv(a) for a, b in zip(before, after, strict=True)]


def _axis_turn(axis: np.ndarray, degrees: float) -> np.ndarray:
    s = rig.append_chains(chains=[[("a", [0, 0, 0])]])
    return np.asarray(
        rig.world_matrices(rig.pose_skeleton(s, turns={"a": {"axis": axis.tolist(), "degrees": degrees}}))[0, :3, :3]
    )


LIMBS = [[0.3, 0.0, 0.0], [0.0, -0.3, 0.0], [0.1, -0.2, 0.25], [-0.2, -0.2, -0.2]]


@pytest.mark.parametrize("offset", LIMBS)
@pytest.mark.parametrize("axis", [None, "X", "Y", "Z"])
def test_twist_chain_shares_out_roll_and_ignores_swing(
    offset: list[float], axis: Literal["X", "Y", "Z"] | None
) -> None:
    out = rig.twist_chain(_limb(offset), "forearm", "hand", axis=axis)
    s, drivers = out["skeleton"], out["drivers"]
    assert isinstance(s, Skeleton)
    line = _limb_line(s)
    square = np.cross(line, [0.3, 0.5, -0.8])
    roll = {"axis": line.tolist(), "degrees": 90}
    swing = {"axis": square.tolist(), "degrees": 70}

    rolled = _turned(s, rig.pose_skeleton(s, turns={"hand": roll}, drivers=drivers))
    np.testing.assert_allclose(rolled[2], _axis_turn(line, 30), atol=2e-6)
    np.testing.assert_allclose(rolled[3], _axis_turn(line, 60), atol=2e-6)
    np.testing.assert_allclose(rolled[0], np.eye(3), atol=1e-6)

    swung = _turned(s, rig.pose_skeleton(s, turns={"hand": swing}, drivers=drivers))
    np.testing.assert_allclose(swung[2:], [np.eye(3)] * 2, atol=2e-6)

    # Roll first, then swing: only the roll is shared out.
    both = _axis_turn(square, 70) @ _axis_turn(line, 90)
    angle = np.arccos((np.trace(both) - 1) / 2)
    skew = [both[2, 1] - both[1, 2], both[0, 2] - both[2, 0], both[1, 0] - both[0, 1]]
    mixed = {"hand": {"axis": skew, "degrees": float(np.degrees(angle))}}
    turned = _turned(s, rig.pose_skeleton(s, turns=mixed, drivers=drivers))
    np.testing.assert_allclose(turned[2], _axis_turn(line, 30), atol=2e-6)
    np.testing.assert_allclose(turned[3], _axis_turn(line, 60), atol=2e-6)


def test_twist_chain_joints_sit_evenly_beside_the_child_and_bind_at_rest() -> None:
    before = _limb([0.1, -0.2, 0.25], scale=2.0)
    out = rig.twist_chain(before, "forearm", "hand", count=3, prefix="roll")
    s, drivers = out["skeleton"], out["drivers"]
    assert isinstance(s, Skeleton)
    assert isinstance(drivers, Data)
    assert s.names == ("forearm", "hand", "roll.01", "roll.02", "roll.03")
    assert s.joint["parent"].tolist() == [-1, 0, 0, 0, 0]
    for key, column in before.joint.items():
        np.testing.assert_array_equal(s.joint[key][:2], column)
    worlds = rig.world_matrices(s)
    start, end = worlds[:2, :3, 3]
    np.testing.assert_allclose(worlds[2:, :3, 3], [start + t * (end - start) for t in (0.25, 0.5, 0.75)], atol=1e-6)
    np.testing.assert_allclose(worlds[2:] @ s.joint["inverse_bind"][2:], [np.eye(4)] * 3, atol=1e-5)
    assert [d["weight"] for d in drivers.value.values()] == pytest.approx([0.25, 0.5, 0.75])
    assert {d["source"] for d in drivers.value.values()} == {"hand"}
    np.testing.assert_allclose(rig.world_matrices(rig.pose_skeleton(s, drivers=drivers)), worlds, atol=1e-6)


def test_twist_chain_takes_weights_and_adds_to_earlier_drivers(tmp_path: Path) -> None:
    arms = [[(f"forearm.{side}", [x, 1, 0]), (f"hand.{side}", [2 * x, 1, 0])] for side, x in (("L", 1), ("R", -1))]
    c = kata.Character(kata.Library(tmp_path)).apply(rig.append_chains, "rig", chains=arms)
    slots = {"skeleton": "rig", "drivers": "drivers"}
    c = c.apply(rig.twist_chain, slots, parent="forearm.L", child="hand.L", weights=[0.1, 0.8])
    c = c.apply(rig.twist_chain, slots, parent="forearm.R", child="hand.R", count=1, base="drivers")
    turns = {f"hand.{side}": {"axis": [1, 0, 0], "degrees": 90} for side in "LR"}
    c = c.apply(rig.pose_skeleton, "posed", skeleton="rig", drivers="drivers", turns=turns)
    s, posed = c["rig"], c["posed"]
    assert isinstance(s, Skeleton)
    assert isinstance(posed, Skeleton)
    assert s.names[4:] == ("twist.forearm.L.01", "twist.forearm.L.02", "twist.forearm.R.01")
    for turn, degrees in zip(_turned(s, posed)[4:], (9, 72, 45), strict=True):
        np.testing.assert_allclose(turn, _axis_turn(np.array([1.0, 0, 0]), degrees), atol=2e-6)


def test_twist_chain_refuses_what_it_cannot_share_out() -> None:
    s = rig.append_chains(chains=[[("a", [0, 0, 0]), ("b", [1, 0, 0]), ("c", [2, 0, 0]), ("same", [2, 0, 0])]])
    with pytest.raises(ValueError, match="direct child"):
        rig.twist_chain(s, "a", "c")
    with pytest.raises(ValueError, match="unknown joint"):
        rig.twist_chain(s, "a", "missing")
    with pytest.raises(ValueError, match="share a pivot"):
        rig.twist_chain(s, "c", "same")
    for count in (0, 1.5, True):
        with pytest.raises(ValueError, match="count"):
            rig.twist_chain(s, "a", "b", count=count)
    for weights in ([0.5], [0.5, 1.5], [-0.1, 0.5], [0.5, float("nan")]):
        with pytest.raises(ValueError, match="weights"):
            rig.twist_chain(s, "a", "b", weights=weights)
    mistyped: list[Any] = [
        [True, 0.5],
        [0.5, np.False_],
        np.array([True, False]),
        ["0.25", "0.5"],
        ["low", 0.5],
        "01",
    ]
    for weights in mistyped:
        with pytest.raises(TypeError, match="weights"):
            rig.twist_chain(s, "a", "b", weights=weights)
    bad_axes: list[Any] = ["", "XY", "YZ", "XYZ", "x"]
    for axis in bad_axes:
        with pytest.raises(ValueError, match="axis"):
            rig.twist_chain(s, "a", "b", axis=axis)
    with pytest.raises(ValueError, match="already exists"):
        rig.twist_chain(rig.twist_chain(s, "a", "b")["skeleton"], "a", "b")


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
    drive = {"mid": {"source": "root", "weight": 0.5}}
    for drivers in (drive, Data(drive)):
        with pytest.raises(ValueError, match="drivers"):
            rig.pose_skeleton(scaled, sample=sample, drivers=drivers)
    empty: tuple[dict[str, Any] | Data, ...] = ({}, Data({}))
    for undriven in empty:
        same = rig.pose_skeleton(scaled, sample=sample, drivers=undriven)
        np.testing.assert_array_equal(rig.world_matrices(same), rig.world_matrices(reconstructed))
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


def test_cluster_chains_symmetric_vrm_spring_bone_validation() -> None:
    # Build a minimal VRM-valid humanoid skeleton and 24 symmetric 4-point directed curves under "Head".
    joints_spec = [
        ("Hips", None, [0.0, 1.0, 0.0]),
        ("Spine", "Hips", [0.0, 0.2, 0.0]),
        ("Head", "Spine", [0.0, 0.5, 0.0]),
        ("UpperArm.L", "Spine", [0.2, 0.4, 0.0]),
        ("LowerArm.L", "UpperArm.L", [0.3, 0.0, 0.0]),
        ("Hand.L", "LowerArm.L", [0.3, 0.0, 0.0]),
        ("UpperArm.R", "Spine", [-0.2, 0.4, 0.0]),
        ("LowerArm.R", "UpperArm.R", [-0.3, 0.0, 0.0]),
        ("Hand.R", "LowerArm.R", [-0.3, 0.0, 0.0]),
        ("Thigh.L", "Hips", [0.1, -0.05, 0.0]),
        ("Shin.L", "Thigh.L", [0.0, -0.45, 0.0]),
        ("Foot.L", "Shin.L", [0.0, -0.45, 0.0]),
        ("Thigh.R", "Hips", [-0.1, -0.05, 0.0]),
        ("Shin.R", "Thigh.R", [0.0, -0.45, 0.0]),
        ("Foot.R", "Shin.R", [0.0, -0.45, 0.0]),
    ]
    names = tuple(name for name, _, _ in joints_spec)
    parents = np.array(
        [-1 if parent is None else names.index(parent) for _, parent, _ in joints_spec],
        dtype=np.int32,
    )
    offsets = np.array([offset for _, _, offset in joints_spec], dtype=np.float32)
    world = offsets.copy()
    for i, p in enumerate(parents):
        if p >= 0:
            world[i] += world[p]
    binds = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    binds[:, :3, 3] = -world
    skel = Skeleton(
        names,
        {
            "parent": parents,
            "translation": offsets,
            "rotation": np.tile([0.0, 0.0, 0.0, 1.0], (len(names), 1)).astype(np.float32),
            "scale": np.ones((len(names), 3), dtype=np.float32),
            "inverse_bind": binds,
            "inherit_scale": np.ones(len(names), dtype=bool),
            "follow": np.full(len(names), -1, dtype=np.int32),
        },
    )

    pts: list[list[float]] = []
    edges: list[list[int]] = []
    for side in (-1.0, 1.0):
        for k in range(12):
            ang = 0.2 + 0.12 * k
            base = len(pts)
            for s_idx in range(4):
                t = s_idx / 3.0
                pts.append([side * (0.06 + 0.05 * np.sin(ang)), 1.75 - 0.35 * t, 0.08 * np.cos(ang)])
            edges.extend([[base, base + 1], [base + 1, base + 2], [base + 2, base + 3]])
    curves = Geometry(
        point={"id": np.arange(len(pts), dtype=np.uint64), "position": np.array(pts, dtype=np.float32)},
        edge={"point": np.array(edges, dtype=np.uint32)},
    )

    out_skel, report = rig.cluster_chains(
        curves,
        skel,
        parent="Head",
        count=4,
        joints_per_chain=5,
        prefix="ribbon",
        symmetry_axis="x",
    )
    assert len(report["chains"]) == 4
    assert len(report["leaf_joints"]) == 4
    assert len(report["curve_assignments"]) == 24
    assert sum(report["cluster_sizes"].values()) == 24
    left_keys = [k for k in report["chains"] if "_L_" in k]
    right_keys = [k for k in report["chains"] if "_R_" in k]
    assert len(left_keys) == 2
    assert len(right_keys) == 2

    # Every chain has 5 active joints + 1 terminal leaf joint and passes VRM 1.0 VRMC_springBone validation.
    springs = []
    for cname, jnames in report["chains"].items():
        assert len(jnames) == 6
        assert jnames[-1] in report["leaf_joints"]
        springs.append(
            {
                "name": cname,
                "joints": [
                    {
                        "joint": j,
                        "hit_radius": 0.02,
                        "stiffness": 1.0,
                        "gravity_power": 0.2,
                        "gravity_dir": [0.0, -1.0, 0.0],
                        "drag_force": 0.4,
                    }
                    for j in jnames
                ],
                "collider_groups": [],
            }
        )

    mesh = Geometry.polygons(
        [[0.0, 1.6, 0.0], [0.1, 1.6, 0.0], [0.0, 1.7, 0.0]],
        [0, 1, 2],
    ).replace(
        point={
            "skin_joint": np.tile([out_skel.names.index("Head"), 0, 0, 0], (3, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)).astype(np.float32),
        },
        whole={"joints": list(out_skel.names)},
    )
    bone_map = {
        "pelvis": "Hips",
        "spine": "Spine",
        "head": "Head",
        "upper_arm.L": "UpperArm.L",
        "forearm.L": "LowerArm.L",
        "hand.L": "Hand.L",
        "upper_arm.R": "UpperArm.R",
        "forearm.R": "LowerArm.R",
        "hand.R": "Hand.R",
        "thigh.L": "Thigh.L",
        "shin.L": "Shin.L",
        "foot.L": "Foot.L",
        "thigh.R": "Thigh.R",
        "shin.R": "Shin.R",
        "foot.R": "Foot.R",
    }
    import kata  # noqa: PLC0415

    vrm_bytes, vrm_report = kata.export_vrm(
        {"skeleton": out_skel, "part/curtain": mesh},
        meta={"name": "ChainTest", "authors": ["tests"]},
        mapping={"bones": bone_map, "expressions": {}},
        spring_bones={"colliders": {}, "collider_groups": {}, "springs": springs},
    )
    assert vrm_bytes[:4] == b"glTF"
    assert not any("spring" in loss.lower() for loss in vrm_report["losses"])
    assert any(e["subject"] == "spring_bones" and e["kind"] == "converted" for e in vrm_report["manifest"])

    # Edge region/* auto-isolation prevents distinct parting groups from merging.
    reg_a = np.array([i < 36 for i in range(len(edges))], dtype=bool)
    reg_b = ~reg_a
    grouped_curves = curves.replace(edge={"region/front": reg_a, "region/back": reg_b})
    _, g_rep = rig.cluster_chains(grouped_curves, skel, parent="Head", count=4, joints_per_chain=3)
    assert any("_front_" in k for k in g_rep["chains"])
    assert any("_back_" in k for k in g_rep["chains"])

    # Validation errors.
    with pytest.raises(ValueError, match="count"):
        rig.cluster_chains(curves, skel, parent="Head", count=0)
    with pytest.raises(ValueError, match="joints_per_chain"):
        rig.cluster_chains(curves, skel, parent="Head", count=2, joints_per_chain=1)
    with pytest.raises(ValueError, match="symmetry_axis"):
        rig.cluster_chains(curves, skel, parent="Head", count=2, symmetry_axis="w")


def test_cluster_chains_duplicate_edges_bounds_and_ungrouped_collision() -> None:
    skel = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    pts = np.array(
        [
            [0.05, 1.0, 0.0],
            [0.05, 0.8, 0.0],
            [-0.05, 1.0, 0.0],
            [-0.05, 0.8, 0.0],
        ],
        dtype=np.float32,
    )
    # Duplicate (0, 1) edge with edge region/* must deduplicate identically to Rust without desync.
    dup_curves = Geometry(
        point={"id": np.arange(4, dtype=np.uint64), "position": pts},
        edge={
            "point": np.array([[0, 1], [0, 1], [2, 3]], dtype=np.uint32),
            "region/left": np.array([True, True, False], dtype=bool),
            "region/right": np.array([False, False, True], dtype=bool),
        },
    )
    _, dup_rep = rig.cluster_chains(dup_curves, skel, parent="root", count=2, joints_per_chain=2)
    assert len(dup_rep["chains"]) == 2
    assert len(dup_rep["curve_assignments"]) == 2

    # Out-of-range vertex index and self-loop on region-tagged curves raise clean ValueError (never IndexError).
    oob_curves = Geometry(
        point={"id": np.arange(2, dtype=np.uint64), "position": pts[:2]},
        edge={"point": np.array([[0, 9]], dtype=np.uint32), "region/a": np.array([True], dtype=bool)},
    )
    with pytest.raises(ValueError, match="out of range"):
        rig.cluster_chains(oob_curves, skel, parent="root", count=1, joints_per_chain=2)

    loop_curves = Geometry(
        point={"id": np.arange(2, dtype=np.uint64), "position": pts[:2]},
        edge={"point": np.array([[0, 0]], dtype=np.uint32), "region/a": np.array([True], dtype=bool)},
    )
    with pytest.raises(ValueError, match="self-loop"):
        rig.cluster_chains(loop_curves, skel, parent="root", count=1, joints_per_chain=2)

    # User group literally named "ungrouped" with remaining ungrouped curve avoids bucket name collision.
    clean_curves = Geometry(
        point={"id": np.arange(4, dtype=np.uint64), "position": pts},
        edge={"point": np.array([[0, 1], [2, 3]], dtype=np.uint32)},
    )
    out_skel, col_rep = rig.cluster_chains(
        clean_curves, skel, parent="root", count=2, joints_per_chain=2, groups={"ungrouped": [0]}
    )
    assert len(col_rep["chains"]) == 2
    assert len(set(out_skel.names)) == len(out_skel.names)
    assert any("_ungrouped_2_" in name for name in col_rep["chains"])


def test_cluster_chains_structural_grouping_priority_and_scales() -> None:
    skel = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    # 6 curves: 3 in front (z=+0.08) and 3 in back (z=-0.08), each carrying cross-cutting bundle role tags
    # (spanning both front and back) plus a broad region/all tag.
    xs = [0.02, 0.03, 0.04, 0.02, 0.03, 0.04]
    zs = [0.08, 0.08, 0.08, -0.08, -0.08, -0.08]
    pts: list[list[float]] = []
    edges: list[list[int]] = []
    for x, z in zip(xs, zs, strict=True):
        base = len(pts)
        pts.extend([[x, 1.0, z], [x, 0.85, z], [x, 0.7, z]])
        edges.extend([[base, base + 1], [base + 1, base + 2]])

    n_e = len(edges)
    curves = Geometry(
        point={"id": np.arange(len(pts), dtype=np.uint64), "position": np.array(pts, dtype=np.float32)},
        edge={
            "point": np.array(edges, dtype=np.uint32),
            "region/all": np.ones(n_e, dtype=bool),
            "region/front": np.array([i < 6 for i in range(n_e)], dtype=bool),
            "region/back": np.array([i >= 6 for i in range(n_e)], dtype=bool),
            "region/bundle_lead": np.array([i in {0, 1, 6, 7} for i in range(n_e)], dtype=bool),
            "region/bundle_flank": np.array([i in {2, 3, 8, 9} for i in range(n_e)], dtype=bool),
            "region/bundle_detail": np.array([i in {4, 5, 10, 11} for i in range(n_e)], dtype=bool),
        },
    )

    # Spatial-compactness tie-breaker prefers spatially localized front/back over cross-cutting role tags & region/all
    # without relying on any hardcoded region-name blacklist.
    _, rep = rig.cluster_chains(curves, skel, parent="root", count=2, joints_per_chain=3, prefix="strand")
    assert set(rep["chains"]) == {"strand_front_00", "strand_back_00"}
    assert rep["curve_assignments"] == ["strand_front_00"] * 3 + ["strand_back_00"] * 3

    # Canonical curve_structure attribute takes precedence over all edge["region/*"] columns.
    structured = curves.replace(
        edge={"curve_structure": np.array([0] * 6 + [1] * 6, dtype=np.int32)},
    )
    _, struct_rep = rig.cluster_chains(structured, skel, parent="root", count=2, joints_per_chain=3, prefix="strand")
    assert set(struct_rep["chains"]) == {"strand_g0_00", "strand_g1_00"}
    assert struct_rep["curve_assignments"] == ["strand_g0_00"] * 3 + ["strand_g1_00"] * 3

    # Explicit group_regions enforces exact region selection & priority order (even with single-curve overlap).
    single_detail = curves.replace(
        edge={"region/bundle_detail": np.array([i in {4, 5} for i in range(n_e)], dtype=bool)}
    )
    _, prio_rep = rig.cluster_chains(
        single_detail,
        skel,
        parent="root",
        count=2,
        joints_per_chain=3,
        prefix="strand",
        group_regions=["front", "back"],
    )
    assert set(prio_rep["chains"]) == {"strand_front_00", "strand_back_00"}
    assert prio_rep["curve_assignments"] == ["strand_front_00"] * 3 + ["strand_back_00"] * 3

    # Explicit group_prefix="bundle_" opts into role-tag buckets when requested.
    _, role_rep = rig.cluster_chains(
        curves, skel, parent="root", count=3, joints_per_chain=2, prefix="strand", group_prefix="bundle_"
    )
    assert any("_bundle_lead_" in k for k in role_rep["chains"])
    assert any("_bundle_flank_" in k for k in role_rep["chains"])

    # Explicit group_attr selects a custom integer attribute on point or edge.
    custom_attr = curves.replace(point={"part_id": np.array([7] * 9 + [9] * 9, dtype=np.int32)})
    _, attr_rep = rig.cluster_chains(
        custom_attr, skel, parent="root", count=2, joints_per_chain=2, prefix="strand", group_attr="part_id"
    )
    assert set(attr_rep["chains"]) == {"strand_g7_00", "strand_g9_00"}

    with pytest.raises(ValueError, match="at most one"):
        rig.cluster_chains(curves, skel, parent="root", count=2, groups={"a": [0]}, group_prefix="bundle_")

    # O(N^2) Ward clustering determinism on 240 curves.
    rng = np.random.default_rng(11)
    many_pts: list[list[float]] = []
    many_edges: list[list[int]] = []
    for _ in range(240):
        ang = float(rng.uniform(-np.pi, np.pi))
        r = 0.08 + float(rng.uniform(-0.01, 0.01))
        base = len(many_pts)
        many_pts.extend([r * np.sin(ang), 1.0 - 0.1 * s_idx, r * np.cos(ang)] for s_idx in range(4))
        many_edges.extend([[base, base + 1], [base + 1, base + 2], [base + 2, base + 3]])
    many_curves = Geometry(
        point={"id": np.arange(len(many_pts), dtype=np.uint64), "position": np.array(many_pts, dtype=np.float32)},
        edge={"point": np.array(many_edges, dtype=np.uint32)},
    )
    _, rep1 = rig.cluster_chains(many_curves, skel, parent="root", count=10, joints_per_chain=4, symmetry_axis="x")
    _, rep2 = rig.cluster_chains(many_curves, skel, parent="root", count=10, joints_per_chain=4, symmetry_axis="x")
    assert rep1 == rep2
    assert len(rep1["chains"]) == 10


def test_pose_rigid_transforms_curve_normal_and_reflection_twist() -> None:
    rest = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0])]])
    rotated = rig.pose_skeleton(rest, turns=TURN, bake=True)
    scaled = Skeleton(rotated.names, dict(rotated.joint) | {"scale": [[2.0, 1.0, 1.0]]})
    curve = Geometry.polygons(
        [[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]],
        [],
    ).replace(
        point={
            "curve_normal": np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            "curve_twist": np.array([0.25, -0.5, 0.75], dtype=np.float32),
        },
        edge={"point": np.array([[0, 1], [1, 2]], dtype=np.uint32)},
    )

    out = rig.pose_rigid(curve, scaled, joint="root", rest=rest)
    expected = [[-2.0 / np.sqrt(5.0), 1.0 / np.sqrt(5.0), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    np.testing.assert_allclose(out.point["curve_normal"], expected, atol=1e-6)
    np.testing.assert_allclose(out.point["curve_twist"], curve.point["curve_twist"], atol=1e-6)

    # Negative-det reflection flips curve_normal along X and negates curve_twist without failing on faceless curve.
    mirrored_skel = Skeleton(rest.names, dict(rest.joint) | {"scale": [[-1.0, 1.0, 1.0]]})
    reflected = rig.pose_rigid(curve, mirrored_skel, joint="root", rest=rest)
    expected_ref = [[-1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    np.testing.assert_allclose(reflected.point["curve_normal"], expected_ref, atol=1e-6)
    np.testing.assert_allclose(reflected.point["curve_twist"], -curve.point["curve_twist"], atol=1e-6)


def test_cluster_chains_receipt_chain_groups_group_source_and_single_bundle_role() -> None:
    skel = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    pts = []
    edges = []
    for i, (x, z) in enumerate([(0.02, 0.08), (0.04, 0.08), (0.06, 0.08), (0.02, -0.08), (0.04, -0.08), (0.06, -0.08)]):
        base = i * 3
        pts.extend([[x, 1.0, z], [x, 0.85, z], [x, 0.7, z]])
        edges.extend([[base, base + 1], [base + 1, base + 2]])
    n_e = len(edges)
    # Single-curve bundle_detail inside front must NOT hijack primary front/back regions under auto-discovery.
    curves = Geometry(
        point={"id": np.arange(len(pts), dtype=np.uint64), "position": np.array(pts, dtype=np.float32)},
        edge={
            "point": np.array(edges, dtype=np.uint32),
            "region/front": np.array([i < 6 for i in range(n_e)], dtype=bool),
            "region/back": np.array([i >= 6 for i in range(n_e)], dtype=bool),
            "region/bundle_detail": np.array([i in {0, 1} for i in range(n_e)], dtype=bool),
        },
    )
    _, reg_rep = rig.cluster_chains(curves, skel, parent="root", count=2, joints_per_chain=3, prefix="hair")
    assert reg_rep["group_source"] == "auto:regions"
    assert set(reg_rep["chains"]) == {"hair_front_00", "hair_back_00"}
    assert reg_rep["chain_groups"] == {"hair_front_00": "front", "hair_back_00": "back"}

    # Integer curve_group reports integer chain_groups and attr source directly.
    with_attr = curves.replace(point={"curve_group": np.array([0] * 9 + [1] * 9, dtype=np.int32)})
    _, attr_rep = rig.cluster_chains(with_attr, skel, parent="root", count=2, joints_per_chain=3, prefix="hair")
    assert attr_rep["group_source"] == "auto:attr:curve_group"
    assert attr_rep["chain_groups"] == {"hair_g0_00": 0, "hair_g1_00": 1}

    # Ungrouped curves return empty chain_groups and group_source="none".
    bare = Geometry(
        point={"id": np.arange(len(pts), dtype=np.uint64), "position": np.array(pts, dtype=np.float32)},
        edge={"point": np.array(edges, dtype=np.uint32)},
    )
    _, bare_rep = rig.cluster_chains(bare, skel, parent="root", count=2, joints_per_chain=3)
    assert bare_rep["group_source"] == "none"
    assert bare_rep["chain_groups"] == {}


def test_spring_bones_step_shares_profiles_with_spring_settle_and_exports_data() -> None:
    import kata  # noqa: PLC0415
    from kata.algorithms import simulate  # noqa: PLC0415

    skel = rig.append_chains(
        chains=[
            [("root", [0.0, 1.0, 0.0]), ("c0", [0.0, 0.9, 0.0]), ("c1", [0.08, 0.8, 0.0]), ("c2", [0.16, 0.7, 0.0])]
        ]
    )
    tri = Geometry.polygons([[0.0, 1.0, 0.0], [0.05, 1.0, 0.0], [0.0, 1.05, 0.0]], [0, 1, 2])
    cols, _ = rig.fit_colliders(tri, skel, joints=["root"], kind="sphere", margin_m=0.01)

    sb_data, sb_rep = rig.spring_bones(
        skel,
        chains={"strand": ["c0", "c1", "c2"]},
        colliders=cols,
        stiffness_force=(1.5, 0.5),
        drag_force=(0.3, 0.6),
        gravity_power=(0.2, 0.8),
        hit_radius=(0.03, 0.01),
        center="root",
    )
    assert sb_rep["springs"] == 1
    assert sb_rep["spring_joints"] == 3
    assert sb_rep["colliders"] == 1
    spring = sb_data.value["springs"][0]
    assert spring["center"] == "root"
    # 3-joint chain has 2 active joints (c0, c1) + 1 inactive terminal leaf (c2); (root, tip) spans active joints.
    assert [j["stiffness"] for j in spring["joints"]] == pytest.approx([1.5, 0.5, 0.5])
    assert [j["drag_force"] for j in spring["joints"]] == pytest.approx([0.3, 0.6, 0.6])
    assert [j["gravity_power"] for j in spring["joints"]] == pytest.approx([0.2, 0.8, 0.8])
    assert [j["hit_radius"] for j in spring["joints"]] == pytest.approx([0.03, 0.01, 0.01])

    # spring_settle with rig.spring_bones Data matches inline chain parameters bit-for-bit.
    settled_via_data, rep_a = simulate.spring_settle(skel, spring_bones=sb_data)
    settled_inline, rep_b = simulate.spring_settle(
        skel,
        chains={"strand": ["c0", "c1", "c2"]},
        colliders=cols,
        stiffness_force=(1.5, 0.5),
        drag_force=(0.3, 0.6),
        gravity_power=(0.2, 0.8),
        hit_radius=(0.03, 0.01),
        center="root",
    )
    np.testing.assert_array_equal(settled_via_data.joint["rotation"], settled_inline.joint["rotation"])
    assert rep_a == rep_b

    # Direct Data pass-through to export_glb succeeds without TypeError and preserves spring bones.
    glb, glb_rep = kata.export_glb({"part/tri": tri, "skeleton": skel}, spring_bones=sb_data)
    assert len(glb) > 0
    assert not any("spring_bones" in loss for loss in glb_rep["losses"])

    # Invalid joint name against skeleton raises actionable ValueError.
    with pytest.raises(ValueError, match="missing_joint"):
        rig.spring_bones(skel, chains={"bad": ["c0", "missing_joint"]})

    # 1-joint chain is rejected unconditionally even when skeleton=None.
    with pytest.raises(ValueError, match="at least 2 joints"):
        rig.spring_bones(skeleton=None, chains={"bad": ["only_one"]})

    # Non-mapping Data passed to kata.export(..., format="usda") is rejected consistently.
    with pytest.raises(TypeError, match="spring_bones Data must wrap a mapping"):
        kata.export({"part/tri": tri}, format="usda", spring_bones=kata.Data([1, 2, 3]))


def test_pose_rigid_updates_point_normal_and_point_tangent() -> None:
    skel = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0])]])
    posed = rig.pose_skeleton(skel, turns={"root": {"axis": [0, 1, 0], "degrees": 90}})
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2]).replace(
        point={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "outline_normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, -1.0]], (3, 1)).astype(np.float32),
        },
        corner={
            "normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "shading_normal": np.tile([[0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
            "tangent": np.tile([[1.0, 0.0, 0.0, 1.0]], (3, 1)).astype(np.float32),
        },
    )
    out = rig.pose_rigid(tri, posed, joint="root")
    for col in (out.point["normal"], out.point["outline_normal"], out.corner["normal"], out.corner["shading_normal"]):
        np.testing.assert_allclose(col, np.tile([[1.0, 0.0, 0.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(out.corner["tangent"][:, :3], np.tile([[0.0, 0.0, -1.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(out.corner["tangent"][:, 3], 1.0, atol=1e-6)
    np.testing.assert_allclose(out.point["tangent"][:, :3], np.tile([[0.0, 0.0, -1.0]], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(out.point["tangent"][:, 3], -1.0, atol=1e-6)


def test_fit_colliders_unskinned_subset_matches_full_skeleton_voronoi() -> None:
    skel = rig.append_chains(
        chains=[[("hips", [0.0, 0.8, 0.0]), ("spine", [0.0, 1.2, 0.0]), ("head", [0.0, 1.6, 0.0])]]
    )
    # Three separated octahedra around hips (y=0.8), spine (y=1.2), and head (y=1.6), unskinned.
    centers = [(0.0, 0.8, 0.0, 0.12), (0.0, 1.2, 0.0, 0.14), (0.0, 1.6, 0.0, 0.10)]
    pts: list[list[float]] = []
    tris: list[list[int]] = []
    for cx, cy, cz, r in centers:
        base = len(pts)
        pts.extend(
            [
                [cx + r, cy, cz],
                [cx - r, cy, cz],
                [cx, cy + r, cz],
                [cx, cy - r, cz],
                [cx, cy, cz + r],
                [cx, cy, cz - r],
            ]
        )
        tris.extend([[base + 0, base + 2, base + 4], [base + 1, base + 3, base + 5]])
    body = Geometry.polygons(pts, tris)

    all_cols, _ = rig.fit_colliders(body, skel, kind="sphere", margin_m=0.005)
    head_only, _ = rig.fit_colliders(body, skel, joints=["head"], kind="sphere", margin_m=0.005)

    assert list(head_only.value["colliders"]) == ["head_col"]
    head_all = all_cols.value["colliders"]["head_col"]["shape"]
    head_sub = head_only.value["colliders"]["head_col"]["shape"]
    assert float(head_sub["radius"]) == pytest.approx(float(head_all["radius"]), abs=1e-6)
    assert float(head_sub["radius"]) == pytest.approx(0.105, abs=1e-3)
    np.testing.assert_allclose(head_sub["offset"], head_all["offset"], atol=1e-6)


@pytest.mark.parametrize(
    ("turn", "message"),
    [
        ({"mid": ["z", 90]}, r"turns\['mid'\] is \{\"axis\": \[x, y, z\], \"degrees\": 30\}"),
        ({"mid": {"axis": [0, 0, 1], "angle": 90}}, r"turns\['mid'\] is"),
        ({"mid": {"axis": [0, 0, 0], "degrees": 90}}, r"turns\['mid'\] is"),
        ({"mid": {"axis": [0, 0, 1], "degrees": np.nan}}, r"turns\['mid'\] is"),
        ({"midd": {"axis": [0, 0, 1], "degrees": 90}}, "no joint 'midd'.*did you mean 'mid'"),
        ({"tip": {"axis": [0, 0, 1], "degrees": 90}}, "'tip' is moved by its driver; turn 'root'"),
    ],
)
def test_a_wrong_turn_is_answered_with_the_right_form(turn: dict[str, Any], message: str) -> None:
    s = rig.append_chains(chains=[CHAIN])
    with pytest.raises(ValueError, match=message):
        rig.pose_skeleton(s, turns=turn, drivers={"tip": {"source": "root", "weight": 0.5}})


def test_the_spec_gives_the_form_of_a_turn() -> None:
    schemas = kata.spec("pose_skeleton")["schemas"]
    assert set(schemas["Turn"]) == {"axis", "degrees"}
    assert schemas["Reach"]["pole"]["required"]
    assert "move" in schemas["Move"]
