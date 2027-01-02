from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import hair, mesh, rig, skin, surface
from kata.core import packing
from kata.core.algorithm import registered
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native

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
        with pytest.raises(ValueError if type(count) is int else TypeError, match="count"):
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
    out = rig.rig_refit(s, anchors={"root": {"center": "body"}, "tip": {"points": ["body", "upper"]}}, body=g)
    np.testing.assert_allclose(rig.world_matrices(out)[[0, 2], :3, 3], [[1.5, 1.5, 0.0], [1.0, 2.0, 0.0]])


def _plate() -> Geometry:
    """Two squares beside each other, with a line across each end on the left side."""
    g = Geometry.polygons(
        [[1, 0, 0], [3, 0, 0], [3, 4, 0], [1, 4, 0], [-1, 0, 0], [-3, 0, 0], [-3, 4, 0], [-1, 4, 0]],
        [[0, 1, 2, 3], [4, 7, 6, 5]],
        4,
    )
    for name, line in {"low.L": [0, 1], "high.L": [2, 3], "low.R": [4, 5], "high.R": [6, 7]}.items():
        g, _ = mesh.tag_region(g, name, line=line)
    return g


def test_joints_on_lines_of_a_part_and_of_its_other_side() -> None:
    trunk: list[Any] = [("trunk", {"points": ["body", ["low.L", "low.R"]]})]
    leg: list[Any] = [
        "trunk",
        ("hip.L", {"mix": [[{"points": ["body", "high.L"]}, 0.75], [{"points": ["body", "low.L"]}, 0.25]]}),
        ("knee.L", {"points": ["body", "low.L"], "toward": [2, 0, 0], "share": 0.5}),
        ("toe.L", [2, -1, 1]),
    ]
    s = rig.append_chains(chains=[trunk, leg], mirror=True, body=_plate())
    assert s.names == ("trunk", "hip.L", "knee.L", "toe.L", "hip.R", "knee.R", "toe.R")
    at = dict(zip(s.names, rig.world_matrices(s)[:, :3, 3].round(4).tolist(), strict=True))
    assert at["trunk"] == [0, 0, 0]
    assert (at["hip.L"], at["hip.R"]) == ([2, 3, 0], [-2, 3, 0])
    assert (at["knee.L"], at["knee.R"]) == ([2.5, 0, 0], [-2.5, 0, 0])
    assert at["toe.R"] == [-2, -1, 1]
    wide = _plate().replace(point={"position": _plate().point["position"] * np.array([2, 1, 1], np.float32)})
    moved = rig.append_chains(chains=[trunk, leg], mirror=True, body=wide)
    np.testing.assert_allclose(rig.world_matrices(moved)[1, :3, 3], [4, 3, 0], atol=1e-6)


@pytest.mark.parametrize(
    ("place", "told"),
    [
        ({"points": ["skin", "low.L"]}, "'skin', which is not given"),
        ({"points": ["body", "low.L"], "toward": [1, 0, 0]}, "toward and share together"),
        ({"points": ["body", "low.L"], "point": [0, 0, 0]}, "takes one of"),
        ({"points": ["body", "low.K"]}, "did you mean 'low"),
        ({"points": "low.L"}, "takes the part and what is on it"),
        ({"points": ["body", "low.L"], "toward": [0, 0, 0], "share": 1}, "toward is a direction"),
        ({"joint": "b"}, r"not there yet; joints so far: \['root'\]"),
        ({"landmark": ["body", "navel"]}, "has no landmark 'navel'"),
    ],
)
def test_an_anchor_says_what_it_lacks(place: rig.Anchor, told: str) -> None:
    with pytest.raises(ValueError, match=told):
        rig.append_chains(chains=[[("root", [0, 0, 0]), ("a", place)]], body=_plate())


def test_an_anchor_can_be_at_a_joint_before_it() -> None:
    between: rig.Anchor = {"mix": [({"joint": "a"}, 0.5), ({"joint": "b"}, 0.5)]}
    s = rig.append_chains(chains=[[("a", [0, 0, 0]), ("b", [0, 4, 0]), ("c", between)]])
    np.testing.assert_allclose(rig.world_matrices(s)[2, :3, 3], [0, 2, 0])


def test_helper_joints_turn_half_as_far_on_both_sides() -> None:
    leg = [("hip.L", [1, 2, 0]), ("knee.L", [1, 1, 0]), ("foot.L", [1, 0, 0])]
    s = rig.append_chains(chains=[[("root", [0, 2, 0])], ["root", *leg]], mirror=True)
    out = rig.helper_joints(s, helpers={"half.knee.L": "knee.L"}, mirror=True)
    grown, drivers = out["skeleton"], out["drivers"]
    assert isinstance(grown, Skeleton)
    assert isinstance(drivers, Data)
    assert grown.names[-2:] == ("half.knee.R", "half.knee.L")
    bent = rig.pose_skeleton(grown, turns={"knee.L": {"x": 80}, "knee.R": {"x": 40}}, drivers=drivers)
    turned = rig.world_matrices(bent)[:, :3, :3]
    for name, degrees in {"half.knee.L": 40, "half.knee.R": 20}.items():
        np.testing.assert_allclose(turned[grown.names.index(name), 1, 1], np.cos(np.deg2rad(degrees)), atol=1e-5)
    with pytest.raises(ValueError, match="has no parent"):
        rig.helper_joints(s, helpers={"half.root": "root"})


def arms() -> Skeleton:
    arm = [("arm.L", [0.2, 1, 0]), ("elbow.L", [0.5, 0.7, 0]), ("hand.L", [0.8, 0.4, 0])]
    made = rig.append_chains(chains=[[("root", [0, 1, 0])], ["root", *arm]], mirror=True)
    assert isinstance(made, Skeleton)
    return made


@pytest.mark.parametrize(
    "turn",
    [
        {"x": 10, "y": 30, "z": 50},
        {"axis": "x", "degrees": 40},
        {"axis": "y", "degrees": 40},
        {"axis": [1, 2, -3], "degrees": 70},
    ],
)
def test_a_turn_of_one_side_turns_the_other_alike(turn: dict[str, Any]) -> None:
    s = arms()
    places = rig.world_matrices(rig.pose_skeleton(s, turns={"arm.L": turn, "root": {"z": 0}}, mirror=True))[:, :3, 3]
    left, right = (places[[s.names.index(f"{name}.{side}") for name in ("arm", "elbow", "hand")]] for side in "LR")
    np.testing.assert_allclose(right, left * [-1, 1, 1], atol=1e-6)
    assert abs(left - rig.world_matrices(s)[[s.names.index("hand.L")], :3, 3]).max() > 0.05


def test_a_side_with_turns_of_its_own_keeps_them() -> None:
    s = arms()
    both = rig.pose_skeleton(s, turns={"arm.L": {"z": 40}, "arm.R": {"z": 0}}, mirror=True)
    one = rig.pose_skeleton(s, turns={"arm.L": {"z": 40}})
    np.testing.assert_allclose(rig.world_matrices(both), rig.world_matrices(one), atol=1e-7)
    with pytest.raises(ValueError, match="no name says a side"):
        rig.pose_skeleton(s, turns={"root": {"z": 40}}, mirror=True)
    with pytest.raises(ValueError, match="model axes"):
        rig.pose_skeleton(s, turns={"arm.L": {"z": 40}}, mirror=True, space="local")


@pytest.mark.parametrize("mode", ["distal", "proximal"])
def test_twist_chains_of_both_sides_are_those_made_one_by_one(mode: Literal["distal", "proximal"]) -> None:
    both = rig.twist_chain(arms(), "arm.L", "elbow.L", mode=mode, mirror=True)
    left = rig.twist_chain(arms(), "arm.L", "elbow.L", mode=mode)
    skeleton, drivers = left["skeleton"], left["drivers"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(drivers, Data)
    one_by_one = rig.twist_chain(skeleton, "arm.R", "elbow.R", mode=mode, base=drivers)
    grown, other = both["skeleton"], one_by_one["skeleton"]
    assert isinstance(grown, Skeleton)
    assert isinstance(other, Skeleton)
    assert grown.names == other.names
    np.testing.assert_array_equal(rig.world_matrices(grown), rig.world_matrices(other))
    found, again = both["drivers"], one_by_one["drivers"]
    assert isinstance(found, Data)
    assert isinstance(again, Data)
    assert dict(found.to_plain()) == dict(again.to_plain())


def test_a_shape_without_roll_stays_when_the_arm_rolls() -> None:
    s = arms()
    raised = rig.pose_skeleton(s, turns={"arm.L": {"z": 60}})
    weights = {}
    for roll in (True, False):
        driver, _ = rig.fit_pose_driver(
            s, driver_joints=["arm.L"], morph_weights={"up": {"up": 1.0}}, roll=roll, up=raised
        )
        matrix = rig.world_matrices(raised)
        arm, elbow = (matrix[s.names.index(name), :3, 3] for name in ("arm.L", "elbow.L"))
        length = (elbow - arm).tolist()
        frames = Skeleton(raised.names, raised.joint)
        rolled = rig.pose_skeleton(frames, turns={"arm.L": {"axis": length, "degrees": 70}})
        weights[roll] = rig.eval_pose_driver(s, driver, pose=rolled)[1]["morph_weights"].get("up", 0.0)
    assert weights[False] == pytest.approx(1, abs=1e-3)
    assert weights[True] < 0.7
    with pytest.raises(ValueError, match="no child"):
        rig.fit_pose_driver(s, driver_joints=["hand.L"], morph_weights={"up": {"up": 1.0}}, roll=False, up=raised)


def sleeved() -> tuple[Skeleton, Geometry]:
    """Two arms in sleeves and a wall before them, which goes with the root."""
    s = arms()
    places = rig.world_matrices(s)[:, :3, 3]
    wall = np.array([[-1, 0.2, 0.4], [1, 0.2, 0.4], [1, 1.8, 0.4], [-1, 1.8, 0.4]])
    points, quads, joints = [wall], [[3, 2, 1, 0]], [s.names.index("root")] * 4
    for side in "LR":
        for top, end in (("arm", "elbow"), ("elbow", "hand")):
            a, b = (places[s.names.index(f"{name}.{side}")] for name in (top, end))
            out = np.cross(b - a, [0, 0, 1])
            out *= 0.03 / np.linalg.norm(out)
            first = len(joints)
            ring = np.stack([out, [0, 0, 0.03], -out, [0, 0, -0.03]])
            points += [a + ring, b + ring]
            quads += [[first + i, first + (i + 1) % 4, first + 4 + (i + 1) % 4, first + 4 + i] for i in range(4)]
            joints += [s.names.index(f"{top}.{side}")] * 8
    g = Geometry.polygons(np.concatenate(points), np.ravel(quads), 4)
    return s, g.replace(
        point={"skin_joint": np.array(joints)[:, None], "skin_weight": np.ones((len(joints), 1))},
        whole={"joints": s.names},
    )


def test_a_hand_goes_where_it_is_told_and_the_elbow_to_its_side() -> None:
    s, g = sleeved()
    touch: rig.Touch = {"at": [0.3, 0.9, 0.4], "pole": [0, -1, 0], "bends": [0, 0, -1]}
    turns, report = rig.reach_turns(s, g, reaches={"hand.L": touch}, turns={"root": {"y": 0}})
    posed = rig.world_matrices(rig.pose_skeleton(s, turns=turns))[:, :3, 3]
    arm, elbow, hand = (posed[s.names.index(f"{name}.L")] for name in ("arm", "elbow", "hand"))
    np.testing.assert_allclose(hand, [0.3, 0.9, 0.4], atol=1e-5)
    assert elbow[1] < (arm[1] + hand[1]) / 2 - 0.05
    assert report["limbs"]["hand.L"]["short_m"] < 1e-6
    both, _ = rig.reach_turns(s, g, reaches={"hand.L": touch}, mirror=True)
    mirrored = rig.world_matrices(rig.pose_skeleton(s, turns=both))[:, :3, 3]
    for name in ("elbow", "hand"):
        left, right = (mirrored[s.names.index(f"{name}.{side}")] for side in "LR")
        np.testing.assert_allclose(right, left * [-1, 1, 1], atol=1e-5)


def test_a_reach_says_what_it_needs() -> None:
    s, g = sleeved()
    far: rig.Touch = {"at": [3, 1, 0], "pole": [0, -1, 0], "bends": [0, 0, -1]}
    _, report = rig.reach_turns(s, g, reaches={"hand.L": far})
    assert "out of reach: hand.L by" in report["warnings"][0]
    with pytest.raises(ValueError, match="straight at rest; give bends"):
        rig.reach_turns(s, g, reaches={"hand.L": {"at": [0.3, 0.9, 0.3]}})
    with pytest.raises(TypeError, match=r"is a mapping with at, such as \{'at': 'navel.L'\}"):
        rig.reach_turns(s, g, reaches={"hand.L": "navel.L"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="needs at and takes"):
        rig.reach_turns(s, g, reaches={"hand.L": {"at": [0.3, 0.9, 0.3], "place": 1}})  # type: ignore[typeddict-unknown-key]
    with pytest.raises(ValueError, match="not the end of a limb"):
        rig.reach_turns(s, g, reaches={"elbow.L": {"at": [0.3, 0.9, 0.3]}})
    with pytest.raises(ValueError, match="pole points along"):
        rig.reach_turns(s, g, reaches={"hand.L": {"at": [0.2, 0.5, 0], "pole": [0, -1, 0], "bends": [0, 0, -1]}})


def test_turns_for_another_rest_put_the_bones_the_same_way() -> None:
    s = arms()
    level = rig.pose_skeleton(s, turns={"arm.L": {"z": 45}, "elbow.L": {"y": 10}}, mirror=True, bake=True)
    turns: dict[str, Any] = {
        "root": {"y": 20},
        "arm.L": {"x": 30, "z": 50},
        "elbow.R": {"axis": [1, 1, 0], "degrees": 60},
    }
    wanted = rig.world_matrices(rig.pose_skeleton(s, turns=turns))
    again = rig.turns_from(s, level, turns=turns)
    np.testing.assert_allclose(rig.world_matrices(rig.pose_skeleton(level, turns=again)), wanted, atol=1e-5)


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

    out, report = rig.cluster_chains(curves, skel, parent="Head", chains={"ribbon": {"count": 4}}, prefix="spring")
    out_skel, table = out["skeleton"], out["chains"]
    assert isinstance(out_skel, Skeleton)
    assert isinstance(table, Data)
    assert list(table.value) == ["ribbon.L.1", "ribbon.L.2", "ribbon.R.1", "ribbon.R.2"]
    assert sum(row["curve_count"] for row in report["chains"].values()) == 24
    assert all(row["strands"] == ["unnamed"] for row in report["chains"].values())

    # Every chain has 5 active joints + 1 terminal leaf joint and passes VRM 1.0 VRMC_springBone validation.
    springs = []
    for cname, row in table.value.items():
        jnames = row["joints"]
        assert jnames == (*(f"spring.{cname}.{k:02}" for k in range(1, 6)), f"spring.{cname}.end")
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

    # Validation errors name the chain.
    for spec, message in (({"count": 0}, "ribbon: count"), ({"joints": 1}, "ribbon: a chain needs at least 2 joints")):
        with pytest.raises(ValueError, match=message):
            rig.cluster_chains(curves, skel, parent="Head", chains={"ribbon": spec})
    with pytest.raises(ValueError, match="symmetry_axis"):
        rig.cluster_chains(curves, skel, parent="Head", chains={"ribbon": {}}, symmetry_axis="w")


def test_cluster_chains_refuses_broken_curves_and_repeats_itself() -> None:
    skel = rig.append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    pts = np.array([[0.05, 1.0, 0.0], [0.05, 0.8, 0.0]], dtype=np.float32)
    for edge, message in (([0, 9], "out of|index"), ([0, 0], "self-loop")):
        broken = Geometry(
            point={"id": np.arange(2, dtype=np.uint64), "position": pts},
            edge={"point": np.array([edge], dtype=np.uint32)},
        )
        with pytest.raises((ValueError, IndexError), match=message):
            rig.cluster_chains(broken, skel, parent="root", chains={"a": {}})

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
    chains: dict[str, rig.ChainSpec] = {"many": {"count": 10, "joints": 4}}
    out1, rep1 = rig.cluster_chains(many_curves, skel, parent="root", chains=chains)
    out2, rep2 = rig.cluster_chains(many_curves, skel, parent="root", chains=chains)
    assert out1["chains"].value == out2["chains"].value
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


def test_spring_bones_step_ramps_its_numbers_and_exports_data() -> None:
    import kata  # noqa: PLC0415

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
    schemas = registered("pose_skeleton").spec["schemas"]
    assert set(schemas["Turn"]) == {"axis", "degrees"}
    assert schemas["Reach"]["pole"]["required"]
    assert "move" in schemas["Move"]


def test_twist_chain_proximal_handles_non_identity_rest_and_cross_parent_roll() -> None:
    base = rig.append_chains(
        chains=[[("shoulder", [0.0, 1.0, 0.0]), ("upper_arm", [0.15, 1.0, 0.0]), ("forearm", [0.45, 1.0, 0.0])]]
    )
    # Give shoulder and upper_arm non-identity rest rotations.
    rot = base.joint["rotation"].copy()
    rot[0] = [0.0, float(np.sin(np.deg2rad(15))), 0.0, float(np.cos(np.deg2rad(15)))]
    rot[1] = [0.0, 0.0, float(np.sin(np.deg2rad(-10))), float(np.cos(np.deg2rad(-10)))]
    rest = Skeleton(base.names, dict(base.joint) | {"rotation": rot})

    out = rig.twist_chain(rest, "upper_arm", "forearm", count=3, weights=[0.0, 0.5, 1.0], mode="proximal")
    skel = out["skeleton"]
    drivers = out["drivers"]
    assert isinstance(skel, Skeleton)
    assert isinstance(drivers, Data)
    assert "twist.upper_arm.swing" in skel.names
    assert drivers.value["twist.upper_arm.swing"]["aim"] == "PositiveX"
    assert all(0.0 <= float(d["weight"]) <= 1.0 for d in drivers.value.values())

    # Combined 50 deg swing around Z + 60 deg roll around bone X axis in local space.
    posed_swing = rig.pose_skeleton(skel, turns={"upper_arm": {"axis": [0, 0, 1], "degrees": 50}}, space="local")
    # Apply local roll on top by composing quaternion: swing * roll.
    q_swing = posed_swing.joint["rotation"][skel.names.index("upper_arm")]
    half = np.deg2rad(30.0)
    q_roll = np.array([np.sin(half), 0.0, 0.0, np.cos(half)], dtype=np.float64)
    # Quaternion multiply q_swing * q_roll (x, y, z, w).
    ax, ay, az, aw = q_swing
    bx, by, bz, bw = q_roll
    q_combo = np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )
    # Express combo as local axis-angle turn relative to rest upper_arm.
    r0 = skel.joint["rotation"][skel.names.index("upper_arm")]
    rx, ry, rz, rw = -r0[0], -r0[1], -r0[2], r0[3]
    dx, dy, dz, dw = (
        rw * q_combo[0] + rx * q_combo[3] + ry * q_combo[2] - rz * q_combo[1],
        rw * q_combo[1] - rx * q_combo[2] + ry * q_combo[3] + rz * q_combo[0],
        rw * q_combo[2] + rx * q_combo[1] - ry * q_combo[0] + rz * q_combo[3],
        rw * q_combo[3] - rx * q_combo[0] - ry * q_combo[1] - rz * q_combo[2],
    )
    vec = np.array([dx, dy, dz], dtype=np.float64)
    deg = float(np.rad2deg(2.0 * np.arctan2(np.linalg.norm(vec), dw)))
    posed = rig.pose_skeleton(
        skel,
        turns={"upper_arm": {"axis": (vec / np.linalg.norm(vec)).tolist(), "degrees": deg}},
        drivers=drivers,
        space="local",
    )
    worlds = np.asarray(native.world_matrices(packing.from_skeleton(posed)), dtype=np.float64)
    idx_arm = skel.names.index("upper_arm")
    idx_tw1 = skel.names.index("twist.upper_arm.01")
    idx_tw2 = skel.names.index("twist.upper_arm.02")
    idx_tw3 = skel.names.index("twist.upper_arm.03")
    # Weight 1.0 twist joint matches upper_arm world rotation; weight 0.5 sits halfway in roll.
    np.testing.assert_allclose(worlds[idx_tw3, :3, :3], worlds[idx_arm, :3, :3], atol=1e-4)
    # Angle between twist.01 (0% roll) and twist.02 (50% roll) is ~30 deg around the bone axis.
    rel_01_02 = worlds[idx_tw1, :3, :3].T @ worlds[idx_tw2, :3, :3]
    angle_01_02 = float(np.rad2deg(np.arccos(np.clip((np.trace(rel_01_02) - 1.0) / 2.0, -1.0, 1.0))))
    assert angle_01_02 == pytest.approx(30.0, abs=0.1)

    # Diagonal 24-deg thigh with 90-deg X-kick: weight=1.0 twist reconstructs full thigh delta (zero holonomy error).
    thigh_rest = rig.append_chains(
        chains=[[("hips", [0.0, 0.95, 0.0]), ("thigh", [0.10, 0.95, 0.0]), ("shin", [0.30, 0.50, 0.0])]]
    )
    tw_thigh = rig.twist_chain(thigh_rest, "thigh", "shin", count=3, weights=[0.0, 0.5, 1.0], mode="proximal")
    t_skel, t_drivers = tw_thigh["skeleton"], tw_thigh["drivers"]
    assert isinstance(t_skel, Skeleton)
    assert isinstance(t_drivers, Data)
    assert "twist.thigh.frame" in t_skel.names
    for turn in (
        {"axis": [1, 0, 0], "degrees": 90},
        {"axis": [0, 1, 0], "degrees": 90},
        {"axis": [1, 0.5, 0.3], "degrees": 80},
    ):
        t_posed = rig.pose_skeleton(t_skel, turns={"thigh": turn}, drivers=t_drivers, space="local")
        w_rest = rig.world_matrices(t_skel)
        w_pose = rig.world_matrices(t_posed)
        idx_thigh, idx_tw = t_skel.names.index("thigh"), t_skel.names.index("twist.thigh.03")
        d_thigh = w_pose[idx_thigh, :3, :3] @ w_rest[idx_thigh, :3, :3].T
        d_tw3 = w_pose[idx_tw, :3, :3] @ w_rest[idx_tw, :3, :3].T
        np.testing.assert_allclose(d_tw3, d_thigh, atol=1e-4)


def _skirt_mesh(*, sectors: int = 24, rings: int = 6, slit_gap_m: float = 0.0) -> Geometry:
    """Flared polygon skirt from y=1.0 (r=0.14) down to y=0.55 (r=0.26), optionally with a front slit."""
    open_slit = slit_gap_m > 0.0
    slit_rad = slit_gap_m / 0.14 if open_slit else 0.0
    cols = sectors + (1 if open_slit else 0)
    pts: list[list[float]] = []
    for r in range(rings + 1):
        v = r / rings
        y = 1.0 - 0.45 * v
        rad = 0.14 + 0.12 * v
        for s in range(cols):
            if open_slit:
                theta = 0.5 * slit_rad + (2.0 * np.pi - slit_rad) * (s / sectors)
            else:
                theta = 2.0 * np.pi * (s / sectors)
            pts.append([float(rad * np.sin(theta)), float(y), float(rad * np.cos(theta))])
    quads: list[list[int]] = []
    for r in range(rings):
        for s in range(sectors):
            sn = s + 1 if open_slit else (s + 1) % sectors
            a, b = r * cols + s, r * cols + sn
            c, d = (r + 1) * cols + sn, (r + 1) * cols + s
            quads.append([a, d, c, b])
    waist_mask = np.zeros(len(pts), dtype=bool)
    waist_mask[:cols] = True
    return Geometry.polygons(pts, quads, 4).replace(point={"region/waist": waist_mask})


def test_sheet_chains_closed_and_slit_skirt_symmetry_frames_and_validation() -> None:
    base = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("pelvis", [0.0, 1.0, 0.0])]])

    # 1. Closed flared skirt with auto-detected waist boundary loop and exact X=0 symmetry.
    closed = _skirt_mesh(sectors=24, rings=6, slit_gap_m=0.0)
    out, rep = rig.sheet_chains(closed, base, parent="pelvis", chains=8, bones_per_chain=4, prefix="spring.skirt")
    skel, table = out["skeleton"], out["chains"]
    assert isinstance(skel, Skeleton)
    assert isinstance(table, Data)
    assert rep["chain_count"] == 8
    assert rep["symmetric"] is True
    assert list(table.value) == ["L.1", "L.2", "L.3", "L.4", "R.1", "R.2", "R.3", "R.4"]

    worlds = rig.world_matrices(skel)
    for key, row in table.value.items():
        joints = row["joints"]
        assert len(joints) == 5, f"{key}: 4 active bones + 1 end leaf"
        assert row["parent"] == "pelvis"
        for child_j in joints[1:]:
            c_idx = skel.names.index(child_j)
            lt = skel.joint["translation"][c_idx]
            # Local +Y points strictly down the drape direction.
            assert abs(float(lt[0])) < 1e-4
            assert float(lt[1]) > 0.05
            assert abs(float(lt[2])) < 1e-4
    for k in range(1, 5):
        for suffix in ("01", "02", "03", "04", "end"):
            wl = worlds[skel.names.index(f"spring.skirt.L.{k}.{suffix}"), :3, 3]
            wr = worlds[skel.names.index(f"spring.skirt.R.{k}.{suffix}"), :3, 3]
            np.testing.assert_allclose([-wl[0], wl[1], wl[2]], wr, atol=1e-5)

    # 2. Slit skirt (2 mm front slit) with explicit region selector and auto root loop never bridges across slit.
    slit = _skirt_mesh(sectors=24, rings=6, slit_gap_m=0.002)
    slit_out, slit_rep = rig.sheet_chains(
        slit, base, parent="pelvis", chains=6, bones_per_chain=3, root_loop="waist", prefix="spring.cheongsam"
    )
    slit_skel, slit_table = slit_out["skeleton"], slit_out["chains"]
    assert isinstance(slit_skel, Skeleton)
    assert isinstance(slit_table, Data)
    assert slit_rep["symmetric"] is True
    slit_worlds = rig.world_matrices(slit_skel)
    for row in slit_table.value.values():
        sign = 1.0 if row["side"] == "L" else -1.0
        for jname in row["joints"]:
            x = float(slit_worlds[slit_skel.names.index(jname), 0, 3])
            assert sign * x > 0.02, f"{jname} drifted into front slit: x={x}"

    # 3. Unmirrored mode and negative input validation.
    unmirrored, unmirrored_rep = rig.sheet_chains(
        closed, base, parent="pelvis", chains=3, bones_per_chain=2, mirror=False
    )
    assert unmirrored_rep["chain_count"] == 3
    assert isinstance(unmirrored["chains"], Data)
    assert list(unmirrored["chains"].value) == ["1", "2", "3"]

    for kwargs in (
        {"chains": True},
        {"chains": 0},
        {"bones_per_chain": False},
        {"bones_per_chain": 0},
        {"start": float("nan")},
        {"start": 1.0},
        {"symmetry_axis": "w"},
        {"root_loop": "nonexistent"},
    ):
        with pytest.raises((ValueError, TypeError)):
            rig.sheet_chains(closed, base, parent="pelvis", **kwargs)

    faceless = Geometry.polygons([[0.0, 1.0, 0.0], [0.0, 0.5, 0.0]], [])
    with pytest.raises(ValueError, match="polygon mesh with faces"):
        rig.sheet_chains(faceless, base, parent="pelvis")


def _double_side_slit_skirt(*, sectors: int = 24, rings: int = 6, slit_gap_m: float = 0.004) -> Geometry:
    """Two symmetric front/back skirt panels separated by side slits at X = ±r."""
    half = sectors // 2
    slit_rad = slit_gap_m / 0.14
    pts: list[list[float]] = []
    quads: list[list[int]] = []
    for start_ang, end_ang in (
        (-0.5 * np.pi + 0.5 * slit_rad, 0.5 * np.pi - 0.5 * slit_rad),
        (0.5 * np.pi + 0.5 * slit_rad, 1.5 * np.pi - 0.5 * slit_rad),
    ):
        base = len(pts)
        cols = half + 1
        for r in range(rings + 1):
            v = r / rings
            y = 1.0 - 0.45 * v
            rad = 0.14 + 0.12 * v
            for s in range(cols):
                theta = start_ang + (end_ang - start_ang) * (s / half)
                pts.append([float(rad * np.sin(theta)), float(y), float(rad * np.cos(theta))])
        for r in range(rings):
            for s in range(half):
                a, b = base + r * cols + s, base + r * cols + s + 1
                c, d = base + (r + 1) * cols + s + 1, base + (r + 1) * cols + s
                quads.append([a, d, c, b])
    return Geometry.polygons(pts, quads, 4)


def _thickened_skirt(*, sectors: int = 24, rings: int = 6, thickness_m: float = 0.003, connect_hem: bool) -> Geometry:
    """Flared skirt (r=0.14..0.26) with a 3 mm inner lining, either joined at hem or disconnected."""
    pts: list[list[float]] = []
    quads: list[list[int]] = []
    for r in range(rings + 1):
        v = r / rings
        y = 1.0 - 0.45 * v
        rad = 0.14 + 0.12 * v
        for s in range(sectors):
            theta = 2.0 * np.pi * (s / sectors)
            pts.append([float(rad * np.sin(theta)), float(y), float(rad * np.cos(theta))])
    inner = len(pts)
    for r in range(rings + 1):
        v = r / rings
        y = 1.0 - 0.45 * v
        rad = 0.14 + 0.12 * v - thickness_m
        for s in range(sectors):
            theta = 2.0 * np.pi * (s / sectors)
            pts.append([float(rad * np.sin(theta)), float(y), float(rad * np.cos(theta))])
    for r in range(rings):
        for s in range(sectors):
            sn = (s + 1) % sectors
            a, b = r * sectors + s, r * sectors + sn
            c, d = (r + 1) * sectors + sn, (r + 1) * sectors + s
            quads.append([a, d, c, b])
            ia, ib = inner + r * sectors + s, inner + r * sectors + sn
            ic, id_ = inner + (r + 1) * sectors + sn, inner + (r + 1) * sectors + s
            quads.append([ia, ib, ic, id_])
    if connect_hem:
        for s in range(sectors):
            sn = (s + 1) % sectors
            oa, ob = rings * sectors + s, rings * sectors + sn
            ia, ib = inner + rings * sectors + s, inner + rings * sectors + sn
            quads.append([oa, ia, ib, ob])
    return Geometry.polygons(pts, quads, 4)


def _assert_exact_lr_mirror(skel: Skeleton, table: Data) -> None:
    worlds = rig.world_matrices(skel)
    l_rows = [row for row in table.value.values() if row["side"] == "L"]
    r_rows = [row for row in table.value.values() if row["side"] == "R"]
    assert len(l_rows) == len(r_rows)
    assert len(l_rows) > 0
    for l_row, r_row in zip(l_rows, r_rows, strict=True):
        for lj, rj in zip(l_row["joints"], r_row["joints"], strict=True):
            wl = worlds[skel.names.index(lj), :3, 3]
            wr = worlds[skel.names.index(rj), :3, 3]
            np.testing.assert_allclose([-wl[0], wl[1], wl[2]], wr, atol=1e-6)


def test_sheet_chains_open_arc_symmetry_and_face_region_root_loop() -> None:
    base = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("pelvis", [0.0, 1.0, 0.0])]])

    # Open-arc bilateral symmetry on 24s/8c front-slit, 20s/6c front-slit, and 24s/8c double-side-slit.
    for mesh_case, n_chains in (
        (_skirt_mesh(sectors=24, rings=6, slit_gap_m=0.002), 8),
        (_skirt_mesh(sectors=20, rings=6, slit_gap_m=0.002), 6),
        (_double_side_slit_skirt(sectors=24, rings=6, slit_gap_m=0.004), 8),
    ):
        out, rep = rig.sheet_chains(mesh_case, base, parent="pelvis", chains=n_chains, bones_per_chain=3, mirror=True)
        assert rep["symmetric"] is True
        assert rep["warnings"] == []
        assert isinstance(out["skeleton"], Skeleton)
        assert isinstance(out["chains"], Data)
        _assert_exact_lr_mirror(out["skeleton"], out["chains"])

    # Face region root_loop="waist_face" extracts frontier loop without crashing.
    skirt16 = _skirt_mesh(sectors=16, rings=4, slit_gap_m=0.0)
    waist_face_mask = np.zeros(len(skirt16.face["size"]), dtype=bool)
    waist_face_mask[:16] = True
    skirt16 = skirt16.replace(face={"region/waist_face": waist_face_mask})
    wf_out, wf_rep = rig.sheet_chains(
        skirt16, base, parent="pelvis", chains=4, bones_per_chain=3, root_loop="waist_face"
    )
    wf_skel, wf_table = wf_out["skeleton"], wf_out["chains"]
    assert isinstance(wf_skel, Skeleton)
    assert isinstance(wf_table, Data)
    assert wf_rep["symmetric"] is True
    assert wf_rep["root_vertex_count"] == 16
    wf_worlds = rig.world_matrices(wf_skel)
    for row in wf_table.value.values():
        ys = [float(wf_worlds[wf_skel.names.index(j), 1, 3]) for j in row["joints"]]
        assert ys[0] == pytest.approx(0.8875, abs=0.02)
        assert ys[-1] == pytest.approx(0.55, abs=0.02)
        assert all(ys[i] > ys[i + 1] + 0.05 for i in range(len(ys) - 1))


def test_sheet_chains_thickened_skirts_off_axis_panel_and_asymmetry_warning() -> None:
    base = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("pelvis", [0.0, 1.0, 0.0])]])

    # Thickened 3 mm skirts (both connect_hem=True and connect_hem=False) stay single-pass on outer shell.
    for connect_hem in (True, False):
        thick = _thickened_skirt(sectors=24, rings=6, thickness_m=0.003, connect_hem=connect_hem)
        th_out, th_rep = rig.sheet_chains(thick, base, parent="pelvis", chains=8, bones_per_chain=4, mirror=True)
        th_skel, th_table = th_out["skeleton"], th_out["chains"]
        assert isinstance(th_skel, Skeleton)
        assert isinstance(th_table, Data)
        assert th_rep["symmetric"] is True
        _assert_exact_lr_mirror(th_skel, th_table)
        th_worlds = rig.world_matrices(th_skel)
        min_z_out_dot = float("inf")
        for row in th_table.value.values():
            assert row["length_m"] == pytest.approx(0.466, abs=0.03)
            end_y = float(th_worlds[th_skel.names.index(row["joints"][-1]), 1, 3])
            assert end_y == pytest.approx(0.55, abs=0.02)
            for jname in row["joints"][:-1]:
                w = th_worlds[th_skel.names.index(jname)]
                rad = np.array([w[0, 3], 0.0, w[2, 3]], dtype=np.float64)
                rad /= np.linalg.norm(rad)
                z_axis = w[:3, 2].astype(np.float64)
                min_z_out_dot = min(min_z_out_dot, float(np.dot(z_axis, rad)))
        assert min_z_out_dot > 0.5

    # Off-axis single panel with root_loop=None succeeds cleanly.
    nx, ny = 3, 4
    panel_pts = [[0.05 + 0.30 * (c / nx), 1.0 - 0.45 * (r / ny), 0.10] for r in range(ny + 1) for c in range(nx + 1)]
    panel_quads = [
        [r * (nx + 1) + c, (r + 1) * (nx + 1) + c, (r + 1) * (nx + 1) + c + 1, r * (nx + 1) + c + 1]
        for r in range(ny)
        for c in range(nx)
    ]
    panel = Geometry.polygons(panel_pts, panel_quads, 4)
    p_out, p_rep = rig.sheet_chains(panel, base, parent="pelvis", chains=4, bones_per_chain=3, mirror=False)
    assert p_rep["chain_count"] == 4
    assert p_rep["warnings"] == []
    assert isinstance(p_out["chains"], Data)
    for row in p_out["chains"].value.values():
        assert row["length_m"] == pytest.approx(0.45, abs=0.03)

    # Asymmetric input with mirror=True emits a clear warning when symmetric is False.
    skirt16 = _skirt_mesh(sectors=16, rings=4, slit_gap_m=0.0)
    shifted_pts = skirt16.point["position"].copy()
    shifted_pts[:, 0] += 0.05
    asym = skirt16.replace(point={"position": shifted_pts})
    _, asym_rep = rig.sheet_chains(asym, base, parent="pelvis", chains=4, bones_per_chain=3, mirror=True)
    assert asym_rep["symmetric"] is False
    assert any("asymmetric" in w.lower() for w in asym_rep["warnings"])


def _thickened_slit_skirt(
    *,
    sectors: int = 24,
    rings: int = 6,
    slit_gap_m: float = 0.004,
    thickness_m: float = 0.003,
    bridge_slit_rim: bool,
) -> Geometry:
    """Open-slit flared skirt with inner lining joined at the hem, with or without vertical slit rims."""
    slit_rad = slit_gap_m / 0.14
    cols = sectors + 1
    pts: list[list[float]] = []
    quads: list[list[int]] = []
    for r in range(rings + 1):
        v = r / rings
        y = 1.0 - 0.45 * v
        rad = 0.14 + 0.12 * v
        for s in range(cols):
            theta = 0.5 * slit_rad + (2.0 * np.pi - slit_rad) * (s / sectors)
            pts.append([float(rad * np.sin(theta)), float(y), float(rad * np.cos(theta))])
    inner = len(pts)
    for r in range(rings + 1):
        v = r / rings
        y = 1.0 - 0.45 * v
        rad = 0.14 + 0.12 * v - thickness_m
        for s in range(cols):
            theta = 0.5 * slit_rad + (2.0 * np.pi - slit_rad) * (s / sectors)
            pts.append([float(rad * np.sin(theta)), float(y), float(rad * np.cos(theta))])
    for r in range(rings):
        for s in range(sectors):
            a, b = r * cols + s, r * cols + s + 1
            c, d = (r + 1) * cols + s + 1, (r + 1) * cols + s
            quads.append([a, d, c, b])
            ia, ib = inner + r * cols + s, inner + r * cols + s + 1
            ic, id_ = inner + (r + 1) * cols + s + 1, inner + (r + 1) * cols + s
            quads.append([ia, ib, ic, id_])
    # Hem bridge connecting outer hem to inner hem.
    for s in range(sectors):
        oa, ob = rings * cols + s, rings * cols + s + 1
        ia, ib = inner + rings * cols + s, inner + rings * cols + s + 1
        quads.append([oa, ia, ib, ob])
    if bridge_slit_rim:
        for r in range(rings):
            # Left slit rim (s = 0) and right slit rim (s = sectors).
            quads.append([r * cols, inner + r * cols, inner + (r + 1) * cols, (r + 1) * cols])
            quads.append(
                [
                    r * cols + sectors,
                    (r + 1) * cols + sectors,
                    inner + (r + 1) * cols + sectors,
                    inner + r * cols + sectors,
                ]
            )
    return Geometry.polygons(pts, quads, 4)


def _thickened_flat_cape(
    *, nx: int = 6, ny: int = 4, thickness_m: float = 0.003, bridge_side_rim: bool = False
) -> Geometry:
    """Flat back cape at z=-0.15 with inner lining at z=-0.15+thickness_m joined at the bottom hem."""
    cols = nx + 1
    pts: list[list[float]] = []
    quads: list[list[int]] = []
    for r in range(ny + 1):
        y = 1.0 - 0.45 * (r / ny)
        for c in range(cols):
            x = -0.20 + 0.40 * (c / nx)
            pts.append([x, y, -0.15])
    inner = len(pts)
    for r in range(ny + 1):
        y = 1.0 - 0.45 * (r / ny)
        for c in range(cols):
            x = -0.20 + 0.40 * (c / nx)
            pts.append([x, y, -0.15 + thickness_m])
    for r in range(ny):
        for c in range(nx):
            # Outer cape faces -Z; inner lining faces +Z.
            a, b = r * cols + c, r * cols + c + 1
            c_, d = (r + 1) * cols + c + 1, (r + 1) * cols + c
            quads.append([a, b, c_, d])
            ia, ib = inner + r * cols + c, inner + r * cols + c + 1
            ic, id_ = inner + (r + 1) * cols + c + 1, inner + (r + 1) * cols + c
            quads.append([ia, id_, ic, ib])
    for c in range(nx):
        oa, ob = ny * cols + c, ny * cols + c + 1
        ia, ib = inner + ny * cols + c, inner + ny * cols + c + 1
        quads.append([oa, ob, ib, ia])
    if bridge_side_rim:
        for r in range(ny):
            quads.append([r * cols, (r + 1) * cols, inner + (r + 1) * cols, inner + r * cols])
            quads.append([r * cols + nx, inner + r * cols + nx, inner + (r + 1) * cols + nx, (r + 1) * cols + nx])
    return Geometry.polygons(pts, quads, 4)


def test_sheet_chains_hem_connected_thickened_slit_and_cape() -> None:
    base = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("pelvis", [0.0, 1.0, 0.0])]])

    # 1. Hem-connected thickened open-slit skirts (both no-rim and with-rim) stay single-pass on outer shell.
    for bridge_slit_rim in (False, True):
        mesh = _thickened_slit_skirt(
            sectors=24, rings=6, slit_gap_m=0.004, thickness_m=0.003, bridge_slit_rim=bridge_slit_rim
        )
        out, rep = rig.sheet_chains(mesh, base, parent="pelvis", chains=8, bones_per_chain=4, mirror=True)
        skel, table = out["skeleton"], out["chains"]
        assert isinstance(skel, Skeleton)
        assert isinstance(table, Data)
        assert rep["symmetric"] is True
        assert rep["warnings"] == []
        _assert_exact_lr_mirror(skel, table)
        worlds = rig.world_matrices(skel)
        min_z_out = float("inf")
        for row in table.value.values():
            assert row["length_m"] == pytest.approx(0.464, abs=0.015)
            ys = [float(worlds[skel.names.index(j), 1, 3]) for j in row["joints"]]
            assert ys[0] == pytest.approx(1.0, abs=1e-3)
            assert ys[-1] == pytest.approx(0.55, abs=0.015)
            for jname in row["joints"][:-1]:
                w = worlds[skel.names.index(jname)]
                rad = np.array([w[0, 3], 0.0, w[2, 3]], dtype=np.float64)
                rad /= np.linalg.norm(rad)
                min_z_out = min(min_z_out, float(np.dot(w[:3, 2], rad)))
        assert min_z_out > 0.96

    # 2. Hem-connected thickened flat capes (with and without side rims) terminate at the bottom hem.
    for bridge_side_rim in (False, True):
        cape = _thickened_flat_cape(nx=6, ny=4, thickness_m=0.003, bridge_side_rim=bridge_side_rim)
        out, rep = rig.sheet_chains(cape, base, parent="pelvis", chains=4, bones_per_chain=3, mirror=True)
        skel, table = out["skeleton"], out["chains"]
        assert isinstance(skel, Skeleton)
        assert isinstance(table, Data)
        assert rep["symmetric"] is True
        _assert_exact_lr_mirror(skel, table)
        worlds = rig.world_matrices(skel)
        for row in table.value.values():
            assert row["length_m"] == pytest.approx(0.45, abs=0.02)
            ys = [float(worlds[skel.names.index(j), 1, 3]) for j in row["joints"]]
            assert ys[0] == pytest.approx(1.0, abs=1e-3)
            assert ys[-1] == pytest.approx(0.55, abs=0.015)
            for jname in row["joints"][:-1]:
                assert float(worlds[skel.names.index(jname), 2, 2]) < -0.95


def test_sheet_chains_single_cape_aprons_and_canonical_panel_order() -> None:
    base = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("pelvis", [0.0, 1.0, 0.0])]])

    # 1. Single-layer back cape and unlined front+back flat aprons are not misclassified as lining.
    nx, ny = 4, 4
    cols = nx + 1
    back_pts = [[-0.20 + 0.40 * (c / nx), 1.0 - 0.45 * (r / ny), -0.15] for r in range(ny + 1) for c in range(cols)]
    back_quads = [
        [r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c]
        for r in range(ny)
        for c in range(nx)
    ]
    single_cape = Geometry.polygons(back_pts, back_quads, 4)
    sc_out, sc_rep = rig.sheet_chains(single_cape, base, parent="pelvis", chains=4, bones_per_chain=3, mirror=True)
    assert sc_rep["symmetric"] is True
    assert isinstance(sc_out["chains"], Data)
    assert len(sc_out["chains"].value) == 4

    front_pts = [[-0.20 + 0.40 * (c / nx), 1.0 - 0.45 * (r / ny), 0.15] for r in range(ny + 1) for c in range(cols)]
    off = len(back_pts)
    front_quads = [
        [off + r * cols + c, off + (r + 1) * cols + c, off + (r + 1) * cols + c + 1, off + r * cols + c + 1]
        for r in range(ny)
        for c in range(nx)
    ]
    aprons = Geometry.polygons(back_pts + front_pts, back_quads + front_quads, 4)
    ap_out, ap_rep = rig.sheet_chains(aprons, base, parent="pelvis", chains=4, bones_per_chain=3, mirror=True)
    assert ap_rep["symmetric"] is True
    ap_skel, ap_table = ap_out["skeleton"], ap_out["chains"]
    assert isinstance(ap_skel, Skeleton)
    assert isinstance(ap_table, Data)
    ap_worlds = rig.world_matrices(ap_skel)
    z_roots = [float(ap_worlds[ap_skel.names.index(r["joints"][0]), 2, 3]) for r in ap_table.value.values()]
    assert any(z > 0.1 for z in z_roots)
    assert any(z < -0.1 for z in z_roots)

    # 2. Multi-panel chain naming and coordinates are invariant under vertex and face row reversal.
    dbl = _double_side_slit_skirt(sectors=24, rings=6, slit_gap_m=0.004)
    pos = np.asarray(dbl.point["position"])
    n_pts = len(pos)
    rev_pos = pos[::-1].copy()
    corners = np.asarray(dbl.corner["point"], dtype=np.int64).reshape(-1, 4)
    rev_quads = (n_pts - 1 - corners[::-1]).tolist()
    dbl_rev = Geometry.polygons(rev_pos, rev_quads, 4)
    out_orig, _ = rig.sheet_chains(dbl, base, parent="pelvis", chains=8, bones_per_chain=3, mirror=True)
    out_rev, _ = rig.sheet_chains(dbl_rev, base, parent="pelvis", chains=8, bones_per_chain=3, mirror=True)
    sk_a, tb_a = out_orig["skeleton"], out_orig["chains"]
    sk_b, tb_b = out_rev["skeleton"], out_rev["chains"]
    assert isinstance(sk_a, Skeleton)
    assert isinstance(sk_b, Skeleton)
    assert isinstance(tb_a, Data)
    assert isinstance(tb_b, Data)
    assert list(tb_a.value) == list(tb_b.value)
    wa, wb = rig.world_matrices(sk_a), rig.world_matrices(sk_b)
    for key in tb_a.value:
        assert tb_a.value[key]["joints"] == tb_b.value[key]["joints"]
        for jname in tb_a.value[key]["joints"]:
            np.testing.assert_allclose(wa[sk_a.names.index(jname)], wb[sk_b.names.index(jname)], atol=1e-6)


def test_sheet_chains_face_region_mid_ring_and_single_panel() -> None:
    base = rig.append_chains(chains=[[("root", [0.0, 0.0, 0.0]), ("pelvis", [0.0, 1.0, 0.0])]])

    # 1. Mid-skirt face ring (ring 2 of 6-ring skirt) keeps only distal frontier and stays symmetric with L=+X, R=-X.
    skirt16_6 = _skirt_mesh(sectors=16, rings=6, slit_gap_m=0.0)
    mid_ring_mask = np.zeros(len(skirt16_6.face["size"]), dtype=bool)
    mid_ring_mask[2 * 16 : 3 * 16] = True
    skirt16_6 = skirt16_6.replace(face={"region/mid_ring": mid_ring_mask})
    mr_out, mr_rep = rig.sheet_chains(
        skirt16_6, base, parent="pelvis", chains=4, bones_per_chain=3, root_loop="mid_ring", mirror=True
    )
    mr_skel, mr_table = mr_out["skeleton"], mr_out["chains"]
    assert isinstance(mr_skel, Skeleton)
    assert isinstance(mr_table, Data)
    assert mr_rep["symmetric"] is True
    assert mr_rep["root_vertex_count"] == 16
    _assert_exact_lr_mirror(mr_skel, mr_table)
    mr_worlds = rig.world_matrices(mr_skel)
    for row in mr_table.value.values():
        sign = 1.0 if row["side"] == "L" else -1.0
        ys = [float(mr_worlds[mr_skel.names.index(j), 1, 3]) for j in row["joints"]]
        assert ys[0] == pytest.approx(0.775, abs=0.01)
        assert ys[-1] == pytest.approx(0.55, abs=0.01)
        assert all(ys[i] > ys[i + 1] + 0.04 for i in range(len(ys) - 1))
        for jname in row["joints"]:
            assert sign * float(mr_worlds[mr_skel.names.index(jname), 0, 3]) > 0.05

    # 2. Full single-panel face selection starts at top waist y=1.0 and drapes downward to y=0.55.
    panels = _double_side_slit_skirt(sectors=16, rings=4, slit_gap_m=0.004)
    n_panel_faces = (16 // 2) * 4
    front_mask = np.zeros(len(panels.face["size"]), dtype=bool)
    front_mask[:n_panel_faces] = True
    panels = panels.replace(face={"region/front_panel": front_mask})
    fp_out, fp_rep = rig.sheet_chains(
        panels, base, parent="pelvis", chains=4, bones_per_chain=3, root_loop="front_panel", mirror=True
    )
    fp_skel, fp_table = fp_out["skeleton"], fp_out["chains"]
    assert isinstance(fp_skel, Skeleton)
    assert isinstance(fp_table, Data)
    assert fp_rep["symmetric"] is True
    _assert_exact_lr_mirror(fp_skel, fp_table)
    fp_worlds = rig.world_matrices(fp_skel)
    for row in fp_table.value.values():
        ys = [float(fp_worlds[fp_skel.names.index(j), 1, 3]) for j in row["joints"]]
        assert ys[0] == pytest.approx(1.0, abs=1e-3)
        assert ys[-1] == pytest.approx(0.55, abs=0.015)
        assert all(ys[i] > ys[i + 1] + 0.08 for i in range(len(ys) - 1))
        for jname in row["joints"]:
            assert float(fp_worlds[fp_skel.names.index(jname), 2, 3]) > 0.0


def test_fit_colliders_max_shrink_ratio_and_per_chain_offenders() -> None:
    ball_pts = [[0.1 * a, 0.1 + 0.1 * b, 0.1 * c] for a, b, c in np.vstack([np.eye(3), -np.eye(3)]).tolist()]
    body = Geometry.polygons(ball_pts, [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]])
    skel = rig.append_chains(
        chains=[
            [("head", [0.0, 0.1, 0.0]), ("safe.01", [0.15, 0.1, 0.0]), ("safe.end", [0.15, 0.0, 0.0])],
            [("stray.01", [0.02, 0.2, 0.0]), ("stray.end", [0.02, 0.1, 0.0])],
        ]
    )
    chains = {"safe": ["safe.01", "safe.end"], "stray": ["stray.01", "stray.end"]}
    everywhere = {"head": list(range(6))}

    # With max_shrink_ratio=0.25, stray chain cannot shrink shared head_col by more than 25% and is reported.
    full, _ = rig.fit_colliders(body, skel, joints=everywhere, kind="sphere", margin_m=0.005)
    orig_r = float(full.value["colliders"]["head_col"]["shape"]["radius"])
    capped, rep = rig.fit_colliders(
        body, skel, joints=everywhere, kind="sphere", margin_m=0.005, clear=chains, max_shrink_ratio=0.25
    )
    new_r = float(capped.value["colliders"]["head_col"]["shape"]["radius"])
    assert new_r == pytest.approx(orig_r * 0.75, abs=1e-6)
    assert "head_col" in rep["clear_offenders"]
    offender = rep["clear_offenders"]["head_col"][0]
    assert offender["chain"] == "stray"
    assert offender["joint"] == "stray.end"
    assert offender["clamped"] is True
    assert any("max_shrink_ratio" in w and "stray" in w for w in rep["warnings"])

    # Invalid max_shrink_ratio (bool, NaN, out of [0, 1]) rejected.
    for bad in (True, float("nan"), -0.1, 1.5):
        with pytest.raises((ValueError, TypeError)):
            rig.fit_colliders(body, skel, joints=everywhere, kind="sphere", max_shrink_ratio=bad)


def _cape(columns: int, rows: int, x: float = 0.0) -> Geometry:
    across, down = np.linspace(-0.2, 0.2, columns), np.linspace(0, 0.8, rows)
    rails = [[[x + float(a), 1.4 - float(d), -0.1 - 0.05 * float(d)] for a in across] for d in down]
    cape: Geometry = surface.subd_cage(rails)
    return cape


@pytest.mark.parametrize("chains", range(1, 11))
@pytest.mark.parametrize("x", [0.0, 0.25])
def test_every_chain_of_a_cape_reaches_the_hem_and_has_its_pair(chains: int, x: float) -> None:
    bones = rig.append_chains(chains=[[("chest", [x, 1.3, 0]), ("neck", [x, 1.45, 0])]])
    _, report = rig.sheet_chains(_cape(9, 9, x), bones, parent="chest", chains=chains, bones_per_chain=3)
    assert len(report["chains"]) == chains
    assert all(row["length_m"] > 0.79 for row in report["chains"].values())
    assert report["symmetric"]


def test_locks_are_left_and_right_of_their_parent_wherever_it_stands() -> None:
    head = rig.append_chains(chains=[[("head", [0.25, 1, 0])]])
    locks = {name: {"points": [[x, 1.1, 0], [x, 0.8, 0]], "width": 0.02} for name, x in (("a", 0.35), ("b", 0.15))}
    out, report = rig.cluster_chains(
        hair.hair_guides(guides=locks), head, parent="head", chains={"bun": {"strands": "*", "count": 2}}
    )
    assert sorted(report["chains"]) == ["bun.L", "bun.R"]
    skeleton = out["skeleton"]
    assert isinstance(skeleton, Skeleton)
    places = rig.world_matrices(skeleton)[:, 0, 3]
    for side, x in (("L", 0.35), ("R", 0.15)):
        assert places[skeleton.names.index(f"spring.hair.bun.{side}.01")] == pytest.approx(x, abs=1e-5)


def test_a_turn_is_written_the_same_under_transforms() -> None:
    arm = rig.append_chains(chains=[[("root", [0, 0, 0]), ("arm", [1, 0, 0]), ("hand", [2, 0, 0])]])
    a = rig.pose_skeleton(arm, turns={"arm": {"z": 90}})
    b = rig.pose_skeleton(arm, transforms={"arm": {"rotation": {"z": 90}}})
    np.testing.assert_allclose(rig.world_matrices(a), rig.world_matrices(b), atol=1e-6)


def test_skirt_chains_go_along_with_the_thigh_in_front_and_not_behind() -> None:
    hips = rig.append_chains(chains=[[("pelvis", [0, 1, 0])]])
    legs = [[(f"thigh.{s}", [x, 0.95, 0]), (f"shin.{s}", [x, 0.5, 0])] for s, x in (("L", 0.08), ("R", -0.08))]
    hips = rig.append_chains(hips, parent="pelvis", chains=legs)
    around = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rows = [
        [[r * np.sin(a), y, r * np.cos(a)] for a in around]
        for y, r in zip((1.0, 0.9, 0.8, 0.7), (0.15, 0.18, 0.21, 0.24), strict=True)
    ]
    skirt = surface.subd_cage(rows, closed=True)
    out, _ = rig.sheet_chains(skirt, hips, parent="pelvis", chains=8, bones_per_chain=3, follow=["thigh.L", "thigh.R"])
    plain, _ = rig.sheet_chains(skirt, hips, parent="pelvis", chains=8, bones_per_chain=3)
    skeleton, before = out["skeleton"], plain["skeleton"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(before, Skeleton)
    for name in before.names:
        here, there = (rig.world_matrices(s)[s.names.index(name)] for s in (skeleton, before))
        np.testing.assert_allclose(here, there, atol=1e-5, err_msg=name)
    rest = rig.world_matrices(skeleton)[:, :3, 3]
    ends = {name: k for k, name in enumerate(skeleton.names) if name.endswith(".end") and ".L." in name}
    front, back = (pick(ends, key=lambda name: rest[ends[name], 2]) for pick in (max, min))
    driver, report = rig.follow_driver(skeleton, chains=out["chains"], limbs=["thigh.L"])
    assert len(report["chains"]) == 4

    def far(turns: dict[str, rig.Turn | rig.EulerTurn]) -> dict[str, float]:
        helpers, _ = rig.eval_pose_driver(skeleton, driver, turns=turns)
        posed = rig.world_matrices(rig.pose_skeleton(skeleton, pose=helpers))[:, :3, 3]
        return {name: float(np.linalg.norm(posed[k] - rest[k])) for name, k in ends.items()}

    still, up, behind = far({}), far({"thigh.L": {"x": -90}}), far({"thigh.L": {"x": 45}})
    assert max(still.values()) < 1e-4
    assert up[front] > 0.25
    assert up[back] < 0.06
    assert behind[back] > behind[front]
