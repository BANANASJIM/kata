"""`rig.body` makes the bodies in `library/` move, and each of its steps can be changed."""

from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
import rig_demo
from kata.algorithms import rig, skin, surface
from kata.core import selection

LIBRARY = Path(__file__).parents[2] / "library"
Turns = dict[str, dict[str, float]]
UP: Turns = {"clavicle.L": {"z": 28}, "upper_arm.L": {"z": 101}}


@cache
def rigged(body: str) -> kata.Character:
    library = kata.Library(LIBRARY)
    return kata.Character(library).use(library.get(body), id="body").use(library.get("rig.body"), id="rig")


def shape(c: kata.Character, slot: str = "body/skin") -> kata.Geometry:
    found = c[slot]
    assert isinstance(found, kata.Geometry)
    return found


def joint(c: kata.Character, name: str) -> np.ndarray:
    found = c["skeleton"]
    assert isinstance(found, kata.Skeleton)
    return np.asarray(rig.world_matrices(found)[found.names.index(name), :3, 3])


def points(c: kata.Character, turns: Turns, *, mirror: bool = False) -> np.ndarray:
    found = kata.posed(c, turns=turns, mirror=mirror)["body/skin"]
    assert isinstance(found, kata.Geometry)
    return np.asarray(found.point["position"], float)


@pytest.mark.parametrize("body", ["body.start", "body.start_zhuang", "body.start_feixiao"])
def test_every_joint_lies_inside_the_limb_it_moves(body: str) -> None:
    c = rigged(body)
    found, skeleton = shape(c), c["skeleton"]
    assert isinstance(skeleton, kata.Skeleton)
    names = [name for name in skeleton.names if name != "head"]  # the body ends at the neck
    places = np.array([joint(c, name) for name in names], np.float32)
    out = skin.closest_points(found, places)["signed_distance"]
    assert [name for name, distance in zip(names, out, strict=True) if distance > 0] == []
    weights, at = found.point["skin_weight"], found.point["skin_joint"]
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-5)
    hand = np.array(["hand.L" in name or "finger.L" in name for name in found.whole["joints"]])
    share = (weights * hand[at]).sum(1)
    wrist = joint(c, "hand.L")
    along = (
        (found.point["position"] - wrist)
        @ (wrist - joint(c, "forearm.L"))
        / np.linalg.norm(wrist - joint(c, "forearm.L"))
    )
    left = found.point["position"][:, 0] > wrist[0] - 0.05
    assert share[left & (along > 0.03)].min() > 0.95
    assert share[along < -0.06].max() < 0.01


def test_both_arms_go_up_alike_with_round_shoulders() -> None:
    c = rigged("body.start")
    rest = shape(c).point["position"]
    both = points(c, UP, mirror=True)
    one = points(c, UP)
    left = rest[:, 0] > 0.05
    np.testing.assert_allclose(one[left], both[left], atol=2e-4)
    assert both[left][:, 1].max() > 1.75
    np.testing.assert_allclose(one[rest[:, 0] < -0.05], rest[rest[:, 0] < -0.05], atol=2e-4)
    skeleton = rig.pose_skeleton(c["skeleton"], turns=UP, drivers=c["drivers"])
    plain = skin.pose_skin(shape(c), skeleton).point["position"]
    gap = np.linalg.norm(one - plain, axis=1)
    near = np.linalg.norm(rest - joint(c, "upper_arm.L"), axis=1)
    assert gap.max() > 0.004, "the shapes of the shoulder come in by themselves"
    assert gap[near > 0.3].max() < 1e-4


def test_a_rounder_elbow_changes_the_elbow_alone() -> None:
    c = rigged("body.start")
    rows = c.parameters("rig/arms")["rows"]
    changed = c.revise("rig/arms", rows=rows | {"forearm.L": rows["forearm.L"] + 3})
    a, b = shape(c), shape(changed)
    joints = len(a.whole["joints"])

    def dense(g: kata.Geometry) -> np.ndarray:
        out = np.zeros((len(g.point["id"]), joints))
        np.put_along_axis(out, g.point["skin_joint"].astype(int), g.point["skin_weight"], 1)
        return out

    moved = abs(dense(a) - dense(b)).max(1)
    far = np.min([np.linalg.norm(a.point["position"] - joint(c, f"forearm.{side}"), axis=1) for side in "LR"], axis=0)
    assert moved.max() > 0.1
    assert moved[far > 0.15].max() < 1e-6
    np.testing.assert_array_equal(joint(c, "forearm.L"), joint(changed, "forearm.L"))


def test_the_rig_follows_a_changed_body() -> None:
    c = rigged("body.start")
    lines = surface.subd_curves(shape(c, "body/cage"), ["forearm2.L", "forearm2.R"])["curves"]
    for line in lines.values():
        for place in line["curve"]["controls"].values():
            place[1] -= 0.03
    longer = c.insert(
        surface.subd_fit, "body/cage", before="rig", id="longer", settings={"curves": lines, "reach_m": 0.2}
    )
    np.testing.assert_allclose(joint(longer, "hand.L") - joint(c, "hand.L"), [0, -0.03, 0], atol=2e-3)
    np.testing.assert_allclose(joint(longer, "shin.L"), joint(c, "shin.L"), atol=1e-5)


@pytest.mark.parametrize("kind", ["vrm", "glb"])
def test_the_body_moves_after_an_export(tmp_path: Path, kind: str) -> None:
    c = rigged("body.start")
    blob, report = (
        kata.export_vrm(c, meta={"name": "Body", "authors": ["tests"]}) if kind == "vrm" else kata.export_glb(c)
    )
    assert sorted(report["exported"].values()) == ["body/skin", "skeleton"]
    assert any("shoulder.up.L" in loss and "do not move by themselves" in loss for loss in report["losses"])
    file = tmp_path / f"body.{kind}"
    file.write_bytes(blob)
    back = kata.io.external.read(file)[0]
    there, read = back["skeleton"], back["part/body.skin"]
    here = c["skeleton"]
    assert isinstance(there, kata.Skeleton)
    assert isinstance(here, kata.Skeleton)
    assert isinstance(read, kata.Geometry)
    way = [joint(c, "forearm.L") - joint(c, "upper_arm.L")]
    frames = rig.world_matrices(there)
    way.append(frames[there.names.index("forearm.L"), :3, 3] - frames[there.names.index("upper_arm.L"), :3, 3])
    # Both point the arm level to the side, from rests of their own.
    posed = []
    for start, skeleton, mesh, drivers in zip(
        way, (here, there), (shape(c), read), (c["drivers"], back.get("drivers")), strict=True
    ):
        axis, angle = np.cross(start, [1, 0, 0]), np.degrees(np.arccos(start[0] / np.linalg.norm(start)))
        turns = {"upper_arm.L": {"axis": axis.tolist(), "degrees": float(angle)}} if angle > 0.1 else {}
        posed.append(skin.pose_skin(mesh, rig.pose_skeleton(skeleton, turns=turns, drivers=drivers)))
    mine, theirs = posed
    at = joint(c, "upper_arm.L")
    near = np.linalg.norm(theirs.point["position"] - at, axis=1) < 0.18
    assert near.sum() > 1000
    distance = skin.closest_points(mine, theirs.point["position"][near])["distance"]
    assert np.max(distance) < (0.001 if kind == "vrm" else 0.006)


def bones_of(c: kata.Character) -> tuple[kata.Skeleton, kata.Data]:
    skeleton, drivers = c["skeleton"], c["drivers"]
    assert isinstance(skeleton, kata.Skeleton)
    assert isinstance(drivers, kata.Data)
    return skeleton, drivers


def hand_on_hip(gap_m: float) -> dict[str, Any]:
    return rig_demo.HANDS_ON_HIPS["hand.L"] | {"gap_m": gap_m}


@pytest.mark.parametrize("body", ["body.start", "body.start_zhuang", "body.start_feixiao"])
def test_hands_go_on_the_hips_and_nothing_goes_in_far(body: str) -> None:
    c = rigged(body)
    at_ease = {"clavicle.L": {"z": 4}} | rig_demo.THUMB_AWAY
    turns, report = kata.reach(c, rig_demo.HANDS_ON_HIPS, turns=at_ease, mirror=True)
    assert not report["warnings"]
    names = ("clavicle", "upper_arm", "forearm", "hand")
    thumbs = {"finger.L.thumb.01", "finger.R.thumb.01"}
    assert set(turns) == {f"{name}.{side}" for name in names for side in "LR"} | thumbs
    posed = shape_of(kata.posed(c, turns=turns))
    places = posed.point["position"]
    palm = {side: places[region(posed, f"palm.{side}")] for side in "LR"}
    np.testing.assert_allclose(palm["L"].mean(0), palm["R"].mean(0) * [-1, 1, 1], atol=1e-3)
    waist = places[region(posed, "navel.L")]
    assert np.linalg.norm(palm["L"][:, None] - waist[None], axis=2).min() < 0.015
    skeleton, drivers = bones_of(c)
    found = skin.limb_crossings(posed, skeleton, drivers=drivers)
    assert all(each["deepest_m"] < 0.006 for each in found if not each["fold"])
    assert {"upper_arm.L", "forearm.L"} in [set(each["joints"]) for each in found if each["fold"]]


def test_the_farther_a_hand_goes_in_the_deeper_it_is_told() -> None:
    c = rigged("body.start")
    skeleton, drivers = bones_of(c)
    told = []
    for gap_m in (0.0, -0.02, -0.06, -0.13):
        turns, _ = kata.reach(c, {"hand.L": hand_on_hip(gap_m)})
        worst = skin.limb_crossings(shape_of(kata.posed(c, turns=turns)), skeleton, drivers=drivers)[0]
        assert not worst["fold"]
        assert worst["joints"][0].startswith(("hand.L", "finger.L")), "what goes in comes first"
        told.append(worst["deepest_m"])
    assert told == sorted(told)
    np.testing.assert_allclose(told, [0.008, 0.026, 0.065, 0.088], atol=0.002)


def test_an_arm_through_the_body_is_no_fold_and_neither_are_crossed_fingers() -> None:
    c = rigged("body.start")
    skeleton, drivers = bones_of(c)
    through = {"upper_arm.L": {"y": -110}, "forearm.L": {"z": -40}}
    for fold_m in (0.05, 0.2):
        posed = shape_of(kata.posed(c, turns=through))
        worst = skin.limb_crossings(posed, skeleton, drivers=drivers, fold_m=fold_m)[0]
        assert not worst["fold"]
        assert worst["deepest_m"] > 0.01
    spread = {"finger.L.index.01": 15, "finger.L.middle.01": -15}
    crossed = {name: {"axis": [0.82, 0.57, 0], "degrees": degrees} for name, degrees in spread.items()}
    found = skin.limb_crossings(shape_of(kata.posed(c, turns=crossed)), skeleton, drivers=drivers)
    assert [(set(each["joints"]), each["fold"]) for each in found] == [({*spread}, False)]


def shape_of(posed: dict[str, Any]) -> kata.Geometry:
    found = posed["body/skin"]
    assert isinstance(found, kata.Geometry)
    return found


def region(g: kata.Geometry, name: str) -> np.ndarray:
    ids = selection.point_ids(g, name, allow_face_regions=True)
    return np.flatnonzero(np.isin(g.point["id"], ids))


def test_turns_work_on_the_vrm_file_when_its_rest_is_told(tmp_path: Path) -> None:
    c = rigged("body.start")
    file = tmp_path / "body.vrm"
    file.write_bytes(kata.export_vrm(c, meta={"name": "Body", "authors": ["tests"]})[0])
    back = kata.io.external.read(file)[0]
    skeleton = c["skeleton"]
    assert isinstance(skeleton, kata.Skeleton)
    turns = {"upper_arm.L": {"z": 30}, "forearm.L": {"axis": [-0.84, -0.55, 0], "degrees": 70}, "spine": {"x": 20}}
    here = kata.posed(c, turns=turns)["body/skin"]
    there = kata.posed(back, turns=turns, rest=skeleton)["part/body.skin"]
    assert isinstance(here, kata.Geometry)
    assert isinstance(there, kata.Geometry)
    distance = skin.closest_points(here, there.point["position"][::50])["distance"]
    assert np.median(distance) < 1e-4
    assert np.percentile(distance, 95) < 0.004
    wrong = kata.posed(back, turns=turns)["part/body.skin"]
    assert isinstance(wrong, kata.Geometry)
    assert skin.closest_points(here, wrong.point["position"][::50])["distance"].max() > 0.1


def test_usd_keeps_all_pose_drivers_of_rig_body(tmp_path: Path) -> None:
    c = rigged("body.start")
    out = tmp_path / "body.usdc"
    _, report = kata.export_usd(c, path=out)
    assert not [loss for loss in report["losses"] if "driver" in loss]
    back, read = kata.io.external.read(out)
    assert not read["losses"]
    for slot in ("rig/shoulder.L", "rig/shoulder.R", "rig/hip.L", "rig/hip.R"):
        original = c[slot]
        restored = back[slot]
        assert isinstance(original, kata.Data)
        assert isinstance(restored, kata.Data)
        assert restored.value == original.value
        for key, arr in original.arrays.items():
            np.testing.assert_array_equal(restored.arrays[key], arr, strict=True)
    turns: Turns = {"upper_arm.L": {"z": 60}, "thigh.L": {"x": -60}}
    before = shape_of(kata.posed(c, turns=turns)).point["position"]
    after = back["part/body_skin"]
    assert isinstance(after, kata.Geometry)
    after_posed = kata.posed(back, turns=turns)["part/body_skin"]
    assert isinstance(after_posed, kata.Geometry)
    np.testing.assert_allclose(after_posed.point["position"], before, atol=1e-5)
