import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from kata import packing, value
from kata.algorithms.rig import rig_pose
from tests.legacy.helpers import BONES, META, gltf_json, humanoid, validate

pytestmark = pytest.mark.gpu

PART = "head.face"
AXES = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]


def sample_controls(c: kata.Character, controls: dict[str, Any]) -> dict[str, Any]:
    s = c.skeleton
    assert s is not None
    rig = packing.to_skeleton({k: getattr(s, k) for k in ("names", *packing.JOINT_FIELDS.values())})
    pose = rig_pose(rig, couplings=c.relations["couplings"], controls=controls)
    return dict(value.pack(pose)[0]["value"])


def coupled() -> kata.Character:
    def link(name: str, end: float) -> dict[str, Any]:
        return {"joint": name, "axes": AXES, "angles": [[a, 0, 0] for a in (0, end, 0, 2 * end)]}

    control = {"bind": [0, 0], "grid": [[0, 1], [0, 1]], "chain": [link("Spine", 20), link("Head", 60)]}
    drivers = {"UpperChest": {"source": "Head", "roll": "Z", "weight": 0.5}}
    return humanoid().with_relations({"couplings": {"lift": control}, "drivers": drivers})


@pytest.mark.external
def test_absolute_chain_and_local_twist(tmp_path: Path) -> None:
    c = coupled()
    p = sample_controls(c, {"lift": (0.5, 0.5)})
    assert p["joints"]["Head"]["degrees"] == pytest.approx(30)
    posed = kata.pose(c, p)
    assert posed.skeleton is not None
    assert posed.skeleton.rotations[2, 2] == pytest.approx(np.sin(np.radians(7.5)))
    assert kata.world_matrices(posed)[3, 0, 0] == pytest.approx(np.cos(np.radians(45)))
    data, receipt = kata.export(c, "vrm1", {"bones": BONES}, META)
    file = tmp_path / "driven.vrm"
    file.write_bytes(data)
    validate(file)
    assert "VRMC_node_constraint" in gltf_json(file)["extensionsUsed"]
    assert any("coupling lift" in s for s in receipt.losses)
    again, _ = kata.load(file)
    assert again.relations == {"drivers": c.relations["drivers"]}
    assert np.allclose(kata.world_matrices(kata.pose(again, p)), kata.world_matrices(posed))


def test_unsupported_controls() -> None:
    c = coupled()
    with pytest.raises(ValueError, match="increasing grid"):
        sample_controls(c, {"lift": (2, 0)})
    with pytest.raises(ValueError, match="source of driven"):
        kata.pose(c, {"name": "test", "joints": {"UpperChest": {"axis": AXES[0], "degrees": 90}}})
    d = c.relations
    d["drivers"]["Head"] = {"source": "UpperChest", "weight": 1.0}
    with pytest.raises(ValueError, match="cycle"):
        kata.pose(c.with_relations(d), {"name": "test"})


def test_fit_paint_correct_and_replay(tmp_path: Path) -> None:
    c = coupled()
    p = sample_controls(c, {"lift": (1, 0)})
    rest = c.part(PART).positions
    driven = kata.evaluate(kata.pose(c, p))[PART]
    target = 0.75 * driven + 0.25 * rest
    samples = [{"pose": p, "positions": target.tolist()}]
    fit = kata.skin_fit(c, PART, samples, ["Head", "Hips"], 0)
    assert np.max(fit.receipt["errors_m"]) < 1e-6
    weights = fit.part(PART).weights
    assert weights is not None
    np.testing.assert_allclose(weights[:, :2], [[0.75, 0.25]] * 4, atol=1e-5)
    report = kata.skin_report(fit, PART, target, target, "scalp")
    assert report["vertices"] == [0, 1, 2]
    assert report["p95_m"] == 0
    np.testing.assert_allclose(report["stretch"], [[1, 1]], atol=1e-5)
    painted = kata.skin_paint(fit, PART, [{"point": report["point_ids"][0], "weights": {"Hips": 1}}])
    baked = kata.skin_correctives(painted, PART, samples)
    assert fit.receipt["gpu"]
    assert fit.receipt["gpu"] == baked.receipt["gpu"] == report["gpu"]
    rules = c.relations
    rules["couplings"]["lift"]["shapes"] = [{"part": PART, "grid": [[0, 1], [0]], "keys": [None, "lift"]}]
    file = tmp_path / "skin.glb"
    baked.value.with_relations(rules).save(file)
    again, _ = kata.load(file)
    steps = kata.recipe(again, PART)["steps"]
    assert [s["op"] for s in steps[-3:]] == ["skin_fit@1", "skin_paint@1", "skin_correctives@1"]
    revised = kata.revise(again, PART, steps[-3]["step"], {"limit": 1}).value
    for rig in (again, revised):
        posed = kata.pose(rig, sample_controls(rig, {"lift": (1, 0)}))
        np.testing.assert_allclose(kata.evaluate(posed)[PART], target, atol=1e-6)
        joints = rig.part(PART).joints
        assert joints is not None
        assert joints[0, 0] == 0
    changed = revised.part(PART).weights
    assert changed is not None
    assert not np.array_equal(changed, weights)


def test_region_fit_and_seam_paint() -> None:
    c = humanoid()
    part = kata.Part(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
        [[0, 1, 2], [2, 4, 3]],
        joints=[[3, 0, 0, 0]] * 5,
        weights=[[1, 0, 0, 0]] * 5,
        point_ids=[8, 9, 10, 11, 9],
        regions={"patch": [0]},
    )
    c = c.with_part("test", part)
    sample = {"pose": {"name": "rest"}, "positions": part.positions.tolist()}
    strain = {"length_m": 0.1, "ceiling_m": 0.4, "target": 0.1, "ratio": [0.9, 2], "passes": [2]}
    fit = kata.skin_fit(c, "test", [sample], ["Spine"], 0, region="patch", strain=strain)
    settled = {**strain, "passes": [1, 2], "settle_m": 0.001}
    early = kata.skin_fit(c, "test", [sample], ["Spine"], 0, region="patch", strain=settled)
    assert early.receipt["sweeps"] == 1
    assert max(early.receipt["movement_m"]) < 0.001
    assert fit.receipt["sweeps"] == 2
    joints = fit.part("test").joints
    assert joints is not None
    assert joints[:, 0].tolist() == [1, 1, 1, 3, 1]
    painted = kata.skin_paint(fit, "test", [{"point": 9, "weights": {"Hips": 5, "Head": 5}}])
    weights = painted.part("test").weights
    assert weights is not None
    assert np.all(weights[[1, 4], :2] == 0.5)
    with pytest.raises(ValueError, match="missing point"):
        kata.skin_paint(fit, "test", [{"point": 0, "weights": {"Spine": 1}}])
    with pytest.raises(ValueError, match="nonnegative"):
        kata.skin_fit(c, "test", [sample], ["Spine"], -1)


def test_shoulder_rule_raises_the_socket_and_changes_plane() -> None:
    spec = json.loads((Path(__file__).parents[2] / "examples/rig/raise.json").read_text())
    names = ["clavicle.L", "scapula.L", "upper_arm.L", "forearm.L"]
    rest = np.array([[0, 0, 0], [0.1, 0, 0], [0.13, -0.03, 0], [0.13, -0.03, 0]])
    rest[3] += np.array([np.sin(np.radians(50)), -np.cos(np.radians(50)), 0]) * 0.3
    binds = np.tile(np.eye(4), (len(names), 1, 1))
    binds[:, :3, 3] = -rest
    sk = kata.Skeleton(
        names,
        [-1, 0, 1, 2],
        np.diff(rest, axis=0, prepend=[[0.0, 0.0, 0.0]]),
        [[0, 0, 0, 1]] * 4,
        [[1, 1, 1]] * 4,
        binds,
    )
    c = kata.Character().with_skeleton(sk).with_relations({"couplings": spec})
    for plane in (0, 20, 40, 90):
        p = sample_controls(c, {"raise.L": (90, plane)})
        x = kata.world_matrices(kata.pose(c, p))[:, :3, 3]
        assert x[2, 1] > rest[2, 1]
        np.testing.assert_allclose(
            x[3] - x[2], np.array([np.cos(np.radians(plane)), 0, np.sin(np.radians(plane))]) * 0.3, atol=1e-6
        )


def support_rig() -> kata.Character:
    c = coupled()
    relations = c.relations
    rule = relations["couplings"]["lift"]
    links = rule["chain"]
    links[1]["joint"] = "UpperArm.L"
    links.append({**links[1], "joint": "LowerArm.L"})
    rule["glide"] = {
        "positions": [[-1, 0, -1], [-1, 4, -1], [-1, 2, 2]],
        "indices": [[0, 1, 2]],
        "markers": [[0.7, 1.6, 0]],
        "prior_m": 0.1,
        "iterations": 10,
    }
    return c.with_relations(relations)


def test_glide_tracks_clearance_and_keeps_distal_turn(tmp_path: Path) -> None:
    c = support_rig()
    relations = c.relations
    rule = relations["couplings"]["lift"]
    control = {"lift": (1, 0)}
    unguided = c.relations
    del unguided["couplings"]["lift"]["glide"]
    free = c.with_relations(unguided)
    file = tmp_path / "glide.glb"
    c.with_relations(relations).save(file)
    guided, _ = kata.load(file)

    def frames(rig: kata.Character) -> np.ndarray:
        return kata.world_matrices(kata.pose(rig, sample_controls(rig, control)))

    rest = kata.world_matrices(c)
    bind = kata.pose(guided, sample_controls(guided, {"lift": (0, 0)}))
    np.testing.assert_allclose(kata.world_matrices(bind), rest, atol=1e-6)
    raw, fitted = frames(free), frames(guided)
    np.testing.assert_allclose(fitted[5, :3, :3], raw[5, :3, :3], atol=1e-6)
    for parent, child in ((1, 4), (4, 5)):
        assert np.linalg.norm(fitted[child, :3, 3] - fitted[parent, :3, 3]) == pytest.approx(
            np.linalg.norm(rest[child, :3, 3] - rest[parent, :3, 3])
        )
    marker = [0.5, 0, 0, 1]
    assert abs(fitted[4, 0] @ marker - 0.7) < abs(raw[4, 0] @ marker - 0.7) / 4
    rule["glide"]["prior_m"] = 0
    with pytest.raises(ValueError, match="prior_m"):
        sample_controls(c.with_relations(relations), control)


def test_contact_projects_only_while_closing(tmp_path: Path) -> None:
    c = support_rig()
    relations = c.relations
    guide = relations["couplings"]["lift"]["glide"]
    del guide["prior_m"]
    guide["minimum_gap_m"] = 0.05
    control = {"lift": (1, 0)}
    far = c.with_relations(relations)
    free = c.relations
    del free["couplings"]["lift"]["glide"]
    raw = c.with_relations(free)
    assert sample_controls(far, control) == sample_controls(raw, control)
    before = kata.world_matrices(kata.pose(raw, sample_controls(raw, control)))

    for point in guide["positions"]:
        point[0] = 0.5
    file = tmp_path / "contact.glb"
    c.with_relations(relations).save(file)
    guided, _ = kata.load(file)
    after = kata.world_matrices(kata.pose(guided, sample_controls(guided, control)))
    marker = [0.5, 0, 0, 1]
    assert before[4, 0] @ marker < 0.5
    assert 0.55 - 1e-6 <= after[4, 0] @ marker < 0.7
    assert after[4, 1] @ marker > 1.6
    np.testing.assert_allclose(after[5, :3, :3], before[5, :3, :3], atol=1e-6)
    bind = kata.pose(guided, sample_controls(guided, {"lift": (0, 0)}))
    np.testing.assert_allclose(kata.world_matrices(bind), kata.world_matrices(c), atol=1e-6)

    guide["indices"] = [[0, 2, 1]]
    with pytest.raises(ValueError, match="outward winding"):
        sample_controls(c.with_relations(relations), control)
    guide["minimum_gap_m"] = -1
    with pytest.raises(ValueError, match="minimum_gap_m"):
        sample_controls(c.with_relations(relations), control)


def test_contact_patch_does_not_twist_on_tied_markers() -> None:
    c = support_rig()
    relations = c.relations
    guide = relations["couplings"]["lift"]["glide"]
    guide.update(markers=[[0.7, 1.6, -0.2], [0.7, 1.6, 0.2]], minimum_gap_m=0.05)
    del guide["prior_m"]
    for point in guide["positions"]:
        point[0] = 0.5
    for _ in range(2):
        rig = c.with_relations(relations)
        frame = kata.world_matrices(kata.pose(rig, sample_controls(rig, {"lift": (1, 0)})))[4]
        assert frame[0] @ [0.5, 0, 0, 1] >= 0.55 - 1e-6
        np.testing.assert_allclose(frame[:3, 2], [0, 0, 1], atol=1e-6)
        guide["markers"].reverse()


def test_adaptive_fit_preserves_relative_deformation_and_replays() -> None:
    c = coupled()
    motion = sample_controls(c, {"lift": (1, 0)})
    part = c.part(PART)
    moved = kata.evaluate(kata.pose(c, motion))[PART]
    target = (moved + part.positions) / 2
    # One target outside its convex hull forces a nonzero positional residual.
    target[3] += moved[3] - part.positions[3]
    samples = [{"pose": motion, "positions": target.tolist()}]
    names = ["Head", "Hips"]
    plain = kata.skin_fit(c, PART, samples, names, 0)
    spec = {"length_m": 0.1, "ceiling_m": 0.4, "target": 0.1, "ratio": [0.9, 2], "passes": [3, 8]}
    fitted = kata.skin_fit(c, PART, samples, names, 0, strain=spec)

    def gradient(rig: kata.Character) -> float:
        actual = kata.evaluate(kata.pose(rig, motion))[PART]
        per_face = kata.skin_report(rig, PART, actual, target)["gradient"]
        return sum(float(v) ** 2 for v in per_face)

    assert gradient(fitted.value) < gradient(plain.value)
    step = kata.recipe(fitted, PART)["steps"][-1]["step"]
    revised = kata.revise(fitted, PART, step, {"strain": None})
    actual_weights, expected_weights = revised.part(PART).weights, plain.part(PART).weights
    assert actual_weights is not None
    assert expected_weights is not None
    np.testing.assert_allclose(actual_weights, expected_weights, atol=1e-5)
    with pytest.raises(ValueError, match="positive"):
        kata.skin_fit(c, PART, samples, names, 0, strain={**spec, "target": 0})
    samples[0]["positions"] = np.zeros_like(target).tolist()
    with pytest.raises(ValueError, match="nondegenerate"):
        kata.skin_fit(c, PART, samples, names, 0, strain=spec)


@pytest.mark.parametrize("weight", [-0.25, 1.2])
def test_extrapolated_driver_is_native_and_cycles_are_errors(weight: float, tmp_path: Path) -> None:
    c = coupled()
    rules = c.relations
    rules["drivers"]["UpperChest"]["weight"] = weight
    path = tmp_path / "counter.glb"
    c.with_relations(rules).save(path)
    again, _ = kata.load(path)
    p = {"name": "turn", "joints": {"Head": {"axis": AXES[0], "degrees": 90}}}
    moved = kata.pose(again, p)
    assert moved.receipt["extrapolated_drivers"]["UpperChest"]["weight"] == pytest.approx(weight)
    assert moved.skeleton is not None
    assert moved.skeleton.rotations[2, 2] == pytest.approx(np.sin(np.radians(45 * weight)), abs=1e-5)
    with pytest.raises(ValueError, match=r"VRM driver .*extrapolates"):
        kata.export(again, "vrm1", {"bones": BONES}, META)
    rules["drivers"]["Head"] = {"source": "UpperChest", "weight": weight}
    with pytest.raises(ValueError, match="cycle"):
        kata.pose(c.with_relations(rules), {"name": "cycle"})
