import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.helpers import BONES, META, gltf_json, humanoid, validate

PART = "head.face"
AXES = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]


def coupled() -> kata.Character:
    def link(name: str, end: float) -> dict[str, Any]:
        return {"joint": name, "axes": AXES, "angles": [[a, 0, 0] for a in (0, end, 0, 2 * end)]}

    control = {"bind": [0, 0], "grid": [[0, 1], [0, 1]], "chain": [link("Spine", 20), link("Head", 60)]}
    drivers = {"UpperChest": {"source": "Head", "roll": "Z", "weight": 0.5}}
    return humanoid().with_relations({"couplings": {"lift": control}, "drivers": drivers})


def test_absolute_chain_and_local_twist(tmp_path: Path) -> None:
    c = coupled()
    p = kata.rig_pose(c, {"lift": (0.5, 0.5)})
    assert p["joints"]["Head"]["degrees"] == pytest.approx(30)
    posed = kata.pose(c, p)
    assert posed.skeleton is not None
    assert posed.skeleton.rotations[2, 2] == pytest.approx(np.sin(np.radians(7.5)))
    assert kata.world_matrices(posed)[3, 0, 0] == pytest.approx(np.cos(np.radians(45)))
    renamed = kata.rename_joints(c, {"Head": "skull"})
    assert renamed.relations["drivers"]["UpperChest"]["source"] == "skull"
    assert "skull" in kata.rig_pose(renamed, {"lift": (1, 0)})["joints"]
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
        kata.rig_pose(c, {"lift": (2, 0)})
    with pytest.raises(ValueError, match="source of driven"):
        kata.pose(c, {"name": "test", "joints": {"UpperChest": {"axis": AXES[0], "degrees": 90}}})
    d = c.relations
    d["drivers"]["Head"] = {"source": "UpperChest", "weight": 1.0}
    with pytest.raises(ValueError, match="cycle"):
        kata.pose(c.with_relations(d), {"name": "test"})


def test_fit_paint_correct_and_replay(tmp_path: Path) -> None:
    c = coupled()
    p = kata.rig_pose(c, {"lift": (1, 0)})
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
    np.testing.assert_allclose(report["stretch"], [[1, 1]])
    painted = kata.skin_paint(fit, PART, [{"point": report["point_ids"][0], "weights": {"Hips": 1}}])
    baked = kata.skin_correctives(painted, PART, samples)
    rules = c.relations
    rules["couplings"]["lift"]["shapes"] = [{"part": PART, "grid": [[0, 1], [0]], "keys": [None, "lift"]}]
    file = tmp_path / "skin.glb"
    baked.value.with_relations(rules).save(file)
    again, _ = kata.load(file)
    steps = kata.recipe(again, PART)["steps"]
    assert [s["op"] for s in steps[-3:]] == ["skin_fit@1", "skin_paint@1", "skin_correctives@1"]
    revised = kata.revise(again, PART, steps[-3]["step"], {"limit": 1}).value
    for rig in (again, revised):
        posed = kata.pose(rig, kata.rig_pose(rig, {"lift": (1, 0)}))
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
    fit = kata.skin_fit(c, "test", [sample], ["Spine"], 0, region="patch")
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
    spec = json.loads((Path(__file__).parents[1] / "examples/rig/raise.json").read_text())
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
        p = kata.rig_pose(c, {"raise.L": (90, plane)})
        x = kata.world_matrices(kata.pose(c, p))[:, :3, 3]
        assert x[2, 1] > rest[2, 1]
        np.testing.assert_allclose(
            x[3] - x[2], np.array([np.cos(np.radians(plane)), 0, np.sin(np.radians(plane))]) * 0.3, atol=1e-6
        )
