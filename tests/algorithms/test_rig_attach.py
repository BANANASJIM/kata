"""Skeleton assembly and rotation driver recipes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import rig, skin
from kata.core.value import Data, Skeleton

if TYPE_CHECKING:
    from pathlib import Path


def test_attach_joints_disjoint_root_union_and_duplicate_refusal() -> None:
    body = rig.append_chains(chains=[[("hips", [0, 1, 0]), ("spine", [0, 1.2, 0])]])
    prop = rig.append_chains(chains=[[("wing_root", [0, 0, 0]), ("wing_tip", [0.3, 0, -0.2])]])
    mat = np.array([[0, 0, 1.5, 0.1], [0, 1.5, 0, 1.3], [-1.5, 0, 0, -0.15], [0, 0, 0, 1]])

    whole, rep = rig.attach_joints(body, prop, joint=None, transform=mat)
    assert isinstance(whole, Skeleton)
    assert whole.names == ("hips", "spine", "wing_root", "wing_tip")
    assert whole.joint["parent"].tolist() == [-1, 0, -1, 2]
    assert rep["added"] == ["wing_root", "wing_tip"]

    expected_pivots = (np.array([[0, 0, 0], [0.3, 0, -0.2]]) @ mat[:3, :3].T) + mat[:3, 3]
    worlds = rig.world_matrices(whole)
    np.testing.assert_allclose(worlds[2:, :3, 3], expected_pivots, atol=1e-5)
    np.testing.assert_allclose(worlds @ whole.joint["inverse_bind"], np.tile(np.eye(4), (4, 1, 1)), atol=1e-5)

    dup = rig.append_chains(chains=[[("spine", [0, 0, 0]), ("extra", [0, 0.2, 0])]])
    with pytest.raises(ValueError, match="duplicate joint"):
        rig.attach_joints(body, dup, joint=None)


def test_attach_joints_overlap_merge_and_replace_on_limb_rig() -> None:
    body = rig.append_chains(
        chains=[[("upper_arm.L", [0.2, 1.4, 0]), ("forearm.L", [0.5, 1.4, 0]), ("hand.L", [0.8, 1.4, 0])]]
    )
    hand_base = rig.append_chains(
        chains=[
            [("forearm.L", [0.5, 1.4, 0]), ("hand.L", [0.8, 1.4, 0]), ("finger.L.01", [0.9, 1.4, 0])],
        ]
    )
    tw_out = rig.twist_chain(hand_base, "forearm.L", "hand.L", count=2)
    hand_rig = tw_out["skeleton"]
    assert isinstance(hand_rig, Skeleton)

    with pytest.raises(ValueError, match=r"both skeletons have \['hand\.L'\] below 'forearm\.L'"):
        rig.attach_joints(body, hand_rig, joint="forearm.L")

    merged, rep_m = rig.attach_joints(body, hand_rig, joint="forearm.L", overlap="merge")
    assert isinstance(merged, Skeleton)
    assert set(merged.names) == {
        "upper_arm.L",
        "forearm.L",
        "hand.L",
        "finger.L.01",
        "twist.forearm.L.01",
        "twist.forearm.L.02",
    }
    assert rep_m["merged"] == ["hand.L"]
    assert rep_m["replaced"] == []
    assert set(rep_m["added"]) == {"finger.L.01", "twist.forearm.L.01", "twist.forearm.L.02"}
    idx = {n: i for i, n in enumerate(merged.names)}
    assert merged.joint["parent"][idx["finger.L.01"]] == idx["hand.L"]
    assert merged.joint["parent"][idx["twist.forearm.L.01"]] == idx["forearm.L"]
    assert merged.joint["parent"][idx["twist.forearm.L.02"]] == idx["forearm.L"]
    worlds = rig.world_matrices(merged)
    np.testing.assert_allclose(
        worlds @ merged.joint["inverse_bind"], np.tile(np.eye(4), (len(merged.names), 1, 1)), atol=1e-5
    )

    body_with_watch = rig.append_chains(body, parent="hand.L", chains=[[("watch.L", [0.82, 1.43, 0])]])
    shifted_hand = rig.append_chains(
        chains=[[("forearm.L", [0.5, 1.4, 0]), ("hand.L", [0.85, 1.42, 0]), ("finger.L.01", [0.95, 1.42, 0])]]
    )
    replaced, rep_r = rig.attach_joints(body_with_watch, shifted_hand, joint="forearm.L", overlap="replace")
    assert isinstance(replaced, Skeleton)
    assert rep_r["replaced"] == ["hand.L"]
    r_idx = {n: i for i, n in enumerate(replaced.names)}
    r_worlds = rig.world_matrices(replaced)
    np.testing.assert_allclose(r_worlds[r_idx["hand.L"], :3, 3], [0.85, 1.42, 0.0], atol=1e-5)
    np.testing.assert_allclose(r_worlds[r_idx["finger.L.01"], :3, 3], [0.95, 1.42, 0.0], atol=1e-5)
    np.testing.assert_allclose(r_worlds[r_idx["watch.L"], :3, 3], [0.82, 1.43, 0.0], atol=1e-5)
    np.testing.assert_allclose(
        r_worlds[r_idx["hand.L"]] @ replaced.joint["inverse_bind"][r_idx["hand.L"]], np.eye(4), atol=1e-5
    )


def test_merge_drivers_conflicts_and_missing_joints() -> None:
    body = rig.append_chains(chains=[[("forearm.L", [0, 0, 0]), ("hand.L", [1, 0, 0])]])
    tw = rig.twist_chain(body, "forearm.L", "hand.L", count=1)
    s_tw, d_tw = tw["skeleton"], tw["drivers"]
    assert isinstance(s_tw, Skeleton)
    assert isinstance(d_tw, Data)

    partial, _ = rig.attach_joints(body, s_tw, joint="hand.L")
    skipped, rep = rig.merge_drivers(partial, d_tw)
    assert skipped.value == {}
    assert any("twist.forearm.L.01" in w for w in rep["warnings"])
    missing, rep = rig.merge_drivers(s_tw, {"twist.forearm.L.01": {"source": "absent"}})
    assert missing.value == {}
    assert "source joint 'absent'" in rep["warnings"][0]

    existing = {"twist.forearm.L.01": {"source": "hand.L", "weight": 0.25, "roll": "X"}}
    with pytest.raises(ValueError, match="already exists in drivers"):
        rig.merge_drivers(s_tw, d_tw, drivers=existing)

    kept, rep = rig.merge_drivers(s_tw, d_tw, drivers=existing, overlap="merge")
    assert kept.value == existing
    assert "kept existing driver" in rep["warnings"][0]
    assert rep["drivers_added"] == []

    replaced, rep = rig.merge_drivers(s_tw, d_tw, drivers=existing, overlap="replace")
    assert replaced.value == d_tw.value
    assert rep == {"drivers_added": ["twist.forearm.L.01"], "warnings": []}
    assert existing["twist.forearm.L.01"]["weight"] == pytest.approx(0.25)


def test_attach_joints_topological_reorder_and_validation() -> None:
    body = rig.append_chains(chains=[[("forearm.L", [0, 0, 0]), ("hand.L", [0.3, 0, 0])]])
    branch = rig.append_chains(
        chains=[[("forearm.L", [0, 0, 0]), ("wrist_mid.L", [0.15, 0, 0]), ("hand.L", [0.32, 0, 0])]]
    )
    reordered, rep = rig.attach_joints(body, branch, joint="forearm.L", overlap="replace")
    assert isinstance(reordered, Skeleton)
    assert rep["replaced"] == ["hand.L"]
    assert rep["added"] == ["wrist_mid.L"]
    assert all(int(p) < idx for idx, p in enumerate(reordered.joint["parent"]))
    worlds = rig.world_matrices(reordered)
    np.testing.assert_allclose(
        worlds @ reordered.joint["inverse_bind"], np.tile(np.eye(4), (len(reordered.names), 1, 1)), atol=1e-5
    )

    with pytest.raises(ValueError, match="include_siblings requires joint"):
        rig.attach_joints(body, branch, joint=None, include_siblings=["twist.*"])
    with pytest.raises(ValueError, match="positive determinant"):
        rig.attach_joints(body, branch, joint=None, transform=np.diag([-1.0, 1.0, 1.0, 1.0]))


def test_attach_joints_and_merge_drivers_write_independent_slots(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    c = (
        kata.Character(lib)
        .apply(rig.append_chains, "body_rig", chains=[[("forearm.L", [0, 0, 0]), ("hand.L", [0.3, 0, 0])]])
        .apply(
            rig.append_chains,
            "hand_base",
            chains=[[("forearm.L", [0, 0, 0]), ("hand.L", [0.3, 0, 0]), ("finger.L.01", [0.4, 0, 0])]],
        )
        .apply(
            rig.twist_chain,
            {"skeleton": "hand_rig", "drivers": "hand_drivers"},
            skeleton="hand_base",
            parent="forearm.L",
            child="hand.L",
            count=1,
        )
        .apply(
            rig.attach_joints,
            "skeleton",
            skeleton="body_rig",
            branch="hand_rig",
            joint="hand.L",
            include_siblings=["twist.forearm.L.*"],
        )
        .apply(rig.merge_drivers, "drivers", skeleton="skeleton", branch_drivers="hand_drivers")
    )
    folder = tmp_path / "assembled.kata"
    kata.save(c, folder, cache="none")
    reopened = kata.open(folder, lib)
    skel = reopened["skeleton"]
    drvs = reopened["drivers"]
    assert isinstance(skel, Skeleton)
    assert isinstance(drvs, Data)
    assert "finger.L.01" in skel.names
    assert "twist.forearm.L.01" in skel.names
    assert "twist.forearm.L.01" in drvs.value


def test_attach_joints_refuses_shear_and_binds_representable_scaled_frames() -> None:
    root = rig.append_chains(chains=[[("A", [0, 0, 0])]])
    host = Skeleton(root.names, dict(root.joint) | {"scale": [[2, 1, 1]], "inverse_bind": [np.diag([0.5, 1, 1, 1])]})
    branch = rig.append_chains(chains=[[("A", [0, 0, 0]), ("C", [1, 0, 0])]])
    turn = np.eye(4)
    turn[:2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    with pytest.raises(ValueError, match="shear"):
        rig.attach_joints(host, branch, joint="A", transform=turn)
    turn[:2, :2] = [[0, -1], [1, 0]]
    attached, _ = rig.attach_joints(host, branch, joint="A", transform=turn)
    worlds = rig.world_matrices(attached)
    witness = kata.Geometry.polygons([[0.8, 0.7, 0], [0.8, 0.8, 0], [0.7, 0.7, 0]], [[0, 1, 2]]).replace(
        point={"skin_joint": [[1]] * 3, "skin_weight": [[1.0]] * 3}, whole={"joints": attached.names}
    )
    np.testing.assert_allclose(
        skin.pose_skin(witness, attached).point["position"], witness.point["position"], atol=1e-6
    )
    np.testing.assert_allclose(worlds[1, :3, :3], turn[:3, :3], atol=1e-6)
    np.testing.assert_allclose(worlds @ attached.joint["inverse_bind"], [np.eye(4)] * 2, atol=1e-6)


def test_merge_drivers_validates_final_graph_after_overlap_and_skips() -> None:
    chain = rig.append_chains(chains=[[("root", [0, 0, 0]), ("A", [1, 0, 0]), ("B", [2, 0, 0])]])
    a = {"source": "A", "weight": 0.5, "roll": "X"}
    b = {**a, "source": "B"}
    base = {"A": {**a, "source": "root"}, "B": a}
    kept, _ = rig.merge_drivers(chain, {"A": b}, drivers=base, overlap="merge")
    assert kept.value == base
    with pytest.raises(ValueError, match=r"cycle.*A.*B"):
        rig.merge_drivers(chain, {"A": b}, drivers={"B": a})
    with pytest.raises(ValueError, match=r"cycle.*A.*B"):
        rig.merge_drivers(chain, {"A": b}, drivers=base, overlap="replace")
    with pytest.raises(ValueError, match=r"cycle.*A"):
        rig.merge_drivers(chain, {"A": a})
    with pytest.raises(ValueError, match="source"):
        rig.merge_drivers(chain, {"A": {"weight": 0.5}})
    with pytest.raises(ValueError, match="missing"):
        rig.merge_drivers(chain, {}, drivers={"A": {**a, "source": "missing"}})
