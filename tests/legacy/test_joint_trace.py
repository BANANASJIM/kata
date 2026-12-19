"""Attribute a point to the recorded pose, even after the edit receipt is gone."""

from pathlib import Path

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.conftest import sample
from tests.legacy.test_connections import parts, reopen, rim
from tests.legacy.test_rig import bound


def test_direct_and_followed_are_different_from_saved_connections(tmp_path: Path) -> None:
    ch = parts()
    linked = kata.edit_connection(ch, "tab", rim(ch)).value
    joints = {"unit": {"pivot": [0, 0, 0]}}
    moved = kata.joint_pose(linked, joints, {"unit": {"move": [0, 0, 1]}}, objects={"unit": ["tile"]})
    ids = rim(ch)["point_ids"]
    trace = kata.joint_trace(reopen(moved.value, tmp_path), "tab", ids)
    assert trace["route"] == "followed"
    assert trace["driver"] == moved.receipt["selection"]["driver"]
    assert trace["step"] == moved.receipt["selection"]["step"]
    for i, point in enumerate(trace["points"]):
        assert point["influences"] == []
        np.testing.assert_allclose(point["before_m"], ch.part("tab").positions[i])
        np.testing.assert_allclose(point["after_m"], moved.part("tab").positions[i])
    both = kata.joint_pose(moved, transforms={"unit": {"move": [0, 1, 0]}}, objects={"unit": ["tile", "tab"]})
    assert kata.connections(both, "tab", point_ids=ids)["connections"]
    trace = kata.joint_trace(both, "tab", ids)
    assert trace["route"] == "object"
    point = trace["points"][0]
    np.testing.assert_allclose(point["before_m"], moved.part("tab").positions[0])
    assert point["influences"] == [{"joint": "unit", "weight": 1, "target_m": point["after_m"]}]


@pytest.mark.gpu
def test_point_uses_effective_skin_motion_and_excludes_later_edits(tmp_path: Path) -> None:
    ch = bound(sample())
    p = ch.part("body")
    n = len(p.positions)
    skin = p.replace(joints=[[0, 0, 0, 0, 1, 0, 0, 0]] * n, weights=[[0.25, 0, 0, 0, 0.75, 0, 0, 0]] * n)
    ch = ch.with_part("body", skin)
    bent = kata.joint_pose(ch, transforms={"spine": {"move": [1, 0, 0]}})
    step = bent.receipt["selection"]
    revised = kata.revise(bent, step["driver"], step["step"], {"transforms": {"spine": {"move": [0, 2, 0]}}})
    out = revised.part("body")
    edited = revised.value.with_part("body", out.replace(positions=out.positions + 1.0))
    opened = reopen(edited, tmp_path)
    trace = kata.joint_trace(opened, "body", [int(p.point_ids[1])])
    assert trace["route"] == "skin"
    [point] = trace["points"]
    assert point["row"] == 1
    assert point["point_id"] == p.point_ids[1]
    np.testing.assert_allclose(point["before_m"], p.positions[1])
    np.testing.assert_allclose(point["after_m"], out.positions[1])
    a, b = point["influences"]
    assert (a["joint"], a["weight"], b["joint"], b["weight"]) == ("hips", 0.25, "spine", 0.75)
    np.testing.assert_allclose(np.average([a["target_m"], b["target_m"]], weights=[1, 3], axis=0), point["after_m"])


def test_trace_only_reports_selected_ids_at_the_pose() -> None:
    ch = parts()
    with pytest.raises(ValueError, match="no joint_pose"):
        kata.joint_trace(ch, "tile", [])
    still = kata.joint_pose(ch, {"unit": {"pivot": [0, 0, 0]}}, objects={"unit": ["tile"]})
    assert kata.joint_trace(still, "tab", [])["route"] == "unchanged"
    with pytest.raises(ValueError, match="no point ID"):
        kata.joint_trace(still, "tile", [123])
