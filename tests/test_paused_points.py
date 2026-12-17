import warnings
from pathlib import Path

import numpy as np
import pytest
from examples.supports import motion

import kata
from tests.test_connections import reopen
from tests.test_object_follow import assembly, link, plate


def test_removal_warns_at_once_and_replay_matches_the_persistent_query(tmp_path: Path) -> None:
    c = assembly().with_part("other", plate(0.1))
    p = c.part("end")
    xy = p.positions.copy()
    xy[2:, 0] += 0.1
    c = c.with_part("end", p.replace(positions=xy))
    settings = {"supports": ["base", "other"], "reach_m": 0.03}
    bound = kata.body_cover(c, "end", settings).value
    with pytest.warns(UserWarning, match=r"end.*2 cover points.*base.*edit_connection.*paused.*False"):
        cut = bound.without_part("base")
    opened = reopen(cut, tmp_path)
    [held] = [row for row in kata.connections(opened, "end")["coverage"] if row["paused"]]
    assert held["count"] == 2
    assert held["missing_support"]
    assert held["resume"] == {"cover": "base", "paused": False}
    [shell] = motion(bound, opened, "end")
    [old] = [row for row in shell["links"] if row["paused"]]
    assert old["missing_support"]
    assert "nearest_m" not in old
    shift = {"other": [[0, 0.01, 0]] * 4}
    moved = kata.deform(opened, displacements=shift)
    notes = moved.receipt["replay"]["notes"]["end:body_cover#1"]
    assert notes["paused"] == ["base"]
    assert notes["paused_counts"] == {"base": held["count"]}
    assert notes["lost"] == []
    assert any("2 cover points" in w and "edit_connection" in w for w in notes["warnings"])
    np.testing.assert_array_equal(moved.part("end").positions[:2], xy[:2])
    np.testing.assert_allclose(moved.part("end").positions[2:, 1], xy[2:, 1] + 0.01)
    restored = opened.with_part("base", bound.part("base"))
    [row] = kata.connections(restored, "base")["coverage"]
    assert row["paused"]
    assert not row["missing_support"]
    resumed = kata.edit_connection(restored, held["path"], held["resume"])
    assert resumed.receipt["replay"]["notes"]["end:body_cover#1"]["paused_counts"] == {}
    assert all("resume" not in r for r in kata.connections(resumed, "end")["coverage"])
    for path in bound.parts():
        np.testing.assert_array_equal(resumed.part(path).positions, bound.part(path).positions)


def test_manual_pause_reports_present_support_and_selected_counts() -> None:
    c = assembly()
    covered = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03})
    paused = kata.edit_connection(covered, "end", {"cover": "base", "paused": True})
    notes = paused.receipt["replay"]["notes"]["end:body_cover#1"]
    assert notes["paused_counts"] == {"base": 4}
    assert not any("absent" in w or "Restore" in w for w in notes["warnings"])
    [row] = kata.connections(paused, "end", point_ids=c.part("end").point_ids[:1].tolist())["coverage"]
    assert row["count"] == 1
    assert row["paused"]
    assert row["lost"] == []
    assert not row["missing_support"]


def test_explicit_patch_warning_and_unrelated_removal() -> None:
    c = link(assembly(), "end", "base")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.without_part("tip")
    with pytest.warns(UserWarning, match=r"end.*4 attachment points.*base.*edit_connection.*id.*base"):
        c.without_part("base")
