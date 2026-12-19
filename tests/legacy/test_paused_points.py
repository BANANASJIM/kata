import warnings
from pathlib import Path

import numpy as np
import pytest
from examples.supports import motion

from kata import legacy as kata
from tests.legacy.test_body_layers import layers
from tests.legacy.test_body_proportion import layout
from tests.legacy.test_connections import reopen
from tests.legacy.test_object_follow import assembly, field, link, plate


def test_removal_warns_at_once_and_replay_matches_the_persistent_query(tmp_path: Path) -> None:
    c = assembly().with_part("other", plate(0.1))
    p = c.part("end")
    xy = p.positions.copy()
    xy[2:, 0] += 0.1
    c = c.with_part("end", p.replace(positions=xy))
    settings = {"supports": ["base", "other"], "reach_m": 0.03}
    bound = kata.body_cover(c, "end", settings).value
    with pytest.warns(UserWarning, match=r"end.*cover.*base.*paused.*2 points.*character from before removal"):
        cut = bound.without_part("base")
    opened = reopen(cut, tmp_path)
    [held] = [row for row in kata.connections(opened, "end")["coverage"] if row["paused"]]
    assert held["count"] == 2
    assert held["missing_support"]
    assert "resume" not in held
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
    assert any("2 points" in w and "character from before removal" in w for w in notes["warnings"])
    np.testing.assert_array_equal(moved.part("end").positions[:2], xy[:2])
    np.testing.assert_allclose(moved.part("end").positions[2:, 1], xy[2:, 1] + 0.01)
    assert all(not row["paused"] for row in kata.connections(bound, "end")["coverage"])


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
    with pytest.warns(UserWarning, match=r"end.*attachment.*base.*paused.*4 points.*character from before removal"):
        cut = c.without_part("base")
    [patch] = kata.connections(cut, "end")["connections"]
    assert patch["missing_support"]
    assert "resume" not in patch
    [detail] = kata.connections(cut, "end", details=True)["connections"]
    assert detail["problem"] == "missing support base"
    [shell] = motion(c, cut, "end")
    assert shell["links"][0]["missing_support"]


@pytest.mark.parametrize("cover", [True, False])
def test_removal_names_the_shared_step_and_keeps_undo_on_the_input(*, cover: bool) -> None:
    c = assembly()
    c = kata.body_cover(c, "end", {"supports": ["base"], "reach_m": 0.03}).value if cover else link(c, "end", "base")
    moved = kata.deform(c, field(["base", "end"], move=[0, 0.01, 0]))
    with pytest.warns(UserWarning, match="character from before removal") as messages:
        cut = moved.value.without_part("base")
    assert any("base:deform#1" in str(w.message) for w in messages)
    assert all(
        "character from before removal" in str(w.message) and "edit_connection" not in str(w.message) for w in messages
    )
    row = kata.connections(cut, "end")["coverage" if cover else "connections"][0]
    assert row["missing_support"]
    assert "resume" not in row
    revised = kata.revise(moved, "base", "deform#1", {})
    np.testing.assert_array_equal(revised.part("end").positions, moved.part("end").positions)


def test_removing_a_layout_member_names_the_original_driver() -> None:
    original = kata.body_proportion(layers(), "lower", layout()).value
    with pytest.warns(UserWarning, match="character from before removal") as messages:
        original.without_part("upper")
    assert any("upper" in str(w.message) and "lower:body_proportion#1" in str(w.message) for w in messages)
    changed = kata.revise(original, "lower", "body_proportion#1", {"controls": {"length_scale": {"bar": 1.125}}})
    np.testing.assert_allclose(
        changed.part("upper").positions, original.part("upper").positions + np.array([0, 0.25, 0])
    )
