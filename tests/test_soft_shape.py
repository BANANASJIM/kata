from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from tests.test_muscle_shape import scene

BULK = {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0}
PROFILE: dict[str, Any] = {"long_axis": [0, 1, 0], "width_axis": [1, 0, 0], "fixed": []}


def soft() -> kata.Character:
    return kata.soft_body(scene(), "muscle", BULK).value


def rest(c: kata.Character) -> np.ndarray:
    return np.asarray(c.part("muscle").attributes["soft_rest_m"])


def test_profile_moves_rest_shape_and_reports_its_measures() -> None:
    c = soft()
    wide = kata.muscle_profile(c, "muscle", PROFILE | {"width_scale": 1.5})
    np.testing.assert_array_equal(rest(wide.value), wide.part("muscle").positions)
    assert not np.array_equal(rest(wide.value), rest(c))
    report = wide.receipt["rest_shape"]["muscle"]
    assert report["before"]["volume_m3"] == pytest.approx(0.5)
    assert report["after"]["volume_m3"] > 0.5
    assert report["after"]["extent_m"][0] > report["before"]["extent_m"][0]
    step = kata.recipe(wide, "muscle")["steps"][-1]["step"]
    undone = kata.revise(wide, "muscle", step, {"profile": {"width_scale": 1.0}})
    np.testing.assert_array_equal(rest(undone.value), rest(c))


def test_rigid_part_keeps_no_rest_column() -> None:
    wide = kata.muscle_profile(scene(), "muscle", PROFILE | {"width_scale": 1.5})
    assert "soft_rest_m" not in wide.part("muscle").attributes
    assert "rest_shape" not in wide.receipt


def test_sculpt_moves_rest_shape_and_removing_the_layer_restores_it(tmp_path: Path) -> None:
    c = soft()
    selection = {"at": {"point": [0.25, 1.0, 0.25]}, "extent": 0.6}
    pushed = kata.sculpt(c, "muscle", "bulge", {"inflate": 0.05}, selection)
    np.testing.assert_array_equal(rest(pushed.value), pushed.part("muscle").positions)
    assert "muscle" in pushed.receipt["rest_shape"]
    pushed.save(tmp_path / "pushed.kata")
    opened = kata.load(tmp_path / "pushed.kata")[0]
    softer = kata.sculpt(opened, "muscle", "bulge", scale=0.5)
    np.testing.assert_array_equal(rest(softer.value), softer.part("muscle").positions)
    removed = kata.sculpt(softer.value, "muscle", "bulge", remove=True)
    np.testing.assert_array_equal(rest(removed.value), rest(c))


def test_deform_field_moves_rest_shape() -> None:
    c = soft()
    field = {
        "terms": [{"at": {"point": [0, 1, 0]}, "extent": 3.0, "falloff": [0.7, 1], "move": [0.1, 0, 0]}],
        "parts": ["muscle"],
    }
    moved = kata.deform(c, field)
    np.testing.assert_array_equal(rest(moved.value), moved.part("muscle").positions)
    assert not np.array_equal(rest(moved.value), rest(c))


def test_keep_solves_the_named_number_for_the_volume_and_again_on_revision(tmp_path: Path) -> None:
    c = soft()
    keep = {"volume_m3": 0.5, "by": "/profile/depth_scale", "range": [0.3, 1.0]}
    asked = PROFILE | {"width_scale": 1.6, "depth_scale": 1.0}
    held = kata.muscle_profile(c, "muscle", asked, keep=keep)
    step = kata.recipe(held, "muscle")["steps"][-1]
    note = held.receipt["replay"]["notes"][f"muscle:{step['step']}"]["keep"]
    assert note["volume_m3"] == pytest.approx(0.5, rel=1e-5)
    assert step["params"]["profile"]["depth_scale"] == note["value"] < 1.0
    assert held.receipt["rest_shape"]["muscle"]["after"]["volume_m3"] == pytest.approx(0.5, rel=1e-5)
    held.save(tmp_path / "held.kata")
    opened = kata.load(tmp_path / "held.kata")[0]
    wider = kata.revise(opened, "muscle", step["step"], {"profile": {"width_scale": 1.9}})
    again = wider.receipt["replay"]["notes"][f"muscle:{step['step']}"]["keep"]
    assert again["volume_m3"] == pytest.approx(0.5, rel=1e-5)
    assert again["value"] < note["value"]
    with pytest.raises(kata.KataError, match="brackets"):
        kata.muscle_profile(c, "muscle", asked, keep=keep | {"range": [1.0, 2.0]})
    with pytest.raises(kata.KataError, match="names no number"):
        kata.muscle_profile(c, "muscle", PROFILE, keep=keep)


def test_posing_keeps_rest_and_a_later_shape_edit_reports_the_turn() -> None:
    skeleton = kata.Skeleton(
        names=["base", "carriage"],
        parents=[-1, 0],
        translations=[[0, 0, 0]] * 2,
        rotations=[[0, 0, 0, 1]] * 2,
        scales=[[1, 1, 1]] * 2,
        inverse_binds=np.tile(np.eye(4), (2, 1, 1)),
    )
    c = soft().with_skeleton(skeleton)
    c = c.with_part("support", kata.Part([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], [[0, 1, 2]]))
    link = {"id": "mount", "support": "support", "point_ids": [41, 42, 43, 44]}
    c = kata.edit_connection(c, "muscle", link).value
    posed = kata.joint_pose(c, transforms={"carriage": {"move": [0, 0, 0.1]}}, objects={"carriage": ["support"]})
    assert not np.array_equal(posed.part("muscle").positions, c.part("muscle").positions)
    np.testing.assert_array_equal(rest(posed.value), rest(c))
    selection = {"at": {"point": [0.25, 1.0, 0.25]}, "extent": 0.6}
    pushed = kata.sculpt(posed.value, "muscle", "bulge", {"inflate": 0.05}, selection)
    assert pushed.receipt["rest_shape"]["muscle"]["turned_from_pose"]
    assert not np.array_equal(rest(pushed.value), rest(c))
