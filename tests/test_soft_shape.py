from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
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
    unchanged = kata.muscle_profile(c, "muscle", PROFILE | {"depth_scale": 1.0}, keep=keep)
    assert unchanged.receipt["profile"]["keep"]["reached"]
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
    for by in ("/profile/missing", "/keep/volume_m3", "/keep/range/1", "/profile/fixed/0"):
        with pytest.raises(kata.KataError, match="solvable"):
            kata.muscle_profile(c, "muscle", asked | {"fixed": [41]}, keep=keep | {"by": by})


def test_frozen_points_keep_both_coordinate_sets_and_count_in_keep() -> None:
    asked = PROFILE | {"width_scale": 1.1, "depth_scale": 1.0}
    keep = {"volume_m3": 0.5, "by": "/profile/depth_scale", "range": [0.1, 1.5]}
    for request in (None, keep):
        first = kata.muscle_profile(soft(), "muscle", asked, keep=request)
        step = kata.recipe(first, "muscle")["steps"][-1]["step"]
        frozen = kata.revise(first, "muscle", step, freeze={"ids": [45, 46]})
        wider = kata.revise(frozen, "muscle", step, {"profile": {"width_scale": 2.0}})
        held = [4, 5]
        np.testing.assert_array_equal(wider.part("muscle").positions[held], frozen.part("muscle").positions[held])
        np.testing.assert_array_equal(rest(wider.value)[held], rest(frozen.value)[held])
        if request:
            note = wider.receipt["replay"]["notes"][f"muscle:{step}"]["keep"]
            assert note["reached"]
            after = wider.receipt["rest_shape"]["muscle"]["after"]["volume_m3"]
            assert after == pytest.approx(0.5, rel=1e-5)
    sel = {"at": {"point": [0.25, 1, 0.25]}, "extent": 0.6}
    pushed = kata.sculpt(soft(), "muscle", "dent", {"inflate": 0.05}, sel)
    step = kata.recipe(pushed, "muscle")["steps"][-1]["step"]
    frozen = kata.revise(pushed, "muscle", step, freeze={"ids": [47]})
    layers = kata.recipe(frozen, "muscle")["steps"][-1]["params"]["layers"]
    layers[0]["scale"] = 0.3
    softer = kata.revise(frozen, "muscle", step, {"layers": layers})
    np.testing.assert_array_equal(rest(softer.value)[6], rest(frozen.value)[6])
    np.testing.assert_array_equal(softer.part("muscle").positions[6], frozen.part("muscle").positions[6])
    removed = kata.sculpt(softer.value, "muscle", "dent", remove=True)
    np.testing.assert_array_equal(rest(removed.value), rest(soft()))


def test_volume_needs_closed_outward_shells_on_the_measured_shape() -> None:
    p = scene().part("muscle")
    faces = p.indices.copy()
    faces[0] = faces[0, ::-1]
    flipped = kata.Character().with_part(
        "muscle", kata.Part(p.positions + np.array([0, 2, 0]), faces, point_ids=p.point_ids)
    )
    flipped = kata.soft_body(flipped, "muscle", BULK).value
    wide = kata.muscle_profile(flipped, "muscle", PROFILE | {"width_scale": 1.2})
    after = wide.receipt["rest_shape"]["muscle"]["after"]
    assert after["volume_m3"] is None
    assert "oriented" in after["unmeasured"]
    keep = {"volume_m3": 0.5, "by": "/profile/depth_scale", "range": [0.1, 1.5]}
    with pytest.raises(kata.KataError, match="measurable volume"):
        kata.muscle_profile(flipped, "muscle", PROFILE | {"width_scale": 1.2, "depth_scale": 1.0}, keep=keep)


def test_older_shape_steps_keep_their_output(tmp_path: Path) -> None:
    c = soft()
    selection = {"at": {"point": [0.25, 1.0, 0.25]}, "extent": 0.6}
    field = {"terms": [{"at": {"point": [0, 1, 0]}, "extent": 3.0, "falloff": [0.7, 1], "move": [0.1, 0, 0]}]}
    edits: dict[str, kata.Character] = {
        "profile": kata.muscle_profile(c, "muscle", PROFILE | {"width_scale": 1.5}).value,
        "sculpt": kata.sculpt(c, "muscle", "bulge", {"inflate": 0.05}, selection).value,
        "deform": kata.deform(c, field | {"parts": ["muscle"]}).value,
    }
    versions = {"profile": (b'"muscle_profile","version":2', b'"muscle_profile","version":1')}
    versions["sculpt"] = (b'"sculpt","version":2', b'"sculpt","version":1')
    versions["deform"] = (b'"deform","version":4', b'"deform","version":3')
    for name, edited in edits.items():
        file = tmp_path / f"{name}.glb"
        edited.save(file)
        new, old = versions[name]
        data = file.read_bytes()
        assert new in data
        file.write_bytes(data.replace(new, old))
        opened = kata.load(file)[0]
        row = kata.recipe(opened, "muscle")["steps"][-1]
        assert not row["replayable"]
        assert "An earlier version of this op recorded it" in row["blocked"]
        material = next(r["step"] for r in kata.recipe(opened, "muscle")["steps"] if r["op"].startswith("soft_body@"))
        with pytest.raises(kata.KataError, match="earlier version"):
            kata.revise(opened, "muscle", material, {"material": BULK | {"mu_pa": 801.0}})
        np.testing.assert_array_equal(rest(opened), rest(edited))
        more = kata.sculpt(opened, "muscle", "extra", {"inflate": 0.01}, {"faces": [0]})
        assert kata.recipe(more, "muscle")["steps"][-1]["op"] == "sculpt@2"
        np.testing.assert_array_equal(rest(more.value), more.part("muscle").positions)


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
    assert pushed.receipt["rest_turned_from_pose"]
    lift = np.tile([0, 0.01, 0], (12, 1))
    moved = kata.deform(posed.value, displacements={"muscle": lift})
    step = kata.recipe(moved, "muscle")["steps"][-1]["step"]
    again = kata.revise(moved, "muscle", step, {"displacements": {"muscle": (lift * 2).tolist()}})
    assert again.receipt["rest_turned_from_pose"]
    assert again.receipt["replay"]["notes"][f"muscle:{step}"]["rest_turned_from_pose"]
    assert not np.array_equal(rest(pushed.value), rest(c))


@pytest.mark.parametrize("ids", ["given", "derived"])
def test_touching_pieces_without_point_ids_are_named(ids: str) -> None:
    corners = np.vstack([np.zeros(3), 0.05 * np.eye(3)]) + 0.1
    below = corners * [1, 1, -1] + [0, 0, 0.2]
    rows = np.vstack([corners, below])
    tri = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    faces = np.vstack([tri, tri[:, ::-1] + 4])
    part = kata.Part(rows, faces, point_ids=list(range(11, 19)) if ids == "given" else None)
    c = kata.soft_body(kata.Character().with_part("muscle", part), "muscle", BULK)
    posed = rows.copy()
    posed[4:, 0] += 0.5 * (posed[4:, 2] - 0.1)
    q = c.value.with_part("muscle", c.part("muscle").replace(positions=posed))
    moved = kata.deform(q, displacements={"muscle": np.tile([0.01, 0, 0], (8, 1))})
    assert moved.receipt["rest_turned_from_pose"] == ["muscle"]
    named = [w for w in moved.receipt["warnings"] if "Give point_ids to make this unambiguous" in w]
    assert len(named) == (ids == "derived")
    step = kata.recipe(moved, "muscle")["steps"][-1]["step"]
    again = kata.revise(moved, "muscle", step, {"displacements": {"muscle": np.tile([0.02, 0, 0], (8, 1)).tolist()}})
    named = [w for w in again.receipt["warnings"] if "Give point_ids to make this unambiguous" in w]
    assert len(named) == (ids == "derived")
