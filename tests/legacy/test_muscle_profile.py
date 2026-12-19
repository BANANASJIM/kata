from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.test_body_layers import patch
from tests.legacy.test_muscle_shape import scene, shape

PROFILE: dict[str, Any] = {"long_axis": [0, 2, 0], "width_axis": [2, 1, 0], "fixed": []}


def test_profile_without_attachment_revises_each_shell_about_its_own_axis() -> None:
    m = scene().part("muscle")
    offset = np.array([10.0, 4, 5])
    points = np.vstack([m.positions, m.positions * 0.5 + offset])
    faces = np.vstack([m.indices, m.indices + len(m.positions)])
    body = kata.Character().with_part("pair", kata.Part(points, faces))
    base = kata.muscle_profile(body, "pair", PROFILE)
    np.testing.assert_array_equal(base.part("pair").positions, points)
    step = kata.recipe(base, "pair")["steps"][-1]
    assert not step["reads"]
    controls = {"width_scale": 1.2, "depth_scale": 0.7, "guide_m": [0.12, 0, 0.08]}
    full = kata.revise(base, "pair", step["step"], {"profile": controls})
    target = points.copy()
    for mid, center in [(slice(4, 8), np.zeros(3)), (slice(16, 20), offset)]:
        target[mid] = center + (points[mid] - center) * [1.2, 1, 0.7] + controls["guide_m"]
    np.testing.assert_allclose(full.part("pair").positions, target, atol=1e-6)
    info = full.receipt["replay"]["notes"][f"pair:{step['step']}"]
    assert info["components"] == 2
    assert info["moved"] == info["movable"] == 8
    assert info["peak_move_m"] == pytest.approx(np.linalg.norm(target - points, axis=1).max())
    assert info["depth_axis"] == [0, 0, -1]
    restored = kata.revise(full, "pair", step["step"], {"profile": dict.fromkeys(controls)})
    np.testing.assert_array_equal(restored.part("pair").positions, points)


def test_saved_local_profile_replays_only_real_supports(tmp_path: Path) -> None:
    ch = scene()
    ch = ch.with_part("skin", kata.Part(patch(ch), [[0, 1, 2]]))
    covered = kata.body_cover(ch, "skin", {"supports": ["muscle"], "reach_m": 0.05})
    local = kata.muscle_profile(covered, "muscle", PROFILE | {"fixed": [45], "width_scale": 1.05})
    np.testing.assert_allclose(local.part("skin").positions, patch(local.value), atol=1e-6)
    local.save(tmp_path / "body.kata")
    opened, _ = kata.load(tmp_path / "body.kata")
    step = kata.recipe(opened, "muscle")["steps"][-1]["step"]
    change = {"profile": {"depth_scale": 1.1}}
    trial = kata.revise(opened, "muscle", step, change, dry_run="exact")
    assert not kata.diff(trial, opened).changed
    result = kata.revise(opened, "muscle", step, change)
    replay = result.receipt["replay"]
    assert trial.receipt["replay"] == replay
    assert replay["rebuilt"] == [f"muscle:{step}", "skin:body_cover#1"]
    assert replay["notes"][f"muscle:{step}"]["fixed"] == [45]
    assert replay["notes"][f"muscle:{step}"]["moved"] == 3
    assert result.part("muscle").positions[6, 2] == pytest.approx(0.275)
    np.testing.assert_array_equal(result.part("muscle").positions[4], ch.part("muscle").positions[4])
    np.testing.assert_allclose(result.part("skin").positions, patch(result.value), atol=1e-6)
    twice = kata.revise(result, "muscle", step, change)
    moved = kata.deform(twice, displacements={"upper": [[0, 1, 0]] * 3})
    for path in ("muscle", "skin"):
        np.testing.assert_array_equal(moved.part(path).positions, result.part(path).positions)
    reset = kata.revise(moved, "muscle", step, {"profile": {"width_scale": None, "depth_scale": None}})
    for path in ("muscle", "skin"):
        np.testing.assert_array_equal(reset.part(path).positions, ch.part(path).positions)


def test_split_seams_and_fully_fixed_shell() -> None:
    ch = scene()
    m = ch.part("muscle")
    points = np.vstack([m.positions, m.positions[5], m.positions + np.array([0.25, 0, 0])])
    ids = np.concatenate([m.point_ids, m.point_ids[5:6], m.point_ids + 100])
    faces = np.vstack([m.indices, m.indices + 13])
    faces[faces == 5] = 12
    faces[5, 2] = 5
    ch = ch.with_part("muscle", kata.Part(points, faces, point_ids=ids))
    profile = PROFILE | {"width_scale": 1.2, "fixed": [145, 146, 147, 148]}
    result = kata.muscle_profile(ch, "muscle", profile)
    np.testing.assert_array_equal(result.part("muscle").point_ids, ids)
    xyz = result.part("muscle").positions
    np.testing.assert_array_equal(xyz[5], xyz[12])
    np.testing.assert_array_equal(xyz[13:], points[13:])
    assert xyz[5, 0] == pytest.approx(0.3)
    assert result.receipt["profile"]["moved"] == 4
    assert result.receipt["profile"]["inactive_component_ids"] == [141]
    points[12, 0] += 1
    separated = ch.with_part("muscle", kata.Part(points, faces, point_ids=ids))
    with pytest.raises(kata.KataError, match="separated seam"):
        kata.muscle_profile(separated, "muscle", profile)


def test_ignore_unused_rows_even_if_they_precede_a_seam() -> None:
    m = scene().part("muscle")
    points = np.vstack([m.positions[4], m.positions, m.positions[4]])
    ids = [45, *m.point_ids.tolist(), 123]
    ch = kata.Character().with_part("muscle", kata.Part(points, m.indices + 1, point_ids=ids))
    edit = kata.muscle_profile(ch, "muscle", PROFILE | {"guide_m": [0.1, 0, 0]})
    assert edit.receipt["profile"]["moved"] == 4
    assert edit.part("muscle").positions[5, 0] == pytest.approx(-0.15)
    np.testing.assert_array_equal(edit.part("muscle").positions[[0, -1]], points[[0, -1]])
    with pytest.raises(kata.KataError, match="unused"):
        kata.muscle_profile(ch, "muscle", PROFILE | {"fixed": [123]})


def test_controls_fade_near_pins() -> None:
    ch = scene()
    m = ch.part("muscle")
    points = m.positions.copy()
    points[5, 0] = points[4, 0] + 0.01
    ch = ch.with_part("muscle", kata.Part(points, m.indices, point_ids=m.point_ids))
    result = kata.muscle_profile(ch, "muscle", PROFILE | {"fixed": [45], "guide_m": [0, 0, 0.1]})
    shift = result.part("muscle").positions - points
    np.testing.assert_array_equal(shift[4], np.zeros(3))
    assert 0 < shift[5, 2] < shift[6, 2] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"long_axis": [0, 0, 0]}, "long_axis"),
        ({"width_axis": [0, 0, 0]}, "width_axis"),
        ({"width_axis": [0, -1, 0]}, "transverse"),
        ({"width_scale": 0}, "positive"),
        ({"depth_scale": -1}, "positive"),
        ({"guide_m": [1e80, 0, 0]}, "non-finite"),
        ({"width_scale": np.inf}, "profile"),
        ({"guide_m": [np.nan, 0, 0]}, "profile"),
        ({"fixed": [1]}, "point ID"),
        ({"fixed": [45, 45]}, "repeated"),
        ({"fixed": [45, 46, 47, 48]}, "no movable"),
        ({"widht_scale": 1.2}, "width_scale"),
    ],
)
def test_reject_invalid_profile(override: dict[str, Any], message: str) -> None:
    with pytest.raises(kata.KataError, match=message):
        kata.muscle_profile(scene(), "muscle", PROFILE | override)


def test_profiles_and_a_shape_combine_and_the_shape_binds_once() -> None:
    assert (
        kata.spec("muscle_profile")["input_schema"]["properties"]["profile"]["defaults"]
        == kata.spec("muscle_shape")["input_schema"]["properties"]["shape"]["defaults"]
    )
    local = kata.muscle_profile(scene(), "muscle", PROFILE)
    bound = kata.muscle_shape(scene(), "muscle", shape())
    for existing in (local, bound):
        wider = kata.muscle_profile(existing, "muscle", PROFILE | {"width_scale": 1.2})
        assert not np.array_equal(wider.part("muscle").positions, existing.part("muscle").positions)
    shaped = kata.muscle_shape(local, "muscle", shape())
    assert [step["step"] for step in kata.recipe(shaped, "muscle")["steps"]][-2:] == [
        "muscle_profile#1",
        "muscle_shape#2",
    ]
    with pytest.raises(kata.KataError, match=r"kata\.revise.*muscle_shape#1"):
        kata.muscle_shape(bound, "muscle", shape())
    with pytest.raises(kata.KataError, match="under profile"):
        kata.revise(local, "muscle", "muscle_profile#1", {"width_scale": 1.1})
    with pytest.raises(kata.KataError, match="point ID"):
        kata.revise(local, "muscle", "muscle_profile#1", {"profile": {"fixed": [1]}}, dry_run="exact")


def test_fixed_region_protects_both_sides_of_a_thin_shell() -> None:
    body = scene()
    mesh = body.part("muscle")
    points = mesh.positions.copy()
    # Across the interior of the ring, with no direct surface edge to the pin.
    points[6] = points[4] + [0.001, 0, 0.001]
    body = body.with_part("muscle", mesh.replace(positions=points))
    changed = kata.muscle_profile(body, "muscle", PROFILE | {"fixed": [45], "guide_m": [0, 0, 0.1]})
    delta = changed.part("muscle").positions - points
    np.testing.assert_array_equal(delta[4], np.zeros(3))
    assert 0 < delta[6, 2] < 0.001
    assert delta[5, 2] == pytest.approx(0.1)
