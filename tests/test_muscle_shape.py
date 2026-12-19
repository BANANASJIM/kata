from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kata import legacy as kata


def scene() -> kata.Character:
    rim = [(-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)]
    points = [[x, y, z] for y in range(3) for x, z in rim]
    faces = [[0, 1, 2], [0, 2, 3], [8, 10, 9], [8, 11, 10]]
    for i in range(8):
        j = i // 4 * 4 + (i + 1) % 4
        faces.extend([[i, i + 4, j], [j, i + 4, j + 4]])
    body = kata.Character().with_part("muscle", kata.Part(points, faces, point_ids=list(range(41, 53))))
    for name, y in (("lower", 0), ("upper", 2)):
        body = body.with_part(name, kata.Part([[-1, y, -1], [1, y, -1], [0, y, 1]], [[0, 1, 2]]))
    return body


def shape() -> dict[str, Any]:
    return {
        "origin": {"bone": "lower", "point_ids": [41, 42, 43, 44]},
        "insertion": {"bone": "upper", "point_ids": [49, 50, 51, 52]},
        "width_axis": [1, 0, 0],
    }


def test_width_and_depth_preserve_the_attachment_patches() -> None:
    ch = scene()
    neutral = kata.muscle_shape(ch, "muscle", shape())
    rest = ch.part("muscle")
    np.testing.assert_array_equal(neutral.part("muscle").positions, rest.positions)
    assert neutral.receipt["muscle"]["volume_ratio"] == pytest.approx(1.0)
    assert neutral.receipt["muscle"]["origin"]["count"] == 4
    step = kata.recipe(neutral, "muscle")["steps"][-1]
    assert set(step["reads"]) == {"lower", "upper"}
    controls = {"width_scale": 1.2, "depth_scale": 0.7, "guide_m": [0.12, 0, 0.08]}
    result = kata.revise(neutral, "muscle", step["step"], {"shape": controls})
    target = rest.positions.copy()
    target[4:8] = target[4:8] * [1.2, 1, 0.7] + [0.12, 0, 0.08]
    np.testing.assert_allclose(result.part("muscle").positions, target, atol=1e-6)
    np.testing.assert_array_equal(result.part("muscle").point_ids, rest.point_ids)
    for name in ("lower", "upper"):
        np.testing.assert_array_equal(result.part(name).positions, ch.part(name).positions)
    reset = kata.revise(result, "muscle", step["step"], {"shape": dict.fromkeys(controls)})
    np.testing.assert_array_equal(reset.part("muscle").positions, rest.positions)


def test_bone_motion_replays_with_local_edit_after_reload(tmp_path: Path) -> None:
    ch = scene()
    rest = ch.part("muscle").positions
    step = kata.muscle_shape(ch, "muscle", {**shape(), "width_scale": 1.2})
    mesh = step.part("muscle")
    points = mesh.positions.copy()
    points[5, 0] += 0.03
    edited = step.value.with_part("muscle", mesh.replace(positions=points))
    edited.save(tmp_path / "character.kata")
    loaded, _ = kata.load(tmp_path / "character.kata")
    shifts = np.zeros_like(loaded.part("upper").positions)
    shifts[:, 1] = 0.25
    lifted = kata.deform(loaded, displacements={"upper": shifts})
    result = lifted.part("muscle").positions
    np.testing.assert_array_equal(result[:4], rest[:4])
    np.testing.assert_allclose(result[8:], rest[8:] + np.array([0, 0.25, 0]), atol=1e-6)
    assert result[4, 1] == pytest.approx(1.125)
    name = kata.recipe(lifted, "muscle")["steps"][-2]["step"]
    twice = kata.revise(lifted, "muscle", name, {"shape": {"width_scale": 1.2}})
    np.testing.assert_allclose(twice.part("muscle").positions, result, atol=1e-6)
    assert np.linalg.norm(result[5] - [0.3, 1.125, -0.25]) == pytest.approx(0.03, abs=1e-6)


def test_common_rigid_motion_carries_width_guide_and_offsets() -> None:
    ch = scene()
    bone = ch.part("lower")
    ch = ch.with_part("lower", bone.replace(positions=bone.positions - [0, 0.02, 0]))
    shaped = kata.muscle_shape(ch, "muscle", {**shape(), "width_scale": 1.1, "guide_m": [0.05, 0, 0.01]})
    assert shaped.receipt["muscle"]["origin"]["offset_m"][1] == pytest.approx(0.02)
    turn = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]])
    delta = {}
    for name in ("upper", "lower"):
        p = shaped.part(name).positions
        delta[name] = p @ turn.T - p + [0.5, 0.1, 0.2]
    moved = kata.deform(shaped, displacements=delta)
    assert moved.receipt["folds"]["faces"] == {}
    np.testing.assert_allclose(
        moved.part("upper").positions - shaped.part("upper").positions, delta["upper"], atol=1e-6
    )
    np.testing.assert_allclose(
        moved.part("muscle").positions, shaped.part("muscle").positions @ turn.T + [0.5, 0.1, 0.2], atol=1e-6
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"width_scale": 0}, "positive"),
        ({"width_axis": [0, 1, 0]}, "transverse"),
        ({"origin": {"bone": "lower", "point_ids": [41, 49]}}, "overlap"),
        ({"origin": {"bone": "lower", "point_ids": [41, 12]}}, "point ID"),
        ({"origin": {"bone": "lower", "point_ids": [0]}}, "multi-point"),
        ({"origin": {"bone": "muscle", "point_ids": [0, 1]}}, "itself"),
    ],
)
def test_reject_invalid_shape(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(kata.KataError, match=message):
        kata.muscle_shape(scene(), "muscle", {**shape(), **changes})


def test_do_not_silently_retarget_the_original_pins() -> None:
    ch = kata.muscle_shape(scene(), "muscle", shape())
    step = kata.recipe(ch, "muscle")["steps"][-1]["step"]
    with pytest.raises(kata.KataError, match="new muscle binding"):
        kata.revise(ch, "muscle", step, {"shape": {"origin": {"bone": "upper"}}})
    bone = ch.part("upper")
    changed = ch.value.with_part("upper", kata.Part(bone.positions, [[0, 2, 1]]))
    with pytest.raises(kata.KataError, match="changed topology"):
        kata.revise(changed, "muscle", step, {"shape": {"width_scale": 1.2}})


def test_defaults_and_recipe_diagnostics() -> None:
    defaults = kata.spec("muscle_shape")["input_schema"]["properties"]["shape"]["defaults"]
    assert defaults == {"width_scale": 1, "depth_scale": 1, "guide_m": [0, 0, 0], "sections": []}
    ch = kata.muscle_shape(scene(), "muscle", shape())
    assert ch.receipt["muscle"]["origin"]["point_ids"] == [41, 42, 43, 44]
    with pytest.raises(kata.KataError, match="width_scale"):
        kata.muscle_shape(scene(), "muscle", {**shape(), "widht_scale": 1.1})
    step = kata.recipe(ch, "muscle")["steps"][-1]["step"]
    with pytest.raises(kata.KataError, match=r"give changes under shape$"):
        kata.revise(ch, "muscle", step, {"width_scale": 1.1})


def test_split_seam_rows_follow_the_same_id() -> None:
    ch = scene()
    m = ch.part("muscle")
    points = np.vstack([m.positions, m.positions[8]])
    ids = np.append(m.point_ids, m.point_ids[8])
    triangles = m.indices.copy()
    triangles[2, 0] = len(points) - 1
    ch = ch.with_part("muscle", kata.Part(points, triangles, point_ids=ids))
    linked = kata.muscle_shape(ch, "muscle", shape())
    moved = kata.deform(linked, displacements={"upper": [[0, 0.125, 0]] * 3})
    vertices = moved.part("muscle").positions
    np.testing.assert_array_equal(vertices[8], vertices[-1])
    assert vertices[-1, 1] == pytest.approx(2.125)


def test_do_not_stack_muscle_bindings(tmp_path: Path) -> None:
    linked = kata.muscle_shape(scene(), "muscle", shape())
    linked.save(tmp_path / "bound.kata")
    loaded, _ = kata.load(tmp_path / "bound.kata")
    with pytest.raises(kata.KataError, match=r"kata\.revise.*muscle_shape#1.*before binding"):
        kata.muscle_shape(loaded, "muscle", {**shape(), "width_scale": 1.1})
    tuned = kata.revise(loaded, "muscle", "muscle_shape#1", {"shape": {"width_scale": 1.1}})
    moved = kata.deform(tuned, displacements={bone: [[0.001, 0, 0]] * 3 for bone in ("lower", "upper")})
    np.testing.assert_allclose(
        moved.part("muscle").positions, tuned.part("muscle").positions + np.array([0.001, 0, 0]), atol=1e-6
    )


def test_bone_motion_reaches_the_welded_row_for_a_different_pin_id() -> None:
    body = scene()
    mesh = body.part("muscle")
    points = np.vstack([mesh.positions, mesh.positions[8:12]])
    faces = mesh.indices.copy()
    faces[2:4] += 4
    body = body.with_part("muscle", kata.Part(points, faces, point_ids=list(range(41, 57))))
    params = shape()
    params["insertion"]["point_ids"] = [53, 54, 55, 56]
    bound = kata.muscle_shape(body, "muscle", params)
    moved = kata.deform(bound, displacements={"upper": [[0, 0.1, 0]] * 3})
    np.testing.assert_allclose(moved.part("muscle").positions[8:16, 1], 2.1)
    assert moved.receipt["replay"]["notes"]["muscle:muscle_shape#1"]["peak_move_m"] == pytest.approx(0.1)
