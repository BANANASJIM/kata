from typing import Any

import numpy as np
import pytest

import kata
from tests.synthetic import grid_faces

XS = np.linspace(-0.2, 0.2, 41)
YS = np.linspace(0.0, 0.5, 51)
SKIN_Z = 0.05
CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
BOX_FACES = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
             [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]  # fmt: skip


def box(low: list[float], high: list[float]) -> kata.Part:
    return kata.Part(np.array(low) + CORNERS * (np.array(high) - low), BOX_FACES)


def chest(shape_z: np.ndarray) -> kata.Character:
    points = np.array([[x, y, SKIN_Z] for y in YS for x in XS])
    faces = grid_faces(len(YS), len(XS))
    character = kata.Character().with_part("skin_torso", kata.Part(points, faces))
    character = character.with_part("shape", kata.Part(points + np.outer(shape_z, [0, 0, 1]), faces))
    for n in range(2, 7):
        y = 0.40 - 0.03 * n
        for side, sign in (("L", 1), ("R", -1)):
            low, high = sorted((0.02 * sign, 0.12 * sign))
            character = character.with_part(
                f"bone_rib{n}_{side}", box([low, y - 0.005, -0.02], [high, y + 0.005, 0.02])
            )
    character = character.with_part("bone_manubrium", box([-0.02, 0.33, -0.02], [0.02, 0.38, 0.02]))
    character = character.with_part("bone_sternum_body", box([-0.02, 0.2, -0.02], [0.02, 0.33, 0.02]))
    return character.with_part("muscle_pad", box([0.04, 0.22, 0.03], [0.12, 0.34, 0.045]))


def bump(height: float) -> np.ndarray:
    points = np.array([[x, y] for y in YS for x in XS])
    return height * np.exp(-((points - [0.08, 0.28]) ** 2).sum(1) / 0.03**2)


def readings(edit: kata.Edit) -> dict[str, Any]:
    return {r["name"]: r["actual"] for r in edit.receipt["checks"] + edit.receipt["effects"]}


def test_module_takes_the_shape_inside_a_seam_that_stays_on_the_skin() -> None:
    character = chest(bump(0.03))
    edit = kata.chest_mount(character, "breast", "skin_torso", "shape")
    module, r = edit.part("breast"), edit.receipt
    checks = readings(edit)
    assert checks["seam is one closed loop"]
    assert checks["module vertices inside the wall"] == checks["module faces crossing the wall"] == 0
    assert checks["sharpest crease added over the flat skin"] < 45
    seam = np.asarray(module.attributes["chest.seam"])[:, 0]
    points = np.asarray(module.positions)
    assert np.allclose(points[seam >= 0, 2], SKIN_Z, atol=1e-4)
    assert points[:, 2].max() == pytest.approx(SKIN_Z + 0.03, abs=1e-3)
    ids = np.asarray(module.point_ids)
    assert [int(ids[seam == n][0]) for n in range(int(seam.max()) + 1)] == r["seam"]["point_ids"]
    assert r["seam"]["name"] == "torso.chest"


def test_a_dent_into_the_muscle_is_pushed_off_with_the_seam_held() -> None:
    edit = kata.chest_mount(chest(-bump(0.02)), "breast", "skin_torso", "shape")
    assert readings(edit)["module vertices inside the wall"] == 0
    assert readings(edit)["pushed off the wall"] > 5
    assert edit.receipt["walls"]["muscle_pad"]["clearance_m"] >= 0.0019
    seam = np.asarray(edit.part("breast").attributes["chest.seam"])[:, 0]
    assert np.allclose(np.asarray(edit.part("breast").positions)[seam >= 0, 2], SKIN_Z, atol=1e-4)


def test_a_crease_the_shape_brings_is_reported_and_softened() -> None:
    points = np.array([[x, y] for y in YS for x in XS])
    plateau = 0.03 * (np.abs(points - [0.08, 0.28]) < 0.03).all(1)
    checks = readings(kata.chest_mount(chest(plateau), "breast", "skin_torso", "shape"))
    assert checks["sharpest crease the shape brings"] > 60
    assert checks["softened"] > 0
    assert checks["sharpest crease added over the flat skin"] < checks["sharpest crease the shape brings"]


def test_replaying_with_another_footprint_matches_a_fresh_call() -> None:
    character = chest(bump(0.03))
    edit = kata.chest_mount(character, "breast", "skin_torso", "shape")
    step = kata.recipe(edit, "breast")["steps"][-1]["step"]
    tighter = {"moving_mm": 1.0}
    replayed = kata.revise(edit, "breast", step, {"footprint": tighter})
    fresh = kata.chest_mount(character, "breast", "skin_torso", "shape", footprint=tighter)
    assert len(replayed.part("breast").indices) < len(edit.part("breast").indices)
    np.testing.assert_array_equal(replayed.part("breast").positions, fresh.part("breast").positions)
