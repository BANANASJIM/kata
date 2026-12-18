from typing import Any

import numpy as np
import pytest

import kata

SHEET = {"kind": "membrane", "tension_n_m": 2.0, "area_n_m": 5.0}
SIDE = 5
CENTRE = (SIDE * SIDE) // 2
SPLIT_ID = 200


def dome() -> tuple[np.ndarray, list[list[int]], list[int]]:
    """A 0.1 m square sheet bulging 1 mm at its centre, two triangles per cell."""
    xs = np.linspace(0, 0.1, SIDE)
    points = np.array([[x, y, 0.2 * x * (0.1 - x) + 0.2 * y * (0.1 - y)] for y in xs for x in xs], dtype=np.float32)
    faces = []
    for j in range(SIDE - 1):
        for i in range(SIDE - 1):
            a, b, c, d = j * SIDE + i, j * SIDE + i + 1, (j + 1) * SIDE + i + 1, (j + 1) * SIDE + i
            faces += [[a, b, c], [a, c, d]]
    return points, faces, list(range(100, 100 + SIDE * SIDE))


def film(part: kata.Part) -> kata.Character:
    return kata.soft_body(kata.Character().with_part("film", part), "film", SHEET).value


def press(character: kata.Character, **body: float) -> dict[str, Any]:
    part = character.part("film")
    points, ids = part.positions, part.point_ids.tolist()
    edge = [
        ids[k]
        for k in range(len(ids))
        if min(points[k, 0], points[k, 1], 0.1 - points[k, 0], 0.1 - points[k, 1]) < 1e-6
    ]
    settings = {"fixed": edge, "loads_n": {str(100 + CENTRE): [0.0, 0.0, -0.01]}} | body
    return kata.soft_solve(
        character, {"bodies": {"film": settings}, "contacts": [], "iterations": 200, "tolerance_n": 1e-7}
    )


def split_dome() -> kata.Part:
    """The dome with one inside triangle split at its middle point into three faces around a new point."""
    points, faces, ids = dome()
    a, b, c = faces.pop(10)
    middle = len(points)
    points = np.vstack([points, points[[a, b, c]].mean(0)])
    faces += [[a, b, middle], [b, c, middle], [c, a, middle]]
    return kata.Part(points, faces, point_ids=[*ids, SPLIT_ID])


def apex(result: dict[str, Any]) -> float:
    z: float = result["bodies"]["film"]["positions_m"][CENTRE][2]
    return z


def test_bending_holds_a_dome_that_a_bare_membrane_lets_snap_through() -> None:
    points, faces, ids = dome()
    character = film(kata.Part(points, faces, point_ids=ids))
    bare, off, stiff = press(character), press(character, bending_nm=0.0), press(character, bending_nm=1e-4)
    assert bare["progress"]["converged"]
    assert stiff["progress"]["converged"]
    assert off["bodies"]["film"]["positions_m"] == bare["bodies"]["film"]["positions_m"]
    assert apex(bare) < -0.01
    assert -0.002 < apex(stiff) < 0.001


def test_bending_refuses_caps_until_flip_caps_opens_them() -> None:
    part = split_dome()
    with pytest.raises(kata.KataError, match=rf"film: bending_nm: 3 edges .*point IDs \[{SPLIT_ID}\]; flip_caps"):
        press(film(part), bending_nm=1e-4)
    opened, report = kata.flip_caps(part)
    assert report["caps"] == [SPLIT_ID]
    assert report["opened"] == report["kept"] == []
    assert report["hinge_faults"] == 0
    [flip] = report["flips"]
    assert flip["cap"] == SPLIT_ID
    assert SPLIT_ID in flip["added"]
    assert sorted(report["faces"]) == sorted(flip["faces"])
    np.testing.assert_array_equal(opened.point_ids, part.point_ids)
    np.testing.assert_array_equal(opened.positions, part.positions)
    np.testing.assert_array_equal(opened.face_ids, part.face_ids)
    unchanged = np.setdiff1d(np.arange(len(part.indices)), report["faces"])
    np.testing.assert_array_equal(opened.indices[unchanged], part.indices[unchanged])
    assert press(film(opened), bending_nm=1e-4)["progress"]["converged"]


def test_bending_needs_a_nonnegative_stiffness_on_a_membrane() -> None:
    points, faces, ids = dome()
    character = film(kata.Part(points, faces, point_ids=ids))
    with pytest.raises(kata.KataError, match="bending_nm must be nonnegative"):
        press(character, bending_nm=-1.0)
    pad = kata.Part(
        np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32),
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        point_ids=[1, 2, 3, 4],
    )
    solid = kata.soft_body(
        kata.Character().with_part("pad", pad), "pad", {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0}
    )
    volume = {"cells": [[0, 1, 2, 3]], "fiber": [0, 0, 1], "stretch": 1.0}
    settings = {
        "bodies": {"pad": {"fixed": [1, 2, 3], "volume": volume, "bending_nm": 1e-4}},
        "contacts": [],
        "iterations": 50,
    }
    with pytest.raises(kata.KataError, match="bending_nm requires a membrane"):
        kata.soft_solve(solid.value, settings | {"tolerance_n": 1e-6})
