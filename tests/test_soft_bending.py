from typing import Any

import numpy as np
import pytest

from kata import legacy as kata

SHEET = {"kind": "membrane", "tension_n_m": 2.0, "area_n_m": 5.0}
SIDE = 5
CENTRE = (SIDE * SIDE) // 2
SPLIT_ID = 200


def dome(side: int = SIDE) -> tuple[np.ndarray, list[list[int]], list[int]]:
    """A 0.1 m square sheet bulging at its centre, two triangles per cell."""
    xs = np.linspace(0, 0.1, side)
    points = np.array([[x, y, 0.2 * x * (0.1 - x) + 0.2 * y * (0.1 - y)] for y in xs for x in xs], dtype=np.float32)
    faces = []
    for j in range(side - 1):
        for i in range(side - 1):
            a, b, c, d = j * side + i, j * side + i + 1, (j + 1) * side + i + 1, (j + 1) * side + i
            faces += [[a, b, c], [a, c, d]]
    return points, faces, list(range(100, 100 + side * side))


def split(
    points: np.ndarray, faces: list[list[int]], ids: list[int], which: int, new_id: int
) -> tuple[np.ndarray, list[list[int]], list[int]]:
    """Split face `which` at its middle point; its three new faces go last."""
    a, b, c = faces.pop(which)
    middle = len(points)
    points = np.vstack([points, points[[a, b, c]].mean(0)]).astype(np.float32)
    return points, [*faces, [a, b, middle], [b, c, middle], [c, a, middle]], [*ids, new_id]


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
    points, faces, ids = split(*dome(), 10, SPLIT_ID)
    return kata.Part(points, faces, point_ids=ids)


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
    assert report["kept"] == []
    assert report["finished"]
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


def test_flip_caps_keeps_a_cap_whose_only_flip_would_fold_a_face_over() -> None:
    # Cap 14 in triangle 11 12 13, whose other sides are boundary; across 11-12, point 15 makes the quad concave.
    points = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.3, 0], [2, -0.1, 0]], dtype=np.float32)
    part = kata.Part(points, [[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4]], point_ids=[11, 12, 13, 14, 15])
    kept, report = kata.flip_caps(part)
    assert (report["flips"], report["kept"], report["finished"], report["hinge_faults"]) == ([], [14], False, 3)
    np.testing.assert_array_equal(kept.indices, part.indices)


def test_flip_caps_opens_a_triangle_split_twice_beside_the_boundary_in_one_call() -> None:
    # Face 10 of a 7 x 7 grid has a boundary edge; split it, then split again the new face on that edge.
    points, faces, ids = split(*dome(7), 10, 10010)
    points, faces, ids = split(points, faces, ids, len(faces) - 3, 90010)
    part = kata.Part(points, faces, point_ids=ids)
    opened, report = kata.flip_caps(part)
    assert report["caps"] == [90010]
    assert (report["kept"], report["finished"], report["hinge_faults"]) == ([], True, 0)
    assert [flip["cap"] for flip in report["flips"]] == [90010, 10010]
    press(film(opened), bending_nm=1e-4)


def test_seam_copies_are_named_before_hinges() -> None:
    # Give the split dome's middle point a copy on one of its faces: the weld check speaks first.
    part = split_dome()
    points, faces = part.positions, part.indices.copy()
    faces[-1, 2] = len(points)
    copied = kata.Part(np.vstack([points, points[-1:]]), faces, point_ids=[*part.point_ids.tolist(), SPLIT_ID])
    with pytest.raises(kata.KataError, match="weld seam copies"):
        press(film(copied), bending_nm=1e-4)


def test_bending_on_a_rigid_part_is_refused() -> None:
    points, faces, ids = dome()
    character = kata.Character().with_part("film", kata.Part(points, faces, point_ids=ids))
    settings = {"bodies": {"film": {"bending_nm": 1e-4}}, "contacts": [], "iterations": 50, "tolerance_n": 1e-6}
    with pytest.raises(kata.KataError, match="film: bending_nm requires a membrane"):
        kata.soft_solve(character, settings)
