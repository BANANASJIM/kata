"""Loose polygon pieces can be identified and kept without welding the result."""

from pathlib import Path

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, source
from tests.core import toy


def _split() -> kata.Geometry:
    # The isolated triangle is listed first but has later point rows than the two halves of the square.
    g = kata.Geometry.polygons(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [2, 0, 1],
            [3, 0, 1],
            [3, 1, 1],
            [9, 9, 9],
        ],
        [[6, 7, 8], [3, 4, 5], [0, 1, 2]],
        face_ids=[2**63 + 2, 8, 19],
    )
    return g.replace(point={"tag": np.arange(10)}, corner={"uv": np.arange(18).reshape(9, 2)})


def test_pieces_describe_the_original_rows_and_keep_both_sides_of_a_split() -> None:
    g = _split()
    assert mesh.pieces(g) == [
        {"piece": 0, "faces": 2, "points": 6, "min_m": [0, 0, 0], "max_m": [1, 1, 0]},
        {"piece": 1, "faces": 1, "points": 3, "min_m": [2, 0, 1], "max_m": [3, 1, 1]},
    ]
    square, report = mesh.extract_faces(g, pieces=0)
    assert report["faces"] == [3, 2]
    assert square.point["tag"].tolist() == list(range(6))
    assert square.face["id"].tolist() == [8, 19]
    np.testing.assert_array_equal(square.corner["uv"], g.corner["uv"][3:])
    assert len(mesh.pieces(square, split_seams=True)) == 2


def test_piece_numbers_break_ties_by_point_row_and_work_in_a_recipe(tmp_path: Path) -> None:
    g = _split()
    assert [p["faces"] for p in mesh.pieces(g, split_seams=True)] == [1, 1, 1]
    lib = toy.library(tmp_path)
    model = lib.add("part", g, kind="geometry", **toy.ABOUT)
    c = kata.Character(lib).apply(source.load, "g", value=model)
    c = c.apply(mesh.extract_faces, "g", pieces=[2, 0], split_seams=True)
    out = c["g"]
    assert isinstance(out, kata.Geometry)
    assert out.face["id"].tolist() == [2**63 + 2, 19]
    revised = c.revise("extract_faces", pieces=1)["g"]
    assert isinstance(revised, kata.Geometry)
    assert revised.face["id"].tolist() == [8]


def test_weld_on_a_grid_joins_split_pieces_without_snapping_the_skin() -> None:
    g = _split()
    points = g.point["position"].copy()
    points[[1, 2], 2] = -2e-6
    points[[3, 5], 2] = 2e-6
    g = g.replace(point={"position": points})
    exact, _ = mesh.weld(g)
    assert len(mesh.pieces(exact)) == 3
    fine, _ = mesh.weld(g, grid_m=1e-320)
    np.testing.assert_array_equal(fine.point["id"], exact.point["id"])

    joined, _ = mesh.weld(g, grid_m=1e-5)
    square, _ = mesh.extract_faces(joined, pieces=0)
    assert square.face["id"].tolist() == [8, 19]
    assert square.point["tag"].tolist() == [0, 1, 2, 4]
    np.testing.assert_array_equal(square.point["position"], points[[0, 1, 2, 4]])
    np.testing.assert_array_equal(square.corner["uv"], g.corner["uv"][3:])
    assert len(mesh.pieces(square, split_seams=True)) == 1

    points[[3, 5], 2] = 6e-6
    apart, _ = mesh.weld(g.replace(point={"position": points}), grid_m=1e-5)
    assert len(mesh.pieces(apart)) == 3


def test_weld_reports_a_collapsed_polygon_once_by_stable_id() -> None:
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1e-6, 0], [0, 0, 1], [0, 1, 0]],
        [0, 1, 2, 3, 0, 3, 4],
        [4, 3],
        face_ids=[2**63 + 1, 5],
    )
    welded, report = mesh.weld(g, grid_m=1e-5)
    assert report["degenerate_faces"] == 1
    assert report["degenerate_face_ids"] == [2**63 + 1]
    assert welded.face["id"].tolist() == g.face["id"].tolist()


def test_pieces_use_shared_points_in_mixed_polygons() -> None:
    g = kata.Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 1, 0], [2, 2, 0]],
        [0, 1, 2, 3, 2, 4, 5],
        [4, 3],
    )
    assert [p["faces"] for p in mesh.pieces(g, split_seams=True)] == [2]
    assert mesh.pieces(toy.points(1)) == []


def test_piece_selection_errors() -> None:
    g = _split()
    with pytest.raises(ValueError, match=r"no piece 2.*found 2.*split_seams=False"):
        mesh.extract_faces(g, pieces=2)
    with pytest.raises(ValueError, match="at least one"):
        mesh.extract_faces(g, pieces=[])
    with pytest.raises(ValueError, match="exactly one"):
        mesh.extract_faces(g, pieces=0, faces=[8])
    with pytest.raises(ValueError, match="split_seams applies only"):
        mesh.extract_faces(g, region="side", split_seams=True)
    with pytest.raises(TypeError, match="pieces"):
        mesh.extract_faces(g, pieces=[True])


def test_projected_piece_area_preserves_ids_and_uses_winding() -> None:
    pts = [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]]
    g = kata.Geometry.polygons(pts + pts, [0, 1, 2, 3, 4, 6, 5, 4, 7, 6], [4, 3, 3])
    g = g.replace(corner={"normal": np.tile([0.0, 0.0, 1.0], (10, 1))})
    back, front = mesh.pieces(g, split_seams=True, toward=[0, 0, 5])
    assert back["piece"] == 0
    assert front["piece"] == 1
    assert (back["front_m2"], back["back_m2"], back["area_m2"]) == (0, 2, 2)
    assert (front["front_m2"], front["back_m2"], front["area_m2"]) == (2, 0, 2)
    kept, _ = mesh.extract_faces(g, pieces=front["piece"], split_seams=True)
    assert kept.face["size"].tolist() == [4]
    (joined,) = mesh.pieces(g, toward=[0, 0, -1])
    assert (joined["front_m2"], joined["back_m2"], joined["area_m2"]) == (2, 2, 4)
    (side,) = mesh.pieces(g, toward=[1, 0, 0])
    assert side["front_m2"] == side["back_m2"] == 0


def test_projected_area_handles_tilt_and_empty_pieces() -> None:
    g = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 1], [2, 0, 0]], [[0, 1, 2], [0, 1, 3]])
    (part,) = mesh.pieces(g, toward=[0, 1, 0])
    assert part["area_m2"] == pytest.approx(2**-0.5)
    assert (part["front_m2"], part["back_m2"]) == (0, 0.5)
    assert mesh.pieces(toy.points(1), toward=[1, 0, 0]) == []
    with pytest.raises(ValueError, match="nonzero"):
        mesh.pieces(g, toward=[0, 0, 0])
