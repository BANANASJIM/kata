"""Correspondence and clearance on thin, folded and coarse surfaces."""

from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import deform, mesh, skin
from tests.algorithms.test_deform import _closed_box_obstacle

_FRONT = 2**63 + 123
_BACK = 2**64 - 1


def _walls() -> Geometry:
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    return Geometry.polygons(
        [[x, y, z] for z in (-0.002, 0.0) for x, y in corners],
        [[3, 2, 1, 0], [4, 5, 6, 7]],
        4,
        face_ids=[_BACK, _FRONT],
    ).replace(face={"region/front": [False, True]})


def test_closest_points_searches_past_nearer_opposite_wall() -> None:
    g = _walls()
    points = [[0.5, -0.5, -0.0019], [-0.5, 0.5, -0.0019]]
    nearest = skin.closest_points(g, points)
    assert nearest["face"].dtype == np.uint64
    assert nearest["face"].tolist() == [_BACK, _BACK]
    assert nearest["matched"].dtype == np.bool_
    assert nearest["matched"].tolist() == [True, True]
    for region in (None, "front"):
        hits = skin.closest_points(
            g, points, normals=[[0, 0, 2]] * 2, max_angle_deg=60, max_distance_m=0.002, region=region
        )
        assert hits["matched"].dtype == np.bool_
        assert hits["matched"].all()
        assert hits["face"].tolist() == [_FRONT, _FRONT]
        assert hits["triangle"].tolist() == [2, 3]
        np.testing.assert_allclose(hits["point"][:, :2], np.asarray(points)[:, :2])
        np.testing.assert_allclose(hits["point"][:, 2], 0)
        np.testing.assert_allclose(hits["distance"], 0.0019)
        np.testing.assert_allclose(hits["signed_distance"], -0.0019)
        np.testing.assert_allclose(hits["barycentric"].sum(axis=1), 1)


def test_closest_points_ngon_and_misses_keep_query_rows() -> None:
    g = Geometry.polygons(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [0, 2, 0], [-1, 1, 0]],
        [0, 1, 2, 3, 4],
        5,
        face_ids=[_FRONT],
    )
    hits = skin.closest_points(
        g,
        [[0.5, 0, 0.25], [0, 0, 0.5], [-0.75, 0.75, 0.125], [0.0, 0.0, 0.0]],
        normals=[[0, 0, 1]] * 3 + [[0, 0, -1]],
        max_distance_m=0.25,
    )
    assert hits["matched"].tolist() == [True, False, True, False]
    assert hits["triangle"].tolist() == [0, np.iinfo(np.uint32).max, 2, np.iinfo(np.uint32).max]
    assert hits["face"].tolist() == [_FRONT, np.iinfo(np.uint64).max] * 2
    for field in ("point", "barycentric", "distance", "signed_distance"):
        assert np.isnan(hits[field][~hits["matched"]]).all()


def test_distance_only_angle_only_and_inclusive_limits() -> None:
    g = _walls()
    points = [[0, 0, -0.002]]
    hit = skin.closest_points(g, points, max_distance_m=0)
    assert hit["matched"].tolist() == [True]
    assert hit["face"].tolist() == [_BACK]
    normal = [[0, 0, 1]]
    assert skin.closest_points(g, points, normals=normal)["face"].tolist() == [_FRONT]
    assert skin.closest_points(g, points, normals=normal, max_angle_deg=180)["face"].tolist() == [_BACK]
    assert not skin.closest_points(g, points, normals=normal, max_distance_m=0.001)["matched"].any()
    assert not skin.closest_points(g, points, normals=[[1, 0, 0]], max_angle_deg=60)["matched"].any()
    assert skin.closest_points(g, points, normals=normal, max_angle_deg=0, max_distance_m=0.002)["matched"].all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"points": [[0, np.nan, 0]]}, "points"),
        ({"normals": [[np.nan, 0, 0]]}, "normals"),
        ({"normals": [[0, 0, 0]]}, "normals"),
        ({"normals": [[0, 0, 1]] * 2}, "normals"),
        ({"max_angle_deg": 60}, "normals"),
        ({"normals": [[0, 0, 1]], "max_angle_deg": np.nan}, "max_angle_deg"),
        ({"normals": [[0, 0, 1]], "max_angle_deg": 181}, "max_angle_deg"),
        ({"max_distance_m": np.nan}, "max_distance_m"),
        ({"max_distance_m": np.inf}, "max_distance_m"),
        ({"max_distance_m": -1}, "max_distance_m"),
    ],
)
def test_closest_points_invalid_queries(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        skin.closest_points(_walls(), **{"points": [[0, 0, 0]], **kwargs})


def _floor() -> Geometry:
    return Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [0, 1, 2, 3], 4)


@pytest.mark.parametrize("connected", [True, False])
def test_clearance_preserves_stacked_layers_and_fold_returns(*, connected: bool) -> None:
    cross_section = [(-1, -4), (1, -4), (1, -2), (-1, -2), (-1, 0), (1, 0)]
    sheet = Geometry.polygons(
        [[x * 0.04, y, z * 0.001] for x, z in cross_section for y in (-0.03, 0.03)],
        [[i, i + 2, i + 3, i + 1] for i in range(0, 10, 2 if connected else 4)],
        4,
    )
    out, report = deform.resolve_clearance(sheet, _floor(), clearance_m=0.003)
    assert any("open" in warning and "winding" in warning for warning in report["warnings"])
    assert report["penetrating_after"] == report["crossing_pairs_after"] == 0
    assert report["self_crossing_pairs_after"] == report["self_crossing_pairs_introduced"] == 0
    assert not len(mesh.intersecting_faces(out)["crossing"])
    z = out.point["position"][:, 2]
    assert z.min() >= 0.003
    np.testing.assert_allclose(np.diff(z.reshape(3, -1), axis=0), 0.002, atol=1e-6)
    np.testing.assert_allclose(out.point["position"][:, :2], sheet.point["position"][:, :2], atol=1e-6)


@pytest.mark.parametrize("inner_size", [0.02, 0.08])
def test_clearance_keeps_gap_when_vertices_land_inside_other_faces(inner_size: float) -> None:
    outer_size = 0.1 - inner_size
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    layers = Geometry.polygons(
        [[s * x, s * y, z] for s, z in [(inner_size, -0.004), (outer_size, -0.002)] for x, y in corners],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
    )
    out, report = deform.resolve_clearance(layers, _floor(), clearance_m=0.003)
    z = out.point["position"][:, 2]
    np.testing.assert_allclose(z[4:] - z[:4], 0.002, atol=1e-6)
    assert report["self_crossing_pairs_after"] == 0


def test_clearance_counts_polygon_pairs_when_no_vertex_needs_a_push() -> None:
    cloth = Geometry.polygons([[-2, -2, 0], [2, -2, 0], [0, 2, 0]], [0, 1, 2])
    box = _closed_box_obstacle((-0.2, -0.3, -0.4), (0.3, 0.2, 0.4))
    out, report = deform.resolve_clearance(cloth, box)
    assert report["moved_points"] == report["penetrating_after"] == 0
    assert report["crossing_pairs_after"] == len(mesh.intersecting_faces(out, box)["crossing"]) == 4
    assert any("4 crossing face pairs" in warning for warning in report["warnings"])
    assert not any("open" in warning for warning in report["warnings"])


def test_clearance_distinguishes_introduced_and_inherited_self_crossings() -> None:
    cloth = Geometry.polygons(
        [
            [-0.2, -0.2, -0.002],
            [0.2, -0.2, -0.002],
            [0, 0.2, -0.002],
            [0.04, -0.04, 0.001],
            [0.04, 0.04, 0.001],
            [0.04, 0, 0.006],
            [-0.04, -0.04, -0.004],
            [-0.04, 0.04, -0.004],
            [-0.04, 0, 0.001],
        ],
        np.arange(9),
        face_ids=[42, 73, 5],
    )
    out, report = deform.resolve_clearance(cloth, _floor(), ids=[0, 1, 2], clearance_m=0.003)
    diff = mesh.intersecting_faces_diff(cloth, out, touch=0)["crossing"]
    assert diff["introduced"] == [[42, 73]]
    assert diff["resolved"] == [[5, 42]]
    assert report["self_crossing_pairs_before"] == report["self_crossing_pairs_after"] == 1
    assert report["self_crossing_pairs_introduced"] == 1
    assert any("introduced 1 self-crossing" in warning for warning in report["warnings"])


def test_clearance_reports_inversion_against_fixed_point() -> None:
    cloth = Geometry.polygons([[-0.1, 0, -0.001], [0.1, 0, -0.001], [0, 0, 0.001]], [0, 1, 2])
    out, report = deform.resolve_clearance(cloth, _floor(), ids=[0, 1], clearance_m=0.003)
    np.testing.assert_array_equal(out.point["position"][2], cloth.point["position"][2])
    assert report["folds"]["inverted"] == 1
    assert report["folds"]["faces"]["rest"] == [0]
    assert any("1 inverted" in warning for warning in report["warnings"])
