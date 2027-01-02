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
    assert mesh.intersecting_faces(cloth, touch=0)["crossing"].tolist() == [[5, 42]]
    assert mesh.intersecting_faces(out, touch=0)["crossing"].tolist() == [[42, 73]]
    assert report["self_crossing_pairs_before"] == report["self_crossing_pairs_after"] == 1
    assert report["self_crossing_pairs_introduced"] == 1
    (warning,) = (text for text in report["warnings"] if "introduced 1 self-crossing" in text)
    assert "cage_topology(after, start=before)" in warning
    assert "shallow ones as touching" in warning


@pytest.mark.parametrize("face_id", [42, 2**63 + 99])
def test_clearance_reports_inversion_against_fixed_point(face_id: int) -> None:
    cloth = Geometry.polygons([[-0.1, 0, -0.001], [0.1, 0, -0.001], [0, 0, 0.001]], [0, 1, 2], face_ids=[face_id])
    out, report = deform.resolve_clearance(cloth, _floor(), ids=[0, 1], clearance_m=0.003)
    np.testing.assert_array_equal(out.point["position"][2], cloth.point["position"][2])
    assert report["folds"]["inverted"] == 1
    assert report["folds"]["faces"]["rest"] == [face_id]
    assert list(mesh.locate(out, report["folds"]["faces"]["rest"])[0]["faces"]) == [face_id]
    assert any("1 inverted" in warning for warning in report["warnings"])


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("angle", [0.0, 0.01])
def test_tilted_normal_cone_includes_parallel_and_rejects_outside(angle: float, *, fallback: bool) -> None:
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, -1]]
    faces = [[0, 1, 2]]
    if fallback:
        vertices += [[0, 0, 1], [1, 0, 1], [0, 1, 0]]
        faces.append([5, 4, 3])
    wall = Geometry.polygons(vertices, faces, face_ids=[42, 73][: len(faces)])
    point = [0.25, 0.25, 0.75 if fallback else -0.25]
    if fallback:
        assert skin.closest_points(wall, [point])["face"].item() == 73
    angles = np.radians([0, angle * 0.99, angle + 0.0001])
    normals = np.column_stack([np.sqrt(2) * np.tan(angles), np.ones((len(angles), 2))])
    hits = skin.closest_points(wall, [point] * len(angles), normals=normals, max_angle_deg=angle)
    assert hits["matched"].tolist() == [True, True, False]
    assert hits["face"][:2].tolist() == [42, 42]


def test_zero_reach_accepts_coplanar_point_but_not_off_plane_or_outside() -> None:
    face = Geometry.polygons([[-2, -2, 0], [2, -2, 0], [0, 2, 0]], [0, 1, 2])
    points = [[0.1, 0.1, 0.0], [0.1, 0.1, 1e-8], [0.1, 0.1, -1e-8], [2.0, 2.0, 0.0]]
    hits = skin.closest_points(face, points, max_distance_m=0.0)
    assert hits["matched"].tolist() == [True, False, False, False]
    np.testing.assert_array_equal(hits["point"][0], np.asarray(points[0], dtype=np.float32))
    assert hits["distance"][0] == 0.0


def test_empty_query_batch_needs_three_columns() -> None:
    empty = np.empty((0, 3))
    for normals in (None, empty):
        hits = skin.closest_points(_walls(), empty, normals=normals)
        assert hits["point"].shape == hits["barycentric"].shape == (0, 3)
        for key in ("matched", "triangle", "face", "distance", "signed_distance"):
            assert hits[key].shape == (0,)
    with pytest.raises(ValueError, match=r"points.*shape"):
        skin.closest_points(_walls(), [])


@pytest.mark.parametrize("connected", [True, False])
@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("right", [20, 50])
def test_wider_top_cannot_pass_through_linked_pleats(*, connected: bool, closed: bool, right: int) -> None:
    obstacle = _closed_box_obstacle((-0.5, -0.5, -0.5), (0.5, 0.5, 0.0)) if closed else _floor()
    section = [(-20, -6), (20, -6), (20, -4), (-20, -4), (-50, -2), (right, -2)]
    cloth = Geometry.polygons(
        [[x * 0.001, y, z * 0.001] for x, z in section for y in (-0.02, 0.02)],
        [[i, i + 2, i + 3, i + 1] for i in range(0, 10, 2 if connected else 4)],
        4,
    )
    out, report = deform.resolve_clearance(cloth, obstacle, clearance_m=0.003)
    z = out.point["position"][:, 2].reshape(3, 4)
    np.testing.assert_allclose(np.diff(z, axis=0), 0.002, atol=1e-6)
    assert z.min() >= 0.003
    assert report["self_crossing_pairs_after"] == report["crossing_pairs_after"] == 0
    assert not len(mesh.intersecting_faces(out, touch=0)["crossing"])


@pytest.mark.parametrize("offset", [0.0, 0.025])
def test_overlapping_rectangles_without_overlapping_corners_keep_gap(offset: float) -> None:
    cloth = Geometry.polygons(
        [
            [x * s + dx, y * t, z]
            for s, t, z, dx in [(0.02, 0.05, -0.006, offset), (0.05, 0.02, -0.004, 0.0)]
            for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ],
        np.arange(8),
        4,
    )
    out, _ = deform.resolve_clearance(cloth, _floor(), clearance_m=0.003)
    z = out.point["position"][:, 2]
    np.testing.assert_allclose(z[4:] - z[:4], 0.002, atol=1e-6)


def test_clearance_audits_unchanged_cloth_without_usable_obstacles() -> None:
    cloth = Geometry.polygons(
        [[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, -0.4, -0.5], [0, 0.4, -0.5], [0, 0, 0.5]], np.arange(6)
    )
    out, report = deform.resolve_clearance(cloth, Geometry.polygons([[0, 0, 0]], []))
    assert report["obstacles_checked"] == report["moved_points"] == report["self_crossing_pairs_introduced"] == 0
    assert report["self_crossing_pairs_before"] == report["self_crossing_pairs_after"] == 1
    assert any("self-crossing" in msg for msg in report["warnings"])
    np.testing.assert_array_equal(out.point["position"], cloth.point["position"])


def test_clearance_fold_ids_follow_fan_triangles_and_kinds() -> None:
    cloth = Geometry.polygons(
        [[-0.1, 0, -0.001], [0.1, 0, -0.001], [0.1, 0, 0.001], [-0.1, 0, 0.001]],
        [0, 1, 2, 3],
        4,
        face_ids=[_FRONT],
    )
    out, report = deform.resolve_clearance(cloth, _floor(), ids=[0, 1], clearance_m=0.003)
    folds = report["folds"]
    assert folds["inverted"] == 2
    assert folds["kinds"]["rest"] == ["inverted", "inverted"]
    assert folds["faces"]["rest"] == [_FRONT, _FRONT]
    assert list(mesh.locate(out, folds["faces"]["rest"])[0]["faces"]) == [_FRONT]


def test_one_aligned_edge_does_not_hide_the_rest_of_an_overlapping_face() -> None:
    corners = [(-0.02, -0.02), (0.02, -0.02), (0.02, 0.02), (-0.02, 0.02)]
    wider = [(-0.02, -0.02), (0.05, -0.02), (0.05, 0.02), (-0.02, 0.02)]
    cloth = Geometry.polygons(
        [[x, y, z] for z, xy in [(-0.006, corners), (-0.004, corners), (-0.002, wider)] for x, y in xy],
        np.arange(12),
        4,
    )
    out, report = deform.resolve_clearance(cloth, _floor(), clearance_m=0.003)
    np.testing.assert_allclose(np.diff(out.point["position"][:, 2].reshape(3, 4), axis=0), 0.002, atol=1e-6)
    assert report["self_crossing_pairs_after"] == 0


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("widths", [(20, 30, 50), (20, 30, 50, 70, 90)])
@pytest.mark.parametrize("reverse", [False, True])
def test_staggered_sheets_transmit_pushes_to_clear_layers(
    *, closed: bool, widths: tuple[int, ...], reverse: bool
) -> None:
    obstacle = _closed_box_obstacle((-0.5, -0.5, -0.5), (0.5, 0.5, 0)) if closed else _floor()
    heights = np.arange(len(widths)) * 2 - 0.5
    points = [
        [x * r, y * r, z] for r, z in zip(widths, heights, strict=True) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    faces = np.arange(len(points)).reshape(-1, 4)
    cloth = Geometry.polygons(np.asarray(points) * 0.001, faces[::-1] if reverse else faces, 4)
    out, report = deform.resolve_clearance(cloth, obstacle, clearance_m=0.003)
    z = out.point["position"][:, 2].reshape(-1, 4)
    np.testing.assert_allclose(np.diff(z, axis=0), 0.002, atol=1e-6)
    assert z.min() >= 0.003
    assert report["moved_points"] == len(points)
    assert report["self_crossing_pairs_after"] == report["penetrating_after"] == 0


def test_raised_edge_does_not_relay_a_whole_face_push_sideways() -> None:
    points = [
        [x, y, z]
        for xs, width, z in [
            ((-0.05, -0.01), 0.02, -0.0005),
            ((-0.06, 0.0, 0.12), 0.03, 0.0015),
            ((0.1, 0.115), 0.015, 0.0035),
        ]
        for x in xs
        for y in (-width, width)
    ]
    cloth = Geometry.polygons(points, [[i, i + 2, i + 3, i + 1] for i in (0, 4, 6, 10)], 4)
    out, report = deform.resolve_clearance(cloth, _floor(), clearance_m=0.003, falloff_m=0, smooth_iters=0)
    z = out.point["position"][:, 2]
    np.testing.assert_allclose(z[4:8] - z[:4], 0.002, atol=1e-6)
    np.testing.assert_array_equal(out.point["position"][10:], cloth.point["position"][10:])
    assert report["self_crossing_pairs_after"] == 0


@pytest.mark.parametrize("neighbor", [False, True])
@pytest.mark.parametrize("filtered", [False, True])
def test_exact_contact_wins_over_closer_rounded_foot(*, neighbor: bool, filtered: bool) -> None:
    vertices = [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]]
    if neighbor:
        vertices.extend([[0.1, 0.1, 1e-8], [0.1, 0.15, 1e-8], [0.15, 0.1, 1e-8]])
    geom = Geometry.polygons(vertices, np.arange(len(vertices)), face_ids=[42, 43] if neighbor else [42])
    point = np.asarray([[0.1, 0.1, 0]], dtype=np.float32)
    for limit in (0.0, 1e-8, 2e-7, None):
        result = skin.closest_points(geom, point, normals=[[0, 0, 1]] if filtered else None, max_distance_m=limit)
        assert result["matched"].item()
        assert result["face"].item() == 42
        assert result["distance"].item() == 0
        np.testing.assert_array_equal(result["point"], point)


def test_small_tilt_in_first_sheet_does_not_stop_propagation() -> None:
    points = np.array(
        [
            [x * r, y * r, z]
            for r, z in [(20, -0.5), (30, 1.5), (50, 3.5), (70, 5.5)]
            for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ]
    )
    points[1, 2] -= 0.1
    points[3, 2] += 0.1
    cloth = Geometry.polygons(points * 0.001, np.arange(16), 4)
    box = _closed_box_obstacle((-0.5, -0.5, -0.5), (0.5, 0.5, 0))
    out, report = deform.resolve_clearance(cloth, box, clearance_m=0.003)
    gaps = np.diff(out.point["position"][:, 2].reshape(-1, 4), axis=0)
    assert gaps.min() > 0.0018
    assert report["self_crossing_pairs_after"] == 0


def test_attachment_gaps_check_only_declared_points_and_supports() -> None:
    ribbon = Geometry.polygons([[0, 0, 0], [0.1, 0, 0.004], [0, 0.1, 1]], [0, 1, 2], point_ids=[7, 9, 14])
    ribbon = mesh.tag_region(ribbon, "root", line=[7, 9])[0]
    links: dict[str, tuple[str, str | list[int], str | tuple[str, str]]] = {
        "root": ("bow", "root", "shoe"),
        "pin": ("bow", [7], ("shoe", "front")),
        "raised": ("bow", [9], ("shoe", "front")),
    }
    gaps = skin.attachment_gaps({"bow": ribbon, "shoe": _walls()}, links, tolerance_m=0.001)
    assert gaps["root"]["off_ids"] == [9]
    assert gaps["root"]["max_m"] == pytest.approx(0.004)
    assert gaps["root"]["min_m"] == 0
    assert gaps["pin"]["off_ids"] == []
    assert gaps["pin"]["face_ids"].tolist() == [_FRONT]
    assert gaps["raised"]["min_m"] == pytest.approx(0.004)
    with pytest.raises(ValueError, match="absent"):
        skin.attachment_gaps({"bow": ribbon, "shoe": _walls()}, {"absent": ("bow", [], "shoe")}, tolerance_m=0)


def test_attachment_gap_measures_the_width_of_a_tilted_hem() -> None:
    tab = Geometry.polygons([[0, 0, 0.0001], [0.01, 0, 0.0021], [0, 0.01, 0.04]], [0, 1, 2])
    tab = mesh.tag_region(tab, "hem", line=[0, 1])[0]
    parts = {"tab": tab, "wall": _walls()}
    gaps = skin.attachment_gaps(parts, {"hem": ("tab", "hem", "wall")}, tolerance_m=0.0005)
    assert gaps["hem"]["coverage"] == pytest.approx(0.2)
    assert gaps["hem"]["off_ids"] == [1]
    assert gaps["hem"]["worst_point_m"] == pytest.approx([0.01, 0, 0.0021])


def test_attachment_on_one_mesh_needs_a_support_region_even_under_an_alias() -> None:
    coat = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0.5, 0.002]],
        [[0, 1, 2], [1, 0, 3]],
    ).replace(face={"region/base": [True, False]})
    coat = mesh.tag_region(coat, "hem", line=[0, 1])[0]
    parts = {"coat": coat, "alias": coat}
    for target in parts:
        with pytest.raises(ValueError, match=r"tab.*same mesh.*\(.*region\)"):
            skin.attachment_gaps(parts, {"tab": ("coat", [3], target)}, tolerance_m=0)
    support = ("coat", "base")
    gaps = skin.attachment_gaps(
        parts, {"raised": ("coat", [3], support), "sewn": ("coat", "hem", support)}, tolerance_m=0
    )
    assert gaps["raised"]["min_m"] == pytest.approx(0.002)
    assert gaps["sewn"]["max_m"] == 0
    assert gaps["sewn"]["coverage"] == 1
