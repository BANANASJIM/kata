"""Geometric checks independent of the camera projection used by curve_lift."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms.surface import curve_lift, curve_sample

if TYPE_CHECKING:
    from numpy.typing import NDArray

type Pairing = Literal["paired", "epipolar"]


def _front() -> dict[str, Any]:
    return kata.orbit_camera([0, 0, 0], height_m=0.2)


def _side() -> dict[str, Any]:
    return kata.orbit_camera([0, 0, 0], height_m=0.2, azimuth_deg=90)


@pytest.mark.parametrize(("shear", "divisor"), [(0.0, 3.0), (0.4, 0.0)])
@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_parallel_matrix_pixel_lift(shear: float, divisor: float, pairing: Pairing) -> None:
    size = (480, 320)
    projection = np.diag([20 / 3, 10.0, -1.0, 1.0])
    projection[0, 2] = shear * projection[0, 0]
    projection[3, 0] = divisor
    camera = {"view": np.eye(4), "projection": projection}
    xyz = np.array([[-0.04, -0.03, -0.12], [0.04, 0.03, -0.08]])
    x, y, z = xyz.T
    scale = 1600 / (1 + divisor * x)
    pixels = np.column_stack((240 + scale * (x + shear * z), 160 - scale * y))
    views: list[dict[str, Any]] = [
        {"camera": camera, "px": pixels, "size": size},
        {"camera": _side(), "mm": [(120, -30), (80, 30)]},
    ]
    result = curve_lift(views, "line", pairing=pairing)
    points = np.asarray(result["points"])
    np.testing.assert_allclose(points[[0, -1]], xyz, atol=1e-5)
    assert result["reprojection_mm"]["per_view"][0]["max_px"] < 0.02
    assert result["min_triangulation_deg"] == pytest.approx(np.degrees(np.arctan2(1, shear)), abs=0.01)


def test_mm_grid_on_near_plane_has_the_same_rays_as_pixels() -> None:
    camera = {"position": [0.01, 0.02, 0.25], "look_at": [0.01, 0.02, 0], "height": 0.2, "near": 0.25}
    view = {"camera": camera, "mm": [(-20, 10), (30, 50)], "size": (300, 200)}
    result = curve_lift([view], "edge", plane="z=0")
    np.testing.assert_allclose(result["points"], [[-0.02, 0.01, 0], [0.03, 0.05, 0]], atol=1e-12)
    assert result["reprojection_mm"]["max_px"] < 1e-4


@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_common_weight_scale_does_not_move_the_curve(pairing: Pairing) -> None:
    views = [
        {"camera": _front(), "mm": [(10, -20), (40, 25)]},
        {"camera": _side(), "mm": [(-10, -20), (20, 25)]},
    ]
    reference = curve_lift(views, "line", pairing=pairing)
    scaled = curve_lift([{**v, "weight": 1e-16} for v in views], "line", pairing=pairing)
    np.testing.assert_allclose(scaled["points"], reference["points"], atol=1e-10)


@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_parallel_views_need_a_prior_that_resolves_depth(pairing: Pairing) -> None:
    view = {"camera": _front(), "mm": [(10, -20), (10, 20)]}
    with pytest.raises(ValueError, match="25 deg minimum"):
        curve_lift([view, view], "line", pairing=pairing)
    with pytest.raises(ValueError, match=r"grazing|parallel"):
        curve_lift([view, view], "line", pairing=pairing, plane="x=0")
    sheet = kata.Geometry.polygons([[-1, -1, 0.02], [1, -1, 0.02], [0, 1, 0.02]], [[0, 1, 2]])
    result = curve_lift([view, view], "line", pairing=pairing, surface=sheet, offset_m=0.003)
    np.testing.assert_allclose(np.asarray(result["points"])[:, 2], 0.023, atol=1e-6)
    assert result["min_triangulation_deg"] == 0
    assert any("shallow" in warning for warning in result["warnings"])


@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_separated_parallel_rays_report_their_actual_miss(pairing: Pairing) -> None:
    views = [
        {"camera": _front(), "mm": [(10, -20), (10, 20)]},
        {"camera": _front(), "mm": [(16, -20), (16, 20)]},
    ]
    result = curve_lift(views, "line", plane="z=0", pairing=pairing)
    assert result["epipolar_miss_mm"]["max"] == pytest.approx(6, abs=1e-4)
    assert any("epipolar ray miss" in w for w in result["warnings"])


@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_diverging_rays_from_one_eye_do_not_triangulate(pairing: Pairing) -> None:
    cam = kata.orbit_camera([0, 0, 0], distance_m=1)
    views = [{"camera": cam, "mm": [(x, 0), (x, 10)]} for x in (-500, 500)]
    with pytest.raises(ValueError, match=r"baseline|same eye"):
        curve_lift(views, "line", pairing=pairing)


def test_paired_reports_mismatched_counts_empty_views_and_skew() -> None:
    first = {"camera": _front(), "mm": [(10, -20), (10, 20)]}
    with pytest.raises(ValueError, match="same point count"):
        curve_lift([first, {"camera": _side(), "mm": [(10, 0), (10, 20), (10, 30)]}], "line", pairing="paired")
    with pytest.raises(ValueError, match=r"views\[1\].*no visible"):
        curve_lift([first, {"camera": _side(), "mm": [None, None]}], "line", pairing="paired")
    result = curve_lift([first, {"camera": _side(), "mm": [(10, -14), (10, 26)]}], "line", pairing="paired")
    np.testing.assert_allclose(result["points"], [[0.01, -0.017, -0.01], [0.01, 0.023, -0.01]], atol=1e-10)
    assert result["epipolar_miss_mm"]["max"] == pytest.approx(6)
    assert result["reprojection_mm"]["max"] == pytest.approx(3, abs=1e-4)


def _stereo_views(xyz: NDArray[np.float64]) -> list[dict[str, Any]]:
    x, y, z = xyz.T
    focal_px = 1000 / np.tan(np.deg2rad(135 / 2))
    return [
        {
            "camera": {"position": [eye, 0, 0], "look_at": [eye, 0, -1], "fov": 135},
            "px": np.column_stack((1000 - focal_px * (x - eye) / z, 1000 + focal_px * y / z)),
            "size": (2000, 2000),
        }
        for eye in (-0.5, 0.5)
    ]


@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_stereo_rejects_intersections_behind_the_eyes(pairing: Pairing) -> None:
    views = _stereo_views(np.array([[-0.1, 0, 0.8], [0.1, 0.1, 0.8]]))
    with pytest.raises(ValueError, match="behind the camera"):
        curve_lift(views, "line", pairing=pairing)


def test_average_baseline_cannot_hide_a_shallow_endpoint() -> None:
    views = _stereo_views(np.array([[-0.1, 0, -0.8], [0.1, 0.1, -3]]))
    with pytest.raises(ValueError, match="25 deg minimum"):
        curve_lift(views, "line")


def test_perspective_segment_matching_preserves_depth_scale() -> None:
    xyz = np.linspace([-0.1, -0.15, -0.25], [0.1, 0.15, -1.6], 6)
    result = curve_lift(_stereo_views(xyz), "line", tolerance_m=1e-6)
    assert result["reprojection_mm"]["max_px"] < 0.05
    assert result["reprojection_mm"]["max"] < 0.1


def _matrix_pixels(
    matrix: NDArray[np.float64], points: NDArray[np.float64], size: tuple[int, int]
) -> NDArray[np.float64]:
    clip = np.c_[points, np.ones(len(points))] @ matrix.T
    return np.asarray((0.5 + clip[:, :2] / clip[:, 3:] * [0.5, -0.5]) * size, dtype=np.float64)


@pytest.mark.gpu
@pytest.mark.parametrize("projection_kind", ["parallel", "projective", "perspective"])
@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_scaled_projection_offset_matches_rendered_pixels(projection_kind: str, pairing: Pairing) -> None:
    size = (400, 400)
    projection = np.diag([10.0, 10, -1, 1])
    if projection_kind == "perspective":
        projection[2, 3] = -0.01
        projection[3] = [0, 0, -1, 0]
    elif projection_kind == "projective":
        projection[3, :2] = [2, -1]
    camera = {"view": np.eye(4).tolist(), "projection": (3 * projection).tolist(), "offset": [0.12, 0]}
    resolved = kata.render({}, camera, size=size).camera
    xyz = np.array([[0.0, -0.03, -0.6], [0.02, 0.03, -0.4]])
    matrix = np.asarray(resolved.value["projection"]) @ np.asarray(resolved.value["view"])
    pixels = _matrix_pixels(matrix, xyz, size)
    recovered = []
    for front in (camera, resolved):
        result = curve_lift(
            [{"camera": front, "px": pixels, "size": size}, {"camera": _side(), "mm": [(600, -30), (400, 30)]}],
            "guide",
            pairing=pairing,
        )
        ends = np.asarray(result["points"])[[0, -1]]
        recovered.append(ends)
        np.testing.assert_allclose(ends, xyz, atol=1e-4 if pairing == "epipolar" else 1e-12)
        np.testing.assert_allclose(_matrix_pixels(matrix, ends, size), pixels, atol=0.1)
    np.testing.assert_allclose(recovered[0], recovered[1], atol=1e-12)


@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
@pytest.mark.parametrize(("shear", "divisor"), [((1, 0), (3, -1)), ((0.5, 0.75), (1, -1))])
def test_depth_shear_with_projective_divisor(
    pairing: Pairing, shear: tuple[float, float], divisor: tuple[float, float]
) -> None:
    size = (480, 320)
    projection = np.diag([20 / 3, 10.0, -1.0, 1.0])
    projection[:2, 2] = shear
    projection[3, :2] = divisor
    camera = {"view": np.eye(4), "projection": projection, "aspect": 1.5}
    xyz = np.array([[-0.04, -0.03, -0.12], [0.04, 0.03, -0.08]])
    pixels = _matrix_pixels(projection, xyz, size)
    result = curve_lift(
        [{"camera": camera, "px": pixels, "size": size}, {"camera": _side(), "mm": [(120, -30), (80, 30)]}],
        "guide",
        pairing=pairing,
    )
    np.testing.assert_allclose(np.asarray(result["points"])[[0, -1]], xyz, atol=1e-5)
    assert result["reprojection_mm"]["max"] < 0.02
    assert result["reprojection_mm"]["per_view"][0]["max_px"] < 0.05


@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
def test_surface_must_resolve_the_shallow_span(pairing: Pairing) -> None:
    views = _stereo_views(np.array([[-0.1, -0.5, -0.8], [0.1, 0.7, -3.0]]))
    triangle = np.array([[-4, -4, -2], [4, -4, -2], [0, 4, -2]])
    far = kata.Geometry.polygons(triangle + np.array([30, 0, 0]), [[0, 1, 2]])
    with pytest.raises(ValueError, match="missed the surface"):
        curve_lift(views, "guide", surface=far, pairing=pairing)
    sheet = kata.Geometry.polygons(triangle, [[0, 1, 2]])
    result = curve_lift(views, "guide", surface=sheet, offset_m=0.02, pairing=pairing)
    assert result["points"][0][2] == pytest.approx(-0.8, abs=0.005)
    assert result["points"][-1][2] == pytest.approx(-1.98, abs=1e-6)
    assert any("surface" in w and "u=" in w for w in result["warnings"])


def test_parallel_views_need_surface_hits_between_drawn_points() -> None:
    view = {"camera": _front(), "mm": [(0, -40), (0, 40)]}
    lower = np.array([[-0.02, -0.05, 0], [0.02, -0.05, 0], [0, -0.02, 0]])
    separated = kata.Geometry.polygons(np.vstack([lower, -lower]), [[0, 1, 2], [3, 4, 5]])
    with pytest.raises(ValueError, match="missed the surface"):
        curve_lift([view, view], "guide", surface=separated)


def test_fitted_span_cannot_pass_behind_the_eye_between_stations() -> None:
    camera = {"position": [0, 0, 0], "look_at": [0, 0, -1], "fov": 130, "near": 1e-5}

    def lift(depth: float, gap: float = 3, end: float = 90) -> dict[str, Any]:
        y = np.array([-90, -gap, gap, end])
        z = np.array([-60, -depth, -depth, -60])
        pixels = np.column_stack((np.full(4, 200), 200 + 200 * y / z / np.tan(np.deg2rad(65))))
        return curve_lift(
            [{"camera": camera, "size": (400, 400), "px": pixels}, {"camera": _side(), "mm": np.column_stack((-z, y))}],
            "guide",
            pairing="paired",
        )

    with pytest.raises(ValueError, match="behind the camera"):
        lift(2.5)
    # Every control knot is in front, but the depth minimum near t=0.51 lies behind the eye.
    with pytest.raises(ValueError, match="behind the camera"):
        lift(4.0, gap=7, end=60)
    safe = lift(10.0)
    mid = curve_sample(safe["curves"]["guide"]["curve"], t=[0.5])["samples"][0]["point"]
    assert mid[2] < -0.007


@pytest.mark.parametrize("plane", [None, "z=0"])
def test_parallel_anchor_group_can_use_the_third_views_depth(plane: Literal["z=0"] | None) -> None:
    views: list[dict[str, Any]] = [
        {
            "camera": {"position": [0, 0, size / 200], "look_at": [0, 0, 0], "height": size / 1000},
            "size": (size, size),
            "px": np.array([[0, 40], [10, 0], [20, -40]]) + size / 2,
            "anchors": {1: "mid"},
        }
        for size in (200, 400)
    ]
    views.append({"camera": _side(), "mm": [(0, -40), (0, 0), (0, 40)]})
    result = curve_lift(views, "guide", plane=plane)
    assert result["min_triangulation_deg"] == pytest.approx(90)
    assert result["reprojection_mm"]["max"] < 0.05
    np.testing.assert_allclose(np.asarray(result["points"])[:, 2], 0, atol=1e-8)


def test_joint_reprojection_warns_even_when_all_ray_pairs_intersect() -> None:
    views = [
        {"camera": kata.orbit_camera([0, 0, 0], height_m=0.2, azimuth_deg=az), "mm": [(u, -40), (u, 40)]}
        for az, u in [(0, 0), (90, 0), (45, 60)]
    ]
    result = curve_lift(views, "guide", pairing="paired")
    assert result["epipolar_miss_mm"]["max"] < 1e-8
    assert result["reprojection_mm"]["max"] == pytest.approx(30)
    assert any("reprojection" in w and "30.00 mm" in w for w in result["warnings"])


@pytest.mark.parametrize("split", [False, True])
def test_silhouette_uses_visible_part_of_each_edge(*, split: bool) -> None:
    rear = [[-60, -100, 0], [0, -100, 0], [0, 100, 0], [-60, 100, 0]]
    front = [[-40, 20, 50], [6, 20, 50], [6, 90, 50], [-40, 90, 50]]
    faces = [[0, 1, 2, 3]]
    if split:
        rear.extend([[0, 10, 0], [-60, 10, 0]])
        faces = [[0, 1, 4, 5], [5, 4, 2, 3]]
    faces.append(list(range(len(rear), len(rear) + 4)))
    mesh = kata.Geometry.polygons(np.asarray(rear + front) / 1000, faces, 4)
    for y, x_start, z in [(50, 0.006, 0.05), (-50, 0.0, 0.0)]:
        view = {"camera": _front(), "mm": [(1, y - 15), (1, y), (1, y + 15)]}
        result = curve_lift([view], "edge", surface=mesh, silhouette=True)
        mid = curve_sample(result["curves"]["edge"]["start"], t=[0.5])["samples"][0]["point"]
        np.testing.assert_allclose(mid, [x_start, y / 1000, z], atol=1e-6)
        np.testing.assert_allclose(np.asarray(result["points"])[:, 2], z, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("pairing", ["paired", "epipolar"])
@pytest.mark.parametrize("projection_kind", ["parallel", "perspective"])
@pytest.mark.parametrize(("scale", "shear"), [(2.0, 0.0), (1.0, 0.2)])
def test_affine_view_factorizations_match_renderer(
    pairing: Pairing, projection_kind: str, scale: float, shear: float
) -> None:
    size = (400, 400)
    xyz = np.array([[0.01, -0.03, -0.06], [0.02, 0.03, -0.04]])
    view = np.diag([scale, 1.0, 1.0, 1.0])
    view[0, 2] = shear
    projection = np.diag([10.0, 10.0, -1.0, 1.0])
    if projection_kind == "perspective":
        projection = np.diag([1.0, 1.0, -1.0, 0.0])
        projection[2, 3], projection[3, 2] = -0.001, -1
    whole = projection @ view
    expected = _matrix_pixels(whole, xyz, size)
    side = {"camera": _side(), "mm": [(60, -30), (40, 30)]}
    for v, p in ((view, projection), (np.eye(4), whole)):
        raw = {"view": v.tolist(), "projection": p.tolist(), "aspect": 1.0}
        resolved = kata.render({}, raw, size=size).camera
        rendered = np.asarray(resolved.value["projection"]) @ np.asarray(resolved.value["view"])
        pixels = _matrix_pixels(rendered, xyz, size)
        np.testing.assert_allclose(pixels, expected, atol=1e-10)
        for camera in (raw, resolved):
            result = curve_lift([{"camera": camera, "size": size, "px": pixels}, side], "line", pairing=pairing)
            ends = np.asarray(result["points"])[[0, -1]]
            np.testing.assert_allclose(ends, xyz, atol=1e-12 if pairing == "paired" else 2e-5)
            np.testing.assert_allclose(_matrix_pixels(rendered, ends, size), pixels, atol=0.05)
            assert result["reprojection_mm"]["per_view"][0]["max_px"] < 0.05
