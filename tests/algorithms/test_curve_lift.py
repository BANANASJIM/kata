"""Tests for `surface.curve_lift` across all 4 lifting regimes, diagnostics, silhouette `subd_fit`, and backdrop."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata import Data, Geometry
from kata.algorithms import surface
from kata.kernels.camera import MM_PER_M, CameraPlane

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _project_mm(camera: dict[str, Any], points: NDArray[np.float64]) -> list[tuple[float, float]]:
    """Exact `(right, up)` millimetres on the camera's `look_at` plane."""
    plane = CameraPlane(camera, (1000, 1000))
    if plane.parallel:
        rel = points - plane.origin
        return [(float(p @ plane.right) * MM_PER_M, float(p @ plane.up) * MM_PER_M) for p in rel]
    d_plane = float((plane.origin - plane.eye) @ plane.forward)
    out: list[tuple[float, float]] = []
    for pt in points:
        vec = pt - plane.eye
        on_plane = plane.eye + vec * (d_plane / float(vec @ plane.forward))
        rel = on_plane - plane.origin
        out.append((float(rel @ plane.right) * MM_PER_M, float(rel @ plane.up) * MM_PER_M))
    return out


def _project_px(
    camera: dict[str, Any], points: NDArray[np.float64], size: tuple[int, int]
) -> list[tuple[float, float]]:
    plane = CameraPlane(camera, size)
    px, _ = plane.pixels(points)
    return [(float(x), float(y)) for x, y in px]


def _sample_curve(curve: dict[str, Any], count: int = 128) -> NDArray[np.float64]:
    samples = surface.curve_sample(curve, count=count)["samples"]
    return np.asarray([s["point"] for s in samples], dtype=np.float64)


def _pt_to_poly_3d(pts: NDArray[np.float64], poly: NDArray[np.float64], *, closed: bool) -> float:
    seg_a = poly if closed else poly[:-1]
    seg_b = np.roll(poly, -1, axis=0) if closed else poly[1:]
    edge = seg_b - seg_a
    e_sq = np.maximum(np.einsum("ij,ij->i", edge, edge), 1e-18)
    diff = pts[:, None, :] - seg_a[None, :, :]
    t = np.clip(np.einsum("ijk,jk->ij", diff, edge) / e_sq[None, :], 0.0, 1.0)
    proj = seg_a[None, :, :] + t[:, :, None] * edge[None, :, :]
    return float(np.linalg.norm(pts[:, None, :] - proj, axis=-1).min(axis=1).max())


def _max_curve_distance(a: NDArray[np.float64], b: NDArray[np.float64], *, closed: bool = False) -> float:
    """Symmetric continuous curve-to-polyline Hausdorff distance in metres."""
    return max(_pt_to_poly_3d(a, b, closed=closed), _pt_to_poly_3d(b, a, closed=closed))


def _cylinder_cage(radius: float = 0.05, height: float = 0.24, sides: int = 16, rings: int = 13) -> Geometry:
    angles = np.linspace(0.0, math.tau, sides, endpoint=False)
    ys = np.linspace(0.0, height, rings)
    rows = [[[radius * math.cos(a), y, radius * math.sin(a)] for a in angles] for y in ys]
    cage: Geometry = surface.subd_cage(rows, closed=True)
    return cage


def _sphere_mesh(radius: float = 0.05, lat: int = 20, lon: int = 32) -> Geometry:
    phis = np.linspace(0.12, math.pi - 0.12, lat)
    thetas = np.linspace(0.0, math.tau, lon, endpoint=False)
    rows = [
        [[radius * math.sin(p) * math.cos(t), radius * math.cos(p), radius * math.sin(p) * math.sin(t)] for t in thetas]
        for p in phis
    ]
    cage: Geometry = surface.subd_cage(rows, closed=True)
    return cage


def _flat_sheet(half_x: float = 0.05, half_y: float = 0.05, z: float = 0.0) -> Geometry:
    xs = np.linspace(-half_x, half_x, 9)
    ys = np.linspace(-half_y, half_y, 9)
    sheet: Geometry = surface.subd_cage([[[x, y, z] for x in xs] for y in ys])
    return sheet


def test_plane_x0_exact_recovery_ortho_and_perspective() -> None:
    gt = np.array([[0.0, -0.04, 0.01], [0.0, -0.01, 0.035], [0.0, 0.02, 0.025], [0.0, 0.05, -0.01]])
    side_ortho = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.2)
    res_mm = surface.curve_lift([{"camera": side_ortho, "mm": _project_mm(side_ortho, gt)}], "profile", plane="x=0")

    np.testing.assert_allclose(res_mm["points"], gt, atol=1e-7)
    assert res_mm["epipolar_miss_mm"] is None
    assert res_mm["min_triangulation_deg"] is None
    assert res_mm["reprojection_mm"]["max"] < 0.2
    assert "max_px" not in res_mm["reprojection_mm"]
    assert res_mm["uncertain_spans"] == []
    assert res_mm["warnings"] == []
    assert list(res_mm["curves"]) == ["profile"]
    assert "start" not in res_mm["curves"]["profile"]
    assert res_mm["length_m"] > 0.09

    # Perspective camera with `px` + `size` recovers exact 3D points on an oblique plane and reports pixels.
    size = (320, 240)
    persp = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=55.0, elevation_deg=15.0, distance_m=0.8, fov_deg=35.0)
    custom_plane = {"origin": [0.01, 0.0, 0.0], "normal": [1.0, 0.2, 0.0]}
    n_unit = np.array([1.0, 0.2, 0.0]) / math.hypot(1.0, 0.2)
    gt_oblique = np.array(
        [[0.01 - 0.2 * y, y, z] for y, z in ((-0.04, -0.02), (-0.01, 0.02), (0.02, 0.03), (0.05, -0.01))]
    )
    np.testing.assert_allclose((gt_oblique - [0.01, 0.0, 0.0]) @ n_unit, 0.0, atol=1e-12)
    res_px = surface.curve_lift(
        [{"camera": Data(persp), "px": _project_px(persp, gt_oblique, size), "size": size}],
        "oblique",
        plane=custom_plane,
    )
    np.testing.assert_allclose(res_px["points"], gt_oblique, atol=1e-7)
    assert res_px["reprojection_mm"]["max"] < 0.2
    assert res_px["reprojection_mm"]["max_px"] < 0.5
    assert "max_px" in res_px["reprojection_mm"]["per_view"][0]


def test_plane_refuses_grazing_angle_and_behind_camera() -> None:
    front = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.2)
    with pytest.raises(ValueError, match="grazing limit"):
        surface.curve_lift([{"camera": front, "mm": [(0.0, 0.0), (0.0, 30.0)]}], "mid", plane="x=0")

    shallow = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=10.0, height_m=0.2)
    with pytest.raises(ValueError, match="grazing limit"):
        surface.curve_lift([{"camera": shallow, "mm": [(0.0, 0.0), (0.0, 30.0)]}], "mid", plane="x=0")

    behind_cam = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, distance_m=0.5, fov_deg=40.0)
    with pytest.raises(ValueError, match="behind the camera"):
        surface.curve_lift(
            [{"camera": behind_cam, "mm": [(0.0, 0.0), (10.0, 10.0)]}],
            "behind",
            plane={"origin": [0.0, 0.0, 1.0], "normal": [0.0, 0.0, 1.0]},
        )


def test_surface_projection_offset_missed_and_grazing() -> None:
    sheet = _flat_sheet(half_x=0.04, half_y=0.04, z=0.01)
    front = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.16)
    mm_pts = [(-30.0, -20.0), (0.0, 0.0), (30.0, 20.0)]
    res = surface.curve_lift([{"camera": front, "mm": mm_pts}], "ribbon", surface=sheet, offset_m=0.004)
    pts = np.asarray(res["points"])
    np.testing.assert_allclose(pts[:, 0], [-0.03, 0.0, 0.03], atol=1e-5)
    np.testing.assert_allclose(pts[:, 1], [-0.02, 0.0, 0.02], atol=1e-5)
    np.testing.assert_allclose(pts[:, 2], 0.014, atol=1e-5)
    assert res["uncertain_spans"] == []
    assert res["warnings"] == []

    # Partial misses are omitted with an explicit warning naming the missed indices.
    mm_with_miss = [(-80.0, 0.0), (-20.0, 0.0), (20.0, 0.0), (80.0, 0.0)]
    partial = surface.curve_lift([{"camera": front, "mm": mm_with_miss}], "cut", surface=sheet)
    assert len(partial["points"]) == 2
    assert any("missed the surface (indices 0, 3)" in w for w in partial["warnings"])

    # Grazing incidence on a curved sphere limb triggers `grazing_surface` span and warning.
    sphere = _sphere_mesh(radius=0.05)
    limb_mm = [(0.0, 0.0), (25.0, 0.0), (46.0, 0.0), (49.2, 0.0)]
    grazed = surface.curve_lift([{"camera": front, "mm": limb_mm}], "limb", surface=sphere)
    assert any(span["reason"] == "grazing_surface" and span["angle_deg"] < 15.0 for span in grazed["uncertain_spans"])
    assert any("grazing surface incidence" in w for w in grazed["warnings"])


def test_silhouette_lift_end_to_end_into_subd_fit() -> None:
    cage = _cylinder_cage(radius=0.05, height=0.24, sides=16, rings=13)
    surf = surface.subd_evaluate(cage, level=2)[0]
    cam = kata.orbit_camera([0.0, 0.12, 0.0], azimuth_deg=0.0, height_m=0.32)
    size = (256, 256)

    # Target 2D right silhouette bulges outward from x=0.050 to x=0.064 at mid-height y=0.12.
    target_world = np.array(
        [
            [0.050, 0.03, 0.0],
            [0.056, 0.075, 0.0],
            [0.064, 0.12, 0.0],
            [0.056, 0.165, 0.0],
            [0.050, 0.21, 0.0],
        ]
    )
    target_px = _project_px(cam, target_world, size)

    sil = surface.curve_lift(
        [{"camera": cam, "px": target_px, "size": size}],
        "cheek.L",
        surface=surf,
        silhouette=True,
    )
    assert "start" in sil["curves"]["cheek.L"]
    start_pts = _sample_curve(sil["curves"]["cheek.L"]["start"], count=64)
    goal_pts = _sample_curve(sil["curves"]["cheek.L"]["curve"], count=64)
    # Start curve sits on the current +x silhouette (x ≈ 0.05, z ≈ 0.0); goal sits at target x, same depth z ≈ 0.0.
    np.testing.assert_allclose(start_pts[:, 0], 0.05, atol=2e-3)
    np.testing.assert_allclose(start_pts[:, 2], 0.0, atol=3e-3)
    assert float(goal_pts[:, 0].max()) == pytest.approx(0.064, abs=1.5e-3)
    np.testing.assert_allclose(goal_pts[:, 2], 0.0, atol=3e-3)
    assert sil["reprojection_mm"]["max"] < 1.0

    # Feed sil["curves"] straight into pure-3D subd_fit using its existing Start::Drawn mechanism.
    pulled, report = surface.subd_fit(cage, settings={"curves": sil["curves"], "reach_m": 0.09})
    assert report["curves"]["cheek.L"]["start"] == "curve"
    assert report["curves"]["cheek.L"]["max_m"] < 2e-3

    pulled_surf = surface.subd_evaluate(pulled, level=2)[0]
    pos = np.asarray(pulled_surf.point["position"], dtype=np.float64)
    mid_band = pos[np.abs(pos[:, 1] - 0.12) < 0.01]
    assert float(mid_band[:, 0].max()) == pytest.approx(0.064, abs=2e-3)
    # Opposite -x silhouette stayed untouched thanks to reach_m.
    assert float(mid_band[:, 0].min()) == pytest.approx(-0.050, abs=2e-3)

    # Mirroring a silhouette lift mirrors both `curve` and `start`, pulling both sides symmetrically in subd_fit.
    sil_sym = surface.curve_lift(
        [{"camera": cam, "px": target_px, "size": size}],
        "cheek.L",
        surface=surf,
        silhouette=True,
        mirror=True,
    )
    assert set(sil_sym["curves"]) == {"cheek.L", "cheek.R"}
    assert "start" in sil_sym["curves"]["cheek.R"]
    assert sil_sym["curves"]["cheek.R"]["start"]["order"][0].startswith("cheek.R.start.")
    pulled_sym, report_sym = surface.subd_fit(cage, settings={"curves": sil_sym["curves"], "reach_m": 0.09})
    assert report_sym["curves"]["cheek.R"]["start"] == "curve"
    pos_sym = np.asarray(surface.subd_evaluate(pulled_sym, level=2)[0].point["position"], dtype=np.float64)
    band_sym = pos_sym[np.abs(pos_sym[:, 1] - 0.12) < 0.01]
    assert float(band_sym[:, 0].max()) == pytest.approx(0.064, abs=2e-3)
    assert float(band_sym[:, 0].min()) == pytest.approx(-0.064, abs=2e-3)


def test_silhouette_visibility_filter_and_closed_loop() -> None:
    # Closed circular silhouette of a sphere expanded slightly outward.
    sphere = _sphere_mesh(radius=0.05, lat=20, lon=32)
    cam = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, distance_m=0.6, fov_deg=35.0)
    size = (240, 240)
    angles = np.linspace(0.0, math.tau, 16, endpoint=False)
    target_ring = np.column_stack((0.058 * np.cos(angles), 0.055 * np.sin(angles), np.zeros_like(angles)))
    sil = surface.curve_lift(
        [{"camera": cam, "px": _project_px(cam, target_ring, size), "size": size}],
        "outline",
        surface=sphere,
        silhouette=True,
        closed=True,
    )
    assert sil["curves"]["outline"]["curve"]["closed"] is True
    assert sil["curves"]["outline"]["start"]["closed"] is True
    start_pts = _sample_curve(sil["curves"]["outline"]["start"], count=64)
    np.testing.assert_allclose(np.linalg.norm(start_pts, axis=1), 0.05, atol=2e-3)

    # Front sheet at z=0.04 occludes a smaller back sheet at z=-0.04; silhouette lifts to the visible front rim.
    front_plate = _flat_sheet(half_x=0.06, half_y=0.06, z=0.04)
    back_plate = _flat_sheet(half_x=0.03, half_y=0.03, z=-0.04)
    merged_pos = np.concatenate((front_plate.point["position"], back_plate.point["position"]))
    offset_v = len(front_plate.point["id"])
    merged_corners = np.concatenate((front_plate.corner["point"], back_plate.corner["point"] + offset_v))
    both = Geometry.polygons(merged_pos, merged_corners, 4)
    ortho = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.2)
    # Near x=0.035 (closer in 2D to the occluded back rim at x=0.03 than the visible front rim at x=0.06):
    # because the back rim is occluded, it must lift to the visible front rim's depth z=+0.04, not z=-0.04!
    vis = surface.curve_lift(
        [{"camera": ortho, "mm": [(35.0, -20.0), (35.0, 0.0), (35.0, 20.0)]}],
        "vis_edge",
        surface=both,
        silhouette=True,
    )
    np.testing.assert_allclose(np.asarray(vis["points"])[:, 2], 0.04, atol=1e-4)


def test_paired_multiview_ortho_perspective_and_occluded_stations() -> None:
    gt = np.array(
        [
            [-0.03, -0.04, 0.01],
            [-0.01, -0.01, 0.03],
            [0.015, 0.02, 0.025],
            [0.035, 0.045, -0.015],
        ]
    )
    c_front = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.2)
    c_side = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.2)
    c_persp = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=45.0, elevation_deg=20.0, distance_m=0.7, fov_deg=35.0)
    size = (300, 300)

    # 3 views with station 1 occluded in view 0 and station 2 occluded in view 2 (>= 2 views observe every station).
    mm0: list[Any] = _project_mm(c_front, gt)
    mm1: list[Any] = _project_mm(c_side, gt)
    px2: list[Any] = _project_px(c_persp, gt, size)
    mm0[1] = None
    px2[2] = None

    res = surface.curve_lift(
        [
            {"camera": c_front, "mm": mm0},
            {"camera": c_side, "mm": mm1},
            {"camera": c_persp, "px": px2, "size": size},
        ],
        "bridge",
        pairing="paired",
    )
    np.testing.assert_allclose(res["points"], gt, atol=1e-6)
    assert res["reprojection_mm"]["max"] < 0.2
    assert res["epipolar_miss_mm"]["max"] < 1e-4
    assert res["min_triangulation_deg"] >= 45.0
    assert res["uncertain_spans"] == []
    assert res["warnings"] == []

    # Single-view station (occluded in 2 of 3 views) falls back to neighbor spline depth + warns.
    mm1_occ = list(mm1)
    mm1_occ[2] = None
    fallback = surface.curve_lift(
        [
            {"camera": c_front, "mm": mm0},
            {"camera": c_side, "mm": mm1_occ},
            {"camera": c_persp, "px": px2, "size": size},
        ],
        "bridge_occ",
        pairing="paired",
    )
    assert any(span["reason"] == "single_view" for span in fallback["uncertain_spans"])
    assert any("observed by only 1 view" in w for w in fallback["warnings"])
    # Station 2 still reprojects accurately into its sole observing view (view 0).
    assert fallback["reprojection_mm"]["per_view"][0]["max"] < 0.2

    # When `surface` is provided, a single-view occluded station projects onto `surface + offset_m`.
    sheet_z = _flat_sheet(half_x=0.06, half_y=0.06, z=0.025)
    surf_fb = surface.curve_lift(
        [
            {"camera": c_front, "mm": mm0},
            {"camera": c_side, "mm": mm1_occ},
            {"camera": c_persp, "px": px2, "size": size},
        ],
        "bridge_surf",
        pairing="paired",
        surface=sheet_z,
        offset_m=0.002,
    )
    assert surf_fb["points"][2][2] == pytest.approx(0.027, abs=1e-4)
    assert any("filled using surface" in w for w in surf_fb["warnings"])

    # Station occluded in every view is refused.
    mm0_all = list(mm0)
    mm0_all[2] = None
    with pytest.raises(ValueError, match="occluded \\(None\\) in every view"):
        surface.curve_lift(
            [
                {"camera": c_front, "mm": mm0_all},
                {"camera": c_side, "mm": mm1_occ},
                {"camera": c_persp, "px": px2, "size": size},
            ],
            "bad",
            pairing="paired",
        )


def test_epipolar_unequal_counts_s_curve_ortho_and_perspective() -> None:
    def s_curve(ts: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack(
            (
                0.032 * np.sin(math.tau * ts),
                -0.06 + 0.12 * ts,
                0.025 * np.cos(math.pi * ts),
            )
        )

    dense_gt = s_curve(np.linspace(0.0, 1.0, 200))
    pts_v0 = s_curve(np.linspace(0.0, 1.0, 7))
    pts_v1 = s_curve(np.array([0.0, 0.22, 0.51, 0.78, 1.0]))

    # Orthographic Front + Side with unequal vertex counts (7 vs 5).
    c_front = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.22)
    c_side = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.22)
    res_o = surface.curve_lift(
        [
            {"camera": c_front, "mm": _project_mm(c_front, pts_v0)},
            {"camera": c_side, "mm": _project_mm(c_side, pts_v1)},
        ],
        "s_ortho",
    )
    lifted_o = _sample_curve(res_o["curves"]["s_ortho"]["curve"], count=128)
    assert _max_curve_distance(lifted_o, dense_gt) < 0.002
    assert res_o["reprojection_mm"]["max"] < 1.5
    assert res_o["epipolar_miss_mm"]["max"] < 1.5
    assert res_o["min_triangulation_deg"] == pytest.approx(90.0, abs=0.1)

    # Perspective 2 views with `px` + `size` and unequal vertex counts (7 vs 5).
    size = (400, 400)
    p0 = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=-25.0, elevation_deg=10.0, distance_m=0.65, fov_deg=35.0)
    p1 = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=65.0, elevation_deg=-5.0, distance_m=0.65, fov_deg=35.0)
    res_p = surface.curve_lift(
        [
            {"camera": p0, "px": _project_px(p0, pts_v0, size), "size": size},
            {"camera": p1, "px": _project_px(p1, pts_v1, size), "size": size},
        ],
        "s_persp",
    )
    lifted_p = _sample_curve(res_p["curves"]["s_persp"]["curve"], count=128)
    assert _max_curve_distance(lifted_p, dense_gt) < 0.0025
    assert res_p["reprojection_mm"]["max_px"] < 2.0
    assert res_p["min_triangulation_deg"] > 70.0


def test_epipolar_closed_loop_3_views_shifted_and_reversed() -> None:
    def loop_3d(angles: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack(
            (
                0.04 * np.cos(angles),
                0.035 * np.sin(angles) + 0.008 * np.cos(2.0 * angles),
                0.025 * np.sin(angles) - 0.015 * np.cos(angles),
            )
        )

    dense_gt = loop_3d(np.linspace(0.0, math.tau, 256, endpoint=False))
    # Unequal counts (15, 11, 13), shifted start phase in view 1, reversed winding in view 1.
    a0 = np.linspace(0.0, math.tau, 15, endpoint=False)
    a1 = (np.linspace(0.0, math.tau, 11, endpoint=False)[::-1] + 1.3) % math.tau
    a2 = (np.linspace(0.0, math.tau, 13, endpoint=False) + 2.4) % math.tau

    c0 = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.2)
    c1 = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.2)
    c2 = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=40.0, elevation_deg=35.0, height_m=0.2)
    res = surface.curve_lift(
        [
            {"camera": c0, "mm": _project_mm(c0, loop_3d(a0))},
            {"camera": c1, "mm": _project_mm(c1, loop_3d(a1))},
            {"camera": c2, "mm": _project_mm(c2, loop_3d(a2))},
        ],
        "collar",
        closed=True,
    )
    assert res["curves"]["collar"]["curve"]["closed"] is True
    lifted = _sample_curve(res["curves"]["collar"]["curve"], count=128)
    assert _max_curve_distance(lifted, dense_gt, closed=True) < 0.002
    assert res["reprojection_mm"]["max"] < 1.5
    assert res["epipolar_miss_mm"]["max"] < 1.5
    assert res["warnings"] == []


def test_epipolar_anchors_and_inconsistent_sheets_warning() -> None:
    ts0 = np.linspace(0.0, 1.0, 7)
    ts1 = np.linspace(0.0, 1.0, 5)
    gt0 = np.column_stack((0.02 * np.sin(math.pi * ts0), -0.05 + 0.1 * ts0, 0.02 * ts0))
    gt1 = np.column_stack((0.02 * np.sin(math.pi * ts1), -0.05 + 0.1 * ts1, 0.02 * ts1))
    c_front = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.2)
    c_side = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.2)

    anchored = surface.curve_lift(
        [
            {"camera": c_front, "mm": _project_mm(c_front, gt0), "anchors": {3: "mid"}},
            {"camera": c_side, "mm": _project_mm(c_side, gt1), "anchors": {2: "mid"}},
        ],
        "anchored",
    )
    assert anchored["reprojection_mm"]["max"] < 0.8
    assert anchored["warnings"] == []

    # Non-monotonic anchor ordering across views is refused cleanly.
    with pytest.raises(ValueError, match="inconsistent with monotonic"):
        surface.curve_lift(
            [
                {"camera": c_front, "mm": _project_mm(c_front, gt0), "anchors": {1: "a", 3: "b", 5: "c"}},
                {"camera": c_side, "mm": _project_mm(c_side, gt1), "anchors": {1: "a", 2: "c", 3: "b"}},
            ],
            "bad_anchors",
        )

    # Inconsistent sheets: shift side view upward by +10 mm in Y.
    shifted_side = [(r, u + 10.0) for r, u in _project_mm(c_side, gt1)]
    inconsistent = surface.curve_lift(
        [
            {"camera": c_front, "mm": _project_mm(c_front, gt0), "weight": 4.0},
            {"camera": c_side, "mm": shifted_side, "weight": 1.0},
        ],
        "clash",
    )
    assert inconsistent["epipolar_miss_mm"]["max"] > 7.0
    assert any("epipolar ray miss" in w for w in inconsistent["warnings"])
    # Higher weight on view 0 keeps view 0 reprojection smaller than view 1.
    assert inconsistent["reprojection_mm"]["per_view"][0]["rms"] < inconsistent["reprojection_mm"]["per_view"][1]["rms"]


def test_horizontal_curve_epipolar_tangency_warning_resolved_by_third_view() -> None:
    ts = np.linspace(0.0, 1.0, 7)
    horiz = np.column_stack(
        (0.04 * np.cos(0.5 * math.pi * ts), np.full_like(ts, 0.02), 0.04 * np.sin(0.5 * math.pi * ts))
    )
    c_front = kata.orbit_camera([0.0, 0.02, 0.0], azimuth_deg=0.0, height_m=0.16)
    c_side = kata.orbit_camera([0.0, 0.02, 0.0], azimuth_deg=90.0, height_m=0.16)
    c_top = kata.orbit_camera([0.0, 0.02, 0.0], azimuth_deg=20.0, elevation_deg=60.0, height_m=0.16)

    two_view = surface.curve_lift(
        [
            {"camera": c_front, "mm": _project_mm(c_front, horiz)},
            {"camera": c_side, "mm": _project_mm(c_side, horiz)},
        ],
        "band_2v",
    )
    assert any(
        span["reason"] == "epipolar_tangency" and span["angle_deg"] < 5.0 for span in two_view["uncertain_spans"]
    )
    assert any("epipolar tangency" in w for w in two_view["warnings"])

    three_view = surface.curve_lift(
        [
            {"camera": c_front, "mm": _project_mm(c_front, horiz)},
            {"camera": c_side, "mm": _project_mm(c_side, horiz)},
            {"camera": c_top, "mm": _project_mm(c_top, horiz[::2])},
        ],
        "band_3v",
    )
    assert three_view["uncertain_spans"] == []
    assert three_view["warnings"] == []
    dense_horiz = np.column_stack(
        (
            0.04 * np.cos(0.5 * math.pi * np.linspace(0.0, 1.0, 200)),
            np.full(200, 0.02),
            0.04 * np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, 200)),
        )
    )
    lifted = _sample_curve(three_view["curves"]["band_3v"]["curve"], count=64)
    assert _max_curve_distance(lifted, dense_horiz) < 0.0015


def test_narrow_baseline_refused_without_prior_and_allowed_with_plane() -> None:
    gt = np.array([[0.0, -0.04, 0.0], [0.0, 0.0, 0.02], [0.0, 0.04, 0.0]])
    c0 = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=40.0, height_m=0.2)
    c_close = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=55.0, height_m=0.2)
    c_opp = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=220.0, height_m=0.2)

    for pairing in ("epipolar", "paired"):
        with pytest.raises(ValueError, match="25 deg minimum"):
            surface.curve_lift(
                [
                    {"camera": c0, "mm": _project_mm(c0, gt)},
                    {"camera": c_close, "mm": _project_mm(c_close, gt)},
                ],
                "narrow",
                pairing=pairing,
            )
        with pytest.raises(ValueError, match="25 deg minimum"):
            surface.curve_lift(
                [
                    {"camera": c0, "mm": _project_mm(c0, gt)},
                    {"camera": c_opp, "mm": _project_mm(c_opp, gt)},
                ],
                "opposite",
                pairing=pairing,
            )

    # With plane prior, shallow baseline succeeds and reports a warning.
    with_plane = surface.curve_lift(
        [
            {"camera": c0, "mm": _project_mm(c0, gt)},
            {"camera": c_close, "mm": _project_mm(c_close, gt)},
        ],
        "guided",
        pairing="paired",
        plane="x=0",
    )
    np.testing.assert_allclose(with_plane["points"], gt, atol=1e-6)
    assert any("shallow multi-view baseline" in w for w in with_plane["warnings"])


def test_mirror_side_swap_and_midline_no_duplicate() -> None:
    gt_side = np.array([[0.02, -0.03, 0.01], [0.035, 0.0, 0.025], [0.025, 0.03, 0.015]])
    c_front = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.16)
    c_side = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.16)
    res = surface.curve_lift(
        [
            {"camera": c_front, "mm": _project_mm(c_front, gt_side)},
            {"camera": c_side, "mm": _project_mm(c_side, gt_side)},
        ],
        "jaw.L",
        pairing="paired",
        mirror=True,
    )
    assert set(res["curves"]) == {"jaw.L", "jaw.R"}
    assert set(res["drawing"]) == {"jaw.L", "jaw.R"}
    left = _sample_curve(res["curves"]["jaw.L"]["curve"], count=64)
    right = _sample_curve(res["curves"]["jaw.R"]["curve"], count=64)
    np.testing.assert_allclose(right, left * [-1.0, 1.0, 1.0], atol=1e-6)

    # Midline curve on x=0 with mirror=True stays a single curve.
    mid = surface.curve_lift(
        [{"camera": c_side, "mm": [(0.0, -20.0), (-15.0, 20.0)]}],
        "midline",
        plane="x=0",
        mirror=True,
    )
    assert list(mid["curves"]) == ["midline"]
    assert list(mid["drawing"]) == ["midline"]


@pytest.mark.gpu
def test_drawing_ribbons_render_over_backdrop() -> None:
    bg_rgb = np.full((128, 128, 3), [30, 40, 60], dtype=np.uint8)
    bg = kata.Image(bg_rgb, "srgb")
    gt = np.array([[0.01, -0.035, 0.0], [0.03, 0.0, 0.015], [0.015, 0.035, 0.0]])
    c_front = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.12)
    c_side = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.12)

    lifted = surface.curve_lift(
        [
            {"camera": c_front, "mm": _project_mm(c_front, gt)},
            {"camera": c_side, "mm": _project_mm(c_side, gt)},
        ],
        "cheek.L",
        pairing="paired",
        mirror=True,
    )
    pic = kata.render(
        lifted["drawing"],
        c_front,
        look={
            "shader": "polygroup",
            "attribute": "curve_group",
            "backdrop": {"image": bg, "mode": "contour"},
        },
        size=(128, 128),
    )
    part_id = pic.images["id"].pixels[..., 0]
    assert int((part_id == 0).sum()) > 15
    assert int((part_id == 1).sum()) > 15
    # Backdrop stays visible outside the ribbons, while ribbon pixels carry their curve color over it.
    fg = part_id >= 0
    np.testing.assert_array_equal(pic.images["color"].pixels[~fg, :3], bg_rgb[~fg])
    assert not np.array_equal(pic.images["color"].pixels[fg, :3], bg_rgb[fg])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"views": [], "name": "a"}, "nonempty sequence"),
        (
            {"views": [{"camera": kata.orbit_camera([0, 0, 0], height_m=0.2), "mm": [(0, 0), (10, 10)]}], "name": ""},
            "nonempty string",
        ),
        (
            {"views": [{"camera": kata.orbit_camera([0, 0, 0], height_m=0.2), "mm": [(0, 0), (10, 10)]}], "name": "a"},
            "requires plane or surface",
        ),
        (
            {
                "views": [{"camera": kata.orbit_camera([0, 0, 0], height_m=0.2), "mm": [(0, 0), (10, 10)]}],
                "name": "a",
                "plane": "x=0",
                "surface": _flat_sheet(),
            },
            "at most one of plane or surface",
        ),
        (
            {
                "views": [{"camera": kata.orbit_camera([0, 0, 0], height_m=0.2), "mm": [(0, 0), (10, 10)]}],
                "name": "a",
                "silhouette": True,
            },
            "silhouette=True requires surface",
        ),
        (
            {
                "views": [{"camera": kata.orbit_camera([0, 0, 0], height_m=0.2), "mm": [(0, 0), (10, 10)]}],
                "name": "a",
                "plane": "x=0",
                "offset_m": 0.01,
            },
            "offset_m requires surface",
        ),
        (
            {
                "views": [{"camera": kata.orbit_camera([0, 0, 0], height_m=0.2), "px": [(10, 10), (20, 20)]}],
                "name": "a",
                "plane": "z=0",
            },
            "requires 'size'",
        ),
        (
            {
                "views": [
                    {
                        "camera": kata.orbit_camera([0, 0, 0], azimuth_deg=90.0, height_m=0.2),
                        "mm": [(0, 0), (10, 10), (0, 20), (0, 0)],
                    }
                ],
                "name": "a",
                "plane": "x=0",
                "closed": True,
            },
            "omits the closing duplicate",
        ),
    ],
)
def test_validation_errors(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        surface.curve_lift(**kwargs)
