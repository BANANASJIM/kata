"""Tests for 1D feature-curve sliding lock in deform.surface_relax."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import deform, source, topology

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def _point_to_polyline_dist(pt: NDArray[np.float64], poly: NDArray[np.float64], *, closed: bool = False) -> float:
    count = len(poly)
    seg_count = count if closed else count - 1
    best_d2 = float("inf")
    for i in range(seg_count):
        a = poly[i]
        b = poly[(i + 1) % count]
        ab = b - a
        len_sq = float(np.dot(ab, ab))
        if len_sq <= 1e-24:
            continue
        t = float(np.clip(np.dot(pt - a, ab) / len_sq, 0.0, 1.0))
        cand = a + ab * t
        d2 = float(np.sum((cand - pt) ** 2))
        best_d2 = min(best_d2, d2)
    return float(np.sqrt(best_d2))


def _curved_ridge_surface(
    us: NDArray[np.float64],
    vs: NDArray[np.float64],
    *,
    arc_radius: float = 0.45,
    ridge_height: float = 0.09,
    half_width: float = 0.16,
) -> tuple[NDArray[np.float32], list[list[int]]]:
    """Build a curved 3D V-ridge surface: v=0 is the curved ridge crest, v in [-1, 1] descends symmetrically."""
    nu, nv = len(us), len(vs)
    pts: list[list[float]] = []
    for v in vs:
        rad = arc_radius + float(v) * half_width
        z = ridge_height * (1.0 - abs(float(v)))
        for u in us:
            angle = float(u)
            pts.append([rad * float(np.sin(angle)), rad * float(np.cos(angle)) - arc_radius, z])
    quads = [
        [r * nu + c, r * nu + c + 1, (r + 1) * nu + c + 1, (r + 1) * nu + c]
        for r in range(nv - 1)
        for c in range(nu - 1)
    ]
    return np.asarray(pts, dtype=np.float32), quads


def _skewed_curved_ridge_case(
    *,
    id_base: int = (1 << 63) + 12000,
) -> tuple[kata.Geometry, kata.Geometry, list[list[int]], NDArray[np.intp], NDArray[np.float64]]:
    """Create a skewed, high-aspect quad strip straddling a curved 3D ridge crest plus a dense reference target."""
    # Dense reference target on the exact curved 3D ridge.
    us_t = np.linspace(-0.70, 0.70, 49)
    vs_t = np.linspace(-1.0, 1.0, 17)
    t_pts, t_quads = _curved_ridge_surface(us_t, vs_t)
    target = kata.Geometry.polygons(t_pts, t_quads, 4)

    # Source mesh: 7 columns along the arc (angles in [-0.6, 0.6]), 5 rows across the ridge (v in [-1..1]).
    # Row r=2 (v=0) is the curved 3D ridge crest. Bunch and shear interior ridge & slope vertices to induce severe
    # quad aspect (> 6:1) and skew (> 55 deg) right along the ridge.
    base_us = np.linspace(-0.6, 0.6, 7)
    vs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    nu, nv = len(base_us), len(vs)
    arc_radius = 0.45
    ridge_height = 0.09
    half_width = 0.16

    # Asymmetric bunching on the ridge and opposite-phase shear on adjacent slope rows.
    ridge_us = np.array([-0.6, -0.52, -0.40, -0.22, 0.04, 0.36, 0.6])
    slope_neg_us = np.array([-0.6, -0.28, -0.08, 0.14, 0.34, 0.50, 0.6])
    slope_pos_us = np.array([-0.6, -0.50, -0.34, -0.14, 0.08, 0.28, 0.6])
    row_us = [base_us, slope_neg_us, ridge_us, slope_pos_us, base_us]

    pts: list[list[float]] = []
    for r, v in enumerate(vs):
        rad = arc_radius + float(v) * half_width
        z = ridge_height * (1.0 - abs(float(v)))
        pts.extend([rad * float(np.sin(angle)), rad * float(np.cos(angle)) - arc_radius, z] for angle in row_us[r])
    quads = [
        [r * nu + c, r * nu + c + 1, (r + 1) * nu + c + 1, (r + 1) * nu + c]
        for r in range(nv - 1)
        for c in range(nu - 1)
    ]
    pids = np.arange(id_base, id_base + len(pts), dtype=np.uint64)
    src = kata.Geometry.polygons(np.asarray(pts, dtype=np.float32), quads, 4, point_ids=pids)

    ridge_rows = np.array([2 * nu + c for c in range(nu)], dtype=np.intp)
    ridge_edges = [[int(pids[ridge_rows[i]]), int(pids[ridge_rows[i + 1]])] for i in range(nu - 1)]
    ridge_polyline = np.asarray(pts, dtype=np.float64)[ridge_rows]
    return src, target, ridge_edges, ridge_rows, ridge_polyline


@pytest.mark.parametrize("mode", ["laplacian", "equalize", "isotropic"])
def test_curved_3d_ridge_feature_lock_relaxes_all_modes_on_1d_curve(mode: str) -> None:
    src, target, ridge_edges, ridge_rows, ridge_polyline = _skewed_curved_ridge_case()
    out, report = deform.surface_relax(
        src,
        target,
        iterations=40,
        step=0.45,
        mode=mode,
        max_aspect=3.5,
        feature_edges=ridge_edges,
    )

    assert report["feature_vertices_sliding"] == len(ridge_rows) - 2
    assert report["feature_vertices_pinned"] == 2
    assert report["feature_max_curve_deviation_m"] < 1e-6
    assert report["folds"]["inverted"] == 0
    assert report["folds"]["collapsed"] == 0
    assert report["quad_skew_max_deg_before"] > 50.0
    assert report["quad_skew_max_deg_after"] < report["quad_skew_max_deg_before"] * 0.55
    assert report["quad_aspect_max_after"] < report["quad_aspect_max_before"] * 0.75

    # Endpoints (deg == 1) stay bit-exact (0.0 m displacement).
    for end_row in (int(ridge_rows[0]), int(ridge_rows[-1])):
        np.testing.assert_array_equal(out.point["position"][end_row], src.point["position"][end_row])

    # Every sliding interior ridge vertex actually slides along the 1D curve while staying < 1e-6 m on it.
    moved_sliding = 0
    for row in ridge_rows[1:-1]:
        before_p = src.point["position"][row].astype(np.float64)
        after_p = out.point["position"][row].astype(np.float64)
        if float(np.linalg.norm(after_p - before_p)) > 1e-3:
            moved_sliding += 1
        dev = _point_to_polyline_dist(after_p, ridge_polyline, closed=False)
        assert dev < 1e-6, f"mode={mode} row={row} left 1D feature curve by {dev} m"
    assert moved_sliding >= 3

    # Topology remains manifold with unchanged point and face IDs.
    topo_rep = topology.cage_topology(out)
    assert topo_rep["non_manifold_edges"] == []
    np.testing.assert_array_equal(out.point["id"], src.point["id"])
    np.testing.assert_array_equal(out.face["id"], src.face["id"])


def _bunched_7x7_grid() -> tuple[kata.Geometry, kata.Geometry, list[float], list[float], NDArray[np.uint64]]:
    plane = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)
    xs = [0.0, 0.04, 0.12, 0.30, 0.58, 0.82, 1.0]
    ys = [0.0, 0.05, 0.14, 0.35, 0.62, 0.85, 1.0]
    pts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float32)
    quads = [[r * 7 + c, r * 7 + c + 1, (r + 1) * 7 + c + 1, (r + 1) * 7 + c] for r in range(6) for c in range(6)]
    pids = np.arange(2000, 2000 + len(pts), dtype=np.uint64)
    return kata.Geometry.polygons(pts, quads, 4, point_ids=pids), plane, xs, ys, pids


def test_endpoints_t_junctions_and_fixed_pins() -> None:
    grid, plane, xs, ys, pids = _bunched_7x7_grid()

    # 1. T-junction: horizontal bar across row 3 (cols 0..6) + vertical stem (rows 0..3, col 3).
    t_edges = [[int(pids[3 * 7 + c]), int(pids[3 * 7 + c + 1])] for c in range(6)] + [
        [int(pids[r * 7 + 3]), int(pids[(r + 1) * 7 + 3])] for r in range(3)
    ]

    out_t, rep_t = deform.surface_relax(
        grid,
        plane,
        iterations=30,
        step=0.45,
        mode="isotropic",
        feature_edges=t_edges,
    )
    # Pinned: 3 endpoints (row 3 col 0, row 3 col 6, row 0 col 3) + 1 T-junction (row 3 col 3) = 4.
    # Sliding: (row 3 cols 1,2,4,5) + (rows 1,2 col 3) = 6.
    assert rep_t["feature_vertices_pinned"] == 4
    assert rep_t["feature_vertices_sliding"] == 6
    assert rep_t["feature_max_curve_deviation_m"] < 1e-6
    assert rep_t["folds"]["inverted"] == 0

    for row in (3 * 7 + 0, 3 * 7 + 6, 0 * 7 + 3, 3 * 7 + 3):
        np.testing.assert_array_equal(out_t.point["position"][row], grid.point["position"][row])

    for c in (1, 2, 4, 5):
        row = 3 * 7 + c
        assert abs(float(out_t.point["position"][row, 1]) - ys[3]) < 1e-6
        assert abs(float(out_t.point["position"][row, 0] - grid.point["position"][row, 0])) > 1e-2

    for r in (1, 2):
        row = r * 7 + 3
        assert abs(float(out_t.point["position"][row, 0]) - xs[3]) < 1e-6
        assert abs(float(out_t.point["position"][row, 1] - grid.point["position"][row, 1])) > 1e-2

    # 2. Sharp 90-degree L-corner + explicit fixed pin on an interior smooth feature vertex.
    l_edges = [[int(pids[2 * 7 + c]), int(pids[2 * 7 + c + 1])] for c in range(1, 5)] + [
        [int(pids[r * 7 + 5]), int(pids[(r + 1) * 7 + 5])] for r in range(2, 5)
    ]
    corner_row = 2 * 7 + 5
    extra_fixed_row = 2 * 7 + 3
    out_l, rep_l = deform.surface_relax(
        grid,
        plane,
        iterations=25,
        step=0.45,
        mode="equalize",
        fixed=[int(pids[extra_fixed_row])],
        feature_edges=np.asarray(l_edges, dtype=np.uint64),
        corner_angle_deg=45.0,
    )
    assert rep_l["feature_vertices_pinned"] == 4
    assert rep_l["feature_vertices_sliding"] == 4
    assert rep_l["feature_max_curve_deviation_m"] < 1e-6
    for row in (2 * 7 + 1, 5 * 7 + 5, corner_row, extra_fixed_row):
        np.testing.assert_array_equal(out_l.point["position"][row], grid.point["position"][row])


def test_corner_angle_threshold_switches_smooth_bend_to_pinned() -> None:
    grid, plane, xs, ys, pids = _bunched_7x7_grid()
    bend_pts = grid.point["position"].copy()
    tan30 = float(np.tan(np.radians(30.0)))
    for c in range(4, 7):
        dx = xs[c] - xs[3]
        bend_pts[3 * 7 + c, 1] = ys[3] + dx * tan30
        bend_pts[4 * 7 + c, 1] = max(float(bend_pts[4 * 7 + c, 1]), bend_pts[3 * 7 + c, 1] + 0.08)
        bend_pts[5 * 7 + c, 1] = max(float(bend_pts[5 * 7 + c, 1]), bend_pts[4 * 7 + c, 1] + 0.08)
        bend_pts[6 * 7 + c, 1] = max(float(bend_pts[6 * 7 + c, 1]), bend_pts[5 * 7 + c, 1] + 0.10)
    quads = [[r * 7 + c, r * 7 + c + 1, (r + 1) * 7 + c + 1, (r + 1) * 7 + c] for r in range(6) for c in range(6)]
    bend_grid = kata.Geometry.polygons(bend_pts, quads, 4, point_ids=pids)
    horiz_edges = [[int(pids[3 * 7 + c]), int(pids[3 * 7 + c + 1])] for c in range(6)]

    out_smooth, rep_smooth = deform.surface_relax(
        bend_grid,
        plane,
        iterations=25,
        step=0.4,
        mode="equalize",
        feature_edges=horiz_edges,
        corner_angle_deg=45.0,
    )
    out_sharp, rep_sharp = deform.surface_relax(
        bend_grid,
        plane,
        iterations=25,
        step=0.4,
        mode="equalize",
        feature_edges=horiz_edges,
        corner_angle_deg=20.0,
    )
    assert rep_smooth["feature_vertices_pinned"] == 2
    assert rep_smooth["feature_vertices_sliding"] == 5
    assert rep_sharp["feature_vertices_pinned"] == 3
    assert rep_sharp["feature_vertices_sliding"] == 4
    np.testing.assert_array_equal(out_sharp.point["position"][3 * 7 + 3], bend_grid.point["position"][3 * 7 + 3])
    assert (
        float(np.linalg.norm(out_smooth.point["position"][3 * 7 + 3] - bend_grid.point["position"][3 * 7 + 3])) > 1e-3
    )
    assert rep_smooth["feature_max_curve_deviation_m"] < 1e-6


def test_preserve_creases_preserve_seams_and_feature_regions() -> None:
    src, target, _ridge_edges, ridge_rows, ridge_polyline = _skewed_curved_ridge_case(id_base=5000)
    nu = len(ridge_rows)

    # 1. preserve_creases=True locks only edges with edge["crease"] > 0 (ignoring crease == 0.0).
    edge_pairs: list[list[int]] = [[int(ridge_rows[i]), int(ridge_rows[i + 1])] for i in range(nu - 1)]
    edge_pairs.append([int(1 * nu + 2), int(1 * nu + 3)])  # zero-crease edge must NOT be locked
    creases = np.array([1.0] * (nu - 1) + [0.0], dtype=np.float32)
    creased = src.replace(edge={"point": np.asarray(edge_pairs, dtype=np.int32), "crease": creases})

    out_crease, rep_crease = deform.surface_relax(
        creased,
        target,
        iterations=35,
        step=0.45,
        mode="equalize",
        preserve_creases=True,
    )
    assert rep_crease["feature_vertices_sliding"] == nu - 2
    assert rep_crease["feature_vertices_pinned"] == 2
    assert rep_crease["feature_max_curve_deviation_m"] < 1e-6
    assert rep_crease["quad_skew_max_deg_after"] < rep_crease["quad_skew_max_deg_before"] * 0.55
    # Verify edge["crease"] attribute survives relaxation untouched.
    assert "crease" in out_crease.edge
    np.testing.assert_allclose(out_crease.edge["crease"], creases)

    # 2. preserve_seams=True locks only edge["seam"] == True edges and keeps split UV seams welded.
    seam_flags = np.array([True] * (nu - 1) + [False], dtype=bool)
    uv = np.zeros((len(src.corner["point"]), 2), dtype=np.float32)
    # Introduce a UV seam discontinuity across the ridge (rows >= 2 get +0.5 U offset).
    corners = src.corner["point"]
    pos = src.point["position"]
    for ci, pt_row in enumerate(corners.tolist()):
        face_row = (ci // 4) // (nu - 1)
        u_off = 0.5 if face_row >= 2 else 0.0
        uv[ci] = [float(pos[pt_row, 0]) + u_off, float(pos[pt_row, 1])]
    seamed = src.replace(
        corner={"uv": uv},
        edge={"point": np.asarray(edge_pairs, dtype=np.int32), "seam": seam_flags},
    )
    out_seam, rep_seam = deform.surface_relax(
        seamed,
        target,
        iterations=35,
        step=0.45,
        mode="equalize",
        preserve_seams=True,
    )
    assert rep_seam["feature_vertices_sliding"] == nu - 2
    assert rep_seam["feature_vertices_pinned"] == 2
    assert rep_seam["feature_max_curve_deviation_m"] < 1e-6
    np.testing.assert_array_equal(out_seam.corner["uv"], uv)
    # Bit-identical positions between creased (unsplit) and seamed (UV-split) relaxations!
    np.testing.assert_array_equal(out_seam.point["position"], out_crease.point["position"])

    # 3. feature_regions matching edge["region/<name>"].
    edge_reg_mask = np.array([True] * (nu - 1) + [False], dtype=bool)
    with_edge_reg = src.replace(
        edge={"point": np.asarray(edge_pairs, dtype=np.int32), "region/ridge_line": edge_reg_mask}
    )
    out_ereg, rep_ereg = deform.surface_relax(
        with_edge_reg,
        target,
        iterations=35,
        step=0.45,
        mode="equalize",
        feature_regions=["ridge_line"],
    )
    assert rep_ereg["feature_vertices_sliding"] == nu - 2
    assert rep_ereg["feature_vertices_pinned"] == 2
    assert rep_ereg["feature_max_curve_deviation_m"] < 1e-6
    np.testing.assert_array_equal(out_ereg.point["position"], out_crease.point["position"])

    # 4. feature_regions matching boundary edges of face["region/<name>"] (upper slope vs lower slope interface).
    n_faces = len(src.face["size"])
    upper_mask = np.array([(f // (nu - 1)) >= 2 for f in range(n_faces)], dtype=bool)
    with_face_reg = src.replace(face={"region/upper_slope": upper_mask})
    out_freg, rep_freg = deform.surface_relax(
        with_face_reg,
        target,
        iterations=35,
        step=0.45,
        mode="equalize",
        feature_regions=["upper_slope"],
    )
    assert rep_freg["feature_vertices_sliding"] == nu - 2
    assert rep_freg["feature_vertices_pinned"] == 2
    assert rep_freg["feature_max_curve_deviation_m"] < 1e-6
    for row in ridge_rows[1:-1]:
        assert _point_to_polyline_dist(out_freg.point["position"][row].astype(np.float64), ridge_polyline) < 1e-6
    np.testing.assert_array_equal(out_freg.point["position"], out_crease.point["position"])


def test_closed_smooth_feature_loop_and_max_slide_clamp() -> None:
    plane = kata.Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2, 3]], 4)
    # 16-segment circular ring (22.5 deg per segment < 45 deg corner threshold -> all 16 vertices slide smoothly!).
    n_seg = 16
    u = np.linspace(0.0, 1.0, n_seg, endpoint=False)
    angles_inner = (u + 0.06 * np.sin(2.0 * np.pi * u)) * (2.0 * np.pi)
    angles_outer = u * (2.0 * np.pi)
    radii = [0.20, 0.30, 0.40]
    pts: list[list[float]] = []
    for r_idx, rad in enumerate(radii):
        angs = angles_inner if r_idx == 1 else angles_outer
        pts.extend([rad * float(np.cos(a)), rad * float(np.sin(a)), 0.0] for a in angs)
    quads = [
        [r * n_seg + i, r * n_seg + (i + 1) % n_seg, (r + 1) * n_seg + (i + 1) % n_seg, (r + 1) * n_seg + i]
        for r in range(2)
        for i in range(n_seg)
    ]
    pids = np.arange(7000, 7000 + len(pts), dtype=np.uint64)
    ring = kata.Geometry.polygons(np.asarray(pts, dtype=np.float32), quads, 4, point_ids=pids)

    loop_rows = np.arange(n_seg, 2 * n_seg, dtype=np.intp)
    loop_edges = [[int(pids[loop_rows[i]]), int(pids[loop_rows[(i + 1) % n_seg]])] for i in range(n_seg)]
    loop_poly = np.asarray(pts, dtype=np.float64)[loop_rows]

    out_loop, rep_loop = deform.surface_relax(
        ring,
        plane,
        iterations=35,
        step=0.45,
        mode="equalize",
        feature_edges=loop_edges,
    )
    assert rep_loop["feature_vertices_sliding"] == n_seg
    assert rep_loop["feature_vertices_pinned"] == 0
    assert rep_loop["feature_max_curve_deviation_m"] < 1e-6
    assert rep_loop["quad_skew_max_deg_after"] < rep_loop["quad_skew_max_deg_before"] * 0.4
    assert rep_loop["folds"]["inverted"] == 0
    for row in loop_rows:
        dev = _point_to_polyline_dist(out_loop.point["position"][row].astype(np.float64), loop_poly, closed=True)
        assert dev < 1e-6

    # max_slide_m caps sliding displacement while keeping every vertex strictly on the 1D loop.
    out_cap, rep_cap = deform.surface_relax(
        ring,
        plane,
        iterations=35,
        step=0.45,
        mode="equalize",
        feature_edges=loop_edges,
        max_slide_m=0.004,
    )
    assert rep_cap["peak_move_m"] <= 0.004 + 1e-5
    assert rep_cap["feature_max_curve_deviation_m"] < 1e-6
    shifts = np.linalg.norm(out_cap.point["position"] - ring.point["position"], axis=1)
    assert float(shifts.max()) <= 0.004 + 1e-5


def _assert_mirror_symmetric(
    pos: NDArray[np.float64], nu: int, nv: int, *, tol: float = 1e-5, mid_tol: float = 1e-6
) -> None:
    half = nu // 2
    for r in range(nv):
        mid = pos[r * nu + half]
        assert abs(mid[0]) < mid_tol, f"midline row {r} drifted off X=0: x={mid[0]}"
        for c in range(half):
            left = pos[r * nu + c]
            right = pos[r * nu + (nu - 1 - c)]
            assert abs(left[0] + right[0]) < tol, f"X asymmetry at ({r},{c}): {left} vs {right}"
            assert abs(left[1] - right[1]) < tol, f"Y asymmetry at ({r},{c}): {left} vs {right}"
            assert abs(left[2] - right[2]) < tol, f"Z asymmetry at ({r},{c}): {left} vs {right}"


def test_exact_x_mirror_symmetry_across_transverse_feature_curve() -> None:
    us_t = np.linspace(-0.70, 0.70, 49)
    vs_t = np.linspace(-1.0, 1.0, 17)
    t_pts, t_quads = _curved_ridge_surface(us_t, vs_t)
    target = kata.Geometry.polygons(t_pts, t_quads, 4)

    base_us = np.array([-0.60, -0.40, -0.20, 0.0, 0.20, 0.40, 0.60])
    ridge_us = np.array([-0.60, -0.50, -0.34, 0.0, 0.34, 0.50, 0.60])
    slope_us = np.array([-0.60, -0.24, -0.10, 0.0, 0.10, 0.24, 0.60])
    vs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    nu, nv = len(base_us), len(vs)
    row_us = [base_us, slope_us, ridge_us, slope_us, base_us]

    arc_radius, ridge_height, half_width = 0.45, 0.09, 0.16
    pts: list[list[float]] = []
    for r, v in enumerate(vs):
        rad = arc_radius + float(v) * half_width
        z = ridge_height * (1.0 - abs(float(v)))
        pts.extend(
            [0.0 if angle == 0.0 else rad * float(np.sin(angle)), rad * float(np.cos(angle)) - arc_radius, z]
            for angle in row_us[r]
        )
    quads = [
        [r * nu + c, r * nu + c + 1, (r + 1) * nu + c + 1, (r + 1) * nu + c]
        for r in range(nv - 1)
        for c in range(nu - 1)
    ]
    pids = np.arange(9000, 9000 + len(pts), dtype=np.uint64)
    sym_mesh = kata.Geometry.polygons(np.asarray(pts, dtype=np.float32), quads, 4, point_ids=pids)

    ridge_edges = [[int(pids[2 * nu + c]), int(pids[2 * nu + c + 1])] for c in range(nu - 1)]
    midline_ids = [int(pids[r * nu + 3]) for r in range(1, nv - 1)]

    # 1. With X=0 plane slide: transverse midline intersection pins at X=0 while left/right halves mirror identically.
    out_sym, rep_sym = deform.surface_relax(
        sym_mesh,
        target,
        iterations=35,
        step=0.45,
        mode="equalize",
        slides=[{"ids": midline_ids, "plane": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}],
        feature_edges=ridge_edges,
    )
    assert rep_sym["feature_vertices_pinned"] == 3
    assert rep_sym["feature_vertices_sliding"] == 4
    assert rep_sym["feature_max_curve_deviation_m"] < 1e-6
    assert rep_sym["folds"]["inverted"] == 0
    assert rep_sym["quad_skew_max_deg_after"] < rep_sym["quad_skew_max_deg_before"] * 0.6
    _assert_mirror_symmetric(out_sym.point["position"].astype(np.float64), nu, nv)

    # 2. Without explicit plane slide: smooth interpolated feature-curve tangents prevent symmetry breaking
    #    on both the curved 3D ridge and a flat symmetric curved arc (f32 epsilon < 1e-6 m).
    out_noslide, rep_noslide = deform.surface_relax(
        sym_mesh,
        target,
        iterations=35,
        step=0.45,
        mode="equalize",
        feature_edges=ridge_edges,
    )
    assert rep_noslide["feature_vertices_pinned"] == 2
    assert rep_noslide["feature_vertices_sliding"] == 5
    assert rep_noslide["feature_max_curve_deviation_m"] < 1e-6
    _assert_mirror_symmetric(out_noslide.point["position"].astype(np.float64), nu, nv, tol=3e-5, mid_tol=2e-5)

    plane = kata.Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2, 3]], 4)
    flat_pos = sym_mesh.point["position"].copy()
    flat_pos[:, 2] = 0.0
    flat_sym = sym_mesh.replace(point={"position": flat_pos})
    out_flat, rep_flat = deform.surface_relax(
        flat_sym,
        plane,
        iterations=35,
        step=0.45,
        mode="equalize",
        feature_edges=ridge_edges,
    )
    assert rep_flat["feature_max_curve_deviation_m"] < 1e-6
    _assert_mirror_symmetric(out_flat.point["position"].astype(np.float64), nu, nv, tol=1e-6, mid_tol=1e-6)


def test_in_plane_midline_feature_curve_slides_strictly_on_symmetry_plane() -> None:
    plane = kata.Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2, 3]], 4)
    xs_v = [-0.4, -0.2, 0.0, 0.2, 0.4]
    ys_v = [0.0, 0.04, 0.14, 0.40, 1.0]
    v_pts = np.array([[x, y, 0.0] for y in ys_v for x in xs_v], dtype=np.float32)
    v_quads = [[r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c] for r in range(4) for c in range(4)]
    v_pids = np.arange(9500, 9500 + len(v_pts), dtype=np.uint64)
    v_mesh = kata.Geometry.polygons(v_pts, v_quads, 4, point_ids=v_pids)
    v_edges = [[int(v_pids[r * 5 + 2]), int(v_pids[(r + 1) * 5 + 2])] for r in range(4)]
    v_mid_ids = [int(v_pids[r * 5 + 2]) for r in range(1, 4)]

    out_inplane, rep_inplane = deform.surface_relax(
        v_mesh,
        plane,
        iterations=25,
        step=0.45,
        mode="isotropic",
        slides=[{"ids": v_mid_ids, "plane": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}],
        feature_edges=v_edges,
    )
    assert rep_inplane["feature_vertices_pinned"] == 2
    assert rep_inplane["feature_vertices_sliding"] == 3
    assert rep_inplane["feature_max_curve_deviation_m"] < 1e-6
    for r in range(1, 4):
        idx = r * 5 + 2
        assert abs(float(out_inplane.point["position"][idx, 0])) < 1e-7
        assert abs(float(out_inplane.point["position"][idx, 1] - v_mesh.point["position"][idx, 1])) > 1e-2


def test_partial_inplane_feature_chain_bending_off_plane_stays_on_both_curve_and_plane() -> None:
    plane = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)
    # 5-row quad strip: feature column runs on X=0 for v0=(0,0) - v1=(0,0.03) - v2=(0,0.06),
    # then bends smoothly by 30 deg into +X for v3 and v4.
    bend = np.radians(30.0)
    dx, dy = float(np.sin(bend)), float(np.cos(bend))
    spine = [
        (0.0, 0.0),
        (0.0, 0.03),
        (0.0, 0.06),
        (0.18 * dx, 0.06 + 0.18 * dy),
        (0.36 * dx, 0.06 + 0.36 * dy),
    ]
    pts: list[list[float]] = []
    for sx, sy in spine:
        pts.extend([[sx - 0.12, sy, 0.0], [sx, sy, 0.0], [sx + 0.12, sy, 0.0]])
    quads = [[r * 3 + c, r * 3 + c + 1, (r + 1) * 3 + c + 1, (r + 1) * 3 + c] for r in range(4) for c in range(2)]
    pids = np.arange(9700, 9700 + len(pts), dtype=np.uint64)
    strip = kata.Geometry.polygons(np.asarray(pts, dtype=np.float32), quads, 4, point_ids=pids)

    feat_rows = [r * 3 + 1 for r in range(5)]
    feat_edges = [[int(pids[feat_rows[i]]), int(pids[feat_rows[i + 1]])] for i in range(4)]
    feat_poly = np.asarray(pts, dtype=np.float64)[feat_rows]

    # Only v1 (row 1) is constrained to X=0; v2..v3 are unconstrained by the plane.
    for mode in ("laplacian", "equalize", "isotropic"):
        out, rep = deform.surface_relax(
            strip,
            plane,
            iterations=80,
            step=0.5,
            mode=mode,
            slides=[{"ids": [int(pids[feat_rows[1]])], "plane": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}],
            feature_edges=feat_edges,
        )
        assert rep["feature_max_curve_deviation_m"] < 1e-6, f"mode={mode} dev={rep['feature_max_curve_deviation_m']}"
        assert rep["folds"]["inverted"] == 0
        p1 = out.point["position"][feat_rows[1]].astype(np.float64)
        assert abs(p1[0]) < 1e-6, f"mode={mode} v1 left X=0 plane: x={p1[0]}"
        assert 0.0 <= p1[1] <= 0.06 + 1e-6, f"mode={mode} v1 left coplanar sub-interval: y={p1[1]}"
        assert _point_to_polyline_dist(p1, feat_poly) < 1e-6


def test_transverse_open_boundary_feature_intersection_respects_boundary_modes() -> None:
    plane = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)
    # 3x3 slanted quad patch: bottom open boundary runs along y=0 (rows 0..2),
    # feature chain runs along boundary (0 -> 1) then enters interior at 18.4 deg (< 45 deg) via (1 -> 4 -> 7).
    slanted_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.6, 0.1, 0.0],
            [0.95, 0.12, 0.0],
            [0.0, 0.45, 0.0],
            [0.9, 0.2, 0.0],
            [1.15, 0.25, 0.0],
        ],
        dtype=np.float32,
    )
    quads = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    pids = np.arange(9800, 9809, dtype=np.uint64)
    patch = kata.Geometry.polygons(slanted_pts, quads, 4, point_ids=pids)
    feat_edges = [[int(pids[0]), int(pids[1])], [int(pids[1]), int(pids[4])], [int(pids[4]), int(pids[7])]]

    # Under boundary="fix" and boundary="slide", vertex 1 (transverse open-boundary intersection) stays pinned on y=0.
    for bdy in ("fix", "slide"):
        out_b, rep_b = deform.surface_relax(
            patch,
            plane,
            iterations=30,
            step=0.45,
            mode="laplacian",
            boundary=bdy,
            feature_edges=feat_edges,
        )
        assert rep_b["feature_max_curve_deviation_m"] < 1e-6
        np.testing.assert_array_equal(out_b.point["position"][1], patch.point["position"][1])
        assert rep_b["feature_vertices_pinned"] == 3  # endpoints 0, 7 + transverse boundary vertex 1
        assert rep_b["feature_vertices_sliding"] == 1  # interior vertex 4

    # Under boundary="free", vertex 1 is free to slide along the smooth 1D feature curve into the interior.
    out_free, rep_free = deform.surface_relax(
        patch,
        plane,
        iterations=30,
        step=0.45,
        mode="laplacian",
        boundary="free",
        feature_edges=feat_edges,
    )
    assert rep_free["feature_vertices_pinned"] == 2
    assert rep_free["feature_vertices_sliding"] == 2
    assert rep_free["feature_max_curve_deviation_m"] < 1e-6
    assert float(out_free.point["position"][1, 1]) > 1e-3


def _small_4x4_grid() -> tuple[kata.Geometry, kata.Geometry]:
    plane = kata.Geometry.polygons([[-1, -1, 0], [2, -1, 0], [2, 2, 0], [-1, 2, 0]], [[0, 1, 2, 3]], 4)
    xs = [0.0, 0.1, 0.6, 1.0]
    pts = [[x, y, 0.0] for y in xs for x in xs]
    quads = [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c + 1, (r + 1) * 4 + c] for r in range(3) for c in range(3)]
    pids = np.arange(300, 316, dtype=np.uint64)
    return kata.Geometry.polygons(pts, quads, 4, point_ids=pids), plane


def test_feature_lock_validation() -> None:
    grid, plane = _small_4x4_grid()

    with pytest.raises(ValueError, match="unknown"):
        deform.surface_relax(grid, plane, feature_edges=[[300, 9999]])
    with pytest.raises(ValueError, match="not a polygon edge"):
        deform.surface_relax(grid, plane, feature_edges=[[300, 305]])
    with pytest.raises(ValueError, match="distinct"):
        deform.surface_relax(grid, plane, feature_edges=[[301, 301]])
    with pytest.raises(ValueError, match="length 2"):
        deform.surface_relax(grid, plane, feature_edges=[[300, 301, 302]])
    with pytest.raises(ValueError, match=r"\(E, 2\)"):
        deform.surface_relax(grid, plane, feature_edges=np.array([300, 301], dtype=np.uint64))
    with pytest.raises(ValueError, match="no edge region '300,301'"):
        deform.surface_relax(grid, plane, feature_edges="300,301")
    with pytest.raises(TypeError, match="preserve_creases"):
        deform.surface_relax(grid, plane, preserve_creases="yes")
    with pytest.raises(TypeError, match="preserve_seams"):
        deform.surface_relax(grid, plane, preserve_seams=1)
    with pytest.raises(TypeError, match="feature_regions"):
        deform.surface_relax(grid, plane, feature_regions="seam_line")
    with pytest.raises(ValueError, match="no feature region"):
        deform.surface_relax(grid, plane, feature_regions=["nonexistent"])
    with pytest.raises(ValueError, match="corner_angle_deg"):
        deform.surface_relax(grid, plane, corner_angle_deg=-5.0)
    with pytest.raises(ValueError, match="corner_angle_deg"):
        deform.surface_relax(grid, plane, corner_angle_deg=185.0)
    with pytest.raises(TypeError, match="corner_angle_deg"):
        deform.surface_relax(grid, plane, corner_angle_deg=True)


def test_feature_lock_zero_iterations_and_recipe_replay(tmp_path: Path) -> None:
    grid, plane = _small_4x4_grid()

    _, rep_empty = deform.surface_relax(grid, plane, iterations=5, feature_edges=[], preserve_creases=True)
    assert rep_empty["feature_vertices_sliding"] == 0
    assert rep_empty["feature_vertices_pinned"] == 0
    assert rep_empty["feature_max_curve_deviation_m"] == 0.0

    row_edges = [[304, 305], [305, 306], [306, 307]]
    _, rep_zero = deform.surface_relax(grid, plane, iterations=0, feature_edges=row_edges)
    assert rep_zero["feature_vertices_sliding"] == 2
    assert rep_zero["feature_vertices_pinned"] == 2
    assert rep_zero["feature_max_curve_deviation_m"] == 0.0

    lib = kata.Library(tmp_path / "lib")
    g_a = lib.add("grid", grid, kind="geometry", source="test", author="test", license="MIT")
    p_a = lib.add("plane", plane, kind="geometry", source="test", author="test", license="MIT")
    ch = (
        kata.Character(lib)
        .apply(source.load, "grid", value=g_a)
        .apply(source.load, "plane", value=p_a)
        .apply(
            deform.surface_relax,
            "grid",
            id="relax_feat",
            target="plane",
            iterations=15,
            step=0.45,
            mode="equalize",
            feature_edges=row_edges,
        )
    )
    saved = tmp_path / "saved_relax_feat"
    kata.save(ch, saved)
    shutil.rmtree(saved / "cache")
    rebuilt = kata.open(saved, lib)
    orig_g, reb_g = ch["grid"], rebuilt["grid"]
    assert isinstance(orig_g, kata.Geometry)
    assert isinstance(reb_g, kata.Geometry)
    np.testing.assert_array_equal(reb_g.point["position"], orig_g.point["position"])


def test_surface_relax_slides_target_region_open_symmetry_and_literal() -> None:
    # Open symmetric curved ridge target across X=0 with edge["region/crest"].
    # Triangulate symmetrically across X=0 so the target surface itself is bit-mirror-symmetric.
    us = np.linspace(-0.5, 0.5, 9)
    vs = np.linspace(-0.4, 0.4, 5)
    t_pts = np.array(
        [[u, v, 0.08 * (1.0 - abs(v) / 0.4) + 0.03 * np.cos(np.pi * u)] for v in vs for u in us], np.float32
    )
    t_quads = [[r * 9 + c, r * 9 + c + 1, (r + 1) * 9 + c + 1, (r + 1) * 9 + c] for r in range(4) for c in range(8)]
    t_tris: list[list[int]] = []
    for r in range(4):
        for c in range(8):
            a, b, d, e = r * 9 + c, r * 9 + c + 1, (r + 1) * 9 + c + 1, (r + 1) * 9 + c
            if c < 4:
                t_tris.extend([[a, b, d], [a, d, e]])
            else:
                t_tris.extend([[a, b, e], [b, d, e]])
    crest_edges = np.array([[2 * 9 + c, 2 * 9 + c + 1] for c in range(8)], dtype=np.uint32)
    target = kata.Geometry.polygons(t_pts, t_tris, 3).replace(
        edge={"point": crest_edges, "region/crest": np.ones(len(crest_edges), dtype=bool)}
    )

    # Bilaterally symmetric source with bunched X spacing along the crest row (row 2).
    src_us = np.array([-0.5, -0.44, -0.30, -0.10, 0.0, 0.10, 0.30, 0.44, 0.5])
    s_pts = np.array(
        [[u, v, 0.08 * (1.0 - abs(v) / 0.4) + 0.03 * np.cos(np.pi * u)] for v in vs for u in src_us], np.float32
    )
    src = kata.Geometry.polygons(s_pts, t_quads, 4, point_ids=np.arange(5000, 5000 + len(s_pts), dtype=np.uint64))
    src_ids = src.point["id"].reshape(5, 9)
    interior_crest_ids = src_ids[2, 1:-1].tolist()

    relaxed, report = deform.surface_relax(
        src,
        target,
        iterations=25,
        step=0.4,
        mode="laplacian",
        slides=[{"ids": interior_crest_ids, "target_region": "crest"}],
    )
    assert report["folds"]["inverted"] == 0
    assert report["edge_length_cv_after"] < report["edge_length_cv_before"]

    # Every sliding vertex stays on the crest polyline and preserves exact X=0 bilateral symmetry.
    crest_poly, crest_closed = kata.core.selection.region_edge_polyline(target, "crest")
    assert crest_closed is False
    r_pos = relaxed.point["position"].reshape(5, 9, 3)
    for c in range(1, 8):
        assert _point_to_polyline_dist(r_pos[2, c].astype(np.float64), crest_poly, closed=False) < 1e-6
    np.testing.assert_allclose(r_pos[:, 4, 0], 0.0, atol=1e-6)
    for c in range(4):
        # Crest curve-slide row is bit-exact (< 1e-6); curved quad slopes stay within 1e-5 of exact mirror.
        np.testing.assert_allclose(r_pos[2, c, 0], -r_pos[2, 8 - c, 0], atol=1e-6)
        np.testing.assert_allclose(r_pos[2, c, 1:], r_pos[2, 8 - c, 1:], atol=1e-6)
        np.testing.assert_allclose(r_pos[:, c, 0], -r_pos[:, 8 - c, 0], atol=1e-5)
        np.testing.assert_allclose(r_pos[:, c, 1:], r_pos[:, 8 - c, 1:], atol=1e-5)

    # Reversing edge order and endpoint orientations in target.edge produces identical results.
    rev_target = target.replace(
        edge={"point": crest_edges[::-1, ::-1], "region/crest": np.ones(len(crest_edges), dtype=bool)}
    )
    relaxed_rev, _ = deform.surface_relax(
        src,
        rev_target,
        iterations=25,
        step=0.4,
        mode="laplacian",
        slides=[{"ids": interior_crest_ids, "target_region": "region/crest"}],
    )
    np.testing.assert_allclose(relaxed_rev.point["position"], relaxed.point["position"], atol=1e-6)

    # Literal curve slide produces identical output.
    relaxed_lit, _ = deform.surface_relax(
        src,
        target,
        iterations=25,
        step=0.4,
        mode="laplacian",
        slides=[{"ids": interior_crest_ids, "curve": crest_poly.tolist(), "closed": False}],
    )
    np.testing.assert_allclose(relaxed_lit.point["position"], relaxed.point["position"], atol=1e-6)


def test_surface_relax_slides_target_region_closed_loop_and_errors() -> None:
    from kata.algorithms import surface  # noqa: PLC0415

    # Closed loop target_region from periodic surface_loft -> subd_evaluate(level=2).
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)

    def ring(r: float, z: float) -> dict[str, object]:
        return {
            "order": [f"p{i}" for i in range(12)],
            "controls": {f"p{i}": [float(r * np.sin(a)), float(r * np.cos(a)), z] for i, a in enumerate(angles)},
            "closed": True,
        }

    tube_loft, _ = surface.surface_loft(
        {"bot": ring(0.10, 0.0), "mid": ring(0.12, 0.10), "top": ring(0.10, 0.20)},
        {"bot": 0.0, "mid": 0.5, "top": 1.0},
        columns=[i / 12 for i in range(12)],
        rows=[0.0, 0.25, 0.5, 0.75, 1.0],
        space="limit",
    )
    tube_target, _ = surface.subd_evaluate(tube_loft, level=2)
    bunched = np.array(
        [
            0.0,
            0.2,
            0.5,
            0.9,
            1.5,
            2.2,
            np.pi,
            2 * np.pi - 2.2,
            2 * np.pi - 1.5,
            2 * np.pi - 0.9,
            2 * np.pi - 0.5,
            2 * np.pi - 0.2,
        ]
    )
    tube_src_rows = [
        [[0.10 * np.sin(a), 0.10 * np.cos(a), 0.0] for a in angles],
        [[0.11 * np.sin(a), 0.11 * np.cos(a), 0.05] for a in angles],
        [[0.12 * np.sin(a), 0.12 * np.cos(a), 0.10] for a in bunched],
        [[0.11 * np.sin(a), 0.11 * np.cos(a), 0.15] for a in angles],
        [[0.10 * np.sin(a), 0.10 * np.cos(a), 0.20] for a in angles],
    ]
    tube_src = surface.subd_cage(tube_src_rows, closed=True)
    tube_ids = tube_src.point["id"].reshape(5, 12)
    mid_ids = tube_ids[2].tolist()
    tube_relaxed, tube_rep = deform.surface_relax(
        tube_src,
        tube_target,
        iterations=20,
        step=0.4,
        mode="laplacian",
        slides=[{"ids": mid_ids, "target_region": "mid"}],
    )
    assert tube_rep["edge_length_cv_after"] < tube_rep["edge_length_cv_before"]
    mid_poly, mid_closed = kata.core.selection.region_edge_polyline(tube_target, "mid")
    assert mid_closed is True
    t_pos = tube_relaxed.point["position"].reshape(5, 12, 3)
    for c in range(12):
        assert _point_to_polyline_dist(t_pos[2, c].astype(np.float64), mid_poly, closed=True) < 1e-4
    # Exact bilateral symmetry on the closed-loop curve slide (row 2).
    np.testing.assert_allclose(t_pos[2, 0, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(t_pos[2, 6, 0], 0.0, atol=1e-6)
    for c in range(1, 6):
        np.testing.assert_allclose(t_pos[2, c, 0], -t_pos[2, 12 - c, 0], atol=1e-6)
        np.testing.assert_allclose(t_pos[2, c, 1:], t_pos[2, 12 - c, 1:], atol=1e-6)

    # Error cases.
    with pytest.raises(ValueError, match="no edge region 'missing'"):
        deform.surface_relax(tube_src, tube_target, slides=[{"ids": mid_ids, "target_region": "missing"}])
    with pytest.raises(ValueError, match="exactly one of 'plane', 'curve', or 'target_region'"):
        deform.surface_relax(
            tube_src,
            tube_target,
            slides=[{"ids": mid_ids, "curve": mid_poly.tolist(), "target_region": "mid"}],
        )
    with pytest.raises(ValueError, match="exactly one of 'plane', 'curve', or 'target_region'"):
        deform.surface_relax(
            tube_src,
            tube_target,
            slides=[{"ids": mid_ids, "plane": [[0, 0, 0], [1, 0, 0]], "target_region": "mid"}],
        )
    with pytest.raises(ValueError, match="inferred from 'target_region'"):
        deform.surface_relax(
            tube_src,
            tube_target,
            slides=[{"ids": mid_ids, "target_region": "mid", "closed": False}],
        )
    branched = tube_target.replace(
        edge={"point": np.array([[0, 1], [1, 2], [1, 10]], dtype=np.uint32), "region/t": np.array([True, True, True])}
    )
    with pytest.raises(ValueError, match="branched"):
        deform.surface_relax(tube_src, branched, slides=[{"ids": mid_ids, "target_region": "t"}])
    with pytest.raises(TypeError, match="target must be a Geometry"):
        deform.surface_relax(tube_src, None, slides=[{"ids": mid_ids, "target_region": "mid"}])


def test_surface_relax_named_slide_ids_and_prefixed_feature_regions() -> None:
    src, target, _ridge_edges, ridge_rows, _ridge_poly = _skewed_curved_ridge_case(id_base=6000)
    nu = len(ridge_rows)
    n_faces = len(src.face["size"])
    upper_mask = np.array([(f // (nu - 1)) >= 2 for f in range(n_faces)], dtype=bool)
    edge_pairs = np.array([[int(ridge_rows[i]), int(ridge_rows[i + 1])] for i in range(nu - 1)], dtype=np.uint32)
    tagged = src.replace(
        face={"region/upper_slope": upper_mask},
        edge={"point": edge_pairs, "region/ridge_line": np.ones(len(edge_pairs), dtype=bool)},
    )
    ridge_ids = [int(tagged.point["id"][row]) for row in ridge_rows]

    # slides[*]["ids"] accepts named edge lines and face regions (bare & prefixed) with bit-identical parity.
    plane_spec = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    out_ids, _ = deform.surface_relax(
        tagged, target, iterations=10, step=0.4, slides=[{"ids": ridge_ids, "plane": plane_spec}]
    )
    for named_ids in ("ridge_line", "region/ridge_line"):
        out_named, _ = deform.surface_relax(
            tagged, target, iterations=10, step=0.4, slides=[{"ids": named_ids, "plane": plane_spec}]
        )
        np.testing.assert_array_equal(out_named.point["position"], out_ids.point["position"])

    upper_ids = tagged.point["id"][kata.core.selection.region_point_mask(tagged, "upper_slope")].tolist()
    out_face_slide_ids, _ = deform.surface_relax(
        tagged, target, iterations=10, step=0.4, slides=[{"ids": upper_ids, "plane": plane_spec}]
    )
    out_face_slide_named, _ = deform.surface_relax(
        tagged, target, iterations=10, step=0.4, slides=[{"ids": "upper_slope", "plane": plane_spec}]
    )
    np.testing.assert_array_equal(out_face_slide_named.point["position"], out_face_slide_ids.point["position"])

    # feature_regions accepts 'region/' prefix identically to bare names.
    out_feat_bare, _ = deform.surface_relax(tagged, target, iterations=10, step=0.4, feature_regions=["ridge_line"])
    out_feat_pref, _ = deform.surface_relax(
        tagged, target, iterations=10, step=0.4, feature_regions=["region/ridge_line"]
    )
    np.testing.assert_array_equal(out_feat_pref.point["position"], out_feat_bare.point["position"])

    out_face_bare, _ = deform.surface_relax(tagged, target, iterations=10, step=0.4, feature_regions=["upper_slope"])
    out_face_pref, _ = deform.surface_relax(
        tagged, target, iterations=10, step=0.4, feature_regions=["region/upper_slope"]
    )
    np.testing.assert_array_equal(out_face_pref.point["position"], out_face_bare.point["position"])

    # Unknown feature region typo gets did_you_mean, and empty/prefix-only names are rejected.
    with pytest.raises(ValueError, match=r"no feature region 'ridge_lin'; did you mean 'ridge_line'\?"):
        deform.surface_relax(tagged, target, feature_regions=["ridge_lin"])
    for bad in ("", "region/"):
        with pytest.raises(ValueError, match="non-empty region name"):
            deform.surface_relax(tagged, target, feature_regions=[bad])
