"""Tests for two-tier strand centerline extraction and open-sheet fallback shells."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from kata.algorithms import mesh, surface
from kata.core.value import Geometry

if TYPE_CHECKING:
    from collections.abc import Callable


def _ribbon_geometry(  # noqa: PLR0913
    *,
    width: float,
    length: float,
    nu: int = 2,
    nv: int = 10,
    with_uv: bool = True,
    swap_uv: bool = False,
    x_offset: float = 0.0,
    y_top: float = 0.25,
    z_offset: float = 0.0,
) -> Geometry:
    pts: list[list[float]] = []
    grid_uv: list[list[float]] = []
    for j in range(nv + 1):
        v = j / nv
        y = y_top - v * length
        for i in range(nu + 1):
            u = i / nu
            x = x_offset + (u - 0.5) * width
            pts.append([x, y, z_offset])
            grid_uv.append([v, u] if swap_uv else [u, v])
    tris: list[list[int]] = []
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            b = a + 1
            c = (j + 1) * (nu + 1) + i + 1
            d = c - 1
            tris.extend([[a, b, c], [a, c, d]])
    geom = Geometry.polygons(pts, tris)
    if with_uv:
        corners = geom.corner["point"]
        uv_arr = np.asarray(grid_uv, dtype=np.float32)[corners]
        geom = geom.replace(corner={"uv": uv_arr})
    return geom


def _curved_open_curtain(  # noqa: PLR0913
    *,
    radius: float = 0.11,
    arc_deg: float = 140.0,
    length: float = 0.18,
    nu: int = 12,
    nv: int = 8,
    serrated: bool = False,
) -> Geometry:
    pts: list[list[float]] = []
    grid_uv: list[list[float]] = []
    half_rad = math.radians(arc_deg * 0.5)
    for j in range(nv + 1):
        v = j / nv
        for i in range(nu + 1):
            u = i / nu
            phi = -half_rad + u * 2.0 * half_rad
            drop = length * v
            if serrated and v > 0.6:
                tooth = 0.04 * abs(math.sin(3.0 * math.pi * u))
                drop += tooth * ((v - 0.6) / 0.4)
            pts.append([radius * math.sin(phi), 0.25 - drop, radius * math.cos(phi)])
            grid_uv.append([u, v])
    tris: list[list[int]] = []
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            b = a + 1
            c = (j + 1) * (nu + 1) + i + 1
            d = c - 1
            tris.extend([[a, b, c], [a, c, d]])
    geom = Geometry.polygons(pts, tris)
    uv_arr = np.asarray(grid_uv, dtype=np.float32)[geom.corner["point"]]
    return geom.replace(corner={"uv": uv_arr})


def _tube_geometry(  # noqa: PLR0913
    *,
    rx: float = 0.02,
    rz: float = 0.01,
    length: float = 0.24,
    sectors: int = 12,
    rings: int = 10,
    with_seamed_uv: bool = False,
    non_manifold_fin: bool = False,
    x_offset: float = 0.0,
    y_top: float = 0.24,
) -> Geometry:
    pts: list[list[float]] = []
    for r in range(rings + 1):
        v = r / rings
        y = y_top - v * length
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([x_offset + rx * math.cos(phi), y, rz * math.sin(phi)])
    tris: list[list[int]] = []
    for r in range(rings):
        row0 = r * sectors
        row1 = (r + 1) * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.extend([[a, b, c], [a, c, d]])
    if non_manifold_fin:
        fin_tip = len(pts)
        pts.append([x_offset + rx * 1.6, y_top - length * 0.5, 0.0])
        a = (rings // 2) * sectors
        b = (rings // 2 + 1) * sectors
        tris.append([a, b, fin_tip])
    geom = Geometry.polygons(pts, tris)
    if with_seamed_uv:
        # Wrap U across the seam [0..1] while keeping V strictly monotone along the tube length.
        uvs = np.zeros((len(tris) * 3, 2), dtype=np.float32)
        for ti, tri in enumerate(tris):
            for k, vid in enumerate(tri):
                r_idx = vid // sectors
                s_idx = vid % sectors
                u = s_idx / sectors
                if s_idx == 0 and any((v % sectors) == sectors - 1 for v in tri):
                    u = 1.0
                uvs[ti * 3 + k] = [u, r_idx / rings]
        geom = geom.replace(corner={"uv": uvs})
    return geom


def _assert_curve_ir(curves: Geometry, *, expected_curves: int) -> None:
    assert curves.whole.get("deliver") is False
    assert len(curves.face["size"]) == 0
    assert len(curves.corner["point"]) == 0
    edges = curves.edge["point"]
    assert edges.ndim == 2
    assert edges.shape[1] == 2
    n_pts = len(curves.point["position"])
    if expected_curves == 0:
        assert n_pts == 0
        assert len(edges) == 0
        return
    assert n_pts >= 2 * expected_curves
    assert len(edges) >= expected_curves
    for col in ("curve_width", "curve_thickness", "curve_twist"):
        arr = curves.point[col]
        assert arr.shape == (n_pts,)
        assert np.isfinite(arr).all()
    np.testing.assert_allclose(curves.point["curve_twist"], 0.0, atol=1e-6)
    normals = curves.point["curve_normal"]
    assert normals.shape == (n_pts, 3)
    assert np.isfinite(normals).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-4)


def test_tier1_monotonic_uv_strip_and_seamed_tube_extraction() -> None:
    # 1. Strip with monotonic V and strip with monotonic U (swapped UV).
    strip_v = _ribbon_geometry(width=0.03, length=0.25, with_uv=True, swap_uv=False, x_offset=-0.06)
    strip_u = _ribbon_geometry(width=0.024, length=0.22, with_uv=True, swap_uv=True, x_offset=0.06)
    combined, _ = mesh.combine(a=strip_v, b=strip_u, weld_tolerance_m=None)

    # Anchor surface near the bottom to verify root -> tip flips to anchor proximity (bottom -> top)!
    bottom_anchor = _ribbon_geometry(width=0.30, length=0.20, with_uv=False, y_top=0.02, z_offset=-0.01)

    out, report = surface.extract_strands(combined, surface=bottom_anchor, samples=10)
    assert report["total_components"] == 2
    assert report["tier1_uv_count"] == 2
    assert report["tier2_geodesic_count"] == 0
    assert report["fallback_shell_count"] == 0
    assert report["curves"] == 2
    _assert_curve_ir(out["curves"], expected_curves=2)
    assert len(out["fallback_shell"].face["size"]) == 0

    # Verify both curves start near the bottom anchor (y ~ 0.0) and run upward toward y ~ 0.25.
    pos = out["curves"].point["position"]
    edges = out["curves"].edge["point"]
    assert np.all(pos[edges[:, 1], 1] > pos[edges[:, 0], 1])

    # Verify width and outward normal accuracy on strip_v (first 10 points).
    widths = out["curves"].point["curve_width"]
    assert float(widths[5]) == pytest.approx(0.03, abs=0.004)
    assert float(widths[15]) == pytest.approx(0.024, abs=0.004)
    normals = out["curves"].point["curve_normal"]
    assert np.all(np.abs(normals[:, 2]) > 0.9)

    # 2. Closed tube with a vertical UV seam must weld into 1 component (not shatter) and use Tier 1 V-axis!
    seamed_tube = _tube_geometry(rx=0.02, rz=0.01, length=0.24, with_seamed_uv=True)
    out_t, rep_t = surface.extract_strands(seamed_tube, samples=8)
    assert rep_t["total_components"] == 1
    assert rep_t["tier1_uv_count"] == 1
    assert rep_t["curves"] == 1
    _assert_curve_ir(out_t["curves"], expected_curves=1)
    # Without anchor surface, orientation defaults to top (+Y) -> bottom (-Y).
    t_pos = out_t["curves"].point["position"]
    assert float(t_pos[0, 1]) > float(t_pos[-1, 1])
    # Major diameter ~ 2 * rx = 0.04, minor diameter ~ 2 * rz = 0.02.
    assert float(out_t["curves"].point["curve_width"][4]) == pytest.approx(0.04, abs=0.006)
    assert float(out_t["curves"].point["curve_thickness"][4]) == pytest.approx(0.02, abs=0.006)


def test_tier2_manifold_heat_distance_and_non_manifold_tufted_fiedler() -> None:
    anchor = _ribbon_geometry(width=0.30, length=0.10, with_uv=False, y_top=0.26, z_offset=0.0)

    # 1. Manifold non-UV tube + anchor surface -> Tier-2 heat_distance.
    manifold_tube = _tube_geometry(rx=0.018, rz=0.012, length=0.24, with_seamed_uv=False, non_manifold_fin=False)
    out_m, rep_m = surface.extract_strands(manifold_tube, surface=anchor, samples=10)
    assert rep_m["tier1_uv_count"] == 0
    assert rep_m["tier2_heat_count"] == 1
    assert rep_m["tier2_geodesic_count"] == 1
    assert rep_m["fallback_shell_count"] == 0
    _assert_curve_ir(out_m["curves"], expected_curves=1)
    m_pos = out_m["curves"].point["position"]
    # Root is nearest top anchor (y ~ 0.24), tip near y ~ 0.0.
    assert float(m_pos[0, 1]) > 0.20
    assert float(m_pos[-1, 1]) < 0.04

    # 2. Non-manifold tube (3 triangles sharing an edge) + anchor -> automatic fallback to tufted_fiedler.
    nm_tube = _tube_geometry(rx=0.018, rz=0.012, length=0.24, with_seamed_uv=False, non_manifold_fin=True)
    out_nm, rep_nm = surface.extract_strands(nm_tube, surface=anchor, samples=10)
    assert rep_nm["tier2_fiedler_count"] == 1
    assert rep_nm["tier2_geodesic_count"] == 1
    assert rep_nm["curves"] == 1
    _assert_curve_ir(out_nm["curves"], expected_curves=1)
    nm_pos = out_nm["curves"].point["position"]
    assert float(nm_pos[0, 1]) > float(nm_pos[-1, 1])
    assert float(np.linalg.norm(nm_pos[-1] - nm_pos[0])) > 0.18

    # 3. Non-UV strip with no anchor surface -> tufted_fiedler oriented top-to-bottom.
    bare_strip = _ribbon_geometry(width=0.025, length=0.22, with_uv=False)
    out_b, rep_b = surface.extract_strands(bare_strip, samples=8)
    assert rep_b["tier2_fiedler_count"] == 1
    assert rep_b["curves"] == 1
    _assert_curve_ir(out_b["curves"], expected_curves=1)
    b_pos = out_b["curves"].point["position"]
    assert float(b_pos[0, 1]) > float(b_pos[-1, 1])


def test_wide_open_sheet_fallback_and_stripes_handoff() -> None:
    strand = _ribbon_geometry(width=0.025, length=0.24, with_uv=True, x_offset=-0.20)
    curtain = _curved_open_curtain(radius=0.11, arc_deg=140.0, length=0.18, serrated=True)
    mixed, _ = mesh.combine(strand=strand, curtain=curtain, weld_tolerance_m=None)

    out, report = surface.extract_strands(mixed, samples=10)
    assert report["total_components"] == 2
    assert report["tier1_uv_count"] == 1
    assert report["fallback_shell_count"] == 1
    assert report["curves"] == 1
    assert len(report["component_modes"]) == 2
    assert any(entry["mode"] == "fallback_shell" for entry in report["component_modes"])
    assert any("fallback_shell" in w for w in report["warnings"])

    _assert_curve_ir(out["curves"], expected_curves=1)
    fallback_shell = out["fallback_shell"]
    assert fallback_shell.whole.get("deliver") is False
    assert len(fallback_shell.face["size"]) > 0

    # Feed the emitted fallback shell straight into PR-H1's surface_grid_curves(mode="stripes")!
    stripe_curves, stripe_rep = surface.surface_grid_curves(
        fallback_shell,
        mode="stripes",
        spacing_m=0.05,
        steps=8,
        root_point=[0.0, 0.25, 0.11],
    )
    assert stripe_rep["curves"] >= 2
    _assert_curve_ir(stripe_curves, expected_curves=stripe_rep["curves"])


def test_extract_strands_validation_errors() -> None:
    strip = _ribbon_geometry(width=0.03, length=0.20, with_uv=True)
    with pytest.raises(ValueError, match="samples"):
        surface.extract_strands(strip, samples=1)
    with pytest.raises(ValueError, match="max_aspect_ratio"):
        surface.extract_strands(strip, max_aspect_ratio=0.0)
    with pytest.raises(ValueError, match="persistence_ratio"):
        surface.extract_strands(strip, persistence_ratio=1.5)


def test_wide_uv_curtain_and_180_deg_curved_curtain_fallback_with_and_without_anchor() -> None:
    top_anchor = _ribbon_geometry(width=0.50, length=0.10, with_uv=False, y_top=0.28, z_offset=0.0)
    wide_flat = _ribbon_geometry(width=0.40, length=0.20, nu=8, nv=8, with_uv=True, y_top=0.25)
    curved_180 = _curved_open_curtain(radius=0.11, arc_deg=180.0, length=0.18, nu=16, nv=8, serrated=False)

    for label, geom in (("wide_flat_0.40x0.20", wide_flat), ("curved_180deg", curved_180)):
        for anchor in (None, top_anchor):
            out, report = surface.extract_strands(geom, surface=anchor, samples=10)
            assert report["fallback_shell_count"] == 1, f"{label} anchor={anchor is not None}: {report}"
            assert report["curves"] == 0, f"{label} rotated into strand: {report}"
            assert len(out["fallback_shell"].face["size"]) > 0


def _symmetric_y_fork_geometry() -> Geometry:
    """Connected manifold ribbon that starts as a trunk at y=0.26 and splits into two separated branches at y=0.14."""
    pts: list[list[float]] = []
    tris: list[list[int]] = []

    def add_strip(
        x_fn: Callable[[float], float], y0: float, y1: float, half_w: float, steps: int
    ) -> list[tuple[int, int]]:
        rows: list[tuple[int, int]] = []
        for s in range(steps + 1):
            t = s / steps
            y = y0 + (y1 - y0) * t
            cx = float(x_fn(t))
            li = len(pts)
            pts.append([cx - half_w, y, 0.0])
            ri = len(pts)
            pts.append([cx + half_w, y, 0.0])
            rows.append((li, ri))
        for s in range(steps):
            a, b = rows[s]
            d, c = rows[s + 1]
            tris.extend([[a, b, c], [a, c, d]])
        return rows

    # Shared trunk from y=0.26 down to y=0.14 (width 0.04, splits at midpoint x=0).
    trunk_steps = 6
    trunk_rows: list[tuple[int, int, int]] = []
    for s in range(trunk_steps + 1):
        t = s / trunk_steps
        y = 0.26 - 0.12 * t
        l_i = len(pts)
        pts.append([-0.02, y, 0.0])
        m_i = len(pts)
        pts.append([0.0, y, 0.0])
        r_i = len(pts)
        pts.append([0.02, y, 0.0])
        trunk_rows.append((l_i, m_i, r_i))
    for s in range(trunk_steps):
        l0, m0, r0 = trunk_rows[s]
        l1, m1, r1 = trunk_rows[s + 1]
        tris.extend([[l0, m0, m1], [l0, m1, l1], [m0, r0, r1], [m0, r1, m1]])

    # Left and right branches from y=0.14 down to y=0.0, diverging to x=-0.08 and x=+0.08 (width 0.02 each).
    fl, fm, fr = trunk_rows[-1]
    left_rows = add_strip(lambda t: -0.01 - 0.07 * t, 0.14, 0.0, 0.01, 6)
    right_rows = add_strip(lambda t: 0.01 + 0.07 * t, 0.14, 0.0, 0.01, 6)
    # Stitch trunk bottom edge directly to branch top edges so the mesh is a single connected component.
    tris.extend([[fl, fm, left_rows[0][1]], [fl, left_rows[0][1], left_rows[0][0]]])
    tris.extend([[fm, fr, right_rows[0][1]], [fm, right_rows[0][1], right_rows[0][0]]])
    return Geometry.polygons(pts, tris)


def test_symmetric_y_fork_keeps_separate_tip_leaves_and_accurate_widths() -> None:
    y_fork = _symmetric_y_fork_geometry()
    top_anchor = _ribbon_geometry(width=0.20, length=0.06, with_uv=False, y_top=0.27, z_offset=0.0)

    out, report = surface.extract_strands(
        y_fork,
        surface=top_anchor,
        samples=10,
        max_aspect_ratio=1.2,
        persistence_ratio=0.15,
    )
    assert report["tier2_heat_count"] == 1
    assert report["fork_count"] >= 1
    assert report["curves"] == 1
    _assert_curve_ir(out["curves"], expected_curves=1)

    edges = out["curves"].edge["point"]
    pos = out["curves"].point["position"]
    widths = out["curves"].point["curve_width"]
    out_deg = np.bincount(edges[:, 0], minlength=len(pos))
    leaves = np.flatnonzero(out_deg == 0)
    assert len(leaves) == 2

    leaf_xs = sorted(float(pos[idx, 0]) for idx in leaves)
    assert leaf_xs[0] < -0.05, f"left leaf merged toward center: {leaf_xs}"
    assert leaf_xs[1] > 0.05, f"right leaf merged toward center: {leaf_xs}"
    for idx in leaves:
        assert float(pos[idx, 1]) < 0.03
        assert float(widths[idx]) < 0.04, f"bloated leaf width: {widths[idx]}"
