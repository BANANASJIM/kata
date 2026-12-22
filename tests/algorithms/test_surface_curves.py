"""Tests for geodesic surface fields, surface-guided curves, volume-shell curve extraction, and live curve IR."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import connect, deform, mesh, shape, surface, volume
from kata.core.value import Geometry
from kata.kernels import native

if TYPE_CHECKING:
    from pathlib import Path


def _dome_geometry(rings: int = 12, sectors: int = 24, radius: float = 0.12) -> Geometry:
    pts: list[list[float]] = [[0.0, radius, 0.0]]
    for r in range(1, rings + 1):
        theta = (0.5 * math.pi) * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([radius * st * math.cos(phi), radius * ct, radius * st * math.sin(phi)])
    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(1, rings):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.append([a, b, c])
            tris.append([a, c, d])
    return Geometry.polygons(pts, tris)


def _sphere_geometry(center: tuple[float, float, float], radius: float, rings: int = 8, sectors: int = 16) -> Geometry:
    cx, cy, cz = center
    pts: list[list[float]] = [[cx, cy + radius, cz]]
    for r in range(1, rings):
        theta = math.pi * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors):
            phi = 2.0 * math.pi * s / sectors
            pts.append([cx + radius * st * math.cos(phi), cy + radius * ct, cz + radius * st * math.sin(phi)])
    south = len(pts)
    pts.append([cx, cy - radius, cz])
    tris: list[list[int]] = []
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([0, 1 + nxt, 1 + s])
    for r in range(1, rings - 1):
        row0 = 1 + (r - 1) * sectors
        row1 = 1 + r * sectors
        for s in range(sectors):
            nxt = (s + 1) % sectors
            a, b, c, d = row0 + s, row0 + nxt, row1 + nxt, row1 + s
            tris.append([a, b, c])
            tris.append([a, c, d])
    last_row = 1 + (rings - 2) * sectors
    for s in range(sectors):
        nxt = (s + 1) % sectors
        tris.append([last_row + s, last_row + nxt, south])
    return Geometry.polygons(pts, tris)


def _non_manifold_fin() -> Geometry:
    pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    tris = [[0, 1, 2], [0, 1, 3], [0, 1, 4]]
    return Geometry.polygons(pts, tris)


def _assert_standard_curve_ir(curves: Geometry) -> None:
    assert curves.whole.get("deliver") is False
    assert len(curves.corner["point"]) == 0
    assert len(curves.face["size"]) == 0
    assert "point" in curves.edge
    edges = curves.edge["point"]
    assert edges.ndim == 2
    assert edges.shape[1] == 2
    assert len(edges) > 0
    n_pts = len(curves.point["position"])
    for col in ("curve_width", "curve_thickness", "curve_twist"):
        assert col in curves.point, f"missing point column {col}"
        arr = curves.point[col]
        assert arr.shape == (n_pts,)
        assert np.isfinite(arr).all()
    assert "curve_normal" in curves.point
    normals = curves.point["curve_normal"]
    assert normals.shape == (n_pts, 3)
    assert np.isfinite(normals).all()
    norms = np.linalg.norm(normals, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def _enclosing_tet_cage(target: Geometry, pad: float = 0.08) -> tuple[Geometry, kata.Data]:
    lo = target.point["position"].min(axis=0) - pad
    hi = target.point["position"].max(axis=0) + pad
    verts = np.array(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 1],
            [1, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 4],
            [1, 5, 4],
            [2, 3, 6],
            [3, 7, 6],
            [0, 4, 3],
            [3, 4, 7],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    tets = [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]
    cage = Geometry.polygons(verts, tris, 3, point_ids=np.arange(1000, 1008, dtype=np.uint64))
    vol, _ = volume.tet_volume(cage, cells=tets)
    return cage, vol


def test_geodesic_field_queries_on_dome_and_non_manifold() -> None:
    dome = _dome_geometry(rings=12, sectors=24, radius=0.2)
    field = surface.vector_heat_field(dome, [([0.05, 0.19, 0.0], [1.0, -0.25, 0.0])])
    assert field.shape == dome.point["position"].shape
    np.testing.assert_allclose(np.linalg.norm(field, axis=1), 1.0, atol=1e-5)

    dists = surface.heat_distance(dome, [[0.0, 0.2, 0.0]])
    assert dists.shape == (len(dome.point["position"]),)
    assert dists[0] < 1e-2
    expected_eq = 0.5 * math.pi * 0.2
    np.testing.assert_allclose(dists[-24:], expected_eq, rtol=0.08)

    # Non-manifold fin rejected by manifold queries, accepted by tufted_fiedler.
    fin = _non_manifold_fin()
    with pytest.raises(ValueError, match=r"manifold|non-manifold|edge"):
        surface.vector_heat_field(fin, [([0.2, 0.2, 0.0], [1.0, 0.0, 0.0])])
    with pytest.raises(ValueError, match=r"manifold|non-manifold|edge"):
        surface.heat_distance(fin, [[0.0, 0.0, 0.0]])

    # Strip with an attached non-manifold fin: tufted_fiedler still produces clean [0, 1] ordering.
    pts = [[x * 0.2, y * 0.1, 0.0] for y in range(2) for x in range(8)]
    tris = []
    for x in range(7):
        v00, v10, v01, v11 = x, x + 1, 8 + x, 8 + x + 1
        tris.extend([[v00, v10, v11], [v00, v11, v01]])
    fin_tip = len(pts)
    pts.append([0.7, 0.05, 0.15])
    tris.append([3, 4, fin_tip])
    nm_strip = Geometry.polygons(pts, tris)
    fiedler = surface.tufted_fiedler(nm_strip)
    assert fiedler.shape == (len(pts),)
    assert np.isfinite(fiedler).all()
    assert fiedler.min() == pytest.approx(0.0, abs=1e-6)
    assert fiedler.max() == pytest.approx(1.0, abs=1e-6)
    assert abs(float(fiedler[7]) - float(fiedler[0])) > 0.8

    # Direct native isoline & stripe checks.
    packed_dome = kata.core.packing.surface(dome)
    isolines = native.marching_isolines(packed_dome, dists.tolist(), [0.1, 0.2])
    assert len(isolines) == 2
    assert all(len(line) >= 12 for line in isolines)

    stripes = native.stripe_polylines(packed_dome, field, 12.0)
    assert len(stripes) >= 2
    assert all(len(line) >= 4 for line in stripes)


def test_surface_trace_guides_lift_boundary_obstacle_clearance_and_arc_length() -> None:
    radius = 0.12
    dome = _dome_geometry(rings=12, sectors=24, radius=radius)
    obstacle_mid = _sphere_geometry((radius * 0.85, radius * 0.55, 0.0), 0.035)
    # Also place a small obstacle close to the root to verify p_0 pinning and smooth clearance ramp.
    root = [0.02, math.sqrt(radius * radius - 0.02 * 0.02), 0.0]
    obstacle_near_root = _sphere_geometry((0.02, radius + 0.015, 0.015), 0.02)

    curves, report = surface.surface_trace_guides(
        dome,
        roots=[root],
        field_constraints=[([0.04, 0.11, 0.0], [1.0, -0.4, 0.0])],
        length_m=0.25,
        step_m=0.01,
        lift_profile=[0.0, 0.004, 0.008],
        width_m=0.015,
        thickness_m=0.004,
        clearance_m=0.003,
        obstacles=[obstacle_mid, obstacle_near_root],
    )
    _assert_standard_curve_ir(curves)
    assert report["curves"] == 1
    assert report["hit_boundary_count"] == 1
    assert report["max_clearance_push_m"] > 0.001
    assert report["max_root_error_m"] < 1e-6

    pos = curves.point["position"].astype(np.float64)
    # Root point p_0 stays strictly pinned on dome (lift_profile[0] == 0.0).
    assert abs(float(np.linalg.norm(pos[0])) - radius) < 1e-3

    # Arc length preserved within 1% even after obstacle clearance.
    seg_lens = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    total_len = float(seg_lens.sum())
    assert abs(total_len - 0.25) / 0.25 < 0.01

    # Free-space descent after equator boundary exit drops below y = 0.
    assert float(pos[-1, 1]) < 0.0

    # Non-manifold surface must be explicitly rejected.
    with pytest.raises(ValueError, match="manifold"):
        surface.surface_trace_guides(
            _non_manifold_fin(),
            roots=[[0.2, 0.2, 0.0]],
            field_constraints=[([0.2, 0.2, 0.0], [1.0, 0.0, 0.0])],
            length_m=0.1,
            step_m=0.05,
        )


def test_surface_trace_guides_pole_and_part_line_flush_tangent_launch() -> None:
    radius = 0.12
    dome = _dome_geometry(rings=14, sectors=24, radius=radius)

    # 1. Launch directly from the exact dome apex vertex in 4 opposite tangent directions
    # with a flush lift profile (zero lift over the first half, smooth lift near the tip).
    flush_profile = [0.0, 0.0, 0.0, 0.004, 0.010]
    for azimuth_dir in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]):
        # Smooth meridian-aligned tangent field pointing away from apex along azimuth_dir near the pole.
        pos_arr = dome.point["position"].astype(np.float64)
        field = np.zeros_like(pos_arr)
        az = np.array(azimuth_dir, dtype=np.float64)
        for i, p in enumerate(pos_arr):
            n = p / np.linalg.norm(p)
            t = az - n * np.dot(az, n)
            t_len = float(np.linalg.norm(t))
            field[i] = t / t_len if t_len > 1e-6 else np.array([0.0, -1.0, 0.0])

        curves, report = surface.surface_trace_guides(
            dome,
            roots=[[0.0, radius, 0.0]],
            field=field,
            length_m=0.18,
            step_m=0.01,
            lift_profile=flush_profile,
        )
        _assert_standard_curve_ir(curves)
        assert report["max_root_error_m"] < 1e-6

        pts = curves.point["position"].astype(np.float64)
        radii = np.linalg.norm(pts, axis=1)
        # First 40% of arc stays strictly flush on the dome with zero sudden radial step-out.
        flush_end = int(0.4 * len(pts))
        radial_offsets = radii[:flush_end] - radius
        assert float(np.max(np.abs(radial_offsets))) < 1.5e-3, f"unexpected step-out: {radial_offsets}"
        # Consecutive radial increments stay smooth across the entire curve.
        radial_steps = np.abs(np.diff(radii))
        assert float(np.max(radial_steps)) < 0.004, f"sudden radial jump: {radial_steps}"
        # Curve actually travels far from apex along the requested azimuth direction.
        assert float(np.dot(pts[flush_end] - pts[0], az)) > 0.05

    # 2. Launch paired curves directly from a part-line ridge on the dome to opposite sides.
    part_roots = [[0.0, math.sqrt(radius * radius - z * z), z] for z in (-0.03, 0.0, 0.03)]
    left_curves, left_rep = surface.surface_trace_guides(
        dome,
        roots=part_roots,
        field_constraints=[([0.04, 0.11, 0.0], [1.0, -0.3, 0.0])],
        length_m=0.16,
        step_m=0.01,
        lift_profile=flush_profile,
    )
    right_curves, right_rep = surface.surface_trace_guides(
        dome,
        roots=part_roots,
        field_constraints=[([-0.04, 0.11, 0.0], [-1.0, -0.3, 0.0])],
        length_m=0.16,
        step_m=0.01,
        lift_profile=flush_profile,
    )
    _assert_standard_curve_ir(left_curves)
    _assert_standard_curve_ir(right_curves)
    assert left_rep["curves"] == 3
    assert right_rep["curves"] == 3
    assert float(left_curves.point["position"][:, 0].max()) > 0.08
    assert float(right_curves.point["position"][:, 0].min()) < -0.08


def test_surface_grid_curves_grid_periodic_and_stripes_modes() -> None:
    # 1. Open quad sheet.
    sheet = surface.subd_cage([[[x * 0.1, (4 - y) * 0.1, 0.0] for x in range(5)] for y in range(5)])
    grid_curves, grid_report = surface.surface_grid_curves(
        sheet,
        mode="grid",
        count=4,
        steps=6,
        root_point=[0.2, 0.4, 0.0],
        width_overlap=1.1,
        thickness_m=0.004,
    )
    _assert_standard_curve_ir(grid_curves)
    assert grid_report["mode"] == "grid"
    assert grid_report["curves"] == 4
    assert grid_report["points"] == 24
    assert grid_report["edges"] == 20
    assert grid_report["mean_length_m"] == pytest.approx(0.4, abs=1e-4)
    assert grid_report["mean_width_m"] == pytest.approx(0.1 * 1.1, abs=1e-4)
    # Verify directed root -> tip orientation (highest Y -> lowest Y).
    edges = grid_curves.edge["point"]
    pos = grid_curves.point["position"]
    assert np.all(pos[edges[:, 1], 1] < pos[edges[:, 0], 1])

    # 2. Periodic cylindrical quad shell.
    n_u, n_v = 8, 4
    rows = []
    for v in range(n_v):
        y = 0.3 - 0.1 * v
        ring = []
        for u in range(n_u):
            phi = 2.0 * math.pi * u / n_u
            ring.append([0.1 * math.cos(phi), y, 0.1 * math.sin(phi)])
        rows.append(ring)
    cyl = surface.subd_cage(rows, closed=True)
    cyl_curves, cyl_report = surface.surface_grid_curves(cyl, mode="grid", count=6, steps=5)
    _assert_standard_curve_ir(cyl_curves)
    assert cyl_report["curves"] == 6
    assert cyl_report["points"] == 30

    # 3. Arbitrary sculpted dome with mode="stripes".
    dome = _dome_geometry(rings=12, sectors=24, radius=0.15)
    stripe_curves, stripe_report = surface.surface_grid_curves(
        dome,
        mode="stripes",
        spacing_m=0.045,
        steps=8,
        root_point=[0.0, 0.15, 0.0],
        width_overlap=1.05,
        thickness_m=0.003,
    )
    _assert_standard_curve_ir(stripe_curves)
    assert stripe_report["mode"] == "stripes"
    assert stripe_report["curves"] >= 2
    assert stripe_report["mean_width_m"] == pytest.approx(0.045 * 1.05, abs=1e-4)

    # Non-manifold rejection on stripes mode.
    with pytest.raises(ValueError, match=r"manifold|non-manifold|edge"):
        surface.surface_grid_curves(_non_manifold_fin(), mode="stripes", spacing_m=0.1)


def test_live_volume_shell_connect_bind_and_follow_on_curve_ir(tmp_path: Path) -> None:
    rows = [[[x * 0.1, (3 - y) * 0.1, 0.0] for x in range(4)] for y in range(4)]

    char = (
        kata.Character(kata.Library(tmp_path))
        .apply(surface.subd_cage, "shell", rows=rows)
        .apply(surface.surface_grid_curves, "guides", surface=kata.At("shell"), mode="grid", count=3, steps=4)
        .apply(connect.bind, "bind_guides", driven=kata.At("guides"), shell=kata.At("shell"))
        .apply(
            connect.follow,
            "guides",
            driven=kata.At("guides"),
            binding=kata.At("bind_guides"),
            shell=kata.Live("shell"),
        )
    )

    base_guides = char["guides"]
    assert isinstance(base_guides, Geometry)
    _assert_standard_curve_ir(base_guides)
    base_ids = base_guides.point["id"].copy()
    base_widths = base_guides.point["curve_width"].copy()

    # Translate and rotate upstream shell by 30 deg around X; live guides must follow and rotate curve_normal.
    angle = math.radians(30.0)
    ca, sa = math.cos(angle), math.sin(angle)
    rot_x = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, ca, -sa, 0.2],
        [0.0, sa, ca, 0.05],
        [0.0, 0.0, 0.0, 1.0],
    ]
    char = char.apply(shape.transform, "shell", matrix=rot_x)
    moved_guides = char["guides"]
    assert isinstance(moved_guides, Geometry)
    _assert_standard_curve_ir(moved_guides)

    np.testing.assert_array_equal(moved_guides.point["id"], base_ids)
    np.testing.assert_array_equal(moved_guides.point["curve_width"], base_widths)
    expected_pos = base_guides.point["position"].astype(np.float64) @ np.array(rot_x)[:3, :3].T + np.array(rot_x)[:3, 3]
    np.testing.assert_allclose(moved_guides.point["position"], expected_pos, atol=1e-4)
    expected_nrm = base_guides.point["curve_normal"].astype(np.float64) @ np.array(rot_x)[:3, :3].T
    np.testing.assert_allclose(moved_guides.point["curve_normal"], expected_nrm, atol=1e-3)


def test_live_volume_cage_deform_curve_normal_and_transport_none(tmp_path: Path) -> None:
    sheet = surface.subd_cage([[[x * 0.1, (3 - y) * 0.1, 0.0] for x in range(4)] for y in range(4)])
    curves, _ = surface.surface_grid_curves(sheet, mode="grid", count=3, steps=4)
    _assert_standard_curve_ir(curves)
    cage, vol = _enclosing_tet_cage(curves)

    lib = kata.Library(tmp_path)
    cage_asset = lib.add("cage", cage, kind="geometry", source="tests", license="MIT", author="kata")
    vol_asset = lib.add("vol", vol, kind="data", source="tests", license="MIT", author="kata")
    guides_asset = lib.add("guides", curves, kind="geometry", source="tests", license="MIT", author="kata")

    # Rotate cage 90 deg around Y (pure axial twist around vertical curves!).
    rot_y_90 = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.15],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    from kata.algorithms import source  # noqa: PLC0415

    char = (
        kata.Character(lib)
        .apply(source.load, "cage", value=cage_asset)
        .apply(source.load, "vol", value=vol_asset)
        .apply(source.load, "guides", value=guides_asset)
        .apply(
            deform.cage_bind, "cage_binding", geometry=kata.At("guides"), cage=kata.At("cage"), volume=kata.At("vol")
        )
        .apply(
            deform.cage_deform,
            "guides_rot",
            geometry=kata.At("guides"),
            binding=kata.At("cage_binding"),
            cage=kata.Live("cage"),
            transport="surface",
        )
        .apply(
            deform.cage_deform,
            "guides_none",
            geometry=kata.At("guides"),
            binding=kata.At("cage_binding"),
            cage=kata.Live("cage"),
            transport="none",
        )
    )

    # Deform upstream cage and verify Live recompute on both transport modes.
    char = char.apply(shape.transform, "cage", matrix=rot_y_90.tolist())

    out_rot = char["guides_rot"]
    out_none = char["guides_none"]
    assert isinstance(out_rot, Geometry)
    assert isinstance(out_none, Geometry)
    _assert_standard_curve_ir(out_rot)
    _assert_standard_curve_ir(out_none)

    lin = rot_y_90[:3, :3]
    offset = rot_y_90[:3, 3]
    expected_pos = curves.point["position"].astype(np.float64) @ lin.T + offset
    expected_nrm = curves.point["curve_normal"].astype(np.float64) @ lin.T

    # Both modes deform positions identically and preserve stable IDs, edges, and curve widths.
    np.testing.assert_allclose(out_rot.point["position"], expected_pos, atol=1e-4)
    np.testing.assert_allclose(out_none.point["position"], expected_pos, atol=1e-4)
    np.testing.assert_array_equal(out_rot.point["id"], curves.point["id"])
    np.testing.assert_array_equal(out_rot.edge["point"], curves.edge["point"])
    np.testing.assert_array_equal(out_rot.point["curve_width"], curves.point["curve_width"])

    # transport="surface" rotates curve_normal accurately even under pure axial rotation around Y.
    np.testing.assert_allclose(out_rot.point["curve_normal"], expected_nrm, atol=1e-4)
    # transport="none" keeps curve_normal bit-for-bit untouched.
    np.testing.assert_array_equal(out_none.point["curve_normal"], curves.point["curve_normal"])


def test_curve_normal_transforms_and_mirrors_cleanly() -> None:
    sheet = surface.subd_cage([[[x * 0.1 + 0.1, (2 - y) * 0.1, 0.0] for x in range(3)] for y in range(3)])
    curves, _ = surface.surface_grid_curves(sheet, mode="grid", count=2, steps=3)
    # Give curve_normal an asymmetric direction to verify both rotation and X-reflection.
    asym = np.tile(np.array([[0.6, 0.0, 0.8]], dtype=np.float32), (len(curves.point["id"]), 1))
    curves = curves.replace(point={"curve_normal": asym})

    rot_y = [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    rotated = shape.transform(curves, matrix=rot_y)
    np.testing.assert_allclose(rotated.point["curve_normal"], asym @ np.array(rot_y)[:3, :3].T, atol=1e-5)

    mirrored = mesh.mirror(curves, axis="x")
    np.testing.assert_allclose(mirrored.point["curve_normal"], asym * np.array([-1.0, 1.0, 1.0]), atol=1e-5)
    np.testing.assert_array_equal(mirrored.point["curve_width"], curves.point["curve_width"])
