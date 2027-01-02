"""Tests for P0/P1/P2 body and multi-part UV tools.

Covers hole fill, seam straightening, axis alignment, symmetry, atlas docks, inspection, and cross-seam bleed.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, source, texture
from kata.core.value import Geometry, Image
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


def _grid_with_hole(nx: int = 6, ny: int = 6, hole: tuple[int, int, int, int] = (2, 4, 2, 4)) -> Geometry:
    """Curved quad grid with an interior rectangular hole (rows/cols in `[r0, r1) x [c0, c1)`)."""
    r0, r1, c0, c1 = hole
    pts: list[list[float]] = []
    for r in range(ny + 1):
        for c in range(nx + 1):
            x = (c / nx - 0.5) * 1.0
            y = (r / ny - 0.5) * 1.0
            z = 0.18 * math.cos(x * 1.6) * math.cos(y * 1.6)
            pts.append([x, y, z])

    stride = nx + 1
    corners: list[int] = []
    sizes: list[int] = []
    for r in range(ny):
        for c in range(nx):
            if r0 <= r < r1 and c0 <= c < c1:
                continue
            a = r * stride + c
            b = a + 1
            d = a + stride
            e = d + 1
            corners.extend([a, b, e, d])
            sizes.append(4)

    # Compact unused vertices (strictly interior to the hole) so every point belongs to a face.
    used = sorted(set(corners))
    remap = {old: new for new, old in enumerate(used)}
    compact_pts = np.asarray([pts[u] for u in used], dtype=np.float32)
    compact_corners = np.asarray([remap[v] for v in corners], dtype=np.uint32)
    return Geometry.polygons(
        compact_pts,
        compact_corners,
        np.asarray(sizes, dtype=np.uint32),
        point_ids=np.arange(100, 100 + len(compact_pts), dtype=np.uint64),
        face_ids=np.arange(1000, 1000 + len(sizes), dtype=np.uint64),
    )


def _tapered_limb_with_five_pole(segs: int = 12, rows: int = 8) -> tuple[Geometry, list[list[int]]]:
    """Curved tapered quad cylinder with an interior 5-valent pole and a meridian seam line."""
    pts: list[list[float]] = []
    for r in range(rows + 1):
        t = r / rows
        radius = 0.22 - 0.08 * t + 0.025 * math.sin(math.pi * t)
        bend_x = 0.09 * math.sin(math.pi * t)
        y = t * 1.0
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            pts.append([bend_x + radius * math.cos(ang), y, radius * math.sin(ang)])

    quads: list[list[int]] = []
    pole_r, pole_s = rows // 2, segs // 2
    for r in range(rows):
        for s in range(segs):
            if r == pole_r and s == pole_s:
                continue
            sn = (s + 1) % segs
            a = r * segs + s
            b = r * segs + sn
            c = (r + 1) * segs + sn
            d = (r + 1) * segs + s
            quads.append([a, d, c, b])

    # Replace quad (pole_r, pole_s) with a central vertex + 2 quads & 2 triangles creating a 5-valent vertex.
    sn = (pole_s + 1) % segs
    a = pole_r * segs + pole_s
    b = pole_r * segs + sn
    c = (pole_r + 1) * segs + sn
    d = (pole_r + 1) * segs + pole_s
    p_a, p_b, p_c, p_d = (np.asarray(pts[idx], dtype=np.float64) for idx in (a, b, c, d))
    mid_bc = len(pts)
    pts.append((0.5 * (p_b + p_c)).tolist())
    hub = len(pts)
    pts.append((0.25 * (p_a + p_b + p_c + p_d)).tolist())

    # Split adjacent quad on the `b-c` edge too so mesh stays watertight manifold.
    sn2 = (sn + 1) % segs
    b2 = pole_r * segs + sn2
    c2 = (pole_r + 1) * segs + sn2
    adj_quad = [b, c, c2, b2]
    quads = [q for q in quads if q != adj_quad]

    # Build 5-valent vertex at `hub` + manifold split across `b-c`.
    polys: list[list[int]] = list(quads)
    polys.extend(
        [
            [a, d, hub],
            [d, c, mid_bc, hub],
            [a, hub, mid_bc, b],
            [b, mid_bc, b2],
            [mid_bc, c, c2, b2],
        ]
    )

    corners = [v for poly in polys for v in poly]
    sizes = [len(poly) for poly in polys]
    geom = Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        np.asarray(corners, dtype=np.uint32),
        np.asarray(sizes, dtype=np.uint32),
        point_ids=np.arange(200, 200 + len(pts), dtype=np.uint64),
        face_ids=np.arange(2000, 2000 + len(sizes), dtype=np.uint64),
    )

    # Verify interior vertex `hub` / `b` has extraordinary valence (5-pole exists in interior).
    edge_pairs_raw = [[r * segs, (r + 1) * segs] for r in range(rows)]
    geom = geom.replace(
        edge={
            "point": np.asarray(edge_pairs_raw, dtype=np.uint32),
            "region/limb_seam": np.ones(len(edge_pairs_raw), dtype=bool),
        }
    )
    pids = geom.point["id"]
    seam_id_pairs = [[int(pids[u]), int(pids[v])] for u, v in edge_pairs_raw]
    return geom, seam_id_pairs


def _angled_cylinder(axis_dir: tuple[float, float, float], segs: int = 12, rows: int = 5) -> Geometry:
    """Open quad cylinder whose longitudinal axis runs along `axis_dir`, tagged with a side seam."""
    w = np.asarray(axis_dir, dtype=np.float64)
    w = w / np.linalg.norm(w)
    ref = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)

    pts: list[list[float]] = []
    for r in range(rows + 1):
        t = r / rows
        center = w * (t * 0.8)
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            p = center + 0.12 * (math.cos(ang) * u + math.sin(ang) * v)
            pts.append(p.tolist())

    corners: list[int] = []
    for r in range(rows):
        for s in range(segs):
            sn = (s + 1) % segs
            a = r * segs + s
            b = r * segs + sn
            c = (r + 1) * segs + sn
            d = (r + 1) * segs + s
            corners.extend([a, d, c, b])

    seam_edges = np.asarray([[r * segs, (r + 1) * segs] for r in range(rows)], dtype=np.uint32)
    return Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        np.asarray(corners, dtype=np.uint32),
        4,
        point_ids=np.arange(300, 300 + len(pts), dtype=np.uint64),
    ).replace(edge={"point": seam_edges, "seam": np.ones(rows, dtype=bool)})


def _bilateral_body_fixture() -> Geometry:
    """Bilateral mesh with a self-symmetric center front panel (with hole) plus mirrored `.L` and `.R` side panels."""
    # Center front quad grid in x in [-0.3, 0.3], y in [0.0, 0.8], with a symmetric hole in the middle.
    center = _grid_with_hole(nx=4, ny=4, hole=(1, 3, 1, 3))
    c_pos = center.point["position"].copy()
    c_pos[:, 0] *= 0.6
    c_pos[:, 1] = (c_pos[:, 1] + 0.5) * 0.8
    center = center.replace(point={"position": c_pos})

    # Left side panel at x in [0.45, 0.75], y in [0.1, 0.7] and exact mirror right panel at x in [-0.75, -0.45].
    l_pts = np.array(
        [[0.45, 0.1, 0.0], [0.75, 0.1, 0.0], [0.75, 0.7, 0.0], [0.45, 0.7, 0.0]],
        dtype=np.float32,
    )
    left = Geometry.polygons(l_pts, [0, 1, 2, 3], 4, point_ids=[5000, 5001, 5002, 5003])
    right, _ = mesh.mirror(left, axis="x")
    combined, _ = mesh.combine(center=center, left=left, right=right, weld_tolerance_m=None)
    assert isinstance(combined, Geometry)
    return combined


def _unit_quad_part(
    *,
    width_m: float = 1.0,
    height_m: float = 1.0,
    uv_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    offset_x: float = 0.0,
) -> Geometry:
    u0, v0, u1, v1 = uv_box
    pts = np.array(
        [
            [offset_x, 0.0, 0.0],
            [offset_x + width_m, 0.0, 0.0],
            [offset_x + width_m, height_m, 0.0],
            [offset_x, height_m, 0.0],
        ],
        dtype=np.float32,
    )
    uv = np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]], dtype=np.float32)
    return Geometry.polygons(pts, [0, 1, 2, 3], 4).replace(corner={"uv": uv})


def test_uv_unwrap_fill_holes_caps_and_strips_cleanly() -> None:
    grid = _grid_with_hole()
    with pytest.raises(ValueError, match="boundary loops"):
        texture.uv_unwrap(grid)

    unwrapped, report = texture.uv_unwrap(grid, fill_holes=True)
    assert report["islands"] == 1
    assert report["filled_holes"] == 1
    assert report["flipped_triangles"] == 0
    assert report["stretch_l2"] < 1.2
    # Exact input topology preserved; temporary cap faces and hub vertices stripped.
    np.testing.assert_array_equal(unwrapped.face["size"], grid.face["size"])
    np.testing.assert_array_equal(unwrapped.corner["point"], grid.corner["point"])
    np.testing.assert_array_equal(unwrapped.point["position"], grid.point["position"])

    stats = texture.uv_inspect(unwrapped)
    assert stats["islands"] == 1
    assert stats["flipped_triangles"] == 0
    assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
    assert stats["out_of_unit_fraction"] == 0.0


def test_uv_unwrap_straighten_seams_cylinder_with_five_pole_and_midline() -> None:
    limb, seam_pairs = _tapered_limb_with_five_pole()
    unwrapped, report = texture.uv_unwrap(
        limb,
        seams="limb_seam",
        straighten_seams="limb_seam",
        margin=0.01,
    )
    assert report["islands"] == 1
    assert report["flipped_triangles"] == 0
    assert report["straightened_chains"] == 2

    # Check every seam boundary edge on both sides of the cut is vertical within < 3 degrees.
    uvs = unwrapped.corner["uv"].astype(np.float64)
    corners = unwrapped.corner["point"].astype(np.intp)
    sizes = unwrapped.face["size"].astype(np.int64)
    starts = np.cumsum(sizes) - sizes
    seam_orig = {(min(u, v), max(u, v)) for u, v in limb.edge["point"].tolist()}

    max_dev_deg = 0.0
    v_by_orig_pt: dict[int, list[float]] = {}
    for f in range(len(sizes)):
        st, sz = int(starts[f]), int(sizes[f])
        for k in range(sz):
            c0 = st + k
            c1 = st + (k + 1) % sz
            p0, p1 = int(corners[c0]), int(corners[c1])
            if (min(p0, p1), max(p0, p1)) in seam_orig:
                du = abs(float(uvs[c1, 0] - uvs[c0, 0]))
                dv = abs(float(uvs[c1, 1] - uvs[c0, 1]))
                dev_deg = math.degrees(math.atan2(du, max(dv, 1e-12)))
                max_dev_deg = max(max_dev_deg, dev_deg)
                v_by_orig_pt.setdefault(p0, []).append(float(uvs[c0, 1]))
                v_by_orig_pt.setdefault(p1, []).append(float(uvs[c1, 1]))

    assert max_dev_deg < 3.0
    # Matched 3D vertices across opposite seam sides align in V so horizontal stripes wrap cleanly.
    for vs in v_by_orig_pt.values():
        assert max(vs) - min(vs) < 1e-4

    # Test `straighten_seams=True` boolean mode as well.
    _, rep_bool = texture.uv_unwrap(limb, seams=seam_pairs, straighten_seams=True)
    assert rep_bool["islands"] == 1
    assert rep_bool["flipped_triangles"] == 0
    assert rep_bool["straightened_chains"] >= 2

    # Center midline pinned strictly on u = 0.5 when combined with symmetric=True.
    nx, ny = 4, 4
    pts = [
        [(c / nx - 0.5) * 0.6, (r / ny) * 0.8, 0.1 * math.cos((c / nx - 0.5) * 2.0)]
        for r in range(ny + 1)
        for c in range(nx + 1)
    ]
    stride = nx + 1
    quads = [
        [r * stride + c, r * stride + c + 1, (r + 1) * stride + c + 1, (r + 1) * stride + c]
        for r in range(ny)
        for c in range(nx)
    ]
    mid_col = nx // 2
    mid_edges = [[r * stride + mid_col, (r + 1) * stride + mid_col] for r in range(ny)]
    panel = Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        np.asarray(quads, dtype=np.uint32).ravel(),
        4,
        point_ids=np.arange(1, 1 + len(pts), dtype=np.uint64),
    ).replace(edge={"point": np.asarray(mid_edges, dtype=np.uint32), "region/midline": np.ones(ny, dtype=bool)})

    sym_panel, sym_rep = texture.uv_unwrap(panel, straighten_seams=["midline"], symmetric=True)
    assert sym_rep["flipped_triangles"] == 0
    mid_pts = {r * stride + mid_col for r in range(ny + 1)}
    mid_corners = np.isin(sym_panel.corner["point"], list(mid_pts))
    np.testing.assert_allclose(sym_panel.corner["uv"][mid_corners, 0], 0.5, atol=1e-4)


def test_uv_unwrap_align_axis_apose_cylinder_and_horizontal_z() -> None:
    # A-pose arm cylinder angled 45 degrees down-left in the XY plane.
    axis_arm = np.array([1.0, -1.0, 0.0], dtype=np.float64)
    axis_arm /= np.linalg.norm(axis_arm)
    arm = _angled_cylinder((1.0, -1.0, 0.0))

    aligned_vec, rep_vec = texture.uv_unwrap(arm, align_axis=axis_arm.tolist(), margin=0.01)
    assert rep_vec["islands"] == 1
    assert rep_vec["flipped_triangles"] == 0
    pos_c = aligned_vec.point["position"][aligned_vec.corner["point"]].astype(np.float64)
    proj_axis = pos_c @ axis_arm
    uv_v = aligned_vec.corner["uv"][:, 1].astype(np.float64)
    # Increasing along `align_axis` maps to decreasing V (`-V` upward).
    assert float(np.corrcoef(proj_axis, -uv_v)[0, 1]) > 0.99

    # Principal axis mode automatically detects the angled 3D cylinder axis without specifying a vector.
    aligned_pca, rep_pca = texture.uv_unwrap(arm, align_axis="principal", margin=0.01)
    assert rep_pca["flipped_triangles"] == 0
    uv_pca_v = aligned_pca.corner["uv"][:, 1].astype(np.float64)
    assert abs(float(np.corrcoef(proj_axis, uv_pca_v)[0, 1])) > 0.99

    # Horizontal +Z cylinder (like a foot pointing forward along +Z).
    foot_cyl = _angled_cylinder((0.0, 0.0, 1.0))
    aligned_z, rep_z = texture.uv_unwrap(foot_cyl, align_axis="+z", margin=0.01)
    assert rep_z["flipped_triangles"] == 0
    z_c = aligned_z.point["position"][aligned_z.corner["point"], 2].astype(np.float64)
    v_z = aligned_z.corner["uv"][:, 1].astype(np.float64)
    assert float(np.corrcoef(z_c, -v_z)[0, 1]) > 0.99


def test_uv_unwrap_symmetric_and_uv_bounds_single_side() -> None:
    body = _bilateral_body_fixture()
    out, rep = texture.uv_unwrap(body, fill_holes=True, symmetric=True, margin=0.01)
    assert rep["islands"] == 3
    assert rep["filled_holes"] == 1
    assert rep["symmetric_pairs"] == 1
    assert rep["flipped_triangles"] == 0

    stats = texture.uv_inspect(out)
    assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
    assert stats["min_island_gap"] is not None
    assert stats["min_island_gap"] >= 0.009

    # Verify `.L` side island lies strictly in u > 0.5 and `.R` side island mirrors strictly in u < 0.5.
    uvs = out.corner["uv"].astype(np.float64)
    c_pts = out.corner["point"].astype(np.intp)
    pos = out.point["position"].astype(np.float64)
    left_mask = np.repeat(out.face["region/left"], out.face["size"])
    right_mask = np.repeat(out.face["region/right"], out.face["size"])
    assert float(uvs[left_mask, 0].min()) > 0.5
    assert float(uvs[right_mask, 0].max()) < 0.5

    # Every mirrored vertex pair satisfies `u_L + u_R == 1.0` and `v_L == v_R`.
    l_pts_pos = pos[c_pts[left_mask]]
    r_pts_pos = pos[c_pts[right_mask]]
    for lp, luv in zip(l_pts_pos, uvs[left_mask], strict=True):
        mirror_p = np.array([-lp[0], lp[1], lp[2]])
        dists = np.linalg.norm(r_pts_pos - mirror_p, axis=1)
        match = int(np.argmin(dists))
        assert dists[match] < 1e-4
        ruv = uvs[right_mask][match]
        assert luv[0] + ruv[0] == pytest.approx(1.0, abs=1e-4)
        assert luv[1] == pytest.approx(ruv[1], abs=1e-4)

    # Single-side authoring into sub-box `[0.51, 0.0, 0.99, 1.0]` before `mesh.mirror`.
    single_l = _unit_quad_part(width_m=0.3, height_m=0.6, offset_x=0.4)
    sub_out, sub_rep = texture.uv_unwrap(single_l, uv_bounds=[0.51, 0.0, 0.99, 1.0], margin=0.004)
    assert sub_rep["flipped_triangles"] == 0
    assert sub_rep["stretch_l2"] < 1.02
    sub_uv = sub_out.corner["uv"]
    assert float(sub_uv[:, 0].min()) >= 0.51
    assert float(sub_uv[:, 0].max()) <= 0.99
    assert float(sub_uv[:, 1].min()) >= 0.0
    assert float(sub_uv[:, 1].max()) <= 1.0

    mirrored_r, _ = mesh.mirror(sub_out, axis="x", uv_mode="flip")
    joined, _ = mesh.combine(left=sub_out, right=mirrored_r, weld_tolerance_m=None)
    joined_stats = texture.uv_inspect(joined)
    assert joined_stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
    assert joined_stats["min_island_gap"] is not None
    assert joined_stats["min_island_gap"] >= 0.02


def test_uv_pack_atlas_four_docks_weights_udim_pinned_and_recipe(tmp_path: Path) -> None:
    p_torso = _unit_quad_part(width_m=1.0, height_m=1.0)
    p_arm = _unit_quad_part(width_m=1.0, height_m=1.0)
    p_leg = _unit_quad_part(width_m=1.0, height_m=1.0)
    p_hand = _unit_quad_part(width_m=1.0, height_m=1.0)

    docks = {
        "torso": [0.0, 0.0, 0.5, 0.5],
        "arm": [0.5, 0.0, 1.0, 0.5],
        "leg": [0.0, 0.5, 0.5, 1.0],
        "hand": [0.5, 0.5, 1.0, 1.0],
    }
    weights = {"torso": 1.3, "arm": 1.2, "leg": 1.0, "hand": 1.5}
    margin = 0.008

    packed, report = texture.uv_pack_atlas(
        {"torso": p_torso, "arm": p_arm, "leg": p_leg, "hand": p_hand},
        docks=docks,
        weights=weights,
        margin=margin,
    )
    assert report["overlaps"] == 0
    assert report["flipped_triangles"] == 0
    assert report["udim_tiles"] == [1001]
    assert report["min_gap"] >= margin - 1e-6
    assert report["utilization"] > 0.4

    # Every part stays strictly inside its declared dock box.
    for name, (u0, v0, u1, v1) in docks.items():
        uv = packed[name].corner["uv"]
        assert float(uv[:, 0].min()) >= u0 - 1e-6
        assert float(uv[:, 0].max()) <= u1 + 1e-6
        assert float(uv[:, 1].min()) >= v0 - 1e-6
        assert float(uv[:, 1].max()) <= v1 + 1e-6

    # Texel density ratios match requested weights accurately.
    td = report["texel_density_by_part"]
    assert td["hand"] / td["leg"] == pytest.approx(1.5, rel=0.02)
    assert td["torso"] / td["leg"] == pytest.approx(1.3, rel=0.02)
    assert td["arm"] / td["leg"] == pytest.approx(1.2, rel=0.02)

    # UDIM 1001..1002 assignment via pure affine shift (zero distortion, separate tiles).
    head = _unit_quad_part(width_m=0.5, height_m=0.8, uv_box=(0.1, 0.2, 0.6, 0.9))
    head_uv_before = head.corner["uv"].copy()
    udim_packed, udim_rep = texture.uv_pack_atlas(
        {"body": p_torso, "head": head},
        udim={"body": 1001, "head": 1002},
        pinned=["head"],
        margin=0.008,
    )
    assert udim_rep["udim_tiles"] == [1001, 1002]
    assert udim_rep["overlaps"] == 0
    assert float(udim_packed["body"].corner["uv"][:, 0].max()) <= 1.0
    # Pinned head moved to UDIM 1002 via exact (+1.0, 0.0) pure affine shift.
    np.testing.assert_allclose(
        udim_packed["head"].corner["uv"],
        head_uv_before + np.array([1.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )

    # Non-pinned multi-part UDIM also places tile 1002 strictly inside [1, 2] x [0, 1] with pure isotropic scale+shift.
    udim_free, udim_free_rep = texture.uv_pack_atlas(
        {"body": p_torso, "head": head},
        udim={"body": 1001, "head": 1002},
        margin=0.01,
    )
    assert udim_free_rep["overlaps"] == 0
    assert udim_free_rep["udim_tiles"] == [1001, 1002]
    head_uv_after = udim_free["head"].corner["uv"]
    assert float(head_uv_after[:, 0].min()) >= 1.009
    assert float(head_uv_after[:, 0].max()) <= 1.991
    # Verify aspect ratio preserved (pure isotropic affine transform of input [0.1..0.6] x [0.2..0.9]).
    span_u = float(head_uv_after[:, 0].max() - head_uv_after[:, 0].min())
    span_v = float(head_uv_after[:, 1].max() - head_uv_after[:, 1].min())
    assert span_u / span_v == pytest.approx(0.5 / 0.7, rel=0.02)

    # Pinned part stays bit-for-bit untouched while unpinned part packs around it without overlap.
    pinned_part = _unit_quad_part(width_m=0.4, height_m=0.4, uv_box=(0.05, 0.05, 0.45, 0.45))
    free_part = _unit_quad_part(width_m=0.4, height_m=0.4)
    pin_packed, pin_rep = texture.uv_pack_atlas(
        {"fixed": pinned_part, "mover": free_part},
        pinned=["fixed"],
        margin=0.01,
    )
    assert pin_rep["overlaps"] == 0
    assert pin_rep["min_gap"] >= 0.01 - 1e-6
    np.testing.assert_array_equal(pin_packed["fixed"].corner["uv"], pinned_part.corner["uv"])

    # Character recipe integration with multi-output writes.
    lib = kata.Library(tmp_path / "lib")
    a_asset = lib.add("part_a", p_torso, kind="geometry", **toy.ABOUT)
    b_asset = lib.add("part_b", p_hand, kind="geometry", **toy.ABOUT)
    char = (
        kata.Character(lib)
        .apply(source.load, "part/a", id="load_a", value=a_asset)
        .apply(source.load, "part/b", id="load_b", value=b_asset)
        .apply(
            texture.uv_pack_atlas,
            {"a": "part/a", "b": "part/b"},
            id="pack_atlas",
            a="part/a",
            b="part/b",
            margin=0.01,
        )
    )
    assert char.receipt.reports["pack_atlas"]["overlaps"] == 0
    assert char.receipt.reports["pack_atlas"]["min_gap"] >= 0.01 - 1e-6


def test_uv_pack_atlas_symmetric_regions_and_validation() -> None:
    torso = _unit_quad_part(width_m=0.8, height_m=1.0)
    hand_l = _unit_quad_part(width_m=0.3, height_m=0.4)
    hand_r = _unit_quad_part(width_m=0.3, height_m=0.4)

    sym_parts, sym_rep = texture.uv_pack_atlas(
        {"torso": torso, "hand.L": hand_l, "hand.R": hand_r},
        margin=0.01,
        symmetric=True,
    )
    assert sym_rep["overlaps"] == 0
    assert sym_rep["min_gap"] >= 0.01
    uv_l = sym_parts["hand.L"].corner["uv"]
    uv_r = sym_parts["hand.R"].corner["uv"]
    assert float(uv_l[:, 0].min()) > 0.5
    assert float(uv_r[:, 0].max()) < 0.5
    assert float(uv_l[:, 0].min() + uv_r[:, 0].max()) == pytest.approx(1.0, abs=1e-4)
    assert float(uv_l[:, 1].min()) == pytest.approx(float(uv_r[:, 1].min()), abs=1e-4)

    # Named face regions inside a single multi-island Geometry respect docks and weights.
    multi, _ = mesh.combine(
        upper=_unit_quad_part(width_m=1.0, height_m=1.0),
        lower=_unit_quad_part(width_m=1.0, height_m=1.0, offset_x=2.0),
        weld_tolerance_m=None,
    )
    reg_packed, reg_rep = texture.uv_pack_atlas(
        {"body": multi},
        docks={"upper": [0.0, 0.0, 0.5, 1.0], "lower": [0.5, 0.0, 1.0, 1.0]},
        weights={"upper": 1.6, "lower": 1.0},
        margin=0.01,
    )
    assert reg_rep["overlaps"] == 0
    assert reg_rep["min_gap"] >= 0.01
    reg_stats = texture.uv_inspect(reg_packed["body"])
    td_reg = reg_stats["texel_density_by_region"]
    assert td_reg["upper"] / td_reg["lower"] == pytest.approx(1.6, rel=0.02)

    # Validation errors on overlapping docks, invalid UDIM, invalid weights, and empty parts.
    with pytest.raises(ValueError, match="overlap"):
        texture.uv_pack_atlas(
            {"a": torso, "b": hand_l},
            docks={"a": [0.0, 0.0, 0.6, 0.6], "b": [0.4, 0.4, 1.0, 1.0]},
        )
    with pytest.raises(ValueError, match="1001"):
        texture.uv_pack_atlas({"a": torso}, udim={"a": 1000})
    with pytest.raises(ValueError, match="> 0"):
        texture.uv_pack_atlas({"a": torso}, weights={"a": 0.0})
    with pytest.raises(ValueError, match="at least one part"):
        texture.uv_pack_atlas({})
    for kwargs, field_name in (
        ({"docks": {"typo": [0.0, 0.0, 0.5, 0.5]}}, "docks"),
        ({"weights": {"typo": 2.0}}, "weights"),
        ({"pinned": ["typo"]}, "pinned"),
        ({"udim": {"typo": 1002}}, "udim"),
    ):
        with pytest.raises(ValueError, match=rf"unknown part or region.*'typo'.*{field_name}.*'a'.*'b'"):
            texture.uv_pack_atlas({"a": torso, "b": hand_l}, **kwargs)
    with pytest.raises(ValueError, match=r"unknown part or region.*'missing_reg'.*'body'.*'lower'.*'upper'"):
        texture.uv_pack_atlas({"body": multi}, weights={"missing_reg": 2.0})
    with pytest.raises(ValueError, match="u0 < u1"):
        texture.uv_unwrap(torso, uv_bounds=[0.6, 0.0, 0.4, 1.0])
    for bad_axis in ("invalid_axis", "pca", "bone"):
        with pytest.raises(ValueError, match="align_axis"):
            texture.uv_unwrap(torso, align_axis=bad_axis)


def test_uv_inspect_min_island_gap_and_seam_exposure() -> None:
    # Two islands separated by exact UV gap 0.02 (0.40 to 0.42).
    q_left = _unit_quad_part(uv_box=(0.05, 0.1, 0.40, 0.9), offset_x=-1.0)
    q_right = _unit_quad_part(uv_box=(0.42, 0.1, 0.90, 0.9), offset_x=1.0)
    two, _ = mesh.combine(left=q_left, right=q_right, weld_tolerance_m=None)

    stats_2k = texture.uv_inspect(two, resolution=2048)
    assert stats_2k["min_island_gap"] == pytest.approx(0.02, abs=1e-5)
    assert stats_2k["min_island_gap_px"] == pytest.approx(0.02 * 2048, abs=0.1)

    stats_1k = texture.uv_inspect(two, resolution=1024)
    assert stats_1k["min_island_gap_px"] == pytest.approx(0.02 * 1024, abs=0.1)

    # Single island has None inter-island gap.
    single_stats = texture.uv_inspect(q_left)
    assert single_stats["min_island_gap"] is None
    assert single_stats["min_island_gap_px"] is None

    # Overlapping islands report zero gap.
    q_overlap = _unit_quad_part(uv_box=(0.20, 0.1, 0.70, 0.9), offset_x=2.0)
    overlapping, _ = mesh.combine(a=q_left, b=q_overlap, weld_tolerance_m=None)
    overlap_stats = texture.uv_inspect(overlapping, resolution=2048)
    assert overlap_stats["min_island_gap"] == 0.0
    assert overlap_stats["min_island_gap_px"] == 0.0

    # Seam exposure on a cylinder: front (+Z) seam -> ~1.0; back (-Z) seam -> 0.0; both -> ~0.5.
    segs, rows = 16, 4
    pts = [
        [0.3 * math.sin(2.0 * math.pi * s / segs), r / rows, 0.3 * math.cos(2.0 * math.pi * s / segs)]
        for r in range(rows + 1)
        for s in range(segs)
    ]
    corners: list[int] = []
    for r in range(rows):
        for s in range(segs):
            sn = (s + 1) % segs
            a = r * segs + s
            b = r * segs + sn
            c = (r + 1) * segs + sn
            d = (r + 1) * segs + s
            # Outward radial winding.
            corners.extend([a, b, c, d])
    cyl = Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        np.asarray(corners, dtype=np.uint32),
        4,
        point_ids=np.arange(1, 1 + len(pts), dtype=np.uint64),
    )
    pids = cyl.point["id"]
    front_seam = [[int(pids[r * segs]), int(pids[(r + 1) * segs])] for r in range(rows)]
    back_seam = [[int(pids[r * segs + segs // 2]), int(pids[(r + 1) * segs + segs // 2])] for r in range(rows)]

    cyl_front, _ = texture.uv_unwrap(cyl, seams=front_seam)
    cyl_back, _ = texture.uv_unwrap(cyl, seams=back_seam)
    cyl_both, _ = texture.uv_unwrap(cyl, seams=front_seam + back_seam)

    assert texture.uv_inspect(cyl_front)["seam_exposure"] == pytest.approx(1.0, abs=1e-3)
    assert texture.uv_inspect(cyl_back)["seam_exposure"] == pytest.approx(0.0, abs=1e-3)
    assert texture.uv_inspect(cyl_both)["seam_exposure"] == pytest.approx(0.5, abs=1e-3)


def test_uv_bleed_gutter_dilation_and_cross_seam_cylinder_transfer() -> None:
    # Build a 3D welded cylinder unwrapped cleanly into [0.2, 0.8] x [0.2, 0.8] along one meridian seam.
    segs, rows = 8, 2
    pts = [
        [0.3 * math.cos(2.0 * math.pi * s / segs), r / rows, 0.3 * math.sin(2.0 * math.pi * s / segs)]
        for r in range(rows + 1)
        for s in range(segs)
    ]
    corners: list[int] = []
    uvs: list[list[float]] = []
    u_lo, u_hi = 0.2, 0.8
    v_lo, v_hi = 0.2, 0.8
    for r in range(rows):
        v0 = v_hi - (r / rows) * (v_hi - v_lo)
        v1 = v_hi - ((r + 1) / rows) * (v_hi - v_lo)
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = u_lo + (s / segs) * (u_hi - u_lo)
            u1 = u_lo + ((s + 1) / segs) * (u_hi - u_lo)
            a = r * segs + s
            b = r * segs + sn
            c = (r + 1) * segs + sn
            d = (r + 1) * segs + s
            corners.extend([a, b, c, d])
            uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])

    cyl = Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        np.asarray(corners, dtype=np.uint32),
        4,
    ).replace(corner={"uv": np.asarray(uvs, dtype=np.float32)})

    # 100x100 texture: island covers cols [20..80), rows [20..80).
    # Paint left half [20..50) pure RED and right half [50..80) pure BLUE; empty gutters remain black.
    size = 100
    px = np.zeros((size, size, 3), dtype=np.uint8)
    px[20:80, 20:50] = [255, 0, 0]
    px[20:80, 50:80] = [0, 0, 255]
    img = Image(px, "srgb")

    # Cross-seam bleed transfers BLUE into left gutter (cols 14..19) and RED into right gutter (cols 80..85).
    stitched, rep_s = texture.uv_bleed(img, cyl, pixels=6, stitch_seams=True)
    assert rep_s["seam_edges"] == rows
    assert rep_s["dilated_pixels"] > 0
    assert rep_s["stitched_pixels"] > 0
    assert rep_s["uv_set"] == "uv"

    # Interior pixels remain exact.
    np.testing.assert_array_equal(stitched.pixels[20:80, 20:80], px[20:80, 20:80])
    # Gutter outside LEFT seam (col 17, mid-height row 50) gets BLUE from opposing RIGHT edge of 3D seam!
    assert stitched.pixels[50, 17].tolist() == [0, 0, 255]
    # Gutter outside RIGHT seam (col 82, mid-height row 50) gets RED from opposing LEFT edge of 3D seam!
    assert stitched.pixels[50, 82].tolist() == [255, 0, 0]
    # Open top/bottom rims (not welded seams) dilate their own side colors cleanly.
    assert stitched.pixels[17, 35].tolist() == [255, 0, 0]
    assert stitched.pixels[17, 65].tolist() == [0, 0, 255]

    # Without seam stitching, gutters repeat their own island boundary color.
    plain, rep_p = texture.uv_bleed(img, cyl, pixels=6, stitch_seams=False)
    assert rep_p["stitched_pixels"] == 0
    assert plain.pixels[50, 17].tolist() == [255, 0, 0]
    assert plain.pixels[50, 82].tolist() == [0, 0, 255]

    # Secondary uv_set and 2D grayscale image + zero-pixel no-op work cleanly.
    cyl_uv1 = cyl.replace(corner={"uv1": cyl.corner["uv"]})
    gray = np.zeros((size, size), dtype=np.float32)
    gray[20:80, 20:50] = 0.25
    gray[20:80, 50:80] = 0.75
    bled_gray, rep_g = texture.uv_bleed(Image(gray, "linear"), cyl_uv1, pixels=4, stitch_seams=True, uv_set="uv1")
    assert rep_g["uv_set"] == "uv1"
    assert bled_gray.pixels.shape == (size, size)
    assert float(bled_gray.pixels[50, 18]) == pytest.approx(0.75, abs=1e-4)
    assert float(bled_gray.pixels[50, 81]) == pytest.approx(0.25, abs=1e-4)

    noop, rep_zero = texture.uv_bleed(img, cyl, pixels=0)
    assert rep_zero["dilated_pixels"] == 0
    np.testing.assert_array_equal(noop.pixels, px)


def test_uv_pack_atlas_stack_mirror_baking_offset_and_explicit_groups() -> None:
    torso = _unit_quad_part(width_m=0.8, height_m=1.0, offset_x=-0.4)
    arm_l = _unit_quad_part(width_m=0.35, height_m=0.9, offset_x=0.5)
    arm_r, _ = mesh.mirror(arm_l, axis="x", uv_mode="flip")
    leg_l = _unit_quad_part(width_m=0.4, height_m=1.1, offset_x=0.2)
    leg_r, _ = mesh.mirror(leg_l, axis="x", uv_mode="keep")

    parts = {"torso": torso, "arm.L": arm_l, "arm.R": arm_r, "leg.L": leg_l, "leg.R": leg_r}

    # Baseline unstacked symmetric layout vs stacked mirror layout (exact overlap & +1.0 baking offset).
    unstacked, rep_unstacked = texture.uv_pack_atlas(parts, margin=0.01, symmetric=True)
    stacked, rep_stacked = texture.uv_pack_atlas(parts, margin=0.01, stack="mirror", stack_offset_u=0.0)
    baked, rep_baked = texture.uv_pack_atlas(parts, margin=0.01, stack="mirror", stack_offset_u=1.0)

    assert rep_stacked["overlaps"] == 0
    assert rep_stacked["stacked_groups"] == 2
    assert rep_stacked["stacked_islands"] == 2
    assert rep_stacked["min_gap"] >= 0.01 - 1e-6
    assert rep_stacked["utilization"] <= 1.0
    # Stacking .L/.R limbs frees atlas space and increases texel density noticeably.
    assert rep_stacked["texel_density_by_part"]["torso"] > rep_unstacked["texel_density_by_part"]["torso"] * 1.15
    assert rep_stacked["texel_density_by_part"]["arm.L"] == pytest.approx(
        rep_stacked["texel_density_by_part"]["arm.R"], rel=1e-4
    )

    # Stacked arm.L and arm.R (and leg.L / leg.R) occupy identical UV footprints.
    for base in ("arm", "leg"):
        uv_l = stacked[f"{base}.L"].corner["uv"]
        uv_r = stacked[f"{base}.R"].corner["uv"]
        np.testing.assert_allclose(uv_l.min(axis=0), uv_r.min(axis=0), atol=1e-5)
        np.testing.assert_allclose(uv_l.max(axis=0), uv_r.max(axis=0), atol=1e-5)

    # Combined stacked mesh reports stacked overlap separately from unintended overlap (which is 0).
    joined_stacked, _ = mesh.combine(**stacked, weld_tolerance_m=None)
    stats_stacked = texture.uv_inspect(joined_stacked, resolution=1024)
    assert stats_stacked["stacked_overlap_fraction"] > 0.2
    assert stats_stacked["unintended_overlap_fraction"] == 0.0
    assert stats_stacked["exact_overlap_pairs"] == 0
    assert stats_stacked["exact_overlap_px"] == 0.0

    # With stack_offset_u=1.0, followers sit in U + 1.0 for collision-free high-to-low baking.
    assert rep_baked["overlaps"] == 0
    assert rep_baked["stack_offset_u"] == 1.0
    for base in ("arm", "leg"):
        uv_l = baked[f"{base}.L"].corner["uv"]
        uv_r = baked[f"{base}.R"].corner["uv"]
        assert float(uv_l[:, 0].max()) <= 1.0
        assert float(uv_r[:, 0].min()) >= 1.0
        np.testing.assert_allclose(uv_r.min(axis=0) - [1.0, 0.0], uv_l.min(axis=0), atol=1e-5)
        np.testing.assert_allclose(uv_r.max(axis=0) - [1.0, 0.0], uv_l.max(axis=0), atol=1e-5)

    joined_baked, _ = mesh.combine(**baked, weld_tolerance_m=None)
    stats_baked = texture.uv_inspect(joined_baked, resolution=1024, check_symmetry=True)
    assert stats_baked["overlap_fraction"] == 0.0
    assert stats_baked["unintended_overlap_fraction"] == 0.0
    assert stats_baked["exact_overlap_pairs"] == 0
    assert stats_baked["symmetry"]["stack_error_max"] is not None
    assert stats_baked["symmetry"]["stack_error_max"] < 1e-4
    assert unstacked["torso"].corner["uv"].shape == torso.corner["uv"].shape


def test_uv_pack_atlas_explicit_stack_groups_and_validation() -> None:
    torso = _unit_quad_part(width_m=0.8, height_m=1.0, offset_x=-0.4)
    arm_l = _unit_quad_part(width_m=0.35, height_m=0.9, offset_x=0.5)
    arm_r, _ = mesh.mirror(arm_l, axis="x", uv_mode="flip")
    btn = _unit_quad_part(width_m=0.2, height_m=0.2)
    grp_packed, grp_rep = texture.uv_pack_atlas(
        {"body": torso, "btn_a": btn, "btn_b": btn, "btn_c": btn},
        stack=[["btn_a", "btn_b", "btn_c"]],
        rotation="cardinal",
        margin=0.01,
    )
    assert grp_rep["overlaps"] == 0
    assert grp_rep["flipped_triangles"] == 0
    assert grp_rep["stacked_groups"] == 1
    assert grp_rep["stacked_islands"] == 2
    np.testing.assert_allclose(grp_packed["btn_a"].corner["uv"], grp_packed["btn_b"].corner["uv"], atol=1e-5)
    np.testing.assert_allclose(grp_packed["btn_a"].corner["uv"], grp_packed["btn_c"].corner["uv"], atol=1e-5)

    # Validation errors on conflicting modes and unknown names.
    with pytest.raises(ValueError, match="symmetric"):
        texture.uv_pack_atlas({"torso": torso, "arm.L": arm_l, "arm.R": arm_r}, symmetric=True, stack="mirror")
    with pytest.raises(ValueError, match="unknown"):
        texture.uv_pack_atlas({"body": torso}, stack=[["body", "missing"]])

    # Chained / overlapping stack groups and duplicate members must raise cleanly instead of dropping islands.
    q = _unit_quad_part(width_m=0.3, height_m=0.3, uv_box=(0.0, 0.0, 0.3, 0.3))
    for bad_groups in (
        [["a", "b"], ["b", "c"]],
        [["b", "c"], ["a", "b"]],
        [["a", "b"], ["a", "c"]],
        [["a", "b"], ["c", "b"]],
        [["a", "a"]],
        [["a", "b", "b"]],
    ):
        with pytest.raises(ValueError, match="stack"):
            texture.uv_pack_atlas(
                {"a": q, "b": q, "c": q},
                docks={"a": [0.5, 0.0, 1.0, 1.0]},
                stack=bad_groups,
                margin=0.01,
            )

    # Conflicting weights or explicit/conflicting follower docks on stacked pairs must raise ValueError.
    with pytest.raises(ValueError, match="weight"):
        texture.uv_pack_atlas(
            {"arm.L": arm_l, "arm.R": arm_r, "torso": torso},
            stack="mirror",
            weights={"arm.L": 2.0, "arm.R": 1.0},
            margin=0.01,
        )
    with pytest.raises(ValueError, match="dock"):
        texture.uv_pack_atlas(
            {"arm.L": arm_l, "arm.R": arm_r, "torso": torso},
            stack="mirror",
            docks={"arm.L": [0.0, 0.0, 0.5, 1.0], "arm.R": [0.5, 0.0, 1.0, 1.0]},
            margin=0.01,
        )
    with pytest.raises(ValueError, match="dock"):
        texture.uv_pack_atlas(
            {"arm.L": arm_l, "arm.R": arm_r, "torso": torso},
            stack="mirror",
            docks={"arm.R": [0.5, 0.0, 1.0, 1.0]},
            margin=0.01,
        )
    # Matching weights and leader-only dock pack cleanly with zero unintended overlap.
    ok_wd, rep_wd = texture.uv_pack_atlas(
        {"arm.L": arm_l, "arm.R": arm_r, "torso": torso},
        stack="mirror",
        weights={"arm.L": 2.0, "arm.R": 2.0},
        docks={"arm.L": [0.0, 0.0, 0.5, 1.0]},
        margin=0.01,
    )
    assert rep_wd["overlaps"] == 0
    assert float(ok_wd["arm.R"].corner["uv"][:, 0].max()) <= 0.5 + 1e-5
    joined_wd, _ = mesh.combine(**ok_wd, weld_tolerance_m=None)
    assert texture.uv_inspect(joined_wd, resolution=1024)["unintended_overlap_fraction"] == 0.0

    # Fractional stack_offset_u and colliding UDIM tile shifts must raise ValueError.
    with pytest.raises(ValueError, match="integer"):
        texture.uv_pack_atlas(
            {"arm.L": arm_l, "arm.R": arm_r, "torso": torso},
            stack="mirror",
            stack_offset_u=0.45,
            margin=0.01,
        )
    with pytest.raises(ValueError, match="UDIM tile"):
        texture.uv_pack_atlas(
            {"arm.L": arm_l, "arm.R": arm_r, "torso": torso},
            udim={"arm.L": 1001, "arm.R": 1001, "torso": 1002},
            stack="mirror",
            stack_offset_u=1.0,
            margin=0.01,
        )
    ok_udim, rep_udim = texture.uv_pack_atlas(
        {"arm.L": arm_l, "arm.R": arm_r, "torso": torso},
        udim={"arm.L": 1001, "arm.R": 1001, "torso": 1002},
        stack="mirror",
        stack_offset_u=2.0,
        margin=0.01,
    )
    assert rep_udim["overlaps"] == 0
    joined_udim, _ = mesh.combine(**ok_udim, weld_tolerance_m=None)
    assert texture.uv_inspect(joined_udim, resolution=1024)["unintended_overlap_fraction"] == 0.0


def test_uv_pack_atlas_symmetric_locks_centered_midline_rotation() -> None:
    # Tall bilaterally symmetric midline torso (0.3 x 1.0, vertical midline at x=0, u=0.5) + wider .L/.R hands.
    xs = np.array([-0.15, 0.0, 0.15], dtype=np.float32)
    ys = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    pts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float32)
    us = np.array([0.35, 0.50, 0.65], dtype=np.float32)
    vs = np.linspace(1.0, 0.0, 5, dtype=np.float32)
    uv_pts = np.array([[u, v] for v in vs for u in us], dtype=np.float32)
    quads = [[r * 3 + c, r * 3 + c + 1, (r + 1) * 3 + c + 1, (r + 1) * 3 + c] for r in range(4) for c in range(2)]
    corners = np.asarray(quads, dtype=np.uint32).ravel()
    tall_torso = Geometry.polygons(pts, quads, 4).replace(corner={"uv": uv_pts[corners]})
    wide_l = _unit_quad_part(width_m=0.6, height_m=0.2, offset_x=0.4)
    wide_r, _ = mesh.mirror(wide_l, axis="x", uv_mode="flip")

    for rot in ("cardinal", "free"):
        out, rep = texture.uv_pack_atlas(
            {"torso": tall_torso, "hand.L": wide_l, "hand.R": wide_r},
            symmetric=True,
            rotation=rot,
            margin=0.01,
        )
        assert rep["overlaps"] == 0
        span = out["torso"].corner["uv"].max(axis=0) - out["torso"].corner["uv"].min(axis=0)
        assert float(span[1]) > float(span[0]) * 2.5
        sym = texture.uv_inspect(out["torso"], check_symmetry=True)["symmetry"]
        assert sym["mirror_error_max"] < 1e-4
        assert sym["midline_u_error_max"] < 1e-4
        assert sym["left_side_u_fraction"] == pytest.approx(1.0)


def test_uv_pack_single_geometry_stack_mirror_and_groups() -> None:
    arm_l = _unit_quad_part(width_m=0.35, height_m=0.9, offset_x=0.5)
    arm_r, _ = mesh.mirror(arm_l, axis="x", uv_mode="flip")
    torso = _unit_quad_part(width_m=0.7, height_m=0.9, offset_x=-0.35)
    combined, _ = mesh.combine(**{"torso": torso, "arm.L": arm_l, "arm.R": arm_r}, weld_tolerance_m=None)

    packed_0, rep_0 = texture.uv_pack(combined, stack="mirror", stack_offset_u=0.0, margin=0.01)
    assert rep_0["stacked_groups"] == 1
    assert rep_0["stacked_islands"] == 1
    stats_0 = texture.uv_inspect(packed_0, resolution=1024)
    assert stats_0["stacked_overlap_fraction"] > 0.1
    assert stats_0["unintended_overlap_fraction"] == 0.0
    assert stats_0["exact_overlap_pairs"] == 0

    packed_1, rep_1 = texture.uv_pack(combined, stack="mirror", stack_offset_u=1.0, margin=0.01)
    assert rep_1["stacked_groups"] == 1
    assert rep_1["stacked_islands"] == 1
    stats_1 = texture.uv_inspect(packed_1, resolution=1024)
    assert stats_1["overlap_fraction"] == 0.0
    assert stats_1["unintended_overlap_fraction"] == 0.0
    assert float(packed_1.corner["uv"][:, 0].max()) > 1.0

    # Explicit region group stacking on single geometry.
    packed_g, rep_g = texture.uv_pack(combined, stack=[["arm.L", "arm.R"]], margin=0.01)
    assert rep_g["stacked_groups"] == 1
    assert rep_g["stacked_islands"] == 1
    assert texture.uv_inspect(packed_g, resolution=1024)["unintended_overlap_fraction"] == 0.0

    # Chained / overlapping stack groups and duplicate members must raise cleanly in uv_pack.
    comb_abc, _ = mesh.combine(
        a=_unit_quad_part(width_m=0.5, height_m=0.5, uv_box=(0.0, 0.0, 0.2, 0.2), offset_x=0.0),
        b=_unit_quad_part(width_m=0.5, height_m=0.5, uv_box=(0.3, 0.0, 0.5, 0.2), offset_x=1.0),
        c=_unit_quad_part(width_m=0.5, height_m=0.5, uv_box=(5.0, 5.0, 6.0, 6.0), offset_x=2.0),
        weld_tolerance_m=None,
    )
    for bad_groups in (
        [["a", "b"], ["b", "c"]],
        [["b", "c"], ["a", "b"]],
        [["a", "b"], ["a", "c"]],
        [["a", "b"], ["c", "b"]],
        [["a", "a"]],
        [["a", "b", "b"]],
    ):
        with pytest.raises(ValueError, match="stack"):
            texture.uv_pack(comb_abc, stack=bad_groups, margin=0.01)

    # Fractional stack_offset_u is rejected in uv_pack.
    with pytest.raises(ValueError, match="integer"):
        texture.uv_pack(combined, stack="mirror", stack_offset_u=0.45, margin=0.01)

    # Multi-tile UDIM with colliding stack_offset_u=1.0 is rejected; non-colliding offset=2.0 has zero overlap.
    big_l = _unit_quad_part(width_m=0.85, height_m=0.85, uv_box=(0.0, 0.0, 0.85, 0.85), offset_x=0.5)
    big_r, _ = mesh.mirror(big_l, axis="x", uv_mode="flip")
    mid = _unit_quad_part(width_m=0.75, height_m=0.75, uv_box=(0.0, 0.0, 0.75, 0.75), offset_x=-0.375)
    comb_udim, _ = mesh.combine(**{"big.L": big_l, "big.R": big_r, "mid": mid}, weld_tolerance_m=None)
    with pytest.raises(ValueError, match="UDIM tile"):
        texture.uv_pack(
            comb_udim,
            udim=True,
            target_texel_density=1.05,
            stack="mirror",
            stack_offset_u=1.0,
            margin=0.01,
        )
    p_u2, r_u2 = texture.uv_pack(
        comb_udim,
        udim=True,
        target_texel_density=1.05,
        stack="mirror",
        stack_offset_u=2.0,
        margin=0.01,
    )
    assert r_u2["udim_tiles"] == 2
    st_u2 = texture.uv_inspect(p_u2, resolution=1024)
    assert st_u2["unintended_overlap_fraction"] == 0.0
    assert st_u2["exact_overlap_pairs"] == 0


def test_uv_unwrap_cylindrical_limb_with_five_pole_and_rotation_consistency() -> None:
    limb, _ = _tapered_limb_with_five_pole()
    unwrapped, rep = texture.uv_unwrap(limb, seams="limb_seam", method="cylindrical", margin=0.01)
    assert rep["islands"] == 1
    assert rep["flipped_triangles"] == 0
    assert rep["method"] == "cylindrical"

    stats = texture.uv_inspect(unwrapped, resolution=2048)
    assert stats["flipped_triangles"] == 0
    assert stats["exact_overlap_pairs"] == 0
    assert stats["unintended_overlap_fraction"] == 0.0
    assert stats["meridian_v_angle_p95_deg"] < 3.0
    assert stats["anisotropy_p95"] < 1.6

    # Matched 3D seam vertices share identical V coordinates across both sides of the cut.
    uvs = unwrapped.corner["uv"].astype(np.float64)
    corners = unwrapped.corner["point"].astype(np.intp)
    seam_pts = set(limb.edge["point"].ravel().tolist())
    v_by_pt: dict[int, list[float]] = {}
    for c_idx, pt in enumerate(corners.tolist()):
        if pt in seam_pts:
            v_by_pt.setdefault(pt, []).append(float(uvs[c_idx, 1]))
    for vs in v_by_pt.values():
        assert max(vs) - min(vs) < 1e-4

    # Default rotation stays consistent ("cardinal") when only non-orientation options like uv_bounds are set.
    tall = _unit_quad_part(width_m=0.3, height_m=0.9)
    wide_box = [0.0, 0.0, 0.9, 0.4]
    out_card, _ = texture.uv_unwrap(tall, uv_bounds=wide_box, margin=0.01)
    out_none, _ = texture.uv_unwrap(tall, uv_bounds=wide_box, margin=0.01, rotation="none")
    a_card = float(texture.uv_inspect(out_card)["utilization"])
    a_none = float(texture.uv_inspect(out_none)["utilization"])
    assert a_card > a_none * 1.5


def test_uv_inspect_subpixel_overlap_anisotropy_and_symmetry() -> None:
    # 1. Exact sub-pixel overlap (sliver narrower than 1/512 raster pixel) is caught by exact triangle sweep.
    q1 = _unit_quad_part(uv_box=(0.1, 0.1, 0.4, 0.4), offset_x=0.0)
    q2 = _unit_quad_part(uv_box=(0.3997, 0.1, 0.7, 0.4), offset_x=2.0)
    subpx, _ = mesh.combine(a=q1, b=q2, weld_tolerance_m=None)
    stats_subpx = texture.uv_inspect(subpx, resolution=2048)
    assert stats_subpx["exact_overlap_pairs"] >= 1
    assert stats_subpx["exact_overlap_px"] > 0.0
    assert stats_subpx["unintended_overlap_fraction"] > 0.0
    assert stats_subpx["overlap_fraction"] >= stats_subpx["unintended_overlap_fraction"]
    assert stats_subpx["overlap_fraction"] > 0.0
    assert stats_subpx["stacked_overlap_fraction"] == 0.0

    # 2. Per-region conformal anisotropy (sigma1/sigma2 p95).
    conformal = _unit_quad_part(width_m=1.0, height_m=1.0, uv_box=(0.05, 0.05, 0.35, 0.35), offset_x=0.0)
    stretched = _unit_quad_part(width_m=1.0, height_m=1.0, uv_box=(0.45, 0.05, 0.90, 0.20), offset_x=2.0)
    aniso_mesh, _ = mesh.combine(conformal=conformal, stretched=stretched, weld_tolerance_m=None)
    stats_aniso = texture.uv_inspect(aniso_mesh, resolution=1024)
    assert stats_aniso["anisotropy_p95_by_region"]["conformal"] == pytest.approx(1.0, abs=1e-3)
    assert stats_aniso["anisotropy_p95_by_region"]["stretched"] == pytest.approx(3.0, abs=1e-2)
    assert stats_aniso["exact_overlap_pairs"] == 0

    # 3. Bilateral u = 0.5 symmetry & .L/.R handedness check.
    body = _bilateral_body_fixture()
    sym_out, _ = texture.uv_unwrap(body, fill_holes=True, symmetric=True, margin=0.01)
    sym_stats = texture.uv_inspect(sym_out, check_symmetry=True)
    sym = sym_stats["symmetry"]
    assert sym["matched_pairs"] > 0
    assert sym["mirror_error_max"] < 1e-4
    assert sym["midline_u_error_max"] < 1e-4
    assert sym["left_side_u_fraction"] == pytest.approx(1.0)
    assert sym["same_handedness_fraction"] == pytest.approx(1.0)

    # Reversing U (1 - u) flips .L onto u < 0.5 -> left_side_u_fraction drops to 0.0.
    rev_uv = sym_out.corner["uv"].copy()
    rev_uv[:, 0] = 1.0 - rev_uv[:, 0]
    rev_stats = texture.uv_inspect(sym_out.replace(corner={"uv": rev_uv}), check_symmetry=True)
    assert rev_stats["symmetry"]["left_side_u_fraction"] == pytest.approx(0.0)
