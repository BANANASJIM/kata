"""Tests for `texture.uv_unwrap`: SLIM/BFF/LSCM parameterization, seam cutting, and concave BitImage packing."""

from __future__ import annotations

import math
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import hair, shading, source, texture
from kata.core import packing
from kata.core.value import Geometry
from tests.core import toy
from tests.io.test_export import _gltf_json

if TYPE_CHECKING:
    from pathlib import Path


def _deep_quad_cap(grid_n: int = 8, max_theta: float = 2.05) -> Geometry:
    """Open all-quad spherical dome patch (topological disk with significant Gaussian curvature)."""
    pts: list[list[float]] = []
    for r in range(grid_n + 1):
        for c in range(grid_n + 1):
            u = 2.0 * c / grid_n - 1.0
            v = 2.0 * r / grid_n - 1.0
            rad = math.hypot(u, v)
            # Map square [-1, 1]^2 smoothly onto a disk of radius max_theta.
            if rad > 1e-12:
                disk_scale = max(abs(u), abs(v)) / rad
                theta = max_theta * math.hypot(u * disk_scale, v * disk_scale)
                phi = math.atan2(v, u)
            else:
                theta = 0.0
                phi = 0.0
            pts.append([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    corners: list[int] = []
    sizes: list[int] = []
    stride = grid_n + 1
    for r in range(grid_n):
        for c in range(grid_n):
            a = r * stride + c
            b = a + 1
            d = a + stride
            e = d + 1
            corners.extend([a, b, e, d])
            sizes.append(4)
    n_pts = len(pts)
    n_faces = len(sizes)
    return Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        np.asarray(corners, dtype=np.uint32),
        np.asarray(sizes, dtype=np.uint32),
        point_ids=np.arange(1000, 1000 + n_pts, dtype=np.uint64),
        face_ids=np.arange(5000, 5000 + n_faces, dtype=np.uint64),
    )


def _open_quad_cylinder(segs: int = 12, rows: int = 4) -> Geometry:
    pts: list[list[float]] = []
    for r in range(rows + 1):
        y = r / rows
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            pts.append([0.4 * math.cos(ang), y, 0.4 * math.sin(ang)])
    corners: list[int] = []
    sizes: list[int] = []
    for r in range(rows):
        for s in range(segs):
            sn = (s + 1) % segs
            a = r * segs + s
            b = r * segs + sn
            c = (r + 1) * segs + sn
            d = (r + 1) * segs + s
            corners.extend([a, b, c, d])
            sizes.append(4)
    return Geometry.polygons(
        np.asarray(pts, dtype=np.float32),
        np.asarray(corners, dtype=np.uint32),
        np.asarray(sizes, dtype=np.uint32),
        point_ids=np.arange(200, 200 + len(pts), dtype=np.uint64),
        face_ids=np.arange(600, 600 + len(sizes), dtype=np.uint64),
    )


def _concave_multi_island_mesh() -> Geometry:
    """Two disconnected islands: an L-shaped 3-quad island and a smaller square island that nests in its cavity."""
    pts = np.array(
        [
            # Island 0: L-shape of 3 unit quads (total 3D area = 3.0)
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
            # Island 1: 0.9 x 0.9 square (total 3D area = 0.81)
            [0.0, 0.0, 1.0],
            [0.9, 0.0, 1.0],
            [0.9, 0.9, 1.0],
            [0.0, 0.9, 1.0],
        ],
        dtype=np.float32,
    )
    corners = np.array(
        [
            0,
            1,
            4,
            3,
            1,
            2,
            5,
            4,
            3,
            4,
            7,
            6,
            8,
            9,
            10,
            11,
        ],
        dtype=np.uint32,
    )
    return Geometry.polygons(
        pts,
        corners,
        [4, 4, 4, 4],
        point_ids=np.arange(10, 22, dtype=np.uint64),
        face_ids=np.arange(1, 5, dtype=np.uint64),
    )


def _tris_strictly_overlap_2d(tri_a: np.ndarray, tri_b: np.ndarray) -> bool:
    eps = 1e-5
    for poly in (tri_a, tri_b):
        for k in range(3):
            p = poly[k]
            q = poly[(k + 1) % 3]
            normal = np.array([-(q[1] - p[1]), q[0] - p[0]], dtype=np.float64)
            a_proj = tri_a @ normal
            b_proj = tri_b @ normal
            if float(a_proj.max()) <= float(b_proj.min()) + eps or float(b_proj.max()) <= float(a_proj.min()) + eps:
                return False
    return True


def test_uv_unwrap_curved_quad_dome_slim_vs_bff_and_lscm() -> None:
    dome = _deep_quad_cap()
    out_slim, rep_slim = texture.uv_unwrap(dome, method="slim", iterations=25)
    out_bff, rep_bff = texture.uv_unwrap(dome, method="bff")
    out_lscm, rep_lscm = texture.uv_unwrap(dome, method="lscm")

    for out, rep, expected_method in (
        (out_slim, rep_slim, "slim"),
        (out_bff, rep_bff, "bff"),
        (out_lscm, rep_lscm, "lscm"),
    ):
        assert rep["method"] == expected_method
        assert rep["uv"] == "uv"
        assert rep["islands"] == 1
        assert rep["flipped_triangles"] == 0
        assert rep["utilization"] > 0.4
        assert rep["stretch_l2"] >= 1.0
        assert rep["stretch_linf"] >= rep["stretch_l2"] - 1e-6
        assert rep["texel_density_cv"] == pytest.approx(0.0)
        uvs = out.corner["uv"]
        assert uvs.dtype == np.float32
        assert uvs.shape == (len(dome.corner["point"]), 2)
        assert bool(np.all(np.isfinite(uvs)))
        assert float(uvs.min()) >= 0.0
        assert float(uvs.max()) <= 1.0
        # Exact quad topology and upstream columns preserved bit-for-bit.
        np.testing.assert_array_equal(out.face["size"], dome.face["size"])
        np.testing.assert_array_equal(out.corner["point"], dome.corner["point"])
        np.testing.assert_array_equal(out.point["position"], dome.point["position"])
        np.testing.assert_array_equal(out.point["id"], dome.point["id"])
        np.testing.assert_array_equal(out.face["id"], dome.face["id"])

    assert rep_slim["stretch_l2"] < rep_bff["stretch_l2"]
    assert rep_slim["stretch_l2"] < rep_lscm["stretch_l2"]


def test_uv_unwrap_cylinder_edge_seams_and_explicit_seams_merge() -> None:
    segs, rows = 12, 4
    cyl = _open_quad_cylinder(segs=segs, rows=rows)

    with pytest.raises(ValueError, match="boundary loops"):
        texture.uv_unwrap(cyl)

    # Mark one meridian seam via edge["seam"] plus an unrelated crease edge.
    meridian_0 = [[r * segs, (r + 1) * segs] for r in range(rows)]
    cyl_one_seam = cyl.replace(
        edge={
            "point": np.asarray([[0, 1], *meridian_0], dtype=np.uint32),
            "seam": np.asarray([False, *([True] * rows)], dtype=bool),
            "crease": np.asarray([3.5, *([0.0] * rows)], dtype=np.float32),
        }
    )
    unwrapped_1, rep_1 = texture.uv_unwrap(cyl_one_seam)
    assert rep_1["islands"] == 1
    assert rep_1["flipped_triangles"] == 0
    assert rep_1["stretch_l2"] < 1.05
    np.testing.assert_array_equal(unwrapped_1.edge["crease"], cyl_one_seam.edge["crease"])

    # Pass opposite meridian as explicit point-ID seams -> merges with existing seam -> 2 islands!
    pids = cyl_one_seam.point["id"]
    opposite_seams = [[int(pids[r * segs + segs // 2]), int(pids[(r + 1) * segs + segs // 2])] for r in range(rows)]
    unwrapped_2, rep_2 = texture.uv_unwrap(cyl_one_seam, seams=opposite_seams)
    assert rep_2["islands"] == 2
    assert rep_2["flipped_triangles"] == 0
    assert rep_2["texel_density_cv"] < 0.02
    assert float(unwrapped_2.edge["crease"][0]) == pytest.approx(3.5)
    assert int(np.count_nonzero(unwrapped_2.edge["seam"])) == 2 * rows


def test_uv_unwrap_concave_multi_island_packing_rotations_and_scale() -> None:
    mesh = _concave_multi_island_mesh()
    out, rep = texture.uv_unwrap(mesh, rotation="cardinal", equalize_scale=True, margin=0.004)
    assert rep["islands"] == 2
    assert rep["flipped_triangles"] == 0
    assert rep["texel_density_cv"] < 0.05
    # Concave nesting places the square inside the L-cutout (> 0.667 AABB bound).
    assert rep["utilization"] > 0.78

    # Verify zero triangle overlap between Island 0 (faces 0..2) and Island 1 (face 3).
    uvs = out.corner["uv"].astype(np.float64)
    tri_corners = packing.fan(np.arange(len(uvs), dtype=np.int64), mesh.face["size"])
    tri_faces = packing.triangle_faces(mesh)
    island0_tris = [uvs[c] for c, f in zip(tri_corners, tri_faces, strict=True) if int(f) < 3]
    island1_tris = [uvs[c] for c, f in zip(tri_corners, tri_faces, strict=True) if int(f) == 3]
    for ta in island0_tris:
        for tb in island1_tris:
            assert not _tris_strictly_overlap_2d(ta, tb)

    # Check all rotation modes and equalize_scale=False.
    for rot in ("none", "cardinal", "free"):
        out_r, rep_r = texture.uv_unwrap(mesh, rotation=rot, equalize_scale=False)
        assert rep_r["flipped_triangles"] == 0
        assert float(out_r.corner["uv"].min()) >= 0.0
        assert float(out_r.corner["uv"].max()) <= 1.0


def test_uv_unwrap_closed_sphere_rejected() -> None:
    pts = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.uint32,
    )
    closed = Geometry.polygons(pts, tris.ravel(), 3)
    with pytest.raises(ValueError, match="seam"):
        texture.uv_unwrap(closed)


def test_uv_unwrap_custom_uv_set_and_recipe_replay_determinism(tmp_path: Path) -> None:
    dome = _deep_quad_cap(grid_n=4)
    orig_uv = np.zeros((len(dome.corner["point"]), 2), dtype=np.float32)
    dome_with_uv = dome.replace(corner={"uv": orig_uv})

    out_uv1, rep_uv1 = texture.uv_unwrap(dome_with_uv, uv="uv1")
    assert rep_uv1["uv"] == "uv1"
    np.testing.assert_array_equal(out_uv1.corner["uv"], orig_uv)
    assert "uv1" in out_uv1.corner
    assert not np.allclose(out_uv1.corner["uv1"], 0.0)

    # Character recipe save + cold replay is bit-for-bit deterministic.
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("dome", dome, kind="geometry", **toy.ABOUT)
    char = (
        kata.Character(lib)
        .apply(source.load, "part", id="load_dome", value=asset)
        .apply(texture.uv_unwrap, "part", id="unwrap_dome", geometry="part", method="slim", rotation="cardinal")
    )
    saved = tmp_path / "saved_uv"
    kata.save(char, saved)
    shutil.rmtree(saved / "cache")
    replayed = kata.open(saved, lib)
    part_a = char["part"]
    part_b = replayed["part"]
    assert isinstance(part_a, Geometry)
    assert isinstance(part_b, Geometry)
    direct_geom, direct_rep = texture.uv_unwrap(dome, method="slim", rotation="cardinal")
    np.testing.assert_array_equal(part_a.corner["uv"], part_b.corner["uv"])
    np.testing.assert_array_equal(part_b.corner["uv"], direct_geom.corner["uv"])
    assert char.receipt.reports["unwrap_dome"] == direct_rep


def test_uv_unwrap_empty_edge_table_with_extra_columns_and_explicit_seams() -> None:
    segs, rows = 8, 2
    cyl = _open_quad_cylinder(segs=segs, rows=rows).replace(
        edge={
            "point": np.empty((0, 2), dtype=np.uint32),
            "crease": np.empty((0,), dtype=np.float32),
        }
    )
    pids = cyl.point["id"]
    seams = [[int(pids[r * segs]), int(pids[(r + 1) * segs])] for r in range(rows)]
    out, rep = texture.uv_unwrap(cyl, seams=seams)
    assert rep["islands"] == 1
    assert rep["flipped_triangles"] == 0
    assert out.edge["point"].shape == (rows, 2)
    assert out.edge["seam"].shape == (rows,)
    assert bool(np.all(out.edge["seam"]))
    assert out.edge["crease"].shape == (rows,)
    assert out.edge["crease"].dtype == np.float32
    np.testing.assert_array_equal(out.edge["crease"], np.zeros(rows, dtype=np.float32))


def test_uv_unwrap_zero_margin_packs_without_overlap() -> None:
    mesh = _concave_multi_island_mesh()
    out, rep = texture.uv_unwrap(mesh, margin=0.0, rotation="cardinal")
    assert rep["islands"] == 2
    assert rep["flipped_triangles"] == 0
    uvs = out.corner["uv"]
    assert float(uvs.min()) >= 0.0
    assert float(uvs.max()) <= 1.0

    uvs64 = uvs.astype(np.float64)
    tri_corners = packing.fan(np.arange(len(uvs64), dtype=np.int64), mesh.face["size"])
    tri_faces = packing.triangle_faces(mesh)
    island0_tris = [uvs64[c] for c, f in zip(tri_corners, tri_faces, strict=True) if int(f) < 3]
    island1_tris = [uvs64[c] for c, f in zip(tri_corners, tri_faces, strict=True) if int(f) == 3]
    for ta in island0_tris:
        for tb in island1_tris:
            assert not _tris_strictly_overlap_2d(ta, tb)


def test_uv_unwrap_validation_errors() -> None:
    quad = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4, point_ids=[1, 2, 3, 4])
    with pytest.raises(ValueError, match=r"'method'.*one of .*got 'bad'"):
        texture.uv_unwrap(quad, method="bad")
    with pytest.raises(ValueError, match=r"'rotation'.*one of .*got 'diagonal'"):
        texture.uv_unwrap(quad, rotation="diagonal")
    with pytest.raises(ValueError, match="margin"):
        texture.uv_unwrap(quad, margin=-0.01)
    with pytest.raises(ValueError, match="iterations"):
        texture.uv_unwrap(quad, iterations=-1)
    with pytest.raises(TypeError, match=r"iterations.*integer"):
        texture.uv_unwrap(quad, iterations=2.5)
    with pytest.raises(TypeError, match=r"iterations.*integer"):
        texture.uv_unwrap(quad, iterations=True)
    with pytest.raises(ValueError, match="uv"):
        texture.uv_unwrap(quad, uv="point")
    with pytest.raises(ValueError, match="unknown point ID"):
        texture.uv_unwrap(quad, seams=[[1, 999]])
    with pytest.raises(TypeError, match=r"seams.*integer"):
        texture.uv_unwrap(quad, seams=[[1.5, 2]])
    with pytest.raises(TypeError, match=r"seams.*integer"):
        texture.uv_unwrap(quad, seams=[[True, 2]])

    dup_quad = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4, point_ids=[1, 1, 3, 4])
    with pytest.raises(ValueError, match="duplicate point ID"):
        texture.uv_unwrap(dup_quad, seams=[[1, 3]])


def test_uv_unwrap_upright_orientation_when_rotation_none() -> None:
    # Tall upright panel (width 0.3, height 1.5 along +Y): min_bbox rotates sideways,
    # whereas rotation="none" with default align must keep +Y aligned along -V (top-left V-down).
    panel = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 1.5, 0.0], [0.0, 1.5, 0.0]],
        [0, 1, 2, 3],
        4,
    )
    out, rep = texture.uv_unwrap(panel, rotation="none")
    assert rep["flipped_triangles"] == 0
    uv = out.corner["uv"]
    span_u = abs(float(uv[1, 0] - uv[0, 0]))
    span_v = abs(float(uv[3, 1] - uv[0, 1]))
    assert span_v > span_u * 3.0
    assert float(uv[3, 1]) < float(uv[0, 1])
    assert float(uv[2, 1]) < float(uv[1, 1])
    stats = texture.uv_inspect(out)
    assert stats["upright_fraction"] > 0.99


def test_uv_pack_region_weights_udim_and_inspect() -> None:
    # Three 1x1 vertical panels representing distinct regions with requested density ratio 1.8 : 1.4 : 1.0.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float32,
    )
    uv_in = np.tile(np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32), (3, 1))
    geom = Geometry.polygons(pts, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], 4).replace(
        corner={"uv": uv_in},
        face={
            "region/hands": [True, False, False],
            "region/torso_front": [False, True, False],
            "region/legs": [False, False, True],
        },
    )

    # Before packing: all 3 islands stack on [0, 1]^2 -> overlap_fraction ~ 1.0, mean_stack_depth ~ 3.0.
    before_stats = texture.uv_inspect(geom)
    assert before_stats["islands"] == 3
    assert before_stats["overlap_fraction"] > 0.95
    assert before_stats["mean_stack_depth"] == pytest.approx(3.0, abs=0.1)

    packed, rep = texture.uv_pack(
        geom,
        region_weights={"hands": 1.8, "torso_front": 1.4, "legs": 1.0},
        rotation="none",
        align="upright_y",
        margin=0.004,
        grid_size=512,
    )
    assert rep["islands"] == 3
    assert rep["flipped_triangles"] == 0
    assert rep["udim_tiles"] == 1
    assert rep["min_border_px"] > 0.0
    td = rep["texel_density_by_region"]
    assert abs((td["hands"] / td["legs"]) - 1.8) / 1.8 < 0.05
    assert abs((td["torso_front"] / td["legs"]) - 1.4) / 1.4 < 0.05

    after_stats = texture.uv_inspect(packed, resolution=2048)
    assert after_stats["islands"] == 3
    assert after_stats["flipped_triangles"] == 0
    assert after_stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
    assert after_stats["mean_stack_depth"] == pytest.approx(1.0, abs=1e-2)
    assert after_stats["upright_fraction"] > 0.95
    assert after_stats["out_of_unit_fraction"] == 0.0
    assert after_stats["min_border_px"] > 1.0
    assert set(after_stats["texel_density_by_region"]) == {"hands", "torso_front", "legs"}

    # UDIM multi-tile spill when target_texel_density exceeds a single tile.
    udim_geom, udim_rep = texture.uv_pack(geom, target_texel_density=0.8, udim=True)
    assert udim_rep["udim_tiles"] == 3
    assert udim_rep["flipped_triangles"] == 0
    udim_stats = texture.uv_inspect(udim_geom)
    assert udim_stats["out_of_unit_fraction"] > 0.5


def test_uv_rectify_curved_ribbon_with_tri_tips_and_mixed_region() -> None:
    rows, cols = 8, 2
    pts: list[list[float]] = []
    for r in range(rows + 1):
        t = r / rows
        angle = t * 1.15
        cx = 0.25 * math.sin(angle)
        cy = 0.6 * t
        cz = 0.25 * (1.0 - math.cos(angle))
        width = 0.14 * (1.0 - 0.55 * t)
        for c in range(cols + 1):
            s = c / cols - 0.5
            pts.append([cx + s * width, cy, cz])
    tip_idx = len(pts)
    pts.append([0.25 * math.sin(1.3), 0.72, 0.25 * (1.0 - math.cos(1.3))])
    # Add a disconnected organic quad island that must remain untouched when region="strip" is rectified.
    org_base = len(pts)
    pts.extend([[2.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 0.5, 0.0], [2.0, 0.5, 0.0]])

    stride = cols + 1
    sizes: list[int] = []
    corners: list[int] = []
    is_strip: list[bool] = []
    for r in range(rows):
        for c in range(cols):
            a = r * stride + c
            b = a + 1
            d = (r + 1) * stride + c
            e = d + 1
            sizes.append(4)
            corners.extend([a, b, e, d])
            is_strip.append(True)
    for c in range(cols):
        a = rows * stride + c
        b = a + 1
        sizes.append(3)
        corners.extend([a, b, tip_idx])
        is_strip.append(True)
    sizes.append(4)
    corners.extend([org_base, org_base + 1, org_base + 2, org_base + 3])
    is_strip.append(False)

    mesh = Geometry.polygons(pts, corners, sizes).replace(
        face={"region/strip": is_strip, "region/organic": [not f for f in is_strip]}
    )
    unwrapped, _ = texture.uv_unwrap(mesh)
    organic_uv_before = unwrapped.corner["uv"][-4:].copy()

    rect, rep = texture.uv_rectify(
        unwrapped, region="strip", axis="longest", spacing="arc_length", handle_tri_tips=True
    )
    assert rep["rectified_islands"] == 1
    assert rep["rectified_quads"] == rows * cols
    assert rep["rectified_tri_tips"] == cols
    assert rep["flipped_triangles"] == 0
    assert rep["hv_aligned_fraction"] > 0.62
    np.testing.assert_array_equal(rect.corner["uv"][-4:], organic_uv_before)

    # Rectified strip packs cleanly together with organic island.
    packed, pack_rep = texture.uv_pack(rect, rotation="none", align="keep")
    assert pack_rep["islands"] == 2
    assert pack_rep["flipped_triangles"] == 0
    stats_strip = texture.uv_inspect(packed, region="strip")
    assert stats_strip["hv_aligned_fraction"] > 0.62
    assert stats_strip["flipped_triangles"] == 0


def test_uv_project_default_uv_and_secondary_texcoord_export() -> None:
    g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    g = g.replace(corner={"uv": [[0, 0], [1, 0], [0, 1]]})
    primary, primary_report = texture.uv_project(g)
    assert primary_report["mode"] == "ortho"
    assert primary_report["uv"] == "uv"
    assert "uv1" not in primary.corner

    projected, report = texture.uv_project(g, uv="uv1")
    assert report["uv"] == "uv1"
    np.testing.assert_array_equal(projected.corner["uv"], g.corner["uv"])
    assert "uv1" in projected.corner
    glb, _ = kata.export_glb({"part/sheet": projected})
    attributes = _gltf_json(glb)["meshes"][0]["primitives"][0]["attributes"]
    assert {key for key in attributes if key.startswith("TEXCOORD_")} == {"TEXCOORD_0", "TEXCOORD_1"}


def test_uv_project_ortho_cylindrical_axis_camera_and_sample_roots() -> None:
    lower = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    upper = Geometry.polygons([[0, 1, 0], [1, 1, 0], [1, 2, 0], [0, 2, 0]], [0, 1, 2, 3], 4)

    lower_p, _ = texture.uv_project(lower, mode="ortho", uv="uv2", bounds_from=[lower, upper])
    upper_p, _ = texture.uv_project(upper, mode="ortho", uv="uv2", bounds_from=[lower, upper])
    # Shared bounding box guarantees identical UV on the shared y=1 seam and corr(X,U)=+1, corr(Y,V)=-1.
    np.testing.assert_allclose(lower_p.corner["uv2"][3], upper_p.corner["uv2"][0], atol=1e-6)
    np.testing.assert_allclose(lower_p.corner["uv2"][2], upper_p.corner["uv2"][1], atol=1e-6)
    all_pts = np.vstack([lower.point["position"], upper.point["position"]])
    all_uv = np.vstack([lower_p.corner["uv2"], upper_p.corner["uv2"]])
    assert float(np.corrcoef(all_pts[:, 0], all_uv[:, 0])[0, 1]) == pytest.approx(1.0, abs=1e-5)
    assert float(np.corrcoef(all_pts[:, 1], all_uv[:, 1])[0, 1]) == pytest.approx(-1.0, abs=1e-5)

    # Orthographic projection from back ([180, 0]) and side ([90, 0]) cameras produces unflipped UVs.
    back_quad = Geometry.polygons([[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]], [0, 1, 2, 3], 4)
    back_proj, _ = texture.uv_project(back_quad, mode="ortho", camera=[180, 0])
    assert texture.uv_inspect(back_proj)["flipped_triangles"] == 0
    assert texture.uv_inspect(back_proj)["upright_fraction"] == pytest.approx(1.0, abs=1e-4)

    side_quad = Geometry.polygons([[0, 0, 1], [0, 0, 0], [0, 1, 0], [0, 1, 1]], [0, 1, 2, 3], 4)
    side_proj, _ = texture.uv_project(side_quad, mode="ortho", camera=[90, 0])
    assert texture.uv_inspect(side_proj)["flipped_triangles"] == 0
    assert texture.uv_inspect(side_proj)["upright_fraction"] == pytest.approx(1.0, abs=1e-4)

    cyl = _open_quad_cylinder(segs=12, rows=3)
    cyl_proj, cyl_rep = texture.uv_project(cyl, mode="cylindrical", uv="uv2")
    assert cyl_rep["mode"] == "cylindrical"
    assert cyl_proj.corner["uv2"].shape == (len(cyl.corner["point"]), 2)
    assert bool(np.all(np.isfinite(cyl_proj.corner["uv2"])))

    # Horizontal sleeve cylinder along +X: axis="+x" and axis="principal" avoid polar collapse and flips.
    segs, rows = 16, 4
    sleeve_pts = [
        [r / rows, 0.3 * math.cos(2.0 * math.pi * s / segs), 0.3 * math.sin(2.0 * math.pi * s / segs)]
        for r in range(rows + 1)
        for s in range(segs)
    ]
    sleeve_corners = [
        v
        for r in range(rows)
        for s in range(segs)
        for v in (r * segs + s, r * segs + (s + 1) % segs, (r + 1) * segs + (s + 1) % segs, (r + 1) * segs + s)
    ]
    sleeve = Geometry.polygons(np.asarray(sleeve_pts, dtype=np.float32), sleeve_corners, 4)
    for ax in ("+x", "principal", [1.0, 0.0, 0.0]):
        sl_proj, sl_rep = texture.uv_project(sleeve, mode="cylindrical", axis=ax)
        assert sl_rep["mode"] == "cylindrical"
        sl_stats = texture.uv_inspect(sl_proj)
        assert sl_stats["flipped_triangles"] == 0
        assert sl_stats["stretch_l2"] < 1.2

    # uv_sample_roots samples source_surface.corner[uv] onto point["curve_root_uv"].
    surface = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0, 1, 2, 3],
        4,
    ).replace(
        corner={
            "uv": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "uv1": [[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]],
        }
    )
    curves = Geometry(
        point={
            "id": np.arange(6, dtype=np.uint64),
            "position": np.array(
                [
                    [0.25, 0.0, 0.5],
                    [0.25, 0.2, 0.5],
                    [0.25, 0.4, 0.5],
                    [0.75, 0.0, 0.25],
                    [0.75, 0.2, 0.25],
                    [0.75, 0.4, 0.25],
                ],
                dtype=np.float32,
            ),
        },
        edge={"point": np.array([[0, 1], [1, 2], [3, 4], [4, 5]], dtype=np.uint32)},
    )
    with_root, root_rep = texture.uv_sample_roots(curves, surface)
    assert root_rep["uv"] == "uv"
    assert root_rep["curves"] == 2
    assert root_rep["max_root_distance_m"] < 1e-5
    np.testing.assert_allclose(with_root.point["curve_root_uv"][:3], np.tile([0.25, 0.5], (3, 1)), atol=1e-5)
    np.testing.assert_allclose(with_root.point["curve_root_uv"][3:], np.tile([0.75, 0.25], (3, 1)), atol=1e-5)

    with_root_uv1, root_rep1 = texture.uv_sample_roots(curves, surface, uv="uv1")
    assert root_rep1["uv"] == "uv1"
    np.testing.assert_allclose(with_root_uv1.point["curve_root_uv"][:3], np.tile([0.625, 0.75], (3, 1)), atol=1e-5)


def test_uv_project_rejects_mismatched_and_invalid_axis_args() -> None:
    quad = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    cyl = _open_quad_cylinder(segs=12, rows=3)
    with pytest.raises(ValueError, match="axis is only used"):
        texture.uv_project(quad, mode="ortho", axis="+x")
    with pytest.raises(ValueError, match="camera is only used"):
        texture.uv_project(cyl, mode="cylindrical", camera=[90, 0])
    with pytest.raises(ValueError, match="axis vector must be non-zero"):
        texture.uv_project(cyl, mode="cylindrical", axis=[0, 0, 0])
    with pytest.raises(ValueError, match="unknown axis"):
        texture.uv_project(cyl, mode="cylindrical", axis="diagonal")


def test_uv_pack_udim_without_target_density_on_unit_and_rectified_islands() -> None:
    # Two unit [0, 1]^2 quads: udim=True with target_texel_density=None must not fail on margin,
    # and must spill cleanly onto 2 UDIM tiles with zero flips.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    uv_in = np.tile(np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32), (2, 1))
    two_quads = Geometry.polygons(pts, [[0, 1, 2, 3], [4, 5, 6, 7]], 4).replace(corner={"uv": uv_in})
    packed_q, rep_q = texture.uv_pack(two_quads, udim=True)
    assert rep_q["islands"] == 2
    assert rep_q["udim_tiles"] == 2
    assert rep_q["flipped_triangles"] == 0
    assert float(packed_q.corner["uv"][:, 0].max()) > 1.0

    # Two rectified ribbons piped directly into uv_pack(udim=True) without target_texel_density.
    r_pts: list[list[float]] = []
    r_corners: list[int] = []
    for offset_x in (0.0, 2.0):
        base = len(r_pts)
        r_pts.extend([offset_x + c * 0.25, r * 0.25, 0.0] for r in range(5) for c in range(2))
        for r in range(4):
            a = base + 2 * r
            r_corners.extend([a, a + 1, a + 3, a + 2])
    ribbons = Geometry.polygons(r_pts, r_corners, 4)
    rect, _ = texture.uv_rectify(ribbons)
    packed_r, rep_r = texture.uv_pack(rect, udim=True)
    assert rep_r["islands"] == 2
    assert rep_r["flipped_triangles"] == 0
    assert rep_r["udim_tiles"] >= 1
    assert texture.uv_inspect(packed_r)["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)


def test_uv_rectify_extraordinary_five_valent_pole_splits_without_overlap() -> None:
    # 5-quad ring around a central 5-valent pole vertex 0.
    pts: list[list[float]] = [[0.0, 0.0, 0.0]]
    for k in range(5):
        a = 2.0 * math.pi * k / 5.0
        pts.append([math.cos(a), math.sin(a), 0.0])
    for k in range(5):
        a = 2.0 * math.pi * (k + 0.5) / 5.0
        pts.append([1.8 * math.cos(a), 1.8 * math.sin(a), 0.0])
    quads = [[0, 1 + k, 6 + k, 1 + (k + 1) % 5] for k in range(5)]
    pole_mesh = Geometry.polygons(pts, quads, 4)

    rect, rep = texture.uv_rectify(pole_mesh)
    assert rep["rectified_quads"] == 5
    assert rep["rectified_islands"] >= 2
    assert rep["flipped_triangles"] == 0
    assert any("pole" in w for w in rep["warnings"])

    packed, pack_rep = texture.uv_pack(rect, rotation="cardinal", align="keep")
    assert pack_rep["islands"] >= 2
    assert pack_rep["flipped_triangles"] == 0
    stats = texture.uv_inspect(packed)
    assert stats["overlap_fraction"] == pytest.approx(0.0, abs=1e-3)
    assert stats["mean_stack_depth"] == pytest.approx(1.0, abs=1e-2)


def test_uv_inspect_udim_tile_1002_and_metric_accuracy() -> None:
    # P1-1: Overlapping quads in UDIM tile 1002 ([1.1..1.9] x [0.1..0.9]) must report overlap, utilization, and depth.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    tile_1002_uv = np.tile(np.array([[1.1, 0.9], [1.9, 0.9], [1.9, 0.1], [1.1, 0.1]], dtype=np.float32), (2, 1))
    overlap_1002 = Geometry.polygons(pts, [[0, 1, 2, 3], [4, 5, 6, 7]], 4).replace(corner={"uv": tile_1002_uv})
    rep_1002 = texture.uv_inspect(overlap_1002)
    assert rep_1002["overlap_fraction"] > 0.95
    assert rep_1002["utilization"] == pytest.approx(0.64, abs=0.05)
    assert rep_1002["mean_stack_depth"] == pytest.approx(2.0, abs=0.05)

    # P1-2: Outward-facing cylinder with cylindrical projection must have +Y -> -V and 0 flipped triangles.
    segs, rows = 16, 4
    cyl_pts = [
        [0.4 * math.cos(2.0 * math.pi * s / segs), r / rows, 0.4 * math.sin(2.0 * math.pi * s / segs)]
        for r in range(rows + 1)
        for s in range(segs)
    ]
    # Outward winding: (d - a) x (b - a) -> (+Y) x (+theta) = +radial.
    cyl_corners: list[int] = []
    for r in range(rows):
        for s in range(segs):
            sn = (s + 1) % segs
            a = r * segs + s
            b = r * segs + sn
            c = (r + 1) * segs + sn
            d = (r + 1) * segs + s
            cyl_corners.extend([a, d, c, b])
    outward_cyl = Geometry.polygons(np.asarray(cyl_pts, dtype=np.float32), cyl_corners, 4)
    p0, p1, p2 = outward_cyl.point["position"][outward_cyl.corner["point"][:3]]
    assert float(np.dot(np.cross(p1 - p0, p2 - p0), p0[[0, 1, 2]] * np.array([1.0, 0.0, 1.0]))) > 0.0
    cyl_proj, _ = texture.uv_project(outward_cyl, mode="cylindrical", uv="uv")
    cyl_stats = texture.uv_inspect(cyl_proj)
    assert cyl_stats["flipped_triangles"] == 0
    assert cyl_stats["upright_fraction"] > 0.99

    # P2-2: Signed upright_fraction scores 180-deg upside-down non-flipped quad as 0.0 (vs 1.0 upright).
    upright_quad = Geometry.polygons(pts[:4], [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[0.1, 0.9], [0.9, 0.9], [0.9, 0.1], [0.1, 0.1]], dtype=np.float32)}
    )
    inverted_quad = Geometry.polygons(pts[:4], [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[0.9, 0.1], [0.1, 0.1], [0.1, 0.9], [0.9, 0.9]], dtype=np.float32)}
    )
    up_stats = texture.uv_inspect(upright_quad)
    inv_stats = texture.uv_inspect(inverted_quad)
    assert up_stats["upright_fraction"] == pytest.approx(1.0)
    assert inv_stats["flipped_triangles"] == 0
    assert inv_stats["upright_fraction"] == pytest.approx(0.0)

    # P2-2: Pure axis-aligned quad grid scores hv_aligned_fraction == 1.0 (not 0.6667 from fan diagonals).
    assert up_stats["hv_aligned_fraction"] == pytest.approx(1.0)

    # P2-2: Degenerate zero-area (0, 0) UVs are not counted as flipped; non-finite UVs raise ValueError.
    zero_uv_quad = Geometry.polygons(pts[:4], [0, 1, 2, 3], 4).replace(
        corner={"uv": np.zeros((4, 2), dtype=np.float32)}
    )
    assert texture.uv_inspect(zero_uv_quad)["flipped_triangles"] == 0
    nan_uv_quad = Geometry.polygons(pts[:4], [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[float("nan"), 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)}
    )
    with pytest.raises(ValueError, match="non-finite"):
        texture.uv_inspect(nan_uv_quad)


def test_uv_inspect_out_of_unit_border_px_zero_area_flips_and_rectify_needs_pack() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    # Negative out-of-unit UV (-0.05) must report min_border_px == 0.0 rather than wrapping to 0.95.
    neg_quad = Geometry.polygons(pts, [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[-0.05, 0.1], [0.85, 0.1], [0.85, 0.9], [-0.05, 0.9]], dtype=np.float32)}
    )
    assert texture.uv_inspect(neg_quad, resolution=1024)["min_border_px"] == 0.0

    # Tile-crossing UV ([0.1, 1.05]) also reports min_border_px == 0.0.
    cross_quad = Geometry.polygons(pts, [0, 1, 2, 3], 4).replace(
        corner={"uv": np.array([[0.1, 0.1], [1.05, 0.1], [1.05, 0.9], [0.1, 0.9]], dtype=np.float32)}
    )
    assert texture.uv_inspect(cross_quad, resolution=1024)["min_border_px"] == 0.0

    # Zero-area degenerate triangle alongside a valid triangle reports 0 flips in both uv_pack and uv_inspect.
    tri_pts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]],
        dtype=np.float32,
    )
    tri_uv = np.array(
        [[0.1, 0.9], [0.9, 0.9], [0.1, 0.1], [0.1, 0.9], [0.5, 0.9], [0.5, 0.9]],
        dtype=np.float32,
    )
    degen_mesh = Geometry.polygons(tri_pts, [[0, 1, 2], [3, 4, 5]], 3).replace(corner={"uv": tri_uv})
    assert texture.uv_inspect(degen_mesh)["flipped_triangles"] == 0
    packed_degen, pack_rep = texture.uv_pack(degen_mesh, rotation="none", align="keep")
    assert pack_rep["flipped_triangles"] == 0
    assert texture.uv_inspect(packed_degen)["flipped_triangles"] == 0

    # Single-island full-mesh uv_rectify sets needs_pack=False; multi-island sets needs_pack=True + warning.
    single_rect, single_rep = texture.uv_rectify(Geometry.polygons(pts, [0, 1, 2, 3], 4))
    assert single_rep["needs_pack"] is False
    assert single_rect.corner["uv"].shape == (4, 2)

    two_pts = np.vstack([pts, pts + np.array([2.0, 0.0, 0.0], dtype=np.float32)])
    _, multi_rep = texture.uv_rectify(Geometry.polygons(two_pts, [[0, 1, 2, 3], [4, 5, 6, 7]], 4))
    assert multi_rep["rectified_islands"] == 2
    assert multi_rep["needs_pack"] is True
    assert any("uv_pack" in w for w in multi_rep["warnings"])


def test_uv_replacement_invalidates_stale_tangent_on_primary_uv_only() -> None:
    quad = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(
        corner={
            "uv": np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
            "tangent": np.tile([1.0, 0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
        }
    )

    # Replacing primary "uv" drops stale corner["tangent"] across every UV authoring step.
    assert "tangent" not in texture.uv_unwrap(quad, uv="uv")[0].corner
    assert "tangent" not in texture.uv_pack(quad, uv="uv")[0].corner
    assert "tangent" not in texture.uv_rectify(quad, uv="uv")[0].corner
    assert "tangent" not in texture.uv_project(quad, mode="ortho", uv="uv")[0].corner
    assert "tangent" not in texture.uv_project(quad, mode="cylindrical", uv="uv")[0].corner
    assert "tangent" not in texture.apply_uv(quad, quad)[0].corner

    # Writing secondary UV channels ("uv1" / "uv2") preserves existing primary-UV corner["tangent"].
    quad_with_uv1 = texture.uv_unwrap(quad, uv="uv1")[0]
    assert "tangent" in quad_with_uv1.corner
    assert "tangent" in texture.uv_pack(quad_with_uv1, uv="uv1")[0].corner
    assert "tangent" in texture.uv_rectify(quad, uv="uv1")[0].corner
    assert "tangent" in texture.uv_project(quad, mode="ortho", uv="uv2")[0].corner
    uv1_only = Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(corner={"uv1": np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)})
    assert "tangent" in texture.apply_uv(quad, uv1_only)[0].corner


@pytest.mark.gpu
def test_canonical_top_left_v_down_upright_render_bake_and_inspect(tmp_path: Path) -> None:
    # Top-half RED (v in [0, 0.5]), bottom-half BLUE (v in [0.5, 1.0]) in canonical top-left V-down space.
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
        '<rect x="0" y="0" width="16" height="8" fill="#ff0000"/>'
        '<rect x="0" y="8" width="16" height="8" fill="#0000ff"/>'
        "</svg>"
    )
    red_top_blue_bot = texture.image_from_svg(svg=svg, width=32, height=32)

    panel = Geometry.polygons(
        [[-0.4, -0.5, 0.0], [0.4, -0.5, 0.0], [0.4, 0.5, 0.0], [-0.4, 0.5, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(point={"height_val": np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)})

    unwrapped_panel, _ = texture.uv_unwrap(panel, rotation="none", align="upright_y", margin=0.0)
    frontal_panel, _ = texture.uv_project(panel, mode="ortho", uv="uv")
    cyl_panel, _ = texture.uv_project(
        panel.replace(point={"position": panel.point["position"] + np.array([0.0, 0.0, 0.5], dtype=np.float32)}),
        mode="cylindrical",
        uv="uv",
    )

    guides = hair.hair_guides(
        guides={
            "g0": {
                "points": [[-0.04, 0.5, 0.0], [-0.04, 0.0, 0.0], [-0.04, -0.5, 0.0]],
                "width": 0.06,
                "thickness": 0.01,
            },
            "g1": {"points": [[0.04, 0.5, 0.0], [0.04, 0.0, 0.0], [0.04, -0.5, 0.0]], "width": 0.06, "thickness": 0.01},
        }
    )
    cards, _ = hair.hair_cards(guides, section="flat", tip="blunt_cap", uv_layout="single_row")
    sheet, _ = hair.hair_sheet(guides, section="flat", tip="blunt_cap", uv_layout="single_row")
    canopy, _ = hair.hair_canopy(guides, split_u=0.35, section="flat", tip="blunt_cap", uv_layout="single_row")

    lib = kata.Library(tmp_path / "lib")
    tex_asset = lib.add("red_blue", red_top_blue_bot, kind="image", **toy.ABOUT)

    for label, geom in (
        ("uv_unwrap_upright", unwrapped_panel),
        ("uv_project_ortho", frontal_panel),
        ("uv_project_cylindrical", cyl_panel),
        ("hair_cards", cards),
        ("hair_sheet", sheet),
        ("hair_canopy", canopy),
    ):
        stats = texture.uv_inspect(geom, uv="uv", resolution=1024)
        assert stats["flipped_triangles"] == 0, f"{label}: {stats}"
        assert stats["upright_fraction"] == pytest.approx(1.0, abs=1e-2), f"{label}: {stats}"

        # Bake +Y height attribute: top of geometry (+Y) must bake to image row 0 (top), bottom to row H-1.
        y_pos = geom.point["position"][:, 1]
        y_norm = ((y_pos - float(y_pos.min())) / max(float(y_pos.max() - y_pos.min()), 1e-6)).astype(np.float32)
        baked = texture.bake_attribute(
            geom.replace(point={"y_norm": y_norm}),
            "y_norm",
            width=32,
            height=32,
            bleed_px=0,
            background=-1.0,
            dtype="float32",
        )
        top_vals = baked.pixels[:10][baked.pixels[:10] >= 0.0]
        bot_vals = baked.pixels[-10:][baked.pixels[-10:] >= 0.0]
        assert len(top_vals) > 0, f"{label}: empty top bake band"
        assert len(bot_vals) > 0, f"{label}: empty bottom bake band"
        assert float(top_vals.mean()) > float(bot_vals.mean()) + 0.4, f"{label}: bake inverted"

        # GPU render with top-RED / bottom-BLUE texture: top of rendered surface must be RED, bottom must be BLUE!
        part_asset = lib.add(f"part_{label}", geom, kind="geometry", **toy.ABOUT)
        c = (
            kata.Character(lib)
            .apply(source.load, "part", id=f"load_{label}", value=part_asset)
            .apply(source.load, "image/tex", id=f"tex_{label}", value=tex_asset)
            .apply(shading.assign_material, "part", id=f"assign_{label}", material="material/m")
            .apply(
                shading.material_set, "material/m", id=f"mat_{label}", open_pbr={"base_color": {"image": "image/tex"}}
            )
        )
        pic = kata.render(c, [0, 0], look={"shader": "flat"}, size=(48, 48))
        rgba = pic.images["color"].pixels
        # Inspect covered (non-background) pixels in upper and lower halves of the rendered frame.
        alpha = rgba[:, :, 3] if rgba.shape[2] == 4 else np.full((48, 48), 255, dtype=np.uint8)
        top_mask = (alpha[:22, :] > 128) & ((rgba[:22, :, 0].astype(int) - rgba[:22, :, 2].astype(int)) > 150)
        bot_mask = (alpha[26:, :] > 128) & ((rgba[26:, :, 2].astype(int) - rgba[26:, :, 0].astype(int)) > 150)
        assert int(top_mask.sum()) > 10, f"{label}: top half did not render RED"
        assert int(bot_mask.sum()) > 10, f"{label}: bottom half did not render BLUE"
