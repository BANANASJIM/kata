"""Tests for `texture.uv_unwrap`: SLIM/BFF/LSCM parameterization, seam cutting, and concave BitImage packing."""

from __future__ import annotations

import math
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import source, texture
from kata.core import packing
from kata.core.value import Geometry
from tests.core import toy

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
        assert rep["uv_set"] == "uv"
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

    out_uv1, rep_uv1 = texture.uv_unwrap(dome_with_uv, uv_set="uv1")
    assert rep_uv1["uv_set"] == "uv1"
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
    with pytest.raises(ValueError, match="unwrap method"):
        texture.uv_unwrap(quad, method="bad")
    with pytest.raises(ValueError, match="pack rotation"):
        texture.uv_unwrap(quad, rotation="diagonal")
    with pytest.raises(ValueError, match="margin"):
        texture.uv_unwrap(quad, margin=-0.01)
    with pytest.raises(ValueError, match="iterations"):
        texture.uv_unwrap(quad, iterations=-1)
    with pytest.raises(ValueError, match="iterations"):
        texture.uv_unwrap(quad, iterations=2.5)
    with pytest.raises(ValueError, match="iterations"):
        texture.uv_unwrap(quad, iterations=True)
    with pytest.raises(ValueError, match="uv_set"):
        texture.uv_unwrap(quad, uv_set="point")
    with pytest.raises(ValueError, match="unknown point ID"):
        texture.uv_unwrap(quad, seams=[[1, 999]])
    with pytest.raises(TypeError, match="integers"):
        texture.uv_unwrap(quad, seams=[[1.5, 2]])
    with pytest.raises(TypeError, match="integers"):
        texture.uv_unwrap(quad, seams=[[True, 2]])

    dup_quad = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4, point_ids=[1, 1, 3, 4])
    with pytest.raises(ValueError, match="duplicate point ID"):
        texture.uv_unwrap(dup_quad, seams=[[1, 3]])
