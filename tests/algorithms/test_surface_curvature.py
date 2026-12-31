"""Tests for `kata.algorithms.surface.curvature`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import surface

if TYPE_CHECKING:
    from pathlib import Path


def _icosphere(radius: float, subdivisions: int = 3) -> kata.Geometry:
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw = np.array(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts = [v / np.linalg.norm(v) * radius for v in raw]
    tris: list[tuple[int, int, int]] = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int, cache: dict[tuple[int, int], int] = cache) -> int:
            key = (min(a, b), max(a, b))
            if key in cache:
                return cache[key]
            m = 0.5 * (pts[a] + pts[b])
            m = m / np.linalg.norm(m) * radius
            idx = len(pts)
            pts.append(m)
            cache[key] = idx
            return idx

        next_tris: list[tuple[int, int, int]] = []
        for a, b, c in tris:
            ab = mid(a, b)
            bc = mid(b, c)
            ca = mid(c, a)
            next_tris.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        tris = next_tris
    return kata.Geometry.polygons(np.asarray(pts, dtype=np.float32), tris)


def _quad_grid(nx: int, ny: int, height: object) -> kata.Geometry:
    rows = []
    for j in range(ny + 1):
        y = -1.0 + 2.0 * j / ny
        row = []
        for i in range(nx + 1):
            x = -1.0 + 2.0 * i / nx
            row.append([x, y, float(height(x, y))])  # type: ignore[operator]
        rows.append(row)
    cage = surface.subd_cage(rows)
    assert isinstance(cage, kata.Geometry)
    return cage


def test_curvature_sphere_and_inverted_sphere_match_analytical() -> None:
    expected_keys = {
        "warnings",
        "mean_min",
        "mean_max",
        "mean_p05",
        "mean_p50",
        "mean_p95",
        "gaussian_min",
        "gaussian_max",
        "boundary_points",
        "non_manifold_points",
    }
    for radius in (0.5, 0.01):
        sphere = _icosphere(radius, subdivisions=3)
        out, report = surface.curvature(sphere)
        assert set(report) == expected_keys
        assert report["boundary_points"] == 0
        assert report["non_manifold_points"] == 0

        mean = out.point["mean_curvature"]
        gauss = out.point["gaussian_curvature"]
        assert mean.dtype == np.float32
        assert gauss.dtype == np.float32
        assert np.all(np.isfinite(mean))
        assert np.all(np.isfinite(gauss))

        expected_h = 1.0 / radius
        expected_k = 1.0 / (radius * radius)
        assert np.allclose(mean, expected_h, rtol=0.02)
        assert np.allclose(gauss, expected_k, rtol=0.02)
        assert report["mean_p50"] == pytest.approx(expected_h, rel=0.02)

        # Invert face winding -> outward normal flips -> H = -1/R, K = +1/R^2.
        corners = sphere.corner["point"].reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        inverted = sphere.replace(corner={"point": corners})
        inv_out, inv_report = surface.curvature(inverted)
        assert np.allclose(inv_out.point["mean_curvature"], -expected_h, rtol=0.02)
        assert np.allclose(inv_out.point["gaussian_curvature"], expected_k, rtol=0.02)
        assert inv_report["mean_p50"] == pytest.approx(-expected_h, rel=0.02)


def test_curvature_concave_bowl_saddle_plane_and_open_patch() -> None:
    # Flat open plane: exact zero everywhere, 8 boundary points on 3x3 grid.
    plane = _quad_grid(2, 2, lambda _x, _y: 0.0)
    plane_out, plane_rep = surface.curvature(plane)
    assert np.allclose(plane_out.point["mean_curvature"], 0.0, atol=1e-6)
    assert np.allclose(plane_out.point["gaussian_curvature"], 0.0, atol=1e-6)
    assert plane_rep["boundary_points"] == 8
    assert plane_rep["non_manifold_points"] == 0

    # Concave bowl z = +0.5 * (x^2 + y^2) with +Z outward normal bends toward +Z => H < 0, K > 0.
    bowl = _quad_grid(12, 12, lambda x, y: 0.5 * (x * x + y * y))
    bowl_out, bowl_rep = surface.curvature(bowl)
    center = 6 * 13 + 6
    assert float(bowl_out.point["mean_curvature"][center]) == pytest.approx(-1.0, rel=0.05)
    assert float(bowl_out.point["gaussian_curvature"][center]) == pytest.approx(1.0, rel=0.05)
    assert np.all(np.isfinite(bowl_out.point["mean_curvature"]))
    assert np.all(np.isfinite(bowl_out.point["gaussian_curvature"]))
    assert bowl_rep["boundary_points"] == 48

    # Saddle z = 0.5 * x * y: at origin H = 0 and K = -0.25 < 0 on both quads and triangles.
    saddle = _quad_grid(12, 12, lambda x, y: 0.5 * x * y)
    saddle_out, _ = surface.curvature(saddle)
    assert abs(float(saddle_out.point["mean_curvature"][center])) < 1e-5
    assert float(saddle_out.point["gaussian_curvature"][center]) == pytest.approx(-0.25, abs=0.02)
    assert np.all(np.isfinite(saddle_out.point["mean_curvature"]))
    assert np.all(np.isfinite(saddle_out.point["gaussian_curvature"]))

    # Open hemisphere: interior vertices match +1/R, boundary stays finite and bounded.
    sphere = _icosphere(0.5, subdivisions=3)
    tris = sphere.corner["point"].reshape(-1, 3)
    pos = sphere.point["position"]
    keep = pos[tris, 1].mean(axis=1) > 0.0
    hemi = kata.Geometry.polygons(pos, tris[keep].tolist())
    hemi_out, hemi_rep = surface.curvature(hemi)
    assert hemi_rep["boundary_points"] > 0
    assert hemi_rep["non_manifold_points"] == 0
    assert np.all(np.isfinite(hemi_out.point["mean_curvature"]))
    assert np.all(np.isfinite(hemi_out.point["gaussian_curvature"]))
    top_idx = int(np.argmax(pos[:, 1]))
    assert float(hemi_out.point["mean_curvature"][top_idx]) == pytest.approx(2.0, rel=0.03)
    assert float(hemi_out.point["gaussian_curvature"][top_idx]) == pytest.approx(4.0, rel=0.03)


def test_curvature_strict_mirror_symmetry_on_flipped_winding_quad_cage() -> None:
    # Build a bilaterally symmetric non-planar quad cage where the -X half is mirrored from +X
    # with reversed corner traversal (preserving outward +Z normals) to stress diagonal bias.
    nx, ny = 8, 8
    pts: list[list[float]] = []
    for j in range(ny + 1):
        y = -1.0 + 2.0 * j / ny
        for i in range(nx + 1):
            x = -1.0 + 2.0 * i / nx
            z = -0.35 * x * x + 0.2 * y * y + 0.18 * abs(x) * y
            pts.append([x, y, z])

    faces: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            v00 = j * (nx + 1) + i
            v10 = v00 + 1
            v01 = (j + 1) * (nx + 1) + i
            v11 = v01 + 1
            if i < nx // 2:
                # Mirror of the +X quad (v00, v10, v11, v01) across X=0 reversed back to CCW:
                # starts at the mirrored corner (v10 -> v00 -> v01 -> v11), changing fan diagonal!
                faces.append([v10, v11, v01, v00])
            else:
                faces.append([v00, v10, v11, v01])

    cage = kata.Geometry.polygons(pts, [corner for face in faces for corner in face], 4)
    out, report = surface.curvature(cage)
    assert report["non_manifold_points"] == 0
    mean = out.point["mean_curvature"]
    gauss = out.point["gaussian_curvature"]
    for j in range(ny + 1):
        for i in range(nx // 2):
            left = j * (nx + 1) + i
            right = j * (nx + 1) + (nx - i)
            assert abs(float(mean[left] - mean[right])) < 1e-6, (i, j, mean[left], mean[right])
            assert abs(float(gauss[left] - gauss[right])) < 1e-6, (i, j, gauss[left], gauss[right])


def test_curvature_non_manifold_uv_seams_validation_and_recipe(tmp_path: Path) -> None:
    # Non-manifold fin reports non_manifold_points without NaN/Inf.
    fin = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0, 1, 2], [0, 3, 1], [0, 1, 4]],
    )
    fin_out, fin_rep = surface.curvature(fin)
    assert fin_rep["non_manifold_points"] >= 2
    assert np.all(np.isfinite(fin_out.point["mean_curvature"]))
    assert np.all(np.isfinite(fin_out.point["gaussian_curvature"]))

    # Coincident UV-seam duplicates on a closed sphere weld cleanly without false boundary seams.
    sphere = _icosphere(0.5, subdivisions=2)
    pos = sphere.point["position"].copy()
    tris = sphere.corner["point"].reshape(-1, 3).copy()
    dup_idx = len(pos)
    pos = np.vstack([pos, pos[0:1]])
    tris[0, 0] = dup_idx
    seamed = kata.Geometry.polygons(pos, tris.tolist())
    seamed_out, seamed_rep = surface.curvature(seamed)
    assert seamed_rep["boundary_points"] == 0
    assert float(seamed_out.point["mean_curvature"][dup_idx]) == pytest.approx(
        float(seamed_out.point["mean_curvature"][0]), abs=1e-6
    )

    # Works as a registered step inside a Character recipe DAG.
    lib = kata.Library(tmp_path / "lib")
    ch = kata.Character(lib)
    ch = ch.apply(surface.subd_cage, "patch", rows=[[[x, y, 0.0] for x in range(3)] for y in range(3)])
    ch = ch.apply(surface.curvature, "patch_curv", geometry=kata.Live("patch"))
    patch_curv = ch.values["patch_curv"]
    assert isinstance(patch_curv, kata.Geometry)
    assert "mean_curvature" in patch_curv.point
    assert "gaussian_curvature" in patch_curv.point
    assert ch.receipt.reports["curvature"]["boundary_points"] == 8

    # Faceless geometry is rejected cleanly.
    with pytest.raises(ValueError, match="at least one face"):
        surface.curvature(kata.Geometry())
