"""Tests for texel-space high-to-low baker (`texture.bake_maps`) and ramp LUT generator (`texture.image_ramp`)."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import source, texture
from kata.core.store import Store
from kata.core.value import Geometry, Image
from kata.io.native import DiskCache

if TYPE_CHECKING:
    from pathlib import Path


def _unit_quad(
    *,
    z: float = 0.0,
    uv_bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    flip_uv_v: bool = False,
) -> Geometry:
    u0, v0, u1, v1 = uv_bounds
    uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]] if flip_uv_v else [[u0, v1], [u1, v1], [u1, v0], [u0, v0]]
    return Geometry.polygons(
        [[0.0, 0.0, z], [1.0, 0.0, z], [1.0, 1.0, z], [0.0, 1.0, z]],
        [0, 1, 2, 3],
        4,
    ).replace(corner={"uv": np.asarray(uvs, dtype=np.float32)})


def _closed_box(
    xs: tuple[float, float],
    ys: tuple[float, float],
    zs: tuple[float, float],
) -> Geometry:
    x0, x1 = xs
    y0, y1 = ys
    z0, z1 = zs
    pts = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
    faces = [
        [4, 5, 6, 7],  # +Z top
        [0, 3, 2, 1],  # -Z bottom
        [0, 1, 5, 4],  # -Y
        [3, 7, 6, 2],  # +Y
        [0, 4, 7, 3],  # -X
        [1, 2, 6, 5],  # +X
    ]
    return Geometry.polygons(pts, faces, 4)


def _folded_sheet(side_z: float) -> Geometry:
    pts = [
        [-1.0, 0.0, side_z],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, side_z],
        [-1.0, 1.0, side_z],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, side_z],
    ]
    uvs = [
        [0.0, 1.0],
        [0.5, 1.0],
        [0.5, 0.0],
        [0.0, 0.0],
        [0.5, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.5, 0.0],
    ]
    return Geometry.polygons(pts, [[0, 1, 4, 3], [1, 2, 5, 4]], 4).replace(
        corner={"uv": np.asarray(uvs, dtype=np.float32)}
    )


def test_bake_maps_exact_tangent_space_normal_and_height() -> None:
    low = _unit_quad()
    # Plane z = 0.02 + 0.3 * (x - 0.5) - 0.2 * (y - 0.5) has exact unit normal (-0.3, +0.2, 1) / norm.
    high = Geometry.polygons(
        [
            [-0.5, -0.5, 0.02 + 0.3 * (-1.0) - 0.2 * (-1.0)],
            [1.5, -0.5, 0.02 + 0.3 * 1.0 - 0.2 * (-1.0)],
            [1.5, 1.5, 0.02 + 0.3 * 1.0 - 0.2 * 1.0],
            [-0.5, 1.5, 0.02 + 0.3 * (-1.0) - 0.2 * 1.0],
        ],
        [0, 1, 2, 3],
        4,
    )
    baked, report = texture.bake_maps(
        low,
        maps=("normal", "height"),
        high=high,
        width=8,
        height=8,
        ray_distance_m=0.5,
        bleed_px=0,
        dtype="float32",
    )
    assert sorted(baked) == ["height", "normal"]
    assert baked["normal"].colorspace == "linear"
    assert baked["normal"].pixels.shape == (8, 8, 3)
    assert baked["height"].pixels.shape == (8, 8)
    assert report["baked_texels"] == 64
    assert report["total_texels"] == 64
    assert report["coverage_ratio"] == pytest.approx(1.0)
    assert report["hit_count"] == 64
    assert report["miss_count"] == 0
    assert report["hit_rate"] == pytest.approx(1.0)
    assert "elapsed_ms" not in report

    # Low quad T = +X, B = +Y (-dP/dv for top-left UV), N = +Z.
    expected_n = np.array([-0.3, 0.2, 1.0], dtype=np.float64)
    expected_n /= np.linalg.norm(expected_n)
    expected_rgb = (0.5 * expected_n + 0.5).astype(np.float32)
    np.testing.assert_allclose(baked["normal"].pixels, np.broadcast_to(expected_rgb, (8, 8, 3)), atol=1e-4)

    # Mean height across [0, 1]^2 is z = 0.02 -> 0.5 + 0.5 * (0.02 / 0.5) = 0.52.
    assert float(baked["height"].pixels.mean()) == pytest.approx(0.52, abs=1e-4)

    # Explicit MikkTSpace corner tangent with handedness w = -1 flips tangent-space B sign identically to hybrid.wgsl.
    low_neg_w = low.replace(corner={"tangent": np.tile([[1.0, 0.0, 0.0, -1.0]], (4, 1)).astype(np.float32)})
    baked_neg, _ = texture.bake_maps(
        low_neg_w,
        maps=("normal",),
        high=high,
        width=4,
        height=4,
        ray_distance_m=0.5,
        bleed_px=0,
        dtype="float32",
    )
    expected_neg = np.array([expected_n[0], -expected_n[1], expected_n[2]], dtype=np.float64)
    expected_neg_rgb = (0.5 * expected_neg + 0.5).astype(np.float32)
    np.testing.assert_allclose(baked_neg["normal"].pixels, np.broadcast_to(expected_neg_rgb, (4, 4, 3)), atol=1e-4)


def test_bake_maps_cage_distance_and_miss_neutral_fallback() -> None:
    low = _unit_quad(z=0.0)
    high = _unit_quad(z=0.08)

    # ray_distance_m=0.05 misses z=0.08 -> neutral normal [0.5, 0.5, 1.0], neutral height 0.5, miss_count == 16.
    missed, rep_miss = texture.bake_maps(
        low,
        maps=("normal", "height"),
        high=high,
        width=4,
        height=4,
        ray_distance_m=0.05,
        bleed_px=0,
        dtype="float32",
    )
    assert rep_miss["miss_count"] == 16
    assert rep_miss["hit_rate"] == pytest.approx(0.0)
    np.testing.assert_allclose(missed["normal"].pixels, np.broadcast_to([0.5, 0.5, 1.0], (4, 4, 3)), atol=1e-6)
    np.testing.assert_allclose(missed["height"].pixels, 0.5, atol=1e-6)

    # Raising cage_distance_m=0.10 reaches outward to z=0.08 cleanly while keeping inward ray_distance_m=0.05.
    hit, rep_hit = texture.bake_maps(
        low,
        maps=("normal", "height"),
        high=high,
        width=4,
        height=4,
        ray_distance_m=0.1,
        cage_distance_m=0.12,
        bleed_px=0,
        dtype="float32",
    )
    assert rep_hit["miss_count"] == 0
    assert rep_hit["hit_rate"] == pytest.approx(1.0)
    # Signed distance +0.08 normalized by ray_distance_m=0.1 -> 0.5 + 0.5 * (0.08 / 0.1) = 0.9.
    np.testing.assert_allclose(hit["height"].pixels, 0.9, atol=1e-5)

    # Negative displacement z = -0.04 -> 0.5 + 0.5 * (-0.04 / 0.1) = 0.3.
    low_high_neg, _ = texture.bake_maps(
        low,
        maps=("height",),
        high=_unit_quad(z=-0.04),
        width=4,
        height=4,
        ray_distance_m=0.1,
        bleed_px=0,
        dtype="float32",
    )
    np.testing.assert_allclose(low_high_neg["height"].pixels, 0.3, atol=1e-5)


def test_bake_maps_ao_and_bent_normal() -> None:
    low = _unit_quad()
    # Unoccluded flat plane: AO == 1.0, bent_normal == neutral [0.5, 0.5, 1.0].
    open_maps, _ = texture.bake_maps(
        low,
        maps=("ao", "bent_normal"),
        width=8,
        height=8,
        samples=64,
        max_distance_m=0.5,
        bleed_px=0,
        seed=11,
        dtype="float32",
    )
    np.testing.assert_allclose(open_maps["ao"].pixels, 1.0, atol=1e-6)
    np.testing.assert_allclose(open_maps["bent_normal"].pixels[..., 2], 1.0, atol=0.05)

    # 90-degree occluder corner blocking +X and +Y quadrants near (0.5, 0.5) drops AO and bends normal toward (-X, -Y).
    wall_x = Geometry.polygons(
        [[0.65, -0.5, 0.0], [0.65, 1.5, 0.0], [0.65, 1.5, 0.6], [0.65, -0.5, 0.6]],
        [0, 1, 2, 3],
        4,
    )
    wall_y = Geometry.polygons(
        [[-0.5, 0.65, 0.0], [1.5, 0.65, 0.0], [1.5, 0.65, 0.6], [-0.5, 0.65, 0.6]],
        [0, 1, 2, 3],
        4,
    )
    corner_maps, _ = texture.bake_maps(
        low,
        maps=("ao", "bent_normal"),
        occluders=[wall_x, wall_y],
        width=8,
        height=8,
        samples=64,
        max_distance_m=0.6,
        bleed_px=0,
        seed=11,
        dtype="float32",
    )
    # Pixel (row=3, col=4) sits near x=0.5625, y=0.5625, right inside the corner pocket.
    corner_ao = float(corner_maps["ao"].pixels[3, 4])
    corner_bent = corner_maps["bent_normal"].pixels[3, 4]
    assert 0.15 < corner_ao < 0.60, f"expected occluded corner AO in (0.15, 0.60), got {corner_ao}"
    assert float(corner_bent[0]) < 0.42, f"expected bent normal X < 0.42, got {corner_bent}"
    assert float(corner_bent[1]) < 0.42, f"expected bent normal Y < 0.42, got {corner_bent}"


def test_bake_maps_thickness_thin_slab_vs_thick_cube() -> None:
    thin_box = _closed_box((0.0, 1.0), (0.0, 1.0), (0.0, 0.02))
    thick_box = _closed_box((0.0, 1.0), (0.0, 1.0), (-0.6, 0.0))
    top_thin = _unit_quad(z=0.02)
    top_thick = _unit_quad(z=0.0)

    thin_maps, _ = texture.bake_maps(
        top_thin,
        maps=("thickness",),
        high=thin_box,
        width=6,
        height=6,
        samples=32,
        max_distance_m=0.25,
        ray_distance_m=0.05,
        bleed_px=0,
        seed=3,
        dtype="float32",
    )
    thick_maps, _ = texture.bake_maps(
        top_thick,
        maps=("thickness",),
        high=thick_box,
        width=6,
        height=6,
        samples=32,
        max_distance_m=0.25,
        ray_distance_m=0.05,
        bleed_px=0,
        seed=3,
        dtype="float32",
    )
    thin_mean = float(thin_maps["thickness"].pixels.mean())
    thick_mean = float(thick_maps["thickness"].pixels.mean())
    assert thin_mean < 0.30, f"thin slab should have low thickness, got {thin_mean}"
    assert thick_mean > 0.85, f"thick cube should have high thickness, got {thick_mean}"


def test_bake_maps_curvature_concave_flat_convex() -> None:
    vals: dict[str, float] = {}
    for label, z_side in (("concave", 0.8), ("flat", 0.0), ("convex", -0.8)):
        sheet = _folded_sheet(z_side)
        baked, _ = texture.bake_maps(
            sheet,
            maps=("curvature",),
            width=8,
            height=8,
            samples=4,
            bleed_px=0,
            dtype="float32",
        )
        vals[label] = float(baked["curvature"].pixels[4, 3:5].mean())
    assert vals["concave"] < 0.45
    assert vals["flat"] == pytest.approx(0.5, abs=1e-6)
    assert vals["convex"] > 0.55


def test_bake_maps_supersample_bleed_stacked_u_and_determinism() -> None:
    # Island occupies central [0.25, 0.75]^2 leaving gutter around it, plus a +1.0 U shifted stacked copy at z=0.05.
    pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.05],
        [1.0, 0.0, 0.05],
        [1.0, 1.0, 0.05],
        [0.0, 1.0, 0.05],
    ]
    uvs = [
        [0.25, 0.75],
        [0.75, 0.75],
        [0.75, 0.25],
        [0.25, 0.25],
        [1.25, 0.75],
        [1.75, 0.75],
        [1.75, 0.25],
        [1.25, 0.25],
    ]
    low = Geometry.polygons(pts, [[0, 1, 2, 3], [4, 5, 6, 7]], 4).replace(
        corner={"uv": np.asarray(uvs, dtype=np.float32)}
    )
    high = Geometry.polygons(
        [[-0.2, -0.2, 0.0], [1.2, -0.2, 0.0], [1.2, 1.2, 0.02], [-0.2, 1.2, 0.02]],
        [0, 1, 2, 3],
        4,
    )

    run_a, rep_a = texture.bake_maps(
        low,
        maps=("normal", "ao", "height"),
        high=high,
        width=16,
        height=16,
        samples=16,
        ray_distance_m=0.1,
        supersample=2,
        bleed_px=4,
        stitch_seams=True,
        seed=99,
        dtype="float32",
    )
    run_b, rep_b = texture.bake_maps(
        low,
        maps=("normal", "ao", "height"),
        high=high,
        width=16,
        height=16,
        samples=16,
        ray_distance_m=0.1,
        supersample=2,
        bleed_px=4,
        stitch_seams=True,
        seed=99,
        dtype="float32",
    )
    # Exact bit-for-bit determinism across repeated runs (including reports per Decision 0033).
    for key in ("normal", "ao", "height"):
        np.testing.assert_array_equal(run_a[key].pixels, run_b[key].pixels)
    assert rep_a == rep_b
    assert "elapsed_ms" not in rep_a
    assert rep_a["baked_texels"] == 64
    assert rep_a["high_ray_count"] == 64 * 4  # 2x2 supersampling
    assert rep_a["miss_count"] == 0

    # Stacked +1.0 U island (at z=0.05) must not corrupt the primary island height (z in [0.0, 0.02] -> [0.5, 0.6]).
    interior_h = run_a["height"].pixels[4:12, 4:12]
    assert float(interior_h.min()) >= 0.49
    assert float(interior_h.max()) <= 0.62

    # Gutter pixel (2, 8) within bleed_px=4 of island must be dilated cleanly (not uninitialized/dark).
    gutter_n = run_a["normal"].pixels[2, 8]
    interior_n = run_a["normal"].pixels[4, 8]
    np.testing.assert_allclose(gutter_n, interior_n, atol=1e-5)

    # Renormalized supersampled normal map stays unit-length everywhere inside the island.
    n_vec = 2.0 * run_a["normal"].pixels[4:12, 4:12] - 1.0
    norms = np.linalg.norm(n_vec, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def test_bake_maps_welded_seam_stitch_and_integer_dtypes() -> None:
    # Two quads welded along x = 0 in 3D, separated into two UV islands in [0.05, 0.40] and [0.60, 0.95].
    # An occluder sits over the right quad (x > 0) so island B is darker than island A; stitch_seams=True
    # copies across the welded seam into island A's right gutter.
    pts = [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]
    uvs = [
        [0.05, 0.95],
        [0.40, 0.95],
        [0.40, 0.05],
        [0.05, 0.05],
        [0.60, 0.95],
        [0.95, 0.95],
        [0.95, 0.05],
        [0.60, 0.05],
    ]
    low = Geometry.polygons(pts, [[0, 1, 4, 3], [1, 2, 5, 4]], 4).replace(
        corner={"uv": np.asarray(uvs, dtype=np.float32)}
    )
    lid = Geometry.polygons(
        [[0.0, -0.5, 0.05], [1.5, -0.5, 0.05], [1.5, 1.5, 0.05], [0.0, 1.5, 0.05]],
        [0, 1, 2, 3],
        4,
    )
    stitched, _ = texture.bake_maps(
        low,
        maps=("ao", "normal"),
        occluders=lid,
        width=32,
        height=32,
        samples=32,
        max_distance_m=0.5,
        bleed_px=4,
        stitch_seams=True,
        dtype="uint8",
    )
    assert stitched["ao"].pixels.dtype == np.dtype(np.uint8)
    assert stitched["normal"].pixels.dtype == np.dtype(np.uint8)
    # Neutral normal in uint8 encodes cleanly to [128, 128, 255].
    assert stitched["normal"].pixels[16, 6].tolist() == [128, 128, 255]
    # Left island interior is bright; right island interior under lid is dark.
    assert int(stitched["ao"].pixels[16, 4]) > 200
    assert int(stitched["ao"].pixels[16, 26]) < 120
    # Gutter just outside island A's seam edge (col 14) picks up the darker cross-seam value.
    assert int(stitched["ao"].pixels[16, 14]) < int(stitched["ao"].pixels[16, 4])

    # uint16 + 4x supersampling smoke check on a stepped high-poly surface.
    high_step = Geometry.polygons(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.04],
            [1.0, 0.0, 0.04],
            [1.0, 1.0, 0.04],
            [0.5, 1.0, 0.04],
        ],
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        4,
    )
    ss4, rep4 = texture.bake_maps(
        _unit_quad(),
        maps=("height",),
        high=high_step,
        width=8,
        height=8,
        ray_distance_m=0.1,
        supersample=4,
        bleed_px=0,
        dtype="uint16",
    )
    assert ss4["height"].pixels.dtype == np.dtype(np.uint16)
    assert rep4["high_ray_count"] == 64 * 16
    assert int(ss4["height"].pixels[4, 1]) == pytest.approx(32768, abs=2)
    assert int(ss4["height"].pixels[4, 6]) == pytest.approx(round(0.7 * 65535), abs=2)


def test_bake_maps_disk_cache_warm_vs_uncached_report_equivalence(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    low_asset = lib.add(
        "low_quad", _unit_quad(z=0.0), kind="geometry", source="unit-test", license="MIT", author="test"
    )
    high_asset = lib.add(
        "high_quad", _unit_quad(z=0.02), kind="geometry", source="unit-test", license="MIT", author="test"
    )
    cache_dir = tmp_path / "disk_cache"

    def _build(*, cache: DiskCache | bool) -> kata.Character:
        base = (
            kata.Character(lib, store=Store(cache=cache))
            if isinstance(cache, DiskCache)
            else kata.Character(lib, cache=cache)
        )
        return (
            base.apply(source.load, "low", id="load_low", value=low_asset)
            .apply(source.load, "high", id="load_high", value=high_asset)
            .apply(
                texture.bake_maps,
                {"ao": "image/ao", "height": "image/height"},
                id="bake_q",
                geometry="low",
                high="high",
                maps=("ao", "height"),
                width=8,
                height=8,
                samples=8,
                ray_distance_m=0.1,
                bleed_px=2,
                seed=7,
                dtype="float32",
            )
        )

    cold = _build(cache=DiskCache(cache_dir, min_write_seconds=0.0))
    _ = cold["image/ao"], cold["image/height"]

    warm = _build(cache=DiskCache(cache_dir, min_write_seconds=0.0))
    uncached = _build(cache=False)

    assert warm.reports["bake_q"] == uncached.reports["bake_q"] == cold.reports["bake_q"]
    assert "elapsed_ms" not in warm.reports["bake_q"]
    for slot in ("image/ao", "image/height"):
        warm_img, uncached_img = warm[slot], uncached[slot]
        assert isinstance(warm_img, Image)
        assert isinstance(uncached_img, Image)
        np.testing.assert_array_equal(warm_img.pixels, uncached_img.pixels)
    bake_fp = warm._evaluation.fingerprint("bake_q")  # noqa: SLF001
    assert bake_fp not in warm.store.computed


def test_bake_maps_thin_double_sided_rejects_back_face_when_front_misses() -> None:
    low = _unit_quad(z=0.0)
    # Thin double-sided high mesh: tilted front (+Z) z = 0.05 + 0.02 * (x - 0.5) in [0.04, 0.06] on [0, 1]^2,
    # opposite back (-Z) at z = -0.0025.
    pts = [
        [-0.5, -0.5, 0.05 - 0.02],
        [1.5, -0.5, 0.05 + 0.02],
        [1.5, 1.5, 0.05 + 0.02],
        [-0.5, 1.5, 0.05 - 0.02],
        [-0.5, -0.5, -0.0025],
        [1.5, -0.5, -0.0025],
        [1.5, 1.5, -0.0025],
        [-0.5, 1.5, -0.0025],
    ]
    high = Geometry.polygons(pts, [[0, 1, 2, 3], [4, 7, 6, 5]], 4)

    # Front outside ray_distance_m=0.01, back inside at -0.0025 -> clean miss, neutral normal & height.
    missed, rep_miss = texture.bake_maps(
        low,
        maps=("normal", "height"),
        high=high,
        width=8,
        height=8,
        ray_distance_m=0.01,
        bleed_px=0,
        dtype="float32",
    )
    assert rep_miss["hit_count"] == 0
    assert rep_miss["miss_count"] == 64
    assert rep_miss["hit_rate"] == pytest.approx(0.0)
    np.testing.assert_allclose(missed["normal"].pixels, np.broadcast_to([0.5, 0.5, 1.0], (8, 8, 3)), atol=1e-6)
    np.testing.assert_allclose(missed["height"].pixels, 0.5, atol=1e-6)

    # Front inside ray_distance_m=0.08 still beats closer back face at -0.0025 and bakes the tilted front normal.
    hit, rep_hit = texture.bake_maps(
        low,
        maps=("normal", "height"),
        high=high,
        width=8,
        height=8,
        ray_distance_m=0.08,
        bleed_px=0,
        dtype="float32",
    )
    assert rep_hit["hit_count"] == 64
    assert rep_hit["miss_count"] == 0
    assert rep_hit["hit_rate"] == pytest.approx(1.0)
    expected_n = np.array([-0.02, 0.0, 1.0], dtype=np.float64)
    expected_n /= np.linalg.norm(expected_n)
    expected_rgb = (0.5 * expected_n + 0.5).astype(np.float32)
    np.testing.assert_allclose(hit["normal"].pixels, np.broadcast_to(expected_rgb, (8, 8, 3)), atol=1e-4)
    assert float(hit["height"].pixels.mean()) == pytest.approx(0.5 + 0.5 * (0.05 / 0.08), abs=1e-4)


def test_bake_maps_supersampled_small_island_bleed_with_stitch_seams() -> None:
    # Small island [0.501, 0.55]^2 at 8x8 misses all 1x pixel centers (nearest center is 4.5/8 = 0.5625),
    # but is covered by supersample=4 sub-texels in pixel (4, 4).
    low = _unit_quad(z=0.0, uv_bounds=(0.501, 0.501, 0.55, 0.55))
    high = _unit_quad(z=0.02)

    stitched, rep = texture.bake_maps(
        low,
        maps=("height",),
        high=high,
        width=8,
        height=8,
        ray_distance_m=0.04,
        supersample=4,
        bleed_px=3,
        stitch_seams=True,
        dtype="float32",
    )
    unstitched, _ = texture.bake_maps(
        low,
        maps=("height",),
        high=high,
        width=8,
        height=8,
        ray_distance_m=0.04,
        supersample=4,
        bleed_px=3,
        stitch_seams=False,
        dtype="float32",
    )
    assert rep["baked_texels"] == 1
    assert float(stitched["height"].pixels[4, 4]) == pytest.approx(0.75, abs=1e-5)
    # Gutter neighbor (4, 5) must receive the dilated baked value 0.75, not unbled neutral 0.5.
    assert float(stitched["height"].pixels[4, 5]) == pytest.approx(0.75, abs=1e-5)
    np.testing.assert_allclose(stitched["height"].pixels, unstitched["height"].pixels, atol=1e-6)


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_bake_maps_rejects_non_finite_uvs_without_warnings(bad_val: float) -> None:
    low = _unit_quad()
    bad_uvs = np.asarray(low.corner["uv"], dtype=np.float32).copy()
    bad_uvs[0, 0] = bad_val
    bad_low = low.replace(corner={"uv": bad_uvs})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="finite"):
            texture.bake_maps(bad_low, maps=("ao",), width=4, height=4, bleed_px=2, stitch_seams=True)
    assert caught == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maps": ()},
        {"maps": "ao"},
        {"maps": ("not_a_map",)},
        {"width": 0},
        {"width": True},
        {"height": -4},
        {"samples": 0},
        {"samples": True},
        {"max_distance_m": 0.0},
        {"max_distance_m": float("nan")},
        {"max_distance_m": True},
        {"ray_distance_m": -0.1},
        {"cage_distance_m": 0.0},
        {"bias_m": -1e-4},
        {"supersample": 3},
        {"supersample": True},
        {"bleed_px": -1},
        {"bleed_px": True},
        {"seed": -1},
        {"seed": True},
        {"dtype": "int32"},
    ],
)
def test_bake_maps_rejects_invalid_inputs(kwargs: dict[str, object]) -> None:
    low = _unit_quad()
    with pytest.raises((ValueError, TypeError)):
        texture.bake_maps(low, width=4, height=4, **kwargs)


def test_image_ramp_1d_and_2d_exact_interpolations() -> None:
    row_stops = [
        {"at": 0.0, "color": [0.0, 0.2, 0.4]},
        {"at": 0.5, "color": [0.5, 0.5, 0.5]},
        {"at": 1.0, "color": [1.0, 0.8, 0.6]},
    ]

    # 1D linear ramp (passed directly as a single stop list).
    lin = texture.image_ramp(row_stops, width=5, row_height=1, interpolation="linear", colorspace="linear")
    assert isinstance(lin, Image)
    assert lin.colorspace == "linear"
    assert lin.pixels.dtype == np.dtype(np.float32)
    assert lin.pixels.shape == (1, 5, 3)
    np.testing.assert_allclose(lin.pixels[0, 0], [0.0, 0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(lin.pixels[0, 1], [0.25, 0.35, 0.45], atol=1e-6)
    np.testing.assert_allclose(lin.pixels[0, 2], [0.5, 0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(lin.pixels[0, 3], [0.75, 0.65, 0.55], atol=1e-6)
    np.testing.assert_allclose(lin.pixels[0, 4], [1.0, 0.8, 0.6], atol=1e-6)

    # Smooth (Hermite 3t^2 - 2t^3) ramp at x=0.25 -> u=0.25 -> s=0.15625.
    two_stops = [{"at": 0.0, "color": [0.0, 0.0, 0.0]}, {"at": 1.0, "color": [1.0, 1.0, 1.0]}]
    smooth = texture.image_ramp([two_stops], width=5, row_height=2, interpolation="smooth", colorspace="linear")
    assert smooth.pixels.shape == (2, 5, 3)
    expected_s = np.array([0.0, 0.15625, 0.5, 0.84375, 1.0], dtype=np.float32)
    np.testing.assert_allclose(smooth.pixels[0, :, 0], expected_s, atol=1e-6)
    np.testing.assert_array_equal(smooth.pixels[0], smooth.pixels[1])

    # Step ramp: exact tie uses right stop (matching kata_toon.ramp / abi.wgsl).
    step = texture.image_ramp(row_stops, width=5, row_height=1, interpolation="step", colorspace="linear")
    np.testing.assert_allclose(step.pixels[0, 0], [0.0, 0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(step.pixels[0, 1], [0.0, 0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(step.pixels[0, 2], [0.5, 0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(step.pixels[0, 3], [0.5, 0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(step.pixels[0, 4], [1.0, 0.8, 0.6], atol=1e-6)

    # Multi-row 2D sRGB LUT with per-row interpolation overrides.
    lut = texture.image_ramp(
        [
            {"stops": two_stops, "interpolation": "linear"},
            {"stops": two_stops, "interpolation": "step"},
        ],
        width=5,
        row_height=4,
        colorspace="srgb",
    )
    assert lut.colorspace == "srgb"
    assert lut.pixels.dtype == np.dtype(np.uint8)
    assert lut.pixels.shape == (8, 5, 3)
    assert lut.pixels[0, :, 0].tolist() == [0, 64, 128, 191, 255]
    assert lut.pixels[3, :, 0].tolist() == [0, 64, 128, 191, 255]
    assert lut.pixels[4, :, 0].tolist() == [0, 0, 0, 0, 255]
    assert lut.pixels[7, :, 0].tolist() == [0, 0, 0, 0, 255]

    # Duplicate-at discontinuity works cleanly in linear mode (exact tie takes right stop).
    hard_band = [
        {"at": 0.0, "color": [0.0, 0.0, 0.0]},
        {"at": 0.5, "color": [0.0, 0.0, 0.0]},
        {"at": 0.5, "color": [1.0, 1.0, 1.0]},
        {"at": 1.0, "color": [1.0, 1.0, 1.0]},
    ]
    hard = texture.image_ramp([hard_band], width=5, row_height=1, interpolation="linear", colorspace="linear")
    np.testing.assert_allclose(hard.pixels[0, :, 0], [0.0, 0.0, 1.0, 1.0, 1.0], atol=1e-6)


@pytest.mark.parametrize(
    ("rows", "kwargs"),
    [
        ([], {}),
        ([[]], {}),
        ([[{"at": 0.5, "color": [1.0, 1.0, 1.0]}, {"at": 0.2, "color": [0.0, 0.0, 0.0]}]], {}),
        ([[{"at": -0.1, "color": [0.0, 0.0, 0.0]}, {"at": 1.0, "color": [1.0, 1.0, 1.0]}]], {}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}, {"at": 1.1, "color": [1.0, 1.0, 1.0]}]], {}),
        ([[{"at": True, "color": [0.0, 0.0, 0.0]}]], {}),
        ([[{"at": 0.0, "color": [True, 0.0, 0.0]}]], {}),
        ([[{"at": math.nan, "color": [0.0, 0.0, 0.0]}]], {}),
        ([[{"at": 0.0, "color": [math.nan, 0.0, 0.0]}]], {}),
        ([[{"at": 0.0, "color": [math.inf, 0.0, 0.0]}]], {}),
        ([[{"at": 0.0, "color": [0.0, 0.0]}]], {}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0], "extra": 1}]], {}),
        ([{"stops": [{"at": 0.0, "color": [0.0, 0.0, 0.0]}], "interpolation": "cubic"}], {}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}]], {"width": 0}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}]], {"width": True}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}]], {"row_height": 0}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}]], {"row_height": False}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}]], {"interpolation": "cubic"}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}]], {"colorspace": "hsv"}),
        ([[{"at": 0.0, "color": [0.0, 0.0, 0.0]}]], {"dtype": "int8"}),
    ],
)
def test_image_ramp_rejects_invalid_inputs(rows: object, kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        texture.image_ramp(rows, **kwargs)
