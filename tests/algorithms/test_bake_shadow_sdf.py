"""Tests for 3D-to-UV directional shadow sweep and contour-hybrid SDF baker (`texture.bake_shadow_sdf`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import shading, source, texture
from kata.core.store import Store
from kata.core.value import Geometry, Image
from kata.io.native import DiskCache

if TYPE_CHECKING:
    from pathlib import Path


def _hemisphere(
    nu: int = 48,
    nv: int = 24,
    *,
    ridge_height: float = 0.0,
    uv_col: str = "uv",
    asymmetric_tilt: float = 0.0,
) -> Geometry:
    """Build a front-facing (+Z) unit hemisphere with mirror-symmetric UV about u = 0.5."""
    pts: list[list[float]] = []
    uvs: list[list[float]] = []
    normals: list[list[float]] = []
    for j in range(nv + 1):
        v = j / nv
        lat = (0.5 - v) * math.pi * 0.78
        for i in range(nu + 1):
            u = i / nu
            lon = (u - 0.5) * math.pi
            x = math.cos(lat) * math.sin(lon)
            y = math.sin(lat)
            z = math.cos(lat) * math.cos(lon)
            if ridge_height > 0.0:
                # Symmetric central vertical protrusion resembling a stylized bridge ridge.
                ridge = ridge_height * math.exp(-((lon / 0.14) ** 2)) * math.exp(-(((y + 0.05) / 0.35) ** 2))
                z += ridge
            pts.append([x, y, z])
            uvs.append([u, v])
            nx, ny, nz = x, y, z
            if asymmetric_tilt != 0.0 and x > 0.1:
                nx += asymmetric_tilt
            n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
            normals.append([nx / n_len, ny / n_len, nz / n_len])

    faces: list[list[int]] = []
    stride = nu + 1
    for j in range(nv):
        for i in range(nu):
            a = j * stride + i
            b = j * stride + i + 1
            c = (j + 1) * stride + i + 1
            d = (j + 1) * stride + i
            faces.append([a, d, c, b])

    geom = Geometry.polygons(pts, faces, 4)
    corner_pts = np.asarray(geom.corner["point"], dtype=np.intp)
    uv_arr = np.asarray(uvs, dtype=np.float32)[corner_pts]
    nrm_arr = np.asarray(normals, dtype=np.float32)[corner_pts]
    return geom.replace(corner={uv_col: uv_arr, "shading_normal": nrm_arr})


def _flat_quad(
    *,
    uv_bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> Geometry:
    u0, v0, u1, v1 = uv_bounds
    return Geometry.polygons(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(
        corner={
            "uv": np.asarray([[u0, v1], [u1, v1], [u1, v0], [u0, v0]], dtype=np.float32),
            "shading_normal": np.tile([normal], (4, 1)).astype(np.float32),
        }
    )


def _split_two_region_quad() -> Geometry:
    pts = [
        [-1.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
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
        corner={"uv": np.asarray(uvs, dtype=np.float32)},
        face={
            "region/left_patch": np.array([True, False], dtype=bool),
            "region/right_patch": np.array([False, True], dtype=bool),
        },
    )


def test_bake_shadow_sdf_analytic_hemisphere_and_reference_frames() -> None:
    hemi = _hemisphere(nu=64, nv=32)
    img, report = texture.bake_shadow_sdf(
        hemi,
        width=64,
        height=32,
        angles=[0.0, 45.0, 90.0, 135.0, 180.0],
        smooth_sigma_px=1.0,
        mirror_u=True,
        bleed_px=0,
        dtype="float32",
    )
    assert img.colorspace == "linear"
    assert img.pixels.shape == (32, 64)
    assert img.pixels.dtype == np.dtype(np.float32)
    assert report["baked_texels"] == 32 * 64
    assert report["total_texels"] == 32 * 64
    assert report["coverage_ratio"] == pytest.approx(1.0)
    assert report["angle_steps"] == 5
    assert report["non_monotonic_pixels"] == 0
    assert report["symmetry_max_error"] == 0.0
    assert "elapsed_ms" not in report

    # Analytic threshold at longitude lon in [-90, +90] deg is (lon + 90) / 180 == u.
    mid_row = img.pixels[16]
    for col in (8, 16, 32, 48, 56):
        u_expected = (col + 0.5) / 64.0
        assert float(mid_row[col]) == pytest.approx(u_expected, abs=0.025)
    # Strictly increasing left-to-right across the hemisphere.
    assert np.all(np.diff(mid_row[6:58]) > 0.0)

    # Dict, list, and NumPy array reference_frame/angles formats produce identical results for the same basis.
    frame_list = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    frame_dict = {
        "right": np.array([1.0, 0.0, 0.0]),
        "up": np.array([0.0, 1.0, 0.0]),
        "forward": np.array([0.0, 0.0, 1.0]),
    }
    frame_np = np.eye(3, dtype=np.float64)
    angles_np = np.linspace(0.0, 180.0, 9)
    img_list, _ = texture.bake_shadow_sdf(
        hemi, width=32, height=16, angle_steps=9, reference_frame=frame_list, bleed_px=0
    )
    img_dict, _ = texture.bake_shadow_sdf(
        hemi, width=32, height=16, angles=angles_np, reference_frame=frame_dict, bleed_px=0
    )
    img_np, _ = texture.bake_shadow_sdf(
        hemi, width=32, height=16, angles=angles_np, reference_frame=frame_np, bleed_px=0
    )
    np.testing.assert_array_equal(img_list.pixels, img_dict.pixels)
    np.testing.assert_array_equal(img_list.pixels, img_np.pixels)

    # Positive elevation shifts upper hemisphere (+Y normal) thresholds strictly higher than lower hemisphere (-Y).
    img_elev, _ = texture.bake_shadow_sdf(
        hemi, width=32, height=16, angle_steps=13, elevation_deg=30.0, smooth_sigma_px=0.5, bleed_px=0
    )
    upper_mean = float(img_elev.pixels[2:6, 8:24].mean())
    lower_mean = float(img_elev.pixels[10:14, 8:24].mean())
    assert upper_mean > lower_mean + 0.1


def test_bake_shadow_sdf_self_shadow_occluders_and_biases() -> None:
    # 1. Self-shadow on a hemisphere with a protruding central ridge casts an earlier shadow on the leeward side.
    ridged = _hemisphere(nu=48, nv=24, ridge_height=0.45)
    no_ss, rep_no_ss = texture.bake_shadow_sdf(
        ridged,
        width=48,
        height=24,
        angle_steps=19,
        normal_source="geometric",
        self_shadow=False,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    with_ss, rep_ss = texture.bake_shadow_sdf(
        ridged,
        width=48,
        height=24,
        angle_steps=19,
        normal_source="geometric",
        self_shadow=True,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert rep_no_ss["occluded_fraction"] == 0.0
    assert rep_ss["occluded_fraction"] > 0.0
    # Leeward side just left of center (cols 14..22) enters shadow strictly earlier with self_shadow=True.
    assert float(with_ss.pixels[10:15, 14:22].mean()) < float(no_ss.pixels[10:15, 14:22].mean()) - 0.03

    # 2. External occluder casts shadow onto a flat quad.
    quad = _flat_quad()
    wall = Geometry.polygons(
        [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.6], [0.0, -1.0, 0.6]],
        [0, 1, 2, 3],
        4,
    )
    occ_img, occ_rep = texture.bake_shadow_sdf(
        quad,
        width=32,
        height=16,
        angle_steps=19,
        occluders=[wall],
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert occ_rep["occluded_fraction"] > 0.0
    assert float(occ_img.pixels[8, 12]) < float(occ_img.pixels[8, 24]) - 0.15

    # 3. region_bias and bias_attr shift local shadow boundaries predictably.
    split = _split_two_region_quad()
    biased_img, _ = texture.bake_shadow_sdf(
        split,
        width=32,
        height=16,
        angle_steps=19,
        region_bias={"left_patch": -0.35, "right_patch": 0.35},
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert float(biased_img.pixels[8, 4]) < 0.42
    assert float(biased_img.pixels[8, 28]) > 0.58

    attr_geom = split.replace(point={"shadow_bias": np.array([-0.3, 0.0, 0.3, -0.3, 0.0, 0.3], dtype=np.float32)})
    attr_img, _ = texture.bake_shadow_sdf(
        attr_geom,
        width=32,
        height=16,
        angle_steps=19,
        bias_attr="shadow_bias",
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert float(attr_img.pixels[8, 2]) < float(attr_img.pixels[8, 29]) - 0.15


def test_bake_shadow_sdf_convex_self_shadow_no_backface_acne_and_external_occluder() -> None:
    # 1. Convex fine hemisphere with positive bias (+0.35) and self_shadow=True: zero false self-occlusion.
    fine = _hemisphere(nu=64, nv=48)
    no_ss_fine, _ = texture.bake_shadow_sdf(
        fine,
        width=64,
        height=48,
        angle_steps=19,
        bias=0.35,
        self_shadow=False,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    ss_fine, rep_ss_fine = texture.bake_shadow_sdf(
        fine,
        width=64,
        height=48,
        angle_steps=19,
        bias=0.35,
        self_shadow=True,
        shadow_bias_m=1e-3,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert rep_ss_fine["occluded_fraction"] == 0.0
    assert float(np.max(np.abs(ss_fine.pixels - no_ss_fine.pixels))) == 0.0

    # 2. Coarse 10x6 smooth-normal convex hemisphere at bias=0.0 and self_shadow=True: zero acne texels.
    coarse = _hemisphere(nu=10, nv=6)
    no_ss_coarse, _ = texture.bake_shadow_sdf(
        coarse,
        width=64,
        height=48,
        angle_steps=19,
        bias=0.0,
        self_shadow=False,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    ss_coarse, rep_ss_coarse = texture.bake_shadow_sdf(
        coarse,
        width=64,
        height=48,
        angle_steps=19,
        bias=0.0,
        self_shadow=True,
        shadow_bias_m=1e-3,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert rep_ss_coarse["occluded_fraction"] == 0.0
    assert float(np.max(np.abs(ss_coarse.pixels - no_ss_coarse.pixels))) == 0.0

    # 3. External occluder STILL casts full shadow even with bias=+0.35 and self_shadow=True.
    quad = _flat_quad()
    wall = Geometry.polygons(
        [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.6], [0.0, -1.0, 0.6]],
        [0, 1, 2, 3],
        4,
    )
    unocc_bias, _ = texture.bake_shadow_sdf(
        quad,
        width=32,
        height=16,
        angle_steps=19,
        bias=0.35,
        self_shadow=True,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    occ_bias, rep_occ_bias = texture.bake_shadow_sdf(
        quad,
        width=32,
        height=16,
        angle_steps=19,
        bias=0.35,
        self_shadow=True,
        occluders=[wall],
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert rep_occ_bias["occluded_fraction"] > 0.0
    assert float(occ_bias.pixels[8, 12]) < float(unocc_bias.pixels[8, 12]) - 0.15


def test_bake_shadow_sdf_keyframe_hybrid_modes() -> None:
    # Verify keyframe_masks is registered as a first-class DAG Image sequence input.
    spec = kata.spec("bake_shadow_sdf")
    assert "keyframe_masks" in spec["inputs"]
    kf_input = spec["inputs"]["keyframe_masks"]
    assert kf_input["type"] == ["Image"]
    assert kf_input["sequence"] is True

    hemi = _hemisphere(nu=32, nv=16)
    w, h = 32, 16
    # Authored 90-degree mask with shadow split shifted right to col 24 (u = 0.75) instead of u = 0.5.
    kf_arr = np.zeros((h, w), dtype=np.float32)
    kf_arr[:, 24:] = 1.0
    kf_img = Image(kf_arr, "linear")
    all_lit = Image(np.ones((h, w), dtype=np.float32), "linear")
    all_shadow = Image(np.zeros((h, w), dtype=np.float32), "linear")

    # Replace mode strictly replaces matching angles (ignoring keyframe_blend) and skips unused 3D raycasts.
    rep_img, rep_info = texture.bake_shadow_sdf(
        hemi,
        width=w,
        height=h,
        angles=[0.0, 90.0, 180.0],
        keyframe_masks=[kf_img],
        keyframe_angles=[90.0],
        keyframe_mode="replace",
        keyframe_blend=0.25,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert rep_info["keyframe_angles_deg"] == [90.0]
    # Col 20 is shadowed in the authored 90-deg keyframe -> threshold < 0.5; col 28 is lit -> threshold > 0.5.
    assert float(rep_img.pixels[8, 20]) < 0.5
    assert float(rep_img.pixels[8, 28]) > 0.5

    # When all angles are replaced by keyframes (replace mode or blend=1.0), unused 3D raycasts are skipped cleanly.
    wall = Geometry.polygons(
        [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 2.0], [0.0, -1.0, 2.0]],
        [0, 1, 2, 3],
        4,
    )
    _, full_rep_info = texture.bake_shadow_sdf(
        hemi,
        width=w,
        height=h,
        angles=[0.0, 90.0, 180.0],
        occluders=[wall],
        keyframe_masks=[all_shadow, kf_img, all_lit],
        keyframe_angles=np.array([180.0, 90.0, 0.0]),  # unsorted + ndarray handled cleanly
        keyframe_mode="replace",
        keyframe_blend=0.5,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert full_rep_info["occluded_fraction"] == 0.0
    assert full_rep_info["keyframe_angles_deg"] == [0.0, 90.0, 180.0]

    _, full_blend1_info = texture.bake_shadow_sdf(
        hemi,
        width=w,
        height=h,
        angles=[0.0, 90.0, 180.0],
        occluders=[wall],
        keyframe_masks=[all_lit, kf_img, all_shadow],
        keyframe_angles=[0.0, 90.0, 180.0],
        keyframe_mode="blend",
        keyframe_blend=1.0,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert full_blend1_info["occluded_fraction"] == 0.0

    # Blend mode with keyframe_blend=0.5 places zero crossing midway (~col 20).
    blend_img, blend_info = texture.bake_shadow_sdf(
        hemi,
        width=w,
        height=h,
        angles=[0.0, 90.0, 180.0],
        keyframe_masks=[kf_img],
        keyframe_angles=[90.0],
        keyframe_mode="blend",
        keyframe_blend=0.5,
        smooth_sigma_px=0.0,
        mirror_u=False,
        bleed_px=0,
    )
    assert blend_info["keyframe_angles_deg"] == [90.0]
    assert float(blend_img.pixels[8, 17]) < 0.5
    assert float(blend_img.pixels[8, 22]) > 0.5
    assert float(np.max(np.abs(blend_img.pixels - rep_img.pixels))) > 0.05


def test_bake_shadow_sdf_mirror_u_stacked_u_bleed_and_dtypes() -> None:
    # Asymmetric hemisphere produces nonzero raw symmetry error but exact 0.0 post-enforcement symmetry_max_error.
    asym = _hemisphere(nu=32, nv=16, asymmetric_tilt=0.35)
    sym_img, sym_rep = texture.bake_shadow_sdf(
        asym,
        width=32,
        height=16,
        angle_steps=9,
        mirror_u=True,
        smooth_sigma_px=1.0,
        bleed_px=0,
    )
    assert sym_rep["mirror_u"] is True
    assert sym_rep["raw_symmetry_max_error"] > 0.02
    assert sym_rep["symmetry_max_error"] == 0.0

    # Reflect the asymmetric mesh across X=0 and mirror UV u -> 1 - u: mirror_u=True output must match.
    reflected_pos = np.asarray(asym.point["position"], dtype=np.float32).copy()
    reflected_pos[:, 0] *= -1.0
    reflected_nrm = np.asarray(asym.corner["shading_normal"], dtype=np.float32).copy()
    reflected_nrm[:, 0] *= -1.0
    reflected_uv = np.asarray(asym.corner["uv"], dtype=np.float32).copy()
    reflected_uv[:, 0] = 1.0 - reflected_uv[:, 0]
    reflected = asym.replace(
        point={"position": reflected_pos},
        corner={"uv": reflected_uv, "shading_normal": reflected_nrm},
    )
    sym_ref_img, _ = texture.bake_shadow_sdf(
        reflected,
        width=32,
        height=16,
        angle_steps=9,
        mirror_u=True,
        smooth_sigma_px=1.0,
        bleed_px=0,
    )
    np.testing.assert_allclose(sym_img.pixels, sym_ref_img.pixels, atol=1e-5)

    # Stacked +1.0 U island with inverted (-Z) normal must NOT corrupt the primary [0.25, 0.75]^2 island.
    pts = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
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
    nrms = [[0.0, 0.0, 1.0]] * 4 + [[0.0, 0.0, -1.0]] * 4
    stacked = Geometry.polygons(pts, [[0, 1, 2, 3], [4, 5, 6, 7]], 4).replace(
        corner={
            "uv": np.asarray(uvs, dtype=np.float32),
            "shading_normal": np.asarray(nrms, dtype=np.float32),
        }
    )
    bled_u16, bled_rep = texture.bake_shadow_sdf(
        stacked,
        width=16,
        height=16,
        angle_steps=10,
        bleed_px=4,
        mirror_u=True,
        dtype="uint16",
    )
    assert bled_u16.pixels.dtype == np.dtype(np.uint16)
    assert bled_rep["baked_texels"] == 64
    assert bled_rep["coverage_ratio"] == pytest.approx(0.25)
    # Primary island facing +Z transitions at 90 deg -> exact 0.5, NOT corrupted to 0.0 by the -Z stacked copy.
    assert float(bled_u16.pixels[8, 8]) / 65535.0 == pytest.approx(0.5, abs=1e-3)
    # Bleed dilates into exterior gutter (row 2, col 8).
    assert float(bled_u16.pixels[2, 8]) / 65535.0 == pytest.approx(float(bled_u16.pixels[4, 8]) / 65535.0, abs=1e-4)

    # uint8 and stitch_seams=True smoke check.
    stitched_u8, _ = texture.bake_shadow_sdf(
        stacked,
        width=16,
        height=16,
        angle_steps=5,
        bleed_px=4,
        stitch_seams=True,
        dtype="uint8",
    )
    assert stitched_u8.pixels.dtype == np.dtype(np.uint8)
    assert int(stitched_u8.pixels[2, 8]) == pytest.approx(int(stitched_u8.pixels[4, 8]), abs=2)

    # Single-sided UV island (u in [0.1, 0.4] on 64x32): mirror_u=True must report primary coverage (640 / 0.3125),
    # matching mirror_u=False, and report raw_symmetry_max_error as None (zero overlapping mirrored primary pairs).
    single_sided = _flat_quad(uv_bounds=(0.1, 0.0, 0.4, 1.0))
    _, rep_no_mirror = texture.bake_shadow_sdf(
        single_sided, width=64, height=32, angles=[0.0, 90.0, 180.0], mirror_u=False, bleed_px=0
    )
    _, rep_mirror = texture.bake_shadow_sdf(
        single_sided, width=64, height=32, angles=[0.0, 90.0, 180.0], mirror_u=True, bleed_px=0
    )
    assert rep_no_mirror["baked_texels"] == 640
    assert rep_mirror["baked_texels"] == 640
    assert rep_no_mirror["coverage_ratio"] == pytest.approx(0.3125)
    assert rep_mirror["coverage_ratio"] == pytest.approx(0.3125)
    assert rep_mirror["raw_symmetry_max_error"] is None

    # Bidirectional occlusion and non-monotonicity accounting under mirror_u=True includes neg_sweep (-right).
    # A floating blocker at x = -1.2, z in [0.25, 0.8] lies strictly outside the quad (x in [-1, 1]) on -X,
    # so pos_sweep (+right) misses it while neg_sweep (-right) hits at mid-angles and clears at grazing angles.
    quad = _flat_quad()
    neg_side_bar = Geometry.polygons(
        [[-1.2, -1.0, 0.25], [-1.2, 1.0, 0.25], [-1.2, 1.0, 0.8], [-1.2, -1.0, 0.8]],
        [0, 1, 2, 3],
        4,
    )
    _, rep_pos_only = texture.bake_shadow_sdf(
        quad,
        width=16,
        height=8,
        angle_steps=19,
        occluders=[neg_side_bar],
        mirror_u=False,
        smooth_sigma_px=0.0,
        bleed_px=0,
    )
    _, rep_bidir = texture.bake_shadow_sdf(
        quad,
        width=16,
        height=8,
        angle_steps=19,
        occluders=[neg_side_bar],
        mirror_u=True,
        smooth_sigma_px=0.0,
        bleed_px=0,
    )
    assert rep_pos_only["occluded_fraction"] == 0.0
    assert rep_pos_only["non_monotonic_pixels"] == 0
    assert rep_bidir["occluded_fraction"] > 0.0
    assert rep_bidir["non_monotonic_pixels"] > 0


def test_bake_shadow_sdf_dag_keyframes_and_disk_cache_equivalence(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    hemi_asset = lib.add(
        "hemi", _hemisphere(nu=24, nv=12), kind="geometry", source="unit-test", license="MIT", author="test"
    )
    kf0 = Image(np.ones((16, 16), dtype=np.float32), "linear")
    kf90_arr = np.zeros((16, 16), dtype=np.float32)
    kf90_arr[:, 10:] = 1.0
    kf90 = Image(kf90_arr, "linear")
    kf180 = Image(np.zeros((16, 16), dtype=np.float32), "linear")
    m0_asset = lib.add("mask0", kf0, kind="image", source="unit-test", license="MIT", author="test")
    m90_asset = lib.add("mask90", kf90, kind="image", source="unit-test", license="MIT", author="test")
    m180_asset = lib.add("mask180", kf180, kind="image", source="unit-test", license="MIT", author="test")
    cache_dir = tmp_path / "disk_cache_kf"

    def _build(*, cache: DiskCache | bool) -> kata.Character:
        base = (
            kata.Character(lib, store=Store(cache=cache))
            if isinstance(cache, DiskCache)
            else kata.Character(lib, cache=cache)
        )
        return (
            base.apply(source.load, "mesh", id="load_mesh", value=hemi_asset)
            .apply(source.load, "mask/0", id="load_m0", value=m0_asset)
            .apply(source.load, "mask/90", id="load_m90", value=m90_asset)
            .apply(source.load, "mask/180", id="load_m180", value=m180_asset)
            .apply(
                texture.bake_shadow_sdf,
                "image/sdf",
                id="bake_sdf_kf",
                geometry="mesh",
                width=16,
                height=16,
                angles=[0.0, 90.0, 180.0],
                keyframe_masks=["mask/0", "mask/90", "mask/180"],
                keyframe_angles=[0.0, 90.0, 180.0],
                keyframe_mode="blend",
                keyframe_blend=0.5,
                smooth_sigma_px=1.0,
                mirror_u=True,
                bleed_px=2,
                dtype="float32",
            )
        )

    cold = _build(cache=DiskCache(cache_dir, min_write_seconds=0.0))
    _ = cold["image/sdf"]

    warm = _build(cache=DiskCache(cache_dir, min_write_seconds=0.0))
    uncached = _build(cache=False)

    assert warm.reports["bake_sdf_kf"] == uncached.reports["bake_sdf_kf"] == cold.reports["bake_sdf_kf"]
    assert warm.reports["bake_sdf_kf"]["keyframe_angles_deg"] == [0.0, 90.0, 180.0]
    warm_img, uncached_img = warm["image/sdf"], uncached["image/sdf"]
    assert isinstance(warm_img, Image)
    assert isinstance(uncached_img, Image)
    np.testing.assert_array_equal(warm_img.pixels, uncached_img.pixels)
    bake_fp = warm._evaluation.fingerprint("bake_sdf_kf")  # noqa: SLF001
    assert bake_fp not in warm.store.computed


def test_bake_shadow_sdf_disk_cache_warm_vs_uncached_equivalence(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    hemi_asset = lib.add(
        "hemi", _hemisphere(nu=24, nv=12), kind="geometry", source="unit-test", license="MIT", author="test"
    )
    cache_dir = tmp_path / "disk_cache"

    def _build(*, cache: DiskCache | bool) -> kata.Character:
        base = (
            kata.Character(lib, store=Store(cache=cache))
            if isinstance(cache, DiskCache)
            else kata.Character(lib, cache=cache)
        )
        return base.apply(source.load, "mesh", id="load_mesh", value=hemi_asset).apply(
            texture.bake_shadow_sdf,
            "image/sdf",
            id="bake_sdf",
            geometry="mesh",
            width=16,
            height=16,
            angle_steps=7,
            smooth_sigma_px=1.0,
            mirror_u=True,
            bleed_px=2,
            dtype="float32",
        )

    cold = _build(cache=DiskCache(cache_dir, min_write_seconds=0.0))
    _ = cold["image/sdf"]

    warm = _build(cache=DiskCache(cache_dir, min_write_seconds=0.0))
    uncached = _build(cache=False)

    assert warm.reports["bake_sdf"] == uncached.reports["bake_sdf"] == cold.reports["bake_sdf"]
    assert "elapsed_ms" not in warm.reports["bake_sdf"]
    warm_img, uncached_img = warm["image/sdf"], uncached["image/sdf"]
    assert isinstance(warm_img, Image)
    assert isinstance(uncached_img, Image)
    np.testing.assert_array_equal(warm_img.pixels, uncached_img.pixels)
    bake_fp = warm._evaluation.fingerprint("bake_sdf")  # noqa: SLF001
    assert bake_fp not in warm.store.computed


@pytest.mark.gpu
def test_bake_shadow_sdf_end_to_end_hybrid_gpu_shading_parity() -> None:
    # Sculpted curved mask with a symmetric central ridge and mirror-symmetric UV about u = 0.5.
    mask_mesh = _hemisphere(nu=48, nv=32, ridge_height=0.22).replace(
        whole={"materials": ["material/mask"]},
        face={"material": np.zeros(48 * 32, dtype=np.int32)},
    )
    sdf_img, sdf_report = texture.bake_shadow_sdf(
        mask_mesh,
        width=128,
        height=128,
        angle_steps=19,
        self_shadow=True,
        smooth_sigma_px=1.5,
        mirror_u=True,
        bleed_px=8,
        dtype="uint16",
    )
    assert sdf_report["symmetry_max_error"] == 0.0
    assert sdf_report["baked_texels"] == 128 * 128

    mat = shading.material_set(
        open_pbr={"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
        kata_toon={
            "shade_color": [0.0, 0.0, 1.0],
            "gi_equalization": 0.0,
            "shadow_threshold": {"image": "image/sdf"},
            "shadow_transition": {"width": 0.015, "grazing_width": 0.025},
            "reference_frame": "mask",
        },
    )
    cam = {"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 2.2}
    world_frame = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _render_azimuth(deg: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        rad = math.radians(deg)
        direction = [math.sin(rad), 0.0, math.cos(rad)]
        lighting = {
            "lights": [
                {"frame": "mask", "direction": direction, "color": [1.0, 1.0, 1.0], "intensity": 1.0},
            ],
            "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
            "time": 0.0,
            "seed": 0,
        }
        pic = kata.render(
            {"mask": mask_mesh, "material/mask": mat, "image/sdf": sdf_img},
            cam,
            look={"shader": "hybrid", "lighting": lighting, "frames": {"mask": world_frame}, "msaa": False},
            size=(96, 96),
        )
        fg = np.asarray(pic.images["mask"].pixels, dtype=bool)
        rgb = np.asarray(pic.images["color"].pixels[..., :3], dtype=np.float32) / 255.0
        return rgb, fg

    # 1. Monotonic shadow coverage growth from 0 deg (front lit) -> 45 -> 90 -> 135 -> 180 deg (back shadowed).
    shadow_fractions: list[float] = []
    renders: dict[float, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}
    for deg in (0.0, 45.0, 90.0, 135.0, 180.0):
        rgb, fg = _render_azimuth(deg)
        renders[deg] = (rgb, fg)
        shadowed = (rgb[..., 2] > rgb[..., 0]) & fg
        shadow_fractions.append(float(shadowed.sum()) / float(fg.sum()))

    assert shadow_fractions[0] < 0.05
    assert shadow_fractions[-1] > 0.95
    for idx in range(1, len(shadow_fractions)):
        assert shadow_fractions[idx] > shadow_fractions[idx - 1] + 0.1, shadow_fractions

    # 2. Exact left/right mirror symmetry between +45 deg and -45 deg renders.
    rgb_pos45, fg_pos45 = renders[45.0]
    rgb_neg45, fg_neg45 = _render_azimuth(-45.0)
    both_fg = fg_pos45 & fg_neg45[:, ::-1]
    assert int(both_fg.sum()) > 1000
    mirror_diff = np.abs(rgb_pos45 - rgb_neg45[:, ::-1])[both_fg]
    assert float(mirror_diff.mean()) < 0.015

    # 3. Smooth outer terminator progression across vertical scanlines at 45 deg (zero jagged staircase jumps).
    rgb_45, fg_45 = renders[45.0]
    lit_signal = rgb_45[..., 0] - rgb_45[..., 2]
    crossings: list[float] = []
    for row in range(22, 74):
        cols = np.flatnonzero(fg_45[row])
        if len(cols) < 20:
            continue
        row_sig = lit_signal[row, cols]
        sign_changes = np.flatnonzero((row_sig[:-1] < 0.0) & (row_sig[1:] >= 0.0))
        if len(sign_changes) >= 1:
            k = int(sign_changes[0])
            frac = float(-row_sig[k] / max(row_sig[k + 1] - row_sig[k], 1e-6))
            crossings.append(float(cols[k]) + frac)
    assert len(crossings) >= 40
    max_step_px = float(np.max(np.abs(np.diff(crossings))))
    assert max_step_px < 2.0, f"jagged terminator jump of {max_step_px:.2f} px across adjacent rows"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"width": True},
        {"height": -8},
        {"height": False},
        {"angle_steps": 1},
        {"angle_steps": True},
        {"angles": [0.0]},
        {"angles": [90.0, 90.0]},
        {"angles": [100.0, 50.0]},
        {"angles": [-1.0, 90.0]},
        {"angles": [0.0, 181.0]},
        {"angles": [0.0, math.nan]},
        {"angles": [0.0, True]},
        {"elevation_deg": 90.0},
        {"elevation_deg": -90.0},
        {"elevation_deg": math.nan},
        {"elevation_deg": True},
        {"reference_frame": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]},
        {"reference_frame": [[1, 0, 0], [1, 0, 0], [0, 0, 1]]},
        {"reference_frame": [[1, 0, 0], [0.6, 0.8, 0], [0, 0, 1]]},
        {"reference_frame": [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        {"reference_frame": {"right": [1, 0, 0], "up": [0, 1, 0]}},
        {"reference_frame": {"right": [True, 0, 0], "up": [0, 1, 0], "forward": [0, 0, 1]}},
        {"normal_source": "tangent"},
        {"self_shadow": 1},
        {"shadow_bias_m": -1e-3},
        {"shadow_bias_m": math.inf},
        {"shadow_bias_m": True},
        {"bias": math.nan},
        {"bias": False},
        {"region_bias": {"nonexistent_region": 0.1}},
        {"region_bias": {"left_patch": True}},
        {"keyframe_mode": "add"},
        {"keyframe_blend": -0.1},
        {"keyframe_blend": 1.5},
        {"keyframe_blend": True},
        {"keyframe_cutoff": -0.1},
        {"keyframe_cutoff": 1.1},
        {"smooth_sigma_px": -1.0},
        {"smooth_sigma_px": math.nan},
        {"smooth_sigma_px": True},
        {"monotonic": "average"},
        {"mirror_u": 1},
        {"bleed_px": -1},
        {"bleed_px": True},
        {"stitch_seams": 1},
        {"dtype": "int32"},
        {"uv": "uv_missing"},
    ],
)
def test_bake_shadow_sdf_rejects_invalid_scalar_and_frame_inputs(kwargs: dict[str, object]) -> None:
    geom = _split_two_region_quad()
    with pytest.raises((ValueError, TypeError)):
        texture.bake_shadow_sdf(geom, width=8, height=8, **kwargs)


def test_bake_shadow_sdf_rejects_non_finite_geometry_and_bad_keyframes() -> None:
    quad = _flat_quad()

    # Non-Geometry input must raise TypeError cleanly (not AttributeError).
    bad_geom: Any = "not_a_geometry"
    with pytest.raises(TypeError, match="Geometry"):
        texture.bake_shadow_sdf(bad_geom, width=4, height=4, angle_steps=3)

    # Non-finite position, UV, and normal.
    bad_pos = np.asarray(quad.point["position"], dtype=np.float32).copy()
    bad_pos[0, 0] = math.nan
    with pytest.raises(ValueError, match="finite"):
        texture.bake_shadow_sdf(quad.replace(point={"position": bad_pos}), width=4, height=4, angle_steps=3)

    bad_uv = np.asarray(quad.corner["uv"], dtype=np.float32).copy()
    bad_uv[0, 1] = math.inf
    with pytest.raises(ValueError, match="finite"):
        texture.bake_shadow_sdf(quad.replace(corner={"uv": bad_uv}), width=4, height=4, angle_steps=3)

    bad_nrm = np.asarray(quad.corner["shading_normal"], dtype=np.float32).copy()
    bad_nrm[0, 2] = -math.inf
    with pytest.raises(ValueError, match="finite"):
        texture.bake_shadow_sdf(quad.replace(corner={"shading_normal": bad_nrm}), width=4, height=4, angle_steps=3)

    # Bad keyframe shapes, non-finite pixels, missing/mismatched angles, out-of-range/duplicate angle, bad type.
    wrong_size = Image(np.ones((4, 8), dtype=np.float32), "linear")
    with pytest.raises(ValueError, match="shape"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_masks=[wrong_size], keyframe_angles=[90.0])

    nan_kf = Image(np.full((4, 4), math.nan, dtype=np.float32), "linear")
    with pytest.raises(ValueError, match="finite"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_masks=[nan_kf], keyframe_angles=[90.0])

    ok_kf = Image(np.ones((4, 4), dtype=np.float32), "linear")
    with pytest.raises(ValueError, match="keyframe_angles is required"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_masks=[ok_kf])

    with pytest.raises(ValueError, match="must match"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_masks=[ok_kf], keyframe_angles=[45.0, 90.0])

    with pytest.raises(ValueError, match="keyframe_masks is empty"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_angles=[90.0])

    with pytest.raises(ValueError, match="180"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_masks=[ok_kf], keyframe_angles=[200.0])

    with pytest.raises(ValueError, match="duplicate"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_masks=[ok_kf, ok_kf], keyframe_angles=[90.0, 90.0])

    bad_kf: Any = [np.ones((4, 4))]
    with pytest.raises(TypeError, match="Image"):
        texture.bake_shadow_sdf(quad, width=4, height=4, keyframe_masks=bad_kf, keyframe_angles=[90.0])
