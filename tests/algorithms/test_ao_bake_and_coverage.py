"""Tests for generic BVH shading.bake_ao, texture.bake_attribute, and surface.coverage_raycast."""

from __future__ import annotations

import numpy as np
import pytest

import kata
from kata.algorithms import shading, surface, texture
from kata.core.value import Geometry, Image


def _quad(z: float, x0: float = 0.0, x1: float = 1.0, y0: float = 0.0, y1: float = 1.0) -> Geometry:
    return Geometry.polygons(
        [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
        [0, 1, 2, 3],
        4,
    ).replace(corner={"uv": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)})


def test_shading_bake_ao_deterministic_self_and_external_occluders() -> None:
    floor = _quad(0.0)
    open_a, rep_a = shading.bake_ao(floor, rays=32, max_distance_m=0.25, seed=7)
    open_b, _ = shading.bake_ao(floor, rays=32, max_distance_m=0.25, seed=7)
    assert "ao" in open_a.point
    assert open_a.point["ao"].dtype == np.float32
    np.testing.assert_array_equal(open_a.point["ao"], open_b.point["ao"])
    np.testing.assert_allclose(open_a.point["ao"], 1.0, atol=1e-6)
    assert rep_a["mean_ao"] == pytest.approx(1.0)
    assert rep_a["occluder_triangles"] == 0

    # Place a wide occluder lid directly above the floor within max_distance_m.
    lid = _quad(0.04, -5.0, 5.0, -5.0, 5.0)
    occluded, rep_occ = shading.bake_ao(floor, occluders=(lid,), rays=32, max_distance_m=0.25, seed=7)
    assert rep_occ["occluder_triangles"] == 2
    assert float(occluded.point["ao"].max()) < 0.1
    assert float(occluded.point["ao"].min()) >= 0.0

    # Lid beyond max_distance_m produces no occlusion.
    far, _ = shading.bake_ao(floor, occluders=[lid], rays=32, max_distance_m=0.01, seed=7)
    np.testing.assert_allclose(far.point["ao"], 1.0, atol=1e-6)

    # Very small max_distance_m scales ray origin bias proportionally instead of overshooting.
    # For an infinite plane at height h = 0.5 * max_distance_m, analytic cosine-weighted AO is (h / R)^2 = 0.25.
    micro_lid = _quad(5e-7, -1.0, 2.0, -1.0, 2.0)
    micro_occ, _ = shading.bake_ao(floor, occluders=[micro_lid], rays=16, max_distance_m=1e-6, seed=7)
    np.testing.assert_allclose(micro_occ.point["ao"], 0.25, atol=0.1)

    with pytest.raises(ValueError, match="rays"):
        shading.bake_ao(floor, rays=0)
    with pytest.raises(ValueError, match="max_distance_m"):
        shading.bake_ao(floor, max_distance_m=0.0)


def test_texture_bake_attribute_ao_outline_width_and_rgb() -> None:
    quad = _quad(0.0).replace(
        point={
            "outline_width": np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32),
            "color": np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 1.0, 1.0],
                    [1.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
        }
    )

    # Bake scalar outline_width into a linear float32 and uint8 Image (VRM outlineWidthMultiplyTexture).
    ow_f32 = texture.bake_attribute(quad, "outline_width", width=8, height=8, dtype="float32")
    assert isinstance(ow_f32, Image)
    assert ow_f32.colorspace == "linear"
    assert ow_f32.pixels.shape == (8, 8)
    for col in range(8):
        expected = (col + 0.5) / 8.0
        np.testing.assert_allclose(ow_f32.pixels[:, col], expected, atol=1e-5)

    ow_u8 = texture.bake_attribute(quad, "outline_width", width=8, height=8, dtype="uint8")
    assert ow_u8.pixels.dtype == np.uint8
    assert int(ow_u8.pixels[0, 0]) < 32
    assert int(ow_u8.pixels[0, 7]) > 220

    # Bake RGB point attribute into sRGB uint8 Image.
    rgb_img = texture.bake_attribute(quad, "color", width=8, height=8, colorspace="srgb", dtype="uint8")
    assert rgb_img.pixels.shape == (8, 8, 3)
    assert rgb_img.colorspace == "srgb"
    assert int(rgb_img.pixels[0, 0, 0]) > 200
    assert int(rgb_img.pixels[0, 7, 1]) > 200

    # Bake shading.bake_ao output directly onto a linear AO map.
    ao_geo, _ = shading.bake_ao(quad, occluders=[_quad(0.02, 0.5, 2.0, -1.0, 2.0)], rays=32, max_distance_m=0.25)
    ao_img = texture.bake_attribute(ao_geo, "ao", width=8, height=8, dtype="float32")
    assert float(ao_img.pixels[:, 0].mean()) > float(ao_img.pixels[:, 7].mean())

    # Verify seam bleed fills unmapped background around a half-UV island.
    half_uv = quad.replace(corner={"uv": np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]], dtype=np.float32)})
    bled = texture.bake_attribute(
        half_uv,
        "outline_width",
        width=8,
        height=8,
        bleed_radius=4,
        background=0.0,
        dtype="float32",
    )
    assert float(bled.pixels[0, 5]) > 0.8

    with pytest.raises(ValueError, match="no point, corner or face attribute"):
        texture.bake_attribute(quad, "missing_attr", width=4, height=4)
    with pytest.raises(TypeError, match=r"background\[0\].*finite real number.*True"):
        texture.bake_attribute(quad, "color", width=4, height=4, background=[True, False, True])


def test_texture_bake_attribute_fills_each_face_with_its_own_value() -> None:
    # A quad on the left half of UV space and a triangle on the lower-left of the right half.
    positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], dtype=np.float32)
    uv = np.array([[0, 0], [0.5, 0], [0.5, 1], [0, 1], [0.5, 0], [1, 0], [0.5, 1]], dtype=np.float32)
    geometry = Geometry(
        point={"id": np.arange(5, dtype=np.uint64), "position": positions},
        corner={"point": np.array([0, 1, 2, 3, 1, 4, 2], dtype=np.uint32), "uv": uv},
        face={
            "id": np.array([10, 20], dtype=np.uint64),
            "size": np.array([4, 3], dtype=np.uint32),
            "region/sdf_front": np.array([True, False]),
            "group": np.array([7, 23], dtype=np.int32),
            "tint": np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32),
        },
    )

    mask = texture.bake_attribute(geometry, "region/sdf_front", width=8, height=8, bleed_radius=0)
    assert mask.pixels.dtype == np.uint8
    assert (mask.pixels[:, :4] == 255).all()
    assert (mask.pixels[:, 4:] == 0).all()

    group = texture.bake_attribute(
        geometry, "group", width=8, height=8, bleed_radius=0, background=-1.0, dtype="float32"
    ).pixels
    assert (group[:, :4] == 7.0).all()
    assert group[0, 4] == 23.0
    assert group[7, 7] == -1.0
    assert set(np.unique(group).tolist()) == {-1.0, 7.0, 23.0}

    tint = texture.bake_attribute(geometry, "tint", level="face", width=8, height=8, dtype="float32").pixels
    np.testing.assert_array_equal(tint[0, 0], geometry.face["tint"][0])
    np.testing.assert_array_equal(tint[0, 4], geometry.face["tint"][1])

    # A corner or point column of the same name wins unless the face level is explicit.
    shadowed = geometry.replace(point={"group": np.zeros(5, dtype=np.int32)})
    auto = texture.bake_attribute(shadowed, "group", width=8, height=8, dtype="float32").pixels
    explicit = texture.bake_attribute(shadowed, "group", level="face", width=8, height=8, dtype="float32").pixels
    assert auto[0, 0] == 0.0
    assert explicit[0, 0] == 7.0
    with pytest.raises(ValueError, match="no face attribute 'missing'"):
        texture.bake_attribute(geometry, "missing", level="face", width=8, height=8)


def test_surface_coverage_raycast_full_partial_region_and_empty() -> None:
    # 3x2 vertex grid on z = 0, normal +Z: x in {0.0, 0.5, 1.0}, y in {0.0, 1.0}.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]], dtype=np.uint32)
    base = Geometry.polygons(pts, tris).replace(
        face={
            "region/left": np.array([True, True, False, False]),
            "region/right": np.array([False, False, True, True]),
        }
    )

    # Full cover -> 0 uncovered.
    full_cover = _quad(0.02, -0.1, 1.1, -0.1, 1.1)
    rep_full = surface.coverage_raycast(base, [full_cover], max_distance_m=0.05)
    empty = rep_full["uncovered"]
    assert empty["vertex"].shape == (0,)
    assert empty["position"].shape == empty["direction"].shape == (0, 3)
    assert rep_full["uncovered_count"] == 0
    assert rep_full["uncovered_ratio"] == 0.0
    assert rep_full["max_gap_pos"] is None

    # Partial cover on x in [-0.1, 0.25] -> only x=0.0 vertices (2 of 6) covered.
    partial_cover = _quad(0.02, -0.1, 0.25, -0.1, 1.1)
    rep_part = surface.coverage_raycast(base, [partial_cover], max_distance_m=0.05)
    assert rep_part["total_count"] == 6
    assert rep_part["covered_count"] == 2
    assert rep_part["uncovered_count"] == 4
    assert rep_part["uncovered_ratio"] == pytest.approx(4.0 / 6.0)
    assert rep_part["max_gap_pos"][0] == pytest.approx(1.0, abs=1e-5)

    # Region filter ("left" has vertices 0, 1, 3, 4 -> 2 covered, 2 uncovered at x=0.5).
    rep_left = surface.coverage_raycast(base, [partial_cover], region="left", max_distance_m=0.05)
    assert rep_left["total_count"] == 4
    assert rep_left["uncovered_count"] == 2
    missed = rep_left["uncovered"]
    assert missed["vertex"].dtype == np.uint32
    assert missed["position"].dtype == missed["direction"].dtype == np.float32
    np.testing.assert_array_equal(missed["vertex"], [1, 4])
    np.testing.assert_array_equal(missed["position"], pts[[1, 4]])
    np.testing.assert_array_equal(missed["direction"], [[0, 0, 1], [0, 0, 1]])
    assert rep_left["uncovered_ratio"] == pytest.approx(0.5)
    assert rep_left["max_gap_pos"][0] == pytest.approx(0.5, abs=1e-5)

    # Exceeding max_distance_m leaves all uncovered.
    rep_far = surface.coverage_raycast(base, [full_cover], max_distance_m=0.01)
    assert rep_far["uncovered_count"] == 6
    assert rep_far["uncovered_ratio"] == pytest.approx(1.0)

    # Verify registered in kata.spec() as query and steps.
    spec = kata.spec()
    assert "bake_ao" in spec["steps"]
    assert "bake_attribute" in spec["steps"]
    assert "coverage_raycast" in spec["queries"]
