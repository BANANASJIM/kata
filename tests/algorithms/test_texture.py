"""Tests for procedural texture algorithms (`kata.algorithms.texture`) and end-to-end rendering."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import shading, source, texture
from kata.core.value import Geometry, Image
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


def _two_quad_mesh() -> Geometry:
    positions = np.array(
        [
            [-1.0, -0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.5, 0.0],
            [-1.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [1.0, -0.5, 0.0],
            [1.0, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    uv = np.array(
        [
            [0.0, 1.0],
            [0.4, 1.0],
            [0.4, 0.0],
            [0.0, 0.0],
            [0.6, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.6, 0.0],
        ],
        dtype=np.float32,
    )
    return Geometry.polygons(positions, [[0, 1, 2, 3], [4, 5, 6, 7]], 4).replace(
        corner={"uv": uv},
        face={"region/left": [True, False], "region/right": [False, True]},
    )


def _unit_quad() -> Geometry:
    positions = np.array(
        [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
        dtype=np.float32,
    )
    uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    return Geometry.polygons(positions, [[0, 1, 2, 3]], 4).replace(corner={"uv": uv})


def test_image_solid_colorspaces_shapes_and_validation() -> None:
    rgb = texture.image_solid(width=6, height=4, color=[1.0, 0.5, 0.0])
    assert rgb.colorspace == "srgb"
    assert rgb.pixels.shape == (4, 6, 3)
    assert rgb.pixels.dtype == np.uint8
    assert rgb.pixels[0, 0].tolist() == [255, 128, 0]

    rgba = texture.image_solid(width=4, height=4, color=[0.2, 0.4, 0.6, 0.5], colorspace="linear")
    assert rgba.colorspace == "linear"
    assert rgba.pixels.shape == (4, 4, 4)
    assert rgba.pixels.dtype == np.float32
    assert rgba.pixels[1, 1].tolist() == pytest.approx([0.2, 0.4, 0.6, 0.5])

    scalar = texture.image_solid(width=4, height=2, color=[0.75], colorspace="linear")
    assert scalar.pixels.shape == (2, 4)
    assert scalar.pixels.dtype == np.float32
    assert float(scalar.pixels[0, 0]) == pytest.approx(0.75)

    with pytest.raises(ValueError, match=r"width.*integer >= 1, got 0"):
        texture.image_solid(width=0, height=4, color=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="colorspace"):
        texture.image_solid(width=4, height=4, color=[1.0, 0.0, 0.0], colorspace="hsv")
    with pytest.raises(ValueError, match="components"):
        texture.image_solid(width=4, height=4, color=[1.0, 0.0])


def test_image_from_svg_crisp_transparency_linear_and_determinism() -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8">'
        '<rect x="0" y="0" width="4" height="8" fill="#ff0000"/>'
        '<rect x="4" y="0" width="4" height="4" fill="#0000ff" fill-opacity="0.5"/>'
        "</svg>"
    )
    first = texture.image_from_svg(svg=svg, width=16, height=16)
    second = texture.image_from_svg(svg=svg, width=16, height=16)
    assert first.colorspace == "srgb"
    assert first.pixels.shape == (16, 16, 4)
    assert first.pixels.dtype == np.uint8
    np.testing.assert_array_equal(first.pixels, second.pixels)

    # Left half is opaque pure red; bottom-right quadrant is fully transparent.
    assert first.pixels[8, 2].tolist() == [255, 0, 0, 255]
    assert first.pixels[12, 12].tolist() == [0, 0, 0, 0]
    # Top-right quadrant unpremultiplies back to straight pure blue at ~50% alpha.
    semi = first.pixels[2, 12]
    assert semi[0] == 0
    assert semi[1] == 0
    assert semi[2] >= 253
    assert abs(int(semi[3]) - 128) <= 1

    # Solid background composites cleanly under transparent pixels.
    with_bg = texture.image_from_svg(svg=svg, width=16, height=16, background=[0.0, 1.0, 0.0, 1.0])
    assert with_bg.pixels[12, 12].tolist() == [0, 255, 0, 255]
    assert with_bg.pixels[8, 2].tolist() == [255, 0, 0, 255]

    # Linear colorspace decodes sRGB ~0.5 to ~0.214 linear float32 while keeping alpha linear.
    mid_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 4 4"><rect width="4" height="4" fill="#808080"/></svg>'
    )
    linear_img = texture.image_from_svg(svg=mid_svg, width=4, height=4, colorspace="linear")
    assert linear_img.colorspace == "linear"
    assert linear_img.pixels.dtype == np.float32
    assert float(linear_img.pixels[0, 0, 0]) == pytest.approx(0.21586, abs=0.01)
    assert float(linear_img.pixels[0, 0, 3]) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="svg parse error"):
        texture.image_from_svg(svg="<broken", width=4, height=4)


def test_image_noise_determinism_kinds_octaves_and_validation() -> None:
    for kind in ("simplex", "perlin", "cellular", "value"):
        img = texture.image_noise(width=24, height=16, kind=kind, seed=11, frequency=4.0)
        assert img.colorspace == "linear"
        assert img.pixels.shape == (16, 24)
        assert img.pixels.dtype == np.float32
        assert bool(np.all(np.isfinite(img.pixels)))
        assert float(img.pixels.min()) >= 0.0
        assert float(img.pixels.max()) <= 1.0
        assert float(img.pixels.max() - img.pixels.min()) > 0.05

    a = texture.image_noise(width=16, height=16, kind="simplex", seed=5)
    b = texture.image_noise(width=16, height=16, kind="simplex", seed=5)
    c = texture.image_noise(width=16, height=16, kind="simplex", seed=6)
    fbm = texture.image_noise(width=16, height=16, kind="simplex", seed=5, octaves=4, lacunarity=2.1, gain=0.45)
    shifted = texture.image_noise(width=16, height=16, kind="simplex", seed=5, scale=(2.0, 2.0), offset=(0.3, 0.7))
    np.testing.assert_array_equal(a.pixels, b.pixels)
    assert not np.array_equal(a.pixels, c.pixels)
    assert not np.array_equal(a.pixels, fbm.pixels)
    assert not np.array_equal(a.pixels, shifted.pixels)

    with pytest.raises(ValueError, match=r"'kind'.*one of .*got 'unknown'"):
        texture.image_noise(width=8, height=8, kind="unknown")
    with pytest.raises(ValueError, match="octaves"):
        texture.image_noise(width=8, height=8, octaves=0)


def test_image_composite_modes_mask_and_colorspace_roundtrip() -> None:
    # Linear-light sRGB compositing: 50% white over black produces 0.5 linear -> ~188 sRGB (not 128).
    black = texture.image_solid(width=4, height=4, color=[0.0, 0.0, 0.0], colorspace="srgb")
    white_half = texture.image_solid(width=4, height=4, color=[1.0, 1.0, 1.0, 0.5], colorspace="srgb")
    over_srgb = texture.image_composite(black, white_half, mode="over")
    assert over_srgb.colorspace == "srgb"
    assert over_srgb.pixels.dtype == np.uint8
    assert over_srgb.pixels.shape == (4, 4, 3)
    assert abs(int(over_srgb.pixels[0, 0, 0]) - 188) <= 2

    # Same composite in linear space yields exact 0.5.
    black_lin = texture.image_solid(width=4, height=4, color=[0.0, 0.0, 0.0], colorspace="linear")
    white_lin = texture.image_solid(width=4, height=4, color=[1.0, 1.0, 1.0, 0.5], colorspace="linear")
    over_lin = texture.image_composite(black_lin, white_lin, mode="over")
    assert over_lin.colorspace == "linear"
    assert over_lin.pixels[0, 0].tolist() == pytest.approx([0.5, 0.5, 0.5], abs=1e-5)

    # Blend modes in linear space: multiply, screen, add, overlay.
    base = texture.image_solid(width=4, height=4, color=[0.6, 0.4, 0.2], colorspace="linear")
    top = texture.image_solid(width=4, height=4, color=[0.5, 0.5, 0.5], colorspace="linear")
    multiplied = texture.image_composite(base, top, mode="multiply")
    assert multiplied.pixels[0, 0].tolist() == pytest.approx([0.3, 0.2, 0.1], abs=1e-5)

    screened = texture.image_composite(base, top, mode="screen")
    assert screened.pixels[0, 0].tolist() == pytest.approx([0.8, 0.7, 0.6], abs=1e-5)

    added = texture.image_composite(base, top, mode="add", opacity=0.5)
    assert added.pixels[0, 0].tolist() == pytest.approx([0.85, 0.65, 0.45], abs=1e-5)

    contrast = texture.image_solid(width=4, height=4, color=[0.8, 0.2, 0.5], colorspace="linear")
    overlaid = texture.image_composite(base, contrast, mode="overlay")
    assert overlaid.pixels[0, 0].tolist() == pytest.approx([0.84, 0.16, 0.2], abs=1e-5)

    # Single-channel spatial mask restricts the overlay cleanly.
    mask_arr = np.zeros((4, 4), dtype=np.uint8)
    mask_arr[:, :2] = 255
    red = texture.image_solid(width=4, height=4, color=[1.0, 0.0, 0.0], colorspace="srgb")
    masked = texture.image_composite(black, red, mode="over", mask=Image(mask_arr, "linear"))
    assert masked.pixels[0, 0].tolist() == [255, 0, 0]
    assert masked.pixels[0, 3].tolist() == [0, 0, 0]

    # Mixed colorspace: linear overlay onto sRGB base returns sRGB.
    mixed = texture.image_composite(black, white_lin, mode="over")
    assert mixed.colorspace == "srgb"
    assert abs(int(mixed.pixels[0, 0, 0]) - 188) <= 2

    # Single-channel (H, W) and (H, W, 1) pairs preserve base dimensionality.
    scalar_2d = Image(np.full((4, 4), 0.25, dtype=np.float32), "linear")
    scalar_3d = Image(np.full((4, 4, 1), 0.5, dtype=np.float32), "linear")
    comp_3d = texture.image_composite(scalar_3d, scalar_2d, mode="add")
    assert comp_3d.pixels.shape == (4, 4, 1)
    assert float(comp_3d.pixels[0, 0, 0]) == pytest.approx(0.75, abs=1e-5)
    comp_2d = texture.image_composite(scalar_2d, scalar_3d, mode="add")
    assert comp_2d.pixels.shape == (4, 4)
    assert float(comp_2d.pixels[0, 0]) == pytest.approx(0.75, abs=1e-5)

    with pytest.raises(ValueError, match=r"'mode'.*one of .*got 'divide'"):
        texture.image_composite(base, top, mode="divide")
    with pytest.raises(ValueError, match="size"):
        texture.image_composite(base, texture.image_solid(width=2, height=2, color=[1.0, 0.0, 0.0]))


def test_image_pack_rgb_rgba_and_colorspaces() -> None:
    ao = texture.image_solid(width=4, height=2, color=[0.9], colorspace="linear")
    rough = texture.image_solid(width=4, height=2, color=[0.4], colorspace="linear")
    metal = texture.image_solid(width=4, height=2, color=[0.1], colorspace="linear")

    orm_rgb = texture.image_pack(r=ao, g=rough, b=metal, default=(1.0, 0.5, 0.0))
    assert orm_rgb.colorspace == "linear"
    assert orm_rgb.pixels.shape == (2, 4, 3)
    assert orm_rgb.pixels.dtype == np.float32
    assert orm_rgb.pixels[0, 0].tolist() == pytest.approx([0.9, 0.4, 0.1], abs=1e-5)

    rgba = texture.image_pack(g=rough)
    assert rgba.pixels.shape == (2, 4, 4)
    assert rgba.pixels[0, 0].tolist() == pytest.approx([0.0, 0.4, 0.0, 1.0], abs=1e-5)

    # Packing linear channels into sRGB encodes RGB and keeps alpha linear.
    half = texture.image_solid(width=4, height=2, color=[0.5], colorspace="linear")
    srgb_packed = texture.image_pack(r=half, a=half, colorspace="srgb")
    assert srgb_packed.colorspace == "srgb"
    assert srgb_packed.pixels.dtype == np.uint8
    assert abs(int(srgb_packed.pixels[0, 0, 0]) - 188) <= 2
    assert abs(int(srgb_packed.pixels[0, 0, 3]) - 128) <= 1

    with pytest.raises(ValueError, match="at least one"):
        texture.image_pack()
    with pytest.raises(ValueError, match="single-channel"):
        texture.image_pack(r=texture.image_solid(width=4, height=2, color=[1.0, 0.0, 0.0]))


def test_uv_mask_full_and_region_on_quad_mesh() -> None:
    mesh = _two_quad_mesh()
    full = texture.uv_mask(mesh, width=20, height=10)
    assert full.colorspace == "linear"
    assert full.pixels.shape == (10, 20)
    assert full.pixels.dtype == np.uint8
    # Left island covers cols 0..8, gap is cols 8..12, right island covers cols 12..20.
    assert bool(np.all(full.pixels[:, :8] == 255))
    assert bool(np.all(full.pixels[:, 8:12] == 0))
    assert bool(np.all(full.pixels[:, 12:] == 255))

    left = texture.uv_mask(mesh, width=20, height=10, region="left")
    assert bool(np.all(left.pixels[:, :8] == 255))
    assert bool(np.all(left.pixels[:, 8:] == 0))

    right = texture.uv_mask(mesh, width=20, height=10, region="region/right")
    assert bool(np.all(right.pixels[:, :12] == 0))
    assert bool(np.all(right.pixels[:, 12:] == 255))

    with pytest.raises(ValueError, match="no region"):
        texture.uv_mask(mesh, width=8, height=8, region="missing")
    with pytest.raises(ValueError, match="no corner UV"):
        texture.uv_mask(mesh, width=8, height=8, uv="uv2")


def test_uv_bleed_hard_two_color_seam_uint8_and_float32() -> None:
    mesh = _two_quad_mesh()

    # Hard 2-color uint8 sRGB texture: left island pure red, right island pure blue, unmasked middle gap black.
    px_u8 = np.zeros((8, 20, 4), dtype=np.uint8)
    px_u8[:, :8] = [255, 0, 0, 255]
    px_u8[:, 12:] = [0, 0, 255, 255]
    bled_u8, rep_u8 = texture.uv_bleed(Image(px_u8, "srgb"), mesh, bleed_px=4)
    assert bled_u8.colorspace == "srgb"
    assert bled_u8.pixels.dtype == np.uint8
    assert bled_u8.pixels.shape == (8, 20, 4)
    assert rep_u8["bleed_px"] == 4
    assert rep_u8["dilated_pixels"] == 32
    assert rep_u8["stitched_pixels"] == 0
    # Columns 8, 9 are strictly closer to left island (col 7); columns 10, 11 to right island (col 12).
    assert bool(np.all(bled_u8.pixels[:, :10] == [255, 0, 0, 255]))
    assert bool(np.all(bled_u8.pixels[:, 10:] == [0, 0, 255, 255]))

    # Radius 1 leaves center gap columns 9, 10 untouched.
    short_u8, _ = texture.uv_bleed(Image(px_u8, "srgb"), mesh, bleed_px=1)
    assert short_u8.pixels[4, 8].tolist() == [255, 0, 0, 255]
    assert short_u8.pixels[4, 9].tolist() == [0, 0, 0, 0]
    assert short_u8.pixels[4, 10].tolist() == [0, 0, 0, 0]
    assert short_u8.pixels[4, 11].tolist() == [0, 0, 255, 255]

    # Float32 linear texture preserves exact values, colorspace and shape.
    px_f32 = np.zeros((8, 20, 3), dtype=np.float32)
    px_f32[:, :8] = [1.0, 0.25, 0.0]
    px_f32[:, 12:] = [0.0, 0.5, 1.0]
    bled_f32, _ = texture.uv_bleed(Image(px_f32, "linear"), mesh, bleed_px=4)
    assert bled_f32.colorspace == "linear"
    assert bled_f32.pixels.dtype == np.float32
    assert bled_f32.pixels.shape == (8, 20, 3)
    np.testing.assert_array_equal(
        bled_f32.pixels[:, 8], np.broadcast_to(np.array([1.0, 0.25, 0.0], dtype=np.float32), (8, 3))
    )
    np.testing.assert_array_equal(
        bled_f32.pixels[:, 11], np.broadcast_to(np.array([0.0, 0.5, 1.0], dtype=np.float32), (8, 3))
    )

    with pytest.raises(ValueError, match=r"bleed_px.*integer >= 0, got -1"):
        texture.uv_bleed(Image(px_u8, "srgb"), mesh, bleed_px=-1)
    with pytest.raises(ValueError, match="unsupported dtype"):
        texture.uv_bleed(Image(px_f32.astype(np.float64), "linear"), mesh, bleed_px=2)

    for bad_val in (np.nan, np.inf, -np.inf):
        bad_px = px_f32.copy()
        bad_px[0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            texture.uv_bleed(Image(bad_px, "linear"), mesh, bleed_px=2)


def test_uv_template_query_wireframe_and_fill() -> None:
    spec = kata.spec("uv_template")
    assert spec["kind"] == "query"

    mesh = _two_quad_mesh()
    template = texture.uv_template(mesh, width=40, height=20, region="left")
    assert template.colorspace == "srgb"
    assert template.pixels.shape == (20, 40, 4)
    assert template.pixels.dtype == np.uint8
    # Uncovered right side stays transparent background.
    assert template.pixels[10, 30].tolist() == [0, 0, 0, 0]
    # Interior of left island shows fill_color (~217 gray, opaque).
    interior = template.pixels[10, 8]
    assert interior[3] == 255
    assert abs(int(interior[0]) - 217) <= 1
    # Top wireframe edge of left island (v=0.0, pixel boundary y=-0.5) blends dark line_color over fill.
    edge_px = template.pixels[0, 8]
    assert edge_px[3] == 255
    assert int(edge_px[0]) < int(interior[0]) - 50


@pytest.mark.gpu
def test_character_procedural_svg_bleed_texture_renders_cleanly(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    panel = lib.add("panel", _unit_quad(), kind="geometry", **toy.ABOUT)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
        '<rect x="0" y="0" width="8" height="16" fill="#ff0000"/>'
        '<rect x="8" y="0" width="8" height="16" fill="#0000ff"/>'
        "</svg>"
    )
    c = (
        kata.Character(lib)
        .apply(source.load, "panel", id="load_panel", value=panel)
        .apply(shading.assign_material, "panel", id="assign_mat", material="material/panel")
        .apply(texture.image_from_svg, "image/svg", id="draw_svg", svg=svg, width=32, height=32)
        .apply(texture.uv_bleed, "image/albedo", id="bleed_albedo", image="image/svg", geometry="panel", bleed_px=4)
        .apply(
            shading.material_set,
            "material/panel",
            id="make_mat",
            open_pbr={"base_color": {"image": "image/albedo"}},
        )
    )
    pic = kata.render(c, [0, 0], look={"shader": "flat"}, size=(32, 32))
    assert not pic.report.value["losses"]
    assert not pic.report.value["missing"]

    # Left half of the quad renders pure red; right half renders pure blue.
    left_px = pic.images["color"].pixels[16, 10]
    right_px = pic.images["color"].pixels[16, 22]
    assert left_px[0] > 240
    assert left_px[2] < 15
    assert right_px[2] > 240
    assert right_px[0] < 15

    # Revising SVG texture only recomputes texture steps, never geometry steps.
    green_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
        '<rect x="0" y="0" width="16" height="16" fill="#00ff00"/>'
        "</svg>"
    )
    revised = c.revise("draw_svg", svg=green_svg)
    assert set(revised.receipt.recomputed) == {"draw_svg", "bleed_albedo"}
    assert revised["panel"] is c["panel"]
    pic_green = kata.render(revised, pic.camera, look={"shader": "flat"}, size=(32, 32))
    center_px = pic_green.images["color"].pixels[16, 16]
    assert center_px[1] > 240
    assert center_px[0] < 15


def test_apply_uv_id_and_topology_matching_preserves_upstream_attributes(tmp_path: Path) -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    corners = np.array([0, 1, 2, 3, 1, 4, 5, 2], dtype=np.uint32)
    base = Geometry.polygons(
        pts,
        corners,
        [4, 4],
        point_ids=[100, 101, 102, 103, 104, 105],
        face_ids=[10, 20],
    ).replace(
        point={
            "skin_joint": np.zeros((6, 2), dtype=np.uint16),
            "skin_weight": np.tile([1.0, 0.0], (6, 1)).astype(np.float32),
            "morph/smile": np.full((6, 3), 0.05, dtype=np.float32),
        },
        corner={"normal": np.tile([0.0, 0.0, 1.0], (8, 1)).astype(np.float32)},
        face={"region/front": np.array([True, False])},
        edge={"point": np.array([[0, 1]], dtype=np.uint32), "crease": np.array([2.5], dtype=np.float32)},
        whole={"joints": ("root",)},
    )

    # Case 1: ID match with reordered faces, cyclically rotated corners, multiple UV sets, and edge seams.
    uv0_reordered = np.array(
        [[0.5, 1.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0], [0.0, 0.0]],
        dtype=np.float32,
    )
    uv1_reordered = uv0_reordered * np.float32(0.5)
    reordered_src = Geometry.polygons(
        pts[::-1],
        # Face 20 (originally [1, 4, 5, 2] -> reversed point rows [4, 1, 0, 3]) rotated by +3: [3, 4, 1, 0]
        # Face 10 (originally [0, 1, 2, 3] -> reversed point rows [5, 4, 3, 2]) rotated by +1: [4, 3, 2, 5]
        [3, 4, 1, 0, 4, 3, 2, 5],
        [4, 4],
        point_ids=[105, 104, 103, 102, 101, 100],
        face_ids=[20, 10],
    ).replace(
        corner={"uv": uv0_reordered, "uv1": uv1_reordered},
        edge={"point": np.array([[4, 3]], dtype=np.uint32), "seam": np.array([True])},
    )
    applied_id, rep_id = texture.apply_uv(base, reordered_src)
    assert rep_id == {"warnings": [], "matched_by": "id", "uv_sets": ["uv", "uv1"], "copied_seams": 1}
    # Face 10 corners [0,1,2,3] -> rotated +1 in source so corner 0 maps to index 7, 1->4, 2->5, 3->6.
    np.testing.assert_allclose(applied_id.corner["uv"][:4], [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]])
    # Face 20 corners [1,4,5,2] -> rotated +3 in source so corner 0 maps to index 1, 1->2, 2->3, 3->0.
    np.testing.assert_allclose(applied_id.corner["uv"][4:], [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]])
    np.testing.assert_allclose(applied_id.corner["uv1"], applied_id.corner["uv"] * 0.5)
    # Upstream attributes preserved bit-for-bit, including crease on [0,1] + new seam on [1,2].
    np.testing.assert_array_equal(applied_id.point["position"], base.point["position"])
    np.testing.assert_array_equal(applied_id.point["id"], base.point["id"])
    np.testing.assert_array_equal(applied_id.face["id"], base.face["id"])
    np.testing.assert_array_equal(applied_id.point["skin_weight"], base.point["skin_weight"])
    np.testing.assert_array_equal(applied_id.point["morph/smile"], base.point["morph/smile"])
    np.testing.assert_array_equal(applied_id.face["region/front"], base.face["region/front"])
    np.testing.assert_array_equal(applied_id.corner["normal"], base.corner["normal"])
    assert len(applied_id.edge["point"]) == 2
    assert float(applied_id.edge["crease"][0]) == pytest.approx(2.5)
    assert bool(applied_id.edge["seam"][1]) is True

    # Case 2: Topology match when external DCC stripped custom point/face IDs + Character recipe step.
    stripped = Geometry.polygons(pts + np.float32(5.0), corners, [4, 4]).replace(
        corner={"uv": np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(8, 2)}
    )
    lib = kata.Library(tmp_path / "lib")
    base_asset = lib.add("base", base, kind="geometry", **toy.ABOUT)
    uv_asset = lib.add("unwrapped", stripped, kind="geometry", **toy.ABOUT)
    c = (
        kata.Character(lib)
        .apply(source.load, "part", id="load_base", value=base_asset)
        .apply(source.load, "uv_ref", id="load_uv", value=uv_asset)
        .apply(texture.apply_uv, "part", id="apply_uv", geometry="part", uv_source="uv_ref")
    )
    out_topo = c["part"]
    assert isinstance(out_topo, Geometry)
    assert c.receipt.reports["apply_uv"]["matched_by"] == "topology"
    np.testing.assert_array_equal(out_topo.point["position"], base.point["position"])
    np.testing.assert_array_equal(out_topo.corner["uv"], stripped.corner["uv"])

    # Case 3: Mismatched topology rejected cleanly.
    bad_tri = Geometry.polygons(pts[:3], [0, 1, 2], 3).replace(corner={"uv": np.zeros((3, 2), dtype=np.float32)})
    with pytest.raises(ValueError, match="face count differs"):
        texture.apply_uv(base, bad_tri)
    with pytest.raises(ValueError, match="no corner UV columns"):
        texture.apply_uv(base, Geometry.polygons(pts, corners, [4, 4]))


def test_bake_attribute_srgb_transfer_encodes_rgb_and_keeps_linear_alpha() -> None:
    quad = _unit_quad().replace(
        point={
            "rgba": np.full((4, 4), 0.5, dtype=np.float32),
            "rgb": np.full((4, 3), 0.5, dtype=np.float32),
        }
    )
    rgba_srgb = texture.bake_attribute(quad, "rgba", width=4, height=4, colorspace="srgb", dtype="uint8")
    assert rgba_srgb.colorspace == "srgb"
    assert rgba_srgb.pixels.dtype == np.uint8
    assert rgba_srgb.pixels[2, 2].tolist() == [188, 188, 188, 128]

    rgb_srgb = texture.bake_attribute(quad, "rgb", width=4, height=4, colorspace="srgb", dtype="uint8")
    assert rgb_srgb.pixels[2, 2].tolist() == [188, 188, 188]

    # Linear colorspace keeps direct linear quantization without sRGB transfer.
    rgba_lin = texture.bake_attribute(quad, "rgba", width=4, height=4, colorspace="linear", dtype="uint8")
    assert rgba_lin.pixels[2, 2].tolist() == [128, 128, 128, 128]


def test_concave_uv_polygon_ear_clipping_invariant_across_cyclic_permutations() -> None:
    # Concave L-shaped 6-gon occupying 3 of 4 quadrants of [0, 1]^2 (excluding top-right [0.5, 1] x [0, 0.5]).
    # On a 4x4 grid, exact coverage is 12 pixels regardless of which corner starts the polygon!
    l_uv = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [0.5, 0.5],
            [1.0, 0.5],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    l_pos = np.column_stack([l_uv[:, 0], 1.0 - l_uv[:, 1], np.zeros(6, dtype=np.float32)])
    vals = np.full(6, 0.75, dtype=np.float32)

    ref_mask: np.ndarray | None = None
    ref_bake: np.ndarray | None = None
    for shift in range(6):
        order = np.roll(np.arange(6, dtype=np.uint32), -shift)
        geom = Geometry.polygons(l_pos, order, 6).replace(
            point={"val": vals},
            corner={"uv": l_uv[order]},
        )
        mask = texture.uv_mask(geom, width=4, height=4)
        baked = texture.bake_attribute(geom, "val", width=4, height=4, bleed_px=0, background=0.0, dtype="float32")
        assert int(np.count_nonzero(mask.pixels)) == 12
        assert int(np.count_nonzero(baked.pixels > 0.5)) == 12
        if ref_mask is None:
            ref_mask = mask.pixels
            ref_bake = baked.pixels
        else:
            np.testing.assert_array_equal(mask.pixels, ref_mask)
            assert ref_bake is not None
            np.testing.assert_allclose(baked.pixels, ref_bake, atol=1e-6)


def test_bake_threshold_map_analytical_sweep_monotonicity_and_bleed() -> None:
    width, height = 64, 16
    angles = [0.0, 45.0, 90.0, 135.0, 180.0]
    splits = [64, 48, 32, 16, 0]
    masks = []
    for s in splits:
        arr = np.zeros((height, width), dtype=np.float32)
        if s > 0:
            arr[:, :s] = 1.0
        masks.append(Image(arr, "linear"))

    baked, report = texture.bake_threshold_map(masks, angles=angles)
    assert baked.colorspace == "linear"
    assert baked.pixels.shape == (height, width)
    assert baked.pixels.dtype == np.float32
    assert report["non_monotonic_pixels"] == 0
    assert report["flip_count"] == 0
    assert report["frame_count"] == len(masks)
    assert report["thresholds"] == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])

    # Interior exactness and strict left-to-right monotonic decrease.
    row = baked.pixels[height // 2]
    xs = np.arange(16, 48, dtype=np.float64)
    np.testing.assert_allclose(row[16:48], (63.5 - xs) / 64.0, atol=1e-5)
    assert np.all(np.diff(row) < 0.0)

    # Non-monotonic input diagnostics + monotonic enforcement.
    # At x=5 (< 16), masks is [1, 1, 1, 1, 0]; setting frame 1 to 0 creates 1 -> 0 -> 1 -> 1 -> 0.
    bad_arrays = [m.pixels.copy() for m in masks]
    bad_arrays[1][0, 5] = 0.0
    bad_masks = [Image(arr, "linear") for arr in bad_arrays]
    first_img, first_rep = texture.bake_threshold_map(bad_masks, thresholds=[0.0, 0.25, 0.5, 0.75, 1.0])
    last_img, last_rep = texture.bake_threshold_map(
        bad_masks, thresholds=[0.0, 0.25, 0.5, 0.75, 1.0], monotonic="last_lit"
    )
    assert first_rep["non_monotonic_pixels"] == 1
    assert first_rep["flip_count"] == 1
    assert first_rep["max_flips_per_pixel"] == 3
    assert last_rep["non_monotonic_pixels"] == 1
    assert float(first_img.pixels[0, 5]) < 0.25
    assert 0.75 < float(last_img.pixels[0, 5]) < 1.0

    # UV island mask restricts diagnostics and supports bleed dilation + uint16 quantization.
    island = np.zeros((height, width), dtype=np.uint8)
    island[4:12, 8:56] = 255
    bled_u16, bled_rep = texture.bake_threshold_map(
        bad_masks,
        mask=Image(island, "linear"),
        bleed_px=4,
        dtype="uint16",
    )
    assert bled_u16.pixels.dtype == np.uint16
    assert bled_rep["non_monotonic_pixels"] == 0  # pixel (0, 5) lies outside the island
    assert bled_u16.pixels[2, 20] == bled_u16.pixels[4, 20]

    # Validation errors.
    with pytest.raises(ValueError, match="at least 2"):
        texture.bake_threshold_map([masks[0]])
    with pytest.raises(ValueError, match="not both"):
        texture.bake_threshold_map(masks, angles=angles, thresholds=[0.0, 0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        texture.bake_threshold_map(masks[:2], angles=[90.0, 90.0])


def test_bake_threshold_map_uv_gutter_isolation() -> None:
    # Exterior 0-valued UV gutters must not warp interior distances along island borders.
    gutter_island = np.zeros((32, 32), dtype=np.uint8)
    gutter_island[8:24, 8:24] = 255
    g0 = gutter_island.astype(np.float32) / 255.0
    g1 = np.zeros((32, 32), dtype=np.float32)
    g1[8:24, 8:16] = 1.0
    g2 = np.zeros((32, 32), dtype=np.float32)
    gutter_img, gutter_rep = texture.bake_threshold_map(
        [Image(g0, "linear"), Image(g1, "linear"), Image(g2, "linear")],
        angles=[0.0, 90.0, 180.0],
        mask=Image(gutter_island, "linear"),
    )
    assert gutter_rep["total_pixels"] == 16 * 16
    assert gutter_rep["non_monotonic_pixels"] == 0
    for y in range(8, 24):
        np.testing.assert_array_equal(gutter_img.pixels[y, 8:24], gutter_img.pixels[16, 8:24])


def test_bake_threshold_map_rejects_nan_masks_float_bleed_and_1d_images() -> None:
    from kata.kernels import native  # noqa: PLC0415

    m0 = Image(np.ones((4, 4), dtype=np.float32), "linear")
    m1 = Image(np.zeros((4, 4), dtype=np.float32), "linear")
    nan_mask = Image(np.full((4, 4), np.nan, dtype=np.float32), "linear")
    with pytest.raises(ValueError, match="non-finite"):
        texture.bake_threshold_map([m0, m1], mask=nan_mask)
    with pytest.raises(ValueError, match="finite"):
        native.bake_threshold_map(np.full((2, 4, 4), np.nan, dtype=np.float32), [0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        native.bake_threshold_map(
            np.stack([m0.pixels, m1.pixels]),
            [0.0, 1.0],
            uv_mask=np.full((4, 4), np.nan, dtype=np.float32),
        )
    with pytest.raises(TypeError, match=r"bleed_px.*integer >= 0"):
        texture.bake_threshold_map([m0, m1], bleed_px=1.5)
    with pytest.raises(TypeError, match=r"bleed_px.*integer >= 0"):
        texture.bake_threshold_map([m0, m1], bleed_px=True)
    bad_1d = Image(np.ones((4,), dtype=np.float32), "linear")
    with pytest.raises(ValueError, match="2D or 3D"):
        texture.bake_threshold_map([bad_1d, bad_1d])


def _panel(columns: int = 20) -> Geometry:
    """A sheet 100 mm wide and 50 mm high whose UVs are its front view, with a state that folds its top half back."""
    x, y = np.linspace(-0.05, 0.05, columns + 1), np.linspace(0, 0.05, 11)
    points = np.array([[a, b, 0.0] for b in y for a in x])
    at = np.arange(len(points)).reshape(11, columns + 1)
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1)
    uv = np.c_[points[:, 0] * 10 + 0.5, 1 - points[:, 1] * 20]
    lift = np.where(points[:, 1:2] > 0.024, [[0.0, 0.01, 0.0]], 0.0)
    g = Geometry.polygons(points, quads, 4).replace(corner={"uv": uv[quads]})
    left = points[quads.reshape(-1, 4)].mean(axis=1)[:, 0] > 0
    side = points[:, :1] > 0
    return g.replace(point={"morph/lift.L": lift * side, "morph/lift.R": lift * ~side}, face={"region/left": left})


def _painted(image: Image, x: float, y: float) -> list[int]:
    """The colour of a picture at a place of the panel in millimetres."""
    height, width = image.pixels.shape[:2]
    row, column = round((1 - y / 50) * height - 0.5), round((x / 100 + 0.5) * width - 0.5)
    return list(image.pixels[row, column].tolist())


def test_paint_goes_where_the_front_view_shows_it() -> None:
    red, white = [255, 0, 0, 255], [255, 255, 255, 255]
    dot = '<circle cx="0.03" cy="0.04" r="0.005" fill="#ff0000"/>'
    sized: dict[str, Any] = {"base": [1, 1, 1], "width": 200, "height": 100}
    image, report = texture.paint(_panel(), svg=dot, **sized)
    assert _painted(image, 30, 40) == _painted(image, 30, 36) == red
    assert _painted(image, 30, 33) == _painted(image, -30, 40) == white
    assert report == {"warnings": [], "landed": pytest.approx(1, abs=0.01)}
    both, _ = texture.paint(_panel(), svg=dot, mirror=True, **sized)
    assert _painted(both, 30, 40) == _painted(both, -30, 40) == red
    # In a state that lifts both sides by a centimetre the same place is another one of the skin.
    lifted, _ = texture.paint(_panel(), svg=dot, state="lift", mirror=True, **sized)
    weighed, _ = texture.paint(_panel(), svg=dot, state={"lift": 1}, mirror=True, **sized)
    np.testing.assert_array_equal(weighed.pixels, lifted.pixels)
    assert _painted(lifted, 30, 30) == _painted(lifted, -30, 30) == red
    assert _painted(lifted, 30, 40) == white
    wide = '<rect x="-0.02" y="0.01" width="0.04" height="0.01" fill="#ff0000"/>'
    kept, report = texture.paint(_panel(), svg=wide, region="left", **sized)
    assert report == {"warnings": [], "landed": pytest.approx(1, abs=0.01)}
    # Not a pixel of what lies beside the region is touched, and the picture goes on past the edge of an island.
    assert (kept.pixels[60:80, 60:100] == 255).all()
    assert (kept.pixels[60:80, 101:139] == red).all()
    assert _painted(kept, 15, 15) == red
    assert _painted(kept, -15, 15) == white
    # Painted on what is there, as large as that is; without anything it is clear around the drawing.
    faint = '<rect x="0.01" y="0.01" width="0.02" height="0.02" fill="#0000ff" fill-opacity="0.5"/>'
    second, _ = texture.paint(_panel(), svg=faint, base=image)
    assert second.pixels.shape == image.pixels.shape
    assert _painted(second, 30, 40) == red
    np.testing.assert_allclose(_painted(second, 15, 15), [188, 188, 255, 255], atol=1)
    np.testing.assert_array_equal(_painted(image, 15, 15), white)
    clear, _ = texture.paint(_panel(), svg=faint, width=200, height=100)
    assert _painted(clear, 30, 40) == [0, 0, 0, 0]
    np.testing.assert_allclose(_painted(clear, 15, 15), [0, 0, 255, 128], atol=1)


def test_paint_keeps_to_what_is_seen_from_the_front() -> None:
    panel = _panel()
    # A second sheet stands in front of the left half, and the right half of that turns away.
    points = np.r_[panel.point["position"], panel.point["position"] * [0.5, 1, 1] + [0.025, 0, 0.02]]
    corners = np.r_[panel.corner["point"], panel.corner["point"] + len(panel.point["id"])]
    uv = np.r_[panel.corner["uv"] * [0.5, 1], panel.corner["uv"] * [0.5, 1] + [0.5, 0]]
    both = Geometry.polygons(points, corners, 4).replace(corner={"uv": uv})
    band = '<rect x="-0.06" y="0.02" width="0.12" height="0.01" fill="#ff0000"/>'
    image, report = texture.paint(both, svg=band, width=400, height=100)
    row = image.pixels[50, :, 3]
    assert (row[4:96] == 255).all()
    assert (row[104:196] == 0).all()
    assert (row[204:396] == 255).all()
    # The band is 120 mm wide over 100 mm of skin.
    assert report["landed"] == pytest.approx(100 / 120, abs=0.02)
    for lean, least, most in ((60, 250, 255), (78, 20, 230), (88, 0, 0)):
        turn = np.radians(lean)
        shown = panel.point["position"] @ np.array([[1, 0, 0], [0, np.cos(turn), -np.sin(turn)], [0, 0, 1]])
        leaning = panel.replace(point={"position": shown})
        if most == 0:
            with pytest.raises(ValueError, match="falls on no surface"):
                texture.paint(
                    leaning, svg='<rect x="-0.06" y="-0.06" width="0.12" height="0.12"/>', width=40, height=40
                )
            continue
        image, _ = texture.paint(
            leaning, svg='<rect x="-0.06" y="-0.06" width="0.12" height="0.12"/>', width=40, height=40
        )
        assert least <= image.pixels[20, 20, 3] <= most


def test_paint_goes_on_past_the_edge_of_an_island_and_faces_as_the_state_does() -> None:
    panel = _panel()
    small = panel.replace(corner={"uv": panel.corner["uv"] * 0.5 + 0.25})
    everywhere = '<rect x="-0.06" y="-0.01" width="0.12" height="0.07"/>'
    image, _ = texture.paint(small, svg=everywhere, width=200, height=200)
    # The island goes from 50 to 150 pixels.
    assert image.pixels[100, 45:155, 3].min() == 255
    assert image.pixels[100, [35, 165], 3].max() == 0
    # Laid down flat at rest, upright in the state it is painted in.
    points = panel.point["position"]
    flat = panel.replace(point={"position": points[:, [0, 2, 1]] * [1, 1, -1], "morph/up": np.zeros_like(points)})
    flat = flat.replace(point={"morph/up": points - flat.point["position"]})
    image, report = texture.paint(flat, svg=everywhere, state="up", width=40, height=40)
    assert image.pixels[..., 3].min() == 255
    assert report["landed"] == pytest.approx(5 / 8.4, abs=0.02)


def test_paint_tells_what_is_wrong_with_what_it_got() -> None:
    dot = '<circle cx="0.03" cy="0.04" r="0.005" fill="#ff0000"/>'
    for given, words in (
        ({"svg": '<circle cx="0.3" cy="0.04" r="0.005"/>'}, r"-0\.05 to 0\.05 horizontally and 0 to 0\.05 vertically"),
        ({"svg": f"<svg>{dot}</svg>"}, "inside an <svg>"),
        ({"svg": dot, "state": {"shut": 1}}, r"no state 'shut'.*'lift'"),
        ({"svg": dot, "region": "nose"}, "nose"),
        ({"svg": dot, "base": texture.image_solid(width=8, height=8, color=[1, 1, 1]), "width": 16}, "8 by 8 pixels"),
    ):
        with pytest.raises(ValueError, match=words):
            texture.paint(_panel(), **given)


def test_paint_tells_how_much_of_a_drawing_landed() -> None:
    wide: dict[str, Any] = {"width": 200, "height": 100}
    beside = '<rect x="0.03" y="0.01" width="0.1" height="0.02"/>'
    _, report = texture.paint(_panel(), svg=beside, **wide)
    assert report["landed"] == pytest.approx(0.2, abs=0.02)
    (warning,) = report["warnings"]
    assert warning.startswith("only 20% of the drawing")
    # Drawing only on the negative side with mirror=True now mirrors cleanly onto both sides.
    right = '<circle cx="-0.03" cy="0.02" r="0.005" fill="#ff0000"/>'
    neg_img, neg_rep = texture.paint(_panel(), svg=right, base=[1, 1, 1], mirror=True, **wide)
    assert neg_rep["landed"] == pytest.approx(1.0, abs=0.02)
    assert neg_rep["warnings"] == []
    assert _painted(neg_img, -30, 20) == _painted(neg_img, 30, 20) == [255, 0, 0, 255]
    with pytest.raises(ValueError, match=r"metres.*millimetres.*scale\(\.001\)"):
        texture.paint(_panel(), svg='<circle cx="30" cy="20" r="5"/>', **wide)
    # Half of it on the opposite side is told of, unless it matches the primary side.
    pair = right + right.replace('cx="-', 'cx="')
    for svg, count in ((right.replace("0.02", "0.04") + right.replace('cx="-', 'cx="'), 1), (pair, 0)):
        _, report = texture.paint(_panel(), svg=svg, mirror=True, **wide)
        assert report["landed"] == pytest.approx(1, abs=0.01)
        assert len([text for text in report.get("warnings", ()) if text.startswith("50% of the drawing")]) == count
    # One over an opening gives a generic error without eye/face jargon.
    panel = _panel()
    middle = panel.point["position"][panel.corner["point"].reshape(-1, 4)].mean(axis=1)
    kept = np.repeat(np.linalg.norm(middle[:, :2] - [0.03, 0.02], axis=1) > 0.012, 4)
    window = Geometry.polygons(panel.point["position"], panel.corner["point"][kept], 4)
    window = window.replace(corner={"uv": panel.corner["uv"][kept]})
    with pytest.raises(ValueError, match=r"falls on no surface visible.*state="):
        texture.paint(window, svg='<circle cx="0.03" cy="0.02" r="0.005"/>', **wide)
    scaled = '<g transform="scale(.001)"><circle cx="30" cy="20" r="5"/></g>'
    one, _ = texture.paint(_panel(), svg=scaled, **wide)
    other, _ = texture.paint(_panel(), svg='<circle cx="0.03" cy="0.02" r="0.005"/>', **wide)
    assert np.abs(one.pixels.astype(int) - other.pixels).max() <= 1


def test_paint_camera_views_and_shifted_mirror() -> None:
    red, white = [255, 0, 0, 255], [255, 255, 255, 255]
    # 1. Back-facing panel (-Z normal): front view fails, back camera=[180, 0] and orbit_camera succeed.
    panel = _panel()
    back_corners = panel.corner["point"].reshape(-1, 4)[:, ::-1].reshape(-1)
    back_uv = panel.corner["uv"].reshape(-1, 4, 2)[:, ::-1, :].reshape(-1, 2)
    back_panel = Geometry.polygons(panel.point["position"], back_corners, 4).replace(corner={"uv": back_uv})
    # In back view ([180, 0]), right = -X, so x = -0.03 maps to horizontal view coordinate u = +0.03.
    spot = '<circle cx="0.03" cy="0.04" r="0.005" fill="#ff0000"/>'
    img_back, rep_back = texture.paint(back_panel, svg=spot, camera=[180, 0], base=[1, 1, 1], width=200, height=100)
    assert rep_back["landed"] == pytest.approx(1.0, abs=0.02)
    assert _painted(img_back, -30, 40) == red
    assert _painted(img_back, 30, 40) == white

    # 2. Perspective orbit_camera from behind matches the same look_at plane coordinates.
    persp_cam = kata.orbit_camera([0.0, 0.025, 0.0], azimuth_deg=180.0, distance_m=0.5, fov_deg=35.0)
    img_persp, rep_persp = texture.paint(back_panel, svg=spot, camera=persp_cam, base=[1, 1, 1], width=200, height=100)
    assert rep_persp["landed"] == pytest.approx(1.0, abs=0.02)
    assert _painted(img_persp, -30, 40) == red
    assert _painted(img_persp, 30, 40) == white

    # 3. Side-facing panel (+X normal): camera=[90, 0] paints on it cleanly.
    pos_x = np.column_stack(
        [np.zeros(len(panel.point["position"])), panel.point["position"][:, 1], -panel.point["position"][:, 0]]
    ).astype(np.float32)
    side_panel = panel.replace(point={"position": pos_x})
    img_side, rep_side = texture.paint(side_panel, svg=spot, camera=[90, 0], base=[1, 1, 1], width=200, height=100)
    assert rep_side["landed"] == pytest.approx(1.0, abs=0.02)
    assert _painted(img_side, 30, 40) == red

    # 4. Mesh shifted far off x=0 (x in [99.95, 100.05]): mirror=True auto-centers around x=100 and mirrors both halves.
    shifted = panel.replace(point={"position": panel.point["position"] + np.array([100.0, 0.0, 0.0], dtype=np.float32)})
    shift_dot = '<circle cx="100.03" cy="0.04" r="0.005" fill="#ff0000"/>'
    img_shift, rep_shift = texture.paint(shifted, svg=shift_dot, mirror=True, base=[1, 1, 1], width=200, height=100)
    assert rep_shift["landed"] == pytest.approx(1.0, abs=0.02)
    assert _painted(img_shift, 30, 40) == _painted(img_shift, -30, 40) == red

    # 5. Explicit mirror_center reflects across that chosen plane.
    img_mc, _ = texture.paint(
        panel,
        svg='<circle cx="0.03" cy="0.04" r="0.005" fill="#ff0000"/>',
        mirror=True,
        mirror_center=0.01,
        base=[1, 1, 1],
        width=200,
        height=100,
    )
    assert _painted(img_mc, 30, 40) == _painted(img_mc, -10, 40) == red
    assert _painted(img_mc, -30, 40) == white

    # 6. Mirrored paint on a lopsided mesh reports both-sides landing share and warns when mirrored side misses.
    lopsided = Geometry.polygons(
        [[-0.01, 0, 0], [0.10, 0, 0], [0.10, 0.05, 0], [-0.01, 0.05, 0]],
        [0, 1, 2, 3],
        4,
    ).replace(corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]})
    _, lop_rep = texture.paint(
        lopsided,
        svg='<circle cx="0.05" cy="0.025" r="0.005" fill="#ff0000"/>',
        mirror=True,
        width=100,
        height=100,
    )
    assert lop_rep["landed"] == pytest.approx(0.5, abs=0.05)
    assert any("mirrored side" in w for w in lop_rep.get("warnings", ()))

    # 7. Passing mirror_center without mirror=True raises ValueError rather than silently ignoring it.
    with pytest.raises(ValueError, match="mirror_center requires mirror=True"):
        texture.paint(panel, svg='<circle cx="0.03" cy="0.04" r="0.005" fill="#ff0000"/>', mirror_center=0.01)


def test_paint_on_sides_that_share_their_uvs() -> None:
    panel = _panel()
    folded = panel.corner["uv"].copy()
    folded[:, 0] = np.abs(folded[:, 0] - 0.5) * 2
    both = panel.replace(corner={"uv": folded})
    dot = '<circle cx="{}" cy="0.02" r="0.005"/>'
    for x in (0.03, -0.03):
        image, report = texture.paint(both, svg=dot.format(x), width=100, height=100)
        assert image.pixels[60, 60, 3] == 255
        assert "share their UVs" in report["warnings"][0]
    _, report = texture.paint(both, svg=dot.format(0.03), mirror=True, width=100, height=100)
    assert report["warnings"] == []


def test_painted_text_and_pictures_stand_upright() -> None:
    text = '<text x="-0.02" y="0.01" font-size="0.03">L</text>'
    image, _ = texture.paint(_panel(), svg=text, width=400, height=200)
    rows, columns = np.nonzero(image.pixels[..., 3] > 128)
    # The foot of an L is at the bottom, on the line it is written on.
    foot = rows > rows.max() - 20
    assert columns[foot].max() > columns[~foot].max() + 10
    assert (1 - rows.max() / 200) * 50 == pytest.approx(10, abs=0.6)
