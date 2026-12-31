"""GPU and integration tests for `look['backdrop']` and empty-scene rendering."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import kata
from kata.kernels import native
from kata.kernels.camera import CameraPlane
from kata.kernels.color import srgb_to_linear

pytestmark = pytest.mark.gpu

CLAY = {"shader": "clay"}


def _quad(x0: float, x1: float, y0: float, y1: float, z: float = 0.0) -> kata.Geometry:
    pts = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]
    return kata.Geometry.polygons(pts, [0, 1, 2, 3], 4)


def _pattern_image(width: int, height: int) -> kata.Image:
    xs = np.linspace(40, 210, width, dtype=np.uint8)
    ys = np.linspace(30, 190, height, dtype=np.uint8)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = xs[None, :]
    rgb[..., 1] = ys[:, None]
    rgb[..., 2] = 110
    return kata.Image(rgb, "srgb")


def test_empty_scene_backdrop_grid_and_triangulation() -> None:
    img = _pattern_image(160, 120)
    front_cam = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.12)
    side_cam = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=90.0, height_m=0.12)

    front = kata.render({}, front_cam, look={"backdrop": img, "grid": True})
    side = kata.render({}, side_cam, look={"backdrop": img, "grid": True})

    assert front.images["color"].pixels.shape == (120, 160, 4)
    assert np.isfinite(np.asarray(front.camera.value["projection"])).all()
    assert np.all(front.images["id"].pixels[..., 0] == -1)
    assert front.pick(80, 60) is None
    assert front.shown == {}
    assert any("defaulted render size to (160, 120)" in line for line in front.report.value["defaults"])
    # Grid marks were drawn on top of the backdrop, while most pixels keep the backdrop.
    changed = (front.images["color"].pixels[..., :3] != img.pixels).any(axis=-1)
    assert 0.01 < float(changed.mean()) < 0.35

    # Exact 3D triangulation via `points_at(..., also=...)` on empty-scene backdrop renders.
    world = np.array([[0.015, 0.02, -0.01], [-0.01, -0.015, 0.025]])
    front_mm = world[:, :2] * 1000.0
    side_mm = np.column_stack((-world[:, 2], world[:, 1])) * 1000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        triangulated = front.points_at(front_mm, also=(side, side_mm))
    np.testing.assert_allclose(triangulated, world, atol=1e-7)


def test_backdrop_modes_behind_blend_contour_and_curves() -> None:
    bg = _pattern_image(160, 160)
    left = _quad(-0.04, 0.0, -0.03, 0.03, 0.0)
    right = _quad(0.0, 0.04, -0.03, 0.03, 0.0)
    curve = kata.Geometry(
        point={
            "id": np.array([1, 2], dtype=np.uint64),
            "position": np.array([[-0.055, 0.0, 0.005], [0.055, 0.0, 0.005]], dtype=np.float32),
            "curve_width": np.array([0.004, 0.004], dtype=np.float32),
        },
        edge={"point": np.array([[0, 1]], dtype=np.uint32)},
    )
    cam = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.16)
    values = {"left": left, "right": right, "image/ref": bg}

    plain = kata.render(values, cam, look=CLAY, size=(160, 160))
    behind = kata.render(values, cam, look={**CLAY, "backdrop": bg})
    behind_slot = kata.render(values, cam, look={**CLAY, "backdrop": "image/ref"})
    np.testing.assert_array_equal(behind.images["color"].pixels, behind_slot.images["color"].pixels)
    # Without captions/grid/scale, PNG has no extra bottom strip.
    assert native.decode_image(behind.png).shape == (160, 160, 4)

    fg = plain.images["id"].pixels[..., 0] >= 0
    np.testing.assert_array_equal(behind.images["color"].pixels[fg, :3], plain.images["color"].pixels[fg, :3])
    np.testing.assert_array_equal(behind.images["color"].pixels[~fg, :3], bg.pixels[~fg])

    opacity = 0.4
    blended = kata.render(values, cam, look={**CLAY, "backdrop": {"image": bg, "mode": "blend", "opacity": opacity}})
    expected_fg = np.rint(
        plain.images["color"].pixels[fg, :3].astype(np.float32) * opacity
        + bg.pixels[fg].astype(np.float32) * (1.0 - opacity)
    ).astype(np.uint8)
    np.testing.assert_array_equal(blended.images["color"].pixels[fg, :3], expected_fg)
    np.testing.assert_array_equal(blended.images["color"].pixels[~fg, :3], bg.pixels[~fg])

    contour = kata.render(values, cam, look={**CLAY, "backdrop": {"image": bg, "mode": "contour"}})
    c_rgb = contour.images["color"].pixels[..., :3]
    red = np.array([230, 40, 40], dtype=np.uint8)
    orange = np.array([255, 140, 0], dtype=np.uint8)
    # Left outer silhouette at x = 40 -> 2 px wide (cols 39 and 40).
    assert np.all(c_rgb[80, 39:41] == red)
    np.testing.assert_array_equal(c_rgb[80, 38], bg.pixels[80, 38])
    np.testing.assert_array_equal(c_rgb[80, 41], bg.pixels[80, 41])
    # Inter-part boundary between left and right at x = 80 -> 1 px wide orange seam.
    orange_cols = np.flatnonzero(np.all(c_rgb[80] == orange, axis=-1))
    assert len(orange_cols) == 1
    assert abs(int(orange_cols[0]) - 79) <= 1
    # Interior pixels stay untouched backdrop.
    np.testing.assert_array_equal(c_rgb[70:90, 50:70], bg.pixels[70:90, 50:70])

    # Faceless edge-curve ribbon draws directly over backdrop without generating red halos across surfaces.
    with_curve = {**values, "guide": curve}
    plain_c = kata.render(with_curve, cam, look=CLAY, size=(160, 160))
    contour_c = kata.render(with_curve, cam, look={**CLAY, "backdrop": {"image": bg, "mode": "contour"}})
    curve_idx = list(contour_c.shown).index("guide")
    curve_px = contour_c.images["id"].pixels[..., 0] == curve_idx
    assert curve_px.any()
    np.testing.assert_array_equal(
        contour_c.images["color"].pixels[curve_px, :3], plain_c.images["color"].pixels[curve_px, :3]
    )
    # Pixels immediately above/below the curve inside the left panel stay untouched backdrop (not red).
    interior_band = contour_c.images["color"].pixels[70:90, 55:65, :3]
    assert not np.any(np.all(interior_band == red, axis=-1))


@pytest.mark.parametrize("mode", ["behind", "blend", "contour"])
def test_backdrop_leaves_measurements_and_queries_bit_identical(mode: str) -> None:
    bg = _pattern_image(128, 128)
    values = {"panel": _quad(-0.04, 0.04, -0.04, 0.04, 0.01)}
    cam = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=15.0, height_m=0.14)
    plain = kata.render(values, cam, look={**CLAY, "present": {"exposure": 0.0}}, size=(128, 128))
    with_bg = kata.render(
        values,
        cam,
        look={**CLAY, "present": {"exposure": 0.0}, "backdrop": {"image": bg, "mode": mode, "opacity": 0.5}},
        size=(128, 128),
    )
    for channel in ("mask", "id", "depth", "normal", "position"):
        np.testing.assert_array_equal(plain.images[channel].pixels, with_bg.images[channel].pixels)
    assert plain.pick(64, 64) == with_bg.pick(64, 64)
    assert plain.pick(4, 4) == with_bg.pick(4, 4)
    np.testing.assert_array_equal(
        plain.points_at([(0.0, 0.0), (10.0, -5.0)]), with_bg.points_at([(0.0, 0.0), (10.0, -5.0)])
    )
    # Both color and present channels received the backdrop.
    assert not np.array_equal(plain.images["present"].pixels, with_bg.images["present"].pixels)


def test_backdrop_size_default_and_aspect_refusal() -> None:
    bg = _pattern_image(200, 100)
    values = {"panel": _quad(-0.04, 0.04, -0.02, 0.02)}
    cam = kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.1)

    defaulted = kata.render(values, cam, look={**CLAY, "backdrop": bg})
    assert defaulted.images["color"].pixels.shape == (100, 200, 4)
    assert any("defaulted render size to (200, 100)" in line for line in defaulted.report.value["defaults"])

    # Exact 0.5x same-aspect resize succeeds.
    scaled = kata.render(values, cam, look={**CLAY, "backdrop": bg}, size=(100, 50))
    assert scaled.images["color"].pixels.shape == (50, 100, 4)

    # >1% aspect mismatch is refused for tuple, list, and 1D array sizes alike.
    for bad_size in ((100, 100), [100, 100], np.array([100, 100])):
        with pytest.raises(ValueError, match="differs from render size"):
            kata.render(values, cam, look={**CLAY, "backdrop": bg}, size=bad_size)  # type: ignore[arg-type]

    # Unknown image slot is refused clearly.
    with pytest.raises(ValueError, match="image/missing"):
        kata.render(values, cam, look={**CLAY, "backdrop": "image/missing"})


def test_backdrop_transparent_rgba_and_la_compositing() -> None:
    # Straight-alpha RGBA: alpha=0 -> background, alpha=128 -> ~50% blend, alpha=255 -> opaque foreground color.
    rgba = np.zeros((64, 96, 4), dtype=np.uint8)
    rgba[:, :32] = [0, 255, 0, 0]  # Hidden green under alpha=0 must never show or bleed.
    rgba[:, 32:64] = [255, 0, 0, 128]
    rgba[:, 64:] = [255, 0, 0, 255]
    bg_color = [0.2, 0.4, 0.8]
    bg_u8 = np.array([51, 102, 204], dtype=np.uint8)
    cam = kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.1)

    pic = kata.render({}, cam, look={"background": bg_color, "backdrop": kata.Image(rgba, "srgb")})
    rgb = pic.images["color"].pixels[..., :3]
    np.testing.assert_array_equal(rgb[32, 16], bg_u8)
    expected_half = np.rint(np.array([255, 0, 0]) * (128 / 255.0) + bg_u8 * (127 / 255.0)).astype(np.uint8)
    np.testing.assert_array_equal(rgb[32, 48], expected_half)
    np.testing.assert_array_equal(rgb[32, 80], [255, 0, 0])

    # Warped transparent edge has zero green fringe from hidden RGB under alpha=0.
    zoom_cam = kata.orbit_camera([-0.025, 0.0, 0.0], roll_deg=12.0, height_m=0.06)
    warped = kata.render(
        {},
        zoom_cam,
        look={"background": bg_color, "backdrop": {"image": kata.Image(rgba, "srgb"), "camera": cam}},
        size=(80, 80),
    )
    assert int(warped.images["color"].pixels[..., 1].max()) <= int(bg_u8[1]) + 1

    # 2-channel grayscale+alpha (LA) composites cleanly over background.
    la = np.zeros((48, 72, 2), dtype=np.uint8)
    la[:, :24] = [240, 0]
    la[:, 24:48] = [200, 128]
    la[:, 48:] = [200, 255]
    pic_la = kata.render({}, cam, look={"background": bg_color, "backdrop": kata.Image(la, "srgb")})
    la_rgb = pic_la.images["color"].pixels[..., :3]
    np.testing.assert_array_equal(la_rgb[24, 12], bg_u8)
    expected_la_half = np.rint(np.array([200, 200, 200]) * (128 / 255.0) + bg_u8 * (127 / 255.0)).astype(np.uint8)
    np.testing.assert_array_equal(la_rgb[24, 36], expected_la_half)
    np.testing.assert_array_equal(la_rgb[24, 60], [200, 200, 200])

    # Round-trip preserves alpha in `srgb:__backdrop`, so changing background re-composites cleanly.
    assert pic.look.arrays["srgb:__backdrop"].shape == (64, 96, 4)
    re_look = kata.Data({**pic.look.to_plain(), "background": [1.0, 1.0, 1.0]}, pic.look.arrays)
    re_pic = kata.render({}, pic.camera, look=re_look)
    np.testing.assert_array_equal(re_pic.images["color"].pixels[32, 16, :3], [255, 255, 255])


@pytest.mark.parametrize("source", ["values", "look"])
@pytest.mark.parametrize(
    "image",
    [
        kata.Image(np.full((32, 64, 2), [200, 128], np.uint8), "srgb"),
        kata.Image(np.full((32, 64, 2), [0.5, 0.25], np.float32), "linear"),
    ],
    ids=["srgb", "linear"],
)
def test_backdrop_la_slots_match_direct_image_and_replay(source: str, image: kata.Image) -> None:
    cam = kata.orbit_camera([0, 0, 0], height_m=2)
    background = [0.2, 0.4, 0.8]
    direct = kata.render({}, cam, look={"background": background, "backdrop": image})
    slots = {"image/ref": image}
    values = slots if source == "values" else {}
    look = {"background": background, "backdrop": "image/ref", "images": slots if source == "look" else {}}
    pic = kata.render(values, cam, look=look)
    replay = kata.render(values, pic.camera, look=pic.look)
    for result in (pic, replay):
        np.testing.assert_array_equal(result.images["color"].pixels, direct.images["color"].pixels)


def test_backdrop_linear_colorspace_srgb_encoding() -> None:
    cam = kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.1)
    # Linear 0.214041 encodes via IEC 61966-2-1 to ~128 (127/128), not unencoded 55.
    lin_mid = kata.Image(np.full((64, 64, 3), 0.214041, dtype=np.float32), "linear")
    pic = kata.render({}, cam, look={"backdrop": lin_mid})
    np.testing.assert_allclose(pic.images["color"].pixels[32, 32, :3], [128, 128, 128], atol=1)

    # Exact linear value for sRGB 128/255 encodes to exact 128 while linear alpha stays linear (0.5 -> 128, not 188).
    exact_lin_128 = float(srgb_to_linear(np.array(128.0 / 255.0)))
    lin_rgba = np.full((32, 32, 4), [exact_lin_128, exact_lin_128, exact_lin_128, 0.5], dtype=np.float32)
    pic_rgba = kata.render({}, cam, look={"background": [0.0, 0.0, 0.0], "backdrop": kata.Image(lin_rgba, "linear")})
    # RGB=128 composited at linear alpha=0.5 (128/255) over black -> 64 (not 94 from gamma-encoded alpha).
    np.testing.assert_array_equal(pic_rgba.images["color"].pixels[16, 16, :3], [64, 64, 64])


def test_backdrop_camera_warp_alignment_and_mismatches() -> None:
    # Build a synthetic reference render with a bright square, fit it via `image_camera`, then zoom/pan/roll into it.
    square = _quad(0.02, 0.06, 0.03, 0.07, 0.0)
    ref_size = (240, 180)
    ref_cam_gt = kata.orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, height_m=0.24)
    ref_pic = kata.render(
        {"square": square},
        ref_cam_gt,
        look={"shader": "flat", "base": [0.95, 0.1, 0.1], "background": [0.05, 0.05, 0.1]},
        size=ref_size,
    )
    # Verify CameraPlane parity with kata-view's resolved camera matrices (including ortho explicit near).
    plane_from_dict = CameraPlane(ref_cam_gt, ref_size)
    plane_from_pic = CameraPlane(ref_pic.camera.value, ref_size)
    np.testing.assert_allclose(plane_from_dict.view, plane_from_pic.view, atol=1e-12)
    np.testing.assert_allclose(plane_from_dict.projection, plane_from_pic.projection, atol=1e-12)
    near_cam = {**ref_cam_gt, "near": 0.09}
    near_pic = kata.render({"square": square}, near_cam, look=CLAY, size=ref_size)
    np.testing.assert_allclose(
        CameraPlane(near_cam, ref_size).projection,
        CameraPlane(near_pic.camera.value, ref_size).projection,
        atol=1e-12,
    )

    ref_img = ref_pic.images["color"]
    anchors_world = np.array([[0.02, 0.03, 0.0], [0.06, 0.07, 0.0], [0.02, 0.07, 0.0]])
    anchors_px = plane_from_pic.pixels(anchors_world)[0]
    ref_cam = kata.image_camera(
        ref_img, azimuth_deg=0.0, anchors=list(zip(anchors_px.tolist(), anchors_world.tolist(), strict=True))
    )

    zoom_cam = kata.orbit_camera([0.04, 0.05, 0.0], azimuth_deg=0.0, roll_deg=15.0, height_m=0.10)
    zoomed = kata.render(
        {"square": square},
        zoom_cam,
        look={
            "shader": "flat",
            "backdrop": {"image": ref_img, "camera": ref_cam, "mode": "contour"},
        },
        size=(160, 160),
    )
    fg = zoomed.images["id"].pixels[..., 0] >= 0
    rgb = zoomed.images["color"].pixels[..., :3]
    # Inside the zoomed square (away from the 2 px contour), the warped backdrop matches the square's sRGB color.
    ref_cx, ref_cy = (round(v) for v in plane_from_pic.pixels([[0.04, 0.05, 0.0]])[0][0])
    expected_fg = ref_img.pixels[ref_cy, ref_cx, :3]
    expected_bg = ref_img.pixels[5, 5, :3]
    np.testing.assert_allclose(rgb[80, 80], expected_fg, atol=2)
    np.testing.assert_allclose(rgb[10, 10], expected_bg, atol=2)
    assert fg[80, 80]
    assert not fg[10, 10]
    # Every interior foreground pixel (at least 3 px inside fg) matches the warped square color.
    interior = fg.copy()
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            interior &= np.roll(fg, (dy, dx), axis=(0, 1))
    assert interior.sum() > 500
    np.testing.assert_allclose(rgb[interior], np.broadcast_to(expected_fg, rgb[interior].shape), atol=3)

    with pytest.raises(ValueError, match="differs from the render camera"):
        kata.render(
            {"square": square},
            kata.orbit_camera([0.04, 0.05, 0.0], azimuth_deg=3.0, height_m=0.10),
            look={"backdrop": {"image": ref_img, "camera": ref_cam}},
            size=(100, 100),
        )


@pytest.mark.parametrize("projective_reference", [True, False])
def test_backdrop_parallel_warp_preserves_projective_divisor(*, projective_reference: bool) -> None:
    size = (200, 200)
    cam = kata.orbit_camera([0, 0, 0], height_m=2)
    plane = CameraPlane(cam, size)
    projection = plane.projection.copy()
    coefficient = 0.25
    projection[3, 0] = coefficient
    matrix_cam = {"view": plane.view.tolist(), "projection": projection.tolist()}
    projective = kata.render({}, matrix_cam, size=size).camera
    ref, dst = (projective, cam) if projective_reference else (cam, projective)
    y, x = np.indices(size, dtype=np.uint8)
    ramp = kata.Image(np.stack((x, y, x), axis=-1), "srgb")
    pic = kata.render({}, dst, look={"backdrop": {"image": ramp, "camera": ref}}, size=size)

    # In these views the ramp encodes the source column and row at each destination pixel center.
    samples = np.array([[100, 100], [40, 70], [150, 160]])
    center = np.array(size) / 2
    offset = samples + 0.5 - center
    divisor = 1 + (coefficient if projective_reference else -coefficient) * offset[:, :1] / center[0]
    expected = np.rint(center + offset / divisor - 0.5)
    np.testing.assert_array_equal(pic.images["color"].pixels[samples[:, 1], samples[:, 0], :2], expected)


def test_backdrop_perspective_warp_and_mismatches() -> None:
    square = _quad(0.02, 0.06, 0.03, 0.07, 0.0)
    eye = [0.0, 0.0, 0.4]
    p_ref_cam = {"position": eye, "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "fov": 45.0}
    p_ref = kata.render(
        {"square": square},
        p_ref_cam,
        look={"shader": "flat", "base": [0.1, 0.9, 0.1], "background": [0.05, 0.05, 0.05]},
        size=(200, 160),
    )
    p_plane = CameraPlane(p_ref.camera.value, (200, 160))
    p_cx, p_cy = (round(v) for v in p_plane.pixels([[0.04, 0.05, 0.0]])[0][0])
    p_expected_fg = p_ref.images["color"].pixels[p_cy, p_cx, :3]
    p_expected_bg = p_ref.images["color"].pixels[5, 5, :3]
    p_zoom_cam = {"position": eye, "look_at": [0.04, 0.05, 0.0], "up": [0.0, 1.0, 0.0], "fov": 20.0}
    p_zoomed = kata.render(
        {"square": square},
        p_zoom_cam,
        look={
            "shader": "flat",
            "backdrop": {"image": p_ref.images["color"], "camera": p_ref.camera, "mode": "contour"},
        },
        size=(120, 120),
    )
    np.testing.assert_allclose(p_zoomed.images["color"].pixels[60, 60, :3], p_expected_fg, atol=2)
    np.testing.assert_allclose(p_zoomed.images["color"].pixels[5, 5, :3], p_expected_bg, atol=2)

    with pytest.raises(ValueError, match="eye differs"):
        kata.render(
            {"square": square},
            {"position": [0.0, 0.002, 0.4], "look_at": [0.04, 0.05, 0.0], "up": [0.0, 1.0, 0.0], "fov": 20.0},
            look={"backdrop": {"image": p_ref.images["color"], "camera": p_ref.camera}},
            size=(100, 100),
        )
    ortho_cam = kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.2)
    with pytest.raises(ValueError, match="matching projection types"):
        kata.render(
            {"square": square},
            p_zoom_cam,
            look={"backdrop": {"image": p_ref.images["color"], "camera": ortho_cam}},
            size=(100, 100),
        )


def test_backdrop_look_round_trip() -> None:
    bg = _pattern_image(180, 120)
    values = {"panel": _quad(-0.04, 0.04, -0.02, 0.02)}
    ref_cam = kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.12)
    zoom_cam = kata.orbit_camera([0.01, 0.0, 0.0], height_m=0.08)

    # Shorthand round-trip (size defaulted from backdrop).
    pic_plain = kata.render(values, ref_cam, look={**CLAY, "backdrop": bg})
    assert "srgb:__backdrop" in pic_plain.look.arrays
    assert pic_plain.look.arrays["srgb:__backdrop"].shape == (120, 180, 4)
    np.testing.assert_array_equal(pic_plain.look.arrays["srgb:__backdrop"][..., :3], bg.pixels)
    assert bool((pic_plain.look.arrays["srgb:__backdrop"][..., 3] == 255).all())
    again_plain = kata.render(values, pic_plain.camera, look=pic_plain.look)
    assert again_plain.png == pic_plain.png
    np.testing.assert_array_equal(again_plain.images["color"].pixels, pic_plain.images["color"].pixels)

    # Camera-warped + blend + grid round-trip preserves original unwarped backdrop pixels.
    pic_warped = kata.render(
        values,
        zoom_cam,
        look={
            **CLAY,
            "grid": True,
            "backdrop": {"image": bg, "camera": ref_cam, "mode": "blend", "opacity": 0.35},
        },
        size=(120, 120),
    )
    assert pic_warped.look.arrays["srgb:__backdrop"].shape == (120, 180, 4)
    again_warped = kata.render(values, pic_warped.camera, look=pic_warped.look, size=(120, 120))
    assert again_warped.png == pic_warped.png
    np.testing.assert_array_equal(again_warped.images["color"].pixels, pic_warped.images["color"].pixels)
