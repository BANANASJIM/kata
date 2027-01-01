"""Tests for `kata.inspect`: orbit cameras, image comparison, and orbit sweeps."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import source
from kata.kernels.camera import CameraPlane
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


def _box(center: tuple[float, float, float] = (0.0, 0.5, 0.0), half: float = 0.35) -> kata.Geometry:
    cx, cy, cz = center
    positions = np.array(
        [
            [cx - half, cy - half, cz - half],
            [cx + half, cy - half, cz - half],
            [cx + half, cy + half, cz - half],
            [cx - half, cy + half, cz - half],
            [cx - half, cy - half, cz + half],
            [cx + half, cy - half, cz + half],
            [cx + half, cy + half, cz + half],
            [cx - half, cy + half, cz + half],
        ],
        dtype=np.float32,
    )
    quads = [
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [0, 4, 7, 3],
        [5, 1, 2, 6],
        [3, 7, 6, 2],
        [0, 1, 5, 4],
    ]
    return kata.Geometry.polygons(positions, quads, 4)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(200, 200), (400, 200), (100, 200)])
def test_a_picture_is_as_high_as_the_camera_says_whatever_its_shape(size: tuple[int, int]) -> None:
    square = kata.Geometry.polygons(
        [[-0.01, -0.01, 0], [0.01, -0.01, 0], [0.01, 0.01, 0], [-0.01, 0.01, 0]], range(4), 4
    )
    lens = {"distance_m": 0.5, "fov_deg": math.degrees(2 * math.atan(0.05 / 0.5))}
    place = {"look_at": [0, 0, 0], "position": [0, 0, 1], "height": 0.1}
    for camera in (kata.orbit_camera([0, 0, 0], height_m=0.1), kata.orbit_camera([0, 0, 0], **lens), place):
        shown = kata.render({"square": square}, camera, size=size).images["id"].pixels[..., 0] >= 0
        # 0.1 m over 200 pixels, up and across alike.
        assert [int(shown.any(axis=axis).sum()) for axis in (0, 1)] == [40, 40]
    # A camera with a shape of its own keeps it, and the picture adds to it on two sides.
    kept = kata.orbit_camera([0, 0, 0], height_m=0.1, aspect=1.0)
    shown = kata.render({"square": square}, kept, size=(100, 200)).images["id"].pixels[..., 0] >= 0
    assert [int(shown.any(axis=axis).sum()) for axis in (0, 1)] == [20, 20]


def test_orbit_camera_geometry_poles_lens_and_roll() -> None:
    target = (0.1, 0.8, -0.2)
    front = kata.orbit_camera(target, azimuth_deg=0.0, elevation_deg=0.0, distance_m=2.0)
    assert set(front) == {"position", "look_at", "up", "fov"}
    assert np.allclose(front["position"], [0.1, 0.8, 1.8])
    assert np.allclose(front["look_at"], target)
    assert np.allclose(front["up"], [0.0, 1.0, 0.0])
    assert math.isclose(front["fov"], 35.0)

    right = kata.orbit_camera(target, azimuth_deg=90.0, elevation_deg=0.0, distance_m=2.0)
    assert np.allclose(right["position"], [2.1, 0.8, -0.2], atol=1e-12)
    assert np.allclose(right["up"], [0.0, 1.0, 0.0], atol=1e-12)

    parallel = kata.orbit_camera(target, azimuth_deg=90.0, height_m=0.05)
    assert parallel["height"] == 0.05
    assert "fov" not in parallel

    # Gimbal-lock-free orthonormal frames at both +-90 deg poles across azimuth and roll.
    for el in (90.0, -90.0):
        for az in (0.0, 45.0, 90.0, 180.0):
            for roll in (0.0, 30.0, 90.0):
                cam = kata.orbit_camera(target, azimuth_deg=az, elevation_deg=el, distance_m=3.0, roll_deg=roll)
                pos = np.array(cam["position"], dtype=np.float64)
                look_at = np.array(cam["look_at"], dtype=np.float64)
                up = np.array(cam["up"], dtype=np.float64)
                forward = (look_at - pos) / np.linalg.norm(look_at - pos)
                assert math.isclose(float(np.linalg.norm(pos - look_at)), 3.0, rel_tol=1e-12)
                assert math.isclose(float(np.linalg.norm(up)), 1.0, rel_tol=1e-12)
                assert abs(float(np.dot(forward, up))) < 1e-12
                assert math.isclose(float(np.linalg.norm(np.cross(forward, up))), 1.0, rel_tol=1e-12)

    north = kata.orbit_camera((0.0, 0.0, 0.0), elevation_deg=90.0, distance_m=2.0)
    south = kata.orbit_camera((0.0, 0.0, 0.0), elevation_deg=-90.0, distance_m=2.0)
    assert np.allclose(north["position"], [0.0, 2.0, 0.0], atol=1e-12)
    assert np.allclose(north["up"], [0.0, 0.0, -1.0], atol=1e-12)
    assert np.allclose(south["position"], [0.0, -2.0, 0.0], atol=1e-12)
    assert np.allclose(south["up"], [0.0, 0.0, 1.0], atol=1e-12)

    rolled = kata.orbit_camera((0.0, 0.0, 0.0), roll_deg=90.0, distance_m=2.0)
    assert np.allclose(rolled["up"], [1.0, 0.0, 0.0], atol=1e-12)

    lens_cam = kata.orbit_camera((0.0, 0.0, 0.0), lens_mm=50.0, aspect=16.0 / 9.0)
    expected_fov = 2.0 * math.degrees(math.atan(12.0 / 50.0))
    assert math.isclose(lens_cam["fov"], expected_fov, rel_tol=1e-12)
    assert math.isclose(lens_cam["aspect"], 16.0 / 9.0, rel_tol=1e-12)


def test_orbit_camera_validation() -> None:
    with pytest.raises(ValueError, match="finite"):
        kata.orbit_camera((0.0, float("nan"), 0.0))
    with pytest.raises(ValueError, match="3-element"):
        kata.orbit_camera((0.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        kata.orbit_camera((0.0, 0.0, 0.0), azimuth_deg=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        kata.orbit_camera((0.0, 0.0, 0.0), elevation_deg=float("nan"))
    with pytest.raises(ValueError, match="positive"):
        kata.orbit_camera((0.0, 0.0, 0.0), distance_m=0.0)
    with pytest.raises(ValueError, match="positive"):
        kata.orbit_camera((0.0, 0.0, 0.0), distance_m=-1.0)
    with pytest.raises(ValueError, match="fov_deg"):
        kata.orbit_camera((0.0, 0.0, 0.0), fov_deg=180.0)
    with pytest.raises(ValueError, match="positive"):
        kata.orbit_camera((0.0, 0.0, 0.0), lens_mm=0.0)
    with pytest.raises(ValueError, match="height_m must be positive"):
        kata.orbit_camera((0.0, 0.0, 0.0), height_m=0.0)
    with pytest.raises(ValueError, match="positive"):
        kata.orbit_camera((0.0, 0.0, 0.0), aspect=0.0)
    with pytest.raises(TypeError, match="finite number"):
        kata.orbit_camera((0.0, 0.0, 0.0), azimuth_deg=True)


def test_compare_images_red_cyan_and_diff() -> None:
    a_arr = np.zeros((16, 20, 3), dtype=np.uint8)
    b_arr = np.zeros((16, 20, 3), dtype=np.uint8)
    # Identical colored region (top-left), A-excess (top-right), B-excess (bottom-left).
    a_arr[:8, :10] = [180, 120, 60]
    b_arr[:8, :10] = [180, 120, 60]
    a_arr[:8, 10:] = [220, 220, 220]
    b_arr[8:, :10] = [200, 200, 200]
    img_a = kata.Image(a_arr, "srgb")
    img_b = kata.Image(b_arr, "srgb")

    rc = kata.compare_images(img_a, img_b, mode="red_cyan")
    assert rc.pixels.shape == (16, 20, 3)
    assert rc.pixels.dtype == np.uint8
    same_px = rc.pixels[2, 2]
    assert same_px[0] == same_px[1] == same_px[2]
    assert same_px[0] > 0
    assert tuple(int(c) for c in rc.pixels[2, 14]) == (220, 0, 0)
    assert tuple(int(c) for c in rc.pixels[12, 2]) == (0, 200, 200)

    diff = kata.compare_images(img_a, img_b, mode="diff")
    assert np.all(diff.pixels[:8, :10] == 0)
    small_a = kata.Image(np.full((4, 4, 3), [10, 20, 30], dtype=np.uint8), "srgb")
    small_b = kata.Image(np.full((4, 4, 3), [20, 20, 35], dtype=np.uint8), "srgb")
    small_diff = kata.compare_images(small_a, small_b, mode="diff")
    assert np.array_equal(small_diff.pixels[0, 0], [40, 0, 20])


def test_compare_images_layouts_dtypes_and_validation() -> None:
    a_arr = np.full((16, 20, 3), [200, 100, 50], dtype=np.uint8)
    b_arr = np.full((16, 20, 3), [50, 150, 220], dtype=np.uint8)
    img_a = kata.Image(a_arr, "srgb")
    img_b = kata.Image(b_arr, "srgb")
    rc = kata.compare_images(img_a, img_b, mode="red_cyan")
    diff = kata.compare_images(img_a, img_b, mode="diff")

    sbs = kata.compare_images(img_a, img_b, mode="side_by_side")
    assert sbs.pixels.shape == (16, 40, 3)
    assert np.array_equal(sbs.pixels[:, :20], a_arr)
    assert np.array_equal(sbs.pixels[:, 20:], b_arr)

    trip_rc = kata.compare_images(img_a, img_b, mode="triptych", overlay="red_cyan")
    assert trip_rc.pixels.shape == (16, 60, 3)
    assert np.array_equal(trip_rc.pixels[:, :20], a_arr)
    assert np.array_equal(trip_rc.pixels[:, 20:40], b_arr)
    assert np.array_equal(trip_rc.pixels[:, 40:], rc.pixels)

    trip_diff = kata.compare_images(img_a, img_b, mode="triptych", overlay="diff")
    assert np.array_equal(trip_diff.pixels[:, 40:], diff.pixels)

    gray_f = kata.Image(np.full((8, 8), 0.5, dtype=np.float32), "linear")
    rgba_u8 = kata.Image(np.full((8, 8, 4), [128, 128, 128, 255], dtype=np.uint8), "srgb")
    compared = kata.compare_images(gray_f, rgba_u8, mode="red_cyan")
    assert compared.pixels.shape == (8, 8, 3)
    assert compared.pixels[0, 0, 0] == compared.pixels[0, 0, 1] == compared.pixels[0, 0, 2]

    with pytest.raises(ValueError, match="matching image dimensions"):
        kata.compare_images(img_a, gray_f)
    with pytest.raises(ValueError, match="unknown compare mode"):
        kata.compare_images(img_a, img_b, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown overlay mode"):
        kata.compare_images(img_a, img_b, overlay="invalid")  # type: ignore[arg-type]


def test_compare_images_blend_and_contour_validation() -> None:
    a_arr = np.full((16, 20, 3), [200, 100, 50], dtype=np.uint8)
    b_arr = np.full((16, 20, 3), [50, 150, 220], dtype=np.uint8)
    img_a = kata.Image(a_arr, "srgb")
    img_b = kata.Image(b_arr, "srgb")
    with pytest.raises(ValueError, match="requires at least one Picture"):
        kata.compare_images(img_a, img_b, overlay="contour")
    with pytest.raises(ValueError, match="requires at least one Picture"):
        kata.compare_images(img_a, img_b, mode="contour")
    with pytest.raises(ValueError, match=r"alpha must be in \[0, 1\]"):
        kata.compare_images(img_a, img_b, overlay="blend", alpha=1.2)
    with pytest.raises(TypeError, match="finite number"):
        kata.compare_images(img_a, img_b, overlay="blend", alpha=True)

    blended = kata.compare_images(img_a, img_b, mode="blend", alpha=0.25)
    expected = np.rint(a_arr.astype(np.float32) * 0.75 + b_arr.astype(np.float32) * 0.25).astype(np.uint8)
    np.testing.assert_array_equal(blended.pixels, expected)
    trip_blend = kata.compare_images(img_a, img_b, mode="triptych", overlay="blend", alpha=0.25)
    assert trip_blend.pixels.shape == (16, 60, 3)
    np.testing.assert_array_equal(trip_blend.pixels[:, 40:], expected)


def test_image_camera_isotropic_fit_and_validation() -> None:
    size = (320, 240)
    img = kata.Image(np.zeros((240, 320, 3), dtype=np.uint8), "srgb")
    rng = np.random.default_rng(11)
    test_pts = rng.uniform([-0.2, 0.4, -0.2], [0.2, 1.5, 0.2], size=(8, 3))

    for az, el, roll, height_m in [
        (0.0, 0.0, 0.0, 1.6),
        (90.0, 0.0, 0.0, 1.2),
        (270.0, 0.0, 0.0, 0.9),
        (-35.0, 20.0, 15.0, 1.1),
        (45.0, 90.0, 0.0, 0.7),
    ]:
        gt = kata.orbit_camera([0.05, 0.95, -0.04], azimuth_deg=az, elevation_deg=el, roll_deg=roll, height_m=height_m)
        gt_plane = CameraPlane(gt, size)
        px = gt_plane.pixels(test_pts)[0]
        anchors = list(zip(px[:3].tolist(), test_pts[:3].tolist(), strict=True))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted = kata.image_camera(
                img if az == 0.0 else size,
                azimuth_deg=az,
                elevation_deg=el,
                roll_deg=roll,
                anchors=anchors,
            )
        assert math.isclose(fitted["height"], height_m, rel_tol=1e-11)
        fitted_plane = CameraPlane(fitted, size)
        np.testing.assert_allclose(fitted_plane.pixels(test_pts)[0], px, atol=1e-9)

    # Flip refusal: right-facing profile (+Z toward +x) passed with azimuth_deg=90 suggests 270.
    with pytest.raises(ValueError, match="azimuth_deg=270"):
        kata.image_camera(
            size,
            azimuth_deg=90.0,
            anchors=[([220.0, 120.0], [0.0, 1.0, 0.1]), ([100.0, 120.0], [0.0, 1.0, -0.1])],
        )
    with pytest.raises(ValueError, match="azimuth_deg=180"):
        kata.image_camera(
            size,
            azimuth_deg=0.0,
            anchors=[([220.0, 120.0], [-0.1, 1.0, 0.0]), ([100.0, 120.0], [0.1, 1.0, 0.0])],
        )
    # Degenerate anchors (fewer than 2, depth-only separation, identical pixels).
    with pytest.raises(ValueError, match="at least 2"):
        kata.image_camera(size, anchors=[([100.0, 100.0], [0.0, 0.0, 0.0])])
    with pytest.raises(ValueError, match="project to the same point"):
        kata.image_camera(size, anchors=[([100.0, 100.0], [0.0, 0.0, 0.0]), ([200.0, 100.0], [0.0, 0.0, 0.5])])
    with pytest.raises(ValueError, match="identical pixel coordinates"):
        kata.image_camera(size, anchors=[([100.0, 100.0], [0.0, 0.0, 0.0]), ([100.0, 100.0], [0.1, 0.0, 0.0])])

    # 3+ anchors with > 2 px isotropic residual emit a warning; <= 2 px does not.
    base_cam = kata.orbit_camera([0.0, 0.5, 0.0], azimuth_deg=0.0, height_m=1.0)
    base_plane = CameraPlane(base_cam, (200, 200))
    pts3 = np.array([[-0.2, 0.2, 0.0], [0.2, 0.2, 0.0], [0.0, 0.8, 0.0]])
    px3 = base_plane.pixels(pts3)[0]
    px3_small = px3.copy()
    px3_small[2, 0] += 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kata.image_camera((200, 200), anchors=list(zip(px3_small.tolist(), pts3.tolist(), strict=True)))
    px3_drift = px3.copy()
    px3_drift[2, 0] += 8.0
    with pytest.warns(UserWarning, match="max residual"):
        kata.image_camera((200, 200), anchors=list(zip(px3_drift.tolist(), pts3.tolist(), strict=True)))


def test_image_camera_catches_vertical_dominant_flips_orthogonal_and_2anchor_drift() -> None:
    size = (600, 800)
    # Right-facing profile (+Z toward +x) with huge vertical span: wrong azimuth_deg=90 must be refused (suggest 270).
    anchors_2_wrong = [([280.0, 750.0], [0.0, 0.0, -0.05]), ([355.0, 100.0], [0.0, 1.45, 0.10])]
    with pytest.raises(ValueError, match="azimuth_deg=270"):
        kata.image_camera(size, azimuth_deg=90.0, anchors=anchors_2_wrong)

    anchors_3_wrong = [*anchors_2_wrong, ([305.0, 30.0], [0.0, 1.60, 0.0])]
    with pytest.raises(ValueError, match="azimuth_deg=270"):
        kata.image_camera(size, azimuth_deg=90.0, anchors=anchors_3_wrong)

    # Upside-down horizontal-dominant pair must be refused (suggest roll_deg=180).
    with pytest.raises(ValueError, match="roll_deg=180"):
        kata.image_camera(
            (400, 400),
            azimuth_deg=0.0,
            anchors=[([100.0, 150.0], [-0.5, 0.0, 0.0]), ([300.0, 190.0], [0.5, 0.2, 0.0])],
        )

    # Nearly-orthogonal correspondence (cos < 0.5) must be refused cleanly.
    with pytest.raises(ValueError, match="poor view alignment"):
        kata.image_camera(
            (400, 400),
            azimuth_deg=0.0,
            anchors=[([200.0, 200.0], [0.0, 0.0, 0.0]), ([215.0, 100.0], [0.5, 0.0, 0.0])],
        )

    # Inconsistent 2-anchor fit (same-sign axes, cos >= 0.5, but tilted residual > 2 px) emits a drift warning.
    with pytest.warns(UserWarning, match="max residual"):
        kata.image_camera(
            (400, 400),
            azimuth_deg=0.0,
            anchors=[([100.0, 200.0], [-0.2, 0.0, 0.0]), ([300.0, 160.0], [0.2, 0.0, 0.0])],
        )


def test_top_level_exports_and_spec_api() -> None:
    expected = {
        "kata.orbit_camera",
        "kata.image_camera",
        "kata.compare_images",
        "kata.render_orbit",
    }
    api_names = {entry["name"] for entry in kata.spec("api")["functions"]}
    assert expected <= api_names
    assert "kata.contact_sheet" not in api_names
    assert "kata.write_review_html" not in api_names
    assert not hasattr(kata, "contact_sheet")
    assert not hasattr(kata, "write_review_html")
    found = kata.spec("orbit_camera")
    assert found["name"] == "kata.orbit_camera"
    assert "azimuth_deg" in found["signature"]
    found_img = kata.spec("image_camera")
    assert found_img["name"] == "kata.image_camera"
    assert "anchors" in found_img["signature"]
    search_hits = {entry["name"] for entry in kata.spec(search="orbit")["found"]}
    assert {"kata.orbit_camera", "kata.render_orbit"} <= search_hits


@pytest.mark.gpu
def test_render_orbit_poles_compare_and_curve_framing(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    box = lib.add("box", _box(), kind="geometry", **toy.ABOUT)
    character = kata.Character(lib).apply(source.load, "prop/box", value=box)

    # Render directly at +-90 deg poles using orbit_camera.
    top_cam = kata.orbit_camera((0.0, 0.5, 0.0), elevation_deg=90.0, distance_m=2.0, fov_deg=35.0)
    bot_cam = kata.orbit_camera((0.0, 0.5, 0.0), elevation_deg=-90.0, distance_m=2.0, fov_deg=35.0)
    top_pic = kata.render(character, top_cam, look={"shader": "clay"}, size=(48, 48))
    bot_pic = kata.render(character, bot_cam, look={"shader": "clay"}, size=(48, 48))
    assert top_pic.pick(24, 24) is not None
    assert bot_pic.pick(24, 24) is not None

    # Orbit sweep across 4 azimuths x 2 looks with inferred target and distance.
    shots = kata.render_orbit(
        character,
        azimuths=(0, 90, 180, 270),
        elevation_deg=15.0,
        looks=(None, {"shader": "zebra"}),
        size=(48, 48),
    )
    assert len(shots) == 8
    default_shots = shots[:4]
    zebra_shots = shots[4:]
    for base_pic, zebra_pic in zip(default_shots, zebra_shots, strict=True):
        assert np.allclose(base_pic.camera.value["view"], zebra_pic.camera.value["view"])
        assert not np.array_equal(base_pic.images["color"].pixels, zebra_pic.images["color"].pixels)

    triptych = kata.compare_images(default_shots[0], zebra_shots[0], mode="triptych")
    assert triptych.pixels.shape == (48, 144, 3)

    # Faceless edge-curve geometry frames cleanly with render_orbit.
    curve = kata.Geometry(
        point={
            "id": np.array([1, 2, 3], dtype=np.uint64),
            "position": np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "curve_width": np.array([0.08, 0.08, 0.08], dtype=np.float32),
        },
        edge={"point": np.array([[0, 1], [1, 2]], dtype=np.uint32)},
    )
    curve_shots = kata.render_orbit(
        {"guides/c": curve}, azimuths=(0.0, 90.0), looks=({"shader": "clay"},), size=(48, 48)
    )
    assert len(curve_shots) == 2
    assert all(bool(np.any(pic.images["id"].pixels[:, :, 0] >= 0)) for pic in curve_shots)

    # Sub-meter mesh auto-framing uses true bounding radius instead of clamping to 0.5 m.
    tiny_values = {"prop/tiny": _box(center=(0.0, 0.0, 0.0), half=0.05)}
    tiny_shots = kata.render_orbit(tiny_values, azimuths=(0.0,), looks=({"shader": "clay"},), size=(64, 64))
    tiny_cam_pos = np.array(tiny_shots[0].camera.value["view"])
    cam_dist = float(np.linalg.norm(tiny_cam_pos[:3, 3]))
    assert 0.2 < cam_dist < 0.45
    hit_fraction = float(np.mean(tiny_shots[0].images["id"].pixels[:, :, 0] >= 0))
    assert hit_fraction > 0.2

    with pytest.raises(ValueError, match="non-empty Geometry"):
        kata.render_orbit({}, azimuths=(0,), looks=(None,), size=(32, 32))
    with pytest.raises(ValueError, match="at least one azimuth"):
        kata.render_orbit(character, azimuths=(), looks=(None,), size=(32, 32))
    with pytest.raises(ValueError, match="at least one look"):
        kata.render_orbit(character, azimuths=(0,), looks=(), size=(32, 32))


@pytest.mark.gpu
def test_compare_images_picture_contour_and_blend() -> None:
    left = kata.Geometry.polygons(
        [[-0.04, -0.03, 0.0], [0.0, -0.03, 0.0], [0.0, 0.03, 0.0], [-0.04, 0.03, 0.0]], [0, 1, 2, 3], 4
    )
    right = kata.Geometry.polygons(
        [[0.0, -0.03, 0.0], [0.04, -0.03, 0.0], [0.04, 0.03, 0.0], [0.0, 0.03, 0.0]], [0, 1, 2, 3], 4
    )
    cam = kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.16)
    pic = kata.render({"left": left, "right": right}, cam, look={"shader": "clay"}, size=(120, 120))
    ref = kata.Image(np.full((120, 120, 3), [30, 80, 140], dtype=np.uint8), "srgb")

    # Both (Picture, Image) and (Image, Picture) draw silhouettes onto the Image.
    contour_a = kata.compare_images(pic, ref, overlay="contour")
    contour_b = kata.compare_images(ref, pic, overlay="contour")
    assert contour_a.pixels.shape == (120, 360, 3)
    np.testing.assert_array_equal(contour_a.pixels[:, 240:], contour_b.pixels[:, 240:])
    panel = contour_a.pixels[:, 240:]
    assert np.any(np.all(panel == np.array([230, 40, 40], dtype=np.uint8), axis=-1))
    assert np.any(np.all(panel == np.array([255, 140, 0], dtype=np.uint8), axis=-1))
    # Interior of the surface keeps the untouched reference color.
    np.testing.assert_array_equal(panel[60, 45], [30, 80, 140])

    # Foreground blend blends only on Picture foreground and leaves background untouched.
    fg = pic.images["id"].pixels[..., 0] >= 0
    blended_a = kata.compare_images(pic, ref, mode="blend", alpha=0.4)
    blended_b = kata.compare_images(ref, pic, mode="blend", alpha=0.4)
    np.testing.assert_array_equal(blended_a.pixels, blended_b.pixels)
    np.testing.assert_array_equal(blended_a.pixels[~fg], ref.pixels[~fg])
    expected_fg = np.rint(
        pic.images["color"].pixels[fg, :3].astype(np.float32) * 0.4 + ref.pixels[fg].astype(np.float32) * 0.6
    ).astype(np.uint8)
    np.testing.assert_array_equal(blended_a.pixels[fg], expected_fg)

    # (Picture, Picture) overlays candidate (b) onto reference (a).
    shifted = kata.render({"right": right}, cam, look={"shader": "clay"}, size=(120, 120))
    pp_contour = kata.compare_images(pic, shifted, mode="contour")
    assert np.any(np.all(pp_contour.pixels == np.array([230, 40, 40], dtype=np.uint8), axis=-1))


@pytest.mark.gpu
@pytest.mark.parametrize("look", [{"only": "scene/item"}, kata.Data({"hide": ["scene/ref*"]})])
def test_orbit_frames_only_visible_geometry(look: dict[str, str] | kata.Data) -> None:
    subject = {"scene/item.small": _box(half=0.125)}
    scene = {**subject, "scene/reference/giant": _box((100, 0, 0), half=50)}
    for target, distance in ((None, None), (None, 1.0), ((0, 0.5, 0), None)):
        (shot,) = kata.render_orbit(
            scene, target=target, distance_m=distance, azimuths=[0], looks=[look], size=(64, 64)
        )
        (expected,) = kata.render_orbit(
            subject, target=target, distance_m=distance, azimuths=[0], looks=[None], size=(64, 64)
        )
        np.testing.assert_allclose(shot.camera.value["view"], expected.camera.value["view"])
        np.testing.assert_array_equal(shot.images["mask"].pixels, expected.images["mask"].pixels)
        assert shot.pick(32, 32) is not None


@pytest.mark.gpu
def test_orbit_frames_union_of_looks_with_lens_and_roll() -> None:
    scene = {"pair/a": _box((-1, 0, 0), 0.25), "pair/b": _box((1, 0, 0), 0.25), "ref": _box((80, 0, 0), 20)}
    looks = (kata.Data({"only": "pair/a"}), {"only": ["pair"], "hide": "pair/a"})
    a, b = kata.render_orbit(scene, azimuths=[0], looks=looks, lens_mm=72, fov_deg=70, roll_deg=90, size=(80, 80))
    assert a.camera.value == b.camera.value
    assert set(a.shown) == {"pair/a"}
    assert set(b.shown) == {"pair/b"}
    np.testing.assert_allclose(a.camera.value["look_at"], [0, 0, 0])
    np.testing.assert_allclose(a.camera.value["view"][1][:3], [1, 0, 0], atol=1e-12)
    assert a.camera.value["projection"][1][1] == pytest.approx(72 / 12)
    for pic in (a, b):
        rows, cols = np.nonzero(pic.images["mask"].pixels)
        assert 0 < rows.min() < rows.max() < 79
        assert cols.min() < 40 < cols.max()
    assert a.images["mask"].pixels[70, 40]
    assert b.images["mask"].pixels[10, 40]


@pytest.mark.gpu
def test_orthographic_orbit_with_target_needs_no_bounds() -> None:
    target = (1.0, 2.0, 3.0)
    (pic,) = kata.render_orbit({}, target=target, height_m=2, azimuths=[0], looks=[None], size=(32, 32))
    assert pic.camera.value["look_at"] == target
    assert not pic.images["mask"].pixels.any()


@pytest.mark.gpu
def test_orthographic_orbit_preserves_height_and_matches_direct_camera() -> None:
    subject = _box((1, 2, 0), 0.25)
    scene = {"prop": subject, "ref": _box((20, 0, 0), 10)}
    look = kata.Data({"hide": "ref"})
    size = (120, 80)
    shots = kata.render_orbit(scene, azimuths=[0, 90], looks=[look], height_m=1, lens_mm=50, roll_deg=90, size=size)
    for az, shot in zip((0, 90), shots, strict=True):
        camera = kata.orbit_camera([1, 2, 0], height_m=1, azimuth_deg=az, roll_deg=90, aspect=1.5)
        direct = kata.render({"prop": subject}, camera, size=size)
        assert shot.camera.value == direct.camera.value
        shown = shot.images["mask"].pixels
        assert [shown.any(axis=axis).sum() for axis in (0, 1)] == [40, 40]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"height_m": 0},
        {"height_m": math.inf},
        {"height_m": False},
        {"lens_mm": -1},
        {"lens_mm": True},
        {"lens_mm": math.nan, "height_m": 1},
        {"roll_deg": math.inf},
        {"roll_deg": True},
        {"lens_mm": 50, "fov_deg": 180},
        {"height_m": 1, "distance_m": 0},
    ],
)
def test_render_orbit_validates_like_orbit_camera(kwargs: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)) as expected:
        kata.orbit_camera([0, 0, 0], **kwargs)
    with pytest.raises(type(expected.value)) as actual:
        kata.render_orbit({"box": _box()}, azimuths=[0], **kwargs)
    assert str(actual.value) == str(expected.value)


def test_render_orbit_refuses_empty_visible_bounds() -> None:
    with pytest.raises(ValueError, match="visible non-empty Geometry"):
        kata.render_orbit({"box": _box(), "empty": kata.Geometry()}, looks=[{"hide": "box"}], height_m=1)


def _guides() -> kata.Geometry:
    return kata.Geometry(
        point={
            "id": [10, 11, 12, 13],
            "position": [[100, -0.5, 0], [100, 0.5, 0], [0, -0.5, 0], [0, 0.5, 0]],
            "curve_width": [0.16] * 4,
        },
        edge={"point": [[0, 1], [2, 3]], "region/near": [False, True], "region/far": [True, False]},
    )


@pytest.mark.gpu
@pytest.mark.parametrize("look", [{"only": "guides:near"}, kata.Data({"hide": "guid*:fa*"})])
@pytest.mark.parametrize("height", [None, 1.4])
def test_orbit_frames_surviving_curve_edges(look: dict[str, str] | kata.Data, height: float | None) -> None:
    guides = _guides()
    near = kata.Geometry(
        point={name: rows[2:] for name, rows in guides.point.items()},
        edge={"point": [[0, 1]]},
    )
    (expected,) = kata.render_orbit({"guides": near}, looks=[None], azimuths=[0], height_m=height, size=(120, 80))
    (shot,) = kata.render_orbit({"guides": guides}, looks=[look], azimuths=[0], height_m=height, size=(120, 80))
    assert shot.camera.value == expected.camera.value
    assert shot.images["mask"].pixels.any()
    np.testing.assert_array_equal(shot.images["mask"].pixels, expected.images["mask"].pixels)


@pytest.mark.gpu
def test_orbit_ignores_unused_polygon_vertices_even_with_explicit_target() -> None:
    points = [[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]]
    tile = kata.Geometry.polygons(points, range(4), 4)
    extra = kata.Geometry.polygons([*points, [100, 0, 0]], range(4), 4)
    (expected,) = kata.render_orbit({"tile": tile}, azimuths=[0], looks=[None], size=(64, 64))
    for target in ((0, 0, 0), None):
        (shot,) = kata.render_orbit({"tile": extra}, target=target, azimuths=[0], looks=[None], size=(64, 64))
        assert shot.camera.value == expected.camera.value
        np.testing.assert_array_equal(shot.images["mask"].pixels, expected.images["mask"].pixels)


@pytest.mark.gpu
def test_shared_orbit_uses_only_selected_pieces_across_looks() -> None:
    scene = {"guides": _guides(), "tile": _box((0.75, 0, 0), half=0.25)}
    looks = ({"only": "guides:n*"}, kata.Data({"only": "tile"}))
    a, b = kata.render_orbit(scene, azimuths=[0], looks=looks, height_m=1.4, size=(120, 80))
    assert a.camera.value == b.camera.value
    assert a.camera.value["look_at"] == (0.5, 0, 0)
    assert a.images["mask"].pixels.any()
    assert b.images["mask"].pixels.any()


@pytest.mark.gpu
@pytest.mark.parametrize("literal", ["item[1]", "item?"])
@pytest.mark.parametrize("key", ["only", "hide"])
@pytest.mark.parametrize("height", [None, 1.0])
def test_orbit_slot_patterns_treat_brackets_and_question_marks_literally(
    literal: str, key: str, height: float | None
) -> None:
    keep, omit = (literal, "item1") if key == "only" else ("item1", literal)
    scene = {keep: _box((0, 0, 0), 0.2), omit: _box((100, 0, 0))}
    look = {key: literal}
    shots = kata.render_orbit(scene, looks=[look, kata.Data(look)], azimuths=[0], height_m=height, size=(64, 64))
    for shot in shots:
        assert set(shot.shown) == {keep}
        assert shot.camera.value["look_at"] == (0, 0, 0)
        assert shot.pick(32, 32) is not None


def _tiles() -> kata.Geometry:
    points = [[x + dx, y, 0] for x in (100, 0) for dx, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
    return kata.Geometry.polygons(points, range(8), 4).replace(
        face={"region/near": [False, True], "region/far": [True, False]}
    )


@pytest.mark.gpu
@pytest.mark.parametrize("part", [_guides(), _tiles()], ids=["edges", "faces"])
def test_only_and_hide_select_regions_on_the_same_original_part(part: kata.Geometry) -> None:
    scene = {"part": part}
    look = {"only": "part:near", "hide": "part:far"}
    camera = kata.orbit_camera((0, 0, 0), height_m=1.4)
    direct = kata.render(scene, camera, look=look, size=(64, 64))
    (shot,) = kata.render_orbit(scene, looks=[look], height_m=1.4, azimuths=[0], size=(64, 64))
    assert shot.pick(32, 32) is not None
    np.testing.assert_array_equal(shot.images["mask"].pixels, direct.images["mask"].pixels)


@pytest.mark.parametrize("part", [_guides(), _tiles()], ids=["edges", "faces"])
def test_hide_removes_the_only_selected_region(part: kata.Geometry) -> None:
    with pytest.raises(ValueError, match="visible non-empty Geometry"):
        kata.render_orbit({"part": part}, looks=[{"only": "part:near", "hide": "part:near"}])


@pytest.mark.gpu
def test_empty_region_selection_does_not_expand_or_invalidate_other_selections() -> None:
    scene = {"part": _guides(), "tile": _box(), "other": _box((100, 0, 0))}
    empty = {"only": "part:near", "hide": "part:near"}
    mixed = {**empty, "only": ["part:near", "tile"]}
    blank, tile = kata.render_orbit(scene, azimuths=[0], looks=[empty, mixed], size=(64, 64))
    assert not blank.shown
    assert not blank.images["mask"].pixels.any()
    assert set(tile.shown) == {"tile"}
    assert tile.pick(32, 32) is not None
    assert blank.camera.value == tile.camera.value


@pytest.mark.gpu
@pytest.mark.parametrize("part", [_guides(), _tiles()], ids=["edges", "faces"])
@pytest.mark.parametrize(("slot", "other"), [("part", "part/ref"), ("part", "part.ref"), ("part*", "part2")])
@pytest.mark.parametrize("as_data", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_region_only_keeps_exact_slots(
    part: kata.Geometry, slot: str, other: str, *, as_data: bool, cancel: bool
) -> None:
    scene = {slot: part, other: _box((100, 0, 0), 0.2)}
    selection = {"only": f"{slot}:near"}
    if cancel:
        selection["hide"] = selection["only"]
    look = kata.Data(selection) if as_data else selection
    size = (120, 80)
    for height in (None, 1.4):
        (control,) = kata.render_orbit(
            {slot: part}, looks=[{"only": selection["only"]}], height_m=height, azimuths=[0], size=size
        )
        direct = kata.render(scene, control.camera, look=look, size=size)
        if cancel:
            with pytest.raises(ValueError, match="visible non-empty Geometry"):
                kata.render_orbit(scene, looks=[look], height_m=height, azimuths=[0], size=size)
            assert not direct.shown
            assert not direct.images["mask"].pixels.any()
        else:
            (shot,) = kata.render_orbit(scene, looks=[look], height_m=height, azimuths=[0], size=size)
            assert set(direct.shown) == set(shot.shown) == {slot}
            assert shot.camera.value == control.camera.value
            assert shot.images["mask"].pixels.any()
            np.testing.assert_array_equal(shot.images["mask"].pixels, control.images["mask"].pixels)
            np.testing.assert_array_equal(direct.images["mask"].pixels, control.images["mask"].pixels)


@pytest.mark.gpu
@pytest.mark.parametrize("pattern", ["group", "gr*/a"])
def test_region_selection_keeps_caller_patterns_and_replays_the_look(pattern: str) -> None:
    scene = {
        "part": _guides(),
        "part/marked": _guides(),
        "part/ref": _box((100, 0, 0)),
        "group/a": _box(),
        "group/b": _box(),
    }
    look = {"only": ["part:near", pattern], "hide": ["group/b", "part:far"]}
    camera = kata.orbit_camera((0, 0, 0), height_m=1.4)
    direct = kata.render(scene, camera, look=look, size=(120, 80))
    again = kata.render(scene, direct.camera, look=direct.look, size=(120, 80))
    for pic in (direct, again):
        assert set(pic.shown) == {"part", "part/marked", "group/a"}
        for slot in ("part", "part/marked"):
            guide = pic.shown[slot]
            np.testing.assert_array_equal(guide.point["id"][guide.edge["point"]], [[12, 13]])
