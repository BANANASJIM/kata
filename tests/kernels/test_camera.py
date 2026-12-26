"""Unit tests for pure-NumPy camera projection, unprojection, rays, and same-bundle warping."""

from __future__ import annotations

import numpy as np
import pytest

import kata
from kata.kernels.camera import (
    CameraPlane,
    closest_sight_lines,
    resize_image,
    same_bundle_homography,
    warp_image,
)


@pytest.mark.parametrize(
    "camera",
    [
        kata.orbit_camera([0.1, 0.2, -0.3], azimuth_deg=35.0, elevation_deg=15.0, roll_deg=12.0, height_m=0.8),
        kata.orbit_camera([0.1, 0.2, -0.3], azimuth_deg=-40.0, elevation_deg=-20.0, distance_m=1.7, fov_deg=42.0),
        kata.orbit_camera([0.0, 0.5, 0.0], elevation_deg=90.0, height_m=0.5),
        {**kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.6), "offset": [0.15, -0.1]},
        {**kata.orbit_camera([0.0, 0.0, 0.0], distance_m=1.5, fov_deg=35.0), "crop": [0.2, 0.1, 0.5, 0.6]},
        {**kata.orbit_camera([0.0, 0.0, 0.0], height_m=0.6, aspect=1.5)},
        {"position": [0.0, 0.0, 2.0], "direction": [20.0, -10.0], "fov": 40.0},
    ],
)
def test_camera_plane_projects_unprojects_and_rays_roundtrip(camera: dict[str, object]) -> None:
    size = (320, 200)
    plane = CameraPlane(camera, size)
    rng = np.random.default_rng(7)
    pts = rng.uniform(-0.2, 0.2, size=(12, 3))
    px, depth = plane.pixels(pts)
    recovered = plane.unproject(px, depth)
    np.testing.assert_allclose(recovered, pts, atol=1e-11)

    starts, dirs = plane.pixel_rays(px)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)
    assert np.all(dirs @ plane.forward > 0.0)
    if not plane.parallel:
        np.testing.assert_allclose(starts, np.broadcast_to(plane.eye, starts.shape), atol=1e-11)
    # Points along each ray project back to the same pixel.
    along = starts + dirs * np.linspace(0.5, 2.5, len(pts))[:, None]
    reproj, _ = plane.pixels(along)
    np.testing.assert_allclose(reproj, px, atol=1e-10)


@pytest.mark.parametrize("projective", [False, True])
def test_same_bundle_ortho_homography_zoom_pan_and_roll(*, projective: bool) -> None:
    ref_size = (600, 800)
    dst_size = (320, 240)
    ref_cam = kata.orbit_camera([0.0, 0.9, 0.0], azimuth_deg=25.0, elevation_deg=5.0, height_m=1.8)
    dst_cam = kata.orbit_camera([0.12, 1.35, -0.05], azimuth_deg=25.0, elevation_deg=5.0, roll_deg=30.0, height_m=0.35)
    ref_plane = CameraPlane(ref_cam, ref_size)
    dst_plane = CameraPlane(dst_cam, dst_size)
    if projective:
        projection = dst_plane.projection.copy()
        projection[3, :2] = [0.4, -0.6]
        dst_plane = CameraPlane({"view": dst_plane.view, "projection": projection}, dst_size)
    homography = same_bundle_homography(ref_plane, dst_plane)

    rng = np.random.default_rng(42)
    world = rng.uniform([-0.3, 0.5, -0.3], [0.3, 1.6, 0.3], size=(20, 3))
    dst_px, _ = dst_plane.pixels(world)
    ref_px, _ = ref_plane.pixels(world)
    mapped = np.c_[dst_px, np.ones(len(dst_px))] @ homography.T
    mapped_xy = mapped[:, :2] / mapped[:, 2:3]
    np.testing.assert_allclose(mapped_xy, ref_px, atol=1e-10)

    # Verify image warp places a bright feature at the expected destination pixel.
    ref_img = np.full((ref_size[1], ref_size[0], 3), 20, dtype=np.uint8)
    target_world = np.array([[0.12, 1.35, -0.05]])
    rx, ry = ref_plane.pixels(target_world)[0][0]
    cx, cy = round(rx), round(ry)
    ref_img[cy - 6 : cy + 7, cx - 6 : cx + 7] = [240, 60, 10]
    warped = warp_image(ref_img, homography, dst_size, fill=(5, 5, 5))
    assert warped.shape == (dst_size[1], dst_size[0], 3)
    dx, dy = dst_plane.pixels(target_world)[0][0]
    assert int(warped[int(dy), int(dx), 0]) > 220


def test_same_bundle_perspective_homography_and_behind_mask() -> None:
    eye = [0.0, 1.2, 2.5]
    ref_size = (400, 300)
    dst_size = (200, 200)
    ref_cam = {"position": eye, "look_at": [0.0, 1.2, 0.0], "up": [0.0, 1.0, 0.0], "fov": 50.0}
    dst_cam = {"position": eye, "look_at": [0.3, 1.35, 0.0], "up": [0.0, 1.0, 0.0], "fov": 22.0}
    ref_plane = CameraPlane(ref_cam, ref_size)
    dst_plane = CameraPlane(dst_cam, dst_size)
    homography = same_bundle_homography(ref_plane, dst_plane)

    world = np.array([[0.0, 1.2, 0.0], [0.3, 1.35, 0.2], [0.15, 1.1, -0.4], [-0.1, 1.4, 0.5]])
    dst_px, _ = dst_plane.pixels(world)
    ref_px, _ = ref_plane.pixels(world)
    mapped = np.c_[dst_px, np.ones(len(dst_px))] @ homography.T
    assert np.all(mapped[:, 2] > 0.0)
    np.testing.assert_allclose(mapped[:, :2] / mapped[:, 2:3], ref_px, atol=1e-10)

    # Looking in the opposite direction from the same eye masks out pixels behind ref_plane.
    back_cam = {"position": eye, "look_at": [0.0, 1.2, 5.0], "up": [0.0, 1.0, 0.0], "fov": 40.0}
    back_h = same_bundle_homography(ref_plane, CameraPlane(back_cam, (32, 32)))
    ref_img = np.full((300, 400, 3), 200, dtype=np.uint8)
    warped = warp_image(ref_img, back_h, (32, 32), fill=(7, 8, 9))
    assert np.all(warped == np.array([7, 8, 9], dtype=np.uint8))


def test_same_bundle_homography_tolerances_and_refusals() -> None:
    size = (128, 128)
    ortho_a = CameraPlane(kata.orbit_camera([0, 0, 0], azimuth_deg=0.0, height_m=1.0), size)
    ortho_close = CameraPlane(kata.orbit_camera([0, 0, 0], azimuth_deg=0.4, height_m=0.5), size)
    ortho_far = CameraPlane(kata.orbit_camera([0, 0, 0], azimuth_deg=0.6, height_m=0.5), size)
    assert same_bundle_homography(ortho_a, ortho_close).shape == (3, 3)
    with pytest.raises(ValueError, match="differs from the render camera"):
        same_bundle_homography(ortho_a, ortho_far)

    persp_a = CameraPlane(kata.orbit_camera([0, 0, 0], distance_m=2.0, fov_deg=40.0), size)
    persp_close = CameraPlane(
        {"position": [0.0, 5e-5, 2.0], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "fov": 25.0}, size
    )
    persp_far = CameraPlane(
        {"position": [0.0, 2e-4, 2.0], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "fov": 25.0}, size
    )
    assert same_bundle_homography(persp_a, persp_close).shape == (3, 3)
    with pytest.raises(ValueError, match="eye differs"):
        same_bundle_homography(persp_a, persp_far)

    with pytest.raises(ValueError, match="matching projection types"):
        same_bundle_homography(ortho_a, persp_a)


def test_resize_image_identity_and_scaling() -> None:
    img = np.full((32, 48, 3), [12, 34, 56], dtype=np.uint8)
    img[10:22, 16:32] = [200, 100, 50]
    np.testing.assert_array_equal(resize_image(img, (48, 32)), img)
    up = resize_image(img, (96, 64))
    assert up.shape == (64, 96, 3)
    np.testing.assert_array_equal(up[0, 0], [12, 34, 56])
    np.testing.assert_array_equal(up[32, 48], [200, 100, 50])


def test_camera_plane_infers_aspect_validates_fields_and_ortho_range() -> None:
    # Matrix camera without explicit `aspect` infers aspect from `projection` and applies fill(size).
    base = CameraPlane(kata.orbit_camera([0.0, 0.0, 0.0], height_m=1.0, aspect=1.0), (160, 160))
    no_aspect = CameraPlane({"view": base.view, "projection": base.projection}, (320, 160))
    with_aspect = CameraPlane({"view": base.view, "projection": base.projection, "aspect": 1.0}, (320, 160))
    np.testing.assert_allclose(no_aspect.projection, with_aspect.projection, atol=1e-12)
    assert no_aspect.projection[0, 0] == pytest.approx(base.projection[0, 0] * 0.5)

    # Unsupported or conflicting camera fields are explicitly refused.
    for bad_cam in (
        {"view": base.view, "projection": base.projection, "fov": 35.0},
        {"view": base.view, "projection": base.projection, "orbit": [10.0, 0.0]},
        {"view": base.view, "projection": base.projection, "clip": "gl"},
        {**kata.orbit_camera([0, 0, 0], height_m=1.0), "orbit": [10.0, 0.0]},
        {**kata.orbit_camera([0, 0, 0], height_m=1.0), "matrix": np.eye(4).tolist()},
        {**kata.orbit_camera([0, 0, 0], height_m=1.0), "clip": "reversed"},
    ):
        with pytest.raises(ValueError, match="unsupported camera field"):
            CameraPlane(bad_cam, (128, 128))

    # Ortho near/far reject NaN, Inf, and bool; default far stays +100.0 (matching kata-view).
    ortho_base = kata.orbit_camera([0.0, 0.0, 0.0], height_m=1.0)
    for key in ("near", "far"):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="finite"):
                CameraPlane({**ortho_base, key: bad_val}, (128, 128))
        with pytest.raises(TypeError, match="finite number"):
            CameraPlane({**ortho_base, key: True}, (128, 128))

    ortho_near = CameraPlane({**ortho_base, "near": 0.09}, (128, 128))
    assert ortho_near.projection[2, 2] == pytest.approx(1.0 / (0.09 - 100.0))
    assert ortho_near.projection[2, 3] == pytest.approx(0.09 / (0.09 - 100.0))
    with pytest.raises(ValueError, match="must exceed"):
        CameraPlane({**ortho_base, "near": 150.0}, (128, 128))


def test_closest_sight_lines_require_matching_rays_and_measure_parallel_gaps() -> None:
    origins = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    direction = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    other = np.array([[0.003, 0.004, 1.0], [-0.004, 0.003, 3.0]])
    with pytest.raises(ValueError, match="matching"):
        closest_sight_lines((origins, direction), (other[:1], direction[:1]))
    _, gaps, angles = closest_sight_lines((origins, direction), (other, direction * [[1], [-1]]))
    np.testing.assert_allclose(gaps, 0.005, atol=1e-12)
    np.testing.assert_array_equal(angles, 0.0)


def test_projective_parallel_horizon_has_no_finite_ray() -> None:
    projection = np.diag([1.0, 1.0, -1.0, 1.0])
    projection[3, 0] = 2.0
    plane = CameraPlane({"view": np.eye(4), "projection": projection}, (200, 200))
    with pytest.raises(ValueError, match="singular at a requested pixel"):
        plane.pixel_rays([[150.0, 100.0]])


@pytest.mark.parametrize("shear_y", [0.5, 0.0])
def test_mixed_camera_directions_ignore_homogeneous_scale(shear_y: float) -> None:
    projection = np.diag([10.0, 10.0, -1.0, 1.0])
    projection[:2, 2] = [0.5, shear_y]
    projection[3, :2] = [1, -1]
    size = (400, 400)
    camera = {"view": np.eye(4), "projection": projection, "aspect": 1.0}
    reference = CameraPlane(camera, size)
    xyz = np.array([[0.01, -0.03, -0.06], [0.02, 0.03, -0.04]])
    for scale in (1e-8, 1e-14, 1e8):
        plane = CameraPlane({**camera, "projection": scale * projection}, size)
        assert plane.parallel == reference.parallel
        np.testing.assert_allclose(plane.view, reference.view, atol=1e-12)
        pixels, depth = plane.pixels(xyz)
        np.testing.assert_allclose(pixels, reference.pixels(xyz)[0], atol=1e-10)
        np.testing.assert_allclose(plane.unproject(pixels, depth), xyz, atol=1e-12)


def test_matrix_camera_requires_invertible_affine_view_and_invertible_projection() -> None:
    projection = np.diag([10.0, 10.0, -1.0, 1.0])
    view = np.eye(4)
    view[3, 0] = 0.25
    with pytest.raises(ValueError, match="last row"):
        CameraPlane({"view": view, "projection": projection}, (400, 400))
    singular = np.eye(4)
    singular[1] = singular[0]
    with pytest.raises(ValueError, match=r"view.*singular"):
        CameraPlane({"view": singular, "projection": projection}, (400, 400))
    with pytest.raises(ValueError, match=r"projection.*singular"):
        CameraPlane({"view": np.eye(4), "projection": singular, "aspect": 1.0}, (400, 400))


def test_reflected_view_resolves_to_right_handed_camera() -> None:
    view = np.diag([-1.0, 1.0, 1.0, 1.0])
    projection = np.diag([10.0, 10.0, -1.0, 1.0])
    plane = CameraPlane({"view": view, "projection": projection}, (400, 400))
    assert np.linalg.det(plane.view[:3, :3]) == pytest.approx(1)
    np.testing.assert_allclose(plane.matrix, projection @ view, atol=1e-12)


def test_depth_reflection_preserves_ray_order_across_factorizations() -> None:
    view = np.diag([1.0, 1.0, -1.0, 1.0])
    projection = np.diag([10.0, 10.0, -1.0, 1.0])
    for v, p in ((view, projection), (np.eye(4), projection @ view)):
        plane = CameraPlane({"view": v, "projection": p}, (400, 400))
        np.testing.assert_allclose(plane.center_ray, [0.0, 0.0, 1.0], atol=1e-12)
