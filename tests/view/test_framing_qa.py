"""Tests for portrait orbit framing, `frame_camera`, perspective `image_camera`, `contact_sheet`, `compare_metrics`."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

import kata
from kata.inspect import compare_metrics, contact_sheet, frame_camera, image_camera, orbit_camera, render_orbit
from kata.kernels.camera import CameraPlane, solve_perspective_pnp
from kata.view.intersections import layer_intersections
from kata.view.overlay import intersection_overlay


def _rect_box(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    half: tuple[float, float, float] = (0.2, 0.8, 0.15),
    *,
    regions: dict[str, list[bool]] | None = None,
    landmarks: dict[str, dict[str, object]] | None = None,
) -> kata.Geometry:
    cx, cy, cz = center
    hx, hy, hz = half
    positions = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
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
    geom = kata.Geometry.polygons(positions, quads, 4)
    if regions:
        geom = geom.replace(face={f"region/{k}": np.asarray(v, dtype=bool) for k, v in regions.items()})
    if landmarks:
        geom = geom.replace(whole={"landmarks": landmarks})
    return geom


@pytest.mark.gpu
def test_portrait_render_orbit_fills_tall_subject_without_clipping() -> None:
    # Tall standing proportions (0.4 m wide x 1.6 m tall x 0.3 m deep) in a 1:2 portrait viewport.
    tall = _rect_box(center=(0.0, 0.8, 0.0), half=(0.2, 0.8, 0.15))
    shots = render_orbit(
        {"figure": tall},
        azimuths=(0.0, 45.0, 90.0),
        looks=({"shader": "clay"},),
        size=(128, 256),
    )
    assert len(shots) == 3
    for pic in shots:
        mask = pic.images["mask"].pixels
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        height_fraction = (rows[-1] - rows[0] + 1) / mask.shape[0]
        assert rows[0] > 0, "subject clipped at top"
        assert rows[-1] < mask.shape[0] - 1, "subject clipped at bottom"
        assert cols[0] > 0, "subject clipped at left"
        assert cols[-1] < mask.shape[1] - 1, "subject clipped at right"
        # Old bounding-sphere min(aspect, 1.0) bug shrank this to <45%; projected fit fills ~85-96%.
        assert height_fraction > 0.82, f"portrait fill too small: {height_fraction:.3f}"


@pytest.mark.gpu
def test_frame_camera_resolves_slot_region_and_landmarks() -> None:
    body = _rect_box(center=(0.0, 0.8, 0.0), half=(0.2, 0.8, 0.15))
    head = _rect_box(
        center=(0.0, 1.55, 0.0),
        half=(0.1, 0.12, 0.1),
        regions={"front": [True, False, False, False, False, False]},
    )
    face_id = int(head.face["id"][0])
    head = head.replace(
        whole={
            "landmarks": {
                "left_mark": {"face": face_id, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]},
                "right_mark": {"face": face_id, "triangle": 0, "barycentric": [0.0, 1.0, 0.0]},
                "top_mark": {"face": face_id, "triangle": 1, "barycentric": [0.0, 1.0, 0.0]},
            }
        }
    )
    scene = {"body": body, "head": head}

    # Slot focus frames head closely rather than the full 1.6 m body.
    head_cam = frame_camera(scene, focus="head", azimuth_deg=25.0, lens_mm=85.0, fill=0.85, aspect=1.0)
    assert math.isclose(head_cam["look_at"][1], 1.55, abs_tol=1e-5)
    head_pic = kata.render(scene, head_cam, look={"shader": "clay", "only": "head"}, size=(128, 128))
    rows = np.flatnonzero(head_pic.images["mask"].pixels.any(axis=1))
    assert 0.72 < (rows[-1] - rows[0] + 1) / 128.0 < 0.95

    # Region focus (`slot:region`) centers on the front face (z = +0.1).
    front_cam = frame_camera(scene, focus="head:front", azimuth_deg=0.0, orthographic=True, fill=0.8, aspect=1.0)
    assert math.isclose(front_cam["look_at"][2], 0.1, abs_tol=1e-5)
    assert math.isclose(front_cam["height"], 0.24 / 0.8, rel_tol=1e-5)
    assert "fov" not in front_cam

    # Landmark focus resolves barycentric `whole["landmarks"]` anchors across visible parts.
    lm_cam = frame_camera(scene, landmarks=["left_mark", "right_mark", "top_mark"], orthographic=True, fill=0.9)
    assert math.isclose(lm_cam["look_at"][2], 0.1, abs_tol=1e-5)
    assert math.isclose(lm_cam["height"], 0.24 / 0.9, rel_tol=1e-5)

    with pytest.raises(ValueError, match="fill must be in"):
        frame_camera(scene, fill=1.2)
    with pytest.raises(ValueError, match="matched no anchor"):
        frame_camera(scene, landmarks="missing_landmark")


@pytest.mark.parametrize(
    ("az", "el", "roll", "fov", "size"),
    [
        (0.0, 0.0, 0.0, 35.0, (320, 240)),
        (32.0, 14.0, -7.0, 42.0, (400, 300)),
        (-125.0, -18.0, 11.0, 28.0, (256, 512)),
    ],
)
def test_image_camera_perspective_pnp_known_and_unknown_fov(
    az: float, el: float, roll: float, fov: float, size: tuple[int, int]
) -> None:
    rng = np.random.default_rng(42)
    world_pts = rng.uniform([-0.25, 0.3, -0.25], [0.25, 1.5, 0.25], size=(8, 3))
    gt = orbit_camera([0.04, 0.9, -0.02], azimuth_deg=az, elevation_deg=el, roll_deg=roll, distance_m=2.1, fov_deg=fov)
    gt_plane = CameraPlane(gt, size)
    px = gt_plane.pixels(world_pts)[0]

    # Known FOV from 4 non-coplanar anchors.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cam_known = image_camera(
            size,
            mode="perspective",
            fov_deg=fov,
            anchors=list(zip(px[:4].tolist(), world_pts[:4].tolist(), strict=True)),
        )
    known_plane = CameraPlane(cam_known, size)
    np.testing.assert_allclose(known_plane.pixels(world_pts)[0], px, atol=1e-5)
    np.testing.assert_allclose(known_plane.eye, gt_plane.eye, atol=1e-5)

    # Joint pose + FOV estimation from 6+ non-coplanar anchors.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cam_free = image_camera(
            size,
            mode="perspective",
            anchors=list(zip(px[:7].tolist(), world_pts[:7].tolist(), strict=True)),
        )
    free_plane = CameraPlane(cam_free, size)
    assert math.isclose(cam_free["fov"], fov, rel_tol=1e-4)
    np.testing.assert_allclose(free_plane.pixels(world_pts)[0], px, atol=1e-4)


def test_image_camera_perspective_coplanar_principal_point_and_validation() -> None:
    size = (320, 240)
    # 4 coplanar points on z=0.05 with off-center principal point and lens_mm.
    planar = np.array([[-0.3, 0.2, 0.05], [0.3, 0.2, 0.05], [0.3, 0.9, 0.05], [-0.3, 0.9, 0.05]])
    pp = (180.0, 105.0)
    ox = 2.0 * pp[0] / size[0] - 1.0
    oy = 1.0 - 2.0 * pp[1] / size[1]
    gt = orbit_camera([0.0, 0.55, 0.05], azimuth_deg=20.0, elevation_deg=10.0, distance_m=1.8, lens_mm=50.0)
    gt["offset"] = [ox, oy]
    gt_plane = CameraPlane(gt, size)
    px = gt_plane.pixels(planar)[0]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = image_camera(
            size,
            mode="perspective",
            lens_mm=50.0,
            principal_point=pp,
            anchors=list(zip(px.tolist(), planar.tolist(), strict=True)),
        )
    fitted_plane = CameraPlane(fitted, size)
    np.testing.assert_allclose(fitted_plane.pixels(planar)[0], px, atol=1e-5)
    np.testing.assert_allclose(fitted["offset"], [ox, oy], atol=1e-9)

    # Validation checks.
    with pytest.raises(ValueError, match="unknown image_camera mode"):
        image_camera(size, mode="fisheye", anchors=[([0, 0], [0, 0, 0]), ([10, 10], [1, 1, 0])])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="only supported when mode='perspective'"):
        image_camera(size, fov_deg=35.0, anchors=[([0, 0], [0, 0, 0]), ([10, 10], [1, 1, 0])])
    with pytest.raises(ValueError, match="at least 4"):
        image_camera(
            size, mode="perspective", fov_deg=35.0, anchors=list(zip(px[:3].tolist(), planar[:3].tolist(), strict=True))
        )
    with pytest.raises(ValueError, match="at least 6"):
        image_camera(size, mode="perspective", anchors=list(zip(px.tolist(), planar.tolist(), strict=True)))
    planar6 = np.vstack((planar, [[0.0, 0.55, 0.05], [0.15, 0.7, 0.05]]))
    px6 = gt_plane.pixels(planar6)[0]
    with pytest.raises(ValueError, match="non-coplanar"):
        image_camera(size, mode="perspective", anchors=list(zip(px6.tolist(), planar6.tolist(), strict=True)))


def test_perspective_pnp_rejects_bools_bad_fov_collinear_pixels_and_ortho_angles() -> None:
    size = (320, 240)
    planar = np.array([[-0.3, 0.2, 0.05], [0.3, 0.2, 0.05], [0.3, 0.9, 0.05], [-0.3, 0.9, 0.05]])
    gt = orbit_camera([0.0, 0.55, 0.05], azimuth_deg=20.0, elevation_deg=10.0, distance_m=1.8, fov_deg=35.0)
    px = CameraPlane(gt, size).pixels(planar)[0]
    valid_4 = list(zip(px.tolist(), planar.tolist(), strict=True))
    np_true = np.bool_(1)

    with pytest.raises(ValueError, match="only supported when mode='orthographic'"):
        image_camera(size, mode="perspective", fov_deg=35.0, azimuth_deg=15.0, anchors=valid_4)
    with pytest.raises(ValueError, match="only supported when mode='orthographic'"):
        image_camera(size, mode="perspective", fov_deg=35.0, elevation_deg=10.0, anchors=valid_4)
    with pytest.raises(ValueError, match="only supported when mode='orthographic'"):
        image_camera(size, mode="perspective", fov_deg=35.0, roll_deg=-5.0, anchors=valid_4)

    for bad_pp in ([True, False], np.array([1, 0], dtype=np.bool_)):
        with pytest.raises(TypeError, match="finite number"):
            image_camera(size, mode="perspective", fov_deg=35.0, principal_point=bad_pp, anchors=valid_4)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="finite number"):
        image_camera(size, mode="perspective", fov_deg=35.0, anchors=[([True, False], [0.0, 0.0, 0.0]), *valid_4[1:]])
    with pytest.raises(TypeError, match="finite number"):
        image_camera(size, mode="perspective", fov_deg=35.0, anchors=[([10.0, 20.0], [True, 0.0, 0.0]), *valid_4[1:]])
    with pytest.raises(TypeError, match="finite number"):
        image_camera(size, mode="perspective", fov_deg=np_true, anchors=valid_4)  # type: ignore[arg-type]

    collinear_px = np.array([[40.0, 80.0], [100.0, 110.0], [160.0, 140.0], [220.0, 170.0]])
    with pytest.raises(ValueError, match="collinear in 2D pixels"):
        image_camera(
            size,
            mode="perspective",
            fov_deg=35.0,
            anchors=list(zip(collinear_px.tolist(), planar.tolist(), strict=True)),
        )

    for bad_fov in (0.0, -10.0, 180.0, 210.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="fov_deg"):
            solve_perspective_pnp(px, planar, size, fov_deg=bad_fov)
    for bad_bool_fov in (True, np_true):
        with pytest.raises(TypeError, match="fov_deg"):
            solve_perspective_pnp(px, planar, size, fov_deg=bad_bool_fov)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="principal_point"):
        solve_perspective_pnp(px, planar, size, fov_deg=35.0, principal_point=(True, False))
    with pytest.raises(TypeError, match="size"):
        solve_perspective_pnp(px, planar, (True, 240), fov_deg=35.0)
    with pytest.raises(TypeError, match="pixels"):
        solve_perspective_pnp(np.array([[True, False]] * 4), planar, size, fov_deg=35.0)
    with pytest.raises(TypeError, match="world"):
        solve_perspective_pnp(px, np.array([[True, False, True]] * 4), size, fov_deg=35.0)
    with pytest.raises(ValueError, match="collinear in 2D pixels"):
        solve_perspective_pnp(collinear_px, planar, size, fov_deg=35.0)


@pytest.mark.gpu
def test_contact_sheet_and_compare_metrics_exact_measurements() -> None:
    # Flat quads have uniform +Z normals, so a pure lateral shift keeps overlap normal RMSE == 0 deg.
    def _flat_square(cx: float) -> kata.Geometry:
        pts = np.array(
            [[cx - 0.2, -0.2, 0.0], [cx + 0.2, -0.2, 0.0], [cx + 0.2, 0.2, 0.0], [cx - 0.2, 0.2, 0.0]],
            dtype=np.float32,
        )
        return kata.Geometry.polygons(pts, [[0, 1, 2, 3]], 4)

    box_a = _flat_square(0.0)
    # Shift box_b right by 0.04 m (4 pixels at height=1.28 m on 128x128 ortho -> 0.01 m/px = 10 mm/px).
    box_b = _flat_square(0.04)
    cam = orbit_camera((0.0, 0.0, 0.0), height_m=1.28)
    pic_a = kata.render({"a": box_a}, cam, look={"shader": "clay"}, size=(128, 128))
    pic_b = kata.render({"b": box_b}, cam, look={"shader": "clay"}, size=(128, 128))

    # Identical renders yield exact 1.0 IoU and 0.0 errors.
    same = compare_metrics(pic_a, pic_a)
    assert same["silhouette_iou"] == pytest.approx(1.0)
    assert same["contour_chamfer_mean_px"] == pytest.approx(0.0)
    assert same["contour_chamfer_p95_px"] == pytest.approx(0.0)
    assert same["contour_chamfer_mean_mm"] == pytest.approx(0.0)
    assert same["rgb_l1"] == pytest.approx(0.0)
    assert same["masked_rgb_l1"] == pytest.approx(0.0)
    assert same["normal_mean_deg"] == pytest.approx(0.0)
    assert same["normal_rmse_deg"] == pytest.approx(0.0)
    assert same["normal_p95_deg"] == pytest.approx(0.0)
    assert "passed" not in same  # Pure measurements only (no arbitrary gates).

    # 4-px horizontal shift on a 40x40 square: overlap = 36x40 = 1440, union = 44x40 = 1760 -> IoU = 36/44 = 9/11.
    shifted = compare_metrics(pic_a, pic_b)
    assert shifted["silhouette_iou"] == pytest.approx(36.0 / 44.0, abs=0.02)
    assert shifted["a_only_ratio"] == pytest.approx(4.0 / 44.0, abs=0.02)
    assert shifted["b_only_ratio"] == pytest.approx(4.0 / 44.0, abs=0.02)
    assert shifted["contour_hausdorff_px"] == pytest.approx(4.0, abs=0.5)
    assert 1.0 < shifted["contour_chamfer_mean_px"] < 3.5
    # Ortho pixel scale = 10 mm/px -> chamfer_mm == chamfer_px * 10.
    assert shifted["contour_chamfer_mean_mm"] == pytest.approx(shifted["contour_chamfer_mean_px"] * 10.0, rel=1e-4)
    assert shifted["masked_rgb_rmse"] > shifted["rgb_rmse"] > 0.0
    assert shifted["normal_rmse_deg"] == pytest.approx(0.0, abs=1e-3)

    # Rotating the quad geometry by 30 deg around Y rotates its world-space normal by 30 deg.
    angle = math.radians(30.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rot_y = np.array([[cos_a, 0.0, sin_a], [0.0, 1.0, 0.0], [-sin_a, 0.0, cos_a]], dtype=np.float32)
    tilted_pts = box_a.point["position"] @ rot_y.T
    box_tilted = kata.Geometry.polygons(tilted_pts, [[0, 1, 2, 3]], 4)
    tilted = kata.render({"a": box_tilted}, cam, look={"shader": "clay"}, size=(128, 128))
    rot_m = compare_metrics(pic_a, tilted)
    assert rot_m["normal_valid_px"] > 0
    assert rot_m["normal_mean_deg"] == pytest.approx(30.0, abs=0.25)
    assert rot_m["normal_rmse_deg"] == pytest.approx(30.0, abs=0.25)
    assert rot_m["normal_p95_deg"] == pytest.approx(30.0, abs=0.25)
    assert rot_m["normal_max_deg"] == pytest.approx(30.0, abs=0.25)

    # Raw Image pair reports RGB metrics without requiring foreground/normal buffers.
    img_m = compare_metrics(pic_a.images["color"], pic_b.images["color"])
    assert img_m["rgb_l1"] == pytest.approx(shifted["rgb_l1"])
    assert img_m["silhouette_iou"] is None
    assert img_m["normal_rmse_deg"] is None


@pytest.mark.gpu
def test_contact_sheet_layout_and_control_char_sanitization() -> None:
    pts = np.array([[-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0.2, 0.2, 0.0], [-0.2, 0.2, 0.0]], dtype=np.float32)
    box_a = kata.Geometry.polygons(pts, [[0, 1, 2, 3]], 4)
    cam = orbit_camera((0.0, 0.0, 0.0), height_m=1.28)
    pic_a = kata.render({"a": box_a}, cam, look={"shader": "clay"}, size=(128, 128))
    pic_b = kata.render({"b": box_a}, cam, look={"shader": "flat"}, size=(128, 128))

    sheet = contact_sheet(
        [pic_a, pic_b, kata.compare_images(pic_a, pic_b, mode="silhouette")],
        cols=2,
        labels=["Ref A", "Shift B", "Silhouette"],
        title="QA Grid",
        pad_px=6,
    )
    assert sheet.colorspace == "srgb"
    assert sheet.pixels.dtype == np.uint8
    assert sheet.pixels.shape == (26 + 2 * (128 + 20) + 3 * 6, 2 * 128 + 3 * 6, 3)

    # Control characters (C0 / DEL) in title or labels are sanitized rather than failing SVG XML parsing.
    ctrl_sheet = contact_sheet(
        [pic_a, pic_b],
        cols=2,
        labels=["bel\x07nul\x00esc\x1b", "del\x7ftab\tcr\r"],
        title="QA\x07Title\x00\x1b",
    )
    assert ctrl_sheet.colorspace == "srgb"
    assert ctrl_sheet.pixels.dtype == np.uint8

    with pytest.raises(ValueError, match="at least one"):
        contact_sheet([])
    with pytest.raises(ValueError, match="labels length"):
        contact_sheet([pic_a, pic_b], labels=["only_one"])


def test_top_level_and_spec_exports_for_new_helpers() -> None:
    assert kata.frame_camera is frame_camera
    assert kata.compare_metrics is compare_metrics
    api_names = {entry["name"] for entry in kata.spec("api")["functions"]}
    assert {"kata.frame_camera", "kata.compare_metrics", "kata.inspect.contact_sheet"} <= api_names
    assert kata.spec("frame_camera")["name"] == "kata.frame_camera"
    assert kata.spec("compare_metrics")["name"] == "kata.compare_metrics"
    assert kata.spec("contact_sheet")["name"] == "kata.inspect.contact_sheet"


@pytest.mark.gpu
def test_study_layers_reports_hidden_crossing_and_locks_framing() -> None:
    lower = kata.Geometry.polygons([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2, 3]], 4, face_ids=[27])
    through = kata.Geometry.polygons([[0.25, -1, -0.5], [0.25, 1, -0.5], [0.25, 0, 0.5]], [[0, 1, 2]], face_ids=[92])
    occluder = lower.replace(point={"position": lower.point["position"] * 1.5 + [0, 0, 1]})
    scene = {"lower": lower, "through": through, "occluder": occluder}
    views = {"Front": (0.0, 0.0), "Three-quarter": (30.0, 15.0)}
    result = kata.study_layers(scene, ["lower", "through"], views=views, size=(96, 80))
    report = result["report"]
    assert report["cross_length"] == pytest.approx(1.0)
    assert len(report["segments"]) == 2
    assert {tuple(segment["face_ids"]) for segment in report["segments"]} == {(27, 92)}
    assert all(
        segment["slots"] == ["lower", "through"] and segment["kind"] == "cross" for segment in report["segments"]
    )
    assert not report["points"]
    assert not report["coplanar"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    front = result["views"]["Front"]
    camera = result["framing"]["cameras"]["Front"]
    (px, py), _ = CameraPlane(camera, (96, 80)).pixels([0.25, 0.0, 0.0])
    x, y = int(px), int(py)
    hit = front["context"].pick(x, y)
    assert hit is not None
    assert hit["slot"] == "occluder"
    r, g, b = front["lines"].pixels[y, x, :3].astype(int)
    assert r - max(g, b) > 100
    assert result["sheet"].pixels.shape[0] > 2 * 80

    stored = json.loads(json.dumps(result["framing"], allow_nan=False))
    moved = lower.replace(point={"position": lower.point["position"] + [4, 0, 0]})
    retake = kata.study_layers(
        scene | {"lower": moved}, ["lower", "through"], views=views, framing=stored, size=(32, 32)
    )
    assert retake["framing"] == stored
    assert retake["report"]["cross_length"] == 0.0
    for name, view in retake["views"].items():
        for picture in (view["context"], view["group"], view["clay"], *view["solo"].values()):
            assert picture.camera.to_plain() == stored["cameras"][name]
            assert picture.images["color"].pixels.shape[:2] == (80, 96)
    with pytest.raises(ValueError, match="camera names"):
        kata.study_layers(scene, ["lower"], views={"Back": (180.0, 0.0)}, framing=stored)


@pytest.mark.gpu
def test_study_group_color_survives_slot_changes_and_context_is_measured() -> None:
    fixed = _rect_box(half=(0.25, 0.25, 0.25))
    other = _rect_box(center=(-1, 0, 0), half=(0.25, 0.25, 0.25))
    scene = {"層": fixed, "a": other}
    views = {"Front": (0.0, 0.0)}
    full = kata.study_layers(scene, ["a", "層"], views=views, size=(96, 80))
    reduced = kata.study_layers(scene, ["層"], views=views, framing=full["framing"])
    a, b = (study["views"]["Front"]["group"].images["color"].pixels for study in (full, reduced))
    (x, y), _ = CameraPlane(full["framing"]["cameras"]["Front"], (96, 80)).pixels([0.0, 0.0, 0.25])
    np.testing.assert_array_equal(a[int(y), int(x)], b[int(y), int(x)])
    (x_other, y_other), _ = CameraPlane(full["framing"]["cameras"]["Front"], (96, 80)).pixels([-1.0, 0.0, 0.25])
    assert not np.array_equal(a[int(y), int(x)], a[int(y_other), int(x_other)])
    # Changing selection leaves the other surface in context and in the report.
    shifted = other.replace(point={"position": other.point["position"] + [0.8, 0, 0.125]})
    intersected = kata.study_layers(scene | {"a": shifted}, ["層"], views=views, framing=full["framing"])
    assert intersected["report"]["cross_length"] > 0
    assert all(row["slots"] == ["a", "層"] for row in intersected["report"]["segments"])


def test_intersection_overlay_clips_perspective_behind_near_plane() -> None:
    image = kata.Image(np.zeros((64, 64, 3), dtype=np.uint8), "srgb")
    camera = {"position": [0, 0, 0], "look_at": [0, 0, -1], "fov": 90, "near": 1, "far": 5}
    overlay = intersection_overlay(
        image,
        camera,
        [
            {"p0": [-1.6, 0, 0.5], "p1": [1, 0, -2], "kind": "cross"},
            {"p0": [-0.1, 0.5, -0.5], "p1": [0.1, 0.5, 0.5], "kind": "edge"},
            {"p0": [-1, 1, -8], "p1": [1, 1, -7], "kind": "edge"},
            {"p0": [-4, -0.5, -2], "p1": [1, -0.5, -2], "kind": "edge"},
        ],
    ).pixels[..., :3]
    assert np.flatnonzero(overlay[32, :, 0]).tolist() == list(range(30, 48))
    assert np.all(overlay[32, 32:48, 0] > overlay[32, 32:48, 1])
    assert overlay[40, 0, 0] > overlay[40, 0, 1] > overlay[40, 0, 2]
    assert not overlay[:30].any()


def test_layer_report_omits_fan_contacts_inside_coplanar_area() -> None:
    quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 4, face_ids=[29])
    report = layer_intersections({"a": quad, "b": quad}, ["b"])
    assert report == {
        "segments": [],
        "cross_length": 0.0,
        "coplanar": [{"slots": ["a", "b"], "face_ids": [29, 29]}],
        "points": [],
    }


@pytest.mark.gpu
def test_study_layers_frames_geometry_inside_the_default_near_distance() -> None:
    small = _rect_box(half=(0.0005, 0.0005, 0.0005))
    study = kata.study_layers({"small": small}, ["small"], views={"Front": (0.0, 0.0)}, size=(48, 48))
    mask = study["views"]["Front"]["clay"].images["mask"].pixels
    assert mask[24, 24]


@pytest.mark.gpu
def test_study_layers_ignores_unreferenced_points_behind_camera_and_is_exported() -> None:
    assert "study_layers" in kata.inspect.__all__
    corners = [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]
    clean = kata.Geometry.polygons(corners, [[0, 1, 2, 3]], 4)
    stray = kata.Geometry.polygons([*corners, [0.0, 0.0, 100.0]], [[0, 1, 2, 3]], 4)
    expected = kata.study_layers({"panel": clean}, ["panel"], views={"Front": (0.0, 0.0)}, size=(48, 48))
    study = kata.study_layers({"panel": stray}, ["panel"], views={"Front": (0.0, 0.0)}, size=(48, 48))
    assert study["framing"] == expected["framing"]
    assert study["views"]["Front"]["clay"].images["mask"].pixels[24, 24]
