"""Tests for `kata.inspect`: orbit cameras, image comparison, orbit sweeps, contact sheets, and offline review HTML."""

from __future__ import annotations

import base64
import json
import math
import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import source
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


def test_orbit_camera_geometry_poles_lens_and_roll() -> None:
    target = (0.1, 0.8, -0.2)
    front = kata.orbit_camera(target, azimuth_deg=0.0, elevation_deg=0.0, distance_m=2.0)
    assert set(front) == {"position", "look_at", "up", "fov", "aspect"}
    assert np.allclose(front["position"], [0.1, 0.8, 1.8])
    assert np.allclose(front["look_at"], target)
    assert np.allclose(front["up"], [0.0, 1.0, 0.0])
    assert math.isclose(front["fov"], 35.0)
    assert math.isclose(front["aspect"], 1.0)

    right = kata.orbit_camera(target, azimuth_deg=90.0, elevation_deg=0.0, distance_m=2.0)
    assert np.allclose(right["position"], [2.1, 0.8, -0.2], atol=1e-12)
    assert np.allclose(right["up"], [0.0, 1.0, 0.0], atol=1e-12)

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


def test_contact_sheet_layout_mixed_sizes_and_validation() -> None:
    t0 = kata.Image(np.full((10, 12, 3), [255, 0, 0], dtype=np.uint8), "srgb")
    t1 = kata.Image(np.full((10, 12, 3), [0, 255, 0], dtype=np.uint8), "srgb")
    t2 = kata.Image(np.full((6, 8, 3), [0, 0, 255], dtype=np.uint8), "srgb")
    t3 = kata.Image(np.full((10, 12, 3), [255, 255, 0], dtype=np.uint8), "srgb")
    t4 = kata.Image(np.full((10, 12, 3), [0, 255, 255], dtype=np.uint8), "srgb")

    bg = (10, 20, 30)
    sheet = kata.contact_sheet([t0, t1, t2, t3, t4], columns=3, pad=2, background=bg)
    assert sheet.pixels.shape == (2 * 10 + 3 * 2, 3 * 12 + 4 * 2, 3)
    assert tuple(sheet.pixels[0, 0]) == bg
    assert tuple(sheet.pixels[2, 2]) == (255, 0, 0)
    # Centered smaller tile t2 in row 0, col 2: y0 = 2 + (10 - 6)//2 = 4, x0 = 2 + 2*(12 + 2) + (12 - 8)//2 = 32.
    assert tuple(sheet.pixels[4, 32]) == (0, 0, 255)
    assert tuple(sheet.pixels[2, 30]) == bg
    # Empty trailing cell in row 1, col 2 stays background.
    assert tuple(sheet.pixels[14, 34]) == bg

    # Fewer tiles than columns trims sheet width to actual tile count.
    two_sheet = kata.contact_sheet([t0, t1], columns=4, pad=0)
    assert two_sheet.pixels.shape == (10, 24, 3)

    with pytest.raises(ValueError, match="at least one image"):
        kata.contact_sheet([])
    with pytest.raises(ValueError, match="columns"):
        kata.contact_sheet([t0], columns=0)
    with pytest.raises(ValueError, match="pad"):
        kata.contact_sheet([t0], pad=-1)
    with pytest.raises(ValueError, match="background"):
        kata.contact_sheet([t0], background=(0, 0, 256))


def test_write_review_html_offline_xss_safe_and_controls(tmp_path: Path) -> None:
    img_a = kata.Image(np.full((16, 16, 3), [220, 40, 40], dtype=np.uint8), "srgb")
    img_b = kata.Image(np.full((16, 16, 3), [40, 180, 220], dtype=np.uint8), "srgb")
    evil = '</script><script>alert("xss")</script><img src=x onerror=alert(1)>'

    out = kata.write_review_html(
        [
            {
                "a": img_a,
                "b": img_b,
                "label": f"Angle 0 {evil}",
                "group": f"grp-{evil}",
                "label_a": "Baseline",
                "label_b": "Candidate",
                "notes": f"Notes {evil}",
            },
            {
                "a": img_b,
                "label": "Solo View",
                "group": "solo",
            },
        ],
        tmp_path / "nested" / "review.html",
        title=f"Review {evil}",
    )
    assert out == tmp_path / "nested" / "review.html"
    assert out.is_file()
    content = out.read_text(encoding="utf-8")

    # Zero external links or network dependencies.
    assert "http://" not in content
    assert "https://" not in content
    assert "<link " not in content
    assert "<script src=" not in content

    # XSS payloads must never appear raw in HTML or script blocks.
    assert "</script><script>" not in content
    assert "<img src=x onerror=alert(1)>" not in content
    assert "&lt;/script&gt;" in content

    # Extract embedded JSON payload and verify valid base64 PNG images.
    match = re.search(r"const PLATES = (\[.*?\]);", content, re.DOTALL)
    assert match is not None
    plates_data = json.loads(match.group(1))
    assert len(plates_data) == 2
    assert plates_data[0]["label"] == f"Angle 0 {evil}"
    assert plates_data[0]["bSrc"] is not None
    assert plates_data[0]["overlaySrc"] is not None
    assert plates_data[1]["bSrc"] is None
    assert plates_data[1]["overlaySrc"] is None
    for uri in (plates_data[0]["aSrc"], plates_data[0]["bSrc"], plates_data[0]["overlaySrc"], plates_data[1]["aSrc"]):
        assert uri.startswith("data:image/png;base64,")
        decoded = base64.b64decode(uri.split(",", 1)[1])
        assert decoded[:8] == b"\x89PNG\r\n\x1a\n"

    # Interactive control hooks and JS edge-case guards are wired.
    for token in (
        "Space",
        "ArrowLeft",
        "ArrowRight",
        "overlaySlider",
        "keepZoom",
        "groupPills",
        "wheel",
        "pointerdown",
        "event.ctrlKey || event.metaKey || event.altKey",
        'removeAttribute("src")',
        "group: null",
    ):
        assert token in content

    # Placeholder tokens in title must not be re-expanded into HTML headings or <title>.
    placeholder_out = kata.write_review_html(
        [{"a": img_a, "b": img_b, "label": "p1", "group": "All"}],
        tmp_path / "placeholder.html",
        title="Bug __PLATES_JSON__ Test",
    )
    placeholder_html = placeholder_out.read_text(encoding="utf-8")
    assert "<title>Bug __PLATES_JSON__ Test</title>" in placeholder_html
    assert "<h1>Bug __PLATES_JSON__ Test</h1>" in placeholder_html

    with pytest.raises(ValueError, match="at least one plate"):
        kata.write_review_html([], tmp_path / "empty.html")
    with pytest.raises(ValueError, match="unknown key"):
        kata.write_review_html([{"a": img_a, "bogus": 1}], tmp_path / "bad.html")
    with pytest.raises(ValueError, match="requires key 'a'"):
        kata.write_review_html([{"label": "missing"}], tmp_path / "missing.html")


def test_top_level_exports_and_spec_api() -> None:
    expected = {
        "kata.orbit_camera",
        "kata.compare_images",
        "kata.render_orbit",
        "kata.contact_sheet",
        "kata.write_review_html",
    }
    api_names = {entry["name"] for entry in kata.spec("api")["functions"]}
    assert expected <= api_names
    found = kata.spec("orbit_camera")
    assert found["name"] == "kata.orbit_camera"
    assert "azimuth_deg" in found["signature"]
    search_hits = {entry["name"] for entry in kata.spec(search="orbit")["api"]}
    assert {"kata.orbit_camera", "kata.render_orbit"} <= search_hits


@pytest.mark.gpu
def test_render_orbit_poles_compare_contact_sheet_and_html(tmp_path: Path) -> None:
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

    # Compose Picture objects directly into compare_images, contact_sheet, and write_review_html.
    triptych = kata.compare_images(default_shots[0], zebra_shots[0], mode="triptych")
    assert triptych.pixels.shape == (48, 144, 3)

    sheet = kata.contact_sheet(shots, columns=4, pad=2)
    assert sheet.pixels.shape == (2 * 48 + 3 * 2, 4 * 48 + 5 * 2, 3)

    html_path = kata.write_review_html(
        [{"a": default_shots[i], "b": zebra_shots[i], "label": f"az {i * 90}", "group": "orbit"} for i in range(4)],
        tmp_path / "orbit_review.html",
        title="Orbit Sweep Review",
    )
    assert html_path.is_file()
    assert "data:image/png;base64," in html_path.read_text(encoding="utf-8")

    # Sub-meter mesh auto-framing uses true bounding radius instead of clamping to 0.5 m.
    tiny_values = {"prop/tiny": _box(center=(0.0, 0.0, 0.0), half=0.05)}
    tiny_shots = kata.render_orbit(tiny_values, azimuths=(0.0,), looks=({"shader": "clay"},), size=(64, 64))
    tiny_cam_pos = np.array(tiny_shots[0].camera.value["view"])
    # Distance from origin for a 0.10 m cube (radius=0.0866 m) at 35 deg FOV should be ~0.30 m, not ~1.75 m.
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
