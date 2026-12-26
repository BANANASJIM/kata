"""Picture comparisons use measured channels even when the display is opaque."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

import kata

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def _picture(width: int, **channels: ArrayLike) -> kata.Picture:
    images = {key: kata.Image(np.asarray(data), "linear") for key, data in channels.items()}
    images["color"] = kata.Image(np.zeros((1, width, 3), dtype=np.uint8))
    return kata.Picture(images, kata.Data(), kata.Data(), {}, b"", kata.Data())


def test_silhouette_prefers_part_ids_and_falls_back_to_finite_depth() -> None:
    a = _picture(4, id=[[[0, -1], [2, 0], [-1, 0], [-1, -1]]], depth=[[np.inf, np.inf, 0, 0]])
    b = _picture(4, depth=[[0, np.inf, -1, np.nan]])
    panel = kata.compare_images(a, b, mode="silhouette")
    np.testing.assert_array_equal(panel.pixels[0], [[255, 255, 255], [255, 0, 0], [0, 255, 255], [28, 28, 32]])


def test_normal_angle_ramp_normalizes_signed_vectors_and_saturates() -> None:
    angles = np.radians([0, 1, 15, 30, 180])
    directions = np.column_stack((-np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    a = _picture(5, depth=[[1] * 5], normal=[[[-2, 0, 0]] * 5])
    b = _picture(5, depth=[[1] * 5], normal=[directions * 3])
    panel = kata.compare_images(a, b, mode="normal", max_angle_deg=30).pixels[0]
    np.testing.assert_array_equal(panel[0], [255, 255, 255])
    assert np.all(panel[0, 1:] > panel[1, 1:])
    assert np.all(panel[1, 1:] > panel[2, 1:])
    np.testing.assert_array_equal(panel[2], [255, 176, 0])
    np.testing.assert_array_equal(panel[3], [220, 20, 60])
    np.testing.assert_array_equal(panel[4], panel[3])
    triptych = kata.compare_images(a, b, overlay="normal")
    np.testing.assert_array_equal(triptych.pixels[0, -3], panel[3])


def test_identical_normals_stay_white_even_at_a_tiny_angle_scale() -> None:
    pic = _picture(1, depth=[[1]], normal=[[[1, 1, 0]]])
    panel = kata.compare_images(pic, pic, mode="normal", max_angle_deg=1e-6)
    np.testing.assert_array_equal(panel.pixels[0, 0], [255, 255, 255])


def test_normal_ignores_invalid_vectors_without_warnings() -> None:
    a = _picture(4, depth=[[1] * 4], normal=np.array([[[0, 0, 0], [np.nan, 1, 0], [1, 0, 0], [1, 0, 0]]]))
    b = _picture(4, depth=[[1, 1, 1, np.inf]], normal=np.array([[[0, 0, 1], [1, 0, 0], [0, np.inf, 0], [0, 0, 1]]]))
    with np.errstate(all="raise"):
        panel = kata.compare_images(a, b, mode="normal")
    np.testing.assert_array_equal(panel.pixels[0], [[28, 28, 32]] * 4)


@pytest.mark.parametrize("angle", [True, False, "15", np.bool_(1), 0, -1, math.nan, math.inf, -math.inf])
def test_max_angle_must_be_a_positive_finite_number(angle: float) -> None:
    pic = _picture(1, depth=[[1]], normal=[[[0, 0, 1]]])
    error = TypeError if isinstance(angle, (bool, str, np.bool_)) else ValueError
    with pytest.raises(error, match="max_angle_deg must"):
        kata.compare_images(pic, pic, mode="normal", max_angle_deg=angle)


@pytest.mark.parametrize("mode", ["silhouette", "normal"])
def test_picture_modes_refuse_raw_images(mode: Literal["silhouette", "normal"]) -> None:
    pic = _picture(1, depth=[[1]], normal=[[[0, 0, 1]]])
    raw = pic.images["color"]
    for a, b in ((raw, pic), (pic, raw), (raw, raw)):
        with pytest.raises(TypeError, match="Picture"):
            kata.compare_images(a, b, mode=mode)
        with pytest.raises(TypeError, match="Picture"):
            kata.compare_images(a, b, overlay=mode)


def test_required_picture_channels_and_dimensions() -> None:
    pic = _picture(1, depth=[[1]], normal=[[[0, 0, 1]]])
    with pytest.raises(ValueError, match="matching image dimensions"):
        kata.compare_images(pic, _picture(2, depth=[[1, 1]]), mode="silhouette")
    with pytest.raises(ValueError, match=r"id.*depth"):
        kata.compare_images(_picture(1, mask=[[True]]), pic, overlay="normal")
    with pytest.raises(ValueError, match="normal"):
        kata.compare_images(pic, _picture(1, depth=[[1]]), mode="normal")
    with pytest.raises(ValueError, match="normal"):
        kata.compare_images(_picture(1, depth=[[1]], normal=[[[0, 0]]]), pic, overlay="normal")
    with pytest.raises(ValueError, match="depth"):
        kata.compare_images(pic, _picture(1, depth=[[1, 1]]), mode="silhouette")
    with pytest.raises(ValueError, match="id"):
        kata.compare_images(_picture(1, id=[[0]]), pic, overlay="silhouette")


@pytest.mark.gpu
def test_compare_rendered_channels_with_different_backgrounds() -> None:
    def draw(x: float, tilt: float, background: list[float]) -> kata.Picture:
        z = math.tan(math.radians(tilt))
        quad = kata.Geometry.polygons([[x - 1, -1, -z], [x + 1, -1, z], [x + 1, 1, z], [x - 1, 1, -z]], range(4), 4)
        camera = kata.orbit_camera((0, 0, 0), height_m=4)
        return kata.render({"quad": quad}, camera, look={"background": background}, size=(64, 64))

    a = draw(-0.5, 0, [1, 1, 1])
    b = draw(0.5, 10, [0.1, 0.4, 0.6])
    np.testing.assert_allclose(
        b.images["normal"].pixels[32, 32], [-math.sin(math.radians(10)), 0, math.cos(math.radians(10))], atol=0.001
    )
    silhouette = kata.compare_images(a, b, mode="silhouette")
    np.testing.assert_array_equal(
        silhouette.pixels[32, [0, 16, 32, 48]], [[28, 28, 32], [255, 0, 0], [255, 255, 255], [0, 255, 255]]
    )
    normal = kata.compare_images(a, b, mode="normal", max_angle_deg=20)
    np.testing.assert_allclose(normal.pixels[32, 32], [255, 176, 0], atol=1)
    np.testing.assert_array_equal(normal.pixels[0, 0], [28, 28, 32])
    same = kata.compare_images(b, b, mode="normal")
    assert np.all(same.pixels[b.images["mask"].pixels] == 255)
    comparisons: dict[kata.OverlayMode, kata.Image] = {"silhouette": silhouette, "normal": normal}
    for mode, expected in comparisons.items():
        triptych = kata.compare_images(a, b, overlay=mode, max_angle_deg=20)
        assert triptych.colorspace == "srgb"
        assert triptych.pixels.dtype == np.uint8
        left, right, panel = np.split(triptych.pixels, 3, axis=1)
        np.testing.assert_array_equal(left, a.images["color"].pixels[..., :3])
        np.testing.assert_array_equal(right, b.images["color"].pixels[..., :3])
        np.testing.assert_array_equal(panel, expected.pixels)


@pytest.mark.parametrize("overlay", ["normal", "silhouette"])
@pytest.mark.parametrize("mode", ["side_by_side", "diff", "blend", "red_cyan"])
def test_inactive_channel_overlay_accepts_raw_images(mode: kata.CompareMode, overlay: kata.OverlayMode) -> None:
    a = kata.Image(np.array([[[0, 255, 0]]], dtype=np.uint8))
    b = kata.Image(np.array([[[255, 0, 0]]], dtype=np.uint8))
    expected = kata.compare_images(a, b, mode=mode)
    actual = kata.compare_images(a, b, mode=mode, overlay=overlay)
    np.testing.assert_array_equal(actual.pixels, expected.pixels)
