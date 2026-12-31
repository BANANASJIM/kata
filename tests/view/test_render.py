"""Rendering choices that affect shading or which surfaces are seen."""

from typing import Any

import numpy as np
import pytest

import kata
from kata.kernels.camera import MM_PER_M, CameraPlane
from tests.view.test_view import _key, _quad

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("shader", ["toon", "hybrid", "mtoon"])
def test_flat_shade_tints_a_textured_iris_in_grazing_light(shader: str) -> None:
    iris = np.zeros((8, 8, 3), np.uint8)
    iris[:, :4, 0] = 255
    iris[:, 4:, 2] = 255
    lighting = _key(1)
    lighting["lights"] = [{"frame": "camera", "direction": [1, 0, 0], "color": [1, 1, 1], "intensity": 1}]

    def render(shade: object | None) -> np.ndarray[Any, Any]:
        toon: dict[str, Any] = {"shading_shift": -0.8, "shading_toony": 1.0}
        if shade is not None:
            toon["shade_color"] = shade
        material = kata.Data({"open_pbr": {"base_color": {"image": "image/iris"}}, "kata_toon": toon})
        picture = kata.render(
            {
                "eye/iris": _quad(material="material/m", with_uv=True),
                "material/m": material,
                "image/iris": kata.Image(iris),
                "image/shade": kata.Image(np.full_like(iris, [0, 255, 0])),
            },
            [0, 0],
            look={"shader": shader, "lighting": lighting, "cull": "none"},
            size=(48, 48),
        )
        return picture.images["color"].pixels[24, [16, 32], :3].astype(int)

    left, right = render([0.5, 0.5, 0.5])
    lit_left, lit_right = render([1.0, 1.0, 1.0])
    assert left[2] < left[0] < lit_left[0]
    assert right[0] < right[2] < lit_right[2]
    # Omitted shade_color must still preserve base texture detail instead of white-washing.
    omitted_left, omitted_right = render(None)
    assert omitted_left[0] > omitted_left[2]
    assert omitted_right[2] > omitted_right[0]
    green = render({"image": "image/shade"})
    assert np.all(green[:, 1] > green[:, [0, 2]].max(axis=1))


def test_no_cull_leaves_culling_to_material_for_picking_and_color() -> None:
    panel = {"panel": _quad()}
    default = kata.render(panel, [180, 0], size=(32, 32))
    deferred = kata.render(panel, [180, 0], look={"cull": "none"}, size=(32, 32))
    np.testing.assert_array_equal(deferred.images["color"].pixels, default.images["color"].pixels)
    hit = deferred.pick(16, 16)
    assert hit is not None
    assert hit["slot"] == "panel"


def test_clip_opens_the_front_surface_and_picks_the_original_faces() -> None:
    front = _quad((0, 0.2), ids=(21, 52))
    parts = {"top": front, "base": _quad((0, -0.2))}
    camera = kata.orbit_camera([0, 0, 0], height_m=1)
    plane = {"origin": [0, 0, 0], "normal": [2, 0, -2]}
    picture = kata.render(parts, camera, look={"clip": plane, "shader": "clay"}, size=(100, 100))
    assert picture.pick(10, 50) is None
    assert picture.parts_at([[-400, 0], [0, 0], [400, 0]]) == [None, "base", "top"]
    np.testing.assert_allclose(picture.points_at([0, 0]), [0, 0, -0.2], atol=1e-6)
    exposed = picture.pick(50, 50)
    assert exposed is not None
    assert (exposed["slot"], exposed["face"]) == ("base", 100)
    assert exposed["position"][2] == pytest.approx(-0.2)
    near = picture.pick(90, 50)
    assert near is not None
    assert (near["slot"], near["face"]) == ("top", 52)
    assert set(near["points"]) <= {21, 22, 23, 24}
    assert picture.look.to_plain()["clip"] == plane
    again = kata.render(parts, picture.camera, look=picture.look, size=(100, 100))
    for name in ("mask", "color", "depth", "normal", "id"):
        np.testing.assert_array_equal(picture.images[name].pixels, again.images[name].pixels)
    assert not picture.images["mask"].pixels[:, :29].any()
    assert picture.images["mask"].pixels[:, 31:].all()
    assert not np.array_equal(picture.images["color"].pixels[50, 10], picture.images["color"].pixels[50, 50])


@pytest.mark.parametrize("msaa", [True, False])
@pytest.mark.parametrize("slope", [3, 4])
def test_a_translated_sloping_face_on_the_plane_survives_both_normals(slope: int, *, msaa: bool) -> None:
    corners = [(1, 0.5), (-1, 0.5), (-1, 1.5), (1, 1.5)]
    panel = kata.Geometry.polygons([[1 - s * slope / 8, y, 1 + s / 8] for s, y in corners], [0, 1, 2, 3], 4)
    center = [1, 1, 1]
    camera = kata.orbit_camera(center, azimuth_deg=13, elevation_deg=18, distance_m=2)
    size = (223, 177)
    look = {"shader": "clay", "msaa": msaa}
    whole = kata.render({"panel": panel}, camera, look=look, size=size)
    plane = CameraPlane(camera, size)
    mm = np.stack((plane.right, plane.up)) @ center * MM_PER_M
    assert whole.parts_at(mm) == ["panel"]
    for sign in (-1, 1):
        cut = {**look, "clip": {"origin": center, "normal": [sign, 0, slope * sign]}}
        picture = kata.render({"panel": panel}, camera, look=cut, size=size)
        for channel in ("id", "color", "depth"):
            np.testing.assert_array_equal(picture.images[channel].pixels, whole.images[channel].pixels)
        assert picture.parts_at(mm) == ["panel"]
        np.testing.assert_allclose(picture.points_at(mm), center, atol=1e-6)
        sheet = kata.sheet({"row": panel}, {"front": camera}, look=cut, size=size)
        (cell,) = sheet.cells
        hit = sheet.pick(cell.x + 111, cell.y + 88)
        assert hit is not None
        np.testing.assert_allclose(hit["position"], center, atol=1e-6)


def test_automatic_cameras_frame_the_intersection_with_the_clip_plane() -> None:
    panel = kata.Geometry.polygons([[-0.5, 0, 0], [0.5, 0, 0], [0.5, 10, 0], [-0.5, 10, 0]], [[0, 1, 2, 3]], 4)
    look = {"clip": {"origin": [0, 1, 0], "normal": [0, -1, 0]}}
    values = {"panel": panel}
    sheet = kata.sheet({"row": panel}, {"front": (0, 0)}, look=look, size=(120, 120))
    target = sheet.views["front"]["camera"]["look_at"]
    np.testing.assert_allclose(target, [0, 0.5, 0])
    np.testing.assert_allclose(kata.frame_camera(values, look=look, orthographic=True)["look_at"], target)
    for camera in (None, [0, 0], [0, 0, 1]):
        picture = kata.render(values, camera, look=look, size=(120, 120))
        np.testing.assert_allclose(picture.camera.value["look_at"], target)
        assert picture.images["mask"].pixels.mean() > 0.8


def test_a_nearby_parallel_surface_is_still_cut_away() -> None:
    parts = {"outside": _quad((0, 1e-8)), "inside": _quad((0, -1e-8))}
    look = {"clip": {"origin": [0, 0, 0], "normal": [0, 0, -1]}}
    picture = kata.render(parts, [0, 0], look=look, size=(64, 64))
    hit = picture.pick(32, 32)
    assert hit is not None
    assert hit["slot"] == "inside"
    assert picture.parts_at([0, 0]) == ["inside"]
