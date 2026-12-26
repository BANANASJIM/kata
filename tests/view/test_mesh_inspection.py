"""Mesh diagnostics on known polygons, independent of their triangulation and shading."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.kernels import native

if TYPE_CHECKING:
    from numpy.typing import NDArray

pytestmark = pytest.mark.gpu

_SIZE = (160, 160)
_CAMERA = kata.orbit_camera([0, 0, 0], azimuth_deg=0, height_m=2)
_UV = [[0, 0], [1, 0], [1, 1], [0, 1]]


def _fan(degree: int) -> kata.Geometry:
    """One interior vertex with one quad per incident edge, each on a separate UV island."""
    angles = np.arange(2 * degree) * np.pi / degree
    points = [[0.0, 0.0, 0.0], *[[0.9 * np.cos(a), 0.9 * np.sin(a), 0.0] for a in angles]]
    faces = [[0, i + 1, i + 2, (i + 2) % len(angles) + 1] for i in range(0, len(angles), 2)]
    return kata.Geometry.polygons(points, faces, 4).replace(corner={"uv": _UV * degree})


def _panel(z: float = 0.0) -> kata.Geometry:
    return kata.Geometry.polygons([[-0.4, -0.4, z], [0.4, -0.4, z], [0.4, 0.4, z], [-0.4, 0.4, z]], [0, 1, 2, 3], 4)


def _draw(part: kata.Geometry, **look: object) -> NDArray[np.uint8]:
    color: NDArray[np.uint8] = (
        kata.render({"p": part}, _CAMERA, size=_SIZE, look={"shader": "clay", **look}).images["color"].pixels
    )
    return color[..., :3]


@pytest.mark.parametrize(
    ("degree", "color"), [(3, (0, 163, 255)), (5, (255, 148, 0)), (6, (255, 39, 119)), (7, (255, 39, 119))]
)
def test_poles_use_polygon_valence_across_seams(degree: int, color: tuple[int, int, int]) -> None:
    part = _fan(degree)
    plain = _draw(part)
    marked = _draw(part, poles=True)
    np.testing.assert_array_equal(marked[80, 80], color)
    y, x = np.nonzero(np.any(plain != marked, axis=-1))
    assert len(y) > 40
    assert np.hypot(y - 79.5, x - 79.5).max() <= 5


def test_regular_grid_has_no_poles_or_fan_diagonals() -> None:
    points = [[x, y, 0] for y in (-0.8, 0.0, 0.8) for x in (-0.8, 0.0, 0.8)]
    grid = kata.Geometry.polygons(points, [[i, i + 1, i + 4, i + 3] for i in (0, 1, 3, 4)], 4)
    plain = _draw(grid)
    np.testing.assert_array_equal(_draw(grid, poles=True), plain)
    lines = _draw(grid, wireframe=True)
    changed = np.any(lines != plain, axis=-1)
    assert changed[80, 16:144].all()
    assert changed[16:144, 80].all()
    assert not changed[20:76, 20:76].any()
    assert not changed[84:140, 84:140].any()


@pytest.mark.parametrize("shader", ["clay", "matcap", "zebra", "uv_checker", "hybrid", "pbr"])
def test_wires_and_poles_are_clipped_to_visible_fragments(shader: str) -> None:
    values = {"back": _fan(5), "front": _panel(0.05)}
    look = {"shader": shader, "wireframe": True, "poles": True, "msaa": True, "present": {"exposure": -1}}
    marked = kata.render(values, _CAMERA, size=_SIZE, look=look)
    plain = kata.render(values, _CAMERA, size=_SIZE, look={**look, "wireframe": False, "poles": False})
    for channel in ("depth", "id", "position", "normal", "mask"):
        np.testing.assert_array_equal(marked.images[channel].pixels, plain.images[channel].pixels)
    for channel in ("color", "present"):
        after = marked.images[channel].pixels
        before = plain.images[channel].pixels
        np.testing.assert_array_equal(after[50:110, 50:110], before[50:110, 50:110])
        assert np.any(after[80, 120:150] != before[80, 120:150])
    np.testing.assert_array_equal(native.decode_image(marked.png), marked.images["present"].pixels)
    assert marked.look.value["poles"]
    assert marked.look.value["wireframe"]


def test_occluded_edges_and_poles_within_one_slot_and_region_selection() -> None:
    back, front = _fan(5), _panel(0.01)
    points = np.vstack([back.point["position"], front.point["position"]])
    corners = np.r_[back.corner["point"], front.corner["point"] + len(back.point["position"])]
    combined = kata.Geometry.polygons(points, corners, 4).replace(face={"region/cap": [False] * 5 + [True]})
    values = {"stack": combined, "cap": front}
    look = {"shader": "uv_checker", "wireframe": True, "poles": True}
    blocked = kata.render(values, _CAMERA, size=_SIZE, look={**look, "only": "stack"})
    clear = kata.render(values, _CAMERA, size=_SIZE, look={**look, "hide": ["cap", "stack:cap"]})
    assert list(clear.shown) == ["stack"]
    np.testing.assert_array_equal(clear.images["color"].pixels[80, 80, :3], [255, 148, 0])
    alone = kata.render({"cap": front}, _CAMERA, size=_SIZE, look=look)
    np.testing.assert_array_equal(
        blocked.images["color"].pixels[50:110, 50:110], alone.images["color"].pixels[50:110, 50:110]
    )
    replay = kata.render(values, clear.camera, size=_SIZE, look=clear.look)
    assert replay.png == clear.png


def test_checker_selects_corner_columns_and_preserves_its_look() -> None:
    mesh = _panel().replace(corner={"uv": _UV, "uv2": np.array(_UV)[:, ::-1]})
    look = {"shader": "uv_checker", "uv_set": "uv2", "checker_tiles": 2.5}
    picture = kata.render({"panel": mesh}, _CAMERA, size=_SIZE, look=look)
    assert picture.look.value["uv_set"] == "uv2"
    assert picture.look.value["checker_tiles"] == 2.5
    assert picture.png == kata.render({"panel": mesh}, picture.camera, size=_SIZE, look=picture.look).png
    direct = _draw(_panel().replace(corner={"uv": mesh.corner["uv2"]}), shader="uv_checker", checker_tiles=2.5)
    np.testing.assert_array_equal(picture.images["color"].pixels[..., :3], direct)
    assert not np.array_equal(direct, _draw(mesh, shader="uv_checker", checker_tiles=2.5))
    custom = mesh.replace(corner={"layout": np.array(_UV)[:, ::-1]})
    np.testing.assert_array_equal(_draw(custom, **{**look, "uv_set": "layout"}), direct)
    wrong = mesh.replace(corner={"normal": [[0, 0, 1]] * 4})
    with pytest.raises(ValueError, match="uv_set"):
        _draw(wrong, shader="uv_checker", uv_set="normal")
    assert np.array_equal(_draw(mesh, shader="uv_checker"), _draw(mesh, shader="uv_checker", checker_tiles=16))
    point_only = mesh.replace(point={"uv1": np.array(_UV, dtype=np.float32)})
    missing = _draw(point_only, shader="uv_checker", uv_set="uv1")
    np.testing.assert_array_equal(missing, _draw(_panel(), shader="uv_checker"))
    assert np.all(missing[80, 80] == missing[80, 80, 0])
    assert not np.array_equal(missing, _draw(_panel().replace(corner={"uv": np.zeros((4, 2))}), shader="uv_checker"))


@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("wireframe", [1, None, "yes", {}]),
        ("poles", [0, [], 1.0, "True"]),
        ("uv_set", [False, 1, None, "", "  ", "point"]),
        ("checker_tiles", [False, True, np.True_, -1, 0, np.inf, np.nan, "8", None]),
    ],
)
def test_mesh_look_validation(key: str, values: list[Any]) -> None:
    for value in values:
        with pytest.raises((TypeError, ValueError), match=key):
            _draw(_panel(), shader="uv_checker", **{key: value})


def test_checker_selection_keeps_material_cutouts_on_their_own_uvs() -> None:
    mesh = _panel().replace(
        corner={"uv": _UV, "uv1": np.array(_UV)[:, ::-1]},
        face={"material": [0]},
        whole={"materials": ["material/mask"]},
    )
    values = {
        "panel": mesh,
        "material/mask": kata.Data(
            {"open_pbr": {"base_color": {"image": "image/mask"}}, "draw": {"alpha_mode": "mask"}}
        ),
        "image/mask": kata.Image(np.array([[[255, 255, 255, 255], [255, 255, 255, 0]]], dtype=np.uint8)),
    }
    base = kata.render(values, _CAMERA, size=_SIZE, look={"shader": "flat"})
    look = {"shader": "uv_checker", "uv_set": "uv1", "wireframe": True}
    checked = kata.render(values, _CAMERA, size=_SIZE, look=look)
    assert base.images["mask"].pixels[80, 64]
    assert not base.images["mask"].pixels[80, 96]
    np.testing.assert_array_equal(checked.images["id"].pixels, base.images["id"].pixels)
    np.testing.assert_array_equal(checked.images["color"].pixels[:, 82:], base.images["color"].pixels[:, 82:])


@pytest.mark.parametrize("width", [1, 4])
def test_a_small_cover_hides_the_whole_pole(width: int) -> None:
    cover = _panel(0.05)
    # Centre an odd-width cover on the single sample at (80.5, 80.5).
    pixel = 2 / _SIZE[0]
    offset = (width % 2) * pixel / 2
    scale = width * pixel / 0.8
    cover = cover.replace(point={"position": cover.point["position"] * [scale, scale, 1] + [offset, -offset, 0]})
    values = {"rear": _fan(3), "cover": cover}
    plain = kata.render(values, _CAMERA, size=_SIZE)
    marked = kata.render(values, _CAMERA, size=_SIZE, look={"poles": True})
    owners = plain.images["id"].pixels[..., 0]
    assert np.count_nonzero(owners == list(plain.shown).index("cover")) == width**2
    np.testing.assert_array_equal(plain.images["color"].pixels, marked.images["color"].pixels)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("near_z", [0.999, 1.0, 1.001])
def test_floor_wires_cross_the_camera_plane(near_z: float) -> None:
    floor = kata.Geometry.polygons(
        [[-1, -0.3, near_z], [1, -0.3, near_z], [1, -0.3, -3], [-1, -0.3, -3]], [0, 1, 2, 3], 4
    )
    camera = {"position": [0, 0.2, 1], "look_at": [0, 0.2, -2], "fov": 50}
    plain = kata.render({"floor": floor}, camera, size=(256, 256), look={"shader": "clay"})
    marked = kata.render(
        {"floor": floor}, camera, size=(256, 256), look={"shader": "clay", "wireframe": True, "poles": True}
    )
    changed = np.any(marked.images["color"].pixels != plain.images["color"].pixels, axis=-1)
    # The far edge spans the centre and each receding edge runs to a side of the frame.
    assert changed[:, 80:176].any(axis=0).all()
    assert changed[170:182, :50].any(axis=1).all()
    assert changed[170:182, -50:].any(axis=1).all()


def test_wire_stops_at_a_reflex_corner() -> None:
    part = kata.Geometry.polygons([[0, 0, 0], [0.7, 0, 0], [-0.6, 0.12, 0], [-0.5, -0.5, 0]], [0, 1, 2, 3], 4)
    plain = _draw(part)
    marked = _draw(part, wireframe=True)
    # The horizontal edge runs right from (80, 80). Its extension lies inside the polygon.
    np.testing.assert_array_equal(marked[77:81, 64:76], plain[77:81, 64:76])
    assert np.any(marked[79, 84:96] != plain[79, 84:96])
