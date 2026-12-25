"""What helps an agent read a picture: cage lines and numbers, the millimetre grid, and culled back faces."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

import numpy as np
import pytest

import kata
from kata import view
from kata.algorithms import surface, topology
from kata.kernels import native
from kata.view import overlay

if TYPE_CHECKING:
    from numpy.typing import NDArray

pytestmark = pytest.mark.gpu

SIZE = (240, 240)
CLAY = {"shader": "clay"}


def _bump(z: float = 0.0, height: float = 0.03) -> kata.Geometry:
    """A 5 by 5 cage, 0.1 m wide, that faces +Z."""
    rows = [[0.025 * (i % 5) - 0.05, 0.025 * (i // 5) - 0.05, z] for i in range(25)]
    rows[12][2] += height
    cage: kata.Geometry = surface.subd_cage(np.reshape(rows, (5, 5, 3)))
    return cage


def _panel(half: float, z: float) -> kata.Geometry:
    corners = [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]]
    return kata.Geometry.polygons(corners, [0, 1, 2, 3], 4)


def _color(picture: kata.Picture) -> NDArray[np.uint8]:
    pixels: NDArray[np.uint8] = picture.images["color"].pixels
    return pixels


@dataclass(frozen=True)
class _Drawn:
    """The marks of one picture, read from the SVG that is laid over it."""

    svg: ET.Element

    def texts(self, style: str) -> list[tuple[str, float, float]]:
        """Each text of a style with the left end of its baseline."""
        found = (e for e in self.svg if e.tag.endswith("text") and e.get("class") == style)
        return [(e.text or "", float(e.get("x", "nan")), float(e.get("y", "nan"))) for e in found]

    def lines(self, style: str) -> NDArray[np.float64]:
        """Each segment of a path as `[[x, y], [x, y]]`."""
        path = next(e for e in self.svg if e.tag.endswith("path") and e.get("class") == style)
        return np.array(re.findall(r"-?[\d.]+", path.get("d", "")), dtype=np.float64).reshape(-1, 2, 2)


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[_Drawn]:
    """What each marked render drew, over the picture and in the strip below it."""
    made: list[_Drawn] = []
    mark, raster = overlay.mark, native.svg_raster

    def begin(*args: Any) -> list[str]:  # noqa: ANN401
        made.append(_Drawn(ET.Element("svg")))
        return mark(*args)

    def keep(svg: str, width: int, height: int) -> NDArray[np.uint8]:
        made[-1].svg.extend(ET.fromstring(svg))  # noqa: S314
        return raster(svg, width, height)

    monkeypatch.setattr(overlay, "mark", begin)
    monkeypatch.setattr(native, "svg_raster", keep)
    return made


def _sided_cage() -> kata.Geometry:
    """A lopsided cage that faces +X, 5 rows of 4 points up and across, unlike itself in any mirror."""
    across, up = np.array([0.0, 0.01, 0.03, 0.06]), np.array([0.0, 0.02, 0.03, 0.05, 0.08])
    rows = [[[0.02 * u * v / 0.0048, v, -0.01 - u] for u in across] for v in up]
    cage: kata.Geometry = surface.subd_cage(rows)
    return cage


def test_numbers_and_grid_stand_where_they_say(drawn: list[_Drawn]) -> None:
    cage = _sided_cage()
    width, height, metres = 420, 300, 0.12
    centre_right, centre_up = 0.025, 0.035
    camera = kata.orbit_camera([0, centre_up, -centre_right], azimuth_deg=90, height_m=metres)
    look = {**CLAY, "cage": "cage", "grid": True, "present": {"exposure": 0}}
    picture = kata.render({"cage": cage}, camera, look=look, size=(width, height))

    # From +X, right is -z and up is y: worked out here by hand and not by Kata.
    def place(right_m: Any, up_m: Any) -> Any:  # noqa: ANN401
        scale = height / metres
        return width / 2 + (right_m - centre_right) * scale, height / 2 - (up_m - centre_up) * scale

    limit = overlay.smooth_cage("cage", cage).point["position"][: len(cage.point["id"])]
    numbers = {int(text): (x, y) for text, x, y in drawn[0].texts("cage0") if text.isdigit()}
    assert set(numbers) == set(range(20))
    dots = drawn[0].lines("point cage0")[:, 0]
    for row, (x, y) in numbers.items():
        at = place(-limit[row, 2], limit[row, 1])
        np.testing.assert_allclose((x, y), (at[0] + 3, at[1] - 3), atol=0.11)
        assert np.abs(dots - at).sum(axis=1).min() < 0.2
    marks = [text for style in ("caption", "cage0") for text, _, _ in drawn[0].texts(style) if not text.isdigit()]
    assert marks == [
        "mm: right is -z, up is y",
        'number n is cage.point["id"][n]',
        "20 of 20 points here numbered",
    ]

    plain = kata.render({"cage": cage}, camera, look={**CLAY, "present": {"exposure": 0}}, size=(width, height))
    for axis, style in enumerate(("right", "up")):
        labels = [(float(text), (x - 2, y + 2)[axis]) for text, x, y in drawn[0].texts(style)]
        assert [value for value, _ in labels] == [
            (range(-40, 101, 20), range(-20, 101, 20))[axis][i] for i in range(len(labels))
        ]
        at = [place(value / 1000, value / 1000)[axis] for value, _ in labels]
        np.testing.assert_allclose([place_ for _, place_ in labels], at, atol=0.11)
        np.testing.assert_allclose(drawn[0].lines(style)[:, :, axis], np.repeat(at, 2).reshape(-1, 2), atol=0.11)
        for channel in ("color", "present"):
            changed = (picture.images[channel].pixels != plain.images[channel].pixels).any(axis=-1)
            for position in at:
                line = changed[:, int(position)] if axis == 0 else changed[int(position), :]
                assert line.mean() > 0.9


def _shell(thickness: float) -> kata.Geometry:
    """Two sheets of 5 by 5 points that face away from each other, the far one first, closed by a border."""
    grid = np.arange(25).reshape(5, 5)
    at = np.stack((grid % 5, grid // 5), axis=-1).reshape(-1, 2) * 0.025 - 0.05
    points = np.concatenate([np.c_[at, np.full(25, -thickness)], np.c_[at, np.zeros(25)]])
    quads = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=-1).reshape(-1, 4)
    ring = np.r_[grid[0], grid[1:, -1], grid[-1, -2::-1], grid[-2:0:-1, 0]]
    after = np.roll(ring, -1)
    border = np.stack((ring, after, after + 25, ring + 25), axis=-1)
    return kata.Geometry.polygons(points, np.concatenate([quads[:, ::-1], quads + 25, border]), 4)


@pytest.mark.parametrize("azimuth", [0, 50])
def test_a_thin_part_far_away_shows_its_near_side(drawn: list[_Drawn], azimuth: float) -> None:
    # A pixel here is wider than the shell is thick.
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=azimuth, height_m=0.6)
    kata.render({"shell": _shell(0.0005)}, camera, look={**CLAY, "cage": "shell"}, size=(400, 400))
    border = {n + 25 * side for n in range(25) for side in (0, 1) if n % 5 in {0, 4} or n // 5 in {0, 4}}
    numbers = {int(text) for text, _, _ in drawn[0].texts("cage0") if text.isdigit()}
    assert numbers - border
    assert min(numbers - border) >= 25
    # Of two border points in one place the one in front has the number.
    assert not azimuth or min(numbers) >= 25


def test_of_two_layers_in_one_place_the_front_one_is_numbered(drawn: list[_Drawn]) -> None:
    # Both face the viewer, and a pixel is wider than what is between them.
    far, near = (_bump(z, 0.0) for z in (-0.0003, 0.0))
    corners = np.concatenate([far.corner["point"], near.corner["point"] + 25])
    layers = kata.Geometry.polygons(np.concatenate([far.point["position"], near.point["position"]]), corners, 4)
    camera = kata.orbit_camera([0, 0, 0], height_m=0.25)
    kata.render({"layers": layers}, camera, look={**CLAY, "cage": "layers"}, size=SIZE)
    numbers = {int(text) for text, _, _ in drawn[0].texts("cage0") if text.isdigit()}
    assert numbers
    assert min(numbers) >= 25


def _wound(cage: kata.Geometry, *ways: int) -> kata.Geometry:
    """The smooth surface of a cage, with its faces run through forward (1), backward (-1) or both."""
    form = surface.subd_evaluate(cage, level=3)[0]
    quads = form.corner["point"].reshape(-1, 4)
    return kata.Geometry.polygons(form.point["position"], np.concatenate([quads[:, ::way] for way in ways]), 4)


@pytest.mark.parametrize("azimuth", [0, 40, 180])
def test_the_way_a_surface_is_wound_hides_no_number(drawn: list[_Drawn], azimuth: float) -> None:
    cage = _bump()
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=azimuth, height_m=0.13)
    look = {**CLAY, "cage": "cage"}
    kata.render({"cage": cage}, camera, look=look, size=(600, 600))
    alone = drawn[0].texts("cage0")
    assert sum(text.isdigit() for text, _, _ in alone) >= 24
    for ways in ((1,), (-1,), (1, -1)):
        kata.render({"cage": cage, "form": _wound(cage, *ways)}, camera, look=look, size=(600, 600))
        assert drawn[-1].texts("cage0") == alone


def test_a_layer_that_is_culled_hides_nothing(drawn: list[_Drawn]) -> None:
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=180, height_m=0.2)
    for cull, numbers in ((None, range(25)), ("back", range(25, 50))):
        look = {**CLAY, "cage": "shell", "cull": cull}
        turned_in = _shell(0.02)
        turned_in = turned_in.replace(corner={"point": turned_in.corner["point"].reshape(-1, 4)[:, ::-1].ravel()})
        kata.render({"shell": turned_in}, camera, look=look, size=(600, 600))
        inner = {n for n in numbers if n % 5 in {1, 2, 3} and n % 25 // 5 in {1, 2, 3}}
        assert inner <= {int(text) for text, _, _ in drawn[-1].texts("cage0") if text.isdigit()}


def test_captions_stand_below_the_picture_and_not_on_it(drawn: list[_Drawn]) -> None:
    # The cage fills the picture to its foot.
    camera = kata.orbit_camera([0, 0, 0], height_m=0.101)
    marked = kata.render({"cage": _bump(0, 0)}, camera, look={**CLAY, "cage": "cage", "grid": True}, size=(400, 400))
    assert {0, 1, 2, 3} <= {int(text) for text, _, _ in drawn[0].texts("cage0") if text.isdigit()}
    paper = native.decode_image(marked.png)
    assert paper.shape[0] > 400 + 3 * 12
    np.testing.assert_array_equal(paper[:400], marked.images["color"].pixels)
    assert marked.images["color"].pixels.shape == (400, 400, 4)
    foot = max(y for style in ("caption", "cage0") for text, _, y in drawn[0].texts(style) if not text.isdigit())
    assert 0 < foot < paper.shape[0] - 400

    # A value that no pixel shows changes the words of the scale and nothing that is compared.
    corners = _panel(0.1, 0.0)
    aside = np.r_[corners.point["position"], np.full((3, 3), 9, np.float32) + np.eye(3, dtype=np.float32)]
    look = {"shader": "attribute", "attribute": "off", "colormap": "diverging", "range": [-1, 1]}
    pictures = []
    for value in (0.5, 0.7):
        values = np.r_[np.linspace(-1, 1, 4), np.full(3, value)].astype(np.float32)
        panel = kata.Geometry.polygons(aside, [0, 1, 2, 3, 4, 5, 6], [4, 3]).replace(point={"off": values * 3})
        pictures.append(kata.render({"panel": panel}, camera, look=look, size=SIZE))
    assert not kata.compare_images(*pictures, mode="diff").pixels.any()
    assert pictures[0].png[:8] == marked.png[:8]


def test_what_hides_a_point_is_named_and_counted(drawn: list[_Drawn]) -> None:
    # 0.25 mm a pixel, and the wall is 3 mm before the left half of the sheet.
    camera = kata.orbit_camera([0, 0, 0], height_m=0.12)
    corners = [[-0.06, -0.06, 0.003], [0.01, -0.06, 0.003], [0.01, 0.06, 0.003], [-0.06, 0.06, 0.003]]
    values = {
        "sheet": _panel(0.06, 0.0),
        "wall": kata.Geometry.polygons(corners, [0, 1, 2, 3], 4),
        "cage": _bump(0.0, 0.0),
    }
    kata.render(values, camera, look={**CLAY, "cage": "cage"}, size=(480, 480))
    numbers = {int(text) for text, _, _ in drawn[0].texts("cage0") if text.isdigit()}
    assert numbers == {n for n in range(25) if n % 5 > 2}
    assert drawn[0].texts("cage0")[-1][0] == "10 of 25 points here numbered, 15 hidden by wall"
    # The wall ends 40 pixels right of the middle, and no line goes on behind it.
    lines = drawn[0].lines("cage")
    assert lines[..., 0].min() >= 240 + 40
    assert lines[..., 0].max() == pytest.approx(240 + 200, abs=0.1)
    # From further away all of them show, and not all of the numbers have room.
    far = kata.orbit_camera([0, 0, 0], height_m=0.5)
    kata.render({"sheet": values["sheet"], "cage": values["cage"]}, far, look={**CLAY, "cage": "cage"}, size=SIZE)
    count = sum(text.isdigit() for text, _, _ in drawn[1].texts("cage0"))
    assert drawn[1].texts("cage0")[-1][0] == f"{count} of 25 points here numbered, {25 - count} without room, zoom in"
    assert 0 < count < 25


def test_a_surface_seen_at_a_slant_keeps_its_marks(drawn: list[_Drawn]) -> None:
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=86, height_m=0.12)
    kata.render({"cage": _bump(0, 0)}, camera, look={**CLAY, "cage": "cage"}, size=(200, 900))
    assert len(drawn[0].lines("point cage0")) == 25


def test_two_cages_are_told_apart(drawn: list[_Drawn]) -> None:
    left, right = _bump(), _bump(0.02)
    right = right.replace(point={"position": right.point["position"] + np.array([0.11, 0, 0], np.float32)})
    camera = kata.orbit_camera([0.05, 0, 0], height_m=0.24)
    kata.render({"left": left, "头/cage": right}, camera, look={**CLAY, "cage": ["left", "*/cage"]}, size=(480, 480))
    for style, side in (("cage0", -1), ("cage1", 1)):
        numbers = [x for text, x, _ in drawn[0].texts(style) if text.isdigit()]
        assert len(numbers) == 25
        assert all((x - 3 - 240) * side >= -0.1 for x in numbers)
    assert drawn[0].texts("cage1")[-2][0] == 'number n is \\u5934/cage.point["id"][n]'


def test_a_continuous_attribute_shows_its_scale(drawn: list[_Drawn]) -> None:
    panel = _panel(0.1, 0.0).replace(point={"off": np.array([-0.003, 0.001, np.nan, 0.0], dtype=np.float32)})
    look = {"shader": "attribute", "attribute": "off", "colormap": "diverging", "range": [-0.002, 0.004]}
    picture = kata.render({"panel": panel}, look=look, size=(500, 300))
    said = [text for text, _, _ in drawn[0].texts("caption")]
    assert said == ["off: -0.002", "0.004; values -0.003 to 0.001, 1 of 4 not finite and gray"]
    assert picture.report.value["defaults"][-1] == f"{said[0]} to {said[1]}"
    fills = [e.get("fill", "") for e in drawn[0].svg if e.tag.endswith("rect")]
    red, blue = (np.array([int(fill[i : i + 2], 16) for fill in fills]) for i in (1, 5))
    assert blue[0] > red[0]
    assert blue[-1] < red[-1]
    flat = panel.replace(point={"off": np.full(4, 0.004 * 20 / 47 - 0.002 * 27 / 47, np.float32)})
    shown = kata.render({"panel": flat}, look=look, size=SIZE).images["color"].pixels[120, 120, :3]
    np.testing.assert_allclose([int(fills[20][i : i + 2], 16) for i in (1, 3, 5)], shown, atol=1)
    white = int(np.argmin(np.abs(red - blue)))
    assert abs(white / (len(fills) - 1) - 1 / 3) < 0.03
    kata.render({"panel": panel}, look=CLAY, size=SIZE)
    assert len(drawn) == 2


def test_look_keys_are_all_known_and_a_wrong_one_is_told() -> None:
    panel = {"panel": _panel(0.1, 0.0)}
    with pytest.raises(ValueError, match=r"no 'cages'; did you mean 'cage'\? Its keys: .*grid, attribute, .*range"):
        kata.render(panel, look={"cages": "panel"})
    with pytest.raises(ValueError, match=r"'cull'\] must be 'back'.* got True"):
        kata.render(panel, look={"cull": True})
    with pytest.raises(ValueError, match=r"'cull'\] must be 'back'.* got \['back'\]"):
        kata.render(panel, look={"cull": ["back"]})
    with pytest.raises(ValueError, match="unknown field") as told:
        native.render({"meshes": {}}, look={"nonsense": 1})
    assert set(re.findall(r"`(\w+)`", str(told.value))) - {"nonsense"} == set(view._NATIVE_LOOK_KEYS)  # noqa: SLF001


def test_an_attribute_left_on_the_cage_is_told() -> None:
    cage = _bump().replace(point={"off": np.zeros(25, dtype=np.float32)})
    look = {"shader": "attribute", "attribute": "off", "cage": "cage"}
    with pytest.raises(ValueError, match=r"'off' is on 'cage', which look.* draws as lines"):
        kata.render({"cage": cage, "form": _panel(0.1, 0)}, look=look)
    assert list(kata.render({"cage": cage}, look=look).shown) == ["cage"]


def test_cage_marks_follow_the_surface_and_leave_the_measurements_alone() -> None:
    cage = _bump()
    values = {"form": surface.subd_evaluate(cage, level=3)[0], "cage": cage}
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=20, height_m=0.12)
    plain = kata.render(values, camera, look={**CLAY, "hide": ["cage"]}, size=SIZE)
    marked = kata.render(values, camera, look={**CLAY, "cage": "cage", "grid": True}, size=SIZE)
    assert list(marked.shown) == ["form"]
    assert not np.array_equal(_color(plain), _color(marked))
    for channel in ("id", "depth", "normal", "position"):
        np.testing.assert_array_equal(plain.images[channel].pixels, marked.images[channel].pixels)
    assert any('cage.point["id"][n]' in line for line in marked.report.value["defaults"])
    again = kata.render(values, marked.camera, look=marked.look, size=SIZE)
    assert again.png == marked.png

    smooth = overlay.smooth_cage("cage", cage)
    edges = overlay.cage_edges(cage, smooth)
    np.testing.assert_array_equal(smooth.point["id"][:25], cage.point["id"])
    assert len(edges) == 40 * 2**overlay.CAGE_LEVEL
    flat = overlay.smooth_cage("cage", _bump(height=0)).point["position"][edges]
    on_line = np.isclose((flat[..., :2] / 0.025) % 1, 0, atol=1e-3) | np.isclose((flat[..., :2] / 0.025) % 1, 1)
    inner = (np.abs(flat[..., :2]) < 0.02).all(axis=(1, 2))
    assert on_line[inner].any(axis=2).all()


def test_cage_marks_behind_a_surface_are_hidden() -> None:
    camera = kata.orbit_camera([0, 0, 0], height_m=0.12)
    look = {**CLAY, "cage": "cage"}
    for z, hidden in ((-0.05, True), (0.05, False)):
        values = {"panel": _panel(0.1, 0.0), "cage": _bump(z, 0.0)}
        plain = kata.render({"panel": values["panel"]}, camera, look=CLAY, size=SIZE)
        assert np.array_equal(_color(plain), _color(kata.render(values, camera, look=look, size=SIZE))) == hidden
    # A curve that lies on the row does not hide it, though its ribbon is before it.
    positions = [[-0.05, 0, 0.001], [0.05, 0, 0.001]]
    line = {"id": [0, 1], "position": positions, "curve_width": np.full(2, 0.002, np.float32)}
    values = {"panel": _panel(0.1, 0.0), "line": kata.Geometry(point=line, edge={"point": [[0, 1]]})}
    bare = _color(kata.render(values, camera, look=CLAY, size=SIZE))
    over = _color(kata.render({**values, "cage": _bump(0, 0)}, camera, look=look, size=SIZE))
    assert (bare[120, 30:60] != over[120, 30:60]).any(axis=1).all()
    # Nothing is drawn under them here, so they are not on a surface.
    beside = {"panel": _panel(0.01, 0.0), "cage": _bump(-0.05, 0.0)}
    marked = _color(kata.render(beside, camera, look=look, size=SIZE))
    assert len(np.unique(marked[:90].reshape(-1, 4), axis=0)) == 1


def test_a_cage_with_no_surface_to_lie_on_brings_its_own() -> None:
    cage = _bump()
    for look in ({**CLAY, "cage": "cage"}, {**CLAY, "cage": ["cage"], "only": ["cage"]}):
        picture = kata.render(
            {"cage": cage, "other": _panel(0.1, 1.0)} if "only" in look else {"cage": cage}, look=look
        )
        assert list(picture.shown) == ["cage"]
        assert picture.pick(512, 512) is not None
    # A curve is no surface either.
    line = kata.Geometry(
        point={"id": [0, 1], "position": [[-0.05, 0, 0.05], [0.05, 0, 0.05]]}, edge={"point": [[0, 1]]}
    )
    assert set(kata.render({"cage": cage, "line": line}, look={**CLAY, "cage": "cage"}).shown) == {"cage", "line"}
    # A pattern that names the cage beside a surface is no mistake.
    values = {"cage": cage, "form": _panel(0.1, -0.1)}
    assert list(kata.render(values, look={**CLAY, "cage": "cage", "only": ["form", "cage"]}).shown) == ["form"]
    with pytest.raises(ValueError, match=r"'face' matches no geometry; geometry slots: cage, form"):
        kata.render(values, look={"cage": "face"})
    with pytest.raises(ValueError, match="must name a part"):
        kata.render(values, look={"cage": True})


def test_two_numbers_give_a_whole_row() -> None:
    cage = _bump()
    row = topology.trace_loop(cage, cage.point["id"][[11, 12]])["point_ids"]
    assert row == cage.point["id"][10:15].tolist()


@pytest.mark.parametrize("view", [{"height_m": 0.12}, {"distance_m": 0.5, "fov_deg": 20}])
def test_points_at_reads_the_grid(view: dict[str, float]) -> None:
    camera = kata.orbit_camera([0.01, 0.02, 0.0], azimuth_deg=30, elevation_deg=10, **view)
    picture = kata.render({"panel": _panel(0.2, 0.0)}, camera, look={**CLAY, "grid": True}, size=SIZE)
    # What the picture shows at a pixel is what its grid reading gives.
    row, column = 70, 160
    seen = picture.images["position"].pixels[row, column]
    view_matrix = np.asarray(picture.camera.value["view"])
    centre = [0.01, 0.02, 0.0]
    offset = seen - centre
    if "height_m" not in view:
        eye = np.linalg.inv(view_matrix)[:3, 3]
        ray = seen - eye
        offset = eye + ray * ((centre - eye) @ view_matrix[2, :3]) / (ray @ view_matrix[2, :3]) - centre
    mm = 1000 * (view_matrix[:2, :3] @ (offset + centre))
    np.testing.assert_allclose(picture.points_at(mm), seen, atol=1e-5)
    assert picture.points_at([mm, mm, mm]).shape == (3, 3)


def test_points_at_in_the_front_view_reads_x_and_y() -> None:
    values = {"front": _panel(0.1, 0.02), "back": _panel(0.2, -150.0)}
    picture = kata.render(values, [0, 0], look=CLAY, size=SIZE)
    np.testing.assert_allclose(
        picture.points_at([(34, 77), (-120, 5)]), [[0.034, 0.077, 0.02], [-0.12, 0.005, -150]], atol=1e-5
    )
    with pytest.raises(ValueError, match=r"no surface at \[\[300.0, 0.0\]\] mm"):
        picture.points_at([(34, 77), (300, 0)])
    with pytest.raises(ValueError, match="pairs"):
        picture.points_at([1, 2, 3])


def test_culled_faces_are_neither_drawn_nor_picked() -> None:
    away = _panel(0.1, 0.05).replace(corner={"point": [3, 2, 1, 0]})
    values = {"away": away, "behind": _panel(0.05, 0.0)}
    camera = kata.orbit_camera([0, 0, 0], height_m=0.3)
    whole = kata.render(values, camera, look=CLAY, size=SIZE)
    culled = kata.render(values, camera, look={**CLAY, "cull": "back"}, size=SIZE)
    alone = kata.render({"behind": values["behind"]}, camera, look=CLAY, size=SIZE)
    assert (whole.pick(120, 120) or {})["slot"] == "away"
    assert (culled.pick(120, 120) or {})["slot"] == "behind"
    assert culled.pick(60, 120) is None
    np.testing.assert_array_equal(culled.images["color"].pixels, alone.images["color"].pixels)
    np.testing.assert_allclose(whole.points_at((0, 0)), [0, 0, 0.05], atol=1e-6)
    np.testing.assert_allclose(culled.points_at((0, 0)), [0, 0, 0], atol=1e-6)
    assert culled.look.value["cull"] == "back"
    flipped = dict(whole.camera.value)
    flipped["projection"] = np.diag([-1, 1, 1, 1]) @ np.asarray(flipped["projection"])
    mirrored = kata.render(values, flipped, look={**CLAY, "cull": "back"}, size=SIZE)
    np.testing.assert_array_equal(mirrored.images["id"].pixels[:, ::-1, 0], culled.images["id"].pixels[..., 0])
    # A material that shows both sides does not bring them back.
    both = kata.Data({"draw": {"double_sided": True}})
    look = {"shader": "flat", "cull": "back", "assign": {"away": "material/both"}}
    flat = kata.render({**values, "material/both": both}, camera, look=look, size=SIZE)
    np.testing.assert_array_equal(flat.images["color"].pixels[120, 60], flat.images["color"].pixels[0, 0])


def test_values_that_are_not_finite_are_neutral_gray() -> None:
    panel = _panel(0.1, 0.0).replace(point={"off": np.array([np.nan] * 4, dtype=np.float32)})
    look = {"shader": "attribute", "attribute": "off", "colormap": "diverging", "range": [-1, 1]}
    picture = kata.render({"panel": panel}, look=look, size=SIZE)
    red, green, blue, _ = picture.images["color"].pixels[120, 120].tolist()
    assert red == green == blue < 255
    assert any("no values, 4 of 4 not finite" in line for line in picture.report.value["defaults"])


def test_grid_needs_a_plane_to_lie_in() -> None:
    values = {"panel": _panel(0.1, 0.0)}
    camera = {key: value for key, value in kata.render(values).camera.value.items() if key != "look_at"}
    with pytest.raises(ValueError, match="look_at"):
        kata.render(values, camera, look={"grid": True})
    kata.render({**values, "cage": _bump()}, camera, look={"cage": "cage"})
    with pytest.raises(TypeError, match="True or False"):
        kata.render(values, look={"grid": 5})
