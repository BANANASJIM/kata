"""What helps an agent read a picture: cage lines and numbers, the millimetre grid, and culled back faces."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

import numpy as np
import pytest

import kata
from kata import view
from kata.algorithms import mesh, surface, topology
from kata.kernels import native
from kata.view import named, overlay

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


def _is_mark(text: str) -> bool:
    return re.fullmatch(r"#?\d+", text) is not None


def _row(text: str) -> int:
    """The row that a mark says. The IDs of these cages are their rows, or too long to be shown."""
    return int(text.removeprefix("#"))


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
    numbers = {_row(text): (x, y) for text, x, y in drawn[0].texts("cage0") if _is_mark(text)}
    assert set(numbers) == set(range(20))
    dots = drawn[0].lines("point cage0")[:, 0]
    for row, (x, y) in numbers.items():
        at = place(-limit[row, 2], limit[row, 1])
        np.testing.assert_allclose((x, y), (at[0] + 3, at[1] - 3), atol=0.11)
        assert np.abs(dots - at).sum(axis=1).min() < 0.2
    marks = [text for style in ("caption", "cage0") for text, _, _ in drawn[0].texts(style) if not _is_mark(text)]
    assert marks == [
        "mm: right is -z, up is y",
        '#n is the point cage.point["id"][n]',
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
    numbers = {_row(text) for text, _, _ in drawn[0].texts("cage0") if _is_mark(text)}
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
    numbers = {_row(text) for text, _, _ in drawn[0].texts("cage0") if _is_mark(text)}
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
    assert sum(_is_mark(text) for text, _, _ in alone) >= 24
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
        assert inner <= {_row(text) for text, _, _ in drawn[-1].texts("cage0") if _is_mark(text)}


def test_captions_stand_below_the_picture_and_not_on_it(drawn: list[_Drawn]) -> None:
    # The cage fills the picture to its foot.
    camera = kata.orbit_camera([0, 0, 0], height_m=0.101)
    marked = kata.render({"cage": _bump(0, 0)}, camera, look={**CLAY, "cage": "cage", "grid": True}, size=(400, 400))
    assert {0, 1, 2, 3} <= {_row(text) for text, _, _ in drawn[0].texts("cage0") if _is_mark(text)}
    paper = native.decode_image(marked.png)
    assert paper.shape[0] > 400 + 3 * 12
    np.testing.assert_array_equal(paper[:400], marked.images["color"].pixels)
    assert marked.images["color"].pixels.shape == (400, 400, 4)
    foot = max(y for style in ("caption", "cage0") for text, _, y in drawn[0].texts(style) if not _is_mark(text))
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
    numbers = {_row(text) for text, _, _ in drawn[0].texts("cage0") if _is_mark(text)}
    assert numbers == {n for n in range(25) if n % 5 > 2}
    assert drawn[0].texts("cage0")[-1][0] == "10 of 25 points here numbered, 15 hidden by wall"
    # The wall ends 40 pixels right of the middle, and no line goes on behind it.
    lines = drawn[0].lines("cage")
    assert lines[..., 0].min() >= 240 + 40
    assert lines[..., 0].max() == pytest.approx(240 + 200, abs=0.1)
    # From further away all of them show, and not all of the numbers have room.
    far = kata.orbit_camera([0, 0, 0], height_m=0.5)
    kata.render({"sheet": values["sheet"], "cage": values["cage"]}, far, look={**CLAY, "cage": "cage"}, size=SIZE)
    count = sum(_is_mark(text) for text, _, _ in drawn[1].texts("cage0"))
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
    kata.render({"left": left, "头/cage": right}, camera, look={**CLAY, "cage": ["left", "*/cage"]}, size=(640, 640))
    for style, side in (("cage0", -1), ("cage1", 1)):
        numbers = [x for text, x, _ in drawn[0].texts(style) if _is_mark(text)]
        assert len(numbers) == 25
        assert all((x - 3 - 320) * side >= -0.1 for x in numbers)
    assert drawn[0].texts("cage1")[-2][0] == '#n is the point \\u5934/cage.point["id"][n]'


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
    with pytest.raises(ValueError, match=r"has no key 'nonsense'\. It takes ") as told:
        native.render({"meshes": {}}, look={"nonsense": 1})
    assert set(str(told.value).partition("It takes ")[2].split(", ")) == set(view._NATIVE_LOOK_KEYS)  # noqa: SLF001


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


def test_marks_are_the_ids_that_other_calls_take(drawn: list[_Drawn]) -> None:
    ids = np.arange(25, dtype=np.uint64) * 7 + 100
    ids[3] = 2**63
    cage = _bump().replace(point={"id": ids})
    camera = kata.orbit_camera([0, 0, 0], height_m=0.12)
    kata.render({"cage": cage}, camera, look={**CLAY, "cage": "cage"}, size=(480, 480))
    marks = {text: (x, y) for text, x, y in drawn[0].texts("cage0") if _is_mark(text)}
    assert set(marks) == {*map(str, np.delete(ids, 3).tolist()), "#3"}
    assert drawn[0].texts("cage0")[-2][0] == 'numbers are point IDs of cage; #n is the point cage.point["id"][n]'
    # Two marks side by side in the middle row give all of it, from left to right.
    middle = sorted((x, int(text)) for text, (x, y) in marks.items() if abs(y - 237) < 3 and text != "#3")
    row = topology.trace_loop(cage, [middle[1][1], middle[2][1]])["point_ids"]
    assert row == [point for _, point in middle] == ids[10:15].tolist()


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


LID, BALL = 0.02, 0.012
"""How far forward a lid with a round opening is, and the ball seen through it."""


def _lid(radius: float = 0.01, sides: int = 48) -> kata.Geometry:
    """A sheet 60 mm wide with an opening in its middle."""
    turn = np.arange(sides) * 2 * np.pi / sides
    way = np.stack((np.cos(turn), np.sin(turn), np.zeros(sides)), axis=1)
    rim, border = way * radius, way * 0.03 / np.abs(way).max(axis=1, keepdims=True)
    row, after = np.arange(sides), np.roll(np.arange(sides), -1)
    faces = np.stack((row + sides, after + sides, after, row), axis=1)
    return kata.Geometry.polygons(np.concatenate((rim, border)) + np.array([0, 0, LID]), faces, 4)


def _eye(**look: Any) -> kata.Picture:  # noqa: ANN401
    values = {"lid": _lid(), "ball": _panel(0.02, BALL)}
    return kata.render(values, kata.orbit_camera([0, 0, 0], height_m=0.05), look={**CLAY, **look}, size=(1000, 1000))


def _around(radius_mm: float, count: int = 9) -> NDArray[np.float64]:
    turn = np.arange(count) * 2 * np.pi / count + 0.1
    return radius_mm * np.stack((np.cos(turn), np.sin(turn)), axis=1)


@pytest.mark.parametrize("read_mm", [9.6, 9.97, 10.4])
def test_an_edge_is_taken_on_the_part_before_it(read_mm: float) -> None:
    # The grid has cells of 2 mm here. A reading up to a quarter of one on either side of the rim is brought to it.
    points = _eye().points_at(_around(read_mm), edge=True)
    np.testing.assert_allclose(points[:, 2], LID, atol=1e-6)
    away = np.linalg.norm(points[:, :2], axis=1)
    # The rim has 48 straight sides, and the nearest place is looked for in 16 ways.
    assert np.abs(away - 0.01).max() < 5e-5
    moved = np.linalg.norm(points[:, :2] * 1000 - _around(read_mm), axis=1)
    assert moved.max() < abs(read_mm - 10) * 1.05 + 0.05


def test_an_edge_is_found_with_a_lens() -> None:
    values = {"lid": _lid(), "ball": _panel(0.02, BALL)}
    camera = kata.orbit_camera([0, 0, 0], distance_m=0.3, fov_deg=10)
    picture = kata.render(values, camera, look=CLAY, size=(1000, 1000))
    # The rim is 0.28 m away, and the grid is read 0.3 m away.
    points = picture.points_at(_around(10 * 0.3 / 0.28 + 0.2), edge=True)
    np.testing.assert_allclose(points[:, 2], LID, atol=1e-6)
    assert np.abs(np.linalg.norm(points[:, :2], axis=1) - 0.01).max() < 5e-5


def test_an_edge_against_nothing_is_an_outline() -> None:
    picture = _eye()
    np.testing.assert_allclose(
        picture.points_at([(30.4, 5), (29.7, -8)], edge=True)[:, [0, 2]], [[0.03, LID]] * 2, atol=1e-5
    )
    with pytest.raises(
        ValueError, match=r"place 0 at \(30.4, 5\) mm in this view; 1 of them lie just outside an outline"
    ):
        picture.points_at([(30.4, 5)])


def test_no_edge_is_made_up() -> None:
    with pytest.raises(ValueError, match=r"nothing ends within 0.5 mm.* place 1 at \(9, 0\) mm; read"):
        _eye().points_at([(10.1, 0), (9, 0)], edge=True)
    # A slope as steep as a wall has depth all the way.
    profile = ((-0.02, 0), (0, 0), (0.0001, 0.01), (0.02, 0.01))
    wall = kata.Geometry.polygons(
        [[x, y, z] for y in (-0.02, 0.02) for x, z in profile], [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6]], 4
    )
    picture = kata.render({"wall": wall}, kata.orbit_camera([0, 0, 0], height_m=0.05), look=CLAY, size=(1000, 1000))
    with pytest.raises(ValueError, match="nothing ends"):
        picture.points_at([(-0.1, 0)], edge=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        picture.points_at([(-0.1, 0), (0.05, 0)])


def _strip(left: float, right: float, z: float, tilt: float = 0.0) -> kata.Geometry:
    """A sheet from one x to another, in millimetres, 40 mm high; it lies `tilt` further forward at its left border."""
    corners = [[left, -20, z + tilt], [right, -20, z], [right, 20, z], [left, 20, z + tilt]]
    return kata.Geometry.polygons(np.array(corners) / 1000, [0, 1, 2, 3], 4)


def _strips(**parts: kata.Geometry) -> kata.Picture:
    """Seen from the front with 0.05 mm to a pixel and cells of 2 mm."""
    return kata.render(parts, kata.orbit_camera([0, 0, 0], height_m=0.05), look=CLAY, size=(1000, 1000))


def test_two_edges_about_as_near_are_told_with_their_parts() -> None:
    # From the left: a lash that ends at -0.4 mm, the lid 2 mm behind it that ends at 0, and the eye.
    picture = _strips(eye=_strip(-20, 20, 0), lid=_strip(-20, 0, 4), lash=_strip(-20, -0.4, 6))
    with pytest.warns(UserWarning, match="closer picture") as told:
        points = picture.points_at([(-0.25, 0), (-0.02, 0), (-0.17, 1)], edge=True)
    np.testing.assert_allclose(points[:, 0], [-0.0004, 0, 0], atol=2e-7)
    np.testing.assert_allclose(points[:, 2], [0.006, 0.004, 0.004], atol=1e-7)
    lines = str(told[0].message).split("\n  ")
    assert lines[0] == (
        "place 0 at (-0.25, 0) mm: 0.15 mm from an edge of 'lash', where the point is, and 0.25 mm from one of 'lid' "
        "2.0 mm behind it"
    )
    assert lines[1].startswith("place 2 at (-0.17, 1) mm: 0.17 mm from an edge of 'lid'")
    assert lines[1].endswith("0.23 mm from one of 'lash' 2.0 mm before it")
    assert len(lines) == 3
    assert told[0].filename == __file__
    assert picture.parts_at([(-0.25, 0), (-0.02, 0), (5, 0)], edge=True) == ["lash", "lid", None]
    assert picture.parts_at([(-0.25, 0), (-1, 0), (0.1, 0), (23, 0)]) == ["lid", "lash", "eye", None]


def test_one_edge_or_two_at_one_depth_are_no_question() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The two sides of a thin strip, a rim that runs back at a slant, and parts only a hair apart in depth.
        _strips(eye=_strip(-20, 20, 0), rim=_strip(-0.1, 0.1, 5)).points_at([(0.05, 0)], edge=True)
        slanted = _strip(-20, 0, 4).replace(
            point={"position": [[x, y, y + 0.02] for x, y in ((-0.02, -0.02), (0, -0.02), (0, 0.02), (-0.02, 0.02))]}
        )
        _strips(eye=_strip(-20, 20, -40), lid=slanted).points_at([(-0.1, 0), (0.1, 3)], edge=True)
        _strips(eye=_strip(-20, 20, 0), a=_strip(-20, 0, 4), b=_strip(-20, -0.1, 4.15)).points_at(
            [(-0.05, 0)], edge=True
        )
        # The other edge is a good deal further off than the one that was read.
        _strips(eye=_strip(-20, 20, 0), a=_strip(-20, 0, 4), b=_strip(-20, -0.35, 6)).points_at([(0.02, 0)], edge=True)


def test_a_step_counts_from_two_pixels_on() -> None:
    for step, found in ((0.09, False), (0.12, True)):
        picture = _strips(low=_strip(-20, 20, 0), up=_strip(-20, 0, step))
        assert picture.parts_at([(0.1, 0)], edge=True) == ["up" if found else None]


def test_a_slip_says_whose_edge_and_how_far_behind() -> None:
    # The eye runs back from 0 at x = 20 mm: 1 mm at x = 0 and 2 mm at -20.
    eye = _strip(-20, 20, 0, tilt=-2)
    picture = _strips(eye=eye, lid=_strip(-20, 0, 4), brow=_strip(10, 20, 3))
    with pytest.warns(UserWarning, match="edge=True") as told:
        picture.points_at([(0.1, 0), (9.9, 0)])
    lines = str(told[0].message).split("\n  ")
    assert lines[0] == "place 0 at (0.1, 0) mm: 0.10 mm beside an edge of 'lid', so it is on 'eye' 5.0 mm behind"
    assert lines[1] == "place 1 at (9.9, 0) mm: 0.10 mm beside an edge of 'brow', so it is on 'eye' 3.5 mm behind"


def test_what_a_near_plane_cuts_away_is_not_hit() -> None:
    camera = kata.orbit_camera([0, 0, 0], height_m=0.05, distance_m=0.1)
    values = {"wall": _strip(-20, 20, 20), "back": _strip(-20, 20, 0)}
    cut = kata.render(values, {**camera, "near": 0.09}, look=CLAY, size=SIZE)
    assert (cut.pick(120, 120) or {})["slot"] == "back"
    np.testing.assert_allclose(cut.points_at((1, 2)), [0.001, 0.002, 0], atol=1e-7)


def test_a_place_that_slipped_past_an_edge_is_told() -> None:
    picture = _eye()
    with pytest.warns(UserWarning, match="edge=True") as told:
        points = picture.points_at([(9.9, 0), (0, 0), (10.1, 0), (0, -9.95)])
    # The points are where the rays went all the same.
    np.testing.assert_allclose(points[:, 2], [BALL, BALL, LID, BALL], atol=1e-6)
    lines = str(told[0].message).split("\n  ")
    assert lines[0] == "place 0 at (9.9, 0) mm: 0.10 mm beside an edge of 'lid', so it is on 'ball' 8.0 mm behind"
    assert lines[1].startswith("place 3 at (0, -9.95) mm: 0.0")
    assert len(lines) == 3
    assert told[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Clear of the edge, on the part before it, and past a part that is not drawn.
        picture.points_at([(9.7, 0), (0, 0), (10.05, 0)])
        kata.render(dict(picture.shown), picture.camera, look={**CLAY, "hide": ["lid"]}, size=(1000, 1000)).points_at(
            [(9.9, 0)]
        )


def test_two_pictures_place_what_no_ray_reaches() -> None:
    front, side = (
        kata.render(
            {"wall": _panel(0.1, 0.05)},
            kata.orbit_camera([0, 0, 0], azimuth_deg=azimuth, height_m=0.1),
            look=CLAY,
            size=(1000, 1000),
        )
        for azimuth in (0, 60)
    )
    hidden = np.array([[0.01, 0.02, -0.03], [-0.005, 0.0, 0.01]])
    right = hidden @ [np.cos(np.pi / 3), 0, -np.sin(np.pi / 3)]
    here, there = hidden[:, :2] * 1000, np.stack((right, hidden[:, 1]), axis=1) * 1000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(front.points_at(here, also=(side, there)), hidden, atol=1e-7)
        assert front.points_at(here[0], also=(side, there[0])).shape == (3,)
    there[1, 1] += 4
    with pytest.warns(UserWarning, match=r"place 1, \(-5, 0\) mm here and .* pass 4.00 mm apart") as told:
        points = front.points_at(here, also=(side, there))
    np.testing.assert_allclose(points, hidden + np.array([[0, 0, 0], [0, 0.002, 0]]), atol=1e-7)
    assert "place 0" not in str(told[0].message)
    with pytest.raises(ValueError, match="one for one, got 2 here and 1"):
        front.points_at(here, also=(side, there[:1]))
    with pytest.raises(ValueError, match="less than 25 degrees apart"):
        front.points_at(here, also=(front, here))
    with pytest.raises(ValueError, match="not both"):
        front.points_at(here, also=(side, there), edge=True)
    for given in (side, (side,), (there, side)):
        with pytest.raises(TypeError, match=r"also=\(side, \[\(48, 65\)"):
            front.points_at(here, also=given)  # type: ignore[arg-type]


def test_points_at_in_the_front_view_reads_x_and_y() -> None:
    values = {"front": _panel(0.1, 0.02), "back": _panel(0.2, -150.0)}
    picture = kata.render(values, [0, 0], look=CLAY, size=SIZE)
    np.testing.assert_allclose(
        picture.points_at([(34, 77), (-120, 5)]), [[0.034, 0.077, 0.02], [-0.12, 0.005, -150]], atol=1e-5
    )
    with pytest.raises(ValueError, match=r"no surface at place 1 at \(300, 0\) mm in this view; draw it"):
        picture.points_at([(34, 77), (300, 0)])
    with pytest.raises(ValueError, match="pairs"):
        picture.points_at([1, 2, 3])


def test_a_pick_says_what_the_place_is_called() -> None:
    cage = _bump(height=0)
    ids = cage.point["id"].reshape(5, 5)
    cage = mesh.tag_region(cage, "left", faces=cage.face["id"].reshape(4, 4)[:, :2].ravel().tolist())[0]
    for name, line in (("middle", ids[:, 2]), ("edge", ids[:, 4]), ("foot", ids[0]), ("top", ids[4])):
        cage = mesh.tag_region(cage, name, line=line.tolist())[0]
    picture = kata.render({"cage": cage}, kata.orbit_camera([0, 0, 0], height_m=0.12), look=CLAY, size=SIZE)
    # 0.5 mm a pixel: the first place is in the face left of the middle line, one face above the foot.
    left, right = picture.pick(120 - 20, 120 + 30) or {}, picture.pick(120 + 80, 120 + 30) or {}
    assert left["regions"] == ["left"]
    assert left["lines"] == pytest.approx({"middle": 0, "foot": 0.025, "edge": 0.05}, abs=1e-7)
    assert right["regions"] == []
    assert right["lines"] == pytest.approx({"edge": 0, "middle": 0.025, "foot": 0.025}, abs=1e-7)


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


def _locks() -> kata.Geometry:
    """Three panels side by side, 0.03 m wide each, that are named apart and together."""
    corners = [
        [x + dx, y, 0] for x in (-0.05, -0.015, 0.02) for dx, y in ((0, -0.02), (0.03, -0.02), (0.03, 0.02), (0, 0.02))
    ]
    each = np.eye(3, dtype=bool)
    names = {"a.L": each[0], "m": each[1], "a.R": each[2], "every": each.any(axis=0)}
    # Cards have two walls, which are no names of locks, however small.
    names |= {"outer": each[0], "inner": each[1]}
    panels = kata.Geometry.polygons(corners, list(range(12)), 4)
    return panels.replace(face={f"region/{name}": rows for name, rows in names.items()})


FRONT = kata.orbit_camera([0, 0, 0], azimuth_deg=0, height_m=0.12)


def test_names_stand_on_their_pieces(drawn: list[_Drawn]) -> None:
    values = {"hair": _locks(), "wall": _panel(0.05, -0.01)}
    picture = kata.render(values, FRONT, look={**CLAY, "names": "hair"}, size=(480, 480))
    # A glyph is about 6 px wide, so the middle of the text is the middle of the piece.
    middles = {text: (x + 3 * len(text), y) for text, x, y in drawn[0].texts("cage0") if ":" not in text}
    assert set(middles) == {"a.L", "m", "a.R"}, "the smallest region says most, not the one that holds them all"
    for name, x in {"a.L": -0.035, "m": 0, "a.R": 0.035}.items():
        np.testing.assert_allclose(middles[name], (240 + x * 4000, 240), atol=8)
    assert picture.report.value["defaults"][-1] == "hair: 3 of 3 names here"


def test_what_is_left_out_does_not_make_a_piece_smaller(drawn: list[_Drawn]) -> None:
    """Alone, `m` has as many faces as `every`."""
    kata.render({"hair": _locks()}, FRONT, look={**CLAY, "names": "hair", "only": ["hair:m"]}, size=(480, 480))
    assert [text for text, _, _ in drawn[0].texts("cage0") if ":" not in text] == ["m"]


def test_names_say_how_many_had_no_room(drawn: list[_Drawn]) -> None:
    # Keep all three pieces above the visible pixel threshold but too close to label together.
    far = kata.orbit_camera([0, 0, 0], azimuth_deg=0, height_m=1.2)
    picture = kata.render({"hair": _locks()}, far, look={**CLAY, "names": "hair"}, size=(240, 240))
    written = [text for text, _, _ in drawn[0].texts("cage0") if text in {"a.L", "m", "a.R"}]
    without = 3 - len(written)
    assert without > 0
    assert picture.report.value["defaults"][-1].endswith(f"{without} without room, zoom in or leave some out with only")


@pytest.mark.parametrize(
    ("look", "seen", "wall"),
    [
        ({"only": ["hair:a.*"]}, [True, False, True], False),
        ({"only": ["hair:a.L", "wall"]}, [True, False, False], True),
        ({"only": ["hair", "hair:a.L"]}, [True, True, True], False),
        ({"hide": ["hair:m"]}, [True, False, True], True),
        ({"hide": "hair:m"}, [True, False, True], True),
        ({"only": "hair:a.L"}, [True, False, False], False),
        ({"hide": ["hair:a.L", "wall", "hair:m"]}, [False, False, True], False),
    ],
)
def test_only_and_hide_take_pieces_of_a_part(look: dict[str, Any], seen: list[bool], *, wall: bool) -> None:
    values = {"hair": _locks(), "wall": _panel(0.05, -0.01)}
    picture = kata.render(values, FRONT, look={**CLAY, **look}, size=(240, 240))
    hits = [picture.pick(x, 120) for x in (50, 120, 190)]
    assert [hit and hit["slot"] for hit in hits] == ["hair" if here else "wall" if wall else None for here in seen]


def test_a_piece_that_is_not_there_is_named_with_those_that_are_like_it() -> None:
    with pytest.raises(ValueError, match=r"'hair:a\.l'.*did you mean 'a\.[LR]'"):
        kata.render({"hair": _locks()}, FRONT, look={"only": ["hair:a.l"]}, size=(32, 32))
    with pytest.raises(ValueError, match="no such part; parts: hair"):
        kata.render({"hair": _locks()}, FRONT, look={"hide": ["hat:m"]}, size=(32, 32))


def _lined_panel() -> kata.Geometry:
    return _panel(0.04, 0.0).replace(
        point={"id": [7, 2, 4, 9]},
        face={"region/square": [True]},
        edge={
            "point": [[2, 3], [1, 2], [0, 1], [3, 0]],
            "region/rim.top": [True, False, False, False],
            "region/rim.base": [False, False, True, False],
            "region/disjoint": [True, False, True, False],
        },
    )


def test_names_show_faces_and_directed_lines_of_a_mesh(drawn: list[_Drawn]) -> None:
    panel = _lined_panel()
    assert topology.trace_loop(panel, "rim.base")["point_ids"] == [2, 7]
    picture = kata.render({"part": panel}, FRONT, look={**CLAY, "names": "part"}, size=SIZE)
    marks = drawn[0]
    assert [text for text, _, _ in marks.texts("cage0") if ":" not in text] == ["square"]
    assert [text for i in range(2) for text, _, _ in marks.texts(f"ink{i}")] == ["rim.base", "rim.top"]
    assert any("2 of 2 lines" in line for line in picture.report.value["defaults"])
    # Both run from right to left even though the base edge was stored the other way.
    for i, y in enumerate((200, 40)):
        trace = marks.lines(f"trace ink{i}")
        np.testing.assert_allclose([trace[0, 0], trace[-1, 1]], [[200, y], [40, y]], atol=0.1)
        dot = next(e for e in marks.svg if e.get("class") == f"start ink{i}")
        assert (dot.get("cx"), dot.get("cy")) == ("200.0", f"{y}.0")
        arrow = next(e for e in marks.svg if e.get("class") == f"arrow ink{i}")
        tip, left, right = [float(v.split(",")[0]) for v in arrow.attrib["points"].split()]
        assert tip < left == right


def test_names_accept_region_patterns_without_hiding_geometry(drawn: list[_Drawn]) -> None:
    parts = {"part": _lined_panel(), "wall": _panel(0.06, -0.02)}
    picture = kata.render(parts, FRONT, look={**CLAY, "names": ["part:rim.b*"]}, size=SIZE)
    assert [text for text, _, _ in drawn[0].texts("ink0")] == ["rim.base"]
    assert not drawn[0].texts("cage0")
    assert not drawn[0].texts("ink1")
    assert picture.report.value["unlabeled_lines"] == {}
    plain = kata.render(parts, FRONT, look=CLAY, size=SIZE)
    for channel in ("position", "depth", "id"):
        np.testing.assert_array_equal(picture.images[channel].pixels, plain.images[channel].pixels)
    assert picture.pick(120, 199) == plain.pick(120, 199)
    again = kata.render(parts, picture.camera, look=picture.look, size=SIZE)
    np.testing.assert_array_equal(_color(again), _color(picture))
    with pytest.raises(ValueError, match=r"did you mean 'rim.top'"):
        kata.render(parts, FRONT, look={"names": "part:rim.tp"}, size=SIZE)


@pytest.mark.parametrize(
    ("name", "problem"), [("fork", "branched"), ("region/fork", "branched"), ("split", "disconnected")]
)
def test_untraceable_lines_are_explained_in_picture_and_report(name: str, problem: str, drawn: list[_Drawn]) -> None:
    panel = kata.Geometry.polygons(_lined_panel().point["position"], [[0, 1, 2], [0, 2, 3]], 3).replace(
        edge={
            "point": [[0, 1], [2, 3], [1, 2], [0, 2]],
            f"region/{name}": [1, 1, 0, 0] if name == "split" else [0, 1, 1, 1],
        }
    )
    picture = kata.render({"part": panel}, FRONT, look={**CLAY, "names": f"part:{name}"}, size=SIZE)
    reason = picture.report.value["unlabeled_lines"]["part"][name]
    assert f"edge region '{name}' is {problem}" in reason
    assert reason in picture.report.value["defaults"]
    assert reason == " ".join(text for text, _, _ in drawn[0].texts("caption"))
    assert not any(e.tag.endswith("circle") for e in drawn[0].svg)


def test_line_report_distinguishes_a_tiny_projection_from_a_line_out_of_frame() -> None:
    part = _lined_panel()
    close = kata.orbit_camera([0, -0.04, 0], azimuth_deg=0, height_m=0.1)
    look = {**CLAY, "names": "part:rim.*"}
    picture = kata.render({"part": part}, close, look=look, size=SIZE)
    assert picture.report.value["unlabeled_lines"] == {"part": {"rim.top": "out of frame"}}
    far = kata.orbit_camera([0, 0, 0], azimuth_deg=0, height_m=4)
    tiny = kata.render({"part": part}, far, look=look, size=SIZE)
    assert tiny.report.value["unlabeled_lines"] == {"part": {"rim.top": "too short", "rim.base": "too short"}}


def test_line_names_are_scoped_to_the_part_even_when_a_whole_part_is_hidden() -> None:
    parts = {"shown": _lined_panel(), "hidden": _lined_panel()}
    look = {**CLAY, "names": "*:rim.base", "hide": "hidden"}
    picture = kata.render(parts, FRONT, look=look, size=SIZE)
    assert picture.report.value["unlabeled_lines"] == {"hidden": {"rim.base": "hidden"}}


def test_crowded_lines_make_room_for_each_other_or_say_how_many_did_not_fit(drawn: list[_Drawn]) -> None:
    count = 16
    panel = _lined_panel().replace(edge={f"region/line{i}": [0, 0, 1, 0] for i in range(count)})
    picture = kata.render({"part": panel}, FRONT, look={**CLAY, "names": "part:line*"}, size=SIZE)
    labels = [(text, x, y) for i in range(count) for text, x, y in drawn[0].texts(f"ink{i}")]
    assert 0 < len(labels) < count
    for i, (name, x, y) in enumerate(labels):
        for other, u, v in labels[:i]:
            if abs(y - v) < 12:
                assert x + len(name) * 7.2 < u or u + len(other) * 7.2 < x
    assert f"{count - len(labels)} without room" in picture.report.value["defaults"][-1]
    missing = {f"line{i}" for i in range(count)} - {name for name, _, _ in labels}
    assert picture.report.value["unlabeled_lines"] == {"part": dict.fromkeys(missing, "no room")}


def test_closed_line_starts_and_closes_at_the_smallest_id(drawn: list[_Drawn]) -> None:
    panel = _lined_panel().replace(edge={"region/loop": [True] * 4})
    assert topology.trace_loop(panel, "loop")["point_ids"] == [2, 4, 9, 7]
    kata.render({"part": panel}, FRONT, look={**CLAY, "names": "part:loop"}, size=SIZE)
    trace = drawn[0].lines("trace ink0")
    np.testing.assert_allclose([trace[0, 0], trace[-1, 1]], [[200, 200]] * 2, atol=0.1)
    assert trace[0, 1, 1] < trace[0, 0, 1]


def test_hidden_and_clipped_starts_are_not_moved_to_the_first_visible_pixel(drawn: list[_Drawn]) -> None:
    panel = _lined_panel()
    look = {**CLAY, "names": "part:rim.base"}
    wall = _panel(0.02, 0.01)
    wall = wall.replace(point={"position": wall.point["position"] + [0.04, -0.04, 0]})
    kata.render({"part": panel, "wall": wall}, FRONT, look=look, size=SIZE)
    assert drawn[0].lines("trace ink0")[..., 0].max() <= 160
    close = kata.orbit_camera([-0.04, -0.04, 0], azimuth_deg=0, height_m=0.08)
    kata.render({"part": panel}, close, look=look, size=SIZE)
    assert drawn[1].lines("trace ink0")[0, 0, 0] == 240
    for marks in drawn:
        assert not any(e.get("class") == "start ink0" for e in marks.svg)
        assert any(e.get("class") == "arrow ink0" for e in marks.svg)
    picture = kata.render({"part": panel, "wall": _panel(0.05, 0.01)}, FRONT, look=look, size=SIZE)
    assert not drawn[2].texts("ink0")
    assert "0 of 1 line" in picture.report.value["defaults"][-1]
    assert picture.report.value["unlabeled_lines"] == {"part": {"rim.base": "occluded"}}


def test_hiding_faces_cuts_lines_without_changing_their_direction(drawn: list[_Drawn]) -> None:
    points = [[x, y, 0] for y in (-0.03, 0.03) for x in (-0.05, 0, 0.05)]
    panel = kata.Geometry.polygons(points, [[0, 1, 4, 3], [1, 2, 5, 4]], 4).replace(
        point={"id": [0, 8, 1, 2, 3, 4]},
        face={"region/first": [True, False]},
        edge={"point": [[0, 1], [1, 2]], "region/base": [True, True], "region/start": [True, False]},
    )
    look = {**CLAY, "names": ["part:base", "part:start"], "hide": "part:first"}
    picture = kata.render({"part": panel}, FRONT, look=look, size=SIZE)
    assert picture.report.value["unlabeled_lines"] == {"part": {"start": "hidden"}}
    trace = drawn[0].lines("trace ink0")
    np.testing.assert_allclose([trace[0, 0], trace[-1, 1]], [[120, 180], [220, 180]], atol=0.1)
    assert not any(e.get("class") == "start ink0" for e in drawn[0].svg)


def test_the_names_of_curves_show_too(drawn: list[_Drawn]) -> None:
    points = [[-0.03, -0.04, 0], [-0.03, 0.04, 0], [0.03, -0.04, 0], [0.03, 0.04, 0]]
    curves = kata.Geometry(
        point={"id": list(range(4)), "position": points, "curve_width": [0.02] * 4},
        edge={"point": [[0, 1], [2, 3]], "region/left": [True, False], "region/right": [False, True]},
    )
    kata.render({"lines": curves}, FRONT, look={**CLAY, "names": "lines"}, size=(240, 240))
    places = {text: x for i in range(2) for text, x, _ in drawn[0].texts(f"ink{i}")}
    assert sum(e.tag.endswith("circle") for e in drawn[0].svg) == 2
    assert places["left"] < 120 < places["right"]


def _named_rect(name: str, x: int, y: int, width: int, height: int) -> kata.Geometry:
    points = [[col, row, 0] for col, row in ((x, y), (x + width, y), (x + width, y + height), (x, y + height))]
    return kata.Geometry.polygons(np.array(points) / 512, [0, 1, 2, 3], 4).replace(face={f"region/{name}": [True]})


def test_names_rank_across_slots_and_retry_inside_each_visible_region(drawn: list[_Drawn]) -> None:
    parts = {"first": _named_rect("narrow", -20, -60, 8, 120), "second": _named_rect("widest", -10, -80, 24, 160)}
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=0, height_m=1)
    picture = kata.render(parts, camera, look={"names": "*"}, size=(512, 512))
    for index, (slot, name) in enumerate(zip(parts, ("narrow", "widest"), strict=True)):
        [(left, base)] = [(x, y) for text, x, y in drawn[0].texts(f"cage{index}") if text == name]
        x, y = int(left + 3.6 * len(name)), int(base - 4)
        assert picture.images["id"].pixels[y, x, 0] == list(picture.shown).index(slot)
        if slot == "second":
            assert abs(y - 256) <= 1
        else:
            assert abs(y - 256) > 15


def test_names_filter_slivers_and_wrap_long_captions(drawn: list[_Drawn]) -> None:
    slot = "layer/" + "repeated." * 10
    parts = {
        slot: _named_rect("panel", -180, -100, 120, 200),
        "edge": _named_rect("one", 60, 0, 1, 5),
        "limit": _named_rect("two", 100, 0, 4, 6),
    }
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=0, height_m=1)
    picture = kata.render(parts, camera, look={"names": "*"}, size=(512, 512))
    assert "one" not in [text for text, _, _ in drawn[0].texts("cage1")]
    assert "two" in [text for text, _, _ in drawn[0].texts("cage2")]
    lines = [(text, x) for text, x, _ in drawn[0].texts("cage0") if text != "panel"]
    assert len(lines) >= 2
    assert all(x + len(text) * 7.23 <= 512 for text, x in lines)
    assert "".join(text for text, _ in lines).startswith(slot)
    assert f"{slot}: 1 of 1 names here" in picture.report.value["defaults"]
    strip = native.decode_image(picture.png)[512:, :, :3]
    assert (strip[:, -2:] == 255).all()


def test_name_anchor_avoids_an_occluded_centroid(drawn: list[_Drawn]) -> None:
    back = _named_rect("ring", -120, -120, 240, 240)
    parts = {"panel": back, "front": _panel(0.12, 0.01)}
    camera = kata.orbit_camera([0, 0, 0], azimuth_deg=0, height_m=1)
    picture = kata.render(parts, camera, look={"names": "panel"}, size=(512, 512))
    [(left, base)] = [(x, y) for text, x, y in drawn[0].texts("cage0") if text == "ring"]
    hit = picture.pick(int(left + 3.6 * len("ring")), int(base - 4))
    assert hit is not None
    assert hit["slot"] == "panel"


def test_cut_away_points_have_no_cage_lines_or_numbers(drawn: list[_Drawn]) -> None:
    camera = kata.orbit_camera([0, 0, 0], height_m=0.12)
    look = {**CLAY, "cage": "cage", "clip": {"origin": [-0.01, 0, 0], "normal": [1, 0, 0]}}
    kata.render({"cage": _bump(0, 0)}, camera, look=look, size=(480, 480))
    numbers = {_row(text) for text, _, _ in drawn[0].texts("cage0") if _is_mark(text)}
    assert numbers == {n for n in range(25) if n % 5 >= 2}
    assert drawn[0].lines("cage")[..., 0].min() >= 200


def test_labels_distinguish_a_literal_region_prefix() -> None:
    part = _panel(1, 0).replace(
        edge={"point": [[0, 1], [2, 3]], "region/A": [True, False], "region/region/A": [False, True]}
    )
    lines = named.labels(["panel"], {"panel": part})["panel"].lines
    assert set(lines["A"]) == {0, 1}
    assert set(lines["region/A"]) == {2, 3}
