"""`kata.sheet`: one labelled picture of several models, drawn once, and closing in on a change."""

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.core.store import make_cache
from kata.kernels import native
from kata.kernels.camera import CameraPlane
from kata.sheets import changes
from kata.sheets.pictures import SETTINGS

if TYPE_CHECKING:
    from kata.sheets.rows import RowSettings

TEN = {str(angle): (angle, 0) for angle in range(0, 360, 36)}


def _block(bump_m: float = 0.0, *more: tuple[float, float]) -> kata.Geometry:
    """A board 0.4 m wide and 0.3 m high that faces +Z, with a bump towards it at (0.06, 0.04) and at each of `more`."""
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, 81), np.linspace(-0.15, 0.15, 61))
    places = [(0.06, 0.04), *more]
    z = bump_m * sum(np.exp(-((x - right) ** 2 + (y - up) ** 2) / 0.008**2) for right, up in places)
    index = np.arange(x.size).reshape(x.shape)
    faces = np.stack((index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]), axis=-1).reshape(-1, 4)
    return kata.Geometry.polygons(np.stack((x, y, z), axis=-1).reshape(-1, 3).astype("f"), faces, 4)


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kata.sheets.pictures._cache", cache(make_cache))


def _counts(sheet: kata.Sheet) -> tuple[int, int]:
    return sheet.report.value["drawn"], sheet.report.value["cached"]


@pytest.mark.gpu
def test_two_models_from_ten_views_take_one_call_and_are_drawn_once(tmp_path: Path) -> None:
    models = {"reference": _block(), "mine": _block(0.01)}
    first = kata.sheet(models, TEN)
    assert _counts(first) == (20, 0)
    assert not any("camera" in told for told in first.report.value["defaults"])
    assert {(cell.model, cell.view) for cell in first.cells} == {(name, view) for name in models for view in TEN}
    assert max(first.image.pixels.shape) <= 2000
    first.save(tmp_path / "sheet.png")
    np.testing.assert_array_equal(kata.read_image(tmp_path / "sheet.png").pixels, first.image.pixels)

    # The words above each picture are there, and brighter than the paper.
    for cell in first.cells:
        label = first.image.pixels[cell.y - 28 : cell.y, cell.x : cell.x + first.size[0]]
        assert (label.max(axis=-1) > 150).sum() > 50

    again = kata.sheet(models, TEN)
    assert _counts(again) == (0, 20)
    np.testing.assert_array_equal(again.image.pixels, first.image.pixels)
    assert _counts(kata.sheet({**models, "mine": _block(0.009)}, TEN)) == (10, 10)
    assert _counts(kata.sheet(models, TEN, look={"shader": "matcap"})) == (20, 0)


@pytest.mark.gpu
def test_a_later_process_does_not_draw_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KATA_CACHE", str(tmp_path))
    first = kata.sheet({"mine": _block()}, {"front": (0, 0)}, size=(64, 48))
    monkeypatch.setattr("kata.sheets.pictures._cache", cache(make_cache))  # what is in memory ends with a process

    def redraw(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a pick must not render the cell again")

    monkeypatch.setattr(native, "render", redraw)
    again = kata.sheet({"mine": _block()}, {"front": (0, 0)}, size=(64, 48))
    assert (_counts(first), _counts(again)) == ((1, 0), (0, 1))
    np.testing.assert_array_equal(again.image.pixels, first.image.pixels)
    cell = again.cells[0]
    for x in (32, 34):
        first_hit = first.pick(cell.x + x, cell.y + 24)
        assert first_hit is not None
        assert again.pick(cell.x + x, cell.y + 24) == first_hit
    assert _counts(again) == (0, 1)


@pytest.mark.gpu
def test_pick_leads_back_to_the_model_the_view_and_the_point() -> None:
    models = {"one": {"part/a": _block(0.01)}, "two": {"part/b": _block(0.02)}}
    sheet = kata.sheet(models, {"front": (0, 0), "turned": (30, 20)})
    point = np.array([-0.1, -0.05, 0])
    pixels, _ = CameraPlane(sheet.views["turned"]["camera"], sheet.size).pixels(point[None])
    x, y = pixels[0].astype(int)
    cell = next(cell for cell in sheet.cells if (cell.model, cell.view) == ("two", "turned"))
    found = sheet.pick(cell.x + x, cell.y + y)
    assert found is not None
    assert (found["model"], found["view"], found["slot"]) == ("two", "turned", "part/b")
    np.testing.assert_allclose(found["position"], point, atol=0.001)
    assert sheet.pick(cell.x, cell.y - 1) is None
    assert sheet.pick(cell.x, cell.y) is None


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["morph", "region", "cage", "curve"])
def test_sheet_picks_the_same_primitive_as_the_picture(kind: str) -> None:
    panel = kata.Geometry.polygons(
        [[x, y, 0] for y in (-0.25, 0.25) for x in (-0.5, 0.0, 0.5)],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[2**63 + x for x in range(6)],
        face_ids=[51, 77],
    ).replace(
        point={"morph/lift": [[0, 0, 0.15]] * 6},
        face={"region/right": [False, True]},
        edge={"point": [[2, 5]], "region/rim": [True]},
    )
    if kind == "curve":
        panel = kata.Geometry(
            point={"id": [12, 13, 14], "position": [[0, -0.4, 0], [0, 0, 0], [0.2, 0.4, 0]], "curve_width": [0.1] * 3},
            edge={"point": [[0, 1], [1, 2]]},
        )
    looks: dict[str, dict[str, object]] = {
        "morph": {"morphs": {"lift": 1.0}},
        "region": {"only": "mesh:right"},
        "cage": {"cage": "mesh"},
    }
    scene = {"mesh": panel}
    view = {"position": [0.2, 0.1, 1.1], "look_at": [0, 0, 0], "fov": 52}
    look = {"shader": "clay", "msaa": True, **looks.get(kind, {})}
    size = (122, 80)
    picture = kata.render(scene, view, look=look, size=size)
    sheet = kata.sheet({"mine": scene}, {"close": view}, look=look, size=size)
    cell = sheet.cells[0]
    y, x = np.nonzero(picture.images["mask"].pixels)
    assert len(x) > 0
    for i in np.linspace(0, len(x) - 1, 7, dtype=int):
        expected = picture.pick(int(x[i]), int(y[i]))
        assert expected is not None
        assert sheet.pick(cell.x + int(x[i]), cell.y + int(y[i])) == {"model": "mine", "view": "close", **expected}


@pytest.mark.gpu
def test_picks_keep_the_part_order_on_a_cache_hit() -> None:
    left = _block()
    right = left.replace(point={"position": left.point["position"] + [0.5, 0, 0]})
    views = {"front": (0, 0)}
    first = kata.sheet({"both": {"left": left, "right": right}}, views, size=(201, 101))
    second = kata.sheet({"both": {"right": right, "left": left}}, views, size=first.size)
    assert _counts(second) == (0, 1)
    for sheet in (first, second):
        cell = sheet.cells[0]
        for x, slot in ((50, "left"), (150, "right")):
            hit = sheet.pick(cell.x + x, cell.y + 50)
            assert hit is not None
            assert hit["slot"] == slot


@pytest.mark.gpu
def test_one_empty_cell_does_not_stop_the_shared_frame() -> None:
    g = _block()
    models = {"equipped": {"skin": g, "band": g}, "bare": {"skin": g}}
    views = {"all": (0, 0), "band": {"camera": (0, 0), "look": {"hide": "skin"}}}
    panel = kata.sheet(models, views, size=(120, 120))
    for cell in panel.cells:
        hit = panel.pick(cell.x + 60, cell.y + 60)
        assert (hit is None) == (cell.model == "bare" and cell.view == "band")
    with pytest.raises(ValueError, match="visible geometry"):
        kata.sheet(models, {"blank": (0, 0)}, look={"hide": "*"})
    with pytest.raises(ValueError, match="unknown"):
        kata.sheet(models, {"all": (0, 0), "bad": {"camera": (0, 0), "look": {"only": "skin:unknown"}}})


@pytest.mark.gpu
@pytest.mark.parametrize("cached", [False, True])
def test_first_pick_uses_the_slots_and_selection_as_drawn(*, cached: bool) -> None:
    panel = kata.Geometry.polygons(
        [[x, y, 0] for y in (-0.5, 0.5) for x in (-1, 0, 1)],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        face_ids=[401, 402],
    ).replace(face={"region/left": [True, False], "region/right": [False, True]})
    parts = {"panel": panel}
    only = ["panel:right"]
    scene = {"mine": parts}
    views = {"front": (0, 0)}
    sheet = kata.sheet(scene, views, look={"only": only}, size=(100, 100))
    if cached:
        sheet = kata.sheet(scene, views, look={"only": only}, size=(100, 100))
        assert _counts(sheet) == (0, 1)
    only[0] = "panel:left"
    if cached:
        parts.clear()
    else:
        parts["panel"] = panel.replace(face={"id": [41, 73]})
    cell = sheet.cells[0]
    hit = sheet.pick(cell.x + 50, cell.y + 50)
    assert hit is not None
    assert hit["face"] == 402
    assert hit["regions"] == ["right"]


@pytest.mark.gpu
def test_auto_frame_ignores_parts_left_out_of_all_angle_views() -> None:
    hand = _block()
    far = hand.replace(point={"position": hand.point["position"] + [5, 0, 0]})
    models = {"mine": {"hand": hand, "other": far}}
    views = {
        "front": {"camera": (0, 0), "look": {"only": "hand"}},
        "side": {"camera": (40, 0), "look": {"hide": "other"}},
    }
    panel = kata.sheet(models, views, size=(128, 96))
    solo = kata.sheet({"mine": hand}, {"front": (0, 0), "side": (40, 0)}, size=panel.size)
    assert [v["camera"] for v in panel.views.values()] == [v["camera"] for v in solo.views.values()]


@pytest.mark.gpu
def test_since_closes_in_on_the_change_in_every_row() -> None:
    old, new = _block(), _block(0.004)
    views = {"front": (0, 0), "turned": (40, 0), "behind": (180, 0)}
    whole = kata.sheet({"reference": old, "mine": old}, views)
    closer = kata.sheet({"reference": _block(0.006), "mine": new}, views, since={"mine": old})
    # From behind there is nothing: the faces seen from there are left out.
    assert list(closer.views) == ["front", "turned"]
    (place,) = closer.report.value["changed"].values()
    np.testing.assert_allclose(place["at"][:2], (0.06, 0.04), atol=0.01)
    assert place["share_of_change"] == 1
    assert set(place["pictures"]) == {"front", "turned"}
    assert not any("camera" in told for told in closer.report.value["defaults"])
    for view, shown in closer.views.items():
        wide = CameraPlane(whole.views[view]["camera"], closer.size).pixel_mm
        assert CameraPlane(shown["camera"], closer.size).pixel_mm < wide / 2
        for model in ("reference", "mine"):
            cell = next(cell for cell in closer.cells if (cell.model, cell.view) == (model, view))
            middle = closer.pick(cell.x + closer.size[0] // 2, cell.y + closer.size[1] // 2)
            assert middle is not None
            assert (middle["model"], middle["view"]) == (model, view)
            np.testing.assert_allclose(middle["position"][:2], (0.06, 0.04), atol=0.012)
    # The cameras go back in, and show the same places again.
    np.testing.assert_array_equal(
        kata.sheet({"reference": _block(0.006), "mine": new}, closer.views, size=closer.size).image.pixels,
        closer.image.pixels,
    )


@pytest.mark.gpu
def test_since_without_a_visible_change_says_so_and_shows_the_views() -> None:
    with pytest.warns(UserWarning, match="no change"):
        sheet = kata.sheet({"mine": _block(0.0)}, TEN, since={"mine": _block(1e-7)})
    assert list(sheet.views) == list(TEN)
    assert sheet.report.value["changed"] == {}


@pytest.mark.gpu
def test_a_view_brings_its_own_camera_and_look() -> None:
    camera = kata.orbit_camera((0.06, 0.04, 0), height_m=0.05)
    views = {"front": (0, 0), "near": camera, "gloss": {"camera": (0, 0), "look": {"shader": "matcap"}}}
    sheet = kata.sheet({"mine": _block(0.01)}, views, target=(0, 0, 0), height_m=0.3)
    assert sheet.views["near"]["camera"] == camera
    assert sheet.views["front"]["camera"]["height"] == 0.3
    assert [view["look"]["shader"] for view in sheet.views.values()] == ["clay", "clay", "matcap"]
    assert sheet.views["gloss"]["look"]["cull"] == "back"


@pytest.mark.gpu
def test_a_small_edit_leaves_the_frame_and_so_the_other_rows() -> None:
    kata.sheet({"reference": _block(), "mine": _block()}, TEN)
    sheet = kata.sheet({"reference": _block(), "mine": _block(0.001)}, TEN)
    assert _counts(sheet) == (10, 10)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"models": {}}, "models maps names"),
        ({"models": {"原模": _block()}}, "printable ASCII"),
        ({"views": {"front": (0, 0, 1)}}, r"view 'front' needs \(azimuth, elevation\)"),
        ({"views": {"front": {"camera": (0, 0), "light": 1}}}, "has \\['light'\\]"),
        ({"since": {"other": _block()}}, r"the rows are \['mine'\]"),
    ],
)
def test_what_it_cannot_show_is_refused_with_the_way_out(change: dict[str, object], message: str) -> None:
    given = {"models": {"mine": _block()}, "views": {"front": (0, 0)}, **change}
    with pytest.raises((TypeError, ValueError), match=message):
        kata.sheet(**given)  # type: ignore[arg-type]


SIDES = {"front": (0, 0), "left": (-50, 0), "right": (50, 0)}


@pytest.mark.gpu
def test_a_small_change_beside_a_large_one_has_a_picture_of_its_own() -> None:
    old = _block()
    x = old.point["position"].copy()
    x[:, 2] += 0.02 * np.exp(-((x[:, 0] + 0.1) ** 2 + (x[:, 1] + 0.05) ** 2) / 0.02**2)
    x[:, 2] += 0.002 * np.exp(-((x[:, 0] - 0.12) ** 2 + (x[:, 1] - 0.08) ** 2) / 0.008**2)
    sheet = kata.sheet({"mine": old.replace(point={"position": x})}, SIDES, since={"mine": old})
    large, small = sheet.report.value["changed"].values()
    assert large["share_of_change"] > 5 * small["share_of_change"]
    np.testing.assert_allclose(small["at"][:2], (0.12, 0.08), atol=0.01)
    assert large["pictures"]
    assert small["pictures"]
    for place in (large, small):
        for name in place["pictures"]:
            cell = next(cell for cell in sheet.cells if cell.view == name)
            middle = sheet.pick(cell.x + sheet.size[0] // 2, cell.y + sheet.size[1] // 2)
            assert middle is not None
            np.testing.assert_allclose(middle["position"][:2], place["at"][:2], atol=0.025)


@pytest.mark.gpu
def test_places_without_room_are_told_with_a_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(SETTINGS["change"], "most", 2)
    old, new = _block(), _block(0.004, (-0.12, 0.1), (-0.12, -0.1), (0.12, -0.1))
    with pytest.warns(UserWarning, match="2 more places changed and have no picture"):
        sheet = kata.sheet({"mine": new}, SIDES, since={"mine": old})
    places = sheet.report.value["changed"].values()
    assert len(sheet.views) == 2
    left = [place for place in places if not place["pictures"]]
    assert len(left) == 2
    for place in left:
        assert 0 < place["window"][2] < 1
        middle = kata.render({"mine": new}, dict(place["camera"]), size=(80, 60)).pick(40, 30)
        assert middle is not None
        np.testing.assert_allclose(middle["position"][:2], place["at"][:2], atol=0.02)


@pytest.mark.gpu
def test_the_frame_holds_what_was_taken_away() -> None:
    old = _block()
    far = old.replace(point={"position": old.point["position"] + [1, 0, 0]})
    sheet = kata.sheet({"mine": {"board": old}}, {"front": (0, 0)}, since={"mine": {"board": old, "far": far}})
    (place,) = sheet.report.value["changed"].values()
    np.testing.assert_allclose(place["at"], (1, 0, 0), atol=0.02)
    assert sheet.report.value["warnings"] == ()


@pytest.mark.gpu
def test_what_the_views_do_not_cover_or_show_is_told() -> None:
    old = _block()
    with pytest.warns(UserWarning, match="lies outside") as told:
        kata.sheet(
            {"mine": _block(0.004)}, {"front": (0, 0)}, since={"mine": old}, target=(-0.1, -0.05, 0), height_m=0.05
        )
    assert "no change" in str(told[0].message)

    def scene(color: list[float], bump_m: float) -> dict[str, kata.Geometry | kata.Data]:
        paint = kata.Data({"open_pbr": {"base_color": color}})
        board = _block(bump_m)
        board = board.replace(
            face={"material": np.zeros(len(board.face["id"]), dtype=int)}, whole={"materials": ("material/paint",)}
        )
        return {"board": board, "material/paint": paint}

    before, after = {"mine": scene([0.8, 0.8, 0.8], 0)}, {"mine": scene([0.9, 0.1, 0.1], 0.004)}
    with pytest.warns(UserWarning, match="material/paint"):
        sheet = kata.sheet(after, {"front": (0, 0)}, since=before)
    assert sheet.report.value["unseen"] == ("material/paint",)
    with pytest.warns(UserWarning, match="too wide"):
        painted = kata.sheet(after, {"front": (0, 0)}, since=before, look={"msaa": True})
    assert painted.report.value["unseen"] == ()
    whole, *spots = painted.report.value["changed"].values()
    assert whole["across_m"] > 0.35
    assert spots
    assert all(spot["part_of"] == "#1" and spot["pictures"] for spot in spots)


@pytest.mark.gpu
def test_an_attribute_has_one_scale_in_all_rows() -> None:
    low, high = (
        board.replace(point={"height": (board.point["position"][:, 1] * times).astype("f")})
        for board, times in ((_block(), 1), (_block(), 3))
    )
    look = {"shader": "attribute", "attribute": "height"}
    sheet = kata.sheet({"low": low, "high": high}, {"front": (0, 0)}, look=look)
    np.testing.assert_allclose(sheet.views["front"]["look"]["range"], (-0.45, 0.45), atol=1e-6)


@pytest.mark.gpu
def test_the_look_of_a_picture_goes_back_in() -> None:
    red = kata.Image(np.full((30, 40, 3), (200, 30, 30), dtype=np.uint8))
    look = {"shader": "matcap", "backdrop": red}
    values = {"mine": _block()}
    picture = kata.render(values, [0, 0], look=look, size=(80, 60))
    np.testing.assert_array_equal(
        kata.render(values, [0, 0], look=picture.look, size=(80, 60)).images["color"].pixels,
        picture.images["color"].pixels,
    )
    camera = picture.camera
    given = kata.sheet(values, {"front": camera}, look=picture.look, size=(80, 60))
    own = kata.sheet(values, {"front": {"camera": camera, "look": picture.look}}, look={}, size=(80, 60))
    cell = given.cells[0]
    for sheet in (given, own):
        np.testing.assert_array_equal(
            sheet.image.pixels[cell.y : cell.y + 60, cell.x : cell.x + 80], picture.images["color"].pixels[..., :3]
        )


@pytest.mark.gpu
def test_the_frame_includes_cut_edges_and_can_leave_a_cell_empty() -> None:
    board = kata.Geometry.polygons([[-3, -1, 0], [1, -1, 0], [1, 1, 0], [-3, 1, 0]], [0, 1, 2, 3], 4)
    views = {
        name: {"camera": (0, 0), "look": {"clip": {"origin": np.array([x, 0, 0]), "normal": [1, 0, 0]}}}
        for name, x in (("end", -1), ("empty", 2))
    }
    sheet = kata.sheet({"board": board}, views, size=(100, 100))
    np.testing.assert_allclose(sheet.views["end"]["camera"]["look_at"], [0, 0, 0])
    assert sheet.views["end"]["camera"]["height"] == pytest.approx(2.2)
    for cell in sheet.cells:
        for x in (10, 90):
            assert (sheet.pick(cell.x + x, cell.y + 50) is None) == (cell.view == "empty")
    with pytest.raises(ValueError, match="visible geometry"):
        kata.sheet({"board": board}, {"empty": views["empty"]})


@pytest.mark.gpu
def test_each_row_has_a_scale_bar_and_picks_in_its_own_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    banners = []
    raster = native.svg_raster

    def record(svg: str, width: int, height: int) -> object:
        banners.append(svg)
        return raster(svg, width, height)

    monkeypatch.setattr(native, "svg_raster", record)
    small = _block()
    origin = [2, 1, 3]
    large = small.replace(point={"position": small.point["position"] * 2 + origin})
    views = {
        "front": kata.orbit_camera([0, 0, 0], height_m=0.4),
        "side": {**kata.orbit_camera([0, 0, 0], distance_m=1, azimuth_deg=30), "crop": [0.25, 0.25, 0.5, 0.5]},
    }
    sheet = kata.sheet({"a": small, "b": large}, views, rows={"b": {"origin": origin, "scale": 0.5}}, size=(300, 200))
    assert any("a / front" in svg and ">120 mm<" in svg for svg in banners)
    assert any("b / front" in svg and ">240 mm<" in svg for svg in banners)
    assert any("mm at target" in svg for svg in banners)
    for view in views:
        a, b = (cell for cell in sheet.cells if cell.view == view)
        one, two = (sheet.pick(cell.x + 121, cell.y + 86) for cell in (a, b))
        assert one is not None
        assert two is not None
        assert one["face"] == two["face"]
        np.testing.assert_allclose(two["position"], np.array(one["position"]) * 2 + origin, atol=1e-6)
        assert two["depth"] == pytest.approx(one["depth"] * 2)


@pytest.mark.gpu
def test_row_clip_uses_original_coordinates_and_the_report_names_each_reused_cell() -> None:
    models = {"a": _block(), "b": _block()}
    views = {"left": (0, 0), "right": {"camera": (0, 0), "look": {"clip": {"origin": [0, 0, 0], "normal": [1, 0, 0]}}}}
    sheet = kata.sheet(models, views, size=(200, 200))
    assert _counts(sheet) == (2, 2)
    assert sheet.report.value["cells"]["a"] == {"left": "drawn", "right": "drawn"}
    again = kata.sheet(
        models,
        sheet.views,
        size=sheet.size,
        look={},
        rows={"b": {"origin": [0.1, 0, 0], "scale": 2, "clip": {"origin": [0.1, 0, 0], "normal": [-1, 0, 0]}}},
    )
    assert _counts(again) == (1, 3)
    assert again.report.value["cells"] == {
        "a": {"left": "cached", "right": "cached"},
        "b": {"left": "drawn", "right": "cached"},
    }
    for cell in again.cells:
        if cell.model == "b":
            assert again.pick(cell.x + 80, cell.y + 100) is not None
            assert again.pick(cell.x + 120, cell.y + 100) is None


@pytest.mark.gpu
def test_since_finds_changes_in_the_shared_frame_and_picks_the_original() -> None:
    sheet = kata.sheet(
        {"new": _block(0.004)},
        {"front": (0, 0)},
        since={"new": _block()},
        rows={"new": {"origin": [0.06, 0.04, -0.1], "scale": 2}},
        size=(400, 300),
    )
    report = sheet.report.value
    (place,) = report["changed"].values()
    np.testing.assert_allclose(place["at"], (0, 0, 0.2), atol=0.012)
    assert report["checks"] == {"drawn": 2, "cached": 0}
    assert report["cells"]["new"]["front"] == "drawn"
    assert _counts(sheet) == (3, 0)
    (cell,) = sheet.cells
    hit = sheet.pick(cell.x + 200, cell.y + 150)
    assert hit is not None
    np.testing.assert_allclose(hit["position"][:2], (0.06, 0.04), atol=0.01)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan"), True])
def test_row_scale_must_be_positive_and_finite(scale: float) -> None:
    with pytest.raises((ValueError, TypeError), match="scale"):
        kata.sheet({"mine": _block()}, rows={"mine": {"scale": scale}})


def test_rows_check_names_origins_and_planes() -> None:
    models = {"mine": _block()}
    with pytest.raises(ValueError, match="other"):
        kata.sheet(models, rows={"other": {}})
    with pytest.raises(ValueError, match="origin"):
        kata.sheet(models, rows={"mine": {"origin": [0, 0]}})
    with pytest.raises(ValueError, match="normal"):
        kata.sheet(models, rows={"mine": {"clip": {"origin": [0, 0, 0], "normal": [0, 0, 0]}}})
    with pytest.raises(ValueError, match="clip"):
        kata.sheet(models, look={"clip": {"normal": [1, 0, 0]}})


@pytest.mark.gpu
def test_the_cut_includes_a_surface_on_the_plane() -> None:
    panel = kata.Geometry.polygons([[x, y, 0.1] for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]], [0, 1, 2, 3], 4)
    look = {"clip": {"origin": [0, 0, 0.1], "normal": [0, 0, -1]}}
    sheet = kata.sheet({"panel": panel}, {"front": (0, 0)}, look=look, size=(80, 80))
    (cell,) = sheet.cells
    assert sheet.pick(cell.x + 40, cell.y + 40) is not None


@pytest.mark.gpu
@pytest.mark.parametrize("height", [None, 0.5])
def test_since_uses_only_the_depth_of_the_row_that_changed(height: float | None) -> None:
    old, new = _block(), _block(0.008)
    models = {"far": new, "near": old}
    views = {"front": kata.orbit_camera([0, 0, 0], height_m=height, distance_m=1)}
    rows: dict[str, RowSettings] = {"near": {"scale": 2, "origin": [0, 0, -0.15]}}
    one = kata.sheet(models, views, rows=rows, since={"far": old}, size=(300, 240))
    both = kata.sheet(models, views, rows=rows, since={"near": old, "far": old}, size=one.size)
    assert both.report.value["changed"] == one.report.value["changed"]
    np.testing.assert_allclose(both.report.value["changed"]["#1"]["at"], [0.06, 0.04, 0], atol=0.01)


@pytest.mark.gpu
def test_since_counts_the_shared_part_of_two_coplanar_changes_once() -> None:
    def strip(end: float) -> kata.Geometry:
        return kata.Geometry.polygons(
            [[-0.3, -0.03, 0], [end, -0.03, 0], [end, 0.03, 0], [-0.3, 0.03, 0]], [0, 1, 2, 3], 4
        )

    old = strip(0)
    models = {"A": strip(0.28), "B": strip(0.14)}

    def compare(*names: str) -> kata.Sheet:
        return kata.sheet(models, {"front": (0, 0)}, size=(400, 240), height_m=0.6, since=dict.fromkeys(names, old))

    one = compare("A")
    np.testing.assert_allclose(one.report.value["changed"]["#1"]["at"], [0.14, 0, 0])
    for both in (compare("A", "B"), compare("B", "A")):
        assert both.report.value["changed"] == one.report.value["changed"]
        assert both.views == one.views
        assert both.png == one.png


def test_since_keeps_the_strongest_change_per_pixel_at_each_depth() -> None:
    size = (32, 8)
    camera = kata.orbit_camera([0, 0, 0], height_m=0.25)
    plane = CameraPlane(camera, size)

    def change(depth: float, left: int, right: int) -> tuple[changes.Shot, changes.Shot]:
        color = np.zeros((*size[::-1], 3), np.uint8)
        z = np.full(size[::-1], depth, np.float32)
        before = changes.Shot(color, z, np.zeros((*size[::-1], 2), np.int32), ["mesh"], camera, {}, cached=False)
        after = color.copy()
        after[4, [4, 28], 0] = [left, right]
        return before, before._replace(color=after)

    pairs = [change(1, 180, 90), change(1.5, 100, 0), change(1, 80, 200)]
    places, total = changes.places({"front": (plane, pairs)}, SETTINGS["change"])
    assert total == 180 + 100 + 200
    assert sorted(p.amount for p in places) == [100, 180, 200]
