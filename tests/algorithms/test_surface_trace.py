"""Lines traced on a surface from a few picks, and the smooth shape of a low-poly surface to trace them on."""

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Geometry
from kata.algorithms import mesh, skin, surface


def _tube(sides: int = 12, rings: int = 7, radius: float = 0.03) -> Geometry:
    turns = [i / sides * math.tau for i in range(sides)]
    rows = [[[radius * math.cos(a), radius * math.sin(a), 0.01 * k] for a in turns] for k in range(rings)]
    tube: Geometry = surface.subd_cage(rows, closed=True)
    return tube


def _sheet(height: Callable[[float, float], float], half: int = 20, step: float = 0.002) -> Geometry:
    """A grid over x and y with z from `height(x, y)`, facing +z."""
    axis = [i * step for i in range(-half, half + 1)]
    sheet: Geometry = surface.subd_cage([[[x, y, height(x, y)] for x in axis] for y in axis])
    return sheet


def _fold(at: float = 0.004, slope: float = 0.5) -> Geometry:
    return _sheet(lambda x, _y: slope * abs(x - at))


def _controls(traced: dict[str, Any], name: str) -> NDArray[np.float64]:
    curve = traced["curves"][name]["curve"]
    return np.array([curve["controls"][key] for key in curve["order"]])


def _points(traced: dict[str, Any], name: str, count: int = 100) -> NDArray[np.float64]:
    samples = surface.curve_sample(traced["curves"][name]["curve"], count=count)["samples"]
    return np.array([sample["point"] for sample in samples])


def test_round_facets_recovers_the_round_shape_and_keeps_regions() -> None:
    tube = _tube()
    marked = np.arange(len(tube.face["size"])) < 12
    tube = tube.replace(face={"region/low": marked})
    smooth, report = surface.round_facets(tube)
    radii = np.hypot(*smooth.point["position"][:, :2].T)
    sagitta = 0.03 * (1 - math.cos(math.pi / 12))
    assert np.abs(radii - 0.03).max() < 0.1 * sagitta
    assert report["faces"] == [72, 72 * 2 * 16]
    assert report["moved_m"] < 0.1 * sagitta
    low = smooth.point["position"][smooth.corner["point"].reshape(-1, 3)[smooth.face["region/low"]]]
    assert int(smooth.face["region/low"].sum()) == 12 * 2 * 16
    assert float(low[..., 2].max()) == pytest.approx(0.01, abs=1e-6)


def test_round_facets_keeps_edges_sharper_than_the_angle() -> None:
    fold = _fold(at=0.0, slope=1.0)
    sharp, _ = surface.round_facets(fold)
    round_, report = surface.round_facets(fold, angle_deg=120)
    at_fold = [skin.closest_points(g, [[0, 0, 0]])["distance"][0] for g in (sharp, round_)]
    assert at_fold[0] < 1e-6
    assert at_fold[1] > 1e-4
    assert report["moved_m"] == pytest.approx(at_fold[1], rel=0.2)


@pytest.mark.parametrize("row_mm", [16, 8, 4, 2, 1])
@pytest.mark.parametrize("rise", [1, -1])
def test_round_facets_keeps_a_flat_side_flat_beside_a_narrow_fold(row_mm: int, rise: int) -> None:
    """A strip 1 mm wide turns by 50 degrees between two flat sides made of wider or narrower rows."""
    half, full, count = math.radians(25), math.radians(50), 16 // row_mm
    out = [(-row_mm * i, 0.0) for i in range(count, -1, -1)]
    up = [
        (math.cos(half) + row_mm * i * math.cos(full), math.sin(half) + row_mm * i * math.sin(full))
        for i in range(count + 1)
    ]
    rows = [[[x / 1000, 0.004 * k, rise * z / 1000] for x, z in out + up] for k in range(5)]
    smooth, _ = surface.round_facets(surface.subd_cage(rows))
    place = smooth.point["position"]
    assert np.abs(place[place[:, 0] < 0][:, 2]).max() < 5e-5


def test_round_facets_follows_a_wave_through_its_flat_places() -> None:
    """On rows of one size a flat place is where the bend changes its side, and no fold."""

    def height(x: float, _y: float) -> float:
        return 0.004 * math.sin(100 * x)

    smooth, _ = surface.round_facets(_sheet(height, half=6, step=0.0067))
    place = smooth.point["position"][np.abs(smooth.point["position"][:, :2]).max(1) < 0.033]
    assert np.abs(place[:, 2] - 0.004 * np.sin(100 * place[:, 0])).max() < 5e-5


def test_round_facets_keeps_the_shares_of_uneven_rows_round_a_tube() -> None:
    """Rows that turn alike bend alike, however wide they are."""
    turns = np.cumsum([0.4, 0.2] * 10) * math.tau / 6
    tube = surface.subd_cage(
        [[[0.03 * math.cos(a), 0.03 * math.sin(a), 0.01 * k] for a in turns] for k in range(4)], closed=True
    )
    radii = np.hypot(*surface.round_facets(tube)[0].point["position"][:, :2].T)
    assert np.abs(radii - 0.03).max() < 1.2 * 0.03 * (1 - math.cos(0.2 * math.tau / 6))


def test_line_passes_its_picks_and_lies_on_the_smooth_surface() -> None:
    turns = [0.1, 0.9, 1.7, 2.6]
    picks = [[0.03 * math.cos(a), 0.03 * math.sin(a), 0.02 + 0.005 * a] for a in turns]
    smooth, _ = surface.round_facets(_tube())
    traced = surface.curve_trace(smooth, picks, "band")
    radii = np.hypot(*_points(traced, "band")[:, :2].T)
    assert np.abs(radii - 0.03).max() < 2e-4
    assert max(pick["moved_m"] for pick in traced["picks"]) < 1e-4
    assert traced["off_surface_m"] < 1.5e-4
    assert traced["warnings"] == []
    assert traced["curves"]["band"]["curve"]["order"][:2] == ["band.0", "band.1"]
    # On the flat faces the same line dips between the corners.
    faceted = surface.curve_trace(_tube(), picks, "band", tolerance_m=2e-5)
    assert np.hypot(*_points(faceted, "band")[:, :2].T).min() < 0.0293


def test_follow_slides_to_the_fold_and_reports_the_turn() -> None:
    picks = [[0.005, -0.03, 0], [0.001, -0.01, 0], [0.006, 0.01, 0], [0.002, 0.03, 0]]
    grooved = surface.curve_trace(_fold(), picks, "fold", follow="groove")
    assert np.abs(_points(grooved, "fold")[:, 0] - 0.004).max() < 5e-4
    turn = -2 * math.degrees(math.atan(0.5))
    assert [pick["across_deg"] for pick in grooved["picks"]] == pytest.approx([turn] * 4, abs=2)
    assert grooved["warnings"] == []
    ridge = surface.curve_trace(_fold(slope=-0.5), picks, "fold", follow="ridge")
    assert np.abs(_points(ridge, "fold")[:, 0] - 0.004).max() < 5e-4
    assert ridge["picks"][1]["across_deg"] == pytest.approx(-turn, abs=2)


def test_a_line_beside_the_fold_shows_in_the_turns_and_does_not_slide_out_of_reach() -> None:
    seam = [[x, y, 0.5 * (x - 0.004)] for x, y in ((0.004, -0.03), (0.007, -0.01), (0.013, 0.01), (0.02, 0.03))]
    drawn = surface.curve_trace(_fold(), seam, "seam")
    turns = [abs(pick["across_deg"]) for pick in drawn["picks"]]
    assert turns[0] > 40
    assert turns[-1] < 1
    lost = surface.curve_trace(_fold(), seam, "seam", follow="groove", reach_m=0.004)
    assert np.abs(_points(lost, "seam")[-1] - seam[-1]).max() < 0.004
    (warning,) = lost["warnings"]
    assert "no clear groove within 4.0 mm" in warning
    assert "near points" in warning


def test_where_a_groove_fades_out_it_is_told_how_far_the_line_was_carried() -> None:
    fading = _sheet(lambda x, y: 0.5 * abs(x) * max(0, min(1, (0.018 - y) / 0.004)))
    picks = [[0.003, y, 0] for y in (-0.036, -0.018, 0, 0.018, 0.036)]
    traced = surface.curve_trace(fading, picks, "a", follow="groove", reach_m=0.004)
    (warning,) = [text for text in traced["warnings"] if "no clear groove" in text]
    told = re.search(r"near points 3, 4, where the line passes up to ([\d.]+) mm from them", warning)
    assert told is not None
    assert float(told[1]) == pytest.approx(traced["picks"][3]["moved_m"] * 1e3, abs=0.051)
    assert float(told[1]) > 1


def test_nothing_to_follow_leaves_the_line_as_picked() -> None:
    picks = [[-0.02, -0.02, 0], [0, 0.005, 0], [0.02, 0.02, 0]]
    flat = _sheet(lambda _x, _y: 0.0)
    followed = surface.curve_trace(flat, picks, "a", follow="ridge")
    assert _controls(followed, "a") == pytest.approx(_controls(surface.curve_trace(flat, picks, "a"), "a"))
    assert "left as picked" in followed["warnings"][0]


def test_wrong_depth_is_named() -> None:
    picks = [[-0.02, 0, 0], [0, 0, 0.012], [0.02, 0, 0]]
    traced = surface.curve_trace(_sheet(lambda _x, _y: 0.0), picks, "a")
    assert [pick["off_surface_m"] for pick in traced["picks"]] == pytest.approx([0, 0.012, 0], abs=1e-6)
    (warning,) = traced["warnings"]
    assert "point 1 is 12.0 mm off the surface" in warning
    assert np.abs(_points(traced, "a")[:, 2]).max() < 1e-6


def test_mirrored_line_meets_its_other_side_without_a_corner() -> None:
    bowl = _sheet(lambda x, y: 5 * (x * x + y * y))
    picks = [[0.03, -0.01, 0.005], [0.015, 0.0, 0.0011], [0.0004, 0.012, 0.0007]]
    traced = surface.curve_trace(bowl, picks, "rim.L", mirror=True)
    left, right = _points(traced, "rim.L"), _points(traced, "rim.R")
    assert right == pytest.approx(left * [-1, 1, 1])
    assert left[-1][0] == 0
    step = left[-1] - left[-2]
    assert abs(step[1]) < 0.05 * abs(step[0])
    assert set(traced["drawing"]) == {"rim.L", "rim.R"}
    assert traced["curves"]["rim.R"]["curve"]["order"][0] == "rim.R.0"
    assert traced["warnings"] == []


def test_mirror_of_a_line_in_the_plane_and_of_a_lopsided_surface() -> None:
    bowl = _sheet(lambda x, y: 5 * (x * x + y * y))
    middle = surface.curve_trace(
        bowl, [[0.0003, -0.03, 0.0045], [0.0, 0.0, 0.0], [-0.0002, 0.03, 0.0045]], "mid", mirror=True
    )
    assert list(middle["curves"]) == ["mid"]
    assert np.abs(_controls(middle, "mid")[:, 0]).max() == 0
    lopsided = surface.curve_trace(_fold(at=0.0, slope=0.0), [[0.01, -0.02, 0], [0.01, 0.02, 0]], "a", mirror=True)
    assert lopsided["warnings"] == []
    slanted = _sheet(lambda x, _y: 0.3 * max(-x, 0.0))
    uneven = surface.curve_trace(slanted, [[0.02, -0.02, 0], [0.02, 0.02, 0]], "a", mirror=True)
    assert set(uneven["curves"]) == {"a", "a.mirror"}
    assert "the mirrored curve is up to 5.7 mm off" in uneven["warnings"][0]


def test_closed_line_runs_on_through_its_start() -> None:
    smooth, _ = surface.round_facets(_tube(sides=24))
    picks = [[0.03 * math.cos(a), 0.03 * math.sin(a), 0.03] for a in (0.3, 1.8, 3.3, 5.0)]
    traced = surface.curve_trace(smooth, picks, "loop", closed=True)
    assert traced["curves"]["loop"]["curve"]["closed"]
    assert traced["length_m"] == pytest.approx(math.tau * 0.03, rel=0.01)
    line = _points(traced, "loop")
    assert np.abs(np.hypot(line[:, 0], line[:, 1]) - 0.03).max() < 2e-4
    assert np.abs(line[:, 2] - 0.03).max() < 5e-4
    assert len(traced["drawing"]["loop"].edge["point"]) == len(traced["drawing"]["loop"].point["id"])


def test_line_across_a_hole_and_beside_a_border_says_so() -> None:
    sheet = _sheet(lambda _x, _y: 0.0)
    centers = sheet.point["position"][sheet.corner["point"]].reshape(-1, 4, 3).mean(1)
    keep = np.abs(centers[:, :2]).max(1) > 0.006
    corners = sheet.corner["point"].reshape(-1, 4)[keep].ravel()
    holed = Geometry.polygons(sheet.point["position"], corners, 4)
    across = surface.curve_trace(holed, [[-0.02, 0.001, 0], [0.02, 0.001, 0]], "a")
    assert "between points 0 and 1 there is a hole" in across["warnings"][0]
    beside = [[-0.03, 0.039, 0], [0, 0.0385, 0], [0.03, 0.039, 0]]
    rim = surface.curve_trace(sheet, beside, "a", follow="groove")
    assert "the surface ends within reach" in rim["warnings"][0]
    assert rim["picks"][1]["across_deg"] is None


@pytest.mark.parametrize(
    ("picks", "settings", "message"),
    [
        ([[0, 0]], {}, "at least two points"),
        ([[0, 0], [1, 0], [1, 0]], {}, "points 1 and 2 are the same"),
        ([[0, 0], [1, 0], [1, 1], [0, 0]], {"closed": True}, "repeats the first"),
        ([[-1, 0], [1, 0], [1, 1]], {"closed": True, "mirror": True}, "point 0 is 10.0 mm across x = 0"),
        ([[3, 0], [-2, 1], [2, 2]], {"mirror": True}, "point 1 is 20.0 mm across x = 0"),
        ([[0, 0], [1, 0]], {"reach_m": 0}, "reach_m.*finite real number > 0"),
        ([[0, 0], [1, 0]], {"follow": "valley"}, "'follow' of .* must be one of"),
        ([[0, 0], [1, 0]], {"name": ""}, "name must be"),
    ],
)
def test_picks_that_give_no_line_are_refused(picks: list[list[float]], settings: dict[str, Any], message: str) -> None:
    points = [[x / 100, y / 100, 0.0] for x, y in picks]
    with pytest.raises(ValueError, match=message):
        surface.curve_trace(_sheet(lambda _x, _y: 0.0), points, **{"name": "a", **settings})


def test_picks_at_one_place_of_the_surface_are_refused() -> None:
    above: list[list[float]] = [[0, 0, 0], [0, 0, 0.01], [0.01, 0, 0]]
    with pytest.raises(ValueError, match="points 0 and 1 meet at one place"):
        surface.curve_trace(_sheet(lambda _x, _y: 0.0), above, "a")


def test_traced_curves_pull_a_cage_as_they_are() -> None:
    hill = _sheet(lambda x, y: 0.01 * math.exp(-(x * x + y * y) / 2e-4))
    traced = surface.curve_trace(hill, [[0.03, 0, 0], [0.012, 0, 0.005], [0, 0, 0.01]], "over", mirror=True)
    flat = surface.subd_cage([[[x / 100, y / 100, 0] for x in range(-4, 5)] for y in range(-4, 5)])
    pulled, report = surface.subd_fit(flat, settings={"curves": traced["curves"]})
    assert set(report["curves"]) == {"over", "over.mirror"}
    top = skin.closest_points(surface.subd_evaluate(pulled, level=3)[0], [[0, 0, 0.01]])["distance"][0]
    assert top < 1e-3


@pytest.mark.parametrize("over", [0.0, 1e-6, -1e-6, -7e-5, -1e-3])
def test_an_end_near_the_mirror_plane_never_pulls_the_other_end_to_it(over: float) -> None:
    bowl = _sheet(lambda x, y: 5 * (x * x + y * y))
    traced = surface.curve_trace(bowl, [[0.03, -0.01, 0.005], [over, 0.01, 0.0005]], "rim.L", mirror=True)
    first, last = _points(traced, "rim.L")[[0, -1]]
    assert first == pytest.approx([0.03, -0.01, 0.005], abs=1e-5)
    assert last == pytest.approx([0, 0.01, 0.0005], abs=1e-5)


def test_a_loop_on_one_side_is_mirrored_whole() -> None:
    bowl = _sheet(lambda x, y: 5 * (x * x + y * y))
    ring = [[0.015 + 0.01 * math.cos(a), 0.01 * math.sin(a), 0.0] for a in (0.5, 2.0, 3.6, 5.2)]
    picks = [[x, y, 5 * (x * x + y * y)] for x, y, _ in ring]
    traced = surface.curve_trace(bowl, picks, "eye.L", closed=True, mirror=True)
    assert traced["curves"]["eye.R"]["curve"]["closed"]
    assert _points(traced, "eye.R") == pytest.approx(_points(traced, "eye.L") * [-1, 1, 1])
    assert traced["warnings"] == []


def _parts(gap: float, right: Callable[[float], float], *, lid: bool = False) -> Geometry:
    """Two sheets that meet in a V at x = 0, the right one `gap` away. A `lid` closes the left one from below."""
    rows = [i * 0.002 for i in range(21)]
    left = surface.subd_cage([[[x - 0.04, y - 0.02, 0.9 * (0.04 - x)] for x in rows] for y in rows])
    other = surface.subd_cage([[[x + gap, y - 0.02, right(x)] for x in rows] for y in rows])
    corners = [np.asarray(part.corner["point"], dtype=np.int64) for part in (left, other)]
    points = np.concatenate((left.point["position"], other.point["position"], [[-0.04, 0, -0.01]]))
    faces = np.concatenate((corners[0], corners[1] + len(left.point["id"]))).reshape(-1, 4).tolist()
    if lid:
        faces += [[k * 21 + 20, len(points) - 1, len(points) - 1, k * 21 + 41] for k in range(20)]
    return Geometry.polygons(points, faces, 4)


def test_parts_that_nearly_touch_are_one_surface() -> None:
    parts = _parts(5e-6, lambda x: 0.9 * x)
    smooth, report = surface.round_facets(parts)
    for reference in (parts, smooth):
        for beside in (-0.002, 0.0, 0.003):
            picks = [[beside, y, 0.9 * abs(beside)] for y in (-0.018, 0, 0.018)]
            traced = surface.curve_trace(reference, picks, "seam", follow="groove")
            assert np.abs(_points(traced, "seam")[:, 0]).max() < 1e-4
            assert traced["picks"][1]["across_deg"] < -80
            assert traced["warnings"] == []
    assert report["joined"] == 21


def test_a_hidden_face_that_closes_a_part_does_not_end_the_groove() -> None:
    closed = _parts(5e-6, lambda x: 0.9 * x, lid=True)
    smooth, report = surface.round_facets(closed)
    assert report["joined"] == 21
    for reference in (closed, smooth):
        for beside in (-0.002, 0.003):
            picks = [[beside, y, 0.9 * abs(beside)] for y in (-0.018, 0, 0.018)]
            traced = surface.curve_trace(reference, picks, "seam", follow="groove")
            assert np.abs(_points(traced, "seam")[:, 0]).max() < 2e-4
            assert traced["picks"][1]["across_deg"] < -80
            assert traced["warnings"] == []


def test_a_narrow_opening_in_one_part_stays_open() -> None:
    points = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0], [0, -1, 0], [2, -1, 0], [1, 5e-5, 0]]
    faces = [[0, 7, 3], [7, 2, 4], [7, 4, 3], [0, 5, 1], [1, 5, 6], [1, 6, 2]]
    assert surface.round_facets(Geometry.polygons(points, faces))[1]["joined"] == 0


def test_a_gap_nearer_than_the_groove_found_is_named() -> None:
    parts = _parts(1e-3, lambda x: 0.4 * abs(x - 0.004))
    picks = [[0.0015, y, 0.4 * 0.0035] for y in (-0.018, 0, 0.018)]
    traced = surface.curve_trace(parts, picks, "seam", follow="groove", reach_m=0.005)
    assert np.abs(_points(traced, "seam")[:, 0] - 0.005).max() < 5e-4
    assert any("the surface ends nearer to points 0, 1, 2 than the groove" in text for text in traced["warnings"])


def test_a_groove_that_runs_out_at_the_end_of_the_surface_has_no_gap_beside_it() -> None:
    # The surface ends in a slanted border across the groove.
    rows = [i * 0.002 for i in range(21)]
    slanted = surface.subd_cage(
        [[[x - 0.02, y + 0.5 * x, 0.5 * abs(x - 0.024)] for x in rows] for y in (k * 0.002 for k in range(26))]
    )
    picks = [[0.001, 0.0115, 0], [0.001, 0.035, 0], [0.001, 0.06, 0]]
    traced = surface.curve_trace(slanted, [[x, y, 0.5 * 0.003] for x, y, _ in picks], "run", follow="groove")
    assert np.abs(_points(traced, "run")[:, 0] - 0.004).max() < 5e-4
    assert not any("the surface ends nearer" in text for text in traced["warnings"])


def test_wrong_depth_is_named_however_far_apart_the_points_are() -> None:
    traced = surface.curve_trace(_sheet(lambda _x, _y: 0.0), [[-0.03, 0, 0.014], [0.03, 0, 0.0]], "a")
    assert "point 0 is 14.0 mm off the surface" in traced["warnings"][0]


@pytest.mark.parametrize(
    ("order", "message"),
    [([0, 2, 1, 3], "points 1 and 2 look out of order"), ([1, 0, 2, 3], "runs back on itself at point 1")],
)
def test_points_out_of_order_are_named(order: list[int], message: str) -> None:
    line = [[-0.03, 0, 0], [-0.01, 0.002, 0], [0.01, 0.0, 0], [0.03, 0.002, 0]]
    sheet = _sheet(lambda _x, _y: 0.0)
    assert surface.curve_trace(sheet, line, "a")["warnings"] == []
    (warning,) = surface.curve_trace(sheet, [line[i] for i in order], "a")["warnings"]
    assert message in warning


def test_a_sharp_corner_is_offered_as_two_lines() -> None:
    tip = [[-0.02, 0.004, 0], [0.02, 0.0, 0], [-0.02, -0.004, 0]]
    (warning,) = surface.curve_trace(_sheet(lambda _x, _y: 0.0), tip, "a")["warnings"]
    assert "where it is a sharp corner, trace two lines that meet there" in warning


def test_a_gentle_ridge_gives_a_smooth_line() -> None:
    hill = _sheet(lambda x, _y: -x * x / 0.06)
    picks = [[0.003, -0.03, 0], [-0.002, 0, 0], [0.004, 0.03, 0]]
    across = _points(surface.curve_trace(hill, picks, "top", follow="ridge"), "top")[:, 0]
    assert np.abs(across).max() < 3e-4


def test_curves_are_told_apart_and_print_short() -> None:
    sheet = _sheet(lambda _x, _y: 0.0)
    drawn = [surface.curve_trace(sheet, [[-0.02, y, 0], [0.02, y, 0]], name) for name, y in (("a", 0.0), ("b", 0.01))]
    groups = [int(line["drawing"][name].point["curve_group"][0]) for line, name in zip(drawn, "ab", strict=True)]
    assert groups[0] != groups[1]
    assert len(str(drawn[0])) < 1500


def test_section_lines_join_the_segments() -> None:
    ring = surface.surface_section(_tube(), {"origin": [0, 0, 0.025], "normal": [0, 0, 1]})
    (loop,) = ring["outlines"]
    assert loop["closed"]
    assert len(loop["points"]) == len(ring["segments"]) == 24
    steps = np.diff(np.array([*loop["points"], loop["points"][0]]), axis=0)
    assert np.linalg.norm(steps, axis=1).sum() == pytest.approx(24 * 0.03 * math.sin(math.pi / 12), rel=1e-4)
    cut = surface.surface_section(_fold(), {"origin": [0, 0.001, 0], "normal": [0, 1, 0]})
    (line,) = cut["outlines"]
    across = np.array(line["points"])[:, 0]
    assert not line["closed"]
    assert len(across) == len(cut["segments"]) + 1
    assert np.all(np.diff(across) > 0) or np.all(np.diff(across) < 0)


HAND = [(0.0, 0.007), (0.017, 0.0065), (0.034, 0.006)]
"""Where three fingers stand side by side in x at their roots, and how thick they are there."""


def _finger(at: float, radius: float, *, lean: float = 0.2, bend: float = 6.0) -> Geometry:
    """A tube that leans sideways and bends forward as it goes up, thinner towards its end, closed at none."""
    turn = np.arange(24) * math.pi / 12
    rows = []
    for up in np.linspace(0, 0.06, 40):
        middle = np.array([at + lean * up, up, bend * up**2])
        way = np.array([lean, 1, 2 * bend * up]) / math.hypot(lean, 1, 2 * bend * up)
        side = np.cross(way, [0, 0, 1])
        side /= np.linalg.norm(side)
        out = np.cross(side, way)
        round_ = radius * (1 - 6 * up)
        rows.append([middle + round_ * (math.cos(a) * out + math.sin(a) * side) for a in turn])
    tube: Geometry = surface.subd_cage(np.array(rows), closed=True)
    return tube


def _fingers() -> Geometry:
    parts = [_finger(at, radius) for at, radius in HAND]
    points = np.concatenate([part.point["position"] for part in parts])
    rows = np.cumsum([0, *[len(part.point["id"]) for part in parts[:-1]]])
    corners = np.concatenate([part.corner["point"] + row for part, row in zip(parts, rows, strict=True)])
    return Geometry.polygons(points, corners, 4)


def test_rings_run_square_round_the_finger_that_was_picked() -> None:
    ups = np.array([0.01, 0.02, 0.035, 0.05])
    at, radius = HAND[1]
    # Picked in front view, on the skin toward the viewer and up to 2 mm beside its middle line.
    middles = np.stack((at + 0.2 * ups, ups, 6 * ups**2), axis=1)
    picks = middles + np.stack(([0.002, -0.001, 0, 0.001], np.zeros(4), np.full(4, 0.02)), axis=1)
    hand = _fingers()
    picks[:, 2] -= mesh.ray_hits(hand, picks, np.tile([0, 0, -1.0], (4, 1)))["distance"]
    found = surface.surface_rings(hand, picks)
    assert found["warnings"] == []
    for ring, pick in zip(found["rings"], picks, strict=True):
        # The middle line of the finger where it comes nearest to the middle of the ring.
        up = np.linspace(0, 0.06, 6001)
        line = np.stack((at + 0.2 * up, up, 6 * up**2), axis=1)
        near = int(np.linalg.norm(line - ring["center"], axis=1).argmin())
        assert np.linalg.norm(line[near] - ring["center"]) < 1.5e-4
        way = line[near + 1] - line[near]
        assert np.dot(ring["normal"], way / np.linalg.norm(way)) > math.cos(math.radians(3))
        thick = radius * (1 - 6 * up[near])
        points = np.array(ring["points"])
        assert ring["closed"]
        np.testing.assert_allclose(np.linalg.norm(points - ring["center"], axis=1), thick, rtol=0.05)
        assert ring["length_m"] == pytest.approx(math.tau * thick, rel=0.02)
        # In order from the picked place on, right-handed about the way the picks run.
        np.testing.assert_allclose(points[0], pick, atol=1e-6)
        turns = np.cross(points - ring["center"], np.roll(points, -1, axis=0) - ring["center"]) @ ring["normal"]
        assert (turns > 0).all()
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        assert steps.max() < 2.5 * math.tau * thick / 24
    backward = surface.surface_rings(hand, picks[::-1])["rings"][::-1]
    for ring, back in zip(found["rings"], backward, strict=True):
        assert np.dot(ring["normal"], back["normal"]) == pytest.approx(-1, abs=1e-5)
        np.testing.assert_allclose(back["points"][1:], ring["points"][:0:-1], atol=2e-6)
    traced = surface.curve_trace(hand, found["rings"][1]["points"], "pip", closed=True)
    assert traced["warnings"] == []
    assert traced["length_m"] == pytest.approx(found["rings"][1]["length_m"], rel=0.01)


def _hand(*, open_tip: bool = False) -> Geometry:
    """A palm with three fingers that grow out of it, as one smooth surface, in millimetres 14 thick."""
    across, up = [0, 13, 18, 31, 36, 49], [0, 20, 40, 60, 72, 84, 96, 108]
    solid = {(i, j) for i in range(5) for j in range(7) if j < 3 or i % 2 == 0}
    faces: list[list[tuple[int, int, int]]] = []
    for i, j in solid:
        ring = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        faces += [[(a, b, 1) for a, b in ring], [(a, b, 0) for a, b in ring[::-1]]]
        for (a, b), (c, d), beside in zip(ring, ring[1:] + ring[:1], ((0, -1), (1, 0), (0, 1), (-1, 0)), strict=True):
            end = (i + beside[0], j + beside[1])
            if end not in solid and not (open_tip and end == (0, 7)):
                faces.append([(a, b, 0), (c, d, 0), (c, d, 1), (a, b, 1)])
    rows = {key: row for row, key in enumerate(sorted({key for face in faces for key in face}))}
    points = [[across[a] / 1000, up[b] / 1000, (k - 0.5) * 0.014] for a, b, k in rows]
    cage = Geometry.polygons(points, [[rows[key] for key in face] for face in faces], 4)
    smooth: Geometry = surface.subd_evaluate(cage, level=3)[0]
    return smooth


def _on_back(hand: Geometry, mm: Sequence[tuple[float, float]]) -> NDArray[Any]:
    start = np.array([[x / 1000, y / 1000, 0.05] for x, y in mm])
    hit = mesh.ray_hits(hand, start, np.tile([0, 0, -1.0], (len(mm), 1)))
    return np.asarray(hit["point"])


def _tilt(one: dict[str, Any], other: Any) -> float:  # noqa: ANN401
    return math.degrees(math.acos(min(1.0, float(np.dot(one["normal"], other)))))


def test_a_ring_at_the_root_is_told_and_leaves_the_others_as_they_are() -> None:
    hand = _hand()
    for x, root in ((24.5, 55), (24.5, 40), (42.5, 45)):
        picks = _on_back(hand, [(x, root), (x, 70), (x, 80), (x, 92)])
        found, clear = surface.surface_rings(hand, picks), surface.surface_rings(hand, picks[1:])
        assert clear["warnings"] == []
        (warning,) = found["warnings"]
        assert re.match(r"ring 0 is \d+ mm round, a long way for a limb \d+ mm thick under the pick", warning)
        assert "runs on into what the limb grows from" in warning
        for ring, alone in zip(found["rings"][1:], clear["rings"], strict=True):
            assert _tilt(ring, alone["normal"]) < 0.05
            assert _tilt(ring, [0, 1, 0]) < 1
            assert ring["center"][0] == pytest.approx(x / 1000, abs=3e-4)
            # The outline of this finger, some 13 by 14 mm with round corners.
            assert 0.03 < ring["length_m"] < 0.045


def test_every_ring_of_a_palm_is_told_however_many_there_are() -> None:
    hand = _hand()
    picks = _on_back(hand, [(24.5, 20), (24.5, 35), (24.5, 50), (24.5, 85)])
    told = surface.surface_rings(hand, picks)["warnings"]
    assert [text.split(" round")[0] for text in told] == [f"ring {k} is 112 mm" for k in range(3)]


def _pipe(profile: Any, start: float, end: float) -> Geometry:  # noqa: ANN401
    """An outline in x and z, in millimetres, pulled along y."""
    rows = [[[x / 1000, y / 1000, z / 1000] for x, z in profile] for y in np.linspace(start, end, 21)]
    pipe: Geometry = surface.subd_cage(np.array(rows), closed=True)
    return pipe


def test_an_outline_too_wide_or_too_long_for_the_limb_is_told_without_another_ring_to_compare() -> None:
    turn = -np.arange(48) * math.pi / 24
    # Two fingers in one skin, or a flat limb: a good two times as wide as thick, and no longer than the others.
    flat = _pipe(np.stack((17.6 * np.sin(turn), 8 * np.cos(turn)), axis=1), 0, 60)
    told = surface.surface_rings(flat, _on_back(flat, [(0, 20), (0, 40)]))["warnings"]
    assert [text.split(" round")[0] for text in told] == [f"ring {k} is 83 mm" for k in range(2)]
    assert all("or the limb is flat or has a layer inside" in text for text in told)
    oval = _pipe(np.stack((10.4 * np.sin(turn), 8 * np.cos(turn)), axis=1), 0, 60)
    assert surface.surface_rings(oval, _on_back(oval, [(0, 20), (0, 40)]))["warnings"] == []
    # A finger that lies on a block and goes on past it. The block is as wide as it is thick.
    ridge = [(5 * math.sin(a), 5 * math.cos(a)) for a in np.linspace(math.pi / 2, -math.pi / 2, 13)]
    block = _pipe([*ridge, (-30, 0), (-30, -60), (30, -60), (30, 0)], 0, 40)
    free = _pipe([(5 * math.sin(a), 5 * math.cos(a)) for a in turn], 40.5, 80)
    points = np.concatenate([block.point["position"], free.point["position"]])
    corners = np.concatenate([block.corner["point"], free.corner["point"] + len(block.point["id"])])
    both = Geometry.polygons(points, corners, 4)
    (warning,) = surface.surface_rings(both, _on_back(both, [(0, 20), (0, 55), (0, 65)]))["warnings"]
    assert warning.startswith("ring 0 is 246 mm round, a long way for a limb 10 mm thick")


def test_rings_that_are_open_or_slanted_or_out_of_turn_are_told() -> None:
    # Close to the open end of a finger the ring still goes all the way round.
    hand = _hand(open_tip=True)
    found = surface.surface_rings(hand, _on_back(hand, [(6.5, 72), (6.5, 85), (6.5, 105)]))
    assert [ring["closed"] for ring in found["rings"]] == [True, True, True]
    assert all(_tilt(ring, [0, 1, 0]) < 1 for ring in found["rings"])
    # A slit down the back of the finger opens a ring.
    quads = hand.corner["point"].reshape(-1, 4)
    middle = hand.point["position"][quads].mean(axis=1) * 1000
    slit = (middle[:, 2] > 0) & (abs(middle[:, 0] - 6.5) < 1.5) & (abs(middle[:, 1] - 85) < 6)
    cut = Geometry.polygons(hand.point["position"], quads[~slit], 4)
    found = surface.surface_rings(cut, _on_back(cut, [(6.5, 70), (9.5, 85), (6.5, 100)]))
    assert [ring["closed"] for ring in found["rings"]] == [True, False, True]
    (warning,) = [text for text in found["warnings"] if "open" in text]
    assert warning.startswith("ring 1 is open")
    # Just above the web the cut below runs into the palm, and the one above still tells the way.
    hand = _hand()
    for x, up in ((6.5, 61), (22, 62)):
        found = surface.surface_rings(hand, _on_back(hand, [(x, up), (x, 95)]))
        assert found["warnings"] == []
        assert _tilt(found["rings"][0], [0, 1, 0]) < 7
    # Beside the web of an outer finger the shortest way round leads past the web, at a slant.
    found = surface.surface_rings(hand, _on_back(hand, [(6.5, 55), (6.5, 80)]))
    assert _tilt(found["rings"][0], [0, 1, 0]) > 10
    assert found["rings"][0]["length_m"] < 0.055
    (warning,) = found["warnings"]
    assert warning.startswith("ring 0 is not known to be square to the limb")
    # The same rings in whatever order, and the points that turn back.
    ups = [(24.5, 95), (24.5, 70), (24.5, 82)]
    found = surface.surface_rings(hand, _on_back(hand, ups))
    assert found["warnings"][0].startswith("points 1 and 2 do not follow one another")
    assert len(found["warnings"]) == 1
    assert [round(ring["center"][1], 3) for ring in found["rings"]] == [0.095, 0.07, 0.082]


def test_a_ring_much_longer_or_shorter_than_the_others_is_told() -> None:
    turn = np.arange(24) * math.pi / 12
    ups = np.linspace(0, 0.12, 61)
    radii = np.interp(ups, [0, 0.02, 0.03, 0.08, 0.09, 0.12], [0.02, 0.02, 0.01, 0.01, 0.0035, 0.0035])
    rows = [[[r * math.cos(a), y, -r * math.sin(a)] for a in turn] for y, r in zip(ups, radii, strict=True)]
    tube = surface.subd_cage(np.array(rows), closed=True)
    picks = [[0, y, float(np.interp(y, ups, radii))] for y in (0.01, 0.04, 0.055, 0.07, 0.105)]
    told = surface.surface_rings(tube, picks)["warnings"]
    assert [text.split(":")[0] for text in told] == [
        "ring 0 is 2.0 times as long as the middle one",
        "ring 4 is 0.4 times as long as the middle one",
    ]
    assert (
        surface.surface_rings(
            tube.replace(corner={"point": tube.corner["point"].reshape(-1, 4)[:, ::-1].ravel()}), picks
        )["warnings"]
        == told
    )
    with pytest.raises(ValueError, match="at least two points"):
        surface.surface_rings(tube, picks[:1])
    with pytest.raises(ValueError, match="points 0 and 1 are the same"):
        surface.surface_rings(tube, [picks[0], picks[0]])
    with pytest.raises(ValueError, match="no ring at point 1: no outline is cut there; is it past the end"):
        surface.surface_rings(tube, [picks[0], [0, 0.2, 0]])


def test_a_section_begins_with_the_line_at_its_origin() -> None:
    hand = _fingers()
    for at, radius in HAND:
        lines = surface.surface_section(hand, {"origin": [at + 0.004, 0.02, 0.0024], "normal": [0, 1, 0]})["outlines"]
        assert len(lines) == 3
        assert np.mean(lines[0]["points"], axis=0)[0] == pytest.approx(at + 0.004, abs=5e-4)
        assert lines[0]["length_m"] == pytest.approx(math.tau * radius * 0.88, rel=0.05)


def test_a_section_asked_for_its_lines_says_what_took_their_place() -> None:
    cut = surface.surface_section(_tube(), {"origin": [0, 0, 0.025], "normal": [0, 0, 1]})
    with pytest.raises(KeyError, match=r"`outlines`: the first is the one at the origin.*length_m"):
        cut["lines"]


def test_curve_fit_chooses_controls_and_gathers_them_at_a_turn() -> None:
    bend = [[t, 0, 0] for t in np.linspace(-1, -0.05, 60)]
    bend += [[0.05 * math.sin(a) - 0.05, 0.05 - 0.05 * math.cos(a), 0] for a in np.linspace(0.1, math.pi / 2, 20)]
    bend += [[0, y, 0] for y in np.linspace(0.06, 1, 60)]
    fit = surface.curve_fit(bend, "k", tolerance_m=0.002)
    names = fit["curve"]["order"]
    assert fit["max_m"] <= 0.002
    assert fit["warnings"] == []
    assert names[0] == "k.0"
    evenly = surface.curve_fit(bend, [str(i) for i in range(len(names))])
    assert evenly["max_m"] > 2 * fit["max_m"]
    near = [np.linalg.norm(fit["curve"]["controls"][name]) < 0.3 for name in names]
    assert sum(near) > len(names) / 3
    assert len(surface.curve_fit(bend, "k", tolerance_m=0.05)["curve"]["order"]) < len(names)
    with pytest.raises(ValueError, match="give controls as one name"):
        surface.curve_fit(bend, ["a", "b"], tolerance_m=0.01)
    with pytest.raises(ValueError, match=r"tolerance_m.*finite real number > 0"):
        surface.curve_fit(bend, "a", tolerance_m=0)


def test_curve_fit_stays_with_the_line_between_uneven_points() -> None:
    along = np.array([0, 0.1, 0.3, 4, 4.1, 9, 9.2, 9.25, 15, 15.1, 15.2, 22, 30, 30.1, 38]) * 1e-3
    points = np.stack([along, 0.006 * np.sin(along * 150), np.zeros_like(along)], axis=1)
    fit = surface.curve_fit(points, "a")
    steps = np.linspace(0, 1, 2000)
    curve = np.array([sample["point"] for sample in surface.curve_sample(fit["curve"], t=steps.tolist())["samples"]])
    heights = np.interp(curve[:, 0], points[:, 0], points[:, 1])
    assert np.all(np.diff(curve[:, 0]) > 0)
    assert np.abs(curve[:, 1] - heights).max() < 1.5e-3
    assert fit["warnings"] == []


def test_curve_fit_keeps_a_compact_fit_on_an_unevenly_sampled_bend() -> None:
    t = np.sort(np.random.default_rng(5).random(80))
    t[0], t[-1] = 0, 1
    points = np.column_stack((0.3 * t, 0.02 * np.sin(10 * t), np.zeros_like(t)))
    fit = surface.curve_fit(points, "bend")
    assert fit["warnings"] == []
    assert len(fit["curve"]["order"]) < len(points) // 2


def test_curve_fit_resolves_a_short_turn_before_long_spans() -> None:
    t = np.linspace(0, 1, 20)
    points = np.column_stack((0.3 * t**3, 0.002 * np.sin(12 * t), 0.02 * t))
    points[0, 1] = 0.004
    fit = surface.curve_fit(points, "bend", tolerance_m=0.00005)
    assert fit["warnings"] == []
    assert fit["max_m"] <= 0.00005


def test_curve_fit_allows_a_long_pleat_more_than_fifty_controls() -> None:
    t = np.linspace(0, 1, 161)
    points = np.column_stack((0.6 * t, 0.01 * np.sin(85 * t), np.zeros_like(t)))
    fit = surface.curve_fit(points, "pleat", tolerance_m=0.000115)
    assert fit["warnings"] == []
    assert len(fit["curve"]["order"]) > 50
    assert fit["max_m"] <= 0.000115
    samples = surface.curve_sample(fit["curve"], t=fit["t"])["samples"]
    np.testing.assert_allclose([sample["point"] for sample in samples], points, atol=0.000115)


def test_curve_fit_says_when_no_sensible_number_of_controls_is_enough() -> None:
    noise = np.random.default_rng(3).normal(size=(200, 3)) * 5e-4
    points = np.stack([np.linspace(0, 0.1, 200), np.zeros(200), np.zeros(200)], axis=1) + noise
    fit = surface.curve_fit(points, "a")
    assert len(fit["curve"]["order"]) <= 100
    assert fit["max_m"] > 1.5e-4
    (warning,) = fit["warnings"]
    assert "more than tolerance_m allows" in warning
    traced = surface.curve_trace(
        _sheet(lambda x, y: 0.004 * math.sin(700 * x) * math.cos(300 * y)),
        [[-0.038, -0.03, 0], [0.038, 0.03, 0]],
        "a",
        tolerance_m=1e-6,
    )
    assert any("trace it in parts" in text for text in traced["warnings"])
