"""Lines traced on a surface from a few picks, and the smooth shape of a low-poly surface to trace them on."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Geometry
from kata.algorithms import skin, surface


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
        ([[0, 0], [1, 0]], {"reach_m": 0}, "reach_m must be positive"),
        ([[0, 0], [1, 0]], {"follow": "valley"}, "expected `groove` or `ridge`"),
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
    assert set(report["after"]["curves"]) == {"over", "over.mirror"}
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
    (loop,) = ring["lines"]
    assert loop["closed"]
    assert len(loop["points"]) == len(ring["segments"]) == 24
    steps = np.diff(np.array([*loop["points"], loop["points"][0]]), axis=0)
    assert np.linalg.norm(steps, axis=1).sum() == pytest.approx(24 * 0.03 * math.sin(math.pi / 12), rel=1e-4)
    cut = surface.surface_section(_fold(), {"origin": [0, 0.001, 0], "normal": [0, 1, 0]})
    (line,) = cut["lines"]
    across = np.array(line["points"])[:, 0]
    assert not line["closed"]
    assert len(across) == len(cut["segments"]) + 1
    assert np.all(np.diff(across) > 0) or np.all(np.diff(across) < 0)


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
    with pytest.raises(ValueError, match="tolerance_m must be positive"):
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


def test_curve_fit_says_when_no_sensible_number_of_controls_is_enough() -> None:
    noise = np.random.default_rng(3).normal(size=(200, 3)) * 5e-4
    points = np.stack([np.linspace(0, 0.1, 200), np.zeros(200), np.zeros(200)], axis=1) + noise
    fit = surface.curve_fit(points, "a")
    assert len(fit["curve"]["order"]) <= 50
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
