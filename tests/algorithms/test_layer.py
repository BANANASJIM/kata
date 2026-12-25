"""Surface layers on polygonal drivers."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Data, Geometry
from kata.algorithms import mesh, rig, shape
from kata.algorithms.layer import layer_seat, layer_strip, layer_transfer
from kata.core import packing
from kata.kernels.stroke.line import profile

type Array = NDArray[Any]


def _quad() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4, point_ids=[10, 11, 12, 13], face_ids=[91]
    ).replace(face={"region/top": [True]})


def _wall(columns: int = 21) -> Geometry:
    """A wall whose lower edge is a rim on both sides of x = 0, which a state lifts and another swings forward."""
    x = np.linspace(-0.05, 0.05, columns)
    y = np.linspace(0, 0.04, 9)
    points = np.array([[a, b, 0.0] for b in y for a in x])
    at = np.arange(len(points)).reshape(9, columns)
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 4)
    g = Geometry.polygons(points, quads.reshape(-1), 4)
    half = columns // 2
    marks = {}
    for side, columns_ in (("L", range(half + 2, columns - 1)), ("R", range(half - 2, 0, -1))):
        for i, column in enumerate(columns_):
            marks[f"rim.{side}.{i:02}"] = {"face": column, "triangle": 0, "barycentric": [1, 0, 0]}
    near = np.clip(1 - points[:, 1] / 0.02, 0, 1)[:, None]
    swing = points[:, :1] > 0
    edge = np.array([[at[-1, i], at[-1, i + 1]] for i in range(columns - 1)])
    return g.replace(
        whole={"landmarks": marks, "joints": ("root", "tip")},
        edge={"point": edge, "region/top": np.ones(len(edge), dtype=bool)},
        point={
            "morph/lift": near * [0.0, 0.01, 0.0],
            "morph/turn.L": near * swing * [0.0, -0.02, 0.02],
            "morph/turn.R": near * ~swing * [0.0, -0.02, 0.02],
            # The rim slides over a ball two centimetres behind it.
            "hinge": np.where(near == 1, [0.0, 0.0, -0.02], 0.0),
            "skin_joint": np.tile([0, 1], (len(points), 1)),
            "skin_weight": np.c_[1 - points[:, 0] * 10 - 0.5, points[:, 0] * 10 + 0.5],
        },
    )


LASH: dict[str, Any] = {
    "lash": {"on": "rim.L", "points": [[t, 0.0, 0.001, 0.006] for t in (0, 0.5, 1)], "depth": 0.004},
    "lash.1": {"on": "lash", "points": [[0.5, 0, 0, 0], [0.6, 0, 0.002, 0.004]], "width": [0.006, 0]},
}


def _part(g: Geometry, region: str) -> np.ndarray[Any, Any]:
    faces = np.flatnonzero(g.face[f"region/{region}"])
    return np.unique(packing.triangles(g)[faces])


def test_a_stroke_on_the_skin_lies_on_it_and_goes_with_it() -> None:
    driver = _wall()
    strokes: dict[str, Any] = {"line": {"points": [[0.01, 0.01], [0.03, 0.012]], "width": [0, 0.002, 0]}}
    strip, report = layer_strip(driver, strokes=strokes, mirror=True, lift_m=0.0005)
    position = strip.point["position"]
    np.testing.assert_allclose(position[:, 2], 0.0005, atol=1e-6)
    assert {"region/line", "region/line.L", "region/line.R"} <= strip.face.keys()
    assert not any("line.1" in name for name in strip.face)
    left, right = (position[_part(strip, f"line.{side}")] for side in "LR")
    np.testing.assert_allclose(np.sort(left[:, 0]), np.sort(-right[:, 0]), atol=1e-7)
    # It goes with the skin under its middle and stays as wide as it was told, though that skin is squeezed.
    lifted = position[:, 1] + strip.point["morph/lift"][:, 1]
    across = np.abs(position[:, 0] - 0.02) < 1e-3
    assert lifted[across].mean() == pytest.approx(0.011 + 0.0045, abs=2e-4)
    assert np.ptp(lifted[across]) == pytest.approx(np.ptp(position[across, 1]), abs=3e-4)
    assert np.ptp(position[across, 1]) > 0.0018
    assert not np.any(strip.point["morph/turn.L"][_part(strip, "line.R")])
    joint, weight = strip.point["skin_joint"], strip.point["skin_weight"]
    tip = np.where(joint == 1, weight, 0).sum(axis=1)
    np.testing.assert_allclose(tip, 0.5 + 10 * position[:, 0], atol=1e-4)
    assert report["strokes"] == {}
    assert np.all(strip.corner["normal"][:, 2] > 0.99)


def test_a_filling_stroke_hangs_on_the_curve_in_every_state() -> None:
    driver = _wall()
    strip, report = layer_strip(driver, strokes=LASH, mirror=True)
    rim = np.arange(21)
    for side, sign in (("L", 1), ("R", -1)):
        x, y, z = strip.point["position"].T
        rows = _part(strip, f"lash.{side}")
        root = rows[(np.abs(x[rows] - sign * 0.03) < 5e-4) & (np.abs(z[rows]) < 6e-4)]
        ends = root[[np.argmin(y[root]), np.argmax(y[root])]]
        for state in ("lift", f"turn.{side}"):
            for shift in (0, 1):
                place = driver.point["position"][rim] + shift * driver.point[f"morph/{state}"][rim]
                hung = (strip.point["position"] + shift * strip.point[f"morph/{state}"])[ends]
                # As thick as it was told, and the rim runs through the middle of it.
                assert np.linalg.norm(hung[1] - hung[0]) == pytest.approx(0.004, abs=1e-4)
                middle = place[np.argmin(abs(place[:, 0] - sign * 0.03))]
                np.testing.assert_allclose(hung.mean(axis=0)[1:], middle[1:], atol=2e-4)
    # Swung over the ball, the lash turns down with the lid instead of only moving with it.
    own = _part(strip, "lash.L")
    edge = own[np.argmax(strip.point["position"][own, 2])]
    travel = strip.point["morph/turn.L"][edge]
    assert travel[1] < -0.021
    assert report["strokes"]["lash"]["points"][1] == pytest.approx([0.5, 0, 0.001, 0.006], abs=1e-4)


def test_places_mean_the_same_however_they_are_written() -> None:
    driver = _wall()
    free, told = layer_strip(driver, strokes=LASH)
    rim = [[x, 0.001, 0.006] for x in (0.01, 0.03, 0.045)]
    places = dict(LASH) | {"lash": {**LASH["lash"], "points": rim}}
    world, _ = layer_strip(driver, strokes=places)
    again, _ = layer_strip(driver, strokes={k: {**LASH[k], **told["strokes"][k]} for k in LASH})
    np.testing.assert_allclose(again.point["position"], free.point["position"], atol=2e-5)
    ends = [g.point["position"][_part(g, "lash")].min(axis=0) for g in (free, world)]
    np.testing.assert_allclose(ends[0][1:], ends[1][1:], atol=1e-4)


def test_a_point_grows_out_of_the_lash_and_turns_over_with_a_pose() -> None:
    driver = _wall()
    down = {**LASH, "lash.1": {**LASH["lash.1"], "poses": {"turn": [[0.5, 0, 0, 0], [0.6, 0, -0.006, 0.002]]}}}
    strip, report = layer_strip(driver, strokes=down, mirror=True)
    tip = strip.point["position"][np.argmax(strip.point["position"][:, 2])]
    assert tip[2] == pytest.approx(0.010, abs=2e-4)
    # The first ring of the point is inside the body, which reaches 6 mm forward, so nothing stands off the lash.
    body = layer_strip(driver, strokes={"lash": LASH["lash"]})[0]
    ring = layer_strip(driver, strokes=LASH)[0].point["position"][len(body.point["id"]) :][:8]
    out = ring @ (np.array([0, 0.001, 0.006]) / np.hypot(0.001, 0.006))
    assert 0 < out.min() <= out.max() < 0.006
    off = ring @ (np.array([0, 0.006, -0.001]) / np.hypot(0.001, 0.006))
    assert np.abs(off).max() < 0.002
    assert np.ptp(ring[:, 0]) == pytest.approx(0.006, abs=1e-4)
    turned = strip.point["position"] + strip.point["morph/turn.L"]
    edge = 0.001 * np.cos(np.pi / 4) - 0.02
    assert turned[np.argmax(strip.point["position"][:, 2] * (strip.point["position"][:, 0] > 0)), 1] < edge - 0.003
    assert report["expressions"] == {}
    fresh, report = layer_strip(
        driver, strokes={"lash": {**LASH["lash"], "poses": {"flutter": LASH["lash"]["points"]}}}, mirror=True
    )
    assert "morph/flutter.L" in fresh.point
    assert [bind["morph"] for bind in report["expressions"]["flutter"]["morphs"]] == ["flutter.L", "flutter.R"]


def test_a_picture_on_the_strokes_is_mirrored_with_them() -> None:
    line: dict[str, Any] = {
        "lash.skin": {"points": [[0.01, 0.01], [0.03, 0.012]], "width": 0.002},
        "lash.band": {"on": "rim.L", "points": [[0.1, 0, 0, 0.001], [0.9, 0, 0, 0.001]], "width": [0.001, 0.003]},
    }
    strip, _ = layer_strip(_wall(), strokes=LASH | line, mirror=True)
    corners = strip.corner["point"]
    found = {}
    for side, sign in (("L", 1), ("R", -1)):
        of = np.repeat(strip.face[f"region/lash.{side}"], 3)
        rows = np.c_[strip.point["position"][corners[of]] * [sign, 1, 1], strip.corner["uv"][of]]
        found[side] = rows[np.lexsort(rows.round(5).T)]
    np.testing.assert_allclose(found["L"], found["R"], atol=1e-5)


def test_a_trim_on_a_named_edge_and_what_is_refused() -> None:
    driver = _wall()
    trim, _ = layer_strip(
        driver, strokes={"trim": {"on": "top", "points": [[t, 0, 0, 0] for t in (0, 0.5, 1)], "width": 0.004}}
    )
    assert np.ptp(trim.point["position"][:, 0]) == pytest.approx(0.1, abs=1e-3)
    assert np.ptp(trim.point["position"][:, 1]) == pytest.approx(0.004, abs=1e-4)
    line = [[0.01, 0.01], [0.03, 0.01]]
    for stroke, words in (
        ({"points": line, "width": 0.002, "on": "nowhere"}, "curves here"),
        ({"points": line}, "needs a width"),
        ({"points": [[0.01, -0.02], [0.02, 0.01]], "width": 0.002}, "no skin faces the front"),
        ({"points": line, "width": 0.002, "poses": {"lift": [*line, line[0]]}}, "need 2 points"),
        ({"points": line, "width": 0.002, "colour": 1}, "unknown keys"),
        ({"points": [[0, 0, 0, 0], [1, 0, 0, 0]], "width": 0.002}, "name the curve"),
        ({"points": line, "width": 0.002, "on": "line"}, "hang on one another"),
        ({"points": [line[0], line[0], line[1]], "width": 0.002}, "points 0 and 1.*same place"),
        ({"points": line[:1], "width": 0.002}, "two places"),
        ({"points": line, "width": 0}, "0 all along"),
        ({"points": line, "width": 2}, "metres"),
        ({"points": [[0, 0, 1, 4], [1, 0, 1, 4]], "on": "rim.L"}, "metres"),
        ({"points": [[0, 0, 0, 0.004], [7, 0, 0, 0.004]], "on": "rim.L"}, "0 to 1"),
    ):
        with pytest.raises(ValueError, match=words):
            layer_strip(driver, strokes={"line": stroke})
    with pytest.raises(ValueError, match=r"turn\.L"):
        layer_strip(driver, strokes={"line": {"points": line, "width": 0.002, "poses": {"turn": line}}})
    with pytest.raises(ValueError, match="strokes is empty"):
        layer_strip(driver, strokes={})


def _shaped(driver: Geometry, z: Callable[[Array, Array], Array]) -> Geometry:
    points = driver.point["position"].astype(float)
    points[:, 2] = z(points[:, 0], points[:, 1])
    return driver.replace(point={"position": points})


def test_front_view_takes_the_skin_that_faces_it_and_bridges_a_fold() -> None:
    # A wall with a window and another behind it that faces away, as the back of a head behind an open eye.
    wall = _wall(41)
    centre = wall.point["position"][wall.corner["point"].reshape(-1, 4)].mean(axis=1)
    window = (np.abs(centre[:, 0] - 0.025) < 0.006) & (np.abs(centre[:, 1] - 0.02) < 0.008)
    corners = wall.corner["point"].reshape(-1, 4)
    count = len(wall.point["id"])
    points = np.r_[wall.point["position"], wall.point["position"] - [0, 0, 0.1]]
    head = Geometry.polygons(points, np.r_[corners[~window], count + corners[:, ::-1]].reshape(-1), 4)
    with pytest.raises(ValueError, match=r"faces the front at \[\[0.025, 0.02\]\]"):
        layer_strip(head, strokes={"line": {"points": [[0.005, 0.02], [0.025, 0.02], [0.045, 0.02]], "width": 0.001}})
    across: dict[str, Any] = {"line": {"points": [[0.005, 0.02], [0.045, 0.02]], "width": 0.001}}
    strip, report = layer_strip(head, strokes=across)
    assert strip.point["position"][:, 2].min() > -1e-6
    (warning,) = report["warnings"]
    assert "'line' is torn at rest" in warning
    # A fold as narrow as the band's own steps does not pull it in.
    folded = _shaped(_wall(401), lambda x, _: np.where(np.abs(x - 0.025) < 6e-4, -0.01, 0.0))
    strip, report = layer_strip(folded, strokes=across)
    assert strip.point["position"][:, 2].min() > -0.003
    # On a curve, a place in front view lies as deep as the curve, or on the skin where that stands in front of it.
    ridge = _shaped(_wall(41), lambda _, y: 0.005 * np.exp(-(((y - 0.01) / 0.003) ** 2)))
    line = {"on": "rim.L", "points": [[0.012, 0.01], [0.04, 0.01]], "width": 0.001, "depth": 0}
    strip, _ = layer_strip(ridge, strokes={"line": line}, lift_m=0.0004)
    np.testing.assert_allclose(np.median(strip.point["position"][:, 2]), 0.0054, atol=1e-5)
    line["points"] = [[0.012, -0.004], [0.04, -0.004]]
    strip, _ = layer_strip(ridge, strokes={"line": line}, lift_m=0.0004)
    np.testing.assert_allclose(np.median(strip.point["position"][:, 2]), ridge.point["position"][0, 2], atol=1e-5)


def test_what_would_go_unseen_is_told() -> None:
    driver = _wall()
    under: dict[str, Any] = {"on": "rim.L", "points": [[0.2, 0, 0.01, -0.003], [0.8, 0, 0.01, -0.003]], "width": 0.001}
    over = {**under, "points": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]]}
    # Half in the skin, as a lash is, and behind a rim with nothing over it.
    half = {**under, "points": [[0.2, 0, 0.01, -0.003], [0.8, 0, 0.01, 0.003]]}
    beside = {**under, "points": [[0.2, 0, -0.002, -0.003], [0.8, 0, -0.002, -0.003]]}
    _, report = layer_strip(driver, strokes={"under": under, "over": over, "half": half, "beside": beside} | LASH)
    (warning,) = report["warnings"]
    assert "'under' lies under the skin" in warning
    assert "3." in warning
    # Two halves of a wall that a state pulls apart tear what lies over both.
    apart = driver.replace(
        point={"morph/open": np.where(driver.point["position"][:, :1] > 0.021, [0, 0.03, 0], [0, 0, 0])}
    )
    _, report = layer_strip(apart, strokes={"line": {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.001}})
    (warning,) = report["warnings"]
    assert "torn in open" in warning
    # Skin that only stretches does not tear a stroke, however much of it there is.
    for pulled, told in ((4, 0), (9, 1)):
        x = driver.point["position"][:, :1]
        far = driver.replace(point={"morph/open": np.clip(x - 0.021, 0, 0.005) * [pulled - 1.0, 0, 0]})
        _, report = layer_strip(far, strokes={"line": {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.001}})
        assert len(report.get("warnings", ())) == told, pulled
    # A pose the driver has no morph for is either new or a slip, so it is named.
    posed = {"lash": {**LASH["lash"], "poses": {"twist": LASH["lash"]["points"]}}}
    _, report = layer_strip(driver, strokes=posed, mirror=True)
    (warning,) = report["warnings"]
    assert "['twist']" in warning
    assert "['lift', 'turn']" in warning


def test_what_the_report_says_draws_both_sides_again() -> None:
    driver = _wall()
    bent = [[0, 0.002, -0.004, 0.003], [0.4, 0.001, -0.005, 0.003], [1, 0.004, -0.004, 0.002]]
    strokes = {
        "lash": {**LASH["lash"], "poses": {"turn": bent}},
        "line": {
            "on": "rim.L",
            "points": [[0.1, 0.002, 0, 0.001], [0.9, 0.001, 0, 0.001]],
            "width": 0.001,
            "poses": {"turn.R": [[0.2, 0.003, 0, 0.004], [0.8, 0.003, 0, 0.004]]},
        },
    }
    first, report = layer_strip(driver, strokes=strokes, mirror=True)
    assert report["strokes"]["lash"]["poses"].keys() == {"turn"}
    assert report["strokes"]["line"]["poses"].keys() == {"turn.R"}
    again, _ = layer_strip(
        driver, strokes={name: {**strokes[name], **report["strokes"][name]} for name in strokes}, mirror=True
    )
    for name in ("position", "morph/turn.L", "morph/turn.R"):
        np.testing.assert_allclose(again.point[name], first.point[name], atol=3e-5, err_msg=name)
    left, right = (first.point[f"morph/turn.{side}"][_part(first, f"line.{side}")] for side in "LR")
    assert abs(left[:, 0]).max() < 1e-3 < abs(right[:, 0]).max()


def test_thickness_front_and_width_go_where_they_are_told() -> None:
    driver = _wall()
    line = [[0.1, 0, 0, 0], [0.9, 0, 0, 0]]
    band, _ = layer_strip(driver, strokes={"band": {"on": "rim.L", "points": line, "width": 0.004, "depth": 0.002}})
    z = band.point["position"][:, 2]
    # Most of a band lies in front of its line, where it is seen.
    assert (z.min(), z.max()) == pytest.approx((-0.0008, 0.0012), abs=1e-5)
    laid: dict[str, Any] = {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.004, "depth": [0.003, 0.001]}
    strip, _ = layer_strip(driver, strokes={"laid": laid}, lift_m=0.0005)
    position = strip.point["position"]
    ends = [position[np.abs(position[:, 0] - x) < 1e-5, 2] for x in (0.01, 0.04)]
    np.testing.assert_allclose([ends[0].max(), ends[0].min(), ends[1].max()], [0.0035, 0.0005, 0.0015], atol=1e-5)
    # A sheet is thin well before its edge.
    lash, _ = layer_strip(driver, strokes={"lash": LASH["lash"]})
    way = np.array([0, 0.001, 0.006])
    out = lash.point["position"] @ way / np.dot(way, way)
    off = np.abs(lash.point["position"] @ np.array([0, 0.006, -0.001]) / np.linalg.norm(way))
    middle = np.abs(lash.point["position"][:, 0] - 0.028) < 0.005
    root, most = (off[middle & (np.abs(out - share) < 0.02)].max() for share in (0, 0.75))
    assert most < 0.5 * root
    # A rim that turns in at its very edge does not turn a band on it along: the skin around says where it faces.
    low = driver.replace(point={"position": driver.point["position"] * np.array([1, 0.1, 1], dtype=np.float32)})
    lip = _shaped(low, lambda _, y: np.where(y < 1e-4, -0.001, 0.0))
    band, _ = layer_strip(lip, strokes={"band": {"on": "rim.L", "points": line, "width": 0.002, "depth": 0}})
    assert band.corner["normal"][:, 2].min() > 0.9
    # A width between the ones given is never beyond them, and its edge has no corner.
    at = np.linspace(0, 1, 401)
    given = np.array([0.003, 0.0078, 0.0072, 0.004, 0.0])
    width = profile(given, at)
    np.testing.assert_allclose(width[::100], given)
    assert width.max() == pytest.approx(0.0078)
    np.testing.assert_allclose(profile(given[:2], at), 0.003 + 0.0048 * at)
    bend = np.abs(np.diff(width, 2)).max()
    assert bend < 0.1 * np.abs(np.diff(np.interp(at, at[::100], given), 2)).max()


def test_a_stroke_leaves_the_side_it_heads_for_and_turns_with_what_it_grows_from() -> None:
    driver = _wall()
    band: dict[str, Any] = {"on": "rim.L", "points": [[0.1, 0, 0, 0.001], [0.9, 0, 0, 0.001]], "width": 0.004}
    alone = len(layer_strip(driver, strokes={"band": band})[0].point["id"])
    for up in (0.008, -0.008):
        grown = {"on": "band", "points": [[0.5, 0, 0, 0], [0.5, 0, up, 0]], "width": [0, 0.002, 0]}
        strip, _ = layer_strip(driver, strokes={"band": band, "grown": grown})
        own = strip.point["position"][alone:]
        # One that starts from nothing begins inside the band, on the side it goes to.
        assert np.isfinite(own).all()
        assert 0 < np.abs(own[:, 1]).min() < 0.002
        assert (np.sign(own[:, 1]) == np.sign(up)).all()
        assert np.ptp(own[:, 0]) == pytest.approx(0.002, abs=2e-4)
    strip, _ = layer_strip(driver, strokes=LASH)
    tip = int(np.argmax(strip.point["position"][:, 2]))
    x, y, z = strip.point["position"][tip]
    # The arm from the ball to the rim goes from straight ahead to this, and all that hangs on the rim with it.
    turn = np.arctan2(0.02, 0.04)
    expected = [x, -0.02 + y * np.cos(turn) - z * np.sin(turn), 0.02 + y * np.sin(turn) + z * np.cos(turn)]
    np.testing.assert_allclose(strip.point["position"][tip] + strip.point["morph/turn.L"][tip], expected, atol=1e-4)


def test_a_point_along_the_edge_stays_as_wide_as_it_was_told() -> None:
    # It lies in the face of the lash. Turned square to an edge it runs along, it would twist into a thread.
    way = [[0.3, 0, 0, 0], [0.5, 0, 0.001, 0], [0.7, 0, 0, 0]]
    grown = {"on": "lash", "points": way, "width": 0.003, "depth": 0.0004}
    strip, _ = layer_strip(_wall(), strokes={"lash": LASH["lash"], "grown": grown})
    own = strip.point["position"][_part(strip, "grown")]
    for share in (0.5, 0.75):
        near = own[np.abs(own[:, 0] - np.quantile(own[:, 0], share)) < 1e-3]
        assert 0.0027 < np.ptp(near @ np.array([0, 0.001, 0.006]) / np.hypot(0.001, 0.006)) < 0.0036


def test_picture_boxes_and_many_joints() -> None:
    driver = _wall()
    line: dict[str, Any] = {"points": [[0.01, 0.01], [0.03, 0.01]], "width": 0.002, "uv": [0.5, 0.25, 0.75, 0.5]}
    joints = np.tile(np.arange(6), (len(driver.point["id"]), 1))
    crowded = driver.replace(
        point={"skin_joint": joints, "skin_weight": np.tile([0.3, 0.2, 0.2, 0.1, 0.1, 0.1], (len(joints), 1))},
        whole={"joints": tuple("abcdef")},
    )
    strip, _ = layer_strip(crowded, strokes={"line": line})
    uv = strip.corner["uv"]
    np.testing.assert_allclose([uv.min(axis=0), uv.max(axis=0)], [[0.5, 0.25], [0.75, 0.5]], atol=1e-6)
    np.testing.assert_allclose(strip.point["skin_weight"].sum(axis=1), 1, atol=1e-6)


def _turned(g: Geometry) -> Geometry:
    """A turn about x by 30 degrees and a move, point by point."""
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    moved = g.point["position"] @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + [0.1, 0.2, 0.3]
    placed, _ = shape.place(g, Data(arrays={"id": g.point["id"], "position": moved.astype(np.float32)}))
    assert isinstance(placed, Geometry)
    return placed


def _posed(g: Geometry) -> Geometry:
    skeleton = rig.append_chains(chains=[[("head", [0, 0, 0])]])
    turn = Data({"joints": {"head": {"axis": [1, 0, 0], "degrees": 30}}, "morphs": []})
    posed = rig.pose_rigid(g, rig.pose_skeleton(skeleton, pose=turn), joint="head")
    assert isinstance(posed, Geometry)
    return posed


@pytest.mark.parametrize(
    "move",
    [
        lambda g: shape.transform(g, matrix=[[0, 0, 10, 1], [0, 10, 0, 0], [-10, 0, 0, 0], [0, 0, 0, 1]]),
        lambda g: mesh.mirror(g)[0],
        _turned,
        _posed,
    ],
)
def test_what_a_lid_turns_about_goes_with_the_face(move: Callable[[Geometry], Geometry]) -> None:
    driver = _wall()
    arm = np.any(driver.point["hinge"] != 0, axis=1, keepdims=True) * [0.004, 0.002, -0.02]
    driver = driver.replace(point={"hinge": arm.astype(np.float32)})
    # The ball's middle, written as a point of its own, has to end up where the hinge of the rim says.
    centre = driver.replace(point={"position": driver.point["position"] + driver.point["hinge"]})
    both = Geometry.polygons(
        np.r_[driver.point["position"], centre.point["position"]],
        np.r_[driver.corner["point"], len(driver.point["id"]) + driver.corner["point"]],
        4,
    ).replace(point={"hinge": np.r_[driver.point["hinge"], np.zeros_like(driver.point["hinge"])]})
    moved = move(both)
    position, hinge = moved.point["position"], moved.point["hinge"]
    count = len(driver.point["id"])
    rim = np.any(driver.point["hinge"] != 0, axis=1)
    np.testing.assert_allclose((position + hinge)[:count][rim], position[count:][rim], atol=2e-5)


def test_seating_and_nearest_transfer() -> None:
    driver = _quad().replace(point={"morph/lift": np.ones((4, 3))})
    trim, report = layer_seat(
        _quad(), driver, axis=[0, 0, 1], region="top", base="top", clearance=0.2, pins={"tip": 10}
    )
    assert not report["pins"]["tip"]["floating"]
    np.testing.assert_allclose(trim.point["position"][:, 2], 0.2)
    moved = layer_transfer(trim, driver, region="top", morphs=["lift"])
    np.testing.assert_allclose(moved.point["morph/lift"], 1)
    assert "morph/lift" not in layer_transfer(trim, driver, morphs=[]).point
    with pytest.raises(ValueError, match="axis"):
        layer_seat(trim, driver, axis=[0, 0, 0])
    with pytest.raises(ValueError, match="anchor"):
        layer_transfer(trim, driver, anchors=[])


def test_keep_skin_preserves_local_data() -> None:
    trim = _quad().replace(
        point={
            "skin_joint": np.tile([3, 0, 0, 0], (4, 1)),
            "skin_weight": np.tile([1.0, 0, 0, 0], (4, 1)),
            "morph/local": np.ones((4, 3)),
        }
    )
    layer = layer_transfer(trim, _quad(), keep_skin=True)
    np.testing.assert_array_equal(layer.point["skin_joint"], trim.point["skin_joint"])
    np.testing.assert_array_equal(layer.point["morph/local"], trim.point["morph/local"])


def test_three_pins_tilt_trim_to_match_sloped_driver() -> None:
    driver = _quad().replace(point={"position": [[-1, -1, -0.5], [2, -1, 1], [2, 2, 1], [-1, 2, -0.5]]})
    trim, report = layer_seat(
        _quad(), driver, axis=[0, 0, 1], pins={"left": 10, "right": 11, "top": 13}, tolerance=1e-6
    )
    x, _, z = trim.point["position"].T
    np.testing.assert_allclose(z, x / 2, atol=1e-6)
    assert not any(pin["floating"] for pin in report["pins"].values())
    with pytest.raises(ValueError, match="unknown point ID 0"):
        layer_seat(_quad(), driver, axis=[0, 0, 1], pins={"left": 0})


def test_transfer_rejects_anchors_with_region() -> None:
    with pytest.raises(ValueError, match="anchors and region"):
        layer_transfer(_quad(), _quad(), anchors=[], region="top")
