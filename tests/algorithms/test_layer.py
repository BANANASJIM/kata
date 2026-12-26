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
from kata.kernels.stroke.band import OnSkin
from kata.kernels.stroke.draw import Stroke as KernelStroke
from kata.kernels.stroke.inward import Inward
from kata.kernels.stroke.line import REST, Surface, profile
from tests.algorithms.strokes import covered, in_state, longest_edge, mixed, off_skin, seen_uv, spans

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
    np.testing.assert_allclose(
        (left[:, 0].min(), left[:, 0].max()), (-right[:, 0].max(), -right[:, 0].min()), atol=1e-7
    )
    # It goes with the skin under it.
    for state, middle in ((None, 0.011), ("lift", 0.011 + 0.0045)):
        for x in (0.02, -0.02):
            (span,) = spans(strip, x=x, state=state)
            assert np.mean(span) == pytest.approx(middle, abs=5e-5)
    np.testing.assert_allclose(np.subtract(*spans(strip, x=0.02)[0][::-1]), 0.002, atol=5e-5)
    assert not np.any(strip.point["morph/turn.L"][_part(strip, "line.R")])
    joint, weight = strip.point["skin_joint"], strip.point["skin_weight"]
    tip = np.where(joint == 1, weight, 0).sum(axis=1)
    np.testing.assert_allclose(tip, 0.5 + 10 * position[:, 0], atol=1e-4)
    assert report["strokes"] == strokes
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


def test_of_two_strokes_that_cross_the_later_lies_on_top() -> None:
    down = {"points": [[0.02, 0.005], [0.02, 0.02]], "width": 0.002, "uv": [0, 0, 0.4, 1]}
    over = {"points": [[0.01, 0.012], [0.03, 0.012]], "width": 0.002, "uv": [0.6, 0, 1, 1]}
    for strokes, later in (({"a": down, "b": over}, True), ({"b": over, "a": down}, False)):
        strip, _ = layer_strip(_wall(), strokes=strokes)
        x, y = (
            each.reshape(-1) for each in np.meshgrid(np.linspace(0.0192, 0.0208, 9), np.linspace(0.0112, 0.0128, 9))
        )
        assert ((seen_uv(strip, np.c_[x, y])[:, 0] > 0.5) == later).all()


def test_a_picture_on_the_strokes_is_mirrored_with_them() -> None:
    line: dict[str, Any] = {
        "lash.skin": {"points": [[0.01, 0.01], [0.03, 0.012]], "width": 0.002},
        "lash.band": {"on": "rim.L", "points": [[0.1, 0, 0, 0.001], [0.9, 0, 0, 0.001]], "width": [0.001, 0.003]},
    }
    strip, _ = layer_strip(_wall(), strokes=LASH | {"lash.band": line["lash.band"]}, mirror=True)
    corners = strip.corner["point"]
    found = {}
    for side, sign in (("L", 1), ("R", -1)):
        of = np.repeat(strip.face[f"region/lash.{side}"], 3)
        rows = np.c_[strip.point["position"][corners[of]] * [sign, 1, 1], strip.corner["uv"][of]]
        found[side] = rows[np.lexsort(rows.round(5).T)]
    np.testing.assert_allclose(found["L"], found["R"], atol=1e-5)
    laid, _ = layer_strip(_wall(), strokes={"line": {**line["lash.skin"], "width": 0.004}}, mirror=True)
    x, y = (each.reshape(-1) for each in np.meshgrid(np.linspace(0.0105, 0.0295, 40), np.linspace(0.007, 0.015, 40)))
    left, right = (seen_uv(laid, np.c_[sign * x, y]) for sign in (1, -1))
    assert (~np.isnan(left)).sum() > 1000
    np.testing.assert_allclose(left, right, atol=1e-3)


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


def test_front_view_takes_the_skin_that_faces_it_and_follows_a_fold() -> None:
    # A wall with a window and another behind it that faces away, as the back of a head behind an open eye.
    wall = _wall(41)
    centre = wall.point["position"][wall.corner["point"].reshape(-1, 4)].mean(axis=1)
    window = (np.abs(centre[:, 0] - 0.025) < 0.006) & (np.abs(centre[:, 1] - 0.02) < 0.008)
    corners = wall.corner["point"].reshape(-1, 4)
    count = len(wall.point["id"])
    points = np.r_[wall.point["position"], wall.point["position"] - [0, 0, 0.1]]
    head = Geometry.polygons(points, np.r_[corners[~window], count + corners[:, ::-1]].reshape(-1), 4)
    with pytest.raises(ValueError, match=r"faces the front at \[\[0.025, 0.02\]\]"):
        layer_strip(head, strokes={"line": {"points": [[0.005, 0.02], [0.025, 0.02]], "width": 0.001}})
    across: dict[str, Any] = {"line": {"points": [[0.005, 0.02], [0.025, 0.02], [0.045, 0.02]], "width": 0.001}}
    strip, report = layer_strip(head, strokes=across)
    # It ends where the window begins and goes on where that ends.
    edge = wall.point["position"][corners[window]][..., 0]
    x = strip.point["position"][:, 0]
    assert strip.point["position"][:, 2].min() > -1e-6
    assert "warnings" not in report
    assert (x[x < 0.025].max(), x[x > 0.025].min()) == pytest.approx((edge.min(), edge.max()), abs=1e-6)
    assert (x.min(), x.max()) == pytest.approx((0.005, 0.045), abs=1e-5)
    across = {"line": {"points": [[0.005, 0.02], [0.045, 0.02]], "width": 0.001}}
    # A step, a slope and a wave: it stays on them, and nothing stands out to the side.
    for shape_of in (
        lambda x, _: np.where(x > 0.025, 0.006, 0.0),
        lambda x, y: 2 * y + x,
        lambda x, _: 0.002 * np.sin(x * 3000),
    ):
        folded = _shaped(_wall(401), shape_of)
        strip, _ = layer_strip(folded, strokes=across)
        assert off_skin(strip, folded).max() < 3.1e-4
        assert spans(strip, x=0.0251)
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
    # A pose the driver has no morph for is either new or a slip, so it is named.
    posed = {"lash": {**LASH["lash"], "poses": {"twist": LASH["lash"]["points"]}}}
    _, report = layer_strip(driver, strokes=posed, mirror=True)
    (warning,) = report["warnings"]
    assert "['twist']" in warning
    assert "['lift', 'turn']" in warning


def test_a_stroke_over_two_lips_is_cut_between_them() -> None:
    # A closed mouth stood on its side: two walls that touch at x = 0.022, where a state parts them.
    wall = _wall(51)
    points, corners = wall.point["position"], wall.corner["point"].reshape(-1, 4)
    right = points[corners].mean(axis=1)[:, 0] > 0.022
    count = len(points)
    whole_wall = Geometry.polygons(points, corners.reshape(-1), 4)
    driver = Geometry.polygons(np.r_[points, points], np.where(right[:, None], corners + count, corners).reshape(-1), 4)
    driver = driver.replace(point={"morph/open": np.repeat([[0.0, 0.0, 0.0], [0.0, 0.03, 0.0]], count, axis=0)})
    line: dict[str, Any] = {"line": {"points": [[0.01, 0.02], [0.04, 0.021]], "width": 0.002}}
    strip, _ = layer_strip(driver, strokes=line)
    x, lifted = strip.point["position"][:, 0], strip.point["morph/open"][:, 1]
    # At rest it is whole, and each side goes with its own lip.
    assert np.diff(np.sort(x)).max() < 1e-3
    faces = strip.point["position"][packing.triangles(strip)]
    moved = strip.point["morph/open"][packing.triangles(strip)]
    assert np.linalg.norm((faces + moved)[:, 0] - (faces + moved)[:, 1], axis=1).max() < 0.003
    ours = strip.point["position"][packing.triangles(strip)].mean(axis=1)[:, 0] > 0.022
    np.testing.assert_allclose(
        lifted[packing.triangles(strip)], np.repeat(np.where(ours, 0.03, 0.0)[:, None], 3, axis=1), atol=1e-6
    )
    # Skin that only stretches does not cut it.
    stretch = np.clip(points[:, :1] - 0.021, 0, 0.005) * [3.0, 0, 0]
    strip, _ = layer_strip(whole_wall.replace(point={"morph/open": stretch}), strokes=line)
    assert [len(spans(strip, x=x, state="open")) for x in (0.012, 0.021, 0.03, 0.045)] == [1] * 4


def test_a_stroke_is_no_wider_where_a_state_stretches_or_folds_the_skin() -> None:
    driver = _wall(101)
    x, y = driver.point["position"][:, 0], driver.point["position"][:, 1]
    # A state that draws the skin out to more than twice its height, and pushes one row of it behind the next.
    stretch = np.c_[np.zeros_like(x), 1.4 * np.clip(y - 0.005, 0, 0.03), np.zeros_like(x)]
    fold = np.where(np.abs(y - 0.02) < 0.002, -0.004, 0.0)[:, None] * [0.0, 0.0, 1.0]
    driver = driver.replace(point={"morph/shut": stretch, "morph/fold": stretch + fold})
    line: dict[str, Any] = {"line": {"points": [[0.005, 0.012], [0.025, 0.013], [0.045, 0.012]], "width": 0.002}}
    strip, _ = layer_strip(driver, strokes=line)
    for at in np.linspace(0.008, 0.042, 9):
        for state in (None, "shut"):
            (span,) = spans(strip, x=float(at), state=state)
            assert np.subtract(*span[::-1]) == pytest.approx(0.002, abs=1.2e-4)
    # Whatever the skin does, the stroke does with it.
    for points in ([[0.005, 0.012], [0.02, 0.026], [0.045, 0.014]], [[0.02, 0.006], [0.021, 0.035]]):
        strip, _ = layer_strip(driver, strokes={"line": {**line["line"], "points": points}})
        for state in (None, "shut", "fold"):
            assert off_skin(strip, driver, state).max() < 4.5e-4
            assert longest_edge(strip, state) < 1.05 * longest_edge(driver, state)


def _lidded(step: float) -> Geometry:
    """Skin that goes back under a brow bone, comes forward there when the eye shuts, and is open below."""
    x, y = np.arange(-0.03, 0.03 + step / 2, step), np.arange(0.0, 0.04 + step / 2, step)
    points = np.array([[a, b, -0.2 * max(0.02 - b, 0) - 3 * a * a] for b in y for a in x])
    at = np.arange(len(points)).reshape(len(y), len(x))
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1)
    near = np.clip(1 - points[:, 1] / 0.026, 0, 1)[:, None]
    wave = (1 + 0.5 * np.sin(points[:, :1] * 700)) * near
    knob = np.exp(-np.sum(((points[:, :2] - [0.005, 0.028]) / 0.006) ** 2, axis=1, keepdims=True))
    states = {
        "morph/eye.blink": near * [0.0, -0.012, 0.0] + wave * [0.0, 0.0, 0.0008],
        "morph/eye.smile": near * [0.0, -0.006, 0.0] + near * [0.0, 0.0, 0.0015],
        "morph/eye.wink": near * [0.0, -0.016, 0.0],
        "morph/eye.look_down": near * [0.0, -0.002, 0.0015],
        "morph/eye.dent": knob * [0.0, 0.0, -0.002],
        "morph/eye.squint": knob * [0.0, 0.0, 0.0015],
        "morph/mouth.open": np.clip(points[:, 1:2] - 0.035, 0, 1) * [0.0, 1.0, 0.0],
    }
    return Geometry.polygons(points, quads, 4).replace(point=states)


@pytest.mark.parametrize("step", [0.001, 0.005])
@pytest.mark.parametrize("depth", [0, 0.001])
def test_a_brow_with_poses_stays_in_front_of_what_the_lids_do(step: float, depth: float) -> None:
    driver = _lidded(step)
    rest = [[-0.02, 0.026], [0.0, 0.03], [0.02, 0.026]]
    low = [[-0.02, 0.007], [0.0, 0.011], [0.02, 0.013]]
    brow = {"points": rest, "width": [0.003, 0.004, 0], "depth": depth}
    poses = {"brow.low": low, "brow.up": [[x, y + 0.006] for x, y in rest]}
    strip, report = layer_strip(driver, strokes={"brow": {**brow, "poses": poses}})
    assert "alone" not in str(report.get("warnings"))
    assert report["landed"] == {"brow": 1.0}
    assert report["expressions"].keys() == poses.keys()
    ways: list[dict[str, float]] = [{"brow.low": part} for part in (0.25, 0.5, 0.75, 1)]
    ways += [{"brow.up": 0.5}, {"brow.up": 1}, {}]
    lids: list[dict[str, float]] = [{}, {"eye.smile": 1}, {"eye.smile": 1, "eye.look_down": 1}]
    lids += [{"eye.blink": part} for part in (0.25, 0.5, 0.75, 1)] + [{"eye.squint": 0.5}, {"eye.squint": 1}]
    for lid in lids:
        for pose in ways:
            assert covered(strip, driver, pose | lid) == 0, (pose, lid)
    # As wide as drawn where it goes, in one piece, and no further off than the lids come forward and it is thick.
    posed = mixed(strip, {"brow.low": 1})
    ((below, above),) = spans(posed, x=0.0)
    assert (below, above) == pytest.approx((0.009, 0.013), abs=1.5e-4)
    assert off_skin(posed, driver).max() < 0.0052 + depth
    assert off_skin(strip, driver).max() < 0.00035 + depth
    flat, _ = layer_strip(driver, strokes={"brow": {**brow, "depth": 0, "poses": poses}})
    top = [
        g.point["position"][np.abs(g.point["position"][:, 0]) < 1e-3, 2].max()
        for g in (posed, mixed(flat, {"brow.low": 1}))
    ]
    assert top[0] - top[1] >= 0.6 * depth
    # The lids carry it along as one thing, without their waves.
    carried = strip.point["morph/eye.blink"].astype(float)
    order = np.argsort(strip.point["position"][:, 0])
    assert np.abs(np.diff(carried[order, 1])).max() < 2e-4
    assert strip.point["morph/eye.dent"][:, 2].min() > -0.0016


def test_a_brow_that_goes_over_an_open_eye_spans_it() -> None:
    whole = _lidded(0.001)
    points, corners = whole.point["position"] - np.array([0, 0, 0.05]), whole.corner["point"].reshape(-1, 4)
    middle = whole.point["position"][corners].mean(axis=1)
    head = Geometry.polygons(
        points, corners[~((np.abs(middle[:, 0]) < 0.012) & (middle[:, 1] < 0.0225))].reshape(-1), 4
    )
    brow = {"points": [[-0.02, 0.026], [0.02, 0.026]], "width": 0.003}
    strip, _ = layer_strip(head, strokes={"brow": {**brow, "poses": {"brow.low": [[-0.02, 0.009], [0.02, 0.009]]}}})
    low = in_state(strip, "brow.low").point["position"]
    assert (low[:, 2].min(), low[:, 2].max()) == pytest.approx((-0.0515, -0.0505), abs=2e-3)
    assert longest_edge(strip, "brow.low") < 0.002


def test_a_pose_that_stands_far_off_or_is_a_slip_is_told() -> None:
    driver = _lidded(0.001)
    far = driver.replace(point={"morph/eye.blink": driver.point["morph/eye.blink"] * [1, 1, 5]})
    brow: dict[str, Any] = {"points": [[-0.02, 0.026], [0.02, 0.026]], "width": 0.003}
    poses = {"brow.low": [[-0.02, 0.008], [0.02, 0.008]]}
    _, report = layer_strip(far, strokes={"brow": {**brow, "poses": poses}})
    (warning,) = report["warnings"]
    assert "off the skin in 'brow.low'" in warning
    # What the skin does for another brow is no reason to stand off: only one of them is on.
    strip, _ = layer_strip(driver, strokes={"brow": {**brow, "poses": poses}})
    frown = np.clip(1 - driver.point["position"][:, 1:2] / 0.026, 0, 1) * [0.0, 0.0, 0.02]
    same, _ = layer_strip(driver.replace(point={"morph/brow.frown": frown}), strokes={"brow": {**brow, "poses": poses}})
    np.testing.assert_allclose(same.point["morph/brow.low"], strip.point["morph/brow.low"], atol=1e-6)
    _, report = layer_strip(driver, strokes={"brow": {**brow, "poses": {"eye.blnk": brow["points"]}}})
    (warning,) = report["warnings"]
    assert "['eye.blnk']" in warning


def test_a_crease_with_a_place_of_its_own_for_the_shut_eye_goes_there_and_follows_the_other_states() -> None:
    driver = _lidded(0.001)
    crease = {"points": [[-0.02, 0.006], [0.02, 0.006]], "width": 0.001}
    shut = [[-0.02, 0.01], [0.02, 0.01]]
    strip, _ = layer_strip(driver, strokes={"crease": {**crease, "poses": {"eye.blink": shut}}})
    plain, _ = layer_strip(driver, strokes={"crease": crease})
    for x in (-0.01, 0.0, 0.01):
        ((below, above),) = spans(strip, x=x, state="eye.blink")
        assert (below, above) == pytest.approx((0.0095, 0.0105), abs=1e-4)
        for state in ("eye.smile", "eye.wink"):
            np.testing.assert_allclose(
                spans(strip, x=x, state=state)[0], spans(plain, x=x, state=state)[0], atol=1.2e-4
            )
    assert off_skin(strip, driver, "eye.blink").max() < 1.1e-3


def test_how_much_of_a_stroke_is_on_the_skin_is_told() -> None:
    wall = _wall(41)
    corners = wall.corner["point"].reshape(-1, 4)
    middle = wall.point["position"][corners].mean(axis=1)
    window = np.abs(middle[:, 0] - 0.025) < 0.008
    head = Geometry.polygons(wall.point["position"], corners[~window].reshape(-1), 4)
    line = {"points": [[0.005, 0.02], [0.045, 0.02]], "width": 0.002}
    short = {"points": [[0.015, 0.02], [0.035, 0.02]], "width": 0.002}
    _, report = layer_strip(head, strokes={"line": line, "short": short})
    assert report["landed"] == {"line": pytest.approx(0.625, abs=0.01), "short": pytest.approx(0.25, abs=0.01)}
    (warning,) = report["warnings"]
    assert "of stroke 'short' is on skin" in warning
    # Sliding sheets report how much of them is on skin at rest too, and 3D ones count as all on skin.
    slide = {**line, "poses": {"brow.up": [[0.005, 0.024], [0.045, 0.024]]}}
    short_slide = {**short, "poses": {"brow.up": [[0.015, 0.024], [0.035, 0.024]]}}
    world_slide = {
        "points": [[0.005, 0.02, 0.0], [0.045, 0.02, 0.0]],
        "width": 0.002,
        "poses": {"brow.up": [[0.005, 0.024, 0.0], [0.045, 0.024, 0.0]]},
    }
    _, report = layer_strip(head, strokes={"slide": slide, "short": short_slide, "world": world_slide})
    assert report["landed"]["slide"] == pytest.approx(0.625, abs=0.05)
    assert report["landed"]["short"] == pytest.approx(0.25, abs=0.05)
    assert report["landed"]["world"] == 1.0
    (warning,) = report["warnings"]
    assert "of stroke 'short' is on skin" in warning


def test_a_posed_stroke_over_an_opening_stays_on_the_near_lid() -> None:
    # An upper lid at z = 0.08 and a lower lid at z = 0.07, closer to z = 0, with an open eye between them.
    wall = _wall(41)
    corners = wall.corner["point"].reshape(-1, 4)
    pts = wall.point["position"].astype(float)
    upper = Geometry.polygons(pts + np.array([0, 0.02, 0.08]), corners.reshape(-1), 4)
    lower = Geometry.polygons(pts * [1, 0.2, 1] + np.array([0, 0.0, 0.07]), corners.reshape(-1), 4)
    count = len(pts)
    head = Geometry.polygons(
        np.r_[upper.point["position"], lower.point["position"]],
        np.r_[corners, corners + count].reshape(-1),
        4,
    )
    blink = np.r_[np.tile([0.0, -0.01, 0.0], (count, 1)), np.zeros((count, 3))]
    head = head.replace(point={"morph/eye.blink": blink})
    # Centerline sits just above the upper lid edge so one side of its width hangs into the opening.
    crease: dict[str, Any] = {
        "points": [[0.005, 0.0203], [0.025, 0.023], [0.045, 0.0203]],
        "width": 0.0014,
        "poses": {"eye.blink": [[0.005, 0.011], [0.025, 0.013], [0.045, 0.011]]},
    }
    strip, _ = layer_strip(head, strokes={"crease": crease})
    assert longest_edge(strip) < 0.002
    assert strip.point["position"][:, 2].min() > 0.079
    # If every point queried on `under` misses the front view, it still falls back cleanly without crashing.
    surf = Surface(head.point["position"].astype(float), packing.triangles(head), {}, np.zeros((2 * count, 3)))
    on_skin = OnSkin(
        KernelStroke(
            surf, np.array([[0.005, 0.025], [0.045, 0.025]]), {}, np.array([0.001]), None, None, 1.0, 3e-4, 8e-4
        )
    )
    anchors = on_skin.under(np.array([[0.025, 0.014, 0.08]]), REST)
    assert anchors.read(surf.positions)[0, 2] == pytest.approx(0.08, abs=1e-4)


def test_brow_poses_stay_in_front_while_one_gives_way_to_another() -> None:
    # A convex brow ridge: the straight line between a raised and an angry brow passes behind the ridge.
    driver = _shaped(_lidded(0.001), lambda x, y: -18 * (y - 0.022) ** 2 - 3 * x * x)
    rest = [[-0.02, 0.024], [0.0, 0.026], [0.02, 0.024]]
    poses = {
        "brow.up": [[-0.02, 0.034], [0.0, 0.036], [0.02, 0.034]],
        "brow.angry": [[-0.02, 0.009], [0.0, 0.011], [0.02, 0.013]],
    }
    strip, _ = layer_strip(driver, strokes={"brow": {"points": rest, "width": [0.003, 0.004, 0], "poses": poses}})
    for share in (0.3, 0.5, 0.7):
        for lid in ({}, {"eye.blink": 1.0}):
            assert covered(strip, driver, {"brow.up": share, "brow.angry": 1 - share} | lid) == 0
    assert off_skin(strip, driver).max() < 0.00035


def test_a_stroke_that_breaks_into_many_pieces_is_told() -> None:
    wall = _wall(61)
    corners = wall.corner["point"].reshape(-1, 4)
    middle = wall.point["position"][corners].mean(axis=1)
    gaps = (np.abs(middle[:, 0] - 0.018) < 0.002) | (np.abs(middle[:, 0] - 0.032) < 0.002)
    head = Geometry.polygons(wall.point["position"], corners[~gaps].reshape(-1), 4)
    _, report = layer_strip(head, strokes={"line": {"points": [[0.005, 0.02], [0.045, 0.02]], "width": 0.002}})
    assert report["landed"]["line"] > 0.7
    (warning,) = report["warnings"]
    assert "3 separate pieces" in warning


def test_a_sliding_sheet_ignores_back_facing_skin_in_front() -> None:
    wall = _wall(21)
    corners = wall.corner["point"].reshape(-1, 4)
    pts = wall.point["position"].astype(float)
    # A flipped quad 6 mm in front of the wall: facing -z, so it must not push a +z sliding sheet forward.
    back = np.array([[0.01, 0.012, 0.006], [0.01, 0.028, 0.006], [0.03, 0.028, 0.006], [0.03, 0.012, 0.006]])
    count = len(pts)
    driver = Geometry.polygons(
        np.r_[pts, back],
        np.r_[corners, [[count, count + 1, count + 2, count + 3]]].reshape(-1),
        4,
    )
    brow = {
        "points": [[0.005, 0.025], [0.035, 0.025]],
        "width": 0.003,
        "poses": {"brow.low": [[0.005, 0.015], [0.035, 0.015]]},
    }
    strip, _ = layer_strip(driver, strokes={"brow": brow})
    assert in_state(strip, "brow.low").point["position"][:, 2].max() < 0.001


def test_the_way_to_the_middle_ends_at_a_fold() -> None:
    # A strip that comes in from 1.5, folds back at 0.5, and at 1.2 goes on in again and past the middle.
    # Its folds are wider than its start, so that a way comes to them between two points.
    flat = np.array([[x * wide, y] for y, wide in ((1.5, 1), (0.5, 3), (1.2, 3), (-0.5, 1)) for x in (-1, 1)])
    quads = [[k, k + 1, k + 3, k + 2] for k in (0, 2, 4)]
    triangles = np.array([t for a, b, c, d in quads for t in ([a, b, c], [a, c, d])])
    ways = Inward.of(flat, triangles, np.empty((0, 2), dtype=int))
    ends = ways.at(np.zeros(len(flat))).read(flat)
    np.testing.assert_allclose(ends[[0, 1, 6, 7], 1], [0.5, 0.5, 0, 0], atol=1e-9)
    assert len(ways.share) < 8


def test_a_stroke_goes_into_a_fold_that_opens() -> None:
    # Skin that hangs over itself by a millimetre and a half, as a lid does over an open eye.
    down = np.array(
        [[0, 0], [0.01, 0], [0.02, 0], [0.0193, -0.0008], [0.0185, -0.0016], [0.019, -0.002], [0.03, -0.002]]
    )
    flat = np.array([0, 0.01, 0.02, 0.0211, 0.0222, 0.0228, 0.034])
    x = np.linspace(0, 0.05, 26)
    points = np.array([[a, y, z] for y, z in down for a in x])
    at = np.arange(len(points)).reshape(len(down), len(x))
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1)
    opened = np.array([[a, y, 0.0] for y in flat for a in x]) - points
    lid = Geometry.polygons(points, quads, 4).replace(point={"morph/shut": opened})
    line: dict[str, Any] = {"line": {"points": [[0.005, 0.0195], [0.045, 0.0195]], "width": 0.003}}
    strip, _ = layer_strip(lid, strokes=line)
    for at_x in (0.012, 0.025, 0.041):
        ((low, high),) = spans(strip, x=at_x)
        assert high - low == pytest.approx(0.003, abs=5e-5)
        # Whole, with what was folded away.
        ((low, high),) = spans(strip, x=at_x, state="shut")
        assert 0.003 < high - low < 0.0075


def test_an_end_cut_at_a_slant_stays_on_the_edge_of_the_opening() -> None:
    # An opening four millimetres wide runs at 45 degrees, and a state stretches the skin beside it to twice its height.
    grid = np.linspace(0, 0.03, 61)
    side = np.array([[a - b, b, 0.0] for b in grid for a in grid])
    at = np.arange(len(side)).reshape(len(grid), len(grid))
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1)
    points = np.r_[side + np.array([0.034, 0, 0]), side]
    split = Geometry.polygons(points, np.r_[quads, quads + len(side)], 4)
    split = split.replace(point={"morph/high": points * [0.0, 1.0, 0.0]})
    line = {"line": {"points": [[0.045, 0.015], [-0.01, 0.015]], "width": 0.004}}
    strip, _ = layer_strip(split, strokes=line)
    for start, out in ((0.034, 1), (0.03, -1)):
        # Right up to the edge, over all its width and no more.
        y = np.linspace(0.027, 0.033, 25)
        shown = ~np.isnan(seen_uv(in_state(strip, "high"), np.c_[start - y / 2 + out * 1e-4, y])[:, 0])
        assert shown[np.abs(y - 0.03) < 0.0018].all()
        assert not shown[np.abs(y - 0.03) > 0.0024].any()


def test_a_stroke_does_not_go_through_the_gap_between_two_lips() -> None:
    # Two lips a third of a millimetre apart, and the inside of the mouth two centimetres behind them.
    lip = _wall(41)
    points, corners = lip.point["position"].astype(float), lip.corner["point"]
    count = len(points)
    upper = points + np.array([0, 0.02, 0])
    lower = points * [1, -1, 1] + [0, 0.0197, 0]
    flipped = corners.reshape(-1, 4)[:, ::-1].reshape(-1)
    mouth = Geometry.polygons(
        np.r_[upper, lower, points - np.array([0, 0, 0.02])], np.r_[corners, count + flipped, 2 * count + corners], 4
    )
    open_wide = np.repeat([[0.0, 0.01, 0.0], [0.0, -0.01, 0.0], [0.0, 0.0, 0.0]], count, axis=0)
    mouth = mouth.replace(point={"morph/open": open_wide})
    scar = {"scar": {"points": [[0.02, 0.03], [0.021, 0.01]], "width": 0.0025}}
    strip, _ = layer_strip(mouth, strokes=scar)
    assert strip.point["position"][:, 2].min() > 0
    below, above = spans(strip, x=0.0205, state="open")
    assert (below[1], above[0]) == pytest.approx((0.0097, 0.03), abs=5e-5)
    # A narrow bridge of skin no deeper than the rest is drawn on, and so is what lies deep behind a wide opening.
    bridge = np.array([[0, 0.02, 0], [0.05, 0.02, 0], [0.05, 0.0206, 0], [0, 0.0206, 0]])
    beside = [upper + np.array([0, 0.003, 0]), lower - np.array([0, 0.002, 0]), bridge]
    three = np.r_[corners, count + flipped, 2 * count + np.arange(4)]
    strip, _ = layer_strip(Geometry.polygons(np.concatenate(beside), three, 4), strokes=scar)
    assert len(spans(strip, x=0.0205)) == 3
    apart = mouth.replace(
        point={"position": np.r_[upper + np.array([0, 0.006, 0]), lower, points - np.array([0, 0, 0.02])]}
    )
    strip, _ = layer_strip(apart, strokes=scar)
    assert strip.point["position"][:, 2].min() < -0.015


def test_a_crease_is_written_from_the_lid_and_lies_on_the_skin_of_any_face() -> None:
    crease: dict[str, Any] = {
        "crease": {"on": "rim.L", "laid": True, "width": 0.001, "points": [[t, 0, 0.005, 0] for t in (0, 0.5, 1)]}
    }
    for bulge in (0.0, 0.004):
        # Skin that leans back over the lid. Five millimetres up are five as one sees them.
        driver = _wall(41)
        x, y, _ = driver.point["position"].astype(float).T
        driver = driver.replace(point={"position": np.c_[x, y, bulge * np.sin(y * 80) - y * 0.8]})
        strip, report = layer_strip(driver, strokes=crease, mirror=True, lift_m=0.0002)
        position = strip.point["position"]
        middle = position[_part(strip, "crease.L")]
        assert (middle[:, 1].min(), middle[:, 1].max()) == pytest.approx((0.0045, 0.0055), abs=2e-4)
        np.testing.assert_allclose(position[:, 2], np.interp(position[:, 1], *_profile(driver)), atol=4e-4)
        again, _ = layer_strip(driver, strokes=report["strokes"], mirror=True, lift_m=0.0002)
        np.testing.assert_allclose(again.point["position"], position, atol=3e-5)
    for wrong, words in (
        ({"points": [[0.01, 0.01], [0.03, 0.01]], "width": 0.001, "laid": True}, "name it with 'on'"),
        ({**crease["crease"], "laid": False, "state": "lift"}, "lies on the skin"),
        ({"points": [[0.01, 0.01], [0.03, 0.01]], "width": 0.001, "state": "shut"}, "no state 'shut'.*lift.*turn"),
        ({"points": [[-0.01, 0.01], [-0.03, 0.01]], "width": 0.001}, "left eye.*x is above 0"),
    ):
        with pytest.raises(ValueError, match=words):
            layer_strip(_wall(), strokes={"line": wrong}, mirror=True)


def _profile(driver: Geometry) -> tuple[Array, Array]:
    """Height and depth of a wall whose rows are all alike."""
    column = driver.point["position"][np.abs(driver.point["position"][:, 0]) < 1e-9]
    return column[:, 1], column[:, 2]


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
    # Whole strokes, as `strokes` takes them.
    assert report["strokes"]["line"]["on"] == "rim.L"
    again, _ = layer_strip(driver, strokes=report["strokes"], mirror=True)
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


def test_layer_transfer_propagates_driver_joint_palette_and_preserves_skin_for_unskinned_driver() -> None:
    driver = _quad().replace(
        point={
            "skin_joint": np.tile([1, 0, 0, 0], (4, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
            "morph/lift": np.ones((4, 3), dtype=np.float32),
        },
        whole={"joints": ("spine", "head")},
    )
    # 1. Mismatched joint palette on target must be replaced with driver's palette when keep_skin=False.
    trim_wrong_palette = _quad().replace(
        point={
            "skin_joint": np.tile([0, 0, 0, 0], (4, 1)).astype(np.uint16),
            "skin_weight": np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
        },
        whole={"joints": ("head", "spine")},
    )
    transferred = layer_transfer(trim_wrong_palette, driver, keep_skin=False)
    assert transferred.whole["joints"] == ("spine", "head")
    np.testing.assert_array_equal(transferred.point["skin_joint"][:, 0], [1, 1, 1, 1])

    # 2. Target with no palette receives driver's palette.
    transferred_bare = layer_transfer(_quad(), driver, keep_skin=False)
    assert transferred_bare.whole["joints"] == ("spine", "head")

    # 3. Unskinned driver leaves target's existing skin and joint palette intact instead of wiping them.
    unskinned_driver = _quad().replace(point={"morph/lift": np.ones((4, 3), dtype=np.float32)})
    kept = layer_transfer(trim_wrong_palette, unskinned_driver, keep_skin=False)
    assert kept.whole["joints"] == ("head", "spine")
    np.testing.assert_array_equal(kept.point["skin_joint"], trim_wrong_palette.point["skin_joint"])
    np.testing.assert_array_equal(kept.point["skin_weight"], trim_wrong_palette.point["skin_weight"])
    np.testing.assert_allclose(kept.point["morph/lift"], 1.0)
