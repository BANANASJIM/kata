"""Surface layers on polygonal drivers."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from kata import Data, Geometry, orbit_camera
from kata.algorithms import face, mesh, rig, shape
from kata.algorithms.layer import _Desk, _draw, layer_seat, layer_strip, layer_transfer
from kata.core import packing
from kata.geometry.co_active import with_protocol_co_active
from kata.kernels import native
from kata.kernels.stroke.band import Band, OnSkin
from kata.kernels.stroke.check import self_folds, stroke_crossings
from kata.kernels.stroke.cut import (
    _BandEval,
    _clip_values,
    _collapse_f32_slivers,
    _fanned,
    _PolyBucket,
    _split_bucket_at,
    _split_crown_bands,
)
from kata.kernels.stroke.draw import Stroke as KernelStroke
from kata.kernels.stroke.guard import ARC_WEIGHTS, active_mixes
from kata.kernels.stroke.inward import Inward
from kata.kernels.stroke.line import REST, Surface, knots, profile, spline
from tests.algorithms.face_fixtures import face_mask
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
        root = rows[(np.abs(x[rows] - sign * 0.03) < 5e-4) & (np.abs(z[rows]) < 0.0011)]
        ends = root[[np.argmin(y[root]), np.argmax(y[root])]]
        for state in ("lift", f"turn.{side}"):
            for shift in (0, 1):
                place = driver.point["position"][rim] + shift * driver.point[f"morph/{state}"][rim]
                hung = (strip.point["position"] + shift * strip.point[f"morph/{state}"])[ends]
                # The rear face follows the rim and the blade grows forward from it.
                assert np.linalg.norm(hung[1] - hung[0]) == pytest.approx(0.004, abs=1e-4)
                middle = place[np.argmin(abs(place[:, 0] - sign * 0.03))]
                np.testing.assert_allclose(hung[1, 1], middle[1], atol=2e-4)
                assert hung[1, 2] >= middle[2]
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
    assert tip[2] == pytest.approx(0.0103, abs=2e-4)
    body = layer_strip(driver, strokes={"lash": LASH["lash"]})[0]
    ring = layer_strip(driver, strokes=LASH)[0].point["position"][len(body.point["id"]) :][:5]
    edge_z = body.point["position"][:, 2].max()
    np.testing.assert_allclose(ring[:, 2], edge_z, atol=2.1e-5)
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
        ({"points": [[0.01, -0.02], [0.02, 0.01]], "width": 0.002}, "no surface faces the camera"),
        ({"points": line, "width": 0.002, "poses": {"lift": [*line, line[0]]}}, "need 2 points"),
        ({"points": line, "width": 0.002, "colour": 1}, "unknown keys"),
        ({"points": [[0, 0, 0, 0], [1, 0, 0, 0]], "width": 0.002}, "name the curve"),
        ({"points": line, "width": 0.002, "on": "line"}, "no curve"),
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
    with pytest.raises(ValueError, match=r"faces the camera at \[\[0.025, 0.02\]\]"):
        layer_strip(head, strokes={"line": {"points": [[0.005, 0.02], [0.025, 0.02]], "width": 0.001}})
    across: dict[str, Any] = {"line": {"points": [[0.005, 0.02], [0.025, 0.02], [0.045, 0.02]], "width": 0.001}}
    strip, report = layer_strip(head, strokes=across)
    # It ends where the window begins and goes on where that ends.
    edge = wall.point["position"][corners[window]][..., 0]
    x = strip.point["position"][:, 0]
    assert strip.point["position"][:, 2].min() > -1e-6
    assert report["warnings"] == []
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
    over = {**under, "points": [[0.2, 0, 0.014, 0.003], [0.8, 0, 0.014, 0.003]]}
    # Half in the skin, as a lash is, and behind a rim with nothing over it.
    half = {**under, "points": [[0.2, 0, 0.018, -0.003], [0.8, 0, 0.018, 0.003]]}
    beside = {**under, "points": [[0.2, 0, -0.002, -0.003], [0.8, 0, -0.002, -0.003]]}
    still = driver.replace(point={name: None for name in driver.point if name.startswith("morph/")})
    _, report = layer_strip(still, strokes={"under": under, "over": over, "half": half, "beside": beside} | LASH)
    assert report["warnings"] == []
    assert report["stroke_crossings"] == {}
    assert report["clearance_m"]["under"] == pytest.approx(0.0033, abs=1e-6)
    assert report["clearance_m"]["over"] == 0
    assert report["landed"]["beside"] == 0
    # A pose the driver has no morph for is either new or a slip, so it is named.
    posed = {"lash": {**LASH["lash"], "poses": {"twist": LASH["lash"]["points"]}}}
    _, report = layer_strip(driver, strokes=posed, mirror=True, co_active=[])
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
    strip, report = layer_strip(
        driver,
        strokes={"brow": {**brow, "poses": poses}},
        co_active=[["eye.smile", "eye.look_down"]],
    )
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
    _, report = layer_strip(far, strokes={"brow": {**brow, "poses": poses}}, co_active=[])
    (warning,) = report["warnings"]
    assert "off the skin in 'brow.low'" in warning
    # What the skin does for another brow is no reason to stand off: only one of them is on.
    strip, _ = layer_strip(driver, strokes={"brow": {**brow, "poses": poses}}, co_active=[])
    frown = np.clip(1 - driver.point["position"][:, 1:2] / 0.026, 0, 1) * [0.0, 0.0, 0.02]
    same, _ = layer_strip(
        driver.replace(point={"morph/brow.frown": frown}), strokes={"brow": {**brow, "poses": poses}}, co_active=[]
    )
    np.testing.assert_allclose(same.point["morph/brow.low"], strip.point["morph/brow.low"], atol=1e-6)
    _, report = layer_strip(driver, strokes={"brow": {**brow, "poses": {"eye.blnk": brow["points"]}}}, co_active=[])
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
    ):
        with pytest.raises(ValueError, match=words):
            layer_strip(_wall(), strokes={"line": wrong}, mirror=True)
    # Authoring on the negative side with mirror=True mirrors cleanly onto both sides.
    neg_strip, _ = layer_strip(
        _wall(), strokes={"line": {"points": [[-0.01, 0.01], [-0.03, 0.01]], "width": 0.001}}, mirror=True
    )
    assert float(neg_strip.point["position"][:, 0].min()) < -0.025
    assert float(neg_strip.point["position"][:, 0].max()) > 0.025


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
    np.testing.assert_allclose(np.unique(z.round(6)), [0.0003, 0.0023], atol=1e-6)
    raised = [[t, 0, 0, 0.005] for t in (0.1, 0.9)]
    wafer = {"on": "rim.L", "points": raised, "width": 0.004, "depth": 0.002, "rear_share": 0.25}
    band, _ = layer_strip(driver, strokes={"band": wafer})
    np.testing.assert_allclose(np.unique(band.point["position"][:, 2].round(6)), [0.0045, 0.0065], atol=1e-6)
    laid: dict[str, Any] = {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.004, "depth": [0.003, 0.001]}
    strip, _ = layer_strip(driver, strokes={"laid": laid}, lift_m=0.0005)
    position = strip.point["position"]
    ends = [position[np.abs(position[:, 0] - x) < 1e-5, 2] for x in (0.01, 0.04)]
    np.testing.assert_allclose([ends[0].max(), ends[0].min(), ends[1].max()], [0.0035, 0.0035, 0.0015], atol=1e-5)
    # A sheet is thin well before its edge.
    lash, _ = layer_strip(driver, strokes={"lash": LASH["lash"]})
    way = np.array([0, 0.001, 0.006])
    relative = lash.point["position"] - [0, 0, 0.0003]
    out = relative @ way / np.dot(way, way)
    off = np.abs(relative @ np.array([0, 0.006, -0.001]) / np.linalg.norm(way))
    middle = np.abs(lash.point["position"][:, 0] - 0.028) < 0.005
    root, most = (off[middle & (np.abs(out - share) < 0.02)].max() for share in (0, 0.75))
    assert most < 0.5 * root
    # A rim that turns in at its very edge does not turn a band on it along: the skin around says where it faces.
    low = driver.replace(point={"position": driver.point["position"] * np.array([1, 0.1, 1], dtype=np.float32)})
    lip = _shaped(low, lambda _, y: np.where(y < 1e-4, -0.001, 0.0))
    band, _ = layer_strip(lip, strokes={"band": {"on": "rim.L", "points": line, "width": 0.002, "depth": 0}})
    assert np.ptp(band.point["position"][:, 1]) > 0.0018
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
        # Even a pointed root starts at the edge on the side it heads for.
        assert np.isfinite(own).all()
        assert np.abs(own[:, 1]).min() == pytest.approx(0.002)
        assert (np.sign(own[:, 1]) == np.sign(up)).all()
        assert np.ptp(own[:, 0]) == pytest.approx(0.002, abs=2e-4)
    strip, _ = layer_strip(driver, strokes=LASH)
    tip = int(np.argmax(strip.point["position"][:, 2]))
    x, y, z = strip.point["position"][tip]
    # The arm from the ball to the rim goes from straight ahead to this, and all that hangs on the rim with it.
    turn = np.arctan2(0.02, 0.04)
    z -= 0.0003
    expected = [x, -0.02 + y * np.cos(turn) - z * np.sin(turn), 0.0203 + y * np.sin(turn) + z * np.cos(turn)]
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


def test_graphic_cards_and_tuft_clear_skin_in_rest_and_blink() -> None:
    wall = _wall()
    blink = np.tile([0.0, -0.002, 0.001], (len(wall.point["id"]), 1))
    driver = wall.replace(point={"morph/blink": blink})
    line = [[0.1, 0, 0.004, 0], [0.9, 0, 0.004, 0]]
    strokes: dict[str, Any] = {
        "lash": {"on": "rim.L", "points": line},
        "tuft": {"on": "lash", "points": [[0.5, 0, 0, 0], [0.5, 0, 0.004, 0]], "width": [0.003, 0]},
        "crease": {"points": [[0.015, 0.012], [0.04, 0.012]], "width": 0.001},
        "brow": {"points": [[0.015, 0.02], [0.04, 0.02]], "width": 0.002},
    }
    strip, report = layer_strip(driver, strokes=strokes)
    assert report["landed"] == dict.fromkeys(strokes, 1.0)
    assert strip.corner["normal"][:, 2].min() > 0.999
    for state in (None, "blink"):
        cards = in_state(strip, state)
        for name in ("lash", "crease", "brow"):
            points = cards.point["position"][_part(cards, name)].astype(float)
            # A blink can tilt the entire card without adding any thickness.
            assert np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1] < 1e-7
        tuft = cards.point["position"][_part(cards, "tuft")]
        assert np.ptp(tuft[np.isclose(tuft[:, 1], tuft[:, 1].min()), 0]) == pytest.approx(0.003)
        assert np.count_nonzero(np.isclose(tuft[:, 1], tuft[:, 1].max())) == 1
        assert not mesh.intersecting_pairs({"cards": cards, "skin": in_state(driver, state)}, self_check=True)["pairs"]


def test_flat_band_children_and_transferred_proxy_normals() -> None:
    wall = _wall()
    normal = np.array([0.6, 0.0, 0.8])
    driver = wall.replace(corner={"shading_normal": np.tile(normal, (len(wall.corner["point"]), 1))})
    line = [[0.015, 0.02], [0.04, 0.02]]
    strokes: dict[str, Any] = {
        "band": {"on": "rim.L", "points": [[0.1, 0, 0.002, 0], [0.9, 0, 0.002, 0]], "width": 0.002, "depth": 0},
        "child": {"on": "band", "points": [[0.5, 0, 0, 0], [0.5, 0, 0.006, 0]], "width": [0.003, 0]},
        "laid": {"points": line, "width": 0.002, "depth": 0.0005},
        "slide": {"points": line, "width": 0.002, "poses": {"lift": line}},
    }
    cards, _ = layer_strip(driver, strokes=strokes)
    assert (cards.corner["normal"] @ normal).min() > 0.999
    for name in ("band", "child"):
        part = cards.point["position"][_part(cards, name)]
        assert np.ptp(part[:, 2]) <= 2.1e-5
    child = cards.point["position"][_part(cards, "child")]
    assert child[:, 1].min() == pytest.approx(0.003)
    assert child[:, 2].min() >= 0.0003
    geometric, _ = layer_strip(driver, strokes={"band": {**strokes["band"], "normals": "geometry"}})
    assert geometric.corner["normal"][:, 2].min() > 0.999


def test_hanging_card_clears_moving_skin_away_from_stationary_rim() -> None:
    wall = _wall()
    at = wall.point["position"]
    bump = np.isclose(at[:, 1:2], 0.01) * [0.0, 0.0, 0.001]
    driver = wall.replace(point={"morph/blink": bump, "morph/smile": bump})
    line = [[0.1, 0, 0.01, 0.0015], [0.9, 0, 0.01, 0.0015]]
    strokes: dict[str, Any] = {"lash": {"on": "rim.L", "points": line, "width": 0.002}}
    strip, report = layer_strip(driver, strokes=strokes, co_active=[("blink", "smile")])
    assert report["clearance_m"]["lash"] > 0
    for weights in ({}, {"blink": 1.0}, {"smile": 1.0}, {"blink": 1.0, "smile": 1.0}):
        assert not mesh.intersecting_pairs({"lash": mixed(strip, weights), "skin": mixed(driver, weights)})["pairs"]
        assert covered(strip, driver, weights) == 0
    alone, _ = layer_strip(driver, strokes=strokes, co_active=[])
    assert covered(alone, driver, {"blink": 1, "smile": 1}) > 0


def test_stroke_named_for_its_driver() -> None:
    wall = _wall()
    marks = {name.replace("rim", "brow"): anchor for name, anchor in wall.whole["landmarks"].items()}
    driver = wall.replace(whole={"landmarks": marks})
    brow: dict[str, Any] = {"on": "brow.L", "points": [[0, 0, 0.01, 0], [1, 0, 0.01, 0]], "width": 0.001}
    strip, _ = layer_strip(driver, strokes={"brow.L": brow})
    assert "region/brow" in strip.face
    with pytest.raises(ValueError, match="hang on one another"):
        layer_strip(driver, strokes={"a": {**brow, "on": "b"}, "b": {**brow, "on": "a"}})


def test_snap_to_the_rim_of_an_opening() -> None:
    wall = _wall()
    corners = wall.corner["point"].reshape(-1, 4)
    x, y, _ = wall.point["position"][corners].mean(axis=1).T
    window = (abs(x - 0.025) < 0.005) & (abs(y - 0.02) < 0.01)
    head = Geometry.polygons(wall.point["position"], corners[~window].reshape(-1), 4)
    line = {"points": [[0.005, 0.02], [0.0202, 0.02]], "width": 0.001}
    snapped, _ = layer_strip(head, strokes={"line": line})
    assert snapped.point["position"][:, 0].max() == pytest.approx(0.02)
    with pytest.raises(ValueError, match=r"Nearest valid coordinates.*0.02.*cut intervals"):
        layer_strip(head, strokes={"line": {**line, "snap_boundary": False}})


def test_supplied_sheet_normals_mirror_and_follow_state_with_closed_seam() -> None:
    rows = np.array([[[0, 0, 0], [0, 1, 0], [0, 1, 1]], [[1, 0, 0], [1, 1, 0], [1, 1, 1]]])
    normals = np.broadcast_to([1, 0, 0], rows.shape)
    moved = np.broadcast_to([0, 1, 0], rows.shape)
    sheet = {
        "rows": rows,
        "states": {"blink": rows + 1},
        "normals": normals,
        "state_normals": {"blink": moved},
        "closed": True,
        "mirror": True,
    }
    built = native.sheets({"card": sheet})
    np.testing.assert_array_equal(built["normals"], np.tile([-1, 0, 0], (8, 1)))
    np.testing.assert_array_equal(built["morphs"]["blink"]["normals"], np.tile([1, 1, 0], (8, 1)))
    with pytest.raises(ValueError, match=r"normals.*expected"):
        native.sheets({"card": {**sheet, "normals": normals[:1]}})


def test_tuft_tips_clear_skin_when_the_parent_turns_inward() -> None:
    driver = _wall()
    arch = [[0, 0, 0.0003, 0.0002], [0.4, 0, 0.0038, 0.001], [0.75, 0, 0.0032, 0.001], [1, 0, 0.0003, 0.0002]]
    strokes: dict[str, Any] = {"lash": {"on": "rim.L", "points": arch}}
    for i, t in enumerate((0.28, 0.55, 0.8)):
        strokes[f"tuft{i}"] = {
            "on": "lash",
            "points": [[t, 0, 0, 0], [t + 0.06, 0, 0.0035, 0.001]],
            "width": [0.003, 0],
        }
    cards, report = layer_strip(driver, strokes=strokes)
    assert report["clearance_m"]["tuft1"] > 0
    for state in (None, "lift", "turn.L"):
        parts = {"cards": in_state(cards, state), "skin": in_state(driver, state)}
        assert not mesh.intersecting_pairs(parts, self_check=True)["pairs"]


def test_clearance_lifts_non_moving_morphs_from_rest_without_plunge_or_bloat() -> None:
    wall = _wall()
    at = wall.point["position"].astype(float)
    band_y = np.isclose(at[:, 1:2], 0.01)
    driver = wall.replace(
        point={
            "morph/lift": None,
            "morph/turn.L": None,
            "morph/turn.R": None,
            "morph/recede_a": band_y * [0.0, 0.0, -0.0015],
            "morph/recede_b": band_y * [0.0, 0.0, -0.0015],
            "morph/aside": band_y * [0.0005, 0.0, 0.0],
        }
    )
    line = [[0.1, 0, 0.01, -0.002], [0.9, 0, 0.01, -0.002]]
    strokes: dict[str, Any] = {"lash": {"on": "rim.L", "points": line, "width": 0.002}}
    strip, report = layer_strip(driver, strokes=strokes, co_active=[("recede_a", "recede_b")])
    assert report["clearance_m"]["lash"] == pytest.approx(0.0023, abs=1e-5)
    assert strip.point["position"][:, 2].min() >= 0.0003 - 1e-6
    for name in ("morph/recede_a", "morph/recede_b", "morph/aside"):
        assert name not in strip.point
    for weights in ({}, {"recede_a": 1.0}, {"recede_b": 1.0}, {"recede_a": 1.0, "recede_b": 1.0}):
        assert covered(strip, driver, weights) == 0
        assert not mesh.intersecting_pairs({"lash": mixed(strip, weights), "skin": mixed(driver, weights)})["pairs"]

    # Opposite in-plane shifts that each slide a rest bump away must not plunge behind it when co-active.
    bumped = _shaped(driver, lambda _, y: 0.002 * np.exp(-(((y - 0.02) / 0.0025) ** 2)))
    envelope = np.sin(np.pi * at[:, 1:2] / 0.04)
    bumped = bumped.replace(
        point={
            "morph/recede_a": envelope * [0.0, 0.008, 0.0],
            "morph/recede_b": envelope * [0.0, -0.008, 0.0],
        }
    )
    on_zero: dict[str, Any] = {
        "lash": {"on": "rim.L", "points": [[0.1, 0, 0.02, 0.0], [0.9, 0, 0.02, 0.0]], "width": 0.002}
    }
    for pairs in ([], [("recede_a", "recede_b")]):
        strip, report = layer_strip(bumped, strokes=on_zero, co_active=pairs)
        assert report["clearance_m"]["lash"] > 0.002
        assert "morph/recede_a" not in strip.point
        assert "morph/recede_b" not in strip.point
        for weights in ({}, {"recede_a": 1.0}, {"recede_b": 1.0}, {"recede_a": 1.0, "recede_b": 1.0}):
            assert covered(strip, bumped, weights) == 0
            assert not mesh.intersecting_pairs({"lash": mixed(strip, weights), "skin": mixed(bumped, weights)})["pairs"]


def test_cancelling_shading_normals_fall_back_to_smooth_skin_normals() -> None:
    quad = Geometry.polygons([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [0.04, 0.04, 0.0], [0.0, 0.04, 0.0]], [0, 1, 2, 3], 4)
    opposing = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    driver = quad.replace(corner={"shading_normal": opposing})
    line = [[0.0104, 0.02], [0.0296, 0.02]]
    strip, _ = layer_strip(
        driver,
        strokes={
            "slide": {"points": line, "width": 0.002, "poses": {"up": [[0.0104, 0.025], [0.0296, 0.025]]}},
            "laid": {"points": line, "width": 0.002},
        },
    )
    normals = strip.corner["normal"]
    assert np.isfinite(normals).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
    # At (0.02, 0.02) on diagonal (0, 2), opposing [±1, 0, 0] shading normals cancel and fall back to +z.
    pos = strip.point["position"][strip.corner["point"]]
    mid = np.isclose(pos[:, 0], 0.02, atol=1e-5) & np.isclose(pos[:, 1], 0.02, atol=1e-5)
    assert mid.any()
    assert (normals[mid, 2] > 0.99).all()


@pytest.mark.parametrize("bad", [float("nan"), -0.005, 5.0, None, True, "0.001"])
def test_layer_strip_rejects_invalid_lift_and_shares(bad: object) -> None:
    driver = _wall()
    line: dict[str, Any] = {"points": [[0.01, 0.01], [0.03, 0.01]], "width": 0.002}
    opts: dict[str, Any] = {"lift_m": bad}
    error = ValueError if isinstance(bad, float) else TypeError
    with pytest.raises(error, match="lift_m"):
        layer_strip(driver, strokes={"line": line}, **opts)
    with pytest.raises(error, match="lift_m"):
        layer_strip(driver, strokes={"line": {**line, "lift_m": bad}})
    for key in ("rear_share", "under"):
        with pytest.raises(error, match=key):
            layer_strip(driver, strokes={"line": {**line, key: bad}})


def test_snapped_endpoints_spanning_opening_raise_clear_error() -> None:
    wall = _wall()
    corners = wall.corner["point"].reshape(-1, 4)
    x, y, _ = wall.point["position"][corners].mean(axis=1).T
    window = (abs(x - 0.025) < 0.005) & (abs(y - 0.02) < 0.01)
    head = Geometry.polygons(wall.point["position"], corners[~window].reshape(-1), 4)
    spanning = {"points": [[0.0202, 0.02], [0.0298, 0.02]], "width": 0.001}
    with pytest.raises(ValueError, match="beside the skin or over an opening all the way"):
        layer_strip(head, strokes={"line": spanning})


def _opposing_lids() -> Geometry:
    """Two curved opposing rims (upper and lower) that close cleanly onto a shared seal line in `blink`."""
    cols = 25
    u = np.linspace(-1.0, 1.0, cols)
    x = 0.035 + 0.014 * u
    z_curve = 0.06 - 0.006 * u**2
    # Upper skin patch (rows 0..4 above y=+0.004) and lower skin patch (rows 0..4 below y=-0.004).
    y_up = np.linspace(0.004, 0.016, 5)
    y_lo = np.linspace(-0.004, -0.016, 5)
    pts_up = np.array([[x[i], y + 0.002 * (1 - u[i] ** 2), z_curve[i]] for y in y_up for i in range(cols)])
    pts_lo = np.array([[x[i], y - 0.0015 * (1 - u[i] ** 2), z_curve[i]] for y in y_lo for i in range(cols)])
    at = np.arange(len(pts_up)).reshape(5, cols)
    quads_up = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 4)
    # Reverse winding on lower patch so normal still points +Z as y decreases.
    quads_lo = (quads_up[:, ::-1] + len(pts_up)).reshape(-1, 4)
    points = np.r_[pts_up, pts_lo]
    quads = np.r_[quads_up, quads_lo]
    marks: dict[str, Any] = {}
    for i in range(cols):
        f_up = min(i, cols - 2)
        bary = [1.0, 0.0, 0.0] if i < cols - 1 else [0.0, 1.0, 0.0]
        marks[f"upper.{i:02}"] = {"face": f_up, "triangle": 0, "barycentric": bary}
        f_lo = len(quads_up) + min(i, cols - 2)
        bary_lo = [0.0, 0.0, 1.0]
        marks[f"lower.{i:02}"] = {"face": f_lo, "triangle": 1 if i < cols - 1 else 0, "barycentric": bary_lo}
    # Close both lids near y=0 along the shared curve with a 50 um Z separation.
    decay_up = np.clip(1.0 - (pts_up[:, 1] - 0.004) / 0.014, 0.0, 1.0)
    decay_lo = np.clip(1.0 - (-0.004 - pts_lo[:, 1]) / 0.014, 0.0, 1.0)
    blink_up = np.c_[
        np.zeros(len(pts_up)),
        -(pts_up[:, 1] - 0.0003) * decay_up,
        np.full(len(pts_up), 2.5e-5) * decay_up,
    ]
    blink_lo = np.c_[
        np.zeros(len(pts_lo)),
        -(pts_lo[:, 1] + 0.0003) * decay_lo,
        np.full(len(pts_lo), -2.5e-5) * decay_lo,
    ]
    return Geometry.polygons(points, quads.reshape(-1), 4).replace(
        whole={"landmarks": marks},
        point={"morph/blink": np.r_[blink_up, blink_lo].astype(np.float32)},
    )


def test_wide_bent_child_tuft_avoids_self_folds_and_audit_reports_residual_folds() -> None:
    driver = _opposing_lids()
    lash: dict[str, Any] = {
        "on": "upper",
        "points": [[0.0, 0.0, 0.0005, 0.002], [0.5, 0.0, 0.002, 0.003], [1.0, 0.0, 0.0005, 0.002]],
    }
    tuft_base: dict[str, Any] = {
        "on": "lash",
        "points": [[0.5, 0.0, 0.0, 0.0], [0.5, 0.004, 0.001, 0.0005], [0.5, 0.008, 0.003, 0.0005]],
        "width": [0.0065, 0.003, 0.0],
    }
    for extra in ({}, {"depth": [0.0004, 0.0002, 0.0], "normals": "geometry"}):
        cards, report = layer_strip(driver, strokes={"lash": lash, "tuft": tuft_base | extra})
        assert report["self_folds"] == {}, extra
        assert report["warnings"] == []
        tris = packing.triangles(cards)
        for state in (None, "blink"):
            posed = in_state(cards, state)
            assert len(native.intersecting_faces(posed.point["position"], tris, touch=0.0)["crossing"]) == 0

    # A deliberately self-crossing ribbon loop is audited and reported by exact stroke and state.
    looped: dict[str, Any] = {
        "loop": {
            "on": "upper",
            "points": [
                [0.2, 0.0, 0.002, 0.003],
                [0.5, 0.006, 0.004, 0.003],
                [0.5, 0.001, 0.002, 0.003],
                [0.8, 0.006, 0.004, 0.003],
            ],
            "width": 0.005,
        }
    }
    _, bad_report = layer_strip(driver, strokes=looped)
    assert "loop" in bad_report["self_folds"]
    assert "rest" in bad_report["self_folds"]["loop"]
    assert bad_report["self_folds"]["loop"]["rest"]["crossings"] > 0
    assert any("loop" in w and "folds or self-crosses" in w for w in bad_report.get("warnings", ()))


def test_joint_multi_strip_closure_clears_upper_and_lower_lashes_through_blink() -> None:
    driver = _opposing_lids()
    strokes: dict[str, Any] = {
        "lash.upper": {
            "on": "upper",
            "points": [[0.0, 0.0, -0.0005, 0.0015], [0.5, 0.0, -0.0025, 0.002], [1.0, 0.0, -0.0005, 0.0015]],
        },
        "tuft.upper": {
            "on": "lash.upper",
            "points": [[0.5, 0.0, 0.0, 0.0], [0.65, 0.003, -0.003, 0.0005]],
            "width": [0.004, 0.0],
        },
        "lash.lower": {
            "on": "lower",
            "points": [[0.0, 0.0, 0.0005, 0.002], [0.5, 0.0, 0.002, 0.0035], [1.0, 0.0, 0.0005, 0.002]],
        },
        "tuft.lower": {
            "on": "lash.lower",
            "points": [[0.5, 0.0, 0.0, 0.0], [0.65, 0.003, 0.003, 0.001]],
            "width": [0.004, 0.0],
        },
    }
    # Verify independent strips WOULD cross at blink without joint clearance.
    upper_only, _ = layer_strip(driver, strokes={"lash.upper": strokes["lash.upper"]})
    lower_only, _ = layer_strip(driver, strokes={"lash.lower": strokes["lash.lower"]})
    assert (
        len(
            native.intersecting_faces(
                in_state(upper_only, "blink").point["position"],
                packing.triangles(upper_only),
                in_state(lower_only, "blink").point["position"],
                packing.triangles(lower_only),
                touch=0.0,
            )["crossing"]
        )
        > 0
    )

    # Joint multi-strip authoring clears all upper/lower bands and child tufts across rest and blink weights.
    cards, report = layer_strip(driver, strokes=strokes)
    assert report["self_folds"] == {}
    assert report["warnings"] == []
    assert report["clearance_m"]["lash.lower"] > 0.0
    tris = packing.triangles(cards)
    for weight in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        posed_cards = mixed(cards, {"blink": weight})
        posed_skin = mixed(driver, {"blink": weight})
        assert len(native.intersecting_faces(posed_cards.point["position"], tris, touch=0.0)["crossing"]) == 0, weight
        assert (
            len(
                native.intersecting_faces(
                    posed_cards.point["position"],
                    tris,
                    posed_skin.point["position"],
                    packing.triangles(driver),
                    touch=0.0,
                )["crossing"]
            )
            == 0
        ), weight


def test_3d_jcurl_and_ccurl_child_tuft_preserves_out_of_plane_curl() -> None:
    driver = _opposing_lids()
    lash: dict[str, Any] = {
        "on": "upper",
        "points": [[0.0, 0.0, 0.0005, 0.002], [0.5, 0.0, 0.002, 0.003], [1.0, 0.0, 0.0005, 0.002]],
    }
    curls = {
        "jcurl": [
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0005, -0.0005, 0.003],
            [0.5, 0.001, 0.0025, 0.005],
            [0.5, 0.0015, 0.006, 0.0035],
        ],
        "ccurl": [
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0004, -0.001, 0.0035],
            [0.5, 0.0008, 0.002, 0.0055],
            [0.5, 0.0012, 0.0065, 0.002],
        ],
    }
    lash_only, _ = layer_strip(driver, strokes={"lash": lash})
    lash_top_y = float(lash_only.point["position"][:, 1].max())
    for name, pts in curls.items():
        tuft: dict[str, Any] = {"on": "lash", "points": pts, "width": [0.003, 0.002, 0.001, 0.0]}
        cards, report = layer_strip(driver, strokes={"lash": lash, name: tuft})
        assert report["self_folds"] == {}, name
        assert report["warnings"] == [], name
        # Tip rises along the requested 3D J/C-curl rather than being pushed downward.
        expected_tip_y = lash_top_y + pts[-1][2]
        assert float(cards.point["position"][:, 1].max()) == pytest.approx(expected_tip_y, abs=5e-4), name
        tris = packing.triangles(cards)
        for state in (None, "blink"):
            posed = in_state(cards, state)
            assert len(native.intersecting_faces(posed.point["position"], tris, touch=0.0)["crossing"]) == 0, (
                name,
                state,
            )


def _rolled_eye_head() -> Geometry:
    n_up, n_lo = 22, 16
    angles = np.r_[np.linspace(np.pi, 0.0, n_up + 1), np.linspace(0.0, -np.pi, n_lo + 1)[1:-1]]
    n = len(angles)
    points: list[list[float]] = []
    quads: list[list[int]] = []
    corners: dict[str, int] = {}
    rings = [1.0, 1.075, 1.175, 1.35, 1.6]
    for side, sign in (("L", 1), ("R", -1)):
        start = len(points)
        corners[f"eye.{side}.inner"] = start
        corners[f"eye.{side}.outer"] = start + n_up
        for r_i, scale in enumerate(rings):
            for a in angles:
                x = 0.0145 * scale * np.cos(a)
                y = 0.0035 * scale * np.sin(a)
                z = -0.3 * x - 8.0 * x**2 - (0.0018 if r_i == 0 else 0.0)
                points.append([sign * (0.035 + x), y, z])
        for r_i in range(len(rings) - 1):
            base = start + r_i * n
            for i in range(n):
                a0, a1 = base + i, base + (i + 1) % n
                quads.append([a0, a1, a1 + n, a0 + n][::sign])
    marked: Geometry = mesh.set_landmarks(Geometry.polygons(points, quads, 4), points=corners)[0]
    return marked


def test_laid_eyeliner_with_lash_avoids_spikes_and_crossings() -> None:
    rigged = face.eye_rig(_rolled_eye_head())[0]["face"]
    assert isinstance(rigged, Geometry)
    # Author laid eyeliner AFTER overhanging lash.upper: eyeliner must remain skin-hugging with zero spikes.
    eyeliner_spec: dict[str, Any] = {
        "on": "eye.L.upper",
        "laid": True,
        "points": [[0.0, 0.0, 0.0015, 0.0], [0.5, 0.0, 0.0022, 0.0], [1.0, 0.0, 0.0015, 0.0]],
        "width": 0.0008,
    }
    strokes: dict[str, Any] = {
        "lash.upper": {
            "on": "eye.L.upper",
            "points": [[0.0, 0.0, 0.0005, 0.002], [0.5, 0.0, 0.002, 0.003], [1.0, 0.0, 0.0005, 0.002]],
        },
        "eyeliner": eyeliner_spec,
    }
    solo_el, _ = layer_strip(rigged, strokes={"eyeliner": eyeliner_spec})
    cards, report = layer_strip(rigged, strokes=strokes)
    assert report["clearance_m"]["eyeliner"] == 0.0
    assert report["self_folds"] == {}
    assert report["warnings"] == []
    tris = packing.triangles(cards)
    el_faces = np.flatnonzero(cards.face["region/eyeliner"])
    sizes = cards.face["size"]
    offsets = np.r_[0, np.cumsum(sizes[:-1])]
    el_verts = np.unique(np.concatenate([cards.corner["point"][offsets[f] : offsets[f] + sizes[f]] for f in el_faces]))
    skin_tris = packing.triangles(rigged)
    for state in (None, "eye.blink.L", "eye.smile.L", "eye.wink.L"):
        posed_cards = in_state(cards, state)
        posed_skin = in_state(rigged, state)
        assert len(native.intersecting_faces(posed_cards.point["position"], tris, touch=0.0)["crossing"]) == 0, state
        # Every eyeliner vertex matches solo skin-laid geometry and stays within 1 mm of the eyelid skin surface.
        el_pts = posed_cards.point["position"][el_verts].astype(float)
        solo_pts = in_state(solo_el, state).point["position"].astype(float)
        np.testing.assert_allclose(el_pts, solo_pts, atol=1e-6)
        at = posed_skin.point["position"].astype(float)
        surf = Surface(at, skin_tris, {}, np.zeros_like(at))
        standoff = np.linalg.norm(surf.nearest(el_pts).read(at) - el_pts, axis=1)
        assert float(standoff.max()) < 0.001, (state, float(standoff.max()))


def test_joint_clearance_coactive_ignores_unrelated_morphs_and_flush_seams() -> None:
    # 1. co_active pair with an unrelated mouth morph must never leak clearance onto mouth.aa.
    driver = _opposing_lids()
    extra_pts = np.array(
        [[0.0, -0.05, 0.05], [0.02, -0.05, 0.05], [0.02, -0.04, 0.05], [0.0, -0.04, 0.05]], dtype=np.float32
    )
    n0 = len(driver.point["position"])
    pos2 = np.r_[driver.point["position"], extra_pts]
    fv2 = np.r_[driver.corner["point"], [n0, n0 + 1, n0 + 2, n0 + 3]]
    fs2 = np.r_[driver.face["size"], [4]]
    blink2 = np.r_[driver.point["morph/blink"], np.zeros((4, 3), dtype=np.float32)]
    mouth_aa = np.zeros_like(pos2)
    mouth_aa[n0:, 1] = -0.005
    driver_m = Geometry.polygons(pos2, fv2, fs2).replace(
        whole=dict(driver.whole),
        point={"morph/blink": blink2, "morph/mouth.aa": mouth_aa},
    )
    cards_m, _ = layer_strip(
        driver_m,
        strokes={
            "lash.upper": {
                "on": "upper",
                "points": [[0.0, 0.0, -0.0005, 0.0015], [0.5, 0.0, -0.0025, 0.002], [1.0, 0.0, -0.0005, 0.0015]],
            },
            "lash.lower": {
                "on": "lower",
                "points": [[0.0, 0.0, 0.0005, 0.002], [0.5, 0.0, 0.002, 0.0035], [1.0, 0.0, 0.0005, 0.002]],
            },
        },
        co_active=[("blink", "mouth.aa")],
    )
    assert "morph/mouth.aa" not in cards_m.point

    # 2. Edge-adjacent ribbons and flush lift_m=0.0 child tufts must not receive false lifts from edge contact.
    xs = np.linspace(0.02, 0.05, 13)
    ys = np.linspace(0.004, 0.016, 5)
    pts = np.array([[x, y, 0.06] for y in ys for x in xs])
    at = np.arange(len(pts)).reshape(5, 13)
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 4)
    marks = {
        f"upper.{i:02}": {
            "face": min(i, 11),
            "triangle": 0,
            "barycentric": [1.0, 0.0, 0.0] if i < 12 else [0.0, 1.0, 0.0],
        }
        for i in range(13)
    }
    flat = Geometry.polygons(pts, quads.reshape(-1), 4).replace(whole={"landmarks": marks})
    cards_adj, rep_adj = layer_strip(
        flat,
        strokes={
            "left": {"on": "upper", "points": [[0.0, 0.0, 0.002, 0.001], [0.5, 0.0, 0.002, 0.001]]},
            "right": {"on": "upper", "points": [[0.5, 0.0, 0.002, 0.001], [1.0, 0.0, 0.002, 0.001]]},
        },
    )
    assert rep_adj["clearance_m"]["right"] == pytest.approx(rep_adj["clearance_m"]["left"], abs=1e-6)
    assert (
        len(native.intersecting_faces(cards_adj.point["position"], packing.triangles(cards_adj), touch=0.0)["crossing"])
        == 0
    )

    cards_fl, rep_fl = layer_strip(
        flat,
        strokes={
            "lash": {"on": "upper", "points": [[0.0, 0.0, 0.002, 0.001], [1.0, 0.0, 0.002, 0.001]]},
            "tuft": {
                "on": "lash",
                "lift_m": 0.0,
                "points": [[0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.004, 0.001]],
                "width": [0.003, 0.0],
            },
        },
    )
    assert rep_fl["clearance_m"]["tuft"] == 0.0
    assert (
        len(native.intersecting_faces(cards_fl.point["position"], packing.triangles(cards_fl), touch=0.0)["crossing"])
        == 0
    )


def _connected_piece_count(g: Geometry) -> int:
    tris = packing.triangles(g)
    if not len(tris):
        return 0
    labels = np.arange(len(g.point["position"]))
    while True:
        updated = labels.copy()
        np.minimum.at(updated, tris, labels[tris].min(axis=1, keepdims=True))
        if np.array_equal(updated, labels):
            break
        labels = updated
    return len(np.unique(labels[tris[:, 0]]))


def test_hanging_blade_clearance_smooths_steep_skin_steps_and_clears_rolled_rim_chords() -> None:
    # 1. Localized sharp 0.65 mm skin step right under a hanging blade and child tuft:
    # Lipschitz smoothing + fold guard must clear the step without creating shear folds.
    wall = _wall(41)
    pts = wall.point["position"].astype(float)
    step_bump = np.where((pts[:, 0] > 0.022) & (pts[:, 0] < 0.029) & (pts[:, 1] < 0.008), 0.00065, 0.0)
    stepped = wall.replace(point={"position": np.c_[pts[:, 0], pts[:, 1], step_bump].astype(np.float32)})
    strokes: dict[str, Any] = {
        "lash": {
            "on": "rim.L",
            "points": [[0.0, 0.0, 0.0005, 0.0002], [0.5, 0.0, 0.004, 0.0002], [1.0, 0.0, 0.0005, 0.0002]],
            "depth": [0.0006, 0.0012, 0.0006],
        },
        "tuft": {
            "on": "lash",
            "points": [[0.45, 0.0, 0.0, 0.0], [0.5, 0.0, 0.004, 0.0003]],
            "width": [0.003, 0.0],
        },
    }
    cards, report = layer_strip(stepped, strokes=strokes, lift_m=0.00015, co_active=[])
    assert report["self_folds"] == {}
    assert report["warnings"] == []
    assert not mesh.intersecting_pairs({"cards": cards, "skin": stepped}, self_check=True)["pairs"]

    # 2. Narrow rolled crest passing strictly between coarse blade ray samples so blade chords cut the ridge:
    # batched triangle-vs-skin refinement must lift the blade clear of the rolled crest.
    dense = _wall(161)
    dpts = dense.point["position"].astype(float)
    crest = 0.0012 * np.exp(-(((dpts[:, 0] - 0.0253) / 0.00035) ** 2)) * np.exp(-(((dpts[:, 1] - 0.003) / 0.002) ** 2))
    rolled = dense.replace(point={"position": np.c_[dpts[:, 0], dpts[:, 1], crest].astype(np.float32)})
    wide_blade: dict[str, Any] = {
        "lash": {
            "on": "rim.L",
            "points": [[0.0, 0.0, 0.001, 0.0002], [0.5, 0.0, 0.006, 0.0002], [1.0, 0.0, 0.001, 0.0002]],
        }
    }
    cards_r, report_r = layer_strip(rolled, strokes=wide_blade, lift_m=0.0001, spacing_m=0.0025)
    assert report_r["self_folds"] == {}
    assert not mesh.intersecting_pairs({"cards": cards_r, "skin": rolled}, self_check=True)["pairs"]


def test_hanging_blade_compressed_tail_pose_avoids_spline_loopback() -> None:
    # Verify spline() directly: compressing the final chord under rest knots must not flip tangents or overshoot.
    rest_pts = np.array([[0.0, 0.0, 0.0], [0.010, 0.002, 0.001], [0.020, 0.003, 0.002], [0.030, 0.001, 0.001]])
    k = knots(rest_pts)
    compressed = np.array([[0.0, 0.0, 0.0], [0.012, 0.001, 0.001], [0.024, 0.0015, 0.002], [0.0244, 0.00155, 0.002]])
    sampled = spline(compressed, k, np.linspace(0.0, 1.0, 129))
    assert float(sampled[:, 0].max()) <= float(compressed[-1, 0]) + 1e-9
    assert np.all(np.diff(sampled[:, 0]) >= -1e-9)

    # Full hanging blade whose outer wing compresses strongly during blink closure.
    driver = _opposing_lids()
    lash: dict[str, Any] = {
        "lash": {
            "on": "upper",
            "points": [
                [0.0, 0.0, 0.0005, 0.001],
                [0.4, 0.0, 0.0025, 0.0025],
                [0.8, 0.002, 0.003, 0.003],
                [1.0, 0.010, 0.0035, 0.0025],
            ],
            "poses": {
                "blink": [
                    [0.0, 0.0, -0.0003, 0.0015],
                    [0.4, 0.0, -0.0015, 0.0025],
                    [0.8, 0.001, -0.0018, 0.0025],
                    [1.0, 0.0014, -0.0017, 0.0024],
                ],
            },
        }
    }
    cards, report = layer_strip(driver, strokes=lash)
    assert report["self_folds"] == {}
    assert report["warnings"] == []
    tris = packing.triangles(cards)
    for state in (None, "blink"):
        posed = in_state(cards, state)
        assert len(native.intersecting_faces(posed.point["position"], tris, touch=0.0)["crossing"]) == 0, state


def test_default_coactive_clears_protocol_compounds_including_mouth_and_blink_arc() -> None:
    wall = _wall(41)
    at = wall.point["position"].astype(float)
    # Bump on grid row y=0.010 so the rim at y=0 stays stationary while skin directly under the lash moves forward.
    band = np.isclose(at[:, 1:2], 0.01)
    # 1. Pure quadratic blink arc: each alone stays <= 1.0 mm (clear of the 1.2 mm lash),
    # while half-blink (0.5*blink + 1.0*blink_arc) pushes skin to 1.5 mm, covering an unguarded lash.
    blink = band * [0.0, 0.0, 0.0010]
    blink_arc = band * [0.0, 0.0, 0.0010]
    lash: dict[str, Any] = {
        "lash": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.01, 0.0012], [0.9, 0.0, 0.01, 0.0012]],
            "width": 0.002,
        }
    }
    blink_driver = wall.replace(
        point={
            "morph/lift": None,
            "morph/turn.L": None,
            "morph/turn.R": None,
            "morph/eye.blink.L": blink.astype(np.float32),
            "morph/eye.blink_arc.L": blink_arc.astype(np.float32),
        }
    )
    blink_cards, blink_rep = layer_strip(
        blink_driver,
        strokes=lash,
        lift_m=0.0002,
        arcs=[["eye.blink.L", "eye.blink_arc.L"]],
    )
    assert blink_rep["self_folds"] == {}
    skin_tris = packing.triangles(blink_driver)
    card_tris = packing.triangles(blink_cards)
    for w in (0.25, 0.5, 0.75, 0.9, 1.0):
        weights = {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w)}
        assert covered(blink_cards, blink_driver, weights) == 0, w
        assert (
            len(
                native.intersecting_faces(
                    mixed(blink_cards, weights).point["position"],
                    card_tris,
                    mixed(blink_driver, weights).point["position"],
                    skin_tris,
                    touch=0.0,
                )["crossing"]
            )
            == 0
        ), w
    # Residual arc lift must be attributed to eye.blink_arc.L without bloating full blink (w=1, arc=0).
    assert float(mixed(blink_cards, {"eye.blink.L": 1.0}).point["position"][:, 2].max()) == pytest.approx(
        0.0012, abs=1e-5
    )
    assert (
        float(mixed(blink_cards, {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0}).point["position"][:, 2].max()) >= 0.00168
    )
    blink_opt_out, _ = layer_strip(blink_driver, strokes=lash, lift_m=0.0002, co_active=[])
    assert covered(blink_opt_out, blink_driver, {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0}) > 0

    # 2. Protocol compounds with fractional weights: happy (smile=1, mouth.open_smile=1, brow.up=0.5)
    # and relaxed (blink=0.5, blink_arc=1.0, brow.up=0.2).
    smile = band * [0.0, 0.0, 0.0008]
    mouth_open_smile = band * [0.0, 0.0, 0.0008]
    brow_up = band * [0.0, 0.0, 0.0010]
    compound_driver = blink_driver.replace(
        point={
            "morph/eye.smile.L": smile.astype(np.float32),
            "morph/mouth.open_smile": mouth_open_smile.astype(np.float32),
            "morph/brow.up.L": brow_up.astype(np.float32),
        }
    )
    happy = {"eye.smile.L": 1.0, "mouth.open_smile": 1.0, "brow.up.L": 0.5}
    relaxed = {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, "brow.up.L": 0.2}
    cards, report = layer_strip(
        compound_driver,
        strokes=lash,
        lift_m=0.0002,
        co_active=[happy, relaxed],
        arcs=[["eye.blink.L", "eye.blink_arc.L"]],
    )
    assert report["self_folds"] == {}
    ctris = packing.triangles(cards)
    for mix in (happy, relaxed):
        assert covered(cards, compound_driver, mix) == 0, mix
        assert (
            len(
                native.intersecting_faces(
                    mixed(cards, mix).point["position"],
                    ctris,
                    mixed(compound_driver, mix).point["position"],
                    skin_tris,
                    touch=0.0,
                )["crossing"]
            )
            == 0
        ), mix
    opt_out, _ = layer_strip(compound_driver, strokes=lash, lift_m=0.0002, co_active=[])
    assert covered(opt_out, compound_driver, happy) > 0
    assert covered(opt_out, compound_driver, relaxed) > 0


def test_laid_strip_on_curved_temple_stays_single_welded_piece_without_self_crossings() -> None:
    # Build a smooth cylindrical brow/temple patch wrapping past 85 deg so facing.z drops below 0.3 (front=False).
    n_theta, n_y = 49, 17
    thetas = np.linspace(0.05, np.radians(88.0), n_theta)
    ys = np.linspace(0.015, 0.045, n_y)
    radius = 0.065
    pts = np.array([[radius * np.sin(t), y, radius * np.cos(t)] for y in ys for t in thetas], dtype=np.float64)
    at = np.arange(len(pts)).reshape(n_y, n_theta)
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 4)
    # Curve `brow.L` follows the mid-height row around the curved temple into near-profile orientation.
    mid_row = n_y // 2
    marks = {}
    for i in range(4, n_theta - 4, 2):
        face_idx = mid_row * (n_theta - 1) + min(i, n_theta - 2)
        marks[f"brow.L.{i:02}"] = {"face": face_idx, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]}
    driver = Geometry.polygons(pts.astype(np.float32), quads.reshape(-1), 4).replace(whole={"landmarks": marks})
    brow_spec: dict[str, Any] = {
        "brow": {
            "on": "brow.L",
            "laid": True,
            "points": [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.002, 0.0], [1.0, 0.0, -0.001, 0.0]],
            "width": [0.0008, 0.0022, 0.0018, 0.0],
        }
    }
    strip, report = layer_strip(driver, strokes=brow_spec, lift_m=0.0002, spacing_m=0.0015)
    assert report["self_folds"] == {}
    assert report["warnings"] == []
    assert _connected_piece_count(strip) == 1
    assert len(native.intersecting_faces(strip.point["position"], packing.triangles(strip), touch=0.0)["crossing"]) == 0
    assert report["landed"]["brow"] > 0.95


def test_clip_values_guards_nonconvex_sign_alternation_and_grazing_curved_triangles() -> None:
    # 1. Direct unit test: alternating sign pattern [+, -, +, -, +] on a 5-gon (4 crossings, 7 raw kept > size + 1)
    # and [+, -, +, -] on a 4-gon (bowtie) must zero count rather than overflow or emit bowtie fans, while valid
    # convex rows in the same batch remain intact.
    pent = np.array(
        [[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]],
        dtype=np.float64,
    )
    tri_pad = np.array(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=np.float64,
    )
    batch = np.concatenate([pent, tri_pad], axis=0)
    counts = np.array([5, 3], dtype=np.intp)
    vals = np.array([[1.0, -1.0, 1.0, -1.0, 1.0], [1.0, 1.0, -1.0, 0.0, 0.0]], dtype=np.float64)
    clipped, out_counts = _clip_values(batch, counts, vals)
    assert clipped.shape[1] == 6
    assert out_counts.tolist() == [0, 4]
    piece, fan = _fanned(clipped, out_counts)
    assert piece.tolist() == [1, 1]
    assert fan.shape == (2, 3, 3)

    quad = np.array(
        [[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
        dtype=np.float64,
    )
    q_clipped, q_counts = _clip_values(quad, np.array([4], dtype=np.intp), np.array([[1.0, -1.0, 1.0, -1.0]]))
    assert q_counts.tolist() == [0]
    q_piece, _ = _fanned(q_clipped, q_counts)
    assert len(q_piece) == 0

    # 2. End-to-end curved laid=True strip with a steeply grazing folded triangle spanning the curved band:
    # must not raise IndexError and must emit zero self-crossings.
    n_theta, n_y = 33, 13
    thetas = np.linspace(0.05, np.radians(88.0), n_theta)
    ys = np.linspace(0.015, 0.045, n_y)
    radius = 0.065
    pts = np.array([[radius * np.sin(t), y, radius * np.cos(t)] for y in ys for t in thetas], dtype=np.float64)
    at = np.arange(len(pts)).reshape(n_y, n_theta)
    tris = np.concatenate(
        [
            np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:]], axis=-1).reshape(-1, 3),
            np.stack([at[:-1, :-1], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 3),
        ],
        axis=0,
    )
    # Add a deep grazing/straddling fin triangle cutting across multiple curved rows near the profile edge.
    t_mid = np.radians(65.0)
    fin_base = len(pts)
    fin_pts = np.array(
        [
            [radius * np.sin(t_mid - 0.12), 0.024, radius * np.cos(t_mid - 0.12) - 0.002],
            [radius * np.sin(t_mid + 0.12), 0.036, radius * np.cos(t_mid + 0.12) - 0.002],
            [0.45 * radius * np.sin(t_mid), 0.030, 0.45 * radius * np.cos(t_mid)],
        ],
        dtype=np.float64,
    )
    pts = np.vstack([pts, fin_pts])
    tris = np.vstack([tris, np.array([[fin_base, fin_base + 1, fin_base + 2]], dtype=tris.dtype)])
    mid_row = n_y // 2
    marks = {}
    for i in range(3, n_theta - 3, 2):
        face_idx = mid_row * (n_theta - 1) + min(i, n_theta - 2)
        marks[f"brow.L.{i:02}"] = {"face": face_idx, "triangle": 0, "barycentric": [1.0, 0.0, 0.0]}
    driver = Geometry.polygons(pts.astype(np.float32), tris.reshape(-1), 3).replace(whole={"landmarks": marks})
    brow_spec: dict[str, Any] = {
        "brow": {
            "on": "brow.L",
            "laid": True,
            "points": [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.002, 0.0], [1.0, 0.0, -0.001, 0.0]],
            "width": [0.0012, 0.0024, 0.0018, 0.0],
        }
    }
    strip, report = layer_strip(driver, strokes=brow_spec, lift_m=0.0002, spacing_m=0.002)
    assert report["self_folds"] == {}
    assert len(native.intersecting_faces(strip.point["position"], packing.triangles(strip), touch=0.0)["crossing"]) == 0


def test_overlapping_compound_mixes_avoid_cumulative_overlift_on_narrow_crest() -> None:
    # A narrow ridge at (x=0.025625, y=0.005) sits strictly between coarse ray samples (rows at 0.0250/0.0275,
    # midpoint at 0.02625) so rays miss it and triangle-vs-skin refinement in `_resolve_mixes` must clear both
    # the 3-term compound (`happy`) and its overlapping sub-pair `(eye.smile.L, mouth.open_smile)` without
    # stacking redundant lifts from a stale batch.
    dense = _wall(161)
    dpts = dense.point["position"].astype(float)
    crest = np.exp(-(((dpts[:, 0] - 0.025625) / 0.00035) ** 2)) * np.exp(-(((dpts[:, 1] - 0.005) / 0.0015) ** 2))
    smile = np.c_[np.zeros_like(crest), np.zeros_like(crest), 0.00075 * crest]
    open_smile = np.c_[np.zeros_like(crest), np.zeros_like(crest), 0.00075 * crest]
    brow_up = np.c_[np.zeros_like(crest), np.zeros_like(crest), 0.00040 * crest]
    driver = dense.replace(
        point={
            "morph/lift": None,
            "morph/turn.L": None,
            "morph/turn.R": None,
            "morph/eye.smile.L": smile.astype(np.float32),
            "morph/mouth.open_smile": open_smile.astype(np.float32),
            "morph/brow.up.L": brow_up.astype(np.float32),
        }
    )
    lash: dict[str, Any] = {
        "lash": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.005, 0.0010], [0.9, 0.0, 0.005, 0.0010]],
            "width": 0.002,
        }
    }
    happy = {"eye.smile.L": 1.0, "mouth.open_smile": 1.0, "brow.up.L": 0.5}
    pair = {"eye.smile.L": 1.0, "mouth.open_smile": 1.0}
    cards, report = layer_strip(
        driver,
        strokes=lash,
        lift_m=0.0001,
        spacing_m=0.0025,
        co_active=[pair, happy],
    )
    assert report["self_folds"] == {}
    ctris, stris = packing.triangles(cards), packing.triangles(driver)
    for mix in (pair, happy):
        assert (
            len(
                native.intersecting_faces(
                    mixed(cards, mix).point["position"],
                    ctris,
                    mixed(driver, mix).point["position"],
                    stris,
                    touch=0.0,
                )["crossing"]
            )
            == 0
        ), mix
    # In `happy`, skin crest peaks at 0.75 + 0.75 + 0.5*0.40 = 1.70 mm, so required clearance is 1.80 mm.
    # A stale batch double-lifts to ~2.40 mm; sequential live-grid refinement stays right at 1.80 mm.
    happy_z_max = float(mixed(cards, happy).point["position"][:, 2].max())
    assert happy_z_max == pytest.approx(0.0018, abs=2e-5)


def _undirected_edge_counts(part: Geometry) -> dict[tuple[int, int], int]:
    tris = packing.triangles(part)
    counts: dict[tuple[int, int], int] = {}
    for tri in tris:
        for i in range(3):
            u, v = int(tri[i]), int(tri[(i + 1) % 3])
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _connected_components(part: Geometry) -> int:
    tris = packing.triangles(part)
    parent = list(range(len(part.point["position"])))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    used: set[int] = set()
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        used.update((ia, ib, ic))
        ra, rb, rc = find(ia), find(ib), find(ic)
        parent[rb] = ra
        parent[rc] = ra
    return len({find(v) for v in used})


def test_closed_depth_strip_auto_caps_and_pinches_zero_ends_without_crossings() -> None:
    rigged, _ = face.eye_rig(face_mask())
    driver = rigged["face"]
    assert isinstance(driver, Geometry)

    twisted_pts = [
        [0.0, -0.0005, 0.0002, 0.0006],
        [0.3, 0.0, 0.0016, 0.0025],
        [0.7, 0.0010, 0.0022, 0.0015],
        [1.0, 0.0022, -0.0005, 0.0028],
    ]
    ribbon_pts = [
        [0.0, 0.0, 0.003, 0.001],
        [0.5, 0.0, 0.005, 0.002],
        [1.0, 0.0, 0.003, 0.001],
    ]

    # 1. Finite closed ends on both filling lash and ribbon strokes auto-cap into watertight manifolds.
    finite_strokes: dict[str, Any] = {
        "lash": {"on": "eye.L.upper", "points": twisted_pts, "depth": [0.0002, 0.0004, 0.0005, 0.0002]},
        "brow": {
            "on": "eye.L.upper",
            "points": ribbon_pts,
            "width": [0.001, 0.0022, 0.001],
            "depth": [0.0002, 0.00045, 0.0002],
        },
    }
    finite, finite_report = layer_strip(driver, strokes=finite_strokes, mirror=True, spacing_m=0.0007)
    assert finite_report["self_folds"] == {}
    assert finite_report["warnings"] == []
    assert mesh.boundary_loops(finite) == []
    assert all(count == 2 for count in _undirected_edge_counts(finite).values())
    assert np.all(np.isfinite(finite.corner["normal"]))
    np.testing.assert_allclose(np.linalg.norm(finite.corner["normal"], axis=1), 1.0, atol=1e-5)

    tris = packing.triangles(finite)
    for state in (None, "eye.blink.L", "eye.angry.L", "eye.smile.L", "eye.look_down.L"):
        posed = in_state(finite, state)
        assert len(native.intersecting_faces(posed.point["position"], tris, touch=0.0)["crossing"]) == 0, state
        assert mesh.boundary_loops(posed) == [], state

    # 2. Zero-depth endpoints (both ends and single end) pinch cleanly with 0 self-folds and 0 crossings.
    zero_strokes: dict[str, Any] = {
        "lash": {"on": "eye.L.upper", "points": twisted_pts, "depth": [0.0, 0.0004, 0.0005, 0.0]},
        "brow": {
            "on": "eye.L.upper",
            "points": ribbon_pts,
            "width": [0.001, 0.0022, 0.001],
            "depth": [0.0, 0.0005, 0.0002],
            "normals": "geometry",
        },
    }
    pinched, pinched_report = layer_strip(driver, strokes=zero_strokes, mirror=True, spacing_m=0.0007)
    assert pinched_report["self_folds"] == {}
    assert pinched_report["warnings"] == []
    assert mesh.boundary_loops(pinched) == []
    assert all(count == 2 for count in _undirected_edge_counts(pinched).values())
    pinched_tris = packing.triangles(pinched)
    for state in (None, "eye.blink.L", "eye.angry.L", "eye.smile.L", "eye.look_down.L"):
        posed = in_state(pinched, state)
        assert len(native.intersecting_faces(posed.point["position"], pinched_tris, touch=0.0)["crossing"]) == 0, state


def test_laid_strip_bevel_crowns_curved_brow_without_inversions() -> None:
    n_theta, n_y = 33, 13
    thetas = np.linspace(0.05, np.radians(88.0), n_theta)
    ys = np.linspace(0.015, 0.045, n_y)
    radius = 0.065
    pts = np.array([[radius * np.sin(t), y, radius * np.cos(t)] for y in ys for t in thetas], dtype=np.float64)
    at = np.arange(len(pts)).reshape(n_y, n_theta)
    tris = np.concatenate(
        [
            np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:]], axis=-1).reshape(-1, 3),
            np.stack([at[:-1, :-1], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 3),
        ],
        axis=0,
    )
    mid_row = n_y // 2
    marks = {
        f"brow.L.{i:02}": {
            "face": mid_row * (n_theta - 1) + min(i, n_theta - 2),
            "triangle": 0,
            "barycentric": [1, 0, 0],
        }
        for i in range(3, n_theta - 3, 2)
    }
    driver = Geometry.polygons(pts.astype(np.float32), tris.reshape(-1), 3).replace(whole={"landmarks": marks})

    base_spec: dict[str, Any] = {
        "on": "brow.L",
        "laid": True,
        "points": [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.002, 0.0], [1.0, 0.0, -0.001, 0.0]],
        "width": [0.0012, 0.0024, 0.0018, 0.0008],
        "depth": 0.0004,
    }
    flat_strip, _ = layer_strip(driver, strokes={"brow": {**base_spec, "depth": 0.0}}, lift_m=0.0002, spacing_m=0.002)
    unbeveled, _ = layer_strip(driver, strokes={"brow": {**base_spec, "bevel": 0.0}}, lift_m=0.0002, spacing_m=0.002)
    crowned, report = layer_strip(driver, strokes={"brow": {**base_spec, "bevel": 0.8}}, lift_m=0.0002, spacing_m=0.002)
    assert report["self_folds"] == {}
    assert report["stroke_crossings"] == {}
    assert report["warnings"] == []
    assert _connected_components(crowned) == 1
    assert len(mesh.boundary_loops(crowned)) == 1
    # bevel=0 stays on the unsplit fast path with identical topology to depth=0.
    assert len(unbeveled.point["position"]) == len(flat_strip.point["position"])
    assert len(packing.triangles(unbeveled)) == len(packing.triangles(flat_strip))

    c_tris = packing.triangles(crowned)
    c_pos = crowned.point["position"].astype(np.float64)
    assert len(native.intersecting_faces(crowned.point["position"], c_tris, touch=0.0)["crossing"]) == 0
    # Zero inverted triangles relative to the unraised cylinder outward radial normals.
    tri_mid = c_pos[c_tris].mean(axis=1)
    radial_n = np.c_[tri_mid[:, 0], np.zeros(len(tri_mid)), tri_mid[:, 2]]
    n_crown = np.cross(c_pos[c_tris[:, 1]] - c_pos[c_tris[:, 0]], c_pos[c_tris[:, 2]] - c_pos[c_tris[:, 0]])
    assert bool(((radial_n * n_crown).sum(axis=1) > 0.0).all())
    # No triangle straddles the crown ridge at v = 0.5.
    v_per_pt = np.zeros(len(c_pos), dtype=np.float64)
    v_per_pt[crowned.corner["point"]] = crowned.corner["uv"][:, 1]
    tri_v = v_per_pt[c_tris]
    assert int(((tri_v.min(axis=1) < 0.5 - 1e-4) & (tri_v.max(axis=1) > 0.5 + 1e-4)).sum()) == 0

    # Radial height above the cylinder strictly peaks at transverse center (v ~ 0.5) over edges (v ~ 0 or 1).
    radial_height = np.hypot(c_pos[:, 0], c_pos[:, 2]) - radius
    center_h = float(radial_height[np.abs(2.0 * v_per_pt - 1.0) < 0.2].mean())
    edge_h = float(radial_height[np.abs(2.0 * v_per_pt - 1.0) > 0.85].mean())
    assert center_h > edge_h + 0.0002

    # Beveled hanging ribbon (bevel=0.8 and bevel=1.0) is watertight, zero-crossing, and thicker at center.
    for bevel_val in (0.8, 1.0):
        rib, rib_rep = layer_strip(
            driver,
            strokes={
                "brow": {
                    "on": "brow.L",
                    "points": [[0.0, 0.0, 0.0, 0.001], [0.5, 0.0, 0.002, 0.001], [1.0, 0.0, -0.001, 0.001]],
                    "width": 0.003,
                    "depth": 0.0005,
                    "bevel": bevel_val,
                }
            },
            lift_m=0.0002,
            spacing_m=0.002,
        )
        assert rib_rep["self_folds"] == {}
        assert mesh.boundary_loops(rib) == []
        assert len(native.intersecting_faces(rib.point["position"], packing.triangles(rib), touch=0.0)["crossing"]) == 0

    for bad_bevel in (-0.1, 1.1, True):
        with pytest.raises(TypeError if isinstance(bad_bevel, bool) else ValueError, match="bevel"):
            layer_strip(driver, strokes={"brow": {**base_spec, "bevel": bad_bevel}})


def test_grown_child_tuft_with_depth_clears_parent_across_poses() -> None:
    rigged, _ = face.eye_rig(face_mask())
    driver = rigged["face"]
    assert isinstance(driver, Geometry)

    strokes: dict[str, Any] = {
        "lash": {
            "on": "eye.L.upper",
            "points": [
                [0.0, 0.0, 0.0, 0.0004],
                [0.25, 0.0, 0.0012, 0.0018],
                [0.5, 0.0, 0.0018, 0.0022],
                [0.75, 0.0008, 0.0014, 0.0018],
                [1.0, 0.0015, 0.0002, 0.0006],
            ],
            "depth": [0.0002, 0.0005, 0.0008, 0.0005, 0.0002],
            "rear_share": 0.5,
        },
        "tuft.scalar": {
            "on": "lash",
            "points": [[0.65, 0.0, 0.0, 0.0], [0.65, 0.0008, 0.0012, 0.0006], [0.65, 0.0018, 0.0022, 0.0004]],
            "width": [0.0015, 0.0007, 0.0],
            "depth": 0.0003,
            "under": 0.0,
        },
        "tuft.sharp": {
            "on": "lash",
            "points": [[0.92, 0.0, 0.0, 0.0], [0.92, 0.0015, -0.0006, -0.0006], [0.92, 0.0028, -0.0002, -0.0015]],
            "width": [0.0012, 0.0005, 0.0],
            "depth": [0.00025, 0.0001, 0.0],
            "under": 0.0,
        },
        "tuft.rear": {
            "on": "lash",
            "points": [[0.45, 0.0, 0.0, 0.0], [0.45, 0.0002, 0.0015, 0.0006], [0.45, 0.0005, 0.0025, 0.0002]],
            "width": [0.0014, 0.0006, 0.0],
            "depth": 0.0003,
            "rear_share": 0.5,
            "bevel": 0.8,
            "under": 0.0,
        },
    }
    cards, report = layer_strip(driver, strokes=strokes, spacing_m=0.0007)
    assert report["self_folds"] == {}
    assert report["warnings"] == []
    assert mesh.boundary_loops(cards) == []

    # Scalar depth on a pointed tuft pinches cleanly to a single tip point (zero thickness at u=1).
    tuft_mask = cards.face["region/tuft"]
    tuft_corners = cards.corner["uv"].reshape(-1, 3, 2)[tuft_mask]
    tuft_pts = cards.corner["point"].reshape(-1, 3)[tuft_mask]
    tip_pt_ids = set(tuft_pts[tuft_corners[:, :, 0] > 1.0 - 1e-5].tolist())
    # Three child tufts, each pinching cleanly to 1 tip vertex.
    assert len(tip_pt_ids) == 3

    tris = packing.triangles(cards)
    for weights in (
        {},
        {"eye.blink.L": 1.0},
        {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0},
        {"eye.smile.L": 1.0},
        {"eye.angry.L": 1.0},
        {"eye.sad.L": 1.0},
    ):
        posed = mixed(cards, weights) if weights else cards
        assert len(native.intersecting_faces(posed.point["position"], tris, touch=0.0)["crossing"]) == 0, weights


def test_closed_depth_strip_consecutive_and_interior_zero_depth_rows_stay_manifold() -> None:
    rigged, _ = face.eye_rig(face_mask())
    driver = rigged["face"]
    assert isinstance(driver, Geometry)

    lash_pts = [
        [0.0, 0.0, 0.0005, 0.001],
        [0.33, 0.0, 0.0015, 0.002],
        [0.67, 0.0, 0.0015, 0.002],
        [1.0, 0.0, 0.0005, 0.001],
    ]
    profiles = {
        "consecutive_start": [0.0, 0.0, 0.0006, 0.0006],
        "consecutive_end": [0.0006, 0.0006, 0.0, 0.0],
        "interior_waist": [0.0006, 0.0, 0.0006],
        "consecutive_interior": [0.0006, 0.0, 0.0, 0.0006],
    }
    for label, depth_profile in profiles.items():
        card, report = layer_strip(
            driver,
            strokes={"lash": {"on": "eye.L.upper", "points": lash_pts, "depth": depth_profile}},
            mirror=True,
            spacing_m=0.0012,
        )
        assert report["self_folds"] == {}, label
        assert report["warnings"] == [], label
        assert mesh.boundary_loops(card) == [], label
        tris = packing.triangles(card)
        sorted_keys = {tuple(sorted(int(v) for v in tri)) for tri in tris}
        assert len(sorted_keys) == len(tris), (label, "duplicate opposite-winding triangles")
        edge_counts = _undirected_edge_counts(card)
        assert all(count == 2 for count in edge_counts.values()), (label, "non-manifold edges")
        for state in (None, "eye.blink.L", "eye.smile.L", "eye.look_down.L"):
            posed = in_state(card, state)
            assert len(native.intersecting_faces(posed.point["position"], tris, touch=0.0)["crossing"]) == 0, (
                label,
                state,
            )


def _dihedral_angles_deg(part: Geometry) -> NDArray[np.float64]:
    tris = packing.triangles(part)
    pos = part.point["position"].astype(np.float64)
    normals = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    unit_n = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 1e-15)
    edges: dict[tuple[int, int], list[int]] = {}
    for fi, tri in enumerate(tris):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            edges.setdefault((a, b) if a < b else (b, a), []).append(fi)
    angles = [
        float(np.degrees(np.arccos(float(np.clip(np.dot(unit_n[fs[0]], unit_n[fs[1]]), -1.0, 1.0)))))
        for fs in edges.values()
        if len(fs) == 2
    ]
    return np.asarray(angles, dtype=np.float64)


def test_default_coactive_clears_eye_gaze_partial_blink_vertical_mixes() -> None:
    wall = _wall(41)
    at = wall.point["position"].astype(float)
    band = np.isclose(at[:, 1:2], 0.01)
    base_wall = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    lash: dict[str, Any] = {
        "lash": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.01, 0.0014], [0.9, 0.0, 0.01, 0.0014]],
            "width": 0.002,
        }
    }

    # 1. With blink_arc present: singles and pure (blink, blink_arc) arc stay clear of the 1.4 mm lash,
    # while eye_gaze partial-blink + vertical-gaze mixes push skin past 1.4 mm.
    gaze_driver = base_wall.replace(
        point={
            "morph/eye.blink.L": (band * [0.0, 0.0, 0.0005]).astype(np.float32),
            "morph/eye.blink_arc.L": (band * [0.0, 0.0, 0.0007]).astype(np.float32),
            "morph/eye.look_up.L": (band * [0.0, 0.0, 0.0010]).astype(np.float32),
            "morph/eye.look_down.L": (band * [0.0, 0.0, 0.0010]).astype(np.float32),
        }
    )
    gaze_mixes = [
        {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w), look: 1.0 - w * w * (3.0 - 2.0 * w)}
        for look in ("eye.look_up.L", "eye.look_down.L")
        for w in (0.5, 0.25, 0.75)
    ]
    cards, report = layer_strip(
        gaze_driver,
        strokes=lash,
        lift_m=0.0002,
        co_active=gaze_mixes,
        arcs=[["eye.blink.L", "eye.blink_arc.L"]],
    )
    assert report["self_folds"] == {}
    assert report["stroke_crossings"] == {}
    ctris, stris = packing.triangles(cards), packing.triangles(gaze_driver)
    for look in ("eye.look_up.L", "eye.look_down.L"):
        for w in (0.25, 0.5, 0.75):
            mix = {
                "eye.blink.L": w,
                "eye.blink_arc.L": 4.0 * w * (1.0 - w),
                look: 1.0 - w * w * (3.0 - 2.0 * w),
            }
            assert covered(cards, gaze_driver, mix) == 0, mix
            assert (
                len(
                    native.intersecting_faces(
                        mixed(cards, mix).point["position"],
                        ctris,
                        mixed(gaze_driver, mix).point["position"],
                        stris,
                        touch=0.0,
                    )["crossing"]
                )
                == 0
            ), mix
    opt_out, _ = layer_strip(gaze_driver, strokes=lash, lift_m=0.0002, co_active=[])
    assert covered(opt_out, gaze_driver, {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, "eye.look_up.L": 0.5}) > 0

    # 2. Without blink_arc (unsided blink + look_up/look_down): omits blink_arc cleanly and still clears.
    no_arc_lash: dict[str, Any] = {
        "lash": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.01, 0.00136], [0.9, 0.0, 0.01, 0.00136]],
            "width": 0.002,
        }
    }
    no_arc_driver = base_wall.replace(
        point={
            "morph/eye.blink": (band * [0.0, 0.0, 0.0013]).astype(np.float32),
            "morph/eye.look_up": (band * [0.0, 0.0, 0.0013]).astype(np.float32),
            "morph/eye.look_down": (band * [0.0, 0.0, 0.0013]).astype(np.float32),
        }
    )
    no_arc_mixes = [
        {"eye.blink": w, look: 1.0 - w * w * (3.0 - 2.0 * w)}
        for look in ("eye.look_up", "eye.look_down")
        for w in (0.5, 0.25, 0.75)
    ]
    no_arc_cards, no_arc_rep = layer_strip(no_arc_driver, strokes=no_arc_lash, lift_m=0.00004, co_active=no_arc_mixes)
    assert no_arc_rep["self_folds"] == {}
    assert "morph/eye.blink_arc" not in no_arc_cards.point
    for look in ("eye.look_up", "eye.look_down"):
        for w in (0.25, 0.5, 0.75):
            mix = {"eye.blink": w, look: 1.0 - w * w * (3.0 - 2.0 * w)}
            assert covered(no_arc_cards, no_arc_driver, mix) == 0, mix
    no_arc_opt_out, _ = layer_strip(no_arc_driver, strokes=no_arc_lash, lift_m=0.00004, co_active=[])
    assert covered(no_arc_opt_out, no_arc_driver, {"eye.blink": 0.25, "eye.look_up": 0.84375}) > 0

    # 3. Inter-stroke joint clearance: `base` tilts forward at t=0.9, staying behind `over` (z=2.4 mm) at rest,
    # singles, and pure blink arc, then piercing `over` at Look Up + partial blink; co_active=None clears all.
    rim = at[:, 1:2] < 1e-6
    rim_driver = base_wall.replace(
        point={
            "morph/eye.blink.L": (rim * [0.0, 0.0, 1e-5]).astype(np.float32),
            "morph/eye.blink_arc.L": (rim * [0.0, 0.0, 1e-5]).astype(np.float32),
            "morph/eye.look_up.L": (rim * [0.0, 0.0, 1e-5]).astype(np.float32),
        }
    )
    pair_strokes: dict[str, Any] = {
        "base": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {
                "eye.blink.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0018]],
                "eye.blink_arc.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0017]],
                "eye.look_up.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0020]],
            },
        },
        "over": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]],
            "width": 0.002,
            "poses": {
                "eye.blink.L": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]],
                "eye.blink_arc.L": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]],
                "eye.look_up.L": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]],
            },
        },
    }
    cleared_pair, pair_rep = layer_strip(
        rim_driver,
        strokes=pair_strokes,
        lift_m=0.0001,
        co_active=[m for m in gaze_mixes if "eye.look_up.L" in m],
        arcs=[["eye.blink.L", "eye.blink_arc.L"]],
    )
    assert pair_rep["self_folds"] == {}
    assert pair_rep["stroke_crossings"] == {}
    assert pair_rep["warnings"] == []
    ptris = packing.triangles(cleared_pair)
    for w in (0.25, 0.5, 0.75):
        mix = {
            "eye.blink.L": w,
            "eye.blink_arc.L": 4.0 * w * (1.0 - w),
            "eye.look_up.L": 1.0 - w * w * (3.0 - 2.0 * w),
        }
        posed = mixed(cleared_pair, mix)
        assert len(native.intersecting_faces(posed.point["position"], ptris, touch=0.0)["crossing"]) == 0
    unpaired, _ = layer_strip(rim_driver, strokes=pair_strokes, lift_m=0.0001, co_active=[])
    half_look = {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, "eye.look_up.L": 0.5}
    posed_unpaired = mixed(unpaired, half_look)
    unpaired_tris = packing.triangles(unpaired)
    assert len(native.intersecting_faces(posed_unpaired.point["position"], unpaired_tris, touch=0.0)["crossing"]) > 0


def test_laid_bevel_crown_splits_eliminate_ridge_straddling_and_keep_dihedrals_smooth() -> None:
    driver = _wall(41)
    # Tapered laid brow with strong bevel on a slanted grid so skin triangles cross the brow ridge diagonally.
    brow_spec: dict[str, Any] = {
        "points": [[0.006, 0.014], [0.024, 0.022], [0.044, 0.016]],
        "width": [0.0, 0.0020, 0.0018, 0.0],
        "depth": [0.0, 0.00048, 0.00042, 0.0],
        "bevel": 0.87,
    }
    crowned, report = layer_strip(driver, strokes={"brow": brow_spec}, lift_m=0.00014, spacing_m=0.00075)
    assert report["self_folds"] == {}
    assert report["stroke_crossings"] == {}
    assert report["warnings"] == []
    assert _connected_components(crowned) == 1
    assert len(mesh.boundary_loops(crowned)) == 1
    edge_counts = _undirected_edge_counts(crowned)
    assert all(count <= 2 for count in edge_counts.values())
    np.testing.assert_allclose(crowned.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)
    uv = crowned.corner["uv"]
    assert float(uv.min()) >= -1e-6
    assert float(uv.max()) <= 1.0 + 1e-6

    tris = packing.triangles(crowned)
    v_pt = np.zeros(len(crowned.point["position"]), dtype=np.float64)
    v_pt[crowned.corner["point"]] = uv[:, 1]
    tri_v = v_pt[tris]
    assert int(((tri_v.min(axis=1) < 0.5 - 1e-4) & (tri_v.max(axis=1) > 0.5 + 1e-4)).sum()) == 0
    for state in (None, "lift", "turn.L"):
        posed = in_state(crowned, state)
        assert len(native.intersecting_faces(posed.point["position"], tris, touch=0.0)["crossing"]) == 0, state

    angles = _dihedral_angles_deg(crowned)
    assert float(np.percentile(angles, 50)) < 1.0
    assert float(np.percentile(angles, 90)) < 22.0
    assert float(angles.max()) < 40.0

    # Grazing non-convex curved triangle with bevel>0 completes cleanly without IndexError or crossings.
    n_theta, n_y = 33, 13
    thetas = np.linspace(0.05, np.radians(88.0), n_theta)
    ys = np.linspace(0.015, 0.045, n_y)
    radius = 0.065
    pts = np.array([[radius * np.sin(t), y, radius * np.cos(t)] for y in ys for t in thetas], dtype=np.float64)
    at = np.arange(len(pts)).reshape(n_y, n_theta)
    c_tris = np.concatenate(
        [
            np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:]], axis=-1).reshape(-1, 3),
            np.stack([at[:-1, :-1], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 3),
        ],
        axis=0,
    )
    t_mid = np.radians(65.0)
    fin_base = len(pts)
    fin_pts = np.array(
        [
            [radius * np.sin(t_mid - 0.12), 0.024, radius * np.cos(t_mid - 0.12) - 0.002],
            [radius * np.sin(t_mid + 0.12), 0.036, radius * np.cos(t_mid + 0.12) - 0.002],
            [0.45 * radius * np.sin(t_mid), 0.030, 0.45 * radius * np.cos(t_mid)],
        ],
        dtype=np.float64,
    )
    pts = np.vstack([pts, fin_pts])
    c_tris = np.vstack([c_tris, np.array([[fin_base, fin_base + 1, fin_base + 2]], dtype=c_tris.dtype)])
    mid_row = n_y // 2
    marks = {
        f"brow.L.{i:02}": {
            "face": mid_row * (n_theta - 1) + min(i, n_theta - 2),
            "triangle": 0,
            "barycentric": [1, 0, 0],
        }
        for i in range(3, n_theta - 3, 2)
    }
    curved = Geometry.polygons(pts.astype(np.float32), c_tris.reshape(-1), 3).replace(whole={"landmarks": marks})
    curved_strip, curved_rep = layer_strip(
        curved,
        strokes={
            "brow": {
                "on": "brow.L",
                "laid": True,
                "points": [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.002, 0.0], [1.0, 0.0, -0.001, 0.0]],
                "width": [0.0012, 0.0024, 0.0018, 0.0],
                "depth": [0.0, 0.0004, 0.0003, 0.0],
                "bevel": 0.85,
                "normals": "geometry",
            }
        },
        lift_m=0.0002,
        spacing_m=0.002,
    )
    assert curved_rep["self_folds"] == {}
    assert curved_rep["stroke_crossings"] == {}
    curved_tris = packing.triangles(curved_strip)
    assert len(native.intersecting_faces(curved_strip.point["position"], curved_tris, touch=0.0)["crossing"]) == 0


def test_layer_strip_reports_residual_inter_stroke_crossings_and_clean_builds_stay_empty() -> None:
    driver = _wall()
    still = driver.replace(point={name: None for name in driver.point if name.startswith("morph/")})
    # Two ribbons stacked at the same y where `ramp` slopes steeply through `over`, exceeding bounded clearance rounds.
    crossing_strokes: dict[str, Any] = {
        "over": {"on": "rim.L", "points": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]], "width": 0.001},
        "ramp": {"on": "rim.L", "points": [[0.2, 0, 0.01, -0.003], [0.8, 0, 0.01, 0.003]], "width": 0.001},
    }
    _, bad_report = layer_strip(still, strokes=crossing_strokes)
    assert bad_report["self_folds"] == {}
    assert "over:ramp" in bad_report["stroke_crossings"]
    assert bad_report["stroke_crossings"]["over:ramp"]["rest"] > 0
    assert any("'over' and 'ramp'" in warning and "rest" in warning for warning in bad_report.get("warnings", ()))

    # A pose-only residual crossing (clear at rest, exceeding bounded clearance rounds in `lift`) is reported.
    posed_crossing: dict[str, Any] = {
        "over": {
            "on": "rim.L",
            "points": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]],
            "width": 0.0014,
            "poses": {"lift": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]]},
        },
        "ramp": {
            "on": "rim.L",
            "points": [[0.2, 0, 0.025, 0.0003], [0.55, 0, 0.025, 0.0003], [0.8, 0, 0.025, 0.003]],
            "width": 0.001,
            "poses": {"lift": [[0.2, 0, 0.0102, 0.0003], [0.55, 0, 0.0102, 0.0003], [0.8, 0, 0.0102, 0.003]]},
        },
    }
    _, posed_report = layer_strip(driver, strokes=posed_crossing, co_active=[])
    assert "over:ramp" in posed_report["stroke_crossings"]
    assert "rest" not in posed_report["stroke_crossings"]["over:ramp"]
    assert posed_report["stroke_crossings"]["over:ramp"]["lift"] > 0
    assert any("'over' and 'ramp'" in warning and "lift" in warning for warning in posed_report.get("warnings", ()))

    # A co-active mix-only residual crossing (clear at rest and singles) is reported by mix name.
    mix_driver = still.replace(
        point={
            "morph/a": np.zeros_like(still.point["position"]),
            "morph/b": np.zeros_like(still.point["position"]),
        }
    )
    mix_crossing: dict[str, Any] = {
        "over": {
            "on": "rim.L",
            "points": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]],
            "width": 0.0014,
            "poses": {
                "a": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]],
                "b": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]],
            },
        },
        "ramp": {
            "on": "rim.L",
            "points": [[0.2, 0, 0.025, 0.0003], [0.55, 0, 0.025, 0.0003], [0.8, 0, 0.025, 0.003]],
            "width": 0.001,
            "poses": {
                "a": [[0.2, 0, 0.0176, 0.0003], [0.55, 0, 0.0176, 0.0003], [0.8, 0, 0.0176, 0.003]],
                "b": [[0.2, 0, 0.0176, 0.0003], [0.55, 0, 0.0176, 0.0003], [0.8, 0, 0.0176, 0.003]],
            },
        },
    }
    _, mix_report = layer_strip(mix_driver, strokes=mix_crossing, co_active=[("a", "b")])
    assert "over:ramp" in mix_report["stroke_crossings"]
    assert "rest" not in mix_report["stroke_crossings"]["over:ramp"]
    assert "a+b" in mix_report["stroke_crossings"]["over:ramp"]
    assert mix_report["stroke_crossings"]["over:ramp"]["a+b"] > 0
    assert any("'over' and 'ramp'" in warning and "a+b" in warning for warning in mix_report.get("warnings", ()))

    # Clean separated ribbons and parent-child flush tufts report empty stroke_crossings and zero warnings.
    clean_strokes: dict[str, Any] = {
        "lash": {"on": "rim.L", "points": [[0.1, 0, 0.002, 0.001], [0.9, 0, 0.002, 0.001]]},
        "tuft": {
            "on": "lash",
            "lift_m": 0.0,
            "points": [[0.5, 0, 0, 0], [0.5, 0, 0.004, 0.001]],
            "width": [0.003, 0.0],
        },
        "brow": {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.002},
    }
    _, clean_report = layer_strip(still, strokes=clean_strokes, mirror=True)
    assert clean_report["self_folds"] == {}
    assert clean_report["stroke_crossings"] == {}
    assert clean_report["warnings"] == []


def _cylinder_grid(nx: int, ny: int, radius: float = 0.055) -> Geometry:
    xs = np.linspace(-0.05, 0.05, nx)
    ys = np.linspace(-0.03, 0.03, ny)
    pts = np.array([[radius * np.sin(x / radius), y, radius * np.cos(x / radius)] for y in ys for x in xs])
    grid = np.arange(len(pts)).reshape(ny, nx)
    tris = np.concatenate(
        [
            np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:]], axis=-1).reshape(-1, 3),
            np.stack([grid[:-1, :-1], grid[1:, 1:], grid[1:, :-1]], axis=-1).reshape(-1, 3),
        ],
        axis=0,
    )
    return Geometry.polygons(pts.astype(np.float32), tris.reshape(-1), 3)


def test_laid_bevel_curved_row_apex_and_rapid_width_oscillation_stay_manifold() -> None:
    s_stroke: dict[str, Any] = {
        "points": [[-0.035, -0.01], [-0.01, 0.015], [0.01, -0.015], [0.035, 0.01]],
        "width": [0.0, 0.015, 0.001, 0.015, 0.0],
        "depth": [0.0, 0.0008, 0.0002, 0.0008, 0.0],
        "bevel": 0.95,
    }
    for nx, ny in ((7, 5), (21, 13)):
        driver = _cylinder_grid(nx, ny)
        part, report = layer_strip(driver, strokes={"s": s_stroke}, lift_m=0.0002, spacing_m=0.005)
        assert report["self_folds"] == {}, (nx, ny)
        assert report["stroke_crossings"] == {}, (nx, ny)
        assert report["warnings"] == [], (nx, ny)
        assert len(mesh.boundary_loops(part)) == 1, (nx, ny)
        assert all(count <= 2 for count in _undirected_edge_counts(part).values()), (nx, ny)
        tris = packing.triangles(part)
        assert len(native.intersecting_faces(part.point["position"], tris, touch=0.0)["crossing"]) == 0, (nx, ny)
        v_pt = np.zeros(len(part.point["position"]), dtype=np.float64)
        v_pt[part.corner["point"]] = part.corner["uv"][:, 1]
        tri_v = v_pt[tris]
        assert int(((tri_v.min(axis=1) < 0.5 - 1e-4) & (tri_v.max(axis=1) > 0.5 + 1e-4)).sum()) == 0, (nx, ny)


def test_asymmetric_nonconvex_crown_split_preserves_both_halves_without_holes() -> None:
    # A twisted band cell produces sign pattern [0, -0.5, +0.5, -0.5] around a 4-gon at cut_x = 0.0,
    # overflowing the 2-crossing convex bound on only one side; triangle-fanning must preserve exact total area.
    band = Band(
        line=np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        across=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        out=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    )
    evaluator = _BandEval(band, np.array([0.5, 0.5]))
    tri_pts = np.array([[[-1.0, -0.5, 0.0], [1.0, -0.5, 0.0], [0.0, 2.0, 0.0]]])
    bary_mat = np.vstack([tri_pts[0, :, 0], tri_pts[0, :, 1], [1.0, 1.0, 1.0]])
    quad_xy = ((0.0, 0.0), (-0.5, 0.0), (-0.5, 1.0), (0.5, 1.0))
    w_quad = np.array([[np.linalg.solve(bary_mat, np.array([x, y, 1.0])) for x, y in quad_xy]])
    bucket = _PolyBucket(
        w_quad,
        np.array([4], dtype=np.intp),
        np.array([0], dtype=np.intp),
        np.array([0], dtype=np.intp),
        tri_pts,
        np.array([tri_pts[0, :, 1]]),
        np.array([1.0 - tri_pts[0, :, 1]]),
    )
    _, _, l_over = evaluator.clip_cut(bucket, -1.0, 0.0)
    _, _, r_over = evaluator.clip_cut(bucket, 1.0, 0.0)
    assert bool(l_over[0]) != bool(r_over[0])

    def bucket_area(b: _PolyBucket) -> float:
        if not len(b.pieces):
            return 0.0
        idx, fan = _fanned(b.pieces, b.count)
        pts = np.einsum("nvk,nkc->nvc", fan, b.cor[idx])
        return float(0.5 * np.linalg.norm(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1).sum())

    orig_area = bucket_area(bucket)
    left_parts, right_bucket = _split_bucket_at(bucket, evaluator, 0.0)
    left_area = sum(bucket_area(part) for part in left_parts)
    right_area = bucket_area(right_bucket)
    assert left_area > 0.1
    assert right_area > 0.1
    assert left_area + right_area == pytest.approx(orig_area, abs=1e-12)

    fan, _, _, cor_f, _, _ = _split_crown_bands(bucket, evaluator)
    pts_f = np.einsum("nvk,nkc->nvc", fan, cor_f)
    total_area = float(
        0.5 * np.linalg.norm(np.cross(pts_f[:, 1] - pts_f[:, 0], pts_f[:, 2] - pts_f[:, 0]), axis=1).sum()
    )
    assert total_area == pytest.approx(orig_area, abs=1e-12)


def test_stroke_crossings_bystander_stroke_does_not_hide_pair_mix_crossing() -> None:
    wall = _wall(31)
    still = wall.replace(point={name: None for name in wall.point if name.startswith("morph/")})
    zeros = np.zeros_like(still.point["position"])
    driver = still.replace(
        point={
            "morph/eye.blink.L": zeros,
            "morph/eye.blink_arc.L": zeros,
            "morph/eye.look_up.L": zeros,
        }
    )
    two_strokes: dict[str, Any] = {
        "over": {
            "on": "rim.L",
            "points": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]],
            "width": 0.001,
            "poses": {
                "eye.blink.L": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]],
                "eye.look_up.L": [[0.2, 0, 0.01, 0.003], [0.8, 0, 0.01, 0.003]],
            },
        },
        "ramp": {
            "on": "rim.L",
            "points": [[0.2, 0, 0.025, 0.0003], [0.55, 0, 0.025, 0.0003], [0.8, 0, 0.025, 0.003]],
            "width": 0.001,
            "poses": {
                "eye.blink.L": [[0.2, 0, 0.0115, 0.0003], [0.55, 0, 0.0115, 0.0003], [0.8, 0, 0.0115, 0.003]],
                "eye.look_up.L": [[0.2, 0, 0.0115, 0.0003], [0.55, 0, 0.0115, 0.0003], [0.8, 0, 0.0115, 0.003]],
            },
        },
    }
    three_strokes: dict[str, Any] = {
        **two_strokes,
        "bystander": {
            "on": "rim.L",
            "points": [[0.2, 0, 0.036, 0.002], [0.8, 0, 0.036, 0.002]],
            "width": 0.001,
            "poses": {"eye.blink_arc.L": [[0.2, 0, 0.038, 0.002], [0.8, 0, 0.038, 0.002]]},
        },
    }
    gaze_co = [
        {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w), "eye.look_up.L": 1.0 - w * w * (3.0 - 2.0 * w)}
        for w in (0.5, 0.25, 0.75)
    ]
    _, rep_two = layer_strip(driver, strokes=two_strokes, co_active=gaze_co, arcs=[["eye.blink.L", "eye.blink_arc.L"]])
    _, rep_three = layer_strip(
        driver, strokes=three_strokes, co_active=gaze_co, arcs=[["eye.blink.L", "eye.blink_arc.L"]]
    )
    mix_key = "eye.blink.L@0.25+eye.look_up.L@0.84375"
    assert rep_two["stroke_crossings"]["over:ramp"][mix_key] > 0
    assert rep_three["stroke_crossings"] == rep_two["stroke_crossings"]
    assert any("'over' and 'ramp'" in w and mix_key in w for w in rep_three.get("warnings", ()))


def test_laid_bevel_pinched_and_tight_bend_have_zero_f32_degenerate_slivers() -> None:
    xs = np.linspace(-0.05, 0.05, 35)
    ys = np.linspace(-0.03, 0.03, 21)
    flat_pts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float32)
    grid = np.arange(len(flat_pts)).reshape(21, 35)
    flat_tris = np.concatenate(
        [
            np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:]], axis=-1).reshape(-1, 3),
            np.stack([grid[:-1, :-1], grid[1:, 1:], grid[1:, :-1]], axis=-1).reshape(-1, 3),
        ],
        axis=0,
    )
    flat_driver = Geometry.polygons(flat_pts, flat_tris.reshape(-1), 3)
    pinched_spec: dict[str, Any] = {
        "points": [[-0.03, 0.0], [0.0, 0.005], [0.03, 0.0]],
        "width": [0.0, 0.003, 0.0],
        "depth": 0.0005,
        "bevel": 1.0,
    }
    cyl_driver = _cylinder_grid(35, 21)
    bend_spec: dict[str, Any] = {
        "points": [[-0.025, -0.015], [-0.01, 0.012], [0.0, 0.015], [0.01, 0.012], [0.025, -0.015]],
        "width": [0.001, 0.008, 0.009, 0.008, 0.001],
        "depth": [0.0, 0.0006, 0.0007, 0.0006, 0.0],
        "bevel": 0.9,
    }
    for label, driver, spec, radial in (
        ("pinched_flat", flat_driver, pinched_spec, False),
        ("tight_bend_cyl", cyl_driver, bend_spec, True),
    ):
        part, report = layer_strip(driver, strokes={"s": spec}, lift_m=0.0002, spacing_m=0.0012)
        assert report["self_folds"] == {}, label
        assert len(mesh.boundary_loops(part)) == 1, label
        assert all(count <= 2 for count in _undirected_edge_counts(part).values()), label
        tris = packing.triangles(part)
        pos32 = part.point["position"].astype(np.float32)
        n32 = np.cross(pos32[tris[:, 1]] - pos32[tris[:, 0]], pos32[tris[:, 2]] - pos32[tris[:, 0]])
        assert bool(((n32 * n32).sum(axis=1) > 0.0).all()), label
        pos64 = pos32.astype(np.float64)
        n64 = np.cross(pos64[tris[:, 1]] - pos64[tris[:, 0]], pos64[tris[:, 2]] - pos64[tris[:, 0]])
        if radial:
            mid = pos64[tris].mean(axis=1)
            ref = np.c_[mid[:, 0], np.zeros(len(mid)), mid[:, 2]]
        else:
            ref = np.broadcast_to([0.0, 0.0, 1.0], n64.shape)
        assert bool(((n64 * ref).sum(axis=1) > 0.0).all()), label


def test_laid_bevel_microscopic_slivers_never_open_interior_pinholes() -> None:
    xs = np.linspace(-0.05, 0.05, 35)
    ys = np.linspace(-0.03, 0.03, 21)
    flat_pts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float32)
    grid = np.arange(len(flat_pts)).reshape(21, 35)
    flat_tris = np.concatenate(
        [
            np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:]], axis=-1).reshape(-1, 3),
            np.stack([grid[:-1, :-1], grid[1:, 1:], grid[1:, :-1]], axis=-1).reshape(-1, 3),
        ],
        axis=0,
    )
    flat_driver = Geometry.polygons(flat_pts, flat_tris.reshape(-1), 3)
    cases: tuple[tuple[str, dict[str, Any]], ...] = (
        (
            "neck_pinhole",
            {
                "points": [[-0.03, -0.002], [0.0, 0.001], [0.03, -0.002]],
                "width": [0.005, 0.0003, 0.005],
                "depth": 0.0005,
                "bevel": 0.9,
            },
        ),
        (
            "pinched_diagonal_pinhole",
            {
                "points": [[-0.03, 0.0], [0.03, 0.005]],
                "width": [0.0, 0.0085, 0.0],
                "depth": 0.0005,
                "bevel": 0.9,
            },
        ),
        (
            "pinched_steep_diagonal_pinhole",
            {
                "points": [[-0.03, 0.0], [0.03, 0.008]],
                "width": [0.0, 0.010, 0.0],
                "depth": 0.0005,
                "bevel": 0.9,
            },
        ),
        (
            "neck_ulp_sliver",
            {
                "points": [[-0.03, 0.005], [0.0, 0.008], [0.03, 0.005]],
                "width": [0.0085, 0.0003, 0.0085],
                "depth": 0.0005,
                "bevel": 0.9,
            },
        ),
        (
            "pinched_ulp_sliver",
            {
                "points": [[-0.03, 0.0], [0.03, 0.009]],
                "width": [0.0, 0.0105, 0.0],
                "depth": 0.0005,
                "bevel": 0.9,
            },
        ),
    )
    for label, spec in cases:
        part, report = layer_strip(flat_driver, strokes={"s": spec}, lift_m=0.0002, spacing_m=0.0012)
        assert report["self_folds"] == {}, label
        assert len(mesh.boundary_loops(part)) == 1, label
        assert all(count <= 2 for count in _undirected_edge_counts(part).values()), label
        tris = packing.triangles(part)
        tri_keys = {tuple(sorted((int(t[0]), int(t[1]), int(t[2])))) for t in tris}
        assert len(tri_keys) == len(tris), label
        pos32 = part.point["position"].astype(np.float32)
        n32 = np.cross(pos32[tris[:, 1]] - pos32[tris[:, 0]], pos32[tris[:, 2]] - pos32[tris[:, 0]])
        assert bool(((n32 * n32).sum(axis=1) > 0.0).all()), label
        assert len(native.intersecting_faces(pos32, tris, touch=0.0)["crossing"]) == 0, label


def test_collapse_f32_slivers_enforces_link_condition_and_preserves_boundary_loops() -> None:
    # 1. 7-triangle manifold mesh where collapsing micro-edge (0, 1) violates the link condition via shared vertex 5.
    pts_link = np.array(
        [
            [0.0, 0.0, 0.0],
            [4e-6, 0.0, 0.0],
            [2e-4, 0.0, 0.0],
            [1e-4, 1e-3, 0.0],
            [-1e-3, 0.0, 0.0],
            [0.0, -1e-3, 0.0],
            [1e-3, -1e-3, 0.0],
            [2e-6, -2e-4, 0.0],
        ],
        dtype=float,
    )
    tris_link = np.array([[0, 1, 2], [0, 2, 3], [0, 7, 1], [0, 5, 7], [7, 5, 1], [0, 4, 5], [1, 5, 6]], dtype=np.intp)
    nrm_link = np.tile([0.0, 0.0, 1.0], (len(pts_link), 1))
    f_link, t_link = _collapse_f32_slivers(
        np.arange(len(pts_link), dtype=np.intp), tris_link, (pts_link, nrm_link), pts_link, np.zeros(len(pts_link))
    )
    g_link = Geometry.polygons(pts_link[f_link].astype(np.float32), t_link.reshape(-1), 3)
    assert all(count <= 2 for count in _undirected_edge_counts(g_link).values())
    assert len({tuple(sorted((int(t[0]), int(t[1]), int(t[2])))) for t in t_link}) == len(t_link)

    # 2. 4-triangle 1-loop strip where interior micro-edge (0, 1) connects two boundary vertices;
    # collapsing (0, 1) would pinch the boundary into a degree-4 bowtie (loops: 1 -> 0).
    pts_pinch = np.array(
        [
            [0.0, 0.0, 0.0],
            [4e-6, 0.0, 0.0],
            [2e-4, 0.0, 0.0],
            [0.0, 1e-3, 0.0],
            [-1e-3, 5e-4, 0.0],
            [1e-3, -5e-4, 0.0],
        ],
        dtype=float,
    )
    tris_pinch = np.array([[0, 1, 2], [1, 0, 3], [0, 3, 4], [1, 2, 5]], dtype=np.intp)
    nrm_pinch = np.tile([0.0, 0.0, 1.0], (len(pts_pinch), 1))
    f_pinch, t_pinch = _collapse_f32_slivers(
        np.arange(len(pts_pinch), dtype=np.intp),
        tris_pinch,
        (pts_pinch, nrm_pinch),
        pts_pinch,
        np.zeros(len(pts_pinch)),
    )
    g_pinch = Geometry.polygons(pts_pinch[f_pinch].astype(np.float32), t_pinch.reshape(-1), 3)
    assert len(mesh.boundary_loops(g_pinch)) == 1
    assert all(count <= 2 for count in _undirected_edge_counts(g_pinch).values())

    # 3. Safe collapse between interior vertex 0 and boundary vertex 1 keeps boundary vertex 1 fixed.
    pts_bnd = np.array(
        [
            [0.0, 0.0, 0.0],
            [4e-6, 0.0, 0.0],
            [1e-3, 0.0, 0.0],
            [0.0, 1e-3, 0.0],
            [-1e-3, 0.0, 0.0],
            [0.0, -1e-3, 0.0],
        ],
        dtype=float,
    )
    tris_bnd = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1]], dtype=np.intp)
    nrm_bnd = np.tile([0.0, 0.0, 1.0], (len(pts_bnd), 1))
    f_bnd, t_bnd = _collapse_f32_slivers(
        np.arange(len(pts_bnd), dtype=np.intp),
        tris_bnd,
        (pts_bnd, nrm_bnd),
        pts_bnd,
        np.array([0.0, 0.1, 0.1, 0.1, 0.1, 0.1]),
    )
    assert 1 in f_bnd.tolist()
    assert 0 not in f_bnd.tolist()
    g_bnd = Geometry.polygons(pts_bnd[f_bnd].astype(np.float32), t_bnd.reshape(-1), 3)
    assert len(mesh.boundary_loops(g_bnd)) == 1
    assert all(count <= 2 for count in _undirected_edge_counts(g_bnd).values())


def test_joint_clearance_gaze_blink_mix_distributes_lift_without_single_receiver_amplification() -> None:
    # Later stroke `over` carries only `eye.look_up.L` (not `eye.blink.L` or `eye.blink_arc.L`).
    # Earlier stroke `base` stays behind `over` in singles and pure blink arc, then crosses `over` in gaze-blink mixes.
    wall = _wall(41)
    at = wall.point["position"].astype(float)
    rim = at[:, 1:2] < 1e-6
    base_wall = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    driver = base_wall.replace(
        point={
            "morph/eye.blink.L": np.zeros_like(at, dtype=np.float32),
            "morph/eye.blink_arc.L": np.zeros_like(at, dtype=np.float32),
            "morph/eye.look_up.L": (rim * [0.0, 0.0, 1e-5]).astype(np.float32),
        }
    )

    def _region_verts(part: Geometry, region: str) -> NDArray[np.intp]:
        faces = np.flatnonzero(part.face[f"region/{region}"])
        sizes = part.face["size"]
        offsets = np.r_[0, np.cumsum(sizes[:-1])]
        return np.unique(np.concatenate([part.corner["point"][offsets[f] : offsets[f] + sizes[f]] for f in faces]))

    # 1. Pure w=0.75 crossing (w=0.25 and w=0.5 are clear): minimum-norm lift splits across blink, blink_arc, look_up
    # in proportion (0.75, 0.75, 0.15625) instead of dividing the entire lift by 0.15625 (6.4x) onto pure look_up.
    w75_strokes: dict[str, Any] = {
        "base": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {
                "eye.blink.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.00232]],
                "eye.blink_arc.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.00150]],
                "eye.look_up.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.00144]],
            },
        },
        "over": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]],
            "width": 0.002,
            "poses": {"eye.look_up.L": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]]},
        },
    }
    # 2. Both w=0.5 and w=0.75 crossing: cumulative shift across mixes must stay bounded and match clearance_m.
    dual_strokes: dict[str, Any] = {
        "base": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {
                "eye.blink.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0021]],
                "eye.blink_arc.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.00175]],
                "eye.look_up.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.00135]],
            },
        },
        "over": w75_strokes["over"],
    }

    gaze_blink_mixes: list[Any] = [
        {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w), "eye.look_up.L": 1.0 - w * w * (3.0 - 2.0 * w)}
        for w in (0.5, 0.25, 0.75)
    ]
    gaze_blink_arcs = [["eye.blink.L", "eye.blink_arc.L"]]
    for label, strokes, max_look_up in (("w75_only", w75_strokes, 0.00004), ("dual_w50_w75", dual_strokes, 0.0001)):
        cards, report = layer_strip(
            driver, strokes=strokes, lift_m=0.0001, co_active=gaze_blink_mixes, arcs=gaze_blink_arcs
        )
        assert report["self_folds"] == {}, label
        assert report["stroke_crossings"] == {}, label
        assert report["warnings"] == [], label

        over_verts = _region_verts(cards, "over")
        look_shift = float(cards.point["morph/eye.look_up.L"][over_verts, 2].max()) - 1e-5
        blink_shift = float(cards.point["morph/eye.blink.L"][over_verts, 2].max())
        arc_shift = float(cards.point["morph/eye.blink_arc.L"][over_verts, 2].max())
        assert 0.0 < look_shift < max_look_up, (label, look_shift)
        assert blink_shift > 0.0, label
        assert arc_shift > 0.0, label
        if label == "w75_only":
            assert blink_shift == pytest.approx(arc_shift, rel=1e-4)
            assert blink_shift / look_shift == pytest.approx(0.75 / 0.15625, rel=0.05)

        ptris = packing.triangles(cards)
        rest_z = cards.point["position"][over_verts, 2].astype(float)
        actual_peak = max(look_shift, blink_shift, arc_shift)
        for state in (None, "eye.blink.L", "eye.blink_arc.L", "eye.look_up.L"):
            posed = in_state(cards, state)
            assert len(native.intersecting_faces(posed.point["position"], ptris, touch=0.0)["crossing"]) == 0, (
                label,
                state,
            )
        for w in (0.25, 0.5, 0.75):
            gaze_w = 1.0 - w * w * (3.0 - 2.0 * w)
            mix = {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w), "eye.look_up.L": gaze_w}
            posed = mixed(cards, mix)
            assert len(native.intersecting_faces(posed.point["position"], ptris, touch=0.0)["crossing"]) == 0, (
                label,
                w,
            )
            net_comb = float((posed.point["position"][over_verts, 2] - rest_z).max()) - gaze_w * 1e-5
            actual_peak = max(actual_peak, net_comb)
        assert report["clearance_m"]["over"] == pytest.approx(actual_peak, abs=2e-5), label

    # 3. Far-away bystander stroke with `eye.blink_arc.L` must not leak `eye.blink_arc.L` onto a non-arc pair.
    no_arc_strokes: dict[str, Any] = {
        "far": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.036, 0.002], [0.9, 0.0, 0.036, 0.002]],
            "width": 0.001,
            "poses": {"eye.blink_arc.L": [[0.1, 0.0, 0.037, 0.002], [0.9, 0.0, 0.037, 0.002]]},
        },
        "base": {
            "on": "rim.L",
            "points": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {
                "eye.blink.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0023]],
                "eye.look_up.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0023]],
            },
        },
        "over": w75_strokes["over"],
    }
    bystander_cards, bystander_rep = layer_strip(
        driver, strokes=no_arc_strokes, lift_m=0.0001, co_active=gaze_blink_mixes, arcs=gaze_blink_arcs
    )
    assert bystander_rep["stroke_crossings"] == {}
    over_b_verts = _region_verts(bystander_cards, "over")
    assert float(np.abs(bystander_cards.point["morph/eye.blink_arc.L"][over_b_verts]).max()) == 0.0
    assert float(bystander_cards.point["morph/eye.blink.L"][over_b_verts, 2].max()) > 0.0


def test_joint_clearance_reconverges_arc_and_later_mixes_after_mix_lift() -> None:
    # Earlier `base` sits behind `over` at rest/singles/arc@0.5, arches parallel ahead of `over` at arc@0.75,
    # arc@0.9, and mix@0.75, and crosses `over` at mix@0.5. Lifting `blink`/`blink_arc` on `over` during mix@0.5
    # must re-check later mixes and arc pairs so zero induced crossings remain.
    wall = _wall(41)
    at = wall.point["position"].astype(float)
    rim = at[:, 1:2] < 1e-6
    base_wall = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    driver = base_wall.replace(
        point={
            "morph/eye.blink.L": np.zeros_like(at, dtype=np.float32),
            "morph/eye.blink_arc.L": np.zeros_like(at, dtype=np.float32),
            "morph/eye.look_up.L": (rim * [0.0, 0.0, 1e-5]).astype(np.float32),
        }
    )
    over_spec: dict[str, Any] = {
        "on": "rim.L",
        "points": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]],
        "width": 0.002,
        "poses": {"eye.look_up.L": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]]},
    }
    cases: tuple[tuple[str, dict[str, Any]], ...] = (
        (
            "tip_crossing",
            {
                "base": {
                    "on": "rim.L",
                    "points": [[t, 0.0, 0.0103, 0.0010] for t in (0.1, 0.45, 0.78, 0.9)],
                    "width": 0.0024,
                    "poses": {
                        "eye.blink.L": [[t, 0.0, 0.0103, 0.00238] for t in (0.1, 0.45, 0.78, 0.9)],
                        "eye.blink_arc.L": [[t, 0.0, 0.0103, 0.00150] for t in (0.1, 0.45, 0.78, 0.9)],
                        "eye.look_up.L": [
                            [0.1, 0.0, 0.0103, 0.0010],
                            [0.45, 0.0, 0.0103, 0.0010],
                            [0.78, 0.0, 0.0103, 0.0010],
                            [0.9, 0.0, 0.0103, 0.00165],
                        ],
                    },
                },
                "over": over_spec,
            },
        ),
        (
            "wide_parallel_arc",
            {
                "base": {
                    "on": "rim.L",
                    "points": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.0010]],
                    "width": 0.0024,
                    "poses": {
                        "eye.blink.L": [[0.1, 0.0, 0.0103, 0.00238], [0.9, 0.0, 0.0103, 0.00238]],
                        "eye.blink_arc.L": [[0.1, 0.0, 0.0103, 0.00150], [0.9, 0.0, 0.0103, 0.00150]],
                        "eye.look_up.L": [[0.1, 0.0, 0.0103, 0.0010], [0.9, 0.0, 0.0103, 0.00165]],
                    },
                },
                "over": over_spec,
            },
        ),
    )
    gaze_blink_mixes: list[Any] = [
        {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w), "eye.look_up.L": 1.0 - w * w * (3.0 - 2.0 * w)}
        for w in (0.5, 0.25, 0.75)
    ]
    for label, strokes in cases:
        cards, report = layer_strip(
            driver,
            strokes=strokes,
            lift_m=0.0001,
            co_active=gaze_blink_mixes,
            arcs=[["eye.blink.L", "eye.blink_arc.L"]],
        )
        assert report["self_folds"] == {}, label
        assert report["stroke_crossings"] == {}, label
        assert report["warnings"] == [], label
        ptris = packing.triangles(cards)
        for weights in (
            {"eye.blink.L": 0.75, "eye.blink_arc.L": 0.75},
            {"eye.blink.L": 0.9, "eye.blink_arc.L": 0.36},
            {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, "eye.look_up.L": 0.5},
            {"eye.blink.L": 0.75, "eye.blink_arc.L": 0.75, "eye.look_up.L": 0.15625},
        ):
            posed = mixed(cards, weights)
            assert len(native.intersecting_faces(posed.point["position"], ptris, touch=0.0)["crossing"]) == 0, (
                label,
                weights,
            )


def test_joint_clearance_stalled_flatten_stays_local_with_unrelated_bump() -> None:
    # Unrelated localized clearance peaks at one end of `over` must never leak across the stroke
    # or inflate combined `clearance_m` when a disjoint parallel-ahead crossing stalls elsewhere.
    wall = _wall(41)
    at = wall.point["position"].astype(float)
    rim = at[:, 1:2] < 1e-6
    base_wall = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    driver = base_wall.replace(
        point={
            "morph/eye.blink.L": np.zeros_like(at, dtype=np.float32),
            "morph/eye.blink_arc.L": np.zeros_like(at, dtype=np.float32),
            "morph/eye.look_up.L": (rim * [0.0, 0.0, 1e-5]).astype(np.float32),
        }
    )
    over_spec: dict[str, Any] = {
        "on": "rim.L",
        "points": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]],
        "width": 0.002,
        "poses": {"eye.look_up.L": [[0.1, 0.0, 0.01, 0.0024], [0.9, 0.0, 0.01, 0.0024]]},
    }

    def _over_verts(part: Geometry) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        faces = np.flatnonzero(part.face["region/over"])
        sizes = part.face["size"]
        offs = np.r_[0, np.cumsum(sizes[:-1])]
        verts = np.unique(np.concatenate([part.corner["point"][offs[f] : offs[f] + sizes[f]] for f in faces]))
        xs = part.point["position"][verts, 0].astype(float)
        t_param = 0.1 + 0.8 * (xs - xs.min()) / (xs.max() - xs.min())
        return verts, t_param

    # 1. Inner-corner `bump` on eye.look_up.L (+1.23 mm) + disjoint `base` at t=0.35..0.90:
    # flattening the stalled wave on `base` must keep t=0.5..0.9 on eye.look_up.L below 0.15 mm.
    single_bump: dict[str, Any] = {
        "bump": {
            "on": "rim.L",
            "points": [[0.10, 0.0, 0.0103, 0.0010], [0.13, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {"eye.look_up.L": [[0.10, 0.0, 0.0103, 0.0036], [0.13, 0.0, 0.0103, 0.0022]]},
        },
        "base": {
            "on": "rim.L",
            "points": [[0.35, 0.0, 0.0103, 0.0010], [0.90, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {
                "eye.blink.L": [[0.35, 0.0, 0.0103, 0.00238], [0.90, 0.0, 0.0103, 0.00238]],
                "eye.blink_arc.L": [[0.35, 0.0, 0.0103, 0.00150], [0.90, 0.0, 0.0103, 0.00150]],
                "eye.look_up.L": [[0.35, 0.0, 0.0103, 0.0010], [0.90, 0.0, 0.0103, 0.00165]],
            },
        },
        "over": over_spec,
    }
    gaze_blink_mixes: list[Any] = [
        {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w), "eye.look_up.L": 1.0 - w * w * (3.0 - 2.0 * w)}
        for w in (0.5, 0.25, 0.75)
    ]
    gaze_blink_arcs = [["eye.blink.L", "eye.blink_arc.L"]]
    cards1, rep1 = layer_strip(
        driver, strokes=single_bump, lift_m=0.0001, co_active=gaze_blink_mixes, arcs=gaze_blink_arcs
    )
    assert rep1["self_folds"] == {}
    assert rep1["stroke_crossings"] == {}
    assert rep1["warnings"] == []
    ov1, t1 = _over_verts(cards1)
    assert float(cards1.point["morph/eye.look_up.L"][ov1, 2].max()) > 0.0012
    assert float(cards1.point["morph/eye.look_up.L"][ov1[t1 >= 0.5], 2].max()) < 0.00015

    # 2. Disjoint bumps on eye.blink.L (t=0.10..0.12) and eye.look_up.L (t=0.88..0.90) + middle `base` (t=0.35..0.70):
    # `clearance_m["over"]` must stay at max(bump1, bump2) without cross-end additive inflation.
    disjoint_bumps: dict[str, Any] = {
        "bump1": {
            "on": "rim.L",
            "points": [[0.10, 0.0, 0.0103, 0.0010], [0.12, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {"eye.blink.L": [[0.10, 0.0, 0.0103, 0.0036], [0.12, 0.0, 0.0103, 0.0022]]},
        },
        "bump2": {
            "on": "rim.L",
            "points": [[0.88, 0.0, 0.0103, 0.0010], [0.90, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {"eye.look_up.L": [[0.88, 0.0, 0.0103, 0.0022], [0.90, 0.0, 0.0103, 0.0036]]},
        },
        "base": {
            "on": "rim.L",
            "points": [[0.35, 0.0, 0.0103, 0.0010], [0.70, 0.0, 0.0103, 0.0010]],
            "width": 0.0024,
            "poses": {
                "eye.blink.L": [[0.35, 0.0, 0.0103, 0.00238], [0.70, 0.0, 0.0103, 0.00238]],
                "eye.blink_arc.L": [[0.35, 0.0, 0.0103, 0.00150], [0.70, 0.0, 0.0103, 0.00150]],
                "eye.look_up.L": [[0.35, 0.0, 0.0103, 0.0010], [0.70, 0.0, 0.0103, 0.00165]],
            },
        },
        "over": over_spec,
    }
    cards2, rep2 = layer_strip(
        driver, strokes=disjoint_bumps, lift_m=0.0001, co_active=gaze_blink_mixes, arcs=gaze_blink_arcs
    )
    assert rep2["self_folds"] == {}
    assert rep2["stroke_crossings"] == {}
    assert rep2["warnings"] == []
    ov2, t2 = _over_verts(cards2)
    bump1_peak = float(cards2.point["morph/eye.blink.L"][ov2, 2].max())
    bump2_peak = float(cards2.point["morph/eye.look_up.L"][ov2, 2].max()) - 1e-5
    assert rep2["clearance_m"]["over"] == pytest.approx(max(bump1_peak, bump2_peak), abs=2e-5)
    mid = ov2[(t2 >= 0.35) & (t2 <= 0.70)]
    assert float(cards2.point["morph/eye.blink.L"][mid, 2].max()) < 0.00025
    assert float(cards2.point["morph/eye.look_up.L"][mid, 2].max()) < 0.00015


def test_self_folds_audits_intermediate_blink_arc_caps_warnings_and_clears_beveled_tuft() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    zeros = np.zeros_like(still.point["position"], dtype=np.float32)
    driver = still.replace(point={"morph/eye.blink.L": zeros, "morph/eye.blink_arc.L": zeros})

    # Clean at rest and every single-state weight of eye.blink.L and eye.blink_arc.L,
    # crossing specifically at quadratic blink-arc w=0.85 (4w(1-w)=0.51).
    arc_loop: dict[str, Any] = {
        "arc_loop": {
            "on": "rim.L",
            "points": [
                [0.2, 0.0, 0.010, 0.021],
                [0.8, 0.0, 0.010, 0.021],
                [0.8, 0.0, 0.020, 0.020],
                [0.2, 0.0, 0.020, 0.020],
            ],
            "width": 0.002,
            "poses": {
                "eye.blink.L": [
                    [0.2, 0.0, 0.010, 0.021],
                    [0.8, 0.0, 0.010, 0.021],
                    [0.8, 0.0, 0.020, 0.020],
                    [0.2, 0.0, 0.004, 0.030],
                ],
                "eye.blink_arc.L": [
                    [0.2, 0.0, 0.010, 0.021],
                    [0.8, 0.0, 0.010, 0.021],
                    [0.8, 0.0, 0.020, 0.020],
                    [0.2, 0.0, 0.020, 0.006],
                ],
            },
        }
    }
    blink_arcs = [["eye.blink.L", "eye.blink_arc.L"]]
    _, arc_report = layer_strip(driver, strokes=arc_loop, lift_m=0.0001, arcs=blink_arcs)
    assert "arc_loop" in arc_report["self_folds"]
    folds = arc_report["self_folds"]["arc_loop"]
    for clean_state in ("rest", "eye.blink.L", "eye.blink_arc.L"):
        assert clean_state not in folds
    assert folds["eye.blink.L@0.85+eye.blink_arc.L@0.51"]["crossings"] > 0
    assert any("arc_loop" in w and "folds or self-crosses" in w for w in arc_report.get("warnings", ()))

    # Without surface, self_folds checks rest and single-state closure weights only.
    desk = _Desk(driver, arc_loop, 0.0001, 0.0008, None, arcs=blink_arcs)
    drawn, _ = _draw(desk, ("",))
    assert self_folds(drawn["arc_loop"]) == {}
    assert "eye.blink.L@0.85+eye.blink_arc.L@0.51" in self_folds(drawn["arc_loop"], desk.surface)

    # Multi-state self-crossing (> 4 states) caps the warning text cleanly.
    multi_loop: dict[str, Any] = {
        "loop": {
            "on": "rim.L",
            "points": [
                [0.2, 0.0, 0.010, 0.006],
                [0.8, 0.0, 0.010, 0.006],
                [0.8, 0.0, 0.020, 0.005],
                [0.2, 0.0, 0.004, 0.0066],
            ],
            "width": 0.002,
            "poses": {
                "eye.blink.L": [
                    [0.2, 0.0, 0.010, 0.006],
                    [0.8, 0.0, 0.010, 0.006],
                    [0.8, 0.0, 0.020, 0.005],
                    [0.2, 0.0, 0.0042, 0.0066],
                ],
            },
        }
    }
    _, multi_rep = layer_strip(driver, strokes=multi_loop, lift_m=0.0001)
    assert len(multi_rep["self_folds"]["loop"]) == 6
    assert any("loop" in w and "and 3 more" in w for w in multi_rep.get("warnings", ()))

    # Clean closed beveled capped tuft (depth > 0, bevel = 1.0, pinched tip + finite root cap) has zero false positives.
    rigged, _ = face.eye_rig(face_mask())
    eye_driver = rigged["face"]
    assert isinstance(eye_driver, Geometry)
    beveled_strokes: dict[str, Any] = {
        "lash": {
            "on": "eye.L.upper",
            "points": [[0.0, 0.0, 0.0, 0.0005], [0.5, 0.0, 0.0018, 0.0022], [1.0, 0.0012, 0.0002, 0.0006]],
            "depth": [0.0003, 0.0006, 0.0003],
            "bevel": 1.0,
        },
        "tuft": {
            "on": "lash",
            "points": [[0.55, 0.0, 0.0, 0.0], [0.55, 0.0006, 0.0014, 0.0006], [0.55, 0.0012, 0.0026, 0.0004]],
            "width": [0.0018, 0.0009, 0.0],
            "depth": 0.0004,
            "bevel": 1.0,
        },
    }
    beveled, beveled_rep = layer_strip(eye_driver, strokes=beveled_strokes, mirror=True, spacing_m=0.0008)
    assert beveled_rep["self_folds"] == {}
    assert beveled_rep["stroke_crossings"] == {}
    assert beveled_rep["warnings"] == []
    assert mesh.boundary_loops(beveled) == []


def test_vrm_blink_blend_clears_skin_and_strokes_across_unsided_and_sided_brows() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = still.point["position"].astype(float)
    patch = (pos[:, 0] >= 0.010) & (pos[:, 0] <= 0.045) & (pos[:, 1] >= 0.006) & (pos[:, 1] <= 0.018)
    z_vec = np.zeros_like(pos, dtype=np.float32)
    blink_bulge = z_vec.copy()
    blink_bulge[patch, 2] = 0.0016
    arc_bulge = z_vec.copy()
    arc_bulge[patch, 2] = 0.0010
    brow_bulge = z_vec.copy()
    brow_bulge[patch, 2] = 0.0016

    # 1. Skin clearance for all four blink_blend brows (both unsided and sided) at w=1.0 and peak arc w=0.5.
    skin_morphs: dict[str, Any] = {
        "morph/eye.blink.L": blink_bulge,
        "morph/eye.blink_arc.L": arc_bulge,
    }
    brow_names = ("brow.up", "brow.sad", "brow.angry", "brow.down")
    for brow in brow_names:
        skin_morphs[f"morph/{brow}"] = brow_bulge
        skin_morphs[f"morph/{brow}.L"] = brow_bulge
    skin_driver = still.replace(point=skin_morphs)
    skin_stroke: dict[str, Any] = {
        "card": {"on": "rim.L", "points": [[0.15, 0.0, 0.012, 0.0025], [0.85, 0.0, 0.012, 0.0025]], "width": 0.002}
    }
    skin_co_active: list[Any] = [
        *[
            item
            for brow in (*brow_names, *(f"{b}.L" for b in brow_names))
            for item in (
                ["eye.blink.L", brow],
                {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, brow: 1.0},
            )
        ]
    ]
    blink_arcs = [["eye.blink.L", "eye.blink_arc.L"]]
    cleared, report = layer_strip(
        skin_driver, strokes=skin_stroke, lift_m=0.0001, co_active=skin_co_active, arcs=blink_arcs
    )
    raw, _ = layer_strip(skin_driver, strokes=skin_stroke, lift_m=0.0001, co_active=[])
    assert report["self_folds"] == {}
    assert report["stroke_crossings"] == {}
    assert report["warnings"] == []

    c_tris, r_tris, s_tris = packing.triangles(cleared), packing.triangles(raw), packing.triangles(skin_driver)
    for brow in (*brow_names, *(f"{b}.L" for b in brow_names)):
        for weights in (
            {"eye.blink.L": 1.0, brow: 1.0},
            {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, brow: 1.0},
        ):
            s_pose = mixed(skin_driver, weights).point["position"]
            assert (
                len(
                    native.intersecting_faces(
                        mixed(cleared, weights).point["position"], c_tris, s_pose, s_tris, touch=0.0
                    )["crossing"]
                )
                == 0
            ), weights
            assert (
                len(
                    native.intersecting_faces(mixed(raw, weights).point["position"], r_tris, s_pose, s_tris, touch=0.0)[
                        "crossing"
                    ]
                )
                > 0
            ), weights

    # 2. Inter-stroke clearance and crossing audit for unsided and sided blink_blend mixes at w=1.0 and w=0.5.
    stroke_driver = still.replace(
        point={
            "morph/eye.blink.L": z_vec,
            "morph/eye.blink_arc.L": z_vec,
            "morph/brow.angry": z_vec,
            "morph/brow.sad.L": z_vec,
        }
    )
    pair_strokes: dict[str, Any] = {
        "base": {
            "on": "rim.L",
            "points": [[0.15, 0.0, 0.004, 0.0010], [0.85, 0.0, 0.020, 0.0010]],
            "width": 0.0024,
            "poses": {
                "eye.blink.L": [[0.15, 0.0, 0.004, 0.0014], [0.85, 0.0, 0.020, 0.0020]],
                "eye.blink_arc.L": [[0.15, 0.0, 0.004, 0.00135], [0.85, 0.0, 0.020, 0.00135]],
                "brow.angry": [[0.15, 0.0, 0.004, 0.0014], [0.85, 0.0, 0.020, 0.0020]],
                "brow.sad.L": [[0.15, 0.0, 0.004, 0.0014], [0.85, 0.0, 0.020, 0.0020]],
            },
        },
        "over": {
            "on": "rim.L",
            "points": [[0.15, 0.0, 0.012, 0.0024], [0.85, 0.0, 0.012, 0.0024]],
            "width": 0.002,
        },
    }
    pair_co_active: list[Any] = [
        ["eye.blink.L", "brow.angry"],
        {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, "brow.angry": 1.0},
        ["eye.blink.L", "brow.sad.L"],
        {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, "brow.sad.L": 1.0},
    ]
    p_cleared, p_rep = layer_strip(
        stroke_driver, strokes=pair_strokes, lift_m=0.0001, co_active=pair_co_active, arcs=blink_arcs
    )
    p_raw, _ = layer_strip(stroke_driver, strokes=pair_strokes, lift_m=0.0001, co_active=[])
    assert p_rep["self_folds"] == {}
    assert p_rep["stroke_crossings"] == {}
    assert p_rep["warnings"] == []

    pc_tris, pr_tris = packing.triangles(p_cleared), packing.triangles(p_raw)
    for brow in ("brow.angry", "brow.sad.L"):
        for weights in (
            {"eye.blink.L": 1.0, brow: 1.0},
            {"eye.blink.L": 0.5, "eye.blink_arc.L": 1.0, brow: 1.0},
        ):
            assert (
                len(
                    native.intersecting_faces(mixed(p_cleared, weights).point["position"], pc_tris, touch=0.0)[
                        "crossing"
                    ]
                )
                == 0
            ), weights
            assert (
                len(native.intersecting_faces(mixed(p_raw, weights).point["position"], pr_tris, touch=0.0)["crossing"])
                > 0
            ), weights

    # Verify stroke_crossings audits both w=1.0 and w=0.5 blink_blend mixes on un-cleared strokes.
    raw_desk = _Desk(stroke_driver, pair_strokes, 0.0001, 0.0008, [])
    raw_drawn, _ = _draw(raw_desk, ("",))
    default_desk = _Desk(stroke_driver, pair_strokes, 0.0001, 0.0008, pair_co_active, arcs=blink_arcs)
    audited = stroke_crossings(raw_drawn, default_desk.surface)["base:over"]
    for label in (
        "brow.angry+eye.blink.L",
        "brow.angry+eye.blink.L@0.5+eye.blink_arc.L",
        "brow.sad.L+eye.blink.L",
        "brow.sad.L+eye.blink.L@0.5+eye.blink_arc.L",
    ):
        assert audited[label] > 0, label


def test_bilateral_surprised_clears_unsided_brow_even_when_sided_brows_exist() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = still.point["position"].astype(float)
    left = (pos[:, 0] >= 0.010) & (pos[:, 0] <= 0.045) & (pos[:, 1] >= 0.006) & (pos[:, 1] <= 0.018)
    right = (pos[:, 0] <= -0.010) & (pos[:, 0] >= -0.045) & (pos[:, 1] >= 0.006) & (pos[:, 1] <= 0.018)
    both = left | right

    def bulge(mask: NDArray[np.bool_], dz: float) -> NDArray[np.float32]:
        arr = np.zeros_like(pos, dtype=np.float32)
        arr[mask, 2] = dz
        return arr

    # 1. Full surprised (eye.wide.L/R + unsided brow.up + mouth.surprised) with brow.up.L/R also present.
    full_driver = still.replace(
        point={
            "morph/eye.wide.L": bulge(left, 0.0012),
            "morph/eye.wide.R": bulge(right, 0.0012),
            "morph/brow.up": bulge(both, 0.0012),
            "morph/brow.up.L": bulge(left, 0.0012),
            "morph/brow.up.R": bulge(right, 0.0012),
            "morph/mouth.surprised": bulge(both, 0.0012),
        }
    )
    stroke: dict[str, Any] = {
        "card": {"on": "rim.L", "points": [[0.15, 0.0, 0.012, 0.0028], [0.85, 0.0, 0.012, 0.0028]], "width": 0.002}
    }
    full_co_active = [
        ["eye.wide.L", "brow.up", "mouth.surprised"],
        ["eye.wide.R", "brow.up", "mouth.surprised"],
        ["eye.wide.L", "brow.up.L", "mouth.surprised"],
        ["eye.wide.R", "brow.up.R", "mouth.surprised"],
    ]
    cleared, rep = layer_strip(full_driver, strokes=stroke, mirror=True, lift_m=0.0001, co_active=full_co_active)
    raw, _ = layer_strip(full_driver, strokes=stroke, mirror=True, lift_m=0.0001, co_active=[])
    assert rep["self_folds"] == {}
    assert rep["stroke_crossings"] == {}
    assert rep["warnings"] == []

    c_tris, r_tris, s_tris = packing.triangles(cleared), packing.triangles(raw), packing.triangles(full_driver)
    for weights in (
        {"eye.wide.L": 1.0, "eye.wide.R": 1.0, "brow.up": 1.0, "mouth.surprised": 1.0},
        {"eye.wide.L": 1.0, "brow.up": 1.0, "mouth.surprised": 1.0},
        {"eye.wide.L": 1.0, "brow.up.L": 1.0, "mouth.surprised": 1.0},
    ):
        s_pose = mixed(full_driver, weights).point["position"]
        assert (
            len(
                native.intersecting_faces(mixed(cleared, weights).point["position"], c_tris, s_pose, s_tris, touch=0.0)[
                    "crossing"
                ]
            )
            == 0
        ), weights
        assert (
            len(
                native.intersecting_faces(mixed(raw, weights).point["position"], r_tris, s_pose, s_tris, touch=0.0)[
                    "crossing"
                ]
            )
            > 0
        ), weights

    # 2. Pair {eye.wide.L, brow.up} without mouth.surprised when brow.up.L/R also exist on the driver.
    pair_driver = still.replace(
        point={
            "morph/eye.wide.L": bulge(left, 0.0017),
            "morph/eye.wide.R": bulge(right, 0.0017),
            "morph/brow.up": bulge(both, 0.0017),
            "morph/brow.up.L": bulge(left, 0.0017),
            "morph/brow.up.R": bulge(right, 0.0017),
        }
    )
    p_cleared, p_rep = layer_strip(
        pair_driver,
        strokes=stroke,
        mirror=True,
        lift_m=0.0001,
        co_active=[["eye.wide.L", "brow.up"], ["eye.wide.R", "brow.up"]],
    )
    p_raw, _ = layer_strip(pair_driver, strokes=stroke, mirror=True, lift_m=0.0001, co_active=[])
    assert p_rep["self_folds"] == {}
    assert p_rep["stroke_crossings"] == {}
    assert p_rep["warnings"] == []

    pc_tris, pr_tris = packing.triangles(p_cleared), packing.triangles(p_raw)
    for weights in ({"eye.wide.L": 1.0, "brow.up": 1.0}, {"eye.wide.R": 1.0, "brow.up": 1.0}):
        s_pose = mixed(pair_driver, weights).point["position"]
        assert (
            len(
                native.intersecting_faces(
                    mixed(p_cleared, weights).point["position"], pc_tris, s_pose, s_tris, touch=0.0
                )["crossing"]
            )
            == 0
        ), weights
        assert (
            len(
                native.intersecting_faces(mixed(p_raw, weights).point["position"], pr_tris, s_pose, s_tris, touch=0.0)[
                    "crossing"
                ]
            )
            > 0
        ), weights


def _assert_mirror_symmetric(geo: Geometry, regions: tuple[str, ...]) -> None:
    morphs = [key for key in geo.point if key.startswith("morph/") and not key.endswith(".R")]
    for region in regions:
        left_idx, right_idx = _part(geo, f"{region}.L"), _part(geo, f"{region}.R")
        np.testing.assert_allclose(
            geo.point["position"][left_idx] * [-1.0, 1.0, 1.0],
            geo.point["position"][right_idx],
            atol=1e-7,
        )
        for key in morphs:
            peer = f"{key[:-2]}.R" if key.endswith(".L") else key
            np.testing.assert_allclose(
                geo.point[key][left_idx] * [-1.0, 1.0, 1.0],
                geo.point[peer][right_idx],
                atol=1e-7,
                err_msg=key,
            )


def _mirror_wall(min_x: float = 0.004) -> tuple[Geometry, NDArray[np.float64]]:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = still.point["position"].astype(float)
    # Mirror-triangulate the quad wall so left and right halves share exact mirrored triangle diagonals.
    quads = still.corner["point"].reshape(-1, 4)
    quad_x = pos[quads, 0].mean(axis=1)
    tris = np.where(
        (quad_x >= 0.0)[:, None, None],
        np.stack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=1),
        np.stack([quads[:, [0, 1, 3]], quads[:, [1, 2, 3]]], axis=1),
    ).reshape(-1, 3)
    marks = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        rim_cols = [col for col in range(len(pos)) if pos[col, 1] == 0.0 and sign * pos[col, 0] > min_x]
        rim_cols.sort(key=lambda idx: sign * pos[idx, 0])
        for i, v_idx in enumerate(rim_cols[:-1]):
            tri_hits = np.flatnonzero(tris[:, 0] == v_idx)
            if not len(tri_hits):
                tri_hits = np.flatnonzero((tris == v_idx).any(axis=1))
            tri_id = int(tri_hits[0])
            bary = [1.0 if int(c) == v_idx else 0.0 for c in tris[tri_id]]
            marks[f"rim.{side}.{i:02}"] = {"face": tri_id, "triangle": 0, "barycentric": bary}
    sym_wall = Geometry.polygons(pos.astype(np.float32), tris.reshape(-1), 3).replace(
        whole={"landmarks": marks, "joints": ("root", "tip")}
    )
    return sym_wall, pos


def test_mirror_determinism_under_shuffled_driver_morph_order() -> None:
    sym_wall, pos = _mirror_wall(min_x=0.004)
    left = (pos[:, 0] >= 0.010) & (pos[:, 0] <= 0.045) & (pos[:, 1] >= 0.006) & (pos[:, 1] <= 0.018)
    right = (pos[:, 0] <= -0.010) & (pos[:, 0] >= -0.045) & (pos[:, 1] >= 0.006) & (pos[:, 1] <= 0.018)
    both = left | right

    def bulge(mask: NDArray[np.bool_], dz: float) -> NDArray[np.float32]:
        arr = np.zeros_like(pos, dtype=np.float32)
        arr[mask, 2] = dz
        return arr

    morph_items: list[tuple[str, NDArray[np.float32]]] = [
        ("morph/eye.blink.L", bulge(left, 0.0014)),
        ("morph/eye.blink.R", bulge(right, 0.0014)),
        ("morph/eye.blink_arc.L", bulge(left, 0.0009)),
        ("morph/eye.blink_arc.R", bulge(right, 0.0009)),
        ("morph/eye.look_up.L", bulge(left, 0.0012)),
        ("morph/eye.look_up.R", bulge(right, 0.0012)),
        ("morph/eye.wide.L", bulge(left, 0.0013)),
        ("morph/eye.wide.R", bulge(right, 0.0013)),
        ("morph/brow.up", bulge(both, 0.0014)),
        ("morph/brow.up.L", bulge(left, 0.0013)),
        ("morph/brow.up.R", bulge(right, 0.0013)),
        ("morph/brow.angry", bulge(both, 0.0013)),
        ("morph/brow.angry.L", bulge(left, 0.0012)),
        ("morph/brow.angry.R", bulge(right, 0.0012)),
        ("morph/mouth.oh", bulge(both, 0.0010)),
    ]
    strokes: dict[str, Any] = {
        "base": {
            "on": "rim.L",
            "points": [[0.15, 0.0, 0.004, 0.0014], [0.85, 0.0, 0.020, 0.0014]],
            "width": 0.0024,
            "poses": {
                "eye.blink": [[0.15, 0.0, 0.004, 0.0019], [0.85, 0.0, 0.020, 0.0023]],
                "eye.look_up": [[0.15, 0.0, 0.004, 0.0019], [0.85, 0.0, 0.020, 0.0022]],
                "brow.up": [[0.15, 0.0, 0.004, 0.0019], [0.85, 0.0, 0.020, 0.0023]],
            },
        },
        "over": {
            "on": "rim.L",
            "points": [[0.15, 0.0, 0.012, 0.0026], [0.85, 0.0, 0.012, 0.0026]],
            "width": 0.002,
        },
    }

    ref_geo, ref_rep = layer_strip(
        with_protocol_co_active(sym_wall.replace(point=dict(morph_items))),
        strokes=strokes,
        mirror=True,
        lift_m=0.0001,
    )
    assert ref_rep["self_folds"] == {}
    assert ref_rep["stroke_crossings"] == {}
    assert ref_rep["warnings"] == []
    _assert_mirror_symmetric(ref_geo, ("base", "over"))

    rng = np.random.default_rng(2026)
    orders = [
        list(reversed(morph_items)),
        *([morph_items[i] for i in rng.permutation(len(morph_items))] for _ in range(2)),
    ]
    morph_keys = [key for key in ref_geo.point if key.startswith("morph/")]
    for items in orders:
        geo, rep = layer_strip(
            with_protocol_co_active(sym_wall.replace(point=dict(items))),
            strokes=strokes,
            mirror=True,
            lift_m=0.0001,
        )
        assert rep["clearance_m"] == ref_rep["clearance_m"]
        np.testing.assert_array_equal(geo.point["position"], ref_geo.point["position"])
        for key in morph_keys:
            np.testing.assert_array_equal(geo.point[key], ref_geo.point[key], err_msg=key)


def test_active_mixes_guards_pure_arc_projection_for_generic_morphs() -> None:
    zero = np.zeros((3, 3), dtype=float)
    tris = np.array([[0, 1, 2]], dtype=np.uint32)
    states = {"flap.shut": zero, "flap.arc": zero, "ridge.up": zero}
    surf = Surface(
        zero,
        tris,
        states,
        zero,
        co_active=(("flap.shut", "ridge.up"),),
        co_mixes=((("flap.arc", 1.0), ("flap.shut", 0.5), ("ridge.up", 1.0)),),
        arc_pairs=(("flap.shut", "flap.arc"),),
    )
    # When ridge.up is absent from active names, pure (flap.shut@0.5, flap.arc@1.0) must never leak as a flat mix.
    assert active_mixes(surf, {"flap.shut", "flap.arc"}) == []
    # When ridge.up is present, both the pair and the weighted triple are emitted cleanly.
    with_ridge = active_mixes(surf, {"flap.shut", "flap.arc", "ridge.up"})
    assert (("flap.shut", 1.0), ("ridge.up", 1.0)) in with_ridge
    assert (("flap.arc", 1.0), ("flap.shut", 0.5), ("ridge.up", 1.0)) in with_ridge


def _wall_bulge(pos: NDArray[np.float64], bounds: tuple[float, float, float, float], dz: float) -> NDArray[np.float32]:
    x0, x1, y0, y1 = bounds
    mask = (pos[:, 0] >= x0) & (pos[:, 0] <= x1) & (pos[:, 1] >= y0) & (pos[:, 1] <= y1)
    arr = np.zeros_like(pos, dtype=np.float32)
    arr[mask, 2] = dz
    return arr


def _append_wall_quad(
    driver: Geometry,
    quad_pts: NDArray[np.float64],
    morph_shifts: dict[str, Sequence[float]],
) -> Geometry:
    n_pts = len(driver.point["position"])
    quad_idx = np.array([n_pts, n_pts + 3, n_pts + 2, n_pts + 1], dtype=np.int32)
    pos2 = np.vstack([driver.point["position"], quad_pts.astype(np.float32)])
    fv2 = np.r_[driver.corner["point"], quad_idx]
    fs2 = np.r_[driver.face["size"], [4]]
    new_point: dict[str, Any] = {}
    for key, val in driver.point.items():
        if key in ("position", "id"):
            continue
        if key.startswith("morph/"):
            pad = np.zeros((4, 3), dtype=val.dtype)
            if key in morph_shifts:
                pad[:] = morph_shifts[key]
            new_point[key] = np.vstack([val, pad])
        elif val.ndim == 2:
            new_point[key] = np.vstack([val, np.zeros((4, val.shape[1]), dtype=val.dtype)])
        else:
            new_point[key] = np.r_[val, np.zeros(4, dtype=val.dtype)]
    return Geometry.polygons(pos2, fv2, fs2).replace(whole=dict(driver.whole), point=new_point)


def _c_loop_points(y_hi: float, y_lo: float, *, long_arm: bool = False) -> list[list[float]]:
    if long_arm:
        return [
            [0.04, 0.0, 0.010, 0.0016],
            [0.58, 0.0, 0.010, 0.0016],
            [0.86, 0.0, 0.012, 0.0020],
            [0.92, 0.0, 0.020, 0.0028],
            [0.76, 0.0, 0.026, 0.0038],
            [0.56, 0.0, y_hi, 0.0038],
            [0.48, 0.0, y_lo, 0.0022],
        ]
    return [
        [0.10, 0.0, 0.010, 0.0016],
        [0.50, 0.0, 0.010, 0.0016],
        [0.78, 0.0, 0.012, 0.0020],
        [0.85, 0.0, 0.020, 0.0028],
        [0.68, 0.0, 0.026, 0.0038],
        [0.44, 0.0, y_hi, 0.0038],
        [0.36, 0.0, y_lo, 0.0024],
    ]


def test_joint_guard_mixes_reconverges_newly_induced_mix_crossings() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    zero = np.zeros_like(still.point["position"], dtype=np.float32)
    driver = still.replace(point={"morph/eye.look_up.L": zero, "morph/eye.wide.L": zero, "morph/eye.sad.L": zero})
    # `trigger` lifts Arm A of `over` in `eye.look_up.L`; in M1 (`eye.look_up.L + eye.wide.L`), Arm B crosses Arm A,
    # triggering `_guard_mixes` to promote Arm B on `eye.look_up.L`. `blocker` sits right in Arm B's promoted path ONLY
    # in M2 (`eye.look_up.L + eye.sad.L`) while staying clear in rest, singles, and arcs.
    strokes: dict[str, Any] = {
        "trigger": {
            "on": "rim.L",
            "points": [[0.08, 0.0, 0.010, 0.0008], [0.24, 0.0, 0.010, 0.0008]],
            "width": 0.0024,
            "poses": {"eye.look_up.L": [[0.08, 0.0, 0.010, 0.0010], [0.24, 0.0, 0.010, 0.0052]]},
        },
        "blocker": {
            "on": "rim.L",
            "points": [[0.27, 0.0, 0.0206, 0.00998], [0.51, 0.0, 0.0266, 0.01078]],
            "width": 0.005,
            "poses": {
                "eye.look_up.L": [[0.27, 0.0, 0.0206, 0.00698], [0.51, 0.0, 0.0266, 0.00778]],
                "eye.sad.L": [[0.27, 0.0, 0.0206, 0.00698], [0.51, 0.0, 0.0266, 0.00778]],
            },
        },
        "over": {
            "on": "rim.L",
            "points": _c_loop_points(0.026, 0.020),
            "width": 0.0014,
            "poses": {
                "eye.look_up.L": _c_loop_points(0.026, 0.020),
                "eye.wide.L": _c_loop_points(0.014, 0.004),
            },
        },
    }
    cards, report = layer_strip(
        driver,
        strokes=strokes,
        lift_m=0.0001,
        spacing_m=0.0012,
        co_active=[["eye.look_up.L", "eye.wide.L"], ["eye.look_up.L", "eye.sad.L"]],
    )
    assert report["self_folds"] == {}
    assert report["stroke_crossings"] == {}
    assert report["warnings"] == []
    tris = packing.triangles(cards)
    for weights in ({"eye.look_up.L": 1.0, "eye.wide.L": 1.0}, {"eye.look_up.L": 1.0, "eye.sad.L": 1.0}):
        assert len(native.intersecting_faces(mixed(cards, weights).point["position"], tris, touch=0.0)["crossing"]) == 0


def test_slide_guard_mixes_stays_local_and_rechecks_overhanging_skin_flap() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = still.point["position"].astype(float)
    zero = np.zeros_like(pos, dtype=np.float32)

    # 1. Locality in `relaxed` (brow.up@0.2 + eye.blink.L@0.5 + eye.blink_arc.L@1.0):
    # `brow.up` peaks far away at the bend while `eye.blink.L` has a local bump near Arm A that triggers `_guard_mixes`
    # on Arm B. Localized guarding must never leak the distant peak to row 0 or contaminate `eye.blink_arc.L`.
    local_driver = still.replace(
        point={
            "morph/brow.up": _wall_bulge(pos, (0.042, 0.046, 0.018, 0.026), 0.0075),
            "morph/eye.blink.L": _wall_bulge(pos, (0.022, 0.027, 0.008, 0.012), 0.0036),
            "morph/eye.blink_arc.L": zero,
        }
    )
    local_stroke: dict[str, Any] = {
        "curl": {
            "on": "rim.L",
            "points": _c_loop_points(0.026, 0.022, long_arm=True),
            "width": 0.0014,
            "poses": {
                "brow.up": _c_loop_points(0.016, 0.002, long_arm=True),
                "eye.blink.L": _c_loop_points(0.026, 0.022, long_arm=True),
                "eye.blink_arc.L": _c_loop_points(0.018, 0.012, long_arm=True),
            },
        }
    }
    local_cards, local_rep = layer_strip(
        local_driver,
        strokes=local_stroke,
        lift_m=0.0001,
        spacing_m=0.0012,
        co_active=[{"brow.up": 0.2, "eye.blink.L": 0.5, "eye.blink_arc.L": 1.0}],
        arcs=[["eye.blink.L", "eye.blink_arc.L"]],
    )
    assert local_rep["self_folds"] == {}
    assert local_rep["warnings"] == []
    pts = local_cards.point["position"]
    far_end = pts[:, 0] < 0.009
    arm_b = (pts[:, 0] > 0.020) & (pts[:, 0] < 0.030) & (pts[:, 1] > 0.020)
    assert float(np.abs(local_cards.point["morph/eye.blink.L"][far_end, 2]).max()) == 0.0
    assert float(np.abs(local_cards.point["morph/brow.up"][far_end, 2]).max()) == 0.0
    assert float(local_cards.point["morph/eye.blink.L"][arm_b, 2].max()) > 0.0010
    assert float(local_cards.point["morph/eye.blink.L"][:, 2].max()) < 0.0024
    relaxed = {"brow.up": 0.2, "eye.blink.L": 0.5, "eye.blink_arc.L": 1.0}
    assert (
        len(
            native.intersecting_faces(
                mixed(local_cards, relaxed).point["position"],
                packing.triangles(local_cards),
                mixed(local_driver, relaxed).point["position"],
                packing.triangles(local_driver),
                touch=0.0,
            )["crossing"]
        )
        == 0
    )

    # 2. Overhanging skin flap in `brow.angry + eye.blink.L`:
    # `_guard_mixes` lifts Arm B into a back-facing overhanging flap; the convergence loop re-verifies skin clearance
    # so both skin crossings and self-folds end at zero.
    flap_base = still.replace(
        point={
            "morph/brow.angry": _wall_bulge(pos, (0.008, 0.016, 0.008, 0.012), 0.0048),
            "morph/eye.blink.L": zero,
        }
    )
    flap_pts = np.array(
        [[0.018, 0.008, 0.0114], [0.028, 0.008, 0.0114], [0.028, 0.017, 0.0123], [0.018, 0.017, 0.0123]],
        dtype=np.float64,
    )
    flap_driver = _append_wall_quad(
        flap_base,
        flap_pts,
        {"morph/brow.angry": (0.0, 0.0, -0.003), "morph/eye.blink.L": (0.0, 0.0, -0.003)},
    )
    flap_stroke: dict[str, Any] = {
        "curl": {
            "on": "rim.L",
            "points": _c_loop_points(0.026, 0.020),
            "width": 0.0014,
            "poses": {
                "brow.angry": _c_loop_points(0.026, 0.020),
                "eye.blink.L": _c_loop_points(0.014, 0.004),
            },
        }
    }
    flap_cards, flap_rep = layer_strip(
        flap_driver,
        strokes=flap_stroke,
        lift_m=0.0001,
        spacing_m=0.0012,
        co_active=[["brow.angry", "eye.blink.L"]],
    )
    assert flap_rep["self_folds"] == {}
    assert flap_rep["warnings"] == []
    mix_ab = {"brow.angry": 1.0, "eye.blink.L": 1.0}
    assert (
        len(
            native.intersecting_faces(
                mixed(flap_cards, mix_ab).point["position"],
                packing.triangles(flap_cards),
                mixed(flap_driver, mix_ab).point["position"],
                packing.triangles(flap_driver),
                touch=0.0,
            )["crossing"]
        )
        == 0
    )


def test_guard_arc_clears_linear_induced_intermediate_arc_crossings_when_arc_shift_is_zero() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = still.point["position"].astype(float)
    zero = np.zeros_like(pos, dtype=np.float32)

    # 1. Skin clearance (`slide.py`): non-uniform `eye.blink.L` clearance with zero `eye.blink_arc.L` clearance.
    skin_driver = still.replace(
        point={
            "morph/eye.blink.L": _wall_bulge(pos, (0.008, 0.022, 0.008, 0.012), 0.0029),
            "morph/eye.blink_arc.L": zero,
        }
    )
    curl_spec: dict[str, Any] = {
        "on": "rim.L",
        "points": _c_loop_points(0.026, 0.020),
        "width": 0.0014,
        "poses": {
            "eye.blink.L": _c_loop_points(0.026, 0.020),
            "eye.blink_arc.L": _c_loop_points(0.014, 0.004),
        },
    }
    blink_arcs = [["eye.blink.L", "eye.blink_arc.L"]]
    s_cards, s_rep = layer_strip(
        skin_driver, strokes={"curl": curl_spec}, lift_m=0.0001, spacing_m=0.0012, arcs=blink_arcs
    )
    assert s_rep["self_folds"] == {}
    assert s_rep["warnings"] == []
    s_tris, d_tris = packing.triangles(s_cards), packing.triangles(skin_driver)
    for w in ARC_WEIGHTS:
        weights = {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w)}
        c_pose = mixed(s_cards, weights).point["position"]
        assert len(native.intersecting_faces(c_pose, s_tris, touch=0.0)["crossing"]) == 0, w
        assert (
            len(
                native.intersecting_faces(
                    c_pose, s_tris, mixed(skin_driver, weights).point["position"], d_tris, touch=0.0
                )["crossing"]
            )
            == 0
        ), w

    # 2. Joint inter-stroke clearance (`joint.py`): non-uniform `eye.blink.L` stroke lift with zero `eye.blink_arc.L`.
    joint_driver = still.replace(point={"morph/eye.blink.L": zero, "morph/eye.blink_arc.L": zero})
    joint_strokes: dict[str, Any] = {
        "trigger": {
            "on": "rim.L",
            "points": [[0.08, 0.0, 0.010, 0.0008], [0.24, 0.0, 0.010, 0.0008]],
            "width": 0.0024,
            "poses": {"eye.blink.L": [[0.08, 0.0, 0.010, 0.0010], [0.24, 0.0, 0.010, 0.0052]]},
        },
        "curl": curl_spec,
    }
    j_cards, j_rep = layer_strip(joint_driver, strokes=joint_strokes, lift_m=0.0001, spacing_m=0.0012, arcs=blink_arcs)
    assert j_rep["self_folds"] == {}
    assert j_rep["stroke_crossings"] == {}
    assert j_rep["warnings"] == []
    j_tris = packing.triangles(j_cards)
    for w in ARC_WEIGHTS:
        weights = {"eye.blink.L": w, "eye.blink_arc.L": 4.0 * w * (1.0 - w)}
        assert (
            len(native.intersecting_faces(mixed(j_cards, weights).point["position"], j_tris, touch=0.0)["crossing"])
            == 0
        ), w


def test_medial_contralateral_spillover_preserves_exact_mirror_symmetry() -> None:
    sym_wall, pos = _mirror_wall(min_x=0.002)
    left_spill = (pos[:, 0] >= -0.005) & (pos[:, 0] <= 0.030) & (pos[:, 1] >= 0.004) & (pos[:, 1] <= 0.018)
    right_spill = (pos[:, 0] <= 0.005) & (pos[:, 0] >= -0.030) & (pos[:, 1] >= 0.004) & (pos[:, 1] <= 0.018)
    left_core = (pos[:, 0] >= 0.002) & (pos[:, 0] <= 0.030) & (pos[:, 1] >= 0.004) & (pos[:, 1] <= 0.018)
    right_core = (pos[:, 0] <= -0.002) & (pos[:, 0] >= -0.030) & (pos[:, 1] >= 0.004) & (pos[:, 1] <= 0.018)

    def tiered(
        core: NDArray[np.bool_], spill: NDArray[np.bool_], dz_core: float, dz_spill: float
    ) -> NDArray[np.float32]:
        arr = np.zeros_like(pos, dtype=np.float32)
        arr[spill, 2] = dz_spill
        arr[core, 2] = dz_core
        return arr

    driver = sym_wall.replace(
        point={
            "morph/brow.up": tiered(left_core | right_core, left_spill | right_spill, 0.0014, 0.0014),
            "morph/eye.blink.L": tiered(left_core, left_spill, 0.0020, 0.0015),
            "morph/eye.blink.R": tiered(right_core, right_spill, 0.0020, 0.0015),
            "morph/eye.blink_arc.L": tiered(left_core, left_spill, 0.0008, 0.0006),
            "morph/eye.blink_arc.R": tiered(right_core, right_spill, 0.0008, 0.0006),
        }
    )
    strokes: dict[str, Any] = {
        "base": {
            "on": "rim.L",
            "points": [[0.0, 0.0, 0.006, 0.0020], [0.6, 0.0, 0.016, 0.0020]],
            "width": 0.0024,
            "poses": {
                "eye.blink": [[0.0, 0.0, 0.006, 0.0022], [0.6, 0.0, 0.016, 0.0025]],
                "brow.up": [[0.0, 0.0, 0.006, 0.0022], [0.6, 0.0, 0.016, 0.0025]],
            },
        },
        "over": {
            "on": "rim.L",
            "points": [[0.0, 0.0, 0.010, 0.0024], [0.6, 0.0, 0.010, 0.0024]],
            "width": 0.002,
        },
    }
    sym_co_active: list[Any] = [
        ["brow.up", "eye.blink.L"],
        ["brow.up", "eye.blink.R"],
        {"brow.up": 1.0, "eye.blink.L": 0.5, "eye.blink_arc.L": 1.0},
        {"brow.up": 1.0, "eye.blink.R": 0.5, "eye.blink_arc.R": 1.0},
    ]
    sym_arcs = [["eye.blink.L", "eye.blink_arc.L"], ["eye.blink.R", "eye.blink_arc.R"]]
    geo, report = layer_strip(
        driver, strokes=strokes, mirror=True, lift_m=0.0001, co_active=sym_co_active, arcs=sym_arcs
    )
    assert report["self_folds"] == {}
    assert report["stroke_crossings"] == {}
    assert report["warnings"] == []
    # Confirm contralateral morphs genuinely spilled into `_Skin.states` and lifted the medial tip.
    desk = _Desk(driver, strokes, 0.0001, 0.0008, sym_co_active, arcs=sym_arcs, mirror=True)
    drawn, _ = _draw(desk, ("L", "R"))
    assert "eye.blink.R" in drawn["over.L"].states
    assert np.any(drawn["over.L"].states["eye.blink.R"] != drawn["over.L"].states[REST])
    morphs = [key for key in geo.point if key.startswith("morph/") and not key.endswith(".R")]
    for region in ("base", "over"):
        left_idx, right_idx = _part(geo, f"{region}.L"), _part(geo, f"{region}.R")
        np.testing.assert_array_equal(
            geo.point["position"][left_idx] * [-1.0, 1.0, 1.0], geo.point["position"][right_idx]
        )
        for key in morphs:
            peer = f"{key[:-2]}.R" if key.endswith(".L") else key
            np.testing.assert_array_equal(
                geo.point[key][left_idx] * [-1.0, 1.0, 1.0],
                geo.point[peer][right_idx],
                err_msg=f"{region}:{key}",
            )


def _double_overpass_points(
    seg2_y: tuple[float, float, float],
    seg3_y: tuple[float, float],
) -> list[list[float]]:
    y2_hi, y2_lo, y_b2 = seg2_y
    y3_hi, y3_lo = seg3_y
    return [
        [0.10, 0.0, 0.010, 0.0042],
        [0.52, 0.0, 0.010, 0.0042],
        [0.78, 0.0, 0.012, 0.0046],
        [0.86, 0.0, 0.019, 0.0055],
        [0.72, 0.0, 0.025, 0.0066],
        [0.44, 0.0, y2_hi, 0.0066],
        [0.36, 0.0, y2_lo, 0.0054],
        [0.20, 0.0, y_b2, 0.0062],
        [0.10, 0.0, 0.026, 0.0074],
        [0.22, 0.0, 0.036, 0.0086],
        [0.38, 0.0, y3_hi, 0.0086],
        [0.46, 0.0, y3_lo, 0.0075],
    ]


def test_guard_all_reconverges_arc_induced_mix_self_crossings() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = still.point["position"].astype(float)
    zero = np.zeros_like(pos, dtype=np.float32)

    # Double-overpass ribbon: Overpass A crosses Segment 1 under `eye.blink_arc.L`, while Overpass B crosses Overpass A
    # under `brow.up`. A split `eye.blink.L + brow.sad` bulge adds mix clearance onto `eye.blink.L`, which causes
    # `_guard_active_arcs` to lift Overpass A into Overpass B; `_guard_all` loops back to clear all mixes and arcs.
    ribbon_spec: dict[str, Any] = {
        "on": "rim.L",
        "points": _double_overpass_points((0.024, 0.020, 0.020), (0.036, 0.032)),
        "width": 0.0012,
        "poses": {
            "eye.blink.L": _double_overpass_points((0.024, 0.020, 0.020), (0.036, 0.032)),
            "eye.blink_arc.L": _double_overpass_points((0.008, -0.004, 0.008), (0.036, 0.032)),
            "brow.up": _double_overpass_points((0.024, 0.020, 0.020), (0.028, 0.016)),
        },
    }
    check_poses = (
        {"brow.up": 1.0, "eye.blink.L": 1.0},
        {"brow.sad": 1.0, "eye.blink.L": 0.5, "eye.blink_arc.L": 1.0},
        {"brow.sad": 1.0, "eye.blink.L": 1.0},
    )

    # 1. Skin clearance (`slide.py`) mutual fixed-point loop (`brow.up + eye.blink.L`).
    slide_driver = still.replace(
        point={
            "morph/eye.blink.L": _wall_bulge(pos, (0.008, 0.020, 0.008, 0.012), 0.0040),
            "morph/brow.sad": _wall_bulge(pos, (0.008, 0.020, 0.008, 0.012), 0.0040),
            "morph/eye.blink_arc.L": zero,
            "morph/brow.up": zero,
        }
    )
    guard_co_active: list[Any] = [
        ["brow.up", "eye.blink.L"],
        ["brow.sad", "eye.blink.L"],
        {"brow.sad": 1.0, "eye.blink.L": 0.5, "eye.blink_arc.L": 1.0},
    ]
    guard_arcs = [["eye.blink.L", "eye.blink_arc.L"]]
    s_cards, s_rep = layer_strip(
        slide_driver,
        strokes={"ribbon": ribbon_spec},
        lift_m=0.0001,
        spacing_m=0.0014,
        co_active=guard_co_active,
        arcs=guard_arcs,
    )
    assert s_rep["self_folds"] == {}
    assert s_rep["warnings"] == []
    s_tris = packing.triangles(s_cards)
    for weights in check_poses:
        assert (
            len(native.intersecting_faces(mixed(s_cards, weights).point["position"], s_tris, touch=0.0)["crossing"])
            == 0
        ), weights

    # 2. Joint inter-stroke clearance (`joint.py`) mutual fixed-point loop.
    joint_driver = still.replace(
        point={
            "morph/eye.blink.L": zero,
            "morph/brow.sad": zero,
            "morph/eye.blink_arc.L": zero,
            "morph/brow.up": zero,
        }
    )
    joint_strokes: dict[str, Any] = {
        "trigger": {
            "on": "rim.L",
            "points": [[0.37, 0.0, 0.0092, 0.0002], [0.37, 0.0, 0.0100, 0.0002], [0.37, 0.0, 0.0106, 0.0002]],
            "width": 0.004,
            "poses": {
                "eye.blink.L": [[0.37, 0.0, 0.0092, 0.0018], [0.37, 0.0, 0.0100, 0.0041], [0.37, 0.0, 0.0106, 0.0041]],
                "brow.sad": [[0.37, 0.0, 0.0092, 0.0018], [0.37, 0.0, 0.0100, 0.0041], [0.37, 0.0, 0.0106, 0.0041]],
            },
        },
        "ribbon": ribbon_spec,
    }
    j_cards, j_rep = layer_strip(
        joint_driver,
        strokes=joint_strokes,
        lift_m=0.0001,
        spacing_m=0.0014,
        co_active=guard_co_active,
        arcs=guard_arcs,
    )
    assert j_rep["self_folds"] == {}
    assert j_rep["stroke_crossings"] == {}
    assert j_rep["warnings"] == []
    j_tris = packing.triangles(j_cards)
    for weights in check_poses:
        assert (
            len(native.intersecting_faces(mixed(j_cards, weights).point["position"], j_tris, touch=0.0)["crossing"])
            == 0
        ), weights


def _lip_pocket_mesh(*, overlap_mm: float = 0.0) -> Geometry:
    """Two-lip surface turning into an unseen overhanging mouth pocket, optionally overlapping at the seam."""
    x = np.linspace(-0.02, 0.02, 41)
    shift = overlap_mm * 0.001
    # Lower chin -> lower lip crest -> folds back under lower lip into -4 mm unseen mouth cavity
    # -> back wall -> folds back under upper lip -> upper lip crest -> philtrum/nose base.
    profile_yz = np.array(
        [
            [0.0180, 0.0000],
            [0.0235, 0.0008],
            [0.0258, 0.0005],
            [0.02649 + shift, 0.0001],
            [0.0258, -0.0014],
            [0.0245, -0.0040],
            [0.0285, -0.0040],
            [0.0272, -0.0014],
            [0.02651 - shift, 0.0001],
            [0.0275, 0.0006],
            [0.0298, 0.0009],
            [0.0390, 0.0000],
        ],
        dtype=float,
    )
    pts = np.array([[xi, y, z - 12.0 * xi * xi] for y, z in profile_yz for xi in x], dtype=np.float32)
    at = np.arange(len(pts)).reshape(len(profile_yz), len(x))
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1)
    return Geometry.polygons(pts, quads, 4)


def test_laid_stroke_traces_visible_surface_across_closed_lip_pocket_and_smooth_head() -> None:
    line = [[-0.0126, 0.0282], [-0.007, 0.0266], [0.0, 0.0265], [0.007, 0.0266], [0.0126, 0.0282]]
    stroke: dict[str, Any] = {"points": line, "width": [0.0001, 0.0012, 0.0006, 0.0012, 0.0]}

    # 1. Smooth curved surface: zero folds, zero driver overlaps, zero warnings.
    smooth = _shaped(
        _wall(41).replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None}),
        lambda x, y: -6.0 * (x - 0.025) ** 2 - 4.0 * (y - 0.025) ** 2,
    )
    smooth_stroke: dict[str, Any] = {
        "points": [[0.012, 0.027], [0.025, 0.025], [0.038, 0.027]],
        "width": [0.0001, 0.0012, 0.0],
    }
    _, smooth_rep = layer_strip(smooth, strokes={"mouth": smooth_stroke}, spacing_m=0.00045, co_active=[])
    assert smooth_rep["self_folds"] == {}
    assert smooth_rep["driver_overlaps"] == {}
    assert smooth_rep["warnings"] == []

    # 2. Clean closed-lip pocket (0 driver intersections): traces visible lips without diving into the -4 mm cavity.
    pocket = _lip_pocket_mesh(overlap_mm=0.0)
    pocket_hits = native.intersecting_faces(pocket.point["position"], packing.triangles(pocket), touch=0.0)["crossing"]
    assert len(pocket_hits) == 0
    strip, rep = layer_strip(pocket, strokes={"mouth": stroke}, spacing_m=0.00045, co_active=[])
    assert rep["self_folds"] == {}
    assert rep["driver_overlaps"] == {}
    assert rep["warnings"] == []
    assert rep["landed"]["mouth"] > 0.95
    # Visible lip crests at x = +/-12.6 mm sit at z >= -0.0018 m; interior mouth pocket sits at z <= -0.004 m.
    assert float(strip.point["position"][:, 2].min()) > -0.0020


def test_laid_stroke_separates_real_folds_from_driver_boundary_overlaps() -> None:
    line = [[-0.0126, 0.0282], [-0.007, 0.0266], [0.0, 0.0265], [0.007, 0.0266], [0.0126, 0.0282]]
    mouth_stroke: dict[str, Any] = {"points": line, "width": [0.0001, 0.0012, 0.0006, 0.0012, 0.0]}

    # Pre-existing overlapping closed-lip boundaries on the driver surface.
    closed = _lip_pocket_mesh(overlap_mm=0.5)
    closed_hits = native.intersecting_faces(closed.point["position"], packing.triangles(closed), touch=0.0)["crossing"]
    assert len(closed_hits) > 0
    strip, rep = layer_strip(closed, strokes={"mouth": mouth_stroke}, spacing_m=0.00045, co_active=[])
    assert rep["self_folds"] == {}
    assert rep["driver_overlaps"]["mouth"]["rest"] > 0
    assert rep["warnings"] == []
    assert float(strip.point["position"][:, 2].min()) > -0.0020

    # A genuinely self-crossing figure-8 stroke on the smooth region is caught in self_folds and warnings.
    loop_stroke: dict[str, Any] = {
        "points": [[-0.010, 0.035], [0.010, 0.037], [0.010, 0.033], [-0.010, 0.037]],
        "width": 0.0015,
    }
    _, loop_rep = layer_strip(closed, strokes={"loop": loop_stroke}, spacing_m=0.0005, co_active=[])
    assert loop_rep["self_folds"]["loop"]["rest"]["crossings"] > 0
    assert loop_rep["driver_overlaps"] == {}
    assert any("folds or self-crosses" in w for w in loop_rep["warnings"])


def test_layer_strip_camera_draws_and_mirrors_on_back_and_side_surfaces() -> None:
    # Back-facing quad at z = -0.05 facing -Z (normal = [0, 0, -1]) with a morph bulging along -Z.
    back = Geometry.polygons(
        [[-0.05, 0.0, -0.05], [-0.05, 0.05, -0.05], [0.05, 0.05, -0.05], [0.05, 0.0, -0.05]],
        [0, 1, 2, 3],
        4,
    ).replace(point={"morph/puff": np.tile([0.0, 0.0, -0.003], (4, 1)).astype(np.float32)})
    # Default front view cannot see the back-facing panel.
    with pytest.raises(ValueError, match="no surface faces the camera"):
        layer_strip(back, strokes={"trim": {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.003}})

    # Viewing from the back ([180, 0] or orbit_camera azimuth_deg=180) draws on -Z and lifts along -Z.
    for cam in ([180.0, 0.0], orbit_camera([0.0, 0.025, -0.05], azimuth_deg=180.0, height_m=0.1)):
        strip, rep = layer_strip(
            back,
            strokes={"trim": {"points": [[0.01, 0.025, -0.05], [0.04, 0.025, -0.05]], "width": 0.004}},
            camera=cam,
            mirror=True,
            lift_m=0.001,
        )
        assert rep["landed"]["trim"] == 1.0
        assert rep["self_folds"] == {}
        assert rep["warnings"] == []
        pos = strip.point["position"]
        # Lifted along outward -Z to z = -0.051, mirrored symmetrically across x = 0 with .L on +x and .R on -x.
        np.testing.assert_allclose(pos[:, 2], -0.051, atol=1e-5)
        np.testing.assert_allclose(strip.point["morph/puff"][:, 2], -0.003, atol=1e-5)
        left_x = pos[_part(strip, "trim.L"), 0]
        right_x = pos[_part(strip, "trim.R"), 0]
        assert float(left_x.min()) > 0.005
        assert float(right_x.max()) < -0.005
        np.testing.assert_allclose(np.sort(left_x), np.sort(-right_x), atol=1e-6)

    # Side-facing quad at x = +0.05 facing +X (normal = [1, 0, 0]).
    side_quad = Geometry.polygons(
        [[0.05, 0.0, 0.05], [0.05, 0.0, -0.05], [0.05, 0.05, -0.05], [0.05, 0.05, 0.05]],
        [0, 1, 2, 3],
        4,
    )
    side_strip, side_rep = layer_strip(
        side_quad,
        strokes={"seam": {"points": [[0.05, 0.01, 0.02], [0.05, 0.04, -0.02]], "width": 0.003}},
        camera=[90.0, 0.0],
        lift_m=0.001,
    )
    assert side_rep["landed"]["seam"] == 1.0
    assert side_rep["warnings"] == []
    np.testing.assert_allclose(side_strip.point["position"][:, 0], 0.051, atol=1e-5)


def test_layer_strip_mirror_center_and_right_curve_authoring() -> None:
    # 1. Mesh shifted to x = 100 m auto-centers its mirror plane and supports state= with shifted center.
    wall = _wall(21)
    shifted = wall.replace(point={"position": wall.point["position"] + np.array([100.0, 0.0, 0.0], dtype=np.float32)})
    shifted_strip, shifted_rep = layer_strip(
        shifted,
        strokes={"band": {"points": [[100.01, 0.02], [100.04, 0.02]], "width": 0.003, "state": "lift"}},
        mirror=True,
        lift_m=0.0005,
    )
    assert shifted_rep["landed"]["band"] == 1.0
    assert shifted_rep["warnings"] == []
    pos = shifted_strip.point["position"]
    left_x = pos[_part(shifted_strip, "band.L"), 0]
    right_x = pos[_part(shifted_strip, "band.R"), 0]
    np.testing.assert_allclose([left_x.min(), left_x.max()], [100.01, 100.04], atol=2e-5)
    np.testing.assert_allclose([right_x.min(), right_x.max()], [99.96, 99.99], atol=2e-5)

    # 2. Explicit mirror_center mirrors across a custom vertical plane.
    custom, custom_rep = layer_strip(
        wall,
        strokes={"band": {"points": [[0.02, 0.02], [0.04, 0.02]], "width": 0.003}},
        mirror=True,
        mirror_center=0.01,
        lift_m=0.0005,
    )
    assert custom_rep["landed"]["band"] == 1.0
    c_pos = custom.point["position"]
    c_left_x = c_pos[_part(custom, "band.L"), 0]
    c_right_x = c_pos[_part(custom, "band.R"), 0]
    np.testing.assert_allclose([c_left_x.min(), c_left_x.max()], [0.02, 0.04], atol=1e-5)
    np.testing.assert_allclose([c_right_x.min(), c_right_x.max()], [-0.02, 0.0], atol=1e-5)

    # 3. Authoring directly on a `.R` curve (plus child tuft) with mirror=True matches `.L` authoring symmetrically.
    sym_wall, _ = _mirror_wall()
    left_geo, left_rep = layer_strip(
        sym_wall,
        strokes={
            "blade": {
                "on": "rim.L",
                "points": [[0.1, 0.001, 0.006, 0.002], [0.9, 0.002, 0.008, 0.002]],
                "width": 0.002,
            },
            "tuft": {
                "on": "blade",
                "points": [[0.5, 0.0, 0.0, 0.0], [0.5, 0.001, 0.004, 0.001]],
                "width": [0.0016, 0.0],
            },
        },
        mirror=True,
        lift_m=0.0002,
    )
    right_geo, right_rep = layer_strip(
        sym_wall,
        strokes={
            "blade": {
                "on": "rim.R",
                "points": [[0.1, -0.001, 0.006, 0.002], [0.9, -0.002, 0.008, 0.002]],
                "width": 0.002,
            },
            "tuft": {
                "on": "blade",
                "points": [[0.5, 0.0, 0.0, 0.0], [0.5, -0.001, 0.004, 0.001]],
                "width": [0.0016, 0.0],
            },
        },
        mirror=True,
        lift_m=0.0002,
    )
    assert left_rep["warnings"] == []
    assert right_rep["warnings"] == []
    _assert_mirror_symmetric(right_geo, ("blade", "tuft"))
    for region in ("blade.L", "blade.R", "tuft.L", "tuft.R"):
        r_pts = right_geo.point["position"][_part(right_geo, region)]
        l_pts = left_geo.point["position"][_part(left_geo, region)]
        np.testing.assert_allclose(r_pts.min(axis=0), l_pts.min(axis=0), atol=1e-6, err_msg=region)
        np.testing.assert_allclose(r_pts.max(axis=0), l_pts.max(axis=0), atol=1e-6, err_msg=region)


def test_layer_strip_generic_co_active_weighted_mixes_and_arcs() -> None:
    wall = _wall(41)
    still = wall.replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = still.point["position"].astype(float)
    bulge = _wall_bulge(pos, (0.012, 0.040, 0.008, 0.016), 0.0016)
    driver = still.replace(
        point={
            "morph/upper_slides": bulge,
            "morph/lower_slides": bulge,
            "morph/flap_arc": _wall_bulge(pos, (0.012, 0.040, 0.008, 0.016), 0.0018),
        }
    )
    stroke: dict[str, Any] = {
        "trim": {"on": "rim.L", "points": [[0.15, 0.0, 0.012, 0.0024], [0.85, 0.0, 0.012, 0.0024]], "width": 0.002}
    }

    # Without co_active/arcs: only single morphs are checked, and co_active_checked is False.
    plain, plain_rep = layer_strip(driver, strokes=stroke, lift_m=0.0001)
    assert plain_rep["co_active_checked"] is False
    # With arbitrary generic morph names in co_active and arcs, weighted mixes & quadratic arcs clear cleanly.
    cleared, cleared_rep = layer_strip(
        driver,
        strokes=stroke,
        lift_m=0.0001,
        co_active=[
            ["upper_slides", "lower_slides"],
            {"upper_slides": 0.5, "flap_arc": 1.0, "lower_slides": 1.0},
        ],
        arcs=[["upper_slides", "flap_arc"]],
    )
    assert cleared_rep["co_active_checked"] is True
    assert cleared_rep["self_folds"] == {}
    assert cleared_rep["warnings"] == []
    c_tris, p_tris, d_tris = packing.triangles(cleared), packing.triangles(plain), packing.triangles(driver)
    for weights in (
        {"upper_slides": 1.0, "lower_slides": 1.0},
        {"upper_slides": 0.5, "flap_arc": 1.0, "lower_slides": 1.0},
        {"upper_slides": 0.5, "flap_arc": 1.0},
    ):
        d_pose = mixed(driver, weights).point["position"]
        assert (
            len(
                native.intersecting_faces(mixed(cleared, weights).point["position"], c_tris, d_pose, d_tris, touch=0.0)[
                    "crossing"
                ]
            )
            == 0
        ), weights
        assert (
            len(
                native.intersecting_faces(mixed(plain, weights).point["position"], p_tris, d_pose, d_tris, touch=0.0)[
                    "crossing"
                ]
            )
            > 0
        ), weights

    # Unknown morph names in co_active or arcs emit a warning rather than silently doing nothing.
    _, typo_rep = layer_strip(
        driver,
        strokes=stroke,
        lift_m=0.0001,
        co_active=[["upper_slides", "missing_morph"]],
        arcs=[["upper_slides", "missing_arc"]],
    )
    assert any("missing_morph" in w and "missing_arc" in w for w in typo_rep.get("warnings", ()))

    # Invalid arcs raise clear errors.
    with pytest.raises(TypeError, match="arcs must be a sequence"):
        layer_strip(driver, strokes=stroke, arcs="upper_slides")
    with pytest.raises(ValueError, match="distinct morph names"):
        layer_strip(driver, strokes=stroke, arcs=[["upper_slides", "upper_slides"]])


def _swept_profile(yz: Sequence[tuple[float, float]], width: float = 0.05, cols: int = 41) -> Geometry:
    x = np.linspace(-width, width, cols)
    pts_yz = np.array(yz, dtype=float)
    dists = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_yz, axis=0), axis=1))]
    samples = np.linspace(0.0, float(dists[-1]), max(2, round(dists[-1] / 0.001) + 1))
    profile = np.c_[np.interp(samples, dists, pts_yz[:, 0]), np.interp(samples, dists, pts_yz[:, 1])]
    verts = np.array([[xi, yi, zi] for yi, zi in profile for xi in x], dtype=np.float32)
    at = np.arange(len(verts)).reshape(len(profile), cols)
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1)
    return Geometry.polygons(verts, quads, 4)


def _mesh_components(geo: Geometry) -> int:
    tris = packing.triangles(geo)
    parent = list(range(len(geo.point["position"])))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in tris:
        parent[find(int(a))] = find(int(b))
        parent[find(int(b))] = find(int(c))
    return len({find(int(t[0])) for t in tris})


def _mesh_area(geo: Geometry) -> float:
    pts = geo.point["position"].astype(float)
    tris = packing.triangles(geo)
    return float(
        0.5
        * np.linalg.norm(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]), axis=1).sum()
    )


def test_laid_stroke_bridges_vertical_step_and_warns_on_undercut() -> None:
    across: dict[str, Any] = {"points": [[-0.004, -0.02], [0.0, 0.0], [0.004, 0.02]], "width": 0.003}

    # 1. Unoccluded 3 mm vertical step wall stays continuous in 1 piece with zero folds or warnings.
    step = _swept_profile([(-0.05, 0.0), (0.0, 0.0), (0.0, 0.003), (0.05, 0.003)])
    step_strip, step_rep = layer_strip(step, strokes={"s": across}, spacing_m=0.0006)
    assert _mesh_components(step_strip) == 1
    assert step_rep["landed"]["s"] == 1.0
    assert step_rep["self_folds"] == {}
    assert step_rep["warnings"] == []
    assert (
        len(
            native.intersecting_faces(
                step_strip.point["position"],
                packing.triangles(step_strip),
                step.point["position"],
                packing.triangles(step),
                touch=0.0,
            )["crossing"]
        )
        == 0
    )

    # 2. Occluded 0.5 mm undercut splits across the overhang and warns instead of staying silent.
    undercut = _swept_profile([(-0.05, 0.0), (0.0, 0.0), (-0.0005, 0.003), (0.05, 0.003)])
    undercut_strip, undercut_rep = layer_strip(undercut, strokes={"s": across}, spacing_m=0.0006)
    assert _mesh_components(undercut_strip) == 2
    assert any("broke into 2 separate pieces" in w for w in undercut_rep.get("warnings", ()))


def test_laid_stroke_drops_deep_occluded_pocket_triangles() -> None:
    # 1. 4 mm overhanging pleat: hidden underside roof must be excluded (surface area stays near visible ~129 mm^2,
    # well below the ~147 mm^2 produced if occluded triangles were expanded), and no triangle faces strongly back (-Z).
    pleat = _swept_profile(
        [
            (-0.05, 0.0),
            (0.004, 0.0),
            (0.006, 0.002),
            (0.004, 0.004),
            (0.0, 0.004),
            (-0.002, 0.006),
            (0.0, 0.008),
            (0.05, 0.008),
        ]
    )
    across: dict[str, Any] = {"points": [[-0.004, -0.02], [0.0, 0.0], [0.004, 0.02]], "width": 0.003}
    pleat_strip, pleat_rep = layer_strip(pleat, strokes={"s": across}, spacing_m=0.0006)
    assert _mesh_area(pleat_strip) * 1e6 < 135.0
    pts = pleat_strip.point["position"].astype(float)
    tris = packing.triangles(pleat_strip)
    normals = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    nz = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    assert float(nz.min()) > -0.2
    assert any("broke into 2 separate pieces" in w for w in pleat_rep.get("warnings", ()))

    # 2. Overlapping closed-lip pocket: interior mouth cavity below z = -0.001 m at x = 0 must be excluded.
    closed = _lip_pocket_mesh(overlap_mm=0.5)
    line = [[-0.0126, 0.0282], [-0.007, 0.0266], [0.0, 0.0265], [0.007, 0.0266], [0.0126, 0.0282]]
    mouth_strip, mouth_rep = layer_strip(
        closed,
        strokes={"mouth": {"points": line, "width": [0.0001, 0.0012, 0.0006, 0.0012, 0.0]}},
        spacing_m=0.00045,
        co_active=[],
    )
    assert mouth_rep["self_folds"] == {}
    assert mouth_rep["warnings"] == []
    center_pts = mouth_strip.point["position"][np.abs(mouth_strip.point["position"][:, 0]) < 0.003]
    assert float(center_pts[:, 2].min()) > -0.0005


def test_layer_strip_driver_co_active_metadata_warning_and_validation() -> None:
    # 1. face.eye_rig attaches whole["co_active"] and whole["arcs"]; layer_strip reads them automatically.
    rigged, _ = face.eye_rig(face_mask())
    eye_driver = rigged["face"]
    assert isinstance(eye_driver, Geometry)
    assert "co_active" in eye_driver.whole
    assert "arcs" in eye_driver.whole
    lash_strokes: dict[str, Any] = {
        "lash": {
            "on": "eye.L.upper",
            "points": [[0.0, 0.0, 0.0, 0.0005], [0.5, 0.0, 0.0018, 0.0022], [1.0, 0.0012, 0.0002, 0.0006]],
        }
    }
    lashes, lash_rep = layer_strip(eye_driver, strokes=lash_strokes, mirror=True, spacing_m=0.0008)
    assert lash_rep["co_active_checked"] is True
    assert lash_rep["warnings"] == []
    l_tris, f_tris = packing.triangles(lashes), packing.triangles(eye_driver)
    for combo in ({"eye.look_up.L": 1.0, "eye.wide.L": 1.0}, {"eye.angry.L": 1.0, "eye.look_up.L": 1.0}):
        assert (
            len(
                native.intersecting_faces(
                    mixed(lashes, combo).point["position"],
                    l_tris,
                    mixed(eye_driver, combo).point["position"],
                    f_tris,
                    touch=0.0,
                )["crossing"]
            )
            == 0
        ), combo

    # 2. Multi-morph custom driver without whole["co_active"] warns when strokes use on/poses and co_active=None;
    # co_active=[] silences it; attaching whole["co_active"] clears automatically without arguments.
    wall = _wall(41).replace(point={"morph/lift": None, "morph/turn.L": None, "morph/turn.R": None})
    pos = wall.point["position"].astype(float)
    bulge = _wall_bulge(pos, (0.012, 0.040, 0.008, 0.016), 0.0016)
    custom = wall.replace(point={"morph/upper_slides": bulge, "morph/lower_slides": bulge})
    trim: dict[str, Any] = {
        "trim": {"on": "rim.L", "points": [[0.15, 0.0, 0.012, 0.0024], [0.85, 0.0, 0.012, 0.0024]], "width": 0.002}
    }
    _, warn_rep = layer_strip(custom, strokes=trim, lift_m=0.0001)
    assert warn_rep["co_active_checked"] is False
    assert any("co_active" in w and "not checked" in w for w in warn_rep.get("warnings", ()))

    _, quiet_rep = layer_strip(custom, strokes=trim, lift_m=0.0001, co_active=[])
    assert quiet_rep["co_active_checked"] is False
    assert quiet_rep["warnings"] == []

    carrying = custom.replace(whole={"co_active": [["upper_slides", "lower_slides"]]})
    cleared, carried_rep = layer_strip(carrying, strokes=trim, lift_m=0.0001)
    assert carried_rep["co_active_checked"] is True
    assert carried_rep["warnings"] == []
    combo_u = {"upper_slides": 1.0, "lower_slides": 1.0}
    assert (
        len(
            native.intersecting_faces(
                mixed(cleared, combo_u).point["position"],
                packing.triangles(cleared),
                mixed(carrying, combo_u).point["position"],
                packing.triangles(carrying),
                touch=0.0,
            )["crossing"]
        )
        == 0
    )

    # 3. Perspective cameras and mirror_center without mirror=True raise clear ValueErrors.
    persp = orbit_camera([0.0, 0.0, 0.0], azimuth_deg=0.0, distance_m=2.0, fov_deg=40.0)
    with pytest.raises(ValueError, match="perspective camera"):
        layer_strip(wall, strokes={"line": {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.003}}, camera=persp)
    with pytest.raises(ValueError, match="mirror_center requires mirror=True"):
        layer_strip(
            wall, strokes={"line": {"points": [[0.01, 0.02], [0.04, 0.02]], "width": 0.003}}, mirror_center=0.01
        )


def test_layer_seat_uses_symmetric_quad_normals() -> None:
    pts = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]]
    cube = Geometry.polygons(pts, quads, 4)
    cube = cube.replace(corner={"normal": np.zeros((len(cube.corner["point"]), 3), dtype=np.float32)})
    driver = Geometry.polygons([[-5, -5, -2], [5, -5, -2], [5, 5, -2], [-5, 5, -2]], [[0, 1, 2, 3]], 4)
    seated, _ = layer_seat(cube, driver, axis=[0, 0, 1], clearance=0.5)
    expected = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    np.testing.assert_allclose(seated.corner["normal"], expected[seated.corner["point"]], atol=1e-6)
