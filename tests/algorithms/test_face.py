import itertools
import json
import re
from typing import Any

import numpy as np
import pytest

from kata.algorithms import expression, face, layer, mesh, rig, shape, skin
from kata.core import algorithm, packing
from kata.core.value import Data, Geometry, Skeleton
from kata.io.export import names as export_names
from kata.kernels import native
from tests.algorithms.face_fixtures import COLUMNS, face_mask
from tests.algorithms.strokes import off_skin, spans

EYES: dict[str, Any] = {
    "iris_width": 0.60,
    "iris_height": 0.625,
    "iris_out": -0.05,
    "iris_up": 0.072,
    "iris_depth": 0.071,
    "iris_recess": 0.016,
    "pupil_width": 0.14,
    "pupil_height": 0.205,
    "lid_follow": {"upper": 0.48, "lower": 0.48},
    "anatomy": {
        "lid_radius": 1.0,
        "iris_flatten": 1.0,
        "iris_side_wrap": [0.0, 0.55],
        "lid_flare": 2.0,
        "iris_slope": [0.0, 0.0],
    },
    "sclera_depth": 0.091,
    "lid_inset": 0.011,
    "lid_depth": 0.012,
    "concavity": 0.0,
    "sclera_flare": 1.035,
}
RIG: dict[str, Any] = {
    "part": "head.face",
    "features": {
        "eye.L": {"marks": ["eye.L.upper", "eye.L.lower"], "iris": "eye.L.iris"},
        "eye.R": {"marks": ["eye.R.upper", "eye.R.lower"], "iris": "eye.R.iris"},
        "mouth": {"marks": ["mouth.upper", "mouth.lower"]},
        "brow.L": {"regions": [["brow", "brow.L"]], "frame": "eye.L"},
        "brow.R": {"regions": [["brow", "brow.R"]], "frame": "eye.R"},
        "nose": {"marks": ["nose.tip"], "frame": "mouth"},
    },
    "measured": ["eye.L", "eye.R", "mouth", "brow.L", "brow.R", "nose"],
    "spans": {"eye_gap": ["eye.L", "eye.R"]},
    "expressions": {
        "neutral": {},
        "eye.half": {"eye.half": 1},
        "eye.blink": {"eye.blink": 1},
        "eye.blink.L": {"eye.blink.L": 1},
        "eye.blink.R": {"eye.blink.R": 1},
        "eye.smile": {"eye.smile": 1},
        "mouth.aa": {"mouth.aa": 1},
    },
    "closures": {
        "eye.blink": ["eye.L", "eye.R"],
        "eye.blink.L": ["eye.L"],
        "eye.blink.R": ["eye.R"],
        "eye.smile": ["eye.L", "eye.R"],
    },
    "closure": 0.25,
    "iterations": 32,
}


@pytest.fixture(scope="module")
def head() -> Geometry:
    return face_mask()


def test_rig_keeps_quads_regions_and_stable_landmarks(head: Geometry) -> None:
    assert {"eye_rig", "eye_layers", "eye_gaze"} <= {name for name, _ in algorithm.TABLE}
    assert {"eye_fit", "face_measure"} <= algorithm.QUERIES.keys()
    g = face.eye_rig(head, design=EYES)[0]["face"]
    assert isinstance(g, Geometry)
    assert np.all(g.face["size"] == 4)
    np.testing.assert_array_equal(g.face["id"], head.face["id"])
    for name in ("region/nose", "region/skin"):
        np.testing.assert_array_equal(g.face[name], head.face[name])
    # The fixture numbers its lid points as the rig does.
    assert g.whole["landmarks"].keys() == head.whole["landmarks"].keys()
    anchors = list(g.whole["landmarks"].values())
    rows = packing.anchor_rows(g, anchors)
    for anchor, row in zip(anchors, rows, strict=True):
        assert set(anchor) == {"face", "triangle", "barycentric"}
        assert anchor["face"] == int(g.face["id"][row["face"] // 2])
        assert anchor["triangle"] == row["face"] % 2


def test_corners_can_be_named_by_place(head: Geometry) -> None:
    marks = dict(head.whole["landmarks"])
    corners = {name: marks.pop(name) for name in ("eye.L.inner", "eye.L.outer", "eye.R.inner", "eye.R.outer")}
    bare = head.replace(whole={"landmarks": {"chin": marks["chin"]} if "chin" in marks else {}})
    with pytest.raises(ValueError, match=r"missing head.face landmark eye\.L\.inner; set it with mesh\.set_landmarks"):
        face.eye_rig(bare)
    triangles = packing.triangles(head)
    rows = packing.anchor_rows(head, corners.values())
    at = {
        name: head.point["position"][triangles[row["face"]][np.argmax(row["barycentric"])]] + [0, 0, 1e-3]
        for name, row in zip(corners, rows, strict=True)
    }
    named, report = mesh.set_landmarks(bare, points={name: place.tolist() for name, place in at.items()})
    expected = face.eye_rig(head)[0]["face"]
    np.testing.assert_array_equal(face.eye_rig(named)[0]["face"].point["position"], expected.point["position"])
    assert report["distance_m"].keys() == corners.keys()
    assert not report["warnings"]
    inside, _ = mesh.set_landmarks(named, points={"eye.L.inner": [0.0, 0.0, 1.0]})
    with pytest.raises(ValueError, match=r"landmark eye\.L\.inner is not on an open edge"):
        face.eye_rig(inside)


def _rim(g: Geometry, side: str, edge: str, state: str | None = None) -> np.ndarray[Any, Any]:
    """The points of one lid at rest or in a state, inner to outer."""
    names = sorted(name for name in g.whole["landmarks"] if name.startswith(f"eye.{side}.{edge}."))
    rows = packing.anchor_rows(g, [g.whole["landmarks"][name] for name in names])
    vertices = [int(packing.triangles(g)[row["face"], np.argmax(row["barycentric"])]) for row in rows]
    shift = g.point[f"morph/{state}.{side}"] if state else 0
    return np.asarray((g.point["position"] + shift)[vertices], dtype=float)


def test_a_face_alone_is_enough_and_keeps_its_lids(head: Geometry) -> None:
    bare = {k: v for k, v in head.whole["landmarks"].items() if not k.startswith(("eye.L.upper", "eye.L.lower"))}
    values, _ = face.eye_rig(head.replace(whole={"landmarks": bare}))
    g, expressions = values["face"], values["expressions"]
    assert isinstance(g, Geometry)
    assert isinstance(expressions, Data)
    np.testing.assert_array_equal(g.point["position"], head.point["position"])
    # The rig names the lid edges itself, on the points the fixture had them on.
    np.testing.assert_allclose(_rim(g, "L", "upper", "eye.blink")[0], _rim(g, "L", "lower", "eye.blink")[0])
    assert {"eye.blink", "eye.half", "eye.smile", "eye.look_up"} <= expressions.value.keys()
    assert "slot" not in expressions.value["eye.blink"]["morphs"][0]
    layers, _ = face.eye_layers(g, values["skeleton"])
    assert set(layers) == {"iris", "pupil", "highlight", "cornea", "sclera", "lid", "lid_shadow"}


def test_the_report_gives_the_lines_back_as_lids_takes_them(head: Geometry) -> None:
    line = [[0.024, 0.006], [0.038, 0.002], [0.053, 0.008]]
    drawn = {"eye.blink": line, "eye.sleepy.R": {"upper": [[-x, y + 0.008] for x, y in line]}, "nap": line}
    values, report = face.eye_rig(head, lids=drawn)
    assert {"rest", "eye.blink", "eye.sad", "eye.sleepy.R", "nap"} <= report["lids"].keys()
    # A state is an expression whatever it is called.
    assert {"nap", "nap.L", "eye.sleepy.R"} <= values["expressions"].value.keys()
    again, _ = face.eye_rig(head, lids=report["lids"])
    for name, shift in values["face"].point.items():
        if name.startswith("morph/"):
            assert float(np.abs(shift - again["face"].point[name]).max()) < 2.5e-4, name
    np.testing.assert_array_equal(again["face"].point["position"], values["face"].point["position"])


def test_the_resting_lids_are_drawn_like_any_state_and_the_iris_stays_where_it_was_put(head: Geometry) -> None:
    box = [0.029, -0.002, 0.045, 0.026]
    rest = {
        "upper": [[0.024, 0.012], [0.030, 0.024], [0.038, 0.027], [0.046, 0.024], [0.0525, 0.014]],
        "lower": [[0.024, 0.012], [0.031, 0.003], [0.039, 0.001], [0.047, 0.004], [0.0525, 0.014]],
    }
    values, report = face.eye_rig(
        head,
        design={"iris_box": box},
        lids={"rest": rest, "rest.R": {"upper": [[-x, y + 0.002] for x, y in rest["upper"]]}},
    )
    g = values["face"]
    for edge, line in rest.items():
        rim = _rim(g, "L", edge)
        np.testing.assert_allclose(rim[[0, -1], :2], [line[0], line[-1]], atol=1e-6)
        inner = [np.abs(rim[:, :2] - point).sum(axis=1).min() for point in line[1:-1]]
        assert max(inner) < 2e-3
        assert np.interp(line[2][0], rim[:, 0], rim[:, 1]) == pytest.approx(line[2][1], abs=3e-4)
    # The skin around goes along, less the further it is, and none far away.
    moved = np.linalg.norm(g.point["position"] - head.point["position"], axis=1)
    before = np.r_[_rim(head, "L", "upper"), _rim(head, "L", "lower")]
    away = np.linalg.norm(head.point["position"][:, None] - before, axis=2).min(axis=1)
    near = [moved[(away > a) & (away < b)].mean() for a, b in ((1e-4, 8e-3), (8e-3, 16e-3))]
    assert moved.max() > near[0] > near[1] > 1e-4
    left = head.point["position"][:, 0] > 0
    assert not moved[left & (np.linalg.norm(head.point["position"] - before.mean(axis=0), axis=1) > 0.05)].any()
    right = _rim(g, "R", "upper")
    assert right[:, 1].max() == pytest.approx(0.029, abs=3e-4)
    # The lower lid of the right eye had no line and went along with the corners.
    np.testing.assert_allclose(_rim(g, "R", "lower")[0], right[0])
    layers, _ = face.eye_layers(g, values["skeleton"], roles=["iris"])
    left = layers["iris"].point["position"]
    left = left[left[:, 0] > 0]
    np.testing.assert_allclose([*left.min(axis=0)[:2], *left.max(axis=0)[:2]], box, atol=1e-4)
    assert {"rest.L", "rest.R"} <= report["lids"].keys()
    for bad, words in (
        (rest["upper"], "is open"),
        ({"upper": rest["lower"], "lower": rest["upper"]}, "above"),
        ({"upper": rest["upper"], "lower": [[0.03, 0.0], *rest["lower"][1:]]}, "inner corner"),
    ):
        with pytest.raises(ValueError, match=words):
            face.eye_rig(head, lids={"rest": bad})


def test_resting_lids_that_cross_are_told(head: Geometry) -> None:
    upper = [[0.024, 0.012], [0.030, 0.024], [0.038, 0.027], [0.046, 0.024], [0.0525, 0.014]]
    lower = [[0.024, 0.012], [0.031, 0.003], [0.039, 0.001], [0.047, 0.004], [0.0525, 0.014]]
    _, report = face.eye_rig(head, lids={"rest": {"upper": upper, "lower": lower}})
    assert not any("cross" in text for text in report.get("warnings", ()))
    upper[1] = [0.028, 0.004]
    _, report = face.eye_rig(head, lids={"rest": {"upper": upper, "lower": lower}})
    (warning,) = [text for text in report["warnings"] if "cross at rest" in text]
    assert warning.startswith("eye.L/R lids")


def test_the_face_keeps_its_eyes_when_it_is_joined_to_the_rest_of_the_head(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design={"iris_width": 0.4})
    ball = Geometry.polygons([[0, 0.2, 0], [0.01, 0.2, 0], [0, 0.21, 0]], [0, 1, 2])
    whole, _ = mesh.combine(face=values["face"], cap=ball)
    assert whole.whole["eyes"] == values["face"].whole["eyes"]
    apart, joined = (
        face.eye_layers(g, values["skeleton"], roles=["iris"])[0]["iris"].point["position"]
        for g in (values["face"], whole)
    )
    np.testing.assert_allclose(joined, apart, atol=1e-6)


def test_eyes_are_made_again_on_a_face_that_has_them(head: Geometry) -> None:
    line = [[0.024, 0.006], [0.038, 0.002], [0.053, 0.008]]
    rest = {"upper": [[0.024, 0.012], [0.038, 0.027], [0.0525, 0.014]]}
    first, _ = face.eye_rig(head, design={"turn_deg": 10}, lids={"eye.blink": line, "eye.blink.R": None})
    # Wherever the face went meanwhile, its lines went along.
    moved = shape.transform(first["face"], matrix=[[2, 0, 0, 0], [0, 2, 0, 1], [0, 0, 2, 0], [0, 0, 0, 1]])
    back = shape.transform(moved, matrix=[[0.5, 0, 0, 0], [0, 0.5, 0, -0.5], [0, 0, 0.5, 0], [0, 0, 0, 1]])
    again, report = face.eye_rig(back, first["skeleton"], lids={"rest": rest})
    fresh, _ = face.eye_rig(head, design={"turn_deg": 10}, lids={"rest": rest, "eye.blink": line, "eye.blink.R": None})
    assert report["design"]["turn_deg"] == 10
    assert again["face"].point.keys() == fresh["face"].point.keys()
    assert "morph/eye.blink.R" not in again["face"].point
    for name, values in fresh["face"].point.items():
        np.testing.assert_allclose(again["face"].point[name], values, atol=2e-6, err_msg=name)
    # What the face brought along is its author's: it stays, closes where it closed, and the report says so.
    own = first["face"].replace(whole={"eyes": None})
    kept, report = face.eye_rig(own, first["skeleton"], lids={"rest": rest, "eye.smile": line})
    before, after = (_rim(g, "L", "upper", "eye.blink") for g in (first["face"], kept["face"]))
    np.testing.assert_allclose(after, before, atol=1e-6)
    (warning,) = [text for text in report["warnings"] if "stay as the face has them" in text]
    assert "eye.blink.L" in warning
    assert "eye.smile" not in warning


def test_lines_and_regions_keep_their_names(head: Geometry) -> None:
    corners = head.corner["point"].reshape(-1, 4)
    pairs = np.unique(np.sort(np.stack([corners, np.roll(corners, -1, axis=1)], axis=2).reshape(-1, 2)), axis=0)
    seam = np.arange(len(pairs)) % 7 == 0
    named = head.replace(edge={"point": pairs, "region/seam": seam}, face={"region/cheek": head.face["id"] % 3 == 0})
    g = face.eye_rig(named)[0]["face"]
    assert isinstance(g, Geometry)

    def line(g: Geometry) -> set[tuple[int, ...]]:
        ends = g.point["id"][g.edge["point"][g.edge["region/seam"]]]
        return {tuple(sorted(pair)) for pair in ends.tolist()}

    assert line(g) == line(named)
    assert len(line(g)) == seam.sum()
    np.testing.assert_array_equal(g.face["region/cheek"], named.face["region/cheek"])


def test_a_corner_named_beside_a_point_of_the_rim_means_that_point(head: Geometry) -> None:
    # As a landmark lies after the face was subdivided and moved on: inside a face at the rim.
    marks = dict(head.whole["landmarks"])
    for name in ("eye.L.inner", "eye.L.outer"):
        weights = 0.7 * np.asarray(marks[name]["barycentric"], dtype=float) + 0.1
        marks[name] = {**marks[name], "barycentric": weights.tolist()}
    beside, _ = face.eye_rig(head.replace(whole={"landmarks": marks}))
    exact, _ = face.eye_rig(head)
    for name, values in exact["face"].point.items():
        np.testing.assert_array_equal(beside["face"].point[name], values, err_msg=name)


def test_what_was_changed_by_hand_stays_until_its_line_is_drawn_anew(head: Geometry) -> None:
    line = [[0.024, 0.006], [0.038, 0.002], [0.053, 0.008]]
    first, report = face.eye_rig(head)
    assert "by hand" not in str(report)
    key, points = "morph/eye.smile.L", head.point["position"]
    near = np.linalg.norm(points - _rim(first["face"], "L", "upper")[3], axis=1)[:, None]
    bump = np.exp(-((near / 0.01) ** 2)) * [0.0, 0.0, 0.003]
    sculpted = first["face"].replace(point={key: first["face"].point[key] + bump})
    # Another line, the lines of the report given back, and once more on what came out.
    again, told = face.eye_rig(sculpted, first["skeleton"], lids={"eye.blink": line})
    fresh, _ = face.eye_rig(head, lids={"eye.blink": line})
    for run in (
        again["face"],
        face.eye_rig(sculpted, first["skeleton"], lids={**report["lids"], "eye.blink": line})[0]["face"],
        face.eye_rig(again["face"], first["skeleton"])[0]["face"],
    ):
        np.testing.assert_allclose(run.point[key], fresh["face"].point[key] + bump, atol=1.5e-4)
        np.testing.assert_allclose(run.point["morph/eye.blink.L"], fresh["face"].point["morph/eye.blink.L"], atol=3e-6)
    (warning,) = [text for text in told["warnings"] if "by hand" in text]
    assert warning.startswith("eye.smile.L were changed")
    # A face that was only made larger has nothing changed by hand; one changed and made larger keeps it, as large.
    double = [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]
    _, told = face.eye_rig(shape.transform(first["face"], matrix=double), first["skeleton"])
    assert "by hand" not in str(told)
    larger, told = face.eye_rig(shape.transform(sculpted, matrix=double), first["skeleton"])
    assert "eye.smile.L were changed" in str(told["warnings"])
    plain = 2 * first["face"].point[key]
    np.testing.assert_allclose(larger["face"].point[key], plain + 2 * bump, atol=2e-5)
    # A face that was pulled into another shape since: the smile still closes, with what was sculpted on top.
    near = np.linalg.norm(points - _rim(first["face"], "L", "upper").mean(axis=0), axis=1)[:, None]
    pull = np.exp(-((near / 0.014) ** 2)) * [0.0, 0.003, 0.0]
    pulled, told = face.eye_rig(sculpted.replace(point={"position": points + pull}), first["skeleton"])
    anew, _ = face.eye_rig(head.replace(point={"position": points + pull}))
    np.testing.assert_allclose(pulled["face"].point[key], anew["face"].point[key] + bump, atol=3e-6)
    assert "eye.smile.L were changed" in str(told["warnings"])
    # Every morph changed at once, also on a face made larger since.
    names = first["face"].whole["eyes"]["morphs"]
    keys = [f"morph/{name}" for name in names]
    every = first["face"].replace(point={one: first["face"].point[one] + bump for one in keys})
    for g, size in ((every, 1), (shape.transform(every, matrix=double), 2)):
        again, _ = face.eye_rig(g, first["skeleton"])
        for one in keys:
            np.testing.assert_allclose(again["face"].point[one], g.point[one], atol=5e-5 * size**2, err_msg=one)
    # With other points than it had, or more, there is nothing to compare them with.
    g = first["face"]
    more = {name: np.concatenate([values, values[-1:]]) for name, values in g.point.items()}
    more["id"] = np.r_[g.point["id"], np.uint64(1 << 40)]
    ball = Geometry.polygons([[0, 0.2, 0], [0.01, 0.2, 0], [0, 0.21, 0]], [0, 1, 2])
    for other in (
        mesh.combine(face=sculpted, cap=ball)[0],
        Geometry(point=more, corner=g.corner, face=g.face, edge=g.edge, whole=g.whole),
    ):
        _, told = face.eye_rig(other, first["skeleton"])
        assert "before the points of the face were changed" in str(told["warnings"])
    # One that does not say what the step had made of it cannot tell, and says so.
    unnoted = {name: value for name, value in sculpted.whole["eyes"].items() if name != "made"}
    older, told = face.eye_rig(sculpted.replace(whole={"eyes": unnoted}), first["skeleton"])
    np.testing.assert_allclose(older["face"].point[key], first["face"].point[key], atol=3e-6)
    assert "what was changed by hand in their morphs is made anew" in str(told["warnings"])
    # The line drawn anew is what counts.
    drawn, told = face.eye_rig(sculpted, first["skeleton"], lids={"eye.smile": line})
    fresh, _ = face.eye_rig(head, lids={"eye.smile": line})
    np.testing.assert_allclose(drawn["face"].point[key], fresh["face"].point[key], atol=3e-6)
    assert "take the place of what was changed by hand in eye.smile.L" in str(told["warnings"])


def test_a_face_of_any_size_that_nobody_changed_is_as_it_was(head: Geometry) -> None:
    first, _ = face.eye_rig(head)
    keys = [f"morph/{name}" for name in first["face"].whole["eyes"]["morphs"]]
    for size in (2, 10):
        scale = np.diag([size, size, size, 1.0]).tolist()
        again, told = face.eye_rig(shape.transform(first["face"], matrix=scale), first["skeleton"])
        fresh, _ = face.eye_rig(shape.transform(head, matrix=scale))
        assert "by hand" not in str(told)
        for one in keys:
            np.testing.assert_allclose(
                again["face"].point[one], fresh["face"].point[one], atol=2e-6 * size, err_msg=one
            )
        # What the step makes of a large face is noted as well as of a small one.
        assert "by hand" not in str(face.eye_rig(fresh["face"], fresh["skeleton"])[1])


def test_a_pivot_of_its_own_keeps_the_iris_in_or_says_what_would(head: Geometry) -> None:
    def rigged(pivot: list[float] | None, turn: float = 15) -> tuple[dict[str, Any], list[str]]:
        anatomy = {"anatomy": {"pivot": pivot}} if pivot else {}
        values, report = face.eye_rig(head, design={"turn_deg": turn} | anatomy)
        return values, report.get("warnings", [])

    width = float(np.ptp([_rim(head, "L", edge)[:, 0] for edge in ("upper", "lower")]))
    _, plain = rigged(None)
    assert not any("comes out" in text for text in plain)
    _, warnings = rigged([-0.83, -0.04, -1.68])
    (warning,) = [text for text in warnings if "comes out under the skin" in text]
    (leak,) = [text for text in warnings if "through the skin at eye.blink" in text]
    assert leak.startswith("eye.L/R ")
    assert "(100%, yaw " in leak
    assert ", pitch " in leak
    nearer, middle = (re.search(rf"{words} (\[.*?\])", warning) for words in ("pivot of", "ball at"))
    turn = re.search(r"turn_deg of (\d+)", warning)
    assert nearer
    assert middle
    assert turn
    assert -1.68 < json.loads(nearer[1])[2] < json.loads(middle[1])[2]
    # The turn is the largest whole one that needs no more than half of what the eye may sink.
    sunk = []
    for angle in (0.01, float(turn[1]), float(turn[1]) + 1):
        _, report = face.eye_rig(head, design={"turn_deg": angle, "anatomy": {"pivot": [-0.83, -0.04, -1.68]}})
        sunk.append(max(one["actual"] for one in report["readings"]["effects"] if "setback" in one["name"]) / 1000)
    assert sunk[1] - sunk[0] < 0.03 * width < sunk[2] - sunk[0]
    # The middle is where the eye turns without one.
    ball, stated = (rigged(one)[0]["skeleton"].joint["translation"][1] for one in (None, json.loads(middle[1])))
    np.testing.assert_allclose(stated, ball, atol=0.012 * width)
    # Whatever it says helps.
    for pivot, angle in (
        (json.loads(middle[1]), 15),
        (json.loads(nearer[1]), 15),
        ([-0.83, -0.04, -1.68], float(turn[1])),
    ):
        values, told = rigged(pivot, angle)
        assert not any("comes out" in text or "protrude" in text for text in told), (pivot, angle)
        # What the eye turns about is what was asked for.
        other, _ = rigged([pivot[0], pivot[1], pivot[2] + 0.1], angle)
        at, ahead = (one["skeleton"].joint["translation"][1] for one in (values, other))
        np.testing.assert_allclose(ahead - at, [0, 0, 0.1 * width], atol=1e-5)


def test_an_iris_with_a_pivot_of_its_own_lies_under_the_lids_as_they_follow_it_or_is_told_of(head: Geometry) -> None:
    width = float(np.ptp([_rim(head, "L", edge)[:, 0] for edge in ("upper", "lower")]))
    for pivot, fits in (([-0.5, -0.2, -0.9], True), ([-0.55, -0.35, -1.2], False)):
        design = {"turn_deg": 15, "lid_follow": {"upper": 1.0, "lower": 1.0}, "anatomy": {"pivot": pivot}}
        values, report = face.eye_rig(head, design=design)
        skeleton = values["skeleton"]
        iris = face.eye_layers(values["face"], skeleton, roles=["iris"])[0]["iris"]
        under = []
        for yaw, pitch in itertools.product((-15, 0, 15), repeat=2):
            gaze = face.eye_gaze(skeleton, values["expressions"], yaw=yaw, pitch=pitch)
            bones = rig.pose_skeleton(skeleton, pose=gaze)
            turned, lids = (skin.pose_skin(one, bones, pose=gaze, rest=skeleton) for one in (iris, values["face"]))
            behind = turned.point["position"].astype(float) - [0, 0, 0.03]
            hits = mesh.ray_hits(lids, origins=behind, directions=np.tile([0, 0, 1.0], (len(behind), 1)))
            under.append(float(hits["distance"].min()) - 0.03)
        # No deeper than it has to be either: the skin over it is as thick as a lid where it comes closest.
        assert (min(under) == pytest.approx(report["design"]["lid_depth"] * width, rel=0.03)) == fits
        assert ("comes out under the skin" in str(report.get("warnings"))) == (not fits)


def test_the_white_makes_room_for_an_iris_with_a_pivot_of_its_own(head: Geometry) -> None:
    values, report = face.eye_rig(
        head, design={"turn_deg": 6, "sclera_depth": 0.091, "anatomy": {"pivot": [-0.5, 0, -0.7]}}
    )
    g, skeleton = values["face"], values["skeleton"]
    layers, _ = face.eye_layers(g, skeleton, roles=["iris", "sclera"])
    for look in ({"yaw": 6}, {"yaw": -6}, {"pitch": 6}, {"pitch": -6}):
        gaze = face.eye_gaze(skeleton, values["expressions"], **look)
        turned = skin.pose_skin(layers["iris"], rig.pose_skeleton(skeleton, pose=gaze), pose=gaze, rest=skeleton)
        at = turned.point["position"].astype(float)
        hits = mesh.ray_hits(layers["sclera"], origins=at, directions=np.tile([0, 0, 1.0], (len(at), 1)))
        assert len(hits["ray"]) == 0, look
    (told,) = [one for one in report["readings"]["effects"] if one["name"] == "white moved back for the pivot"]
    assert 0 < told["actual"] < 1


def test_a_scar_over_the_eye_is_one_line_when_it_is_shut(head: Geometry) -> None:
    values, rig_report = face.eye_rig(head)
    g = values["face"]
    x = 0.038
    shut = _rim(g, "L", "upper", "eye.blink")
    y = float(np.interp(x, shut[:, 0], shut[:, 1]))
    line = [[x, y + 0.02], [x, y], [x, y - 0.015]]
    stroke = {"points": line, "width": 0.002, "state": "eye.blink.L"}
    scar, report = layer.layer_strip(g, strokes={"scar": stroke}, lift_m=2e-4)
    assert report["warnings"] == []
    # One even line down the shut eye, as it was drawn, and none over the open one.
    shown = spans(scar, x=x, state="eye.blink.L")
    np.testing.assert_allclose((shown[0][0], shown[-1][1]), (y - 0.015, y + 0.02), atol=1.5e-4)
    # It stands off each lid the way that faces, so a hair is open between them.
    assert all(
        after[0] - before[1] - rig_report["design"]["seal_gap_m"] < 1.2e-4
        for before, after in itertools.pairwise(shown)
    )
    upper, lower = (_rim(g, "L", edge) for edge in ("upper", "lower"))
    below, above = spans(scar, x=x)
    rims = [np.interp(x, edge[:, 0], edge[:, 1]) for edge in (lower, upper)]
    np.testing.assert_allclose((below[1], above[0]), rims, atol=1.5e-4)
    for state in (None, "eye.blink.L", "eye.smile.L"):
        assert off_skin(scar, g, state).max() < 2.2e-4
    # A slanting one ends right along the edge of each lid.
    wide = {"points": [[x - 0.003, y + 0.02], [x, y], [x + 0.003, y - 0.015]], "width": 0.004, "state": "eye.blink.L"}
    scar, _ = layer.layer_strip(g, strokes={"scar": wide}, lift_m=2e-4)
    place = scar.point["position"].astype(float)
    for edge, way in ((upper, 1), (lower, -1)):
        above = way * (place[:, 1] - np.interp(place[:, 0], edge[:, 0], edge[:, 1]))
        near = np.sort(above[np.abs(above) < 0.003])
        assert -1e-4 < near[0] <= near[2] < 1e-4


def test_closed_lids_cover_the_iris_or_say_where_it_shows(head: Geometry) -> None:
    tall = [0.029, -0.006, 0.047, 0.022]
    low = [[0.024, 0.003], [0.031, -0.002], [0.039, -0.004], [0.047, -0.002], [0.053, 0.004]]
    values, report = face.eye_rig(head, design={"iris_box": tall}, lids={"eye.blink": low})
    layers, _ = face.eye_layers(values["face"], values["skeleton"], roles=["iris"])
    g = values["face"]
    shut = g.replace(point={"position": g.point["position"] + g.point["morph/eye.blink.L"]})
    iris = layers["iris"].point["position"].astype(float)
    iris = iris[iris[:, 0] > 0]
    hits = mesh.ray_hits(shut, origins=np.c_[iris[:, :2], np.ones(len(iris))], directions=[[0, 0, -1.0]] * len(iris))
    front = np.full(len(iris), -np.inf)
    np.maximum.at(front, hits["ray"], 1 - hits["distance"])
    assert (iris[:, 2] < front).all()
    assert not any("protrude" in text for text in report.get("warnings", ()))
    # A state drawn with its depth stays on its line, and what shows through it is told once for both eyes.
    shut = _rim(g, "L", "upper", "eye.blink")
    for back in (0.0, 0.004):
        deep = [[x, y, z - back] for x, y, z in shut.tolist()]
        values, report = face.eye_rig(head, design={"iris_box": tall}, lids={"eye.blink": low, "nap": deep})
        np.testing.assert_allclose(_rim(values["face"], "L", "upper", "nap")[:, 2], shut[:, 2] - back, atol=2e-5)
        told = [text for text in report.get("warnings", ()) if "protrude" in text]
        assert len(told) == (1 if back else 0)
        assert all(text.startswith("eye.L/R ") and " at nap " in text for text in told)


def test_the_face_knows_its_design(head: Geometry) -> None:
    box = [0.026, 0.0, 0.040, 0.016]
    values, report = face.eye_rig(head, design={"iris_box": box, "turn_deg": 8})
    told, _ = face.eye_layers(values["face"], values["skeleton"], roles=["iris"])
    same, _ = face.eye_layers(values["face"], values["skeleton"], design=report["design"], roles=["iris"])
    np.testing.assert_array_equal(told["iris"].point["position"], same["iris"].point["position"])
    small, found = face.eye_layers(values["face"], values["skeleton"], design={"iris_width": 0.3}, roles=["iris"])
    assert found["changed"] == {"iris_width": 0.3}
    assert np.ptp(small["iris"].point["position"][:, 0]) < np.ptp(told["iris"].point["position"][:, 0]) - 0.003
    with pytest.raises(ValueError, match="turn_deg belongs to the lids"):
        face.eye_layers(values["face"], values["skeleton"], design={"turn_deg": 20})
    with pytest.raises(ValueError, match="no eyes yet"):
        face.eye_layers(head, values["skeleton"])


def test_what_is_written_wrong_is_told_with_what_is_right(head: Geometry) -> None:
    for given, words in (
        ({"design": {"lash": {}}}, "layer_strip"),
        ({"design": {"blink_arc": 0.1}}, "lids"),
        ({"lids": {"eye.wide": {"above": [[0.02, 0.0], [0.05, 0.0]]}}}, "upper.*lower"),
        ({"lids": {"eye.blink": 0.5}}, "one line of points"),
        ({"lids": {"eye.blink": [[-0.024, 0.0], [-0.053, 0.0]]}}, "on the left eye"),
    ):
        with pytest.raises(ValueError, match=words):
            face.eye_rig(head, **given)
    strange: Any = {"keep_rims": ("L",)}
    with pytest.raises(TypeError, match="no parameter keep_rims"):
        face.eye_rig(head, **strange)
    values, _ = face.eye_rig(head)
    with pytest.raises(ValueError, match=r"optics, socket.*layer_strip"):
        face.eye_layers(values["face"], values["skeleton"], groups=["ink"])
    with pytest.raises(ValueError, match=r"cornea.*layer_strip"):
        face.eye_layers(values["face"], values["skeleton"], roles=["upper_lash"])


def test_other_expressions_join_the_gaze_and_give_way_to_a_blink(head: Geometry) -> None:
    line = [[0.024, 0.006], [0.038, 0.002], [0.053, 0.008]]
    values, _ = face.eye_rig(head, lids={"sleepy": {"upper": line}, "eye.blink_slow": line})
    skeleton, table = values["skeleton"], values["expressions"]
    jaw = {"morphs": [{"morph": "mouth.aa", "weight": 1.0}], "joints": {"head": {"axis": [1, 0, 0], "degrees": 10}}}
    table = Data({**table.value, "mouth.aa": jaw})

    def weights(mix: dict[str, float], blink: float | tuple[float, float] = 0.0) -> dict[str, float]:
        found: dict[str, float] = face.eye_gaze(skeleton, table, mix=mix, blink=blink).value["expressions"]
        return found

    assert weights(mix={"eye.smile": 0.5}) == {"eye.smile": 0.5}
    assert weights(mix={"eye.smile": 1}, blink=0.25)["eye.smile"] == 0.75
    assert weights(mix={"eye.smile": 1}, blink=1) == {"eye.blink": 1}
    wink = weights(mix={"eye.smile": 1}, blink=(1, 0))
    assert (wink.get("eye.smile.L", 0), wink["eye.smile.R"]) == (0, 1)
    assert weights(mix={"eye.smile.R": 1}, blink=(1, 0))["eye.smile.R"] == 1
    talk = face.eye_gaze(skeleton, table, blink=1, mix={"mouth.aa": 0.5}).value
    assert talk["expressions"]["mouth.aa"] == 0.5
    assert talk["joints"]["head"]["degrees"] == pytest.approx(5)
    # By what the rig made, not by name: a state called anything, and one mixed into another expression.
    assert weights(mix={"sleepy": 1}, blink=1) == {"eye.blink": 1}
    assert weights(mix={"eye.blink_slow": 1}, blink=0.5)["eye.blink_slow"] == 0.5
    mixed, _ = expression.expression_mix(table, mixes={"happy": {"eye.smile": 1, "mouth.aa": 0.5}})
    happy = face.eye_gaze(skeleton, mixed, mix={"happy": 1}, blink=(1, 0.25)).value["morphs"]
    found = {bind["morph"]: bind["weight"] for bind in happy}
    assert found["mouth.aa"] == 0.5
    assert "eye.smile.L" not in found
    assert found["eye.smile.R"] == 0.75
    pose = face.eye_gaze(skeleton, table, mix={"eye.smile": 1})
    smiled = skin.pose_skin(values["face"], rig.pose_skeleton(skeleton, pose=pose), pose=pose, rest=skeleton)
    g = values["face"]
    closed = g.point["position"] + g.point["morph/eye.smile.L"] + g.point["morph/eye.smile.R"]
    np.testing.assert_allclose(smiled.point["position"], closed, atol=1e-6)
    with pytest.raises(ValueError, match=r"eye\.grin.*eye\.smile"):
        weights(mix={"eye.grin": 1})
    for name in ("eye.blink", "eye.look_up"):
        with pytest.raises(ValueError, match="yaw, pitch and blink"):
            weights(mix={name: 1})
    # The expression that looks up turns the eyes up.
    turned = rig.pose_skeleton(skeleton, pose=Data({"joints": table.value["eye.look_up"]["joints"], "morphs": []}))
    assert (rig.world_matrices(turned)[[skeleton.names.index(f"eye.{s}") for s in "LR"], 1, 2] > 0.2).all()


def test_every_design_key_is_explained_and_has_the_default_it_says(head: Geometry) -> None:
    fields = algorithm.TABLE["eye_rig", 1].spec["parameters"]["design"]["fields"]
    _, report = face.eye_rig(head)

    def check(fields: dict[str, Any], resolved: dict[str, Any]) -> None:
        for name, entry in fields.items():
            assert entry["doc"], name
            if "fields" in entry:
                check(entry["fields"], resolved[name])
            elif entry["default"] is not None:
                assert resolved[name] == entry["default"], name

    check(fields, report["design"])
    assert report["design"].keys() <= fields.keys()


def test_lids_drawn_apart_halfway_and_for_one_eye(head: Geometry) -> None:
    rest, _ = face.eye_rig(head)
    assert isinstance(rest["face"], Geometry)
    upper = _rim(rest["face"], "L", "upper", "eye.wide")
    line = [[x, y - 0.004] for x, y, _ in upper[[0, 2, 4, 6, 8]]]
    low = [[x, y] for x, y, _ in _rim(rest["face"], "L", "lower", "eye.blink")]
    lids = {"eye.sleepy": {"upper": line}, "eye.half": low, "eye.wink.R": [[-x, y - 0.002] for x, y in low]}
    values, _ = face.eye_rig(head, lids=lids)
    g = values["face"]
    assert isinstance(g, Geometry)
    sleepy = _rim(g, "L", "upper", "eye.sleepy")
    np.testing.assert_allclose(sleepy[:, 1], np.interp(sleepy[:, 0], *np.array(line).T), atol=6e-4)
    np.testing.assert_allclose(sleepy[[0, -1], :2], [line[0], line[-1]], atol=1e-6)
    still = g.point["position"][:, 1] < min(y for _, y in low)
    assert not np.any(g.point["morph/eye.sleepy.L"][still & (g.point["position"][:, 1] < -0.02)])
    # Halfway through, blink and its arc bring the lids to the line of eye.half.
    way = 0.5 * g.point["morph/eye.blink.L"] + g.point["morph/eye.blink_arc.L"]
    halfway = _rim(g.replace(point={"morph/way.L": way}), "L", "upper", "way")
    np.testing.assert_allclose(halfway[:, 1], np.interp(halfway[:, 0], *np.array(low).T), atol=2e-4)
    right, left = (_rim(g, side, "upper", "eye.wink")[4] for side in "RL")
    assert right[1] < left[1] - 0.001
    with pytest.raises(ValueError, match="metres"):
        face.eye_rig(head, lids={"eye.blink": [[20, 76], [50, 76]]})


def test_iris_box_reads_like_a_picture(head: Geometry) -> None:
    box = [0.024, -0.006, 0.036, 0.008]
    values, report = face.eye_rig(head, design={"iris_box": box})
    assert "iris_box" not in report["design"]
    layers, _ = face.eye_layers(values["face"], values["skeleton"], roles=["iris"])
    left = layers["iris"].point["position"]
    left = left[left[:, 0] > 0]
    np.testing.assert_allclose([*left.min(axis=0)[:2], *left.max(axis=0)[:2]], box, atol=1e-4)
    with pytest.raises(ValueError, match="iris_box"):
        face.eye_rig(head, design={"iris_box": [24, -6, 36, 8]})


def test_the_eye_turns_as_far_as_it_says(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design={"turn_deg": 6})
    skeleton, expressions = values["skeleton"], values["expressions"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(expressions, Data)
    assert face.eye_gaze(skeleton, expressions, pitch=6).value["expressions"]["eye.look_up"] == pytest.approx(1)
    assert face.eye_gaze(skeleton, pitch=6).value["expressions"] == {}
    # An iris shows through the lids when it turns far, and not when it turns little.
    deep = {"anatomy": {"pivot": [0, 0, -0.4]}, "iris_depth": 0.12, "sclera_depth": 0.15}
    far, near = (face.eye_rig(head, design=deep | {"turn_deg": angle})[1].get("warnings", []) for angle in (30, 2))
    assert any("comes out under the skin" in text and "turn_deg" in text for text in far)
    assert not near


def test_layer_keys_follow_selection_even_when_geometry_is_absent(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design=EYES)
    layers, _ = face.eye_layers(values["face"], values["skeleton"], groups=["optics"])
    assert set(layers) == {"iris", "pupil", "cornea", "highlight"}
    disabled, report = face.eye_layers(values["face"], values["skeleton"], design={"glints": []}, roles=tuple(layers))
    assert disabled.keys() == layers.keys()
    assert report["empty"] == ["highlight"]
    assert not disabled["highlight"].point
    assert "region/eye.L.iris" in disabled["iris"].face
    assert all("material" not in g.face for g in layers.values())
    with pytest.raises(ValueError, match="groups or roles"):
        face.eye_layers(values["face"], values["skeleton"], roles=["iris"], groups=["socket"])


def test_gaze_pose_and_lid_follow() -> None:
    skeleton = rig.append_chains(chains=[[("left", [1, 0, 0])], [("right", [-1, 0, 0])]])
    joints = {"eye.L": "left", "eye.R": "right"}
    poses = Data({"eye.blink": {}, "eye.look_up": {}})
    pose = face.eye_gaze(skeleton, poses, pitch=15, blink=0.5, joints=joints)
    assert pose.value["expressions"] == {"eye.blink": 0.5, "eye.look_up": 0.5}
    turned = rig.pose_skeleton(skeleton, pose=pose)
    np.testing.assert_allclose(rig.world_matrices(turned)[:, 1, 2], np.sin(np.deg2rad(15)), atol=1e-6)
    aim = face.eye_gaze(skeleton, target=[0, 0, 1], joints=joints)
    axes = rig.world_matrices(rig.pose_skeleton(skeleton, pose=aim))[:, :3, 2]
    np.testing.assert_allclose(axes, np.array([[-1, 0, 1], [1, 0, 1]]) / np.sqrt(2), atol=1e-6)
    with pytest.raises(ValueError, match="target"):
        face.eye_gaze(skeleton, yaw=1, target=[1, 1, 1])


@pytest.mark.parametrize("sign", [1, -1])
def test_a_drawing_gives_screen_glints_and_the_resting_lids(head: Geometry, sign: int) -> None:
    inner, outer = 100 - sign * 50, 100 + sign * 50
    upper, lower = [(inner, 50), (100, 20), (outer, 50)], [(inner, 50), (100, 80), (outer, 50)]
    side = {"width_px": 200, "rim_px": {"upper": [40, 32, 60], "lower": [40, 41, 60]}}
    corners = [[sign * 0.024, 0.008, 0.07], [sign * 0.053, 0.008, 0.06]]
    fit = face.eye_fit(
        upper,
        lower,
        iris=[70, 20, 130, 80],
        glints=[[82, 44, 88, 48]],
        profile=side,
        corners=corners,
        prior=EYES,
    )
    assert fit["design"]["glints"][0]["x"] == pytest.approx(-0.5)
    assert fit["t"]["upper"] == pytest.approx([0, 0.5, 1])
    # The middle of the upper lid stands 8 of 200 pixels in front of the corner, on an eye 29 mm wide.
    ((name, lines),) = fit["lids"].items()
    assert name == ("rest" if sign > 0 else "rest.R")
    assert lines["upper"][1] == pytest.approx([sign * 0.0385, 0.008 + 0.3 * 0.029, 0.07 + 0.04 * 0.029])
    values, _ = face.eye_rig(head, lids=fit["lids"], design=fit["design"])
    rim = _rim(values["face"], "L" if sign > 0 else "R", "upper")
    np.testing.assert_allclose(rim[:, 2].max(), 0.07 + 0.04 * 0.029, atol=2e-4)
    with pytest.raises(ValueError, match="corner"):
        face.eye_fit(upper, lower[::-1])
    with pytest.raises(ValueError, match="width_px"):
        face.eye_fit(upper, lower, profile={"rim_px": side["rim_px"]})
    with pytest.raises(ValueError, match="3 numbers"):
        face.eye_fit(upper, lower, profile=side, corners=[p[:2] for p in corners])


def test_measure_reports_absent_features_and_controls(head: Geometry) -> None:
    report = face.face_measure({"head.face": head}, rig=RIG, samples={"rest": {}, "bad": {"missing": 1}})
    assert "brow.L" in report["missing_features"]
    assert "eye.L" in report["expressions"]["rest"]["features"]
    assert report["missing"] == ["bad"]
    with pytest.raises(ValueError, match=r"iris|brow|region"):
        face.face_measure({"head.face": head}, rig=RIG, strict=True)


@pytest.mark.gpu
def test_travel_skins_the_iris(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design=EYES)
    layers, _ = face.eye_layers(values["face"], values["skeleton"], roles=["iris"])
    parts = {"head.face": values["face"], "eye.iris": layers["iris"]}
    measured = face.face_measure(
        parts,
        rig=RIG,
        skeleton=values["skeleton"],
        expressions=values["expressions"],
        samples={},
        measure_travel=True,
        pitch_deg=10,
    )
    assert measured["eyes"]["L"]["iris_travel"]["degrees"] == 10


def test_measure_without_skeleton_uses_rest_positions(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design=EYES, joints={"head": "root", "eye.L": "left", "eye.R": "right"})
    assert set(values["skeleton"].names) == {"root", "left", "right"}
    parts = {"head.face": values["face"], "highlight": Geometry()}
    result = face.face_measure(parts, rig=RIG, samples={"rest": {}})
    assert result["expressions"]["rest"]["features"]["mouth"]["width"] > 0
    with pytest.raises(ValueError, match="skeleton"):
        face.face_measure(parts, rig=RIG, measure_travel=True)


def test_eye_layers_disabled_role_not_delivered_and_nan_validation(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design=EYES)
    disabled, report = face.eye_layers(
        values["face"], values["skeleton"], design={"glints": []}, roles=["iris", "highlight"]
    )
    assert report["empty"] == ["highlight"]
    assert disabled["highlight"].whole.get("deliver") is False

    # eye_gaze rejects NaN/inf forward_axis, target, yaw, pitch, and pitch_scale_deg.
    skeleton = rig.append_chains(chains=[[("eye.L", [1, 0, 0])], [("eye.R", [-1, 0, 0])]])
    with pytest.raises(ValueError, match="finite"):
        face.eye_gaze(skeleton, forward_axis=[float("nan"), 0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        face.eye_gaze(skeleton, target=[float("inf"), 0.0, 1.0])
    with pytest.raises(ValueError, match="pitch_scale_deg"):
        face.eye_gaze(skeleton, pitch_scale_deg=float("nan"))
    with pytest.raises(ValueError, match="pitch_scale_deg"):
        face.eye_gaze(skeleton, pitch_scale_deg=float("inf"))
    with pytest.raises(ValueError, match=r"yaw.*finite"):
        face.eye_gaze(skeleton, yaw=float("nan"))

    # eye_fit rejects non-finite depth calibration, non-finite boxes, and zero/NaN iris diameter for glints.
    upper = [(0, 50), (50, 20), (100, 50)]
    lower = [(0, 50), (50, 80), (100, 50)]
    with pytest.raises(ValueError, match="width_px"):
        face.eye_fit(upper, lower, profile={"width_px": float("nan")})
    with pytest.raises(ValueError, match="width_px"):
        face.eye_fit(upper, lower, profile={"width_px": float("inf")})
    with pytest.raises(ValueError, match="pixel box"):
        face.eye_fit(upper, lower, iris=[0, 0, float("inf"), 10])
    for bad_w in (0.0, -0.2, float("nan")):
        bad_prior = {**EYES, "iris_width": bad_w}
        with pytest.raises(ValueError, match="iris_width"):
            face.eye_fit(upper, lower, glints=[[40, 40, 60, 60]], prior=bad_prior)


def test_unilateral_blink_arc_and_asymmetric_eye_gaze(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design=EYES)
    g, expressions = values["face"], values["expressions"]
    assert isinstance(g, Geometry)
    assert isinstance(expressions, Data)
    assert "morph/eye.blink_arc" not in g.point
    assert "morph/eye.blink_arc.L" in g.point
    half = {entry["morph"]: entry["weight"] for entry in expressions.value["eye.half"]["morphs"]}
    assert half == {"eye.blink.L": 0.5, "eye.blink.R": 0.5, "eye.blink_arc.L": 1.0, "eye.blink_arc.R": 1.0}

    skeleton = values["skeleton"]
    assert isinstance(skeleton, Skeleton)
    sym = face.eye_gaze(skeleton, expressions, blink=0.5)
    assert sym.value["expressions"]["eye.blink"] == pytest.approx(0.5)
    assert sym.value["expressions"]["eye.blink_arc.L"] == pytest.approx(1.0)
    assert sym.value["expressions"]["eye.blink_arc.R"] == pytest.approx(1.0)

    wink = face.eye_gaze(skeleton, expressions, pitch=15.0, blink=(1.0, 0.0))
    assert "eye.blink" not in wink.value["expressions"]
    assert wink.value["expressions"]["eye.blink.L"] == pytest.approx(1.0)
    assert "eye.blink.R" not in wink.value["expressions"]
    assert "eye.blink_arc.L" not in wink.value["expressions"]
    assert "eye.blink_arc.R" not in wink.value["expressions"]
    # Unilateral wink must not attenuate the open right eye's gaze lid follow.
    assert "eye.look_up" not in wink.value["expressions"]
    assert "eye.look_up.L" not in wink.value["expressions"]
    assert wink.value["expressions"]["eye.look_up.R"] == pytest.approx(1.0)

    half_wink = face.eye_gaze(skeleton, expressions, blink=(0.5, 0.0))
    assert half_wink.value["expressions"]["eye.blink.L"] == pytest.approx(0.5)
    assert half_wink.value["expressions"]["eye.blink_arc.L"] == pytest.approx(1.0)
    assert "eye.blink_arc.R" not in half_wink.value["expressions"]

    # eye_gaze expands bound morphs so skin.pose_skin actually displaces eyelids.
    assert half_wink.value["morphs"]
    posed_skel = rig.pose_skeleton(skeleton, pose=half_wink)
    deformed = skin.pose_skin(g, posed_skel, pose=half_wink, part="head.face")
    disp = np.linalg.norm(deformed.point["position"] - g.point["position"], axis=1)
    assert float(disp.max()) > 1e-4

    # eye_gaze handles NumPy scalars/bools and bilateral-only / unilateral-only expression tables.
    np_sym = face.eye_gaze(skeleton, expressions, blink=np.float32(0.5))
    assert np_sym.value["expressions"]["eye.blink"] == pytest.approx(0.5)
    unilateral_only = Data({"eye.blink.L": {}, "eye.blink.R": {}})
    uni_blink = face.eye_gaze(skeleton, unilateral_only, blink=0.5)
    assert uni_blink.value["expressions"] == {"eye.blink.L": 0.5, "eye.blink.R": 0.5}
    bilateral_only = Data({"eye.blink.L": {}, "eye.look_up": {}})
    bi_wink = face.eye_gaze(skeleton, bilateral_only, pitch=15.0, blink=(1.0, 0.0))
    assert bi_wink.value["expressions"]["eye.blink.L"] == pytest.approx(1.0)
    assert bi_wink.value["expressions"]["eye.look_up"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="blink"):
        face.eye_gaze(skeleton, blink=(0.5, 1.5))
    with pytest.raises(TypeError, match="blink"):
        face.eye_gaze(skeleton, blink=np.bool_(1))


def test_eye_layers_tessellation_controls_budget_and_presets(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design=EYES)
    default_layers, default_report = face.eye_layers(values["face"], values["skeleton"])
    coarse_layers, coarse_report = face.eye_layers(values["face"], values["skeleton"], tessellation="coarse")
    fine_layers, fine_report = face.eye_layers(values["face"], values["skeleton"], tessellation="fine")
    custom_layers, custom_report = face.eye_layers(
        values["face"],
        values["skeleton"],
        tessellation={"preset": "coarse", "iris": [24, 3]},
        roles=["iris", "pupil"],
    )

    coarse_non_lid = sum(len(g.face["size"]) for role, g in coarse_layers.items() if role != "lid")
    default_total = sum(len(g.face["size"]) for g in default_layers.values())
    fine_total = sum(len(g.face["size"]) for g in fine_layers.values())
    assert 300 <= coarse_non_lid <= 600
    assert coarse_non_lid < default_total < fine_total
    assert fine_total > 15_000
    assert default_report["tessellation"]["iris"] == [36, 5]
    assert coarse_report["tessellation"]["iris"] == [16, 2]
    assert fine_report["tessellation"]["iris"] == [96, 12]
    assert custom_report["tessellation"]["iris"] == [24, 3]
    assert len(custom_layers["iris"].face["size"]) == 2 * 24 * (2 * 3 - 1)
    # Clearance setback and iris center must remain invariant across tessellation presets.
    np.testing.assert_allclose(
        coarse_layers["iris"].point["position"][0],
        default_layers["iris"].point["position"][0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        fine_layers["iris"].point["position"][0],
        default_layers["iris"].point["position"][0],
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="tessellation"):
        face.eye_layers(values["face"], values["skeleton"], tessellation="nonexistent")
    with pytest.raises(ValueError, match="tessellation"):
        face.eye_layers(values["face"], values["skeleton"], tessellation={"iris": [2, 1]})
    with pytest.raises(ValueError, match="tessellation"):
        face.eye_layers(values["face"], values["skeleton"], tessellation={"iris": [1000, 12]})


def test_horizontal_looks_and_gaze_drive_the_same_yaw_morphs(head: Geometry) -> None:
    joints = {"eye.L": "left", "eye.R": "right"}
    values, _ = face.eye_rig(head, design={"turn_deg": 12.0}, joints=joints)
    skeleton, expressions = values["skeleton"], values["expressions"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(expressions, Data)
    layers, _ = face.eye_layers(values["face"], skeleton, roles=["iris"], joints=joints)
    iris = layers["iris"]
    for name, sign in (("eye.look_left", 1.0), ("eye.look_right", -1.0)):
        entry = expressions.value[name]
        assert entry["joints"] == {joint: {"axis": (0.0, sign, 0.0), "degrees": 12.0} for joint in joints.values()}
        angle = np.deg2rad(sign * 12.0)
        expected = {
            f"eye.{kind}.{side}": pytest.approx(weight)
            for side in ("L", "R")
            for kind, weight in (("yaw_sin", -np.sin(angle)), ("yaw_arc", 1 - np.cos(angle)))
        }
        assert {row["morph"]: row["weight"] for row in entry["morphs"]} == expected
        with pytest.raises(ValueError, match="yaw, pitch and blink"):
            face.eye_gaze(skeleton, expressions, mix={name: 1.0}, joints=joints)
        gaze = face.eye_gaze(skeleton, expressions, yaw=sign * 12.0, joints=joints)
        assert dict(gaze.value["expressions"]) == expected
        assert {row["morph"]: row["weight"] for row in gaze.value["morphs"]} == expected
        bones = rig.pose_skeleton(skeleton, pose=gaze)
        tracked = skin.pose_skin(iris, bones, pose=gaze, rest=skeleton).point["position"]
        rigid = skin.pose_skin(iris, bones, rest=skeleton).point["position"]
        for delta in np.split(tracked - rigid, 2):
            np.testing.assert_allclose(delta[0], 0.0, atol=1e-6)
            assert np.linalg.norm(delta, axis=1).max() > 5e-4


@pytest.mark.parametrize(
    ("design", "tracks"),
    [
        ({"anatomy": {"yaw_track": 0.0}}, False),
        ({"anatomy": None}, True),
        ({"anatomy": None, "ball_flatten": 1.0}, False),
    ],
)
def test_horizontal_looks_bind_only_the_yaw_controls_the_layers_emit(
    head: Geometry, design: dict[str, Any], *, tracks: bool
) -> None:
    values, _ = face.eye_rig(head, design=design)
    skeleton, expressions = values["skeleton"], values["expressions"]
    layers, _ = face.eye_layers(values["face"], skeleton, roles=["iris"])
    emitted = {key.removeprefix("morph/") for key in layers["iris"].point if key.startswith("morph/eye.yaw_")}
    assert bool(emitted) == tracks
    if design["anatomy"] is None:
        with pytest.raises(ValueError, match=r"ball_flatten.*eye_rig"):
            face.eye_layers(values["face"], skeleton, design={"ball_flatten": 1.0 if tracks else 0.6})
    gaze = face.eye_gaze(skeleton, expressions, yaw=-12.0)
    assert set(gaze.value["expressions"]) == emitted
    for name in ("eye.look_left", "eye.look_right"):
        entry = expressions.value[name]
        assert set(entry["joints"]) == {"eye.L", "eye.R"}
        assert {row["morph"] for row in entry["morphs"]} == emitted


def test_default_eyes_clear_the_white_at_full_turns_and_linear_midpoints(head: Geometry) -> None:
    values, report = face.eye_rig(head)
    skeleton, expressions = values["skeleton"], values["expressions"]
    design = report["design"]
    assert design["sclera_depth"] == pytest.approx(0.105)
    assert design["anatomy"]["iris_side_wrap"] == [0.0, 0.6]
    assert design["anatomy"]["yaw_track"] == pytest.approx(0.45)
    layers, layer_report = face.eye_layers(values["face"], skeleton, roles=["iris", "sclera"])
    assert layer_report["warnings"] == []

    def posed(yaw: float, pitch: float) -> np.ndarray[Any, Any]:
        gaze = face.eye_gaze(skeleton, expressions, yaw=yaw, pitch=pitch)
        bones = rig.pose_skeleton(skeleton, pose=gaze)
        iris = skin.pose_skin(layers["iris"], bones, pose=gaze, rest=skeleton)
        return np.asarray(iris.point["position"], dtype=float)

    turn = design["turn_deg"]
    poses = {(x, y): posed(x, y) for x, y in itertools.product((-turn, 0, turn), repeat=2)}
    for (yaw, pitch), full in poses.items():
        # Linear blends of the separate gaze targets take a chord inside the joint's arc.
        midpoint = (poses[yaw, 0] + poses[0, pitch]) / 2
        for label, points in (("full", full), ("midpoint", midpoint)):
            hits = mesh.ray_hits(
                layers["sclera"],
                origins=points + np.array([0, 0, 0.05]),
                directions=np.tile([0, 0, -1.0], (len(points), 1)),
            )
            # A turned rim can leave the footprint of the white. Both poles must still lie over it.
            assert {0, len(points) // 2} <= set(hits["ray"])
            assert np.all(hits["point"][:, 2] < points[hits["ray"], 2]), (label, yaw, pitch)


def _mouth_rim(g: Geometry, edge: str, state: str | None = None) -> np.ndarray[Any, Any]:
    names = sorted(name for name in g.whole["landmarks"] if name.startswith(f"mouth.{edge}."))
    rows = packing.anchor_rows(g, [g.whole["landmarks"][name] for name in names])
    vertices = [int(packing.triangles(g)[row["face"], np.argmax(row["barycentric"])]) for row in rows]
    shift = g.point[f"morph/{state}"] if state else 0
    return np.asarray((g.point["position"] + shift)[vertices], dtype=float)


def test_mouth_rig_seals_rest_lips_and_authors_vrm_visemes(head: Geometry) -> None:
    assert {"mouth_rig", "mouth_layers"} <= {name for name, _ in algorithm.TABLE}
    values, report = face.mouth_rig(head)
    g, skel, expr = values["face"], values["skeleton"], values["expressions"]
    assert isinstance(g, Geometry)
    assert isinstance(skel, Skeleton)
    assert isinstance(expr, Data)
    assert np.all(g.face["size"] == 4)
    np.testing.assert_array_equal(g.face["id"], head.face["id"])
    assert {"head", "jaw"} <= set(skel.names)

    # Whole metadata and curves are recorded.
    assert "mouth" in g.whole
    meta = g.whole["mouth"]["meta"]
    assert meta["width"] > 0.01
    assert {"center", "width", "corner_l", "corner_r", "jaw_pivot", "cavity_frame"} <= set(meta)
    assert "region/mouth.upper" in g.edge
    assert "region/mouth.lower" in g.edge
    assert {"mouth.R", "mouth.L", "mouth.upper.00", "mouth.lower.00"} <= set(g.whole["landmarks"])

    # Sealed rest lip profile and zero crossings/reversals across VRM 1.0 visemes + expressions.
    meas = report["measurements"]
    assert meas["rest_lip_crossings"] == 0
    assert meas["rest_self_intersections"] == 0
    assert meas["rest_seal_gap_m"] < 2e-4
    assert meas["is_symmetric"] is True
    assert meas["symmetry_max_error_m"] < 1e-4

    vrm_visemes = ("mouth.aa", "mouth.ih", "mouth.ou", "mouth.ee", "mouth.oh")
    expressions_expected = (*vrm_visemes, "mouth.smile", "mouth.frown", "mouth.open", "mouth.surprised")
    for name in expressions_expected:
        assert f"morph/{name}" in g.point
        assert name in expr.value
        vm = meas["visemes"][name]
        assert vm["lip_crossings"] == 0, name
        assert vm["self_intersections"] == 0, name
        assert vm["reversed_triangles"] == 0, name

    assert meas["visemes"]["mouth.aa"]["opening_height_m"] > meas["visemes"]["mouth.ih"]["opening_height_m"] > 0.002
    assert meas["visemes"]["mouth.ih"]["opening_width_m"] > meas["visemes"]["mouth.ou"]["opening_width_m"]

    # Bilateral X=0 symmetry on rest rim and all authored visemes.
    for state in (None, *expressions_expected):
        for edge in ("upper", "lower"):
            pts = _mouth_rim(g, edge, state)
            mirrored = pts[::-1].copy()
            mirrored[:, 0] *= -1.0
            np.testing.assert_allclose(pts, mirrored, atol=2e-5, err_msg=f"{state}:{edge}")


def test_mouth_rig_edge_region_detection_without_landmarks(head: Geometry) -> None:
    rigged, _ = face.mouth_rig(head)
    tagged = rigged["face"]
    # Strip landmarks and test auto-detection from edge["region/mouth.upper"] / edge["region/mouth.lower"].
    bare = head.replace(
        edge={
            "point": tagged.edge["point"],
            "region/mouth.upper": tagged.edge["region/mouth.upper"],
            "region/mouth.lower": tagged.edge["region/mouth.lower"],
        },
        whole={"landmarks": {}},
    )
    out, report = face.mouth_rig(bare)
    assert report["measurements"]["rest_lip_crossings"] == 0
    assert {"mouth.R", "mouth.L", "mouth.upper.00", "mouth.lower.00"} <= set(out["face"].whole["landmarks"])

    # Also test explicit combined edge_region selector.
    rim_mask = tagged.edge["region/mouth.upper"] | tagged.edge["region/mouth.lower"]
    combined = head.replace(
        edge={"point": tagged.edge["point"], "region/mouth_rim": rim_mask},
        whole={"landmarks": {}},
    )
    out2, report2 = face.mouth_rig(combined, opening={"edge_region": "mouth_rim", "mirror": True})
    assert report2["measurements"]["rest_lip_crossings"] == 0
    assert out2["face"].point["morph/mouth.aa"].shape == head.point["position"].shape


def test_mouth_rig_preserves_hand_edits_until_redrawn(head: Geometry) -> None:
    first, _ = face.mouth_rig(head)
    edited_face = first["face"]
    # Re-running without changes leaves rest positions bit-exact.
    idempotent, _ = face.mouth_rig(edited_face, first["skeleton"])
    np.testing.assert_array_equal(idempotent["face"].point["position"], edited_face.point["position"])

    bump = np.zeros_like(edited_face.point["morph/mouth.smile"])
    bump[np.abs(edited_face.point["position"][:, 0]) < 0.02, 1] = 0.0015
    sculpted = edited_face.replace(point={"morph/mouth.smile": edited_face.point["morph/mouth.smile"] + bump})

    rebuilt, report = face.mouth_rig(sculpted, first["skeleton"], design={"cavity_depth": 0.95})
    assert any("mouth.smile" in w and "changed by hand" in w for w in report.get("warnings", ()))
    np.testing.assert_allclose(
        rebuilt["face"].point["morph/mouth.smile"],
        sculpted.point["morph/mouth.smile"],
        atol=2e-5,
    )

    # Explicitly redrawing mouth.smile drops the hand edit.
    line = [[-0.017, -0.031], [0.0, -0.032], [0.017, -0.031]]
    redrawn, report2 = face.mouth_rig(sculpted, first["skeleton"], lips={"mouth.smile": line})
    assert any("mouth.smile" in w and "replaced hand edits" in w for w in report2.get("warnings", ()))
    assert not np.allclose(redrawn["face"].point["morph/mouth.smile"], sculpted.point["morph/mouth.smile"], atol=5e-4)


def _assert_clean_uvs(role: str, part: Geometry) -> None:
    uv = part.corner["uv"]
    assert np.isfinite(uv).all()
    assert float(uv.min()) >= 0.0
    assert float(uv.max()) <= 1.0
    uv_report = native.uv_inspect(part.point["position"], part.face["size"], part.corner["point"], uv)
    assert uv_report["overlap_fraction"] == 0.0, (role, uv_report)
    assert uv_report["exact_overlap_pairs"] == 0, (role, uv_report)
    assert uv_report["flipped_triangles"] == 0, (role, uv_report)
    assert uv_report["out_of_unit_fraction"] == 0.0, (role, uv_report)
    assert np.isfinite(uv_report["stretch_linf"]), (role, uv_report)
    assert uv_report["stretch_linf"] < 10.0, (role, uv_report)
    quad_uvs = uv.reshape(-1, 4, 2)
    for tri_idx in ((0, 1, 2), (0, 2, 3)):
        a, b, c = quad_uvs[:, tri_idx[0]], quad_uvs[:, tri_idx[1]], quad_uvs[:, tri_idx[2]]
        areas = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        assert float(areas.min()) > 1e-8, (role, float(areas.min()))


def test_mouth_layers_quad_topology_uvs_regions_and_clearance(head: Geometry) -> None:
    rigged, _ = face.mouth_rig(head)
    parts, report = face.mouth_layers(rigged["face"], rigged["skeleton"])
    expected_roles = {
        "cavity": "region/mouth.cavity",
        "teeth_upper": "region/mouth.teeth_upper",
        "teeth_lower": "region/mouth.teeth_lower",
        "tongue": "region/mouth.tongue",
    }
    assert set(parts) == set(expected_roles)

    for role, region_col in expected_roles.items():
        part = parts[role]
        assert np.all(part.face["size"] == 4), role
        assert region_col in part.face
        assert np.all(part.face[region_col]), role
        assert "skin_joint" in part.point
        assert "skin_weight" in part.point
        _assert_clean_uvs(role, part)

    # Lower teeth and tongue track jaw drop in mouth.aa.
    assert float(parts["teeth_lower"].point["morph/mouth.aa"][:, 1].min()) < -1e-4
    assert float(parts["tongue"].point["morph/mouth.aa"][:, 1].min()) < -1e-4

    clr = report["clearance"]
    assert clr["total_crossings"] == 0, clr
    assert clr["max_poke_through_m"] == 0.0, clr
    all_poses = (
        "rest",
        "mouth.aa",
        "mouth.ih",
        "mouth.ou",
        "mouth.ee",
        "mouth.oh",
        "mouth.smile",
        "mouth.frown",
        "mouth.open",
        "mouth.surprised",
    )
    for pose in all_poses:
        assert pose in clr["poses"]
        p_clr = clr["poses"][pose]
        assert p_clr["max_poke_through_m"] == 0.0, pose
        assert p_clr["cavity_teeth_crossings"] == 0, pose
        assert p_clr["cavity_tongue_crossings"] == 0, pose

    # Direct native.intersecting_faces verification across all interior and skin pairs on every pose.
    def _posed_pts(g: Geometry, pose_name: str) -> np.ndarray[Any, Any]:
        pts: np.ndarray[Any, Any] = np.asarray(g.point["position"], dtype=np.float32)
        if pose_name != "rest" and f"morph/{pose_name}" in g.point:
            pts = np.asarray(pts + g.point[f"morph/{pose_name}"], dtype=np.float32)
        return pts

    face_tris = packing.triangles(rigged["face"])
    part_tris = {role: packing.triangles(part) for role, part in parts.items()}
    pairs_to_check = (
        ("cavity", "teeth_upper"),
        ("cavity", "teeth_lower"),
        ("cavity", "tongue"),
        ("teeth_upper", "teeth_lower"),
        ("tongue", "teeth_upper"),
        ("tongue", "teeth_lower"),
    )
    for pose in all_poses:
        fpos = _posed_pts(rigged["face"], pose)
        for a, b in pairs_to_check:
            hits = native.intersecting_faces(
                _posed_pts(parts[a], pose), part_tris[a], _posed_pts(parts[b], pose), part_tris[b]
            )
            assert len(hits["crossing"]) == 0, (pose, a, b, len(hits["crossing"]))
        for role, part in parts.items():
            hits = native.intersecting_faces(_posed_pts(part, pose), part_tris[role], fpos, face_tris)
            assert len(hits["crossing"]) == 0, (pose, role, "skin", len(hits["crossing"]))

    # Subset roles & tessellation presets.
    sub, _ = face.mouth_layers(rigged["face"], rigged["skeleton"], roles=["cavity", "tongue"], tessellation="coarse")
    assert set(sub) == {"cavity", "tongue"}
    assert len(sub["cavity"].face["id"]) < len(parts["cavity"].face["id"])


def test_mouth_rig_integrates_with_eye_rig_and_expression_mix(head: Geometry) -> None:
    eyes_out, _ = face.eye_rig(head, design=EYES)
    mouth_out, _ = face.mouth_rig(eyes_out["face"], eyes_out["skeleton"])
    eye_parts, _ = face.eye_layers(mouth_out["face"], mouth_out["skeleton"], design=EYES)
    oral_parts, _ = face.mouth_layers(mouth_out["face"], mouth_out["skeleton"])

    merged, _ = expression.expression_mix(
        eyes_out["expressions"],
        binds=mouth_out["expressions"].value,
        mixes={"happy_talk": {"eye.smile": 0.8, "mouth.aa": 0.7}},
    )
    assert {"eye.blink", "mouth.aa", "mouth.oh", "happy_talk"} <= set(merged.value)

    check = expression.expression_check(
        {
            "head.face": mouth_out["face"],
            **{f"eye.{k}": v for k, v in eye_parts.items()},
            **{f"mouth.{k}": v for k, v in oral_parts.items()},
        },
        merged,
        standard={"controls": {"mouth": ["mouth.aa", "mouth.ih", "mouth.ou", "mouth.ee", "mouth.oh"]}},
    )
    assert not check["missing"]
    assert not check["stationary"]
    mouth_reversed = {
        name: slots for name, slots in check["reversed"].items() if name.startswith("mouth.") or name == "happy_talk"
    }
    assert not mouth_reversed


def test_mouth_negative_input_validation(head: Geometry) -> None:
    with pytest.raises(ValueError, match="no mouth rig yet"):
        face.mouth_layers(head, rig.append_chains(chains=[[("head", [0, 0, 0]), ("jaw", [0, -0.02, 0])]]))
    with pytest.raises(TypeError, match="finite real number"):
        face.mouth_rig(head, design={"cavity_depth": True})
    with pytest.raises(TypeError, match="must be a bool"):
        face.mouth_rig(head, design={"seal_rest": 1})
    with pytest.raises(ValueError, match=r"cavity_depth.*finite"):
        face.mouth_rig(head, design={"cavity_depth": float("nan")})
    with pytest.raises(ValueError, match="design has no"):
        face.mouth_rig(head, design={"not_a_key": 1.0})
    with pytest.raises(TypeError, match=r"coordinates\[0\].*finite real number"):
        face.mouth_rig(head, lips={"mouth.aa": [[True, 0.0], [0.02, 0.0]]})
    with pytest.raises(ValueError, match=r"coordinates\[0\].*finite"):
        face.mouth_rig(head, lips={"mouth.aa": [[float("nan"), 0.0], [0.02, 0.0]]})
    with pytest.raises(TypeError, match="must be a bool"):
        face.mouth_rig(head, opening={"mirror": 1})

    rigged, _ = face.mouth_rig(head)
    with pytest.raises(TypeError, match="roles must be a sequence"):
        face.mouth_layers(rigged["face"], rigged["skeleton"], roles="cavity")
    with pytest.raises(ValueError, match="at least one mouth layer"):
        face.mouth_layers(rigged["face"], rigged["skeleton"], roles=[])
    with pytest.raises(ValueError, match="no mouth role"):
        face.mouth_layers(rigged["face"], rigged["skeleton"], roles=["gums"])
    with pytest.raises(TypeError, match="must be an integer"):
        face.mouth_layers(rigged["face"], rigged["skeleton"], tessellation={"cavity_cols": True})

    # Orphan edge-region vertices must raise ValueError cleanly without panicking.
    orphan = Geometry.polygons(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        [4, 5, 6, 7],
        4,
    ).replace(
        edge={
            "point": np.array([[0, 1], [1, 2], [0, 3], [3, 2]], dtype=np.int32),
            "region/mouth.upper": np.array([True, True, False, False]),
            "region/mouth.lower": np.array([False, False, True, True]),
        }
    )
    with pytest.raises(ValueError, match="face triangles"):
        face.mouth_rig(orphan)


def _closed_head(
    grid: tuple[int, int] = (48, 32),
    radii: tuple[float, float, float] = (0.075, 0.085, 0.075),
    mouth: tuple[tuple[int, int], tuple[int, int]] = ((21, 27), (10, 12)),
    *,
    y_offset: float = 0.0,
    chin: tuple[float, float] = (0.0, 0.0),
) -> Geometry:
    cols, rows = grid
    mouth_c, mouth_r = mouth
    chin_drop, chin_reach = chin
    pts = []
    for j in range(rows + 1):
        v = 2.0 * j / rows - 1.0
        lat = np.radians(82.0) * v
        for i in range(cols):
            u = 2.0 * i / cols - 1.0
            lon = np.pi * u
            bump = np.exp(-((u / 0.25) ** 2) - ((v + 0.45) / 0.14) ** 2)
            pts.append(
                [
                    np.sin(lon) * np.cos(lat) * radii[0],
                    np.sin(lat) * radii[1] + y_offset - chin_drop * bump,
                    np.cos(lon) * np.cos(lat) * radii[2] + chin_reach * bump,
                ]
            )

    def vid(i: int, j: int) -> int:
        return j * cols + (i % cols)

    quads = [
        [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]
        for j in range(rows)
        for i in range(cols)
        if not (mouth_c[0] <= i < mouth_c[1] and mouth_r[0] <= j < mouth_r[1])
    ]
    mid_r = (mouth_r[0] + mouth_r[1]) // 2
    marks = {}
    for name, vtx in (("mouth.R", vid(mouth_c[0], mid_r)), ("mouth.L", vid(mouth_c[1], mid_r))):
        for fidx, q in enumerate(quads):
            if vtx in q:
                c = q.index(vtx)
                tri = int(c == 3)
                bary = [0.0, 0.0, 0.0]
                bary[c - tri] = 1.0
                marks[name] = {"face": fidx, "triangle": tri, "barycentric": bary}
                break
    return Geometry.polygons(
        np.asarray(pts, dtype=np.float32), np.asarray(quads, dtype=np.uint32).reshape(-1), 4
    ).replace(whole={"landmarks": marks})


def _posed_z_bound(part: Geometry, pose: str, *, use_min: bool = False) -> float:
    pts = part.point["position"].astype(np.float64)
    if pose != "rest" and f"morph/{pose}" in part.point:
        pts = pts + part.point[f"morph/{pose}"].astype(np.float64)
    return float(pts[:, 2].min() if use_min else pts[:, 2].max())


@pytest.mark.parametrize(
    ("label", "geo"),
    [
        ("spherical", _closed_head()),
        (
            "realistic_y1.5",
            _closed_head(
                (48, 36),
                (0.075, 0.095, 0.085),
                ((21, 27), (12, 14)),
                y_offset=1.5,
                chin=(0.015, 0.012),
            ),
        ),
    ],
)
def test_mouth_closed_head_setback_and_anatomical_z_order(label: str, geo: Geometry) -> None:
    rigged, rep = face.mouth_rig(geo)
    for vname, vm in rep["measurements"]["visemes"].items():
        assert vm["lip_crossings"] == 0, (label, vname)
        assert vm["self_intersections"] == 0, (label, vname)
        assert vm["reversed_triangles"] == 0, (label, vname)

    parts, lrep = face.mouth_layers(rigged["face"], rigged["skeleton"])
    clr = lrep["clearance"]
    assert clr["total_crossings"] == 0, (label, clr)
    assert clr["max_poke_through_m"] == 0.0, (label, clr)
    assert clr["setback_applied_m"] < 0.005, (label, clr)

    z_mc = float(rigged["face"].whole["mouth"]["meta"]["center"][2])
    ftris = packing.triangles(rigged["face"])
    for pose in ("rest", "mouth.aa", "mouth.ih", "mouth.ou", "mouth.ee", "mouth.oh", "mouth.open", "mouth.surprised"):
        z_cav_min = _posed_z_bound(parts["cavity"], pose, use_min=True)
        z_tg = _posed_z_bound(parts["tongue"], pose)
        z_tl = _posed_z_bound(parts["teeth_lower"], pose)
        z_tu = _posed_z_bound(parts["teeth_upper"], pose)
        assert z_cav_min < z_tg < z_tl < z_tu < z_mc, (label, pose, z_cav_min, z_tg, z_tl, z_tu, z_mc)

        fpos = rigged["face"].point["position"].astype(np.float32)
        if pose != "rest":
            fpos = fpos + rigged["face"].point[f"morph/{pose}"].astype(np.float32)
        for part in parts.values():
            lpos = part.point["position"].astype(np.float32)
            if pose != "rest" and f"morph/{pose}" in part.point:
                lpos = lpos + part.point[f"morph/{pose}"].astype(np.float32)
            assert len(native.intersecting_faces(lpos, packing.triangles(part), fpos, ftris)["crossing"]) == 0


def test_mouth_sealed_visemes_symmetry_omitted_and_reexports(head: Geometry) -> None:
    # FFI re-export parity in kata.kernels.native.
    for fn_name in ("mouth_design", "mouth_rig", "mouth_layers"):
        assert hasattr(native, fn_name)
        assert fn_name in native.__all__

    # Coarse 24x22 and scaled 2.0x sealed visemes remain crossing-free, self-intersection-free, and reversal-free.
    coarse = _closed_head((24, 22), (0.075, 0.07, 0.08), ((10, 14), (7, 9)))
    scaled = shape.transform(head, matrix=np.diag([2.0, 2.0, 2.0, 1.0]).tolist())
    for label, geo in (("coarse_24x22", coarse), ("scaled_2.0x", scaled)):
        _, srep = face.mouth_rig(geo)
        for vname in ("mouth.smile", "mouth.frown"):
            vm = srep["measurements"]["visemes"][vname]
            assert vm["lip_crossings"] == 0, (label, vname)
            assert vm["self_intersections"] == 0, (label, vname)
            assert vm["reversed_triangles"] == 0, (label, vname)

    # Large spread_lower=3.0 preserves full-mesh bilateral X-symmetry <= 1e-5 m.
    out_sp, _ = face.mouth_rig(head, design={"spread_lower": 3.0})
    pos = out_sp["face"].point["position"].astype(np.float64)
    aa = out_sp["face"].point["morph/mouth.aa"].astype(np.float64)
    mirrored = pos * np.array([-1.0, 1.0, 1.0])
    dists = np.linalg.norm(pos[:, None, :] - mirrored[None, :, :], axis=2)
    partner = np.argmin(dists, axis=1)
    aa_mirror = aa[partner] * np.array([-1.0, 1.0, 1.0])
    assert float(np.linalg.norm(aa - aa_mirror, axis=1).max()) <= 1e-5

    # Omitting all visemes via lips={k: None, ...} must not emit spurious _by_hand warnings on re-run.
    all_none = dict.fromkeys(
        (
            "mouth.aa",
            "mouth.ih",
            "mouth.ou",
            "mouth.ee",
            "mouth.oh",
            "mouth.smile",
            "mouth.frown",
            "mouth.open",
            "mouth.surprised",
        ),
    )
    om1, rep1 = face.mouth_rig(head, lips=all_none)
    _, rep2 = face.mouth_rig(om1["face"], om1["skeleton"])
    assert not rep1.get("warnings")
    assert not rep2.get("warnings")


def _with_brows(head: Geometry) -> Geometry:
    marks = {
        f"brow.{side}.{label}": row * (COLUMNS + 1) + COLUMNS // 2 + sign * offset
        for side, sign in (("L", 1), ("R", -1))
        for label, offset, row in (("inner", 4, 29), ("mid", 9, 30), ("outer", 14, 29))
    }
    named: Geometry = mesh.set_landmarks(head, points=marks)[0]
    return named


def test_brows_follow_the_ridges_and_hold_the_eye_rims(head: Geometry) -> None:
    result, report = face.brow_rig(_with_brows(head))
    g, poses = result["face"], result["expressions"]
    assert isinstance(g, Geometry)
    assert isinstance(poses, Data)
    controls = set(native.protocol()["expressions"]["controls"]["brow"])
    assert set(poses.value) == controls | {"cheek.squint", "cheek.squint.L", "cheek.squint.R"}
    assert report["design"] == {name: field["default"] for name, field in native.brow_design().items()}
    assert {"region/brow.L", "region/brow.R"} <= g.edge.keys()
    np.testing.assert_array_equal(g.face["id"], head.face["id"])
    np.testing.assert_array_equal(g.point["position"], head.point["position"])
    anchors = packing.anchor_rows(g, [a for name, a in g.whole["landmarks"].items() if name.startswith("eye.")])
    tri = packing.triangles(g)
    rim = [tri[a["face"], np.argmax(a["barycentric"])] for a in anchors]
    rows, cols = np.divmod(g.point["id"], COLUMNS + 1)
    mirror = np.searchsorted(g.point["id"], rows * (COLUMNS + 1) + COLUMNS - cols)
    for name in poses.value:
        delta = g.point[f"morph/{name}"]
        assert np.any(delta)
        assert not np.any(delta[rim])
        other = name.replace(".L", ".R") if name.endswith(".L") else name.replace(".R", ".L")
        np.testing.assert_allclose(delta, g.point[f"morph/{other}"][mirror] * [-1, 1, 1], atol=1e-6)
    assert not expression.expression_check({"face": g}, poses, standard={})["reversed"]
    cards, _ = layer.layer_strip(
        g,
        strokes={
            "brow": {
                "on": "brow.L",
                "laid": True,
                "points": [[0, 0, 0, 0], [0.5, 0, 0, 0], [1, 0, 0, 0]],
                "width": [0.001, 0.002, 0],
            }
        },
        mirror=True,
    )
    x = cards.point["position"][cards.corner["point"], 0]
    u = cards.corner["uv"][:, 0]
    for side in (x < 0, x > 0):
        assert np.corrcoef(np.abs(x[side]), u[side])[0, 1] > 0
    for name in controls:
        assert np.any(cards.point[f"morph/{name}"])


def test_brow_rebuild_preserves_sculpt_and_edge_only_curves(head: Geometry) -> None:
    built, report = face.brow_rig(_with_brows(head))
    g = built["face"]
    assert isinstance(g, Geometry)
    sculpt = g.point["morph/brow.up"].copy()
    sculpt[np.argmax(sculpt[:, 1]), 2] += 0.001
    edited = g.replace(point={"morph/brow.up": sculpt})
    again, notes = face.brow_rig(edited, brows=report["brows"], design=report["design"])
    assert isinstance(again["face"], Geometry)
    assert any("brow.up" in note and "changed by hand" in note for note in notes["warnings"])
    np.testing.assert_allclose(again["face"].point["morph/brow.up"], sculpt, atol=1e-6)
    bare = head.replace(edge=dict(g.edge), whole={"landmarks": {}})
    from_edges, missing = face.brow_rig(bare)
    assert isinstance(from_edges["face"], Geometry)
    assert "morph/cheek.squint.L" not in from_edges["face"].point
    assert any("cheek.squint.L" in note for note in missing["warnings"])
    for side in ("L", "R"):
        assert len(missing["brows"][f"rest.{side}"]) == np.count_nonzero(g.edge[f"region/brow.{side}"]) + 1
    disabled, _ = face.brow_rig(g, cheek_lift=False)
    assert isinstance(disabled["face"], Geometry)
    assert "morph/cheek.squint.L" not in disabled["face"].point


def test_brow_curve_inputs_and_errors(head: Geometry) -> None:
    line = [[0.02, 0.03], [0.04, 0.035], [0.052, 0.03]]
    _, report = face.brow_rig(head, brows={"rest": line})
    left = np.array(report["brows"]["rest.L"])
    np.testing.assert_allclose(left[:, :2], line, atol=1e-6)
    assert np.all(left[:, 2] > 0)
    np.testing.assert_allclose(report["brows"]["rest.R"], left * [-1, 1, 1], atol=1e-6)
    with pytest.raises(ValueError, match=r"brow\.L"):
        face.brow_rig(head)
    with pytest.raises(ValueError, match="spread"):
        face.brow_rig(head, design={"spread": 0})
    with pytest.raises(ValueError, match="rest"):
        face.brow_rig(head, brows={"rest": [[0.02, 0.03]]})


def test_brow_falloff_pins_eye_edge_regions_without_eye_marks(head: Geometry) -> None:
    named = _with_brows(head)
    landmarks = {k: v for k, v in named.whole["landmarks"].items() if k.startswith("brow.")}
    bare = named.replace(whole={"landmarks": landmarks})
    unpinned = face.brow_rig(bare, cheek_lift=False)[0]["face"]
    edges = {}
    pairs: list[np.ndarray[Any, Any]] = []
    for side, sign in (("L", 1), ("R", -1)):
        for lid, row in (("upper", 28), ("lower", 27)):
            start = row * (COLUMNS + 1) + COLUMNS // 2 + sign * 7
            edges[f"region/eye.{side}.{lid}"] = np.arange(4) == len(pairs)
            pairs.append(np.searchsorted(bare.point["id"], [start, start + sign]))
    assert np.all(unpinned.point["morph/brow.up"][pairs, 1] > 0)
    marked = bare.replace(edge={"point": pairs, **edges})
    pinned = face.brow_rig(marked, cheek_lift=False)[0]["face"]
    for name in native.protocol()["expressions"]["controls"]["brow"]:
        assert not np.any(pinned.point[f"morph/{name}"][pairs])
    for key, mask in edges.items():
        np.testing.assert_array_equal(pinned.edge["point"][pinned.edge[key]], marked.edge["point"][mask])


def test_brow_motion_crosses_uv_seams_by_stable_point_id(head: Geometry) -> None:
    named = _with_brows(head)
    uv = np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (len(head.face["id"]), 1))
    split = named.replace(corner={"uv": uv})
    plain = face.brow_rig(named)[0]["face"]
    built = face.brow_rig(split)[0]["face"]
    np.testing.assert_array_equal(built.corner["uv"], uv)
    np.testing.assert_array_equal(built.point["id"], plain.point["id"])
    np.testing.assert_allclose(built.point["morph/brow.angry"], plain.point["morph/brow.angry"], atol=1e-6)


def _narrow_eyes() -> Geometry:
    # 29 mm by 7 mm, eleven upper edges against eight lower.
    angles = np.r_[np.linspace(np.pi, 0, 12), np.linspace(0, -np.pi, 9)[1:-1]]
    n = len(angles)
    points: list[list[float]] = []
    quads = []
    corners = {}
    for side, sign in (("L", 1), ("R", -1)):
        start = len(points)
        corners[f"eye.{side}.inner"] = start
        corners[f"eye.{side}.outer"] = start + 11
        for scale in (1, 1.6):
            for a in angles:
                x = 0.0145 * scale * np.cos(a)
                y = 0.0035 * scale * np.sin(a)
                points.append([sign * (0.035 + x), y, -0.3 * x - 8 * x**2])
        for i in range(n):
            a0, a1 = start + i, start + (i + 1) % n
            quads.append([a0, a1, a1 + n, a0 + n][::sign])
    marked: Geometry = mesh.set_landmarks(Geometry.polygons(points, quads, 4), points=corners)[0]
    return marked


def test_blink_matches_unequal_chords_and_audits_the_actual_triangles() -> None:
    values, report = face.eye_rig(_narrow_eyes())
    g = values["face"]
    assert isinstance(g, Geometry)
    assert report["closure_self_crossings"] == 0
    assert report["blink_arc_self_crossings"] == [0] * 4
    assert report["max_bidirectional_gap_m"] == pytest.approx(5e-5, rel=1e-2)
    upper, lower = (_rim(g, "L", edge, "eye.blink") for edge in ("upper", "lower"))
    assert len(upper) != len(lower)
    for a, b in ((upper, lower), (lower, upper)):
        for axis in (1, 2):
            assert np.abs(a[:, axis] - np.interp(a[:, 0], b[:, 0], b[:, axis])).max() < 1e-4
    for w in (0.25, 0.5, 0.75, 1.0):
        p = g.point["position"].copy()
        for side in "LR":
            p += w * g.point[f"morph/eye.blink.{side}"]
            p += 4 * w * (1 - w) * g.point[f"morph/eye.blink_arc.{side}"]
        assert not mesh.intersecting_faces(g.replace(point={"position": p}), touch=0)["crossing"].size


@pytest.mark.parametrize("mode", ["bone", "morph"])
def test_narrow_lid_clears_the_gaze_sweep(mode: str) -> None:
    design = {"gaze_mode": mode, "turn_deg": 14, "concavity": -0.003, "anatomy": {"iris_side_wrap": [0.2, 1]}}
    values, report = face.eye_rig(_narrow_eyes(), design=design)
    g, skeleton, table = values["face"], values["skeleton"], values["expressions"]
    parts, layers = face.eye_layers(g, skeleton, roles=["iris", "cornea", "lid", "sclera", "backing"])
    for audit in (report, layers):
        assert not any("single ring" in warning for warning in audit.get("warnings", ()))
        for side in "LR":
            samples = audit["clearance"][side]
            assert {row["yaw_deg"] for row in samples} >= {-14, 0, 14}
            assert min(row["residual_m"] for row in samples) > 0
    for yaw, pitch, blink in itertools.product((-14, 0, 14), (-14, 0, 14), (0, 0.5, 1)):
        pose = face.eye_gaze(skeleton, table, yaw=yaw, pitch=pitch, blink=blink)
        bones = rig.pose_skeleton(skeleton, pose=pose)
        moved = {name: skin.pose_skin(part, bones, pose=pose, rest=skeleton) for name, part in parts.items()}
        for a, b in itertools.product(("iris", "cornea"), ("lid", "sclera", "backing")):
            assert not mesh.intersecting_faces(moved[a], moved[b], touch=0)["crossing"].size, (yaw, pitch, blink, a, b)
        assert not mesh.intersecting_faces(moved["sclera"], moved["lid"], touch=0)["crossing"].size
        if mode == "morph":
            assert not pose.value["joints"]
            for role in ("iris", "sclera"):
                assert np.all(parts[role].point["skin_joint"][:, 0] == skeleton.names.index("head"))
            if yaw in (-14, 14) and pitch == -14:
                n = len(parts["iris"].point["position"])
                sign = 1 if yaw > 0 else -1
                outward = 0 if yaw > 0 else n // 2
                for idx in (0, n // 2):
                    delta = moved["iris"].point["position"][idx] - parts["iris"].point["position"][idx]
                    assert delta[0] * sign > 0 > delta[1]
                    if idx == outward:
                        assert delta[2] < 0
    wink = face.eye_gaze(skeleton, table, pitch=14, blink=(0.25, 0))
    weights = {bind["morph"]: bind["weight"] for bind in wink.value["morphs"]}
    assert weights["eye.blink_arc.L"] == pytest.approx(0.75)
    assert "eye.blink_arc.R" not in weights
    assert weights["eye.look_up.L"] == pytest.approx(0.84375)
    assert weights["eye.look_up.R"] == pytest.approx(1)


def test_signed_pupil_split_iris_and_recessed_socket(head: Geometry) -> None:
    values, report = face.eye_rig(head, design={"lid_depth": 0, "pupil_taper": -0.8})
    assert report["design"]["concavity"] > 0
    g, skeleton = values["face"], values["skeleton"]
    parts, layers = face.eye_layers(g, skeleton, per_side=True, backing=True)
    assert "iris" not in parts
    assert "lid" in layers["empty"]
    assert not parts["lid"].point
    for side, sign in (("L", 1), ("R", -1)):
        iris = parts[f"iris.{side}"]
        assert np.all(iris.point["position"][:, 0] * sign > 0)
        assert f"region/eye.{side}.iris" in iris.face
        assert f"eye.{side}.iris.center" in iris.whole["landmarks"]
    flat, _ = face.eye_layers(g, skeleton, roles=["pupil", "iris"], design={"pupil_taper": 0, "concavity": 0})
    assert parts["iris.L"].point["position"][0, 2] < flat["iris"].point["position"][0, 2]
    p, q = (group["pupil"].point["position"] for group in (parts, flat))
    top = (q[:, 1] > q[0, 1]) & (q[:, 0] > 0)
    assert np.ptp(p[top, 0]) < np.ptp(q[top, 0])
    np.testing.assert_allclose(p[q[:, 1] < q[0, 1], :2], q[q[:, 1] < q[0, 1], :2], atol=1e-7, rtol=0, strict=True)
    backing = parts["backing"]
    assert not mesh.intersecting_faces(backing, parts["sclera"], touch=0)["crossing"].size
    center = parts["iris.L"].point["position"][0]
    for dx in (0, 1, -1):
        ray = mesh.ray_hits(backing, origins=[center], directions=[[dx, 0, -1]])
        assert len(ray["ray"])


def test_brow_limit_names_stable_faces_and_cheek_pair(head: Geometry) -> None:
    source = _with_brows(head)
    values, report = face.brow_rig(source, design={"lift": 8})
    g = values["face"]
    assert isinstance(g, Geometry)
    np.testing.assert_allclose(
        g.point["morph/cheek.squint"], g.point["morph/cheek.squint.L"] + g.point["morph/cheek.squint.R"]
    )
    control = report["controls"]["brow.up"]
    assert 0 < control["effective_scale"] < 1
    triangles = packing.triangles(g)

    def normals(p: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        a, b, c = np.moveaxis(p[triangles], 1, 0)
        return np.cross(b - a, c - a)

    rest = g.point["position"]
    requested = rest + g.point["morph/brow.up"] / control["effective_scale"]
    reversed_triangles = np.sum(normals(rest) * normals(requested), axis=1) <= 0
    expected = np.unique(g.face["id"][np.flatnonzero(reversed_triangles) // 2])
    assert len(expected)
    assert expected.tolist() == control["limiting_faces"]


@pytest.mark.parametrize("design", [None, {"lid_depth": 0.0}])
def test_backing_clears_face_and_odd_iris_sclera(head: Geometry, design: dict[str, Any] | None) -> None:
    values, report = face.eye_rig(head, design=design)
    g, skeleton = values["face"], values["skeleton"]
    assert isinstance(g, Geometry)
    assert isinstance(skeleton, Skeleton)
    if design and design.get("lid_depth") == 0.0:
        assert report["clearance"] == {"L": [], "R": []}
    parts, _ = face.eye_layers(g, skeleton, roles=["sclera", "backing"], backing=True)
    assert not mesh.intersecting_faces(g, parts["backing"], touch=0)["crossing"].size
    assert not mesh.intersecting_faces(parts["sclera"], parts["backing"], touch=0)["crossing"].size
    for steps in (5, 7, 15):
        odd, _ = face.eye_layers(
            g,
            skeleton,
            roles=["sclera", "backing"],
            backing=True,
            tessellation={"iris": [steps, 5]},
        )
        assert not mesh.intersecting_faces(g, odd["backing"], touch=0)["crossing"].size, steps
        assert not mesh.intersecting_faces(odd["sclera"], odd["backing"], touch=0)["crossing"].size, steps


@pytest.mark.parametrize("gap", [0.0003, 0.001])
def test_blink_seal_gap_roundtrip_preserves_symmetry_and_depth(head: Geometry, gap: float) -> None:
    first, report = face.eye_rig(head, design={"seal_gap_m": gap})
    assert "eye.blink" in report["lids"]
    assert "eye.blink.L" not in report["lids"]
    assert "eye.blink.R" not in report["lids"]
    again, report2 = face.eye_rig(head, design={"seal_gap_m": gap}, lids=report["lids"])
    assert "eye.blink" in report2["lids"]
    for side in ("L", "R"):
        diff = np.abs(first["face"].point[f"morph/eye.blink.{side}"] - again["face"].point[f"morph/eye.blink.{side}"])
        assert float(diff.max()) < 1.5e-4, (gap, side)

    line3d = [[0.024, 0.006, 0.075], [0.038, 0.003, 0.072], [0.052, 0.007, 0.062]]
    drawn, drawn_report = face.eye_rig(head, design={"seal_gap_m": gap}, lids={"eye.blink": line3d})
    assert "eye.blink" in drawn_report["lids"]
    replayed, _ = face.eye_rig(head, design={"seal_gap_m": gap}, lids={"eye.blink": drawn_report["lids"]["eye.blink"]})
    for side in ("L", "R"):
        diff = np.abs(
            drawn["face"].point[f"morph/eye.blink.{side}"] - replayed["face"].point[f"morph/eye.blink.{side}"]
        )
        assert float(diff.max()) < 1.5e-4, (gap, side)


def test_skewed_three_point_rim_arcs_keep_blink_curve_and_gap() -> None:
    rim_xy = [(-0.015, 0.0), (-0.009, 0.006), (0.015, 0.0), (0.009, -0.006)]
    points: list[list[float]] = []
    quads = []
    corners = {}
    for side, sign in (("L", 1), ("R", -1)):
        start = len(points)
        corners[f"eye.{side}.inner"] = start
        corners[f"eye.{side}.outer"] = start + 2
        for scale in (1.0, 1.8):
            for x, y in rim_xy:
                points.append([sign * (0.035 + x * scale), y * scale, -0.1 * x * scale])
        for i in range(4):
            a0, a1 = start + i, start + (i + 1) % 4
            quads.append([a0, a1, a1 + 4, a0 + 4][::sign])
    eye3 = mesh.set_landmarks(Geometry.polygons(points, quads, 4), points=corners)[0]
    values, report = face.eye_rig(
        eye3,
        design={"seal_gap_m": 0.0004},
        lids={"eye.blink": [[0.020, 0.0], [0.035, -0.004], [0.050, 0.0]]},
    )
    g = values["face"]
    assert isinstance(g, Geometry)
    assert report["closure_self_crossings"] == 0
    assert report["max_bidirectional_gap_m"] > 3.5e-4
    upper_mid = g.point["position"][1] + g.point["morph/eye.blink.L"][1]
    lower_mid = g.point["position"][3] + g.point["morph/eye.blink.L"][3]
    assert upper_mid[1] == pytest.approx(-0.004, abs=1e-5)
    assert lower_mid[1] == pytest.approx(-0.004, abs=1e-5)
    assert upper_mid[2] - lower_mid[2] == pytest.approx(0.0004, abs=1e-5)


def test_blink_audit_ignores_far_crossings_and_scales_blink_arc(head: Geometry) -> None:
    far_bowtie = Geometry.polygons(
        [
            [-0.02, -0.20, 0.0],
            [0.02, -0.20, 0.0],
            [-0.02, -0.22, 0.0],
            [0.02, -0.22, 0.0],
            [0.0, -0.19, -0.02],
            [0.0, -0.23, 0.02],
            [0.0, -0.19, 0.02],
            [0.0, -0.23, -0.02],
        ],
        [[0, 1, 3, 2], [4, 5, 7, 6]],
        4,
    )
    with_far, _ = mesh.combine(face=head, far=far_bowtie)
    assert mesh.intersecting_faces(with_far, touch=0)["crossing"].size > 0
    _, clean_report = face.eye_rig(with_far)
    assert clean_report["closure_self_crossings"] == 0
    assert clean_report["blink_arc_self_crossings"] == [0, 0, 0, 0]

    # Perturb a non-rim vertex near eye.L outer corner so blink fold repair runs.
    pos = head.point["position"].copy()
    pos[1143] += [0.002, -0.002, 0.003]
    folded = head.replace(point={"position": pos})
    folded_out, folded_rep = face.eye_rig(folded)
    folded_far, _ = mesh.combine(face=folded, far=far_bowtie)
    far_out, far_rep = face.eye_rig(folded_far)
    assert folded_rep["blink_fold_vertices"] > 0
    assert far_rep["blink_fold_vertices"] == folded_rep["blink_fold_vertices"]
    assert folded_rep["closure_self_crossings"] == 0
    assert far_rep["closure_self_crossings"] == 0
    # Fold vertices zeroed in eye.blink.L are also zeroed in eye.blink_arc.L.
    base_out, _ = face.eye_rig(head)
    moved_in_base = np.linalg.norm(base_out["face"].point["morph/eye.blink.L"], axis=1) > 1e-6
    zeroed_blink = np.linalg.norm(folded_out["face"].point["morph/eye.blink.L"], axis=1) == 0.0
    repaired = moved_in_base & zeroed_blink
    assert np.any(repaired)
    assert np.all(np.linalg.norm(folded_out["face"].point["morph/eye.blink_arc.L"][repaired], axis=1) == 0.0)
    assert np.all(np.linalg.norm(far_out["face"].point["morph/eye.blink_arc.L"][: len(pos)][repaired], axis=1) == 0.0)


def test_morph_gaze_mix_guard_schema_and_profile_audit(head: Geometry) -> None:
    values, report = face.eye_rig(head, design={"gaze_mode": "morph", "turn_deg": 14})
    skeleton, expressions = values["skeleton"], values["expressions"]
    assert isinstance(skeleton, Skeleton)
    assert isinstance(expressions, Data)
    assert report["design"]["turn_deg"] == 14
    for name, entry in expressions.value.items():
        assert set(entry) == {"morphs", "joints"}, name
    gaze_names = {"eye.look_up", "eye.look_down", "eye.look_left", "eye.look_right"}
    explicit = export_names._explicit(expressions.to_plain(), gaze_names, {})  # noqa: SLF001
    assert gaze_names <= explicit.keys()

    for forbidden in (
        "eye.look_up",
        "eye.look_down",
        "eye.look_left",
        "eye.look_right",
        "eye.look_up.L",
        "expression.eye.slide_up.L",
        "expression.eye.slide_right.R",
    ):
        with pytest.raises(ValueError, match="yaw, pitch and blink"):
            face.eye_gaze(skeleton, expressions, mix={forbidden: 1.0})

    for shared_key, val in (("gaze_mode", "bone"), ("seal_gap_m", 0.0002)):
        with pytest.raises(ValueError, match="belongs to the lids"):
            face.eye_layers(values["face"], skeleton, design={shared_key: val})

    # Temple-only narrow wrap resolves enough rings without a single-ring warning.
    _, wrap_report = face.eye_rig(head, design={"anatomy": {"iris_side_wrap": [0.0, 0.2]}})
    assert not any("single ring" in w for w in wrap_report.get("warnings", ()))

    # Morph mode uses slide geometry for hidden_profile instead of bone rotation.
    shallow = head.replace(point={"position": head.point["position"] * np.array([1, 1, 0.4])})
    _, bone_rep = face.eye_rig(shallow, design={"gaze_mode": "bone", "turn_deg": 35})
    _, morph_rep = face.eye_rig(shallow, design={"gaze_mode": "morph", "turn_deg": 35})
    assert any("profile at yaw" in w for w in bone_rep.get("warnings", ()))
    assert not any("profile at yaw" in w for w in morph_rep.get("warnings", ()))
    _, flat_morph = face.eye_rig(
        shallow,
        design={"gaze_mode": "morph", "turn_deg": 35, "anatomy": {"iris_side_wrap": [0.0, 0.0]}},
    )
    assert not any("yaw_track" in w for w in flat_morph.get("warnings", ()))


def test_eye_layers_backing_flag_unions_with_explicit_roles(head: Geometry) -> None:
    values, _ = face.eye_rig(head)
    g, skeleton = values["face"], values["skeleton"]
    assert isinstance(g, Geometry)
    assert isinstance(skeleton, Skeleton)

    parts, report = face.eye_layers(g, skeleton, roles=["iris", "sclera"], backing=True)
    assert set(parts) == {"iris", "sclera", "backing"}
    assert not report["empty"]
    assert parts["backing"].point["position"].shape[0] > 0

    optics_only, _ = face.eye_layers(g, skeleton, roles=["iris"], backing=True)
    assert set(optics_only) == {"iris", "backing"}

    dedup, _ = face.eye_layers(g, skeleton, roles=["sclera", "backing"], backing=True)
    assert set(dedup) == {"sclera", "backing"}

    by_group, _ = face.eye_layers(g, skeleton, groups=["optics"], backing=True)
    assert set(by_group) == {"iris", "pupil", "highlight", "cornea", "backing"}

    with pytest.raises(ValueError, match="no eye role bogus"):
        face.eye_layers(g, skeleton, roles=["iris", "bogus"], backing=True)


def test_backing_bounded_to_eye_orbit_clears_ear_and_rear_skull(head: Geometry) -> None:
    # Add front-facing ear auricle, back-facing ear return, and rear-skull triangles directly behind the eye.
    ear_and_skull = np.array(
        [
            [0.044, 0.000, 0.006],
            [0.062, 0.000, 0.006],
            [0.062, 0.022, 0.006],
            [0.044, 0.022, 0.006],
            [0.044, 0.000, 0.002],
            [0.062, 0.000, 0.002],
            [0.062, 0.022, 0.002],
            [0.044, 0.022, 0.002],
            [0.015, -0.012, -0.025],
            [0.065, -0.012, -0.025],
            [0.065, 0.030, -0.025],
            [0.015, 0.030, -0.025],
        ],
        dtype=np.float32,
    )
    mirrored = ear_and_skull * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    quads_l = np.array([[0, 1, 2, 3], [7, 6, 5, 4], [11, 10, 9, 8]], dtype=np.uint32)
    quads_r = quads_l[:, ::-1] + len(ear_and_skull)
    extras = Geometry.polygons(np.r_[ear_and_skull, mirrored], np.r_[quads_l, quads_r].reshape(-1), 4)
    full_head, _ = mesh.combine(face=head, extras=extras)

    values, _ = face.eye_rig(full_head, design={"turn_deg": 12, "iris_depth": 0.075, "sclera_depth": 0.12})
    g, skeleton = values["face"], values["skeleton"]
    parts, _ = face.eye_layers(g, skeleton, roles=["iris", "sclera"], backing=True)
    backing = parts["backing"]
    assert not mesh.intersecting_faces(g, backing, touch=0)["crossing"].size
    assert not mesh.intersecting_faces(parts["sclera"], backing, touch=0)["crossing"].size
    # Backing rear wall remains strictly ahead of the ear and rear skull.
    assert float(backing.point["position"][:, 2].min()) > 0.010
    center = parts["iris"].point["position"][0]
    for dx in (0, 1, -1):
        assert len(mesh.ray_hits(backing, origins=[center], directions=[[dx, 0, -1]])["ray"])


def test_backing_clears_interior_anterior_depression_and_z_straddling_rear_fin() -> None:
    # 1. Curved narrow face with an interior anterior orbital depression behind side boundary z.
    curved = _narrow_eyes()
    pos = curved.point["position"].copy()
    for i, p in enumerate(pos):
        if 0.025 <= abs(p[0]) <= 0.045 and abs(p[1]) <= 0.008:
            pos[i, 2] -= 0.004 * np.exp(-(((abs(p[0]) - 0.035) / 0.006) ** 2))
    curved = curved.replace(point={"position": pos})
    vals_c, _ = face.eye_rig(curved)
    g_c, skel_c = vals_c["face"], vals_c["skeleton"]
    assert isinstance(g_c, Geometry)
    assert isinstance(skel_c, Skeleton)
    parts_c, _ = face.eye_layers(g_c, skel_c, roles=["sclera", "backing"], backing=True)
    assert not mesh.intersecting_faces(g_c, parts_c["backing"], touch=0)["crossing"].size
    assert not mesh.intersecting_faces(parts_c["sclera"], parts_c["backing"], touch=0)["crossing"].size
    blink_c = g_c.replace(
        point={"position": g_c.point["position"] + g_c.point["morph/eye.blink.L"] + g_c.point["morph/eye.blink.R"]}
    )
    assert not mesh.intersecting_faces(blink_c, parts_c["backing"], touch=0)["crossing"].size

    # 2. Z-straddling rear fin whose vertices sit outside (far - margin, far_ceiling) while crossing the box.
    base_h = _narrow_eyes()
    fin_l = np.array([[0.032, -0.002, -0.08], [0.038, -0.002, -0.08], [0.035, 0.002, -0.010]], dtype=np.float32)
    fin_r = fin_l * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    fins = Geometry.polygons(np.r_[fin_l, fin_r], np.array([0, 2, 1, 3, 4, 5], dtype=np.uint32), 3)
    with_fin, _ = mesh.combine(face=base_h, fins=fins)
    vals_f, _ = face.eye_rig(with_fin)
    g_f, skel_f = vals_f["face"], vals_f["skeleton"]
    assert isinstance(g_f, Geometry)
    assert isinstance(skel_f, Skeleton)
    parts_f, _ = face.eye_layers(g_f, skel_f, roles=["sclera", "backing"], backing=True)
    assert not mesh.intersecting_faces(g_f, parts_f["backing"], touch=0)["crossing"].size
    assert not mesh.intersecting_faces(parts_f["sclera"], parts_f["backing"], touch=0)["crossing"].size


def _dense_rolled_eyes(mult: int = 2, roll_m: float = 0.0008) -> Geometry:
    n_up, n_lo = 11 * mult, 8 * mult
    angles = np.r_[np.linspace(np.pi, 0.0, n_up + 1), np.linspace(0.0, -np.pi, n_lo + 1)[1:-1]]
    n = len(angles)
    points: list[list[float]] = []
    quads: list[list[int]] = []
    corners: dict[str, int] = {}
    rings = [1.0, 1.0 + 0.15 / mult, 1.0 + 0.35 / mult, 1.0 + 0.7 / mult, 1.6]
    for side, sign in (("L", 1), ("R", -1)):
        start = len(points)
        corners[f"eye.{side}.inner"] = start
        corners[f"eye.{side}.outer"] = start + n_up
        for r_i, scale in enumerate(rings):
            for a in angles:
                x = 0.0145 * scale * np.cos(a)
                y = 0.0035 * scale * np.sin(a)
                z = -0.3 * x - 8.0 * x**2 - (roll_m if r_i == 0 else 0.0)
                points.append([sign * (0.035 + x), y, z])
        for r_i in range(len(rings) - 1):
            base = start + r_i * n
            for i in range(n):
                a0, a1 = base + i, base + (i + 1) % n
                quads.append([a0, a1, a1 + n, a0 + n][::sign])
    marked: Geometry = mesh.set_landmarks(Geometry.polygons(points, quads, 4), points=corners)[0]
    return marked


def _rim_gap_m(g: Geometry, side: str, state: str) -> float:
    upper = _rim(g, side, "upper", state)
    lower = _rim(g, side, "lower", state)

    def directed(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
        worst = 0.0
        for p in a:
            best = float("inf")
            for i in range(len(b) - 1):
                edge = b[i + 1] - b[i]
                denom = float(np.dot(edge, edge))
                t = float(np.clip(np.dot(p - b[i], edge) / denom, 0.0, 1.0)) if denom > 0.0 else 0.0
                best = min(best, float(np.linalg.norm(p - (b[i] + t * edge))))
            worst = max(worst, best)
        return worst

    return max(directed(upper, lower), directed(lower, upper))


def test_dense_rolled_lids_and_default_expressions_stay_crossing_free() -> None:
    for mult, roll_m in ((2, 0.0008), (2, 0.0018), (4, 0.0018)):
        dense = _dense_rolled_eyes(mult=mult, roll_m=roll_m)
        values, report = face.eye_rig(dense, design={"seal_gap_m": 0.00005})
        g = values["face"]
        assert isinstance(g, Geometry)
        assert report["closure_self_crossings"] == 0, (mult, roll_m, report)
        assert report["blink_arc_self_crossings"] == [0, 0, 0, 0], (mult, roll_m, report)
        assert not report.get("warnings"), (mult, roll_m, report.get("warnings"))
        tris = packing.triangles(g)
        for state in ("eye.blink", "eye.smile", "eye.wink", "eye.sad", "eye.angry", "eye.wide", "eye.squint"):
            posed = g.point["position"] + g.point[f"morph/{state}.L"] + g.point[f"morph/{state}.R"]
            hits = native.intersecting_faces(posed, tris, touch=0.0)["crossing"]
            assert len(hits) == 0, (mult, roll_m, state, len(hits))
        # Bilateral closures stay tightly sealed and L/R symmetric without silent unsealing.
        for state in ("eye.blink", "eye.smile", "eye.wink"):
            gap_l = _rim_gap_m(g, "L", state)
            gap_r = _rim_gap_m(g, "R", state)
            assert gap_l < 1e-4, (mult, roll_m, state, gap_l)
            assert gap_r < 1e-4, (mult, roll_m, state, gap_r)
            assert abs(gap_l - gap_r) < 1e-5, (mult, roll_m, state, gap_l, gap_r)


def test_brow_rig_backs_off_on_self_crossing_without_triangle_reversal() -> None:
    # A sloped brow sheet that translates smoothly downward into a stationary horizontal outer-eye shelf:
    # zero rest crossings and zero triangle reversals at full scale, yet genuine 3D self-crossings occur.
    x = np.linspace(-0.06, 0.06, 25)
    y = np.linspace(0.0, 0.04, 17)
    pts = np.array([[a, b, 0.25 * (b - 0.024)] for b in y for a in x], dtype=np.float32)
    at = np.arange(len(pts)).reshape(len(y), len(x))
    quads = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 4)
    # Place stationary shelves strictly in front of y=0.0232 (z in [0.0002, 0.005]) so rest has 0 crossings,
    # while descending upper brow rows (z > 0.0002 for y > 0.0248) slice cleanly through y=0.0232.
    base_n = len(pts)
    shelves = np.array(
        [
            [0.015, 0.0232, 0.0002],
            [0.050, 0.0232, 0.0002],
            [0.050, 0.0232, 0.005],
            [0.015, 0.0232, 0.005],
            [-0.050, 0.0232, 0.0002],
            [-0.015, 0.0232, 0.0002],
            [-0.015, 0.0232, 0.005],
            [-0.050, 0.0232, 0.005],
        ],
        dtype=np.float32,
    )
    all_quads = np.r_[
        quads,
        [[base_n, base_n + 1, base_n + 2, base_n + 3], [base_n + 4, base_n + 5, base_n + 6, base_n + 7]],
    ]
    shelf_face = Geometry.polygons(np.r_[pts, shelves], all_quads.reshape(-1), 4)
    marks = {}
    for side, s in (("L", 1), ("R", -1)):
        for label, col in (("inner", 12 + s * 3), ("mid", 12 + s * 6), ("outer", 12 + s * 9)):
            marks[f"brow.{side}.{label}"] = {"face": 10 * 24 + min(col, 23), "triangle": 0, "barycentric": [1, 0, 0]}
        marks[f"eye.{side}.upper.00"] = {"face": 4 * 24 + min(12 + s * 6, 23), "triangle": 0, "barycentric": [1, 0, 0]}
    shelf_face = shelf_face.replace(whole={"landmarks": marks})
    tris = packing.triangles(shelf_face)
    assert len(native.intersecting_faces(shelf_face.point["position"], tris, touch=0.0)["crossing"]) == 0

    out, report = face.brow_rig(shelf_face, cheek_lift=False)
    g = out["face"]
    assert isinstance(g, Geometry)
    assert "brow.sad" in report["controls"]
    sad_ctrl = report["controls"]["brow.sad"]
    assert 0.0 < sad_ctrl["effective_scale"] < 1.0
    assert len(sad_ctrl["limiting_faces"]) > 0
    assert any("brow.sad" in w and "self-crossing" in w for w in report.get("warnings", ()))
    for weight in (0.5, 1.0):
        posed = g.point["position"] + weight * g.point["morph/brow.sad"]
        assert len(native.intersecting_faces(posed, tris, touch=0.0)["crossing"]) == 0, weight


def test_brow_rig_is_translation_invariant_on_off_center_faces(head: Geometry) -> None:
    shift = np.array([10.0, 5.0, 2.0], dtype=np.float32)
    centered_lm = _with_brows(head)
    expected_out, _ = face.brow_rig(centered_lm)
    expected = expected_out["face"]
    assert isinstance(expected, Geometry)

    # 1. Landmark-driven brows and cheek lifts on translated face (+X and -X).
    for offset in (shift, np.array([-8.0, 1.0, -3.0], dtype=np.float32)):
        moved = centered_lm.replace(point={"position": centered_lm.point["position"] + offset})
        got_out, _ = face.brow_rig(moved)
        got = got_out["face"]
        assert isinstance(got, Geometry)
        for name in expected_out["expressions"].value:
            np.testing.assert_allclose(got.point[f"morph/{name}"], expected.point[f"morph/{name}"], atol=1e-5)

    # 2. Single rest line mirrors across the translated face's X center, not global x = 0.
    line = [[0.02, 0.03], [0.04, 0.035], [0.052, 0.03]]
    base_curve, _ = face.brow_rig(head, brows={"rest": line})
    moved_head = head.replace(point={"position": head.point["position"] + shift})
    shifted_line = [[x + float(shift[0]), y + float(shift[1])] for x, y in line]
    moved_curve, report = face.brow_rig(moved_head, brows={"rest": shifted_line})
    assert isinstance(base_curve["face"], Geometry)
    assert isinstance(moved_curve["face"], Geometry)
    right_rest = np.asarray(report["brows"]["rest.R"])
    left_rest = np.asarray(report["brows"]["rest.L"])
    np.testing.assert_allclose(right_rest[:, 0], 2.0 * float(shift[0]) - left_rest[:, 0], atol=1e-5)
    for name in base_curve["expressions"].value:
        np.testing.assert_allclose(
            moved_curve["face"].point[f"morph/{name}"], base_curve["face"].point[f"morph/{name}"], atol=1e-5
        )

    # 3. Edge-region-only brows preserve inner-to-outer direction on translated faces.
    bare_centered = head.replace(edge=dict(base_curve["face"].edge), whole={"landmarks": {}})
    base_edges, _ = face.brow_rig(bare_centered, cheek_lift=False)
    bare_moved = moved_head.replace(edge=dict(moved_curve["face"].edge), whole={"landmarks": {}})
    edge_out, _ = face.brow_rig(bare_moved, cheek_lift=False)
    assert isinstance(base_edges["face"], Geometry)
    assert isinstance(edge_out["face"], Geometry)
    for name in edge_out["expressions"].value:
        np.testing.assert_allclose(
            edge_out["face"].point[f"morph/{name}"], base_edges["face"].point[f"morph/{name}"], atol=1e-5
        )


def test_eye_gaze_validates_joints_and_reports_missing_eye_bones() -> None:
    no_eyes = rig.append_chains(chains=[[("head", [0, 0, 0])]])
    with pytest.raises(ValueError, match=r"eye\.L.*joints") as exc_info:
        face.eye_gaze(no_eyes, yaw=10)
    assert "tuple.index" not in str(exc_info.value)

    custom = rig.append_chains(chains=[[("left_eye", [0.03, 0, 0])], [("right_eye", [-0.03, 0, 0])]])
    # The same joints mapping accepted by eye_rig (including "head") works directly.
    gaze = face.eye_gaze(custom, yaw=10, joints={"eye.L": "left_eye", "eye.R": "right_eye", "head": "head"})
    assert sorted(gaze.value["joints"]) == ["left_eye", "right_eye"]

    with pytest.raises(ValueError, match=r"lefteye.*left_eye"):
        face.eye_gaze(custom, yaw=10, joints={"eye.L": "lefteye", "eye.R": "right_eye"})
    with pytest.raises(ValueError, match=r"eye\.L.*eye\.R"):
        face.eye_gaze(custom, joints={"L": "left_eye", "R": "right_eye"})
    with pytest.raises(TypeError, match="joints"):
        face.eye_gaze(custom, joints=["left_eye", "right_eye"])
