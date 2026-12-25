from typing import Any

import numpy as np
import pytest

from kata.algorithms import expression, face, mesh, rig, shape, skin
from kata.core import algorithm, packing
from kata.core.value import Data, Geometry, Skeleton
from tests.algorithms.face_fixtures import face_mask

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
    # With a pivot of its own the eye is not moved back, so what shows is told.
    fixed = {"iris_box": tall, "iris_depth": 0.0, "anatomy": {"pivot": [0, 0, -0.8]}}
    _, report = face.eye_rig(head, design=fixed, lids={"eye.blink": low})
    assert any("protrude" in text and "eye.blink" in text for text in report["warnings"])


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
    assert any("protrude" in text and "yaw 30" in text for text in far)
    assert not any("protrude" in text for text in near)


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
    with pytest.raises(ValueError, match="yaw and pitch"):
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
    with pytest.raises(ValueError, match="blink"):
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
