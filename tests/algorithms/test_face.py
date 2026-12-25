from typing import Any

import numpy as np
import pytest

from kata.algorithms import face, mesh, rig, skin
from kata.core import algorithm, packing
from kata.core.value import Data, Geometry, Skeleton
from tests.algorithms.face_fixtures import face_mask

EYES: dict[str, Any] = {
    "iris_width": 0.60,
    "iris_height": 0.625,
    "iris_out": -0.05,
    "iris_up": 0.072,
    "socket_depth": 0.085,
    "iris_depth": 0.071,
    "iris_recess": 0.016,
    "pupil_width": 0.14,
    "pupil_height": 0.205,
    "blink_arc": 0.035,
    "lower_blink_arc": -0.01,
    "blink_corners": [-0.024, -0.046],
    "brow": {"height": 0.53, "width": 1.08, "thickness": 0.066, "arch": 0.086, "tilt": 0.046},
    "lid_poses": {
        "wide": [0.16, -0.08, 0.0],
        "squint": [-0.18, 0.30, 0.0],
        "angry": [-0.21, 0.06, 0.52],
        "sad": [-0.13, 0.08, -0.41],
        "smile": 0.4,
        "wink": 0.34,
    },
    "lid_follow": {"upper": 0.48, "lower": 0.48},
    "anatomy": {
        "lid_radius": 1.0,
        "lid_pitch": 6.0,
        "iris_flatten": 1.0,
        "iris_side_wrap": [0.0, 0.55],
        "corner_forward": 0.05,
        "lid_flare": 2.0,
        "iris_slope": [0.0, 0.0],
    },
    "sclera_depth": 0.091,
    "contour": {
        "upper": [
            [-0.5, -0.035714],
            [-0.492404, -0.02],
            [-0.469846, 0.019],
            [-0.433013, 0.069],
            [-0.383022, 0.128],
            [-0.321394, 0.1748],
            [-0.25, 0.203886],
            [-0.17101, 0.226383],
            [-0.086824, 0.241835],
            [0, 0.25],
            [0.086824, 0.250817],
            [0.17101, 0.243],
            [0.25, 0.223],
            [0.321394, 0.197],
            [0.383022, 0.162],
            [0.433013, 0.122],
            [0.469846, 0.081],
            [0.492404, 0.048],
            [0.5, 0.035714],
        ],
        "lower": [
            [-0.5, -0.035714],
            [-0.492404, -0.048],
            [-0.469846, -0.086],
            [-0.433013, -0.133],
            [-0.383022, -0.174],
            [-0.321394, -0.206],
            [-0.25, -0.2396],
            [-0.17101, -0.250813],
            [-0.086824, -0.254238],
            [0, -0.25],
            [0.086824, -0.238414],
            [0.17101, -0.219954],
            [0.25, -0.195224],
            [0.321394, -0.161],
            [0.383022, -0.124],
            [0.433013, -0.077],
            [0.469846, -0.021],
            [0.492404, 0.02],
            [0.5, 0.035714],
        ],
    },
    "lid_inset": 0.011,
    "lid_depth": 0.012,
    "concavity": 0.0,
    "lid_overhang": 0.0,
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
    assert len(g.corner["normal"]) == len(g.corner["point"])
    np.testing.assert_array_equal(g.face["id"], head.face["id"])
    for name in ("region/nose", "region/skin"):
        np.testing.assert_array_equal(g.face[name], head.face[name])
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
        face.eye_rig(bare, design=EYES)
    triangles = packing.triangles(head)
    rows = packing.anchor_rows(head, corners.values())
    at = {
        name: head.point["position"][triangles[row["face"]][np.argmax(row["barycentric"])]] + [0, 0, 1e-3]
        for name, row in zip(corners, rows, strict=True)
    }
    named, report = mesh.set_landmarks(bare, points={name: place.tolist() for name, place in at.items()})
    expected = face.eye_rig(head, design=EYES)[0]["face"]
    np.testing.assert_array_equal(
        face.eye_rig(named, design=EYES)[0]["face"].point["position"], expected.point["position"]
    )
    assert report["distance_m"].keys() == corners.keys()
    assert not report["warnings"]
    inside, _ = mesh.set_landmarks(named, points={"eye.L.inner": [0.0, 0.0, 1.0]})
    with pytest.raises(ValueError, match=r"landmark eye\.L\.inner is not on an open edge"):
        face.eye_rig(inside, design=EYES)


def test_rig_preserves_named_rims_and_reports_bindings(head: Geometry) -> None:
    result, report = face.eye_rig(head, design=Data(EYES).value, keep_rims=("L",))
    assert set(result) == {"face", "skeleton"}
    assert report["bound_rims"] == ["L"]
    assert "eye.blink" in report["expression_binds"]
    assert report["expression_binds"]["eye.half"]["morphs"][0]["slot"] == "head.face"
    assert "skin_joint" not in head.point
    g = result["face"]
    assert isinstance(g, Geometry)
    marks = head.whole["landmarks"]
    rows = packing.anchor_rows(head, [v for k, v in marks.items() if k.startswith("eye.L.")])
    assert rows
    for anchor in rows:
        vertex = packing.triangles(head)[anchor["face"], np.argmax(anchor["barycentric"])]
        np.testing.assert_allclose(g.point["position"][vertex], head.point["position"][vertex])
    assert "materials" not in g.whole


def test_layer_keys_follow_selection_even_when_geometry_is_absent(head: Geometry) -> None:
    values, _ = face.eye_rig(head, design=EYES)
    layers, _ = face.eye_layers(**values, design=EYES, groups=["optics"])
    assert set(layers) == {"iris", "pupil", "cornea", "highlight"}
    disabled, report = face.eye_layers(**values, design=EYES, overrides={"glints": []}, roles=tuple(layers))
    assert disabled.keys() == layers.keys()
    assert report["empty"] == ["highlight"]
    assert not disabled["highlight"].point
    assert "region/eye.L.iris" in disabled["iris"].face
    assert all("material" not in g.face for g in layers.values())
    with pytest.raises(ValueError, match="groups or roles"):
        face.eye_layers(**values, design=EYES, roles=["iris"], groups=["ink"])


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
def test_pixel_fit_preserves_screen_glints_and_calibrates_depth(sign: int) -> None:
    inner, outer = 100 - sign * 50, 100 + sign * 50
    fit = face.eye_fit(
        [(inner, 50), (100, 20), (outer, 50)],
        [(inner, 50), (100, 80), (outer, 50)],
        iris=[70, 20, 130, 80],
        glints=[[82, 44, 88, 48]],
        profile={"width_px": 200, "socket_px": 10, "corner_px": 8, "spacing_px": 400},
        prior=EYES,
    )
    design = fit["design"]
    assert design["socket_depth"] == pytest.approx(0.05)
    assert design["corner_recess"] == pytest.approx(0.02)
    assert design["glints"][0]["x"] == pytest.approx(-0.5)
    np.testing.assert_allclose(design["contour"]["upper"][0], [-0.5, 0])
    assert fit["t"]["upper"] == pytest.approx([0, 0.5, 1])


def test_measure_reports_absent_features_and_controls(head: Geometry) -> None:
    report = face.face_measure({"head.face": head}, rig=RIG, samples={"rest": {}, "bad": {"missing": 1}})
    assert "brow.L" in report["missing_features"]
    assert "eye.L" in report["expressions"]["rest"]["features"]
    assert report["missing"] == ["bad"]
    with pytest.raises(ValueError, match=r"iris|brow|region"):
        face.face_measure({"head.face": head}, rig=RIG, strict=True)


@pytest.mark.gpu
def test_travel_skins_the_iris(head: Geometry) -> None:
    values, report = face.eye_rig(head, design=EYES)
    layers, _ = face.eye_layers(**values, design=EYES, roles=["iris"])
    parts = {"head.face": values["face"], "eye.iris": layers["iris"]}
    measured = face.face_measure(
        parts,
        rig=RIG,
        skeleton=values["skeleton"],
        expressions=Data(report["expression_binds"]),
        samples={},
        measure_travel=True,
        pitch_deg=10,
    )
    assert measured["eyes"]["L"]["iris_travel"]["degrees"] == 10


def test_rim_profile_and_frozen_design_feed_eye_rig(head: Geometry) -> None:
    upper = [(20, 50), (75, 25), (120, 45)]
    lower = [(20, 50), (40, 65), (75, 75), (120, 45)]
    rim = {"upper": [40, 32, 60], "lower": [40, 41, 48, 60]}
    fit = face.eye_fit(upper, lower, profile={"width_px": 200, "rim_px": rim}, prior=Data(EYES).value)
    assert fit["design"]["contour"]["recess"]["upper"] == pytest.approx([0, -0.04, 0.1])
    _, report = face.eye_rig(head, design=fit["design"])
    assert report["design"]["contour"]["recess"]["upper"] == pytest.approx([0, -0.04, 0.1])
    with pytest.raises(ValueError, match="corner"):
        face.eye_fit(upper, lower[::-1])
    with pytest.raises(ValueError, match="width_px"):
        face.eye_fit(upper, lower, profile={"rim_px": rim})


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
    disabled, report = face.eye_layers(**values, design=EYES, overrides={"glints": []}, roles=["iris", "highlight"])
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
        face.eye_fit(upper, lower, profile={"width_px": float("nan"), "socket_px": 5})
    with pytest.raises(ValueError, match="width_px"):
        face.eye_fit(upper, lower, profile={"width_px": float("inf"), "socket_px": 5})
    with pytest.raises(ValueError, match="pixel box"):
        face.eye_fit(upper, lower, iris=[0, 0, float("inf"), 10])
    for bad_w in (0.0, -0.2, float("nan")):
        bad_prior = {**EYES, "iris_width": bad_w}
        with pytest.raises(ValueError, match="iris_width"):
            face.eye_fit(upper, lower, glints=[[40, 40, 60, 60]], prior=bad_prior)


def test_unilateral_blink_arc_and_asymmetric_eye_gaze(head: Geometry) -> None:
    values, report = face.eye_rig(head, design=EYES)
    g = values["face"]
    assert isinstance(g, Geometry)
    assert "morph/eye.blink_arc" not in g.point
    assert "morph/eye.blink_arc.L" in g.point
    assert "morph/eye.blink_arc.R" in g.point
    assert "eye.blink_arc.L" in report["expression_binds"]
    assert "eye.blink_arc.R" in report["expression_binds"]
    half_morphs = [entry["morph"] for entry in report["expression_binds"]["eye.half"]["morphs"]]
    assert half_morphs == ["eye.blink", "eye.blink_arc.L", "eye.blink_arc.R"]

    skeleton = values["skeleton"]
    assert isinstance(skeleton, Skeleton)
    expressions = Data(report["expression_binds"])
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
    assert wink.value["expressions"]["eye.lower_lift.R"] == pytest.approx(1.0)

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
    default_layers, default_report = face.eye_layers(**values, design=EYES)
    coarse_layers, coarse_report = face.eye_layers(**values, design=EYES, tessellation="coarse")
    fine_layers, fine_report = face.eye_layers(**values, design=EYES, tessellation="fine")
    custom_layers, custom_report = face.eye_layers(
        **values,
        design=EYES,
        tessellation={"preset": "coarse", "iris": [24, 3]},
        roles=["iris", "pupil"],
    )

    coarse_non_lid = sum(len(g.face["size"]) for role, g in coarse_layers.items() if role != "lid")
    default_total = sum(len(g.face["size"]) for g in default_layers.values())
    fine_total = sum(len(g.face["size"]) for g in fine_layers.values())
    assert 400 <= coarse_non_lid <= 1200
    assert coarse_non_lid < default_total < fine_total
    assert fine_total > 20_000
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
        face.eye_layers(**values, design=EYES, tessellation="nonexistent")
    with pytest.raises(ValueError, match="tessellation"):
        face.eye_layers(**values, design=EYES, tessellation={"iris": [2, 1]})
    with pytest.raises(ValueError, match="tessellation"):
        face.eye_layers(**values, design=EYES, tessellation={"iris": [1000, 12]})
