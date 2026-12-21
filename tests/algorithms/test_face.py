import json
from pathlib import Path

import numpy as np
import pytest

from kata.algorithms import face, rig
from kata.core import algorithm, packing
from kata.core.value import Data, Geometry

ASSETS = Path(__file__).parents[2] / "assets"
EYES = json.loads((ASSETS / "presets/eyes/start.json").read_text())["design"]
RIG = json.loads((ASSETS / "face.json").read_text())


@pytest.fixture(scope="module")
def head() -> Geometry:
    geometry, _ = face.head_surface(design={"version": face.head_spec()["version"]})
    assert isinstance(geometry, Geometry)
    return geometry


def test_head_tables_quads_regions_and_stable_landmarks(head: Geometry) -> None:
    assert {"head_surface", "eye_rig", "eye_layers", "eye_gaze"} <= {name for name, _ in algorithm.TABLE}
    assert {"head_spec", "eye_fit", "face_measure"} <= algorithm.QUERIES.keys()
    spec = face.head_spec()
    assert {"skull", "ears", "controls"} <= spec.keys()
    assert np.all(head.face["size"] == 4)
    assert len(head.corner["normal"]) == len(head.corner["point"])
    regions = [mask for name, mask in head.face.items() if name.startswith("region/")]
    assert np.all(np.sum(regions, axis=0) == 1)
    assert "smooth_grazing" not in head.whole
    assert "eye.L.inner" in head.whole["landmarks"]
    anchors = list(head.whole["landmarks"].values())
    rows = packing.anchor_rows(head, anchors)
    for anchor, row in zip(anchors, rows, strict=True):
        assert set(anchor) == {"face", "triangle", "barycentric"}
        assert anchor["face"] == int(head.face["id"][row["face"] // 2])
        assert anchor["triangle"] == row["face"] % 2
    with pytest.raises(ValueError, match="version"):
        face.head_surface(design={})
    _, report = face.head_surface(design={"version": spec["version"], "controls": {"nose.tip": 1}}, derivatives=True)
    assert report["design"]["controls"]["nose.tip"] == 1
    assert "basis" in report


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
