"""Probe the fitted eye in the same poses that a consumer of the rig can make."""

import itertools

import numpy as np
import pytest

from kata.algorithms import face, mesh, rig, skin
from kata.core import packing
from kata.core.value import Data
from tests.algorithms.face_fixtures import face_mask


@pytest.mark.parametrize(
    ("shape", "design", "yaw", "pitch"),
    [
        ("tilt", {"turn_deg": 35}, -17.5, 0.0),
        ("roll", {}, 7.5, 7.5),
        ("thin", {"lid_depth": 0.002}, -7.5, 0.0),
    ],
)
def test_closed_skin_covers_the_optics_between_turns(
    shape: str, design: dict[str, float], yaw: float, pitch: float
) -> None:
    head = face_mask()
    p = head.point["position"].astype(float)
    if shape == "tilt":
        p[:, 1] += 0.25 * p[:, 0]
    elif shape == "roll":
        a = np.radians(15)
        p[:, :2] = p[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    values, _ = face.eye_rig(head.replace(point={"position": p}), design=design)
    skeleton = values["skeleton"]
    gaze = face.eye_gaze(skeleton, values["expressions"], yaw=yaw, pitch=pitch, blink=1.0)
    bones = rig.pose_skeleton(skeleton, pose=gaze)
    closed = skin.pose_skin(values["face"], bones, pose=gaze, rest=skeleton)
    for level in ("coarse", "standard", "fine"):
        layers, _ = face.eye_layers(values["face"], skeleton, roles=["iris", "cornea"], tessellation=level)
        for name, part in layers.items():
            moved = skin.pose_skin(part, bones, pose=gaze, rest=skeleton)
            assert len(mesh.intersecting_faces(moved, closed, touch=0)["crossing"]) == 0, (level, name)


@pytest.mark.parametrize("turn", [20, 35])
def test_the_fitted_white_clears_linear_blends_of_gaze_and_named_looks(turn: int) -> None:
    values, _ = face.eye_rig(face_mask(), design={"turn_deg": turn})
    skeleton, table = values["skeleton"], values["expressions"]
    parts, _ = face.eye_layers(values["face"], skeleton, roles=["iris", "sclera"])
    endpoints = {
        "eye.look_left": (turn, 0),
        "eye.look_right": (-turn, 0),
        "eye.look_up": (0, turn),
        "eye.look_down": (0, -turn),
    }
    for named in (False, True):
        points = {(0, 0): parts["iris"].point["position"]}
        for name, (x, y) in endpoints.items():
            gaze = Data(table.value[name]) if named else face.eye_gaze(skeleton, table, yaw=x, pitch=y)
            bones = rig.pose_skeleton(skeleton, pose=gaze)
            points[x, y] = skin.pose_skin(parts["iris"], bones, pose=gaze, rest=skeleton).point["position"]
        for x, y in itertools.product((-turn, 0, turn), repeat=2):
            middle = (points[x, 0] + points[0, y]) / 2
            hits = mesh.ray_hits(
                parts["sclera"],
                origins=middle + np.array([0, 0, 0.05]),
                directions=np.tile([0, 0, -1.0], (len(middle), 1)),
            )
            assert {0, len(middle) // 2} <= set(hits["ray"])
            assert np.all(hits["point"][:, 2] < middle[hits["ray"], 2]), (named, x, y)


def test_rigid_iris_reports_an_unavoidable_white_crossing() -> None:
    design = {"turn_deg": 35, "anatomy": {"lid_radius": 0.75, "yaw_track": 0}}
    values, report = face.eye_rig(face_mask(), design=design)
    _, layers = face.eye_layers(values["face"], values["skeleton"])
    for result in (report, layers):
        assert any("behind" in line and "turn_deg" in line for line in result.get("warnings", []))
    _, repeated = face.eye_rig(values["face"], values["skeleton"])
    assert repeated["design"]["sclera_depth"] == report["design"]["sclera_depth"]


def test_profile_warning_matches_the_mirrored_facing_of_the_iris() -> None:
    head = face_mask()
    shallow = head.replace(point={"position": head.point["position"] * np.array([1, 1, 0.4])})
    for turn in (15, 35):
        values, report = face.eye_rig(shallow, design={"turn_deg": turn})
        skeleton = values["skeleton"]
        parts, layers = face.eye_layers(values["face"], skeleton, roles=["iris"])
        iris = parts["iris"]
        triangles = packing.triangles(iris)
        for sign in (1, -1):
            gaze = face.eye_gaze(skeleton, values["expressions"], yaw=-sign * turn)
            bones = rig.pose_skeleton(skeleton, pose=gaze)
            p = skin.pose_skin(iris, bones, pose=gaze, rest=skeleton).point["position"]
            near = (triangles[:, 0] < len(p) // 2) == (sign > 0)
            a, b, c = np.moveaxis(p[triangles[near]], 1, 0)
            visible = np.any(sign * np.cross(b - a, c - a)[:, 0] > 0)
            assert bool(visible) == (turn == 15)
            for result in (report, layers):
                loss = [line for line in result.get("warnings", []) if "profile" in line and "yaw" in line]
                assert bool(loss) != bool(visible)
                if loss:
                    assert str(-sign * turn) in loss[0]


@pytest.mark.parametrize(("turn", "track"), [(75, 0.45), (80, 0.45), (75, 0.0)])
def test_impossible_white_depth_keeps_the_rig_buildable(turn: int, track: float) -> None:
    design = {"turn_deg": turn, "anatomy": {"yaw_track": track}}
    values, report = face.eye_rig(face_mask(), design=design)
    assert any("turn_deg" in w and "lid_radius" in w for w in report["warnings"])
    assert any("linear gaze blend" in w for w in report["warnings"])
    resolved = report["design"]
    assert resolved["sclera_depth"] < resolved["anatomy"]["lid_radius"]
    face.eye_layers(values["face"], values["skeleton"])
    _, rerig = face.eye_rig(values["face"], values["skeleton"])
    assert rerig["design"]["sclera_depth"] == resolved["sclera_depth"]


def test_wide_and_each_lid_states_clear_iris_in_surprised() -> None:
    # A shallow curved face with a tight lid radius and flat iris causes lowered/widened Lid::Each states
    # (eye.wide, eye.squint, eye.angry, eye.sad) to dip behind the iris unless clear_raised_lids raises them.
    head = face_mask()
    design = {
        "gaze_mode": "morph",
        "turn_deg": 12.0,
        "iris_depth": 0.04,
        "sclera_depth": 0.14,
        "lid_depth": 0.008,
        "anatomy": {"lid_radius": 0.65, "iris_flatten": 1.0},
    }
    values, report = face.eye_rig(head, design=design)
    skeleton, table = values["skeleton"], values["expressions"]
    parts, _ = face.eye_layers(values["face"], skeleton, roles=["iris", "cornea"])
    assert not any("protrude" in w for w in report.get("warnings", ()))

    for state in ("eye.wide", "eye.squint", "eye.angry", "eye.sad", "eye.smile", "eye.wink"):
        for yaw, pitch in ((0.0, 0.0), (12.0, 0.0), (-12.0, 0.0), (0.0, 12.0), (0.0, -12.0)):
            gaze = face.eye_gaze(skeleton, table, yaw=yaw, pitch=pitch, mix={state: 1.0})
            bones = rig.pose_skeleton(skeleton, pose=gaze)
            posed_face = skin.pose_skin(values["face"], bones, pose=gaze, rest=skeleton)
            for role, part in parts.items():
                posed_part = skin.pose_skin(part, bones, pose=gaze, rest=skeleton)
                assert len(mesh.intersecting_faces(posed_part, posed_face, touch=0)["crossing"]) == 0, (
                    state,
                    role,
                    yaw,
                    pitch,
                )


def test_optic_setback_clears_lid_return_across_swept_morph_gaze() -> None:
    # Recess a subset of opening rim vertices backward so swept iris/cornea chords pass over them between disk probes.
    head = face_mask()
    pos = head.point["position"].astype(float).copy()
    rim_mask = (np.abs(np.abs(pos[:, 0]) - 0.035) < 0.014) & (np.abs(pos[:, 1] - 0.006) < 0.007)
    # Recess upper-outer opening rim vertices relative to surrounding face skin.
    recess = rim_mask & (pos[:, 1] > 0.007) & (np.abs(pos[:, 0]) > 0.035)
    pos[recess, 2] -= 0.0018
    recessed = head.replace(point={"position": pos.astype(np.float32)})

    seal_gap_m = 0.00005
    design = {
        "gaze_mode": "morph",
        "turn_deg": 14.0,
        "iris_depth": 0.06,
        "sclera_depth": 0.16,
        "lid_depth": 0.012,
        "seal_gap_m": seal_gap_m,
        "anatomy": {"lid_radius": 0.85, "iris_flatten": 1.0},
    }
    values, rig_report = face.eye_rig(recessed, design=design)
    skeleton, table = values["skeleton"], values["expressions"]
    parts, layer_report = face.eye_layers(values["face"], skeleton, roles=["lid", "iris", "cornea", "sclera"])

    for rep in (rig_report, layer_report):
        assert not any("lid return still crosses" in w for w in rep.get("warnings", ()))
        for side in ("L", "R"):
            residuals = [s["residual_m"] for s in rep["clearance"][side] if s["residual_m"] is not None]
            assert residuals
            assert min(residuals) >= seal_gap_m - 1e-6, (side, min(residuals))

    for yaw, pitch in itertools.product((-14.0, 0.0, 14.0), repeat=2):
        for blink in (0.0, 0.5, 1.0):
            gaze = face.eye_gaze(skeleton, table, yaw=yaw, pitch=pitch, blink=blink)
            bones = rig.pose_skeleton(skeleton, pose=gaze)
            lid = skin.pose_skin(parts["lid"], bones, pose=gaze, rest=skeleton)
            for role in ("iris", "cornea"):
                optic = skin.pose_skin(parts[role], bones, pose=gaze, rest=skeleton)
                assert len(mesh.intersecting_faces(optic, lid, touch=0)["crossing"]) == 0, (role, yaw, pitch, blink)
