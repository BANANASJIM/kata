"""Probe the fitted eye in the same poses that a consumer of the rig can make."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from kata.algorithms import expression, face, mesh, rig, skin, surface
from kata.core import packing
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native
from tests.algorithms.face_fixtures import face_mask

if TYPE_CHECKING:
    from numpy.typing import NDArray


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


def _head_with_ear_and_skull() -> Geometry:
    base = face_mask()
    ear_and_skull = np.array(
        [
            [0.044, 0.000, 0.006],
            [0.064, 0.000, 0.006],
            [0.064, 0.022, 0.006],
            [0.044, 0.022, 0.006],
            [0.044, 0.000, 0.002],
            [0.064, 0.000, 0.002],
            [0.064, 0.022, 0.002],
            [0.044, 0.022, 0.002],
            [0.015, -0.012, -0.025],
            [0.068, -0.012, -0.025],
            [0.068, 0.030, -0.025],
            [0.015, 0.030, -0.025],
        ],
        dtype=np.float32,
    )
    mirrored = ear_and_skull * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    quads_l = np.array([[0, 1, 2, 3], [7, 6, 5, 4], [11, 10, 9, 8]], dtype=np.uint32)
    quads_r = quads_l[:, ::-1] + len(ear_and_skull)
    extras = Geometry.polygons(np.r_[ear_and_skull, mirrored], np.r_[quads_l, quads_r].reshape(-1), 4)
    head, _ = mesh.combine(face=base, extras=extras)
    assert isinstance(head, Geometry)
    return head


def _assert_socket_sightlines_closed(g: Geometry, parts: dict[str, Geometry], *, include_lid: bool = False) -> None:
    f_pos, f_tris = g.point["position"], packing.triangles(g)
    layer_names = ("sclera", "backing", "iris", "lid") if include_lid else ("sclera", "backing", "iris")
    eye_parts = [parts[name] for name in layer_names]
    eye_pos = np.vstack([p.point["position"] for p in eye_parts]).astype(np.float32)
    off = 0
    tris_list = []
    for p in eye_parts:
        tris_list.append(packing.triangles(p) + off)
        off += len(p.point["position"])
    eye_tris = np.vstack(tris_list).astype(np.uint32)

    upper_names = sorted(k for k in g.whole["landmarks"] if k.startswith("eye.L.upper."))
    lower_names = sorted(k for k in g.whole["landmarks"] if k.startswith("eye.L.lower."))
    rows = packing.anchor_rows(g, [g.whole["landmarks"][k] for k in upper_names + lower_names])
    rim_pts = np.einsum("nk,nkc->nc", [r["barycentric"] for r in rows], f_pos[f_tris[[r["face"] for r in rows]]])
    center, span = rim_pts.mean(axis=0), np.ptp(rim_pts, axis=0)
    rim_back_z = float(rim_pts[:, 2].min())

    for yaw_deg in (42.0, -42.0, 85.0, 89.0):
        rad = np.radians(yaw_deg)
        cam_dir = np.array([np.sin(rad), 0.0, np.cos(rad)])
        ray_dir = -cam_dir
        right_ax = np.array([np.cos(rad), 0.0, -np.sin(rad)])
        uu, vv = np.meshgrid(
            np.linspace(-0.6 * span[0], 0.6 * span[0], 41), np.linspace(-0.6 * span[1], 0.6 * span[1], 31)
        )
        targets = center + uu.reshape(-1, 1) * right_ax + vv.reshape(-1, 1) * np.array([0.0, 1.0, 0.0])
        origins = targets + cam_dir * 0.2
        dirs = np.broadcast_to(ray_dir, origins.shape).astype(np.float32)
        f_hits = native.ray_hits(f_pos, f_tris, origins.astype(np.float32), dirs, all_hits=True)
        e_hits = native.ray_hits(eye_pos, eye_tris, origins.astype(np.float32), dirs, all_hits=True)
        first_ff = np.full(len(origins), np.inf)
        first_fb = np.full(len(origins), np.inf)
        if len(f_hits["ray"]):
            tri_pts = f_pos[f_tris[f_hits["triangle_row"]]]
            front = (np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]) @ ray_dir) < 0
            np.minimum.at(first_ff, f_hits["ray"][front], f_hits["distance"][front])
            np.minimum.at(first_fb, f_hits["ray"][~front], f_hits["distance"][~front])
        first_eye = np.full(len(origins), np.inf)
        if len(e_hits["ray"]):
            e_pts = eye_pos[eye_tris[e_hits["triangle_row"]]]
            e_front = (np.cross(e_pts[:, 1] - e_pts[:, 0], e_pts[:, 2] - e_pts[:, 0]) @ ray_dir) < 0
            np.minimum.at(first_eye, e_hits["ray"][e_front], e_hits["distance"][e_front])
        assert int(((first_eye < first_ff) & (first_eye < first_fb)).sum()) > 50, yaw_deg
        fb_leaks = np.where((first_fb < first_ff) & (first_fb < first_eye))[0]
        if include_lid or yaw_deg >= 0.0:
            assert len(fb_leaks) == 0, (yaw_deg, include_lid, len(fb_leaks))
        else:
            # Without a morphing lid wall, only rays grazing inside the blink-swept outer lid rim may
            # touch the anterior cheek back-face; zero rays may escape to the rear temple, ear, or skull.
            leak_pts = origins[fb_leaks] + first_fb[fb_leaks, None] * ray_dir
            assert int((leak_pts[:, 2] < rim_back_z - 0.006).sum()) == 0, (yaw_deg, leak_pts)
        if yaw_deg >= 85.0:
            t_mid = -origins[:, 0] / ray_dir[0]
            p_mid = origins + t_mid[:, None] * ray_dir
            in_socket = (
                (p_mid[:, 1] >= rim_pts[:, 1].min())
                & (p_mid[:, 1] <= rim_pts[:, 1].max())
                & (p_mid[:, 2] >= rim_pts[:, 2].min())
                & (p_mid[:, 2] <= rim_pts[:, 2].max())
            )
            assert int((in_socket & np.isinf(first_eye) & (first_ff > t_mid)).sum()) == 0, yaw_deg


def test_eye_backing_closes_oblique_and_profile_sightlines_without_skin_crossings() -> None:
    head = _head_with_ear_and_skull()
    for lid_depth, roles, include_lid in (
        (0.004, ["iris", "sclera"], False),
        (0.04, ["iris", "sclera", "lid"], True),
    ):
        design = {
            "gaze_mode": "morph",
            "turn_deg": 10.0,
            "iris_depth": 0.14,
            "sclera_depth": 0.26,
            "lid_depth": lid_depth,
            "lid_shadow": 0.0,
        }
        values, _ = face.eye_rig(head, design=design)
        g, skeleton, table = values["face"], values["skeleton"], values["expressions"]
        assert isinstance(g, Geometry)
        parts, _ = face.eye_layers(g, skeleton, roles=roles, backing=True)
        backing = parts["backing"]

        assert len(mesh.intersecting_faces(backing, touch=0)["crossing"]) == 0
        for role in roles:
            assert len(mesh.intersecting_faces(backing, parts[role], touch=0)["crossing"]) == 0, (lid_depth, role)
        for blink in (0.0, 0.5, 1.0):
            gaze = face.eye_gaze(skeleton, table, blink=blink)
            bones = rig.pose_skeleton(skeleton, pose=gaze)
            posed_face = skin.pose_skin(g, bones, pose=gaze, rest=skeleton)
            assert len(mesh.intersecting_faces(backing, posed_face, touch=0)["crossing"]) == 0, (lid_depth, blink)
        for state in ("eye.smile", "eye.wide", "eye.squint"):
            gaze = face.eye_gaze(skeleton, table, mix={state: 1.0})
            bones = rig.pose_skeleton(skeleton, pose=gaze)
            posed_face = skin.pose_skin(g, bones, pose=gaze, rest=skeleton)
            assert len(mesh.intersecting_faces(backing, posed_face, touch=0)["crossing"]) == 0, (lid_depth, state)

        _assert_socket_sightlines_closed(g, parts, include_lid=include_lid)


def _symmetric_box_pair(verts_l: NDArray[np.float32]) -> Geometry:
    verts_r = verts_l * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    quads_l = np.array(
        [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [3, 2, 6, 7], [0, 3, 7, 4], [1, 5, 6, 2]],
        dtype=np.uint32,
    )
    quads_r = quads_l[:, ::-1] + len(verts_l)
    return Geometry.polygons(np.r_[verts_l, verts_r], np.r_[quads_l, quads_r].reshape(-1), 4)


def _assert_backing_clear_across_poses(
    g: Geometry,
    skeleton: Skeleton,
    table: Data,
    parts: dict[str, Geometry],
    *,
    check_lid: bool = False,
) -> None:
    backing = parts["backing"]
    assert len(mesh.intersecting_faces(backing, touch=0)["crossing"]) == 0
    for role in ("sclera", "iris"):
        if role in parts:
            assert len(mesh.intersecting_faces(backing, parts[role], touch=0)["crossing"]) == 0, role
    pose_specs: list[tuple[str, dict[str, Any]]] = [
        ("rest", {}),
        ("blink", {"blink": 1.0}),
        ("half_blink", {"blink": 0.5}),
        ("look_up", {"pitch": 10.0}),
        ("look_down", {"pitch": -10.0}),
        ("smile", {"mix": {"eye.smile": 1.0}}),
        ("wide", {"mix": {"eye.wide": 1.0}}),
        ("squint", {"mix": {"eye.squint": 1.0}}),
    ]
    for name, kwargs in pose_specs:
        gaze = face.eye_gaze(skeleton, table, **kwargs)
        bones = rig.pose_skeleton(skeleton, pose=gaze)
        posed_face = skin.pose_skin(g, bones, pose=gaze, rest=skeleton)
        assert len(mesh.intersecting_faces(backing, posed_face, touch=0)["crossing"]) == 0, name
        if check_lid:
            posed_lid = skin.pose_skin(parts["lid"], bones, pose=gaze, rest=skeleton)
            assert len(mesh.intersecting_faces(backing, posed_lid, touch=0)["crossing"]) == 0, name


def test_eye_backing_clears_steep_temple_and_medial_cavity_symmetrically() -> None:
    base = face_mask()
    # 1. Strictly-behind medial cavity (x in [0.005, 0.022], z in [0.041, 0.045]).
    cavity = _symmetric_box_pair(
        np.array(
            [
                [0.005, -0.005, 0.045],
                [0.022, -0.005, 0.045],
                [0.022, 0.025, 0.045],
                [0.005, 0.025, 0.045],
                [0.005, -0.005, 0.041],
                [0.022, -0.005, 0.041],
                [0.022, 0.025, 0.041],
                [0.005, 0.025, 0.041],
            ],
            dtype=np.float32,
        )
    )
    head_cav, _ = mesh.combine(face=base, cavity=cavity)
    assert isinstance(head_cav, Geometry)

    # 2. Steep vertical temple wall curving past 90 degrees laterally (both coarse cage and smooth subd).
    pos = base.point["position"].copy()
    excess = np.maximum(np.abs(pos[:, 0]) - 0.050, 0.0)
    pos[:, 2] -= 2.2 * (excess / 0.015) ** 2 * 0.012
    steep_head = base.replace(point={"position": pos.astype(np.float32)})
    steep_subd, _ = surface.subd_evaluate(steep_head, level=1)
    assert isinstance(steep_subd, Geometry)

    for label, candidate, sym_limit in (
        ("medial_cavity", head_cav, 5e-4),
        ("steep_temple", steep_head, None),
        ("steep_temple_subd", steep_subd, 1e-4),
    ):
        values, _ = face.eye_rig(candidate)
        g, skeleton, table = values["face"], values["skeleton"], values["expressions"]
        assert isinstance(g, Geometry)
        assert isinstance(skeleton, Skeleton)
        assert isinstance(table, Data)
        parts, _ = face.eye_layers(g, skeleton, roles=["iris", "sclera"], backing=True)
        _assert_backing_clear_across_poses(g, skeleton, table, parts)
        if sym_limit is not None:
            bp = parts["backing"].point["position"]
            half = len(bp) // 2
            sym_m = float(np.linalg.norm(bp[:half] - bp[half:] * np.array([-1.0, 1.0, 1.0]), axis=1).max())
            assert sym_m < sym_limit, (label, sym_m)


def test_eye_backing_clears_steep_lateral_ear_without_self_intersections() -> None:
    base = face_mask()
    ear_specs = (
        (
            "tilted_ear",
            np.array(
                [
                    [0.056, -0.005, 0.040],
                    [0.066, -0.005, 0.036],
                    [0.066, 0.025, 0.036],
                    [0.056, 0.025, 0.040],
                    [0.056, -0.005, 0.032],
                    [0.066, -0.005, 0.028],
                    [0.066, 0.025, 0.028],
                    [0.056, 0.025, 0.032],
                ],
                dtype=np.float32,
            ),
        ),
        (
            "eye_band_lateral_ear_box",
            np.array(
                [
                    [0.055, 0.002, 0.0433],
                    [0.065, 0.002, 0.0433],
                    [0.065, 0.020, 0.0433],
                    [0.055, 0.020, 0.0433],
                    [0.055, 0.002, 0.0183],
                    [0.065, 0.002, 0.0183],
                    [0.065, 0.020, 0.0183],
                    [0.055, 0.020, 0.0183],
                ],
                dtype=np.float32,
            ),
        ),
    )
    for label, verts_l in ear_specs:
        ear = _symmetric_box_pair(verts_l)
        head, _ = mesh.combine(face=base, ear=ear)
        assert isinstance(head, Geometry)
        values, _ = face.eye_rig(head)
        g, skeleton, table = values["face"], values["skeleton"], values["expressions"]
        assert isinstance(g, Geometry)
        assert isinstance(skeleton, Skeleton)
        assert isinstance(table, Data)
        parts, _ = face.eye_layers(g, skeleton, roles=["iris", "sclera", "lid"], backing=True)
        _assert_backing_clear_across_poses(g, skeleton, table, parts, check_lid=True)

        # Lateral lip columns stay monotonically ordered in X on both sides (zero zig-zag folds).
        bp = parts["backing"].point["position"].reshape(2, -1, 10, 3)
        assert bool((bp[0, :, 9, 0] <= bp[0, :, 8, 0] + 1e-6).all()), label
        assert bool((bp[0, :, 8, 0] <= bp[0, :, 7, 0] + 1e-6).all()), label
        assert bool((bp[0, :, 7, 0] <= bp[0, :, 6, 0] + 1e-6).all()), label
        assert bool((-bp[1, :, 9, 0] <= -bp[1, :, 8, 0] + 1e-6).all()), label
        assert bool((-bp[1, :, 8, 0] <= -bp[1, :, 7, 0] + 1e-6).all()), label
        assert bool((-bp[1, :, 7, 0] <= -bp[1, :, 6, 0] + 1e-6).all()), label


def test_eye_backing_tucked_lip_clears_morphing_lid_wall_across_gaze() -> None:
    base = face_mask()
    pos = base.point["position"].copy()
    pos[:, 2] -= 0.012 * (pos[:, 0] / 0.08) ** 2 + 0.004 * (pos[:, 1] / 0.06)
    curved = base.replace(point={"position": pos.astype(np.float32)})
    for gaze_mode in ("morph", "bone"):
        values, _ = face.eye_rig(curved, design={"gaze_mode": gaze_mode, "lid_depth": 0.02, "turn_deg": 12.0})
        g, skeleton, table = values["face"], values["skeleton"], values["expressions"]
        assert isinstance(g, Geometry)
        assert isinstance(skeleton, Skeleton)
        assert isinstance(table, Data)
        parts, _ = face.eye_layers(g, skeleton, roles=["iris", "sclera", "lid"], backing=True)
        _assert_backing_clear_across_poses(g, skeleton, table, parts, check_lid=True)


def test_eye_backing_clears_brow_morphs_and_angry_sad_compounds() -> None:
    head = face_mask()
    design = {
        "gaze_mode": "morph",
        "turn_deg": 10.0,
        "iris_depth": 0.14,
        "sclera_depth": 0.26,
        "lid_depth": 0.04,
        "lid_shadow": 0.0,
    }
    eyes, _ = face.eye_rig(head, design=design)
    eye_face, skeleton, eye_table = eyes["face"], eyes["skeleton"], eyes["expressions"]
    assert isinstance(eye_face, Geometry)
    assert isinstance(skeleton, Skeleton)
    assert isinstance(eye_table, Data)

    brows, _ = face.brow_rig(eye_face, brows={"rest": [[0.014, 0.024], [0.032, 0.026], [0.054, 0.016]]})
    g, brow_table = brows["face"], brows["expressions"]
    assert isinstance(g, Geometry)
    assert isinstance(brow_table, Data)

    table, _ = expression.expression_mix([eye_table, brow_table], compounds=True)
    parts, _ = face.eye_layers(g, skeleton, roles=["iris", "sclera", "lid"], backing=True)
    backing = parts["backing"]

    assert len(mesh.intersecting_faces(backing, touch=0)["crossing"]) == 0
    for role in ("iris", "sclera", "lid"):
        assert len(mesh.intersecting_faces(backing, parts[role], touch=0)["crossing"]) == 0, role

    bp = backing.point["position"]
    half = len(bp) // 2
    sym_m = float(np.linalg.norm(bp[:half] - bp[half:] * np.array([-1.0, 1.0, 1.0]), axis=1).max())
    assert sym_m < 5e-4, sym_m

    pose_specs: list[tuple[str, dict[str, Any]]] = [
        ("rest", {}),
        ("blink", {"blink": 1.0}),
        ("half_blink", {"blink": 0.5}),
        ("brow.angry", {"mix": {"brow.angry": 1.0}}),
        ("brow.sad", {"mix": {"brow.sad": 1.0}}),
        ("brow.up", {"mix": {"brow.up": 1.0}}),
        ("brow.down", {"mix": {"brow.down": 1.0}}),
        ("brow.surprised", {"mix": {"brow.surprised": 1.0}}),
        ("cheek.squint", {"mix": {"cheek.squint": 1.0}}),
        ("angry", {"mix": {"eye.angry": 1.0, "brow.angry": 1.0}}),
        ("sad", {"mix": {"eye.sad": 1.0, "brow.sad": 1.0}}),
        ("surprised", {"mix": {"eye.wide": 1.0, "brow.up": 1.0}}),
        ("happy", {"mix": {"eye.smile": 1.0, "brow.up": 1.0}}),
    ]
    for name, kwargs in pose_specs:
        gaze = face.eye_gaze(skeleton, table, **kwargs)
        bones = rig.pose_skeleton(skeleton, pose=gaze)
        posed_face = skin.pose_skin(g, bones, pose=gaze, rest=skeleton)
        posed_lid = skin.pose_skin(parts["lid"], bones, pose=gaze, rest=skeleton)
        assert len(mesh.intersecting_faces(backing, posed_face, touch=0)["crossing"]) == 0, name
        assert len(mesh.intersecting_faces(backing, posed_lid, touch=0)["crossing"]) == 0, name

    _assert_socket_sightlines_closed(g, parts, include_lid=True)
