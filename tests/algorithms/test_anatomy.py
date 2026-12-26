import json
from pathlib import Path

import numpy as np
import pytest

from kata.algorithms import anatomy, mesh
from kata.core import algorithm, packing
from kata.core.value import Data, Geometry, Skeleton
from tests.algorithms.face_fixtures import face_mask

STANDARD = json.loads((Path(__file__).parents[2] / "assets/reference_heuristics.json").read_text())["anatomy"]


def _tube(
    radii_x: list[float],
    radii_z: list[float],
    ys: list[float],
    *,
    z_shifts: list[float] | None = None,
    segs: int = 16,
) -> Geometry:
    """Open-ended symmetric quad tube along Y."""
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    pts = [
        [
            radii_x[k] * float(np.cos(a)),
            y,
            (0.0 if z_shifts is None else z_shifts[k]) + radii_z[k] * float(np.sin(a)),
        ]
        for k, y in enumerate(ys)
        for a in angles
    ]
    quads = [
        [r * segs + c, r * segs + (c + 1) % segs, (r + 1) * segs + (c + 1) % segs, (r + 1) * segs + c]
        for r in range(len(ys) - 1)
        for c in range(segs)
    ]
    return Geometry.polygons(np.array(pts, dtype=np.float32), quads, 4)


def _limb_tube(start: list[float], end: list[float], radius: float, segs: int = 12, rings: int = 5) -> Geometry:
    """Open-ended cylindrical limb tube along start -> end."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    axis = b - a
    axis /= np.linalg.norm(axis)
    up = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, up)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    pts: list[list[float]] = []
    for t in np.linspace(0.0, 1.0, rings):
        c = a + (b - a) * t
        for ang in angles:
            p = c + radius * (np.cos(ang) * u + np.sin(ang) * v)
            pts.append(p.tolist())
    quads: list[list[int]] = []
    for r in range(rings - 1):
        for col in range(segs):
            c2 = (col + 1) % segs
            quads.append([r * segs + col, r * segs + c2, (r + 1) * segs + c2, (r + 1) * segs + col])
    return Geometry.polygons(np.array(pts, dtype=np.float32), quads, 4)


def _synthetic_body() -> tuple[Geometry, Skeleton]:
    """Symmetric modular body (torso + A-pose arms + legs with open neck/wrist/ankle cuffs) and protocol skeleton."""
    # Canonical N = y_neck (1.30) - y_ankle (0.10) = 1.20 m.
    # Torso heights span hip (t=0.49 -> y=0.688) through waist (t=0.63 -> y=0.856),
    # underbust (t=0.71 -> y=0.952), bust (t=0.78 -> y=1.036), neck (t=1.0 -> y=1.30).
    ys = [0.60, 0.688, 0.856, 0.952, 1.036, 1.18, 1.30]
    rx = [0.14, 0.16, 0.11, 0.125, 0.135, 0.14, 0.055]
    rz = [0.10, 0.11, 0.085, 0.085, 0.115, 0.09, 0.055]
    zs = [0.00, 0.00, 0.00, 0.00, 0.030, 0.00, 0.00]
    torso = _tube(rx, rz, ys, z_shifts=zs, segs=16)

    # A-pose arms angled 40 deg down from horizontal.
    ang = np.deg2rad(40.0)
    sh_l = [0.16, 1.18, 0.0]
    el_l = [0.16 + 0.24 * float(np.cos(ang)), 1.18 - 0.24 * float(np.sin(ang)), 0.0]
    wr_l = [el_l[0] + 0.22 * float(np.cos(ang)), el_l[1] - 0.22 * float(np.sin(ang)), 0.0]
    sh_r = [-sh_l[0], sh_l[1], sh_l[2]]
    el_r = [-el_l[0], el_l[1], el_l[2]]
    wr_r = [-wr_l[0], wr_l[1], wr_l[2]]

    hip_l = [0.085, 0.70, 0.0]
    knee_l = [0.085, 0.40, 0.0]
    ank_l = [0.085, 0.10, 0.0]
    hip_r = [-hip_l[0], hip_l[1], hip_l[2]]
    knee_r = [-knee_l[0], knee_l[1], knee_l[2]]
    ank_r = [-ank_l[0], ank_l[1], ank_l[2]]

    # Cap proximal ends of arms/legs by leaving only the 5 modular open cuffs open?
    # Note: open limbs also have proximal open loops, while cuff matching picks the open loop nearest each cuff joint.
    arm_l = _limb_tube(sh_l, wr_l, 0.035, segs=12)
    arm_r = _limb_tube(sh_r, wr_r, 0.035, segs=12)
    leg_l = _limb_tube(hip_l, ank_l, 0.055, segs=14)
    leg_r = _limb_tube(hip_r, ank_r, 0.055, segs=14)
    body_geo, _ = mesh.combine(torso=torso, arm_l=arm_l, arm_r=arm_r, leg_l=leg_l, leg_r=leg_r)

    joint_positions = {
        "pelvis": [0.0, 0.70, 0.0],
        "spine": [0.0, 0.86, 0.0],
        "chest": [0.0, 1.03, 0.0],
        "upper_chest": [0.0, 1.15, 0.0],
        "neck": [0.0, 1.30, 0.0],
        "upper_arm.L": sh_l,
        "forearm.L": el_l,
        "hand.L": wr_l,
        "upper_arm.R": sh_r,
        "forearm.R": el_r,
        "hand.R": wr_r,
        "thigh.L": hip_l,
        "shin.L": knee_l,
        "foot.L": ank_l,
        "thigh.R": hip_r,
        "shin.R": knee_r,
        "foot.R": ank_r,
    }
    names = tuple(joint_positions)
    translations = np.array([joint_positions[n] for n in names], dtype=np.float32)
    parents = np.full(len(names), -1, dtype=np.int32)
    rotations = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (len(names), 1))
    scales = np.ones((len(names), 3), dtype=np.float32)
    inv_binds = np.broadcast_to(np.eye(4, dtype=np.float32), (len(names), 4, 4)).copy()
    skel = Skeleton(
        names,
        {
            "parent": parents,
            "translation": translations,
            "rotation": rotations,
            "scale": scales,
            "inverse_bind": inv_binds,
        },
    )
    return body_geo, skel


def test_extract_uses_stable_polygon_ids() -> None:
    assert {"anatomy", "annotate"} <= algorithm.QUERIES.keys()
    head = face_mask()
    result = anatomy.anatomy({"head.face": head}, standard=Data(STANDARD).value)
    assert result["target"] == "head"
    known = [v for v in result["landmarks"].values() if "face" in v]
    assert len(known) == len(STANDARD["targets"]["head"]["landmarks"])
    assert packing.anchor_rows(head, known)
    with pytest.raises(ValueError, match="no target"):
        anatomy.anatomy({"head.face": head}, standard=STANDARD, target="missing")


def test_extract_body_returns_anthropometrics_and_cuff_metrics() -> None:
    body_geo, skel = _synthetic_body()
    result = anatomy.anatomy({"body.skin": body_geo}, standard=STANDARD, target="body", skeleton=skel)
    assert result["target"] == "body"
    assert result["scale"]["e"] == pytest.approx(1.20, abs=1e-4)

    metrics = result["metrics"]
    assert metrics["body.height_n_m"]["value"] == pytest.approx(1.20, abs=1e-4)
    assert metrics["body.total_height_m"]["value"] == pytest.approx(1.20, abs=0.05)
    assert metrics["body.leg_ratio"]["value"] == pytest.approx(0.60 / 1.20, abs=1e-3)
    assert metrics["body.shoulder_joint_width"]["value"] == pytest.approx(0.32 / 1.20, abs=1e-3)
    assert metrics["body.arm_a_pose_deg"]["value"] == pytest.approx(40.0, abs=0.5)
    assert metrics["body.waist_hip_ratio"]["value"] == pytest.approx(0.11 / 0.16, abs=0.04)
    assert metrics["body.hip_width"]["value"] == pytest.approx(0.32 / 1.20, abs=0.02)
    assert metrics["body.bust_projection"]["value"] > 0.03
    assert metrics["body.waist_circumference_m"]["value"] > 0.5
    assert metrics["body.hip_circumference_m"]["value"] > metrics["body.waist_circumference_m"]["value"]
    assert metrics["body.thigh_circumference_m"]["value"] == pytest.approx(2.0 * np.pi * 0.055, rel=0.08)
    assert metrics["body.upper_arm_circumference_m"]["value"] == pytest.approx(2.0 * np.pi * 0.035, rel=0.08)

    # Open-loop cuff counts and symmetry (pure measurements, no pass/fail booleans).
    assert metrics["body.cuff_neck_vertices"]["value"] == pytest.approx(16.0)
    assert metrics["body.cuff_wrist_l_vertices"]["value"] == pytest.approx(12.0)
    assert metrics["body.cuff_wrist_r_vertices"]["value"] == pytest.approx(12.0)
    assert metrics["body.cuff_ankle_l_vertices"]["value"] == pytest.approx(14.0)
    assert metrics["body.cuff_ankle_r_vertices"]["value"] == pytest.approx(14.0)
    assert metrics["body.cuff_symmetry_error_m"]["value"] < 1e-4
    for entry in metrics.values():
        assert "passed" not in entry
        assert "ok" not in entry

    # Also works cleanly without skeleton (torso + geometric cuff fallback).
    no_skel = anatomy.anatomy({"body.skin": body_geo}, standard=STANDARD, target="body")
    assert no_skel["metrics"]["body.height_n_m"]["value"] > 1.0
    assert "value" in no_skel["metrics"]["body.waist_hip_ratio"]


def test_extract_body_high_crotch_no_single_leg_hijack_and_open_shell_rejected() -> None:
    # High-crotch long-legged figure: straight torso (width=0.28, y in [0.55, 1.0])
    # above two narrow legs (width=0.12, y in [0.0, 0.54]).
    torso = _tube([0.14, 0.14], [0.10, 0.10], [0.55, 1.0], segs=16)
    leg_l = _limb_tube([0.08, 0.54, 0.0], [0.08, 0.0, 0.0], 0.06, segs=12)
    leg_r = _limb_tube([-0.08, 0.54, 0.0], [-0.08, 0.0, 0.0], 0.06, segs=12)
    figure, _ = mesh.combine(torso=torso, leg_l=leg_l, leg_r=leg_r)
    res = anatomy.anatomy({"body.skin": figure}, standard=STANDARD, target="body")
    assert res["metrics"]["body.waist_hip_ratio"]["value"] == pytest.approx(1.0, abs=1e-2)

    # Open front half-cylinder (zero closed cross-section loops): torso sections must be unknown, not fake chords.
    segs = 8
    angles = np.linspace(0.0, np.pi, segs + 1)
    pts = [[0.14 * float(np.cos(a)), y, 0.10 * float(np.sin(a))] for y in (0.0, 0.5, 1.0) for a in angles]
    stride = segs + 1
    quads = [
        [r * stride + k, r * stride + k + 1, (r + 1) * stride + k + 1, (r + 1) * stride + k]
        for r in range(2)
        for k in range(segs)
    ]
    half_shell = Geometry.polygons(np.array(pts, dtype=np.float32), quads, 4)
    open_res = anatomy.anatomy({"body.skin": half_shell}, standard=STANDARD, target="body")
    assert "unknown" in open_res["sections"]["waist"]
    assert "unknown" in open_res["metrics"]["body.waist_circumference_m"]

    # Single hip joint (thigh.L only) uses thigh.L height directly instead of falling back to geometric hip section.
    single_hip_skel = Skeleton(
        ("neck", "thigh.L", "foot.L"),
        {
            "parent": np.array([-1, -1, -1], dtype=np.int32),
            "translation": np.array([[0.0, 1.0, 0.0], [0.08, 0.62, 0.0], [0.08, 0.0, 0.0]], dtype=np.float32),
            "rotation": np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (3, 1)),
            "scale": np.ones((3, 3), dtype=np.float32),
            "inverse_bind": np.broadcast_to(np.eye(4, dtype=np.float32), (3, 4, 4)).copy(),
        },
    )
    one_hip_res = anatomy.anatomy({"body.skin": figure}, standard=STANDARD, target="body", skeleton=single_hip_skel)
    assert one_hip_res["metrics"]["body.leg_ratio"]["value"] == pytest.approx(0.62, abs=1e-4)


def test_annotate_import_outputs_keep_whole_attributes() -> None:
    g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]).replace(
        whole={"materials": ["blue"]}, face={"material": [0]}
    )
    values, report = anatomy.annotate({"part/mesh": g}, mapping=Data({}), rest=False)
    row = report["parts"][0]
    assert row["from"] == "mesh"
    part = values["part/" + row["path"]]
    assert isinstance(part, Geometry)
    assert part.whole["materials"] == ("blue",)
    assert {"mapping", "expression"} <= values.keys()
    assert "skeleton" not in values
    with pytest.raises(ValueError, match="source map"):
        anatomy.annotate({"mesh": g}, source="missing")
