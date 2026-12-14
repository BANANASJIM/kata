"""Dimensions in mm. Anatomical mass controls add mm of relief in a section frame."""

# Section levels and offsets below are the authored profile knots.
# ruff: noqa: PLR2004
from dataclasses import dataclass
from math import cos, exp, radians, sin

import numpy as np

import kata

from ._cage import Cage, Points, Weights


@dataclass(frozen=True)
class Form:
    ankle_height: float = 74
    shin: float = 410
    thigh: float = 385
    hip_span: float = 146
    trunk: float = 407
    shoulder_span: float = 222
    shoulder_z: float = -26
    upper_arm: float = 237
    forearm: float = 207
    neck_height: float = 86
    neck_lean: float = 14
    neck_width: float = 62
    neck_depth: float = 66

    rib_width: float = 212
    rib_depth: float = 146
    sternum: float = 10
    costal_margin: float = 3
    chest_fold: float = 6
    axillary_fold: float = 9
    pectoral: float = 5
    breast_projection: float = 36
    breast_spacing: float = 114
    breast_height: float = -7
    breast_root: float = 55
    waist_width: float = 162
    waist_depth: float = 120
    waist_height: float = 0
    abdomen: float = 5
    oblique: float = 3
    lumbar: float = 7
    scapula: float = 6
    latissimus: float = 5
    spine_groove: float = 4
    pelvis_width: float = 282
    pelvis_depth: float = 181
    iliac_crest: float = 3
    gluteus: float = 23
    glute_fold: float = 10

    shoulder_slope: float = 0
    clavicle: float = 6
    deltoid: float = 5
    arm_radius: float = 35
    biceps: float = 3
    triceps: float = 3
    elbow: float = 24
    forearm_radius: float = 28
    brachioradialis: float = 3
    wrist_radius: float = 17
    palm_length: float = 78
    palm_width: float = 67
    palm_depth: float = 27
    thumb: float = 54
    thumb_spread: float = 39
    thumb_curl: float = 25
    thenar_depth: float = 0
    index: float = 70
    middle: float = 78
    ring: float = 72
    little: float = 57
    finger_radius: float = 7
    finger_spread: float = 4
    finger_curl: float = 6

    thigh_radius: float = 69
    adductors: float = 4
    quadriceps: float = 6
    hamstrings: float = 4
    knee_radius: float = 39
    patella: float = 7
    vastus_medialis: float = 4
    calf_radius: float = 43
    gastrocnemius: float = 6
    tibia: float = 2
    ankle_radius: float = 23
    malleoli: float = 5
    foot_length: float = 217
    forefoot_width: float = 80
    heel_width: float = 53
    arch: float = 17
    instep: float = 55
    toe_depth: float = 24
    big_toe: float = 39
    lesser_toes: float = 42


def axes(joint: str) -> tuple[Points, Points]:
    aim = next(a for a in kata.default_standard()["rest"]["aims"] if a["joint"] == joint)
    angle = radians(aim["down"] if "down" in aim else 90 - aim["out"])
    return np.array([cos(angle), -sin(angle), 0]), np.array([sin(angle), cos(angle), 0])


def bump(t: float, center: float, width: float) -> float:
    return exp(-(((t - center) / width) ** 2))


def mix(a: str, b: str, fraction: float) -> Weights:
    weight = max(0.0, min(1.0, fraction))
    return {a: 1 - weight, b: weight}


def build(p: Form) -> Cage:
    cage = Cage()
    leg, lateral = axes("thigh.L")
    arm, dorsal = axes("upper_arm.L")
    hip = np.array([p.hip_span / 2, p.ankle_height - leg[1] * (p.thigh + p.shin), 0.0])
    shoulder = np.array([p.shoulder_span / 2, hip[1] + p.trunk, p.shoulder_z])
    cage.joints.update(
        {
            "pelvis": hip * [0, 1, 1],
            "spine": np.array([0, hip[1] + 0.24 * p.trunk, -4]),
            "chest": np.array([0, hip[1] + 0.54 * p.trunk, -9]),
            "upper_chest": np.array([0, hip[1] + 0.83 * p.trunk, p.shoulder_z]),
            "neck": np.array([0, shoulder[1] + 0.53 * p.neck_height, p.shoulder_z + 0.35 * p.neck_lean]),
            "head": np.array([0, shoulder[1] + p.neck_height + 35, p.shoulder_z + p.neck_lean]),
            "thigh.L": hip,
            "shin.L": hip + leg * p.thigh,
            "foot.L": hip + leg * (p.thigh + p.shin),
            "upper_arm.L": shoulder,
            "forearm.L": shoulder + arm * p.upper_arm,
            "hand.L": shoulder + arm * (p.upper_arm + p.forearm),
        }
    )
    leg_start, arm_start = _torso(cage, p)
    _leg(cage, p, leg_start, leg, lateral)
    _arm(cage, p, arm_start, arm, dorsal)
    _blend(cage)
    _folds(cage, p)
    return cage


def _blend(c: Cage) -> None:
    """Fair the changes of section frame at the two branch points."""
    xyz = c.mirror(np.array(c.xyz))
    a = c.quads.ravel()
    b = np.roll(c.quads, -1, axis=1).ravel()
    strength: dict[str, dict[int | str, float]] = {
        "torso": {0: 0.62, 1: 0.27, 17: 0.12, 18: 0.27, 19: 0.35, 20: 0.4, 21: 0.46, 22: 0.25},
        "arm": {0: 0.59, 1: 0.32},
        "leg": {0: 0.66, 1: 0.37},
        "pelvis": {"bridge": 0.3},
    }
    for _ in range(4):
        average = np.stack([np.bincount(a, axis[b]) / np.bincount(a) for axis in xyz.T], axis=1)
        for i, key in enumerate(c.names):
            group, index, *_rest = key.split(".")
            weight = strength.get(group, {}).get(int(index) if index.isdigit() else index, 0.0)
            c.xyz[i] = xyz[i] + weight * (average[i] - xyz[i])
        xyz = c.mirror(np.array(c.xyz))


def _folds(c: Cage, p: Form) -> None:
    """Finish two oblique transitions across the relaxed socket and hip rows."""
    for name, point in zip(c.names, c.xyz, strict=True):
        if name.startswith(("leg.0.", "torso.0.")) and point[2] < 0:
            # The fold recedes and fades towards the outer thigh.
            x = point[0] / p.hip_span
            cover = bump(x, 0.39, 0.26) * min(1.0, -point[2] / 45)
            if name.startswith("leg."):
                point[2] += p.glute_fold * cover
                point[1] += p.glute_fold * cover * 0.48
            else:
                point[2] -= p.glute_fold * cover * 0.48
                point[1] -= p.glute_fold * cover * 0.56
        if name.startswith(("torso.", "arm.0.")):
            x = point[0] / p.shoulder_span
            h = (point[1] - c.joints["pelvis"][1]) / p.trunk
            cover = bump(x, 0.34, 0.15) * bump(h, 0.71 + 0.39 * x, 0.096)
            if point[2] > p.shoulder_z:
                point[2] += p.axillary_fold * cover
            else:
                point[2] -= p.latissimus * cover


def _trunk_profile(p: Form, h: float, ring: tuple[float, float, float, float], side: Points, front: Points) -> Points:
    t, width, depth, center = ring
    pelvis = p.pelvis_width / 2
    x = side * width
    y = np.full_like(x, h + t * p.trunk)
    if t > 1:
        y[:] = h + p.trunk + (t - 1) * p.neck_height / 0.21
        y += bump(t, 1.026, 0.04) * (side * (13 - p.shoulder_slope) - front * 8)
    y += p.waist_height * bump(t, 0.36, 0.16)
    y -= bump(t, -0.1, 0.055) * 25 * front**4
    zz = center + front * depth
    # Two soft masses carried by the rib volume. Keep a sternal plane between them.
    anterior, posterior = front.clip(0), (-front).clip(0)
    chest_level = (t - 0.735) * p.trunk - p.breast_height
    root = p.breast_root
    soft = np.exp(
        -(((x - p.breast_spacing / 2) / root) ** 2 + (chest_level / (root * (1.38 if chest_level > 0 else 0.94))) ** 2)
        * 1.32
    )
    zz += p.breast_projection * soft * anterior**0.53 * (1 - np.exp(-((x / 14) ** 2)) * 0.76)
    zz += p.pectoral * bump(t, 0.84, 0.14) * anterior * side * 2 + p.sternum * bump(t, 0.85, 0.12) * anterior**12
    # Under-plane and costal arch spread away from the center line.
    lower = np.exp(-(((x - p.breast_spacing / 2) / (0.86 * root)) ** 2))
    zz += p.chest_fold * lower * anterior * (bump(chest_level, -21, 23) - bump(chest_level, -49, 16))
    zz += p.costal_margin * anterior * np.exp(-(((t - 0.587 + 0.075 * side) / 0.065) ** 2))
    zz += p.abdomen * bump(t, 0.25, 0.17) * anterior**3 + p.oblique * bump(t, 0.32, 0.19) * side * anterior
    zz += p.clavicle * np.exp(-(((t - 0.948 - 0.06 * side) / 0.033) ** 2)) * anterior**0.5 * side * 2
    zz -= p.scapula * bump(t, 0.84, 0.16) * posterior * side * 2
    zz += p.spine_groove * bump(t, 0.57, 0.51) * posterior**32 + p.lumbar * bump(t, 0.35, 0.15) * posterior
    zz -= p.gluteus * bump(t, 0.03, 0.15) * posterior**2 * (1.3 - np.exp(-((x / 23) ** 2)))
    zz -= p.glute_fold * bump(t, -0.058, 0.085) * posterior * np.exp(-(((x - 0.44 * pelvis) / (0.36 * pelvis)) ** 2))
    x += p.iliac_crest * bump(t, 0.15, 0.07) * side**2
    return np.stack((x, y, zz), axis=1)


def _trunk_skin(t: float) -> Weights:
    if t < 0.46:
        return mix("pelvis", "spine", (t - 0.14) / 0.24)
    if t < 0.73:
        return mix("spine", "chest", (t - 0.46) / 0.19)
    if t < 1:
        return mix("chest", "upper_chest", (t - 0.73) / 0.18)
    return mix("upper_chest", "neck", (t - 1.02) / 0.12)


def _torso(c: Cage, p: Form) -> tuple[list[int], list[int]]:
    # Half sections run from sternum to spine. Keep a window for each shoulder socket.
    h = c.joints["pelvis"][1]
    pelvis, waist, chest = p.pelvis_width / 2, p.waist_width / 2, p.rib_width / 2
    pd, wd, rd = p.pelvis_depth / 2, p.waist_depth / 2, p.rib_depth / 2
    shoulder = p.shoulder_span / 2
    neck = p.neck_width / 2
    z = p.shoulder_z
    sections = [
        (-0.09, pelvis, pd * 0.86, -1),
        (-0.02, pelvis, pd * 0.94, 1),
        (0.065, pelvis * 0.96, pd * 0.94, 4),
        (0.14, pelvis * 0.87, pd * 0.89, 7),
        (0.21, pelvis * 0.62 + waist * 0.38, pd * 0.48 + wd * 0.52, 11),
        (0.28, pelvis * 0.25 + waist * 0.75, wd * 1.06, 13),
        (0.36, waist, wd, 14),
        (0.43, waist * 0.86 + chest * 0.14, wd * 0.55 + rd * 0.45, 12),
        (0.50, waist * 0.59 + chest * 0.41, rd * 0.98, 10),
        (0.56, waist * 0.4 + chest * 0.6, rd, 7),
        (0.61, chest * 0.90, rd, 5),
        (0.64, chest * 0.93, rd, 4),
        (0.67, chest * 0.96, rd, 4),
        (0.7, chest * 0.99, rd, 3),
        (0.73, chest, rd, 2),
        (0.76, chest, rd, 0),
        (0.785, chest, rd, -2),
        (0.81, chest * 0.98, rd * 0.98, z * 0.21),
        (0.865, chest * 0.97, rd * 0.93, z * 0.39),
        (0.92, chest * 0.96, rd * 0.86, z * 0.57),
        (0.975, shoulder * 0.88, rd * 0.77, z * 0.74),
        (1.02, shoulder * 0.92, rd * 0.65, z * 0.88),
        (1.05, shoulder * 0.65 + neck * 0.35, rd * 0.56, z * 0.95),
        (1.09, shoulder * 0.19 + neck * 0.81, p.neck_depth * 0.54, z + 0.24 * p.neck_lean),
        (1.14, neck, p.neck_depth * 0.50, z + 0.55 * p.neck_lean),
        (1.21, neck * 0.99, p.neck_depth * 0.51, z + p.neck_lean),
    ]
    rows: list[list[int]] = []
    angle = np.linspace(0, np.pi, 17)
    side, front = np.sin(angle), np.cos(angle)
    side[[0, -1]] = 0
    for ring in sections:
        t = ring[0]
        pts = _trunk_profile(p, h, ring, side, front)
        window = 0.81 < t < 1.02
        keep = [*range(6), *range(11, 17)] if window else list(range(17))
        row = c.row(f"torso.{len(rows)}", pts[keep], _trunk_skin(t), midline=True)
        c.chart.update(
            zip(
                row, np.stack((side[keep], front[keep], np.full(len(keep), t), np.ones(len(keep))), axis=1), strict=True
            )
        )
        if window:
            row[6:6] = [-1] * 5
        if rows:
            if 0.81 < t <= 1.02:
                c.join(rows[-1][:6], row[:6], closed=False)
                c.join(rows[-1][11:], row[11:], closed=False)
            else:
                c.join(rows[-1], row, closed=False)
        rows.append(row)
    bottom, lo, mid, hi, top = rows[-9:-4]
    socket = [*top[8:4:-1], hi[5], mid[5], lo[5], *bottom[5:12], lo[11], mid[11], hi[11], *top[11:8:-1]]
    for i in socket:
        c.skin[i] = mix("upper_chest", "clavicle.L", 0.62)
    crotch = c.row("pelvis.bridge", np.array([[0, h - 0.16 * p.trunk, b] for b in (-36, 0, 36)]), {"pelvis": 1.0})
    c.center.extend(crotch)
    return rows[0] + crotch, socket


def _leg(c: Cage, p: Form, row: list[int], axis: Points, lateral: Points) -> None:
    a = (np.arange(20) - 3) * np.pi / 10
    a[:17] = np.linspace(-0.21 * np.pi, 1.21 * np.pi, 17)
    a[17:] = np.pi * np.array([1.35, 1.5, 1.65])
    side, front = np.sin(a), np.cos(a)
    r, k, g, w = p.thigh_radius, p.knee_radius, p.calf_radius, p.ankle_radius
    stations = [
        (0.19, r),
        (0.26, r),
        (0.36, r * 0.96),
        (0.5, r * 0.86),
        (0.62, r * 0.76),
        (0.74, r * 0.39 + k * 0.61),
        (0.83, k * 1.15),
        (0.9, k * 1.03),
        (0.96, k),
        (1.0, k),
        (1.05, k * 0.96),
        (1.115, k * 0.93),
        (1.2, g * 0.95),
        (1.29, g),
        (1.38, g * 0.99),
        (1.49, g * 0.89),
        (1.62, g * 0.69 + w * 0.31),
        (1.75, w * 1.12),
        (1.86, w * 0.93),
        (1.93, w * 0.96),
        (1.98, w),
        (2.025, w * 1.02),
    ]
    for i, (t, radius) in enumerate(stations):
        center = c.joints["thigh.L"] + axis * (min(t, 1) * p.thigh + max(t - 1, 0) * p.shin)
        x = side * radius
        x -= p.adductors * bump(t, 0.34, 0.22) * (-side).clip(0) ** 2
        x -= p.vastus_medialis * bump(t, 0.815, 0.085) * (-side).clip(0) * front.clip(0) * 2
        x += p.malleoli * np.exp(-(((t - 1.96 - 0.022 * side) / 0.035) ** 2)) * side**5
        x += 2.5 * bump(t, 0.5, 0.22) - 3 * bump(t, 1, 0.15) - 3 * bump(t, 1.32, 0.16)
        z = front * radius * 1.1 + 8 * bump(t, 0.86, 0.31) - 7 * bump(t, 1.42, 0.33)
        z += p.quadriceps * bump(t, 0.47, 0.29) * front.clip(0) ** 2 - p.hamstrings * bump(t, 0.4, 0.25) * (
            -front
        ).clip(0)
        z += p.patella * bump(t, 0.99, 0.058) * front.clip(0) ** 6 + p.tibia * bump(t, 1.41, 0.32) * front.clip(0) ** 8
        z -= p.gastrocnemius * np.exp(-(((t - 1.32 + 0.045 * side) / 0.19) ** 2)) * (-front).clip(0)
        z += p.glute_fold * bump(t, 0.19, 0.043) * (-front).clip(0) ** 3
        points = center + x[:, None] * lateral
        points[:, 2] += z
        if t < 0.3:
            # Bend the proximal arc under the gluteal fold and clear the other thigh.
            points[:, 0] = np.maximum(points[:, 0], 2.5)
            points[:, 1] += 10 * side * bump(t, 0.19, 0.07)
        weights = mix("thigh.L", "shin.L", (t - 0.90) / 0.21) if t < 1.7 else mix("shin.L", "foot.L", (t - 1.89) / 0.14)
        new = c.row(f"leg.{i}", points, weights)
        c.join(row, new, reverse=True)
        row = new
    _foot(c, p, row, side, front)


def _foot(c: Cage, p: Form, row: list[int], side: Points, front: Points) -> None:
    # Rotate sections from ankle to heel, then sweep the arch and tapered toe box.
    ankle = c.joints["foot.L"]
    heel, ball = p.heel_width / 2, p.forefoot_width / 2
    length = p.foot_length
    c.joints["toes.L"] = ankle * [1, 0, 0] + [0, p.toe_depth * 0.5, length * 0.57]
    for i, (top, bottom, fore, aft) in enumerate(
        [(0.83, 0.34, 0.136, -0.171), (0.77, 0.065, 0.174, -0.154), (0.72, 0.0, 0.21, -0.075)]
    ):
        y = p.ankle_height * (top + bottom + front * (top - bottom)) / 2
        z = ankle[2] + length * (fore + aft + front * (fore - aft)) / 2
        pts = np.stack((ankle[0] + side * heel, y, z), axis=1)
        new = c.row(f"heel.{i}", pts, {"foot.L": 1.0})
        c.join(row, new, reverse=True)
        row = new
    for i, (t, width, top) in enumerate(
        [
            (0.25, heel * 0.99, p.instep),
            (0.39, ball * 0.85, p.instep * 0.84),
            (0.53, ball, p.toe_depth * 1.39),
            (0.565, ball, p.toe_depth * 1.22),
        ]
    ):
        x = ankle[0] + side * width + length * (0.02 * bump(t, 0.55, 0.19) - 0.055 * bump(t, 0.82, 0.075))
        floor = p.arch * bump(t, 0.26, 0.155) * (1 - side) * 0.5
        y = floor + (top - floor) * (0.5 + 0.5 * front) - (-front).clip(0) * 2 + 2
        z = ankle[2] + length * t - 12 * side * bump(t, 0.76, 0.1)
        new = c.row(f"foot.{i}", np.stack((x, y, z), axis=1), mix("foot.L", "toes.L", (t - 0.5) / 0.18))
        c.join(row, new, reverse=True)
        row = new
    _toes(c, p, row)


def _toes(c: Cage, p: Form, row: list[int]) -> None:
    """Spread a twenty-edge forefoot section into five shared eight-edge roots."""
    ball = p.forefoot_width / 2
    ankle = c.joints["foot.L"]
    span = np.array([-1, -0.46, -0.04, 0.34, 0.69, 1])
    edge = np.interp(np.arange(11), np.arange(0, 11, 2), span)
    x = np.r_[edge, 1, edge[::-1], -1]
    top = np.r_[np.ones(11), 0, -np.ones(11), 0]

    def section(u: Points, height: Points) -> Points:
        return np.stack(
            (
                ankle[0] + ball * (u + 0.03),
                p.toe_depth * (0.52 + 0.44 * height) * (1 - 0.15 * u),
                ankle[2] + p.foot_length * (0.65 - 0.046 * u - 0.025 * u**2),
            ),
            axis=1,
        )

    joint = "toes.L"
    rim = c.row("toe.web", section(x, top), {joint: 1.0})
    # Pair the medial and lateral extremes with the extra web corners.
    outer = row[8:] + row[:8]
    extended = rim[10:] + rim[:10]
    for i, index in enumerate(outer):
        start = i + 2 * (i > 0) + 2 * (i > 10)
        if i in (0, 10):
            c.faces.append([index, *extended[start : start + 3]])
            start += 2
        c.faces.append([index, extended[start], extended[(start + 1) % 24], outer[(i + 1) % 20]])
    dividers = [rim[-1], *c.row("toe.bridge", section(span[1:-1], np.zeros(4)), {joint: 1.0}), rim[11]]
    for i in range(5):
        j = 2 * i + 1
        root = [rim[j], rim[j + 1], dividers[i + 1], rim[21 - j], rim[22 - j], rim[23 - j], dividers[i], rim[j - 1]]
        center = (c.xyz[root[0]] + c.xyz[root[4]]) / 2
        length = (p.big_toe if i == 0 else p.lesser_toes) * (1 - 0.079 * i)
        radius = ball * (span[i + 1] - span[i]) * 0.45
        theta = np.arange(8) * np.pi / 4
        for k, t in enumerate((0.30, 0.66, 0.86, 0.97)):
            scale = 1 - 0.4 * t**6
            points = center + np.stack(
                (
                    radius * scale * np.sin(theta),
                    0.39 * p.toe_depth * scale * (1 - i * 0.075) * np.cos(theta) - 2.5 * t,
                    np.full(8, t * length),
                ),
                axis=1,
            )
            new = c.row(f"toe{i}.{k}", points, {joint: 1.0})
            c.digits.update(zip(new, _digit_chart(theta, t, i + 1), strict=True))
            c.join(root, new, reverse=True)
            root = new
        c.close(root[::-1], f"toe{i}.tip", center + np.array([0, -2.5, length]), joint)
        c.digits[len(c.xyz) - 1] = np.array([0, 0, 1, i + 1])


def _arm(c: Cage, p: Form, row: list[int], axis: Points, dorsal: Points) -> None:
    a = np.arange(20) * np.pi / 10
    up, front = np.cos(a), np.sin(a)
    r, e, f, w = p.arm_radius, p.elbow, p.forearm_radius, p.wrist_radius
    rings = [
        (0.09, r * 1.09),
        (0.19, r * 1.08),
        (0.29, r),
        (0.44, r * 0.9),
        (0.57, r * 0.87),
        (0.70, r * 0.8),
        (0.83, e * 1.05),
        (0.93, e),
        (1.0, e),
        (1.07, e),
        (1.18, f * 0.95),
        (1.27, f),
        (1.39, f * 0.94),
        (1.54, f * 0.8),
        (1.7, w * 1.15),
        (1.87, w * 0.96),
        (1.96, w),
        (2.0, w),
    ]
    for i, (t, radius) in enumerate(rings):
        center = c.joints["upper_arm.L"] + axis * (min(t, 1) * p.upper_arm + max(t - 1, 0) * p.forearm)
        y = up * radius + p.deltoid * bump(t, 0.20, 0.15) * up.clip(0) ** 2
        y += p.brachioradialis * bump(t, 1.27, 0.21) * up.clip(0)
        z = front * radius * 1.06 + 3 * bump(t, 1.3, 0.29)
        z += p.biceps * bump(t, 0.56, 0.22) * front.clip(0) - p.triceps * bump(t, 0.49, 0.21) * (-front).clip(0)
        pts = center + y[:, None] * dorsal
        pts[:, 2] += z
        if t < 0.3:
            pts += axis * (1 - up[:, None]) * 13 * bump(t, 0.09, 0.093)
            pts[:, 1] += 11 * bump(t, 0.09, 0.09) * up.clip(0)
        if t < 0.4:
            skin = mix("clavicle.L", "upper_arm.L", (t + 0.04) / 0.22)
        elif t < 1.5:
            skin = mix("upper_arm.L", "forearm.L", (t - 0.89) / 0.22)
        else:
            skin = mix("forearm.L", "hand.L", (t - 1.88) / 0.2)
        new = c.row(f"arm.{i}", pts, skin)
        c.join(row, new)
        row = new
    _hand(c, p, row, np.stack((axis, dorsal, [0.0, 0.0, 1.0])))


def _hand(c: Cage, p: Form, row: list[int], frame: Points) -> None:
    wrist = c.joints["hand.L"]
    length, width, depth = p.palm_length, p.palm_width, p.palm_depth
    # Rectangular knuckle rim, eight dorsal intervals and two down each side.
    j = (np.arange(20) + 4) % 20
    lateral = np.clip(np.minimum(j, 18 - j) - 4, -4, 4) / 4
    up = np.clip(np.maximum(9 - j, j - 19), -1, 1)
    web = []
    for i, t in enumerate([0.19, 0.39, 0.60, 0.78, 0.93, 1.06]):
        z = width * (lateral * (0.33 + 0.17 * min(t * 1.7, 1)) - 0.094 * t)
        y = depth * (up * (0.54 - 0.16 * t) - 0.24 * lateral**2 - 0.14 * (1 - t))
        x = length * t * (1 - 0.13 * lateral**2 + 0.05 * lateral)
        pts = wrist + np.stack((x, y, z), axis=1) @ frame
        keep = np.arange(20) != 5 if i == 1 else np.ones(20, bool)
        new = c.row(f"palm.{i}", pts[keep], {"hand.L": 1.0})
        if i == 1:
            new.insert(5, -1)
        if i in (1, 2):
            c.join(row[6:] + row[:5], new[6:] + new[:5], closed=False)
        else:
            c.join(row, new)
        row = new
        web.append(row)
    root = [web[1][4], web[0][4], web[0][5], web[0][6], web[1][6], web[2][6], web[2][5], web[2][4]]
    thumb_origin = np.array([0.36 * length, -0.32 * depth - p.thenar_depth, 0.485 * width + p.thenar_depth])
    _finger(c, p, frame, "thumb", root, thumb_origin, 0)
    dividers = [row[15]]
    for i in (-2, 0, 2):
        dividers.extend(c.row(f"web.{i}", ((c.xyz[row[i]] + c.xyz[row[10 - i]]) / 2)[None], {"hand.L": 1.0}))
    dividers.append(row[5])
    for i, name in enumerate(("little", "ring", "middle", "index")):
        j0 = 2 * i - 3
        root = [
            row[j0],
            row[j0 + 1],
            dividers[i + 1],
            row[9 - j0],
            row[10 - j0],
            row[11 - j0],
            dividers[i],
            row[j0 - 1],
        ]
        # Center of the third metacarpal lies on the hand aim in the standard.
        origin = np.array([length * (1 - 0.031 * (i - 2) ** 2), -0.06 * (i - 2) ** 2 * depth, (i - 2) * width / 4])
        _finger(c, p, frame, name, root, origin, i - 2)


def _digit_chart(angle: Points, fraction: float, digit: int) -> Points:
    return np.stack((np.sin(angle), np.cos(angle), np.full_like(angle, fraction), np.full_like(angle, digit)), axis=1)


def _finger(c: Cage, p: Form, frame: Points, name: str, row: list[int], origin: Points, slot: int) -> None:  # noqa: PLR0913, PLR0917
    length = getattr(p, name)
    thumb = name == "thumb"
    wrist = c.joints["hand.L"]
    bones = [f"finger.L.{name}.{j:02}" for j in range(1, 4)]
    angle = np.arange(8) * np.pi / 4
    for i, t in enumerate([0.0, 0.20, 0.43, 0.51, 0.71, 0.80, 0.94, 0.99]):
        s = radians(p.thumb_spread if thumb else slot * p.finger_spread)
        curl = radians(p.thumb_curl if thumb else p.finger_curl * (0.5 + 0.7 * t))
        center = origin + length * t * np.array([cos(s) * cos(curl), -sin(curl), sin(s) * cos(curl)])
        bone = (i >= 2) + (i >= 4)
        if i in (0, 2, 4):
            c.joints[bones[bone]] = wrist + center @ frame
        if not i:
            continue
        radius = p.finger_radius * (1.24 if thumb else 1 + 0.055 * min(slot, 0)) * (1.14 - 0.29 * t)
        if t > 0.95:
            radius *= 0.55
        points = center + radius * (
            np.cos(angle[:, None]) * [sin(curl) * cos(s), cos(curl), sin(curl) * sin(s)]
            + np.sin(angle[:, None]) * [-sin(s), 0, cos(s)]
        )
        skin = mix(bones[bone - 1], bones[bone], 0.55) if i in (2, 4) else {bones[bone]: 1.0}
        new = c.row(f"{name}.{i}", wrist + points @ frame, skin)
        c.digits.update(zip(new, _digit_chart(angle, t, -1), strict=True))
        c.join(row, new)
        row = new
    c.close(row, f"{name}.tip", wrist + (center + np.array([radius * 0.42, 0, 0])) @ frame, bones[-1])
    c.digits[len(c.xyz) - 1] = np.array([0, 0, 1, -1])
