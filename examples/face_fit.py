"""Fit an annotated face to a few measured proportions while retaining its other views.

Run on the unclothed character before adding hair. All distances in the profile
are percentages of eye spacing D. The angular measures are in degrees.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata import legacy as kata

type Points = NDArray[np.float64]
type Record = dict[str, Any]


def _curve(report: Record, name: str) -> Points:
    curve = report["curves"][name]
    if "points" not in curve:
        msg = f"Need a measured {name} curve, check kata.anatomy"
        raise ValueError(msg)
    return np.array([point["position"] for point in curve["points"]])


def _center(points: Points) -> Points:
    return (points.max(axis=0) + points.min(axis=0)) / 2


def _section(vertices: Points, triangles: NDArray[np.uint32], y: float) -> Points:
    a = vertices[triangles.ravel()]
    b = vertices[triangles[:, [1, 2, 0]].ravel()]
    cut = (a[:, 1] <= y) & (b[:, 1] > y)
    a, b = a[cut], b[cut]
    if not a.size:
        msg = f"Missing face section at y={y}"
        raise ValueError(msg)
    return a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]


def profile(ch: kata.Character) -> dict[str, float]:
    """Read open rims and the forward shell. Projected eye widths ignore occlusion."""
    report = kata.anatomy(ch)
    left, right, mouth = (_curve(report, name) for name in ("eye.L", "eye.R", "mouth"))
    spacing = _center(left)[0] - _center(right)[0]
    unit = spacing / 100
    height = report["scale"]["e"]
    chin = report["scale"]["origin"][1]
    face = ch.part("head.face")
    vertices = face.positions.astype(float)

    def cut(level: float) -> Points:
        return _section(vertices, face.indices, chin + height * level)

    def front(level: float) -> float:
        return float(cut(level)[:, 2].max())

    inner, outer = left[left[:, 0].argmin()], left[left[:, 0].argmax()]
    nose = report["landmarks"]["nose.tip"]["position"]
    depth = front(1)
    values = {
        "eye_y": height / unit,
        "eye_width": np.ptp(left[:, 0]) / unit,
        "eye_height": np.ptp(left[:, 1]) / unit,
        "intercanthal": (inner[0] - right[:, 0].max()) / unit,
        "outer_corner_setback": (inner[2] - outer[2]) / unit,
        "canthus_tilt_deg": np.degrees(np.arctan2(*(outer - inner)[[1, 0]])),
        "nose_y": (nose[1] - chin) / unit,
        "nose_z": (nose[2] - depth) / unit,
        "mouth_y": (_center(mouth)[1] - chin) / unit,
        "mouth_width": np.ptp(mouth[:, 0]) / unit,
    }
    for level in (20, 50, 80):
        section = cut(level / 100)
        forward = section[section[:, 2] > nose[2] - 0.75 * spacing]
        values[f"width{level}"] = np.ptp(forward[:, 0]) / unit
    for level in (10, 25, 36, 45, 125):
        values[f"z{level}"] = (front(level / 100) - depth) / unit
    for angle in (30, 45, 60):
        t = np.radians(angle)
        axis = np.array([np.cos(t), 0, -np.sin(t)])
        values[f"far_over_near_{angle}"] = np.ptp(right @ axis) / np.ptp(left @ axis)
    return {k: float(v) for k, v in values.items()}


def controls(ch: kata.Character) -> Record:
    """Return editable fields scaled to this head. Rebuild after changing the base."""
    report = kata.anatomy(ch)
    scale = report["scale"]
    e = scale["e"]
    origin = np.array(scale["origin"])
    result = kata.data("deform_controls")

    def term(at: Points, shape: list[float], **delta: Any) -> Record:  # noqa: ANN401
        return {"at": {"point": at.tolist()}, "extent": e, "shape": shape, "falloff": [0.32, 1], **delta}

    def add(name: str, help_text: str, terms: list[Record], unit: str, limit: float) -> None:
        result["controls"][name] = {
            "terms": terms,
            "help": help_text,
            "unit": unit,
            "range": [-limit, limit],
            "joints": ["eye.L", "eye.R"] if name.startswith("eye_") else [],
        }

    eyes = [_center(_curve(report, name)) for name in ("eye.L", "eye.R")]
    wrap, opening = [], []
    for eye, sign in zip(eyes, [1, -1], strict=True):
        shape = [0.48, 0.44, 0.6]
        wrap.append(term(eye, shape, turn={"axis": [0, sign, 0], "degrees": 1}))
        opening.append(term(eye, shape, scale=[0, 1, 0]))
    add("eye_wrap", "Rotate the outer corners back around each opening", wrap, "deg", 8)
    add("eye_open", "Scale opening height independently of width", opening, "ratio", 0.2)
    chin = origin + e * np.array([0, 0.06, -0.08])
    add("chin_width", "Widen the chin below the mouth", [term(chin, [1.1, 0.39, 1.25], scale=[1, 0, 0])], "ratio", 0.12)
    add("chin_depth", "Advance the chin", [term(chin, [0.94, 0.46, 0.9], move=[0, 0, 1])], "m", 0.07 * e)
    for name, at, shape in [
        ("lip_depth", _center(_curve(report, "mouth")), [0.56, 0.24, 0.55]),
        ("nose_depth", np.array(report["landmarks"]["nose.tip"]["position"]), [0.31, 0.32, 0.43]),
    ]:
        add(name, "Move forward", [term(at, shape, move=[0, 0, 1])], "m", 0.05 * e)
    return result


def _bounds(fields: Record, knobs: list[str], limits: dict[str, tuple[float, float]]) -> Points:
    available = fields["controls"]
    if unknown := set(knobs) - set(available):
        msg = f"Unknown controls {sorted(unknown)}"
        raise ValueError(msg)
    bounds = np.array([limits.get(name, available[name]["range"]) for name in knobs], dtype=float)
    lo, hi = bounds.T
    if not np.isfinite(bounds).all() or ((lo > 0) | (hi < 0) | (lo >= hi)).any():
        msg = "Control limits must be finite, increasing and include zero"
        raise ValueError(msg)
    return bounds


def fit(  # noqa: PLR0913
    ch: kata.Character,
    targets: dict[str, float],
    knobs: list[str],
    *,
    protect: tuple[str, ...] = ("width20", "width50", "width80", "z10", "z36", "nose_z"),
    iterations: int = 2,
    limits: dict[str, tuple[float, float]] | None = None,
) -> tuple[kata.Character, Record]:
    """Damped least squares around the original head. Targets supersede protected readings."""
    if not knobs or len(knobs) != len(set(knobs)) or set(limits or {}) - set(knobs):
        msg = "Select distinct controls and give limits only for selected controls"
        raise ValueError(msg)
    fields = controls(ch)
    base = profile(ch)
    unknown = (set(protect) | set(targets)) - set(base)
    if unknown or not targets or not np.isfinite(list(targets.values())).all():
        msg = f"Give finite profile targets and valid protected readings. Unknown readings {sorted(unknown)}"
        raise ValueError(msg)
    goals = {k: base[k] for k in protect} | targets
    # One residual unit per percent of D, one degree, or 0.02 of the projected width ratio.
    units = np.array([0.02 if k.startswith("far_over_near") else 1 for k in goals])
    bounds = _bounds(fields, knobs, limits or {})
    step = np.max(np.abs(bounds), axis=1)
    x = np.zeros(len(knobs))

    def values(q: Points) -> dict[str, float]:
        return dict(zip(knobs, (q * step).tolist(), strict=True))

    def residual(q: Points) -> Points:
        trial = kata.deform(ch, controls=values(q), control_set=fields)
        measured = profile(trial)
        return np.concatenate((np.array([measured[k] - v for k, v in goals.items()]) / units, q))

    error = residual(x)
    for _ in range(iterations):
        # Probe inward at a limit, including when the starting value is at one.
        delta = np.where(x + 0.02 <= bounds[:, 1] / step, 0.02, -0.02)
        jac = np.column_stack([residual(x + dx) - error for dx in np.diag(delta)]) / delta
        change = np.linalg.lstsq(jac, -error, rcond=None)[0]
        for amount in (1.0, 0.5, 0.25):
            trial = np.clip(x + amount * change, bounds[:, 0] / step, bounds[:, 1] / step)
            tested = residual(trial)
            if np.linalg.norm(tested) < np.linalg.norm(error):
                x, error = trial, tested
                break
        else:
            break
    edited = kata.deform(ch, controls=values(x), control_set=fields)
    return edited, {"before": base, "goals": goals, "after": profile(edited), "controls": values(x)}
