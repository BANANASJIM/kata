"""Orthographic construction sheets. Coordinates are Kata metres and top-left pixels."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import kata

type XYZ = tuple[float, float, float]
type XY = tuple[float, float]
_RIGHT_ANGLE = 90
_MIN_ANCHORS = 2
VIEWS = ("front", "front45", "side", "back45", "back", "top")
_ANGLES = dict(
    zip(
        VIEWS,
        (
            "front 0°",
            "front three-quarter 45°",
            "left profile 90°, nose left",
            "rear three-quarter 135°",
            "rear 180°",
            "zenith 90° down, nose toward bottom",
        ),
        strict=True,
    )
)


def _axes(view: str) -> tuple[XYZ, XYZ]:
    if view == "top":
        return (0, 1, 0), (0, 0, -1)
    yaw = math.radians(45 * VIEWS.index(view))
    return (math.sin(yaw), 0, math.cos(yaw)), (0, 1, 0)


@dataclass(frozen=True)
class Frame:
    size: tuple[int, int]
    center: XYZ
    px_per_m: float

    def __post_init__(self) -> None:
        if min(self.size) <= 0 or self.px_per_m <= 0 or not all(map(math.isfinite, (*self.center, self.px_per_m))):
            msg = "Expected a positive canvas and scale and a finite camera center"
            raise ValueError(msg)

    def project(self, view: str, point: XYZ) -> XY:
        x, y, z = (self.px_per_m * (a - b) for a, b in zip(point, self.center, strict=True))
        (s, _, c), _up = _axes(view)
        u, v = (x, z) if view == "top" else (x * c - z * s, -y)
        return self.size[0] / 2 + u, self.size[1] / 2 + v

    def clay(self, character: kata.Character, view: str) -> kata.Render:
        """The caller supplies one fitted rest character. Never auto-fit per view."""
        direction, up = _axes(view)
        # Move along the optical axis only. A tight crop can otherwise clip the near side.
        depth = max(
            (float((character.part(n).positions @ direction).max(initial=-np.inf)) for n in character.parts()),
            default=-math.inf,
        )
        offset = max(0.0, depth - math.sumprod(direction, self.center))
        return kata.render(
            character,
            {"base": "front", "direction": direction, "up": up, "margin": 0, "shading": "clay"},
            size=self.size,
            at=[x + offset * d for x, d in zip(self.center, direction, strict=True)],
            radius=min(self.size) / (2 * self.px_per_m),
            backend="cpu",
            channels=["color", "id", "depth", "normal"],
        )


def _standard(profile: str) -> dict[str, Any]:
    geometry = kata.default_standard()["geometry"]
    return dict(geometry["profiles"][profile]["items"])


def targets(profile: str = "female", **overrides: float) -> dict[str, float]:
    """Start with the same sample as conform. Extra ratios are construction choices."""
    values = {"arm_angle": 40.0, "leg_spread": 3.0, "ankle_height": 0.055, "shoulder_drop": 0.038}
    metrics = kata.default_standard()["geometry"]["metrics"]
    values.update(
        {
            k: float(v["target"])
            for k, v in _standard(profile).items()
            if v and metrics[k]["family"] == "proportion" and v.get("target") is not None
        }
    )
    unknown = overrides.keys() - values.keys()
    if unknown or not all(map(math.isfinite, overrides.values())):
        msg = f"Unknown or non-finite sheet targets: {overrides}"
        raise ValueError(msg)
    values.update(overrides)
    if any(v <= 0 for k, v in values.items() if k not in ("arm_angle", "leg_spread")) or not (
        0 <= values["arm_angle"] < _RIGHT_ANGLE
        and 0 <= values["leg_spread"] < _RIGHT_ANGLE
        and values["ankle_height"] < values["leg_length"] < 1
        and values["mouth_line"] < values["eye_line"] < 1
    ):
        msg = "Invalid proportions or rest angles"
        raise ValueError(msg)
    return values


def scaffold(t: Mapping[str, float]) -> dict[str, XYZ]:
    """Symmetric A-pose construction points, sole at zero. Depth is a block-in."""
    stature = t["stature"]
    h = stature / t["heads_tall"]
    chin = stature - h
    hip, ankle = t["leg_length"] * stature, t["ankle_height"] * stature
    neck = hip + hip / t["leg_over_torso"]
    shoulder = neck - t["shoulder_drop"] * (neck - ankle)
    if not hip < shoulder <= neck < chin:
        msg = "Inconsistent hip, shoulder, neck and chin heights"
        raise ValueError(msg)
    knee = ankle + (hip - ankle) / (1 + t["thigh_over_shin"])
    arm, leg = math.radians(t["arm_angle"]), math.radians(t["leg_spread"])
    points: dict[str, XYZ] = {
        "sole": (0, 0, 0),
        "crown": (0, stature, 0),
        "chin": (0, chin, 0.34 * h),
        "eyes": (0, chin + t["eye_line"] * h, 0.35 * h),
        "mouth": (0, chin + t["mouth_line"] * h, 0.36 * h),
        "neck": (0, neck, 0),
    }
    for sign, side in [(1, "L"), (-1, "R")]:
        length = 0.0
        for mark, segment in [("shoulder", None), ("elbow", "upper_arm"), ("wrist", "forearm"), ("tip", "hand")]:
            if segment:
                length += t[segment]
            points[f"{mark}.{side}"] = (
                sign * h * (t["shoulder_width"] / 2 + length * math.cos(arm)),
                shoulder - h * length * math.sin(arm),
                0,
            )
        for mark, y in [("hip", hip), ("knee", knee), ("ankle", ankle)]:
            points[f"{mark}.{side}"] = (sign * (h * t["hip_joint_width"] / 2 + (hip - y) * math.tan(leg)), y, 0)
    return points


def brief(  # noqa: PLR0913
    frame: Frame,
    views: Sequence[str],
    t: Mapping[str, float],
    design: str,
    *,
    marks: Mapping[str, XYZ] | None = None,
    correction: str = "",
    head_only: bool = False,
) -> str:
    """For a left-to-right strip of equal panels. Image numbers are part of the contract."""
    if not views or len(views) != len(set(views)):
        msg = "Expected one or more distinct views"
        raise ValueError(msg)
    points = scaffold(t)
    if head_only:
        points = {k: points[k] for k in ("crown", "eyes", "mouth", "chin", "neck")}
    points.update(marks or {})
    width, height = frame.size
    rows = [
        f"{name} {v:.1f}"
        for name, point in points.items()
        if not name.endswith(".R") and 0 <= (v := frame.project("front", point)[1]) <= height
    ]
    h = t["stature"] * frame.px_per_m / t["heads_tall"]
    task = (
        "Image 3 = previous output. Change only " + correction + ". Preserve all other features and registration."
        if correction
        else "Draw over image 1. Replace gray clay with finished line and color."
    )
    lines = [
        "Production model sheet for building a 3D anime game character afterwards. Modelers trace these views.",
        "Inputs — Image 1 fixes geometry, pose, axes, crop and scale. Image 2 sets identity, dress and palette only.",
        task,
        "Design — " + design,
        (
            f"Layout — One {width}x{height} px panel: "
            if len(views) == 1
            else f"Layout — {len(views)} equal {width}x{height} px panels in one row, left to right: "
        )
        + ", ".join(_ANGLES[v] for v in views)
        + ".",
        (
            "Orthographic parallel rays. Rotate the camera around ONE frozen model. Zero roll and level elevations. "
            "No perspective, independent zoom, recentering or gaze change. L means wearer's left."
        ),
        (
            f"Scale — {frame.px_per_m:.2f} px/m. S = main hair cap to shoe sole, {t['heads_tall']:g} heads. "
            f"H = cap to chin, {h:.1f} px, exclude ornaments and flyaways. Eyes {t['eye_line']:g} H above chin."
        ),
    ]
    if head_only:
        lines.append(
            "Head and complete hair only. Keep the same upright neck, neutral closed mouth and forward gaze. "
            "Keep tips and accessories in place even where the body would occlude them. No shoulders or torso."
        )
    else:
        lines.extend(
            [
                (
                    f"Pose — neutral closed mouth, eyes straight ahead. Arms {t['arm_angle']:g}° below horizontal, "
                    f"legs {t['leg_spread']:g}° out each. In profile the arms overlap and shorten in projection. "
                    "Keep elbow, wrist and fingertip heights. Never lower the hand."
                ),
                (
                    f"Shoulder joint span {t['shoulder_width']:g} H, hand {t['hand']:g} H, shoe depth {t['foot']:g} H. "
                    f"Hip-sole {t['leg_length']:g} S, leg/torso {t['leg_over_torso']:g}, "
                    f"thigh/shin {t['thigh_over_shin']:g}."
                ),
            ]
        )
    if any(v != "top" for v in views):
        lines.append("Elevation rows in pixels from top, even where occluded — " + ", ".join(rows) + ".")
    if "top" in views:
        lines.append("Plan uses X right and Z down, same px/m. Respect depth occlusion, no fanning out.")
    if marks:
        lines.append("Projected anchors in panel-local px from top left. Keep occluded points hidden.")
        for view in views:
            pairs = [f"{k} ({x:.1f},{y:.1f})" for k, p in marks.items() for x, y in [frame.project(view, p)]]
            lines.append(f"{view} — " + ", ".join(pairs))
    lines.append(
        "Finish — fine ink, flat cel fills, one shadow, white field. Show seams, overlap order and attachments. "
        "No dramatic lighting, cast shadows, text, guides, borders, extra views or redesign."
    )
    return "\n".join(lines)


def _ratio(span: float, reference: float) -> float:
    if not math.isfinite(reference) or reference <= 0 or not math.isfinite(span):
        msg = "Check landmark order and scale"
        raise ValueError(msg)
    return span / reference


def measure(view: str, pixels: Mapping[str, XY], profile: str = "female") -> dict[str, Any]:
    """Read landmarks from one drawing, independent of intended rows and render dimensions."""
    _axes(view)
    if not all(math.isfinite(v) for pair in pixels.values() for v in pair):
        msg = "Expected finite landmark coordinates"
        raise ValueError(msg)
    y = {key: p[1] for key, p in pixels.items()}
    frontal = view in {"front", "back"}

    def head() -> float:
        return y["chin"] - y["crown"]

    def stature() -> float:
        return y["sole"] - y["crown"]

    def span(a: str, b: str) -> float:
        return math.dist(pixels[a], pixels[b])

    def width(a: str, b: str) -> float:
        return abs(pixels[a][0] - pixels[b][0])

    def shoulder_angle() -> float:
        dx = width("shoulder.L", "wrist.L")
        return math.degrees(math.atan2(y["wrist.L"] - y["shoulder.L"], dx))

    metrics: list[tuple[str, bool, Callable[[], float]]] = [
        ("heads_tall", True, lambda: _ratio(stature(), head())),
        ("eye_line", True, lambda: _ratio(y["chin"] - y["eyes"], head())),
        ("mouth_line", True, lambda: _ratio(y["chin"] - y["mouth"], head())),
        ("leg_length", True, lambda: _ratio(y["sole"] - y["hip.L"], stature())),
        ("leg_over_torso", True, lambda: _ratio(y["sole"] - y["hip.L"], y["hip.L"] - y["neck"])),
        ("thigh_over_shin", frontal, lambda: _ratio(span("hip.L", "knee.L"), span("knee.L", "ankle.L"))),
        ("shoulder_width", frontal, lambda: _ratio(width("shoulder.L", "shoulder.R"), head())),
        ("upper_arm", frontal, lambda: _ratio(span("shoulder.L", "elbow.L"), head())),
        ("forearm", frontal, lambda: _ratio(span("elbow.L", "wrist.L"), head())),
        ("hand", frontal, lambda: _ratio(span("wrist.L", "tip.L"), head())),
        ("arm_angle", frontal, shoulder_angle),
        ("foot", view == "side", lambda: _ratio(width("heel", "toe"), head())),
        ("eye_spacing_over_height", view == "front", lambda: _ratio(width("eye.L", "eye.R"), y["chin"] - y["eyes"])),
        (
            "shoulder_over_neck_ankle",
            frontal,
            lambda: _ratio(width("shoulder.L", "shoulder.R"), y["ankle.L"] - y["neck"]),
        ),
    ]
    return _read(metrics, _standard(profile)) if view != "top" else {}


def _read(metrics: Sequence[tuple[str, bool, Callable[[], float]]], bands: Mapping[str, Any]) -> dict[str, Any]:
    readings: dict[str, Any] = {}
    for name, applicable, read in metrics:
        if not applicable:
            continue
        item = bands.get(name)
        try:
            value = read()
        except KeyError:
            readings[name] = {"status": "unknown"}
            continue
        status = "unrated"
        if item:
            low, high = item["band"]
            status = "inside" if low <= value <= high else "outside"
        readings[name] = {"value": value, "status": status, "band": item["band"] if item else None}
    return readings


@dataclass(frozen=True)
class Drawing:
    view: str
    frame: Frame
    pixels: Mapping[str, XY]


def compare(
    drawings: Mapping[str, Drawing],
    marks: Mapping[str, XYZ],
    *,
    tolerance_m: float,
    rows: Sequence[str] = (),
) -> dict[str, Any]:
    """Compare points across scales. Use rows for heights without a reliable lateral coordinate.

    Heights have no projection in the plan. For these marks dx is unknown.
    """
    if not drawings or not marks or not math.isfinite(tolerance_m) or tolerance_m < 0:
        msg = "Expected drawings, landmarks and a non-negative tolerance in metres"
        raise ValueError(msg)
    result: dict[str, Any] = {}
    for key, point in marks.items():
        by_view: dict[str, Any] = {}
        errors = []
        heights = []
        for label, drawing in drawings.items():
            frame = drawing.frame
            xy = frame.project(drawing.view, point)
            if key not in drawing.pixels or (key in rows and drawing.view == "top"):
                by_view[label] = {"status": "unknown"}
                continue
            x, y = drawing.pixels[key]
            if not (0 <= x <= frame.size[0] and 0 <= y <= frame.size[1]):
                msg = f"{label}/{key} outside frame"
                raise ValueError(msg)
            dx = x - xy[0] if key not in rows else None
            dy = y - xy[1]
            error = math.hypot(dx or 0.0, dy) / frame.px_per_m
            errors.append(error)
            if drawing.view != "top":
                heights.append(frame.center[1] + (frame.size[1] / 2 - y) / frame.px_per_m)
            by_view[label] = {
                "delta_px": (dx, dy),
                "error_m": error,
                "status": "inside" if error <= tolerance_m else "outside",
            }
        spread = max(heights) - min(heights) if len(heights) > 1 else None
        result[key] = {
            "views": by_view,
            "observed": len(errors),
            "worst_m": max(errors, default=None),
            "height_spread_m": spread,
            "height_status": "unknown" if spread is None else "inside" if spread <= tolerance_m else "outside",
        }
    return result


@dataclass(frozen=True)
class Registration:
    scale: float
    shift: XY

    def apply(self, point: XY) -> XY:
        return self.scale * point[0] + self.shift[0], self.scale * point[1] + self.shift[1]


def register(source: Mapping[str, XY], destination: Mapping[str, XY]) -> Registration:
    """Least-squares scale and translation from shared anchors. Check other marks afterwards."""
    keys = sorted(source.keys() & destination.keys())
    if len(keys) < _MIN_ANCHORS:
        msg = "Need two or more common anchors"
        raise ValueError(msg)
    src, dst = (np.array([points[k] for k in keys], dtype=float) for points in [source, destination])
    p, q = src.mean(axis=0), dst.mean(axis=0)
    scale = _ratio(float(((src - p) * (dst - q)).sum()), float(((src - p) ** 2).sum()))
    if scale <= 0:
        msg = "Check for mirrored or collapsed anchors"
        raise ValueError(msg)
    x, y = q - scale * p
    return Registration(scale, (float(x), float(y)))


def reconstruct(front: Drawing, side: Drawing) -> dict[str, XYZ]:
    """Infer shared anchors from two elevations for a held-out plan, rear or oblique check.

    Match the same visible physical point, not a silhouette extremum. Height
    is the mean of the two observations. Include both drawings in compare
    to see their height disagreement.
    """
    if front.view != "front" or side.view != "side":
        msg = "Expected front and left profile"
        raise ValueError(msg)

    def offsets(d: Drawing, key: str) -> XY:
        u, v = d.pixels[key]
        f = d.frame
        return (u - f.size[0] / 2) / f.px_per_m, f.center[1] + (f.size[1] / 2 - v) / f.px_per_m

    marks = {}
    for key in sorted(front.pixels.keys() & side.pixels.keys()):
        dx, yf = offsets(front, key)
        neg_dz, ys = offsets(side, key)
        marks[key] = (front.frame.center[0] + dx, (yf + ys) / 2, side.frame.center[2] - neg_dz)
    return marks
