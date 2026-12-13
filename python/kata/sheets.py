"""Orthographic construction sheets. Coordinates are Kata metres and top-left pixels."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import kata

type XYZ = tuple[float, float, float]
type XY = tuple[float, float]
_RIGHT_ANGLE = 90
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
) -> str:
    """For a left-to-right strip of equal panels. Image numbers are part of the contract."""
    if not views or len(views) != len(set(views)):
        msg = "Expected one or more distinct views"
        raise ValueError(msg)
    points = scaffold(t) | dict(marks or {})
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
        f"Layout — {len(views)} equal {width}x{height} px panels in one row, left to right: "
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
        (
            f"Pose — neutral closed mouth, eyes straight ahead. Arms {t['arm_angle']:g}° below horizontal, "
            f"legs {t['leg_spread']:g}° out each. In profile the arms overlap and shorten in projection. "
            "Keep elbow, wrist and fingertip heights. Never lower the hand."
        ),
        (
            f"Shoulder joint span {t['shoulder_width']:g} H, hand {t['hand']:g} H, shoe depth {t['foot']:g} H. "
            f"Hip-sole {t['leg_length']:g} S, leg/trunk {t['leg_over_torso']:g}, thigh/shin {t['thigh_over_shin']:g}."
        ),
        (
            "Finish — fine ink, flat cel fills, one shadow, white field. Show seams, overlap order and attachments. "
            "No dramatic lighting, cast shadows, text, guides, borders, extra views or redesign."
        ),
    ]
    if any(v != "top" for v in views):
        lines.insert(-1, "Elevation rows in pixels from top, even where occluded — " + ", ".join(rows) + ".")
    if "top" in views:
        plan = [f"{name} ({x:.1f},{y:.1f})" for name, p in (marks or {}).items() for x, y in [frame.project("top", p)]]
        lines.insert(
            -1, "Plan uses X right and Z down, same px/m. Respect depth occlusion, no fanning out. " + " ".join(plan)
        )
    return "\n".join(lines)
