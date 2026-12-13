"""Sculpt a continuous anime nose into an existing face. No separate nose mesh."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike

import kata
from kata.face_shape import Array, Frame, anchor, meridian, ramp
from kata.surface import subdivide

_BROW = 1.15
_PATCH_WIDTH = 0.25
_PATCH_DEPTH = -0.28


@dataclass(frozen=True)
class Design:
    """Lengths in E, measured up from the chin and forward from the eye-line bridge.

    Read the silhouette with profile(). The bridge and the round cap have
    separate falloffs. Increasing definition concentrates relief on the ridge
    instead of spreading it across the sidewalls. Wing height may be zero
    for a simplified nose, or negative for a pair of shallow dimples.
    """

    bridge: float = 0
    bridge_length: float = 0.13
    bridge_width: float = 0.084
    tip_y: float = 0.69
    projection: float = 0.21
    tip_radius: float = 0.052
    tip_width: float = 0.055
    base_y: float = 0.51
    base_depth: float = 0.095
    base_slope: float = 0.3
    base_width: float = 0.09
    wing: float = 0.004
    definition: float = 0.5

    def __post_init__(self) -> None:
        sizes = (self.bridge_length, self.bridge_width, self.tip_radius, self.tip_width, self.base_width)
        if not all(map(math.isfinite, asdict(self).values())) or min(sizes) <= 0:
            msg = "Provide finite nose parameters and positive lengths, radii and widths"
            raise ValueError(msg)
        if self.base_y >= self.tip_y:
            msg = "Set base_y below tip_y in chin-to-eye heights"
            raise ValueError(msg)

    def profile(self, heights: ArrayLike) -> Array:
        """Sample the designed centerline, before blending into the lip and glabella."""
        y = np.asarray(heights, dtype=float)
        t = y - self.tip_y
        bridge = np.exp(-((t / self.bridge_length) ** 2))
        cap = np.exp(-((t / self.tip_radius) ** 2))
        upper = self.bridge + (self.projection - self.bridge) * (0.58 * bridge + 0.42 * cap)
        lower = self.base_depth + (self.projection - self.base_depth) * ramp(
            (y - self.base_y) / (self.tip_y - self.base_y)
        )
        # Hermite tangent through the subnasale, with a horizontal apex.
        u = np.clip((y - self.base_y) / (self.tip_y - self.base_y), 0, 1)
        lower += self.base_slope * (y - self.base_y) * (1 - u) ** 2
        return np.where(t > 0, upper, lower)

    def section(self, x: Array, y: Array, cheek: Array) -> Array:
        """Horizontal sections joining the centerline to a sampled cheek depth."""
        t = y - self.tip_y
        width = np.where(t > 0, self.bridge_width, self.base_width)
        width += (self.tip_width - width) * np.exp(-((t / (1.55 * self.tip_radius)) ** 2))
        ridge = np.exp(-((x / width) ** 2))
        side = np.exp(-((x / 0.147) ** 2))
        shape = side + self.definition * (ridge - side)
        alar = np.exp(-(((abs(x) - self.base_width) / 0.034) ** 2 + ((y - self.base_y - 0.04) / 0.048) ** 2))
        return cheek + (self.profile(y) - cheek) * shape + self.wing * alar * ramp(abs(x) / self.base_width)


def _rail(face: kata.Part, frame: Frame, side: int, y: Array) -> Array:
    # Sample once on a uniform grid, independent of triangle density. Bridge
    # short gaps at a narrow inner canthus by interpolating along the cut.
    h = np.linspace(0.3, 1.22, 121)
    z = meridian(face, frame.x + side * frame.e * 0.185, frame.y + frame.e * h)
    good = np.isfinite(z)
    if not good.any():
        msg = "Missing nasal sidewall. Check the face frame and forward direction"
        raise ValueError(msg)
    return np.interp(y, h[good], (z[good] - frame.z) / frame.e)


def _lip(face: kata.Part, frame: Frame) -> float:
    marks = [key for key in face.landmarks if key.startswith("mouth.upper.")]
    return max(((anchor(face, name)[1] - frame.y) / frame.e for name in marks), default=0.37)


def build(
    face: kata.Part,
    design: Design = Design(),
    *,
    frame: Frame | None = None,
    levels: int = 1,
) -> kata.Part:
    """Rebuild from the same input for absolute edits. Only the nasal patch changes.

    The nose.tip landmark tracks the apex. Optional local subdivision adds
    samples without splitting any boundary. Use levels=0 for a dense face.
    Use a Frame for a custom or unannotated eye layout. The face must have
    a nose.tip landmark. Rebind external triangle references after subdivision.
    """
    frame = frame or Frame.from_face(face)
    if levels < 0:
        msg = "Use a nonnegative number of refinement levels"
        raise ValueError(msg)
    low = _lip(face, frame) + 0.012
    for _ in range(levels):
        x, y, z = frame.local(face).T
        select = (abs(x) < _PATCH_WIDTH) & (y > low) & (y < _BROW + 0.02) & (z > _PATCH_DEPTH)
        for loop in kata.boundary_loops(face.positions, face.indices):
            select[loop] = False
        face = subdivide(face, select, smooth=0)
    v = frame.local(face)
    x, y, z = v.T
    center = anchor(face, "nose.tip")
    old = (center[1] - frame.y) / frame.e
    if not low < old < _BROW:
        msg = "Check nose.tip, mouth and Frame. The old tip must lie between the lip and brow"
        raise ValueError(msg)
    # Advect the existing tip and its UV first. The fade keeps both the
    # orbital rim and the mouth fixed, including when the tip changes height.
    lateral = ramp((0.22 - abs(x)) / 0.095) * ramp((z + 0.38) / 0.2)
    for loop in kata.boundary_loops(face.positions, face.indices):
        lateral[loop] = 0
    reach = ramp((y - low) / (old - low)) * ramp((_BROW - y) / (_BROW - old))
    y += (design.tip_y - old) * lateral * reach
    left, right = (_rail(face, frame, sign, y) for sign in (1, -1))
    cheek = right + (left - right) * ramp(0.5 + x / 0.37)
    blend = lateral * ramp((y - low) / max(0.035, design.base_y - low)) * ramp((_BROW - y) / 0.16)
    z += blend * (design.section(x, y, cheek) - z)
    dst = face.positions.copy()
    use = lateral * reach > 0
    dst[use] = v[use] * frame.e + [frame.x, frame.y, frame.z]
    params = {"design": asdict(design), "frame": asdict(frame), "levels": levels, "input": face.source}
    return face.replace(
        positions=dst, normals=kata.vertex_normals(dst, face.indices), source={"op": "nose.build", "params": params}
    )


def measure(face: kata.Part, *, frame: Frame | None = None) -> dict[str, float]:
    """Measure the actual midline peak, shoulders and base, in E. Use the build frame to compare."""
    frame = frame or Frame.from_face(face)
    y = np.linspace(_lip(face, frame) + 0.025, 1, 501)
    z = (meridian(face, frame.x, frame.y + y * frame.e) - frame.z) / frame.e
    if not np.isfinite(z).all():
        msg = "Incomplete nose section. Check the midline, chin and eye height"
        raise ValueError(msg)
    peak = int(np.argmax(z))
    return {
        "tip_y": float(y[peak]),
        "projection": float(z[peak]),
        "above_tip": float(np.interp(y[peak] + 0.05, y, z)),
        "below_tip": float(np.interp(y[peak] - 0.05, y, z)),
        "base_depth_at_50": float(np.interp(0.5, y, z)),
        "bridge_at_90": float(np.interp(0.9, y, z)),
    }
