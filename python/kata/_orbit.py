"""Orbital skin and the rounded transition into the eyelid wall."""

import math
from dataclasses import asdict, dataclass

import numpy as np

import kata
from kata._eye_design import Array, Indices, Opening, openings
from kata.face_shape import ramp


@dataclass(frozen=True)
class Orbit:
    """Reshape the orbital aperture and lay in concentric skin bands.

    Lengths in original eye widths. Positive depth recedes. Width and height
    multiply the opening before the rolled margin is added. Inner drop affects
    the tear duct, outer depth the temple turn. Set bands=0 to only move skin.
    """

    out: float = 0
    up: float = 0
    width: float = 1
    height: float = 1
    inner_drop: float = 0
    inner_depth: float = 0
    outer_depth: float = 0
    lower_depth: float = 0
    upper_depth: float = 0
    inset: float = 0.025
    roll: float = 0.012
    bands: int = 4

    def __post_init__(self) -> None:
        if min(self.width, self.height) <= 0 or not all(map(math.isfinite, asdict(self).values())):
            msg = "Use finite orbital controls with positive width and height"
            raise ValueError(msg)
        if not isinstance(self.bands, int) or self.bands < 0 or (self.bands and not 0 < self.inset < 0.5):  # noqa: PLR2004
            msg = "Use a nonnegative integer band count and an inset between 0 and half the opening width"
            raise ValueError(msg)


def _move(xyz: Array, o: Opening, d: Orbit) -> Array:
    rim = xyz[o.ring]
    half = np.ptp(rim[:, :2], axis=0) / 2
    if min(half) <= 0:
        msg = f"Open eye {o.side} before adjusting the socket"
        raise ValueError(msg)
    center = (rim.min(0) + rim.max(0)) / 2
    x, y, z = ((xyz - center) / o.width).T
    x = x * o.sign
    # A flat core holds the full opening. The surrounding annulus carries
    # the edit into the brow and malar fat pad without a kink at the rim.
    radius = np.hypot(x, y * half[0] / half[1])
    reach = ramp((0.95 - radius) / 0.39) * ramp((0.7 - abs(z)) / 0.4)
    outer = ramp(x + 0.5)
    inner = 1 - outer
    dx = o.sign * (d.out + (d.width - 1) * x)
    dy = d.up + (d.height - 1) * y - d.inner_drop * inner**3
    upper = ramp(0.5 + y * o.width / (2 * half[1]))
    depth = d.inner_depth * inner**2 + d.outer_depth * outer**2
    depth += (d.upper_depth * upper + d.lower_depth * (1 - upper)) * (4 * inner * outer)
    return np.column_stack([dx, dy, -depth]) * (o.width * reach[:, None])


def _margin(rim: Array, design: Orbit) -> tuple[Array, Indices]:
    """Contract about the opening box, advancing then turning into the socket."""
    n = len(rim)
    half = np.ptp(rim[:, :2], axis=0) / 2
    center = rim[:, :2].min(0) + half
    unit = (rim[:, :2] - center) / half
    t = np.arange(1, design.bands + 1)[:, None, None] / design.bands
    dx = -design.inset * t * unit * (half / half[0])
    # Follow the slope of the face as the skin turns over the edge. The
    # lower roll is fuller in the middle and tapers into each canthus.
    slope = np.linalg.lstsq(np.c_[rim[:, :2] - center, np.ones(n)], rim[:, 2], rcond=None)[0]
    fullness = 0.08 + 0.92 * (1 - unit[:, 0] ** 2) ** 2
    dz = dx @ slope[:2] + design.roll * fullness * np.sin(0.9 * math.pi * t[:, :, 0])
    bands = rim + 2 * half[0] * np.concatenate([dx, dz[:, :, None]], axis=2)
    rows = np.arange(n * design.bands).reshape(-1, n)
    a, b = rows.ravel(), np.roll(rows, -1, axis=1).ravel()
    return bands.reshape(-1, 3), np.vstack((np.c_[b, a, a + n], np.c_[b, a + n, b + n]))


def orbit(face: kata.Part, design: Orbit = Orbit()) -> kata.Part:
    """Shape skin first, then build eye layers on the resulting opening.

    Appends real skin rings to both holes and transfers the rim landmarks to
    their new inner boundaries. All existing triangle indices remain valid.
    Keep the input for absolute edits. Expects open, star-shaped anime eyes.
    """
    rims = openings(face)
    original = face.positions.astype(float)
    xyz = original.copy()
    protected = np.zeros(len(xyz), dtype=bool)
    for loop in kata.boundary_loops(original, face.indices):
        protected[loop] = True
    for o in rims:
        shift = _move(original, o, design)
        protected[o.ring] = False
        shift[protected] = 0
        protected[o.ring] = True
        xyz += shift
    regions, marks = face.regions, face.landmarks
    triangles = face.indices.astype(np.intp)
    drivers = [np.arange(len(xyz))]
    uv = face.uvs
    for o in rims if design.bands else ():
        ring = o.ring
        bands, strip = _margin(xyz[ring], design)
        drivers.append(np.tile(ring, design.bands))
        if uv is not None:
            rim_uv = uv[ring]
            scale = np.arange(1, design.bands + 1)[:, None, None] / design.bands
            samples = rim_uv + scale * (rim_uv.mean(0) - rim_uv) * (2 * design.inset)
            uv = np.vstack([uv, samples.reshape(-1, 2)]).astype(np.float32)
        ids = np.r_[ring, len(xyz) + np.arange(len(bands))]
        new = ids[strip if o.sign > 0 else strip[:, ::-1]]
        start = len(triangles)
        triangles = np.vstack([triangles, new])
        xyz = np.vstack([xyz, bands])
        regions[f"eye.{o.side}.margin"] = np.arange(start, len(triangles), dtype=np.uint32)
        # In the first triangle of each quad, the third corner is the inner
        # counterpart of the first rail sample (first corner after reversal).
        for name, (tri, weights) in marks.items():
            if name.startswith(f"eye.{o.side}.") and max(weights) == 1:
                loc = np.flatnonzero(ring == triangles[tri, np.argmax(weights)])
                if len(loc):
                    child = start + len(bands) - len(ring) + int(loc[0])
                    marks[name] = (child, (0.0, 0.0, 1.0) if o.sign > 0 else (1.0, 0.0, 0.0))
    idx = np.concatenate(drivers)
    return face.replace(
        positions=xyz,
        indices=triangles,
        uvs=uv,
        normals=kata.vertex_normals(xyz, triangles),
        joints=None if face.joints is None else face.joints[idx],
        weights=None if face.weights is None else face.weights[idx],
        attributes={k: a[idx] for k, a in face.attributes.items()},
        morphs={
            k: kata.Morph(m.positions[idx], None if m.normals is None else m.normals[idx])
            for k, m in face.morphs.items()
        },
        regions=regions,
        landmarks=marks,
        source={"op": "eyes.orbit", "params": {"design": asdict(design), "input": face.source}},
    )
