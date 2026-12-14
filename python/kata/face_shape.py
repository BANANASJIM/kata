"""Static head forms in the upright +Z rest frame. Distances are in chin-to-eye heights (E)."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

import kata
from kata._eye_design import Indices, openings
from kata.surface import subdivide

type Array = NDArray[np.float64]
_EPS = 1e-7


def ramp(t: Array) -> Array:
    u = t.clip(0, 1)
    return np.asarray(u * u * (3 - 2 * u))


def anchor(face: kata.Part, name: str) -> Array:
    if name not in face.landmarks:
        msg = f"Add the {name} landmark to the face first"
        raise ValueError(msg)
    tri, weights = face.landmarks[name]
    return np.asarray(weights @ face.positions[face.indices[tri]])


def meridian(face: kata.Part, x: float, heights: Array) -> Array:
    """Front depth on a vertical cut. Ignores triangles parallel to the ray."""
    v = face.positions.astype(float)
    tri = face.indices
    xs = v[tri, 0]
    use = (xs.min(1) <= x) & (xs.max(1) >= x)
    a, b, c = v[tri[use]].transpose(1, 0, 2)
    ex, ey, ez = (b - a).T
    fx, fy, fz = (c - a).T
    det = ex * fy - ey * fx
    dx, dy = x - a[:, 0], heights[:, None] - a[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        u, w = (dx * fy - dy * fx) / det, (dy * ex - dx * ey) / det
        z = a[:, 2] + u * ez + w * fz
    inside = (u >= -_EPS) & (w >= -_EPS) & (u + w <= 1 + _EPS)
    return np.asarray(np.where(inside, z, -np.inf).max(axis=1, initial=-np.inf))


@dataclass(frozen=True)
class Frame:
    """Midline X, chin Y, bridge Z at eye height and E, all in metres.

    Pass an explicit frame for a combined head/neck mesh or to use the same
    coordinates for several edits. The automatic frame expects a separate face.
    """

    x: float
    y: float
    z: float
    e: float

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, asdict(self).values())) or self.e <= 0:
            msg = "Provide a finite origin and positive chin-to-eye distance"
            raise ValueError(msg)

    @classmethod
    def from_face(cls, face: kata.Part) -> "Frame":
        p = face.positions
        rims = [p[o.ring] for o in openings(face)]
        center = np.mean([(r.min(0) + r.max(0)) / 2 for r in rims], axis=0)
        x, eye = map(float, center[:2])
        y = float(p[:, 1].min())
        z = float(meridian(face, x, np.array([eye]))[0])
        return cls(x, y, z, eye - y)

    def local(self, part: kata.Part) -> Array:
        return np.asarray((part.positions.astype(float) - [self.x, self.y, self.z]) / self.e)


def _oral_rim(face: kata.Part) -> Indices:
    tri = face.indices
    corners = {
        int(tri[t, np.argmax(w)])
        for name, (t, w) in face.landmarks.items()
        if name.startswith("mouth.") and max(w) == 1
    }
    for loop in kata.boundary_loops(face.positions, tri):
        if not corners.isdisjoint(loop):
            return loop.astype(np.intp)
    return np.empty(0, dtype=np.intp)


def refine(face: kata.Part, *, smooth: float = 1.0) -> kata.Part:
    """One Loop step on the face, leaving the mouth and scalp boundaries in place.

    Refine before building the eye layers. Every existing vertex ID, including
    the oral rim, survives. Rebind external triangle attachments after refinement.
    """
    v = face.positions
    active = np.ones(len(v), dtype=bool)
    for loop in kata.boundary_loops(v, face.indices):
        active[loop] = False
    # Keep the first supporting ring at tight oral corners out of the
    # smoothing stencil as well. Do not depend on a particular mouth layout.
    tri = face.indices
    active[tri[np.isin(tri, _oral_rim(face)).any(axis=1)]] = False
    for eye in openings(face):
        active[eye.ring] = True
    return subdivide(face, active, smooth=smooth)


@dataclass(frozen=True)
class Form:
    """Paired rest offsets in E. Positive widths expand each side, positive depths advance.

    Temple and jaw follow onto the scalp. The cheek pad sits below the socket,
    the orbital floor behind the lower lid. Adjust them independently of the
    bridge. The central oral region stays fixed.
    """

    temple_width: float = 0
    forehead_depth: float = 0
    forehead_roundness: float = 0
    brow_depth: float = 0
    orbital_floor: float = 0
    cheek_depth: float = 0
    midface_depth: float = 0
    buccal_depth: float = 0
    cheek_width: float = 0
    jaw_drop: float = 0
    chin_taper: float = 0
    jaw_width: float = 0
    chin_depth: float = 0

    def displacement(self, xyz: Array) -> Array:
        """Preview local (E) displacements at any N x 3 local points."""
        if not all(map(math.isfinite, asdict(self).values())):
            msg = "Provide finite face offsets in chin-to-eye heights"
            raise ValueError(msg)
        x, y, z = xyz.T
        a = abs(x)

        def pad(cx: float, cy: float, rx: float, ry: float) -> Array:
            return np.asarray(np.exp(-(((a - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)))

        front = ramp((z + 0.92) / 0.56)
        side = ramp((a - 0.16) / 0.45)
        temple = ramp((y - 0.7) / 0.38) * ramp((2.55 - y) / 0.6)
        dx = self.temple_width * temple * side
        dx += self.cheek_width * pad(0.8, 0.67, 0.32, 0.32)
        dx += self.jaw_width * pad(0.47, 0.31, 0.35, 0.23)
        dz = self.forehead_depth * pad(0, 1.65, 1.55, 0.43)
        dz += self.forehead_roundness * side * pad(0.77, 1.57, 0.36, 0.51)
        dz += self.brow_depth * pad(0.48, 1.22, 0.38, 0.15)
        dz += self.orbital_floor * pad(0.46, 0.86, 0.35, 0.19)
        dz += self.cheek_depth * pad(0.34, 0.69, 0.41, 0.23)
        dz += self.midface_depth * pad(0.22, 0.75, 0.16, 0.19)
        dz += self.buccal_depth * pad(0.3, 0.4, 0.17, 0.15)
        dz += self.chin_depth * pad(0, 0.115, 0.29, 0.12)
        # Drop the underside backwards from the chin, fading at the ramus.
        underside = ramp((-z - 0.32) / 0.36) * ramp((z + 1.15) / 0.5)
        dy = -self.jaw_drop * underside * ramp((0.72 - y) / 0.42)
        dz -= self.chin_taper * pad(0.3, 0.18, 0.21, 0.21) * ramp(a / 0.2)
        oral = ramp((np.hypot(np.maximum(0, a - 0.17), y - 0.365) - 0.055) / 0.095)
        return np.asarray(
            np.column_stack((dx * np.sign(x) * ramp(a / 0.34), dy, dz * front))
            * (ramp((z + 1.45) / 0.6) * oral)[:, None]
        )


def shape(character: kata.Character, form: Form, *, frame: Frame | None = None) -> kata.Character:
    """Shape the face, scalp and brows together before constructing the eyes.

    Leaves UVs, skinning, and existing displacement layers on the rest mesh.
    """
    frame = frame or Frame.from_face(character.part("head.face"))
    for name in ("head.face", "head.scalp", "brow"):
        if name in character.parts():
            part = character.part(name)
            v = part.positions + frame.e * form.displacement(frame.local(part))
            if name == "head.face":
                rim = _oral_rim(part)
                v[rim] = part.positions[rim]
            source = {
                "op": "face_shape.shape",
                "params": {"frame": asdict(frame), "form": asdict(form), "input": part.recipe},
            }
            edited = part.replace(positions=v, normals=kata.vertex_normals(v, part.indices), recipe=source)
            character = character.with_part(name, edited)
    return character


@dataclass(frozen=True)
class Shading:
    """Broad face proxy with independent amounts of actual relief at the nose and lids."""

    roundness: float = 0.88
    detail: float = 0.19
    nose: float = 0.48
    orbit: float = 0.24

    def normals(self, face: kata.Part, frame: Frame) -> Array:
        if not all(map(math.isfinite, asdict(self).values())):
            msg = "Provide finite shading weights"
            raise ValueError(msg)
        x, y, z = frame.local(face).T
        # Wrap the sides around the temples, lower the normal towards the
        # underside of the chin. Suppress the small ridges around each hole.
        jaw = ramp((0.67 - y) / 0.7)
        nx = x * (1 + 0.65 * jaw)
        ny = 0.36 * (y - 0.93) - jaw * ramp((-z + 0.16) / 0.7)
        nz = np.maximum(0.08, 1.04 + z)
        broad = np.column_stack((nx * self.roundness, ny, nz))
        broad /= np.linalg.norm(broad, axis=1, keepdims=True)
        tip = (anchor(face, "nose.tip")[1] - frame.y) / frame.e
        nasal = np.exp(-((x / 0.108) ** 2 + ((y - tip) / 0.124) ** 2))
        socket = np.exp(-(((abs(x) - 0.49) / 0.28) ** 2 + ((y - 1) / 0.22) ** 2))
        weight = self.detail + (self.nose - self.detail) * nasal + (self.orbit - self.detail) * socket
        weight = 1 - ramp((z + 0.94) / 0.45) * (1 - weight)
        real = kata.vertex_normals(face.positions, face.indices)
        result = broad + weight[:, None] * (real - broad)
        return np.asarray(result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12))


def shade(face: kata.Part, design: Shading = Shading(), *, frame: Frame | None = None) -> kata.Part:
    """Install an editable rest shading field. Leaves geometry and picking normals untouched."""
    frame = frame or Frame.from_face(face)
    attrs = face.attributes
    attrs["_KATA_SHADING_NORMAL"] = design.normals(face, frame).astype(np.float32)
    params = {"frame": asdict(frame), "design": asdict(design), "input": face.recipe}
    return face.replace(attributes=attrs, recipe={"op": "face_shape.shade", "params": params})


def _planes(xyz: Array, area: Array, radius: float) -> Array:
    """Area-weighted local linear regression of Z against XY.

    Accumulate the normal equations on a regular grid. Gaussian filtering
    each moment is separable, so no dense vertex-to-vertex matrix is needed.
    """
    xy = xyz[:, :2]
    # Bound memory even for a sub-vertex brush radius.
    step = max(radius / 4, float(np.ptp(xy, axis=0).max()) / 512)
    origin = xy.min(0)
    coords = (xy - origin) / step
    size = np.ceil(coords.max(0)).astype(int) + 2
    index = np.floor(coords).astype(np.intp)
    a, b = (coords - index).T
    weights = np.column_stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b))
    offsets = np.array([0, size[1], 1, size[1] + 1])
    bins = (index[:, 0] * size[1] + index[:, 1])[:, None] + offsets
    q = np.c_[np.ones(len(xy)), xy]
    moments = (q[:, :, None] * np.c_[q, xyz[:, 2]][:, None, :]).reshape(-1, 12)
    grid = np.zeros((int(size.prod()), 12))
    np.add.at(grid, bins, moments[:, None, :] * (area[:, None] * weights)[:, :, None])
    grid = grid.reshape(*size, 12)
    kernel = np.exp(-0.5 * (np.arange(-12, 13) * step / radius) ** 2)
    for axis in (0, 1):
        grid = np.apply_along_axis(
            lambda t: np.convolve(t, kernel, mode="valid"),
            axis,
            np.pad(grid, [(12, 12) if i == axis else (0, 0) for i in range(3)]),
        )
    local = np.einsum("ij,ijk->ik", weights, grid.reshape(-1, 12)[bins]).reshape(-1, 3, 4)
    plane = np.linalg.pinv(local[:, :, :3]) @ local[:, :, 3:]
    return np.asarray(np.sum(plane[:, :, 0] * q, axis=1))


def fair(face: kata.Part, *, frame: Frame | None = None, radius: float = 0.055, strength: float = 0.8) -> kata.Part:
    """Even the cheek-to-socket transition before adding lid bands.

    Gaussian radius in E. The local plane follows the slope even next to an
    opening. Preserve the nasal ridge, mouth and silhouette. Only depth moves.
    """
    frame = frame or Frame.from_face(face)
    if radius <= 0 or not all(map(math.isfinite, (radius, strength))):
        msg = "Use a finite positive filter radius and finite strength"
        raise ValueError(msg)
    local = frame.local(face)
    x, y, z = local.T
    weight = (
        ramp((0.78 - abs(x)) / 0.12)
        * ramp((1.43 - y) / 0.3)
        * ramp((y - 0.4) / 0.19)
        * ramp((abs(x) - 0.052) / 0.115)
        * ramp((z + 0.5) / 0.22)
    )
    tri = face.indices
    t = local[tri, :2]
    area = np.abs(np.linalg.det(t[:, 1:] - t[:, :1]))
    mass = np.bincount(tri.ravel(), weights=area.repeat(3), minlength=len(local))
    weight[_oral_rim(face)] = 0
    # Include a border of unmoved skin in the local plane estimates.
    lower, upper = [-0.9, 0.18, -0.62], [0.9, 1.65, np.inf]
    selected = (local > lower).all(1) & (local < upper).all(1) & (mass > 0)
    if not selected.any():
        return face
    target = _planes(local[selected], mass[selected], radius)
    dst = face.positions.copy()
    dst[selected, 2] += frame.e * strength * weight[selected] * (target - z[selected])
    params = {"frame": asdict(frame), "radius": radius, "strength": strength, "input": face.recipe}
    return face.replace(
        positions=dst, normals=kata.vertex_normals(dst, tri), recipe={"op": "face_shape.fair", "params": params}
    )
