"""Find straps and trims that a model joins to the skin of the back, so that they only bound the body."""

from dataclasses import replace

import numpy as np

from kata.algorithms import mesh
from pose_branches import Array, xyz
from pose_inspect import LIMIT
from take_ref import Reference, with_states

STEP = 2  # mm between samples


def _ridges(z: Array, x: Array, h: float) -> Array:
    """Where a depth picture of the back has a narrow strip that stands out over several rows."""

    def aside(a: Array, k: int) -> Array:
        return np.asarray(np.roll(a, k, axis=1))

    cross = (aside(z, 5) + aside(z, -5)) * 0.5 - z
    wide = (aside(z, 10) + aside(z, -10)) * 0.5 - z
    density = ((cross - 0.25 * wide > 0.65) & (cross > 1.05) & (abs(x) < 0.078 * h)).astype(float)
    for _ in range(4):
        above, below = np.roll(density, 1, 0), np.roll(density, -1, 0)
        density = (aside(density, 1) + aside(density, -1) + above + below + density) / 5
    flag: Array = (density > 0.115) & np.isfinite(z)
    for _ in range(4):
        flag |= aside(flag, 1) | aside(flag, -1)
    return flag


def detect_trim(ref: Reference, h: float) -> tuple[Reference, int]:
    """`ref` with such faces turned from measured skin to clothes, and how many. `h` is the height of the neck, mm."""
    if not ref.mesh.face["region/limit"].any():
        return ref, 0
    x = np.arange(-156, 157, STEP)
    y = np.arange(round(h * 0.605), round(h * 0.975), STEP)
    xs, ys = np.meshgrid(x, y)
    origins = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, -360.0)))
    rays = mesh.ray_hits(ref.mesh, origins * 0.001, np.tile([0.0, 0.0, 1.0], (len(origins), 1)))
    depth = np.full(xs.size, np.nan)
    facing = rays["normal"][:, 2] < -0.65
    depth[rays["ray"][facing]] = rays["point"][facing, 2] * 1000
    depth = depth.reshape(xs.shape)
    flag = _ridges(depth, xs, h)

    sizes = ref.mesh.face["size"].astype(int)
    corners = xyz(ref.mesh)[ref.mesh.corner["point"]]
    centers = np.add.reduceat(corners, sizes.cumsum() - sizes, axis=0) / sizes[:, None]
    i = np.rint((centers[:, 1] - y[0]) / STEP).astype(int)
    j = np.rint((centers[:, 0] - x[0]) / STEP).astype(int)
    inside = (i >= 0) & (i < len(y)) & (j >= 0) & (j < len(x))
    trim = np.zeros(len(inside), bool)
    trim[inside] = flag[i[inside], j[inside]] & (abs(centers[inside, 2] - depth[i[inside], j[inside]]) < 22)
    trim &= ref.mesh.face["region/measure"]
    if not trim.any():
        return ref, 0
    state = np.where(trim, LIMIT, ref.mesh.face["state"]).astype(np.uint8)
    return replace(ref, mesh=with_states(ref.mesh, state)), int(trim.sum())
