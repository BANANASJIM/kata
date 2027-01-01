"""What the body fit asks of a surface: normals, neighbours, and how far the skin or the clothes are. Millimetres."""

from collections.abc import Callable

import numpy as np

import kata
from kata.algorithms import mesh, skin
from pose_branches import Array
from pose_inspect import MEASURE
from take_ref import Reference

Smooth = Callable[[Array], Array]


def normals(p: Array, q: Array) -> Array:
    """One direction out of the surface for each point."""
    n = np.cross(p[q[:, 2]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 1]])
    v = np.stack([np.bincount(q.ravel(), np.repeat(x, 4), minlength=len(p)) for x in n.T], 1)
    return np.asarray(v / np.maximum(1e-14, np.linalg.norm(v, axis=1)[:, None]))


def averaging(q: Array, n: int) -> Smooth:
    """A function that gives each point the mean of its neighbours."""
    i, j = q.ravel(), np.roll(q, 1, axis=1).ravel()
    count = np.bincount(i, minlength=n).clip(1)[:, None]
    return lambda v: np.stack([np.bincount(i, w[j], minlength=n) for w in v.T], 1) / count


def _corners(p: Array, q: Array) -> Array:
    side = np.roll(p[q], -1, axis=1) - p[q]
    return np.cross(side, np.roll(side, -1, axis=1))


def protect(p: Array, wanted: Array, q: Array, least: float) -> Array:
    """`wanted`, held back towards `p` where a corner of a quad would shrink below `least` of what it was."""
    n = _corners(p, q)
    way = n.mean(1)[:, None, :]
    area = (n * way).sum(2)
    out = wanted.copy()
    for _ in range(16):
        bad = ((_corners(out, q) * way).sum(2) < least * area).any(1)
        if not bad.any():
            break
        rows = np.unique(q[bad])
        out[rows] = 0.47 * p[rows] + 0.53 * out[rows]
    return out


def towards(ref: kata.Geometry, v: Array, n: Array, radius: float) -> Array:
    """The move along the normal to the nearest skin that faces the same way. None where there is no skin near."""
    hit = skin.closest_points(ref, v * 0.001, normals=n, max_angle_deg=64, max_distance_m=radius * 0.001)
    delta = np.nan_to_num(hit["point"] * 1000.0 - v)
    delta[np.linalg.norm(delta, axis=1) > radius + 0.02] = 0
    d = (n * delta).sum(1)
    agreement = np.minimum(1, 2.0 * np.abs(d) / (1e-8 + np.linalg.norm(delta, axis=1)))
    return np.asarray(n * (agreement * d)[:, None])


def clearance(shell: kata.Geometry, p: Array, n: Array, *, reach: float = 42) -> Array:
    """The room from each place out to the clothes along its normal, negative if it is outside, NaN without clothes."""
    hit = mesh.ray_hits(shell, (p + reach * n) * 0.001, -n, all_hits=True)
    j = hit["ray"]
    gap = reach - 1000.0 * hit["distance"]
    good = (gap >= -reach) & ((hit["normal"] * n[j]).sum(1) > 0.45)
    out = np.full(len(p), -np.inf)
    np.maximum.at(out, j[good], gap[good])
    out[~np.isfinite(out)] = np.nan
    return out


def coverage(ref: Reference, p: Array) -> Array:
    """The state of the reference face nearest to each place."""
    state = ref.mesh.face["state"]
    if (state == MEASURE).all():
        return np.full(len(p), MEASURE, dtype=np.uint8)
    return np.asarray(state[skin.closest_points(ref.mesh, p * 0.001)["face"]])


def kept_plain(p: Array, arch: float, neck: Array) -> Array:
    """The front of the chest and the place between the legs: never followed, always the plain shape of the start."""
    x, y, z = p.T
    h = neck[1]
    between = (abs(x) < 0.035 * h) & (abs(y - arch) < 0.046 * h)
    chest = (abs(x) < 0.08 * h) & (y > 0.80 * h) & (y < 0.935 * h) & (z > neck[2] + 0.067 * h)
    return np.asarray(between | chest)
