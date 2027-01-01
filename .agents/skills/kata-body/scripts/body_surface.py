"""What the body fit asks of a surface: normals, neighbours, and how far the skin or the clothes are. Millimetres."""

from collections.abc import Callable
from typing import Any

import numpy as np

import kata
from kata.algorithms import mesh, skin
from pose_branches import Array, xyz
from pose_inspect import MEASURE, MISSING
from take_ref import Reference

Smooth = Callable[[Array], Array]
ROUND_PLACE = 30  # rounds of averaging: a few centimetres of a body cage
BULGE, DENT = 7.0, 16.0  # good fits of dressed characters reach 6 and 14, as armpit and nape are hollow by themselves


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
    """The state of the reference face nearest to each place. Missing beyond an open edge, where the surface ends."""
    state = ref.mesh.face["state"]
    if (state == MEASURE).all():
        return np.full(len(p), MEASURE, dtype=np.uint8)
    hit = skin.closest_points(ref.mesh, p * 0.001)
    return np.where(np.isfinite(hit["signed_distance"]), state[hit["face"]], MISSING)


def without_rims(shell: kata.Geometry) -> kata.Geometry:
    """Clothes without the faces at their open edges: a hem presses on nothing. A narrow strap has no others."""
    corners, sizes = shell.corner["point"], shell.face["size"].astype(int)
    keep = ~np.logical_or.reduceat(np.isin(corners, _rim(shell)), sizes.cumsum() - sizes)
    return kata.Geometry.polygons(shell.point["position"], corners[np.repeat(keep, sizes)], sizes[keep])


def _rim(g: kata.Geometry) -> Array:
    """The rows of the points on open edges, copies of a point included."""
    loops = mesh.boundary_loops(g)
    places = g.point["position"]
    _, same = np.unique(places, axis=0, return_inverse=True)
    rows = np.flatnonzero(np.isin(g.point["id"], np.concatenate(loops))) if loops else np.zeros(0, int)
    return np.flatnonzero(np.isin(same, same[rows]))


def cut_under(seen: kata.Geometry, shell: kata.Geometry) -> Array:
    """Places where skin ends under clothes, since the model has none further in. Nobody was meant to see that edge."""
    p, rim = xyz(seen), _rim(seen)
    q = seen.corner["point"].reshape(-1, 3)
    n = np.cross(p[q[:, 1]] - p[q[:, 0]], p[q[:, 2]] - p[q[:, 0]])
    out = np.stack([np.bincount(q.ravel(), np.repeat(a, 3), minlength=len(p)) for a in n.T], 1)[rim]
    out /= np.maximum(1e-9, np.linalg.norm(out, axis=1)[:, None])
    return np.asarray(p[rim][np.isfinite(clearance(shell, p[rim], out))])


def unevenness(p: Array, start: Array, q: Array, where: Array) -> dict[str, Any]:
    """How much more the places `where` bulge or dent than the same ones of the start, against the surface round them.

    `even` is false for lumps that no smooth body of another build has. A crossing check does not see those.
    """
    average = averaging(q, len(p))

    def height(x: Array) -> Array:
        trend = x
        for _ in range(ROUND_PLACE):
            trend = 0.5 * (trend + average(trend))
        return np.asarray(((x - trend) * normals(trend, q)).sum(1))

    off = np.where(where, height(p) - height(start), 0)
    high, low = off.argmax(), off.argmin()
    return {
        "even": bool(off[high] < BULGE and off[low] > -DENT),
        "bulge_mm": float(off[high]),
        "bulge_at_mm": p[high].round().tolist(),
        "dent_mm": float(-off[low]),
        "dent_at_mm": p[low].round().tolist(),
    }


def kept_plain(p: Array, arch: float, neck: Array) -> Array:
    """The front of the chest and the place between the legs: never followed, always the plain shape of the start."""
    x, y, z = p.T
    h = neck[1]
    between = (abs(x) < 0.035 * h) & (abs(y - arch) < 0.046 * h)
    chest = (abs(x) < 0.08 * h) & (y > 0.80 * h) & (y < 0.935 * h) & (z > neck[2] + 0.067 * h)
    return np.asarray(between | chest)
