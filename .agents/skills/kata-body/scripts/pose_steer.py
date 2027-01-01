"""Turn each toe of a fitted foot to the direction it has in the reference. Millimetres."""

from typing import Any

import numpy as np

import kata
from kata.algorithms import mesh, surface
from kata.core.packing import triangles
from pose_branches import Array, Sections, line, moved, vertices, xyz
from pose_contact import digit_faces, touching
from pose_metrics import Probes, angles_between, slope_weights
from take_ref import unit

STATIONS, AROUND = 13, 64


def _centroid_change(r: Array, u: Array, d: Array) -> tuple[Array, Array]:
    """The centre of each section drawn by rays of length `r`, and how it moves with each length."""
    ahead, behind = np.roll(u, -1, 2), np.roll(u, 1, 2)
    longer, shorter = np.roll(r, -1, 2)[..., None], np.roll(r, 1, 2)[..., None]
    w = r[..., None] * longer
    total = 3 * w.sum(2, keepdims=True)
    centroid = ((u + ahead) * w).sum(2, keepdims=True) / total
    change = (w + np.roll(w, 1, 2)) * d + (u + behind - 3 * centroid) * shorter + (u + ahead - 3 * centroid) * longer
    return centroid, change / total


def _rows(
    cage: kata.Geometry, s: kata.Geometry, ref: kata.Geometry, jacobian: dict[str, Any]
) -> tuple[Array, Array, Array]:
    """How moving each control turns each bone, what turn is missing, and the angle left."""
    probes = Probes.of(cage, STATIONS, AROUND)
    target, valid = probes.centers(ref)
    o, d = probes.rays()
    hit = mesh.ray_hits(s, o.reshape(-1, 3) * 0.001, d.reshape(-1, 3))
    if len(hit["ray"]) != o.size // 3:
        message = "An axis station is outside the digit. Check the branch labels or reference openings."
        raise ValueError(message)
    k = hit["ray"]
    r = np.empty(o.shape[:-1])
    r.flat[k] = np.asarray(hit["distance"], float) * 1000
    centroid, change = _centroid_change(r, d * r[..., None], d)
    valid &= r.max(2) < 1.85 * np.median(r, axis=2)
    if (valid.sum(1) < STATIONS * 0.66).any():
        message = "Too few free sections on a digit"
        raise ValueError(message)
    t = slope_weights(valid)
    actual = (t[..., None] * (probes.at + centroid[:, :, 0])).sum(1)
    want = (t[..., None] * target).sum(1)
    missing = unit(want) * np.linalg.norm(actual, axis=1)[:, None] - actual
    # Where a ray meets a triangle that moves, its length changes by normal . motion / normal . ray
    normals = hit["normal"].astype(float)
    dot = (normals * d.reshape(-1, 3)[k]).sum(1)
    slope = normals / np.copysign(np.maximum(np.abs(dot), 0.1), dot)[:, None]
    segment = k // (STATIONS * AROUND)
    pull = change.reshape(-1, 3)[k][:, :, None] * slope[:, None, :] * t[segment, k // AROUND % STATIONS, None, None]
    corners = triangles(s)[hit["triangle_row"]]
    fine = np.zeros((len(probes.names), len(s.point["id"]), 3, 3))
    for j in range(3):
        np.add.at(fine, (segment, corners[:, j]), pull * hit["barycentric"][:, j, None, None])
    col = np.asarray(jacobian["indices"], int)
    row = np.repeat(np.arange(len(s.point["id"])), np.diff(jacobian["offsets"]))
    weight = np.asarray(jacobian["weights"])
    coarse = np.zeros((len(fine), 3, len(cage.point["id"]), 3))
    for i, part in enumerate(fine):
        used = np.any(part, axis=(1, 2))[row]
        np.add.at(coarse[i].transpose(1, 0, 2), col[used], part[row[used]] * weight[used, None, None])
    return coarse, missing, angles_between(actual, want)


def _reach_nails(cage: kata.Geometry, s: kata.Geometry, goal: Sections) -> Array:
    """Draw short toe tips out to where the reference ends."""
    p = xyz(cage)
    for name, end in zip(goal.names, goal.end, strict=True):
        gap = end - xyz(s)[line(s, name + "_nail_fold"), 2].max()
        if gap <= 1:
            continue
        rim = line(cage, name + "_nail_fold")
        tip = p[rim[np.argmax(p[rim, 2])]]
        rows = np.unique(vertices(cage)[digit_faces(cage, name)])
        width = np.ptp(p[rim, 0]) * 0.4
        p[rows, 2] += np.exp(-np.sum((p[rows] - tip) ** 2, axis=1) / width**2) * min(0.95, gap - 0.52)
    return p


def _step(cage: kata.Geometry, p: Array, rows: Array, missing: Array) -> Array | None:
    """One small turn that neither folds a quad nor makes walls touch, or None."""
    q = vertices(cage)
    a = rows.reshape(-1, p.size)
    for _ in range(8):
        move = (a.T @ np.linalg.solve(a @ a.T + np.eye(len(a)) * 0.012, missing.ravel())).reshape(p.shape)
        move *= np.minimum(1.0, 0.28 / np.maximum(1e-10, np.linalg.norm(move, axis=1)))[:, None]
        trial = np.asarray(p + 0.82 * move)
        bad = touching(cage, trial)
        side = np.roll(trial[q], -1, 1) - trial[q]
        n = np.cross(side, np.roll(side, -1, 1))
        folded = (n * n.mean(1)[:, None]).sum(2).min(1) <= 0
        if not len(bad) and not folded.any():
            return trial
        a.reshape(len(a), -1, 3)[:, np.union1d(q[bad], q[folded]), :] = 0
    return None


def steer(cage: kata.Geometry, goal: Sections, steps: int = 5) -> kata.Geometry:
    """The cage with its toes turned, a fraction of a millimetre at a time."""
    smooth, report = surface.subd_evaluate(cage, level=2, derivatives=True)
    if not np.array_equal(report["controls"], cage.point["id"]):
        message = "A continuous welded cage is required"
        raise ValueError(message)
    jacobian = report["jacobian"]
    index, offsets = np.asarray(jacobian["indices"]), np.asarray(jacobian["offsets"])
    weight = np.asarray(jacobian["weights"])[:, None]
    p = _reach_nails(cage, smooth, goal)
    for _ in range(steps):
        x = np.add.reduceat(p[index] * weight, offsets[:-1], axis=0)
        rows, missing, angles = _rows(moved(cage, p), moved(smooth, x), goal.g, jacobian)
        if angles.max() < 0.42:
            break
        trial = _step(cage, p, rows, missing)
        if trial is None:
            break
        p = trial
    return moved(cage, p)
