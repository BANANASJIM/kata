"""Pure-array turning of normals, tangents and offsets: by a matrix, or by how the points around each one moved."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.geometry import area_normals, closest_rotation

if TYPE_CHECKING:
    from numpy.typing import NDArray

_XYZ = 3
_ROTATION_EPS = 1e-12
_PARALLEL_AXIS_CUTOFF = 0.9


def _unit(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 0.0)


def normals_by_matrix(normals: NDArray[Any], normal_matrix: NDArray[np.float64]) -> NDArray[np.float32]:
    """Unit normals under `normal_matrix`, the inverse transpose of the points' linear map."""
    return _unit(normals.astype(np.float64) @ normal_matrix.T).astype(np.float32)


def tangents_by_matrix(tangents: NDArray[Any], linear: NDArray[Any], *, reflected: bool) -> NDArray[np.float32]:
    """Unit tangents under the points' linear map. A reflection flips the sign in `w`."""
    given = tangents.astype(np.float64)
    out = given.copy()
    out[:, :_XYZ] = _unit(given[:, :_XYZ] @ linear.T)
    if reflected:
        out[:, _XYZ:] *= -1.0
    return out.astype(np.float32)


def _edge_covariance(
    before: NDArray[np.float64],
    after: NDArray[np.float64],
    tris: NDArray[np.uint32],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    n = len(before)
    cov = np.zeros((n, 3, 3), dtype=np.float64)
    edge_scale = np.zeros(n, dtype=np.float64)
    touched = np.zeros(n, dtype=bool)
    for col_a, col_b in ((0, 1), (1, 2), (2, 0)):
        u = tris[:, col_a]
        v = tris[:, col_b]
        e_old = before[v] - before[u]
        e_new = after[v] - after[u]
        diff = np.any(e_new != e_old, axis=1)
        touched[u[diff]] = True
        touched[v[diff]] = True
        outer = e_new[:, :, None] * e_old[:, None, :]
        scale = np.linalg.norm(e_old, axis=1) * np.linalg.norm(e_new, axis=1)
        np.add.at(cov, u, outer)
        np.add.at(cov, v, outer)
        np.add.at(edge_scale, u, scale)
        np.add.at(edge_scale, v, scale)
    return cov, edge_scale, touched


def on_surface(
    before: NDArray[Any], after: NDArray[Any], tris: NDArray[np.uint32]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Rotation of each point from its triangles' edges and area normals, and which points have a moved edge."""
    before, after = before.astype(np.float64), after.astype(np.float64)
    n = len(before)
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    if len(tris) == 0:
        return rot, np.zeros(n, dtype=bool)
    cov, edge_scale, touched = _edge_covariance(before, after, tris)
    old_n = area_normals(before, tris, np.arange(n), n)
    new_n = area_normals(after, tris, np.arange(n), n)
    old_len = np.linalg.norm(old_n, axis=1, keepdims=True)
    new_len = np.linalg.norm(new_n, axis=1, keepdims=True)
    idx = np.flatnonzero((old_len[:, 0] > 0.0) & (new_len[:, 0] > 0.0))
    if len(idx) > 0:
        unit_old = old_n[idx] / old_len[idx]
        unit_new = new_n[idx] / new_len[idx]
        weight = np.where(edge_scale[idx] > 0.0, edge_scale[idx], 1.0)
        cov[idx] += (unit_new[:, :, None] * unit_old[:, None, :]) * weight[:, None, None]
    active = np.flatnonzero(touched & np.any(cov != 0.0, axis=(1, 2)))
    if len(active) > 0:
        rot[active] = closest_rotation(cov[active])
    return rot, touched


def _rotation_arcs(old_dirs: NDArray[np.float64], new_dirs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Minimal-angle SO(3) matrices rotating each unit row of `old_dirs` to `new_dirs`."""
    n = len(old_dirs)
    mats = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    for i in range(n):
        a = old_dirs[i]
        b = new_dirs[i]
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        if dot > 1.0 - _ROTATION_EPS:
            continue
        if dot < -1.0 + _ROTATION_EPS:
            ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < _PARALLEL_AXIS_CUTOFF else np.array([0.0, 1.0, 0.0])
            axis = np.cross(a, ref)
            axis = axis / float(np.linalg.norm(axis))
            mats[i] = 2.0 * np.outer(axis, axis) - np.eye(3)
            continue
        v = np.cross(a, b)
        skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        mats[i] = np.eye(3) + skew + (skew @ skew) / (1.0 + dot)
    return mats


def on_lines(
    before: NDArray[Any], after: NDArray[Any], edges: NDArray[np.uint32]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Smallest rotation of each point between the line directions through it, and which points turned."""
    before, after = before.astype(np.float64), after.astype(np.float64)
    n = len(before)
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    old_sum = np.zeros((n, 3), dtype=np.float64)
    new_sum = np.zeros((n, 3), dtype=np.float64)
    u = edges[:, 0]
    v = edges[:, 1]
    unit_old = _unit(before[v] - before[u])
    unit_new = _unit(after[v] - after[u])
    np.add.at(old_sum, u, unit_old)
    np.add.at(old_sum, v, unit_old)
    np.add.at(new_sum, u, unit_new)
    np.add.at(new_sum, v, unit_new)
    norm_old = np.linalg.norm(old_sum, axis=1)
    norm_new = np.linalg.norm(new_sum, axis=1)
    active = np.flatnonzero(
        (norm_old > _ROTATION_EPS) & (norm_new > _ROTATION_EPS) & np.any(old_sum != new_sum, axis=1)
    )
    touched = np.zeros(n, dtype=bool)
    if len(active) > 0:
        rot[active] = _rotation_arcs(
            old_sum[active] / norm_old[active, None],
            new_sum[active] / norm_new[active, None],
        )
        touched[active] = True
    return rot, touched


def rows(values: NDArray[Any], rotations: NDArray[np.float64], mask: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Turn the masked rows and keep their lengths."""
    out: NDArray[np.float32] = values.copy()
    out[mask] = np.einsum("nij,nj->ni", rotations[mask], values[mask].astype(np.float64))
    return out


def tangents(values: NDArray[Any], rotations: NDArray[np.float64], mask: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Turn the masked rows to unit length and keep their sign in `w`."""
    out: NDArray[np.float32] = values.copy()
    out[mask, :_XYZ] = _unit(np.einsum("nij,nj->ni", rotations[mask], values[mask, :_XYZ].astype(np.float64)))
    return out
