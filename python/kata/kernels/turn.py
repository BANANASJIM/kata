"""Pure-array turning of normals, tangents and offsets: by a matrix, or by how the points around each one moved."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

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


def columns_by_matrix(
    columns: Mapping[str, NDArray[Any]], rule: Callable[[str], Mapping[str, Any]], linear: NDArray[Any]
) -> dict[str, NDArray[np.float32]]:
    """The normals, tangents and offsets among the columns of one element, as `rule` tells them, under a linear map."""
    linear = linear.astype(np.float64)
    out = {}
    for name, values in columns.items():
        kind = rule(name)
        if kind.get("transform") == "normal":
            out[name] = normals_by_matrix(values, np.linalg.inv(linear).T)
        elif kind.get("transform") == "tangent":
            out[name] = tangents_by_matrix(values, linear, reflected=bool(np.linalg.det(linear) < 0.0))
        elif kind.get("space") == "vector":
            out[name] = (values.astype(np.float64) @ linear.T).astype(np.float32)
    return out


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


def on_lines(before: NDArray[Any], after: NDArray[Any], edges: NDArray[np.uint32]) -> NDArray[np.float64]:
    """Smallest rotation of each point between the line directions through it."""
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
    if len(active) > 0:
        rot[active] = _rotation_arcs(
            old_sum[active] / norm_old[active, None],
            new_sum[active] / norm_new[active, None],
        )
    return rot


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
