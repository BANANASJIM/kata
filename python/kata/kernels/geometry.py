"""Pure-array geometric frames and polygon anchor lookups, independent of Kata types."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

TRIANGLE = 3
_QUAT_DIAG = 0.25
_COLLINEAR_PROJ_SQ_EPS = 1e-12
_EULER_KEYS = ("x", "y", "z")


def real_float(value: Any) -> float | None:
    """The value as a float, or None unless it is a finite real number."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _parse_axis(raw: Any) -> str | list[float] | None:
    if isinstance(raw, str):
        return raw if raw.lower() in _EULER_KEYS else None
    if isinstance(raw, bytes | bytearray) or not isinstance(raw, Sequence | np.ndarray):
        return None
    if (isinstance(raw, np.ndarray) and raw.ndim != 1) or len(raw) != len(_EULER_KEYS):
        return None
    axis = [real_float(v) for v in raw]
    if None in axis or not any(axis):
        return None
    return [v for v in axis if v is not None]


def normalize_turn(label: str, turn: Any) -> dict[str, Any] | list[float]:
    """Validate an axis-angle or named Euler turn and pack it for the native rotation parser."""
    if isinstance(turn, Mapping):
        keys = set(turn.keys())
        if keys == {"axis", "degrees"}:
            axis = _parse_axis(turn["axis"])
            degrees = real_float(turn["degrees"])
            if axis is not None and degrees is not None:
                return {"axis": axis, "degrees": degrees}
        elif keys and keys.issubset(_EULER_KEYS):
            angles = [real_float(turn.get(key, 0.0)) for key in _EULER_KEYS]
            if None not in angles:
                return [angle for angle in angles if angle is not None]
    message = (
        f'{label} is {{"axis": [x, y, z], "degrees": 30}}, {{"axis": "x", "degrees": 30}}, '
        f'or {{"x": 30, "y": 0, "z": 0}}, got {turn!r}'
    )
    raise ValueError(message)


def rotation_matrix(label: str, turn: Any) -> NDArray[np.float64]:
    """The matrix of a turn as `normalize_turn` takes it. It turns column vectors."""
    given = normalize_turn(label, turn)
    if isinstance(given, list):
        about_x, about_y, about_z = (_about_axis(axis, angle) for axis, angle in zip(np.eye(3), given, strict=True))
        return np.asarray(about_z @ about_y @ about_x, dtype=np.float64)
    axis = given["axis"]
    return _about_axis(np.eye(3)[_EULER_KEYS.index(axis.lower())] if isinstance(axis, str) else axis, given["degrees"])


def _about_axis(axis: ArrayLike, degrees: float) -> NDArray[np.float64]:
    way = np.asarray(axis, dtype=np.float64)
    ax, ay, az = way / float(np.linalg.norm(way))
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    t = 1.0 - c
    return np.array(
        [
            [t * ax * ax + c, t * ax * ay - s * az, t * ax * az + s * ay],
            [t * ax * ay + s * az, t * ay * ay + c, t * ay * az - s * ax],
            [t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c],
        ],
        dtype=np.float64,
    )


def closest_rotation(linear: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project the linear part of each transform `(..., 3, 3)` onto a proper rotation."""
    u, _, vt = np.linalg.svd(linear)
    u[np.linalg.det(u @ vt) < 0.0, :, -1] *= -1.0
    return np.asarray(u @ vt, dtype=np.float64)


def rotation_quaternion(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a rotation matrix to a unit quaternion in xyzw order."""
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = 2.0 * float(np.sqrt(trace + 1.0))
        q = np.array(
            [(rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s, _QUAT_DIAG * s]
        )
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]))
        q = np.array(
            [_QUAT_DIAG * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[2, 1] - rot[1, 2]) / s]
        )
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]))
        q = np.array(
            [(rot[0, 1] + rot[1, 0]) / s, _QUAT_DIAG * s, (rot[1, 2] + rot[2, 1]) / s, (rot[0, 2] - rot[2, 0]) / s]
        )
    else:
        s = 2.0 * float(np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]))
        q = np.array(
            [(rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, _QUAT_DIAG * s, (rot[1, 0] - rot[0, 1]) / s]
        )
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 0.0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _normalize_or(vectors: NDArray[np.float64], fallback: NDArray[np.float64]) -> NDArray[np.float64]:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    ok = lengths > 0.0
    unit = np.divide(vectors, lengths, out=np.zeros_like(vectors), where=ok)
    return np.where(ok, unit, fallback)


def ring_directions(
    normals: NDArray[np.float64],
    tangent: NDArray[np.float64],
    bitangent: NDArray[np.float64],
    tilt_deg: float,
    count: int,
) -> NDArray[np.float64]:
    theta = math.radians(tilt_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    cos_a = np.cos(angles)[None, :, None]
    sin_a = np.sin(angles)[None, :, None]
    ring = cos_t * normals[:, None, :] + sin_t * (cos_a * tangent[:, None, :] + sin_a * bitangent[:, None, :])
    return np.asarray(ring / np.linalg.norm(ring, axis=2, keepdims=True), dtype=np.float64)


def _any_orthonormal(normals: NDArray[np.float64]) -> NDArray[np.float64]:
    axis = np.eye(3, dtype=np.float64)[np.abs(normals).argmin(axis=-1)]
    tangent = np.cross(axis, normals)
    return _normalize_or(tangent, np.broadcast_to([1.0, 0.0, 0.0], normals.shape))


def _orthonormal_frame(projected: NDArray[np.float64], n: NDArray[np.float64]) -> NDArray[np.float64]:
    fallback = _any_orthonormal(n)
    t0 = _normalize_or(projected, fallback)
    b = _normalize_or(np.cross(n, t0), _normalize_or(np.cross(n, fallback), fallback))
    t = _normalize_or(np.cross(b, n), fallback)
    return np.stack([t, b, n], axis=1)


def area_normals(pos: NDArray[np.float64], tri: NDArray[Any], inv: NDArray[np.intp], count: int) -> NDArray[np.float64]:
    """Sum the area normals of the triangles around each point, with `inv` giving the point of each row."""
    normals = np.zeros((count, 3), dtype=np.float64)
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    area = np.cross(p1 - p0, p2 - p0)
    for k in range(TRIANGLE):
        np.add.at(normals, inv[tri[:, k]], area)
    return normals


def zero_normals(positions: ArrayLike, triangles: ArrayLike, point_ids: ArrayLike) -> NDArray[np.bool_]:
    """Boolean mask of point rows whose area-weighted surface normal is zero."""
    pos = np.asarray(positions, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, TRIANGLE)
    ids = np.asarray(point_ids, dtype=np.uint64).reshape(-1)
    if len(pos) == 0:
        return np.empty(0, dtype=bool)
    if len(tri) == 0:
        return np.ones(len(pos), dtype=bool)
    unique_ids, inv = np.unique(ids, return_inverse=True)
    normals = area_normals(pos, tri, inv, len(unique_ids))
    return np.asarray(np.linalg.norm(normals, axis=-1) == 0.0, dtype=bool)[inv]


def surface_frames(positions: ArrayLike, triangles: ArrayLike, point_ids: ArrayLike) -> NDArray[np.float64]:
    """Per-point orthonormal `[tangent, bitangent, normal]` frames from area normal and best tangent neighbor."""
    pos = np.asarray(positions, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, TRIANGLE)
    ids = np.asarray(point_ids, dtype=np.uint64).reshape(-1)
    if len(pos) == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    if len(tri) == 0:
        return np.broadcast_to(np.eye(3, dtype=np.float64), (len(pos), 3, 3)).copy()
    unique_ids, inv = np.unique(ids, return_inverse=True)
    count = len(unique_ids)

    normals = area_normals(pos, tri, inv, count)
    n = _normalize_or(normals, np.broadcast_to([0.0, 0.0, 1.0], normals.shape))
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]

    u = inv[tri]
    a_list = [u[:, 0], u[:, 1], u[:, 1], u[:, 2], u[:, 2], u[:, 0]]
    b_list = [u[:, 1], u[:, 0], u[:, 2], u[:, 1], u[:, 0], u[:, 2]]
    e01, e12, e20 = p1 - p0, p2 - p1, p0 - p2
    edges = np.concatenate([e01, -e01, e12, -e12, e20, -e20], axis=0)
    src = np.concatenate(a_list)
    dst = np.concatenate(b_list)
    edge_sq = np.einsum("ij,ij->i", edges, edges)
    n_src = n[src]
    proj_all = edges - n_src * np.einsum("ij,ij->i", edges, n_src)[:, None]
    proj_sq = np.einsum("ij,ij->i", proj_all, proj_all)
    valid = (src != dst) & (edge_sq > 0.0) & (proj_sq > _COLLINEAR_PROJ_SQ_EPS * edge_sq)
    projected = np.zeros((count, 3), dtype=np.float64)
    if valid.any():
        src_v, dst_v, proj_v = src[valid], dst[valid], proj_all[valid]
        sin_sq_v = np.round(proj_sq[valid] / edge_sq[valid], 9)
        order = np.lexsort((dst_v, -sin_sq_v, src_v))
        src_s = src_v[order]
        first = np.empty(len(src_s), dtype=bool)
        first[0] = True
        first[1:] = src_s[1:] != src_s[:-1]
        chosen = order[first]
        projected[src_v[chosen]] = proj_v[chosen]

    frames = _orthonormal_frame(projected, n)
    zero = np.linalg.norm(normals, axis=-1) == 0.0
    if zero.any():
        frames[zero] = np.eye(3, dtype=np.float64)
    return frames[inv]


def triangle_frame(corners: ArrayLike) -> NDArray[np.float64]:
    """Orthonormal `[tangent, bitangent, normal]` frame of one triangle from its three corner positions."""
    p = np.asarray(corners, dtype=np.float64).reshape(TRIANGLE, 3)
    edge = p[1] - p[0]
    normal = np.cross(edge, p[2] - p[0])
    n = _normalize_or(normal[None, :], np.array([[0.0, 0.0, 1.0]]))
    projected = edge - n[0] * float(np.dot(edge, n[0]))
    if float(np.dot(projected, projected)) <= _COLLINEAR_PROJ_SQ_EPS * float(np.dot(edge, edge)):
        projected = np.zeros(3, dtype=np.float64)
    return np.asarray(_orthonormal_frame(projected[None, :], n)[0], dtype=np.float64)


def point_anchors(
    triangles: ArrayLike, polygon_sizes: ArrayLike, face_ids: ArrayLike, num_points: int
) -> tuple[NDArray[np.uint64], NDArray[np.uint32], NDArray[np.float32]]:
    """First `(face_id, triangle_in_polygon, barycentric)` anchor for each point row, lowest tuple first."""
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, TRIANGLE)
    sizes = np.asarray(polygon_sizes, dtype=np.int64).reshape(-1)
    fids = np.asarray(face_ids, dtype=np.uint64).reshape(-1)
    out_faces = np.zeros(num_points, dtype=np.uint64)
    out_tris = np.zeros(num_points, dtype=np.uint32)
    out_bary = np.zeros((num_points, 3), dtype=np.float32)
    if len(tri) == 0 or num_points == 0:
        return out_faces, out_tris, out_bary

    counts = sizes - 2
    tri_face = np.repeat(fids, counts)
    tri_local = np.arange(len(tri), dtype=np.uint32) - np.repeat((np.cumsum(counts) - counts).astype(np.uint32), counts)
    rows = tri.reshape(-1)
    faces_rep = np.repeat(tri_face, TRIANGLE)
    local_rep = np.repeat(tri_local, TRIANGLE)
    corners = np.tile(np.arange(TRIANGLE, dtype=np.uint32), len(tri))

    order = np.lexsort((corners, local_rep, faces_rep, rows))
    rows_s = rows[order]
    first = np.empty(len(rows_s), dtype=bool)
    first[0] = True
    first[1:] = rows_s[1:] != rows_s[:-1]
    chosen = order[first]

    found = rows[chosen]
    out_faces[found] = faces_rep[chosen]
    out_tris[found] = local_rep[chosen]
    out_bary[found, corners[chosen]] = 1.0
    return out_faces, out_tris, out_bary
