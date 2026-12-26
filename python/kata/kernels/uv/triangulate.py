"""Corner indices for UV polygon coverage, inspection and packing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_TRIANGLE_SIZE = 3
_QUAD_SIZE = 4
_EAR_CLIP_EPS = 1e-12


def fan_triangles(sizes: NDArray[Any]) -> NDArray[np.uint32]:
    sizes_i64 = sizes.astype(np.int64)
    if bool(np.all(sizes_i64 == _TRIANGLE_SIZE)):
        return np.arange(int(sizes_i64.sum()), dtype=np.uint32).reshape(-1, _TRIANGLE_SIZE)
    counts = sizes_i64 - 2
    starts = np.cumsum(sizes_i64) - sizes_i64
    first = np.repeat(starts, counts)
    step = np.arange(len(first), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.stack([first, first + step + 1, first + step + 2], axis=1).astype(np.uint32)


def _cross_2d(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_in_tri_2d(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    orient: float,
) -> bool:
    return (
        orient * _cross_2d(a, b, p) >= -_EAR_CLIP_EPS
        and orient * _cross_2d(b, c, p) >= -_EAR_CLIP_EPS
        and orient * _cross_2d(c, a, p) >= -_EAR_CLIP_EPS
    )


def _points_coincident_2d(p: tuple[float, float], q: tuple[float, float]) -> bool:
    return abs(p[0] - q[0]) <= _EAR_CLIP_EPS and abs(p[1] - q[1]) <= _EAR_CLIP_EPS


def _is_valid_ear(
    poly: list[int],
    idx: int,
    pts: list[tuple[float, float]],
    orient: float,
) -> bool:
    n_rem = len(poly)
    prev_i, curr_i, next_i = poly[(idx - 1) % n_rem], poly[idx], poly[(idx + 1) % n_rem]
    a, b, c = pts[prev_i], pts[curr_i], pts[next_i]
    if orient * _cross_2d(a, b, c) <= _EAR_CLIP_EPS:
        return False
    for other in poly:
        if other in (prev_i, curr_i, next_i):
            continue
        p = pts[other]
        if _points_coincident_2d(p, a) or _points_coincident_2d(p, b) or _points_coincident_2d(p, c):
            continue
        if _point_in_tri_2d(p, a, b, c, orient):
            return False
    return True


def _ear_clip_polygon_uv(
    uvs: NDArray[np.float32] | NDArray[np.float64], start: int, size: int
) -> list[tuple[int, int, int]]:
    pts = [(float(uvs[start + k, 0]), float(uvs[start + k, 1])) for k in range(size)]
    area2 = sum(pts[k][0] * pts[(k + 1) % size][1] - pts[(k + 1) % size][0] * pts[k][1] for k in range(size))
    orient = 1.0 if area2 >= 0.0 else -1.0
    if all(orient * _cross_2d(pts[k], pts[(k + 1) % size], pts[(k + 2) % size]) >= -_EAR_CLIP_EPS for k in range(size)):
        return [(start, start + k, start + k + 1) for k in range(1, size - 1)]

    poly = list(range(size))
    tris: list[tuple[int, int, int]] = []
    while len(poly) > _TRIANGLE_SIZE:
        n_rem = len(poly)
        clip_idx = next((i for i in range(n_rem) if _is_valid_ear(poly, i, pts, orient)), None)
        if clip_idx is None:
            clip_idx = max(
                range(n_rem),
                key=lambda i: orient * _cross_2d(pts[poly[(i - 1) % n_rem]], pts[poly[i]], pts[poly[(i + 1) % n_rem]]),
            )
        tris.append(
            (
                start + poly[(clip_idx - 1) % n_rem],
                start + poly[clip_idx],
                start + poly[(clip_idx + 1) % n_rem],
            )
        )
        poly.pop(clip_idx)
    if len(poly) == _TRIANGLE_SIZE:
        tris.append((start + poly[0], start + poly[1], start + poly[2]))
    return tris


def _quads_all_convex_uv(uvs: NDArray[np.float32] | NDArray[np.float64], quad_starts: NDArray[np.int64]) -> bool:
    q0 = uvs[quad_starts].astype(np.float64)
    q1 = uvs[quad_starts + 1].astype(np.float64)
    q2 = uvs[quad_starts + 2].astype(np.float64)
    q3 = uvs[quad_starts + 3].astype(np.float64)
    c0 = (q1[:, 0] - q0[:, 0]) * (q2[:, 1] - q0[:, 1]) - (q1[:, 1] - q0[:, 1]) * (q2[:, 0] - q0[:, 0])
    c1 = (q2[:, 0] - q1[:, 0]) * (q3[:, 1] - q1[:, 1]) - (q2[:, 1] - q1[:, 1]) * (q3[:, 0] - q1[:, 0])
    c2 = (q3[:, 0] - q2[:, 0]) * (q0[:, 1] - q2[:, 1]) - (q3[:, 1] - q2[:, 1]) * (q0[:, 0] - q2[:, 0])
    c3 = (q0[:, 0] - q3[:, 0]) * (q1[:, 1] - q3[:, 1]) - (q0[:, 1] - q3[:, 1]) * (q1[:, 0] - q3[:, 0])
    all_pos = (c0 >= -_EAR_CLIP_EPS) & (c1 >= -_EAR_CLIP_EPS) & (c2 >= -_EAR_CLIP_EPS) & (c3 >= -_EAR_CLIP_EPS)
    all_neg = (c0 <= _EAR_CLIP_EPS) & (c1 <= _EAR_CLIP_EPS) & (c2 <= _EAR_CLIP_EPS) & (c3 <= _EAR_CLIP_EPS)
    return bool(np.all(all_pos | all_neg))


def uv_corner_triangles(
    uvs: NDArray[np.float32] | NDArray[np.float64],
    sizes: NDArray[Any],
    face_mask: NDArray[np.bool_] | None,
) -> NDArray[np.uint32]:
    sizes_i64 = sizes.astype(np.int64)
    starts = np.cumsum(sizes_i64) - sizes_i64
    face_indices = np.arange(len(sizes_i64)) if face_mask is None else np.flatnonzero(face_mask)
    if len(face_indices) == 0:
        return np.empty((0, _TRIANGLE_SIZE), dtype=np.uint32)
    sel_sizes = sizes_i64[face_indices]
    sel_starts = starts[face_indices]
    if bool(np.all(sel_sizes == _TRIANGLE_SIZE)):
        return np.stack([sel_starts, sel_starts + 1, sel_starts + 2], axis=1).astype(np.uint32)
    if bool(np.all(sel_sizes == _QUAD_SIZE)) and _quads_all_convex_uv(uvs, sel_starts):
        t0 = np.stack([sel_starts, sel_starts + 1, sel_starts + 2], axis=1)
        t1 = np.stack([sel_starts, sel_starts + 2, sel_starts + 3], axis=1)
        return np.stack([t0, t1], axis=1).reshape(-1, _TRIANGLE_SIZE).astype(np.uint32)

    tris: list[tuple[int, int, int]] = []
    for start_raw, size_raw in zip(sel_starts.tolist(), sel_sizes.tolist(), strict=True):
        if size_raw == _TRIANGLE_SIZE:
            tris.append((start_raw, start_raw + 1, start_raw + 2))
        elif size_raw > _TRIANGLE_SIZE:
            tris.extend(_ear_clip_polygon_uv(uvs, start_raw, size_raw))
    return np.asarray(tris, dtype=np.uint32).reshape(-1, _TRIANGLE_SIZE)
