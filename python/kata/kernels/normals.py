"""Pure-array polygon normal computation, welded Laplacian proxy smoothing, and normal blending."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_ANGLE_COS_EPS = 1e-12
_NORM_EPS = 1e-12
_FALLBACK_NORMAL = (0.0, 0.0, 1.0)
_VEC3_DIM = 3
_MIN_POLY_EDGES = 2
_LAPLACIAN_RELAX = 0.5
_HALF = 0.5
_EDGE_PAIR = np.dtype([("a", np.uint64), ("b", np.uint64)])


@dataclass(frozen=True, slots=True)
class CornerData:
    """Per-corner face ownership, Newell face normals, validity mask, and angle-weighted normals."""

    face_of: NDArray[np.intp]
    face_normal: NDArray[np.float64]
    valid: NDArray[np.bool_]
    weighted: NDArray[np.float64]


def position_groups(positions: Any) -> NDArray[np.intp]:
    """Map vertices with bit-identical float32 positions (canonicalizing -0.0) to shared group indices."""
    canonical = np.ascontiguousarray(positions + np.float32(0.0))
    _, inverse = np.unique(canonical.view(np.uint32).reshape(-1, _VEC3_DIM), axis=0, return_inverse=True)
    return np.asarray(inverse, dtype=np.intp)


def polygon_corner_data(
    positions: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
) -> CornerData:
    """Compute Newell polygon normals and corner-angle-weighted normal contributions."""
    n_corners = len(corner_pts)
    n_faces = len(sizes)
    if n_corners == 0 or n_faces == 0:
        return CornerData(
            face_of=np.empty(0, dtype=np.intp),
            face_normal=np.empty((0, _VEC3_DIM), dtype=np.float64),
            valid=np.empty(0, dtype=bool),
            weighted=np.empty((0, _VEC3_DIM), dtype=np.float64),
        )
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    face_of = np.repeat(np.arange(n_faces, dtype=np.intp), sizes)
    local = np.arange(n_corners, dtype=np.int64) - starts[face_of]
    face_len = sizes[face_of]
    prev_idx = starts[face_of] + (local - 1) % face_len
    next_idx = starts[face_of] + (local + 1) % face_len

    p_cur = positions[corner_pts]
    p_prev = positions[corner_pts[prev_idx]]
    p_next = positions[corner_pts[next_idx]]
    p_first = positions[corner_pts[starts[face_of]]]

    # Newell polygon normal: sum of (p_i - p_0) x (p_{i+1} - p_0) across all corners of each face.
    face_cross = np.zeros((n_faces, _VEC3_DIM), dtype=np.float64)
    np.add.at(face_cross, face_of, np.cross(p_cur - p_first, p_next - p_first))
    face_norm = np.asarray(np.linalg.norm(face_cross, axis=1, keepdims=True), dtype=np.float64)
    valid_face = np.asarray(np.isfinite(face_norm[:, 0]) & (face_norm[:, 0] > 0.0), dtype=bool)
    face_normal = np.asarray(
        np.divide(face_cross, face_norm, out=np.zeros_like(face_cross), where=valid_face[:, None]),
        dtype=np.float64,
    )

    e_next = p_next - p_cur
    e_prev = p_prev - p_cur
    cross_mag = np.asarray(np.linalg.norm(np.cross(e_next, e_prev), axis=1), dtype=np.float64)
    angles = np.asarray(np.arctan2(cross_mag, np.einsum("ij,ij->i", e_next, e_prev)), dtype=np.float64)
    corner_face_normal = np.asarray(face_normal[face_of], dtype=np.float64)
    valid_corner = np.asarray(valid_face[face_of], dtype=bool)
    weighted = np.asarray(
        np.where((valid_corner & np.isfinite(angles))[:, None], corner_face_normal * angles[:, None], 0.0),
        dtype=np.float64,
    )
    return CornerData(face_of=face_of, face_normal=corner_face_normal, valid=valid_corner, weighted=weighted)


def smooth_group_normals(
    weighted: NDArray[np.float64],
    groups: NDArray[np.intp],
    n_groups: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Sum angle-weighted corner normals per group and normalize valid groups to unit length."""
    sums = np.zeros((n_groups, _VEC3_DIM), dtype=np.float64)
    if len(weighted) > 0:
        np.add.at(sums, groups, weighted)
    lengths = np.asarray(np.linalg.norm(sums, axis=1, keepdims=True), dtype=np.float64)
    valid = np.asarray(lengths[:, 0] > 0.0, dtype=bool)
    unit = np.asarray(np.divide(sums, lengths, out=np.zeros_like(sums), where=valid[:, None]), dtype=np.float64)
    return unit, valid


def finalize_corner_normals(accum: NDArray[np.float64], data: CornerData) -> NDArray[np.float32]:
    """Normalize accumulated corner normals with face-normal and unit-Z fallbacks."""
    lengths = np.asarray(np.linalg.norm(accum, axis=1, keepdims=True), dtype=np.float64)
    valid = np.asarray(lengths[:, 0] > 0.0, dtype=bool)
    unit = np.asarray(np.divide(accum, lengths, out=np.zeros_like(accum), where=valid[:, None]), dtype=np.float64)
    missing = ~valid
    if bool(missing.any()):
        use_face = missing & data.valid
        unit[use_face] = data.face_normal[use_face]
        unit[missing & ~data.valid] = _FALLBACK_NORMAL
    return np.asarray(unit, dtype=np.float32)


def crease_corner_normals(
    data: CornerData,
    groups: NDArray[np.intp],
    cos_thresh: float,
) -> NDArray[np.float32]:
    """Accumulate incident face normals per group within the crease cosine threshold."""
    order = np.argsort(groups, kind="mergesort")
    sorted_groups = groups[order]
    change = np.empty(len(sorted_groups) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = sorted_groups[1:] != sorted_groups[:-1]
    bounds = np.flatnonzero(change)
    starts = bounds[:-1]
    counts = np.diff(bounds)

    accum = np.zeros((len(groups), _VEC3_DIM), dtype=np.float64)
    threshold = cos_thresh - _ANGLE_COS_EPS
    for valence in np.unique(counts):
        k = int(valence)
        group_starts = starts[counts == k]
        if k == 1:
            idx = order[group_starts]
            accum[idx] = data.face_normal[idx]
            continue
        offsets = np.arange(k, dtype=np.intp)
        idx_2d = order[group_starts[:, None] + offsets[None, :]]
        n_2d = data.face_normal[idx_2d]
        w_2d = data.weighted[idx_2d]
        f_2d = data.face_of[idx_2d]
        v_2d = data.valid[idx_2d]
        dots = n_2d @ np.swapaxes(n_2d, 1, 2)
        keep = ((dots >= threshold) & v_2d[:, :, None] & v_2d[:, None, :]) | (f_2d[:, :, None] == f_2d[:, None, :])
        accum[idx_2d] = keep.astype(np.float64) @ w_2d
    return finalize_corner_normals(accum, data)


def _welded_polygon_edges(
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
    inverse: NDArray[np.intp],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    valid = sizes >= _MIN_POLY_EDGES
    if len(corner_pts) == 0 or not bool(valid.any()):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    ends = starts + sizes
    nxt = np.arange(len(corner_pts), dtype=np.int64) + 1
    nxt[ends[valid] - 1] = starts[valid]
    if bool(valid.all()):
        u_raw = inverse[corner_pts]
        v_raw = inverse[corner_pts[nxt]]
    else:
        keep = np.repeat(valid, sizes)
        u_raw = inverse[corner_pts[keep]]
        v_raw = inverse[corner_pts[nxt[keep]]]
    non_self = u_raw != v_raw
    u_raw = u_raw[non_self]
    v_raw = v_raw[non_self]
    if len(u_raw) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    lo = np.minimum(u_raw, v_raw)
    hi = np.maximum(u_raw, v_raw)
    pairs = np.ascontiguousarray(np.stack([lo.astype(np.uint64), hi.astype(np.uint64)], axis=1))
    keys = pairs.view(_EDGE_PAIR).ravel()
    _, unique_idx = np.unique(keys, return_index=True)
    return np.asarray(lo[unique_idx], dtype=np.intp), np.asarray(hi[unique_idx], dtype=np.intp)


def laplacian_smooth_groups(
    positions: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
    inverse: NDArray[np.intp],
    iterations: int,
) -> NDArray[np.float64]:
    """Run uniform polygon 1-ring Jacobi relaxation on welded position groups."""
    if len(inverse) == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float64)
    n_groups = int(inverse.max()) + 1
    group_pos = np.zeros((n_groups, _VEC3_DIM), dtype=np.float64)
    group_pos[inverse] = positions
    if iterations == 0:
        return np.asarray(group_pos[inverse], dtype=np.float64)
    u, v = _welded_polygon_edges(corner_pts, sizes, inverse)
    if len(u) == 0:
        return np.asarray(group_pos[inverse], dtype=np.float64)
    src = np.concatenate([v, u])
    dst = np.concatenate([u, v])
    deg = np.bincount(dst, minlength=n_groups)
    has_nb = deg > 0
    inv_deg = np.zeros(n_groups, dtype=np.float64)
    inv_deg[has_nb] = 1.0 / deg[has_nb]
    for _ in range(iterations):
        nb_sum = np.zeros_like(group_pos)
        np.add.at(nb_sum, dst, group_pos[src])
        group_pos[has_nb] = (1.0 - _LAPLACIAN_RELAX) * group_pos[has_nb] + _LAPLACIAN_RELAX * (
            nb_sum[has_nb] * inv_deg[has_nb, None]
        )
    return np.asarray(group_pos[inverse], dtype=np.float64)


def welded_unit_vertex_normals(
    positions: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
    inverse: NDArray[np.intp],
    *,
    fallback: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute angle-weighted smooth unit normals per vertex, welded across equal-position groups."""
    if len(inverse) == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float64)
    n_groups = int(inverse.max()) + 1
    data = polygon_corner_data(positions, corner_pts, sizes)
    unit, valid = smooth_group_normals(data.weighted, inverse[corner_pts], n_groups)
    out = np.asarray(unit[inverse], dtype=np.float64)
    missing = ~valid[inverse]
    if bool(missing.any()):
        if fallback is not None:
            fb_len = np.asarray(np.linalg.norm(fallback[missing], axis=1, keepdims=True), dtype=np.float64)
            fb_ok = fb_len[:, 0] > _NORM_EPS
            fb_default = np.broadcast_to(
                np.asarray(_FALLBACK_NORMAL, dtype=np.float64),
                (int(missing.sum()), _VEC3_DIM),
            ).copy()
            fb_unit = np.divide(fallback[missing], fb_len, out=fb_default, where=fb_ok[:, None])
            out[missing] = fb_unit
        else:
            out[missing] = _FALLBACK_NORMAL
    return out


def sanitize_corner_normals(
    corner_normals: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    fallback_vertex_normals: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Normalize finite nonzero corner normals, replacing invalid entries with vertex fallback normals."""
    unit, valid = _safe_normalize(corner_normals)
    if not bool(valid.all()):
        unit[~valid] = fallback_vertex_normals[corner_pts[~valid]]
    return unit


def authored_vertex_normals(
    corner_normals: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    n_verts: int,
    fallback: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Average valid authored corner normals per vertex, falling back to `fallback` where none are valid."""
    unit_corners, valid = _safe_normalize(corner_normals)
    sums = np.zeros((n_verts, _VEC3_DIM), dtype=np.float64)
    if bool(valid.any()):
        np.add.at(sums, corner_pts[valid], unit_corners[valid])
    unit, ok = _safe_normalize(sums)
    if not bool(ok.all()):
        unit[~ok] = fallback[~ok]
    return unit


def interpolate_proxy_corner_normals(
    proxy_positions: NDArray[np.float64],
    proxy_tris: NDArray[np.uint32],
    tri_normals: NDArray[np.float64],
    tri_idx: NDArray[np.intp],
    bary: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Barycentrically interpolate per-triangle-corner proxy normals with safe triangle-normal fallback."""
    interp = np.asarray(np.einsum("ni,nij->nj", bary, tri_normals[tri_idx]), dtype=np.float64)
    unit, valid = _safe_normalize(interp)
    missing = ~valid
    if bool(missing.any()):
        bad_verts = proxy_tris[tri_idx[missing]]
        p0 = proxy_positions[bad_verts[:, 0]]
        p1 = proxy_positions[bad_verts[:, 1]]
        p2 = proxy_positions[bad_verts[:, 2]]
        face_n = np.cross(p1 - p0, p2 - p0)
        fn_unit, fn_ok = _safe_normalize(face_n)
        fn_unit[~fn_ok] = _FALLBACK_NORMAL
        unit[missing] = fn_unit
    return unit


def interpolate_proxy_normals(
    proxy_positions: NDArray[np.float64],
    proxy_tris: NDArray[np.uint32],
    proxy_vertex_normals: NDArray[np.float64],
    tri_idx: NDArray[np.intp],
    bary: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Barycentrically interpolate proxy smooth vertex normals with safe triangle-normal fallback."""
    return interpolate_proxy_corner_normals(
        proxy_positions, proxy_tris, proxy_vertex_normals[proxy_tris], tri_idx, bary
    )


def _safe_normalize(vectors: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    lengths = np.asarray(np.linalg.norm(vectors, axis=1, keepdims=True), dtype=np.float64)
    valid = np.asarray(np.isfinite(lengths[:, 0]) & (lengths[:, 0] > _NORM_EPS), dtype=bool)
    unit = np.asarray(np.divide(vectors, lengths, out=np.zeros_like(vectors), where=valid[:, None]), dtype=np.float64)
    return unit, valid


def blend_normals(
    base: NDArray[np.float32],
    target: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.float32], int, float, float]:
    """Blend unit normals `(1 - w) * base + w * target`, preserving `w == 0` rows bit-for-bit."""
    out = np.asarray(base, dtype=np.float32).copy()
    active = weights > 0.0
    n_active = int(active.sum())
    if n_active == 0:
        return out, 0, 0.0, 0.0

    w_act = weights[active]
    base_act = base[active].astype(np.float64)
    target_act = target[active]
    base_unit, base_ok = _safe_normalize(base_act)
    base_unit[~base_ok] = target_act[~base_ok]
    mixed = (1.0 - w_act[:, None]) * base_unit + w_act[:, None] * target_act
    blended, valid = _safe_normalize(mixed)
    if not bool(valid.all()):
        fallback_raw = np.where((w_act >= _HALF)[:, None], target_act, base_unit)
        fb_unit, fb_ok = _safe_normalize(fallback_raw)
        fb_unit[~fb_ok] = _FALLBACK_NORMAL
        blended[~valid] = fb_unit[~valid]

    out[active] = blended.astype(np.float32)
    dots = np.clip(np.einsum("ij,ij->i", base_unit, blended), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    return out, n_active, float(angles_deg.mean()), float(angles_deg.max())
