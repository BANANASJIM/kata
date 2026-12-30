"""Pure-array polygon normal computation, welded Laplacian proxy smoothing, and normal blending."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_ANGLE_COS_EPS = 1e-12
_NORM_EPS = 1e-12
_POLE_DOT_LIMIT = 0.999
_ALT_AXIS_LIMIT = 0.9
_DET_EPS = 1e-10
_FALLBACK_NORMAL = (0.0, 0.0, 1.0)
_FALLBACK_FLOW = (0.0, 1.0)
_AXIS_X = np.array([1.0, 0.0, 0.0])
_AXIS_Y = np.array([0.0, 1.0, 0.0])
_VEC2_DIM = 2
_VEC3_DIM = 3
_VEC4_DIM = 4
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
    corner_cross = np.cross(e_next, e_prev)
    cross_mag = np.asarray(np.linalg.norm(corner_cross, axis=1), dtype=np.float64)
    angles = np.asarray(np.arctan2(cross_mag, np.einsum("ij,ij->i", e_next, e_prev)), dtype=np.float64)
    corner_face_normal = np.asarray(face_normal[face_of], dtype=np.float64)
    edge_scale = np.asarray(np.linalg.norm(e_next, axis=1) * np.linalg.norm(e_prev, axis=1), dtype=np.float64)
    reflex = np.einsum("ij,ij->i", corner_cross, corner_face_normal) < (-_NORM_EPS * edge_scale)
    angles = np.where(reflex, 2.0 * np.pi - angles, angles)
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


def welded_normal_field(
    positions: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
    inverse: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return unit normals and a mask distinguishing surface normals from the default axis."""
    data = polygon_corner_data(positions, corner_pts, sizes)
    unit, valid = smooth_group_normals(data.weighted, inverse[corner_pts], int(inverse.max(initial=-1)) + 1)
    unit[~valid] = _FALLBACK_NORMAL
    return unit[inverse], valid[inverse]


def unit_vertex_normals(positions: NDArray[Any], corner_pts: NDArray[Any], sizes: NDArray[Any]) -> NDArray[np.float64]:
    """Smooth across polygon corners of each point, keeping coincident split points independent."""
    return welded_unit_vertex_normals(
        np.asarray(positions, dtype=np.float64),
        np.asarray(corner_pts, dtype=np.intp),
        np.asarray(sizes, dtype=np.int64),
        np.arange(len(positions), dtype=np.intp),
    )


def welded_unit_vertex_normals(
    positions: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
    inverse: NDArray[np.intp],
    *,
    fallback: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute angle-weighted smooth unit normals per vertex, welded across equal-position groups."""
    out, valid = welded_normal_field(positions, corner_pts, sizes, inverse)
    if fallback is not None and not valid.all():
        rows = np.flatnonzero(~valid)
        replacement, ok = safe_normalize(fallback[rows])
        out[rows[ok]] = replacement[ok]
    return out


def sanitize_corner_normals(
    corner_normals: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    fallback_vertex_normals: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Normalize finite nonzero corner normals, replacing invalid entries with vertex fallback normals."""
    unit, valid = safe_normalize(corner_normals)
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
    unit_corners, valid = safe_normalize(corner_normals)
    sums = np.zeros((n_verts, _VEC3_DIM), dtype=np.float64)
    if bool(valid.any()):
        np.add.at(sums, corner_pts[valid], unit_corners[valid])
    unit, ok = safe_normalize(sums)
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
    unit, valid = safe_normalize(interp)
    missing = ~valid
    if bool(missing.any()):
        bad_verts = proxy_tris[tri_idx[missing]]
        p0 = proxy_positions[bad_verts[:, 0]]
        p1 = proxy_positions[bad_verts[:, 1]]
        p2 = proxy_positions[bad_verts[:, 2]]
        face_n = np.cross(p1 - p0, p2 - p0)
        fn_unit, fn_ok = safe_normalize(face_n)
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


def safe_normalize(vectors: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return unit vectors and a validity mask, leaving invalid rows at zero."""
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
    base_unit, base_ok = safe_normalize(base_act)
    base_unit[~base_ok] = target_act[~base_ok]
    mixed = (1.0 - w_act[:, None]) * base_unit + w_act[:, None] * target_act
    blended, valid = safe_normalize(mixed)
    if not bool(valid.all()):
        fallback_raw = np.where((w_act >= _HALF)[:, None], target_act, base_unit)
        fb_unit, fb_ok = safe_normalize(fallback_raw)
        fb_unit[~fb_ok] = _FALLBACK_NORMAL
        blended[~valid] = fb_unit[~valid]

    out[active] = blended.astype(np.float32)
    dots = np.clip(np.einsum("ij,ij->i", base_unit, blended), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    return out, n_active, float(angles_deg.mean()), float(angles_deg.max())


def smoothstep(edge0: float, edge1: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate C1 cubic smoothstep from 0 at `edge0` to 1 at `edge1`."""
    span = edge1 - edge0
    if span <= 0.0:
        return np.asarray((x > edge1).astype(np.float64), dtype=np.float64)
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float64)


def distance_attenuation(
    distances: NDArray[np.float64],
    max_distance_m: float,
    falloff_m: float,
) -> NDArray[np.float64]:
    """Compute `1 - smoothstep(max(0, max_distance_m - falloff_m), max_distance_m, distances)` in `[0, 1]`."""
    edge0 = max(0.0, max_distance_m - falloff_m)
    return np.asarray(1.0 - smoothstep(edge0, max_distance_m, distances), dtype=np.float64)


def radial_vertex_normals(
    positions: NDArray[np.float64],
    center: NDArray[np.float64],
    axes: NDArray[np.float64],
    fallback: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact ellipsoid outward unit normals `normalize((p - center) / axes**2)` and distances."""
    delta = positions - center[None, :]
    distances = np.asarray(np.linalg.norm(delta, axis=1), dtype=np.float64)
    unit, valid = safe_normalize(delta / (axes[None, :] ** 2))
    if not bool(valid.all()):
        fb_unit, fb_ok = safe_normalize(fallback[~valid])
        fb_unit[~fb_ok] = _FALLBACK_NORMAL
        unit[~valid] = fb_unit
    return unit, distances


def inner_wall_weights(
    geo_normals: NDArray[np.float64],
    proxy_normals: NDArray[np.float64],
    min_dot: float,
    min_dot_softness: float,
) -> NDArray[np.float64]:
    """Smooth inner-wall protection weight `smoothstep(min_dot, min_dot + min_dot_softness, dot(geo_n, proxy_n))`."""
    geo_unit, _ = safe_normalize(geo_normals)
    proxy_unit, _ = safe_normalize(proxy_normals)
    dots = np.asarray(np.einsum("ij,ij->i", geo_unit, proxy_unit), dtype=np.float64)
    if min_dot_softness <= 0.0:
        return np.asarray((dots >= min_dot).astype(np.float64), dtype=np.float64)
    return smoothstep(min_dot, min_dot + min_dot_softness, dots)


def crease_edge_corner_mask(
    data: CornerData,
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
    inverse: NDArray[np.intp],
    cos_thresh: float,
) -> NDArray[np.bool_]:
    """Return a boolean corner mask marking corners incident to any welded edge exceeding the crease angle."""
    n_corners = len(corner_pts)
    if n_corners == 0 or len(sizes) == 0:
        return np.zeros(n_corners, dtype=bool)
    valid_face = sizes >= _MIN_POLY_EDGES
    if not bool(valid_face.any()):
        return np.zeros(n_corners, dtype=bool)

    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    face_of = data.face_of
    local = np.arange(n_corners, dtype=np.int64) - starts[face_of]
    face_len = sizes[face_of]
    next_idx = starts[face_of] + (local + 1) % face_len
    prev_idx = starts[face_of] + (local - 1) % face_len

    g_cur = inverse[corner_pts]
    g_next = inverse[corner_pts[next_idx]]
    lo = np.minimum(g_cur, g_next).astype(np.uint64)
    hi = np.maximum(g_cur, g_next).astype(np.uint64)
    pairs = np.ascontiguousarray(np.stack([lo, hi], axis=1))
    edge_keys = pairs.view(_EDGE_PAIR).ravel()

    valid_edge = valid_face[face_of] & (g_cur != g_next) & data.valid
    valid_idx = np.flatnonzero(valid_edge)
    if len(valid_idx) == 0:
        return np.zeros(n_corners, dtype=bool)

    order = np.argsort(edge_keys[valid_idx], kind="mergesort")
    sorted_corners = valid_idx[order]
    sorted_keys = edge_keys[sorted_corners]
    change = np.empty(len(sorted_keys) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = sorted_keys[1:] != sorted_keys[:-1]
    bounds = np.flatnonzero(change)
    grp_starts = bounds[:-1]
    grp_counts = np.diff(bounds)

    threshold = cos_thresh - _ANGLE_COS_EPS
    edge_is_crease = np.zeros(n_corners, dtype=bool)
    for k in np.unique(grp_counts):
        valence = int(k)
        if valence < _MIN_POLY_EDGES:
            continue
        starts_k = grp_starts[grp_counts == valence]
        offsets = np.arange(valence, dtype=np.intp)
        idx_2d = sorted_corners[starts_k[:, None] + offsets[None, :]]
        n_2d = data.face_normal[idx_2d]
        dots = n_2d @ np.swapaxes(n_2d, 1, 2)
        creased_grp = np.any(dots < threshold, axis=(1, 2))
        if bool(creased_grp.any()):
            edge_is_crease[idx_2d[creased_grp]] = True

    return np.asarray(edge_is_crease | edge_is_crease[prev_idx], dtype=bool)


def uv_corner_basis(
    positions: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    sizes: NDArray[np.int64],
    uv: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-corner unit UV tangent basis `(e_u, e_v)` from polygon positions and UVs."""
    n_corners = len(corner_pts)
    if n_corners == 0 or len(sizes) == 0:
        empty = np.empty((0, _VEC3_DIM), dtype=np.float64)
        return empty, empty
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    face_of = np.repeat(np.arange(len(sizes), dtype=np.intp), sizes)
    local = np.arange(n_corners, dtype=np.int64) - starts[face_of]
    face_len = sizes[face_of]
    prev_idx = starts[face_of] + (local - 1) % face_len
    next_idx = starts[face_of] + (local + 1) % face_len

    dp1 = positions[corner_pts[next_idx]] - positions[corner_pts]
    dp2 = positions[corner_pts[prev_idx]] - positions[corner_pts]
    duv1 = uv[next_idx] - uv
    duv2 = uv[prev_idx] - uv

    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid = np.isfinite(det) & (np.abs(det) > _NORM_EPS)
    inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
    raw_u = (duv2[:, 1:2] * dp1 - duv1[:, 1:2] * dp2) * inv_det[:, None]
    raw_v = (-duv2[:, 0:1] * dp1 + duv1[:, 0:1] * dp2) * inv_det[:, None]
    e_u, _ = safe_normalize(raw_u)
    e_v, _ = safe_normalize(raw_v)
    return e_u, e_v


def analytic_meridian_tangent(
    normals: NDArray[np.float64],
    up_axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute unit meridian tangents orthogonal to `normals` from `up_axis`, with pole singularity handling."""
    if len(normals) == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float64)
    n_unit, n_ok = safe_normalize(normals)
    n_unit[~n_ok] = _FALLBACK_NORMAL
    up = np.asarray(up_axis, dtype=np.float64)
    up_norm = float(np.linalg.norm(up))
    up_unit = up / up_norm if up_norm > _NORM_EPS else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    alt_axis = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(up_unit[0])) < _ALT_AXIS_LIMIT
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    dots = np.einsum("ij,j->i", n_unit, up_unit)
    is_pole = np.abs(dots) > _POLE_DOT_LIMIT
    ref = np.where(is_pole[:, None], alt_axis[None, :], up_unit[None, :])
    proj = ref - n_unit * np.einsum("ij,ij->i", ref, n_unit)[:, None]
    unit, ok = safe_normalize(proj)
    if not bool(ok.all()):
        backup = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(alt_axis[2])) > _ALT_AXIS_LIMIT:
            backup = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        bad_n = n_unit[~ok]
        proj2 = backup[None, :] - bad_n * np.einsum("ij,j->i", bad_n, backup)[:, None]
        unit2, _ = safe_normalize(proj2)
        unit[~ok] = unit2
    return unit


def orthogonalize_tangents(
    tangents: NDArray[np.float64],
    normals: NDArray[np.float64],
    up_axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project 3D tangents orthogonally onto `normals` tangent planes with pole-safe meridian fallback."""
    if len(normals) == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float64)
    n_unit, n_ok = safe_normalize(normals)
    n_unit[~n_ok] = _FALLBACK_NORMAL
    proj = tangents - n_unit * np.einsum("ij,ij->i", tangents, n_unit)[:, None]
    unit, ok = safe_normalize(proj)
    if not bool(ok.all()):
        unit[~ok] = analytic_meridian_tangent(n_unit[~ok], up_axis)
    return unit


def unit_tangents(
    normals: NDArray[Any],
    width: int,
    basis: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> NDArray[np.float32]:
    """Unit tangents of `width` 3, or 4 with the handedness, square to `normals`.

    They run along U of the UV `basis` that `uv_corner_basis` gives, or along X without one.
    """
    given = np.asarray(normals, dtype=np.float64)
    along, across = basis or (np.broadcast_to(_AXIS_X, given.shape), np.zeros_like(given))
    tangents = orthogonalize_tangents(along, given, _AXIS_Y)
    if width == _VEC4_DIM:
        turned = np.einsum("ij,ij->i", np.cross(given, tangents), across) < 0.0
        tangents = np.column_stack([tangents, np.where(turned, -1.0, 1.0)])
    return tangents.astype(np.float32)


def tangent_pair(
    normals: NDArray[np.float64], directions: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orthonormal tangents aligned with the given directions on a unit normal field."""
    u = orthogonalize_tangents(directions, normals, np.array([1.0, 0.0, 0.0]))
    return u, np.cross(normals, u)


def world_tangent_to_uv_flow(
    tangents: NDArray[np.float64],
    e_u: NDArray[np.float64],
    e_v: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project 3D world-space unit tangents into 2D UV-space flow vectors for `tbn * flow`."""
    n = len(tangents)
    if n == 0:
        return np.empty((0, _VEC2_DIM), dtype=np.float64)
    g00 = np.einsum("ij,ij->i", e_u, e_u)
    g01 = np.einsum("ij,ij->i", e_u, e_v)
    g11 = np.einsum("ij,ij->i", e_v, e_v)
    rhs0 = np.einsum("ij,ij->i", tangents, e_u)
    rhs1 = np.einsum("ij,ij->i", tangents, e_v)
    det = g00 * g11 - g01 * g01
    good = np.isfinite(det) & (np.abs(det) > _DET_EPS)
    fu = np.where(good, (g11 * rhs0 - g01 * rhs1) / np.where(good, det, 1.0), rhs0)
    fv = np.where(good, (-g01 * rhs0 + g00 * rhs1) / np.where(good, det, 1.0), rhs1)
    raw = np.stack([fu, fv], axis=1)
    lengths = np.asarray(np.linalg.norm(raw, axis=1, keepdims=True), dtype=np.float64)
    valid = np.asarray(np.isfinite(lengths[:, 0]) & (lengths[:, 0] > _NORM_EPS), dtype=bool)
    out = np.divide(raw, lengths, out=np.broadcast_to(_FALLBACK_FLOW, (n, _VEC2_DIM)).copy(), where=valid[:, None])
    return np.asarray(out, dtype=np.float64)


def interpolate_proxy_corner_tangents(
    tri_tangents: NDArray[np.float64],
    tri_idx: NDArray[np.intp],
    bary: NDArray[np.float64],
    target_normals: NDArray[np.float64],
    up_axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Barycentrically interpolate proxy corner tangents with meridian tangent fallback when canceled."""
    interp = np.asarray(np.einsum("ni,nij->nj", bary, tri_tangents[tri_idx]), dtype=np.float64)
    unit, valid = safe_normalize(interp)
    if not bool(valid.all()):
        unit[~valid] = analytic_meridian_tangent(target_normals[~valid], up_axis)
    return unit


def blend_flow_2d(
    base: NDArray[np.float32] | None,
    target: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Blend 2D unit UV flow vectors, preserving zero-weight entries bit-for-bit (or `[0, 0]` when uninitialized)."""
    if len(target) == 0:
        return np.empty((0, _VEC2_DIM), dtype=np.float32)
    active = weights > 0.0
    if base is None:
        out = np.zeros((len(target), _VEC2_DIM), dtype=np.float32)
        if bool(active.any()):
            out[active] = target[active].astype(np.float32)
        return out
    out = np.asarray(base, dtype=np.float32).copy()
    if not bool(active.any()):
        return out
    w_act = weights[active]
    base_act = base[active].astype(np.float64)
    base_len = np.asarray(np.linalg.norm(base_act, axis=1, keepdims=True), dtype=np.float64)
    base_ok = np.asarray(np.isfinite(base_len[:, 0]) & (base_len[:, 0] > _NORM_EPS), dtype=bool)
    base_unit = np.divide(base_act, base_len, out=target[active].copy(), where=base_ok[:, None])
    mixed = (1.0 - w_act[:, None]) * base_unit + w_act[:, None] * target[active]
    mix_len = np.asarray(np.linalg.norm(mixed, axis=1, keepdims=True), dtype=np.float64)
    mix_ok = np.asarray(np.isfinite(mix_len[:, 0]) & (mix_len[:, 0] > _NORM_EPS), dtype=bool)
    fallback = np.where((w_act >= _HALF)[:, None], target[active], base_unit)
    unit = np.divide(mixed, mix_len, out=fallback, where=mix_ok[:, None])
    out[active] = unit.astype(np.float32)
    return out


def blend_tangents_4d(
    base: NDArray[np.float32] | None,
    target_xyz: NDArray[np.float64],
    shading_normals: NDArray[np.float64],
    up_axis: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Blend 3D tangents projected onto `shading_normals` and emit `(N, 4)` float32 tangents."""
    n = len(target_xyz)
    if n == 0:
        return np.empty((0, _VEC4_DIM), dtype=np.float32)
    active = weights > 0.0
    if base is None:
        out = np.zeros((n, _VEC4_DIM), dtype=np.float32)
        out[:, 3] = 1.0
        if bool(active.any()):
            out[active, :3] = target_xyz[active].astype(np.float32)
        return out
    base_f32 = np.asarray(base, dtype=np.float32)
    if base_f32.shape[1] == _VEC4_DIM:
        out = base_f32.copy()
        base_xyz = base_f32[:, :3]
    else:
        w_sign = np.ones((n, 1), dtype=np.float32)
        out = np.concatenate([base_f32[:, :3], w_sign], axis=1)
        base_xyz = base_f32[:, :3]
    if not bool(active.any()):
        return out
    w_act = weights[active]
    base_unit, base_ok = safe_normalize(base_xyz[active].astype(np.float64))
    base_unit[~base_ok] = target_xyz[active][~base_ok]
    mixed = (1.0 - w_act[:, None]) * base_unit + w_act[:, None] * target_xyz[active]
    orth = orthogonalize_tangents(mixed, shading_normals[active], up_axis)
    out[active, :3] = orth.astype(np.float32)
    return out
