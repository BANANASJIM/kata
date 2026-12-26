"""Exact continuous inter-island UV gap distance and 3D front-facing seam exposure metrics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native, symmetry
from kata.kernels.uv.islands import (
    AREA_EPS,
    IslandData,
    continuous_uv_edge,
    edge_incidences,
    extract_uv_islands,
    face_starts,
    manifold_link,
    tri_signed_areas_2d,
)
from kata.kernels.uv.triangulate import fan_triangles, uv_corner_triangles

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import ArrayLike, NDArray

_NORM_EPS = 1e-12
_SEG_CHUNK = 512
_HERO_EXPOSURE_THRESHOLD = 0.35
_MANIFOLD_PAIR = 2
_UV_DIM = 2
_VEC3_DIM = 3
_TILE_UPPER_EPS = 1e-9


def _island_boundary_segments(island: IslandData) -> NDArray[np.float64]:
    """Return `(E, 2, 2)` boundary UV segments of `island`."""
    directed: set[tuple[int, int]] = set()
    for poly in island.polygons:
        sz = len(poly)
        for k in range(sz):
            directed.add((poly[k], poly[(k + 1) % sz]))
    segs = [(island.uvs[a], island.uvs[b]) for a, b in directed if (b, a) not in directed]
    if not segs:
        return np.empty((0, _UV_DIM, _UV_DIM), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def _aabb_distance(
    lo_a: NDArray[np.float64],
    hi_a: NDArray[np.float64],
    lo_b: NDArray[np.float64],
    hi_b: NDArray[np.float64],
) -> float:
    dx = max(float(lo_a[0] - hi_b[0]), float(lo_b[0] - hi_a[0]), 0.0)
    dy = max(float(lo_a[1] - hi_b[1]), float(lo_b[1] - hi_a[1]), 0.0)
    return math.hypot(dx, dy)


def _point_in_island_tris(point: NDArray[np.float64], island: IslandData) -> bool:
    if len(island.triangles) == 0:
        return False
    a = island.uvs[island.triangles[:, 0]]
    b = island.uvs[island.triangles[:, 1]]
    c = island.uvs[island.triangles[:, 2]]
    p = point[None, :]
    c0 = (b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0])
    c1 = (c[:, 0] - b[:, 0]) * (p[:, 1] - b[:, 1]) - (c[:, 1] - b[:, 1]) * (p[:, 0] - b[:, 0])
    c2 = (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1]) - (a[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0])
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    valid = np.abs(area) > AREA_EPS
    if not bool(valid.any()):
        return False
    eps = 1e-10
    pos = (c0 >= -eps) & (c1 >= -eps) & (c2 >= -eps)
    neg = (c0 <= eps) & (c1 <= eps) & (c2 <= eps)
    return bool(np.any(valid & (pos | neg)))


def _point_to_segments_min_sq(pts: NDArray[np.float64], segs: NDArray[np.float64]) -> float:
    """Minimum squared Euclidean distance from points `(P, 2)` to segments `(S, 2, 2)`."""
    a = segs[:, 0, :]
    ab = segs[:, 1, :] - a
    ab_sq = np.einsum("ij,ij->i", ab, ab)
    best = float("inf")
    for start in range(0, len(pts), _SEG_CHUNK):
        p = pts[start : start + _SEG_CHUNK]
        ap = p[:, None, :] - a[None, :, :]
        dot = np.einsum("ijk,jk->ij", ap, ab)
        t = np.divide(dot, ab_sq[None, :], out=np.zeros_like(dot), where=ab_sq[None, :] > _NORM_EPS)
        t = np.clip(t, 0.0, 1.0)
        closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        diff = p[:, None, :] - closest
        d2 = float(np.einsum("ijk,ijk->ij", diff, diff).min())
        best = min(best, d2)
    return best


def _segments_intersect(segs_a: NDArray[np.float64], segs_b: NDArray[np.float64]) -> bool:
    """Check whether any segment in `segs_a` intersects any segment in `segs_b`."""
    p = segs_a[:, 0, :]
    r = segs_a[:, 1, :] - p
    q = segs_b[:, 0, :]
    s = segs_b[:, 1, :] - q
    a_lo = np.minimum(segs_a[:, 0, :], segs_a[:, 1, :])
    a_hi = np.maximum(segs_a[:, 0, :], segs_a[:, 1, :])
    b_lo = np.minimum(segs_b[:, 0, :], segs_b[:, 1, :])
    b_hi = np.maximum(segs_b[:, 0, :], segs_b[:, 1, :])

    eps = 1e-10
    for start in range(0, len(segs_a), _SEG_CHUNK):
        sl = slice(start, start + _SEG_CHUNK)
        box_hit = (
            (a_lo[sl, None, 0] <= b_hi[None, :, 0] + eps)
            & (a_hi[sl, None, 0] >= b_lo[None, :, 0] - eps)
            & (a_lo[sl, None, 1] <= b_hi[None, :, 1] + eps)
            & (a_hi[sl, None, 1] >= b_lo[None, :, 1] - eps)
        )
        if not bool(box_hit.any()):
            continue
        p_s, r_s = p[sl], r[sl]
        rxs = r_s[:, None, 0] * s[None, :, 1] - r_s[:, None, 1] * s[None, :, 0]
        qp = q[None, :, :] - p_s[:, None, :]
        qpxr = qp[:, :, 0] * r_s[:, None, 1] - qp[:, :, 1] * r_s[:, None, 0]
        qpxs = qp[:, :, 0] * s[None, :, 1] - qp[:, :, 1] * s[None, :, 0]
        non_par = box_hit & (np.abs(rxs) > _NORM_EPS)
        if bool(non_par.any()):
            t = np.divide(qpxs, rxs, out=np.full_like(rxs, -1.0), where=non_par)
            u = np.divide(qpxr, rxs, out=np.full_like(rxs, -1.0), where=non_par)
            if bool(np.any(non_par & (t >= -eps) & (t <= 1.0 + eps) & (u >= -eps) & (u <= 1.0 + eps))):
                return True
        collinear = box_hit & (np.abs(rxs) <= _NORM_EPS) & (np.abs(qpxr) <= eps)
        if bool(collinear.any()):
            return True
    return False


def _filter_segments_by_box(
    segs: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    pad: float,
) -> NDArray[np.float64]:
    s_lo = np.minimum(segs[:, 0, :], segs[:, 1, :])
    s_hi = np.maximum(segs[:, 0, :], segs[:, 1, :])
    keep = (
        (s_hi[:, 0] >= lo[0] - pad)
        & (s_lo[:, 0] <= hi[0] + pad)
        & (s_hi[:, 1] >= lo[1] - pad)
        & (s_lo[:, 1] <= hi[1] + pad)
    )
    return np.asarray(segs[keep], dtype=np.float64)


def island_pair_distance(
    isl_a: IslandData,
    segs_a: NDArray[np.float64],
    isl_b: IslandData,
    segs_b: NDArray[np.float64],
    upper_bound: float,
) -> tuple[float, bool]:
    """Return `(min_distance, overlaps)` between two UV islands, pruning against `upper_bound`."""
    if len(segs_a) == 0 or len(segs_b) == 0:
        return upper_bound, False
    lo_a, hi_a = isl_a.uvs.min(axis=0), isl_a.uvs.max(axis=0)
    lo_b, hi_b = isl_b.uvs.min(axis=0), isl_b.uvs.max(axis=0)
    box_d = _aabb_distance(lo_a, hi_a, lo_b, hi_b)
    if box_d >= upper_bound:
        return upper_bound, False

    if box_d == 0.0:
        if _segments_intersect(segs_a, segs_b):
            return 0.0, True
        if _point_in_island_tris(isl_a.uvs[0], isl_b) or _point_in_island_tris(isl_b.uvs[0], isl_a):
            return 0.0, True

    pad = upper_bound if math.isfinite(upper_bound) else float("inf")
    cand_a = _filter_segments_by_box(segs_a, lo_b, hi_b, pad) if math.isfinite(pad) else segs_a
    cand_b = _filter_segments_by_box(segs_b, lo_a, hi_a, pad) if math.isfinite(pad) else segs_b
    if len(cand_a) == 0 or len(cand_b) == 0:
        return upper_bound, False

    pts_a = np.unique(cand_a.reshape(-1, _UV_DIM), axis=0)
    pts_b = np.unique(cand_b.reshape(-1, _UV_DIM), axis=0)
    d2 = min(_point_to_segments_min_sq(pts_a, cand_b), _point_to_segments_min_sq(pts_b, cand_a))
    return math.sqrt(max(d2, 0.0)), False


def _island_tiles(isl: IslandData) -> set[tuple[int, int]]:
    if len(isl.uvs) == 0:
        return set()
    lo = isl.uvs.min(axis=0)
    hi = isl.uvs.max(axis=0)
    u0 = math.floor(float(lo[0]))
    u1 = max(u0, math.floor(float(hi[0]) - _TILE_UPPER_EPS))
    v0 = math.floor(float(lo[1]))
    v1 = max(v0, math.floor(float(hi[1]) - _TILE_UPPER_EPS))
    return {(tu, tv) for tu in range(u0, u1 + 1) for tv in range(v0, v1 + 1)}


def _candidate_island_pairs(
    islands: Sequence[IslandData],
    *,
    same_tile_only: bool,
    ignored_pairs: set[tuple[int, int]] | None,
) -> list[tuple[float, int, int]]:
    tiles = [_island_tiles(isl) for isl in islands] if same_tile_only else []
    boxes = [(isl.uvs.min(axis=0), isl.uvs.max(axis=0)) for isl in islands]
    skip = ignored_pairs or set()
    pairs: list[tuple[float, int, int]] = []
    for i in range(len(islands)):
        for j in range(i + 1, len(islands)):
            if (i, j) in skip or (same_tile_only and not (tiles[i] & tiles[j])):
                continue
            pairs.append((_aabb_distance(boxes[i][0], boxes[i][1], boxes[j][0], boxes[j][1]), i, j))
    pairs.sort(key=lambda item: item[0])
    return pairs


def islands_min_gap_and_overlaps(
    islands: Sequence[IslandData],
    *,
    same_tile_only: bool = True,
    ignored_pairs: set[tuple[int, int]] | None = None,
) -> tuple[float | None, int]:
    """Compute `(min_gap_uv, overlapping_pair_count)` across UV islands."""
    if len(islands) < _MANIFOLD_PAIR:
        return None, 0
    pairs = _candidate_island_pairs(islands, same_tile_only=same_tile_only, ignored_pairs=ignored_pairs)
    if not pairs:
        return None, 0

    segs = [_island_boundary_segments(isl) for isl in islands]
    best = float("inf")
    overlaps = 0
    for d_box, i, j in pairs:
        if d_box > 0.0 and d_box >= best:
            break
        upper = best if d_box > 0.0 else float("inf")
        dist, hit = island_pair_distance(islands[i], segs[i], islands[j], segs[j], upper)
        if hit:
            overlaps += 1
            best = 0.0
        elif dist < best:
            best = dist
    return (best if math.isfinite(best) else None), overlaps


def compute_min_island_gap(
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    face_mask: NDArray[np.bool_] | None = None,
) -> float | None:
    """Compute exact minimum Euclidean gap (in UV units) between distinct islands in the same tile."""
    islands, _ = extract_uv_islands(positions, face_sizes, corners, corner_uvs, face_mask=face_mask)
    min_gap, _ = islands_min_gap_and_overlaps(islands, same_tile_only=True)
    return min_gap


def _face_unit_normals(
    positions: NDArray[np.float64],
    sizes: NDArray[np.int64],
    starts: NDArray[np.int64],
    corners: NDArray[np.intp],
) -> NDArray[np.float64]:
    n_faces = len(sizes)
    normals = np.zeros((n_faces, _VEC3_DIM), dtype=np.float64)
    for f in range(n_faces):
        sz = int(sizes[f])
        st = int(starts[f])
        p0 = positions[int(corners[st])]
        acc = np.zeros(_VEC3_DIM, dtype=np.float64)
        for k in range(1, sz - 1):
            p1 = positions[int(corners[st + k])]
            p2 = positions[int(corners[st + k + 1])]
            acc += np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(acc))
        if norm > _NORM_EPS:
            normals[f] = acc / norm
    return normals


def _edge_hero_facing(
    inc: list[tuple[int, int, bool]],
    normals: NDArray[np.float64],
    hero: NDArray[np.float64],
) -> float:
    n_avg = sum((normals[f] for f, _, _ in inc), np.zeros(_VEC3_DIM, dtype=np.float64))
    n_norm = float(np.linalg.norm(n_avg))
    if n_norm > _NORM_EPS:
        return float(np.dot(n_avg / n_norm, hero))
    return max(float(np.dot(normals[f], hero)) for f, _, _ in inc)


def compute_seam_exposure(  # noqa: PLR0913
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    seam_edges: set[tuple[int, int]] | None = None,
    face_mask: NDArray[np.bool_] | None = None,
    hero_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    threshold: float = _HERO_EXPOSURE_THRESHOLD,
) -> float:
    """Fraction of 3D UV seam length facing the front/hero `+Z` direction (`dot(n, hero) > threshold`)."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_DIM)
    sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
    c_arr = np.asarray(corners, dtype=np.intp).reshape(-1)
    uv_arr = np.asarray(corner_uvs, dtype=np.float64).reshape(-1, _UV_DIM)
    starts = face_starts(sizes)
    normals = _face_unit_normals(pos, sizes, starts, c_arr)
    hero = np.asarray(hero_axis, dtype=np.float64)
    hero_norm = float(np.linalg.norm(hero))
    if hero_norm > _NORM_EPS:
        hero = hero / hero_norm

    explicit_seams = seam_edges or set()
    incidences = edge_incidences(sizes, starts, c_arr, face_mask)
    total_len = 0.0
    exposed_len = 0.0
    for (u, v), inc in incidences.items():
        link = manifold_link(inc)
        if (u, v) not in explicit_seams and (link is None or continuous_uv_edge(link, starts, sizes, uv_arr)):
            continue
        seg_len = float(np.linalg.norm(pos[v] - pos[u]))
        if seg_len <= _NORM_EPS:
            continue
        total_len += seg_len
        if _edge_hero_facing(inc, normals, hero) > threshold:
            exposed_len += seg_len

    return exposed_len / total_len if total_len > _NORM_EPS else 0.0


def inspect_polygons(  # noqa: PLR0913
    positions: ArrayLike,
    face_sizes: NDArray[Any],
    corners: NDArray[Any],
    uvs: NDArray[np.float32],
    *,
    regions: Mapping[str, NDArray[np.bool_]],
    face_mask: NDArray[np.bool_] | None,
    resolution: int,
) -> dict[str, Any]:
    """Measure polygon edges on the input mesh and surface metrics on valid UV triangles."""
    report = native.uv_inspect(
        positions, face_sizes, corners, uvs, regions=regions, face_mask=face_mask, resolution=resolution
    )
    triangles = uv_corner_triangles(uvs, face_sizes, None)
    if np.array_equal(triangles, fan_triangles(face_sizes)):
        return report

    # The native inspector uses corner-zero fans. Keep its original edge and corner
    # statistics so diagonals introduced by ear clipping do not count as authored edges.
    counts = face_sizes.astype(np.intp) - 2
    indices = triangles.ravel()
    surface = native.uv_inspect(
        positions,
        np.full(len(triangles), triangles.shape[1], dtype=np.uint32),
        corners[indices],
        uvs[indices],
        regions={name: np.repeat(mask, counts) for name, mask in regions.items()},
        face_mask=None if face_mask is None else np.repeat(face_mask, counts),
        resolution=resolution,
    )
    for key in (
        "islands",
        "hv_aligned_fraction",
        "meridian_v_angle_mean_deg",
        "meridian_v_angle_p95_deg",
        "out_of_unit_fraction",
        "min_border_px",
    ):
        surface[key] = report[key]
    return surface


_SYM_TOL_M = 1e-4
_UV_MID = 0.5


def _bilateral_vertex_and_face_twins(
    pos: NDArray[np.float64],
    pids: NDArray[np.uint64],
    sizes: NDArray[np.int64],
    starts: NDArray[np.int64],
    c_arr: NDArray[np.intp],
) -> tuple[NDArray[np.intp], NDArray[np.intp], int]:
    poly_edges = symmetry.polygon_edges(c_arr, sizes)
    sym = symmetry.bilateral_map(pos, pids, axis="x", center=0.0, tolerance_m=_SYM_TOL_M, edges=poly_edges)
    id_to_row = {int(pid): row for row, pid in enumerate(pids.tolist())}
    twin_v = np.full(len(pos), -1, dtype=np.intp)
    for pid_a, pid_b in sym["pairs"].tolist():
        ra, rb = id_to_row[int(pid_a)], id_to_row[int(pid_b)]
        twin_v[ra], twin_v[rb] = rb, ra
    for pid_m in sym["midline"].tolist():
        rm = id_to_row[int(pid_m)]
        twin_v[rm] = rm

    sig_to_face: dict[tuple[int, ...], int] = {}
    face_verts: list[list[int]] = []
    for f in range(len(sizes)):
        st, sz = int(starts[f]), int(sizes[f])
        verts = c_arr[st : st + sz].tolist()
        face_verts.append(verts)
        sig = tuple(sorted(verts))
        sig_to_face[sig] = -1 if sig in sig_to_face else f

    twin_f = np.full(len(sizes), -1, dtype=np.intp)
    for f, verts in enumerate(face_verts):
        mirrored = [int(twin_v[v]) for v in verts]
        if all(mv >= 0 for mv in mirrored):
            pf = sig_to_face.get(tuple(sorted(mirrored)), -1)
            if pf >= 0:
                twin_f[f] = pf
    return twin_v, twin_f, len(sym["unmatched"])


def _face_signed_uv_areas(
    sizes: NDArray[np.int64],
    starts: NDArray[np.int64],
    uv_arr: NDArray[np.float64],
) -> NDArray[np.float64]:
    areas = np.zeros(len(sizes), dtype=np.float64)
    for f in range(len(sizes)):
        st, sz = int(starts[f]), int(sizes[f])
        f_tris = np.asarray([[st, st + k, st + k + 1] for k in range(1, sz - 1)], dtype=np.intp)
        areas[f] = float(tri_signed_areas_2d(uv_arr, f_tris).sum())
    return areas


def compute_uv_symmetry(  # noqa: PLR0913
    positions: ArrayLike,
    point_ids: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    face_mask: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    """Measure bilateral `u = 0.5` UV mirror error, stacked parity, and `.L`/`.R` handedness consistency."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_DIM)
    pids = np.asarray(point_ids, dtype=np.uint64).reshape(-1)
    sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
    c_arr = np.asarray(corners, dtype=np.intp).reshape(-1)
    uv_arr = np.asarray(corner_uvs, dtype=np.float64).reshape(-1, _UV_DIM)
    starts = face_starts(sizes)

    twin_v, twin_f, unmatched = _bilateral_vertex_and_face_twins(pos, pids, sizes, starts, c_arr)
    face_signed = _face_signed_uv_areas(sizes, starts, uv_arr)

    mirror_errs: list[float] = []
    stack_errs: list[float] = []
    midline_errs: list[float] = []
    left_on_pos_u = left_total = same_hand = hand_pairs = 0
    seen_faces: set[int] = set()

    for f in range(len(sizes)):
        pf = int(twin_f[f])
        if pf < 0 or f in seen_faces or (face_mask is not None and not (face_mask[f] and face_mask[pf])):
            continue
        seen_faces.update((f, pf))
        if f != pf and abs(face_signed[f]) > AREA_EPS and abs(face_signed[pf]) > AREA_EPS:
            hand_pairs += 1
            same_hand += int(face_signed[f] * face_signed[pf] > 0.0)

        st_a, sz_a = int(starts[f]), int(sizes[f])
        st_b, sz_b = int(starts[pf]), int(sizes[pf])
        pt_to_corner_b = {int(c_arr[st_b + k]): st_b + k for k in range(sz_b)}
        for ca in range(st_a, st_a + sz_a):
            va = int(c_arr[ca])
            vb = int(twin_v[va])
            cb = pt_to_corner_b.get(vb, -1)
            if cb < 0 or (f == pf and va > vb):
                continue
            if va == vb:
                midline_errs.append(abs(float(uv_arr[ca, 0]) - _UV_MID))
                continue
            left_uv, right_uv = (uv_arr[ca], uv_arr[cb]) if pos[va, 0] >= pos[vb, 0] else (uv_arr[cb], uv_arr[ca])
            u_l, v_l, u_r, v_r = float(left_uv[0]), float(left_uv[1]), float(right_uv[0]), float(right_uv[1])
            mirror_errs.append(max(abs(u_l + u_r - 1.0), abs(v_l - v_r)))
            if f != pf:
                du = u_l - u_r
                stack_errs.append(max(min(abs(du), abs(du - round(du))), abs(v_l - v_r)))
            left_total += 1
            left_on_pos_u += int(u_l > _UV_MID)

    return {
        "matched_pairs": len(mirror_errs),
        "unmatched_points": unmatched,
        "mirror_error_max": max(mirror_errs) if mirror_errs else None,
        "mirror_error_mean": float(np.mean(mirror_errs)) if mirror_errs else None,
        "stack_error_max": max(stack_errs) if stack_errs else None,
        "midline_u_error_max": max(midline_errs) if midline_errs else None,
        "left_side_u_fraction": (left_on_pos_u / left_total) if left_total > 0 else None,
        "same_handedness_fraction": (same_hand / hand_pairs) if hand_pairs > 0 else None,
    }
