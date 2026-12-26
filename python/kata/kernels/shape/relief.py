"""Pure-array Darboux-frame relief encoding, reference-edge tracking, and reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals as normals_kernel

from .surface import seam_rows

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

_TRI_CORNERS = 3
_VEC3_COLS = 3
_COLLINEAR_PROJ_SQ_EPS = 1e-12
_EDGE_SQ_EPS = 1e-24
_SCALE_EPS = 1e-12
_ROUND_DECIMALS = 9
RELIEF_ACTIVE_EPS = 1e-12
RELIEF_TWIST_WARN_DEG = 45.0
_REQUIRED_RELIEF_ARRAYS = (
    "point_id",
    "local",
    "local_scale",
    "ref_neighbor_id",
    "has_ref",
    "sec_neighbor_id",
    "has_sec",
    "sec_angle",
)


@dataclass(frozen=True)
class RefEdges:
    """Stored primary and secondary reference neighbor IDs and tangent angle per vertex."""

    ref_neighbor_id: NDArray[np.uint64]
    has_ref: NDArray[np.bool_]
    sec_neighbor_id: NDArray[np.uint64]
    has_sec: NDArray[np.bool_]
    sec_angle: NDArray[np.float64]


@dataclass(frozen=True)
class DarbouxFrames:
    """Captured per-vertex orthonormal `[t1, t2, n]` frames, reference edges, and metric scales."""

    frames: NDArray[np.float64]
    local_scale: NDArray[np.float64]
    valid_normal: NDArray[np.bool_]
    ref_edges: RefEdges


@dataclass(frozen=True)
class TargetFrames:
    """Reconstructed target Darboux frames with fallback and in-plane twist diagnostics."""

    frames: NDArray[np.float64]
    local_scale: NDArray[np.float64]
    valid_normal: NDArray[np.bool_]
    fallback_mask: NDArray[np.bool_]
    twist_deg: NDArray[np.float64]


@dataclass(frozen=True)
class ReliefMesh:
    """Target positions, triangulation, stable IDs and original polygon edges."""

    positions: NDArray[np.float64]
    triangles: NDArray[np.int64]
    point_ids: NDArray[np.uint64]
    polygon_edges: NDArray[np.uint32]
    corner_order: NDArray[np.intp] | None


@dataclass(frozen=True)
class DirectReliefResult:
    """Direct ID-matched relief displacements, target frames, and diagnostic metrics."""

    deltas: NDArray[np.float64]
    target_frames: TargetFrames
    local: NDArray[np.float64]
    source_scale: NDArray[np.float64]
    max_twist_deg: float
    fallback_frames: int
    warnings: list[str]


def triangle_normals(
    positions: NDArray[np.float64], triangles: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Compute smooth normals across split vertices, retaining the validity mask for frame diagnostics."""
    groups = seam_rows(positions, triangles)
    sizes = np.full(len(triangles), _TRI_CORNERS, dtype=np.int64)
    return normals_kernel.welded_normal_field(positions, triangles.ravel().astype(np.intp, copy=False), sizes, groups)


def _frames(
    directions: NDArray[np.float64], normals: NDArray[np.float64], valid: NDArray[np.bool_]
) -> NDArray[np.float64]:
    u, v = normals_kernel.tangent_pair(normals, directions)
    frames = np.stack([u, v, normals], axis=1)
    frames[~valid] = np.eye(_VEC3_COLS)
    return frames


def edge_pairs(triangles: ArrayLike, polygon_edges: ArrayLike | None = None) -> NDArray[np.int64]:
    """Unique undirected edges, excluding triangulation diagonals when polygon edges are available."""
    if polygon_edges is None:
        tri = np.asarray(triangles, dtype=np.int64).reshape(-1, _TRI_CORNERS)
        edges = np.column_stack((tri.ravel(), np.roll(tri, -1, axis=1).ravel()))
    else:
        edges = np.asarray(polygon_edges, dtype=np.int64).reshape(-1, 2)
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(np.sort(edges, axis=1), axis=0)


def mean_edge_length(positions: NDArray[np.float64], edges: NDArray[np.int64]) -> float:
    """Mean positive edge length in meters, or `0.0` when no positive edges exist."""
    if len(edges) == 0:
        return 0.0
    lengths = np.linalg.norm(positions[edges[:, 1]] - positions[edges[:, 0]], axis=1)
    positive = lengths[lengths > 0.0]
    return float(positive.mean()) if len(positive) > 0 else 0.0


def vertex_local_scales(positions: NDArray[np.float64], edges: NDArray[np.int64]) -> NDArray[np.float64]:
    """Per-vertex mean incident edge length (`1.0` for isolated or zero-length vertices)."""
    n = len(positions)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if len(edges) == 0:
        return np.ones(n, dtype=np.float64)
    lengths = np.linalg.norm(positions[edges[:, 1]] - positions[edges[:, 0]], axis=1)
    sums = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    valid = lengths > _SCALE_EPS
    if np.any(valid):
        u, v, lv = edges[valid, 0], edges[valid, 1], lengths[valid]
        np.add.at(sums, u, lv)
        np.add.at(sums, v, lv)
        np.add.at(counts, u, 1.0)
        np.add.at(counts, v, 1.0)
    out = np.ones(n, dtype=np.float64)
    has = counts > 0.0
    out[has] = sums[has] / counts[has]
    return out


def _directed_edges(edges: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if len(edges) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate([edges[:, 0], edges[:, 1]]), np.concatenate([edges[:, 1], edges[:, 0]])


def _first_per_source(
    src_v: NDArray[np.int64],
    score: NDArray[np.float64],
    dst_ids_v: NDArray[np.uint64],
) -> NDArray[np.intp]:
    order = np.lexsort((dst_ids_v, -score, src_v))
    src_s = src_v[order]
    first = np.empty(len(src_s), dtype=bool)
    first[0] = True
    first[1:] = src_s[1:] != src_s[:-1]
    return np.asarray(order[first], dtype=np.intp)


def _best_primary_edges(
    positions: NDArray[np.float64],
    normals: NDArray[np.float64],
    point_ids: NDArray[np.uint64],
    edges: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.uint64], NDArray[np.bool_]]:
    n = len(positions)
    projected = np.zeros((n, _VEC3_COLS), dtype=np.float64)
    ref_ids = point_ids.copy()
    has_ref = np.zeros(n, dtype=bool)
    src, dst = _directed_edges(edges)
    if len(src) == 0:
        return projected, ref_ids, has_ref
    vecs = positions[dst] - positions[src]
    edge_sq = np.einsum("ij,ij->i", vecs, vecs)
    n_src = normals[src]
    proj_all = vecs - n_src * np.einsum("ij,ij->i", vecs, n_src)[:, None]
    proj_sq = np.einsum("ij,ij->i", proj_all, proj_all)
    dst_ids = point_ids[dst]
    valid = (point_ids[src] != dst_ids) & (edge_sq > _EDGE_SQ_EPS) & (proj_sq > _COLLINEAR_PROJ_SQ_EPS * edge_sq)
    if not np.any(valid):
        return projected, ref_ids, has_ref
    src_v, dst_ids_v, proj_v = src[valid], dst_ids[valid], proj_all[valid]
    score = np.round(proj_sq[valid] / edge_sq[valid], _ROUND_DECIMALS)
    chosen = _first_per_source(src_v, score, dst_ids_v)
    chosen_src = src_v[chosen]
    projected[chosen_src] = proj_v[chosen]
    ref_ids[chosen_src] = dst_ids_v[chosen]
    has_ref[chosen_src] = True
    return projected, ref_ids, has_ref


def _best_secondary_edges(
    positions: NDArray[np.float64],
    frames: NDArray[np.float64],
    point_ids: NDArray[np.uint64],
    primary: tuple[NDArray[np.uint64], NDArray[np.bool_]],
    edges: NDArray[np.int64],
) -> tuple[NDArray[np.uint64], NDArray[np.bool_], NDArray[np.float64]]:
    ref_ids, has_ref = primary
    n = len(positions)
    sec_ids = point_ids.copy()
    has_sec = np.zeros(n, dtype=bool)
    sec_angle = np.zeros(n, dtype=np.float64)
    src, dst = _directed_edges(edges)
    if len(src) == 0:
        return sec_ids, has_sec, sec_angle
    vecs = positions[dst] - positions[src]
    edge_sq = np.einsum("ij,ij->i", vecs, vecs)
    cx = np.einsum("ij,ij->i", vecs, frames[src, 0, :])
    cy = np.einsum("ij,ij->i", vecs, frames[src, 1, :])
    proj_sq = cx * cx + cy * cy
    dst_ids = point_ids[dst]
    valid = (
        has_ref[src]
        & (point_ids[src] != dst_ids)
        & (dst_ids != ref_ids[src])
        & (edge_sq > _EDGE_SQ_EPS)
        & (proj_sq > _COLLINEAR_PROJ_SQ_EPS * edge_sq)
    )
    if not np.any(valid):
        return sec_ids, has_sec, sec_angle
    src_v, dst_ids_v, cx_v, cy_v = src[valid], dst_ids[valid], cx[valid], cy[valid]
    score = np.round(np.abs(cy_v) / np.sqrt(proj_sq[valid]), _ROUND_DECIMALS)
    chosen = _first_per_source(src_v, score, dst_ids_v)
    chosen_src = src_v[chosen]
    sec_ids[chosen_src] = dst_ids_v[chosen]
    has_sec[chosen_src] = True
    sec_angle[chosen_src] = np.arctan2(cy_v[chosen], cx_v[chosen])
    return sec_ids, has_sec, sec_angle


def build_capture_frames(
    positions: ArrayLike,
    triangles: ArrayLike,
    point_ids: ArrayLike,
    polygon_edges: ArrayLike | None = None,
) -> DarbouxFrames:
    """Build per-vertex orthonormal Darboux frames, reference edges, and local edge-length scales."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_COLS)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, _TRI_CORNERS)
    ids = np.asarray(point_ids, dtype=np.uint64).reshape(-1)
    edges = edge_pairs(tri, polygon_edges)
    normals, valid_normal = triangle_normals(pos, tri)
    local_scale = vertex_local_scales(pos, edges)
    projected, ref_ids, has_ref = _best_primary_edges(pos, normals, ids, edges)
    frames = _frames(projected, normals, valid_normal)
    has_ref &= valid_normal
    sec_ids, has_sec, sec_angle = _best_secondary_edges(pos, frames, ids, (ref_ids, has_ref), edges)
    return DarbouxFrames(
        frames=frames,
        local_scale=local_scale,
        valid_normal=valid_normal,
        ref_edges=RefEdges(ref_ids, has_ref, sec_ids, has_sec, sec_angle),
    )


def capture_arrays(
    mesh: ReliefMesh,
    base: NDArray[np.float64],
    frame: str,
    weights: NDArray[np.float64] | None,
) -> tuple[dict[str, NDArray[Any]], NDArray[np.bool_]]:
    """Encode the offset, metric and edge references needed to reconstruct a local frame."""
    ref = build_capture_frames(base, mesh.triangles, mesh.point_ids, mesh.polygon_edges)
    local = encode_relief(mesh.positions, base, ref.frames, frame=frame, weights=weights)
    return {
        "point_id": mesh.point_ids,
        "local": local,
        "local_scale": ref.local_scale,
        "ref_neighbor_id": ref.ref_edges.ref_neighbor_id,
        "has_ref": ref.ref_edges.has_ref,
        "sec_neighbor_id": ref.ref_edges.sec_neighbor_id,
        "has_sec": ref.ref_edges.has_sec,
        "sec_angle": ref.ref_edges.sec_angle,
    }, ref.valid_normal


def _lookup_rows_by_id(
    table_ids: NDArray[np.uint64],
    wanted: NDArray[np.uint64],
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    if len(table_ids) == 0 or len(wanted) == 0:
        return np.zeros(len(wanted), dtype=np.int64), np.zeros(len(wanted), dtype=bool)
    order = np.argsort(table_ids, stable=True)
    pos = np.searchsorted(table_ids, wanted, sorter=order).clip(max=len(order) - 1)
    rows = order[pos].astype(np.int64)
    return rows, table_ids[rows] == wanted


def match_id_rows(
    target_ids: NDArray[np.uint64],
    source_ids: NDArray[np.uint64],
) -> tuple[NDArray[np.intp], NDArray[np.intp], list[int]]:
    """Pair every row of `target_ids` matching `source_ids`, returning `(target_rows, source_rows, missing_ids)`."""
    if np.array_equal(target_ids, source_ids):
        rows = np.arange(len(target_ids), dtype=np.intp)
        return rows, rows, []
    source_rows, found = _lookup_rows_by_id(source_ids, target_ids)
    missing = source_ids[~np.isin(source_ids, target_ids)].tolist()
    return np.flatnonzero(found), source_rows[found].astype(np.intp, copy=False), missing


def _projected_neighbor_vectors(
    positions: NDArray[np.float64],
    normals: NDArray[np.float64],
    target_ids: NDArray[np.uint64],
    neighbor_ids: NDArray[np.uint64],
    enabled: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    rows, found = _lookup_rows_by_id(target_ids, neighbor_ids)
    active = enabled & found
    proj = np.zeros_like(positions)
    valid = np.zeros(len(positions), dtype=bool)
    if not np.any(active):
        return proj, valid
    idx = np.flatnonzero(active)
    vecs = positions[rows[idx]] - positions[idx]
    edge_sq = np.einsum("ij,ij->i", vecs, vecs)
    n_i = normals[idx]
    p_i = vecs - n_i * np.einsum("ij,ij->i", vecs, n_i)[:, None]
    proj_sq = np.einsum("ij,ij->i", p_i, p_i)
    ok = (edge_sq > _EDGE_SQ_EPS) & (proj_sq > _COLLINEAR_PROJ_SQ_EPS * edge_sq)
    if np.any(ok):
        ok_idx = idx[ok]
        proj[ok_idx] = p_i[ok] / np.sqrt(proj_sq[ok])[:, None]
        valid[ok_idx] = True
    return proj, valid


def build_target_frames(
    positions: ArrayLike,
    triangles: ArrayLike,
    point_ids: ArrayLike,
    ref_edges: RefEdges,
    polygon_edges: ArrayLike | None = None,
) -> TargetFrames:
    """Reconstruct target Darboux frames from stored reference neighbor IDs with twist diagnostics."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_COLS)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, _TRI_CORNERS)
    ids = np.asarray(point_ids, dtype=np.uint64).reshape(-1)
    n = len(pos)
    edges = edge_pairs(tri, polygon_edges)
    normals, valid_normal = triangle_normals(pos, tri)
    local_scale = vertex_local_scales(pos, edges)

    primary_dir, primary_ok = _projected_neighbor_vectors(
        pos, normals, ids, ref_edges.ref_neighbor_id, ref_edges.has_ref & valid_normal
    )
    sec_dir, sec_ok = _projected_neighbor_vectors(
        pos, normals, ids, ref_edges.sec_neighbor_id, ref_edges.has_sec & valid_normal
    )

    chosen_t1 = np.zeros_like(pos)
    chosen_t1[primary_ok] = primary_dir[primary_ok]

    # Rotate secondary reference neighbor back by `-sec_angle` when the primary edge is unavailable.
    use_sec = (~primary_ok) & sec_ok
    if np.any(use_sec):
        u_sec = sec_dir[use_sec]
        v_sec = np.cross(normals[use_sec], u_sec)
        cos_a = np.cos(ref_edges.sec_angle[use_sec])[:, None]
        sin_a = np.sin(ref_edges.sec_angle[use_sec])[:, None]
        chosen_t1[use_sec] = cos_a * u_sec - sin_a * v_sec

    need_fallback = valid_normal & (~primary_ok) & (~use_sec)
    fallback_mask = np.zeros(n, dtype=bool)
    if np.any(need_fallback):
        fb_proj, _, _ = _best_primary_edges(pos, normals, ids, edges)
        chosen_t1[need_fallback] = fb_proj[need_fallback]
        fallback_mask[need_fallback & (ref_edges.has_ref | ref_edges.has_sec)] = True

    frames = _frames(chosen_t1, normals, valid_normal)
    twist_deg = np.zeros(n, dtype=np.float64)
    both_ok = primary_ok & sec_ok
    if np.any(both_ok):
        idx = np.flatnonzero(both_ok)
        cx = np.einsum("ij,ij->i", sec_dir[idx], frames[idx, 0, :])
        cy = np.einsum("ij,ij->i", sec_dir[idx], frames[idx, 1, :])
        # A winding-corrected reflection reverses the signed angle between the two reference edges.
        reflected = cy * ref_edges.sec_angle[idx] < 0.0
        frames[idx[reflected], 1] *= -1.0
        cy[reflected] *= -1.0
        phi_now = np.arctan2(cy, cx)
        diff = (phi_now - ref_edges.sec_angle[idx] + math.pi) % (2.0 * math.pi) - math.pi
        twist_deg[idx] = np.degrees(np.abs(diff))

    return TargetFrames(
        frames=frames,
        local_scale=local_scale,
        valid_normal=valid_normal,
        fallback_mask=fallback_mask,
        twist_deg=twist_deg,
    )


def relief_scale_ratios(
    local_scale_src: ArrayLike,
    local_scale_dst: ArrayLike,
    scale_mode: str,
) -> NDArray[np.float64]:
    """Per-vertex relief amplitude scale factor for `'preserve'` or `'proportional'` mode."""
    s0 = np.asarray(local_scale_src, dtype=np.float64).reshape(-1)
    if scale_mode == "preserve":
        return np.ones(len(s0), dtype=np.float64)
    if scale_mode == "proportional":
        s1 = np.asarray(local_scale_dst, dtype=np.float64).reshape(len(s0))
        return np.where(s0 > _SCALE_EPS, s1 / np.maximum(s0, _SCALE_EPS), 1.0)
    message = f"unknown scale_mode {scale_mode!r}; expected 'preserve' or 'proportional'"
    raise ValueError(message)


def encode_relief(
    positions: ArrayLike,
    base_positions: ArrayLike,
    frames: ArrayLike,
    *,
    frame: str = "tangent",
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Encode `(positions - base_positions)` in `'tangent'`, `'normal'`, or `'world'` coordinates."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_COLS)
    base = np.asarray(base_positions, dtype=np.float64).reshape(-1, _VEC3_COLS)
    delta = pos - base
    if weights is not None:
        delta = delta * np.asarray(weights, dtype=np.float64).reshape(-1, 1)
    if frame == "world":
        return np.asarray(delta, dtype=np.float64)
    basis = np.asarray(frames, dtype=np.float64).reshape(-1, _VEC3_COLS, _VEC3_COLS)
    if frame == "tangent":
        return np.asarray(np.einsum("nij,nj->ni", basis, delta), dtype=np.float64)
    if frame == "normal":
        out = np.zeros_like(delta)
        out[:, 2] = np.einsum("ij,ij->i", basis[:, 2, :], delta)
        return out
    message = f"unknown frame {frame!r}; expected 'tangent', 'normal', or 'world'"
    raise ValueError(message)


def decode_relief(
    local: ArrayLike,
    frames: ArrayLike,
    factors: ArrayLike,
    *,
    frame: str = "tangent",
) -> NDArray[np.float64]:
    """Decode local relief vectors multiplied by per-vertex `factors` into world-space displacements."""
    loc = np.asarray(local, dtype=np.float64).reshape(-1, _VEC3_COLS)
    n = len(loc)
    if n == 0:
        return np.empty((0, _VEC3_COLS), dtype=np.float64)
    fac = np.asarray(factors, dtype=np.float64).reshape(n)
    if frame == "world":
        return np.asarray(loc * fac[:, None], dtype=np.float64)
    basis = np.asarray(frames, dtype=np.float64).reshape(n, _VEC3_COLS, _VEC3_COLS)
    if frame == "tangent":
        return np.asarray(np.einsum("ni,nij->nj", loc, basis) * fac[:, None], dtype=np.float64)
    if frame == "normal":
        return np.asarray(basis[:, 2, :] * (loc[:, 2] * fac)[:, None], dtype=np.float64)
    message = f"unknown frame {frame!r}; expected 'tangent', 'normal', or 'world'"
    raise ValueError(message)


@dataclass(frozen=True)
class ParsedRelief:
    """Validated frame and numeric relief payload."""

    frame: str
    point_id: NDArray[np.uint64]
    local: NDArray[np.float64]
    local_scale: NDArray[np.float64]
    ref_edges: RefEdges


def _checked_uint64_column(raw: Any, name: str) -> NDArray[np.uint64]:
    arr = np.asarray(raw)
    if arr.ndim != 1 or arr.dtype == np.dtype(bool) or not np.issubdtype(arr.dtype, np.integer):
        message = f"relief.arrays[{name!r}] must be a 1D integer array"
        raise ValueError(message)
    if np.issubdtype(arr.dtype, np.signedinteger) and bool((arr < 0).any()):
        message = f"relief.arrays[{name!r}] must contain non-negative integer IDs"
        raise ValueError(message)
    return np.asarray(arr, dtype=np.uint64)


def parse_relief_arrays(arrays: Mapping[str, Any], frame: str) -> ParsedRelief:
    """Validate and unpack the numeric arrays of a captured relief payload."""
    missing = [key for key in _REQUIRED_RELIEF_ARRAYS if key not in arrays]
    if missing:
        message = f"relief Data is missing required array(s): {missing}"
        raise ValueError(message)
    point_id = _checked_uint64_column(arrays["point_id"], "point_id")
    n = len(point_id)
    local = np.asarray(arrays["local"], dtype=np.float64)
    local_scale = np.asarray(arrays["local_scale"], dtype=np.float64)
    ref_id = _checked_uint64_column(arrays["ref_neighbor_id"], "ref_neighbor_id")
    has_ref = np.asarray(arrays["has_ref"], dtype=bool)
    sec_id = _checked_uint64_column(arrays["sec_neighbor_id"], "sec_neighbor_id")
    has_sec = np.asarray(arrays["has_sec"], dtype=bool)
    sec_angle = np.asarray(arrays["sec_angle"], dtype=np.float64)
    bad = (
        local.shape != (n, _VEC3_COLS)
        or local_scale.shape != (n,)
        or ref_id.shape != (n,)
        or has_ref.shape != (n,)
        or sec_id.shape != (n,)
        or has_sec.shape != (n,)
        or sec_angle.shape != (n,)
    )
    if bad:
        message = f"relief Data arrays have inconsistent shapes for {n} vertices"
        raise ValueError(message)
    if not (np.isfinite(local).all() and np.isfinite(local_scale).all() and np.isfinite(sec_angle).all()):
        message = "relief Data arrays must be finite"
        raise ValueError(message)
    if bool((local_scale <= 0.0).any()):
        message = "relief Data local_scale entries must be strictly positive"
        raise ValueError(message)
    return ParsedRelief(frame, point_id, local, local_scale, RefEdges(ref_id, has_ref, sec_id, has_sec, sec_angle))


def normal_warnings(frame: str, invalid: int) -> list[str]:
    """Describe what the chosen frame can retain without a surface normal."""
    if not invalid or frame == "world":
        return []
    fallback = "kept only the world Z component" if frame == "normal" else "fell back to the world frame"
    return [f"{invalid} point(s) had zero surface normal and {fallback}"]


def evaluate_direct_relief(
    mesh: ReliefMesh,
    matched: tuple[NDArray[np.intp], NDArray[np.intp]],
    relief: ParsedRelief,
    *,
    scale_mode: str,
) -> DirectReliefResult:
    """Reconstruct target Darboux frames, decode direct ID-matched relief deltas, and collect frame diagnostics."""
    pos, target_ids = mesh.positions, mesh.point_ids
    t_rows, r_rows = matched
    frame = relief.frame
    src_ref = relief.ref_edges
    local = np.zeros_like(pos)
    local[t_rows] = relief.local[r_rows]
    source_scale = np.ones(len(pos), dtype=np.float64)
    source_scale[t_rows] = relief.local_scale[r_rows]

    n_pts = len(pos)
    ref_full = RefEdges(
        ref_neighbor_id=target_ids.copy(),
        has_ref=np.zeros(n_pts, dtype=bool),
        sec_neighbor_id=target_ids.copy(),
        has_sec=np.zeros(n_pts, dtype=bool),
        sec_angle=np.zeros(n_pts, dtype=np.float64),
    )
    ref_full.ref_neighbor_id[t_rows] = src_ref.ref_neighbor_id[r_rows]
    ref_full.has_ref[t_rows] = src_ref.has_ref[r_rows]
    ref_full.sec_neighbor_id[t_rows] = src_ref.sec_neighbor_id[r_rows]
    ref_full.has_sec[t_rows] = src_ref.has_sec[r_rows]
    ref_full.sec_angle[t_rows] = src_ref.sec_angle[r_rows]

    target_frames = build_target_frames(pos, mesh.triangles, target_ids, ref_full, polygon_edges=mesh.polygon_edges)
    active_t = np.linalg.norm(local, axis=1) > RELIEF_ACTIVE_EPS
    max_twist = float(target_frames.twist_deg[active_t].max(initial=0.0))
    fallback_count = int(target_frames.fallback_mask[active_t].sum())
    warnings = normal_warnings(frame, int((active_t & ~target_frames.valid_normal).sum()))
    if fallback_count > 0 and frame == "tangent":
        warnings.append(f"{fallback_count} point(s) lost their reference edge and fell back to a new tangent neighbor")
    if frame == "tangent" and max_twist > RELIEF_TWIST_WARN_DEG:
        twisted = int((target_frames.twist_deg[active_t] > RELIEF_TWIST_WARN_DEG).sum())
        warnings.append(f"extreme local frame twist detected (max {max_twist:.1f} deg across {twisted} point(s))")

    ratios = relief_scale_ratios(source_scale, target_frames.local_scale, scale_mode)
    deltas = decode_relief(local, target_frames.frames, ratios, frame=frame)
    return DirectReliefResult(deltas, target_frames, local, source_scale, max_twist, fallback_count, warnings)
