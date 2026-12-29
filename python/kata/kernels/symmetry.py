"""Pure-array bilateral symmetry matching and attribute symmetrization, independent of Kata types."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

AXES: dict[str, int] = {"x": 0, "y": 1, "z": 2}
SOURCES: frozenset[str] = frozenset({"average", "positive", "negative"})
_MIN_CELL_M = 1e-6
_CELL_PAD = 1.0 + 1e-6
_TIE_EPS = 1e-9
_TIE_REL = 1e-3
_COINCIDE_EPS_M = 1e-4
_MAX_CELL_SPAN = 1e15
_NORM_EPS = 1e-12
_PAIR_CHUNK = 500_000
_PAIR_COLS = 2
_VEC_DIM = 3
_FALLBACK_NORMAL = (0.0, 0.0, 1.0)
_CELL_DTYPE = np.dtype([("x", "<i8"), ("y", "<i8"), ("z", "<i8")])
_EDGE_DTYPE = np.dtype([("a", "<i8"), ("b", "<i8")])
_NEIGHBOR_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
)


@dataclass(frozen=True, slots=True)
class SymmetrySpec:
    """Resolved bilateral correspondence and blend weights for symmetrization."""

    pair_rows: NDArray[np.intp]
    midline_rows: NDArray[np.intp]
    eff_weights: NDArray[np.float64]
    col: int
    center: float
    source: str


@dataclass(frozen=True, slots=True)
class _CellGrid:
    neg_order: NDArray[np.intp]
    unique_keys: NDArray[Any]
    starts: NDArray[np.intp]
    counts: NDArray[np.intp]
    origin: NDArray[np.float64]
    inv_cell: float


@dataclass(frozen=True, slots=True)
class _SideData:
    pos_rows: NDArray[np.intp]
    neg_rows: NDArray[np.intp]
    pos_m: NDArray[np.float64]
    neg_p: NDArray[np.float64]
    pos_abs: NDArray[np.float64]
    neg_abs: NDArray[np.float64]
    tol_m: float


@dataclass(frozen=True, slots=True)
class _CornerLinks:
    partner_v: NDArray[np.intp]
    side_v: NDArray[np.int8]
    partner_c: NDArray[np.intp]
    corner_side: NDArray[np.int8]


def validate_axis(axis: str) -> int:
    """Validate axis name `'x'`, `'y'`, or `'z'` and return its column index."""
    if not isinstance(axis, str) or axis not in AXES:
        message = f"axis must be one of {sorted(AXES)}, got {axis!r}"
        raise ValueError(message)
    return AXES[axis]


def validate_finite_float(value: Any, name: str, *, positive: bool = False) -> float:
    """Validate a finite real scalar, rejecting booleans and optionally requiring positivity."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a finite real number, got {value!r}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out) or (positive and out <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        message = f"{name} must be {qualifier}, got {value!r}"
        raise ValueError(message)
    return out


def validate_source(source: str) -> str:
    """Validate bilateral symmetrization source mode."""
    if not isinstance(source, str) or source not in SOURCES:
        message = f"source must be one of {sorted(SOURCES)}, got {source!r}"
        raise ValueError(message)
    return source


def validate_blend(blend: Any) -> float:
    """Validate blend factor in `[0.0, 1.0]`."""
    val = validate_finite_float(blend, "blend")
    if not (0.0 <= val <= 1.0):
        message = f"blend must be in [0.0, 1.0], got {blend!r}"
        raise ValueError(message)
    return val


def polygon_edges(corner_points: ArrayLike, face_sizes: ArrayLike) -> NDArray[np.uint32]:
    """Directed polygon boundary/interior edges `(E, 2)` without triangulation diagonals."""
    corners = np.asarray(corner_points, dtype=np.uint32).reshape(-1)
    sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
    if len(sizes) == 0 or len(corners) == 0:
        return np.empty((0, _PAIR_COLS), dtype=np.uint32)
    starts = np.cumsum(sizes) - sizes
    idx = np.arange(len(corners), dtype=np.int64)
    face_starts = np.repeat(starts, sizes)
    face_sizes_rep = np.repeat(sizes, sizes)
    next_idx = face_starts + (idx - face_starts + 1) % face_sizes_rep
    return np.asarray(np.column_stack((corners, corners[next_idx])), dtype=np.uint32)


def _pack_cells(cells: NDArray[np.int64]) -> NDArray[Any]:
    return np.ascontiguousarray(cells, dtype="<i8").view(_CELL_DTYPE).ravel()


def _build_cell_grid(
    neg_p: NDArray[np.float64],
    active_v: NDArray[np.intp],
    origin: NDArray[np.float64],
    inv_cell: float,
) -> _CellGrid:
    neg_cells = np.floor((neg_p[active_v] - origin) * inv_cell).astype(np.int64)
    neg_keys = _pack_cells(neg_cells)
    local_order = np.asarray(np.argsort(neg_keys, kind="mergesort"), dtype=np.intp)
    sorted_keys = neg_keys[local_order]
    is_new = np.empty(len(sorted_keys), dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = np.asarray(np.flatnonzero(is_new), dtype=np.intp)
    unique_keys = sorted_keys[starts]
    counts = np.asarray(np.diff(np.append(starts, len(sorted_keys))), dtype=np.intp)
    return _CellGrid(active_v[local_order], unique_keys, starts, counts, origin, inv_cell)


def _filter_chunk_candidates(
    sides: _SideData,
    u_rep: NDArray[np.intp],
    v_rep: NDArray[np.intp],
    tol_m: float,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]] | None:
    diff = sides.pos_m[u_rep] - sides.neg_p[v_rep]
    d2 = np.asarray(np.einsum("ij,ij->i", diff, diff), dtype=np.float64)
    within = d2 <= tol_m * tol_m
    if not bool(within.any()):
        return None
    u_cand = u_rep[within]
    v_cand = v_rep[within]
    dist = np.asarray(np.sqrt(d2[within]), dtype=np.float64)
    ok_u = (sides.pos_abs[u_cand] > tol_m) | (dist < 2.0 * sides.pos_abs[u_cand])
    ok_v = (sides.neg_abs[v_cand] > tol_m) | (dist < 2.0 * sides.neg_abs[v_cand])
    keep = ok_u & ok_v
    if not bool(keep.any()):
        return None
    return u_cand[keep], v_cand[keep], dist[keep]


def _collect_offset_candidates(
    sides: _SideData,
    grid: _CellGrid,
    u_hit: NDArray[np.intp],
    bucket_idx: NDArray[np.intp],
    tol_m: float,
) -> tuple[list[NDArray[np.intp]], list[NDArray[np.intp]], list[NDArray[np.float64]]]:
    b_starts = grid.starts[bucket_idx]
    b_counts = grid.counts[bucket_idx]
    cum_counts = np.cumsum(b_counts)
    total = int(cum_counts[-1])
    out_u: list[NDArray[np.intp]] = []
    out_v: list[NDArray[np.intp]] = []
    out_d: list[NDArray[np.float64]] = []
    pos_start = 0
    while pos_start < len(u_hit):
        base = 0 if pos_start == 0 else int(cum_counts[pos_start - 1])
        if total - base <= _PAIR_CHUNK:
            pos_end = len(u_hit)
        else:
            pos_end = max(int(np.searchsorted(cum_counts, base + _PAIR_CHUNK, side="right")), pos_start + 1)
        u_sub = u_hit[pos_start:pos_end]
        s_sub = b_starts[pos_start:pos_end]
        c_sub = b_counts[pos_start:pos_end]
        sub_total = int(c_sub.sum())
        u_rep = np.repeat(u_sub, c_sub)
        local_off = np.arange(sub_total, dtype=np.intp) - np.repeat(np.cumsum(c_sub) - c_sub, c_sub)
        v_rep = grid.neg_order[np.repeat(s_sub, c_sub) + local_off]
        found = _filter_chunk_candidates(sides, u_rep, v_rep, tol_m)
        if found is not None:
            out_u.append(found[0])
            out_v.append(found[1])
            out_d.append(found[2])
        pos_start = pos_end
    return out_u, out_v, out_d


def _active_overlap_indices(sides: _SideData, tol_m: float) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    empty = np.empty(0, dtype=np.intp)
    if len(sides.pos_rows) == 0 or len(sides.neg_rows) == 0:
        return empty, empty
    neg_lo = sides.neg_p.min(axis=0) - tol_m
    neg_hi = sides.neg_p.max(axis=0) + tol_m
    active_u = np.asarray(
        np.flatnonzero(np.all((sides.pos_m >= neg_lo) & (sides.pos_m <= neg_hi), axis=1)),
        dtype=np.intp,
    )
    if len(active_u) == 0:
        return empty, empty
    pos_lo = sides.pos_m[active_u].min(axis=0) - tol_m
    pos_hi = sides.pos_m[active_u].max(axis=0) + tol_m
    active_v = np.asarray(
        np.flatnonzero(np.all((sides.neg_p >= pos_lo) & (sides.neg_p <= pos_hi), axis=1)),
        dtype=np.intp,
    )
    return active_u, active_v


def _find_candidates(
    sides: _SideData,
    tol_m: float,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    empty_i = np.empty(0, dtype=np.intp)
    empty_f = np.empty(0, dtype=np.float64)
    active_u, active_v = _active_overlap_indices(sides, tol_m)
    if len(active_u) == 0 or len(active_v) == 0:
        return empty_i, empty_i, empty_f

    inv_cell = 1.0 / (max(tol_m, _MIN_CELL_M) * _CELL_PAD)
    origin = np.minimum(sides.pos_m[active_u].min(axis=0), sides.neg_p[active_v].min(axis=0))
    upper = np.maximum(sides.pos_m[active_u].max(axis=0), sides.neg_p[active_v].max(axis=0))
    if float(np.max((upper - origin) * inv_cell)) > _MAX_CELL_SPAN:
        message = "coordinate span exceeds spatial grid index range for tolerance_m"
        raise ValueError(message)
    grid = _build_cell_grid(sides.neg_p, active_v, origin, inv_cell)
    pos_cells = np.floor((sides.pos_m[active_u] - origin) * inv_cell).astype(np.int64)
    n_keys = len(grid.unique_keys)

    cand_u: list[NDArray[np.intp]] = []
    cand_v: list[NDArray[np.intp]] = []
    cand_d: list[NDArray[np.float64]] = []
    for dx, dy, dz in _NEIGHBOR_OFFSETS:
        q_keys = _pack_cells(pos_cells + np.array([dx, dy, dz], dtype=np.int64))
        idx = np.searchsorted(grid.unique_keys, q_keys)
        in_bounds = idx < n_keys
        safe_idx = np.asarray(np.where(in_bounds, idx, 0), dtype=np.intp)
        hit = in_bounds & (grid.unique_keys[safe_idx] == q_keys)
        if not bool(hit.any()):
            continue
        hit_pos = np.flatnonzero(hit)
        cu, cv, cd = _collect_offset_candidates(sides, grid, active_u[hit_pos], safe_idx[hit_pos], tol_m)
        cand_u.extend(cu)
        cand_v.extend(cv)
        cand_d.extend(cd)
    if not cand_u:
        return empty_i, empty_i, empty_f
    return np.concatenate(cand_u), np.concatenate(cand_v), np.concatenate(cand_d)


def _local_adjacency(edges: NDArray[np.intp] | None, watched: set[int]) -> dict[int, set[int]]:
    if edges is None or len(edges) == 0 or not watched:
        return {}
    watched_arr = np.fromiter(watched, dtype=np.intp, count=len(watched))
    n_slots = max(int(edges.max()), int(watched_arr.max())) + 1
    in_watched = np.zeros(n_slots, dtype=bool)
    in_watched[watched_arr] = True
    e0, e1 = edges[:, 0], edges[:, 1]
    keep = (e0 != e1) & (in_watched[e0] | in_watched[e1])
    if not bool(keep.any()):
        return {}
    adj: dict[int, set[int]] = {}
    for u_val, v_val in edges[keep].tolist():
        u, v = int(u_val), int(v_val)
        if u in watched:
            adj.setdefault(u, set()).add(v)
        if v in watched:
            adj.setdefault(v, set()).add(u)
    return adj


def _topo_score(adj: dict[int, set[int]], partner: NDArray[np.intp], pu: int, pv: int) -> tuple[int, int]:
    nbrs_u = adj.get(pu)
    nbrs_v = adj.get(pv)
    if not nbrs_u or not nbrs_v:
        return 0, 0
    matches = 0
    mismatches = 0
    for nu in nbrs_u:
        pnu = int(partner[nu])
        if pnu >= 0:
            if pnu in nbrs_v:
                matches += 1
            else:
                mismatches += 1
    for nv in nbrs_v:
        pnv = int(partner[nv])
        if pnv >= 0 and pnv not in nbrs_u:
            mismatches += 1
    return matches, mismatches


@dataclass(frozen=True, slots=True)
class _ClusterGraph:
    u_cands: dict[int, list[tuple[int, float]]]
    v_cands: dict[int, list[tuple[int, float]]]
    pos_to_u: dict[int, int]
    neg_to_v: dict[int, int]
    adj: dict[int, set[int]]


def _build_cluster_graph(
    candidates: list[tuple[int, int, float]],
    sides: _SideData,
    edges: NDArray[np.intp],
) -> _ClusterGraph:
    u_cands: dict[int, list[tuple[int, float]]] = {}
    v_cands: dict[int, list[tuple[int, float]]] = {}
    pos_to_u: dict[int, int] = {}
    neg_to_v: dict[int, int] = {}
    for u_i, v_i, dist in candidates:
        u_cands.setdefault(u_i, []).append((v_i, dist))
        v_cands.setdefault(v_i, []).append((u_i, dist))
        pos_to_u[int(sides.pos_rows[u_i])] = u_i
        neg_to_v[int(sides.neg_rows[v_i])] = v_i
    adj = _local_adjacency(edges, set(pos_to_u) | set(neg_to_v))
    return _ClusterGraph(u_cands, v_cands, pos_to_u, neg_to_v, adj)


def _is_self_symmetric_midline(
    point_row: int,
    other_rows: list[int],
    adj: dict[int, set[int]],
    partner: NDArray[np.intp],
) -> bool:
    self_m, self_bad = _topo_score(adj, partner, point_row, point_row)
    return self_m > 0 and self_bad == 0 and all(_topo_score(adj, partner, point_row, o)[0] < self_m for o in other_rows)


def _release_midline_candidates(
    dirty: tuple[set[int], set[int]],
    used: tuple[set[int], set[int]],
    graph: _ClusterGraph,
    sides: _SideData,
    partner: NDArray[np.intp],
) -> tuple[set[int], set[int]]:
    dirty_u, dirty_v = dirty
    used_u, used_v = used
    mid_u = {
        u_i
        for u_i in dirty_u
        if u_i not in used_u
        and sides.pos_abs[u_i] <= sides.tol_m
        and (other := [int(sides.neg_rows[v]) for v, _ in graph.u_cands[u_i] if v not in used_v])
        and _is_self_symmetric_midline(int(sides.pos_rows[u_i]), other, graph.adj, partner)
    }
    mid_v = {
        v_i
        for v_i in dirty_v
        if v_i not in used_v
        and sides.neg_abs[v_i] <= sides.tol_m
        and (other := [int(sides.pos_rows[u]) for u, _ in graph.v_cands[v_i] if u not in used_u])
        and _is_self_symmetric_midline(int(sides.neg_rows[v_i]), other, graph.adj, partner)
    }
    # Commit +X and -X midline releases together so evaluation is side-order independent.
    for u_i in mid_u:
        pu = int(sides.pos_rows[u_i])
        partner[pu] = pu
    for v_i in mid_v:
        pv = int(sides.neg_rows[v_i])
        partner[pv] = pv
    return mid_u, mid_v


def _unique_partner_for_u(
    u_i: int,
    used_v: set[int],
    graph: _ClusterGraph,
    sides: _SideData,
    partner: NDArray[np.intp],
) -> tuple[int, float] | None:
    pu = int(sides.pos_rows[u_i])
    deg_u = len(graph.adj.get(pu, ()))
    if deg_u == 0:
        return None
    # Near-midline vertices that remain compatible with self-matching must not commit cross-side prematurely.
    if sides.pos_abs[u_i] <= sides.tol_m and _topo_score(graph.adj, partner, pu, pu)[1] == 0:
        return None
    choice: tuple[int, float] | None = None
    for v_i, dist in graph.u_cands[u_i]:
        if v_i in used_v:
            continue
        pv = int(sides.neg_rows[v_i])
        if len(graph.adj.get(pv, ())) != deg_u:
            continue
        matches, mismatches = _topo_score(graph.adj, partner, pu, pv)
        if matches > 0 and mismatches == 0:
            if choice is not None:
                return None
            choice = (v_i, dist)
    return choice


def _v_uniquely_prefers_u(
    pair: tuple[int, int],
    used_u: set[int],
    graph: _ClusterGraph,
    sides: _SideData,
    partner: NDArray[np.intp],
) -> bool:
    target_u, v_i = pair
    pv = int(sides.neg_rows[v_i])
    deg_v = len(graph.adj.get(pv, ()))
    if sides.neg_abs[v_i] <= sides.tol_m and _topo_score(graph.adj, partner, pv, pv)[1] == 0:
        return False
    for u_i, _ in graph.v_cands[v_i]:
        if u_i in used_u or u_i == target_u:
            continue
        pu = int(sides.pos_rows[u_i])
        if len(graph.adj.get(pu, ())) != deg_v:
            continue
        matches, mismatches = _topo_score(graph.adj, partner, pu, pv)
        if matches > 0 and mismatches == 0:
            return False
    return True


def _enqueue_mesh_neighbors(
    point_rows: list[int],
    graph: _ClusterGraph,
    used: tuple[set[int], set[int]],
) -> tuple[set[int], set[int]]:
    used_u, used_v = used
    next_u: set[int] = set()
    next_v: set[int] = set()
    for pt in point_rows:
        for nbr in graph.adj.get(pt, ()):
            if (nu := graph.pos_to_u.get(nbr)) is not None and nu not in used_u:
                next_u.add(nu)
            if (nv := graph.neg_to_v.get(nbr)) is not None and nv not in used_v:
                next_v.add(nv)
    return next_u, next_v


def _enqueue_neighbors(
    resolved_u: set[int],
    resolved_v: set[int],
    graph: _ClusterGraph,
    sides: _SideData,
    used: tuple[set[int], set[int]],
) -> tuple[set[int], set[int]]:
    used_u, used_v = used
    points = [int(sides.pos_rows[u]) for u in resolved_u] + [int(sides.neg_rows[v]) for v in resolved_v]
    next_u, next_v = _enqueue_mesh_neighbors(points, graph, used)
    for u_i in resolved_u:
        for v_i, _ in graph.u_cands[u_i]:
            if v_i not in used_v:
                next_v.add(v_i)
                next_u.update(u2 for u2, _ in graph.v_cands[v_i] if u2 not in used_u)
    for v_i in resolved_v:
        next_u.update(u_i for u_i, _ in graph.v_cands[v_i] if u_i not in used_u)
    return next_u, next_v


def _initial_frontier(graph: _ClusterGraph, sides: _SideData, partner: NDArray[np.intp]) -> tuple[set[int], set[int]]:
    dirty_u = {
        u_i for u_i in graph.u_cands if any(partner[n] >= 0 for n in graph.adj.get(int(sides.pos_rows[u_i]), ()))
    }
    dirty_v = {
        v_i for v_i in graph.v_cands if any(partner[n] >= 0 for n in graph.adj.get(int(sides.neg_rows[v_i]), ()))
    }
    return dirty_u, dirty_v


def _propagate_topo_pairs(
    graph: _ClusterGraph,
    sides: _SideData,
    partner: NDArray[np.intp],
) -> tuple[set[int], set[int], list[int], list[int], list[float]]:
    used_u: set[int] = set()
    used_v: set[int] = set()
    out_u: list[int] = []
    out_v: list[int] = []
    out_d: list[float] = []
    dirty_u, dirty_v = _initial_frontier(graph, sides, partner)

    while dirty_u or dirty_v:
        mid_u, mid_v = _release_midline_candidates((dirty_u, dirty_v), (used_u, used_v), graph, sides, partner)
        if mid_u or mid_v:
            used_u.update(mid_u)
            used_v.update(mid_v)
            nu, nv = _enqueue_neighbors(mid_u, mid_v, graph, sides, (used_u, used_v))
            dirty_u = (dirty_u - used_u) | nu
            dirty_v = (dirty_v - used_v) | nv
            continue

        check_u = set(dirty_u)
        for v_i in dirty_v:
            if v_i not in used_v:
                check_u.update(u_i for u_i, _ in graph.v_cands[v_i] if u_i not in used_u)
        found: list[tuple[int, int, float]] = []
        for u_i in check_u:
            if u_i in used_u:
                continue
            pick = _unique_partner_for_u(u_i, used_v, graph, sides, partner)
            if pick is not None and _v_uniquely_prefers_u((u_i, pick[0]), used_u, graph, sides, partner):
                found.append((u_i, pick[0], pick[1]))
        if not found:
            break
        batch_u: set[int] = set()
        batch_v: set[int] = set()
        for u_i, v_i, dist in found:
            pu, pv = int(sides.pos_rows[u_i]), int(sides.neg_rows[v_i])
            partner[pu] = pv
            partner[pv] = pu
            used_u.add(u_i)
            used_v.add(v_i)
            batch_u.add(u_i)
            batch_v.add(v_i)
            out_u.append(u_i)
            out_v.append(v_i)
            out_d.append(dist)
        dirty_u, dirty_v = _enqueue_neighbors(batch_u, batch_v, graph, sides, (used_u, used_v))
    return used_u, used_v, out_u, out_v, out_d


def _resolve_tied_edges(
    sides: _SideData,
    point_ids: NDArray[np.uint64],
    rem_edges: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64], NDArray[np.bool_]],
    partner: NDArray[np.intp],
    edges: NDArray[np.intp] | None,
) -> tuple[list[int], list[int], list[float]]:
    rem_u, rem_v, rem_d, rem_mutual = rem_edges
    candidates = [
        (int(u_i), int(v_i), float(dist))
        for u_i, v_i, dist in zip(rem_u.tolist(), rem_v.tolist(), rem_d.tolist(), strict=True)
    ]

    adj: dict[int, set[int]] = {}
    if edges is not None and len(edges) > 0 and candidates:
        graph = _build_cluster_graph(candidates, sides, edges)
        adj = graph.adj
        used_u, used_v, out_u, out_v, out_d = _propagate_topo_pairs(graph, sides, partner)
    else:
        used_u, used_v, out_u, out_v, out_d = set(), set(), [], [], []

    # Only mutual-nearest candidates may match in the non-topological fallback.
    scored: list[tuple[int, int, float, int, int, int, int]] = []
    for (u_i, v_i, dist), is_mut in zip(candidates, rem_mutual.tolist(), strict=True):
        if not is_mut or u_i in used_u or v_i in used_v:
            continue
        pu, pv = int(sides.pos_rows[u_i]), int(sides.neg_rows[v_i])
        matches, mismatches = _topo_score(adj, partner, pu, pv) if adj else (0, 0)
        scored.append((-matches, mismatches, dist, int(point_ids[pu]), int(point_ids[pv]), u_i, v_i))
    scored.sort()

    for _, _, dist, _, _, u_i, v_i in scored:
        if u_i in used_u or v_i in used_v:
            continue
        used_u.add(u_i)
        used_v.add(v_i)
        out_u.append(u_i)
        out_v.append(v_i)
        out_d.append(dist)
    return out_u, out_v, out_d


def _pack_undirected_edges(a: NDArray[np.intp], b: NDArray[np.intp]) -> NDArray[Any]:
    lo = np.minimum(a, b).astype("<i8")
    hi = np.maximum(a, b).astype("<i8")
    return np.ascontiguousarray(np.column_stack((lo, hi)), dtype="<i8").view(_EDGE_DTYPE).ravel()


def _topo_conflict_points(edges: NDArray[np.intp], partner: NDArray[np.intp]) -> NDArray[np.bool_]:
    n_pts = len(partner)
    bad = np.zeros(n_pts, dtype=bool)
    if len(edges) == 0:
        return bad
    e0 = edges[:, 0]
    e1 = edges[:, 1]
    non_loop = e0 != e1
    if not bool(non_loop.any()):
        return bad
    e0, e1 = e0[non_loop], e1[non_loop]
    keys = np.sort(_pack_undirected_edges(e0, e1))
    p0, p1 = partner[e0], partner[e1]
    both = (p0 >= 0) & (p1 >= 0)
    if not bool(both.any()):
        return bad
    q_keys = _pack_undirected_edges(p0[both], p1[both])
    idx = np.searchsorted(keys, q_keys)
    in_bounds = idx < len(keys)
    safe = np.asarray(np.where(in_bounds, idx, 0), dtype=np.intp)
    missing = ~(in_bounds & (keys[safe] == q_keys))
    if bool(missing.any()):
        bad[e0[both][missing]] = True
        bad[e1[both][missing]] = True
    return bad


def _build_partner_anchors(
    sides: _SideData,
    signed: NDArray[np.float64],
    u_uniq: NDArray[np.intp],
    v_uniq: NDArray[np.intp],
    rem_uv: tuple[NDArray[np.intp], NDArray[np.intp]],
) -> NDArray[np.intp]:
    n_pts = len(signed)
    rem_u, rem_v = rem_uv
    partner = np.full(n_pts, -1, dtype=np.intp)
    partner[sides.pos_rows[u_uniq]] = sides.neg_rows[v_uniq]
    partner[sides.neg_rows[v_uniq]] = sides.pos_rows[u_uniq]
    contested = np.zeros(n_pts, dtype=bool)
    contested[sides.pos_rows[rem_u]] = True
    contested[sides.neg_rows[rem_v]] = True
    paired = np.zeros(n_pts, dtype=bool)
    paired[sides.pos_rows[u_uniq]] = True
    paired[sides.neg_rows[v_uniq]] = True
    mid_anchors = np.flatnonzero((np.abs(signed) <= sides.tol_m) & ~contested & ~paired)
    partner[mid_anchors] = mid_anchors
    return partner


def _match_point_cloud(
    sides: _SideData,
    point_ids: NDArray[np.uint64],
    cand: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64], NDArray[np.bool_]],
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    all_u, all_v, all_d, mutual = cand
    mu, mv, md = all_u[mutual], all_v[mutual], all_d[mutual]
    if len(mu) == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)
    deg_u = np.bincount(mu, minlength=len(sides.pos_rows))
    deg_v = np.bincount(mv, minlength=len(sides.neg_rows))
    unique_mask = (deg_u[mu] == 1) & (deg_v[mv] == 1)
    u_uniq, v_uniq, d_uniq = mu[unique_mask], mv[unique_mask], md[unique_mask]
    if bool(unique_mask.all()):
        return sides.pos_rows[u_uniq], sides.neg_rows[v_uniq], d_uniq
    rem_u, rem_v, rem_d = mu[~unique_mask], mv[~unique_mask], md[~unique_mask]
    partner = np.full(len(point_ids), -1, dtype=np.intp)
    tie_u, tie_v, tie_d = _resolve_tied_edges(
        sides, point_ids, (rem_u, rem_v, rem_d, np.ones(len(rem_u), dtype=bool)), partner, None
    )
    pos_all = np.concatenate([sides.pos_rows[u_uniq], sides.pos_rows[np.asarray(tie_u, dtype=np.intp)]])
    neg_all = np.concatenate([sides.neg_rows[v_uniq], sides.neg_rows[np.asarray(tie_v, dtype=np.intp)]])
    return pos_all, neg_all, np.concatenate([d_uniq, np.asarray(tie_d, dtype=np.float64)])


def _demote_conflicting_locked(
    locked: NDArray[np.bool_],
    sides: _SideData,
    signed: NDArray[np.float64],
    cand_uv: tuple[NDArray[np.intp], NDArray[np.intp]],
    edges: NDArray[np.intp],
) -> NDArray[np.bool_]:
    if not bool(locked.any()):
        return locked
    all_u, all_v = cand_uv
    n_pos, n_neg = len(sides.pos_rows), len(sides.neg_rows)
    cand_deg_u = np.bincount(all_u, minlength=n_pos)
    cand_deg_v = np.bincount(all_v, minlength=n_neg)
    has_alt = (cand_deg_u[all_u] > 1) | (cand_deg_v[all_v] > 1)
    if not bool((locked & has_alt).any()):
        return locked
    u_try, v_try = all_u[locked], all_v[locked]
    locked_u = np.zeros(n_pos, dtype=bool)
    locked_v = np.zeros(n_neg, dtype=bool)
    locked_u[u_try] = True
    locked_v[v_try] = True
    rem_mask = ~locked_u[all_u] & ~locked_v[all_v]
    p_try = _build_partner_anchors(sides, signed, u_try, v_try, (all_u[rem_mask], all_v[rem_mask]))
    bad_pt = _topo_conflict_points(edges, p_try)
    demote = locked & has_alt & (bad_pt[sides.pos_rows[all_u]] | bad_pt[sides.neg_rows[all_v]])
    if not bool(demote.any()):
        return locked
    e0, e1 = edges[:, 0], edges[:, 1]
    cur = np.asarray(locked & ~demote, dtype=bool)
    contaminated = np.zeros(len(signed), dtype=bool)
    contaminated[sides.pos_rows[all_u[demote]]] = True
    contaminated[sides.neg_rows[all_v[demote]]] = True
    while True:
        reached = np.zeros(len(signed), dtype=bool)
        reached[e0[contaminated[e1]]] = True
        reached[e1[contaminated[e0]]] = True
        more = cur & has_alt & (reached[sides.pos_rows[all_u]] | reached[sides.neg_rows[all_v]])
        if not bool(more.any()):
            break
        cur = cur & ~more
        contaminated[sides.pos_rows[all_u[more]]] = True
        contaminated[sides.neg_rows[all_v[more]]] = True
    return cur


def _match_mutual_nearest(
    sides: _SideData,
    point_ids: NDArray[np.uint64],
    signed: NDArray[np.float64],
    edges: NDArray[np.intp] | None,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    tol_m = sides.tol_m
    all_u, all_v, all_d = _find_candidates(sides, tol_m)
    if len(all_u) == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

    n_pos, n_neg = len(sides.pos_rows), len(sides.neg_rows)
    min_u = np.full(n_pos, np.inf, dtype=np.float64)
    min_v = np.full(n_neg, np.inf, dtype=np.float64)
    np.minimum.at(min_u, all_u, all_d)
    np.minimum.at(min_v, all_v, all_d)
    tie_eps = min(_TIE_EPS, tol_m * _TIE_REL)
    mutual = (all_d <= min_u[all_u] + tie_eps) & (all_d <= min_v[all_v] + tie_eps)

    if edges is None:
        return _match_point_cloud(sides, point_ids, (all_u, all_v, all_d, mutual))

    coincide_eps = min(tol_m, _COINCIDE_EPS_M)
    close_deg_u = np.bincount(all_u[all_d <= min_u[all_u] + coincide_eps], minlength=n_pos)
    close_deg_v = np.bincount(all_v[all_d <= min_v[all_v] + coincide_eps], minlength=n_neg)
    near_mid = (sides.pos_abs[all_u] <= tol_m) | (sides.neg_abs[all_v] <= tol_m)
    locked = mutual & (close_deg_u[all_u] == 1) & (close_deg_v[all_v] == 1) & ~near_mid
    locked = _demote_conflicting_locked(locked, sides, signed, (all_u, all_v), edges)

    u_uniq, v_uniq, d_uniq = all_u[locked], all_v[locked], all_d[locked]
    locked_u = np.zeros(n_pos, dtype=bool)
    locked_v = np.zeros(n_neg, dtype=bool)
    locked_u[u_uniq] = True
    locked_v[v_uniq] = True
    rem_mask = ~locked_u[all_u] & ~locked_v[all_v]
    if not bool(rem_mask.any()):
        return sides.pos_rows[u_uniq], sides.neg_rows[v_uniq], d_uniq

    rem_u, rem_v, rem_d, rem_mut = all_u[rem_mask], all_v[rem_mask], all_d[rem_mask], mutual[rem_mask]
    partner = _build_partner_anchors(sides, signed, u_uniq, v_uniq, (rem_u, rem_v))
    tie_u, tie_v, tie_d = _resolve_tied_edges(sides, point_ids, (rem_u, rem_v, rem_d, rem_mut), partner, edges)
    if not tie_u:
        return sides.pos_rows[u_uniq], sides.neg_rows[v_uniq], d_uniq
    pos_all = np.concatenate([sides.pos_rows[u_uniq], sides.pos_rows[np.asarray(tie_u, dtype=np.intp)]])
    neg_all = np.concatenate([sides.neg_rows[v_uniq], sides.neg_rows[np.asarray(tie_v, dtype=np.intp)]])
    return pos_all, neg_all, np.concatenate([d_uniq, np.asarray(tie_d, dtype=np.float64)])


def bilateral_map(  # noqa: PLR0913
    positions: ArrayLike,
    point_ids: ArrayLike,
    *,
    axis: str = "x",
    center: float = 0.0,
    tolerance_m: float = 1e-4,
    edges: ArrayLike | None = None,
) -> dict[str, Any]:
    """Compute deterministic bilateral mirror pairs, midline IDs, and unmatched IDs across `coord[axis] == center`."""
    col = validate_axis(axis)
    center_val = validate_finite_float(center, "center")
    tol_val = validate_finite_float(tolerance_m, "tolerance_m", positive=True)
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC_DIM)
    if not bool(np.isfinite(pos).all()):
        message = "positions must be finite"
        raise ValueError(message)
    ids = np.asarray(point_ids, dtype=np.uint64).reshape(-1)
    n_pts = len(pos)
    if n_pts == 0:
        return {
            "axis": axis,
            "center": center_val,
            "tolerance_m": tol_val,
            "pairs": np.empty((0, _PAIR_COLS), dtype=np.uint64),
            "midline": np.empty(0, dtype=np.uint64),
            "unmatched": np.empty(0, dtype=np.uint64),
            "max_error_m": 0.0,
            "coverage": 1.0,
        }

    signed = pos[:, col] - center_val
    pos_rows = np.asarray(np.flatnonzero(signed > 0.0), dtype=np.intp)
    neg_rows = np.asarray(np.flatnonzero(signed < 0.0), dtype=np.intp)
    pos_m = pos[pos_rows].copy()
    pos_m[:, col] = 2.0 * center_val - pos_m[:, col]
    sides = _SideData(
        pos_rows=pos_rows,
        neg_rows=neg_rows,
        pos_m=pos_m,
        neg_p=pos[neg_rows],
        pos_abs=np.abs(signed[pos_rows]),
        neg_abs=np.abs(signed[neg_rows]),
        tol_m=tol_val,
    )
    edge_arr = None if edges is None else np.asarray(edges, dtype=np.intp).reshape(-1, _PAIR_COLS)
    pair_pos, pair_neg, pair_dists = _match_mutual_nearest(sides, ids, signed, edge_arr)

    if len(pair_pos) > 0:
        pair_ids = np.asarray(np.column_stack((ids[pair_pos], ids[pair_neg])), dtype=np.uint64)
        pair_ids = pair_ids[np.argsort(pair_ids[:, 0])]
        max_error = float(pair_dists.max())
    else:
        pair_ids = np.empty((0, _PAIR_COLS), dtype=np.uint64)
        max_error = 0.0

    paired_mask = np.zeros(n_pts, dtype=bool)
    paired_mask[pair_pos] = True
    paired_mask[pair_neg] = True
    remaining = np.flatnonzero(~paired_mask)
    is_mid = np.abs(signed[remaining]) <= tol_val
    midline_ids = np.asarray(np.sort(ids[remaining[is_mid]]), dtype=np.uint64)
    unmatched_ids = np.asarray(np.sort(ids[remaining[~is_mid]]), dtype=np.uint64)
    coverage = float((_PAIR_COLS * len(pair_ids) + len(midline_ids)) / n_pts)
    return {
        "axis": axis,
        "center": center_val,
        "tolerance_m": tol_val,
        "pairs": pair_ids,
        "midline": midline_ids,
        "unmatched": unmatched_ids,
        "max_error_m": max_error,
        "coverage": coverage,
    }


def _unit_vectors(vectors: NDArray[np.float64], fallback: NDArray[np.float64]) -> NDArray[np.float64]:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    valid = lengths > _NORM_EPS
    unit = np.asarray(np.divide(vectors, lengths, out=np.zeros_like(vectors), where=valid), dtype=np.float64)
    if bool(valid.all()):
        return unit
    fb_len = np.linalg.norm(fallback, axis=-1, keepdims=True)
    fb_valid = fb_len > _NORM_EPS
    fb_default = np.broadcast_to(_FALLBACK_NORMAL, fallback.shape).copy()
    fb_unit = np.asarray(np.divide(fallback, fb_len, out=fb_default, where=fb_valid), dtype=np.float64)
    return np.asarray(np.where(valid, unit, fb_unit), dtype=np.float64)


def _blend_rows(
    orig: NDArray[np.float64],
    target: NDArray[np.float64],
    eff: NDArray[np.float64],
) -> NDArray[np.float64]:
    return np.asarray(
        np.where(eff[:, None] >= 1.0, target, (1.0 - eff[:, None]) * orig + eff[:, None] * target),
        dtype=np.float64,
    )


def _apply_point_side(
    out: NDArray[np.float32],
    rows: NDArray[np.intp],
    cur: NDArray[np.float64],
    mirrored_other: NDArray[np.float64],
    spec: SymmetrySpec,
) -> None:
    active = spec.eff_weights[rows] > 0.0
    if not bool(active.any()):
        return
    dst = rows[active]
    cur_a = cur[active]
    target = 0.5 * (cur_a + mirrored_other[active]) if spec.source == "average" else mirrored_other[active]
    out[dst] = _blend_rows(cur_a, target, spec.eff_weights[dst]).astype(np.float32)


def symmetrize_points(values: NDArray[Any], spec: SymmetrySpec) -> NDArray[np.float32]:
    """Symmetrize 3D point coordinates across `coord[col] == center`, leaving `eff_weights == 0` bit-identical."""
    out: NDArray[np.float32] = np.asarray(values, dtype=np.float32).copy()
    orig = out.astype(np.float64)
    if len(spec.pair_rows) > 0:
        pos_idx, neg_idx = spec.pair_rows[:, 0], spec.pair_rows[:, 1]
        p_pos, p_neg = orig[pos_idx], orig[neg_idx]
        m_pos = p_pos.copy()
        m_pos[:, spec.col] = 2.0 * spec.center - m_pos[:, spec.col]
        m_neg = p_neg.copy()
        m_neg[:, spec.col] = 2.0 * spec.center - m_neg[:, spec.col]
        if spec.source in ("average", "negative"):
            _apply_point_side(out, pos_idx, p_pos, m_neg, spec)
        if spec.source in ("average", "positive"):
            _apply_point_side(out, neg_idx, p_neg, m_pos, spec)

    if len(spec.midline_rows) > 0:
        active_m = spec.eff_weights[spec.midline_rows] > 0.0
        if bool(active_m.any()):
            rows = spec.midline_rows[active_m]
            eff_m = spec.eff_weights[rows]
            cur_col = orig[rows, spec.col]
            out[rows, spec.col] = np.where(
                eff_m >= 1.0, spec.center, (1.0 - eff_m) * cur_col + eff_m * spec.center
            ).astype(np.float32)
    return out


def _apply_vector_side(
    out: NDArray[np.float32],
    rows: NDArray[np.intp],
    vectors: tuple[NDArray[np.float64], NDArray[np.float64]],
    spec: SymmetrySpec,
    *,
    unit: bool,
) -> None:
    active = spec.eff_weights[rows] > 0.0
    if not bool(active.any()):
        return
    cur, mirrored_other = vectors
    dst = rows[active]
    cur_a = cur[active]
    raw_t = 0.5 * (cur_a + mirrored_other[active]) if spec.source == "average" else mirrored_other[active]
    target = _unit_vectors(raw_t, cur_a) if unit else raw_t
    blended = _blend_rows(cur_a, target, spec.eff_weights[dst])
    out[dst] = (_unit_vectors(blended, cur_a) if unit else blended).astype(np.float32)


def symmetrize_vectors(values: NDArray[Any], spec: SymmetrySpec, *, unit: bool = False) -> NDArray[np.float32]:
    """Symmetrize 3D point vectors (morph deltas or unit normals), leaving `eff_weights == 0` bit-identical."""
    out: NDArray[np.float32] = np.asarray(values, dtype=np.float32).copy()
    orig = out.astype(np.float64)
    if len(spec.pair_rows) > 0:
        pos_idx, neg_idx = spec.pair_rows[:, 0], spec.pair_rows[:, 1]
        v_pos, v_neg = orig[pos_idx], orig[neg_idx]
        m_pos = v_pos.copy()
        m_pos[:, spec.col] = -m_pos[:, spec.col]
        m_neg = v_neg.copy()
        m_neg[:, spec.col] = -m_neg[:, spec.col]
        if spec.source in ("average", "negative"):
            _apply_vector_side(out, pos_idx, (v_pos, m_neg), spec, unit=unit)
        if spec.source in ("average", "positive"):
            _apply_vector_side(out, neg_idx, (v_neg, m_pos), spec, unit=unit)

    if len(spec.midline_rows) > 0:
        active_m = spec.eff_weights[spec.midline_rows] > 0.0
        if bool(active_m.any()):
            rows = spec.midline_rows[active_m]
            eff_m = spec.eff_weights[rows]
            blended = orig[rows].copy()
            blended[:, spec.col] = np.where(eff_m >= 1.0, 0.0, (1.0 - eff_m) * blended[:, spec.col])
            out[rows] = (_unit_vectors(blended, orig[rows]) if unit else blended).astype(np.float32)
    return out


def _vertex_partner_arrays(spec: SymmetrySpec) -> tuple[NDArray[np.intp], NDArray[np.int8]]:
    n_pts = len(spec.eff_weights)
    partner_v = np.full(n_pts, -1, dtype=np.intp)
    side_v = np.zeros(n_pts, dtype=np.int8)
    if len(spec.pair_rows) > 0:
        partner_v[spec.pair_rows[:, 0]] = spec.pair_rows[:, 1]
        partner_v[spec.pair_rows[:, 1]] = spec.pair_rows[:, 0]
        side_v[spec.pair_rows[:, 0]] = 1
        side_v[spec.pair_rows[:, 1]] = -1
    if len(spec.midline_rows) > 0:
        partner_v[spec.midline_rows] = spec.midline_rows
    return partner_v, side_v


def _face_signatures(
    corner_points: NDArray[np.intp],
    face_sizes: NDArray[np.int64],
) -> tuple[NDArray[np.int64], list[NDArray[np.intp]], dict[tuple[int, ...], int]]:
    starts = np.asarray(np.cumsum(face_sizes) - face_sizes, dtype=np.int64)
    sig_to_face: dict[tuple[int, ...], int] = {}
    face_verts: list[NDArray[np.intp]] = []
    for f_idx in range(len(face_sizes)):
        verts = corner_points[int(starts[f_idx]) : int(starts[f_idx] + face_sizes[f_idx])]
        face_verts.append(verts)
        sig = tuple(sorted(int(v) for v in verts.tolist()))
        sig_to_face[sig] = -1 if sig in sig_to_face else f_idx
    return starts, face_verts, sig_to_face


def _face_side_sign(
    face_pair: tuple[int, int],
    face_verts: list[NDArray[np.intp]],
    positions: NDArray[np.float64],
    side_v: NDArray[np.int8],
    col: int,
) -> int:
    f_idx, pf = face_pair
    side_sum = int(side_v[face_verts[f_idx]].sum())
    if side_sum != 0:
        return 1 if side_sum > 0 else -1
    diff = float(positions[face_verts[f_idx], col].mean() - positions[face_verts[pf], col].mean())
    if diff != 0.0:
        return 1 if diff > 0.0 else -1
    return 1 if f_idx < pf else -1


def _link_face_corners(
    f_idx: int,
    pf: int,
    face_meta: tuple[NDArray[np.int64], list[NDArray[np.intp]], NDArray[np.float64]],
    links: _CornerLinks,
    col: int,
) -> None:
    starts, face_verts, positions = face_meta
    verts = face_verts[f_idx]
    p_verts = links.partner_v[verts]
    p_start = int(starts[pf])
    p_lookup = {int(v): p_start + k for k, v in enumerate(face_verts[pf].tolist())}
    f_start = int(starts[f_idx])
    f_side = 0 if pf == f_idx else _face_side_sign((f_idx, pf), face_verts, positions, links.side_v, col)
    for k, (v_val, pv_val) in enumerate(zip(verts.tolist(), p_verts.tolist(), strict=True)):
        c_idx = f_start + k
        links.partner_c[c_idx] = p_lookup[int(pv_val)]
        if links.side_v[int(v_val)] == 0 and pf != f_idx:
            links.corner_side[c_idx] = f_side


def _build_corner_links(
    corner_points: NDArray[np.intp],
    face_sizes: NDArray[np.int64],
    positions: NDArray[np.float64],
    spec: SymmetrySpec,
) -> _CornerLinks:
    partner_v, side_v = _vertex_partner_arrays(spec)
    n_corners = len(corner_points)
    links = _CornerLinks(partner_v, side_v, np.full(n_corners, -1, dtype=np.intp), side_v[corner_points].copy())
    if len(face_sizes) == 0 or n_corners == 0:
        return links

    starts, face_verts, sig_to_face = _face_signatures(corner_points, face_sizes)
    face_meta = (starts, face_verts, positions)
    for f_idx, verts in enumerate(face_verts):
        p_verts = partner_v[verts]
        if bool((p_verts < 0).any()):
            continue
        pf = sig_to_face.get(tuple(sorted(int(v) for v in p_verts.tolist())), -1)
        if pf >= 0:
            _link_face_corners(f_idx, pf, face_meta, links, spec.col)
    return links


def _vertex_mean_normals(
    normals: NDArray[np.float64],
    corner_points: NDArray[np.intp],
    n_pts: int,
) -> NDArray[np.float64]:
    sums = np.zeros((n_pts, _VEC_DIM), dtype=np.float64)
    np.add.at(sums, corner_points, normals)
    return _unit_vectors(sums, np.broadcast_to(_FALLBACK_NORMAL, sums.shape))


def _blend_paired_corners(
    buffers: tuple[NDArray[np.float32], NDArray[np.float64]],
    c_pts: NDArray[np.intp],
    links: _CornerLinks,
    spec: SymmetrySpec,
    paired_mask: NDArray[np.bool_],
) -> None:
    out, orig = buffers
    if spec.source == "positive":
        paired_mask = paired_mask & (links.corner_side < 0)
    elif spec.source == "negative":
        paired_mask = paired_mask & (links.corner_side > 0)
    if not bool(paired_mask.any()):
        return

    idx = np.flatnonzero(paired_mask)
    pc_idx = links.partner_c[idx]
    has_pc = pc_idx >= 0
    other = np.empty((len(idx), _VEC_DIM), dtype=np.float64)
    if bool(has_pc.any()):
        other[has_pc] = orig[pc_idx[has_pc]]
    if not bool(has_pc.all()):
        v_mean = _vertex_mean_normals(orig, c_pts, len(spec.eff_weights))
        other[~has_pc] = v_mean[links.partner_v[c_pts[idx[~has_pc]]]]
    other[:, spec.col] = -other[:, spec.col]
    cur = orig[idx]
    raw_target = 0.5 * (cur + other) if spec.source == "average" else other
    target = _unit_vectors(raw_target, cur)
    blended = _blend_rows(cur, target, spec.eff_weights[c_pts[idx]])
    out[idx] = _unit_vectors(blended, cur).astype(np.float32)


def symmetrize_corner_normals(
    normals: NDArray[Any],
    corner_points: ArrayLike,
    face_sizes: ArrayLike,
    positions: ArrayLike,
    spec: SymmetrySpec,
) -> NDArray[np.float32]:
    """Mirror-blend corner normals consistently across matched faces/vertices, preserving `eff_weights == 0`."""
    out: NDArray[np.float32] = np.asarray(normals, dtype=np.float32).copy()
    c_pts = np.asarray(corner_points, dtype=np.intp).reshape(-1)
    if len(out) == 0 or not bool((spec.eff_weights[c_pts] > 0.0).any()):
        return out

    orig = out.astype(np.float64)
    f_sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC_DIM)
    links = _build_corner_links(c_pts, f_sizes, pos, spec)
    eff_c = spec.eff_weights[c_pts]
    active = (eff_c > 0.0) & (links.partner_v[c_pts] >= 0)
    if not bool(active.any()):
        return out

    self_mid = active & (
        (links.partner_c == np.arange(len(c_pts))) | ((links.partner_c < 0) & (links.side_v[c_pts] == 0))
    )
    if bool(self_mid.any()):
        idx = np.flatnonzero(self_mid)
        blended = orig[idx].copy()
        blended[:, spec.col] = np.where(eff_c[idx] >= 1.0, 0.0, (1.0 - eff_c[idx]) * blended[:, spec.col])
        out[idx] = _unit_vectors(blended, orig[idx]).astype(np.float32)

    _blend_paired_corners((out, orig), c_pts, links, spec, active & ~self_mid)
    return out


def symmetry_residual(
    positions: ArrayLike,
    pair_rows: NDArray[np.intp],
    midline_rows: NDArray[np.intp],
    *,
    col: int,
    center: float,
) -> float:
    """Maximum Euclidean mirror residual across matched pairs and midline offsets."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC_DIM)
    max_err = 0.0
    if len(pair_rows) > 0:
        p_pos = pos[pair_rows[:, 0]].copy()
        p_pos[:, col] = 2.0 * center - p_pos[:, col]
        pair_err = float(np.linalg.norm(p_pos - pos[pair_rows[:, 1]], axis=1).max())
        max_err = max(max_err, pair_err)
    if len(midline_rows) > 0:
        mid_err = float(np.abs(pos[midline_rows, col] - center).max())
        max_err = max(max_err, mid_err)
    return max_err
