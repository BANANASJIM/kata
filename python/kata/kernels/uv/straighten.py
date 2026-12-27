"""Pinned seam/midline straightening with harmonic displacement and flip-free SLIM relaxation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.uv.islands import AREA_EPS, IslandData, count_flipped

if TYPE_CHECKING:
    from numpy.typing import NDArray

_NORM_EPS = 1e-12
_DET_EPS = 1e-15
_ENERGY_TOL = 1e-10
_STEP_MIN = 1e-8
_CONT_STEP_MIN = 1e-4
_PCG_DENOM_EPS = 1e-30
_TURN_COS_LIMIT = 0.5  # 60 deg sharp corner break
_DENSE_SOLVE_LIMIT = 512
_PCG_MAX_ITERS = 400
_PCG_TOL = 1e-9
_SLIM_ITERS = 12
_CONTINUATION_STAGES = 8
_LINE_SEARCH_STEPS = 12
_PAIR_LEN = 2
_CHAIN_DEGREE = 2


@dataclass(frozen=True, slots=True)
class _SparseSPD:
    n_free: int
    diag: NDArray[np.float64]
    rows: NDArray[np.intp]
    cols: NDArray[np.intp]
    vals: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _TriGrad:
    triangles: NDArray[np.intp]
    areas: NDArray[np.float64]
    gx: NDArray[np.float64]
    gy: NDArray[np.float64]


def _walk_open_chains(adj: dict[int, list[int]]) -> list[list[int]]:
    visited: set[tuple[int, int]] = set()
    raw_chains: list[list[int]] = []

    def _walk(start: int, nxt: int) -> list[int]:
        chain = [start, nxt]
        visited.add((min(start, nxt), max(start, nxt)))
        prev, cur = start, nxt
        while len(adj[cur]) == _CHAIN_DEGREE and cur != start:
            a, b = adj[cur]
            cand = b if a == prev else a
            ekey = (min(cur, cand), max(cur, cand))
            if ekey in visited:
                break
            visited.add(ekey)
            chain.append(cand)
            prev, cur = cur, cand
        return chain

    for v in sorted(adj):
        if len(adj[v]) != _CHAIN_DEGREE:
            for nb in adj[v]:
                ekey = (min(v, nb), max(v, nb))
                if ekey not in visited:
                    raw_chains.append(_walk(v, nb))
    return raw_chains


def _split_sharp_corners(uvs: NDArray[np.float64], raw_chains: list[list[int]]) -> list[list[int]]:
    chains: list[list[int]] = []
    for chain in raw_chains:
        if len(chain) < _PAIR_LEN or chain[0] == chain[-1]:
            continue
        cur_seg = [chain[0]]
        for idx in range(1, len(chain) - 1):
            cur_seg.append(chain[idx])
            d0 = uvs[chain[idx]] - uvs[chain[idx - 1]]
            d1 = uvs[chain[idx + 1]] - uvs[chain[idx]]
            n0, n1 = float(np.linalg.norm(d0)), float(np.linalg.norm(d1))
            if n0 > _NORM_EPS and n1 > _NORM_EPS and float(np.dot(d0, d1)) / (n0 * n1) < _TURN_COS_LIMIT:
                chains.append(cur_seg)
                cur_seg = [chain[idx]]
        cur_seg.append(chain[-1])
        if len(cur_seg) >= _PAIR_LEN:
            chains.append(cur_seg)
    return chains


def _extract_local_chains(
    island: IslandData,
    target_edges: set[tuple[int, int]],
) -> tuple[list[list[int]], set[tuple[int, int]]]:
    """Extract maximal unbranched open local vertex chains belonging to `target_edges`."""
    edge_face_count: dict[tuple[int, int], int] = {}
    local_target: set[tuple[int, int]] = set()
    for poly in island.polygons:
        sz = len(poly)
        for k in range(sz):
            a, b = poly[k], poly[(k + 1) % sz]
            lkey = (a, b) if a < b else (b, a)
            edge_face_count[lkey] = edge_face_count.get(lkey, 0) + 1
            oa, ob = int(island.orig_points[a]), int(island.orig_points[b])
            if ((oa, ob) if oa < ob else (ob, oa)) in target_edges:
                local_target.add(lkey)

    if not local_target:
        return [], set()

    adj: dict[int, list[int]] = {}
    for a, b in sorted(local_target):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    chains = _split_sharp_corners(island.uvs, _walk_open_chains(adj))
    boundary_edges = {k for k, cnt in edge_face_count.items() if cnt == 1}
    return chains, boundary_edges


def _chain_arc_lengths(positions: NDArray[np.float64], chain: list[int]) -> NDArray[np.float64]:
    pts = positions[np.asarray(chain, dtype=np.intp)]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _is_boundary_chain(chain: list[int], boundary_edges: set[tuple[int, int]]) -> bool:
    return all((min(a, b), max(a, b)) in boundary_edges for a, b in itertools.pairwise(chain))


def _record_chain_pin(
    chain: list[int],
    axis_fixed: int,
    const_val: float,
    *,
    along_vals: NDArray[np.float64] | None,
    pins: tuple[dict[int, list[float]], dict[int, list[float]]],
) -> None:
    pins_u, pins_v = pins
    fixed_map = pins_u if axis_fixed == 0 else pins_v
    along_map = pins_v if axis_fixed == 0 else pins_u
    for k, v_idx in enumerate(chain):
        fixed_map.setdefault(v_idx, []).append(const_val)
        if along_vals is not None:
            along_map.setdefault(v_idx, []).append(float(along_vals[k]))


def _group_boundary_chains(
    island: IslandData,
    chains: list[list[int]],
    boundary_edges: set[tuple[int, int]],
) -> tuple[dict[tuple[int, ...], list[list[int]]], list[list[int]]]:
    sig_groups: dict[tuple[int, ...], list[list[int]]] = {}
    solo_chains: list[list[int]] = []
    for chain in chains:
        if not _is_boundary_chain(chain, boundary_edges):
            solo_chains.append(chain)
            continue
        orig_seq = tuple(int(island.orig_points[v]) for v in chain)
        rev_seq = orig_seq[::-1]
        if orig_seq in sig_groups:
            sig_groups[orig_seq].append(chain)
        elif rev_seq in sig_groups:
            sig_groups[rev_seq].append(chain[::-1])
        else:
            sig_groups[orig_seq] = [chain]
    return sig_groups, solo_chains


def _compute_pin_targets(
    island: IslandData,
    chains: list[list[int]],
    boundary_edges: set[tuple[int, int]],
) -> tuple[dict[int, float], dict[int, float]]:
    """Compute straight axis-aligned pin targets `(u_pins, v_pins)` for all selected chains."""
    sig_groups, solo_chains = _group_boundary_chains(island, chains, boundary_edges)
    pins_u: dict[int, list[float]] = {}
    pins_v: dict[int, list[float]] = {}

    for group in sig_groups.values():
        mean_delta = np.mean([island.uvs[ch[-1]] - island.uvs[ch[0]] for ch in group], axis=0)
        if float(np.linalg.norm(mean_delta)) <= _NORM_EPS:
            continue
        arc = _chain_arc_lengths(island.positions, group[0])
        if float(arc[-1]) <= _NORM_EPS:
            continue
        axis_fixed = 0 if abs(float(mean_delta[1])) >= abs(float(mean_delta[0])) else 1
        axis_along = 1 - axis_fixed
        sign = 1.0 if float(mean_delta[axis_along]) >= 0.0 else -1.0
        # Match along-seam coordinates across opposite sides of the same 3D seam so stripes wrap cleanly.
        mid_along = float(np.mean([island.uvs[ch, axis_along].mean() for ch in group]))
        along_vals = mid_along + sign * (arc - 0.5 * float(arc[-1]))
        for ch in group:
            const_val = float(island.uvs[ch, axis_fixed].mean())
            _record_chain_pin(ch, axis_fixed, const_val, along_vals=along_vals, pins=(pins_u, pins_v))

    for ch in solo_chains:
        delta = island.uvs[ch[-1]] - island.uvs[ch[0]]
        if float(np.linalg.norm(delta)) <= _NORM_EPS:
            continue
        axis_fixed = 0 if abs(float(delta[1])) >= abs(float(delta[0])) else 1
        const_val = float(island.uvs[ch, axis_fixed].mean())
        # Interior chains (e.g. midlines) pin only their transverse coordinate to avoid vertical distortion.
        _record_chain_pin(ch, axis_fixed, const_val, along_vals=None, pins=(pins_u, pins_v))

    return (
        {v: float(np.mean(vals)) for v, vals in pins_u.items()},
        {v: float(np.mean(vals)) for v, vals in pins_v.items()},
    )


def _mesh_edge_weights(island: IslandData) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Unique undirected mesh edges with strictly positive inverse-length weights."""
    edge_set: set[tuple[int, int]] = set()
    for t0, t1, t2 in island.triangles.tolist():
        for a, b in ((t0, t1), (t1, t2), (t2, t0)):
            if a != b:
                edge_set.add((a, b) if a < b else (b, a))
    if not edge_set:
        empty_i = np.empty(0, dtype=np.intp)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    arr = np.asarray(sorted(edge_set), dtype=np.intp)
    u, v = arr[:, 0], arr[:, 1]
    lengths = np.linalg.norm(island.positions[v] - island.positions[u], axis=1)
    weights = 1.0 / np.maximum(lengths, 1e-6)
    return u, v, weights


def _solve_spd_sparse(system: _SparseSPD, rhs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve SPD system `A x = rhs` directly for small systems or with Jacobi-PCG for large systems."""
    if system.n_free == 0:
        return np.empty(0, dtype=np.float64)
    if system.n_free <= _DENSE_SOLVE_LIMIT:
        mat = np.diag(system.diag)
        if len(system.rows) > 0:
            np.add.at(mat, (system.rows, system.cols), system.vals)
        return np.asarray(np.linalg.solve(mat, rhs), dtype=np.float64)

    inv_diag = 1.0 / np.maximum(system.diag, _NORM_EPS)
    x = np.zeros(system.n_free, dtype=np.float64)
    r = rhs.copy()
    z = inv_diag * r
    p = z.copy()
    rz = float(np.dot(r, z))
    rhs_norm = max(float(np.linalg.norm(rhs)), _DET_EPS)
    for _ in range(_PCG_MAX_ITERS):
        if float(np.linalg.norm(r)) <= _PCG_TOL * rhs_norm:
            break
        ap = system.diag * p
        if len(system.rows) > 0:
            np.add.at(ap, system.rows, system.vals * p[system.cols])
        denom = float(np.dot(p, ap))
        if denom <= _PCG_DENOM_EPS:
            break
        alpha = rz / denom
        x += alpha * p
        r -= alpha * ap
        z = inv_diag * r
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / max(rz, _PCG_DENOM_EPS)) * p
        rz = rz_new
    return x


def _harmonic_coordinate_solve(
    edges: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]],
    base_coord: NDArray[np.float64],
    pins: dict[int, float],
) -> NDArray[np.float64]:
    """Solve harmonic displacement `L_FF dx_F = -L_FP (pin - base)` keeping pinned vertices fixed."""
    if not pins:
        return base_coord.copy()
    u_edges, v_edges, w_edges = edges
    n_verts = len(base_coord)
    pinned_mask = np.zeros(n_verts, dtype=bool)
    delta_full = np.zeros(n_verts, dtype=np.float64)
    for v_idx, target in pins.items():
        pinned_mask[v_idx] = True
        delta_full[v_idx] = target - float(base_coord[v_idx])

    free_idx = np.flatnonzero(~pinned_mask)
    if len(free_idx) == 0:
        return base_coord + delta_full

    free_pos = np.full(n_verts, -1, dtype=np.intp)
    free_pos[free_idx] = np.arange(len(free_idx), dtype=np.intp)
    n_free = len(free_idx)

    diag = np.full(n_free, _NORM_EPS, dtype=np.float64)
    rhs = np.zeros(n_free, dtype=np.float64)
    fu = free_pos[u_edges]
    fv = free_pos[v_edges]

    u_free, v_free = fu >= 0, fv >= 0
    if bool(u_free.any()):
        np.add.at(diag, fu[u_free], w_edges[u_free])
    if bool(v_free.any()):
        np.add.at(diag, fv[v_free], w_edges[v_free])

    up_mask = u_free & (~v_free)
    if bool(up_mask.any()):
        np.add.at(rhs, fu[up_mask], w_edges[up_mask] * delta_full[v_edges[up_mask]])
    vp_mask = v_free & (~u_free)
    if bool(vp_mask.any()):
        np.add.at(rhs, fv[vp_mask], w_edges[vp_mask] * delta_full[u_edges[vp_mask]])

    ff_mask = u_free & v_free
    r_ff = np.concatenate([fu[ff_mask], fv[ff_mask]])
    c_ff = np.concatenate([fv[ff_mask], fu[ff_mask]])
    val_ff = np.concatenate([-w_edges[ff_mask], -w_edges[ff_mask]])

    delta_free = _solve_spd_sparse(_SparseSPD(n_free, diag, r_ff, c_ff, val_ff), rhs)
    out = base_coord + delta_full
    out[free_idx] += delta_free
    return out


def _triangle_local_gradients(positions: NDArray[np.float64], triangles: NDArray[np.intp]) -> _TriGrad:
    """Return shape-function gradients `(T, 3)` in each triangle's orthonormal 2D frame."""
    p0 = positions[triangles[:, 0]]
    p1 = positions[triangles[:, 1]]
    p2 = positions[triangles[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    x1 = np.linalg.norm(e1, axis=1)
    two_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    safe_x1 = np.maximum(x1, _NORM_EPS)
    safe_ta = np.maximum(two_area, _NORM_EPS)
    proj = np.einsum("ij,ij->i", e1, e2) / safe_x1
    a1, b1, b2 = 1.0 / safe_x1, -proj / safe_ta, safe_x1 / safe_ta
    valid = (x1 > _NORM_EPS) & (two_area > AREA_EPS)
    areas = np.where(valid, 0.5 * two_area, 0.0)
    gx = np.where(valid[:, None], np.stack([-a1, a1, np.zeros_like(a1)], axis=1), 0.0)
    gy = np.where(valid[:, None], np.stack([-(b1 + b2), b1, b2], axis=1), 0.0)
    return _TriGrad(triangles, areas, gx, gy)


def _symmetric_dirichlet_energy(
    uv_cart: NDArray[np.float64],
    tri_grad: _TriGrad,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute Symmetric Dirichlet energy, polar rotations `(T, 2, 2)`, and isotropic weights `(T,)`."""
    tri_u = uv_cart[tri_grad.triangles, 0]
    tri_v = uv_cart[tri_grad.triangles, 1]
    j00 = np.einsum("ij,ij->i", tri_grad.gx, tri_u)
    j01 = np.einsum("ij,ij->i", tri_grad.gy, tri_u)
    j10 = np.einsum("ij,ij->i", tri_grad.gx, tri_v)
    j11 = np.einsum("ij,ij->i", tri_grad.gy, tri_v)
    det = j00 * j11 - j01 * j10
    valid = tri_grad.areas > 0.0
    if bool(np.any(valid & (det <= _DET_EPS))):
        return float("inf"), np.empty((0, 2, 2)), np.empty(0)

    e_val, f_val = 0.5 * (j00 + j11), 0.5 * (j00 - j11)
    g_val, h_val = 0.5 * (j10 + j01), 0.5 * (j10 - j01)
    q, r = np.hypot(e_val, h_val), np.hypot(f_val, g_val)
    s1 = np.maximum(q + r, _STEP_MIN)
    s2 = np.maximum(q - r, _STEP_MIN)
    energy = float(np.dot(tri_grad.areas, 0.5 * (s1**2 + s2**2 + 1.0 / (s1**2) + 1.0 / (s2**2))))

    theta = np.arctan2(h_val, e_val)
    ct, st = np.cos(theta), np.sin(theta)
    rot = np.empty((len(tri_grad.triangles), 2, 2), dtype=np.float64)
    rot[:, 0, 0], rot[:, 0, 1] = ct, -st
    rot[:, 1, 0], rot[:, 1, 1] = st, ct
    weights = tri_grad.areas * (1.0 + 0.5 * (1.0 / (s1**4) + 1.0 / (s2**4)))
    return energy, rot, weights


def _max_flip_free_step(
    uv_cart: NDArray[np.float64],
    direction: NDArray[np.float64],
    triangles: NDArray[np.intp],
) -> float:
    """Exact maximum `t in [0, 1]` before any triangle flips (`det(U + t D) <= 0`)."""
    p0 = uv_cart[triangles[:, 0]]
    p1 = uv_cart[triangles[:, 1]] - p0
    p2 = uv_cart[triangles[:, 2]] - p0
    d0 = direction[triangles[:, 0]]
    d1 = direction[triangles[:, 1]] - d0
    d2 = direction[triangles[:, 2]] - d0

    c_term = p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]
    b_term = (p1[:, 0] * d2[:, 1] - p1[:, 1] * d2[:, 0]) + (d1[:, 0] * p2[:, 1] - d1[:, 1] * p2[:, 0])
    a_term = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]

    t_min = 1.0
    pos_c = c_term > _DET_EPS
    lin = pos_c & (np.abs(a_term) <= _DET_EPS) & (b_term < -_DET_EPS)
    if bool(lin.any()):
        t_min = min(t_min, float(np.min(-c_term[lin] / b_term[lin])))

    quad = pos_c & (np.abs(a_term) > _DET_EPS)
    if bool(quad.any()):
        aq, bq, cq = a_term[quad], b_term[quad], c_term[quad]
        disc = bq * bq - 4.0 * aq * cq
        real = disc >= 0.0
        if bool(real.any()):
            sq = np.sqrt(disc[real])
            ar, br = aq[real], bq[real]
            for roots in ((-br - sq) / (2.0 * ar), (-br + sq) / (2.0 * ar)):
                pos_r = roots[roots > 0.0]
                if len(pos_r) > 0:
                    t_min = min(t_min, float(pos_r.min()))
    return max(0.0, min(1.0, t_min))


def _solve_slim_coord(
    tri_grad: _TriGrad,
    tri_weights: NDArray[np.float64],
    target_grad: NDArray[np.float64],
    cur_coord: NDArray[np.float64],
    pinned_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """One local-global SLIM linear solve for a single UV coordinate keeping `pinned_mask` fixed."""
    n_verts = len(cur_coord)
    free_idx = np.flatnonzero(~pinned_mask)
    if len(free_idx) == 0:
        return cur_coord.copy()
    free_pos = np.full(n_verts, -1, dtype=np.intp)
    free_pos[free_idx] = np.arange(len(free_idx), dtype=np.intp)
    n_free = len(free_idx)

    diag = np.full(n_free, _NORM_EPS, dtype=np.float64)
    rhs = np.zeros(n_free, dtype=np.float64)
    row_list: list[NDArray[np.intp]] = []
    col_list: list[NDArray[np.intp]] = []
    val_list: list[NDArray[np.float64]] = []

    for a in range(3):
        va = tri_grad.triangles[:, a]
        fa = free_pos[va]
        a_free = fa >= 0
        if not bool(a_free.any()):
            continue
        rhs_a = tri_weights * (tri_grad.gx[:, a] * target_grad[:, 0] + tri_grad.gy[:, a] * target_grad[:, 1])
        np.add.at(rhs, fa[a_free], rhs_a[a_free])
        for b in range(3):
            vb = tri_grad.triangles[:, b]
            fb = free_pos[vb]
            kab = tri_weights * (tri_grad.gx[:, a] * tri_grad.gx[:, b] + tri_grad.gy[:, a] * tri_grad.gy[:, b])
            if a == b:
                np.add.at(diag, fa[a_free], kab[a_free])
            else:
                both = a_free & (fb >= 0)
                if bool(both.any()):
                    row_list.append(fa[both])
                    col_list.append(fb[both])
                    val_list.append(kab[both])
                fp = a_free & (fb < 0)
                if bool(fp.any()):
                    np.add.at(rhs, fa[fp], -kab[fp] * cur_coord[vb[fp]])

    rows = np.concatenate(row_list) if row_list else np.empty(0, dtype=np.intp)
    cols = np.concatenate(col_list) if col_list else np.empty(0, dtype=np.intp)
    vals = np.concatenate(val_list) if val_list else np.empty(0, dtype=np.float64)
    sol = _solve_spd_sparse(_SparseSPD(n_free, diag, rows, cols, vals), rhs)
    out = cur_coord.copy()
    out[free_idx] = sol
    return out


def _pinned_slim_relax(
    island: IslandData,
    uvs_init: NDArray[np.float64],
    pin_mask_u: NDArray[np.bool_],
    pin_mask_v: NDArray[np.bool_],
    *,
    iterations: int = _SLIM_ITERS,
) -> NDArray[np.float64]:
    """Flip-free Symmetric Dirichlet relaxation holding pinned coordinates fixed."""
    if len(island.triangles) == 0 or iterations <= 0:
        return uvs_init.copy()
    # Convert Kata V-down to Cartesian V-up so unflipped triangles have positive det(J).
    uv_cart = np.column_stack([uvs_init[:, 0], -uvs_init[:, 1]])
    tri_grad = _triangle_local_gradients(island.positions, island.triangles)
    energy, rot, weights = _symmetric_dirichlet_energy(uv_cart, tri_grad)
    if not math.isfinite(energy):
        return uvs_init.copy()

    for _ in range(iterations):
        next_u = _solve_slim_coord(tri_grad, weights, rot[:, 0, :], uv_cart[:, 0], pin_mask_u)
        next_v = _solve_slim_coord(tri_grad, weights, rot[:, 1, :], uv_cart[:, 1], pin_mask_v)
        direction = np.column_stack([next_u - uv_cart[:, 0], next_v - uv_cart[:, 1]])
        if float(np.linalg.norm(direction)) <= _ENERGY_TOL:
            break
        t_flip = _max_flip_free_step(uv_cart, direction, island.triangles)
        if t_flip <= _STEP_MIN:
            break
        step = min(1.0, 0.9 * t_flip)
        improved = False
        for _ in range(_LINE_SEARCH_STEPS):
            cand = uv_cart + step * direction
            cand_e, cand_rot, cand_w = _symmetric_dirichlet_energy(cand, tri_grad)
            if cand_e < energy - _ENERGY_TOL:
                uv_cart, energy, rot, weights = cand, cand_e, cand_rot, cand_w
                improved = True
                break
            step *= 0.5
        if not improved:
            break

    return np.column_stack([uv_cart[:, 0], -uv_cart[:, 1]])


def straighten_island_uvs(
    island: IslandData,
    target_edges: set[tuple[int, int]],
    *,
    iterations: int = _SLIM_ITERS,
) -> tuple[NDArray[np.float64], int, bool]:
    """Straighten selected seam/midline chains on `island` while keeping zero triangle flips.

    Returns `(uvs, straightened_chains, fell_back_partial)`.
    """
    chains, boundary_edges = _extract_local_chains(island, target_edges)
    if not chains:
        return island.uvs.copy(), 0, False

    pins_u, pins_v = _compute_pin_targets(island, chains, boundary_edges)
    if not pins_u and not pins_v:
        return island.uvs.copy(), 0, False

    n_verts = len(island.positions)
    edges = _mesh_edge_weights(island)
    u_harm = _harmonic_coordinate_solve(edges, island.uvs[:, 0], pins_u)
    v_harm = _harmonic_coordinate_solve(edges, island.uvs[:, 1], pins_v)
    uv_harm = np.column_stack([u_harm, v_harm])

    pin_mask_u = np.zeros(n_verts, dtype=bool)
    pin_mask_v = np.zeros(n_verts, dtype=bool)
    for idx in pins_u:
        pin_mask_u[idx] = True
    for idx in pins_v:
        pin_mask_v[idx] = True

    if count_flipped(uv_harm, island.triangles) == 0:
        relaxed = _pinned_slim_relax(island, uv_harm, pin_mask_u, pin_mask_v, iterations=iterations)
        return relaxed, len(chains), False

    # Flip-free continuation when a large seam bend flips under one-shot harmonic projection.
    uv_cur = island.uvs.copy()
    reached_full = False
    for _ in range(_CONTINUATION_STAGES):
        u_goal = _harmonic_coordinate_solve(edges, uv_cur[:, 0], pins_u)
        v_goal = _harmonic_coordinate_solve(edges, uv_cur[:, 1], pins_v)
        goal = np.column_stack([u_goal, v_goal])
        if count_flipped(goal, island.triangles) == 0:
            uv_cur = _pinned_slim_relax(island, goal, pin_mask_u, pin_mask_v, iterations=iterations)
            reached_full = True
            break
        cur_cart = np.column_stack([uv_cur[:, 0], -uv_cur[:, 1]])
        dir_cart = np.column_stack([goal[:, 0] - uv_cur[:, 0], -(goal[:, 1] - uv_cur[:, 1])])
        t_safe = 0.85 * _max_flip_free_step(cur_cart, dir_cart, island.triangles)
        if t_safe <= _CONT_STEP_MIN:
            break
        uv_step = uv_cur + t_safe * (goal - uv_cur)
        uv_cur = _pinned_slim_relax(island, uv_step, pin_mask_u, pin_mask_v, iterations=3)

    return uv_cur, len(chains), not reached_full


_MERIDIAN_COS_THRESH = 0.8
_MERIDIAN_WEIGHT = 200.0


def _meridian_polygon_edge_weights(
    island: IslandData,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Polygon-edge weights (no triangulation diagonals) enforcing constant-U meridians on tapered tubes.

    Longitudinal meridian edges (`|dv| / ||duv|| > 0.8` in the aligned initial unwrap) receive strong
    coupling so meridians stay at constant U despite bending/taper, while circumferential ring edges
    use taper-invariant inverse relative 3D length so circumferential spacing stays metric without
    splitting at interior 3-/5-valent poles.
    """
    edge_set: set[tuple[int, int]] = set()
    for poly in island.polygons:
        sz = len(poly)
        for k in range(sz):
            a, b = poly[k], poly[(k + 1) % sz]
            if a != b:
                edge_set.add((a, b) if a < b else (b, a))
    if not edge_set:
        empty_i = np.empty(0, dtype=np.intp)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)

    arr = np.asarray(sorted(edge_set), dtype=np.intp)
    u_idx, v_idx = arr[:, 0], arr[:, 1]
    duv = np.abs(island.uvs[v_idx] - island.uvs[u_idx])
    uv_len = np.hypot(duv[:, 0], duv[:, 1])
    cos_v = np.divide(duv[:, 1], uv_len, out=np.zeros_like(uv_len), where=uv_len > _NORM_EPS)
    is_meridian = cos_v > _MERIDIAN_COS_THRESH

    len_3d = np.maximum(np.linalg.norm(island.positions[v_idx] - island.positions[u_idx], axis=1), 1e-6)
    n_verts = len(island.positions)
    ring_sum = np.zeros(n_verts, dtype=np.float64)
    ring_cnt = np.zeros(n_verts, dtype=np.float64)
    ring_mask = ~is_meridian
    if bool(ring_mask.any()):
        np.add.at(ring_sum, u_idx[ring_mask], len_3d[ring_mask])
        np.add.at(ring_sum, v_idx[ring_mask], len_3d[ring_mask])
        np.add.at(ring_cnt, u_idx[ring_mask], 1.0)
        np.add.at(ring_cnt, v_idx[ring_mask], 1.0)
    fallback_len = float(np.mean(len_3d[ring_mask])) if bool(ring_mask.any()) else float(np.mean(len_3d))
    local_scale = np.divide(ring_sum, ring_cnt, out=np.full(n_verts, fallback_len), where=ring_cnt > 0.0)
    edge_scale = 0.5 * (local_scale[u_idx] + local_scale[v_idx])
    ring_w = np.clip(edge_scale / len_3d, 0.25, 4.0)

    weights = np.where(is_meridian, _MERIDIAN_WEIGHT, ring_w)
    return u_idx, v_idx, weights


def _find_cylindrical_seam_chains(
    island: IslandData,
    target_edges: set[tuple[int, int]],
) -> tuple[list[int], list[int], list[tuple[int, int]]] | None:
    """Locate opposing left/right longitudinal seam chains and matched 3D vertex pairs."""
    chains, boundary_edges = _extract_local_chains(island, target_edges)
    if not chains:
        return None
    sig_groups, _ = _group_boundary_chains(island, chains, boundary_edges)

    paired_groups = [group for group in sig_groups.values() if len(group) == _PAIR_LEN]
    if paired_groups:
        # Choose the longest paired cut seam (in 3D arc length) as the primary cylinder slit.
        best_group = max(paired_groups, key=lambda g: float(_chain_arc_lengths(island.positions, g[0])[-1]))
        ch_a, ch_b = best_group[0], best_group[1]
        if float(island.uvs[ch_a, 0].mean()) <= float(island.uvs[ch_b, 0].mean()):
            left_ch, right_ch = ch_a, ch_b
        else:
            left_ch, right_ch = ch_b, ch_a
        matched = list(zip(left_ch, right_ch, strict=True))
        return left_ch, right_ch, matched

    # Fallback for two-seam half-tube panels: pick two opposing near-vertical boundary chains.
    vertical = [
        ch
        for ch in chains
        if _is_boundary_chain(ch, boundary_edges)
        and abs(float(island.uvs[ch[-1], 1] - island.uvs[ch[0], 1]))
        >= abs(float(island.uvs[ch[-1], 0] - island.uvs[ch[0], 0]))
    ]
    if len(vertical) >= _PAIR_LEN:
        vertical.sort(key=lambda ch: float(island.uvs[ch, 0].mean()))
        return vertical[0], vertical[-1], []
    return None


def _weld_seam_dofs(n_verts: int, matched_seam_pairs: list[tuple[int, int]]) -> tuple[NDArray[np.intp], int]:
    parent = list(range(n_verts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in matched_seam_pairs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    dof_map = np.empty(n_verts, dtype=np.intp)
    root_to_dof: dict[int, int] = {}
    for v in range(n_verts):
        dof_map[v] = root_to_dof.setdefault(_find(v), len(root_to_dof))
    return dof_map, len(root_to_dof)


def _solve_poisson_v_with_seam_weld(
    tri_grad: _TriGrad,
    target_gv: NDArray[np.float64],
    n_verts: int,
    matched_seam_pairs: list[tuple[int, int]],
) -> NDArray[np.float64]:
    """Solve `min sum_T A_T ||grad_T(v) - target_gv(T)||^2` welding matched `(v_L, v_R)` seam DOFs."""
    dof_map, n_dofs = _weld_seam_dofs(n_verts, matched_seam_pairs)
    if n_dofs <= 1:
        return np.zeros(n_verts, dtype=np.float64)

    # Pin DOF 0 at v = 0 to remove translational gauge freedom.
    n_free = n_dofs - 1
    diag = np.full(n_free, _NORM_EPS, dtype=np.float64)
    rhs = np.zeros(n_free, dtype=np.float64)
    row_list: list[NDArray[np.intp]] = []
    col_list: list[NDArray[np.intp]] = []
    val_list: list[NDArray[np.float64]] = []

    tri_w = tri_grad.areas
    for a in range(3):
        da = dof_map[tri_grad.triangles[:, a]] - 1
        a_free = da >= 0
        if not bool(a_free.any()):
            continue
        rhs_a = tri_w * (tri_grad.gx[:, a] * target_gv[:, 0] + tri_grad.gy[:, a] * target_gv[:, 1])
        np.add.at(rhs, da[a_free], rhs_a[a_free])
        for b in range(3):
            db = dof_map[tri_grad.triangles[:, b]] - 1
            kab = tri_w * (tri_grad.gx[:, a] * tri_grad.gx[:, b] + tri_grad.gy[:, a] * tri_grad.gy[:, b])
            same = a_free & (da == db)
            np.add.at(diag, da[same], kab[same])
            diff = a_free & (db >= 0) & (da != db)
            if bool(diff.any()):
                row_list.append(da[diff])
                col_list.append(db[diff])
                val_list.append(kab[diff])

    rows = np.concatenate(row_list) if row_list else np.empty(0, dtype=np.intp)
    cols = np.concatenate(col_list) if col_list else np.empty(0, dtype=np.intp)
    vals = np.concatenate(val_list) if val_list else np.empty(0, dtype=np.float64)
    sol_free = _solve_spd_sparse(_SparseSPD(n_free, diag, rows, cols, vals), rhs)

    dof_vals = np.zeros(n_dofs, dtype=np.float64)
    dof_vals[1:] = sol_free
    v_out = dof_vals[dof_map]
    v_out -= float(v_out.min())
    return v_out


def straighten_cylindrical_uvs(
    island: IslandData,
    target_edges: set[tuple[int, int]],
    *,
    iterations: int = _SLIM_ITERS,
) -> tuple[NDArray[np.float64], int, bool]:
    """Metric-orthogonal cylindrical unwrap: harmonic constant-U meridians + tangent-orthogonal least-squares V.

    Keeps meridians aligned vertically (`< 3 deg` drift) across tapered tubular shells without splitting
    at interior 3-/5-valent poles, while welding V across paired longitudinal seams.
    Returns `(uvs, straightened_chains, fell_back_partial)`.
    """
    found = _find_cylindrical_seam_chains(island, target_edges)
    if found is None or len(island.triangles) == 0:
        return island.uvs.copy(), 0, False

    left_ch, right_ch, matched = found
    n_verts = len(island.positions)
    pins_u: dict[int, float] = dict.fromkeys(left_ch, 0.0)
    for v in right_ch:
        pins_u[v] = 1.0

    merid_edges = _meridian_polygon_edge_weights(island)
    u_unit = _harmonic_coordinate_solve(merid_edges, np.zeros(n_verts, dtype=np.float64), pins_u)

    tri_grad = _triangle_local_gradients(island.positions, island.triangles)
    tri_u = u_unit[tri_grad.triangles]
    gu_x = np.einsum("ij,ij->i", tri_grad.gx, tri_u)
    gu_y = np.einsum("ij,ij->i", tri_grad.gy, tri_u)
    gu_norm = np.hypot(gu_x, gu_y)
    valid = (tri_grad.areas > 0.0) & (gu_norm > _NORM_EPS)
    if not bool(valid.any()):
        return island.uvs.copy(), 0, True

    # Area-weighted geometric mean 3D circumference balances anisotropy symmetrically across tapered ends.
    circ_t = 1.0 / gu_norm[valid]
    w_valid = tri_grad.areas[valid]
    u_span = math.exp(float(np.dot(w_valid, np.log(circ_t)) / max(float(w_valid.sum()), AREA_EPS)))
    u_metric = u_unit * u_span

    # Unit-length tangent-orthogonal V gradient in Kata top-left V-down convention:
    # det([g_u; -g_v]) > 0  <=>  g_v = (+g_u.y, -g_u.x) / ||g_u||.
    safe_norm = np.where(valid, gu_norm, 1.0)
    target_gv = np.column_stack(
        [
            np.where(valid, gu_y / safe_norm, 0.0),
            np.where(valid, -gu_x / safe_norm, 0.0),
        ]
    )
    v_metric = _solve_poisson_v_with_seam_weld(tri_grad, target_gv, n_verts, matched)
    uv_cyl = np.column_stack([u_metric, v_metric])

    if count_flipped(uv_cyl, island.triangles) == 0:
        return uv_cyl, _PAIR_LEN, False

    # Flip-free continuation holding U fixed if extreme poles or concavity caused local triangle inversions.
    uv_cur = island.uvs.copy()
    pin_mask_u = np.ones(n_verts, dtype=bool)
    pin_mask_v = np.zeros(n_verts, dtype=bool)
    for _ in range(_CONTINUATION_STAGES):
        cur_cart = np.column_stack([uv_cur[:, 0], -uv_cur[:, 1]])
        dir_cart = np.column_stack([uv_cyl[:, 0] - uv_cur[:, 0], -(uv_cyl[:, 1] - uv_cur[:, 1])])
        t_safe = 0.85 * _max_flip_free_step(cur_cart, dir_cart, island.triangles)
        if t_safe <= _CONT_STEP_MIN:
            break
        uv_step = uv_cur + t_safe * (uv_cyl - uv_cur)
        uv_cur = _pinned_slim_relax(island, uv_step, pin_mask_u, pin_mask_v, iterations=min(iterations, 4))
    return uv_cur, _PAIR_LEN, True
