"""Pure-array watertight enclosing shell construction, fairing, refinement, and enclosure expansion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_TRI = 3
_MANIFOLD_MAX = 2
_AREA_EPS = 1e-18
_NORM_EPS = 1e-12
_TAUBIN_LAMBDA = 0.33
_TAUBIN_MU = -0.34
_MITER_MIN_COS = 0.5
_MITER_MAX = 2.0
_EXPAND_FACTOR = 1.15


def weld_triangles(
    positions: NDArray[np.float64],
    triangles: NDArray[np.uint32],
) -> tuple[NDArray[np.float64], NDArray[np.uint32]]:
    """Compact referenced vertices, merge coincident float32 positions, and drop degenerate triangles."""
    tris = np.asarray(triangles, dtype=np.intp).reshape(-1, _TRI)
    if len(tris) == 0:
        msg = "selected surface has no triangles"
        raise ValueError(msg)
    used = np.unique(tris.ravel())
    compact_pos = np.ascontiguousarray(positions[used], dtype=np.float64)
    remap_used = np.empty(len(positions), dtype=np.intp)
    remap_used[used] = np.arange(len(used), dtype=np.intp)
    local_tris = remap_used[tris]

    # Canonicalize -0.0 to +0.0 in float32 so split UV seams at equal stored coordinates weld cleanly.
    pos_f32 = np.ascontiguousarray(compact_pos, dtype=np.float32) + np.float32(0.0)
    raw_words = pos_f32.view(np.uint32).reshape(len(pos_f32), _TRI)
    _, first_idx, inv = np.unique(raw_words, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    first_ordered = np.asarray(first_idx[order], dtype=np.intp)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order), dtype=order.dtype)
    welded_pos = np.ascontiguousarray(compact_pos[first_ordered], dtype=np.float64)
    welded_tris = rank[inv][local_tris]

    keep = (
        (welded_tris[:, 0] != welded_tris[:, 1])
        & (welded_tris[:, 1] != welded_tris[:, 2])
        & (welded_tris[:, 2] != welded_tris[:, 0])
    )
    welded_tris = welded_tris[keep]
    if len(welded_tris) == 0:
        msg = "selected surface has no non-degenerate triangles"
        raise ValueError(msg)

    surviving = np.unique(welded_tris.ravel())
    if len(surviving) < len(welded_pos):
        compact_map = np.empty(len(welded_pos), dtype=np.intp)
        compact_map[surviving] = np.arange(len(surviving), dtype=np.intp)
        welded_pos = np.ascontiguousarray(welded_pos[surviving], dtype=np.float64)
        welded_tris = compact_map[welded_tris]
    return welded_pos, np.ascontiguousarray(welded_tris, dtype=np.uint32)


def angle_weighted_normals(
    positions: NDArray[np.float64],
    triangles: NDArray[np.uint32],
) -> NDArray[np.float64]:
    """Compute smooth angle-weighted unit vertex normals in f64 with zero-NaN fallback."""
    n_verts = len(positions)
    if n_verts == 0:
        return np.empty((0, _TRI), dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.intp).reshape(-1, _TRI)
    accum = np.zeros((n_verts, _TRI), dtype=np.float64)
    fallback = np.zeros((n_verts, _TRI), dtype=np.float64)
    if len(tris) > 0:
        p0, p1, p2 = positions[tris[:, 0]], positions[tris[:, 1]], positions[tris[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)
        lens = np.linalg.norm(cross, axis=1)
        valid = lens > _AREA_EPS
        if bool(valid.any()):
            v_tris = tris[valid]
            fn = cross[valid] / lens[valid, None]
            for a_col, b_col, c_col in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                pa = positions[v_tris[:, a_col]]
                u = positions[v_tris[:, b_col]] - pa
                v = positions[v_tris[:, c_col]] - pa
                ang = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum("ij,ij->i", u, v))
                np.add.at(accum, v_tris[:, a_col], fn * ang[:, None])
                fallback[v_tris[:, a_col]] = fn

    norms = np.linalg.norm(accum, axis=1, keepdims=True)
    ok = norms[:, 0] > _NORM_EPS
    out = np.zeros_like(accum)
    out[ok] = accum[ok] / norms[ok]
    if not bool(ok.all()):
        fb = fallback[~ok]
        fb_len = np.linalg.norm(fb, axis=1, keepdims=True)
        fb_ok = fb_len[:, 0] > _NORM_EPS
        resolved = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float64), fb.shape).copy()
        resolved[fb_ok] = fb[fb_ok] / fb_len[fb_ok]
        out[~ok] = resolved
    return out


def shell_edge_stats(triangles: NDArray[np.uint32]) -> tuple[int, int]:
    """Return `(open_edges, nonmanifold_edges)` for a triangle mesh."""
    tris = np.asarray(triangles, dtype=np.uint32).reshape(-1, _TRI)
    if len(tris) == 0:
        return 0, 0
    raw = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    undirected = np.sort(raw, axis=1)
    _, counts = np.unique(undirected, axis=0, return_counts=True)
    return int(np.sum(counts == 1)), int(np.sum(counts > _MANIFOLD_MAX))


def count_open_edges(triangles: NDArray[np.uint32]) -> int:
    """Count undirected edges incident to exactly one triangle."""
    return shell_edge_stats(triangles)[0]


def split_components(
    n_verts: int,
    triangles: NDArray[np.uint32],
) -> list[tuple[NDArray[np.intp], NDArray[np.uint32]]]:
    """Split a triangle mesh into connected components in deterministic vertex order."""
    tris = np.asarray(triangles, dtype=np.intp).reshape(-1, _TRI)
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris.tolist():
        ra, rb, rc = find(a), find(b), find(c)
        if ra != rb:
            parent[rb] = ra
        ra = find(a)
        if ra != rc:
            parent[rc] = ra

    groups: dict[int, list[int]] = {}
    for f_idx, tri in enumerate(tris.tolist()):
        root = find(tri[0])
        groups.setdefault(root, []).append(f_idx)

    components: list[tuple[NDArray[np.intp], NDArray[np.uint32]]] = []
    for f_indices in groups.values():
        comp_tris = tris[f_indices]
        used = np.unique(comp_tris.ravel())
        local_map = np.empty(n_verts, dtype=np.intp)
        local_map[used] = np.arange(len(used), dtype=np.intp)
        local_tris = np.ascontiguousarray(local_map[comp_tris], dtype=np.uint32)
        components.append((used, local_tris))
    components.sort(key=lambda item: int(item[0][0]))
    return components


def signed_volume(positions: NDArray[np.float64], triangles: NDArray[np.uint32]) -> float:
    """Signed volume enclosed by an oriented triangle surface."""
    tris = np.asarray(triangles, dtype=np.intp).reshape(-1, _TRI)
    if len(tris) == 0:
        return 0.0
    origin = positions.mean(axis=0)
    p0 = positions[tris[:, 0]] - origin
    p1 = positions[tris[:, 1]] - origin
    p2 = positions[tris[:, 2]] - origin
    return float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)


def ensure_outward_winding(
    positions: NDArray[np.float64],
    triangles: NDArray[np.uint32],
) -> NDArray[np.uint32]:
    """Flip triangle winding when a closed shell encloses negative signed volume."""
    tris = np.ascontiguousarray(triangles, dtype=np.uint32).reshape(-1, _TRI)
    if signed_volume(positions, tris) < 0.0:
        return np.ascontiguousarray(tris[:, [0, 2, 1]], dtype=np.uint32)
    return tris


def _check_pinch_vertices(n_verts: int, tris: NDArray[np.intp]) -> None:
    vert_faces: list[list[tuple[int, int, int]]] = [[] for _ in range(n_verts)]
    for f_idx, (a, b, c) in enumerate(tris.tolist()):
        vert_faces[a].append((f_idx, b, c))
        vert_faces[b].append((f_idx, c, a))
        vert_faces[c].append((f_idx, a, b))
    for v_idx, inc in enumerate(vert_faces):
        if len(inc) <= 1:
            continue
        nbr_map: dict[int, list[int]] = {}
        for local_i, (_, o1, o2) in enumerate(inc):
            nbr_map.setdefault(o1, []).append(local_i)
            nbr_map.setdefault(o2, []).append(local_i)
        visited = {0}
        stack = [0]
        while stack:
            cur = stack.pop()
            _, o1, o2 = inc[cur]
            for other in (*nbr_map[o1], *nbr_map[o2]):
                if other not in visited:
                    visited.add(other)
                    stack.append(other)
        if len(visited) != len(inc):
            msg = f"selected surface has non-manifold pinch vertex {v_idx}"
            raise ValueError(msg)


def _check_boundary_pinches(boundary: Sequence[tuple[int, int, int]]) -> None:
    in_deg: dict[int, int] = {}
    out_deg: dict[int, int] = {}
    for u, v, _ in boundary:
        out_deg[u] = out_deg.get(u, 0) + 1
        in_deg[v] = in_deg.get(v, 0) + 1
    for vert in in_deg.keys() | out_deg.keys():
        if in_deg.get(vert, 0) != 1 or out_deg.get(vert, 0) != 1:
            msg = f"selected surface has non-manifold pinch boundary vertex {vert}"
            raise ValueError(msg)


def _boundary_half_edges(n_verts: int, triangles: NDArray[np.uint32]) -> list[tuple[int, int, int]]:
    tris = np.asarray(triangles, dtype=np.intp).reshape(-1, _TRI)
    edge_counts: dict[tuple[int, int], int] = {}
    directed_seen: set[tuple[int, int]] = set()
    directed_owner: dict[tuple[int, int], tuple[int, int, int]] = {}
    for f_idx, (a, b, c) in enumerate(tris.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            if (u, v) in directed_seen:
                msg = f"selected surface has inconsistent winding along edge ({u}, {v})"
                raise ValueError(msg)
            directed_seen.add((u, v))
            key = (u, v) if u < v else (v, u)
            count = edge_counts.get(key, 0) + 1
            if count > _MANIFOLD_MAX:
                msg = f"selected surface is non-manifold along edge ({key[0]}, {key[1]})"
                raise ValueError(msg)
            edge_counts[key] = count
            directed_owner[key] = (u, v, f_idx)
    boundary = [directed_owner[key] for key, count in edge_counts.items() if count == 1]
    _check_boundary_pinches(boundary)
    _check_pinch_vertices(n_verts, tris)
    return boundary


def _taubin_fair_sheet(  # noqa: PLR0913
    verts: NDArray[np.float64],
    orig: NDArray[np.float64],
    normals: NDArray[np.float64],
    triangles: NDArray[np.uint32],
    *,
    sign: float,
    min_normal_margin: float,
    fixed_mask: NDArray[np.bool_],
    iters: int,
) -> NDArray[np.float64]:
    cur = verts.copy()
    if iters <= 0 or len(triangles) == 0:
        return cur
    tris = np.asarray(triangles, dtype=np.intp).reshape(-1, _TRI)
    raw = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    undirected = np.unique(np.sort(raw, axis=1), axis=0)
    u_idx, v_idx = undirected[:, 0], undirected[:, 1]
    n_verts = len(cur)
    deg = np.bincount(u_idx, minlength=n_verts) + np.bincount(v_idx, minlength=n_verts)
    free = (~fixed_mask) & (deg > 0)
    if not bool(free.any()):
        return cur
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)[:, None]

    for _ in range(iters):
        for factor in (_TAUBIN_LAMBDA, _TAUBIN_MU):
            nbr_sum = np.zeros_like(cur)
            np.add.at(nbr_sum, u_idx, cur[v_idx])
            np.add.at(nbr_sum, v_idx, cur[u_idx])
            avg = nbr_sum * inv_deg
            cur[free] += factor * (avg[free] - cur[free])
        proj = np.einsum("ij,ij->i", cur - orig, normals) * sign
        short = free & (proj < min_normal_margin)
        if bool(short.any()):
            cur[short] += (sign * (min_normal_margin - proj[short]))[:, None] * normals[short]
    return cur


def _boundary_flare(
    positions: NDArray[np.float64],
    triangles: NDArray[np.uint32],
    normals: NDArray[np.float64],
    boundary: Sequence[tuple[int, int, int]],
    flare_m: float,
) -> NDArray[np.float64]:
    n_verts = len(positions)
    flare = np.zeros((n_verts, _TRI), dtype=np.float64)
    if not boundary or flare_m <= 0.0:
        return flare
    tris = np.asarray(triangles, dtype=np.intp).reshape(-1, _TRI)
    accum = np.zeros((n_verts, _TRI), dtype=np.float64)
    incident_dirs: dict[int, list[NDArray[np.float64]]] = {}
    for u, v, f_idx in boundary:
        a, b, c = tris[f_idx]
        face_cross = np.cross(positions[b] - positions[a], positions[c] - positions[a])
        face_len = float(np.linalg.norm(face_cross))
        if face_len <= _AREA_EPS:
            continue
        fn = face_cross / face_len
        e_out = np.cross(positions[v] - positions[u], fn)
        e_len = float(np.linalg.norm(e_out))
        if e_len <= _NORM_EPS:
            continue
        unit_out = e_out / e_len
        accum[u] += unit_out
        accum[v] += unit_out
        incident_dirs.setdefault(u, []).append(unit_out)
        incident_dirs.setdefault(v, []).append(unit_out)

    for b_idx, dirs in incident_dirs.items():
        nv = normals[b_idx]
        tang = accum[b_idx] - nv * float(np.dot(accum[b_idx], nv))
        t_len = float(np.linalg.norm(tang))
        if t_len <= _NORM_EPS:
            t_len = float(np.linalg.norm(accum[b_idx]))
            if t_len <= _NORM_EPS:
                continue
            unit_t = accum[b_idx] / t_len
        else:
            unit_t = tang / t_len
        cos_min = min(float(np.dot(unit_t, d)) for d in dirs)
        miter = min(1.0 / max(cos_min, _MITER_MIN_COS), _MITER_MAX)
        flare[b_idx] = unit_t * (flare_m * miter)
    return flare


def build_component_shell(
    positions: NDArray[np.float64],
    triangles: NDArray[np.uint32],
    *,
    outer_margin_m: float,
    inner_margin_m: float,
    smooth_iters: int,
) -> tuple[NDArray[np.float64], NDArray[np.uint32], NDArray[np.float64]]:
    """Build a watertight outward-oriented enclosing shell for one connected component.

    Returns `(faired_vertices, shell_triangles, unfaired_vertices)`.
    """
    tris = np.ascontiguousarray(triangles, dtype=np.uint32).reshape(-1, _TRI)
    n_verts = len(positions)
    boundary = _boundary_half_edges(n_verts, tris)

    if not boundary:
        tris = ensure_outward_winding(positions, tris)
        normals = angle_weighted_normals(positions, tris)
        raw_verts = positions + outer_margin_m * normals
        faired = _taubin_fair_sheet(
            raw_verts,
            positions,
            normals,
            tris,
            sign=1.0,
            min_normal_margin=0.5 * outer_margin_m,
            fixed_mask=np.zeros(n_verts, dtype=bool),
            iters=smooth_iters,
        )
        return faired, tris, raw_verts

    normals = angle_weighted_normals(positions, tris)
    flare_m = 0.5 * min(outer_margin_m, inner_margin_m)
    flare = _boundary_flare(positions, tris, normals, boundary, flare_m)
    outer_raw = positions + outer_margin_m * normals + flare
    inner_raw = positions - inner_margin_m * normals + flare

    boundary_mask = np.zeros(n_verts, dtype=bool)
    for u, v, _ in boundary:
        boundary_mask[u] = True
        boundary_mask[v] = True
    outer_fair = _taubin_fair_sheet(
        outer_raw,
        positions,
        normals,
        tris,
        sign=1.0,
        min_normal_margin=0.5 * outer_margin_m,
        fixed_mask=boundary_mask,
        iters=smooth_iters,
    )
    inner_fair = _taubin_fair_sheet(
        inner_raw,
        positions,
        normals,
        tris,
        sign=-1.0,
        min_normal_margin=0.5 * inner_margin_m,
        fixed_mask=boundary_mask,
        iters=smooth_iters,
    )

    inner_tris = np.ascontiguousarray(tris[:, [0, 2, 1]] + np.uint32(n_verts), dtype=np.uint32)
    wall_tris = np.empty((len(boundary) * 2, _TRI), dtype=np.uint32)
    for idx, (u, v, _) in enumerate(boundary):
        u_in = u + n_verts
        v_in = v + n_verts
        wall_tris[2 * idx] = (v, u, u_in)
        wall_tris[2 * idx + 1] = (v, u_in, v_in)

    shell_tris = np.ascontiguousarray(np.vstack([tris, inner_tris, wall_tris]), dtype=np.uint32)
    faired_verts = np.ascontiguousarray(np.vstack([outer_fair, inner_fair]), dtype=np.float64)
    raw_verts = np.ascontiguousarray(np.vstack([outer_raw, inner_raw]), dtype=np.float64)
    return faired_verts, shell_tris, raw_verts


def _split_two_edges(
    verts: NDArray[np.float64],
    tri: tuple[int, int, int],
    mids: tuple[int, int],
) -> list[tuple[int, int, int]]:
    a, b, c = tri
    m_ab, m_bc = mids
    d_mc = float(np.sum((verts[m_ab] - verts[c]) ** 2))
    d_am = float(np.sum((verts[a] - verts[m_bc]) ** 2))
    if d_mc <= d_am:
        return [(a, m_ab, c), (m_ab, b, m_bc), (m_ab, m_bc, c)]
    return [(a, m_ab, m_bc), (m_ab, b, m_bc), (a, m_bc, c)]


def _subdivide_triangle(
    verts: NDArray[np.float64],
    tri: tuple[int, int, int],
    mids: tuple[int | None, int | None, int | None],
) -> list[tuple[int, int, int]]:
    a, b, c = tri
    m0, m1, m2 = mids
    if m0 is not None and m1 is not None and m2 is not None:
        return [(a, m0, m2), (m0, b, m1), (m2, m1, c), (m0, m1, m2)]
    rotations = (
        ((a, b, c), (m0, m1, m2)),
        ((b, c, a), (m1, m2, m0)),
        ((c, a, b), (m2, m0, m1)),
    )
    for r_tri, (rm0, rm1, rm2) in rotations:
        if rm0 is not None and rm1 is not None and rm2 is None:
            return _split_two_edges(verts, r_tri, (rm0, rm1))
    for (ra, rb, rc), (rm0, rm1, rm2) in rotations:
        if rm0 is not None and rm1 is None and rm2 is None:
            return [(ra, rm0, rc), (rm0, rb, rc)]
    return [tri]


def refine_edges(
    positions: NDArray[np.float64],
    triangles: NDArray[np.uint32],
    target_edge_m: float,
    *,
    max_rounds: int = 6,
) -> tuple[NDArray[np.float64], NDArray[np.uint32]]:
    """Conformal midpoint refinement of triangle edges longer than `target_edge_m` (preserves watertightness)."""
    verts = np.ascontiguousarray(positions, dtype=np.float64)
    tris = np.ascontiguousarray(triangles, dtype=np.uint32).reshape(-1, _TRI)
    thresh_sq = target_edge_m * target_edge_m
    for _ in range(max_rounds):
        raw = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
        undirected = np.unique(np.sort(raw, axis=1), axis=0)
        diff = verts[undirected[:, 1]] - verts[undirected[:, 0]]
        long_mask = np.einsum("ij,ij->i", diff, diff) > thresh_sq
        if not bool(long_mask.any()):
            break
        long_edges = undirected[long_mask]
        new_pts = 0.5 * (verts[long_edges[:, 0]] + verts[long_edges[:, 1]])
        base = len(verts)
        verts = np.ascontiguousarray(np.vstack([verts, new_pts]), dtype=np.float64)
        mid_map = {(int(u), int(v)): base + idx for idx, (u, v) in enumerate(long_edges.tolist())}
        next_tris: list[tuple[int, int, int]] = []
        for a, b, c in tris.tolist():
            m0 = mid_map.get((a, b) if a < b else (b, a))
            m1 = mid_map.get((b, c) if b < c else (c, b))
            m2 = mid_map.get((c, a) if c < a else (a, c))
            next_tris.extend(_subdivide_triangle(verts, (a, b, c), (m0, m1, m2)))
        tris = np.asarray(next_tris, dtype=np.uint32)
    return verts, tris


def expand_for_enclosure(
    cage_verts: NDArray[np.float64],
    cage_tris: NDArray[np.uint32],
    closest_tri: NDArray[np.intp],
    signed_distance: NDArray[np.float64],
    min_clearance: float,
) -> tuple[NDArray[np.float64], bool]:
    """Locally expand cage vertices outward around any target point failing strict `min_clearance`."""
    bad = np.flatnonzero(~np.isfinite(signed_distance) | (signed_distance > -min_clearance))
    if len(bad) == 0:
        return cage_verts, False
    tris = np.asarray(cage_tris, dtype=np.intp).reshape(-1, _TRI)
    v_normals = angle_weighted_normals(cage_verts, cage_tris)
    push = np.zeros(len(cage_verts), dtype=np.float64)
    for k in bad.tolist():
        t_idx = int(closest_tri[k])
        sd = float(signed_distance[k])
        deficit = (min_clearance + sd) if np.isfinite(sd) else min_clearance
        amount = max(deficit, min_clearance) * _EXPAND_FACTOR
        for v_idx in tris[t_idx].tolist():
            push[v_idx] = max(push[v_idx], amount)
    if not bool((push > 0.0).any()):
        return cage_verts, False
    return cage_verts + push[:, None] * v_normals, True
