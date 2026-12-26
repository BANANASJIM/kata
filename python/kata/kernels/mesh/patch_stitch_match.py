"""Opening/patch topology validation, boundary loop matching, and manifold checks for stitching."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.mesh.topology import (
    MANIFOLD_EDGE_FACES,
    TRIANGLE,
    MeshTables,
    face_edge_adjacency,
    flood_fill_faces,
    polygon_faces,
    trace_boundary_loops,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

_XYZ = 3
_POS_NDIM = 2
_AUTO_STITCH_MAX_TOL_M = 1e-4
_AUTO_STITCH_MIN_TOL_M = 1e-6
_AUTO_STITCH_EDGE_FRAC = 0.1
_EXACT_MATCH_PERMS_LIMIT = 8
_TIE_REL_EPS = 1e-9
_ERROR_PREVIEW = 8


@dataclass(frozen=True, slots=True)
class OpeningTopology:
    """Validated interior opening extracted from removed cage faces."""

    cage_faces: list[list[int]]
    kept_face_mask: NDArray[np.bool_]
    removed_face_rows: NDArray[np.intp]
    loops: list[list[int]]
    directed_edges: set[tuple[int, int]]
    edge_removed_face: dict[tuple[int, int], int]
    kept_edges: set[tuple[int, int]]
    min_edge_len: float


@dataclass(frozen=True, slots=True)
class PatchTopology:
    """Validated manifold open patch topology."""

    faces: list[list[int]]
    loops: list[list[int]]
    directed_edges: set[tuple[int, int]]
    all_edges: set[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class LoopMatch:
    """Geometric alignment between opening and patch boundary loops."""

    pairs: list[tuple[int, int]]
    fwd_sum: float
    rev_sum: float
    fwd_max: float
    rev_max: float
    ambiguous: bool


def undirected(u: int, v: int) -> tuple[int, int]:
    """Canonical undirected edge key."""
    return (u, v) if u < v else (v, u)


def auto_stitch_tolerance(min_edge_len: float) -> float:
    """Scale-aware positional tolerance for automatic exact-boundary stitching."""
    return max(_AUTO_STITCH_MIN_TOL_M, min(_AUTO_STITCH_MAX_TOL_M, _AUTO_STITCH_EDGE_FRAC * min_edge_len))


def check_single_component(faces: Sequence[Sequence[int]], label: str) -> None:
    """Reject disconnected face sets."""
    if not faces:
        return
    face_edges, edge_to_faces = face_edge_adjacency(faces)
    seen = flood_fill_faces(len(faces), [0], face_edges, edge_to_faces, set())
    if bool(seen.all()):
        return
    components = 1
    for start in range(1, len(faces)):
        if not seen[start]:
            components += 1
            seen |= flood_fill_faces(len(faces), [start], face_edges, edge_to_faces, set())
    message = f"cannot stitch patch: {label} are disconnected ({components} separate components)"
    raise ValueError(message)


def _fan_is_connected(inc: Sequence[tuple[int, int]]) -> bool:
    if len(inc) <= 1:
        return True
    adj: dict[int, list[int]] = {}
    for idx, (prev_v, next_v) in enumerate(inc):
        adj.setdefault(prev_v, []).append(idx)
        adj.setdefault(next_v, []).append(idx)
    seen = {0}
    stack = [0]
    while stack:
        prev_v, next_v = inc[stack.pop()]
        for other in (*adj[prev_v], *adj[next_v]):
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return len(seen) == len(inc)


def check_pinch_vertices(
    faces: Sequence[Sequence[int]],
    point_ids: NDArray[np.uint64],
    label: str,
    subset: set[int] | None = None,
) -> None:
    """Reject non-manifold bow-tie / pinch vertices."""
    vert_faces: dict[int, list[tuple[int, int]]] = {}
    for poly in faces:
        n = len(poly)
        for k in range(n):
            v = poly[k]
            if subset is None or v in subset:
                vert_faces.setdefault(v, []).append((poly[(k - 1) % n], poly[(k + 1) % n]))
    for vert, inc in vert_faces.items():
        if not _fan_is_connected(inc):
            message = f"cannot stitch patch: {label} has a non-manifold pinch vertex at point ID {int(point_ids[vert])}"
            raise ValueError(message)


def _boundary_outgoing_map(
    edges: Sequence[tuple[int, int]],
    point_ids: NDArray[np.uint64],
    label: str,
) -> dict[int, int]:
    outgoing: dict[int, int] = {}
    in_deg: dict[int, int] = {}
    for u, v in edges:
        if u in outgoing:
            message = (
                f"cannot stitch patch: {label} has a non-manifold pinched boundary at point ID {int(point_ids[u])}"
            )
            raise ValueError(message)
        outgoing[u] = v
        in_deg[v] = in_deg.get(v, 0) + 1
    for vert, deg in in_deg.items():
        if deg != 1 or vert not in outgoing:
            message = (
                f"cannot stitch patch: {label} has a non-manifold pinched boundary at point ID {int(point_ids[vert])}"
            )
            raise ValueError(message)
    return outgoing


def _trace_directed_loops(
    edges: Sequence[tuple[int, int]],
    point_ids: NDArray[np.uint64],
    label: str,
) -> list[list[int]]:
    outgoing = _boundary_outgoing_map(edges, point_ids, label)
    try:
        return trace_boundary_loops(outgoing)
    except ValueError as err:
        message = f"cannot stitch patch: {label} boundary is not a closed loop"
        raise ValueError(message) from err


def collect_face_half_edges(
    faces: Sequence[Sequence[int]],
    rows: Sequence[int],
    point_ids: NDArray[np.uint64],
    label: str,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """Collect directed half-edge owners and undirected incidence counts, rejecting winding/manifold faults."""
    directed: dict[tuple[int, int], int] = {}
    counts: dict[tuple[int, int], int] = {}
    for f_row in rows:
        poly = faces[f_row]
        n = len(poly)
        for k in range(n):
            u, v = poly[k], poly[(k + 1) % n]
            if (u, v) in directed:
                message = f"{label} has inconsistent winding at points [{int(point_ids[u])}, {int(point_ids[v])}]"
                raise ValueError(message)
            directed[(u, v)] = f_row
            key = undirected(u, v)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > MANIFOLD_EDGE_FACES:
                message = f"{label} has non-manifold edge at points [{int(point_ids[u])}, {int(point_ids[v])}]"
                raise ValueError(message)
    return directed, counts


def _kept_edge_sets(
    cage_faces: Sequence[Sequence[int]],
    kept_face_mask: NDArray[np.bool_],
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    kept_directed: set[tuple[int, int]] = set()
    kept_edges: set[tuple[int, int]] = set()
    for f_row in np.flatnonzero(kept_face_mask).tolist():
        poly = cage_faces[f_row]
        n = len(poly)
        for k in range(n):
            u, v = poly[k], poly[(k + 1) % n]
            kept_directed.add((u, v))
            kept_edges.add(undirected(u, v))
    return kept_directed, kept_edges


def _shared_opening_edges(
    rem_directed: Mapping[tuple[int, int], int],
    rem_counts: Mapping[tuple[int, int], int],
    kept_directed: set[tuple[int, int]],
    point_ids: NDArray[np.uint64],
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int]]:
    boundary_edges: list[tuple[int, int]] = []
    edge_removed_face: dict[tuple[int, int], int] = {}
    unshared = 0
    for (u, v), f_row in rem_directed.items():
        if rem_counts[undirected(u, v)] != 1:
            continue
        if (v, u) in kept_directed:
            boundary_edges.append((u, v))
            edge_removed_face[(u, v)] = f_row
        elif (u, v) in kept_directed:
            message = f"cage has inconsistent winding across opening edge [{int(point_ids[u])}, {int(point_ids[v])}]"
            raise ValueError(message)
        else:
            unshared += 1
    if unshared > 0:
        message = (
            f"cannot stitch patch: selected faces touch cage's open outer boundary ({unshared} unshared edge(s)); "
            "exact-boundary stitch requires an interior opening"
        )
        raise ValueError(message)
    if not boundary_edges:
        message = "cannot stitch patch: selected faces have no opening boundary"
        raise ValueError(message)
    return boundary_edges, edge_removed_face


def extract_opening(cage: MeshTables, removed_face_mask: NDArray[np.bool_]) -> OpeningTopology:
    """Validate selected faces and extract closed interior opening loop(s)."""
    cage_faces = polygon_faces(cage.corner, cage.face)
    kept_face_mask = ~removed_face_mask
    removed_rows = np.flatnonzero(removed_face_mask)
    if len(removed_rows) == 0:
        message = "select at least one face to replace"
        raise ValueError(message)
    if not bool(kept_face_mask.any()):
        message = "cannot stitch patch: selected faces remove the entire mesh (no outside faces remain to stitch to)"
        raise ValueError(message)
    check_single_component([cage_faces[int(r)] for r in removed_rows], "selected faces")

    point_ids = np.asarray(cage.point["id"], dtype=np.uint64)
    rem_directed, rem_counts = collect_face_half_edges(cage_faces, removed_rows.tolist(), point_ids, "selected faces")
    kept_directed, kept_edges = _kept_edge_sets(cage_faces, kept_face_mask)
    boundary_edges, edge_removed_face = _shared_opening_edges(rem_directed, rem_counts, kept_directed, point_ids)

    loops = _trace_directed_loops(boundary_edges, point_ids, "selected faces")
    positions = np.asarray(cage.point["position"], dtype=np.float64)
    min_edge_len = min(float(np.linalg.norm(positions[v] - positions[u])) for u, v in boundary_edges)
    return OpeningTopology(
        cage_faces=cage_faces,
        kept_face_mask=kept_face_mask,
        removed_face_rows=removed_rows,
        loops=loops,
        directed_edges=set(boundary_edges),
        edge_removed_face=edge_removed_face,
        kept_edges=kept_edges,
        min_edge_len=min_edge_len,
    )


def extract_patch(patch: MeshTables) -> PatchTopology:
    """Validate patch geometry and extract its closed open boundary loop(s)."""
    positions = np.asarray(patch.point["position"], dtype=np.float64)
    if positions.ndim != _POS_NDIM or positions.shape[1] != _XYZ or not bool(np.isfinite(positions).all()):
        message = "patch positions must be finite with shape (N, 3)"
        raise ValueError(message)
    n_pts = len(positions)
    faces = polygon_faces(patch.corner, patch.face)
    if not faces:
        message = "cannot stitch patch: patch has no faces"
        raise ValueError(message)
    point_ids = np.asarray(patch.point["id"], dtype=np.uint64)
    if len(point_ids) != n_pts or len(np.unique(point_ids)) != n_pts:
        message = "patch points need unique stable IDs"
        raise ValueError(message)
    referenced: set[int] = set()
    for f_idx, poly in enumerate(faces):
        n = len(poly)
        if n < TRIANGLE or any(v < 0 or v >= n_pts for v in poly) or len(set(poly)) != n:
            message = f"patch polygon {f_idx} is invalid or repeats a vertex"
            raise ValueError(message)
        referenced.update(poly)
    if len(referenced) != n_pts:
        unused = sorted(int(point_ids[i]) for i in range(n_pts) if i not in referenced)
        message = f"cannot stitch patch: patch contains unreferenced point ID(s): {unused[:_ERROR_PREVIEW]}"
        raise ValueError(message)
    directed_seen, edge_counts = collect_face_half_edges(faces, list(range(len(faces))), point_ids, "patch")
    check_single_component(faces, "patch faces")
    check_pinch_vertices(faces, point_ids, "patch")
    boundary_edges = [(u, v) for u, v in directed_seen if edge_counts[undirected(u, v)] == 1]
    if not boundary_edges:
        message = "cannot stitch patch: patch has no open boundary loop"
        raise ValueError(message)
    loops = _trace_directed_loops(boundary_edges, point_ids, "patch")
    return PatchTopology(faces=faces, loops=loops, directed_edges=set(boundary_edges), all_edges=set(edge_counts))


def _loop_alignment_scores(
    cage_pos: NDArray[np.float64],
    patch_pos: NDArray[np.float64],
    o_loop: Sequence[int],
    p_loop: Sequence[int],
) -> tuple[tuple[float, float, int, float], tuple[float, float, int]]:
    n = len(o_loop)
    o_pts = cage_pos[list(o_loop)]
    p_pts = patch_pos[list(p_loop)]
    p_rev = p_pts[::-1]
    fwd: list[tuple[float, float, int]] = []
    rev: list[tuple[float, float, int]] = []
    for shift in range(n):
        sq_f = np.sum((o_pts - np.roll(p_pts, -shift, axis=0)) ** 2, axis=1)
        fwd.append((float(sq_f.sum()), float(np.sqrt(sq_f.max())), shift))
        sq_r = np.sum((o_pts - np.roll(p_rev, -shift, axis=0)) ** 2, axis=1)
        rev.append((float(sq_r.sum()), float(np.sqrt(sq_r.max())), shift))
    fwd.sort()
    rev.sort()
    second_fwd = fwd[1][0] if len(fwd) > 1 else math.inf
    return (fwd[0][0], fwd[0][1], fwd[0][2], second_fwd), rev[0]


def _greedy_group_assignment(costs: list[list[float]]) -> tuple[list[int], bool]:
    k = len(costs)
    used: set[int] = set()
    assignment = [-1] * k
    tied = False
    for r in range(k):
        ranked = sorted((c for c in range(k) if c not in used), key=lambda c: costs[r][c])
        best_c = ranked[0]
        if len(ranked) > 1 and costs[r][ranked[1]] <= costs[r][best_c] + _TIE_REL_EPS * max(1.0, costs[r][best_c]):
            tied = True
        assignment[r] = best_c
        used.add(best_c)
    return assignment, tied


def _best_group_assignment(costs: list[list[float]]) -> tuple[list[int], bool]:
    k = len(costs)
    if k <= 1:
        return list(range(k)), False
    if k > _EXACT_MATCH_PERMS_LIMIT:
        return _greedy_group_assignment(costs)
    best_perm: tuple[int, ...] = tuple(range(k))
    best_cost = math.inf
    second_cost = math.inf
    for perm in itertools.permutations(range(k)):
        cost = sum(costs[r][perm[r]] for r in range(k))
        if cost < best_cost:
            second_cost = best_cost
            best_cost = cost
            best_perm = perm
        elif cost < second_cost:
            second_cost = cost
    tied = second_cost <= best_cost + _TIE_REL_EPS * max(1.0, best_cost)
    return list(best_perm), tied


def _group_loops_by_length(
    opening: OpeningTopology,
    patch_topo: PatchTopology,
) -> tuple[dict[int, list[list[int]]], dict[int, list[list[int]]]]:
    if len(opening.loops) != len(patch_topo.loops):
        message = (
            f"cannot stitch patch: opening has {len(opening.loops)} boundary loop(s), "
            f"but patch has {len(patch_topo.loops)}"
        )
        raise ValueError(message)
    o_sizes = sorted(len(loop) for loop in opening.loops)
    p_sizes = sorted(len(loop) for loop in patch_topo.loops)
    if o_sizes != p_sizes:
        if len(o_sizes) == 1:
            message = (
                f"cannot stitch patch: opening boundary loop has {o_sizes[0]} vertices, "
                f"but patch boundary loop has {p_sizes[0]} vertices"
            )
        else:
            message = (
                f"cannot stitch patch: opening boundary loop sizes {o_sizes} "
                f"do not match patch boundary loop sizes {p_sizes}"
            )
        raise ValueError(message)
    o_by_len: dict[int, list[list[int]]] = {}
    p_by_len: dict[int, list[list[int]]] = {}
    for loop in opening.loops:
        o_by_len.setdefault(len(loop), []).append(loop)
    for loop in patch_topo.loops:
        p_by_len.setdefault(len(loop), []).append(loop)
    return o_by_len, p_by_len


def match_loops_by_position(
    cage_pos: NDArray[np.float64],
    patch_pos: NDArray[np.float64],
    opening: OpeningTopology,
    patch_topo: PatchTopology,
) -> LoopMatch:
    """Match opening and patch boundary loops geometrically by cyclic alignment."""
    o_by_len, p_by_len = _group_loops_by_length(opening, patch_topo)
    pairs: list[tuple[int, int]] = []
    fwd_sum_total = 0.0
    rev_sum_total = 0.0
    fwd_max_gap = 0.0
    rev_max_gap = 0.0
    ambiguous = False
    for length, o_group in sorted(o_by_len.items()):
        p_group = p_by_len[length]
        scores = [
            [_loop_alignment_scores(cage_pos, patch_pos, o_loop, p_loop) for p_loop in p_group] for o_loop in o_group
        ]
        fwd_perm, fwd_tied = _best_group_assignment([[s[0][0] for s in row] for row in scores])
        rev_perm, _ = _best_group_assignment([[s[1][0] for s in row] for row in scores])
        if fwd_tied:
            ambiguous = True
        for o_idx, p_idx in enumerate(fwd_perm):
            f_sum, f_max, f_shift, f_second = scores[o_idx][p_idx][0]
            fwd_sum_total += f_sum
            fwd_max_gap = max(fwd_max_gap, f_max)
            if f_second <= f_sum + _TIE_REL_EPS * max(1.0, f_sum):
                ambiguous = True
            o_loop, p_loop = o_group[o_idx], p_group[p_idx]
            pairs.extend((o_loop[k], p_loop[(k + f_shift) % length]) for k in range(length))
        for o_idx, p_idx in enumerate(rev_perm):
            r_sum, r_max, _ = scores[o_idx][p_idx][1]
            rev_sum_total += r_sum
            rev_max_gap = max(rev_max_gap, r_max)
    return LoopMatch(pairs, fwd_sum_total, rev_sum_total, fwd_max_gap, rev_max_gap, ambiguous)


def _check_explicit_edge_order(
    patch_to_cage: dict[int, int],
    opening: OpeningTopology,
    patch_topo: PatchTopology,
    cage_ids: NDArray[np.uint64],
    patch_ids: NDArray[np.uint64],
) -> None:
    fwd_hits = sum((patch_to_cage[u], patch_to_cage[v]) in opening.directed_edges for u, v in patch_topo.directed_edges)
    rev_hits = sum((patch_to_cage[v], patch_to_cage[u]) in opening.directed_edges for u, v in patch_topo.directed_edges)
    total = len(patch_topo.directed_edges)
    if rev_hits == total:
        message = (
            "patch winding is inverted relative to cage across the opening boundary; "
            "reverse it first with mesh.flip_faces(patch)"
        )
        raise ValueError(message)
    if fwd_hits != total:
        bad_u, bad_v = next(
            (u, v)
            for u, v in patch_topo.directed_edges
            if (patch_to_cage[u], patch_to_cage[v]) not in opening.directed_edges
        )
        message = (
            f"boundary pairing does not preserve boundary edge order: patch boundary edge "
            f"({int(patch_ids[bad_u])}, {int(patch_ids[bad_v])}) maps to cage points "
            f"({int(cage_ids[patch_to_cage[bad_u]])}, {int(cage_ids[patch_to_cage[bad_v]])}), "
            "which do not form a directed opening edge"
        )
        raise ValueError(message)


def _check_side_complete(
    seen: set[int],
    expected: set[int],
    point_ids: NDArray[np.uint64],
    label: str,
) -> None:
    if len(seen) != len(expected):
        missing = sorted(int(point_ids[v]) for v in expected - seen)
        message = (
            f"boundary pairing is incomplete: paired {len(seen)} of {len(expected)} {label} vertices "
            f"(missing {label.split(maxsplit=1)[0]} point IDs: {missing[:_ERROR_PREVIEW]})"
        )
        raise ValueError(message)


def validate_explicit_pairs(
    pairs: Sequence[tuple[int, int]],
    opening: OpeningTopology,
    patch_topo: PatchTopology,
    cage_ids: NDArray[np.uint64],
    patch_ids: NDArray[np.uint64],
) -> tuple[dict[int, int], list[tuple[int, int]]]:
    """Validate an explicit bijection between opening and patch boundary vertices."""
    if not pairs:
        message = "boundary pairing must not be empty; omit boundary to match automatically"
        raise ValueError(message)
    opening_verts = {v for loop in opening.loops for v in loop}
    patch_verts = {v for loop in patch_topo.loops for v in loop}
    opening_id_set = {int(cage_ids[v]) for v in opening_verts}
    patch_id_set = {int(patch_ids[v]) for v in patch_verts}
    seen_cage: set[int] = set()
    seen_patch: set[int] = set()
    patch_to_cage: dict[int, int] = {}
    for c_row, p_row in pairs:
        cid, pid = int(cage_ids[c_row]), int(patch_ids[p_row])
        if c_row in seen_cage:
            message = f"boundary contains duplicate cage point ID {cid}"
            raise ValueError(message)
        if p_row in seen_patch:
            message = f"boundary contains duplicate patch point ID {pid}"
            raise ValueError(message)
        if c_row not in opening_verts:
            if pid in opening_id_set and cid in patch_id_set:
                message = (
                    f"boundary expects (cage_point, patch_point) pairs: {cid} is not on cage's opening boundary "
                    f"({pid} is — swap cage and patch)"
                )
                raise ValueError(message)
            message = f"boundary cage point ID {cid} is not on the opening boundary of the selected faces"
            raise ValueError(message)
        if p_row not in patch_verts:
            message = f"boundary patch point ID {pid} is not on patch's open boundary"
            raise ValueError(message)
        seen_cage.add(c_row)
        seen_patch.add(p_row)
        patch_to_cage[p_row] = c_row
    _check_side_complete(seen_cage, opening_verts, cage_ids, "cage opening")
    _check_side_complete(seen_patch, patch_verts, patch_ids, "patch boundary")
    _check_explicit_edge_order(patch_to_cage, opening, patch_topo, cage_ids, patch_ids)
    return patch_to_cage, list(pairs)
