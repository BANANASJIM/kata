"""Pure-array multi-part spatial-hash boundary welding and seam/topology auditing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.seam import (
    SubdSide,
    seam_edge_uv_check,
    seam_normal_angle,
    seam_skin_check,
    seam_subd_check,
)
from kata.kernels.mesh.topology import MANIFOLD_EDGE_FACES, TRIANGLE, combined_edge_dirs

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.seam import SeamMesh

    type NamedSubdEvaluator = Callable[[str, int], tuple[NDArray[Any], list[list[int]]]]

_MIN_CELL_M = 1e-6
_CELL_PAD = 1.0 + 1e-6
_CLOSED_LOOP_DEGREE = 2
_NEIGHBOR_OFFSETS = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))


@dataclass(frozen=True, slots=True)
class PartSlice:
    """One named input part with its precomputed open boundary and global point offset."""

    name: str
    mesh: SeamMesh
    positions_f64: NDArray[np.float64]
    boundary_edges: set[tuple[int, int]]
    boundary_verts: set[int]
    pt_offset: int


@dataclass(frozen=True, slots=True)
class WeldResult:
    """Multi-part boundary welding remap and accepted pair matches."""

    first: NDArray[np.uint32]
    kept: NDArray[np.bool_]
    remap: NDArray[np.uint32]
    max_gap: float
    accepted_pairs: dict[tuple[int, int], list[tuple[int, int, float]]]
    matched_verts: list[set[int]]


def _cell_key(pos: NDArray[np.float64], inv_cell: float) -> tuple[int, int, int]:
    return (
        math.floor(float(pos[0]) * inv_cell),
        math.floor(float(pos[1]) * inv_cell),
        math.floor(float(pos[2]) * inv_cell),
    )


def _build_boundary_hash(
    slices: Sequence[PartSlice],
    inv_cell: float,
) -> dict[tuple[int, int, int], list[tuple[int, int]]]:
    grid: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for p_idx, part in enumerate(slices):
        for v in sorted(part.boundary_verts):
            grid.setdefault(_cell_key(part.positions_f64[v], inv_cell), []).append((p_idx, v))
    return grid


def _closest_in_cells(
    pu: NDArray[np.float64],
    pos_dst: NDArray[np.float64],
    grid: Mapping[tuple[int, int, int], list[tuple[int, int]]],
    dst_part: int,
    params: tuple[float, float],
) -> tuple[int, float]:
    inv_cell, tol_sq = params
    cx, cy, cz = _cell_key(pu, inv_cell)
    best_v = -1
    best_d2 = tol_sq
    for dx, dy, dz in _NEIGHBOR_OFFSETS:
        for p_idx, v in grid.get((cx + dx, cy + dy, cz + dz), ()):
            if p_idx != dst_part:
                continue
            diff = pos_dst[v] - pu
            d2 = float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
            if d2 <= best_d2 and (best_v < 0 or d2 < best_d2 or v < best_v):
                best_v = v
                best_d2 = d2
    return best_v, best_d2


def _nearest_in_part(
    src: PartSlice,
    dst: PartSlice,
    grid: Mapping[tuple[int, int, int], list[tuple[int, int]]],
    dst_part: int,
    params: tuple[float, float],
) -> dict[int, tuple[int, float]]:
    nearest: dict[int, tuple[int, float]] = {}
    for u in sorted(src.boundary_verts):
        best_v, best_d2 = _closest_in_cells(src.positions_f64[u], dst.positions_f64, grid, dst_part, params)
        if best_v >= 0:
            nearest[u] = (best_v, math.sqrt(best_d2))
    return nearest


def _mutual_pair_matches(
    slices: Sequence[PartSlice],
    grid: Mapping[tuple[int, int, int], list[tuple[int, int]]],
    pair: tuple[int, int],
    params: tuple[float, float],
) -> tuple[list[tuple[int, int, float]], int]:
    pa, pb = pair
    nn_fwd = _nearest_in_part(slices[pa], slices[pb], grid, pb, params)
    nn_rev = _nearest_in_part(slices[pb], slices[pa], grid, pa, params)
    matches: list[tuple[int, int, float]] = []
    ambiguous = 0
    for u, (v, dist) in nn_fwd.items():
        rev = nn_rev.get(v)
        if rev is not None and rev[0] == u:
            matches.append((u, v, dist))
        else:
            ambiguous += 1
    ambiguous += sum(1 for v, (u, _) in nn_rev.items() if nn_fwd.get(u, (-1, 0.0))[0] != v)
    return matches, ambiguous


class _UnionFind:
    def __init__(self, slices: Sequence[PartSlice]) -> None:
        n_total = sum(len(part.positions_f64) for part in slices)
        self.parent = list(range(n_total))
        self.comp_parts = [{p_idx} for p_idx, part in enumerate(slices) for _ in range(len(part.positions_f64))]

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, gu: int, gv: int) -> bool:
        ru, rv = self.find(gu), self.find(gv)
        if ru == rv:
            return True
        if self.comp_parts[ru] & self.comp_parts[rv]:
            return False
        lo, hi = (ru, rv) if ru < rv else (rv, ru)
        self.parent[hi] = lo
        self.comp_parts[lo] |= self.comp_parts[hi]
        return True


def _apply_pair_matches(
    uf: _UnionFind,
    slices: Sequence[PartSlice],
    pair: tuple[int, int],
    matches: Sequence[tuple[int, int, float]],
    matched_verts: Sequence[set[int]],
) -> tuple[list[tuple[int, int, float]], float, int]:
    pa, pb = pair
    kept_matches: list[tuple[int, int, float]] = []
    max_gap = 0.0
    skipped = 0
    for ua, ub, dist in matches:
        if not uf.union(slices[pa].pt_offset + ua, slices[pb].pt_offset + ub):
            skipped += 1
            continue
        max_gap = max(max_gap, dist)
        matched_verts[pa].add(ua)
        matched_verts[pb].add(ub)
        kept_matches.append((ua, ub, dist))
    return kept_matches, max_gap, skipped


def weld_parts(
    slices: Sequence[PartSlice],
    tol: float | None,
    warnings: list[str],
) -> WeldResult:
    """Weld mutual-nearest open-boundary vertices across parts without merging within a single part."""
    n_total = sum(len(part.positions_f64) for part in slices)
    matched_verts: list[set[int]] = [set() for _ in slices]
    accepted_pairs: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    if tol is None or n_total == 0:
        ident = np.arange(n_total, dtype=np.uint32)
        return WeldResult(ident, np.ones(n_total, dtype=bool), ident, 0.0, accepted_pairs, matched_verts)

    inv_cell = 1.0 / (max(tol, _MIN_CELL_M) * _CELL_PAD)
    params = (inv_cell, tol * tol)
    grid = _build_boundary_hash(slices, inv_cell)
    uf = _UnionFind(slices)
    max_gap = 0.0
    for pa in range(len(slices)):
        for pb in range(pa + 1, len(slices)):
            if not slices[pa].boundary_verts or not slices[pb].boundary_verts:
                continue
            matches, ambiguous = _mutual_pair_matches(slices, grid, (pa, pb), params)
            if ambiguous:
                warnings.append(
                    f"seam {slices[pa].name}<->{slices[pb].name}: "
                    f"skipped {ambiguous} non-mutual boundary weld candidate(s); "
                    "inspect with mesh.seam_check or align loop counts with topology.resample"
                )
            kept_matches, pair_gap, skipped = _apply_pair_matches(uf, slices, (pa, pb), matches, matched_verts)
            if skipped:
                warnings.append(
                    f"seam {slices[pa].name}<->{slices[pb].name}: "
                    f"skipped {skipped} transitive weld(s) merging vertices within one part"
                )
            max_gap = max(max_gap, pair_gap)
            if kept_matches:
                accepted_pairs[pa, pb] = kept_matches

    first = np.array([uf.find(i) for i in range(n_total)], dtype=np.uint32)
    return _remap(first, max_gap, accepted_pairs, matched_verts)


def _remap(
    first: NDArray[np.uint32],
    max_gap: float,
    accepted_pairs: dict[tuple[int, int], list[tuple[int, int, float]]],
    matched_verts: list[set[int]],
) -> WeldResult:
    n_total = len(first)
    kept = first == np.arange(n_total, dtype=np.uint32)
    slot = np.empty(n_total, dtype=np.uint32)
    slot[kept] = np.arange(int(kept.sum()), dtype=np.uint32)
    return WeldResult(first, kept, slot[first], max_gap, accepted_pairs, matched_verts)


def weld_loops(counts: Sequence[int], loops: Sequence[tuple[Sequence[int], Sequence[int]]]) -> WeldResult:
    """Only weld the point pairs selected by the fit, even if other rims touch."""
    first = np.arange(sum(counts), dtype=np.uint32)
    matched: list[set[int]] = [set() for _ in counts]
    pairs = {}
    for i, ((host, part), start) in enumerate(zip(loops, np.cumsum(counts[:-1]), strict=True), 1):
        if matched[0].intersection(host):
            message = "two parts selected the same host opening. Place each part near a different rim"
            raise ValueError(message)
        matched[0].update(host)
        matched[i].update(part)
        first[start + np.asarray(part)] = host
        pairs[0, i] = [(a, b, 0.0) for a, b in zip(host, part, strict=True)]
    return _remap(first, 0.0, pairs, matched)


def _trace_one_loop(
    adj: Mapping[int, list[int]],
    comp: Sequence[int],
    match_ab: Mapping[int, int],
) -> tuple[list[int], list[int]]:
    seed = min(comp)
    prev = seed
    cur = min(adj[seed])
    loop_a = [seed]
    while cur != seed:
        loop_a.append(cur)
        nxt_list = adj[cur]
        nxt = nxt_list[0] if nxt_list[1] == prev else nxt_list[1]
        prev, cur = cur, nxt
    return loop_a, [match_ab[v] for v in loop_a]


def trace_closed_seam_loops(
    edge_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[list[int], list[int]]]:
    """Trace closed degree-2 cycles from matched seam edge pairs."""
    adj: dict[int, list[int]] = {}
    match_ab: dict[int, int] = {}
    for (ua, va), (ub, vb) in edge_pairs:
        adj.setdefault(ua, []).append(va)
        adj.setdefault(va, []).append(ua)
        match_ab[ua] = ub
        match_ab[va] = vb
    visited: set[int] = set()
    loops: list[tuple[list[int], list[int]]] = []
    for start in sorted(adj):
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                comp.append(node)
                stack.extend(adj[node])
        if len(comp) >= TRIANGLE and all(len(adj[v]) == _CLOSED_LOOP_DEGREE for v in comp):
            loops.append(_trace_one_loop(adj, comp, match_ab))
    return loops


def validate_combine_pair(
    part_a: PartSlice,
    part_b: PartSlice,
    matches: Sequence[tuple[int, int, float]],
    tol: float,
    *,
    subd_evaluator: NamedSubdEvaluator | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Audit normals, UVs, skin weights, and optional subdivision boundary agreement along one welded seam."""
    rows_a = [ua for ua, _, _ in matches]
    rows_b = [ub for _, ub, _ in matches]
    match_ab = {ua: ub for ua, ub, _ in matches}
    edge_pairs = [
        ((ua, va), (match_ab[ua], match_ab[va]))
        for ua, va in sorted(part_a.boundary_edges)
        if ua in match_ab
        and va in match_ab
        and (min(match_ab[ua], match_ab[va]), max(match_ab[ua], match_ab[va])) in part_b.boundary_edges
    ]
    normal_angle, normal_issue = seam_normal_angle(part_a.mesh, rows_a, part_b.mesh, rows_b)
    uv = seam_edge_uv_check(part_a.mesh, part_b.mesh, edge_pairs)
    skin, skin_issue = seam_skin_check(part_a.mesh, rows_a, part_b.mesh, rows_b)
    subd_gap: float | None = None
    subd_issues: list[str] = []
    if subd_evaluator is not None:
        pos_a = part_a.mesh.point["position"]
        pos_b = part_b.mesh.point["position"]
        name_a, name_b = part_a.name, part_b.name
        for loop_a, loop_b in trace_closed_seam_loops(edge_pairs):
            gap, issue = seam_subd_check(
                SubdSide(pos_a, loop_a, partial(subd_evaluator, name_a)),
                SubdSide(pos_b, loop_b, partial(subd_evaluator, name_b)),
                tol,
            )
            if gap is not None:
                subd_gap = gap if subd_gap is None else max(subd_gap, gap)
            if issue is not None:
                subd_issues.append(issue)
    issues = [*(msg for msg in (normal_issue, uv.issue, skin_issue) if msg), *subd_issues]
    seam_report = {
        "parts": [part_a.name, part_b.name],
        "matched_points": len(matches),
        "matched_edges": len(edge_pairs),
        "position_gap_m": max(dist for _, _, dist in matches),
        "normal_angle_deg": normal_angle,
        "uv_gap": uv.gap,
        "uv_oriented": uv.oriented,
        "uv_classification": uv.classification,
        "skin": skin,
        "subd_gap_m": subd_gap,
        "issues": issues,
    }
    pair_warnings = [f"seam {part_a.name}<->{part_b.name}: {issue} (inspect with mesh.seam_check)" for issue in issues]
    return seam_report, pair_warnings


def audit_combined_topology(combined_faces: Sequence[Sequence[int]], *, validate: bool) -> tuple[int, list[str]]:
    """Count degenerate faces and optionally report non-manifold or reversed-winding edges."""
    degenerate = sum(1 for face in combined_faces if len(set(face)) < TRIANGLE)
    if not validate:
        return degenerate, []
    valid_faces = [face for face in combined_faces if len(set(face)) >= TRIANGLE]
    edge_dirs = combined_edge_dirs(valid_faces)
    non_manifold = sum(1 for dirs in edge_dirs.values() if len(dirs) > MANIFOLD_EDGE_FACES)
    reversed_edges = sum(1 for dirs in edge_dirs.values() if len(dirs) == MANIFOLD_EDGE_FACES and dirs[0] == dirs[1])
    warnings: list[str] = []
    if degenerate:
        warnings.append(f"combined mesh has {degenerate} degenerate face(s)")
    if non_manifold:
        warnings.append(f"combined mesh has {non_manifold} non-manifold edge(s)")
    if reversed_edges:
        warnings.append(f"combined mesh has {reversed_edges} edge(s) with reversed face winding")
    return degenerate, warnings
