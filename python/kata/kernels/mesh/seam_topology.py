"""Position-consistent polygon topology across duplicate-vertex UV and normal seams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels import normals as normals_kernel
from kata.kernels.mesh.topology import TRIANGLE, polygon_faces

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables

_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class SeamTopology:
    """Polygon topology canonicalized across opposing duplicate-vertex seam edges."""

    first: NDArray[np.uint32]
    twins: dict[int, tuple[int, ...]]
    faces: list[list[int]]
    raw_faces: list[list[int]]
    edge_corners: dict[tuple[int, int], tuple[int, int]]

    @property
    def has_seams(self) -> bool:
        return bool(self.twins)

    def group(self, row: int) -> tuple[int, ...]:
        canon = int(self.first[row])
        return self.twins.get(canon, (canon,))

    def expand_rows(self, rows: Iterable[int]) -> list[int]:
        if not self.twins:
            return [int(r) for r in rows]
        seen: set[int] = set()
        out: list[int] = []
        for row in rows:
            for member in self.group(int(row)):
                if member not in seen:
                    seen.add(member)
                    out.append(member)
        return out

    def canonical_loop(self, rows: Sequence[int], label: str = "loop") -> list[int]:
        if not self.twins:
            return [int(r) for r in rows]
        out = [int(self.first[r]) for r in rows]
        if len(set(out)) != len(out):
            message = f"{label} contains duplicate vertices across a UV seam"
            raise ValueError(message)
        return out

    def edge_key(self, u: int, v: int) -> tuple[int, int]:
        cu, cv = int(self.first[u]), int(self.first[v])
        return (cu, cv) if cu < cv else (cv, cu)

    def edge_corner_pair(self, u: int, v: int) -> tuple[int, int]:
        cu, cv = int(self.first[u]), int(self.first[v])
        key = (cu, cv) if cu < cv else (cv, cu)
        c_lo, c_hi = self.edge_corners[key]
        return (c_lo, c_hi) if cu < cv else (c_hi, c_lo)


def _boundary_half_edges(
    raw_faces: Sequence[Sequence[int]],
    pos_rep: NDArray[np.uint32],
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    edge_counts: dict[tuple[int, int], int] = {}
    for face in raw_faces:
        count = len(face)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            if u != v:
                key = (u, v) if u < v else (v, u)
                edge_counts[key] = edge_counts.get(key, 0) + 1

    half_edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face in raw_faces:
        count = len(face)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            if u == v or edge_counts[(u, v) if u < v else (v, u)] != 1:
                continue
            pu, pv = int(pos_rep[u]), int(pos_rep[v])
            if pu != pv:
                half_edges.setdefault((pu, pv), []).append((u, v))
    return half_edges


def seam_remap(positions: NDArray[Any], raw_faces: Sequence[Sequence[int]]) -> NDArray[np.uint32]:
    """Map duplicate-vertex seam copies to a canonical lowest row index by pairing opposing seam half-edges.

    Intra-face zero-length edges, unreferenced vertices, and vertices kissing without a shared seam edge stay separate.
    """
    n_pts = len(positions)
    ident = np.arange(n_pts, dtype=np.uint32)
    if n_pts == 0 or not raw_faces:
        return ident
    pos_rep = native.position_remap(np.asarray(positions, dtype=np.float32))
    if bool((pos_rep == ident).all()):
        return ident

    half_edges = _boundary_half_edges(raw_faces, pos_rep)
    parent = list(range(n_pts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            parent[hi] = lo

    for (pu, pv), fwd in half_edges.items():
        if pu < pv and len(fwd) == 1 and (rev := half_edges.get((pv, pu))) is not None and len(rev) == 1:
            u_a, v_a = fwd[0]
            v_b, u_b = rev[0]
            union(u_a, u_b)
            union(v_a, v_b)

    return np.array([find(i) for i in range(n_pts)], dtype=np.uint32)


def _canonical_boundary_edge_corners(
    corner: Mapping[str, Any],
    face: Mapping[str, Any],
    first: NDArray[np.uint32],
) -> dict[tuple[int, int], tuple[int, int]]:
    if "point" not in corner or "size" not in face:
        return {}
    corners = corner["point"]
    sizes = face["size"]
    edge_counts: dict[tuple[int, int], int] = {}
    edge_corners: dict[tuple[int, int], tuple[int, int]] = {}
    offset = 0
    for size in sizes:
        count = int(size)
        for idx in range(count):
            c0 = offset + idx
            c1 = offset + (idx + 1) % count
            u, v = int(first[int(corners[c0])]), int(first[int(corners[c1])])
            key, pair = ((u, v), (c0, c1)) if u < v else ((v, u), (c1, c0))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            edge_corners[key] = pair
        offset += count
    return {key: pair for key, pair in edge_corners.items() if edge_counts[key] == 1}


def build_seam_topology(tables: MeshTables) -> SeamTopology:
    """Build canonical polygon faces and boundary corner lookup across duplicate-vertex seams."""
    raw_faces = polygon_faces(tables.corner, tables.face)
    first = seam_remap(tables.point["position"], raw_faces)
    groups: dict[int, list[int]] = {}
    for row, canon in enumerate(first.tolist()):
        if row != canon:
            groups.setdefault(canon, [canon]).append(row)
    twins = {canon: tuple(members) for canon, members in groups.items()}
    faces = [[int(first[v]) for v in face] for face in raw_faces] if twins else raw_faces
    edge_corners = _canonical_boundary_edge_corners(tables.corner, tables.face, first)
    return SeamTopology(first=first, twins=twins, faces=faces, raw_faces=raw_faces, edge_corners=edge_corners)


def smooth_vertex_normals(
    positions: NDArray[Any],
    corner_points: NDArray[Any],
    face_sizes: NDArray[Any],
) -> NDArray[np.float32]:
    """Angle-weighted polygon smooth unit vertex normals, welded across equal-position seams."""
    pos_f32 = np.asarray(positions, dtype=np.float32)
    if len(pos_f32) == 0:
        return np.empty((0, TRIANGLE), dtype=np.float32)
    corners = np.asarray(corner_points, dtype=np.intp)
    sizes = np.asarray(face_sizes, dtype=np.int64)
    if len(corners) == 0 or len(sizes) == 0:
        return np.zeros((len(pos_f32), TRIANGLE), dtype=np.float32)
    groups = normals_kernel.position_groups(pos_f32)
    data = normals_kernel.polygon_corner_data(pos_f32.astype(np.float64), corners, sizes)
    unit, _ = normals_kernel.smooth_group_normals(data.weighted, groups[corners], int(groups.max()) + 1)
    return np.asarray(unit[groups], dtype=np.float32)


def seam_smooth_normals(
    positions: NDArray[np.float64],
    corner_points: NDArray[Any],
    face_sizes: NDArray[Any],
    first: NDArray[np.uint32],
    *,
    zero_fallback: bool = False,
) -> NDArray[np.float64]:
    """Angle-weighted polygon smooth vertex normals averaged across `first` seam equivalence classes."""
    n_pts = len(positions)
    if n_pts == 0:
        return np.empty((0, TRIANGLE), dtype=np.float64)
    corners = np.asarray(corner_points, dtype=np.intp)
    sizes = np.asarray(face_sizes, dtype=np.int64)
    inv = np.asarray(first, dtype=np.intp)
    if not zero_fallback:
        return normals_kernel.welded_unit_vertex_normals(positions, corners, sizes, inv)
    if len(corners) == 0 or len(sizes) == 0:
        return np.zeros((n_pts, TRIANGLE), dtype=np.float64)
    data = normals_kernel.polygon_corner_data(positions, corners, sizes)
    unit, _ = normals_kernel.smooth_group_normals(data.weighted, inv[corners], int(inv.max()) + 1)
    return np.asarray(unit[inv], dtype=np.float64)


def seam_authored_normals(
    corner_normals: NDArray[np.float64],
    corner_points: NDArray[Any],
    first: NDArray[np.uint32],
    fallback: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Average corner normals across `first` seam groups, keeping zero or `fallback` where degenerate."""
    n_pts = len(first)
    inv = np.asarray(first, dtype=np.intp)
    unit_c, valid = normals_kernel.safe_normalize(np.asarray(corner_normals, dtype=np.float64))
    sums = np.zeros((n_pts, TRIANGLE), dtype=np.float64)
    if bool(valid.any()):
        np.add.at(sums, inv[np.asarray(corner_points, dtype=np.intp)[valid]], unit_c[valid])
    lengths = np.asarray(np.linalg.norm(sums, axis=1, keepdims=True), dtype=np.float64)
    ok = lengths[:, 0] > _EPS
    unit = np.divide(sums, lengths, out=np.zeros_like(sums), where=ok[:, None])
    out = np.asarray(unit[inv], dtype=np.float64)
    if fallback is not None:
        missing = ~ok[inv]
        if bool(missing.any()):
            out[missing] = fallback[missing]
    return out


def matched_rim_endpoint_pairs(
    host_side: tuple[SeamTopology, Mapping[str, Any], Sequence[int]],
    part_side: tuple[SeamTopology, Mapping[str, Any], Sequence[int]],
) -> list[tuple[int, int]]:
    """Pair raw host/part point rows along each matched rim edge so aligned UV seams weld side-to-side.

    `host_side` follows host's directed boundary (`u -> v`), while `part_side` runs opposite part's directed boundary
    (`matched_p[k+1] -> matched_p[k]`).
    """
    topo_h, corner_h, loop_h = host_side
    topo_p, corner_p, matched_p = part_side
    count = len(loop_h)
    pts_h = corner_h["point"]
    pts_p = corner_p["point"]
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for k in range(count):
        nxt = (k + 1) % count
        ch_u, ch_v = topo_h.edge_corner_pair(loop_h[k], loop_h[nxt])
        cp_v, cp_u = topo_p.edge_corner_pair(matched_p[nxt], matched_p[k])
        for rh, rp in ((int(pts_h[ch_u]), int(pts_p[cp_u])), (int(pts_h[ch_v]), int(pts_p[cp_v]))):
            if (rh, rp) not in seen:
                seen.add((rh, rp))
                pairs.append((rh, rp))
    return pairs
