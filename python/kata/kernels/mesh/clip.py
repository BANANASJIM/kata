"""Pure-array half-space plane clipping for arbitrary polygon meshes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from kata.kernels import native
from kata.kernels.mesh import carry
from kata.kernels.mesh.topology import TRIANGLE, fresh_ids, polygon_faces, surviving_edge_counts

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables

_PLANE_KEYS = frozenset({"origin", "normal"})
_PLANE_EPS = 1e-6
_MIN_SCALE = 1e-12
_ZERO_EPS = 1e-12
_SINGLE_CUT_TRANSITIONS = 2


class _ClipVertex(NamedTuple):
    out_point: int
    corner_src: tuple[tuple[int, float], ...]
    pos: NDArray[np.float64]
    side: int


class _OutPoint(NamedTuple):
    pos: NDArray[np.float64]
    sources: list[tuple[int, float]]
    origins: list[int]
    orig_row: int | None
    on_plane: bool


class PlaneClipResult(NamedTuple):
    stencil: dict[str, Any]
    cut_edges: NDArray[np.intp]
    new_point_ids: list[int]
    point_origins: dict[str, list[int]]
    report: dict[str, Any]


def parse_cut_plane(plane: Mapping[str, Any]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate `{origin, normal}` keys and non-zero normal, returning `(origin_f64, unit_normal_f64)`."""
    keys = set(plane)
    if missing := sorted(_PLANE_KEYS - keys):
        message = f"plane is missing required key(s): {missing}"
        raise ValueError(message)
    if extra := sorted(keys - _PLANE_KEYS):
        message = f"plane has unexpected key(s): {extra}; expected 'origin' and 'normal'"
        raise ValueError(message)
    origin = np.asarray(plane["origin"], dtype=np.float64)
    normal = np.asarray(plane["normal"], dtype=np.float64)
    norm = float(np.linalg.norm(normal))
    if norm <= 0.0:
        message = "plane['normal'] must be non-zero"
        raise ValueError(message)
    return origin, normal / norm


def plane_distances(
    positions: NDArray[np.float64],
    origin: NDArray[np.float64],
    normal: NDArray[np.float64],
    *,
    scale_floor: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int8]]:
    """Signed distances, per-vertex snapping tolerances, and side signs (`-1`, `0`, `+1`)."""
    floor = (
        float(np.linalg.norm(np.ptp(positions, axis=0)))
        if scale_floor is None and len(positions)
        else (scale_floor or 0.0)
    )
    mesh_scale = max(floor, _MIN_SCALE)
    dist = (positions - origin) @ normal
    scale = np.abs(positions) @ np.abs(normal) + abs(float(origin @ normal))
    eps = _PLANE_EPS * np.maximum(scale, mesh_scale)
    side = np.where(dist > eps, 1, np.where(dist < -eps, -1, 0)).astype(np.int8)
    return dist, eps, side


def _dedup_cycle(verts: list[_ClipVertex]) -> list[_ClipVertex]:
    cleaned = [v for i, v in enumerate(verts) if i == 0 or v.out_point != verts[i - 1].out_point]
    if len(cleaned) > 1 and cleaned[0].out_point == cleaned[-1].out_point:
        cleaned.pop()
    return cleaned


def _collect_kept_chains(ring: list[_ClipVertex], kept_edge: list[bool]) -> list[list[_ClipVertex]]:
    count = len(ring)
    start_after = next(i for i, keep in enumerate(kept_edge) if not keep)
    chains: list[list[_ClipVertex]] = []
    current: list[_ClipVertex] = []
    for offset in range(1, count + 1):
        idx = (start_after + offset) % count
        nxt = (idx + 1) % count
        if kept_edge[idx]:
            if not current:
                current.append(ring[idx])
            current.append(ring[nxt])
        elif current:
            chains.append(current)
            current = []
    if current:
        chains.append(current)
    return chains


def _single_chain_piece(chain: list[_ClipVertex]) -> tuple[list[list[_ClipVertex]], list[tuple[int, int]]]:
    cleaned = _dedup_cycle(chain)
    out_a, out_b = chain[-1].out_point, chain[0].out_point
    cut_edges = [(out_a, out_b)] if out_a != out_b else []
    return ([cleaned] if len(cleaned) >= TRIANGLE else []), cut_edges


def _stitch_chains(
    chains: list[list[_ClipVertex]],
    along: NDArray[np.float64],
    face_id: int,
) -> tuple[list[list[_ClipVertex]], list[tuple[int, int]]]:
    if len(chains) == 1:
        return _single_chain_piece(chains[0])

    # Pair EXIT (0) -> ENTRY (1) along `+along` so simple convex and concave polygons split cleanly without bridges.
    endpoints = sorted(
        [
            *((float(ch[-1].pos @ along), 0, idx) for idx, ch in enumerate(chains)),
            *((float(ch[0].pos @ along), 1, idx) for idx, ch in enumerate(chains)),
        ],
        key=lambda item: (item[0], item[1], item[2]),
    )
    next_chain: dict[int, int] = {}
    cut_edges: list[tuple[int, int]] = []
    for pair_idx in range(len(chains)):
        _, kind_a, exit_idx = endpoints[2 * pair_idx]
        _, kind_b, entry_idx = endpoints[2 * pair_idx + 1]
        if kind_a != 0 or kind_b != 1:
            message = f"cannot split self-intersecting face {face_id} with plane"
            raise ValueError(message)
        next_chain[exit_idx] = entry_idx
        out_a, out_b = chains[exit_idx][-1].out_point, chains[entry_idx][0].out_point
        if out_a != out_b:
            cut_edges.append((out_a, out_b))

    visited: set[int] = set()
    polygons: list[list[_ClipVertex]] = []
    for seed in range(len(chains)):
        if seed in visited:
            continue
        combined: list[_ClipVertex] = []
        cur = seed
        while cur not in visited:
            visited.add(cur)
            combined.extend(chains[cur])
            cur = next_chain[cur]
        cleaned = _dedup_cycle(combined)
        if len(cleaned) >= TRIANGLE:
            polygons.append(cleaned)
    return polygons, cut_edges


def _csr_dict(rows: Sequence[Sequence[tuple[int, float]]]) -> dict[str, Any]:
    offsets, indices, weights = carry.sources(rows)
    return {"offsets": offsets, "indices": indices, "weights": weights}


def _edge_kept(a: _ClipVertex, b: _ClipVertex, along: NDArray[np.float64]) -> bool:
    return a.side > 0 or b.side > 0 or (a.side == 0 and b.side == 0 and float((b.pos - a.pos) @ along) > 0.0)


class _PlaneClipper:
    def __init__(self, tables: MeshTables, origin: NDArray[np.float64], normal: NDArray[np.float64]) -> None:
        pos_f32 = np.asarray(tables.point["position"], dtype=np.float32)
        self.positions = pos_f32.astype(np.float64)
        self.old_point_ids = np.asarray(tables.point["id"], dtype=np.uint64)
        self.old_face_ids = np.asarray(tables.face["id"], dtype=np.uint64)
        self.poly_faces = polygon_faces(tables.corner, tables.face)
        self.normal = normal
        self.dist, _, self.side = plane_distances(self.positions, origin, normal)
        self.pos_rep = native.position_remap(pos_f32)

        self.kept_orig_map: dict[int, int] = {}
        self.cut_edge_map: dict[tuple[int, int], tuple[int, NDArray[np.float64]]] = {}
        self.points: list[_OutPoint] = []
        self.out_faces_pts: list[list[int]] = []
        self.out_corner_sources: list[tuple[tuple[int, float], ...]] = []
        self.out_face_parents: list[list[int]] = []
        self.out_face_old_ids: list[int | None] = []
        self.explicit_cut_edges: set[tuple[int, int]] = set()
        self.discarded_plane_edges: set[tuple[int, int]] = set()
        self.removed_faces = 0
        self.split_faces = 0

    def _kept_point(self, old_row: int) -> int:
        if (existing := self.kept_orig_map.get(old_row)) is not None:
            return existing
        new_row = len(self.points)
        self.kept_orig_map[old_row] = new_row
        self.points.append(
            _OutPoint(
                self.positions[old_row],
                [(old_row, 1.0)],
                [int(self.old_point_ids[old_row])],
                old_row,
                int(self.side[old_row]) == 0,
            )
        )
        return new_row

    def _cut_point(self, u: int, v: int, w_u: float, w_v: float) -> tuple[int, NDArray[np.float64]]:
        key = (u, v) if u < v else (v, u)
        if (existing := self.cut_edge_map.get(key)) is not None:
            return existing
        lo, hi = key
        w_lo, w_hi = (w_u, w_v) if u < v else (w_v, w_u)
        pos_mid = (w_lo * self.positions[lo] + w_hi * self.positions[hi]).astype(np.float32).astype(np.float64)
        new_row = len(self.points)
        self.points.append(
            _OutPoint(
                pos_mid,
                [(lo, w_lo), (hi, w_hi)],
                [int(self.old_point_ids[lo]), int(self.old_point_ids[hi])],
                None,
                on_plane=True,
            )
        )
        self.cut_edge_map[key] = (new_row, pos_mid)
        return new_row, pos_mid

    def _note_discarded_plane_edge(self, u: int, v: int) -> None:
        pu, pv = int(self.pos_rep[u]), int(self.pos_rep[v])
        if pu != pv:
            self.discarded_plane_edges.add((pu, pv) if pu < pv else (pv, pu))

    def _build_ring(self, face_pts: Sequence[int], face_corners: Sequence[int]) -> list[_ClipVertex]:
        ring: list[_ClipVertex] = []
        n_verts = len(face_pts)
        for idx in range(n_verts):
            u, v = face_pts[idx], face_pts[(idx + 1) % n_verts]
            cu, cv = face_corners[idx], face_corners[(idx + 1) % n_verts]
            su, sv = int(self.side[u]), int(self.side[v])
            ring.append(_ClipVertex(self._kept_point(u) if su >= 0 else -1, ((cu, 1.0),), self.positions[u], su))
            if su * sv < 0:
                # Interpolate pos -> neg so duplicate-vertex UV seams get bit-identical cut positions.
                d_pos, d_neg = (
                    (float(self.dist[u]), float(self.dist[v])) if su > 0 else (float(self.dist[v]), float(self.dist[u]))
                )
                t_pos_to_neg = d_pos / (d_pos - d_neg)
                w_u = (1.0 - t_pos_to_neg) if su > 0 else t_pos_to_neg
                out_mid, mid_pos = self._cut_point(u, v, w_u, 1.0 - w_u)
                ring.append(_ClipVertex(out_mid, ((cu, w_u), (cv, 1.0 - w_u)), mid_pos, 0))
        return ring

    def _split_single_chain(
        self,
        face_pts: Sequence[int],
        face_corners: Sequence[int],
    ) -> tuple[list[list[_ClipVertex]], list[tuple[int, int]]]:
        ring = self._build_ring(face_pts, face_corners)
        m = len(ring)
        kept_edge = [ring[i].side > 0 or ring[(i + 1) % m].side > 0 for i in range(m)]
        return _single_chain_piece(_collect_kept_chains(ring, kept_edge)[0])

    def _clip_triangle(
        self,
        tri_pts: tuple[int, int, int],
        tri_corners: tuple[int, int, int],
    ) -> tuple[list[list[_ClipVertex]], list[tuple[int, int]]]:
        t_sides = [int(self.side[v]) for v in tri_pts]
        if min(t_sides) >= 0:
            kept = [
                _ClipVertex(self._kept_point(v), ((c, 1.0),), self.positions[v], s)
                for v, c, s in zip(tri_pts, tri_corners, t_sides, strict=True)
            ]
            return [kept], []
        if max(t_sides) <= 0:
            for idx in range(TRIANGLE):
                u, v = tri_pts[idx], tri_pts[(idx + 1) % TRIANGLE]
                if self.side[u] == 0 and self.side[v] == 0:
                    self._note_discarded_plane_edge(u, v)
            return [], []
        return self._split_single_chain(tri_pts, tri_corners)

    def _split_fan(
        self,
        face_pts: Sequence[int],
        face_corners: Sequence[int],
    ) -> tuple[list[list[_ClipVertex]], list[tuple[int, int]]]:
        # Follow Kata's own fan triangulation (`packing.triangles`) so +normal and -normal halves partition the face.
        pieces: list[list[_ClipVertex]] = []
        cut_edges: list[tuple[int, int]] = []
        for k in range(1, len(face_pts) - 1):
            tri_pieces, tri_cuts = self._clip_triangle(
                (face_pts[0], face_pts[k], face_pts[k + 1]),
                (face_corners[0], face_corners[k], face_corners[k + 1]),
            )
            pieces.extend(tri_pieces)
            cut_edges.extend(tri_cuts)
        return pieces, cut_edges

    def _split_polygon(
        self,
        f_idx: int,
        face_pts: Sequence[int],
        face_corners: Sequence[int],
    ) -> tuple[list[list[_ClipVertex]], list[tuple[int, int]]]:
        n_verts = len(face_pts)
        if n_verts == TRIANGLE:
            return self._split_single_chain(face_pts, face_corners)

        nonzero = [int(self.side[v]) for v in face_pts if self.side[v] != 0]
        transitions = sum(nonzero[i] != nonzero[(i + 1) % len(nonzero)] for i in range(len(nonzero)))
        has_on_plane_edge = any(
            self.side[face_pts[i]] == 0 and self.side[face_pts[(i + 1) % n_verts]] == 0 for i in range(n_verts)
        )
        if transitions == _SINGLE_CUT_TRANSITIONS and not has_on_plane_edge:
            return self._split_single_chain(face_pts, face_corners)

        pts = self.positions[list(face_pts)]
        rel = pts - pts.mean(axis=0)
        radius = float(np.linalg.norm(rel, axis=1).max())
        face_n = np.cross(rel, np.roll(rel, -1, axis=0)).sum(axis=0)
        face_n_len = float(np.linalg.norm(face_n))
        is_nondeg = radius > 0.0 and face_n_len > _ZERO_EPS * radius * radius
        is_planar = is_nondeg and float(np.max(np.abs(rel @ (face_n / face_n_len)))) <= _PLANE_EPS * radius
        along = np.cross(self.normal, face_n)
        along_len = float(np.linalg.norm(along))
        has_along = is_nondeg and along_len > _ZERO_EPS * face_n_len

        if (transitions > _SINGLE_CUT_TRANSITIONS and not is_planar) or not has_along:
            return self._split_fan(face_pts, face_corners)

        along /= along_len
        ring = self._build_ring(face_pts, face_corners)
        m = len(ring)
        kept_edge = [_edge_kept(ring[i], ring[(i + 1) % m], along) for i in range(m)]
        for idx in range(n_verts):
            u, v = face_pts[idx], face_pts[(idx + 1) % n_verts]
            on_plane = self.side[u] == 0 and self.side[v] == 0
            if on_plane and float((self.positions[v] - self.positions[u]) @ along) <= 0.0:
                self._note_discarded_plane_edge(u, v)

        return _stitch_chains(_collect_kept_chains(ring, kept_edge), along, int(self.old_face_ids[f_idx]))

    def run(self) -> PlaneClipResult:
        corner_offset = 0
        for f_idx, f_pts in enumerate(self.poly_faces):
            f_len = len(f_pts)
            f_corners = range(corner_offset, corner_offset + f_len)
            corner_offset += f_len
            f_sides = [int(self.side[v]) for v in f_pts]

            if min(f_sides) >= 0:
                self.out_faces_pts.append([self._kept_point(v) for v in f_pts])
                self.out_corner_sources.extend(((c, 1.0),) for c in f_corners)
                self.out_face_parents.append([f_idx])
                self.out_face_old_ids.append(int(self.old_face_ids[f_idx]))
            elif max(f_sides) <= 0:
                self.removed_faces += 1
                for idx in range(f_len):
                    u, v = f_pts[idx], f_pts[(idx + 1) % f_len]
                    if self.side[u] == 0 and self.side[v] == 0:
                        self._note_discarded_plane_edge(u, v)
            else:
                self.split_faces += 1
                pieces, cut_pairs = self._split_polygon(f_idx, f_pts, f_corners)
                for a, b in cut_pairs:
                    self.explicit_cut_edges.add((a, b) if a < b else (b, a))
                for piece in pieces:
                    self.out_faces_pts.append([vert.out_point for vert in piece])
                    self.out_corner_sources.extend(vert.corner_src for vert in piece)
                    self.out_face_parents.append([f_idx])
                    self.out_face_old_ids.append(None)

        if not self.out_faces_pts:
            message = "plane leaves no faces on the kept side; flip plane['normal'] or move plane['origin']"
            raise ValueError(message)
        return self._finalize()

    def _collect_cut_edges(
        self,
        inv: NDArray[np.intp],
        final_faces: Sequence[Sequence[int]],
        ordered_points: Sequence[_OutPoint],
    ) -> NDArray[np.intp]:
        cut_edge_set = {
            (fa, fb) if fa < fb else (fb, fa)
            for a, b in self.explicit_cut_edges
            if (fa := int(inv[a])) != (fb := int(inv[b]))
        }
        if self.discarded_plane_edges:
            for face in final_faces:
                f_len = len(face)
                for idx in range(f_len):
                    a, b = face[idx], face[(idx + 1) % f_len]
                    pa_pt, pb_pt = ordered_points[a], ordered_points[b]
                    if pa_pt.on_plane and pb_pt.on_plane and pa_pt.orig_row is not None and pb_pt.orig_row is not None:
                        ra, rb = int(self.pos_rep[pa_pt.orig_row]), int(self.pos_rep[pb_pt.orig_row])
                        if ra != rb and ((ra, rb) if ra < rb else (rb, ra)) in self.discarded_plane_edges:
                            cut_edge_set.add((a, b) if a < b else (b, a))
        return (
            np.asarray(sorted(cut_edge_set), dtype=np.intp).reshape(-1, 2)
            if cut_edge_set
            else np.empty((0, 2), dtype=np.intp)
        )

    def _finalize(self) -> PlaneClipResult:
        # Keep surviving original points in ascending original row order, followed by newly created cut points.
        orig_pairs = sorted((pt.orig_row, r) for r, pt in enumerate(self.points) if pt.orig_row is not None)
        orig_order = [r for _, r in orig_pairs]
        new_order = [r for r, pt in enumerate(self.points) if pt.orig_row is None]
        order = orig_order + new_order
        inv = np.empty(len(order), dtype=np.intp)
        for final_row, tmp_row in enumerate(order):
            inv[tmp_row] = final_row

        ordered = [self.points[r] for r in order]
        fresh_pt_ids = fresh_ids(self.old_point_ids, len(new_order))
        final_point_ids = np.array(
            [int(self.old_point_ids[old_r]) for old_r, _ in orig_pairs] + fresh_pt_ids.tolist(),
            dtype=np.uint64,
        )
        final_faces = [[int(inv[p]) for p in face] for face in self.out_faces_pts]
        fresh_f_ids = iter(fresh_ids(self.old_face_ids, sum(fid is None for fid in self.out_face_old_ids)).tolist())
        final_face_ids = np.array(
            [fid if fid is not None else next(fresh_f_ids) for fid in self.out_face_old_ids],
            dtype=np.uint64,
        )

        cut_edges = self._collect_cut_edges(inv, final_faces, ordered)
        stencil = {
            "positions": np.asarray([pt.pos for pt in ordered], dtype=np.float32),
            "corner_points": np.asarray([p for face in final_faces for p in face], dtype=np.uint32),
            "face_sizes": np.asarray([len(face) for face in final_faces], dtype=np.uint32),
            "point_ids": final_point_ids,
            "face_ids": final_face_ids,
            "face_parents": self.out_face_parents,
            "point_sources": _csr_dict([pt.sources for pt in ordered]),
            "corner_sources": _csr_dict(self.out_corner_sources),
            "point_origins": [pt.origins for pt in ordered],
            "new_region": None,
        }
        new_point_ids = fresh_pt_ids.tolist()
        origins_report = {
            str(int(final_point_ids[len(orig_order) + k])): ordered[len(orig_order) + k].origins
            for k in range(len(new_order))
        }
        warnings = (
            ["plane did not cut the mesh; all faces lie on the kept side"]
            if self.removed_faces == 0 and self.split_faces == 0
            else []
        )
        report = {
            "points": [len(self.positions), len(ordered)],
            "faces": [len(self.poly_faces), len(final_faces)],
            "removed_faces": self.removed_faces,
            "split_faces": self.split_faces,
            "boundary_edges": sum(1 for count in surviving_edge_counts(final_faces).values() if count == 1),
            "cut_edges": len(cut_edges),
            "new_vertices": new_point_ids,
            "warnings": warnings,
        }
        return PlaneClipResult(stencil, cut_edges, new_point_ids, origins_report, report)


def clip_mesh_by_plane(
    tables: MeshTables,
    origin: NDArray[np.float64],
    normal: NDArray[np.float64],
) -> PlaneClipResult:
    """Clip a polygon mesh to the half-space `(p - origin) · normal >= 0`, returning a `transfer.apply` stencil."""
    return _PlaneClipper(tables, origin, normal).run()
