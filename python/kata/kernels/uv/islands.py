"""Pure-array UV island extraction, temporary hole capping, axis alignment, and metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.uv.triangulate import fan_triangles, uv_corner_triangles

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

AREA_EPS = 1e-18
FLIP_AREA_EPS = 1e-12
UV_WELD_EPS = 1e-5
_NORM_EPS = 1e-12
_LEN_EPS = 1e-15
_MIN_POLY_VERTS = 3
_VEC3_DIM = 3
_UV_DIM = 2
_EDGE_INCIDENCE_MANIFOLD = 2
_AXIS_REF_TOL = 0.1
_CARDINAL_AXES: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}
_PRINCIPAL_AXIS = "principal"


@dataclass
class IslandData:
    """Single topological or UV-connected island in local vertex indexing."""

    positions: NDArray[np.float64]
    orig_points: NDArray[np.intp]
    polygons: list[list[int]]
    triangles: NDArray[np.intp]
    uvs: NDArray[np.float64]
    faces: NDArray[np.intp]
    area_3d: float
    area_2d: float


@dataclass(frozen=True, slots=True)
class _PolyTopology:
    positions: NDArray[np.float64]
    sizes: NDArray[np.int64]
    starts: NDArray[np.int64]
    corners: NDArray[np.intp]
    initial_uvs: NDArray[np.float64] | None = None


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def face_starts(face_sizes: NDArray[np.int64]) -> NDArray[np.int64]:
    """Compute starting corner index for each polygon face."""
    if len(face_sizes) == 0:
        return np.empty(0, dtype=np.int64)
    return np.asarray(np.cumsum(face_sizes) - face_sizes, dtype=np.int64)


def tri_areas_3d(positions: NDArray[np.float64], triangles: NDArray[np.intp]) -> NDArray[np.float64]:
    """Return unsigned 3D triangle areas `(T,)`."""
    if len(triangles) == 0:
        return np.empty(0, dtype=np.float64)
    p0 = positions[triangles[:, 0]]
    p1 = positions[triangles[:, 1]]
    p2 = positions[triangles[:, 2]]
    return np.asarray(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1), dtype=np.float64)


def tri_signed_areas_2d(uvs: NDArray[np.float64], triangles: NDArray[np.intp]) -> NDArray[np.float64]:
    """Return signed 2D triangle areas under Kata's top-left V-down convention (positive = unflipped)."""
    if len(triangles) == 0:
        return np.empty(0, dtype=np.float64)
    a = uvs[triangles[:, 0]]
    b = uvs[triangles[:, 1]]
    c = uvs[triangles[:, 2]]
    return np.asarray(
        0.5 * ((b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) - (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])),
        dtype=np.float64,
    )


def count_flipped(uvs: NDArray[np.float64], triangles: NDArray[np.intp]) -> int:
    """Count triangles with negative or non-finite signed UV area under top-left V-down convention."""
    areas = tri_signed_areas_2d(uvs, triangles)
    return int(np.count_nonzero(~np.isfinite(areas) | (areas < -FLIP_AREA_EPS)))


def _uvs_close(a: NDArray[np.float64], b: NDArray[np.float64]) -> bool:
    return abs(float(a[0] - b[0])) <= UV_WELD_EPS and abs(float(a[1] - b[1])) <= UV_WELD_EPS


def _build_single_island(
    isl_id: int,
    faces: list[int],
    links: list[tuple[int, int, int, int]],
    topo: _PolyTopology,
    corner_map: list[tuple[int, int] | None],
) -> IslandData:
    initial_uvs = topo.initial_uvs
    local_offset: dict[int, int] = {}
    n_local_corners = 0
    for f in faces:
        local_offset[f] = n_local_corners
        n_local_corners += int(topo.sizes[f])

    uf = _UnionFind(n_local_corners)
    for fa, ea, fb, eb in links:
        off_a, sz_a = local_offset[fa], int(topo.sizes[fa])
        off_b, sz_b = local_offset[fb], int(topo.sizes[fb])
        uf.union(off_a + ea, off_b + (eb + 1) % sz_b)
        uf.union(off_a + (ea + 1) % sz_a, off_b + eb)

    root_to_vert: dict[int, int] = {}
    isl_pos: list[NDArray[np.float64]] = []
    isl_orig: list[int] = []
    isl_uvs: list[NDArray[np.float64]] = []
    isl_polys: list[list[int]] = []

    for f in faces:
        sz = int(topo.sizes[f])
        orig_start = int(topo.starts[f])
        loc_start = local_offset[f]
        poly_verts: list[int] = []
        for k in range(sz):
            root = uf.find(loc_start + k)
            orig_pt = int(topo.corners[orig_start + k])
            v_idx = root_to_vert.get(root)
            if v_idx is None:
                v_idx = len(isl_pos)
                root_to_vert[root] = v_idx
                isl_pos.append(topo.positions[orig_pt])
                isl_orig.append(orig_pt)
                if initial_uvs is not None:
                    isl_uvs.append(initial_uvs[orig_start + k])
            corner_map[orig_start + k] = (isl_id, v_idx)
            poly_verts.append(v_idx)
        isl_polys.append(poly_verts)

    pos_arr = np.asarray(isl_pos, dtype=np.float64).reshape(-1, _VEC3_DIM)
    uv_arr = (
        np.asarray(isl_uvs, dtype=np.float64).reshape(-1, _UV_DIM)
        if initial_uvs is not None
        else np.zeros((len(pos_arr), _UV_DIM), dtype=np.float64)
    )
    vertices = np.concatenate(isl_polys).astype(np.intp, copy=False)
    sizes = topo.sizes[faces]
    triangles = fan_triangles(sizes) if initial_uvs is None else uv_corner_triangles(uv_arr[vertices], sizes, None)
    tris_arr = vertices[triangles]
    a3 = float(tri_areas_3d(pos_arr, tris_arr).sum())
    a2 = float(np.abs(tri_signed_areas_2d(uv_arr, tris_arr)).sum()) if initial_uvs is not None else 0.0
    return IslandData(
        positions=pos_arr,
        orig_points=np.asarray(isl_orig, dtype=np.intp),
        polygons=isl_polys,
        triangles=tris_arr,
        uvs=uv_arr,
        faces=np.asarray(faces, dtype=np.intp),
        area_3d=a3,
        area_2d=a2,
    )


def _islands_from_links(
    topo: _PolyTopology,
    crossable: list[tuple[int, int, int, int]],
    *,
    face_mask: NDArray[np.bool_] | None,
) -> tuple[list[IslandData], list[tuple[int, int] | None]]:
    labels = uv_face_labels(len(topo.sizes), crossable)
    island_faces: dict[int, list[int]] = {}
    for face, label in enumerate(labels.tolist()):
        if face_mask is None or face_mask[face]:
            island_faces.setdefault(label, []).append(face)

    links_by_island: dict[int, list[EdgeLink]] = {label: [] for label in island_faces}
    for link in crossable:
        links_by_island[int(labels[link[0]])].append(link)

    corner_map: list[tuple[int, int] | None] = [None] * len(topo.corners)
    islands = [
        _build_single_island(isl_id, faces, links_by_island[label], topo, corner_map)
        for isl_id, (label, faces) in enumerate(island_faces.items())
    ]
    return islands, corner_map


def edge_incidences(
    sizes: NDArray[np.int64],
    starts: NDArray[np.int64],
    corners: NDArray[np.intp],
    face_mask: NDArray[np.bool_] | None = None,
) -> dict[tuple[int, int], list[tuple[int, int, bool]]]:
    incidences: dict[tuple[int, int], list[tuple[int, int, bool]]] = {}
    for f in range(len(sizes)):
        if face_mask is not None and not bool(face_mask[f]):
            continue
        sz = int(sizes[f])
        st = int(starts[f])
        for e in range(sz):
            u = int(corners[st + e])
            v = int(corners[st + (e + 1) % sz])
            key = (u, v) if u < v else (v, u)
            incidences.setdefault(key, []).append((f, e, u < v))
    return incidences


def extract_topology_islands(
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    seam_edges: set[tuple[int, int]] | None = None,
) -> tuple[list[IslandData], list[tuple[int, int] | None]]:
    """Split a polygon mesh into islands along `seam_edges` (including interior dart slits)."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_DIM)
    sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
    c_arr = np.asarray(corners, dtype=np.intp).reshape(-1)
    starts = face_starts(sizes)
    seam_set = seam_edges or set()
    incidences = edge_incidences(sizes, starts, c_arr)

    crossable: list[tuple[int, int, int, int]] = []
    for key, inc in incidences.items():
        if key not in seam_set and (link := manifold_link(inc)):
            crossable.append(link)
    topo = _PolyTopology(pos, sizes, starts, c_arr)
    return _islands_from_links(topo, crossable, face_mask=None)


type EdgeLink = tuple[int, int, int, int]


def manifold_link(inc: list[tuple[int, int, bool]]) -> EdgeLink | None:
    if len(inc) != _EDGE_INCIDENCE_MANIFOLD:
        return None
    (f0, e0, d0), (f1, e1, d1) = inc
    return (f0, e0, f1, e1) if f0 != f1 and d0 != d1 else None


def continuous_uv_edge(
    link: EdgeLink, starts: NDArray[np.int64], sizes: NDArray[np.int64], uv_arr: NDArray[np.float64]
) -> bool:
    f0, e0, f1, e1 = link
    s0, sz0 = int(starts[f0]), int(sizes[f0])
    s1, sz1 = int(starts[f1]), int(sizes[f1])
    a0, a1 = uv_arr[s0 + e0], uv_arr[s0 + (e0 + 1) % sz0]
    b0, b1 = uv_arr[s1 + e1], uv_arr[s1 + (e1 + 1) % sz1]
    return _uvs_close(a0, b1) and _uvs_close(a1, b0)


def uv_edge_links(
    sizes: NDArray[np.int64],
    starts: NDArray[np.int64],
    c_arr: NDArray[np.intp],
    uv_arr: NDArray[np.float64],
    face_mask: NDArray[np.bool_] | None = None,
) -> tuple[list[EdgeLink], list[EdgeLink]]:
    """Partition manifold face-edge pairs into continuous links and split UV seams."""
    incidences = edge_incidences(sizes, starts, c_arr, face_mask)

    crossable: list[EdgeLink] = []
    seams: list[EdgeLink] = []
    for inc in incidences.values():
        if link := manifold_link(inc):
            (crossable if continuous_uv_edge(link, starts, sizes, uv_arr) else seams).append(link)
    return crossable, seams


def uv_face_labels(count: int, links: list[EdgeLink]) -> NDArray[np.intp]:
    """Assign a positive island ID per face, reserving zero for empty texels."""
    groups = _UnionFind(count)
    for a, _, b, _ in links:
        groups.union(a, b)
    return np.array([groups.find(i) + 1 for i in range(count)], dtype=np.intp)


def extract_uv_islands(
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    face_mask: NDArray[np.bool_] | None = None,
) -> tuple[list[IslandData], list[tuple[int, int] | None]]:
    """Extract UV-connected islands matching Rust `extract_uv_islands` welding rules."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_DIM)
    sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
    c_arr = np.asarray(corners, dtype=np.intp).reshape(-1)
    uv_arr = np.asarray(corner_uvs, dtype=np.float64).reshape(-1, _UV_DIM)
    starts = face_starts(sizes)
    crossable, _ = uv_edge_links(sizes, starts, c_arr, uv_arr, face_mask)
    topo = _PolyTopology(pos, sizes, starts, c_arr, initial_uvs=uv_arr)
    return _islands_from_links(topo, crossable, face_mask=face_mask)


def _trace_boundary_adj(adj: dict[int, list[int]]) -> list[list[int]]:
    loops: list[list[int]] = []
    while adj:
        start = min(adj)
        cur = start
        run: list[int] = []
        while True:
            run.append(cur)
            nbrs = adj.get(cur)
            if not nbrs:
                break
            nxt = nbrs.pop(0)
            if not nbrs:
                del adj[cur]
            if nxt == start:
                break
            cur = nxt
        if len(run) >= _MIN_POLY_VERTS:
            loops.append(run)
    return loops


def boundary_loops(polygons: Sequence[Sequence[int]]) -> list[list[int]]:
    """Trace directed boundary half-edge loops reversed for cap winding `(b -> a)`."""
    directed = {(int(poly[k]), int(poly[(k + 1) % len(poly)])) for poly in polygons for k in range(len(poly))}
    # Reversed half-edges ensure cap fan `[u, v, hub]` matches surrounding face orientation.
    adj: dict[int, list[int]] = {}
    for a, b in directed:
        if (b, a) not in directed:
            adj.setdefault(b, []).append(a)
    for nbrs in adj.values():
        nbrs.sort()
    return _trace_boundary_adj(adj)


def _loop_perimeter(positions: NDArray[np.float64], loop: list[int]) -> float:
    pts = positions[np.asarray(loop, dtype=np.intp)]
    rolled = np.roll(pts, -1, axis=0)
    return float(np.linalg.norm(rolled - pts, axis=1).sum())


def cap_island_holes(
    island: IslandData,
    *,
    allowed_edges: set[tuple[int, int]] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.uint32], NDArray[np.uint32], int]:
    """Temporarily cap interior boundary loops of an island with centroid triangle fans."""
    loops = boundary_loops(island.polygons)
    pts_list = [row.copy() for row in island.positions]
    polys: list[list[int]] = [list(poly) for poly in island.polygons]

    filled = 0
    if len(loops) > 1:
        perims = [_loop_perimeter(island.positions, loop) for loop in loops]
        outer_idx = int(np.argmax(perims))
        for idx, loop in enumerate(loops):
            if idx == outer_idx:
                continue
            if allowed_edges is not None:
                orig_edges = {
                    (
                        min(int(island.orig_points[a]), int(island.orig_points[b])),
                        max(int(island.orig_points[a]), int(island.orig_points[b])),
                    )
                    for a, b in zip(loop, [*loop[1:], loop[0]], strict=True)
                }
                if not (orig_edges & allowed_edges):
                    continue
            hub = len(pts_list)
            pts_list.append(island.positions[np.asarray(loop, dtype=np.intp)].mean(axis=0))
            polys.extend([a, b, hub] for a, b in zip(loop, [*loop[1:], loop[0]], strict=True))
            filled += 1

    capped_pos = np.asarray(pts_list, dtype=np.float32)
    capped_sizes = np.asarray([len(p) for p in polys], dtype=np.uint32)
    capped_corners = np.asarray([v for p in polys for v in p], dtype=np.uint32)
    return capped_pos, capped_sizes, capped_corners, filled


def _principal_axis(positions: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(positions) < _UV_DIM:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    centered = positions - positions.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    vec = np.asarray(vh[0], dtype=np.float64)
    # Orient deterministically: prefer +Y up, else +Z forward, else +X left.
    if abs(float(vec[1])) > _AXIS_REF_TOL:
        return -vec if vec[1] < 0.0 else vec
    if abs(float(vec[2])) > _AXIS_REF_TOL:
        return -vec if vec[2] < 0.0 else vec
    return -vec if vec[0] < 0.0 else vec


def resolve_align_axis(positions: NDArray[np.float64], axis_spec: Sequence[float] | str) -> NDArray[np.float64]:
    """Resolve an `align_axis` specification (`'+y'`, `'+z'`, `'principal'`, or 3D vector) to a unit 3D vector."""
    if isinstance(axis_spec, str):
        key = axis_spec.strip().lower()
        if key in _CARDINAL_AXES:
            return np.asarray(_CARDINAL_AXES[key], dtype=np.float64)
        if key == _PRINCIPAL_AXIS:
            return _principal_axis(positions)
        allowed = sorted([*_CARDINAL_AXES, _PRINCIPAL_AXIS])
        message = f"unknown align_axis {axis_spec!r}; expected a 3D vector or one of {allowed}"
        raise ValueError(message)

    if isinstance(axis_spec, bool) or len(axis_spec) != _VEC3_DIM:
        message = f"align_axis vector must have length 3, got {axis_spec!r}"
        raise ValueError(message)
    vec = np.asarray(axis_spec, dtype=np.float64)
    if not bool(np.all(np.isfinite(vec))):
        message = f"align_axis vector must be finite, got {axis_spec!r}"
        raise ValueError(message)
    norm = float(np.linalg.norm(vec))
    if norm <= _NORM_EPS:
        message = "align_axis vector must be non-zero"
        raise ValueError(message)
    return np.asarray(vec / norm, dtype=np.float64)


def rotate_uvs_2d(uvs: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    """Rotate 2D UV coordinates counter-clockwise in `(u, v)` by `angle_rad`."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    return np.asarray(uvs @ rot, dtype=np.float64)


def align_uvs_to_axis(
    positions: NDArray[np.float64],
    triangles: NDArray[np.intp],
    uvs: NDArray[np.float64],
    axis_vec: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rotate `uvs` rigidly so the area-weighted 3D gradient of `dot(pos, axis_vec)` points along `-V`."""
    if len(triangles) == 0:
        return uvs.copy()
    areas = tri_areas_3d(positions, triangles)
    proj = positions @ axis_vec
    s0, s1, s2 = proj[triangles[:, 0]], proj[triangles[:, 1]], proj[triangles[:, 2]]
    uv0, uv1, uv2 = uvs[triangles[:, 0]], uvs[triangles[:, 1]], uvs[triangles[:, 2]]

    du1, dv1 = uv1[:, 0] - uv0[:, 0], uv1[:, 1] - uv0[:, 1]
    du2, dv2 = uv2[:, 0] - uv0[:, 0], uv2[:, 1] - uv0[:, 1]
    det = du1 * dv2 - dv1 * du2
    valid = (areas > AREA_EPS) & (np.abs(det) > AREA_EPS)
    if not bool(valid.any()):
        return uvs.copy()

    ds1, ds2 = s1[valid] - s0[valid], s2[valid] - s0[valid]
    det_v = det[valid]
    gu = (ds1 * dv2[valid] - ds2 * dv1[valid]) / det_v
    gv = (du1[valid] * ds2 - du2[valid] * ds1) / det_v
    grad_len = np.hypot(gu, gv)
    good = np.isfinite(grad_len) & (grad_len > _NORM_EPS)
    if not bool(good.any()):
        return uvs.copy()

    w = areas[valid][good]
    sum_u = float(np.dot(w, gu[good]))
    sum_v = float(np.dot(w, gv[good]))
    if math.hypot(sum_u, sum_v) <= _NORM_EPS:
        return uvs.copy()
    angle = -0.5 * math.pi - math.atan2(sum_v, sum_u)
    return rotate_uvs_2d(uvs, angle)


def _convex_hull_2d(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    sorted_pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def _cross(o: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[NDArray[np.float64]] = []
    for p in sorted_pts:
        while len(lower) >= _UV_DIM and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[NDArray[np.float64]] = []
    for p in reversed(sorted_pts):
        while len(upper) >= _UV_DIM and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def align_uvs_min_bbox(uvs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotate `uvs` rigidly to their minimum-area enclosing rectangle (major axis horizontal)."""
    pts = np.unique(np.round(uvs, decimals=10), axis=0)
    if len(pts) < _MIN_POLY_VERTS:
        return uvs.copy()
    hull = _convex_hull_2d(pts)
    if len(hull) < _MIN_POLY_VERTS:
        return uvs.copy()

    best_area = float("inf")
    best_angle = 0.0
    n_h = len(hull)
    for i in range(n_h):
        d = hull[(i + 1) % n_h] - hull[i]
        if math.hypot(float(d[0]), float(d[1])) <= _NORM_EPS:
            continue
        ang = -math.atan2(float(d[1]), float(d[0]))
        rot = rotate_uvs_2d(hull, ang)
        span = rot.max(axis=0) - rot.min(axis=0)
        area = float(span[0] * span[1])
        if area + _NORM_EPS < best_area:
            best_area = area
            best_angle = ang + 0.5 * math.pi if span[1] > span[0] else ang
    return rotate_uvs_2d(uvs, best_angle)


def _island_stretch_terms(isl: IslandData, global_scale: float) -> tuple[float, float]:
    if len(isl.triangles) == 0:
        return 0.0, 1.0
    p0 = isl.positions[isl.triangles[:, 0]]
    p1 = isl.positions[isl.triangles[:, 1]]
    p2 = isl.positions[isl.triangles[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    x1 = np.linalg.norm(e1, axis=1)
    two_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    valid = (x1 > _LEN_EPS) & (two_area > AREA_EPS)
    if not bool(valid.any()):
        return 0.0, 1.0
    x1_v, ta_v = x1[valid], two_area[valid]
    proj = np.einsum("ij,ij->i", e1[valid], e2[valid]) / x1_v
    a1, b1, b2 = 1.0 / x1_v, -proj / ta_v, x1_v / ta_v
    gx = np.stack([-a1, a1, np.zeros_like(a1)], axis=1)
    gy = np.stack([-(b1 + b2), b1, b2], axis=1)
    tri_uv = isl.uvs[isl.triangles[valid]] / global_scale
    j00 = np.einsum("ij,ij->i", gx, tri_uv[:, :, 0])
    j01 = np.einsum("ij,ij->i", gy, tri_uv[:, :, 0])
    j10 = np.einsum("ij,ij->i", gx, tri_uv[:, :, 1])
    j11 = np.einsum("ij,ij->i", gy, tri_uv[:, :, 1])
    sv_q = np.hypot(0.5 * (j00 + j11), 0.5 * (j10 - j01))
    sv_r = np.hypot(0.5 * (j00 - j11), 0.5 * (j10 + j01))
    s1 = np.maximum(sv_q + sv_r, _NORM_EPS)
    det = np.abs(j00 * j11 - j01 * j10)
    s2 = np.maximum(det / s1, _NORM_EPS)
    gamma_max, gamma_min = 1.0 / s2, 1.0 / s1
    weighted_sq = float(np.dot(0.5 * ta_v, 0.5 * (gamma_max**2 + gamma_min**2)))
    return weighted_sq, float(gamma_max.max())


def compute_stretch_metrics(islands: Sequence[IslandData]) -> dict[str, Any]:
    """Compute flip count, utilization, L2/Linf stretch, and texel-density CV across islands."""
    flipped = 0
    total_3d = 0.0
    total_2d = 0.0
    for isl in islands:
        total_3d += isl.area_3d
        areas = tri_signed_areas_2d(isl.uvs, isl.triangles)
        bad = ~np.isfinite(areas) | (areas < -FLIP_AREA_EPS)
        flipped += int(np.count_nonzero(bad))
        total_2d += float(areas[~bad & (areas > 0.0)].sum())

    global_scale = math.sqrt(total_2d / total_3d) if total_3d > AREA_EPS and total_2d > AREA_EPS else 1.0
    weighted_l2_sq = 0.0
    stretch_linf = 1.0
    for isl in islands:
        w_sq, g_max = _island_stretch_terms(isl, global_scale)
        weighted_l2_sq += w_sq
        stretch_linf = max(stretch_linf, g_max)

    stretch_l2 = math.sqrt(weighted_l2_sq / total_3d) if total_3d > AREA_EPS else 1.0
    densities = [math.sqrt(max(isl.area_2d, 0.0) / isl.area_3d) for isl in islands if isl.area_3d > AREA_EPS]
    if len(densities) <= 1:
        cv = 0.0
    else:
        arr_d = np.asarray(densities, dtype=np.float64)
        mean_d = float(arr_d.mean())
        cv = float(arr_d.std() / mean_d) if mean_d > AREA_EPS else 0.0

    return {
        "islands": len(islands),
        "flipped_triangles": flipped,
        "utilization": total_2d,
        "stretch_l2": stretch_l2,
        "stretch_linf": stretch_linf,
        "texel_density_cv": cv,
    }
