"""Pure-array BVH surface projection, welded component extraction, and upwind geodesic log-map charts."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels import native
from kata.kernels import normals as normal_kernel
from kata.kernels.cage import split_components

from .relief import RELIEF_ACTIVE_EPS, edge_pairs
from .surface import seam_rows

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_TRI_CORNERS = 3
_VEC3_COLS = 3
_NORMAL_EPS = 1e-12
_SCALE_EPS = 1e-12
_ANTIPODAL_EPS = 1e-12
_PARALLEL_AXIS_CUTOFF = 0.9
_BARY_TOL = 1e-5
_LOG_AREA_RATIO_MIN = 0.05
_LOG_EDGE_STRETCH_MAX = 2.5
_UPWIND_BASE_WEIGHT = 1e-4


@dataclass(frozen=True)
class SurfaceAnchor:
    """A target location, optionally constrained to a vertex row or one polygon's triangle rows."""

    point: NDArray[np.float64]
    vertex: int | None = None
    face: slice | None = None


@dataclass(frozen=True)
class LogAnchor:
    """A point on a triangle and the vertex seeding its heat solve."""

    seed_vertex: int
    point: NDArray[np.float64]
    triangle: int
    barycentric: NDArray[np.float64]


@dataclass(frozen=True)
class ComponentMesh:
    """Welded surface component with anchors in component coordinates."""

    positions: NDArray[np.float64]
    triangles: NDArray[np.int64]
    orig_to_comp: NDArray[np.int64]
    comp_to_orig: NDArray[np.int64]
    source: LogAnchor
    destination: LogAnchor | None


def _project(
    positions: NDArray[np.float64], triangles: NDArray[np.int64], queries: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    mesh = {
        "positions": np.ascontiguousarray(positions, dtype=np.float32),
        "indices": np.ascontiguousarray(triangles, dtype=np.uint32),
    }
    hits = native.closest_points(mesh, queries.astype(np.float32), np.arange(len(triangles), dtype=np.uint32))
    bary = hits["barycentric"].astype(np.float64)
    bary /= bary.sum(axis=1, keepdims=True)
    return hits["triangle"].astype(np.intp), bary


def _anchor(pos: NDArray[np.float64], tri: NDArray[np.int64], row: int, bary: NDArray[np.float64]) -> LogAnchor:
    corners = tri[row]
    return LogAnchor(int(corners[bary.argmax()]), bary @ pos[corners], row, bary)


def _bfs_component_triangles(triangles: NDArray[np.int64], num_verts: int, seed_tri: int) -> NDArray[np.int64]:
    vert_tris: list[list[int]] = [[] for _ in range(num_verts)]
    for ti, (a, b, c) in enumerate(triangles.tolist()):
        vert_tris[a].append(ti)
        vert_tris[b].append(ti)
        vert_tris[c].append(ti)
    seen = np.zeros(len(triangles), dtype=bool)
    seen[seed_tri] = True
    queue = [seed_tri]
    head = 0
    while head < len(queue):
        ti = queue[head]
        head += 1
        for v in triangles[ti].tolist():
            for nb_t in vert_tris[v]:
                if not seen[nb_t]:
                    seen[nb_t] = True
                    queue.append(nb_t)
    return np.flatnonzero(seen).astype(np.int64)


def _locate_anchors(
    positions: NDArray[np.float64],
    triangles: NDArray[np.int64],
    usable: NDArray[np.bool_],
    anchors: list[SurfaceAnchor],
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Keep vertex and landmark incidence. Only free XYZ queries can project across the whole surface."""
    faces = np.empty(len(anchors), dtype=np.intp)
    bary = np.zeros((len(anchors), _TRI_CORNERS), dtype=np.float64)
    free: list[int] = []
    valid = triangles[usable]
    for i, anchor in enumerate(anchors):
        label = "anchor_from" if i == 0 else "anchor_to"
        if anchor.vertex is not None:
            incident, corner = np.nonzero(valid == anchor.vertex)
            if not len(incident):
                message = f"{label} has no incident non-degenerate triangle"
                raise ValueError(message)
            faces[i] = incident[0]
            bary[i, corner[0]] = 1.0
        elif anchor.face is not None:
            rows = np.flatnonzero(usable)
            candidates = np.flatnonzero((rows >= anchor.face.start) & (rows < anchor.face.stop))
            if not len(candidates):
                message = f"{label} landmark has no non-degenerate triangle on its face"
                raise ValueError(message)
            hit, weights = _project(positions, valid[candidates], anchor.point[None, :])
            faces[i] = candidates[hit[0]]
            bary[i] = weights[0]
            corners = positions[valid[faces[i]]]
            if np.linalg.norm(bary[i] @ corners - anchor.point) > _BARY_TOL * np.linalg.norm(np.ptp(corners, axis=0)):
                message = f"{label} landmark lies outside its polygon"
                raise ValueError(message)
        else:
            free.append(i)
    if free:
        faces[free], bary[free] = _project(positions, valid, np.stack([anchors[i].point for i in free]))
    return faces, bary


def _usable_surface(
    positions: NDArray[np.float64], triangles: NDArray[np.int64]
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    if len(triangles) == 0:
        message = "geodesic relief transport requires a mesh with faces"
        raise ValueError(message)
    remap = seam_rows(positions, triangles)
    welded = remap[triangles]
    a, b, c = positions[welded].transpose(1, 0, 2)
    usable = np.any(np.cross(b - a, c - a), axis=1)
    if not usable.any():
        message = "geodesic relief transport requires at least one non-degenerate triangle"
        raise ValueError(message)

    return remap, usable


def _component_rows(remap: NDArray[np.intp], used: NDArray[np.intp]) -> NDArray[np.int64]:
    to_comp = np.full(len(remap), -1, dtype=np.int64)
    to_comp[used] = np.arange(len(used))
    return to_comp[remap]


def automatic_component(
    positions: NDArray[np.float64],
    triangles: NDArray[np.int64],
    amplitudes: NDArray[np.float64],
    warnings: list[str],
) -> ComponentMesh:
    """Select a sheet by relief amplitude before locating its center on that sheet."""
    remap, usable = _usable_surface(positions, triangles)
    components = split_components(len(positions), remap[triangles[usable]].astype(np.uint32))
    # A seam contributes once, including when the selection only touched one copy.
    weights = np.zeros_like(amplitudes)
    np.maximum.at(weights, remap, amplitudes)
    weights[weights <= RELIEF_ACTIVE_EPS] = 0.0
    totals = np.array([weights[used].sum() for used, _ in components])
    count = np.count_nonzero(totals)
    if not count:
        message = "no active relief lies on a usable face, give anchor_from on the desired surface"
        raise ValueError(message)
    if count > 1:
        warnings.append(
            f"relief spans {count} components. Using the largest total amplitude. Give anchor_from to choose another"
        )
    used, faces = components[int(totals.argmax())]
    pos = positions[used]
    tri = faces.astype(np.int64)
    center = np.average(pos, axis=0, weights=weights[used])
    face, bary = _project(pos, tri, center[None, :])
    source = _anchor(pos, tri, int(face[0]), bary[0])
    return ComponentMesh(pos, tri, _component_rows(remap, used), used, source, None)


def extract_connected_component(
    positions: NDArray[np.float64],
    triangles: NDArray[np.int64],
    seed_point: SurfaceAnchor,
    destination: SurfaceAnchor | None = None,
) -> ComponentMesh:
    """Locate anchors on usable faces and isolate the source component across split seams."""
    remap, usable = _usable_surface(positions, triangles)
    anchors = [seed_point] if destination is None else [seed_point, destination]
    faces, bary = _locate_anchors(positions, triangles, usable, anchors)
    welded = remap[triangles[usable]]
    component = _bfs_component_triangles(welded, len(positions), int(faces[0]))
    if destination is not None and faces[1] not in component:
        message = "anchor_from and anchor_to lie on disconnected surface components"
        raise ValueError(message)

    used, tri = np.unique(welded[component], return_inverse=True)
    pos = positions[used]
    rows = np.searchsorted(component, faces)
    return ComponentMesh(
        pos,
        tri,
        _component_rows(remap, used),
        used,
        _anchor(pos, tri, int(rows[0]), bary[0]),
        _anchor(pos, tri, int(rows[1]), bary[1]) if destination is not None else None,
    )


def _minimal_rotation(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - _ANTIPODAL_EPS:
        return np.eye(_VEC3_COLS, dtype=np.float64)
    if dot < -1.0 + _ANTIPODAL_EPS:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < _PARALLEL_AXIS_CUTOFF else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ref)
        axis = axis / float(np.linalg.norm(axis))
        return 2.0 * np.outer(axis, axis) - np.eye(_VEC3_COLS, dtype=np.float64)
    v = np.cross(a, b)
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(_VEC3_COLS, dtype=np.float64) + skew + (skew @ skew) / (1.0 + dot)


def _vertex_neighbors(triangles: NDArray[np.int64], num_verts: int) -> list[list[int]]:
    edges = edge_pairs(triangles)
    adj: list[list[int]] = [[] for _ in range(num_verts)]
    for u, v in edges.tolist():
        adj[u].append(v)
        adj[v].append(u)
    return adj


def _project_unit_tangent(vec: NDArray[np.float64], normal: NDArray[np.float64]) -> NDArray[np.float64]:
    proj = vec - float(np.dot(vec, normal)) * normal
    norm = float(np.linalg.norm(proj))
    if norm > _NORMAL_EPS:
        return proj / norm
    return normal_kernel.tangent_pair(normal[None, :], vec[None, :])[0].reshape(_VEC3_COLS)


def dijkstra_transport(
    positions: ArrayLike,
    triangles: ArrayLike,
    normals: ArrayLike,
    seed_vertex: int,
    seed_tangent: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fallback geodesic distances and parallel-transported unit tangent field along Dijkstra shortest paths."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_COLS)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, _TRI_CORNERS)
    vnorm = np.asarray(normals, dtype=np.float64).reshape(-1, _VEC3_COLS)
    n = len(pos)
    adj = _vertex_neighbors(tri, n)

    t0 = _project_unit_tangent(np.asarray(seed_tangent, dtype=np.float64).reshape(_VEC3_COLS), vnorm[seed_vertex])
    dists = np.full(n, np.inf, dtype=np.float64)
    u_field = np.zeros((n, _VEC3_COLS), dtype=np.float64)
    dists[seed_vertex] = 0.0
    u_field[seed_vertex] = t0
    heap: list[tuple[float, int]] = [(0.0, seed_vertex)]
    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dists[u]:
            continue
        for v in adj[u]:
            cand = d_u + float(np.linalg.norm(pos[v] - pos[u]))
            if cand < dists[v]:
                dists[v] = cand
                u_field[v] = _project_unit_tangent(_minimal_rotation(vnorm[u], vnorm[v]) @ u_field[u], vnorm[v])
                heapq.heappush(heap, (cand, v))
    return dists, u_field


def _midpoint_tangent_step(
    edge: NDArray[np.float64],
    ni: NDArray[np.float64],
    nj: NDArray[np.float64],
    ui: NDArray[np.float64],
    uj: NDArray[np.float64],
) -> tuple[float, float]:
    n_sum = ni + nj
    n_len = float(np.linalg.norm(n_sum))
    n_mid = n_sum / n_len if n_len > _NORMAL_EPS else nj
    u_sum = ui + uj
    u_proj = u_sum - float(np.dot(u_sum, n_mid)) * n_mid
    u_len = float(np.linalg.norm(u_proj))
    u_mid = u_proj / u_len if u_len > _NORMAL_EPS else _project_unit_tangent(uj, n_mid)
    v_mid = np.cross(n_mid, u_mid)
    return float(np.dot(edge, u_mid)), float(np.dot(edge, v_mid))


def _integrate_vertex_log(
    j: int,
    upwind: list[int],
    surf: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    log_xy: NDArray[np.float64],
) -> tuple[float, float]:
    pos, vnorm, dists, u_arr = surf
    acc_x = 0.0
    acc_y = 0.0
    w_sum = 0.0
    for i in upwind:
        edge = pos[j] - pos[i]
        elen = float(np.linalg.norm(edge))
        dx, dy = _midpoint_tangent_step(edge, vnorm[i], vnorm[j], u_arr[i], u_arr[j])
        w = max(float(dists[j] - dists[i]), 0.0) / max(elen, _SCALE_EPS) + _UPWIND_BASE_WEIGHT
        acc_x += w * (float(log_xy[i, 0]) + dx)
        acc_y += w * (float(log_xy[i, 1]) + dy)
        w_sum += w
    return acc_x / w_sum, acc_y / w_sum


def upwind_log_map(
    positions: ArrayLike,
    triangles: ArrayLike,
    normals: ArrayLike,
    geodesic_field: tuple[ArrayLike, ArrayLike],
    anchor: LogAnchor,
) -> NDArray[np.float64]:
    """Integrate parallel-transported tangent frames upwind along geodesic distance into 2D log coordinates."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, _VEC3_COLS)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, _TRI_CORNERS)
    vnorm = np.asarray(normals, dtype=np.float64).reshape(-1, _VEC3_COLS)
    dists = np.asarray(geodesic_field[0], dtype=np.float64).reshape(-1)
    u_arr = np.asarray(geodesic_field[1], dtype=np.float64).reshape(-1, _VEC3_COLS)

    n = len(pos)
    adj = _vertex_neighbors(tri, n)
    log_xy = np.zeros((n, 2), dtype=np.float64)
    visited = np.zeros(n, dtype=bool)
    visited[anchor.seed_vertex] = True

    surf = (pos, vnorm, dists, u_arr)
    pending = [v for v in np.argsort(dists, kind="mergesort").tolist() if v != anchor.seed_vertex]
    while pending:
        deferred: list[int] = []
        progressed = False
        for j in pending:
            upwind = [i for i in adj[j] if visited[i]]
            if not upwind:
                deferred.append(j)
                continue
            log_xy[j, 0], log_xy[j, 1] = _integrate_vertex_log(j, upwind, surf, log_xy)
            visited[j] = True
            progressed = True
        if not progressed:
            break
        pending = deferred

    offset = anchor.barycentric @ log_xy[tri[anchor.triangle]]
    return np.asarray(log_xy - offset, dtype=np.float64)


@dataclass(frozen=True)
class LogDomain:
    """Connected, consistently oriented chart and the part of the surface it covers."""

    xy: NDArray[np.float64]
    rows: NDArray[np.intp]
    det: NDArray[np.float64]
    vertices: NDArray[np.bool_]


def log_domain(comp: ComponentMesh, log_xy: NDArray[np.float64], anchor: LogAnchor) -> LogDomain:
    triangles, positions = comp.triangles, comp.positions
    a2, b2, c2 = log_xy[triangles[:, 0]], log_xy[triangles[:, 1]], log_xy[triangles[:, 2]]
    det = (b2[:, 0] - a2[:, 0]) * (c2[:, 1] - a2[:, 1]) - (b2[:, 1] - a2[:, 1]) * (c2[:, 0] - a2[:, 0])
    p0, p1, p2 = positions[triangles[:, 0]], positions[triangles[:, 1]], positions[triangles[:, 2]]
    two_area_3d = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    max_e3 = np.maximum.reduce(
        [np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1), np.linalg.norm(p0 - p2, axis=1)]
    )
    max_e2 = np.maximum.reduce(
        [np.linalg.norm(b2 - a2, axis=1), np.linalg.norm(c2 - b2, axis=1), np.linalg.norm(a2 - c2, axis=1)]
    )
    keep = (
        (two_area_3d > _NORMAL_EPS)
        & (det > _LOG_AREA_RATIO_MIN * two_area_3d)
        & (max_e2 <= _LOG_EDGE_STRETCH_MAX * max_e3 + _SCALE_EPS)
    )
    # A second preimage across a cut locus can have short chart radius despite a long surface chord.
    chord = np.linalg.norm(positions - anchor.point, axis=1)
    local = chord <= _LOG_EDGE_STRETCH_MAX * np.linalg.norm(log_xy, axis=1) + _SCALE_EPS
    rows = np.flatnonzero(keep & local[triangles].all(axis=1))
    if not keep.all() or not local.all():
        usable = triangles[rows]
        incident = np.flatnonzero((usable == anchor.seed_vertex).any(axis=1))
        if not len(incident):
            message = "geodesic relief transport has no valid chart near the anchor"
            raise ValueError(message)
        rows = rows[_bfs_component_triangles(usable, len(positions), int(incident[0]))]
    vertices = np.zeros(len(positions), dtype=bool)
    vertices[triangles[rows]] = True
    return LogDomain(log_xy, rows, det[rows], vertices)


def _project_chart(
    log_xy: NDArray[np.float64],
    triangles: NDArray[np.int64],
    det: NDArray[np.float64],
    queries: NDArray[np.float64],
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.bool_]]:
    """Use the BVH to locate each query, retaining double precision inside the chart."""
    faces, bary = _project(np.pad(log_xy, ((0, 0), (0, 1))), triangles, np.pad(queries, ((0, 0), (0, 1))))
    # Native hits are clamped to a triangle. Extrapolate only on that triangle to distinguish misses.
    a, b, c = log_xy[triangles[faces]].transpose(1, 0, 2)
    dx, dy = (queries - a).T
    bx, by = (b - a).T
    cx, cy = (c - a).T
    u = (dx * cy - dy * cx) / det[faces]
    v = (bx * dy - by * dx) / det[faces]
    weights = np.column_stack([1.0 - u - v, u, v])
    inside = weights.min(axis=1) >= -_BARY_TOL
    # Round sub-tolerance edge hits back to the edge rather than adding a faint adjacent sample.
    weights[weights < _BARY_TOL] = 0.0
    bary[inside] = weights[inside]
    bary /= bary.sum(axis=1, keepdims=True)
    return faces, bary, inside


def _vacated_vertices(
    triangles: NDArray[np.int64],
    active: NDArray[np.bool_],
    hit: NDArray[np.bool_],
    carried: NDArray[np.bool_],
    source: LogDomain,
) -> NDArray[np.bool_]:
    """Clear old detail used elsewhere only for patches contained in the source chart."""
    vacated = active & ~hit & carried
    if not vacated.any() or source.vertices[active].all():
        return vacated
    # A field spanning a chart cut has no defined inverse there. Keep its direct replay at misses.
    support = triangles[active[triangles].any(axis=1)]
    for rows, _ in split_components(len(active), support.astype(np.uint32)):
        patch = rows[active[rows]]
        if not source.vertices[patch].all():
            vacated[patch] = False
    return vacated


def sample_log_field(
    comp: ComponentMesh,
    source: LogDomain,
    values: NDArray[np.float64],
    target: LogDomain,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return valid pullback samples and a mask of vertices to replace, including vacated source detail."""
    # Zero is a valid sample. Filtering triangles by amplitude would make it indistinguishable from a miss.
    tris = comp.triangles[source.rows]
    faces, bary, hit = _project_chart(source.xy, tris, source.det, target.xy)
    hit &= target.vertices
    corners = tris[faces[hit]]
    out = np.zeros_like(values)
    out[hit] = np.einsum("ij,ijk->ik", bary[hit], values[corners])
    carried = np.zeros_like(hit)
    carried[corners[bary[hit] > 0]] = True
    active = np.linalg.norm(values[:, :_VEC3_COLS], axis=1) > RELIEF_ACTIVE_EPS
    return out, hit | _vacated_vertices(comp.triangles, active, hit, carried, source)


def lookup_log_point(
    domain: LogDomain,
    comp: ComponentMesh,
    query_xy: NDArray[np.float64],
) -> tuple[LogAnchor, bool]:
    """Evaluate a tangent displacement, clamping to the nearest valid chart boundary."""
    faces, bary, inside = _project_chart(domain.xy, comp.triangles[domain.rows], domain.det, query_xy[None, :])
    return _anchor(comp.positions, comp.triangles, int(domain.rows[faces[0]]), bary[0]), not inside[0]
