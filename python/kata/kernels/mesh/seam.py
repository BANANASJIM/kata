"""Pure-array open-boundary seam matching and compatibility checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.topology import (
    EPS,
    MANIFOLD_EDGE_FACES,
    TRIANGLE,
    combined_edge_dirs,
    directed_boundary_edges,
    edge_uv_endpoints,
    polygon_boundary_edge_corners,
    polygon_boundary_loops,
    polygon_faces,
    trace_boundary_loops,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    type SubdBoundaryFn = Callable[[], tuple[NDArray[Any], list[list[int]]]]

_DEGREES_HALF_TURN = 180.0
_EXPECTED_WELD_LOOP_DROP = 2
_MAX_NORMAL_ANGLE_DEG = 45.0
_SKIN_WEIGHT_TOL = 1e-3
_MIN_CELL_M = 1e-6
_CELL_PAD = 1.0 + 1e-6
_CRACK_TOL_FACTOR = 10.0
_CRACK_EDGE_FRACTION = 0.5
_CRACK_MAX_EDGE_FRACTION = 0.9
_TJUNCTION_EDGE_FRACTION = 0.25
_TJUNCTION_MAX_EDGE_FRACTION = 0.45
_TJUNCTION_PARAM_EPS = 1e-6
_AUDIT_CHUNK_SIZE = 256
_NEIGHBOR_OFFSETS = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))


@dataclass(frozen=True, slots=True)
class SeamMesh:
    """Plain arrays and lazy triangulation callback for seam inspection."""

    point: Mapping[str, Any]
    corner: Mapping[str, Any]
    face: Mapping[str, Any]
    whole: Mapping[str, Any]
    triangles_fn: Callable[[], tuple[NDArray[Any], NDArray[np.intp]]]


@dataclass(frozen=True, slots=True)
class SubdSide:
    """Boundary positions, selected loop rows, and lazy subdivision boundary evaluator."""

    positions: NDArray[Any]
    rows: Sequence[int]
    eval_boundary: SubdBoundaryFn


def resolve_point_loop(
    rows_by_id: Mapping[int, Sequence[int]],
    ids: Sequence[int],
    label: str,
) -> list[int]:
    """Resolve an ordered point-ID loop to unique point row indices."""
    if len(ids) < TRIANGLE:
        message = f"{label} must have at least {TRIANGLE} vertices"
        raise ValueError(message)
    rows: list[int] = []
    for pid in ids:
        key = int(pid)
        matched = rows_by_id.get(key)
        if not matched:
            message = f"unknown point ID {key} in {label}"
            raise ValueError(message)
        rows.append(matched[-1])
    if len(set(rows)) != len(rows):
        message = f"{label} contains duplicate point IDs"
        raise ValueError(message)
    return rows


def _pairwise_distances(
    pos_a: NDArray[Any],
    loop_a: Sequence[int],
    pos_b: NDArray[Any],
    loop_b: Sequence[int],
) -> NDArray[np.float64]:
    pa = np.asarray(pos_a[list(loop_a)], dtype=np.float64)
    pb = np.asarray(pos_b[list(loop_b)], dtype=np.float64)
    return np.asarray(np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2), dtype=np.float64)


def loop_proximity(pos_a: NDArray[Any], loop_a: Sequence[int], pos_b: NDArray[Any], loop_b: Sequence[int]) -> float:
    """Symmetric mean nearest-neighbor distance between two vertex loops."""
    dist = _pairwise_distances(pos_a, loop_a, pos_b, loop_b)
    return float(0.5 * (dist.min(axis=1).mean() + dist.min(axis=0).mean()))


def loop_hausdorff(pos_a: NDArray[Any], loop_a: Sequence[int], pos_b: NDArray[Any], loop_b: Sequence[int]) -> float:
    """Symmetric Hausdorff distance between two vertex loops."""
    dist = _pairwise_distances(pos_a, loop_a, pos_b, loop_b)
    return float(max(dist.min(axis=1).max(), dist.min(axis=0).max()))


def closest_loop_pair(
    pos_a: NDArray[Any],
    loops_a: Sequence[list[int]],
    pos_b: NDArray[Any],
    loops_b: Sequence[list[int]],
) -> tuple[list[int], list[int]]:
    """Pair the closest boundary loops between two meshes by `loop_proximity`."""
    best_dist = math.inf
    best_pair = (loops_a[0], loops_b[0])
    for la in loops_a:
        for lb in loops_b:
            dist = loop_proximity(pos_a, la, pos_b, lb)
            if dist < best_dist:
                best_dist = dist
                best_pair = (la, lb)
    return best_pair


def match_loop_order(
    pos_a: NDArray[Any],
    loop_a: Sequence[int],
    pos_b: NDArray[Any],
    loop_b: Sequence[int],
) -> tuple[list[int], bool, float]:
    """Find cyclic shift and orientation of `loop_b` minimizing max then mean gap to `loop_a`."""
    pa = np.asarray(pos_a[list(loop_a)], dtype=np.float64)
    count = len(loop_a)
    best_key = (math.inf, math.inf)
    best_rows = list(loop_b)
    best_reversed = False
    for rev in (False, True):
        cand = list(reversed(loop_b)) if rev else list(loop_b)
        pb = np.asarray(pos_b[cand], dtype=np.float64)
        for shift in range(count):
            rolled = np.roll(pb, -shift, axis=0)
            gaps = np.asarray(np.linalg.norm(pa - rolled, axis=1), dtype=np.float64)
            key = (float(gaps.max()), float(gaps.mean()))
            if key < best_key:
                best_key = key
                best_rows = cand[shift:] + cand[:shift]
                best_reversed = rev
    return best_rows, best_reversed, best_key[0]


def _boundary_vertex_normals(mesh: SeamMesh, rows: Sequence[int]) -> NDArray[np.float64]:
    n_pts = len(mesh.point["position"])
    accum = np.zeros((n_pts, TRIANGLE), dtype=np.float64)
    if "normal" in mesh.corner:
        np.add.at(accum, mesh.corner["point"], np.asarray(mesh.corner["normal"], dtype=np.float64))
    else:
        pos = np.asarray(mesh.point["position"], dtype=np.float64)
        tris, tri_faces = mesh.triangles_fn()
        if len(tris) > 0:
            tri_normals = np.asarray(
                np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]),
                dtype=np.float64,
            )
            sizes = mesh.face["size"]
            face_normals = np.zeros((len(sizes), TRIANGLE), dtype=np.float64)
            np.add.at(face_normals, tri_faces, tri_normals)
            corner_faces = np.repeat(np.arange(len(sizes), dtype=np.intp), sizes.astype(np.intp))
            np.add.at(accum, mesh.corner["point"], face_normals[corner_faces])
    selected = accum[list(rows)]
    lengths = np.asarray(np.linalg.norm(selected, axis=1, keepdims=True), dtype=np.float64)
    valid = lengths[:, 0] > EPS
    out = np.zeros_like(selected)
    out[valid] = selected[valid] / lengths[valid]
    return out


def seam_normal_angle(
    a: SeamMesh,
    rows_a: Sequence[int],
    b: SeamMesh,
    rows_b: Sequence[int],
) -> tuple[float, str | None]:
    """Maximum angle in degrees between matched seam vertex normals."""
    na = _boundary_vertex_normals(a, rows_a)
    nb = _boundary_vertex_normals(b, rows_b)
    norm_a = np.asarray(np.linalg.norm(na, axis=1), dtype=np.float64)
    norm_b = np.asarray(np.linalg.norm(nb, axis=1), dtype=np.float64)
    if bool((norm_a <= EPS).any()) or bool((norm_b <= EPS).any()):
        return _DEGREES_HALF_TURN, "degenerate zero-length normal along seam"
    dots = np.clip(np.asarray(np.einsum("ij,ij->i", na, nb), dtype=np.float64), -1.0, 1.0)
    max_angle = float(np.max(np.degrees(np.arccos(dots))))
    if max_angle > _MAX_NORMAL_ANGLE_DEG:
        return max_angle, f"normal angle {max_angle:.2f} deg exceeds {_MAX_NORMAL_ANGLE_DEG:.1f} deg"
    return max_angle, None


def seam_edge_uv_check(
    a: SeamMesh,
    b: SeamMesh,
    edge_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
) -> tuple[float | None, bool | None, str | None]:
    """Measure UV gap and directional agreement along paired seam edges."""
    if "uv" not in a.corner or "uv" not in b.corner:
        return None, None, None
    if not edge_pairs:
        return 0.0, True, None
    uv_a = np.asarray(a.corner["uv"], dtype=np.float64)
    uv_b = np.asarray(b.corner["uv"], dtype=np.float64)
    ec_a = polygon_boundary_edge_corners(a.corner, a.face)
    ec_b = polygon_boundary_edge_corners(b.corner, b.face)
    pts_a = a.corner["point"]
    pts_b = b.corner["point"]
    max_gap = 0.0
    oriented = True
    for (ua, va), (ub, vb) in edge_pairs:
        ua0, ua1 = edge_uv_endpoints(pts_a, uv_a, ec_a, ua, va)
        ub0, ub1 = edge_uv_endpoints(pts_b, uv_b, ec_b, ub, vb)
        max_gap = max(max_gap, float(np.linalg.norm(ua0 - ub0)), float(np.linalg.norm(ua1 - ub1)))
        da, db = ua1 - ua0, ub1 - ub0
        len_a, len_b = float(np.linalg.norm(da)), float(np.linalg.norm(db))
        if len_a > EPS and len_b > EPS and float(np.dot(da, db)) <= EPS * len_a * len_b:
            oriented = False
    issue = None if oriented else "UV orientation disagrees along seam"
    return max_gap, oriented, issue


def seam_uv_check(
    a: SeamMesh,
    rows_a: Sequence[int],
    b: SeamMesh,
    rows_b: Sequence[int],
) -> tuple[float | None, bool | None, str | None]:
    """Check UV agreement around closed matched seam loops."""
    count = len(rows_a)
    edge_pairs = [
        ((rows_a[idx], rows_a[(idx + 1) % count]), (rows_b[idx], rows_b[(idx + 1) % count])) for idx in range(count)
    ]
    return seam_edge_uv_check(a, b, edge_pairs)


def _vertex_skin_map(mesh: SeamMesh, row: int, joint_names: tuple[str, ...]) -> dict[str, float]:
    joints = mesh.point["skin_joint"][row]
    weights = mesh.point["skin_weight"][row]
    weights_map: dict[str, float] = {}
    for j_idx, weight in zip(joints, weights, strict=True):
        w = float(weight)
        if w <= 0.0:
            continue
        idx = int(j_idx)
        if idx >= len(joint_names):
            message = f"skin_joint index {idx} out of range for {len(joint_names)} joints"
            raise ValueError(message)
        name = joint_names[idx]
        weights_map[name] = weights_map.get(name, 0.0) + w
    return weights_map


def _has_skin(mesh: SeamMesh) -> bool:
    return "skin_joint" in mesh.point and "skin_weight" in mesh.point and "joints" in mesh.whole


def _seam_skin_diff(
    maps_a: Sequence[Mapping[str, float]],
    names_a: tuple[str, ...],
    maps_b: Sequence[Mapping[str, float]],
    names_b: tuple[str, ...],
) -> tuple[float, list[str]]:
    active_a = {name for m in maps_a for name, w in m.items() if w > _SKIN_WEIGHT_TOL}
    active_b = {name for m in maps_b for name, w in m.items() if w > _SKIN_WEIGHT_TOL}
    missing = sorted((active_a - set(names_b)) | (active_b - set(names_a)))
    max_diff = 0.0
    for ma, mb in zip(maps_a, maps_b, strict=True):
        for name in ma.keys() | mb.keys():
            max_diff = max(max_diff, abs(ma.get(name, 0.0) - mb.get(name, 0.0)))
    return max_diff, missing


def seam_skin_check(
    a: SeamMesh,
    rows_a: Sequence[int],
    b: SeamMesh,
    rows_b: Sequence[int],
) -> tuple[dict[str, Any] | None, str | None]:
    """Compare named joint skin weights along matched seam vertices."""
    if not (_has_skin(a) and _has_skin(b)):
        return None, None
    names_a = tuple(str(name) for name in a.whole["joints"])
    names_b = tuple(str(name) for name in b.whole["joints"])
    maps_a = [_vertex_skin_map(a, row, names_a) for row in rows_a]
    maps_b = [_vertex_skin_map(b, row, names_b) for row in rows_b]
    max_diff, missing = _seam_skin_diff(maps_a, names_a, maps_b, names_b)
    matched = max_diff <= _SKIN_WEIGHT_TOL and not missing
    issue: str | None = None
    if not matched:
        issue = (
            f"skin mismatch: missing joints {missing}, max weight diff {max_diff:.4g}"
            if missing
            else f"skin weight diff {max_diff:.4g} exceeds tolerance {_SKIN_WEIGHT_TOL:.4g}"
        )
    return {"max_weight_diff": max_diff, "missing_joints": missing, "matched": matched}, issue


def _seam_valences(edge_dirs: Mapping[tuple[int, int], Any], rows_a: Sequence[int]) -> list[int]:
    neighbors: dict[int, set[int]] = {u: set() for u in rows_a}
    for u, v in edge_dirs:
        if u in neighbors:
            neighbors[u].add(v)
        if v in neighbors:
            neighbors[v].add(u)
    return [len(neighbors[u]) for u in rows_a]


def seam_weld_check(
    faces_a: Sequence[Sequence[int]],
    faces_b: Sequence[Sequence[int]],
    n_pts_a: int,
    matched_rows: tuple[Sequence[int], Sequence[int]],
    expected_loops: int | None,
) -> tuple[int | None, list[int], list[str]]:
    """Simulate welding two meshes along matched seam rows and audit manifoldness and winding."""
    rows_a, rows_b = matched_rows
    seam_map = dict(zip(rows_b, rows_a, strict=True))
    mapped_b = [[seam_map.get(v, n_pts_a + v) for v in face] for face in faces_b]
    combined = [*faces_a, *mapped_b]
    edge_dirs = combined_edge_dirs(combined)
    issues: list[str] = []
    non_manifold = any(len(dirs) > MANIFOLD_EDGE_FACES for dirs in edge_dirs.values())
    if non_manifold:
        issues.append("welded seam creates non-manifold edges")
    if any(len(dirs) == MANIFOLD_EDGE_FACES and dirs[0] == dirs[1] for dirs in edge_dirs.values()):
        issues.append("welded seam has reversed face winding")
    valences = _seam_valences(edge_dirs, rows_a)
    welded_loops: int | None = None
    if not non_manifold:
        try:
            welded_loops = len(polygon_boundary_loops(combined))
        except ValueError as exc:
            issues.append(f"welded seam boundary invalid: {exc}")
    if welded_loops is not None and expected_loops is not None and welded_loops != expected_loops:
        issues.append(f"welded boundary loop count {welded_loops} != expected {expected_loops}")
    return welded_loops, valences, issues


def _closest_loop_to_points(positions: NDArray[Any], loops: Sequence[list[int]], reference: NDArray[Any]) -> list[int]:
    ref_indices = list(range(len(reference)))
    return min(loops, key=lambda loop: loop_proximity(positions, loop, reference, ref_indices))


def seam_subd_check(
    side_a: SubdSide,
    side_b: SubdSide,
    tolerance_m: float,
) -> tuple[float | None, str | None]:
    """Compare subdivided open boundary loops produced by `side_a` and `side_b`."""
    try:
        subd_pos_a, loops_a = side_a.eval_boundary()
        subd_pos_b, loops_b = side_b.eval_boundary()
    except ValueError as exc:
        return None, f"subd evaluation failed: {exc}"
    if not loops_a or not loops_b:
        return None, "subd evaluated mesh has no open boundary loop"
    sla = _closest_loop_to_points(subd_pos_a, loops_a, side_a.positions[list(side_a.rows)])
    slb = _closest_loop_to_points(subd_pos_b, loops_b, side_b.positions[list(side_b.rows)])
    if len(sla) != len(slb):
        message = (
            f"subd boundary loop count mismatch: {len(sla)} vs {len(slb)}; "
            "inspect with mesh.seam_check or align loop counts with topology.resample"
        )
        return None, message
    _, _, gap = match_loop_order(subd_pos_a, sla, subd_pos_b, slb)
    if gap > tolerance_m:
        return gap, f"subd boundary gap {gap:.6g} m exceeds tolerance {tolerance_m:.6g} m"
    return gap, None


def _select_seam_loops(
    a: SeamMesh,
    b: SeamMesh,
    resolve_a: Callable[[], list[int]] | None,
    resolve_b: Callable[[], list[int]] | None,
) -> tuple[list[list[int]], list[list[int]], int, list[int], list[int]]:
    faces_a, faces_b = polygon_faces(a.corner, a.face), polygon_faces(b.corner, b.face)
    open_a = polygon_boundary_loops(faces_a)
    open_b = polygon_boundary_loops(faces_b)
    if resolve_a is None and not open_a:
        message = "mesh a has no open boundary loop"
        raise ValueError(message)
    if resolve_b is None and not open_b:
        message = "mesh b has no open boundary loop"
        raise ValueError(message)
    cands_a = [resolve_a()] if resolve_a is not None else open_a
    cands_b = [resolve_b()] if resolve_b is not None else open_b
    rows_a, raw_b = closest_loop_pair(a.point["position"], cands_a, b.point["position"], cands_b)
    expected_loops = len(open_a) + len(open_b) - _EXPECTED_WELD_LOOP_DROP
    return faces_a, faces_b, expected_loops, rows_a, raw_b


def _cell_key(pos: NDArray[np.float64], inv_cell: float) -> tuple[int, int, int]:
    return (
        math.floor(float(pos[0]) * inv_cell),
        math.floor(float(pos[1]) * inv_cell),
        math.floor(float(pos[2]) * inv_cell),
    )


def _nearest_in_boundary(
    pos_src: NDArray[np.float64],
    verts_src: Sequence[int],
    pos_dst: NDArray[np.float64],
    grid_dst: Mapping[tuple[int, int, int], list[int]],
    params: tuple[float, float],
) -> dict[int, tuple[int, float]]:
    inv_cell, tol_sq = params
    nearest: dict[int, tuple[int, float]] = {}
    for u in verts_src:
        pu = pos_src[u]
        cx, cy, cz = _cell_key(pu, inv_cell)
        best_v = -1
        best_d2 = tol_sq
        for dx, dy, dz in _NEIGHBOR_OFFSETS:
            for v in grid_dst.get((cx + dx, cy + dy, cz + dz), ()):
                diff = pos_dst[v] - pu
                d2 = float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
                if d2 <= best_d2 and (best_v < 0 or d2 < best_d2 or v < best_v):
                    best_v = v
                    best_d2 = d2
        if best_v >= 0:
            nearest[u] = (best_v, math.sqrt(best_d2))
    return nearest


def _mutual_boundary_matches(
    pos_a: NDArray[np.float64],
    verts_a: Sequence[int],
    pos_b: NDArray[np.float64],
    verts_b: Sequence[int],
    tolerance_m: float,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    if tolerance_m < 0.0 or not verts_a or not verts_b:
        return [], set(), set()
    inv_cell = 1.0 / (max(tolerance_m, _MIN_CELL_M) * _CELL_PAD)
    params = (inv_cell, tolerance_m * tolerance_m)
    grid_a: dict[tuple[int, int, int], list[int]] = {}
    for u in verts_a:
        grid_a.setdefault(_cell_key(pos_a[u], inv_cell), []).append(u)
    grid_b: dict[tuple[int, int, int], list[int]] = {}
    for v in verts_b:
        grid_b.setdefault(_cell_key(pos_b[v], inv_cell), []).append(v)
    nn_fwd = _nearest_in_boundary(pos_a, verts_a, pos_b, grid_b, params)
    nn_rev = _nearest_in_boundary(pos_b, verts_b, pos_a, grid_a, params)
    matches: list[tuple[int, int, float]] = []
    ambig_a: set[int] = set()
    ambig_b: set[int] = set()
    for u, (v, dist) in nn_fwd.items():
        rev = nn_rev.get(v)
        if rev is not None and rev[0] == u:
            matches.append((u, v, dist))
        else:
            ambig_a.add(u)
    for v, (u, _) in nn_rev.items():
        if nn_fwd.get(u, (-1, 0.0))[0] != v:
            ambig_b.add(v)
    return matches, ambig_a, ambig_b


@dataclass(frozen=True, slots=True)
class _ActiveBoundary:
    """Positions, unmatched vertices, active edges, and incident edge scales on participating boundary loops."""

    pos: NDArray[np.float64]
    unmatched_verts: list[int]
    active_edges: list[tuple[int, int]]
    min_inc_len: dict[int, float]


@dataclass(frozen=True, slots=True)
class _PartialAudit:
    """Audit outcome for unmatched boundary geometry surrounding partial seam chains."""

    has_genuine_open_rim: bool
    issues: list[str]


def _build_active_boundary(
    pos: NDArray[np.float64],
    loops: Sequence[list[int]],
    matched_verts: set[int],
) -> _ActiveBoundary:
    active_loops = [loop for loop in loops if any(v in matched_verts for v in loop)]
    unmatched: list[int] = []
    active_edges: list[tuple[int, int]] = []
    min_inc_len: dict[int, float] = {}
    for loop in active_loops:
        count = len(loop)
        for idx, u in enumerate(loop):
            v = loop[(idx + 1) % count]
            active_edges.append((u, v))
            edge_len = float(np.linalg.norm(pos[v] - pos[u]))
            prev_u = min_inc_len.get(u)
            min_inc_len[u] = edge_len if prev_u is None else min(prev_u, edge_len)
            prev_v = min_inc_len.get(v)
            min_inc_len[v] = edge_len if prev_v is None else min(prev_v, edge_len)
            if u not in matched_verts:
                unmatched.append(u)
    return _ActiveBoundary(pos, unmatched, active_edges, min_inc_len)


def _find_near_miss_cracks(
    side_a: _ActiveBoundary,
    side_b: _ActiveBoundary,
    tolerance_m: float,
) -> tuple[set[int], set[int], float | None]:
    if not side_a.unmatched_verts or not side_b.unmatched_verts:
        return set(), set(), None
    pa = side_a.pos[side_a.unmatched_verts]
    pb = side_b.pos[side_b.unmatched_verts]
    inc_a = np.array([side_a.min_inc_len[u] for u in side_a.unmatched_verts], dtype=np.float64)
    inc_b = np.array([side_b.min_inc_len[v] for v in side_b.unmatched_verts], dtype=np.float64)
    tol_band = _CRACK_TOL_FACTOR * tolerance_m
    bad_a: set[int] = set()
    bad_b: set[int] = set()
    min_gap: float | None = None
    for start in range(0, len(pa), _AUDIT_CHUNK_SIZE):
        stop = min(start + _AUDIT_CHUNK_SIZE, len(pa))
        dists = np.asarray(np.linalg.norm(pa[start:stop, None, :] - pb[None, :, :], axis=2), dtype=np.float64)
        scales = np.minimum(inc_a[start:stop, None], inc_b[None, :])
        thresh = np.where(
            scales > EPS,
            np.maximum(np.minimum(tol_band, _CRACK_MAX_EDGE_FRACTION * scales), _CRACK_EDGE_FRACTION * scales),
            tol_band,
        )
        hits = dists <= thresh
        if bool(hits.any()):
            chunk_min = float(dists[hits].min())
            min_gap = chunk_min if min_gap is None else min(min_gap, chunk_min)
            rows_i, cols_j = np.nonzero(hits)
            for r_i, c_j in zip(rows_i.tolist(), cols_j.tolist(), strict=True):
                bad_a.add(side_a.unmatched_verts[start + r_i])
                bad_b.add(side_b.unmatched_verts[c_j])
    return bad_a, bad_b, min_gap


def _find_tjunction_hits(
    src: _ActiveBoundary,
    dst: _ActiveBoundary,
    tolerance_m: float,
) -> tuple[set[int], float | None]:
    if not src.unmatched_verts or not dst.active_edges:
        return set(), None
    pts = src.pos[src.unmatched_verts]
    inc = np.array([src.min_inc_len[u] for u in src.unmatched_verts], dtype=np.float64)
    e0 = np.array([e[0] for e in dst.active_edges], dtype=np.intp)
    e1 = np.array([e[1] for e in dst.active_edges], dtype=np.intp)
    s0 = dst.pos[e0]
    seg = dst.pos[e1] - s0
    seg_len2 = np.asarray(np.einsum("ij,ij->i", seg, seg), dtype=np.float64)
    valid_seg = seg_len2 > EPS * EPS
    if not bool(valid_seg.any()):
        return set(), None
    s0, seg, seg_len2 = s0[valid_seg], seg[valid_seg], seg_len2[valid_seg]
    seg_len = np.sqrt(seg_len2)
    tol_band = _CRACK_TOL_FACTOR * tolerance_m
    bad: set[int] = set()
    min_gap: float | None = None
    for start in range(0, len(pts), _AUDIT_CHUNK_SIZE):
        stop = min(start + _AUDIT_CHUNK_SIZE, len(pts))
        w = pts[start:stop, None, :] - s0[None, :, :]
        t = np.asarray(np.einsum("ijk,jk->ij", w, seg) / seg_len2[None, :], dtype=np.float64)
        interior = (t > _TJUNCTION_PARAM_EPS) & (t < 1.0 - _TJUNCTION_PARAM_EPS)
        if not bool(interior.any()):
            continue
        diff = w - t[:, :, None] * seg[None, :, :]
        dists = np.asarray(np.linalg.norm(diff, axis=2), dtype=np.float64)
        scales = np.minimum(inc[start:stop, None], seg_len[None, :])
        thresh = np.where(
            scales > EPS,
            np.maximum(
                np.minimum(tol_band, _TJUNCTION_MAX_EDGE_FRACTION * scales),
                _TJUNCTION_EDGE_FRACTION * scales,
            ),
            tol_band,
        )
        hits = interior & (dists <= thresh)
        if bool(hits.any()):
            chunk_min = float(dists[hits].min())
            min_gap = chunk_min if min_gap is None else min(min_gap, chunk_min)
            for r_i in np.flatnonzero(hits.any(axis=1)).tolist():
                bad.add(src.unmatched_verts[start + r_i])
    return bad, min_gap


def _audit_partial_seam(
    sides: tuple[_ActiveBoundary, _ActiveBoundary],
    matches: Sequence[tuple[int, int, float]],
    chain_verts: tuple[set[int], set[int]],
    ambiguous: tuple[set[int], set[int]],
    tolerance_m: float,
) -> _PartialAudit:
    side_a, side_b = sides
    chain_a, chain_b = chain_verts
    ambig_a, ambig_b = ambiguous
    issues: list[str] = []
    n_ambig = len(ambig_a) + len(ambig_b)
    if n_ambig:
        issues.append(
            f"ambiguous non-mutual boundary matches ({n_ambig} candidate(s) within tolerance {tolerance_m:.6g} m)"
        )
    iso_a = {ua for ua, _, _ in matches if ua not in chain_a}
    iso_b = {ub for _, ub, _ in matches if ub not in chain_b}
    if iso_a:
        issues.append(f"isolated matched boundary vertices with no matched seam edge ({len(iso_a)} pair(s))")
    crack_a, crack_b, crack_gap = _find_near_miss_cracks(side_a, side_b, tolerance_m)
    if crack_gap is not None:
        issues.append(
            f"unmatched near-seam vertex crack ({len(crack_a)}/{len(crack_b)} vertices, "
            f"min gap {crack_gap:.6g} m > tolerance {tolerance_m:.6g} m)"
        )
    tj_a, tj_gap_a = _find_tjunction_hits(side_a, side_b, tolerance_m)
    tj_b, tj_gap_b = _find_tjunction_hits(side_b, side_a, tolerance_m)
    tj_count = len(tj_a) + len(tj_b)
    if tj_count:
        min_tj = min(g for g in (tj_gap_a, tj_gap_b) if g is not None)
        issues.append(
            f"unmatched boundary T-junction / subdivision mismatch ({tj_count} vertex/vertices, "
            f"min offset {min_tj:.6g} m)"
        )
    defect_a = ambig_a | iso_a | crack_a | tj_a
    defect_b = ambig_b | iso_b | crack_b | tj_b
    has_rim_a = any(v not in defect_a for v in side_a.unmatched_verts)
    has_rim_b = any(v not in defect_b for v in side_b.unmatched_verts)
    return _PartialAudit(has_genuine_open_rim=has_rim_a and has_rim_b, issues=issues)


def _control_columns(point_ids: NDArray[Any]) -> list[int]:
    """Map cage point rows to deduplicated subd control column indices matching `subd::Cage::new`."""
    first_col: dict[int, int] = {}
    cols: list[int] = []
    for pid in point_ids:
        key = int(pid)
        col = first_col.get(key)
        if col is None:
            col = len(first_col)
            first_col[key] = col
        cols.append(col)
    return cols


def _trace_partial_chains(
    dir_a: Mapping[int, int],
    dir_b: Mapping[int, int],
    matches: Sequence[tuple[int, int, float]],
) -> tuple[list[int], list[int], list[tuple[tuple[int, int], tuple[int, int]]], float, bool] | None:
    match_ab = {ua: ub for ua, ub, _ in matches}
    dist_ab = {ua: dist for ua, _, dist in matches}
    matched_next: dict[int, int] = {}
    for ua, va in dir_a.items():
        if ua in match_ab and va in match_ab:
            ub, vb = match_ab[ua], match_ab[va]
            if dir_b.get(ub) == vb or dir_b.get(vb) == ub:
                matched_next[ua] = va
    if not matched_next:
        return None
    prev_a = {va: ua for ua, va in matched_next.items()}
    visited: set[int] = set()
    rows_a: list[int] = []
    edge_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    # Trace open chains from their start vertices first, then any closed cycles.
    starts = sorted(u for u in matched_next if u not in prev_a) + sorted(matched_next)
    for start in starts:
        if start in visited:
            continue
        cur = start
        rows_a.append(cur)
        visited.add(cur)
        while cur in matched_next:
            nxt = matched_next[cur]
            edge_pairs.append(((cur, nxt), (match_ab[cur], match_ab[nxt])))
            if nxt in visited:
                break
            rows_a.append(nxt)
            visited.add(nxt)
            cur = nxt
    rows_b = [match_ab[u] for u in rows_a]
    position_gap = max(dist_ab[u] for u in rows_a)
    reversed_b = all(dir_b.get(vb) == ub for _, (ub, vb) in edge_pairs)
    return rows_a, rows_b, edge_pairs, position_gap, reversed_b


def _expected_partial_loops(
    dir_a: Mapping[int, int],
    dir_b: Mapping[int, int],
    edge_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
    seam_map: Mapping[int, int],
    n_pts_a: int,
) -> int | None:
    matched_a = {(min(u, v), max(u, v)) for (u, v), _ in edge_pairs}
    matched_b = {(min(u, v), max(u, v)) for _, (u, v) in edge_pairs}
    surviving = {u: v for u, v in dir_a.items() if (min(u, v), max(u, v)) not in matched_a}
    for u, v in dir_b.items():
        if (min(u, v), max(u, v)) not in matched_b:
            mu = seam_map.get(u, n_pts_a + u)
            mv = seam_map.get(v, n_pts_a + v)
            if mu in surviving:
                return None
            surviving[mu] = mv
    try:
        return len(trace_boundary_loops(surviving))
    except ValueError:
        return None


def _loop_undirected_adj(loops: Sequence[Sequence[int]]) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {}
    for loop in loops:
        count = len(loop)
        for idx, u in enumerate(loop):
            v = loop[(idx + 1) % count]
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    return adj


def _subd_chain_gap(
    pos_a: NDArray[np.float64],
    pos_b: NDArray[np.float64],
    loops: tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]],
    edge_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
    interior_a: set[int],
) -> float | None:
    match_ab = {u: v for (ua, va), (ub, vb) in edge_pairs for u, v in ((ua, ub), (va, vb))}
    adj_a, adj_b = _loop_undirected_adj(loops[0]), _loop_undirected_adj(loops[1])
    max_gap = 0.0
    for ua in sorted(interior_a):
        ub = match_ab[ua]
        if ua >= len(pos_a) or ub >= len(pos_b):
            return None
        max_gap = max(max_gap, float(np.linalg.norm(pos_a[ua] - pos_b[ub])))
    for (ua, va), (ub, vb) in edge_pairs:
        if ua not in interior_a or va not in interior_a:
            continue
        mids_a = adj_a.get(ua, set()) & adj_a.get(va, set())
        mids_b = adj_b.get(ub, set()) & adj_b.get(vb, set())
        if len(mids_a) != 1 or len(mids_b) != 1:
            return None
        mid_a, mid_b = next(iter(mids_a)), next(iter(mids_b))
        max_gap = max(max_gap, float(np.linalg.norm(pos_a[mid_a] - pos_b[mid_b])))
    return max_gap


def _seam_subd_edge_check(
    eval_a: SubdBoundaryFn,
    eval_b: SubdBoundaryFn,
    edge_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
    tolerance_m: float,
) -> tuple[float | None, str | None]:
    try:
        subd_pos_a, loops_a = eval_a()
        subd_pos_b, loops_b = eval_b()
    except ValueError as exc:
        return None, f"subd evaluation failed: {exc}"
    if not loops_a or not loops_b:
        return None, "subd evaluated mesh has no open boundary loop"
    # Restrict to chain-interior vertices/edges whose Catmull-Clark boundary stencil does not pull from unmatched rims.
    interior_a = {ua for (ua, _), _ in edge_pairs} & {va for (_, va), _ in edge_pairs}
    if not interior_a:
        return None, None
    max_gap = _subd_chain_gap(
        np.asarray(subd_pos_a, dtype=np.float64),
        np.asarray(subd_pos_b, dtype=np.float64),
        (loops_a, loops_b),
        edge_pairs,
        interior_a,
    )
    if max_gap is None:
        return None, "subd partial seam boundary topology mismatch"
    issue = (
        f"subd boundary gap {max_gap:.6g} m exceeds tolerance {tolerance_m:.6g} m" if max_gap > tolerance_m else None
    )
    return max_gap, issue


def _check_partial_seam(
    a: SeamMesh,
    b: SeamMesh,
    faces: tuple[list[list[int]], list[list[int]]],
    tolerance_m: float,
    subd_evaluators: tuple[SubdBoundaryFn, SubdBoundaryFn] | None,
) -> dict[str, Any] | None:
    faces_a, faces_b = faces
    dir_a, dir_b = directed_boundary_edges(faces_a), directed_boundary_edges(faces_b)
    pos_a = np.asarray(a.point["position"], dtype=np.float64)
    pos_b = np.asarray(b.point["position"], dtype=np.float64)
    matches, ambig_a, ambig_b = _mutual_boundary_matches(pos_a, sorted(dir_a), pos_b, sorted(dir_b), tolerance_m)
    traced = _trace_partial_chains(dir_a, dir_b, matches)
    if traced is None:
        return None
    rows_a, rows_b, edge_pairs, position_gap, reversed_b = traced
    chain_a, chain_b = set(rows_a), set(rows_b)
    side_a = _build_active_boundary(pos_a, trace_boundary_loops(dir_a), chain_a)
    side_b = _build_active_boundary(pos_b, trace_boundary_loops(dir_b), chain_b)
    audit = _audit_partial_seam((side_a, side_b), matches, (chain_a, chain_b), (ambig_a, ambig_b), tolerance_m)
    if not audit.has_genuine_open_rim:
        return None
    normal_angle, normal_issue = seam_normal_angle(a, rows_a, b, rows_b)
    uv_gap, uv_oriented, uv_issue = seam_edge_uv_check(a, b, edge_pairs)
    skin, skin_issue = seam_skin_check(a, rows_a, b, rows_b)
    seam_map = dict(zip(rows_b, rows_a, strict=True))
    expected_loops = _expected_partial_loops(dir_a, dir_b, edge_pairs, seam_map, len(a.point["position"]))
    welded_loops, seam_valences, weld_issues = seam_weld_check(
        faces_a, faces_b, len(a.point["position"]), (rows_a, rows_b), expected_loops
    )
    if subd_evaluators is not None:
        cols_a, cols_b = _control_columns(a.point["id"]), _control_columns(b.point["id"])
        control_edges = [((cols_a[ua], cols_a[va]), (cols_b[ub], cols_b[vb])) for (ua, va), (ub, vb) in edge_pairs]
        subd_gap, subd_issue = _seam_subd_edge_check(subd_evaluators[0], subd_evaluators[1], control_edges, tolerance_m)
    else:
        subd_gap, subd_issue = None, None
    pos_issue = (
        f"position gap {position_gap:.6g} m exceeds tolerance {tolerance_m:.6g} m"
        if position_gap > tolerance_m
        else None
    )
    issues = [
        *(msg for msg in (pos_issue, normal_issue, uv_issue, skin_issue, subd_issue) if msg),
        *audit.issues,
        *weld_issues,
    ]
    id_a, id_b = a.point["id"], b.point["id"]
    return {
        "compatible": not issues,
        "partial": True,
        "matched_edges": len(edge_pairs),
        "counts": [len(rows_a), len(rows_b)],
        "matched_order": [[int(id_a[r]) for r in rows_a], [int(id_b[r]) for r in rows_b]],
        "reversed_b": reversed_b,
        "position_gap_m": position_gap,
        "normal_angle_deg": normal_angle,
        "uv_gap": uv_gap,
        "uv_oriented": uv_oriented,
        "skin": skin,
        "welded_boundary_loops": welded_loops,
        "seam_valences": seam_valences,
        "subd_gap_m": subd_gap,
        "issues": issues,
    }


def _seam_count_mismatch_report(counts: list[int], gap: float) -> dict[str, Any]:
    return {
        "compatible": False,
        "partial": False,
        "matched_edges": 0,
        "counts": counts,
        "matched_order": [[], []],
        "reversed_b": False,
        "position_gap_m": gap,
        "normal_angle_deg": None,
        "uv_gap": None,
        "uv_oriented": None,
        "skin": None,
        "welded_boundary_loops": None,
        "seam_valences": None,
        "subd_gap_m": None,
        "issues": [f"vertex count mismatch: {counts[0]} vs {counts[1]}; match loop counts with topology.resample"],
    }


def check_seam(
    a: SeamMesh,
    b: SeamMesh,
    *,
    explicit_loops: tuple[Callable[[], list[int]] | None, Callable[[], list[int]] | None] = (None, None),
    tolerance_m: float = 1e-5,
    subd_evaluators: tuple[SubdBoundaryFn, SubdBoundaryFn] | None = None,
) -> dict[str, Any]:
    """Run full open-boundary compatibility checks across two polygon meshes."""
    resolve_a, resolve_b = explicit_loops
    faces_a, faces_b, expected_loops, rows_a, raw_b = _select_seam_loops(a, b, resolve_a, resolve_b)
    auto_mode = resolve_a is None and resolve_b is None
    counts = [len(rows_a), len(raw_b)]
    if counts[0] != counts[1]:
        if auto_mode:
            partial = _check_partial_seam(a, b, (faces_a, faces_b), tolerance_m, subd_evaluators)
            if partial is not None:
                return partial
        gap = loop_hausdorff(a.point["position"], rows_a, b.point["position"], raw_b)
        return _seam_count_mismatch_report(counts, gap)
    rows_b, reversed_b, position_gap = match_loop_order(a.point["position"], rows_a, b.point["position"], raw_b)
    if auto_mode and position_gap > tolerance_m:
        partial = _check_partial_seam(a, b, (faces_a, faces_b), tolerance_m, subd_evaluators)
        if partial is not None:
            return partial
    normal_angle, normal_issue = seam_normal_angle(a, rows_a, b, rows_b)
    uv_gap, uv_oriented, uv_issue = seam_uv_check(a, rows_a, b, rows_b)
    skin, skin_issue = seam_skin_check(a, rows_a, b, rows_b)
    welded_loops, seam_valences, weld_issues = seam_weld_check(
        faces_a, faces_b, len(a.point["position"]), (rows_a, rows_b), expected_loops
    )
    if subd_evaluators is not None:
        eval_a, eval_b = subd_evaluators
        subd_gap, subd_issue = seam_subd_check(
            SubdSide(a.point["position"], rows_a, eval_a),
            SubdSide(b.point["position"], rows_b, eval_b),
            tolerance_m,
        )
    else:
        subd_gap, subd_issue = None, None
    pos_issue = (
        f"position gap {position_gap:.6g} m exceeds tolerance {tolerance_m:.6g} m"
        if position_gap > tolerance_m
        else None
    )
    issues = [*(msg for msg in (pos_issue, normal_issue, uv_issue, skin_issue, subd_issue) if msg), *weld_issues]
    id_a, id_b = a.point["id"], b.point["id"]
    return {
        "compatible": not issues,
        "partial": False,
        "matched_edges": len(rows_a),
        "counts": counts,
        "matched_order": [[int(id_a[r]) for r in rows_a], [int(id_b[r]) for r in rows_b]],
        "reversed_b": reversed_b,
        "position_gap_m": position_gap,
        "normal_angle_deg": normal_angle,
        "uv_gap": uv_gap,
        "uv_oriented": uv_oriented,
        "skin": skin,
        "welded_boundary_loops": welded_loops,
        "seam_valences": seam_valences,
        "subd_gap_m": subd_gap,
        "issues": issues,
    }
