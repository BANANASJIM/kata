"""Pure-array non-destructive cross-part boundary seam synchronization."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.seam import (
    SeamMesh,
    closest_loop_pair,
    match_loop_order,
)
from kata.kernels.mesh.topology import (
    EPS,
    polygon_boundary_loops,
    polygon_faces,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    type Stencil = list[tuple[int, float]]

_MIN_SKIN_WEIGHT = 1e-12
_VEC3_DIM = 3
_MORPH_PREFIX = "morph/"
_AXIS_ALIGN_THRESH = 0.9


@dataclass(frozen=True, slots=True)
class SeamSyncOptions:
    """Options controlling non-destructive cross-part boundary seam synchronization."""

    explicit_loops: tuple[Callable[[], list[int]] | None, Callable[[], list[int]] | None] = (None, None)
    sync_position: bool = True
    position_blend: float = 1.0
    sync_normal: bool = True
    sync_outline_normal: bool = True
    sync_skin: bool = True
    pin_morphs: bool = True
    transition_rings: int = 1
    max_distance_m: float = 0.02


@dataclass(frozen=True, slots=True)
class _RingBand:
    """Topological BFS rings and inward neighbor map around a target seam loop."""

    rings: list[list[int]]
    prev_neighbors: dict[int, list[int]]
    transition_rings: int

    @property
    def seam_rows(self) -> list[int]:
        return self.rings[0]

    @property
    def transition_count(self) -> int:
        return sum(len(self.rings[r]) for r in range(1, len(self.rings)))


def _validate_options(opts: SeamSyncOptions) -> None:
    if (
        isinstance(opts.position_blend, bool)
        or not isinstance(opts.position_blend, int | float)
        or not math.isfinite(opts.position_blend)
        or not (0.0 <= float(opts.position_blend) <= 1.0)
    ):
        message = f"position_blend must be finite in [0.0, 1.0], got {opts.position_blend!r}"
        raise ValueError(message)
    if (
        isinstance(opts.transition_rings, bool)
        or not isinstance(opts.transition_rings, int)
        or opts.transition_rings < 0
    ):
        message = f"transition_rings must be a non-negative integer, got {opts.transition_rings!r}"
        raise ValueError(message)
    if (
        isinstance(opts.max_distance_m, bool)
        or not isinstance(opts.max_distance_m, int | float)
        or not math.isfinite(opts.max_distance_m)
        or float(opts.max_distance_m) < 0.0
    ):
        message = f"max_distance_m must be finite and >= 0.0, got {opts.max_distance_m!r}"
        raise ValueError(message)


def _select_loops(
    source: SeamMesh,
    target: SeamMesh,
    resolve_s: Callable[[], list[int]] | None,
    resolve_t: Callable[[], list[int]] | None,
) -> tuple[list[list[int]], list[int], list[int]]:
    faces_s = polygon_faces(source.corner, source.face)
    faces_t = polygon_faces(target.corner, target.face)
    open_s = polygon_boundary_loops(faces_s) if resolve_s is None else []
    open_t = polygon_boundary_loops(faces_t) if resolve_t is None else []
    if resolve_s is None and not open_s:
        message = "source mesh has no open boundary loop"
        raise ValueError(message)
    if resolve_t is None and not open_t:
        message = "target mesh has no open boundary loop"
        raise ValueError(message)
    cands_s = [resolve_s()] if resolve_s is not None else open_s
    cands_t = [resolve_t()] if resolve_t is not None else open_t
    loop_s, loop_t = closest_loop_pair(source.point["position"], cands_s, target.point["position"], cands_t)
    return faces_t, loop_s, loop_t


def _cubic_bspline_stencil(loop_s: Sequence[int], seg_index: int, t: float) -> Stencil:
    """Uniform cubic B-spline limit-curve stencil matching Catmull-Clark boundary evaluation."""
    n_s = len(loop_s)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    weights = (
        (om * om * om) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    )
    rows = (
        loop_s[(seg_index - 1) % n_s],
        loop_s[seg_index % n_s],
        loop_s[(seg_index + 1) % n_s],
        loop_s[(seg_index + 2) % n_s],
    )
    merged: dict[int, float] = {}
    for row, w in zip(rows, weights, strict=True):
        if w > EPS:
            merged[row] = merged.get(row, 0.0) + w
    return list(merged.items())


def _eval_stencil_vectors(vectors: NDArray[np.float64], stencil: Stencil) -> NDArray[np.float64]:
    out = np.zeros(_VEC3_DIM, dtype=np.float64)
    for row, weight in stencil:
        out += weight * vectors[row]
    return out


def _match_fine_target_to_coarse_source(
    pos_s: NDArray[np.float64],
    loop_s: Sequence[int],
    pos_t: NDArray[np.float64],
    loop_t: Sequence[int],
) -> list[tuple[int, Stencil]]:
    """Align a fine target loop onto the smooth closed Catmull-Clark/cubic B-spline limit curve of `loop_s`."""
    n_s, n_t = len(loop_s), len(loop_t)
    ratio = n_t // n_s
    ref_pts = np.empty((n_t, _VEC3_DIM), dtype=np.float64)
    stencils: list[Stencil] = []
    for k in range(n_s):
        for j in range(ratio):
            stencil = _cubic_bspline_stencil(loop_s, k, j / ratio)
            ref_pts[k * ratio + j] = _eval_stencil_vectors(pos_s, stencil)
            stencils.append(stencil)
    best_key = (math.inf, math.inf)
    best_rows = list(loop_t)
    for rev in (False, True):
        cand = list(reversed(loop_t)) if rev else list(loop_t)
        pt = pos_t[cand]
        for shift in range(n_t):
            rolled = np.roll(pt, -shift, axis=0)
            gaps = np.asarray(np.linalg.norm(ref_pts - rolled, axis=1), dtype=np.float64)
            key = (float(gaps.max()), float(gaps.mean()))
            if key < best_key:
                best_key = key
                best_rows = cand[shift:] + cand[:shift]
    return list(zip(best_rows, stencils, strict=True))


def _match_coarse_target_to_fine_source(
    pos_s: NDArray[np.float64],
    loop_s: Sequence[int],
    pos_t: NDArray[np.float64],
    loop_t: Sequence[int],
) -> list[tuple[int, Stencil]]:
    n_s, n_t = len(loop_s), len(loop_t)
    ratio = n_s // n_t
    ps_all = pos_s[list(loop_s)]
    best_key = (math.inf, math.inf)
    best_t = list(loop_t)
    best_shift = 0
    stride_idx = np.arange(n_t) * ratio
    for rev in (False, True):
        cand = list(reversed(loop_t)) if rev else list(loop_t)
        pt = pos_t[cand]
        for shift in range(n_s):
            src_idx = (shift + stride_idx) % n_s
            gaps = np.asarray(np.linalg.norm(ps_all[src_idx] - pt, axis=1), dtype=np.float64)
            key = (float(gaps.max()), float(gaps.mean()))
            if key < best_key:
                best_key = key
                best_t = cand
                best_shift = shift
    return [(best_t[k], [(loop_s[(best_shift + k * ratio) % n_s], 1.0)]) for k in range(n_t)]


def _match_general_polyline(
    pos_s: NDArray[np.float64],
    loop_s: Sequence[int],
    pos_t: NDArray[np.float64],
    loop_t: Sequence[int],
) -> list[tuple[int, Stencil]]:
    n_s = len(loop_s)
    u_rows = [loop_s[k] for k in range(n_s)]
    v_rows = [loop_s[(k + 1) % n_s] for k in range(n_s)]
    p0 = pos_s[u_rows]
    seg = pos_s[v_rows] - p0
    seg_len2 = np.asarray(np.einsum("ij,ij->i", seg, seg), dtype=np.float64)
    out: list[tuple[int, Stencil]] = []
    for row_t in loop_t:
        pt = pos_t[row_t]
        w = pt[None, :] - p0
        t_raw = np.where(seg_len2 > EPS * EPS, np.einsum("ij,ij->i", w, seg) / np.maximum(seg_len2, EPS * EPS), 0.0)
        t_clamped = np.clip(t_raw, 0.0, 1.0)
        proj = p0 + t_clamped[:, None] * seg
        d2 = np.asarray(np.einsum("ij,ij->i", pt[None, :] - proj, pt[None, :] - proj), dtype=np.float64)
        best = int(np.argmin(d2))
        out.append((row_t, _cubic_bspline_stencil(loop_s, best, float(t_clamped[best]))))
    return out


def _match_boundary_correspondence(
    pos_s: NDArray[np.float64],
    loop_s: Sequence[int],
    pos_t: NDArray[np.float64],
    loop_t: Sequence[int],
) -> list[tuple[int, Stencil]]:
    n_s, n_t = len(loop_s), len(loop_t)
    if n_s == n_t:
        matched_t, _, _ = match_loop_order(pos_s, loop_s, pos_t, loop_t)
        return [(matched_t[k], [(loop_s[k], 1.0)]) for k in range(n_t)]
    if n_t % n_s == 0:
        return _match_fine_target_to_coarse_source(pos_s, loop_s, pos_t, loop_t)
    if n_s % n_t == 0:
        return _match_coarse_target_to_fine_source(pos_s, loop_s, pos_t, loop_t)
    return _match_general_polyline(pos_s, loop_s, pos_t, loop_t)


def _polygon_adjacency(faces: Sequence[Sequence[int]]) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {}
    for face in faces:
        count = len(face)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    return adj


def _bfs_transition_rings(
    faces: Sequence[Sequence[int]],
    seam_rows: Sequence[int],
    max_rings: int,
) -> _RingBand:
    ring_of: dict[int, int] = dict.fromkeys(seam_rows, 0)
    rings: list[list[int]] = [list(seam_rows)]
    prev_neighbors: dict[int, list[int]] = {}
    if max_rings <= 0:
        return _RingBand(rings, prev_neighbors, max_rings)

    adj = _polygon_adjacency(faces)
    queue: deque[int] = deque(seam_rows)
    while queue:
        u = queue.popleft()
        cur_r = ring_of[u]
        if cur_r >= max_rings:
            continue
        for v in sorted(adj.get(u, ())):
            if v not in ring_of:
                ring_of[v] = cur_r + 1
                while len(rings) <= cur_r + 1:
                    rings.append([])
                rings[cur_r + 1].append(v)
                queue.append(v)

    for r in range(1, len(rings)):
        for v in rings[r]:
            prev_neighbors[v] = [nbr for nbr in sorted(adj.get(v, ())) if ring_of.get(nbr) == r - 1]
    return _RingBand(rings, prev_neighbors, max_rings)


def _ring_falloff(ring: int, transition_rings: int) -> float:
    if ring <= 0:
        return 1.0
    if ring > transition_rings:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * ring / (transition_rings + 1)))


def _smooth_vertex_normals(
    positions: NDArray[np.float64],
    corner_points: NDArray[Any],
    face_sizes: NDArray[Any],
    tris: NDArray[Any],
    tri_faces: NDArray[np.intp],
) -> NDArray[np.float64]:
    n_pts = len(positions)
    accum = np.zeros((n_pts, _VEC3_DIM), dtype=np.float64)
    if len(tris) > 0:
        tri_normals = np.asarray(
            np.cross(positions[tris[:, 1]] - positions[tris[:, 0]], positions[tris[:, 2]] - positions[tris[:, 0]]),
            dtype=np.float64,
        )
        face_normals = np.zeros((len(face_sizes), _VEC3_DIM), dtype=np.float64)
        np.add.at(face_normals, tri_faces, tri_normals)
        corner_faces = np.repeat(np.arange(len(face_sizes), dtype=np.intp), face_sizes.astype(np.intp))
        np.add.at(accum, corner_points, face_normals[corner_faces])
    return _normalize_rows(accum)


def _vertex_normals_from_corner(
    n_pts: int,
    corner_points: NDArray[Any],
    corner_normals: NDArray[np.float64],
) -> NDArray[np.float64]:
    accum = np.zeros((n_pts, _VEC3_DIM), dtype=np.float64)
    np.add.at(accum, corner_points, corner_normals)
    return _normalize_rows(accum)


def _normalize_rows(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    lengths = np.asarray(np.linalg.norm(vectors, axis=1, keepdims=True), dtype=np.float64)
    valid = lengths[:, 0] > EPS
    out = np.zeros_like(vectors)
    out[valid] = vectors[valid] / lengths[valid]
    return out


def _rotation_vector(src: NDArray[np.float64], dst: NDArray[np.float64]) -> NDArray[np.float64]:
    n_s = float(np.linalg.norm(src))
    n_d = float(np.linalg.norm(dst))
    if n_s <= EPS or n_d <= EPS:
        return np.zeros(_VEC3_DIM, dtype=np.float64)
    a = src / n_s
    b = dst / n_d
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot >= 1.0 - EPS:
        return np.zeros(_VEC3_DIM, dtype=np.float64)
    if dot <= -1.0 + EPS:
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(a[0])) < _AXIS_ALIGN_THRESH else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ref)
        axis /= float(np.linalg.norm(axis))
        return math.pi * axis
    axis = np.cross(a, b)
    axis_len = float(np.linalg.norm(axis))
    if axis_len <= EPS:
        return np.zeros(_VEC3_DIM, dtype=np.float64)
    return (math.atan2(axis_len, dot) / axis_len) * axis


def _rotate_by_rotvec(vec: NDArray[np.float64], rotvec: NDArray[np.float64]) -> NDArray[np.float64]:
    theta = float(np.linalg.norm(rotvec))
    if theta <= EPS:
        return vec
    axis = rotvec / theta
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rotated = vec * cos_t + np.cross(axis, vec) * sin_t + axis * (float(np.dot(axis, vec)) * (1.0 - cos_t))
    norm = float(np.linalg.norm(rotated))
    return rotated / norm if norm > EPS else vec


def _interpolate_unit_vectors(
    src_vectors: NDArray[np.float64],
    correspondence: Sequence[tuple[int, Stencil]],
) -> NDArray[np.float64]:
    out = np.zeros((len(correspondence), _VEC3_DIM), dtype=np.float64)
    for k, (_, stencil) in enumerate(correspondence):
        vec = _eval_stencil_vectors(src_vectors, stencil)
        length = float(np.linalg.norm(vec))
        if length > EPS:
            out[k] = vec / length
        else:
            for row, _ in stencil:
                fb_len = float(np.linalg.norm(src_vectors[row]))
                if fb_len > EPS:
                    out[k] = src_vectors[row] / fb_len
                    break
    return out


def _max_normal_angle_deg(
    ref_normals: NDArray[np.float64],
    tgt_vnormals: NDArray[np.float64],
    seam_rows: Sequence[int],
) -> float:
    cur = tgt_vnormals[list(seam_rows)]
    n_ref = np.asarray(np.linalg.norm(ref_normals, axis=1), dtype=np.float64)
    n_cur = np.asarray(np.linalg.norm(cur, axis=1), dtype=np.float64)
    valid = (n_ref > EPS) & (n_cur > EPS)
    if not bool(valid.any()):
        return 0.0
    dots = np.clip(
        np.einsum("ij,ij->i", ref_normals[valid] / n_ref[valid, None], cur[valid] / n_cur[valid, None]),
        -1.0,
        1.0,
    )
    return float(np.max(np.degrees(np.arccos(dots))))


def _diffuse_rotvecs(
    base_vnorm: NDArray[np.float64],
    ref_normals: NDArray[np.float64],
    band: _RingBand,
) -> dict[int, NDArray[np.float64]]:
    rotvecs: dict[int, NDArray[np.float64]] = {
        row: _rotation_vector(base_vnorm[row], ref_normals[k]) for k, row in enumerate(band.seam_rows)
    }
    for r in range(1, len(band.rings)):
        for v in band.rings[r]:
            nbrs = band.prev_neighbors[v]
            rotvecs[v] = np.mean([rotvecs[n] for n in nbrs], axis=0) if nbrs else np.zeros(_VEC3_DIM, dtype=np.float64)
    return rotvecs


def _sync_corner_normal_channel(
    base_corner_normals: NDArray[np.float64],
    corner_points: NDArray[Any],
    n_pts: int,
    ref_normals: NDArray[np.float64],
    band: _RingBand,
) -> NDArray[np.float32]:
    base_vnorm = _vertex_normals_from_corner(n_pts, corner_points, base_corner_normals)
    ref_by_row = dict(zip(band.seam_rows, ref_normals, strict=True))
    rotvecs = _diffuse_rotvecs(base_vnorm, ref_normals, band)
    ring_lookup = {v: r for r, members in enumerate(band.rings) for v in members}
    out = base_corner_normals.copy()
    for c_idx, pt_raw in enumerate(corner_points.tolist()):
        pt = int(pt_raw)
        ring = ring_lookup.get(pt)
        if ring is None:
            continue
        if ring == 0:
            if float(np.linalg.norm(ref_by_row[pt])) > EPS:
                out[c_idx] = ref_by_row[pt]
        else:
            weight = _ring_falloff(ring, band.transition_rings)
            out[c_idx] = _rotate_by_rotvec(out[c_idx], weight * rotvecs[pt])
    return _normalize_rows(out).astype(np.float32)


def _sync_point_normal_channel(
    base_point_normals: NDArray[np.float64],
    ref_normals: NDArray[np.float64],
    band: _RingBand,
) -> NDArray[np.float32]:
    rotvecs = _diffuse_rotvecs(base_point_normals, ref_normals, band)
    out = base_point_normals.copy()
    for k, row in enumerate(band.seam_rows):
        if float(np.linalg.norm(ref_normals[k])) > EPS:
            out[row] = ref_normals[k]
    for r in range(1, len(band.rings)):
        weight = _ring_falloff(r, band.transition_rings)
        for v in band.rings[r]:
            out[v] = _rotate_by_rotvec(out[v], weight * rotvecs[v])
    return _normalize_rows(out).astype(np.float32)


def _row_pairs(joints: NDArray[Any], weights: NDArray[Any], row: int) -> list[tuple[int, float]]:
    j_row = joints[row]
    w_row = weights[row]
    if np.ndim(j_row) == 0:
        return [(int(j_row), float(w_row))]
    return [(int(j), float(w)) for j, w in zip(j_row, w_row, strict=True)]


def _row_skin_dict(
    joints: NDArray[Any],
    weights: NDArray[Any],
    row: int,
    joint_map: Mapping[int, int] | None = None,
) -> dict[int, float]:
    out: dict[int, float] = {}
    for j_idx, weight in _row_pairs(joints, weights, row):
        if weight <= _MIN_SKIN_WEIGHT or not math.isfinite(weight):
            continue
        mapped = j_idx if joint_map is None else joint_map[j_idx]
        out[mapped] = out.get(mapped, 0.0) + weight
    total = sum(out.values())
    if total > 0.0:
        for k in out:
            out[k] /= total
    return out


def _pack_skin_dict(weights_map: Mapping[int, float], width: int) -> tuple[list[int], list[float]]:
    ranked = sorted(
        ((j, w) for j, w in weights_map.items() if w > _MIN_SKIN_WEIGHT and math.isfinite(w)),
        key=lambda item: (-item[1], item[0]),
    )[:width]
    total = sum(w for _, w in ranked)
    joints = [0] * width
    weights = [0.0] * width
    if total > 0.0:
        for slot, (j, w) in enumerate(ranked):
            joints[slot] = j
            weights[slot] = w / total
    return joints, weights


def _unify_skin_palette(
    source: SeamMesh,
    target: SeamMesh,
    src_j: NDArray[np.uint16],
    src_w: NDArray[np.float32],
    correspondence: Sequence[tuple[int, Stencil]],
) -> tuple[dict[int, int] | None, dict[str, Any]]:
    src_has = "joints" in source.whole
    tgt_has = "joints" in target.whole
    if src_has != tgt_has:
        message = "sync_skin requires both source and target to carry whole['joints'], or neither"
        raise ValueError(message)
    if not src_has:
        return None, {}

    src_names = tuple(str(x) for x in source.whole["joints"])
    tgt_names = [str(x) for x in target.whole["joints"]]
    name_to_idx = {name: i for i, name in enumerate(tgt_names)}
    used_src: set[int] = set()
    for _, stencil in correspondence:
        for s_row, _ in stencil:
            for j_idx, weight in _row_pairs(src_j, src_w, s_row):
                if not math.isfinite(weight) or weight <= _MIN_SKIN_WEIGHT:
                    continue
                if j_idx >= len(src_names):
                    message = f"source skin_joint index {j_idx} out of range for {len(src_names)} joints"
                    raise ValueError(message)
                used_src.add(j_idx)
    src_joint_map: dict[int, int] = {}
    for j_idx in sorted(used_src):
        j_name = src_names[j_idx]
        if j_name not in name_to_idx:
            name_to_idx[j_name] = len(tgt_names)
            tgt_names.append(j_name)
        src_joint_map[j_idx] = name_to_idx[j_name]
    whole_updates = {"joints": tuple(tgt_names)} if tuple(tgt_names) != tuple(target.whole["joints"]) else {}
    return src_joint_map, whole_updates


def _blend_skin_transition_rings(
    tgt_j2: NDArray[np.uint16],
    tgt_w2: NDArray[np.float32],
    deltas: dict[int, dict[int, float]],
    band: _RingBand,
    width: int,
) -> None:
    for r in range(1, len(band.rings)):
        weight = _ring_falloff(r, band.transition_rings)
        for v in band.rings[r]:
            nbrs = [n for n in band.prev_neighbors[v] if n in deltas]
            if not nbrs:
                continue
            avg_delta: dict[int, float] = {}
            inv_n = 1.0 / len(nbrs)
            for n in nbrs:
                for j, d in deltas[n].items():
                    avg_delta[j] = avg_delta.get(j, 0.0) + d * inv_n
            deltas[v] = avg_delta
            old_map = _row_skin_dict(tgt_j2, tgt_w2, v)
            blended = {
                j: max(0.0, old_map.get(j, 0.0) + weight * avg_delta.get(j, 0.0))
                for j in old_map.keys() | avg_delta.keys()
            }
            j_packed, w_packed = _pack_skin_dict(blended, width)
            if sum(w_packed) > 0.0:
                tgt_j2[v] = np.asarray(j_packed, dtype=np.uint16)
                tgt_w2[v] = np.asarray(w_packed, dtype=np.float32)


def _sync_skin_tables(
    source: SeamMesh,
    target: SeamMesh,
    correspondence: Sequence[tuple[int, Stencil]],
    band: _RingBand,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    if not (
        "skin_joint" in source.point
        and "skin_weight" in source.point
        and "skin_joint" in target.point
        and "skin_weight" in target.point
    ):
        return {}, {}, 0

    src_j = np.asarray(source.point["skin_joint"], dtype=np.uint16)
    src_w = np.asarray(source.point["skin_weight"], dtype=np.float32)
    tgt_j = np.asarray(target.point["skin_joint"], dtype=np.uint16)
    tgt_w = np.asarray(target.point["skin_weight"], dtype=np.float32)

    tgt_was_1d = tgt_j.ndim == 1
    tgt_j2 = tgt_j[:, None].copy() if tgt_was_1d else tgt_j.copy()
    tgt_w2 = tgt_w[:, None].copy() if tgt_was_1d else tgt_w.copy()

    src_joint_map, whole_updates = _unify_skin_palette(source, target, src_j, src_w, correspondence)
    merged_rows: list[tuple[int, dict[int, float]]] = []
    for row_t, stencil in correspondence:
        merged: dict[int, float] = {}
        for s_row, s_weight in stencil:
            for j_idx, j_w in _row_skin_dict(src_j, src_w, s_row, src_joint_map).items():
                merged[j_idx] = merged.get(j_idx, 0.0) + s_weight * j_w
        active = {j: w for j, w in merged.items() if w > _MIN_SKIN_WEIGHT and math.isfinite(w)}
        if active:
            merged_rows.append((row_t, active))

    needed_width = max((len(m) for _, m in merged_rows), default=0)
    width = max(int(tgt_j2.shape[1]), needed_width, 1)
    if width > tgt_j2.shape[1]:
        pad = width - tgt_j2.shape[1]
        tgt_j2 = np.pad(tgt_j2, ((0, 0), (0, pad)), mode="constant", constant_values=0)
        tgt_w2 = np.pad(tgt_w2, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)

    deltas: dict[int, dict[int, float]] = {}
    synced_count = 0
    for row_t, active in merged_rows:
        j_packed, w_packed = _pack_skin_dict(active, width)
        if sum(w_packed) <= 0.0:
            continue
        old_map = _row_skin_dict(tgt_j2, tgt_w2, row_t)
        packed_map = {j: w for j, w in zip(j_packed, w_packed, strict=True) if w > 0.0}
        deltas[row_t] = {j: packed_map.get(j, 0.0) - old_map.get(j, 0.0) for j in packed_map.keys() | old_map.keys()}
        tgt_j2[row_t] = np.asarray(j_packed, dtype=np.uint16)
        tgt_w2[row_t] = np.asarray(w_packed, dtype=np.float32)
        synced_count += 1

    _blend_skin_transition_rings(tgt_j2, tgt_w2, deltas, band, width)
    out_j = tgt_j2[:, 0] if tgt_was_1d and width == 1 else tgt_j2
    out_w = tgt_w2[:, 0] if tgt_was_1d and width == 1 else tgt_w2
    return {"skin_joint": out_j, "skin_weight": out_w}, whole_updates, synced_count


def _pin_seam_morphs(
    point_table: Mapping[str, Any],
    band: _RingBand,
) -> tuple[dict[str, NDArray[np.float32]], int]:
    """Zero morph deltas on the seam ring and smoothly ramp them back across transition rings."""
    updates: dict[str, NDArray[np.float32]] = {}
    for name, raw in point_table.items():
        if not name.startswith(_MORPH_PREFIX):
            continue
        arr = np.asarray(raw, dtype=np.float32).copy()
        for v in band.seam_rows:
            arr[v] = 0.0
        for r in range(1, len(band.rings)):
            keep = 1.0 - _ring_falloff(r, band.transition_rings)
            for v in band.rings[r]:
                arr[v] *= keep
        updates[name] = arr
    return updates, len(updates)


def _sync_positions(
    target: SeamMesh,
    pos_t: NDArray[np.float64],
    ref_pos: NDArray[np.float64],
    band: _RingBand,
    blend: float,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    applied_deltas = np.zeros_like(pos_t)
    pos_deltas: dict[int, NDArray[np.float64]] = {
        row_t: blend * (ref_pos[k] - pos_t[row_t]) for k, row_t in enumerate(band.seam_rows)
    }
    for row_t in band.seam_rows:
        applied_deltas[row_t] = pos_deltas[row_t]
    for r in range(1, len(band.rings)):
        weight = _ring_falloff(r, band.transition_rings)
        for v in band.rings[r]:
            nbrs = band.prev_neighbors[v]
            avg_d = np.mean([pos_deltas[n] for n in nbrs], axis=0) if nbrs else np.zeros(_VEC3_DIM, dtype=np.float64)
            pos_deltas[v] = avg_d
            applied_deltas[v] = weight * avg_d
    new_pos = pos_t + applied_deltas
    updates: dict[str, Any] = {"position": new_pos.astype(np.float32)}
    if "rest" in target.point:
        rest_t = np.asarray(target.point["rest"], dtype=np.float64)
        updates["rest"] = (rest_t + applied_deltas).astype(np.float32)
    return new_pos, updates


def _mesh_vnorm(mesh: SeamMesh, positions: NDArray[np.float64], geom_vn: NDArray[np.float64]) -> NDArray[np.float64]:
    if "normal" in mesh.corner:
        return _vertex_normals_from_corner(
            len(positions), mesh.corner["point"], np.asarray(mesh.corner["normal"], dtype=np.float64)
        )
    return geom_vn


def _sync_normals(
    meshes: tuple[SeamMesh, SeamMesh],
    pos_pair: tuple[NDArray[np.float64], NDArray[np.float64]],
    correspondence: Sequence[tuple[int, Stencil]],
    band: _RingBand,
    opts: SeamSyncOptions,
) -> tuple[dict[str, Any], dict[str, Any], float, float]:
    source, target = meshes
    pos_s, new_pos = pos_pair
    pos_t = np.asarray(target.point["position"], dtype=np.float64)
    src_tris, src_tf = source.triangles_fn()
    tgt_tris, tgt_tf = target.triangles_fn()
    src_geom_vn = _smooth_vertex_normals(pos_s, source.corner["point"], source.face["size"], src_tris, src_tf)
    src_vnorm = _mesh_vnorm(source, pos_s, src_geom_vn)
    ref_normals = _interpolate_unit_vectors(src_vnorm, correspondence)

    tgt_geom_before = _smooth_vertex_normals(pos_t, target.corner["point"], target.face["size"], tgt_tris, tgt_tf)
    max_angle_before = _max_normal_angle_deg(ref_normals, _mesh_vnorm(target, pos_t, tgt_geom_before), band.seam_rows)

    tgt_geom_after = _smooth_vertex_normals(new_pos, target.corner["point"], target.face["size"], tgt_tris, tgt_tf)
    corner_updates: dict[str, Any] = {}
    point_updates: dict[str, Any] = {}

    if opts.sync_normal:
        base_cn = (
            _normalize_rows(np.asarray(target.corner["normal"], dtype=np.float64))
            if "normal" in target.corner
            else tgt_geom_after[target.corner["point"]]
        )
        synced_cn = _sync_corner_normal_channel(base_cn, target.corner["point"], len(pos_t), ref_normals, band)
        corner_updates["normal"] = synced_cn
        tgt_vnorm_after = _vertex_normals_from_corner(len(pos_t), target.corner["point"], synced_cn.astype(np.float64))
        if "shading_normal" in target.corner or "shading_normal" in source.corner:
            src_shade = (
                _vertex_normals_from_corner(
                    len(pos_s), source.corner["point"], np.asarray(source.corner["shading_normal"], dtype=np.float64)
                )
                if "shading_normal" in source.corner
                else src_vnorm
            )
            base_shade = (
                _normalize_rows(np.asarray(target.corner["shading_normal"], dtype=np.float64))
                if "shading_normal" in target.corner
                else base_cn
            )
            corner_updates["shading_normal"] = _sync_corner_normal_channel(
                base_shade,
                target.corner["point"],
                len(pos_t),
                _interpolate_unit_vectors(src_shade, correspondence),
                band,
            )
    else:
        tgt_vnorm_after = _mesh_vnorm(target, new_pos, tgt_geom_after)

    max_angle_after = _max_normal_angle_deg(ref_normals, tgt_vnorm_after, band.seam_rows)

    if opts.sync_outline_normal:
        src_outline = (
            _normalize_rows(np.asarray(source.point["outline_normal"], dtype=np.float64))
            if "outline_normal" in source.point
            else src_vnorm
        )
        base_outline = (
            _normalize_rows(np.asarray(target.point["outline_normal"], dtype=np.float64))
            if "outline_normal" in target.point
            else tgt_geom_after
        )
        point_updates["outline_normal"] = _sync_point_normal_channel(
            base_outline, _interpolate_unit_vectors(src_outline, correspondence), band
        )
    return point_updates, corner_updates, max_angle_before, max_angle_after


def sync_seam(
    source: SeamMesh,
    target: SeamMesh,
    options: SeamSyncOptions | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Synchronize target open boundary loop positions, normals, outline normals, morphs, and skin weights to source."""
    opts = SeamSyncOptions() if options is None else options
    _validate_options(opts)
    resolve_s, resolve_t = opts.explicit_loops
    faces_t, loop_s, loop_t = _select_loops(source, target, resolve_s, resolve_t)

    pos_s = np.asarray(source.point["position"], dtype=np.float64)
    pos_t = np.asarray(target.point["position"], dtype=np.float64)
    correspondence = _match_boundary_correspondence(pos_s, loop_s, pos_t, loop_t)
    seam_rows = [row_t for row_t, _ in correspondence]

    ref_pos = np.asarray([_eval_stencil_vectors(pos_s, stencil) for _, stencil in correspondence], dtype=np.float64)
    gaps_before = np.asarray(np.linalg.norm(pos_t[seam_rows] - ref_pos, axis=1), dtype=np.float64)
    max_gap_before = float(gaps_before.max()) if len(gaps_before) else 0.0
    if max_gap_before > opts.max_distance_m:
        message = f"boundary seam gap {max_gap_before:.6g} m exceeds max_distance_m {opts.max_distance_m:.6g} m"
        raise ValueError(message)

    band = _bfs_transition_rings(faces_t, seam_rows, opts.transition_rings)
    point_updates: dict[str, Any] = {}
    corner_updates: dict[str, Any] = {}
    whole_updates: dict[str, Any] = {}

    new_pos = pos_t
    if opts.sync_position and float(opts.position_blend) > 0.0:
        new_pos, pos_updates = _sync_positions(target, pos_t, ref_pos, band, float(opts.position_blend))
        point_updates.update(pos_updates)

    pinned_morphs = 0
    if opts.pin_morphs:
        morph_updates, pinned_morphs = _pin_seam_morphs(target.point, band)
        point_updates.update(morph_updates)

    gaps_after = np.asarray(np.linalg.norm(new_pos.astype(np.float32).astype(np.float64)[seam_rows] - ref_pos, axis=1))
    max_gap_after = float(gaps_after.max()) if len(gaps_after) else 0.0

    norm_pt_updates, norm_corner_updates, max_angle_before, max_angle_after = _sync_normals(
        (source, target),
        (pos_s, new_pos),
        correspondence,
        band,
        opts,
    )
    point_updates.update(norm_pt_updates)
    corner_updates.update(norm_corner_updates)

    skin_rows_synced = 0
    if opts.sync_skin:
        skin_pt_updates, skin_whole_updates, skin_rows_synced = _sync_skin_tables(source, target, correspondence, band)
        point_updates.update(skin_pt_updates)
        whole_updates.update(skin_whole_updates)

    changes: dict[str, dict[str, Any]] = {}
    if point_updates:
        changes["point"] = point_updates
    if corner_updates:
        changes["corner"] = corner_updates
    if whole_updates:
        changes["whole"] = whole_updates

    report = {
        "matched_vertices": len(correspondence),
        "source_loop_count": len(loop_s),
        "target_loop_count": len(loop_t),
        "max_gap_before_m": max_gap_before,
        "max_gap_after_m": max_gap_after,
        "max_normal_angle_before_deg": max_angle_before,
        "max_normal_angle_after_deg": max_angle_after,
        "skin_rows_synced": skin_rows_synced,
        "pinned_morphs": pinned_morphs,
        "transition_vertices": band.transition_count,
    }
    return changes, report
