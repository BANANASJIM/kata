"""Pure-array exact-boundary interior patch stitching orchestration, IDs, and harmonic weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.kernels.mesh.patch_stitch_match import (
    OpeningTopology,
    PatchTopology,
    auto_stitch_tolerance,
    check_pinch_vertices,
    collect_face_half_edges,
    extract_opening,
    extract_patch,
    match_loops_by_position,
    undirected,
    validate_explicit_pairs,
)
from kata.kernels.mesh.patch_stitch_tables import (
    PatchStitchContext,
    PatchStitchPlan,
    build_corner_table,
    build_edge_table,
    build_face_table,
    build_point_table,
    build_whole_table,
    collect_dropped_attributes,
)
from kata.kernels.mesh.topology import TRIANGLE, MeshTables

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    type SkinRemapFn = Callable[
        [NDArray[np.uint16], NDArray[np.float32], tuple[str, ...], tuple[str, ...], str],
        NDArray[np.uint16],
    ]
    type SynthesizeNormalsFn = Callable[[NDArray[np.float32], NDArray[np.uint32]], NDArray[np.float32]]

_QUAD = 4
_UINT64_MAX = (1 << 64) - 1
_HUMAN_ID_CEIL = 1 << 50
_TIE_REL_EPS = 1e-9
_MVC_MIN_EDGE = 1e-6
_MVC_MAX = 1e3
_AREA_EPS = 1e-12
_ERROR_PREVIEW = 8


@dataclass(frozen=True, slots=True)
class PatchStitchOptions:
    """Validated options and callbacks for exact-boundary interior patch stitching."""

    boundary_pairs: tuple[tuple[int, int], ...] | None
    uv_mode: Literal["auto", "fit", "patch"]
    point_id_start: int | None
    face_id_start: int | None
    remap_skin_joints: SkinRemapFn
    synthesize_normals: SynthesizeNormalsFn


def probe_auto_stitch(
    cage: MeshTables,
    patch: MeshTables,
    removed_face_mask: NDArray[np.bool_],
) -> tuple[bool, str]:
    """Check whether `mode='auto'` should stitch (`True`) or fall back to bridge (`False`, reason).

    Raises `ValueError` immediately if the patch boundary coincides with the opening with inverted winding.
    """
    try:
        opening = extract_opening(cage, removed_face_mask)
        patch_topo = extract_patch(patch)
        cage_pos = np.asarray(cage.point["position"], dtype=np.float64)
        patch_pos = np.asarray(patch.point["position"], dtype=np.float64)
        match = match_loops_by_position(cage_pos, patch_pos, opening, patch_topo)
    except ValueError as err:
        return False, str(err)
    tol = auto_stitch_tolerance(opening.min_edge_len)
    if match.rev_max <= tol < match.fwd_max:
        message = (
            "patch winding is inverted relative to cage across the opening boundary; "
            "reverse it first with mesh.flip_faces(patch)"
        )
        raise ValueError(message)
    if match.fwd_max <= tol and not match.ambiguous:
        return True, ""
    if match.ambiguous:
        return False, "boundary alignment is ambiguous"
    return False, f"max boundary gap {match.fwd_max:.6g} m exceeds auto-stitch tolerance {tol:.6g} m"


def _validate_id_start(start: int, count: int, label: str) -> int:
    if isinstance(start, bool | np.bool_) or not isinstance(start, int | np.integer) or int(start) < 0:
        message = f"{label}_id_start must be a non-negative integer, got {start!r}"
        raise ValueError(message)
    start_i = int(start)
    if start_i > _UINT64_MAX or (count > 0 and start_i + count - 1 > _UINT64_MAX):
        message = f"{label}_id_start={start_i} overflows uint64 for {count} new {label}(s)"
        raise ValueError(message)
    return start_i


def _allocate_explicit_ids(
    kept_cage_ids: NDArray[np.uint64],
    count: int,
    start: int,
    label: str,
) -> NDArray[np.uint64]:
    start_i = _validate_id_start(start, count, label)
    if count == 0:
        return np.empty(0, dtype=np.uint64)
    allocated = np.arange(start_i, start_i + count, dtype=np.uint64)
    overlap = np.intersect1d(allocated, kept_cage_ids)
    if len(overlap) > 0:
        preview = overlap[:_ERROR_PREVIEW].tolist()
        message = f"{label}_id_start={start_i} collides with surviving cage {label} ID(s): {preview}"
        raise ValueError(message)
    return allocated


def _allocate_ids(
    all_cage_ids: NDArray[np.uint64],
    kept_cage_ids: NDArray[np.uint64],
    count: int,
    start: int | None,
    label: str,
) -> NDArray[np.uint64]:
    if start is not None:
        return _allocate_explicit_ids(kept_cage_ids, count, start, label)
    if count == 0:
        return np.empty(0, dtype=np.uint64)
    used = {int(v) for v in all_cage_ids.tolist()}
    small = [v for v in used if v < _HUMAN_ID_CEIL]
    cand = (max(small) + 1) if small else 0
    if cand + count <= _HUMAN_ID_CEIL and all((cand + k) not in used for k in range(count)):
        return np.arange(cand, cand + count, dtype=np.uint64)
    out = np.empty(count, dtype=np.uint64)
    cursor = cand
    for idx in range(count):
        while cursor in used:
            cursor = (cursor + 1) & _UINT64_MAX
        out[idx] = np.uint64(cursor)
        used.add(cursor)
        cursor = (cursor + 1) & _UINT64_MAX
    return out


def _poly_triangles_and_scale(poly: Sequence[int]) -> tuple[tuple[tuple[int, int, int], ...], float]:
    m = len(poly)
    if m == TRIANGLE:
        return ((poly[0], poly[1], poly[2]),), 1.0
    if m == _QUAD:
        a, b, c, d = poly
        return ((a, b, c), (a, c, d), (b, c, d), (b, d, a)), 0.5
    return tuple((poly[0], poly[k], poly[k + 1]) for k in range(1, m - 1)), 1.0


def _add_triangle_mvc(
    weights: NDArray[np.float64],
    positions: NDArray[np.float64],
    tri: tuple[int, int, int],
    scale: float,
) -> None:
    a, b, c = tri
    for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
        u, w = positions[j] - positions[i], positions[k] - positions[i]
        du, dw = float(np.linalg.norm(u)), float(np.linalg.norm(w))
        if du > _AREA_EPS and dw > _AREA_EPS:
            eu, ew = u / du, w / dw
            denom = 1.0 + float(np.dot(eu, ew))
            if denom > _AREA_EPS:
                t_half = min(float(np.linalg.norm(np.cross(eu, ew))) / denom, _MVC_MAX) * scale
                weights[i, j] += t_half / du
                weights[i, k] += t_half / dw


def compute_harmonic_weights(
    positions: NDArray[np.float64],
    faces: Sequence[Sequence[int]],
    boundary_rows: Sequence[int],
    interior_rows: Sequence[int],
) -> NDArray[np.float64]:
    """Row-stochastic positive mean-value harmonic weights `(n_interior, n_boundary)`.

    Uses Floater's mean-value coordinates averaged across quad diagonals, guaranteeing strictly
    positive weights (M-matrix maximum principle) and exact linear precision on planar meshes.
    """
    n_int, n_bnd = len(interior_rows), len(boundary_rows)
    if n_int == 0:
        return np.empty((0, n_bnd), dtype=np.float64)
    weights = np.zeros((len(positions), len(positions)), dtype=np.float64)
    poly_edges: set[tuple[int, int]] = set()
    for poly in faces:
        m = len(poly)
        for k in range(m):
            poly_edges.add(undirected(poly[k], poly[(k + 1) % m]))
        tris, scale = _poly_triangles_and_scale(poly)
        for tri in tris:
            _add_triangle_mvc(weights, positions, tri, scale)
    for u, v in poly_edges:
        weights[u, v] = max(weights[u, v], _MVC_MIN_EDGE)
        weights[v, u] = max(weights[v, u], _MVC_MIN_EDGE)
    laplace = np.diag(weights.sum(axis=1)) - weights
    l_ii = laplace[np.ix_(interior_rows, interior_rows)]
    l_ib = laplace[np.ix_(interior_rows, boundary_rows)]
    solved = np.linalg.solve(l_ii, -l_ib)
    np.clip(solved, 0.0, None, out=solved)
    row_sums = solved.sum(axis=1, keepdims=True)
    return np.asarray(np.divide(solved, row_sums, out=solved, where=row_sums > 0.0), dtype=np.float64)


def _validate_stitched_manifold(
    cage: MeshTables,
    opening: OpeningTopology,
    patch_topo: PatchTopology,
    plan: PatchStitchPlan,
    out_point_ids: NDArray[np.uint64],
) -> None:
    cage_ids = np.asarray(cage.point["id"], dtype=np.uint64)
    opening_undirected = {undirected(u, v) for u, v in opening.directed_edges}
    p2c = plan.patch_to_cage
    for u_p, v_p in patch_topo.all_edges:
        if u_p in p2c and v_p in p2c:
            ekey = undirected(p2c[u_p], p2c[v_p])
            if ekey not in opening_undirected and ekey in opening.kept_edges:
                message = (
                    f"stitching patch would create a non-manifold edge between cage points "
                    f"[{int(cage_ids[ekey[0]])}, {int(cage_ids[ekey[1]])}] (edge already exists outside the opening)"
                )
                raise ValueError(message)
    all_faces = [*plan.kept_faces_new, *plan.stitched_patch_faces]
    collect_face_half_edges(all_faces, list(range(len(all_faces))), out_point_ids, "stitched mesh")
    boundary_new = {int(plan.patch_to_new[p_row]) for p_row in p2c}
    check_pinch_vertices(all_faces, out_point_ids, "stitched mesh", subset=boundary_new)


def _nearest_removed_faces(
    cage_pos: NDArray[np.float64],
    patch_pos: NDArray[np.float64],
    opening: OpeningTopology,
    patch_faces: Sequence[Sequence[int]],
) -> NDArray[np.intp]:
    rem_centers = np.array(
        [cage_pos[opening.cage_faces[int(f)]].mean(axis=0) for f in opening.removed_face_rows],
        dtype=np.float64,
    )
    patch_centers = np.array([patch_pos[list(poly)].mean(axis=0) for poly in patch_faces], dtype=np.float64)
    dists = np.sum((patch_centers[:, None, :] - rem_centers[None, :, :]) ** 2, axis=2)
    return np.asarray(opening.removed_face_rows[np.argmin(dists, axis=1)], dtype=np.intp)


def _resolve_correspondence(
    cage: MeshTables,
    patch: MeshTables,
    opening: OpeningTopology,
    patch_topo: PatchTopology,
    options: PatchStitchOptions,
) -> tuple[dict[int, int], list[tuple[int, int]], float]:
    cage_ids = np.asarray(cage.point["id"], dtype=np.uint64)
    patch_ids = np.asarray(patch.point["id"], dtype=np.uint64)
    cage_pos = np.asarray(cage.point["position"], dtype=np.float64)
    patch_pos = np.asarray(patch.point["position"], dtype=np.float64)
    if options.boundary_pairs is not None:
        patch_to_cage, pairs = validate_explicit_pairs(options.boundary_pairs, opening, patch_topo, cage_ids, patch_ids)
        max_gap = max(float(np.linalg.norm(cage_pos[c] - patch_pos[p])) for c, p in pairs)
        return patch_to_cage, pairs, max_gap
    match = match_loops_by_position(cage_pos, patch_pos, opening, patch_topo)
    if match.rev_sum + _TIE_REL_EPS * max(1.0, match.fwd_sum) < match.fwd_sum:
        message = (
            "patch winding is inverted relative to cage across the opening boundary; "
            "reverse it first with mesh.flip_faces(patch)"
        )
        raise ValueError(message)
    if match.ambiguous:
        message = (
            "cannot uniquely align patch boundary to opening boundary by position; "
            "pass explicit boundary=[(cage_point, patch_point), ...]"
        )
        raise ValueError(message)
    return {p: c for c, p in match.pairs}, match.pairs, match.fwd_max


def _build_plan(
    cage: MeshTables,
    patch: MeshTables,
    opening: OpeningTopology,
    patch_topo: PatchTopology,
    options: PatchStitchOptions,
) -> PatchStitchPlan:
    patch_to_cage, pairs, max_gap = _resolve_correspondence(cage, patch, opening, patch_topo, options)
    cage_ids = np.asarray(cage.point["id"], dtype=np.uint64)
    patch_ids = np.asarray(patch.point["id"], dtype=np.uint64)
    cage_pos = np.asarray(cage.point["position"], dtype=np.float64)
    patch_pos = np.asarray(patch.point["position"], dtype=np.float64)

    kept_corners = np.concatenate(
        [np.asarray(opening.cage_faces[int(r)], dtype=np.intp) for r in np.flatnonzero(opening.kept_face_mask)]
    )
    removed_corners = np.concatenate(
        [np.asarray(opening.cage_faces[int(r)], dtype=np.intp) for r in opening.removed_face_rows]
    )
    stay_mask = np.ones(len(cage_ids), dtype=bool)
    stay_mask[np.setdiff1d(removed_corners, kept_corners)] = False
    kept_rows = np.flatnonzero(stay_mask)
    old_to_new = np.full(len(cage_ids), -1, dtype=np.int64)
    old_to_new[kept_rows] = np.arange(len(kept_rows), dtype=np.int64)

    patch_interior_rows = np.array([i for i in range(len(patch_ids)) if i not in patch_to_cage], dtype=np.intp)
    patch_to_new = np.empty(len(patch_ids), dtype=np.int64)
    for p_row, c_row in patch_to_cage.items():
        patch_to_new[p_row] = old_to_new[c_row]
    patch_to_new[patch_interior_rows] = len(kept_rows) + np.arange(len(patch_interior_rows), dtype=np.int64)

    new_point_ids = _allocate_ids(
        cage_ids, cage_ids[kept_rows], len(patch_interior_rows), options.point_id_start, "point"
    )
    all_cage_face_ids = np.asarray(cage.face["id"], dtype=np.uint64)
    kept_face_ids = all_cage_face_ids[opening.kept_face_mask]
    new_face_ids = _allocate_ids(all_cage_face_ids, kept_face_ids, len(patch_topo.faces), options.face_id_start, "face")
    kept_faces_new = [
        [int(old_to_new[v]) for v in opening.cage_faces[int(r)]] for r in np.flatnonzero(opening.kept_face_mask)
    ]
    stitched_patch_faces = [[int(patch_to_new[v]) for v in poly] for poly in patch_topo.faces]
    boundary_cage_rows = [c for c, _ in pairs]
    boundary_patch_rows = [p for _, p in pairs]
    interior_list = patch_interior_rows.tolist()
    return PatchStitchPlan(
        kept_rows=kept_rows,
        old_to_new=old_to_new,
        patch_interior_rows=patch_interior_rows,
        patch_to_new=patch_to_new,
        boundary_cage_rows=boundary_cage_rows,
        boundary_patch_rows=boundary_patch_rows,
        patch_to_cage=patch_to_cage,
        max_gap_m=max_gap,
        _compute_harmonic=lambda: compute_harmonic_weights(
            patch_pos, patch_topo.faces, boundary_patch_rows, interior_list
        ),
        new_point_ids=new_point_ids,
        new_face_ids=new_face_ids,
        patch_parent_removed=_nearest_removed_faces(cage_pos, patch_pos, opening, patch_topo.faces),
        kept_faces_new=kept_faces_new,
        stitched_patch_faces=stitched_patch_faces,
    )


def stitch_patch_tables(
    cage: MeshTables,
    patch: MeshTables,
    removed_face_mask: NDArray[np.bool_],
    options: PatchStitchOptions,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Stitch `patch` directly into the interior opening of `cage`, preserving untouched elements bit-for-bit."""
    opening = extract_opening(cage, removed_face_mask)
    patch_topo = extract_patch(patch)
    plan = _build_plan(cage, patch, opening, patch_topo, options)

    cage_point_ids = np.asarray(cage.point["id"], dtype=np.uint64)
    out_point_ids = np.concatenate([cage_point_ids[plan.kept_rows], plan.new_point_ids])
    _validate_stitched_manifold(cage, opening, patch_topo, plan, out_point_ids)

    ctx = PatchStitchContext(cage, patch, opening, patch_topo, plan, options)
    point, unified_joints = build_point_table(ctx)
    face, unified_mats = build_face_table(ctx)
    corner, uv_mode = build_corner_table(ctx, point["position"])
    edge = build_edge_table(ctx)
    whole = build_whole_table(ctx, point["position"], unified_joints, unified_mats)

    out_tables = {"point": point, "corner": corner, "face": face, "edge": edge, "whole": whole}
    dropped = collect_dropped_attributes(patch, out_tables)

    patch_point_ids = np.asarray(patch.point["id"], dtype=np.uint64)
    kept_mask_pts = np.zeros(len(cage_point_ids), dtype=bool)
    kept_mask_pts[plan.kept_rows] = True
    report = {
        "mode": "stitch",
        "new_vertices": [int(pid) for pid in plan.new_point_ids.tolist()],
        "removed_vertices": [int(pid) for pid in cage_point_ids[~kept_mask_pts].tolist()],
        "new_faces": [int(fid) for fid in plan.new_face_ids.tolist()],
        "boundary_pairs": [
            [int(cage_point_ids[c_row]), int(patch_point_ids[p_row])]
            for c_row, p_row in zip(plan.boundary_cage_rows, plan.boundary_patch_rows, strict=True)
        ],
        "max_boundary_gap_m": float(plan.max_gap_m),
        "uv_mode": uv_mode,
        "dropped_attributes": dropped,
    }
    return out_tables, report
