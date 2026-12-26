"""Advanced UV unwrap pipeline: hole capping, seam straightening, axis alignment, symmetry, and sub-box packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native, symmetry
from kata.kernels.uv.islands import (
    AREA_EPS,
    IslandData,
    align_uvs_min_bbox,
    align_uvs_to_axis,
    cap_island_holes,
    compute_stretch_metrics,
    count_flipped,
    extract_topology_islands,
    face_starts,
    resolve_align_axis,
    rotate_uvs_2d,
    tri_signed_areas_2d,
)
from kata.kernels.uv.pack import PackItem, pack_islands_in_box
from kata.kernels.uv.straighten import straighten_cylindrical_uvs, straighten_island_uvs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

_NORM_EPS = 1e-12
_SYM_TOL_M = 1e-4
_UV_DIM = 2
_PAIR_LEN = 2
_ISLAND_GRID_CAP = 256


@dataclass(frozen=True, slots=True)
class UnwrapOptions:
    """Plain-data options for `unwrap_advanced`."""

    method: str = "slim"
    margin: float = 0.004
    rotation: str = "none"
    align: str = "min_bbox"
    equalize_scale: bool = True
    iterations: int = 20
    grid_size: int = 512
    fill_holes: bool = False
    allowed_hole_edges: set[tuple[int, int]] | None = None
    straighten_edges: set[tuple[int, int]] | None = None
    straighten_all: bool = False
    align_axis: Sequence[float] | str | None = None
    symmetric: bool = False
    uv_bounds: tuple[float, float, float, float] | None = None


def _build_symmetry_maps(
    positions: NDArray[np.float64],
    point_ids: NDArray[np.uint64],
    face_sizes: NDArray[np.int64],
    corners: NDArray[np.intp],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return `(twin_v, twin_f)` vertex and face mirror index arrays across `x = 0`."""
    poly_edges = symmetry.polygon_edges(corners, face_sizes)
    sym = symmetry.bilateral_map(positions, point_ids, axis="x", center=0.0, tolerance_m=_SYM_TOL_M, edges=poly_edges)

    id_to_row = {int(pid): row for row, pid in enumerate(point_ids.tolist())}
    twin_v = np.full(len(positions), -1, dtype=np.intp)
    for pid_a, pid_b in sym["pairs"].tolist():
        ra, rb = id_to_row[int(pid_a)], id_to_row[int(pid_b)]
        twin_v[ra], twin_v[rb] = rb, ra
    for pid_m in sym["midline"].tolist():
        rm = id_to_row[int(pid_m)]
        twin_v[rm] = rm

    starts = face_starts(face_sizes)
    sig_to_face: dict[tuple[int, ...], int] = {}
    face_verts: list[list[int]] = []
    for f in range(len(face_sizes)):
        st, sz = int(starts[f]), int(face_sizes[f])
        verts = corners[st : st + sz].tolist()
        face_verts.append(verts)
        sig = tuple(sorted(verts))
        sig_to_face[sig] = -1 if sig in sig_to_face else f

    twin_f = np.full(len(face_sizes), -1, dtype=np.intp)
    for f, verts in enumerate(face_verts):
        mirrored = [int(twin_v[v]) for v in verts]
        if all(mv >= 0 for mv in mirrored):
            pf = sig_to_face.get(tuple(sorted(mirrored)), -1)
            if pf >= 0:
                twin_f[f] = pf
    return twin_v, twin_f


def _best_partner_island(isl: IslandData, twin_f: NDArray[np.intp], face_to_isl: NDArray[np.intp]) -> int | None:
    counts: dict[int, int] = {}
    for f in isl.faces.tolist():
        pf = int(twin_f[f])
        if pf >= 0 and (p_isl := int(face_to_isl[pf])) >= 0:
            counts[p_isl] = counts.get(p_isl, 0) + 1
    return None if not counts else max(counts, key=lambda k: counts[k])


def _classify_symmetric_islands(
    islands: list[IslandData],
    twin_f: NDArray[np.intp],
) -> tuple[list[int], list[tuple[int, int]], list[int]]:
    """Classify islands into `(center_indices, [(left_idx, right_idx), ...], unpaired_indices)`."""
    face_to_isl = np.full(len(twin_f), -1, dtype=np.intp)
    for idx, isl in enumerate(islands):
        face_to_isl[isl.faces] = idx

    center: list[int] = []
    paired: list[tuple[int, int]] = []
    unpaired: list[int] = []
    claimed: set[int] = set()

    for idx, isl in enumerate(islands):
        if idx in claimed:
            continue
        partner = _best_partner_island(isl, twin_f, face_to_isl)
        if partner is None:
            unpaired.append(idx)
            claimed.add(idx)
        elif partner == idx:
            center.append(idx)
            claimed.add(idx)
        elif partner not in claimed and len(islands[partner].faces) == len(isl.faces):
            pair = (
                (idx, partner)
                if float(isl.positions[:, 0].mean()) >= float(islands[partner].positions[:, 0].mean())
                else (partner, idx)
            )
            paired.append(pair)
            claimed.update((idx, partner))
        else:
            unpaired.append(idx)
            claimed.add(idx)
    return center, paired, unpaired


def _local_vertex_twins(isl: IslandData, twin_v: NDArray[np.intp], twin_f: NDArray[np.intp]) -> NDArray[np.intp]:
    face_to_local = {int(f): k for k, f in enumerate(isl.faces.tolist())}
    local_twin = np.full(len(isl.positions), -1, dtype=np.intp)
    for k, f in enumerate(isl.faces.tolist()):
        pk = face_to_local.get(int(twin_f[f]), -1)
        if pk < 0:
            continue
        orig_to_b = {int(isl.orig_points[lv]): lv for lv in isl.polygons[pk]}
        for lv_a in isl.polygons[k]:
            lv_b = orig_to_b.get(int(twin_v[int(isl.orig_points[lv_a])]), -1)
            if lv_b >= 0:
                local_twin[lv_a] = lv_b
    return local_twin


def _align_center_island_midline(
    isl: IslandData,
    local_twin: NDArray[np.intp],
    up_axis: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    uv = isl.uvs.copy()
    mid_lv = np.flatnonzero(local_twin == np.arange(len(isl.positions)))
    if len(mid_lv) >= _PAIR_LEN:
        mid_uv = uv[mid_lv]
        centered = mid_uv - mid_uv.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        way = vh[0]
        heights = isl.positions[mid_lv] @ up_axis
        if float(np.dot(centered @ way, heights - heights.mean())) > 0.0:
            way = -way
        angle = 0.5 * math.pi - math.atan2(float(way[1]), float(way[0]))
        return rotate_uvs_2d(uv - mid_uv.mean(axis=0), angle), mid_lv

    pair_a = np.flatnonzero((local_twin >= 0) & (local_twin > np.arange(len(isl.positions))))
    if len(pair_a) > 0:
        pair_b = local_twin[pair_a]
        signs = np.where(isl.positions[pair_a, 0] >= isl.positions[pair_b, 0], 1.0, -1.0)
        mean_h = ((uv[pair_a] - uv[pair_b]) * signs[:, None]).mean(axis=0)
        if float(np.linalg.norm(mean_h)) > _NORM_EPS:
            uv = rotate_uvs_2d(uv, -math.atan2(float(mean_h[1]), float(mean_h[0])))
        uv[:, 0] -= 0.5 * float((uv[pair_a, 0] + uv[pair_b, 0]).mean())
    return uv, mid_lv


def _symmetrize_center_island(
    isl: IslandData,
    twin_v: NDArray[np.intp],
    twin_f: NDArray[np.intp],
    *,
    align_axis_vec: NDArray[np.float64] | None,
) -> bool:
    """Align midline vertically and mirror-average a self-symmetric center island about `u = 0`."""
    local_twin = _local_vertex_twins(isl, twin_v, twin_f)
    up_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64) if align_axis_vec is None else align_axis_vec
    uv, mid_lv = _align_center_island_midline(isl, local_twin, up_axis)

    uv_sym = uv.copy()
    idx_m = np.flatnonzero(local_twin >= 0)
    if len(idx_m) > 0:
        pt_m = local_twin[idx_m]
        uv_sym[idx_m, 0] = 0.5 * (uv[idx_m, 0] - uv[pt_m, 0])
        uv_sym[idx_m, 1] = 0.5 * (uv[idx_m, 1] + uv[pt_m, 1])
    if len(mid_lv) > 0:
        uv_sym[mid_lv, 0] = 0.0

    ok = count_flipped(uv_sym, isl.triangles) == 0
    isl.uvs = uv_sym if ok else uv
    isl.area_2d = float(np.maximum(tri_signed_areas_2d(isl.uvs, isl.triangles), 0.0).sum())
    return ok


def _mirror_right_from_left(
    isl_l: IslandData,
    isl_r: IslandData,
    twin_v: NDArray[np.intp],
    twin_f: NDArray[np.intp],
) -> None:
    """Populate `isl_r.uvs` as the exact `(-u, v)` mirror of `isl_l.uvs` via matched faces/vertices."""
    r_face_to_local = {int(f): k for k, f in enumerate(isl_r.faces.tolist())}
    uv_r = np.zeros_like(isl_r.uvs)
    filled = np.zeros(len(isl_r.positions), dtype=bool)
    for k_l, f_l in enumerate(isl_l.faces.tolist()):
        k_r = r_face_to_local.get(int(twin_f[f_l]), -1)
        if k_r < 0:
            continue
        orig_to_r = {int(isl_r.orig_points[lv]): lv for lv in isl_r.polygons[k_r]}
        for lv_l in isl_l.polygons[k_l]:
            lv_r = orig_to_r.get(int(twin_v[int(isl_l.orig_points[lv_l])]), -1)
            if lv_r >= 0:
                uv_r[lv_r, 0], uv_r[lv_r, 1] = -isl_l.uvs[lv_l, 0], isl_l.uvs[lv_l, 1]
                filled[lv_r] = True
    if not bool(filled.all()):
        message = "symmetric pair mapping could not match every vertex between left and right islands"
        raise ValueError(message)
    isl_r.uvs = uv_r
    isl_r.area_2d = float(np.maximum(tri_signed_areas_2d(isl_r.uvs, isl_r.triangles), 0.0).sum())


def _island_boundary_orig_edges(island: IslandData) -> set[tuple[int, int]]:
    directed = {(poly[k], poly[(k + 1) % len(poly)]) for poly in island.polygons for k in range(len(poly))}
    return {
        (
            min(int(island.orig_points[a]), int(island.orig_points[b])),
            max(int(island.orig_points[a]), int(island.orig_points[b])),
        )
        for a, b in directed
        if (b, a) not in directed
    }


def _orient_island(
    isl: IslandData, uv_local: NDArray[np.float64], options: UnwrapOptions
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    if options.align_axis is not None:
        axis_vec = resolve_align_axis(isl.positions, options.align_axis)
        return align_uvs_to_axis(isl.positions, isl.triangles, uv_local, axis_vec), axis_vec
    wants_upright = (
        options.symmetric
        or options.straighten_edges is not None
        or options.straighten_all
        or options.method == "cylindrical"
    )
    if wants_upright and options.align != "keep":
        axis_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return align_uvs_to_axis(isl.positions, isl.triangles, uv_local, axis_vec), axis_vec
    if options.align == "upright_y" or (options.rotation == "none" and options.align == "min_bbox"):
        y_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return align_uvs_to_axis(isl.positions, isl.triangles, uv_local, y_vec), None
    if options.align == "min_bbox":
        return align_uvs_min_bbox(uv_local), None
    return uv_local, None


def _unwrap_one_island(
    isl: IslandData,
    seam_edges: set[tuple[int, int]],
    options: UnwrapOptions,
    *,
    idx: int,
) -> tuple[int, int, int, bool, NDArray[np.float64] | None]:
    orig_corner_count = sum(len(p) for p in isl.polygons)
    if options.fill_holes:
        pos_in, sizes_in, corners_in, n_filled = cap_island_holes(isl, allowed_edges=options.allowed_hole_edges)
    else:
        pos_in = isl.positions.astype(np.float32)
        sizes_in = np.asarray([len(p) for p in isl.polygons], dtype=np.uint32)
        corners_in = np.asarray([v for p in isl.polygons for v in p], dtype=np.uint32)
        n_filled = 0

    native_method = "slim" if options.method == "cylindrical" else options.method
    raw_uvs, raw_rep = native.uv_unwrap(
        pos_in,
        sizes_in,
        corners_in,
        method=native_method,
        margin=0.0,
        rotation="none",
        align="keep",
        equalize_scale=False,
        iterations=options.iterations,
        grid_size=min(options.grid_size, _ISLAND_GRID_CAP),
        pack=False,
    )

    uv_local = np.zeros((len(isl.positions), _UV_DIM), dtype=np.float64)
    for c_idx in range(orig_corner_count):
        uv_local[int(corners_in[c_idx])] = raw_uvs[c_idx].astype(np.float64)

    a2 = float(tri_signed_areas_2d(uv_local, isl.triangles).sum())
    if a2 <= AREA_EPS:
        message = f"island {idx} collapsed to zero UV area"
        raise ValueError(message)
    if options.equalize_scale and isl.area_3d > AREA_EPS:
        uv_local *= math.sqrt(isl.area_3d / a2)

    uv_local, axis_vec = _orient_island(isl, uv_local, options)
    isl.uvs = uv_local

    n_chains, partial = 0, False
    if options.method == "cylindrical":
        target = options.straighten_edges or seam_edges or _island_boundary_orig_edges(isl)
        isl.uvs, n_chains, partial = straighten_cylindrical_uvs(isl, target, iterations=max(options.iterations, 12))
    elif options.straighten_edges is not None or options.straighten_all:
        target = options.straighten_edges or seam_edges or _island_boundary_orig_edges(isl)
        isl.uvs, n_chains, partial = straighten_island_uvs(isl, target, iterations=max(options.iterations, 12))

    if options.equalize_scale and isl.area_3d > AREA_EPS:
        cur_a2 = float(np.maximum(tri_signed_areas_2d(isl.uvs, isl.triangles), 0.0).sum())
        if cur_a2 > AREA_EPS:
            isl.uvs *= math.sqrt(isl.area_3d / cur_a2)

    isl.area_2d = float(np.maximum(tri_signed_areas_2d(isl.uvs, isl.triangles), 0.0).sum())
    return n_filled, int(raw_rep.get("tutte_fallbacks", 0)), n_chains, partial, axis_vec


def _pack_unwrapped_islands(
    islands: list[IslandData],
    pos: NDArray[np.float64],
    sym_groups: tuple[list[int], list[tuple[int, int]], list[int]],
    options: UnwrapOptions,
) -> None:
    center_indices, paired_lr, unpaired_indices = sym_groups
    bounds = options.uv_bounds if options.uv_bounds is not None else (0.0, 0.0, 1.0, 1.0)
    if center_indices or paired_lr:
        items = [PackItem(islands[i], centered=True) for i in center_indices]
        items.extend(PackItem(islands[left], partner=islands[right]) for left, right in paired_lr)
        items.extend(PackItem(islands[i]) for i in unpaired_indices)
        pack_islands_in_box(items, bounds, margin=options.margin, grid_size=options.grid_size)
        return
    if options.symmetric and options.uv_bounds is None:
        half_m = 0.5 * options.margin
        bounds = (0.5 + half_m, 0.0, 1.0, 1.0) if float(pos[:, 0].mean()) >= 0.0 else (0.0, 0.0, 0.5 - half_m, 1.0)
    pack_islands_in_box(
        [PackItem(isl) for isl in islands],
        bounds,
        margin=options.margin,
        rotation=options.rotation,
        grid_size=options.grid_size,
    )


def _apply_symmetry_postpass(
    islands: list[IslandData],
    center_indices: list[int],
    paired_lr: list[tuple[int, int]],
    twins: tuple[NDArray[np.intp], NDArray[np.intp]],
    axis_vecs: dict[int, NDArray[np.float64] | None],
) -> list[str]:
    twin_v, twin_f = twins
    warnings = [
        f"island {idx}: mirror averaging skipped to preserve zero flips"
        for idx in center_indices
        if not _symmetrize_center_island(islands[idx], twin_v, twin_f, align_axis_vec=axis_vecs.get(idx))
    ]
    for l_idx, r_idx in paired_lr:
        _mirror_right_from_left(islands[l_idx], islands[r_idx], twin_v, twin_f)
    return warnings


def _unwrap_all_islands(
    islands: list[IslandData],
    skip_right: set[int],
    seam_edges: set[tuple[int, int]],
    options: UnwrapOptions,
) -> tuple[int, int, int, list[str], dict[int, NDArray[np.float64] | None]]:
    filled_holes = tutte_fallbacks = straightened_chains = 0
    warnings: list[str] = []
    axis_vecs: dict[int, NDArray[np.float64] | None] = {}
    for idx, isl in enumerate(islands):
        if idx in skip_right:
            continue
        n_fill, n_tutte, n_ch, partial, ax_vec = _unwrap_one_island(isl, seam_edges, options, idx=idx)
        filled_holes += n_fill
        tutte_fallbacks += n_tutte
        straightened_chains += n_ch
        axis_vecs[idx] = ax_vec
        if partial:
            warnings.append(f"island {idx}: seam straightening stopped early to preserve zero flips")
    return filled_holes, tutte_fallbacks, straightened_chains, warnings, axis_vecs


def unwrap_advanced(  # noqa: PLR0913
    positions: ArrayLike,
    point_ids: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    *,
    seam_edges: set[tuple[int, int]],
    options: UnwrapOptions,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Run the full advanced UV unwrap pipeline returning `(corner_uvs, report)`."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    pids = np.asarray(point_ids, dtype=np.uint64).reshape(-1)
    sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
    c_arr = np.asarray(corners, dtype=np.intp).reshape(-1)

    islands, corner_map = extract_topology_islands(pos, sizes, c_arr, seam_edges)
    if not islands:
        message = "mesh has no faces"
        raise ValueError(message)

    if options.symmetric:
        twins = _build_symmetry_maps(pos, pids, sizes, c_arr)
        sym_groups = _classify_symmetric_islands(islands, twins[1])
    else:
        twins = (np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp))
        sym_groups = ([], [], list(range(len(islands))))
    center_indices, paired_lr, _ = sym_groups

    filled_holes, tutte_fallbacks, straightened_chains, warnings, axis_vecs = _unwrap_all_islands(
        islands, {r_idx for _, r_idx in paired_lr}, seam_edges, options
    )
    if options.symmetric:
        warnings.extend(_apply_symmetry_postpass(islands, center_indices, paired_lr, twins, axis_vecs))

    _pack_unwrapped_islands(islands, pos, sym_groups, options)
    for isl in islands:
        isl.uvs = isl.uvs.astype(np.float32).astype(np.float64)
        isl.area_2d = float(np.maximum(tri_signed_areas_2d(isl.uvs, isl.triangles), 0.0).sum())
    if tutte_fallbacks > 0:
        warnings.append(f"{tutte_fallbacks} island(s) required Tutte convex-disk fallback to guarantee zero flips")

    corner_uvs = np.zeros((len(c_arr), _UV_DIM), dtype=np.float32)
    for c_idx, entry in enumerate(corner_map):
        if entry is not None:
            corner_uvs[c_idx] = islands[entry[0]].uvs[entry[1]].astype(np.float32)

    report: dict[str, Any] = {
        **compute_stretch_metrics(islands),
        "tutte_fallbacks": tutte_fallbacks,
        "method": options.method,
        "filled_holes": filled_holes,
        "straightened_chains": straightened_chains,
        "symmetric_pairs": len(paired_lr),
        "warnings": warnings,
    }
    return corner_uvs, report
