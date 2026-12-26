"""Pure-array whole-character seam stitching: alignment, position blending, attribute sync, and welding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.mesh import assemble as mesh_assemble
from kata.kernels.mesh import queries as mesh_queries
from kata.kernels.mesh import seam as mesh_seam
from kata.kernels.mesh import seam_curve as mesh_seam_curve
from kata.kernels.mesh import seam_stitch_align, seam_stitch_sync
from kata.kernels.mesh import seam_sync as mesh_seam_sync
from kata.kernels.mesh import topology as mesh_topology
from kata.kernels.mesh import weld as mesh_weld
from kata.kernels.mesh.seam_stitch_sync import merge_change_dicts

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.combine import SkinRemapFn, WholePolicy
    from kata.kernels.mesh.seam import SeamMesh
    from kata.kernels.mesh.seam_curve import Stencil
    from kata.kernels.mesh.seam_sync import RingBand

_ALIGN_MODES = frozenset({"similarity", "rigid", "none"})
_STITCH_MODES = frozenset({"weld", "keep_split"})
_NORMAL_MODES = frozenset({"average", "host", "part"})
_SKIN_MODES = frozenset({"blend", "host", "part"})
_VEC3_DIM = 3


@dataclass(frozen=True, slots=True)
class SeamStitchOptions:
    """Options controlling whole-character seam stitching between `host` and `part`."""

    remap_skin_joints: SkinRemapFn
    whole_policies: Mapping[str, WholePolicy]
    explicit_loops: tuple[Callable[[], list[int]] | None, Callable[[], list[int]] | None] = (None, None)
    align: str = "similarity"
    mode: str = "weld"
    balance: float = 0.0
    normal_mode: str = "average"
    skin_mode: str = "blend"
    transition_rings: int = 2
    sync_uv_orientation: bool = True
    check_subd: bool = False


def _validate_options(opts: SeamStitchOptions) -> None:
    if opts.align not in _ALIGN_MODES:
        message = f"align must be one of {sorted(_ALIGN_MODES)}, got {opts.align!r}"
        raise ValueError(message)
    if opts.mode not in _STITCH_MODES:
        message = f"mode must be one of {sorted(_STITCH_MODES)}, got {opts.mode!r}"
        raise ValueError(message)
    if (
        isinstance(opts.balance, bool)
        or not isinstance(opts.balance, int | float)
        or not math.isfinite(opts.balance)
        or not (0.0 <= float(opts.balance) <= 1.0)
    ):
        message = f"balance must be finite in [0.0, 1.0], got {opts.balance!r}"
        raise ValueError(message)
    if opts.normal_mode not in _NORMAL_MODES:
        message = f"normal_mode must be one of {sorted(_NORMAL_MODES)}, got {opts.normal_mode!r}"
        raise ValueError(message)
    if opts.skin_mode not in _SKIN_MODES:
        message = f"skin_mode must be one of {sorted(_SKIN_MODES)}, got {opts.skin_mode!r}"
        raise ValueError(message)
    if (
        isinstance(opts.transition_rings, bool)
        or not isinstance(opts.transition_rings, int)
        or opts.transition_rings < 0
    ):
        message = f"transition_rings must be a non-negative integer, got {opts.transition_rings!r}"
        raise ValueError(message)


def _with_changes(sm: SeamMesh, changes: Mapping[str, Mapping[str, Any]]) -> SeamMesh:
    if not changes:
        return sm
    return mesh_seam.SeamMesh(
        {**sm.point, **changes.get("point", {})},
        {**sm.corner, **changes.get("corner", {})},
        {**sm.face, **changes.get("face", {})},
        {**sm.edge, **changes.get("edge", {})},
        {**sm.whole, **changes.get("whole", {})},
        sm.triangles_fn,
        point_rules=sm.point_rules,
    )


def _select_and_orient_loops(
    host: SeamMesh,
    part: SeamMesh,
    opts: SeamStitchOptions,
) -> tuple[list[list[int]], list[list[int]], list[int], list[int]]:
    faces_h = mesh_topology.polygon_faces(host.corner, host.face)
    faces_p = mesh_topology.polygon_faces(part.corner, part.face)
    resolve_h, resolve_p = opts.explicit_loops
    open_h = mesh_topology.polygon_boundary_loops(faces_h) if resolve_h is None else []
    open_p = mesh_topology.polygon_boundary_loops(faces_p) if resolve_p is None else []
    if resolve_h is None and not open_h:
        message = "host mesh has no open boundary loop"
        raise ValueError(message)
    if resolve_p is None and not open_p:
        message = "part mesh has no open boundary loop"
        raise ValueError(message)
    cands_h = [resolve_h()] if resolve_h is not None else open_h
    cands_p = [resolve_p()] if resolve_p is not None else open_p
    loop_h, raw_p = mesh_seam.closest_loop_pair(host.point["position"], cands_h, part.point["position"], cands_p)
    loop_h, loop_p = mesh_topology.oriented_rims(
        (host, faces_h, loop_h), (part, faces_p, raw_p), fit=opts.align != "none"
    )
    return faces_h, faces_p, loop_h, loop_p


def _check_loop_counts(n_h: int, n_p: int, *, mode: str, check_subd: bool) -> int:
    """Return subdivision ratio (>1 when unequal 2^k parity is active, 1 for 1:1); raise otherwise."""
    if n_h == n_p:
        return 1
    big, small = max(n_h, n_p), min(n_h, n_p)
    is_pow2_parity = big % small == 0 and (big // small).bit_count() == 1
    if mode == "weld":
        hint = "use mode='keep_split' with check_subd=True for 2^k subdivision parity, " if is_pow2_parity else ""
        message = (
            f"mode='weld' requires equal boundary loop counts, got host={n_h} vs part={n_p}; "
            f"{hint}connect unequal loops with topology.bridge_loops or match counts with topology.resample"
        )
        raise ValueError(message)
    if check_subd and is_pow2_parity:
        return big // small
    subd_hint = "pass check_subd=True for 2^k subdivision parity, or " if is_pow2_parity else ""
    message = (
        f"boundary loop vertex count mismatch: host={n_h} vs part={n_p}; "
        f"{subd_hint}connect unequal loops with topology.bridge_loops or match counts with topology.resample"
    )
    raise ValueError(message)


def _apply_band_position_delta(
    mesh: SeamMesh,
    band: RingBand,
    seam_target: NDArray[np.float64],
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Move `band.seam_rows` to `seam_target` and diffuse delta strictly within `band` via cosine ring falloff."""
    orig_pos = np.asarray(mesh.point["position"], dtype=np.float32)
    pos_f64 = orig_pos.astype(np.float64)
    pos_deltas: dict[int, NDArray[np.float64]] = {
        row: seam_target[k] - pos_f64[row] for k, row in enumerate(band.seam_rows)
    }
    out_pos = orig_pos.copy()
    has_rest = "rest" in mesh.point
    out_rest = np.asarray(mesh.point["rest"], dtype=np.float32).copy() if has_rest else None

    for k, row in enumerate(band.seam_rows):
        out_pos[row] = seam_target[k].astype(np.float32)
        if out_rest is not None:
            out_rest[row] = (out_rest[row].astype(np.float64) + pos_deltas[row]).astype(np.float32)

    for r in range(1, len(band.rings)):
        weight = mesh_seam_sync.ring_falloff(r, band.transition_rings)
        for v in band.rings[r]:
            nbrs = band.prev_neighbors[v]
            avg_d = np.mean([pos_deltas[n] for n in nbrs], axis=0) if nbrs else np.zeros(_VEC3_DIM, dtype=np.float64)
            pos_deltas[v] = avg_d
            step = weight * avg_d
            out_pos[v] = (pos_f64[v] + step).astype(np.float32)
            if out_rest is not None:
                out_rest[v] = (out_rest[v].astype(np.float64) + step).astype(np.float32)

    _check_blend(mesh, out_pos, band.seam_rows)
    updates: dict[str, Any] = {"position": out_pos}
    if out_rest is not None:
        updates["rest"] = out_rest
    return out_pos.astype(np.float64), updates


def _rim_component(faces: Sequence[Sequence[int]], rows: Sequence[int]) -> NDArray[np.bool_]:
    edges, owners = mesh_topology.face_edge_adjacency(faces)
    u, v = rows[:2]
    seed = owners[(u, v) if u < v else (v, u)]
    return mesh_topology.flood_fill_faces(len(faces), seed, edges, owners, set())


def _check_blend(mesh: SeamMesh, positions: NDArray[np.float32], rows: Sequence[int]) -> None:
    """Reject newly crossing polygon pairs within the component of the blended rim."""
    before = mesh.point["position"]
    moved = np.any(before != positions, axis=1)
    if not moved.any():
        return
    triangles, owners = mesh.triangles_fn()
    affected = np.zeros(len(mesh.face["size"]), dtype=bool)
    affected[owners[moved[triangles].any(axis=1)]] = True
    selected = affected[owners]
    affected_triangles = triangles[selected]
    affected_owners = owners[selected]

    def pairs(points: NDArray[np.float32]) -> dict[str, NDArray[np.uint64]]:
        hits = native.intersecting_faces(points, affected_triangles, points, triangles, touch=0.0)
        # The topology is unchanged, so rows identify pairs even when input IDs repeat.
        return mesh_queries.face_pairs(hits, affected_owners, owners, self_mode=True)

    after = pairs(positions)
    if not len(after["crossing"]):
        return
    introduced = mesh_queries.diff_face_pairs(pairs(before), after, self_mode=True)["crossing"]["introduced"]
    if not introduced:
        return
    component = _rim_component(mesh_topology.polygon_faces(mesh.corner, mesh.face), rows)
    for a, b in introduced:
        if component[a] and component[b]:
            ids = mesh.face["id"]
            message = (
                f"seam blending introduces self-crossing faces {ids[a]} and {ids[b]}. "
                "Adjust balance or transition_rings, or reshape the rim"
            )
            raise ValueError(message)


def _check_placement(
    host: SeamMesh,
    part: SeamMesh,
    faces: tuple[list[list[int]], list[list[int]]],
    loops: tuple[list[int], list[int]],
) -> None:
    """Check the fitted components without rejecting overlap between unrelated parts."""
    tris_h, owners_h = host.triangles_fn()
    tris_p, owners_p = part.triangles_fn()
    hits = native.intersecting_faces(host.point["position"], tris_h, part.point["position"], tris_p, touch=0.0)[
        "crossing"
    ]
    if not len(hits):
        return
    on_host = _rim_component(faces[0], loops[0])[owners_h[hits[:, 0]]]
    on_part = _rim_component(faces[1], loops[1])[owners_p[hits[:, 1]]]
    if np.any(on_host & on_part):
        message = "crossing faces between the fitted surfaces. Check winding and reshape the lip or realign the parts"
        raise ValueError(message)


def _weld_synced_pair(
    host: SeamMesh,
    part: SeamMesh,
    rows_h: Sequence[int],
    rows_p: Sequence[int],
    opts: SeamStitchOptions,
) -> tuple[dict[str, Any], int, list[str]]:
    """Weld synced `host` and `part` along exact matched `(rows_h, rows_p)` pairs preserving host IDs."""
    n_h = len(host.point["position"])
    n_total = n_h + len(part.point["position"])
    first = np.arange(n_total, dtype=np.uint32)
    pos_h = np.asarray(host.point["position"], dtype=np.float64)
    pos_p = np.asarray(part.point["position"], dtype=np.float64)
    accepted: list[tuple[int, int, float]] = []
    max_gap = 0.0
    for rh, rp in zip(rows_h, rows_p, strict=True):
        first[n_h + rp] = rh
        dist = float(np.linalg.norm(pos_h[rh] - pos_p[rp]))
        max_gap = max(max_gap, dist)
        accepted.append((rh, rp, dist))

    kept = first == np.arange(n_total, dtype=np.uint32)
    slot = np.empty(n_total, dtype=np.uint32)
    slot[kept] = np.arange(int(kept.sum()), dtype=np.uint32)
    weld_res = mesh_weld.WeldResult(first, kept, slot[first], max_gap, {(0, 1): accepted}, [set(rows_h), set(rows_p)])

    tables, warnings = mesh_assemble.combine_pair(
        ("host", "part"), [host, part], weld_res, opts.remap_skin_joints, opts.whole_policies
    )
    faces = mesh_topology.polygon_faces(tables["corner"], tables["face"])
    _, topo_warnings = mesh_weld.audit_combined_topology(faces, validate=True)
    return tables, n_total - int(kept.sum()), [*warnings, *topo_warnings]


def _sync_parity_attributes(
    meshes: tuple[SeamMesh, SeamMesh],
    bands: tuple[RingBand, RingBand],
    stencils: Sequence[Stencil],
    opts: SeamStitchOptions,
    *,
    host_is_coarse: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], float, float, bool, list[str]]:
    coarse, fine = meshes
    band_c, band_f = bands
    ratio = len(band_f.seam_rows) // len(band_c.seam_rows)
    samples = mesh_seam_sync.RingBand([band_f.seam_rows[::ratio]], {}, 0)
    pos_c, pos_f = (np.asarray(mesh.point["position"], dtype=np.float64) for mesh in meshes)
    # Resolve donor choices at the shared samples before interpolating any remaining fine rows.
    coarse_side, fine_side = ("host", "part") if host_is_coarse else ("part", "host")
    ordered = (coarse, fine) if host_is_coarse else (fine, coarse)
    shared = (band_c, samples) if host_is_coarse else (samples, band_c)
    first, second, before, after = seam_stitch_sync.sync_normals_1to1(
        *ordered, (pos_c, pos_f) if host_is_coarse else (pos_f, pos_c), shared, opts.normal_mode
    )
    changes_c = first if host_is_coarse else second
    skin_h, skin_p, synced, warnings = seam_stitch_sync.sync_skin_1to1(*ordered, shared, opts.skin_mode)
    if opts.skin_mode != coarse_side:
        merge_change_dicts(changes_c, skin_h if host_is_coarse else skin_p)

    changes_f: dict[str, dict[str, Any]] = {}
    source = _with_changes(coarse, changes_c)
    if opts.normal_mode != fine_side:
        changes_f, _, after = seam_stitch_sync.sync_normals_stenciled(source, fine, (pos_c, pos_f), stencils, band_f)
    if synced and opts.skin_mode != fine_side:
        corr = list(zip(band_f.seam_rows, stencils, strict=True))
        sk_pt, sk_wh, _ = mesh_seam_sync.sync_skin_tables(source, fine, corr, band_f)
        merge_change_dicts(changes_f, {"point": sk_pt, "whole": sk_wh})
    return changes_c, changes_f, before, after, synced, warnings


def _coarse_displacement(
    rows: Sequence[int], stencils: Sequence[Stencil], delta: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Fit control-point displacements against all fine samples of the limit curve."""
    index = {row: i for i, row in enumerate(rows)}
    weights = np.zeros((len(stencils), len(rows)))
    for i, stencil in enumerate(stencils):
        for row, weight in stencil:
            weights[i, index[row]] = weight
    return np.linalg.lstsq(weights, delta, rcond=None)[0]


def _align_parity_pair(
    host: SeamMesh,
    part: SeamMesh,
    loop_h: list[int],
    loop_p: list[int],
    align: str,
) -> tuple[list[int], list[int], NDArray[np.float64], float, float, list[Stencil], NDArray[np.float64]]:
    pos_h0 = np.asarray(host.point["position"], dtype=np.float64)
    pos_p0 = np.asarray(part.point["position"], dtype=np.float64)
    if len(loop_h) < len(loop_p):
        ratio = len(loop_p) // len(loop_h)
        sharp_c = mesh_seam_curve.boundary_sharpness(host.point, host.edge, loop_h)
        stencils = mesh_seam_curve.limit_stencils(loop_h, sharp_c, np.arange(len(loop_p)) / ratio)
        curve_h = mesh_seam_curve.eval_stencils(pos_h0, stencils)
        shift, mat, scale = seam_stitch_align.fit_loop_alignment(curve_h, pos_p0[loop_p], align=align)
        matched_p = loop_p[shift:] + loop_p[:shift]
        gap_before = float(np.linalg.norm(pos_p0[matched_p] - curve_h, axis=1).max())
        return loop_h, matched_p, mat, scale, gap_before, stencils, sharp_c
    ratio = len(loop_h) // len(loop_p)
    sharp_c = mesh_seam_curve.boundary_sharpness(part.point, part.edge, loop_p)
    stencils = mesh_seam_curve.limit_stencils(loop_p, sharp_c, np.arange(len(loop_h)) / ratio)
    curve_p = mesh_seam_curve.eval_stencils(pos_p0, stencils)
    shift, mat, scale = seam_stitch_align.fit_loop_alignment(pos_h0[loop_h], curve_p, align=align)
    # The fit rolls the source curve. Keep its stencil order and apply the inverse shift to the host.
    matched_h = loop_h[-shift:] + loop_h[:-shift]
    gap_before = float(np.linalg.norm(curve_p - pos_h0[matched_h], axis=1).max())
    return matched_h, loop_p, mat, scale, gap_before, stencils, sharp_c


def _stitch_parity_split(
    host: SeamMesh,
    part: SeamMesh,
    faces_pair: tuple[list[list[int]], list[list[int]]],
    loops_pair: tuple[list[int], list[int]],
    opts: SeamStitchOptions,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    """Stitch `2^k` subdivision-parity loops in `keep_split` mode against the coarse Catmull-Clark limit curve."""
    faces_h, faces_p = faces_pair
    loop_h, matched_p, mat, scale, gap_before, stencils, sharp_c = _align_parity_pair(
        host, part, loops_pair[0], loops_pair[1], opts.align
    )
    host_is_coarse = len(loop_h) < len(matched_p)

    host_changes: dict[str, dict[str, Any]] = {}
    part_changes = seam_stitch_align.transform_changes(part, mat)
    part_x = _with_changes(part, part_changes)

    band_h = mesh_seam_sync.bfs_transition_rings(faces_h, loop_h, opts.transition_rings)
    band_p = mesh_seam_sync.bfs_transition_rings(faces_p, matched_p, opts.transition_rings)
    coarse_mesh, fine_mesh = (host, part_x) if host_is_coarse else (part_x, host)
    coarse_band, fine_band = (band_h, band_p) if host_is_coarse else (band_p, band_h)
    coarse_changes, fine_changes = (host_changes, part_changes) if host_is_coarse else (part_changes, host_changes)
    pos_c = np.asarray(coarse_mesh.point["position"], dtype=np.float64)
    pos_f = np.asarray(fine_mesh.point["position"], dtype=np.float64)
    move_coarse = float(opts.balance) if host_is_coarse else (1.0 - float(opts.balance))

    curve_c = mesh_seam_curve.eval_stencils(pos_c, stencils)
    delta = pos_f[fine_band.seam_rows] - curve_c
    gap_after_align = float(np.linalg.norm(delta, axis=1).max())
    new_pos_c, new_pos_f = pos_c, pos_f
    if move_coarse > 0.0:
        displacement = _coarse_displacement(coarse_band.seam_rows, stencils, delta)
        target_c = pos_c[coarse_band.seam_rows] + move_coarse * displacement
        new_pos_c, c_pos_up = _apply_band_position_delta(coarse_mesh, coarse_band, target_c)
        merge_change_dicts(coarse_changes, {"point": c_pos_up})
    if move_coarse < 1.0:
        target_f = curve_c + move_coarse * delta
        new_pos_f, f_pos_up = _apply_band_position_delta(fine_mesh, fine_band, target_f)
        merge_change_dicts(fine_changes, {"point": f_pos_up})
        cs_up, _ = mesh_seam_sync.sync_corner_sharpness(sharp_c, fine_mesh, fine_band.seam_rows)
        merge_change_dicts(fine_changes, {"point": cs_up})
    fitted = mesh_seam_curve.eval_stencils(new_pos_c, stencils)
    gap_after = float(np.linalg.norm(new_pos_f[fine_band.seam_rows] - fitted, axis=1).max())

    c_up, f_up, ang_before, ang_after, skin_synced, warnings = _sync_parity_attributes(
        (_with_changes(coarse_mesh, coarse_changes), _with_changes(fine_mesh, fine_changes)),
        (coarse_band, fine_band),
        stencils,
        opts,
        host_is_coarse=host_is_coarse,
    )
    merge_change_dicts(coarse_changes, c_up)
    merge_change_dicts(fine_changes, f_up)
    uv_up, uv_info, uv_warns = seam_stitch_align.align_seam_uv_orientation(
        _with_changes(host, host_changes),
        loop_h,
        _with_changes(part, part_changes),
        matched_p,
        sync_uv_orientation=opts.sync_uv_orientation,
    )
    merge_change_dicts(part_changes, {"corner": uv_up})
    warnings.extend(uv_warns)
    report = {
        "mode": opts.mode,
        "align": opts.align,
        "transform": mat.tolist(),
        "scale": float(scale),
        "matched_vertices": max(len(loop_h), len(matched_p)),
        "host_loop_count": len(loop_h),
        "part_loop_count": len(matched_p),
        "max_gap_before_align_m": gap_before,
        "max_gap_after_align_m": gap_after_align,
        "max_gap_after_m": gap_after,
        "max_normal_angle_before_deg": ang_before,
        "max_normal_angle_after_deg": ang_after,
        **uv_info,
        "skin_synced": skin_synced,
        "subd_gap_m": None,
        "welded_points": 0,
        "transition_vertices": {"host": band_h.transition_count, "part": band_p.transition_count},
        "warnings": warnings,
        "_seam_rows": (loop_h, matched_p),
    }
    return {"changes_host": host_changes, "changes_part": part_changes}, report


def _blend_1to1_positions(
    host: SeamMesh,
    part_cur: SeamMesh,
    bands: tuple[RingBand, RingBand],
    balance: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    band_h, band_p = bands
    pos_h0 = np.asarray(host.point["position"], dtype=np.float64)
    pos_p0 = np.asarray(part_cur.point["position"], dtype=np.float64)
    if balance == 0.0:
        target = pos_h0[band_h.seam_rows]
    elif balance == 1.0:
        target = pos_p0[band_p.seam_rows]
    else:
        target = (1.0 - balance) * pos_h0[band_h.seam_rows] + balance * pos_p0[band_p.seam_rows]

    h_up: dict[str, dict[str, Any]] = {}
    p_up: dict[str, dict[str, Any]] = {}
    new_h = pos_h0
    if balance > 0.0:
        new_h, h_pos = _apply_band_position_delta(host, band_h, target)
        h_up["point"] = h_pos
    new_p = pos_p0
    if balance < 1.0:
        new_p, p_pos = _apply_band_position_delta(part_cur, band_p, target)
        p_up["point"] = p_pos
    return new_h, new_p, h_up, p_up


def stitch_seam_tables(
    host: SeamMesh,
    part: SeamMesh,
    opts: SeamStitchOptions,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Align, blend, unify normals/skin/UVs, and optionally weld `part` onto `host` along a boundary loop."""
    _validate_options(opts)
    faces_h, faces_p, loop_h, loop_p = _select_and_orient_loops(host, part, opts)
    ratio = _check_loop_counts(len(loop_h), len(loop_p), mode=opts.mode, check_subd=opts.check_subd)
    if ratio > 1:
        return _stitch_parity_split(host, part, (faces_h, faces_p), (loop_h, loop_p), opts)

    pos_h0 = np.asarray(host.point["position"], dtype=np.float64)
    pos_p0 = np.asarray(part.point["position"], dtype=np.float64)
    shift, mat, scale = seam_stitch_align.fit_loop_alignment(pos_h0[loop_h], pos_p0[loop_p], align=opts.align)
    matched_p = loop_p[shift:] + loop_p[:shift]
    gap_before = float(np.linalg.norm(pos_h0[loop_h] - pos_p0[matched_p], axis=1).max())

    host_changes: dict[str, dict[str, Any]] = {}
    part_changes = seam_stitch_align.transform_changes(part, mat)
    part_cur = _with_changes(part, part_changes)
    gap_after_align = float(
        np.linalg.norm(
            pos_h0[loop_h] - np.asarray(part_cur.point["position"], dtype=np.float64)[matched_p], axis=1
        ).max()
    )

    band_h = mesh_seam_sync.bfs_transition_rings(faces_h, loop_h, opts.transition_rings)
    band_p = mesh_seam_sync.bfs_transition_rings(faces_p, matched_p, opts.transition_rings)
    new_pos_h, new_pos_p, h_pos_up, p_pos_up = _blend_1to1_positions(
        host, part_cur, (band_h, band_p), float(opts.balance)
    )
    merge_change_dicts(host_changes, h_pos_up)
    merge_change_dicts(part_changes, p_pos_up)
    host_cur, part_cur = _with_changes(host, host_changes), _with_changes(part, part_changes)
    gap_after = float(np.linalg.norm(new_pos_h[loop_h] - new_pos_p[matched_p], axis=1).max())

    _check_placement(host_cur, part_cur, (faces_h, faces_p), (loop_h, matched_p))

    h_norm_up, p_norm_up, ang_before, ang_after = seam_stitch_sync.sync_normals_1to1(
        host_cur, part_cur, (new_pos_h, new_pos_p), (band_h, band_p), opts.normal_mode
    )
    merge_change_dicts(host_changes, h_norm_up)
    merge_change_dicts(part_changes, p_norm_up)
    host_cur, part_cur = _with_changes(host, host_changes), _with_changes(part, part_changes)

    h_skin_up, p_skin_up, skin_synced, warnings = seam_stitch_sync.sync_skin_1to1(
        host_cur, part_cur, (band_h, band_p), opts.skin_mode
    )
    merge_change_dicts(host_changes, h_skin_up)
    merge_change_dicts(part_changes, p_skin_up)
    host_cur, part_cur = _with_changes(host, host_changes), _with_changes(part, part_changes)

    uv_up, uv_info, uv_warns = seam_stitch_align.align_seam_uv_orientation(
        host_cur, loop_h, part_cur, matched_p, sync_uv_orientation=opts.sync_uv_orientation
    )
    if uv_up:
        merge_change_dicts(part_changes, {"corner": uv_up})
        part_cur = _with_changes(part, part_changes)
    warnings.extend(uv_warns)

    report: dict[str, Any] = {
        "mode": opts.mode,
        "align": opts.align,
        "transform": mat.tolist(),
        "scale": float(scale),
        "matched_vertices": len(loop_h),
        "host_loop_count": len(loop_h),
        "part_loop_count": len(matched_p),
        "max_gap_before_align_m": gap_before,
        "max_gap_after_align_m": gap_after_align,
        "max_gap_after_m": gap_after,
        "max_normal_angle_before_deg": ang_before,
        "max_normal_angle_after_deg": ang_after,
        **uv_info,
        "skin_synced": skin_synced,
        "subd_gap_m": None,
        "welded_points": 0,
        "transition_vertices": {"host": band_h.transition_count, "part": band_p.transition_count},
        "warnings": warnings,
        "_seam_rows": (loop_h, matched_p),
    }
    if opts.mode == "keep_split":
        return {"changes_host": host_changes, "changes_part": part_changes}, report

    welded_tables, welded_pts, weld_warns = _weld_synced_pair(host_cur, part_cur, loop_h, matched_p, opts)
    report["welded_points"] = welded_pts
    report["warnings"] = [*warnings, *weld_warns]
    return {"welded_tables": welded_tables, "changes_host": host_changes, "changes_part": part_changes}, report
