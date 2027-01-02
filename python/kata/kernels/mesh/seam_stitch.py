"""Pure-array whole-character seam stitching: alignment, position blending, attribute sync, and welding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.mesh import assemble as mesh_assemble
from kata.kernels.mesh import queries as mesh_queries
from kata.kernels.mesh import seam as mesh_seam
from kata.kernels.mesh import seam_curve as mesh_seam_curve
from kata.kernels.mesh import seam_profile, seam_stitch_align, seam_stitch_sync
from kata.kernels.mesh import seam_sync as mesh_seam_sync
from kata.kernels.mesh import topology as mesh_topology
from kata.kernels.mesh import weld as mesh_weld
from kata.kernels.mesh.seam_stitch_sync import merge_change_dicts
from kata.kernels.mesh.seam_topology import SeamTopology, build_seam_topology, matched_rim_endpoint_pairs

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.combine import SkinRemapFn
    from kata.kernels.mesh.seam import SeamMesh
    from kata.kernels.mesh.seam_curve import Stencil
    from kata.kernels.mesh.seam_sync import RingBand


@dataclass(frozen=True, slots=True)
class SeamStitchOptions:
    """Options controlling whole-character seam stitching between `host` and `part`."""

    remap_skin_joints: SkinRemapFn
    explicit_loops: tuple[Callable[[], list[int]] | None, Callable[[], list[int]] | None] = (None, None)
    align: str = "similarity"
    mode: str = "weld"
    balance: float = 0.0
    normal_mode: str = "average"
    skin_mode: str = "blend"
    transition_rings: int = 2
    sync_uv_orientation: bool = True
    check_subd: bool = False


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
        rule=sm.rule,
    )


def _select_and_orient_loops(
    host: SeamMesh,
    part: SeamMesh,
    opts: SeamStitchOptions,
) -> tuple[SeamTopology, SeamTopology, list[int], list[int], list[list[int]]]:
    topo_h = build_seam_topology(host)
    topo_p = build_seam_topology(part)
    resolve_h, resolve_p = opts.explicit_loops
    open_h = mesh_topology.polygon_boundary_loops(topo_h.faces) if resolve_h is None else []
    open_p = mesh_topology.polygon_boundary_loops(topo_p.faces) if resolve_p is None else []
    if resolve_h is None and not open_h:
        message = "host mesh has no open boundary loop"
        raise ValueError(message)
    if resolve_p is None and not open_p:
        message = "part mesh has no open boundary loop"
        raise ValueError(message)
    cands_h = [topo_h.canonical_loop(resolve_h(), "host_loop")] if resolve_h is not None else open_h
    cands_p = [topo_p.canonical_loop(resolve_p(), "part_loop")] if resolve_p is not None else open_p
    loop_h, raw_p = mesh_seam.closest_loop_pair(host.point["position"], cands_h, part.point["position"], cands_p)
    _check_loop_counts(len(loop_h), len(raw_p), mode=opts.mode, check_subd=opts.check_subd)
    loop_h, loop_p = mesh_topology.oriented_rims(
        (host, topo_h.faces, loop_h), (part, topo_p.faces, raw_p), fit=opts.align != "none"
    )
    return topo_h, topo_p, loop_h, loop_p, open_h


def _check_loop_counts(n_h: int, n_p: int, *, mode: str, check_subd: bool) -> None:
    if n_h == n_p:
        return
    big, small = max(n_h, n_p), min(n_h, n_p)
    is_pow2_parity = big % small == 0 and (big // small).bit_count() == 1
    if mode == "combine":
        message = (
            f"stitch requires equal boundary loop counts, got host={n_h} vs part={n_p}. "
            "Match counts with topology.resample or use topology.bridge_loops"
        )
        raise ValueError(message)
    if mode == "weld":
        hint = "use mode='keep_split' with check_subd=True for 2^k subdivision parity, " if is_pow2_parity else ""
        message = (
            f"mode='weld' requires equal boundary loop counts, got host={n_h} vs part={n_p}; "
            f"{hint}connect unequal loops with topology.bridge_loops or match counts with topology.resample"
        )
        raise ValueError(message)
    if check_subd and is_pow2_parity:
        return
    subd_hint = "pass check_subd=True for 2^k subdivision parity, or " if is_pow2_parity else ""
    message = (
        f"boundary loop vertex count mismatch: host={n_h} vs part={n_p}; "
        f"{subd_hint}connect unequal loops with topology.bridge_loops or match counts with topology.resample"
    )
    raise ValueError(message)


def _spread(
    mesh: SeamMesh,
    band: RingBand,
    target: NDArray[np.float64],
    topo: SeamTopology,
) -> NDArray[np.float64]:
    """Carry rim displacements along the polygon edges with a cosine falloff."""
    original = np.asarray(mesh.point["position"], dtype=np.float64)
    moved = original.copy()
    moved[band.seam_rows] = target
    deltas = {row: moved[row] - original[row] for row in band.seam_rows}
    for r, ring in enumerate(band.rings[1:], 1):
        weight = mesh_seam_sync.ring_falloff(r, band.transition_rings)
        for v in ring:
            deltas[v] = np.mean([deltas[n] for n in band.prev_neighbors[v]], axis=0)
            moved[v] += weight * deltas[v]
    if topo.has_seams:
        moved = original + (moved - original)[topo.first]
    return moved


def _position_changes(
    mesh: SeamMesh,
    band: RingBand,
    moved: NDArray[np.float64],
    topo: SeamTopology,
    hint: str = "Adjust balance or transition_rings, or reshape the rim",
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    pos = moved.astype(np.float32)
    _check_blend(mesh, pos, band.seam_rows, topo, hint)
    updates = {"position": pos}
    for name, column in mesh.point.items():
        if name != "position" and mesh.rule("point", name).get("space") == "position":
            updates[name] = (column + (moved - mesh.point["position"])).astype(np.float32)
    return pos.astype(np.float64), updates


def _rim_component(faces: Sequence[Sequence[int]], rows: Sequence[int]) -> NDArray[np.bool_]:
    edges, owners = mesh_topology.face_edge_adjacency(faces)
    u, v = rows[:2]
    seed = owners[(u, v) if u < v else (v, u)]
    return mesh_topology.flood_fill_faces(len(faces), seed, edges, owners, set())


def _check_blend(
    mesh: SeamMesh,
    positions: NDArray[np.float32],
    rows: Sequence[int],
    topo: SeamTopology,
    hint: str,
) -> None:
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
    introduced = mesh_queries.diff_face_pairs(pairs(before), after)["crossing"]["introduced"]
    if not introduced:
        return
    component = _rim_component(topo.faces, rows)
    for a, b in introduced:
        if component[a] and component[b]:
            ids = mesh.face["id"]
            message = f"seam blending introduces self-crossing faces {ids[a]} and {ids[b]}. {hint}"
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


def _weld_synced_pair(  # noqa: PLR0913
    host: SeamMesh,
    part: SeamMesh,
    rows_h: Sequence[int],
    rows_p: Sequence[int],
    *,
    raw_pairs: Sequence[tuple[int, int]],
    opts: SeamStitchOptions,
) -> tuple[dict[str, Any], int, list[list[int]], list[str]]:
    """Weld synced `host` and `part` along matched rim pairs preserving host IDs."""
    counts = [len(mesh.point["position"]) for mesh in (host, part)]
    weld_res = mesh_weld.weld_loops(counts, [(rows_h, rows_p)], raw_pairs=[raw_pairs])
    tables, warnings = mesh_assemble.combine_pair(("host", "part"), [host, part], weld_res, opts.remap_skin_joints)
    faces = mesh_topology.polygon_faces(tables["corner"], tables["face"])
    _, topo_warnings = mesh_weld.audit_combined_topology(faces, validate=True, positions=tables["point"]["position"])
    removed = np.flatnonzero(~weld_res.kept)
    welded_rows = np.column_stack((removed, weld_res.remap[removed])).tolist() if len(removed) else []
    return tables, len(removed), welded_rows, [*warnings, *topo_warnings]


def _sync_parity_attributes(  # noqa: PLR0913
    meshes: tuple[SeamMesh, SeamMesh],
    topos: tuple[SeamTopology, SeamTopology],
    bands: tuple[RingBand, RingBand],
    stencils: Sequence[Stencil],
    opts: SeamStitchOptions,
    *,
    host_is_coarse: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], float, float, bool, list[str]]:
    coarse, fine = meshes
    topo_c, topo_f = topos
    band_c, band_f = bands
    ratio = len(band_f.seam_rows) // len(band_c.seam_rows)
    samples = mesh_seam_sync.RingBand([band_f.seam_rows[::ratio]], {}, 0)
    pos_c, pos_f = (np.asarray(mesh.point["position"], dtype=np.float64) for mesh in meshes)
    # Resolve donor choices at the shared samples before interpolating any remaining fine rows.
    coarse_side, fine_side = ("host", "part") if host_is_coarse else ("part", "host")
    ordered = (coarse, fine) if host_is_coarse else (fine, coarse)
    ordered_topos = (topo_c, topo_f) if host_is_coarse else (topo_f, topo_c)
    shared = (band_c, samples) if host_is_coarse else (samples, band_c)
    first, second, before, after = seam_stitch_sync.sync_normals_1to1(
        *ordered,
        (pos_c, pos_f) if host_is_coarse else (pos_f, pos_c),
        shared,
        opts.normal_mode,
        topos=ordered_topos,
    )
    changes_c = first if host_is_coarse else second
    skin_h, skin_p, synced, warnings = seam_stitch_sync.sync_skin_1to1(
        *ordered, shared, opts.skin_mode, topos=ordered_topos
    )
    if opts.skin_mode != coarse_side:
        merge_change_dicts(changes_c, skin_h if host_is_coarse else skin_p)

    changes_f: dict[str, dict[str, Any]] = {}
    source = _with_changes(coarse, changes_c)
    if opts.normal_mode != fine_side:
        changes_f, _, after = seam_stitch_sync.sync_normals_stenciled(
            source, fine, (pos_c, pos_f), stencils, band_f, topos=(topo_c, topo_f)
        )
    if synced and opts.skin_mode != fine_side:
        corr = list(zip(band_f.seam_rows, stencils, strict=True))
        sk_pt, sk_wh, _ = mesh_seam_sync.sync_skin_tables(source, fine, corr, band_f, topo_t=topo_f)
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


def _align_parity_pair(  # noqa: PLR0913
    host: SeamMesh,
    part: SeamMesh,
    topos: tuple[SeamTopology, SeamTopology],
    loop_h: list[int],
    loop_p: list[int],
    *,
    align: str,
) -> tuple[list[int], list[int], NDArray[np.float64], float, float, list[Stencil], NDArray[np.float64]]:
    topo_h, topo_p = topos
    pos_h0 = np.asarray(host.point["position"], dtype=np.float64)
    pos_p0 = np.asarray(part.point["position"], dtype=np.float64)
    if len(loop_h) < len(loop_p):
        ratio = len(loop_p) // len(loop_h)
        sharp_c = mesh_seam_curve.boundary_sharpness(host.point, host.edge, loop_h, topo=topo_h)
        stencils = mesh_seam_curve.limit_stencils(loop_h, sharp_c, np.arange(len(loop_p)) / ratio)
        curve_h = mesh_seam_curve.eval_stencils(pos_h0, stencils)
        shift, mat, scale = seam_stitch_align.fit_loop_alignment(curve_h, pos_p0[loop_p], align=align)
        matched_p = loop_p[shift:] + loop_p[:shift]
        gap_before = float(np.linalg.norm(pos_p0[matched_p] - curve_h, axis=1).max())
        return loop_h, matched_p, mat, scale, gap_before, stencils, sharp_c
    ratio = len(loop_h) // len(loop_p)
    sharp_c = mesh_seam_curve.boundary_sharpness(part.point, part.edge, loop_p, topo=topo_p)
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
    topos: tuple[SeamTopology, SeamTopology],
    loops_pair: tuple[list[int], list[int]],
    opts: SeamStitchOptions,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    """Stitch `2^k` subdivision-parity loops in `keep_split` mode against the coarse Catmull-Clark limit curve."""
    topo_h, topo_p = topos
    loop_h, matched_p, mat, scale, gap_before, stencils, sharp_c = _align_parity_pair(
        host, part, topos, loops_pair[0], loops_pair[1], align=opts.align
    )
    host_is_coarse = len(loop_h) < len(matched_p)

    host_changes: dict[str, dict[str, Any]] = {}
    part_changes = seam_stitch_align.transform_changes(part, mat)
    part_x = _with_changes(part, part_changes)

    band_h = mesh_seam_sync.bfs_transition_rings(topo_h.faces, loop_h, opts.transition_rings)
    band_p = mesh_seam_sync.bfs_transition_rings(topo_p.faces, matched_p, opts.transition_rings)
    coarse_mesh, fine_mesh = (host, part_x) if host_is_coarse else (part_x, host)
    coarse_topo, fine_topo = (topo_h, topo_p) if host_is_coarse else (topo_p, topo_h)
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
        new_pos_c, c_pos_up = _position_changes(
            coarse_mesh, coarse_band, _spread(coarse_mesh, coarse_band, target_c, coarse_topo), coarse_topo
        )
        merge_change_dicts(coarse_changes, {"point": c_pos_up})
    if move_coarse < 1.0:
        target_f = curve_c + move_coarse * delta
        new_pos_f, f_pos_up = _position_changes(
            fine_mesh, fine_band, _spread(fine_mesh, fine_band, target_f, fine_topo), fine_topo
        )
        merge_change_dicts(fine_changes, {"point": f_pos_up})
        cs_up, _ = mesh_seam_sync.sync_corner_sharpness(sharp_c, fine_mesh, fine_band.seam_rows, topo=fine_topo)
        merge_change_dicts(fine_changes, {"point": cs_up})
    fitted = mesh_seam_curve.eval_stencils(new_pos_c, stencils)
    gap_after = float(np.linalg.norm(new_pos_f[fine_band.seam_rows] - fitted, axis=1).max())

    c_up, f_up, ang_before, ang_after, skin_synced, warnings = _sync_parity_attributes(
        (_with_changes(coarse_mesh, coarse_changes), _with_changes(fine_mesh, fine_changes)),
        (coarse_topo, fine_topo),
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
        topos=(topo_h, topo_p),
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
    part: SeamMesh,
    bands: tuple[RingBand, RingBand],
    topos: tuple[SeamTopology, SeamTopology],
    opts: SeamStitchOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any], dict[str, Any], dict[str, Any]]:
    band_h, band_p = bands
    topo_h, topo_p = topos
    pos_h = np.asarray(host.point["position"], dtype=np.float64)
    pos_p = np.asarray(part.point["position"], dtype=np.float64)
    target = (1 - opts.balance) * pos_h[band_h.seam_rows] + opts.balance * pos_p[band_p.seam_rows]
    h_up: dict[str, Any] = {}
    p_up: dict[str, Any] = {}
    if opts.mode == "combine":
        gap = float(np.linalg.norm(pos_h[band_h.seam_rows] - pos_p[band_p.seam_rows], axis=1).max())
        hint = f"The rims were {gap * 1000:.1f} mm apart. Move the part onto its opening or reshape the rim"
        fitted = (
            seam_profile.fit(pos_h, topo_h.faces, band_h, target),
            seam_profile.fit(pos_p, topo_p.faces, band_p, target),
        )
        new_h, new_p, profile = seam_profile.smooth(fitted, bands, gap)
        if topo_h.has_seams:
            new_h = pos_h + (new_h - pos_h)[topo_h.first]
        if topo_p.has_seams:
            new_p = pos_p + (new_p - pos_p)[topo_p.first]
        profile["_host_band"] = np.asarray(topo_h.expand_rows(np.concatenate(band_h.rings)), dtype=np.intp)
        profile["moved_m"] = [
            float(np.linalg.norm(new - old, axis=1).max()) for new, old in ((new_h, pos_h), (new_p, pos_p))
        ]
        pos_h, h_up["point"] = _position_changes(host, band_h, new_h, topo_h, hint)
        pos_p, p_up["point"] = _position_changes(part, band_p, new_p, topo_p, hint)
        return pos_h, pos_p, h_up, p_up, profile

    if opts.balance > 0:
        pos_h, h_up["point"] = _position_changes(host, band_h, _spread(host, band_h, target, topo_h), topo_h)
    if opts.balance < 1:
        pos_p, p_up["point"] = _position_changes(part, band_p, _spread(part, band_p, target, topo_p), topo_p)
    return pos_h, pos_p, h_up, p_up, {}


def stitch_seam_tables(
    host: SeamMesh,
    part: SeamMesh,
    opts: SeamStitchOptions,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Align, blend, unify normals/skin/UVs, and optionally weld `part` onto `host` along a boundary loop."""
    topo_h, topo_p, loop_h, loop_p, open_h = _select_and_orient_loops(host, part, opts)
    if len(loop_h) != len(loop_p):
        return _stitch_parity_split(host, part, (topo_h, topo_p), (loop_h, loop_p), opts)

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

    notes: list[str] = []
    if opts.mode == "combine":
        notes = seam_profile.check_gap(gap_before, pos_h0[loop_h])
        band_h = seam_profile.band(topo_h.faces, loop_h, open_h)
        band_p = seam_profile.band(topo_p.faces, matched_p)
    else:
        band_h = mesh_seam_sync.bfs_transition_rings(topo_h.faces, loop_h, opts.transition_rings)
        band_p = mesh_seam_sync.bfs_transition_rings(topo_p.faces, matched_p, opts.transition_rings)
    new_pos_h, new_pos_p, h_pos_up, p_pos_up, profile = _blend_1to1_positions(
        host, part_cur, (band_h, band_p), (topo_h, topo_p), opts
    )
    merge_change_dicts(host_changes, h_pos_up)
    merge_change_dicts(part_changes, p_pos_up)
    host_cur, part_cur = _with_changes(host, host_changes), _with_changes(part, part_changes)
    gap_after = float(np.linalg.norm(new_pos_h[loop_h] - new_pos_p[matched_p], axis=1).max())

    _check_placement(host_cur, part_cur, (topo_h.faces, topo_p.faces), (loop_h, matched_p))

    h_norm_up, p_norm_up, ang_before, ang_after = seam_stitch_sync.sync_normals_1to1(
        host_cur, part_cur, (new_pos_h, new_pos_p), (band_h, band_p), opts.normal_mode, topos=(topo_h, topo_p)
    )
    merge_change_dicts(host_changes, h_norm_up)
    merge_change_dicts(part_changes, p_norm_up)
    host_cur, part_cur = _with_changes(host, host_changes), _with_changes(part, part_changes)

    h_skin_up, p_skin_up, skin_synced, warnings = seam_stitch_sync.sync_skin_1to1(
        host_cur, part_cur, (band_h, band_p), opts.skin_mode, topos=(topo_h, topo_p)
    )
    warnings = [*notes, *warnings]
    merge_change_dicts(host_changes, h_skin_up)
    merge_change_dicts(part_changes, p_skin_up)
    host_cur, part_cur = _with_changes(host, host_changes), _with_changes(part, part_changes)

    uv_up, uv_info, uv_warns = seam_stitch_align.align_seam_uv_orientation(
        host_cur,
        loop_h,
        part_cur,
        matched_p,
        sync_uv_orientation=opts.sync_uv_orientation,
        topos=(topo_h, topo_p),
    )
    if uv_up:
        merge_change_dicts(part_changes, {"corner": uv_up})
        part_cur = _with_changes(part, part_changes)
    warnings.extend(uv_warns)

    raw_pairs = matched_rim_endpoint_pairs((topo_h, host_cur.corner, loop_h), (topo_p, part_cur.corner, matched_p))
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
        "_seam_pairs": raw_pairs,
    }
    if opts.mode != "weld":
        return {"changes_host": host_changes, "changes_part": part_changes}, report | profile

    welded_tables, welded_pts, welded_rows, weld_warns = _weld_synced_pair(
        host_cur, part_cur, loop_h, matched_p, raw_pairs=raw_pairs, opts=opts
    )
    report["welded_points"] = welded_pts
    report["warnings"] = [*warnings, *weld_warns]
    return {
        "welded_tables": welded_tables,
        "welded_rows": welded_rows,
        "changes_host": host_changes,
        "changes_part": part_changes,
    }, report
