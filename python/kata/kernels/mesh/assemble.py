"""Pure-array multi-part polygon mesh assembly orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals
from kata.kernels.mesh import combine as mesh_combine
from kata.kernels.mesh import part_ids
from kata.kernels.mesh import topology as mesh_topology
from kata.kernels.mesh import weld as mesh_weld
from kata.kernels.mesh.seam_topology import build_seam_topology

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.combine import SkinRemapFn
    from kata.kernels.mesh.seam import SeamMesh
    from kata.kernels.mesh.weld import NamedSubdEvaluator


@dataclass(frozen=True, slots=True)
class AssembleOptions:
    """Options controlling multi-part seam welding, tagging, and validation."""

    tol: float | None
    validate_seams: bool
    tag_parts: bool
    subd_evaluator: NamedSubdEvaluator | None
    fits: list[dict[str, Any]] | None = None


def combine_pair(
    names: tuple[str, str],
    tables: list[mesh_topology.MeshTables],
    weld: mesh_weld.WeldResult,
    remap_skin_joints: SkinRemapFn,
) -> tuple[dict[str, Any], list[str]]:
    """Combine two sides of a seam or bridge without renaming the first mesh's stable IDs."""

    def synthesize_normals(idx: int) -> NDArray[np.float32]:
        mesh = tables[idx]
        return normals.unit_vertex_normals(mesh.point["position"], mesh.corner["point"], mesh.face["size"]).astype(
            np.float32
        )

    ctx = mesh_combine.CombineContext(list(names), tables, [], remap_skin_joints, synthesize_normals)
    point_ids = np.concatenate([mesh.point["id"] for mesh in tables])
    face_ids = [mesh.face.get("id", np.empty(0, dtype=np.uint64)) for mesh in tables]
    offsets = [0, len(tables[0].point["position"])]
    discrete = mesh_combine.compute_discrete_id_offsets(tables)
    point, differing, joints, _ = mesh_combine.combine_points(ctx, point_ids, weld, discrete_offsets=discrete)
    corner = mesh_combine.combine_corners(ctx, offsets, weld.remap)
    face, materials, _, remaps = mesh_combine.combine_faces(ctx, face_ids, tag_parts=False, discrete_offsets=discrete)
    edge = mesh_combine.combine_edges(ctx, offsets, weld.remap, differing, tag_parts=False)
    whole = mesh_combine.combine_whole(ctx, remaps, (joints, materials))
    return {"point": point, "corner": corner, "face": face, "edge": edge, "whole": whole}, ctx.warnings


def _profile(
    report: dict[str, Any], fit: dict[str, Any], part: mesh_weld.PartSlice, ids: NDArray[np.uint64], warnings: list[str]
) -> None:
    def locate(turn: dict[str, Any]) -> dict[str, Any]:
        start = part.pt_offset if turn["ring"] > 0 else 0
        return {"ring": turn["ring"], "point_id": int(ids[start + turn["row"]]), "turn_deg": turn["turn_deg"]}

    report["gap_before_m"] = fit["max_gap_before_align_m"]
    report["moved_m"] = dict(zip(report["parts"], fit["moved_m"], strict=True))
    for key in ("max_turn_before", "max_turn"):
        report[key] = locate(fit[key]) if fit[key] else None
    peak = report["max_turn"]
    report["sharp_turns"] = [locate(turn) for turn in fit["sharp_turns"]]
    if peak and report["sharp_turns"]:
        warnings.append(
            f"seam {part.name}: sharp turn of {peak['turn_deg']:.1f} deg "
            f"at point {peak['point_id']}, ring {peak['ring']}. See sharp_turns"
        )


def _number_parts(
    whole: dict[str, Any], slices: Sequence[mesh_weld.PartSlice], fits: list[dict[str, Any]] | None
) -> None:
    records = dict(whole.get("part_ids", {}))
    for i, part in enumerate(slices):
        if len(part.mesh.face.get("size", ())):
            records[part.name] = part_ids.numbering(part.mesh)
            records[part.name]["tags"] = part.mesh.whole.get("part_tags", ())
            records[part.name]["regions"] = sorted(
                name for name in part.mesh.edge.keys() | part.mesh.face.keys() if name.startswith("region/")
            )
            if fits and i:
                records[part.name]["renamed"] = fits[i - 1]["renamed"]
    whole["part_ids"] = records


def _weld(slices: Sequence[mesh_weld.PartSlice], options: AssembleOptions, warnings: list[str]) -> mesh_weld.WeldResult:
    if options.fits is None:
        return mesh_weld.weld_parts(slices, options.tol, warnings)
    for side, fit in zip(slices[1:], options.fits, strict=True):
        warnings.extend(f"seam {side.name}: {note}" for note in fit["warnings"])
    return mesh_weld.weld_loops(
        [len(s.positions_f64) for s in slices],
        [fit["_seam_rows"] for fit in options.fits],
        raw_pairs=[fit["_seam_pairs"] for fit in options.fits],
    )


def assemble_combined(
    ctx: mesh_combine.CombineContext,
    seam_meshes: Sequence[SeamMesh],
    options: AssembleOptions,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Weld, unify attributes, audit seams/topology, and return `(geometry_tables, report)`."""
    slices: list[mesh_weld.PartSlice] = []
    running = 0
    for name, sm in zip(ctx.names, seam_meshes, strict=True):
        topo = build_seam_topology(sm)
        edges, verts = mesh_topology.part_boundary(topo.faces)
        slices.append(
            mesh_weld.PartSlice(
                name,
                sm,
                np.asarray(sm.point["position"], dtype=np.float64),
                edges,
                verts,
                running,
                topo=topo,
            )
        )
        running += len(sm.point["position"])

    weld_res = _weld(slices, options, ctx.warnings)
    derived_pt_ids = np.concatenate(
        [mesh_topology.derive_part_ids(mesh_topology.ID_KIND_POINT, s.name, s.mesh.point["id"]) for s in slices],
        axis=0,
    )
    derived_face_ids = [
        mesh_topology.derive_part_ids(
            mesh_topology.ID_KIND_FACE,
            s.name,
            s.mesh.face.get("id", np.empty(0, dtype=np.uint64)),
        )
        for s in slices
    ]
    if options.fits is not None:
        host = slices[0].mesh
        derived_pt_ids[: len(host.point["id"])] = host.point["id"]
        derived_face_ids[0] = host.face["id"]
    pt_offsets = [s.pt_offset for s in slices]

    discrete_offsets = mesh_combine.compute_discrete_id_offsets(ctx.tables)
    point, differing, unified_joints, joint_remap = mesh_combine.combine_points(
        ctx, derived_pt_ids, weld_res, discrete_offsets=discrete_offsets
    )
    corner = mesh_combine.combine_corners(ctx, pt_offsets, weld_res.remap)
    face, unified_mats, mat_remap, face_id_remaps = mesh_combine.combine_faces(
        ctx, derived_face_ids, tag_parts=options.tag_parts, discrete_offsets=discrete_offsets
    )
    edge = mesh_combine.combine_edges(ctx, pt_offsets, weld_res.remap, differing, tag_parts=options.tag_parts)
    whole = mesh_combine.combine_whole(ctx, face_id_remaps, (unified_joints, unified_mats), tag_parts=options.tag_parts)

    if options.tag_parts and weld_res.accepted_pairs:
        _number_parts(whole, slices, options.fits)

    seams: list[dict[str, Any]] | None = None
    if options.validate_seams and options.tol is not None:
        seams = []
        for (pa, pb), matches in weld_res.accepted_pairs.items():
            seam_rep, seam_warns = mesh_weld.validate_combine_pair(
                slices[pa], slices[pb], matches, options.tol, subd_evaluator=options.subd_evaluator
            )
            if options.fits is not None:
                _profile(seam_rep, options.fits[pb - 1], slices[pb], point["id"][weld_res.remap], seam_warns)
            seams.append(seam_rep)
            ctx.warnings.extend(seam_warns)

    elif weld_res.accepted_pairs:
        ctx.warnings.append(f"{len(weld_res.accepted_pairs)} welded seam(s) not checked: validate_seams is off")

    degenerate_faces, topo_warnings = mesh_weld.audit_combined_topology(
        mesh_topology.polygon_faces(corner, face),
        validate=options.validate_seams,
        positions=point["position"],
    )
    ctx.warnings.extend(topo_warnings)

    unmatched_boundary = {
        s.name: len(s.boundary_verts - mverts) for s, mverts in zip(slices, weld_res.matched_verts, strict=True)
    }
    n_total_pts = len(weld_res.first)
    n_kept_pts = int(weld_res.kept.sum())
    tables = {"point": point, "corner": corner, "face": face, "edge": edge, "whole": whole}
    report = {
        "parts": ctx.names,
        "vertices": [n_total_pts, n_kept_pts],
        "faces": len(face["size"]),
        "welded_points": n_total_pts - n_kept_pts,
        "max_weld_gap_m": weld_res.max_gap,
        "unmatched_boundary": unmatched_boundary,
        "seams": seams,
        "differing": differing,
        "degenerate_faces": degenerate_faces,
        "material_remap": mat_remap,
        "joint_remap": joint_remap,
        "warnings": ctx.warnings,
    }
    if n_total_pts != n_kept_pts:
        removed = np.flatnonzero(~weld_res.kept)
        report["welded_rows"] = np.column_stack((removed, weld_res.remap[removed])).tolist()
    return tables, report
