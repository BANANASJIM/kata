"""OpenUSD stage reader (`read_stage`): converts USD/USDA/USDC/USDZ into plain NumPy/dict scene data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.usd._pxr import PxrModules, load_pxr
from kata.kernels.usd.read_geometry import (
    MeshTopo,
    filter_valid_faces,
    flip_corner_perm,
    read_basis_curves,
    read_corner_sharpness,
    read_creases,
    read_mesh_primvars,
    read_seams,
)
from kata.kernels.usd.read_materials import TextureCollector, read_material
from kata.kernels.usd.read_skel import mat4d_to_col, read_morphs, read_skeleton, read_skin

if TYPE_CHECKING:
    from numpy.typing import NDArray

_VEC3_LEN = 3
_UNIT_TOL = 1e-9
_Z_TO_Y_ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
_SUPPORTED_TYPES = frozenset(
    {
        "",
        "Xform",
        "Scope",
        "Mesh",
        "BasisCurves",
        "GeomSubset",
        "SkelRoot",
        "Skeleton",
        "BlendShape",
        "Material",
        "Shader",
        "NodeGraph",
    }
)


@dataclass(frozen=True, slots=True)
class _StageContext:
    pxr: PxrModules
    stage: Any
    xform_cache: Any
    axis_rot: NDArray[np.float64]
    meters_per_unit: float
    skel_prim: Any | None
    skel_world_col: NDArray[np.float64]
    skel_joint_tokens: dict[str, int]
    skel_joint_names: list[str]
    mat_path_to_name: dict[str, str]
    report: dict[str, list[str]]


def _stage_axes_and_units(
    pxr: PxrModules, stage: Any, report: dict[str, list[str]]
) -> tuple[NDArray[np.float64], float]:
    up_axis = pxr.usd_geom.GetStageUpAxis(stage)
    if up_axis == pxr.usd_geom.Tokens.z:
        axis_rot = _Z_TO_Y_ROT.copy()
        report["defaults"].append("USD: converted stage upAxis from Z to Y")
    elif up_axis == pxr.usd_geom.Tokens.y:
        axis_rot = np.eye(3, dtype=np.float64)
    else:
        axis_rot = np.eye(3, dtype=np.float64)
        report["warnings"].append(f"USD: unexpected stage upAxis {up_axis!r}; kept raw axes")

    meters_per_unit = float(pxr.usd_geom.GetStageMetersPerUnit(stage))
    if not stage.HasAuthoredMetadata("metersPerUnit"):
        report["defaults"].append(
            f"USD: stage has no authored metersPerUnit; applied USD default {meters_per_unit:g} m/unit"
        )
    elif abs(meters_per_unit - 1.0) > _UNIT_TOL:
        report["defaults"].append(f"USD: scaled stage units by metersPerUnit={meters_per_unit:g} to meters")
    return axis_rot, meters_per_unit


def _read_mesh_world_transform(
    ctx: _StageContext, prim: Any, binding: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    has_skin = bool(
        ctx.skel_prim is not None
        and binding
        and binding.GetJointIndicesAttr().HasAuthoredValue()
        and binding.GetJointWeightsAttr().HasAuthoredValue()
    )
    if has_skin:
        gbt_attr = binding.GetGeomBindTransformAttr()
        gbt_col = mat4d_to_col(gbt_attr.Get()) if gbt_attr and gbt_attr.HasAuthoredValue() else np.eye(4)
        prim_col = ctx.skel_world_col @ gbt_col
    else:
        prim_col = mat4d_to_col(ctx.xform_cache.GetLocalToWorldTransform(prim))

    m_world = np.eye(4, dtype=np.float64)
    m_world[:3, :3] = ctx.meters_per_unit * (ctx.axis_rot @ prim_col[:3, :3])
    m_world[:3, 3] = ctx.meters_per_unit * (ctx.axis_rot @ prim_col[:3, 3])
    det_neg = float(np.linalg.det(m_world[:3, :3])) < 0.0
    try:
        normal_mat = np.linalg.inv(m_world[:3, :3]).T
    except np.linalg.LinAlgError:
        normal_mat = ctx.axis_rot
    return m_world, normal_mat, det_neg


def _map_subset_indices(raw_indices: Any, n_faces: int, old_to_new: dict[int, int] | None) -> NDArray[np.intp]:
    arr = np.asarray(raw_indices, dtype=np.int64)
    if old_to_new is None:
        return arr[(arr >= 0) & (arr < n_faces)].astype(np.intp)
    return np.asarray([old_to_new[int(i)] for i in arr if int(i) in old_to_new], dtype=np.intp)


def _read_region_subsets(
    ctx: _StageContext, mesh: Any, topo: MeshTopo, old_to_new: dict[int, int] | None
) -> dict[str, NDArray[np.bool_]]:
    pxr = ctx.pxr
    regions: dict[str, NDArray[np.bool_]] = {}
    for subset in pxr.usd_geom.Subset.GetGeomSubsets(mesh, pxr.usd_geom.Tokens.face, "kataRegion"):
        prim = subset.GetPrim()
        name_attr = prim.GetAttribute("kata:regionName")
        reg_name = str(name_attr.Get()) if name_attr and name_attr.HasAuthoredValue() else str(prim.GetName())
        raw_idx = subset.GetIndicesAttr().Get()
        mask = np.zeros(topo.n_faces, dtype=bool)
        if raw_idx is not None and len(raw_idx) > 0:
            mask[_map_subset_indices(raw_idx, topo.n_faces, old_to_new)] = True
        regions[reg_name] = mask
    return regions


def _bound_material_name(ctx: _StageContext, prim: Any) -> str | None:
    bound_mat, _ = ctx.pxr.usd_shade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not bound_mat or not bound_mat.GetPrim().IsValid():
        return None
    return ctx.mat_path_to_name.get(str(bound_mat.GetPrim().GetPath()))


def _read_material_subsets(
    ctx: _StageContext, mesh: Any, topo: MeshTopo, old_to_new: dict[int, int] | None
) -> tuple[list[str], NDArray[np.uint16] | None]:
    pxr = ctx.pxr
    mat_subsets = pxr.usd_geom.Subset.GetGeomSubsets(mesh, pxr.usd_geom.Tokens.face, "materialBind")
    mat_names: list[str] = []
    mat_to_idx: dict[str, int] = {}
    assigned = np.full(topo.n_faces, -1, dtype=np.int32)
    for subset in mat_subsets:
        mat_name = _bound_material_name(ctx, subset.GetPrim())
        if mat_name is None:
            continue
        if mat_name not in mat_to_idx:
            mat_to_idx[mat_name] = len(mat_names)
            mat_names.append(mat_name)
        raw_idx = subset.GetIndicesAttr().Get()
        if raw_idx is not None and len(raw_idx) > 0:
            assigned[_map_subset_indices(raw_idx, topo.n_faces, old_to_new)] = mat_to_idx[mat_name]
    # Faces outside every subset take the material of the whole mesh. "" marks none.
    mesh_mat = _bound_material_name(ctx, mesh.GetPrim())
    if not mat_names:
        return ([], None) if mesh_mat is None else ([mesh_mat], np.zeros(topo.n_faces, dtype=np.uint16))
    loose = assigned < 0
    if loose.any():
        rest = mesh_mat or ""
        if rest not in mat_to_idx:
            mat_to_idx[rest] = len(mat_names)
            mat_names.append(rest)
        assigned[loose] = mat_to_idx[rest]
    return mat_names, assigned.astype(np.uint16)


def _read_mesh(ctx: _StageContext, prim: Any, part_name: str) -> dict[str, Any] | None:
    pxr = ctx.pxr
    mesh = pxr.usd_geom.Mesh(prim)
    subject = f"part/{part_name}"
    raw_points = mesh.GetPointsAttr().Get()
    raw_counts = mesh.GetFaceVertexCountsAttr().Get()
    raw_indices = mesh.GetFaceVertexIndicesAttr().Get()
    if raw_points is None or raw_counts is None or raw_indices is None:
        ctx.report["losses"].append(f"{subject}: missing points or face topology; skipped")
        return None

    points_raw = np.asarray(raw_points, dtype=np.float64).reshape(-1, _VEC3_LEN)
    counts_i64 = np.asarray(raw_counts, dtype=np.int64).reshape(-1)
    indices_i64 = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
    filtered = filter_valid_faces(counts_i64, indices_i64, len(points_raw), subject, ctx.report)
    if filtered is None:
        return None
    face_counts, face_indices, face_keep, corner_keep = filtered

    binding = pxr.usd_skel.BindingAPI(prim) if prim.HasAPI(pxr.usd_skel.BindingAPI) else None
    m_world, normal_mat, det_neg = _read_mesh_world_transform(ctx, prim, binding)
    points = (points_raw @ m_world[:3, :3].T + m_world[:3, 3]).astype(np.float32)

    flip_winding = bool(mesh.GetOrientationAttr().Get() == pxr.usd_geom.Tokens.leftHanded) ^ det_neg
    corner_perm = flip_corner_perm(face_counts) if flip_winding else None
    if flip_winding:
        face_indices = face_indices[corner_perm]
        ctx.report["warnings"].append(f"{subject}: flipped polygon winding to maintain right-handed outward normals")

    topo = MeshTopo(
        len(points_raw),
        len(face_counts),
        len(counts_i64),
        len(indices_i64),
        face_counts,
        face_indices,
        face_keep,
        corner_keep,
        corner_perm,
    )
    primvar_cols = read_mesh_primvars(
        pxr, mesh, topo, xform=(m_world, normal_mat, det_neg), subject=subject, report=ctx.report
    )
    crease_edges, crease_sharp = read_creases(mesh, topo.n_points, subject, ctx.report)
    seam_edges = read_seams(mesh, topo.n_points, subject, ctx.report)
    corner_sharp = read_corner_sharpness(mesh, topo.n_points)
    old_to_new = {int(old): new for new, old in enumerate(face_keep)} if face_keep is not None else None
    regions = _read_region_subsets(ctx, mesh, topo, old_to_new)
    mat_names, face_materials = _read_material_subsets(ctx, mesh, topo, old_to_new)
    skin_joints, skin_weights = (
        read_skin(
            binding,
            ctx.skel_prim,
            topo.n_points,
            skel_joint_tokens=ctx.skel_joint_tokens,
            skel_joint_names=ctx.skel_joint_names,
            subject=subject,
            report=ctx.report,
        )
        if binding is not None
        else (None, None)
    )
    morphs = (
        read_morphs(
            pxr,
            ctx.stage,
            binding,
            n_points=topo.n_points,
            linear_world=m_world[:3, :3],
            subject=subject,
            report=ctx.report,
        )
        if binding is not None
        else {}
    )

    if mesh.GetPointsAttr().GetNumTimeSamples() > 1:
        ctx.report["losses"].append(f"{subject}: dropped point animation time samples (kept default/first sample)")

    deliver_attr = prim.GetAttribute("kata:deliver")
    deliver = bool(deliver_attr.Get()) if deliver_attr and deliver_attr.HasAuthoredValue() else None

    return {
        "points": points,
        "face_counts": face_counts,
        "face_indices": face_indices,
        **primvar_cols,
        "crease_edges": crease_edges,
        "crease_sharpness": crease_sharp,
        "seam_edges": seam_edges,
        "corner_sharpness": corner_sharp,
        "material_names": mat_names,
        "face_materials": face_materials,
        "regions": regions,
        "skin_joints": skin_joints,
        "skin_weights": skin_weights,
        "morphs": morphs,
        "joints": ctx.skel_joint_names if skin_joints is not None else None,
        "deliver": deliver,
    }


def _unique_key(raw: str, taken: set[str], fallback: str) -> str:
    base = raw or fallback
    name = base
    suffix = 2
    while name in taken:
        name = f"{base}_{suffix}"
        suffix += 1
    taken.add(name)
    return name


def _part_name_for_prim(prim: Any, taken: set[str]) -> str:
    path = str(prim.GetPath())
    for prefix in ("/Character/Geometry/", "/Geometry/"):
        if path.startswith(prefix):
            return _unique_key(path.removeprefix(prefix), taken, "mesh")
    return _unique_key(str(prim.GetName()), taken, "mesh")


def _read_curves(ctx: _StageContext, prim: Any, part_name: str) -> dict[str, Any] | None:
    pxr = ctx.pxr
    subject = f"part/{part_name}"
    binding = pxr.usd_skel.BindingAPI(prim) if prim.HasAPI(pxr.usd_skel.BindingAPI) else None
    m_world, normal_mat, _ = _read_mesh_world_transform(ctx, prim, binding)
    parsed = read_basis_curves(pxr, prim, xform=(m_world, normal_mat), subject=subject, report=ctx.report)
    if parsed is None:
        return None
    curve_data, raw_keep_rows = parsed

    raw_n_points = len(pxr.usd_geom.BasisCurves(prim).GetPointsAttr().Get() or ())
    skin_joints, skin_weights = (
        read_skin(
            binding,
            ctx.skel_prim,
            raw_n_points,
            skel_joint_tokens=ctx.skel_joint_tokens,
            skel_joint_names=ctx.skel_joint_names,
            subject=subject,
            report=ctx.report,
        )
        if binding is not None
        else (None, None)
    )
    morphs = (
        read_morphs(
            pxr,
            ctx.stage,
            binding,
            n_points=raw_n_points,
            linear_world=m_world[:3, :3],
            subject=subject,
            report=ctx.report,
        )
        if binding is not None
        else {}
    )
    if raw_keep_rows is not None:
        if skin_joints is not None:
            skin_joints = skin_joints[raw_keep_rows]
        if skin_weights is not None:
            skin_weights = skin_weights[raw_keep_rows]
        morphs = {name: deltas[raw_keep_rows] for name, deltas in morphs.items()}

    mat_names: list[str] = []
    bound_mat, _ = pxr.usd_shade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if bound_mat and bound_mat.GetPrim().IsValid():
        mat_name = ctx.mat_path_to_name.get(str(bound_mat.GetPrim().GetPath()))
        if mat_name is not None:
            mat_names = [mat_name]

    deliver_attr = prim.GetAttribute("kata:deliver")
    deliver = bool(deliver_attr.Get()) if deliver_attr and deliver_attr.HasAuthoredValue() else None

    return {
        **curve_data,
        "material_names": mat_names,
        "face_materials": None,
        "regions": {},
        "skin_joints": skin_joints,
        "skin_weights": skin_weights,
        "morphs": morphs,
        "joints": ctx.skel_joint_names if skin_joints is not None else None,
        "deliver": deliver,
    }


def _collect_stage_prims(stage: Any, report: dict[str, list[str]]) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    mesh_prims: list[Any] = []
    curve_prims: list[Any] = []
    mat_prims: list[Any] = []
    skel_prims: list[Any] = []
    dropped_counts: dict[str, int] = {}
    for prim in stage.Traverse():
        type_name = str(prim.GetTypeName())
        if type_name == "Mesh":
            mesh_prims.append(prim)
        elif type_name == "BasisCurves":
            curve_prims.append(prim)
        elif type_name == "Material":
            mat_prims.append(prim)
        elif type_name == "Skeleton":
            skel_prims.append(prim)
        elif type_name not in _SUPPORTED_TYPES:
            dropped_counts[type_name] = dropped_counts.get(type_name, 0) + 1
    for type_name, count in sorted(dropped_counts.items()):
        report["losses"].append(f"USD: dropped {count} {type_name} prim(s)")
    return mesh_prims, curve_prims, mat_prims, skel_prims


def _read_all_parts(
    ctx: _StageContext,
    mesh_prims: list[Any],
    curve_prims: list[Any],
) -> dict[str, dict[str, Any]]:
    parts: dict[str, dict[str, Any]] = {}
    taken_parts: set[str] = set()
    for prim in mesh_prims:
        part_name = _part_name_for_prim(prim, taken_parts)
        if (mesh_data := _read_mesh(ctx, prim, part_name)) is not None:
            parts[part_name] = mesh_data
    for prim in curve_prims:
        part_name = _part_name_for_prim(prim, taken_parts)
        if (curve_data := _read_curves(ctx, prim, part_name)) is not None:
            parts[part_name] = curve_data
    return parts


def read_stage(path: str | Path) -> dict[str, Any]:
    """Read an OpenUSD file (`.usd`, `.usda`, `.usdc`, `.usdz`) into plain NumPy/dict scene data."""
    pxr = load_pxr()
    file = Path(path)
    if not file.is_file():
        message = f"USD file not found: {file}"
        raise FileNotFoundError(message)
    stage = pxr.usd.Stage.Open(str(file))
    if stage is None:
        message = f"failed to open USD stage: {file}"
        raise ValueError(message)

    report: dict[str, list[str]] = {"losses": [], "defaults": [], "warnings": []}
    axis_rot, meters_per_unit = _stage_axes_and_units(pxr, stage, report)
    xform_cache = pxr.usd_geom.XformCache()
    mesh_prims, curve_prims, mat_prims, skel_prims = _collect_stage_prims(stage, report)

    skeleton: dict[str, Any] | None = None
    skel_prim: Any | None = None
    skel_world_col = np.eye(4, dtype=np.float64)
    skel_joint_tokens: dict[str, int] = {}
    skel_joint_names: list[str] = []
    if skel_prims:
        if len(skel_prims) > 1:
            report["losses"].append(f"USD: stage contains {len(skel_prims)} Skeleton prims; kept the first")
        skel_prim = skel_prims[0]
        skel_world_col = mat4d_to_col(xform_cache.GetLocalToWorldTransform(skel_prim))
        parsed = read_skeleton(pxr, skel_prim, skel_world_col, (axis_rot, meters_per_unit), report)
        if parsed is not None:
            skeleton, skel_joint_tokens, skel_joint_names = parsed

    stage_dir = file.parent if file.suffix.lower() != ".usdz" else None
    collector = TextureCollector(pxr, stage_dir, report)
    materials: dict[str, dict[str, Any]] = {}
    mat_path_to_name: dict[str, str] = {}
    taken_mats: set[str] = set()
    for m_prim in mat_prims:
        mat_name = _unique_key(str(m_prim.GetName()), taken_mats, "material")
        mat_path_to_name[str(m_prim.GetPath())] = mat_name
        materials[mat_name] = read_material(pxr, m_prim, mat_name, collector, report)

    ctx = _StageContext(
        pxr=pxr,
        stage=stage,
        xform_cache=xform_cache,
        axis_rot=axis_rot,
        meters_per_unit=meters_per_unit,
        skel_prim=skel_prim,
        skel_world_col=skel_world_col,
        skel_joint_tokens=skel_joint_tokens,
        skel_joint_names=skel_joint_names,
        mat_path_to_name=mat_path_to_name,
        report=report,
    )
    return {
        "parts": _read_all_parts(ctx, mesh_prims, curve_prims),
        "skeleton": skeleton,
        "materials": materials,
        "textures": collector.textures,
        "report": report,
    }
