from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.usd.paths import ScopeNamer

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from kata.kernels.usd._pxr import PxrModules

_VEC2_LEN = 2
_RGB_CHANNELS = 3
_RGBA_CHANNELS = 4
_MIN_MULTI_MAT = 2


@dataclass(frozen=True, slots=True)
class MeshBuildContext:
    """Shared stage references needed when authoring `UsdGeom.Mesh` prims."""

    pxr: PxrModules
    stage: Any
    materials: Mapping[str, Any]
    skeleton_prim: Any | None = None
    joint_old_to_new: Sequence[int] | None = None


def _vec3f_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if len(arr) == 0:
        return pxr.vt.Vec3fArray()
    return pxr.vt.Vec3fArray.FromNumpy(arr.reshape(-1, _RGB_CHANNELS))


def _vec2f_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if len(arr) == 0:
        return pxr.vt.Vec2fArray()
    return pxr.vt.Vec2fArray.FromNumpy(arr.reshape(-1, _VEC2_LEN))


def _vec4f_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if len(arr) == 0:
        return pxr.vt.Vec4fArray()
    return pxr.vt.Vec4fArray.FromNumpy(arr.reshape(-1, _RGBA_CHANNELS))


def _float_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return pxr.vt.FloatArray()
    return pxr.vt.FloatArray.FromNumpy(arr)


def _vec2i_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.int32)
    if len(arr) == 0:
        return pxr.vt.Vec2iArray()
    return pxr.vt.Vec2iArray.FromNumpy(arr.reshape(-1, _VEC2_LEN))


def _int_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.int32).reshape(-1)
    if len(arr) == 0:
        return pxr.vt.IntArray()
    return pxr.vt.IntArray.FromNumpy(arr)


def _int64_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.int64).reshape(-1)
    if len(arr) == 0:
        return pxr.vt.Int64Array()
    return pxr.vt.Int64Array.FromNumpy(arr)


def _uint_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.uint32).reshape(-1)
    if len(arr) == 0:
        return pxr.vt.UIntArray()
    return pxr.vt.UIntArray.FromNumpy(arr)


def _uint64_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.uint64).reshape(-1)
    if len(arr) == 0:
        return pxr.vt.UInt64Array()
    return pxr.vt.UInt64Array.FromNumpy(arr)


def _bool_array(pxr: PxrModules, values: Any) -> Any:
    arr = np.ascontiguousarray(values, dtype=bool).reshape(-1)
    if len(arr) == 0:
        return pxr.vt.BoolArray()
    return pxr.vt.BoolArray(arr.tolist())


def _string_array(pxr: PxrModules, values: Any) -> Any:
    items = [str(item) for item in values]
    return pxr.vt.StringArray(items)


def _pack_primvar_typed(pxr: PxrModules, name: str, arr: np.ndarray[Any, Any]) -> tuple[Any, Any]:
    sdf = pxr.sdf.ValueTypeNames
    if arr.dtype.kind in ("U", "S", "O"):
        return sdf.StringArray, _string_array(pxr, arr.reshape(-1))
    if arr.dtype == np.dtype(bool):
        return sdf.BoolArray, _bool_array(pxr, arr)
    if np.issubdtype(arr.dtype, np.signedinteger):
        return (
            (sdf.Int64Array, _int64_array(pxr, arr))
            if arr.dtype.itemsize > _RGBA_CHANNELS
            else (sdf.IntArray, _int_array(pxr, arr))
        )
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        return (
            (sdf.UInt64Array, _uint64_array(pxr, arr))
            if arr.dtype.itemsize > _RGBA_CHANNELS
            else (sdf.UIntArray, _uint_array(pxr, arr))
        )
    width = 1 if arr.ndim == 1 else (arr.shape[1] if arr.ndim == _VEC2_LEN else -1)
    float_packers = {
        1: (sdf.FloatArray, _float_array),
        _VEC2_LEN: (sdf.Float2Array, _vec2f_array),
        _RGB_CHANNELS: (sdf.Float3Array, _vec3f_array),
        _RGBA_CHANNELS: (sdf.Float4Array, _vec4f_array),
    }
    if width not in float_packers:
        message = f"unsupported curve primvar {name!r} shape {arr.shape}"
        raise ValueError(message)
    vtype, packer = float_packers[width]
    return vtype, packer(pxr, arr)


def _author_generic_vertex_primvar(pxr: PxrModules, primvars: Any, name: str, raw: Any) -> None:
    vtype, packed = _pack_primvar_typed(pxr, name, np.asarray(raw))
    primvars.CreatePrimvar(name, vtype, pxr.usd_geom.Tokens.vertex).Set(packed)


def _author_extent(pxr: PxrModules, mesh: Any, positions: Any, *, pad: float = 0.0) -> None:
    arr = np.asarray(positions, dtype=np.float32)
    if len(arr) == 0:
        zero = pxr.gf.Vec3f(0.0, 0.0, 0.0)
        mesh.CreateExtentAttr().Set(pxr.vt.Vec3fArray([zero, zero]))
        return
    lo = arr.min(axis=0).astype(np.float64) - pad
    hi = arr.max(axis=0).astype(np.float64) + pad
    mesh.CreateExtentAttr().Set(
        pxr.vt.Vec3fArray(
            [
                pxr.gf.Vec3f(float(lo[0]), float(lo[1]), float(lo[2])),
                pxr.gf.Vec3f(float(hi[0]), float(hi[1]), float(hi[2])),
            ]
        )
    )


def _author_color_array(pxr: PxrModules, primvars: Any, raw: Any, interp: Any) -> bool:
    sdf = pxr.sdf.ValueTypeNames
    arr = np.asarray(raw, dtype=np.float32)
    primvars.CreatePrimvar("displayColor", sdf.Color3fArray, interp).Set(_vec3f_array(pxr, arr[:, :_RGB_CHANNELS]))
    if arr.ndim == _VEC2_LEN and arr.shape[1] >= _RGBA_CHANNELS:
        alpha = _float_array(pxr, arr[:, _RGB_CHANNELS])
        primvars.CreatePrimvar("displayOpacity", sdf.FloatArray, interp).Set(alpha)
        return True
    return False


def _author_display_color(pxr: PxrModules, primvars: Any, part: Mapping[str, Any]) -> None:
    tokens = pxr.usd_geom.Tokens
    sdf = pxr.sdf.ValueTypeNames
    authored_opacity = False

    if part.get("corner_color") is not None:
        authored_opacity = _author_color_array(pxr, primvars, part["corner_color"], tokens.faceVarying)
    elif part.get("point_color") is not None:
        authored_opacity = _author_color_array(pxr, primvars, part["point_color"], tokens.vertex)
    elif part.get("fallback_color") is not None:
        rgb = part["fallback_color"]
        primvars.CreatePrimvar("displayColor", sdf.Color3fArray, tokens.constant).Set(
            pxr.vt.Vec3fArray([pxr.gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))])
        )

    if not authored_opacity and part.get("fallback_opacity") is not None:
        primvars.CreatePrimvar("displayOpacity", sdf.FloatArray, tokens.constant).Set(
            pxr.vt.FloatArray([float(part["fallback_opacity"])])
        )


def _author_extra_primvars(pxr: PxrModules, primvars: Any, part: Mapping[str, Any]) -> None:
    tokens = pxr.usd_geom.Tokens
    sdf = pxr.sdf.ValueTypeNames
    specs = (
        ("flow", "kata:flow", sdf.Float2Array, tokens.faceVarying, _vec2f_array),
        ("shading_normals", "kata:shadingNormal", sdf.Normal3fArray, tokens.faceVarying, _vec3f_array),
        ("rest", "rest", sdf.Point3fArray, tokens.vertex, _vec3f_array),
        ("point_ids", "kata:pointId", sdf.UInt64Array, tokens.vertex, _uint64_array),
        ("face_ids", "kata:faceId", sdf.UInt64Array, tokens.uniform, _uint64_array),
        ("outline_normal", "kata:outlineNormal", sdf.Normal3fArray, tokens.vertex, _vec3f_array),
        ("outline_width", "kata:outlineWidth", sdf.FloatArray, tokens.vertex, _float_array),
        ("outline_z", "kata:outlineZ", sdf.FloatArray, tokens.vertex, _float_array),
    )
    for key, name, value_type, interp, pack_fn in specs:
        val = part.get(key)
        if val is not None:
            primvars.CreatePrimvar(name, value_type, interp).Set(pack_fn(pxr, val))


_UDIM_EPS = 1e-5


def flip_uv_v(raw_uv: np.ndarray[Any, Any], face_counts: Any) -> np.ndarray[Any, Any]:
    """Flip UV V between top-left and bottom-left conventions, per tile for single-tile faces."""
    arr = np.asarray(raw_uv, dtype=np.float32)
    if len(arr) == 0:
        return arr
    v = arr[:, 1].astype(np.float64)
    flipped_v = 1.0 - v
    counts = np.asarray(face_counts, dtype=np.int64)
    if len(counts) > 0 and int(counts.sum()) == len(v):
        starts = np.cumsum(counts) - counts
        for start, count in zip(starts.tolist(), counts.tolist(), strict=True):
            if count <= 0:
                continue
            seg = v[start : start + count]
            tile_lo = math.floor(float(seg.min()) + _UDIM_EPS)
            tile_hi = math.floor(float(seg.max()) - _UDIM_EPS)
            if tile_lo == tile_hi:
                flipped_v[start : start + count] = (2.0 * tile_lo + 1.0) - seg
    return np.column_stack([arr[:, 0], flipped_v.astype(np.float32)]).astype(np.float32)


def _author_primvars(pxr: PxrModules, mesh: Any, part: Mapping[str, Any]) -> None:
    primvars = pxr.usd_geom.PrimvarsAPI(mesh)
    tokens = pxr.usd_geom.Tokens
    sdf = pxr.sdf.ValueTypeNames

    if part.get("normals") is not None:
        mesh.CreateNormalsAttr().Set(_vec3f_array(pxr, part["normals"]))
        mesh.SetNormalsInterpolation(tokens.faceVarying)

    uvs: Mapping[str, Any] = part.get("uvs") or {}
    for st_name in sorted(uvs):
        raw_uv = np.asarray(uvs[st_name], dtype=np.float32)
        flipped = flip_uv_v(raw_uv, part["face_counts"]) if len(raw_uv) else raw_uv
        primvars.CreatePrimvar(st_name, sdf.TexCoord2fArray, tokens.faceVarying).Set(_vec2f_array(pxr, flipped))

    _author_display_color(pxr, primvars, part)

    tangents = part.get("tangents")
    if tangents is not None:
        arr = np.asarray(tangents, dtype=np.float32)
        if arr.ndim == _VEC2_LEN and arr.shape[1] == _RGBA_CHANNELS:
            primvars.CreatePrimvar("tangents", sdf.Float4Array, tokens.faceVarying).Set(_vec4f_array(pxr, arr))
        else:
            primvars.CreatePrimvar("tangents", sdf.Vector3fArray, tokens.faceVarying).Set(_vec3f_array(pxr, arr))

    _author_extra_primvars(pxr, primvars, part)


def _author_creases_and_corners(pxr: PxrModules, mesh: Any, part: Mapping[str, Any]) -> None:
    crease_edges = part.get("crease_edges")
    crease_sharpness = part.get("crease_sharpness")
    if crease_edges is not None and crease_sharpness is not None:
        sharp = np.asarray(crease_sharpness, dtype=np.float32).reshape(-1)
        mask = sharp > 0.0
        if bool(mask.any()):
            edges = np.asarray(crease_edges, dtype=np.int32)[mask]
            mesh.CreateCreaseIndicesAttr().Set(_int_array(pxr, edges.reshape(-1)))
            mesh.CreateCreaseLengthsAttr().Set(_int_array(pxr, np.full(len(edges), _VEC2_LEN, dtype=np.int32)))
            mesh.CreateCreaseSharpnessesAttr().Set(_float_array(pxr, sharp[mask]))

    corner_sharpness = part.get("corner_sharpness")
    if corner_sharpness is not None:
        c_sharp = np.asarray(corner_sharpness, dtype=np.float32).reshape(-1)
        idx = np.flatnonzero(c_sharp > 0.0)
        if len(idx) > 0:
            mesh.CreateCornerIndicesAttr().Set(_int_array(pxr, idx))
            mesh.CreateCornerSharpnessesAttr().Set(_float_array(pxr, c_sharp[idx]))

    seam_edges = part.get("seam_edges")
    if seam_edges is not None:
        seams = np.asarray(seam_edges, dtype=np.int32).reshape(-1, _VEC2_LEN)
        if len(seams) > 0:
            mesh.GetPrim().CreateAttribute("kata:seamEdges", pxr.sdf.ValueTypeNames.Int2Array, custom=True).Set(
                _vec2i_array(pxr, seams)
            )


def _unique_material_indices(part: Mapping[str, Any]) -> list[int]:
    face_mat = part.get("face_materials")
    if face_mat is None or len(face_mat) == 0:
        return []
    return [int(idx) for idx in np.unique(np.asarray(face_mat, dtype=np.int32))]


def _allocate_child_names(
    part: Mapping[str, Any],
    unique_mat_ids: Sequence[int],
) -> dict[tuple[str, str | int], str]:
    items: list[tuple[tuple[str, str | int], str]] = []
    mat_names: Sequence[str] = part.get("material_names") or ()
    if len(unique_mat_ids) >= _MIN_MULTI_MAT:
        items.extend(
            (("material", idx), mat_names[idx])
            for idx in unique_mat_ids
            if 0 <= idx < len(mat_names) and mat_names[idx]
        )
    items.extend((("region", reg_name), reg_name) for reg_name in sorted(part.get("regions") or ()))
    items.extend((("blendshape", morph_name), morph_name) for morph_name in sorted(part.get("morphs") or ()))
    return ScopeNamer().assign_keyed(items)


def _author_material_bindings(
    ctx: MeshBuildContext,
    mesh: Any,
    part: Mapping[str, Any],
    unique_mat_ids: Sequence[int],
    child_names: Mapping[tuple[str, str | int], str],
) -> None:
    pxr = ctx.pxr
    mat_names: Sequence[str] = part.get("material_names") or ()
    if len(unique_mat_ids) == 0:
        if len(mat_names) == 1 and mat_names[0] in ctx.materials:
            pxr.usd_shade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(ctx.materials[mat_names[0]])
        return
    if len(unique_mat_ids) == 1:
        idx = unique_mat_ids[0]
        if 0 <= idx < len(mat_names) and mat_names[idx] in ctx.materials:
            pxr.usd_shade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(ctx.materials[mat_names[idx]])
        return

    face_mat = np.asarray(part["face_materials"], dtype=np.int32)
    pxr.usd_shade.MaterialBindingAPI.Apply(mesh.GetPrim())
    all_assigned = all(0 <= idx < len(mat_names) and bool(mat_names[idx]) for idx in unique_mat_ids)
    family_type = pxr.usd_geom.Tokens.partition if all_assigned else pxr.usd_geom.Tokens.nonOverlapping
    pxr.usd_geom.Subset.SetFamilyType(mesh, "materialBind", family_type)
    for idx in unique_mat_ids:
        mat_name = mat_names[idx] if 0 <= idx < len(mat_names) else ""
        if not mat_name:
            continue
        indices = np.flatnonzero(face_mat == idx)
        subset = pxr.usd_geom.Subset.CreateGeomSubset(
            mesh,
            child_names[("material", idx)],
            pxr.usd_geom.Tokens.face,
            _int_array(pxr, indices),
            "materialBind",
        )
        if mat_name in ctx.materials:
            pxr.usd_shade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(ctx.materials[mat_name])


def _author_region_subsets(
    pxr: PxrModules,
    mesh: Any,
    regions: Mapping[str, Any],
    child_names: Mapping[tuple[str, str | int], str],
) -> None:
    if not regions:
        return
    pxr.usd_geom.Subset.SetFamilyType(mesh, "kataRegion", pxr.usd_geom.Tokens.unrestricted)
    for reg_name in sorted(regions):
        mask = np.asarray(regions[reg_name], dtype=bool)
        indices = np.flatnonzero(mask)
        subset = pxr.usd_geom.Subset.CreateGeomSubset(
            mesh,
            child_names[("region", reg_name)],
            pxr.usd_geom.Tokens.face,
            _int_array(pxr, indices),
            "kataRegion",
        )
        subset.GetPrim().CreateAttribute("kata:regionName", pxr.sdf.ValueTypeNames.String, custom=True).Set(reg_name)


def _author_skin(ctx: MeshBuildContext, binding: Any, skin_joints: Any, skin_weights: Any) -> None:
    if ctx.skeleton_prim is None:
        return
    pxr = ctx.pxr
    joints = np.asarray(skin_joints, dtype=np.int32)
    weights = np.asarray(skin_weights, dtype=np.float32)
    if joints.ndim == 1:
        joints = joints[:, np.newaxis]
    if weights.ndim == 1:
        weights = weights[:, np.newaxis]
    if joints.shape != weights.shape or joints.shape[1] == 0:
        message = f"skin_joints shape {joints.shape} and skin_weights shape {weights.shape} must match with width > 0"
        raise ValueError(message)
    if not bool(np.isfinite(weights).all()) or bool((weights < 0.0).any()):
        message = "skin_weights must be finite and non-negative"
        raise ValueError(message)
    weighted = weights > 0.0
    if ctx.joint_old_to_new is not None:
        remap = np.asarray(ctx.joint_old_to_new, dtype=np.int32)
        invalid = ((joints < 0) | (joints >= len(remap))) & weighted
        if bool(invalid.any()):
            bad = np.unique(joints[invalid]).tolist()
            message = f"weighted skin_joints indices {bad} out of range for {len(remap)} joints"
            raise ValueError(message)
        safe_joints = np.where(weighted, joints, 0)
        joints = np.where(weighted, remap[safe_joints], 0)
    else:
        joints = np.where(weighted, joints, 0)
    width = int(joints.shape[1])
    binding.CreateSkeletonRel().SetTargets([ctx.skeleton_prim.GetPath()])
    binding.CreateGeomBindTransformAttr().Set(pxr.gf.Matrix4d(1.0))
    binding.CreateJointIndicesPrimvar(constant=False, elementSize=width).Set(_int_array(pxr, joints.reshape(-1)))
    binding.CreateJointWeightsPrimvar(constant=False, elementSize=width).Set(_float_array(pxr, weights.reshape(-1)))


def _author_morphs(
    ctx: MeshBuildContext,
    mesh: Any,
    binding: Any,
    morphs: Mapping[str, Any],
    child_names: Mapping[tuple[str, str | int], str],
) -> None:
    pxr = ctx.pxr
    mesh_path = str(mesh.GetPath())
    bs_tokens: list[str] = []
    bs_targets: list[Any] = []
    for morph_name in sorted(morphs):
        deltas = np.asarray(morphs[morph_name], dtype=np.float32)
        moved = np.flatnonzero(np.any(deltas != 0.0, axis=1))
        bs_name = child_names[("blendshape", morph_name)]
        bs = pxr.usd_skel.BlendShape.Define(ctx.stage, f"{mesh_path}/{bs_name}")
        bs.CreatePointIndicesAttr().Set(_int_array(pxr, moved))
        bs.CreateOffsetsAttr().Set(_vec3f_array(pxr, deltas[moved]))
        bs_tokens.append(morph_name)
        bs_targets.append(bs.GetPath())
    binding.CreateBlendShapesAttr().Set(pxr.vt.TokenArray(bs_tokens))
    binding.CreateBlendShapeTargetsRel().SetTargets(bs_targets)


def _author_skin_and_morphs(
    ctx: MeshBuildContext,
    mesh: Any,
    part: Mapping[str, Any],
    child_names: Mapping[tuple[str, str | int], str],
) -> None:
    skin_joints = part.get("skin_joints")
    skin_weights = part.get("skin_weights")
    morphs: Mapping[str, Any] = part.get("morphs") or {}
    has_skin = skin_joints is not None and skin_weights is not None and ctx.skeleton_prim is not None
    if not has_skin and not morphs:
        return
    binding = ctx.pxr.usd_skel.BindingAPI.Apply(mesh.GetPrim())
    if has_skin:
        _author_skin(ctx, binding, skin_joints, skin_weights)
    if morphs:
        _author_morphs(ctx, mesh, binding, morphs, child_names)


def build_mesh(ctx: MeshBuildContext, mesh_path: str, part: Mapping[str, Any]) -> Any:
    """Author a flat `UsdGeom.Mesh` prim with primvars, subsets, skinning, and sparse blendshapes."""
    pxr = ctx.pxr
    mesh = pxr.usd_geom.Mesh.Define(ctx.stage, mesh_path)
    mesh.CreateSubdivisionSchemeAttr().Set(pxr.usd_geom.Tokens.none)
    mesh.CreateOrientationAttr().Set(pxr.usd_geom.Tokens.rightHanded)
    mesh.CreatePointsAttr().Set(_vec3f_array(pxr, part["points"]))
    mesh.CreateFaceVertexCountsAttr().Set(_int_array(pxr, part["face_counts"]))
    mesh.CreateFaceVertexIndicesAttr().Set(_int_array(pxr, part["face_indices"]))
    _author_extent(pxr, mesh, part["points"])
    if part.get("double_sided") is not None:
        mesh.CreateDoubleSidedAttr().Set(bool(part["double_sided"]))
    if part.get("deliver") is not None:
        mesh.GetPrim().CreateAttribute("kata:deliver", pxr.sdf.ValueTypeNames.Bool, custom=True).Set(
            bool(part["deliver"])
        )

    _author_primvars(pxr, mesh, part)
    _author_creases_and_corners(pxr, mesh, part)

    unique_mat_ids = _unique_material_indices(part)
    child_names = _allocate_child_names(part, unique_mat_ids)
    _author_material_bindings(ctx, mesh, part, unique_mat_ids, child_names)
    _author_region_subsets(pxr, mesh, part.get("regions") or {}, child_names)
    _author_skin_and_morphs(ctx, mesh, part, child_names)
    return mesh


def _per_curve_constant_values(arr: np.ndarray[Any, Any], curve_counts: Any) -> np.ndarray[Any, Any] | None:
    counts = np.asarray(curve_counts, dtype=np.int64)
    if len(counts) == 0:
        return None
    per_curve: list[Any] = []
    cursor = 0
    for count in counts:
        seg = int(count) - 1
        if seg <= 0 or cursor + seg > len(arr):
            return None
        chunk = arr[cursor : cursor + seg]
        if seg > 1 and not bool(np.all(chunk == chunk[0])):
            return None
        per_curve.append(chunk[0])
        cursor += seg
    if cursor != len(arr):
        return None
    return np.asarray(per_curve, dtype=arr.dtype)


def _author_curve_edge_data(
    pxr: PxrModules,
    prim: Any,
    primvars: Any,
    part: Mapping[str, Any],
    curve_attrs: Mapping[str, Any],
) -> None:
    tokens = pxr.usd_geom.Tokens
    sdf = pxr.sdf.ValueTypeNames
    edge_curve_attrs: Mapping[str, Any] = part.get("edge_curve_attrs") or {}
    for attr_name in sorted(edge_curve_attrs):
        arr = np.asarray(edge_curve_attrs[attr_name])
        vtype, packed = _pack_primvar_typed(pxr, attr_name, arr)
        prim.CreateAttribute(f"kata:edge:{attr_name}", vtype, custom=True).Set(packed)
        if attr_name not in curve_attrs:
            uniform_vals = _per_curve_constant_values(arr, part["curve_counts"])
            if uniform_vals is not None:
                u_vtype, u_packed = _pack_primvar_typed(pxr, attr_name, uniform_vals)
                primvars.CreatePrimvar(attr_name, u_vtype, tokens.uniform).Set(u_packed)

    edge_regions: Mapping[str, Any] = part.get("edge_regions") or {}
    if edge_regions:
        names = sorted(edge_regions)
        prim.CreateAttribute("kata:edgeRegionNames", sdf.StringArray, custom=True).Set(_string_array(pxr, names))
        for idx, reg_name in enumerate(names):
            prim.CreateAttribute(f"kata:edgeRegion_{idx}", sdf.BoolArray, custom=True).Set(
                _bool_array(pxr, edge_regions[reg_name])
            )


def build_curves(ctx: MeshBuildContext, prim_path: str, part: Mapping[str, Any]) -> Any:
    """Author a `UsdGeom.BasisCurves` linear-polyline prim with widths, `curve_*` primvars, and edge regions."""
    pxr = ctx.pxr
    tokens = pxr.usd_geom.Tokens
    sdf = pxr.sdf.ValueTypeNames

    curves = pxr.usd_geom.BasisCurves.Define(ctx.stage, prim_path)
    curves.CreateTypeAttr().Set(tokens.linear)
    curves.CreateWrapAttr().Set(tokens.nonperiodic)
    curves.CreateCurveVertexCountsAttr().Set(_int_array(pxr, part["curve_counts"]))
    curves.CreatePointsAttr().Set(_vec3f_array(pxr, part["points"]))
    if part.get("deliver") is not None:
        curves.GetPrim().CreateAttribute("kata:deliver", sdf.Bool, custom=True).Set(bool(part["deliver"]))

    widths = part.get("widths")
    width_pad = 0.0
    if widths is not None:
        widths_arr = np.asarray(widths, dtype=np.float32).reshape(-1)
        finite_widths = widths_arr[np.isfinite(widths_arr)]
        if len(finite_widths) > 0:
            width_pad = max(0.0, 0.5 * float(finite_widths.max()))
        curves.CreateWidthsAttr().Set(_float_array(pxr, widths))
        curves.SetWidthsInterpolation(tokens.vertex)
    _author_extent(pxr, curves, part["points"], pad=width_pad)

    primvars = pxr.usd_geom.PrimvarsAPI(curves)
    _author_display_color(pxr, primvars, part)

    if part.get("point_ids") is not None:
        primvars.CreatePrimvar("kata:pointId", sdf.UInt64Array, tokens.vertex).Set(
            _uint64_array(pxr, part["point_ids"])
        )
    if part.get("rest") is not None:
        primvars.CreatePrimvar("rest", sdf.Point3fArray, tokens.vertex).Set(_vec3f_array(pxr, part["rest"]))
    if part.get("curve_normal") is not None:
        primvars.CreatePrimvar("curve_normal", sdf.Normal3fArray, tokens.vertex).Set(
            _vec3f_array(pxr, part["curve_normal"])
        )

    curve_attrs: Mapping[str, Any] = part.get("curve_attrs") or {}
    for attr_name in sorted(curve_attrs):
        _author_generic_vertex_primvar(pxr, primvars, attr_name, curve_attrs[attr_name])

    _author_curve_edge_data(pxr, curves.GetPrim(), primvars, part, curve_attrs)

    mat_names: Sequence[str] = part.get("material_names") or ()
    if len(mat_names) == 1 and mat_names[0] in ctx.materials:
        pxr.usd_shade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(ctx.materials[mat_names[0]])

    child_names = _allocate_child_names(part, ())
    _author_skin_and_morphs(ctx, curves, part, child_names)
    return curves
