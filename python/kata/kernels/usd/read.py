"""OpenUSD stage reader (`read_stage`): converts USD/USDA/USDC/USDZ into plain NumPy/dict scene data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.usd._pxr import PxrModules, load_pxr
from kata.kernels.usd.read_materials import TextureCollector, read_material

if TYPE_CHECKING:
    from numpy.typing import NDArray

_MIN_POLY_SIDES = 3
_VEC2_LEN = 2
_VEC3_LEN = 3
_VEC4_LEN = 4
_QUAT_DIAG = 0.25
_UNIT_TOL = 1e-9
_SINGULAR_TOL = 1e-12
_SCALE_EPS = 1e-12
_WEIGHT_NORM_TOL = 1e-4
_Z_TO_Y_ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
_SUPPORTED_TYPES = frozenset(
    {
        "",
        "Xform",
        "Scope",
        "Mesh",
        "GeomSubset",
        "SkelRoot",
        "Skeleton",
        "BlendShape",
        "Material",
        "Shader",
        "NodeGraph",
    }
)
_KNOWN_PRIMVARS = frozenset(
    {
        "normals",
        "tangents",
        "displayColor",
        "displayOpacity",
        "rest",
        "kata:pointId",
        "kata:faceId",
        "kata:flow",
        "kata:outlineNormal",
        "kata:outlineWidth",
        "kata:shadingNormal",
        "skel:jointIndices",
        "skel:jointWeights",
        "skel:geomBindTransform",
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


@dataclass(frozen=True, slots=True)
class _MeshTopo:
    n_points: int
    n_faces: int
    raw_face_count: int
    face_counts: NDArray[np.uint32]
    face_indices: NDArray[np.uint32]
    face_keep: NDArray[np.intp] | None
    corner_keep: NDArray[np.intp] | None
    corner_perm: NDArray[np.intp] | None


def _mat4d_to_col(mat: Any) -> NDArray[np.float64]:
    """Convert a USD row-vector `Gf.Matrix4d` to a column-vector `(4, 4)` float64 NumPy matrix."""
    arr = np.array([[float(mat[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
    return arr.T


def _rot_to_quat_xyzw(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = 2.0 * float(np.sqrt(trace + 1.0))
        q = np.array(
            [(rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s, _QUAT_DIAG * s]
        )
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]))
        q = np.array(
            [_QUAT_DIAG * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[2, 1] - rot[1, 2]) / s]
        )
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]))
        q = np.array(
            [(rot[0, 1] + rot[1, 0]) / s, _QUAT_DIAG * s, (rot[1, 2] + rot[2, 1]) / s, (rot[0, 2] - rot[2, 0]) / s]
        )
    else:
        s = 2.0 * float(np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]))
        q = np.array(
            [(rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, _QUAT_DIAG * s, (rot[1, 0] - rot[0, 1]) / s]
        )
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 0.0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _decompose_trs(
    mat_col: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    trans = mat_col[:3, 3].astype(np.float32)
    linear = mat_col[:3, :3]
    c0, c1, c2 = linear[:, 0], linear[:, 1], linear[:, 2]
    sx = float(np.linalg.norm(c0))
    sy = float(np.linalg.norm(c1))
    sz = float(np.linalg.norm(c2))
    if float(np.linalg.det(linear)) < 0.0:
        sx = -sx
    scale = np.array([sx, sy, sz], dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    if abs(sx) > _SCALE_EPS and abs(sy) > _SCALE_EPS and abs(sz) > _SCALE_EPS:
        cand = np.column_stack([c0 / sx, c1 / sy, c2 / sz])
        u, _, vt = np.linalg.svd(cand)
        rot = u @ vt
        if float(np.linalg.det(rot)) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vt
    return trans, _rot_to_quat_xyzw(rot).astype(np.float32), scale.astype(np.float32)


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


def _derive_rest_cols(bind_cols: list[NDArray[np.float64]], parents: NDArray[np.int32]) -> list[NDArray[np.float64]]:
    rest_cols: list[NDArray[np.float64]] = []
    for i, bind in enumerate(bind_cols):
        parent = int(parents[i])
        if parent < 0:
            rest_cols.append(bind)
            continue
        try:
            rest_cols.append(np.linalg.solve(bind_cols[parent], bind))
        except np.linalg.LinAlgError:
            rest_cols.append(bind)
    return rest_cols


def _raw_skeleton_matrices(
    skel: Any,
    parents: NDArray[np.int32],
    report: dict[str, list[str]],
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    count = len(parents)
    raw_binds = skel.GetBindTransformsAttr().Get()
    if not raw_binds or len(raw_binds) != count:
        report["defaults"].append("USD skeleton: missing bindTransforms; defaulted to identity")
        bind_cols = [np.eye(4, dtype=np.float64) for _ in range(count)]
    else:
        bind_cols = [_mat4d_to_col(m) for m in raw_binds]

    raw_rests = skel.GetRestTransformsAttr().Get()
    if not raw_rests or len(raw_rests) != count:
        report["defaults"].append("USD skeleton: missing restTransforms; derived from bindTransforms")
        rest_cols = _derive_rest_cols(bind_cols, parents)
    else:
        rest_cols = [_mat4d_to_col(m) for m in raw_rests]
    return bind_cols, rest_cols


def _read_skeleton(
    pxr: PxrModules,
    skel_prim: Any,
    skel_world_col: NDArray[np.float64],
    stage_xform: tuple[NDArray[np.float64], float],
    report: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, int], list[str]] | None:
    skel = pxr.usd_skel.Skeleton(skel_prim)
    raw_joints = skel.GetJointsAttr().Get()
    if not raw_joints:
        return None
    axis_rot, meters_per_unit = stage_xform
    joint_tokens = [str(tok) for tok in raw_joints]
    count = len(joint_tokens)
    topo = pxr.usd_skel.Topology(raw_joints)
    parents = np.array([int(topo.GetParent(i)) for i in range(count)], dtype=np.int32)
    raw_names = skel.GetJointNamesAttr().Get()
    names = (
        [str(n) for n in raw_names]
        if raw_names and len(raw_names) == count
        else [tok.rsplit("/", 1)[-1] for tok in joint_tokens]
    )

    lin_skel = axis_rot @ skel_world_col[:3, :3]
    trans_skel = meters_per_unit * (axis_rot @ skel_world_col[:3, 3])
    bind_cols, rest_cols = _raw_skeleton_matrices(skel, parents, report)

    inv_binds = np.empty((count, 4, 4), dtype=np.float32)
    translations = np.empty((count, 3), dtype=np.float32)
    rotations = np.empty((count, 4), dtype=np.float32)
    scales = np.empty((count, 3), dtype=np.float32)
    singular_binds = 0

    for i in range(count):
        bind_m = np.eye(4, dtype=np.float64)
        bind_m[:3, :3] = lin_skel @ bind_cols[i][:3, :3]
        bind_m[:3, 3] = meters_per_unit * (lin_skel @ bind_cols[i][:3, 3]) + trans_skel
        det = float(np.linalg.det(bind_m[:3, :3]))
        if not np.isfinite(det) or abs(det) <= _SINGULAR_TOL:
            singular_binds += 1
            inv_binds[i] = np.eye(4, dtype=np.float32)
        else:
            inv_binds[i] = np.linalg.inv(bind_m).astype(np.float32)

        local_m = np.eye(4, dtype=np.float64)
        if int(parents[i]) < 0:
            local_m[:3, :3] = lin_skel @ rest_cols[i][:3, :3]
            local_m[:3, 3] = meters_per_unit * (lin_skel @ rest_cols[i][:3, 3]) + trans_skel
        else:
            local_m[:3, :3] = rest_cols[i][:3, :3]
            local_m[:3, 3] = meters_per_unit * rest_cols[i][:3, 3]
        translations[i], rotations[i], scales[i] = _decompose_trs(local_m)

    if singular_binds > 0:
        report["losses"].append(f"USD skeleton: {singular_binds} joint(s) had singular bindTransforms (used identity)")

    skel_dict = {
        "names": names,
        "parents": parents,
        "translations": translations,
        "rotations": rotations,
        "scales": scales,
        "inverse_binds": inv_binds,
    }
    return skel_dict, {tok: idx for idx, tok in enumerate(joint_tokens)}, names


def _flip_corner_perm(face_counts: NDArray[np.uint32]) -> NDArray[np.intp]:
    sizes = face_counts.astype(np.int64)
    total = int(sizes.sum())
    if total == 0:
        return np.empty(0, dtype=np.intp)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    perm = np.arange(total, dtype=np.int64)
    face_of = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    local = perm - starts[face_of]
    tail = local > 0
    perm[tail] = starts[face_of[tail]] + sizes[face_of[tail]] - local[tail]
    return perm.astype(np.intp)


def _expand_to_corners(values: NDArray[Any], interp: str, topo: _MeshTopo) -> NDArray[Any] | None:
    out: NDArray[Any] | None = None
    if interp == "faceVarying":
        arr = values if topo.corner_keep is None else values[topo.corner_keep]
        if len(arr) == len(topo.face_indices):
            out = arr[topo.corner_perm] if topo.corner_perm is not None else arr
    elif interp in ("vertex", "varying"):
        if len(values) == topo.n_points:
            out = np.asarray(values[topo.face_indices])
    elif interp == "uniform":
        if len(values) == topo.raw_face_count:
            arr = values if topo.face_keep is None else values[topo.face_keep]
            out = np.repeat(arr, topo.face_counts.astype(np.int64), axis=0)
    elif interp == "constant" and len(values) > 0:
        out = np.broadcast_to(values[0], (len(topo.face_indices), *values.shape[1:])).copy()
    return out


def _transform_normals(arr: NDArray[Any], normal_mat: NDArray[np.float64]) -> NDArray[np.float32]:
    turned = np.asarray(arr, dtype=np.float64) @ normal_mat.T
    lengths = np.linalg.norm(turned, axis=1, keepdims=True)
    return np.divide(turned, lengths, out=np.zeros_like(turned), where=lengths > 0.0).astype(np.float32)


def _transform_tangents(arr: NDArray[Any], linear: NDArray[np.float64], *, det_neg: bool) -> NDArray[np.float32]:
    raw = np.asarray(arr, dtype=np.float64)
    xyz = raw[:, :_VEC3_LEN] @ linear.T
    lengths = np.linalg.norm(xyz, axis=1, keepdims=True)
    unit_xyz = np.divide(xyz, lengths, out=np.zeros_like(xyz), where=lengths > 0.0)
    if raw.ndim == _VEC2_LEN and raw.shape[1] == _VEC4_LEN:
        sign = -raw[:, 3:4] if det_neg else raw[:, 3:4]
        return np.concatenate([unit_xyz, sign], axis=1).astype(np.float32)
    return unit_xyz.astype(np.float32)


def _filter_valid_faces(
    raw_counts: NDArray[np.int64],
    raw_indices: NDArray[np.int64],
    n_points: int,
    subject: str,
    report: dict[str, list[str]],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.intp] | None, NDArray[np.intp] | None] | None:
    if bool((raw_counts < 0).any()):
        report["losses"].append(f"{subject}: negative faceVertexCounts entry; skipped")
        return None
    expected_corners = int(raw_counts.sum())
    if expected_corners != len(raw_indices):
        report["losses"].append(
            f"{subject}: faceVertexCounts sum ({expected_corners}) != faceVertexIndices length "
            f"({len(raw_indices)}); skipped"
        )
        return None

    has_enough = raw_counts >= _MIN_POLY_SIDES
    bad_corner = (raw_indices < 0) | (raw_indices >= n_points)
    bad_idx_face = np.zeros(len(raw_counts), dtype=bool)
    if bool(bad_corner.any()):
        face_of_corner = np.repeat(np.arange(len(raw_counts), dtype=np.int64), raw_counts)
        bad_idx_face[face_of_corner[bad_corner]] = True

    degenerate = int((~has_enough).sum())
    oob_faces = int((has_enough & bad_idx_face).sum())
    if degenerate > 0:
        report["losses"].append(f"{subject}: dropped {degenerate} degenerate face(s) with fewer than 3 vertices")
    if oob_faces > 0:
        report["losses"].append(f"{subject}: dropped {oob_faces} face(s) with out-of-range vertex indices")

    valid_face = has_enough & ~bad_idx_face
    if bool(valid_face.all()):
        return raw_counts.astype(np.uint32), raw_indices.astype(np.uint32), None, None
    face_keep = np.flatnonzero(valid_face)
    corner_keep = np.flatnonzero(np.repeat(valid_face, raw_counts))
    return raw_counts[face_keep].astype(np.uint32), raw_indices[corner_keep].astype(np.uint32), face_keep, corner_keep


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
        gbt_col = _mat4d_to_col(gbt_attr.Get()) if gbt_attr and gbt_attr.HasAuthoredValue() else np.eye(4)
        prim_col = ctx.skel_world_col @ gbt_col
    else:
        prim_col = _mat4d_to_col(ctx.xform_cache.GetLocalToWorldTransform(prim))

    m_world = np.eye(4, dtype=np.float64)
    m_world[:3, :3] = ctx.meters_per_unit * (ctx.axis_rot @ prim_col[:3, :3])
    m_world[:3, 3] = ctx.meters_per_unit * (ctx.axis_rot @ prim_col[:3, 3])
    det_neg = float(np.linalg.det(m_world[:3, :3])) < 0.0
    try:
        normal_mat = np.linalg.inv(m_world[:3, :3]).T
    except np.linalg.LinAlgError:
        normal_mat = ctx.axis_rot
    return m_world, normal_mat, det_neg


def _read_uv_array(pv: Any, topo: _MeshTopo) -> NDArray[np.float32] | None:
    flat = pv.ComputeFlattened()
    if flat is None:
        return None
    expanded = _expand_to_corners(
        np.asarray(flat, dtype=np.float32).reshape(-1, _VEC2_LEN), str(pv.GetInterpolation()), topo
    )
    if expanded is None:
        return None
    return np.column_stack([expanded[:, 0], np.float32(1.0) - expanded[:, 1]]).astype(np.float32)


def _uv_column_for_primvar(name: str, type_name: str) -> str | None:
    if name in ("st", "st0"):
        return "uv"
    if name.startswith("st") and name[2:].isdigit():
        return f"uv{name[2:]}"
    if "texCoord2" in type_name:
        return ""
    return None


def _read_uv_primvars(
    primvars: list[Any],
    topo: _MeshTopo,
    subject: str,
    report: dict[str, list[str]],
) -> tuple[dict[str, NDArray[np.float32]], set[str]]:
    uvs: dict[str, NDArray[np.float32]] = {}
    consumed: set[str] = set()
    texcoord_candidates: list[tuple[str, Any]] = []

    for pv in primvars:
        name = pv.GetPrimvarName()
        col = _uv_column_for_primvar(name, str(pv.GetTypeName()))
        if col is None:
            continue
        if not col:
            texcoord_candidates.append((name, pv))
            continue
        if col in uvs and name == "st0":
            consumed.add(name)
            continue
        arr = _read_uv_array(pv, topo)
        if arr is not None:
            uvs[col] = arr
            consumed.add(name)

    if "uv" not in uvs and texcoord_candidates:
        first_name, first_pv = min(texcoord_candidates, key=lambda pair: pair[0])
        arr = _read_uv_array(first_pv, topo)
        if arr is not None:
            uvs["uv"] = arr
            consumed.add(first_name)
            report["defaults"].append(f"{subject}: mapped texCoord primvar {first_name!r} to corner['uv']")
    return uvs, consumed


def _read_opacity_for_color(pv_api: Any, interp: str, expected_len: int) -> NDArray[np.float32] | None:
    op_pv = pv_api.GetPrimvar("displayOpacity")
    if not op_pv or not op_pv.HasAuthoredValue():
        return None
    op_flat = op_pv.ComputeFlattened()
    if op_flat is None:
        return None
    op_arr = np.asarray(op_flat, dtype=np.float32).reshape(-1)
    op_interp = str(op_pv.GetInterpolation())
    if op_interp == interp and len(op_arr) == expected_len:
        return op_arr
    if op_interp == "constant" and len(op_arr) >= 1:
        return np.full(expected_len, op_arr[0], dtype=np.float32)
    return None


def _read_display_color(pv_api: Any, topo: _MeshTopo) -> tuple[NDArray[np.float32] | None, NDArray[np.float32] | None]:
    col_pv = pv_api.GetPrimvar("displayColor")
    if not col_pv or not col_pv.HasAuthoredValue():
        return None, None
    interp = str(col_pv.GetInterpolation())
    if interp not in ("vertex", "faceVarying"):
        return None, None
    col_flat = col_pv.ComputeFlattened()
    if col_flat is None:
        return None, None
    rgb = np.asarray(col_flat, dtype=np.float32).reshape(-1, _VEC3_LEN)
    alpha = _read_opacity_for_color(pv_api, interp, len(rgb))
    combined = np.column_stack([rgb, alpha]).astype(np.float32) if alpha is not None else rgb

    if interp == "vertex" and len(combined) == topo.n_points:
        return None, combined
    if interp == "faceVarying":
        expanded = _expand_to_corners(combined, interp, topo)
        if expanded is not None:
            return expanded, None
    return None, None


def _read_creases(
    mesh: Any, n_points: int, subject: str, report: dict[str, list[str]]
) -> tuple[NDArray[np.uint32] | None, NDArray[np.float32] | None]:
    c_idx = mesh.GetCreaseIndicesAttr().Get()
    c_len = mesh.GetCreaseLengthsAttr().Get()
    c_shp = mesh.GetCreaseSharpnessesAttr().Get()
    if c_idx is None or c_len is None or c_shp is None or len(c_len) == 0:
        return None, None

    idx_arr = np.asarray(c_idx, dtype=np.int64)
    len_arr = np.asarray(c_len, dtype=np.int64)
    shp_arr = np.asarray(c_shp, dtype=np.float32)
    edges_list: list[tuple[int, int]] = []
    sharp_list: list[float] = []
    cursor = 0
    seg_cursor = 0
    dropped = 0
    per_crease = len(shp_arr) == len(len_arr)
    for ci, length in enumerate(len_arr):
        seg_len = int(length)
        if seg_len >= _VEC2_LEN and cursor + seg_len <= len(idx_arr):
            for offset in range(seg_len - 1):
                u = int(idx_arr[cursor + offset])
                v = int(idx_arr[cursor + offset + 1])
                val = (
                    float(shp_arr[ci])
                    if per_crease
                    else (float(shp_arr[seg_cursor]) if seg_cursor < len(shp_arr) else 0.0)
                )
                seg_cursor += 1
                if 0 <= u < n_points and 0 <= v < n_points:
                    edges_list.append((u, v))
                    sharp_list.append(val)
                else:
                    dropped += 1
        cursor += max(seg_len, 0)
    if dropped > 0:
        report["losses"].append(f"{subject}: dropped {dropped} crease edge(s) with out-of-range vertex indices")
    if not edges_list:
        return None, None
    return np.asarray(edges_list, dtype=np.uint32), np.asarray(sharp_list, dtype=np.float32)


def _read_corner_sharpness(mesh: Any, n_points: int) -> NDArray[np.float32] | None:
    v_idx = mesh.GetCornerIndicesAttr().Get()
    v_shp = mesh.GetCornerSharpnessesAttr().Get()
    if v_idx is None or v_shp is None or len(v_idx) == 0:
        return None
    cs = np.zeros(n_points, dtype=np.float32)
    idx_a = np.asarray(v_idx, dtype=np.int64)
    shp_a = np.asarray(v_shp, dtype=np.float32)
    valid = (idx_a >= 0) & (idx_a < n_points)
    cs[idx_a[valid]] = shp_a[valid]
    return cs


def _map_subset_indices(raw_indices: Any, n_faces: int, old_to_new: dict[int, int] | None) -> NDArray[np.intp]:
    arr = np.asarray(raw_indices, dtype=np.int64)
    if old_to_new is None:
        return arr[(arr >= 0) & (arr < n_faces)].astype(np.intp)
    return np.asarray([old_to_new[int(i)] for i in arr if int(i) in old_to_new], dtype=np.intp)


def _read_region_subsets(
    ctx: _StageContext, mesh: Any, topo: _MeshTopo, old_to_new: dict[int, int] | None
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


def _read_material_subsets(
    ctx: _StageContext, mesh: Any, topo: _MeshTopo, old_to_new: dict[int, int] | None
) -> tuple[list[str], NDArray[np.uint16] | None]:
    pxr = ctx.pxr
    mat_subsets = pxr.usd_geom.Subset.GetGeomSubsets(mesh, pxr.usd_geom.Tokens.face, "materialBind")
    if not mat_subsets:
        bound_mat, _ = pxr.usd_shade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
        if bound_mat and bound_mat.GetPrim().IsValid():
            mat_name = ctx.mat_path_to_name.get(str(bound_mat.GetPrim().GetPath()))
            if mat_name is not None:
                return [mat_name], np.zeros(topo.n_faces, dtype=np.uint16)
        return [], None

    mat_names: list[str] = []
    mat_to_idx: dict[str, int] = {}
    assigned = np.full(topo.n_faces, -1, dtype=np.int32)
    for subset in mat_subsets:
        bound_mat, _ = pxr.usd_shade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
        if not bound_mat or not bound_mat.GetPrim().IsValid():
            continue
        mat_name = ctx.mat_path_to_name.get(str(bound_mat.GetPrim().GetPath()))
        if mat_name is None:
            continue
        if mat_name not in mat_to_idx:
            mat_to_idx[mat_name] = len(mat_names)
            mat_names.append(mat_name)
        raw_idx = subset.GetIndicesAttr().Get()
        if raw_idx is not None and len(raw_idx) > 0:
            assigned[_map_subset_indices(raw_idx, topo.n_faces, old_to_new)] = mat_to_idx[mat_name]
    if not mat_names:
        return [], None
    return mat_names, np.where(assigned < 0, 0, assigned).astype(np.uint16)


def _extract_raw_skin_arrays(
    binding: Any, n_points: int, subject: str, report: dict[str, list[str]]
) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
    j_pv = binding.GetJointIndicesPrimvar()
    w_pv = binding.GetJointWeightsPrimvar()
    if not (j_pv and w_pv and j_pv.HasAuthoredValue() and w_pv.HasAuthoredValue()):
        return None
    j_flat, w_flat = j_pv.ComputeFlattened(), w_pv.ComputeFlattened()
    if j_flat is None or w_flat is None:
        return None
    j_width = max(int(j_pv.GetElementSize()), 1)
    w_width = max(int(w_pv.GetElementSize()), 1)
    if j_width != w_width or len(j_flat) % j_width != 0 or len(w_flat) % w_width != 0:
        report["losses"].append(f"{subject}: mismatched UsdSkel jointIndices/jointWeights elementSize or length")
        return None

    j_arr = np.asarray(j_flat, dtype=np.int64).reshape(-1, j_width)
    w_arr = np.asarray(w_flat, dtype=np.float64).reshape(-1, w_width)
    if str(j_pv.GetInterpolation()) == "constant" and len(j_arr) == 1:
        j_arr = np.broadcast_to(j_arr, (n_points, j_width)).copy()
    if str(w_pv.GetInterpolation()) == "constant" and len(w_arr) == 1:
        w_arr = np.broadcast_to(w_arr, (n_points, w_width)).copy()
    if len(j_arr) != n_points or len(w_arr) != n_points:
        report["losses"].append(
            f"{subject}: UsdSkel skin rows ({len(j_arr)}, {len(w_arr)}) do not match point count ({n_points})"
        )
        return None
    return j_arr, w_arr


def _remap_and_sanitize_skin(
    ctx: _StageContext,
    binding: Any,
    j_arr: NDArray[np.int64],
    w_arr: NDArray[np.float64],
    subject: str,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    bad_w = ~np.isfinite(w_arr) | (w_arr < 0.0)
    if bool(bad_w.any()):
        w_arr = np.where(bad_w, 0.0, w_arr)
        ctx.report["losses"].append(f"{subject}: zeroed {int(bad_w.sum())} non-finite or negative skin weight(s)")

    override = binding.GetJointsAttr().Get()
    if override:
        remap = np.array([ctx.skel_joint_tokens.get(str(tok), -1) for tok in override], dtype=np.int64)
        oob_local = (j_arr < 0) | (j_arr >= len(remap))
        safe_local = np.where(oob_local, 0, j_arr)
        mapped = np.where(oob_local, -1, remap[safe_local]) if len(remap) > 0 else np.full_like(j_arr, -1)
        bad_override = (w_arr > 0.0) & (mapped < 0)
        if bool(bad_override.any()):
            w_arr = np.where(bad_override, 0.0, w_arr)
            ctx.report["losses"].append(
                f"{subject}: zeroed {int(bad_override.sum())} skin influence(s) "
                "referencing unknown/OOB override joint(s)"
            )
        j_arr = np.where(w_arr > 0.0, mapped, 0)

    n_joints = len(ctx.skel_joint_names)
    bad_joint = (w_arr > 0.0) & ((j_arr < 0) | (j_arr >= n_joints))
    if bool(bad_joint.any()):
        w_arr = np.where(bad_joint, 0.0, w_arr)
        ctx.report["losses"].append(
            f"{subject}: zeroed {int(bad_joint.sum())} skin influence(s) with out-of-range joint index"
        )
    j_arr = np.where(w_arr > 0.0, j_arr, 0)

    sums = w_arr.sum(axis=1)
    nonzero = sums > 0.0
    need_norm = nonzero & (np.abs(sums - 1.0) > _WEIGHT_NORM_TOL)
    if bool(need_norm.any()):
        w_arr = w_arr.copy()
        w_arr[need_norm] /= sums[need_norm, np.newaxis]
        ctx.report["losses"].append(f"{subject}: renormalized skin weights on {int(need_norm.sum())} vertex row(s)")
    if bool((~nonzero).any()):
        ctx.report["warnings"].append(f"{subject}: {int((~nonzero).sum())} vertex row(s) have zero total skin weight")
    return j_arr.astype(np.uint16), w_arr.astype(np.float32)


def _read_skin(
    ctx: _StageContext, binding: Any, n_points: int, subject: str
) -> tuple[NDArray[np.uint16] | None, NDArray[np.float32] | None]:
    if ctx.skel_prim is None or not ctx.skel_joint_names:
        return None, None
    extracted = _extract_raw_skin_arrays(binding, n_points, subject, ctx.report)
    if extracted is None:
        return None, None
    return _remap_and_sanitize_skin(ctx, binding, extracted[0], extracted[1], subject)


def _read_single_morph(
    bs: Any,
    tok: str,
    target: tuple[int, NDArray[np.float64]],
    subject: str,
    report: dict[str, list[str]],
) -> tuple[NDArray[np.float32] | None, bool]:
    n_points, linear_world = target
    raw_offsets = bs.GetOffsetsAttr().Get()
    if raw_offsets is None:
        return None, False
    transformed = (np.asarray(raw_offsets, dtype=np.float64).reshape(-1, _VEC3_LEN) @ linear_world.T).astype(np.float32)
    raw_idx = bs.GetPointIndicesAttr().Get()
    if raw_idx is not None:
        idx_arr = np.asarray(raw_idx, dtype=np.int64).reshape(-1)
        if len(idx_arr) != len(transformed):
            report["losses"].append(
                f"{subject}: skipped morph {tok!r} (pointIndices len {len(idx_arr)} != offsets len {len(transformed)})"
            )
            return None, False
        valid = (idx_arr >= 0) & (idx_arr < n_points)
        if not bool(valid.all()):
            bad = int((~valid).sum())
            report["losses"].append(f"{subject}: dropped {bad} out-of-range pointIndices in morph {tok!r}")
        dense = np.zeros((n_points, _VEC3_LEN), dtype=np.float32)
        dense[idx_arr[valid]] = transformed[valid]
    elif len(transformed) != n_points:
        report["losses"].append(
            f"{subject}: skipped morph {tok!r} (dense offsets len {len(transformed)} != point count {n_points})"
        )
        return None, False
    else:
        dense = transformed

    inbetweens = bs.GetInbetweens()
    if inbetweens:
        report["losses"].append(f"{subject}: dropped {len(inbetweens)} in-between blendshape(s) on morph {tok!r}")
    norm_off = bs.GetNormalOffsetsAttr().Get()
    has_norm_off = norm_off is not None and len(norm_off) > 0
    return dense, has_norm_off


def _read_morphs(
    ctx: _StageContext,
    binding: Any,
    n_points: int,
    linear_world: NDArray[np.float64],
    subject: str,
) -> dict[str, NDArray[np.float32]]:
    morphs: dict[str, NDArray[np.float32]] = {}
    bs_tokens = binding.GetBlendShapesAttr().Get()
    bs_targets = binding.GetBlendShapeTargetsRel().GetTargets()
    if not (bs_tokens and bs_targets):
        return morphs
    dropped_normal_offsets = 0
    for tok, target_path in zip(bs_tokens, bs_targets, strict=False):
        bs_prim = ctx.stage.GetPrimAtPath(target_path)
        if not bs_prim or not bs_prim.IsValid():
            continue
        dense, has_norm_off = _read_single_morph(
            ctx.pxr.usd_skel.BlendShape(bs_prim), str(tok), (n_points, linear_world), subject, ctx.report
        )
        if dense is not None:
            morphs[str(tok)] = dense
            dropped_normal_offsets += int(has_norm_off)
    if dropped_normal_offsets > 0:
        ctx.report["losses"].append(f"{subject}: dropped morph normal offsets on {dropped_normal_offsets} morph(s)")
    return morphs


def _read_normals(
    mesh: Any, pv_api: Any, topo: _MeshTopo, normal_mat: NDArray[np.float64]
) -> NDArray[np.float32] | None:
    raw_normals = mesh.GetNormalsAttr().Get()
    if raw_normals is not None and len(raw_normals) > 0:
        expanded = _expand_to_corners(
            np.asarray(raw_normals, dtype=np.float32).reshape(-1, _VEC3_LEN),
            str(mesh.GetNormalsInterpolation()),
            topo,
        )
        return _transform_normals(expanded, normal_mat) if expanded is not None else None
    n_pv = pv_api.GetPrimvar("normals")
    if n_pv and n_pv.HasAuthoredValue() and (n_flat := n_pv.ComputeFlattened()) is not None:
        expanded = _expand_to_corners(
            np.asarray(n_flat, dtype=np.float32).reshape(-1, _VEC3_LEN),
            str(n_pv.GetInterpolation()),
            topo,
        )
        return _transform_normals(expanded, normal_mat) if expanded is not None else None
    return None


def _read_corner_primvar(
    pv_api: Any, name: str, topo: _MeshTopo, width: int | None = None
) -> NDArray[np.float32] | None:
    pv = pv_api.GetPrimvar(name)
    if not pv or not pv.HasAuthoredValue():
        return None
    flat = pv.ComputeFlattened()
    if flat is None:
        return None
    arr = np.asarray(flat, dtype=np.float32)
    if width is not None:
        arr = arr.reshape(-1, width)
    return _expand_to_corners(arr, str(pv.GetInterpolation()), topo)


def _read_vertex_primvar(
    pv_api: Any, name: str, n_points: int, dtype: Any, tail: tuple[int, ...] = ()
) -> NDArray[Any] | None:
    pv = pv_api.GetPrimvar(name)
    if not pv or not pv.HasAuthoredValue():
        return None
    flat = pv.ComputeFlattened()
    if flat is None:
        return None
    arr = np.asarray(flat, dtype=dtype).reshape(-1, *tail)
    return arr if len(arr) == n_points else None


def _read_face_ids(pv_api: Any, topo: _MeshTopo) -> NDArray[np.uint64] | None:
    fid_pv = pv_api.GetPrimvar("kata:faceId")
    if not fid_pv or not fid_pv.HasAuthoredValue():
        return None
    fid_flat = fid_pv.ComputeFlattened()
    if fid_flat is None:
        return None
    fids = np.asarray(fid_flat, dtype=np.uint64).reshape(-1)
    if len(fids) != topo.raw_face_count:
        return None
    return fids[topo.face_keep] if topo.face_keep is not None else fids


def _read_mesh_primvars(
    mesh: Any,
    topo: _MeshTopo,
    xform: tuple[NDArray[np.float64], NDArray[np.float64], bool],
    subject: str,
    ctx: _StageContext,
) -> dict[str, Any]:
    m_world, normal_mat, det_neg = xform
    pv_api = ctx.pxr.usd_geom.PrimvarsAPI(mesh)
    all_primvars = pv_api.GetPrimvars()

    normals = _read_normals(mesh, pv_api, topo, normal_mat)
    uvs, consumed_uvs = _read_uv_primvars(all_primvars, topo, subject, ctx.report)
    corner_color, point_color = _read_display_color(pv_api, topo)

    tan_exp = _read_corner_primvar(pv_api, "tangents", topo)
    tangents = _transform_tangents(tan_exp, m_world[:3, :3], det_neg=det_neg) if tan_exp is not None else None

    sn_exp = _read_corner_primvar(pv_api, "kata:shadingNormal", topo, width=_VEC3_LEN)
    shading_normal = _transform_normals(sn_exp, normal_mat) if sn_exp is not None else None

    flow = _read_corner_primvar(pv_api, "kata:flow", topo, width=_VEC2_LEN)
    rest_raw = _read_vertex_primvar(pv_api, "rest", topo.n_points, np.float64, (_VEC3_LEN,))
    rest = (rest_raw @ m_world[:3, :3].T + m_world[:3, 3]).astype(np.float32) if rest_raw is not None else None
    outline_n_raw = _read_vertex_primvar(pv_api, "kata:outlineNormal", topo.n_points, np.float32, (_VEC3_LEN,))
    outline_normal = _transform_normals(outline_n_raw, normal_mat) if outline_n_raw is not None else None

    for pv in all_primvars:
        pv_name = pv.GetPrimvarName()
        if pv_name not in _KNOWN_PRIMVARS and pv_name not in consumed_uvs and pv.HasAuthoredValue():
            ctx.report["losses"].append(f"{subject}: dropped unsupported primvar {pv_name!r}")

    return {
        "point_ids": _read_vertex_primvar(pv_api, "kata:pointId", topo.n_points, np.uint64),
        "face_ids": _read_face_ids(pv_api, topo),
        "normals": normals,
        "shading_normal": shading_normal,
        "uvs": uvs,
        "corner_color": corner_color,
        "point_color": point_color,
        "tangents": tangents,
        "flow": flow,
        "rest": rest,
        "outline_normal": outline_normal,
        "outline_width": _read_vertex_primvar(pv_api, "kata:outlineWidth", topo.n_points, np.float32),
    }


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
    filtered = _filter_valid_faces(counts_i64, indices_i64, len(points_raw), subject, ctx.report)
    if filtered is None:
        return None
    face_counts, face_indices, face_keep, corner_keep = filtered

    binding = pxr.usd_skel.BindingAPI(prim) if prim.HasAPI(pxr.usd_skel.BindingAPI) else None
    m_world, normal_mat, det_neg = _read_mesh_world_transform(ctx, prim, binding)
    points = (points_raw @ m_world[:3, :3].T + m_world[:3, 3]).astype(np.float32)

    flip_winding = bool(mesh.GetOrientationAttr().Get() == pxr.usd_geom.Tokens.leftHanded) ^ det_neg
    corner_perm = _flip_corner_perm(face_counts) if flip_winding else None
    if flip_winding:
        face_indices = face_indices[corner_perm]
        ctx.report["warnings"].append(f"{subject}: flipped polygon winding to maintain right-handed outward normals")

    topo = _MeshTopo(
        len(points_raw),
        len(face_counts),
        len(counts_i64),
        face_counts,
        face_indices,
        face_keep,
        corner_keep,
        corner_perm,
    )
    primvar_cols = _read_mesh_primvars(mesh, topo, (m_world, normal_mat, det_neg), subject, ctx)
    crease_edges, crease_sharp = _read_creases(mesh, topo.n_points, subject, ctx.report)
    corner_sharp = _read_corner_sharpness(mesh, topo.n_points)
    old_to_new = {int(old): new for new, old in enumerate(face_keep)} if face_keep is not None else None
    regions = _read_region_subsets(ctx, mesh, topo, old_to_new)
    mat_names, face_materials = _read_material_subsets(ctx, mesh, topo, old_to_new)
    skin_joints, skin_weights = (
        _read_skin(ctx, binding, topo.n_points, subject) if binding is not None else (None, None)
    )
    morphs = _read_morphs(ctx, binding, topo.n_points, m_world[:3, :3], subject) if binding is not None else {}

    if mesh.GetPointsAttr().GetNumTimeSamples() > 1:
        ctx.report["losses"].append(f"{subject}: dropped point animation time samples (kept default/first sample)")

    return {
        "points": points,
        "face_counts": face_counts,
        "face_indices": face_indices,
        **primvar_cols,
        "crease_edges": crease_edges,
        "crease_sharpness": crease_sharp,
        "corner_sharpness": corner_sharp,
        "material_names": mat_names,
        "face_materials": face_materials,
        "regions": regions,
        "skin_joints": skin_joints,
        "skin_weights": skin_weights,
        "morphs": morphs,
        "joints": ctx.skel_joint_names if skin_joints is not None else None,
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


def _collect_stage_prims(stage: Any, report: dict[str, list[str]]) -> tuple[list[Any], list[Any], list[Any]]:
    mesh_prims: list[Any] = []
    mat_prims: list[Any] = []
    skel_prims: list[Any] = []
    dropped_counts: dict[str, int] = {}
    for prim in stage.Traverse():
        type_name = str(prim.GetTypeName())
        if type_name == "Mesh":
            mesh_prims.append(prim)
        elif type_name == "Material":
            mat_prims.append(prim)
        elif type_name == "Skeleton":
            skel_prims.append(prim)
        elif type_name not in _SUPPORTED_TYPES:
            dropped_counts[type_name] = dropped_counts.get(type_name, 0) + 1
    for type_name, count in sorted(dropped_counts.items()):
        report["losses"].append(f"USD: dropped {count} {type_name} prim(s)")
    return mesh_prims, mat_prims, skel_prims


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
    mesh_prims, mat_prims, skel_prims = _collect_stage_prims(stage, report)

    skeleton: dict[str, Any] | None = None
    skel_prim: Any | None = None
    skel_world_col = np.eye(4, dtype=np.float64)
    skel_joint_tokens: dict[str, int] = {}
    skel_joint_names: list[str] = []
    if skel_prims:
        if len(skel_prims) > 1:
            report["losses"].append(f"USD: stage contains {len(skel_prims)} Skeleton prims; kept the first")
        skel_prim = skel_prims[0]
        skel_world_col = _mat4d_to_col(xform_cache.GetLocalToWorldTransform(skel_prim))
        parsed = _read_skeleton(pxr, skel_prim, skel_world_col, (axis_rot, meters_per_unit), report)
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
    parts: dict[str, dict[str, Any]] = {}
    taken_parts: set[str] = set()
    for prim in mesh_prims:
        part_name = _part_name_for_prim(prim, taken_parts)
        if (mesh_data := _read_mesh(ctx, prim, part_name)) is not None:
            parts[part_name] = mesh_data

    return {
        "parts": parts,
        "skeleton": skeleton,
        "materials": materials,
        "textures": collector.textures,
        "report": report,
    }
