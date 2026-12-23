"""OpenUSD `UsdGeom.Mesh` reader helpers: topology filtering, primvars, UVs, creases, and subsets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.kernels.usd._pxr import PxrModules

_MIN_POLY_SIDES = 3
_VEC2_LEN = 2
_VEC3_LEN = 3
_VEC4_LEN = 4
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
        "kata:outlineZ",
        "kata:shadingNormal",
        "skel:jointIndices",
        "skel:jointWeights",
        "skel:geomBindTransform",
    }
)


@dataclass(frozen=True, slots=True)
class MeshTopo:
    """Validated polygon topology and optional face/corner filter maps for a USD mesh."""

    n_points: int
    n_faces: int
    raw_face_count: int
    raw_corner_count: int
    face_counts: NDArray[np.uint32]
    face_indices: NDArray[np.uint32]
    face_keep: NDArray[np.intp] | None
    corner_keep: NDArray[np.intp] | None
    corner_perm: NDArray[np.intp] | None


def flip_corner_perm(face_counts: NDArray[np.uint32]) -> NDArray[np.intp]:
    """Corner permutation that reverses each polygon's winding while keeping corner 0 first."""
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


def _expand_to_corners(values: NDArray[Any], interp: str, topo: MeshTopo) -> NDArray[Any] | None:
    out: NDArray[Any] | None = None
    if interp == "faceVarying":
        if len(values) != topo.raw_corner_count:
            return None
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


def filter_valid_faces(
    raw_counts: NDArray[np.int64],
    raw_indices: NDArray[np.int64],
    n_points: int,
    subject: str,
    report: dict[str, list[str]],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.intp] | None, NDArray[np.intp] | None] | None:
    """Validate face vertex counts and indices, dropping degenerate or out-of-range faces."""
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


def _read_uv_array(pv: Any, topo: MeshTopo) -> NDArray[np.float32] | None:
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
    topo: MeshTopo,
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


def _read_display_color(pv_api: Any, topo: MeshTopo) -> tuple[NDArray[np.float32] | None, NDArray[np.float32] | None]:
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


def read_creases(
    mesh: Any, n_points: int, subject: str, report: dict[str, list[str]]
) -> tuple[NDArray[np.uint32] | None, NDArray[np.float32] | None]:
    """Read subdivision crease edge pairs and sharpnesses from a USD mesh."""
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


def read_seams(mesh: Any, n_points: int, subject: str, report: dict[str, list[str]]) -> NDArray[np.uint32] | None:
    """Read `kata:seamEdges` vertex index pairs from a USD mesh."""
    attr = mesh.GetPrim().GetAttribute("kata:seamEdges")
    if not attr or not attr.HasAuthoredValue():
        return None
    raw = attr.Get()
    if raw is None or len(raw) == 0:
        return None
    pairs = np.asarray(raw, dtype=np.int64).reshape(-1, _VEC2_LEN)
    valid_list: list[tuple[int, int]] = []
    dropped = 0
    for u_raw, v_raw in pairs:
        u, v = int(u_raw), int(v_raw)
        if 0 <= u < n_points and 0 <= v < n_points and u != v:
            valid_list.append((u, v))
        else:
            dropped += 1
    if dropped > 0:
        report["losses"].append(f"{subject}: dropped {dropped} seam edge(s) with invalid vertex indices")
    if not valid_list:
        return None
    return np.asarray(valid_list, dtype=np.uint32)


def read_corner_sharpness(mesh: Any, n_points: int) -> NDArray[np.float32] | None:
    """Read per-vertex subdivision corner sharpnesses from a USD mesh."""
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


def _read_normals(
    mesh: Any, pv_api: Any, topo: MeshTopo, normal_mat: NDArray[np.float64]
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
    pv_api: Any, name: str, topo: MeshTopo, width: int | None = None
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


def _read_face_ids(pv_api: Any, topo: MeshTopo) -> NDArray[np.uint64] | None:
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


def read_mesh_primvars(  # noqa: PLR0913
    pxr: PxrModules,
    mesh: Any,
    topo: MeshTopo,
    *,
    xform: tuple[NDArray[np.float64], NDArray[np.float64], bool],
    subject: str,
    report: dict[str, list[str]],
) -> dict[str, Any]:
    """Read standard and `kata:*` vertex/corner/face primvars from a USD mesh."""
    m_world, normal_mat, det_neg = xform
    pv_api = pxr.usd_geom.PrimvarsAPI(mesh)
    all_primvars = pv_api.GetPrimvars()

    normals = _read_normals(mesh, pv_api, topo, normal_mat)
    uvs, consumed_uvs = _read_uv_primvars(all_primvars, topo, subject, report)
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
            report["losses"].append(f"{subject}: dropped unsupported primvar {pv_name!r}")

    point_ids = _read_vertex_primvar(pv_api, "kata:pointId", topo.n_points, np.uint64)
    if point_ids is not None and len(np.unique(point_ids)) != len(point_ids):
        report["losses"].append(f"{subject}: duplicate kata:pointId values; synthesized unique point IDs")
        point_ids = None

    face_ids = _read_face_ids(pv_api, topo)
    if face_ids is not None and len(np.unique(face_ids)) != len(face_ids):
        report["losses"].append(f"{subject}: duplicate kata:faceId values; synthesized unique face IDs")
        face_ids = None

    return {
        "point_ids": point_ids,
        "face_ids": face_ids,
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
        "outline_z": _read_vertex_primvar(pv_api, "kata:outlineZ", topo.n_points, np.float32),
    }


_CURVE_KNOWN_PRIMVARS = frozenset(
    {
        "displayColor",
        "displayOpacity",
        "rest",
        "kata:pointId",
        "curve_normal",
        "skel:jointIndices",
        "skel:jointWeights",
        "skel:geomBindTransform",
    }
)
_CURVE_EXTRA_POINT_PRIMVARS = frozenset({"guide_index", "guide_weight"})
_MIN_CURVE_VERTS = 2


def _expand_curve_values(
    raw: Any,
    interp: str,
    raw_counts: NDArray[np.int64],
    n_raw_points: int,
    vert_keep: NDArray[np.intp] | None,
) -> NDArray[Any] | None:
    arr = np.asarray(raw)
    if arr.dtype.kind == "O":
        arr = np.asarray([str(item) for item in raw])
    out: NDArray[Any] | None = None
    if interp in ("vertex", "varying"):
        if len(arr) == n_raw_points:
            out = arr if vert_keep is None else arr[vert_keep]
    elif interp == "uniform":
        if len(arr) == len(raw_counts):
            expanded = np.repeat(arr, raw_counts, axis=0)
            out = expanded if vert_keep is None else expanded[vert_keep]
    elif interp == "constant" and len(arr) > 0:
        n_out = n_raw_points if vert_keep is None else len(vert_keep)
        out = np.broadcast_to(arr[0], (n_out, *arr.shape[1:])).copy()
    return out


def _read_curve_edge_attrs(
    prim: Any,
    edge_keep: NDArray[np.intp] | None,
    n_raw_edges: int,
) -> dict[str, NDArray[Any]]:
    edge_attrs: dict[str, NDArray[Any]] = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if not name.startswith("kata:edge:") or not attr.HasAuthoredValue():
            continue
        raw = attr.Get()
        if raw is None:
            continue
        arr = np.asarray(raw)
        if arr.dtype.kind == "O":
            arr = np.asarray([str(item) for item in raw])
        if len(arr) == n_raw_edges:
            col_name = name.removeprefix("kata:edge:")
            edge_attrs[col_name] = arr if edge_keep is None else arr[edge_keep]
    return edge_attrs


def _read_curve_edges_and_regions(
    prim: Any,
    kept_counts: NDArray[np.int64],
    edge_keep: NDArray[np.intp] | None,
    n_raw_edges: int,
) -> tuple[NDArray[np.uint32], dict[str, NDArray[np.bool_]], dict[str, NDArray[Any]]]:
    n_edges = int(np.sum(kept_counts - 1)) if len(kept_counts) else 0
    edges = np.empty((n_edges, _VEC2_LEN), dtype=np.uint32)
    v_off = 0
    e_off = 0
    for count in kept_counts:
        c = int(count)
        seg = c - 1
        starts = np.arange(v_off, v_off + seg, dtype=np.uint32)
        edges[e_off : e_off + seg, 0] = starts
        edges[e_off : e_off + seg, 1] = starts + np.uint32(1)
        v_off += c
        e_off += seg

    edge_regions: dict[str, NDArray[np.bool_]] = {}
    names_attr = prim.GetAttribute("kata:edgeRegionNames")
    if names_attr and names_attr.HasAuthoredValue():
        names = list(names_attr.Get() or ())
        for idx, reg_name in enumerate(names):
            reg_attr = prim.GetAttribute(f"kata:edgeRegion_{idx}")
            if not reg_attr or not reg_attr.HasAuthoredValue():
                continue
            raw_flags = np.asarray(reg_attr.Get(), dtype=bool).reshape(-1)
            if len(raw_flags) == n_raw_edges:
                edge_regions[str(reg_name)] = raw_flags if edge_keep is None else raw_flags[edge_keep]

    return edges, edge_regions, _read_curve_edge_attrs(prim, edge_keep, n_raw_edges)


def _deduplicate_curve_vertices(
    point_ids: NDArray[np.uint64],
    edge_points: NDArray[np.uint32],
) -> tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.uint32]]:
    seen: dict[int, int] = {}
    unique_rows: list[int] = []
    remap = np.empty(len(point_ids), dtype=np.uint32)
    for row, raw_pid in enumerate(point_ids):
        pid = int(raw_pid)
        mapped = seen.get(pid)
        if mapped is None:
            mapped = len(unique_rows)
            seen[pid] = mapped
            unique_rows.append(row)
        remap[row] = np.uint32(mapped)
    unique_idx = np.asarray(unique_rows, dtype=np.intp)
    return unique_idx, point_ids[unique_idx], remap[edge_points]


@dataclass(frozen=True, slots=True)
class _CurveLayout:
    raw_counts: NDArray[np.int64]
    kept_counts: NDArray[np.int64]
    n_raw_points: int
    n_raw_edges: int
    vert_keep: NDArray[np.intp] | None
    edge_keep: NDArray[np.intp] | None


def _build_curve_layout(
    counts_i64: NDArray[np.int64],
    n_raw_points: int,
    subject: str,
    report: dict[str, list[str]],
) -> _CurveLayout | None:
    if bool((counts_i64 < 0).any()) or int(counts_i64.sum()) != n_raw_points:
        report["losses"].append(f"{subject}: curveVertexCounts sum does not match points length; skipped")
        return None
    valid_curve = counts_i64 >= _MIN_CURVE_VERTS
    dropped = int((~valid_curve).sum())
    if dropped > 0:
        report["losses"].append(f"{subject}: dropped {dropped} degenerate curve(s) with fewer than 2 vertices")
    n_raw_edges = int(np.maximum(counts_i64 - 1, 0).sum())
    if bool(valid_curve.all()):
        return _CurveLayout(counts_i64, counts_i64, n_raw_points, n_raw_edges, None, None)
    return _CurveLayout(
        counts_i64,
        counts_i64[valid_curve],
        n_raw_points,
        n_raw_edges,
        np.flatnonzero(np.repeat(valid_curve, counts_i64)),
        np.flatnonzero(np.repeat(valid_curve, np.maximum(counts_i64 - 1, 0))),
    )


def _read_typed_curve_primvar(
    pv_api: Any,
    name: str,
    layout: _CurveLayout,
    dtype: Any,
    tail: tuple[int, ...] = (),
) -> NDArray[Any] | None:
    pv = pv_api.GetPrimvar(name)
    if not pv or not pv.HasAuthoredValue() or (flat := pv.ComputeFlattened()) is None:
        return None
    raw = np.asarray(flat, dtype=dtype).reshape(-1, *tail)
    return _expand_curve_values(
        raw, str(pv.GetInterpolation()), layout.raw_counts, layout.n_raw_points, layout.vert_keep
    )


def _read_curve_display_color(pv_api: Any, layout: _CurveLayout) -> NDArray[np.float32] | None:
    col_pv = pv_api.GetPrimvar("displayColor")
    if not col_pv or not col_pv.HasAuthoredValue() or (col_flat := col_pv.ComputeFlattened()) is None:
        return None
    rgb_raw = np.asarray(col_flat, dtype=np.float32).reshape(-1, _VEC3_LEN)
    interp = str(col_pv.GetInterpolation())
    alpha = _read_opacity_for_color(pv_api, interp, len(rgb_raw))
    combined = np.column_stack([rgb_raw, alpha]).astype(np.float32) if alpha is not None else rgb_raw
    exp = _expand_curve_values(combined, interp, layout.raw_counts, layout.n_raw_points, layout.vert_keep)
    return exp.astype(np.float32) if exp is not None else None


def _read_curve_primvars(
    pv_api: Any,
    layout: _CurveLayout,
    xform: tuple[NDArray[np.float64], NDArray[np.float64]],
    subject: str,
    report_and_edges: tuple[dict[str, list[str]], set[str]],
) -> dict[str, Any]:
    m_world, normal_mat = xform
    report, mirrored_edge = report_and_edges
    pid = _read_typed_curve_primvar(pv_api, "kata:pointId", layout, np.uint64)
    rest_raw = _read_typed_curve_primvar(pv_api, "rest", layout, np.float64, (_VEC3_LEN,))
    cn_raw = _read_typed_curve_primvar(pv_api, "curve_normal", layout, np.float32, (_VEC3_LEN,))

    curve_attrs: dict[str, NDArray[Any]] = {}
    for pv in pv_api.GetPrimvars():
        pv_name = pv.GetPrimvarName()
        if not pv.HasAuthoredValue() or pv_name in _CURVE_KNOWN_PRIMVARS:
            continue
        if not (pv_name.startswith("curve_") or pv_name in _CURVE_EXTRA_POINT_PRIMVARS):
            report["losses"].append(f"{subject}: dropped unsupported primvar {pv_name!r}")
            continue
        if pv_name in mirrored_edge and str(pv.GetInterpolation()) == "uniform":
            continue
        if (flat := pv.ComputeFlattened()) is not None:
            exp = _expand_curve_values(
                flat, str(pv.GetInterpolation()), layout.raw_counts, layout.n_raw_points, layout.vert_keep
            )
            if exp is not None:
                curve_attrs[pv_name] = exp

    return {
        "point_ids": pid.astype(np.uint64) if pid is not None else None,
        "rest": (rest_raw @ m_world[:3, :3].T + m_world[:3, 3]).astype(np.float32) if rest_raw is not None else None,
        "curve_normal": _transform_normals(cn_raw, normal_mat) if cn_raw is not None else None,
        "point_color": _read_curve_display_color(pv_api, layout),
        "curve_attrs": curve_attrs,
    }


def _read_curve_widths(curves: Any, layout: _CurveLayout, linear: NDArray[np.float64]) -> NDArray[np.float32] | None:
    raw_widths = curves.GetWidthsAttr().Get()
    if raw_widths is None or len(raw_widths) == 0:
        return None
    w_exp = _expand_curve_values(
        np.asarray(raw_widths, dtype=np.float32).reshape(-1),
        str(curves.GetWidthsInterpolation()),
        layout.raw_counts,
        layout.n_raw_points,
        layout.vert_keep,
    )
    if w_exp is None:
        return None
    scale = float(np.mean(np.linalg.norm(linear, axis=0)))
    return (w_exp.astype(np.float64) * scale).astype(np.float32)


def _apply_curve_dedup(data: dict[str, Any]) -> NDArray[np.intp] | None:
    point_ids = data["point_ids"]
    if point_ids is None or len(np.unique(point_ids)) == len(point_ids):
        return None
    unique_rows, dedup_ids, dedup_edges = _deduplicate_curve_vertices(point_ids, data["edge_points"])
    data["point_ids"] = dedup_ids
    data["edge_points"] = dedup_edges
    for key in ("points", "curve_width", "curve_normal", "point_color", "rest"):
        if data[key] is not None:
            data[key] = data[key][unique_rows]
    data["curve_attrs"] = {k: v[unique_rows] for k, v in data["curve_attrs"].items()}
    return unique_rows


def read_basis_curves(
    pxr: PxrModules,
    prim: Any,
    *,
    xform: tuple[NDArray[np.float64], NDArray[np.float64]],
    subject: str,
    report: dict[str, list[str]],
) -> tuple[dict[str, Any], NDArray[np.intp] | None] | None:
    """Read a `UsdGeom.BasisCurves` prim into plain NumPy arrays (edge-curve topology + curve_* primvars)."""
    curves = pxr.usd_geom.BasisCurves(prim)
    raw_points = curves.GetPointsAttr().Get()
    raw_counts = curves.GetCurveVertexCountsAttr().Get()
    if raw_points is None or raw_counts is None:
        report["losses"].append(f"{subject}: missing points or curveVertexCounts; skipped")
        return None

    points_raw = np.asarray(raw_points, dtype=np.float64).reshape(-1, _VEC3_LEN)
    layout = _build_curve_layout(np.asarray(raw_counts, dtype=np.int64).reshape(-1), len(points_raw), subject, report)
    if layout is None:
        return None

    m_world, _ = xform
    kept_pts_raw = points_raw if layout.vert_keep is None else points_raw[layout.vert_keep]
    points = (kept_pts_raw @ m_world[:3, :3].T + m_world[:3, 3]).astype(np.float32)
    edge_points, edge_regions, edge_attrs = _read_curve_edges_and_regions(
        prim, layout.kept_counts, layout.edge_keep, layout.n_raw_edges
    )
    pv_cols = _read_curve_primvars(
        pxr.usd_geom.PrimvarsAPI(curves),
        layout,
        xform,
        subject,
        (report, set(edge_attrs)),
    )

    if curves.GetPointsAttr().GetNumTimeSamples() > 1:
        report["losses"].append(f"{subject}: dropped point animation time samples (kept default/first sample)")

    data: dict[str, Any] = {
        "kind": "curves",
        "points": points,
        "face_counts": np.empty(0, dtype=np.uint32),
        "face_indices": np.empty(0, dtype=np.uint32),
        "face_ids": np.empty(0, dtype=np.uint64),
        "edge_points": edge_points,
        "edge_regions": edge_regions,
        "edge_attrs": edge_attrs,
        "curve_width": _read_curve_widths(curves, layout, m_world[:3, :3]),
        **pv_cols,
    }
    dedup_rows = _apply_curve_dedup(data)
    if layout.vert_keep is not None and dedup_rows is not None:
        raw_keep_rows: NDArray[np.intp] | None = layout.vert_keep[dedup_rows]
    elif layout.vert_keep is not None:
        raw_keep_rows = layout.vert_keep
    else:
        raw_keep_rows = dedup_rows
    return data, raw_keep_rows
