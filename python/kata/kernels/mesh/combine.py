"""Pure-array multi-part mesh attribute concatenation and metadata unification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.kernels import normals as normals_kernel
from kata.kernels.mesh.topology import TRIANGLE, ensure_unique_u64, same_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables
    from kata.kernels.mesh.weld import WeldResult

    type SkinRemapFn = Callable[
        [NDArray[np.uint16], NDArray[np.float32], tuple[str, ...], tuple[str, ...], str],
        NDArray[np.uint16],
    ]
    type SynthesizeNormalsFn = Callable[[int], NDArray[np.float32]]

type WholePolicy = Literal["all_equal", "single_or_equal"]

MIN_COMBINE_PARTS = 2
_UV_DIM = 2
_TANGENT4_DIM = 4
_UNIT_NORM_EPS = 1e-8
_DEFAULT_UP_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_FALLBACK_NORMAL = np.array([0.0, 1.0, 0.0], dtype=np.float32)
_FALLBACK_TANGENT3 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_DISCRETE_ID_COLS = frozenset({"curve_group", "curve_structure", "curve_index"})
_DISCRETE_SENTINEL_COLS = _DISCRETE_ID_COLS | frozenset({"curve_member", "curve_bundle_role"})
_UNSIGNED_INT32_MAX_ITEMSIZE = 4


@dataclass(frozen=True, slots=True)
class CombineContext:
    """Ordered input parts, warning collector, and adapter callbacks for multi-part assembly."""

    names: list[str]
    tables: list[MeshTables]
    warnings: list[str]
    remap_skin_joints: SkinRemapFn
    synthesize_normals: SynthesizeNormalsFn


@dataclass(slots=True)
class _EdgeTable:
    attr_meta: dict[str, tuple[tuple[int, ...], np.dtype[Any]]]
    part_tags: tuple[str, ...]
    edge_index: dict[tuple[int, int], int]
    edge_pairs: list[tuple[int, int]]
    attr_rows: dict[str, list[Any]]
    edge_diffs: dict[str, int]


def validate_combine_params(
    part_names: Sequence[str],
    weld_tolerance_m: float | None,
    order: Sequence[str] | None,
) -> tuple[list[str], float | None]:
    """Validate `weld_tolerance_m` and deterministic part ordering."""
    tol: float | None = None
    if weld_tolerance_m is not None:
        if isinstance(weld_tolerance_m, bool | np.bool_) or not isinstance(
            weld_tolerance_m, int | float | np.integer | np.floating
        ):
            message = f"weld_tolerance_m must be a finite real number >= 0.0, got {type(weld_tolerance_m).__name__}"
            raise TypeError(message)
        tol = float(weld_tolerance_m)
        if not math.isfinite(tol) or tol < 0.0:
            message = f"weld_tolerance_m must be finite and >= 0.0, got {weld_tolerance_m}"
            raise ValueError(message)
    if order is None:
        return sorted(part_names), tol
    order_list = list(order)
    if len(order_list) != len(part_names) or set(order_list) != set(part_names):
        message = f"order {order_list!r} must contain every part name exactly once: {sorted(part_names)}"
        raise ValueError(message)
    return order_list, tol


def _table_of(tables: MeshTables, element: Literal["point", "corner", "face", "edge"]) -> Mapping[str, Any]:
    if element == "point":
        return tables.point
    if element == "corner":
        return tables.corner
    if element == "face":
        return tables.face
    return tables.edge


def _signed_id_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    if np.issubdtype(dtype, np.signedinteger):
        return dtype
    if np.issubdtype(dtype, np.unsignedinteger):
        return np.dtype(np.int64) if dtype.itemsize >= _UNSIGNED_INT32_MAX_ITEMSIZE else np.dtype(np.int32)
    return dtype


def compute_discrete_id_offsets(tables_list: Sequence[MeshTables]) -> dict[str, list[int]]:
    """Compute per-part non-negative offsets so discrete group/structure ID columns never collide across parts."""
    present = sorted(
        {col for t in tables_list for table in (t.point, t.face, t.edge) for col in table if col in _DISCRETE_ID_COLS}
    )
    offsets_by_col: dict[str, list[int]] = {}
    for col in present:
        used: set[int] = set()
        next_id = 0
        part_offsets: list[int] = []
        for t in tables_list:
            part_vals: set[int] = set()
            for table in (t.point, t.face, t.edge):
                if col in table:
                    arr = np.asarray(table[col])
                    if np.issubdtype(arr.dtype, np.integer) and arr.size > 0:
                        nonneg = arr[arr >= 0]
                        if nonneg.size > 0:
                            part_vals.update(int(v) for v in np.unique(nonneg))
            if not part_vals:
                part_offsets.append(0)
                continue
            shift = next_id - min(part_vals) if (part_vals & used) else 0
            part_offsets.append(shift)
            shifted = {v + shift for v in part_vals}
            used.update(shifted)
            next_id = max(next_id, max(shifted) + 1)
        offsets_by_col[col] = part_offsets
    return offsets_by_col


def _concat_union_column(
    tables_list: Sequence[MeshTables],
    element: Literal["point", "corner", "face", "edge"],
    col_name: str,
    counts: Sequence[int],
    discrete_offsets: Mapping[str, Sequence[int]] | None = None,
) -> NDArray[Any]:
    sample = next(_table_of(t, element)[col_name] for t in tables_list if col_name in _table_of(t, element))
    tail = sample.shape[1:]
    is_sentinel = col_name in _DISCRETE_SENTINEL_COLS and np.issubdtype(sample.dtype, np.integer)
    is_offset_id = col_name in _DISCRETE_ID_COLS and np.issubdtype(sample.dtype, np.integer)
    dtype = _signed_id_dtype(sample.dtype) if is_sentinel else sample.dtype
    offsets = (
        discrete_offsets[col_name]
        if is_offset_id and discrete_offsets is not None and col_name in discrete_offsets
        else [0] * len(tables_list)
    )
    chunks: list[NDArray[Any]] = []
    for t, count, shift in zip(tables_list, counts, offsets, strict=True):
        table = _table_of(t, element)
        if col_name in table:
            arr = table[col_name]
            if arr.shape[1:] != tail:
                message = f"{element} attribute {col_name!r} has mismatched shape {arr.shape[1:]} vs {tail}"
                raise ValueError(message)
            casted = arr.astype(dtype, copy=bool(is_offset_id and shift != 0))
            if is_offset_id and shift != 0:
                casted[casted >= 0] += shift
            chunks.append(casted)
        elif is_sentinel:
            chunks.append(np.full((count, *tail), -1, dtype=dtype))
        else:
            fill = t.point_rules.get(col_name, {}).get("default", 0.0) if element == "point" else 0.0
            chunks.append(np.full((count, *tail), fill, dtype=dtype))
    return np.concatenate(chunks, axis=0)


def _validate_skin_parts(names: Sequence[str], tables_list: Sequence[MeshTables]) -> tuple[list[bool], bool]:
    has_named = any("joints" in t.whole for t in tables_list)
    skinned_flags: list[bool] = []
    for name, t in zip(names, tables_list, strict=True):
        has_j, has_w = "skin_joint" in t.point, "skin_weight" in t.point
        if has_j != has_w:
            message = f"part {name!r} must have both skin_joint and skin_weight or neither"
            raise ValueError(message)
        if has_j and has_named and "joints" not in t.whole:
            message = f"part {name!r} has unnamed skin_joint while another part defines whole['joints']"
            raise ValueError(message)
        skinned_flags.append(has_j)
    return skinned_flags, has_named


def _unify_joint_names(
    names: Sequence[str],
    tables_list: Sequence[MeshTables],
) -> tuple[list[str], dict[str, list[int]]]:
    unified: list[str] = []
    joint_index: dict[str, int] = {}
    joint_remap: dict[str, list[int]] = {}
    for name, t in zip(names, tables_list, strict=True):
        if "joints" not in t.whole:
            continue
        part_joints = [str(j) for j in t.whole["joints"]]
        for j in part_joints:
            if j not in joint_index:
                joint_index[j] = len(unified)
                unified.append(j)
        joint_remap[name] = [joint_index[j] for j in part_joints]
    return unified, joint_remap


def _pad_skin_part(
    name: str,
    tables: MeshTables,
    unified_tuple: tuple[str, ...] | None,
    max_width: int,
    remap_skin_joints: SkinRemapFn,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    raw_j = np.asarray(tables.point["skin_joint"], dtype=np.uint16)
    raw_w = np.asarray(tables.point["skin_weight"], dtype=np.float32)
    if unified_tuple is not None:
        local_names = tuple(str(j) for j in tables.whole["joints"])
        raw_j = remap_skin_joints(raw_j, raw_w, local_names, unified_tuple, f"part {name!r}")
    else:
        raw_j = np.where(raw_w > 0, raw_j, np.uint16(0)).astype(np.uint16)
    pad = max_width - raw_j.shape[1]
    if pad > 0:
        raw_j = np.pad(raw_j, ((0, 0), (0, pad)), constant_values=0)
        raw_w = np.pad(raw_w, ((0, 0), (0, pad)), constant_values=0.0)
    return raw_j, raw_w


def _combine_skin(
    ctx: CombineContext,
) -> tuple[dict[str, NDArray[Any]], list[str] | None, dict[str, list[int]]]:
    skinned_flags, has_named = _validate_skin_parts(ctx.names, ctx.tables)
    unified_joints, joint_remap = _unify_joint_names(ctx.names, ctx.tables) if has_named else (None, {})
    if not any(skinned_flags):
        return {}, unified_joints, joint_remap

    max_width = max(
        int(t.point["skin_joint"].shape[1]) for t, flag in zip(ctx.tables, skinned_flags, strict=True) if flag
    )
    unified_tuple = tuple(unified_joints) if unified_joints is not None else None
    j_chunks: list[NDArray[np.uint16]] = []
    w_chunks: list[NDArray[np.float32]] = []
    for name, t, skinned in zip(ctx.names, ctx.tables, skinned_flags, strict=True):
        if skinned:
            rj, rw = _pad_skin_part(name, t, unified_tuple, max_width, ctx.remap_skin_joints)
        else:
            n_pts = len(t.point["position"])
            joint_label = f"joint 0 ({unified_joints[0]!r})" if unified_joints else "joint 0"
            ctx.warnings.append(f"part {name!r} has no skin weights; bound to {joint_label} with weight 1.0")
            rj = np.zeros((n_pts, max_width), dtype=np.uint16)
            rw = np.zeros((n_pts, max_width), dtype=np.float32)
            if max_width > 0:
                rw[:, 0] = 1.0
        j_chunks.append(rj)
        w_chunks.append(rw)
    return (
        {"skin_joint": np.concatenate(j_chunks, axis=0), "skin_weight": np.concatenate(w_chunks, axis=0)},
        unified_joints,
        joint_remap,
    )


def _unit_normals_f32(raw: NDArray[Any]) -> NDArray[np.float32]:
    arr = np.asarray(raw, dtype=np.float32)
    if len(arr) == 0:
        return np.empty((0, TRIANGLE), dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    ok = np.isfinite(norms[:, 0]) & (norms[:, 0] > _UNIT_NORM_EPS)
    out = np.tile(_FALLBACK_NORMAL, (len(arr), 1))
    if bool(ok.any()):
        out[ok] = arr[ok] / norms[ok]
    return out


def _part_point_normals(ctx: CombineContext, idx: int) -> NDArray[np.float32]:
    t = ctx.tables[idx]
    n_pts = len(t.point["position"])
    if n_pts == 0:
        return np.empty((0, TRIANGLE), dtype=np.float32)
    if "normal" in t.point:
        return _unit_normals_f32(t.point["normal"])
    if len(t.face.get("size", ())) > 0:
        return _unit_normals_f32(ctx.synthesize_normals(idx))
    return np.tile(_FALLBACK_NORMAL, (n_pts, 1))


def _part_corner_normals(ctx: CombineContext, idx: int, c_count: int) -> NDArray[np.float32]:
    if c_count == 0:
        return np.empty((0, TRIANGLE), dtype=np.float32)
    t = ctx.tables[idx]
    if "normal" in t.corner:
        return _unit_normals_f32(t.corner["normal"])
    return _unit_normals_f32(ctx.synthesize_normals(idx)[t.corner["point"]])


def _neutral_tangents(normals_f32: NDArray[np.float32], tail: tuple[int, ...]) -> NDArray[np.float32]:
    n = len(normals_f32)
    if n == 0:
        return np.empty((0, *tail), dtype=np.float32)
    tan3 = normals_kernel.orthogonalize_tangents(
        np.broadcast_to(_FALLBACK_TANGENT3, (n, TRIANGLE)),
        normals_f32.astype(np.float64),
        _DEFAULT_UP_AXIS,
    )
    if tail == (_TANGENT4_DIM,):
        return np.column_stack([tan3, np.ones(n, dtype=np.float64)]).astype(np.float32)
    return tan3.astype(np.float32)


def _combine_point_normals(ctx: CombineContext, col: str) -> NDArray[np.float32]:
    chunks: list[NDArray[np.float32]] = []
    for idx, (name, t) in enumerate(zip(ctx.names, ctx.tables, strict=True)):
        if col in t.point:
            chunks.append(np.asarray(t.point[col], dtype=np.float32))
        else:
            ctx.warnings.append(f"part {name!r} has no point[{col!r}]; filled from geometric normals")
            chunks.append(_part_point_normals(ctx, idx))
    return np.concatenate(chunks, axis=0)


def _combine_ao(
    ctx: CombineContext,
    element: Literal["point", "corner"],
    counts: Sequence[int],
) -> NDArray[Any]:
    sample = next(_table_of(t, element)["ao"] for t in ctx.tables if "ao" in _table_of(t, element))
    tail = sample.shape[1:]
    dtype = sample.dtype
    chunks: list[NDArray[Any]] = []
    for name, t, count in zip(ctx.names, ctx.tables, counts, strict=True):
        table = _table_of(t, element)
        if "ao" in table:
            arr = table["ao"]
            if arr.shape[1:] != tail:
                message = f"{element} attribute 'ao' has mismatched shape {arr.shape[1:]} vs {tail}"
                raise ValueError(message)
            chunks.append(np.asarray(arr, dtype=dtype))
        else:
            ctx.warnings.append(f"part {name!r} has no {element}['ao']; filled with 1.0")
            chunks.append(np.ones((count, *tail), dtype=dtype))
    return np.concatenate(chunks, axis=0)


def _combine_point_tangents(ctx: CombineContext) -> NDArray[np.float32]:
    sample = next(t.point["tangent"] for t in ctx.tables if "tangent" in t.point)
    tail = sample.shape[1:]
    chunks: list[NDArray[np.float32]] = []
    for idx, (name, t) in enumerate(zip(ctx.names, ctx.tables, strict=True)):
        if "tangent" in t.point:
            arr = t.point["tangent"]
            if arr.shape[1:] != tail:
                message = f"point attribute 'tangent' has mismatched shape {arr.shape[1:]} vs {tail}"
                raise ValueError(message)
            chunks.append(np.asarray(arr, dtype=np.float32))
        else:
            ctx.warnings.append(f"part {name!r} has no point['tangent']; filled neutral unit tangents")
            chunks.append(_neutral_tangents(_part_point_normals(ctx, idx), tail))
    return np.concatenate(chunks, axis=0)


def _combine_rest_column(ctx: CombineContext) -> NDArray[Any]:
    rest_chunks: list[NDArray[Any]] = []
    for name, t in zip(ctx.names, ctx.tables, strict=True):
        if "rest" in t.point:
            rest_chunks.append(t.point["rest"])
        else:
            ctx.warnings.append(f"part {name!r} has no point['rest']; filled from position")
            rest_chunks.append(t.point["position"])
    return np.concatenate(rest_chunks, axis=0)


def combine_points(
    ctx: CombineContext,
    derived_ids: NDArray[np.uint64],
    weld_res: WeldResult,
    *,
    discrete_offsets: Mapping[str, Sequence[int]] | None = None,
) -> tuple[dict[str, Any], dict[str, int], list[str] | None, dict[str, list[int]]]:
    """Concatenate and weld point columns, unifying morphs and skin joint tables."""
    offsets = compute_discrete_id_offsets(ctx.tables) if discrete_offsets is None else discrete_offsets
    pt_counts = [len(t.point["position"]) for t in ctx.tables]
    positions_all = np.concatenate([t.point["position"] for t in ctx.tables], axis=0)
    full_cols: dict[str, NDArray[Any]] = {}
    if any("rest" in t.point for t in ctx.tables):
        full_cols["rest"] = _combine_rest_column(ctx)
    for norm_col in ("normal", "outline_normal"):
        if any(norm_col in t.point for t in ctx.tables):
            full_cols[norm_col] = _combine_point_normals(ctx, norm_col)
    if any("ao" in t.point for t in ctx.tables):
        full_cols["ao"] = _combine_ao(ctx, "point", pt_counts)
    if any("tangent" in t.point for t in ctx.tables):
        full_cols["tangent"] = _combine_point_tangents(ctx)

    morph_names = sorted({k for t in ctx.tables for k in t.point if k.startswith("morph/")})
    for m_name in morph_names:
        full_cols[m_name] = _concat_union_column(ctx.tables, "point", m_name, pt_counts)

    skin_cols, unified_joints, joint_remap = _combine_skin(ctx)
    full_cols.update(skin_cols)

    handled = {
        "id",
        "position",
        "rest",
        "normal",
        "outline_normal",
        "ao",
        "tangent",
        "skin_joint",
        "skin_weight",
        *morph_names,
    }
    for key in sorted({k for t in ctx.tables for k in t.point if k not in handled}):
        full_cols[key] = _concat_union_column(ctx.tables, "point", key, pt_counts, discrete_offsets=offsets)

    differing: dict[str, int] = {}
    point: dict[str, Any] = {
        "id": ensure_unique_u64(derived_ids[weld_res.kept]),
        "position": positions_all[weld_res.kept],
    }
    for col_name, full in full_cols.items():
        diff_count = int((~same_rows(full, full[weld_res.first])).sum()) if len(full) > 0 else 0
        if diff_count:
            differing[col_name] = diff_count
            ctx.warnings.append(f"welded vertices had {diff_count} differing value(s) in point[{col_name!r}]")
        point[col_name] = ctx.tables[0].welded_column(col_name, full, weld_res.first, weld_res.kept)
    return point, differing, unified_joints, joint_remap


def _combine_corner_normals(ctx: CombineContext, corner_counts: Sequence[int]) -> NDArray[np.float32]:
    chunks: list[NDArray[np.float32]] = []
    for idx, (name, t, c_count) in enumerate(zip(ctx.names, ctx.tables, corner_counts, strict=True)):
        if "normal" in t.corner:
            chunks.append(np.asarray(t.corner["normal"], dtype=np.float32))
        elif c_count == 0:
            chunks.append(np.empty((0, TRIANGLE), dtype=np.float32))
        else:
            ctx.warnings.append(f"part {name!r} has no corner['normal']; synthesized vertex normals")
            v_norms = ctx.synthesize_normals(idx)
            chunks.append(np.asarray(v_norms[t.corner["point"]], dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def _combine_corner_uvs(ctx: CombineContext, corner_counts: Sequence[int]) -> NDArray[np.float32]:
    chunks: list[NDArray[np.float32]] = []
    for name, t, c_count in zip(ctx.names, ctx.tables, corner_counts, strict=True):
        if "uv" in t.corner:
            chunks.append(np.asarray(t.corner["uv"], dtype=np.float32))
        else:
            ctx.warnings.append(f"part {name!r} has no corner['uv']; zero-filled")
            chunks.append(np.zeros((c_count, _UV_DIM), dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def _combine_corner_shading_normals(ctx: CombineContext, corner_counts: Sequence[int]) -> NDArray[np.float32]:
    chunks: list[NDArray[np.float32]] = []
    for idx, (name, t, c_count) in enumerate(zip(ctx.names, ctx.tables, corner_counts, strict=True)):
        if "shading_normal" in t.corner:
            chunks.append(np.asarray(t.corner["shading_normal"], dtype=np.float32))
        elif c_count == 0:
            chunks.append(np.empty((0, TRIANGLE), dtype=np.float32))
        else:
            ctx.warnings.append(f"part {name!r} has no corner['shading_normal']; filled from geometric normals")
            chunks.append(_part_corner_normals(ctx, idx, c_count))
    return np.concatenate(chunks, axis=0)


def _synthesize_uv_corner_tangents(
    t: MeshTables,
    c_normals: NDArray[np.float32],
    tail: tuple[int, ...],
) -> NDArray[np.float32]:
    e_u, e_v = normals_kernel.uv_corner_basis(
        np.asarray(t.point["position"], dtype=np.float64),
        np.asarray(t.corner["point"], dtype=np.intp),
        np.asarray(t.face["size"], dtype=np.int64),
        np.asarray(t.corner["uv"], dtype=np.float64),
    )
    n_f64 = c_normals.astype(np.float64)
    tan3 = normals_kernel.orthogonalize_tangents(e_u, n_f64, _DEFAULT_UP_AXIS)
    if tail == (_TANGENT4_DIM,):
        sign = np.where(np.einsum("ij,ij->i", np.cross(n_f64, tan3), e_v) < 0.0, -1.0, 1.0)
        return np.column_stack([tan3, sign]).astype(np.float32)
    return tan3.astype(np.float32)


def _combine_corner_tangents(ctx: CombineContext, corner_counts: Sequence[int]) -> NDArray[np.float32]:
    sample = next(t.corner["tangent"] for t in ctx.tables if "tangent" in t.corner)
    tail = sample.shape[1:]
    chunks: list[NDArray[np.float32]] = []
    for idx, (name, t, c_count) in enumerate(zip(ctx.names, ctx.tables, corner_counts, strict=True)):
        if "tangent" in t.corner:
            arr = t.corner["tangent"]
            if arr.shape[1:] != tail:
                message = f"corner attribute 'tangent' has mismatched shape {arr.shape[1:]} vs {tail}"
                raise ValueError(message)
            chunks.append(np.asarray(arr, dtype=np.float32))
        elif c_count == 0:
            chunks.append(np.empty((0, *tail), dtype=np.float32))
        else:
            c_normals = _part_corner_normals(ctx, idx, c_count)
            if "uv" in t.corner and len(t.face.get("size", ())) > 0 and tail in {(TRIANGLE,), (_TANGENT4_DIM,)}:
                ctx.warnings.append(f"part {name!r} has no corner['tangent']; synthesized UV tangents")
                chunks.append(_synthesize_uv_corner_tangents(t, c_normals, tail))
            else:
                ctx.warnings.append(f"part {name!r} has no corner['tangent']; filled neutral unit tangents")
                chunks.append(_neutral_tangents(c_normals, tail))
    return np.concatenate(chunks, axis=0)


def combine_corners(
    ctx: CombineContext,
    pt_offsets: Sequence[int],
    remap: NDArray[np.uint32],
) -> dict[str, Any]:
    """Remap corner point indices across welded seams and concatenate per-corner columns."""
    corner_counts = [len(t.corner.get("point", ())) for t in ctx.tables]
    remapped_pts = [
        remap[t.corner["point"].astype(np.intp) + offset]
        if len(t.corner.get("point", ())) > 0
        else np.empty(0, dtype=np.uint32)
        for t, offset in zip(ctx.tables, pt_offsets, strict=True)
    ]
    corner: dict[str, Any] = {"point": np.concatenate(remapped_pts, axis=0)}
    if any("normal" in t.corner for t in ctx.tables):
        corner["normal"] = _combine_corner_normals(ctx, corner_counts)
    if any("shading_normal" in t.corner for t in ctx.tables):
        corner["shading_normal"] = _combine_corner_shading_normals(ctx, corner_counts)
    if any("uv" in t.corner for t in ctx.tables):
        corner["uv"] = _combine_corner_uvs(ctx, corner_counts)
    if any("tangent" in t.corner for t in ctx.tables):
        corner["tangent"] = _combine_corner_tangents(ctx, corner_counts)
    if any("ao" in t.corner for t in ctx.tables):
        corner["ao"] = _combine_ao(ctx, "corner", corner_counts)
    handled = {"point", "normal", "shading_normal", "uv", "tangent", "ao"}
    for key in sorted({k for t in ctx.tables for k in t.corner if k not in handled}):
        corner[key] = _concat_union_column(ctx.tables, "corner", key, corner_counts)
    return corner


def _validate_part_materials(name: str, tables: MeshTables, part_mats: Sequence[str], *, has_named: bool) -> None:
    if "material" in tables.face:
        if has_named and not part_mats:
            message = f"part {name!r} has unnamed face['material'] while another part defines whole['materials']"
            raise ValueError(message)
        if part_mats and len(tables.face["material"]) > 0 and int(np.max(tables.face["material"])) >= len(part_mats):
            message = f"part {name!r} has face['material'] index out of range for {len(part_mats)} materials"
            raise ValueError(message)
    elif len(part_mats) > 1:
        message = f"part {name!r} defines {len(part_mats)} whole['materials'] without face['material']"
        raise ValueError(message)


def _collect_materials(
    names: Sequence[str],
    tables_list: Sequence[MeshTables],
    *,
    has_named: bool,
) -> tuple[list[str], dict[str, int], dict[str, list[int]]]:
    unified: list[str] = []
    mat_index: dict[str, int] = {}
    mat_remap: dict[str, list[int]] = {}
    for name, t in zip(names, tables_list, strict=True):
        part_mats = [str(m) for m in t.whole.get("materials", ())]
        _validate_part_materials(name, t, part_mats, has_named=has_named)
        if part_mats:
            for m in part_mats:
                if m not in mat_index:
                    mat_index[m] = len(unified)
                    unified.append(m)
            mat_remap[name] = [mat_index[m] for m in part_mats]
    return unified, mat_index, mat_remap


def _combine_materials(
    ctx: CombineContext,
    face_counts: Sequence[int],
) -> tuple[NDArray[np.uint16] | None, list[str] | None, dict[str, list[int]]]:
    has_named = any("materials" in t.whole and len(t.whole["materials"]) > 0 for t in ctx.tables)
    has_col = any("material" in t.face for t in ctx.tables)
    if not has_named and not has_col:
        return None, None, {}
    unified, mat_index, mat_remap = _collect_materials(ctx.names, ctx.tables, has_named=has_named)
    if not has_named:
        return _concat_union_column(ctx.tables, "face", "material", face_counts).astype(np.uint16), None, {}

    chunks: list[NDArray[np.uint16]] = []
    for name, t, f_count in zip(ctx.names, ctx.tables, face_counts, strict=True):
        part_mats = [str(m) for m in t.whole.get("materials", ())]
        if "material" in t.face:
            lut = np.asarray(mat_remap[name], dtype=np.uint16)
            chunks.append(lut[t.face["material"].astype(np.intp)])
        elif len(part_mats) == 1:
            chunks.append(np.full(f_count, mat_index[part_mats[0]], dtype=np.uint16))
        else:
            if "" not in mat_index:
                mat_index[""] = len(unified)
                unified.append("")
            ctx.warnings.append(f"part {name!r} has no material; assigned empty material ''")
            chunks.append(np.full(f_count, mat_index[""], dtype=np.uint16))
    return np.concatenate(chunks, axis=0), unified, mat_remap


def _build_face_id_remaps(
    tables_list: Sequence[MeshTables],
    face_counts: Sequence[int],
    final_ids: NDArray[np.uint64],
) -> list[dict[int, int]]:
    remaps: list[dict[int, int]] = []
    offset = 0
    for t, count in zip(tables_list, face_counts, strict=True):
        orig = t.face["id"].tolist() if count > 0 else []
        mapped = final_ids[offset : offset + count].tolist()
        remaps.append({int(o): int(m) for o, m in zip(orig, mapped, strict=True)})
        offset += count
    return remaps


def _combine_face_regions(
    names: Sequence[str],
    tables_list: Sequence[MeshTables],
    face_counts: Sequence[int],
    *,
    tag_parts: bool,
) -> tuple[dict[str, Any], list[str]]:
    region_keys = sorted({k for t in tables_list for k in t.face if k.startswith("region/")})
    if tag_parts:
        for name in names:
            tag = f"region/{name}"
            if tag in region_keys:
                message = f"face[{tag!r}] already exists on an input part; set tag_parts=False or rename it"
                raise ValueError(message)
    regions: dict[str, Any] = {
        key: _concat_union_column(tables_list, "face", key, face_counts).astype(bool) for key in region_keys
    }
    if tag_parts:
        total_faces = sum(face_counts)
        offset = 0
        for name, count in zip(names, face_counts, strict=True):
            mask = np.zeros(total_faces, dtype=bool)
            mask[offset : offset + count] = True
            regions[f"region/{name}"] = mask
            offset += count
    return regions, region_keys


def combine_faces(
    ctx: CombineContext,
    derived_face_ids: Sequence[NDArray[np.uint64]],
    *,
    tag_parts: bool,
    discrete_offsets: Mapping[str, Sequence[int]] | None = None,
) -> tuple[dict[str, Any], list[str] | None, dict[str, list[int]], list[dict[int, int]]]:
    """Concatenate face columns, region masks, and unified material indices."""
    offsets = compute_discrete_id_offsets(ctx.tables) if discrete_offsets is None else discrete_offsets
    face_counts = [len(t.face.get("size", ())) for t in ctx.tables]
    raw_ids = np.concatenate(list(derived_face_ids), axis=0) if derived_face_ids else np.empty(0, dtype=np.uint64)
    final_ids = ensure_unique_u64(raw_ids)
    face_id_remaps = _build_face_id_remaps(ctx.tables, face_counts, final_ids)

    face: dict[str, Any] = {
        "id": final_ids,
        "size": np.concatenate([t.face.get("size", np.empty(0, dtype=np.uint32)) for t in ctx.tables], axis=0),
    }
    regions, region_keys = _combine_face_regions(ctx.names, ctx.tables, face_counts, tag_parts=tag_parts)
    face.update(regions)

    mat_col, unified_mats, mat_remap = _combine_materials(ctx, face_counts)
    if mat_col is not None:
        face["material"] = mat_col

    handled = {"id", "size", "material", *region_keys}
    for key in sorted({k for t in ctx.tables for k in t.face if k not in handled}):
        face[key] = _concat_union_column(ctx.tables, "face", key, face_counts, discrete_offsets=offsets)
    return face, unified_mats, mat_remap, face_id_remaps


def _merge_duplicate_edge(
    attr_rows: Mapping[str, list[Any]],
    slot: int,
    vals: Mapping[str, Any],
    edge_diffs: dict[str, int],
) -> None:
    for key, nxt in vals.items():
        cur = attr_rows[key][slot]
        if key == "seam" or key.startswith("region/"):
            attr_rows[key][slot] = bool(cur) or bool(nxt)
        elif key == "crease":
            attr_rows[key][slot] = max(float(cur), float(nxt))
        elif not np.array_equal(cur, nxt):
            edge_diffs[key] = edge_diffs.get(key, 0) + 1


def _edge_attr_value(
    tables: MeshTables,
    key: str,
    row_idx: int,
    meta: tuple[tuple[int, ...], np.dtype[Any]],
    *,
    shift: int,
) -> Any:
    shape, dtype = meta
    is_sentinel = key in _DISCRETE_SENTINEL_COLS and np.issubdtype(dtype, np.integer)
    is_offset_id = key in _DISCRETE_ID_COLS and np.issubdtype(dtype, np.integer)
    if key not in tables.edge:
        if is_sentinel:
            return np.full(shape, -1, dtype=dtype) if shape else dtype.type(-1)
        return np.zeros(shape, dtype=dtype) if shape else dtype.type(0)
    raw = tables.edge[key][row_idx]
    if not is_sentinel:
        return raw
    arr = np.asarray(raw, dtype=dtype)
    if is_offset_id and shift != 0:
        arr = arr.copy()
        arr[arr >= 0] += shift
    return arr if shape else arr.item()


def _build_edge_attr_meta(
    ctx: CombineContext,
    *,
    tag_parts: bool,
) -> tuple[list[str], tuple[str, ...], dict[str, tuple[tuple[int, ...], np.dtype[Any]]]]:
    attr_keys = sorted({k for t in ctx.tables for k in t.edge if k != "point"})
    tag_edge_parts = tag_parts and all(len(t.face.get("size", ())) == 0 for t in ctx.tables)
    part_tags: list[str] = []
    if tag_edge_parts:
        for name in ctx.names:
            tag = f"region/{name}"
            if tag in attr_keys:
                message = f"edge[{tag!r}] already exists on an input part; set tag_parts=False or rename it"
                raise ValueError(message)
            part_tags.append(tag)
        attr_keys = sorted({*attr_keys, *part_tags})
    tag_set = set(part_tags)
    attr_meta: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {}
    for key in attr_keys:
        if key in tag_set:
            attr_meta[key] = ((), np.dtype(bool))
            continue
        sample = next(t.edge[key] for t in ctx.tables if key in t.edge)
        dtype = (
            _signed_id_dtype(sample.dtype)
            if key in _DISCRETE_SENTINEL_COLS and np.issubdtype(sample.dtype, np.integer)
            else sample.dtype
        )
        attr_meta[key] = (sample.shape[1:], dtype)
    return attr_keys, tuple(part_tags), attr_meta


def _append_part_edges(
    table: _EdgeTable,
    tables: MeshTables,
    remap_slice: tuple[int, NDArray[np.uint32]],
    part_shifts: Mapping[str, int],
    part_tag: str | None = None,
) -> None:
    raw_pts = tables.edge.get("point")
    if raw_pts is None or len(raw_pts) == 0:
        return
    offset, remap = remap_slice
    remapped = remap[raw_pts.astype(np.intp) + offset].tolist()
    tag_set = set(table.part_tags)
    polygonal = len(tables.face.get("size", ())) > 0
    for row_idx, (u, v) in enumerate(remapped):
        if u == v:
            continue
        ekey = (v, u) if polygonal and u > v else (u, v)
        vals = {
            key: _edge_attr_value(tables, key, row_idx, meta, shift=part_shifts.get(key, 0))
            for key, meta in table.attr_meta.items()
            if key not in tag_set
        }
        for tag in table.part_tags:
            vals[tag] = tag == part_tag
        if ekey not in table.edge_index:
            table.edge_index[ekey] = len(table.edge_pairs)
            table.edge_pairs.append((u, v))
            for key, val in vals.items():
                table.attr_rows[key].append(val)
        else:
            _merge_duplicate_edge(table.attr_rows, table.edge_index[ekey], vals, table.edge_diffs)


def combine_edges(
    ctx: CombineContext,
    pt_offsets: Sequence[int],
    remap: NDArray[np.uint32],
    differing: dict[str, int],
    *,
    tag_parts: bool = False,
) -> dict[str, Any]:
    """Deduplicate and merge edge tables across combined parts."""
    if not any("point" in t.edge and len(t.edge["point"]) > 0 for t in ctx.tables):
        return {}
    offsets = compute_discrete_id_offsets(ctx.tables)
    attr_keys, part_tags, attr_meta = _build_edge_attr_meta(ctx, tag_parts=tag_parts)
    table = _EdgeTable(attr_meta, part_tags, {}, [], {key: [] for key in attr_keys}, {})
    for part_idx, (name, t, offset) in enumerate(zip(ctx.names, ctx.tables, pt_offsets, strict=True)):
        part_shifts = {col: shifts[part_idx] for col, shifts in offsets.items()}
        _append_part_edges(
            table,
            t,
            (offset, remap),
            part_shifts,
            f"region/{name}" if part_tags else None,
        )
    for key, count in table.edge_diffs.items():
        differing[f"edge/{key}"] = count
        ctx.warnings.append(f"deduplicated edges had {count} differing value(s) in edge[{key!r}]")
    if not table.edge_pairs:
        return {}
    out: dict[str, Any] = {"point": np.asarray(table.edge_pairs, dtype=np.uint32)}
    for key in attr_keys:
        out[key] = np.asarray(table.attr_rows[key], dtype=attr_meta[key][1])
    return out


def _combine_landmarks(
    ctx: CombineContext,
    face_id_remaps: Sequence[Mapping[int, int]],
) -> dict[str, dict[str, Any]]:
    counts: dict[str, int] = {}
    for t in ctx.tables:
        for key in t.whole.get("landmarks", {}):
            counts[str(key)] = counts.get(str(key), 0) + 1
    colliding = {key for key, n in counts.items() if n > 1}
    if colliding:
        ctx.warnings.append(f"prefixed colliding landmark key(s): {sorted(colliding)}")
    merged: dict[str, dict[str, Any]] = {}
    for name, t, f_remap in zip(ctx.names, ctx.tables, face_id_remaps, strict=True):
        marks: Mapping[str, Mapping[str, Any]] = t.whole.get("landmarks", {})
        for raw_key, anchor in marks.items():
            key = str(raw_key)
            orig_face = int(anchor["face"])
            if orig_face not in f_remap:
                message = f"landmark {key!r} on part {name!r} references unknown face ID {orig_face}"
                raise ValueError(message)
            target_key = f"{name}.{key}" if key in colliding else key
            if target_key in merged:
                target_key = f"{name}.{target_key}"
            merged[target_key] = {**anchor, "face": f_remap[orig_face]}
    return merged


def _same_metadata(left: object, right: object) -> bool:
    """Compare JSON values without treating booleans as numbers, even in nested fields."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same_metadata(left[key], right[key]) for key in left)
    if isinstance(left, list | tuple) and isinstance(right, list | tuple):
        return len(left) == len(right) and all(_same_metadata(a, b) for a, b in zip(left, right, strict=True))
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _part_tags(ctx: CombineContext, *, tag_parts: bool) -> list[str]:
    tags = set(ctx.names) if tag_parts else set()
    authored: set[str] = set()
    for table in ctx.tables:
        inherited = set(table.whole.get("part_tags", ()))
        tags.update(inherited)
        for columns in (table.face, table.edge):
            names = {key.removeprefix("region/") for key in columns if key.startswith("region/")}
            authored.update(names - inherited)
    if conflicts := tags & authored:
        message = f"part tags conflict with authored regions {sorted(conflicts)}. Rename the regions or source parts"
        raise ValueError(message)
    return sorted(tags)


def combine_whole(
    ctx: CombineContext,
    face_id_remaps: Sequence[Mapping[int, int]],
    unified_tables: tuple[list[str] | None, list[str] | None],
    whole_policies: Mapping[str, WholePolicy],
    *,
    tag_parts: bool = False,
) -> dict[str, Any]:
    """Remap structural fields and keep metadata where the inputs agree."""
    unified_joints, unified_materials = unified_tables
    whole: dict[str, Any] = {}
    if unified_joints is not None:
        whole["joints"] = unified_joints
    if unified_materials is not None:
        whole["materials"] = unified_materials
    landmarks = _combine_landmarks(ctx, face_id_remaps)
    if landmarks:
        whole["landmarks"] = landmarks
    if all(not len(t.face.get("size", ())) and t.whole.get("deliver") is False for t in ctx.tables):
        whole["deliver"] = False
    if part_tags := _part_tags(ctx, tag_parts=tag_parts):
        whole["part_tags"] = part_tags
    structural = {"joints", "materials", "landmarks", "deliver", "part_tags"}
    for key in sorted({key for table in ctx.tables for key in table.whole} - structural):
        values = [table.whole[key] for table in ctx.tables if key in table.whole]
        require_all = whole_policies.get(key, "single_or_equal") == "all_equal"
        if any(not _same_metadata(values[0], value) for value in values[1:]):
            ctx.warnings.append(f"input parts have conflicting whole[{key!r}]; dropped")
        elif require_all and len(values) != len(ctx.tables):
            ctx.warnings.append(f"some input parts lack whole[{key!r}]; dropped")
        else:
            whole[key] = values[0]
    return whole
