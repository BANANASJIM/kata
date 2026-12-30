"""Pure-array multi-part mesh attribute concatenation and metadata unification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.kernels import normals as normals_kernel
from kata.kernels.mesh import carry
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

MIN_COMBINE_PARTS = 2
_UNIT_NORM_EPS = 1e-8
_FALLBACK_NORMAL = np.array([0.0, 1.0, 0.0], dtype=np.float32)

type _Element = Literal["point", "corner", "face", "edge"]


@dataclass(frozen=True, slots=True)
class CombineContext:
    """Ordered input parts, warning collector, and adapter callbacks for multi-part assembly."""

    names: list[str]
    tables: list[MeshTables]
    warnings: list[str]
    remap_skin_joints: SkinRemapFn
    synthesize_normals: SynthesizeNormalsFn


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


def _table_of(tables: MeshTables, element: _Element) -> Mapping[str, Any]:
    table: Mapping[str, Any] = getattr(tables, element)
    return table


def compute_discrete_id_offsets(tables_list: Sequence[MeshTables]) -> dict[str, list[int]]:
    """How far to move the numbers of each part, in columns that number things in the part, so that none collide."""
    elements: tuple[_Element, ...] = ("point", "face", "edge")
    offsets_by_col: dict[str, list[int]] = {}
    present = {
        name
        for t in tables_list
        for element in elements
        for name in _table_of(t, element)
        if t.rule(element, name).get("merge") == "offset"
    }
    for col in sorted(present):
        used: set[int] = set()
        next_id = 0
        part_offsets: list[int] = []
        for t in tables_list:
            columns = [_table_of(t, element).get(col, ()) for element in elements]
            part_vals = {value for column in columns for value in np.unique(column).tolist() if value >= 0}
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


def _sample_column(tables_list: Sequence[MeshTables], element: _Element, name: str) -> NDArray[Any]:
    column: NDArray[Any] = next(_table_of(t, element)[name] for t in tables_list if name in _table_of(t, element))
    return column


def _part_column(
    tables: MeshTables, element: _Element, name: str, like: NDArray[Any], shift: int = 0
) -> NDArray[Any] | None:
    """The column of one part, its numbers moved by `shift`, or None when the part has none."""
    values = _table_of(tables, element).get(name)
    if values is None:
        return None
    if values.shape[1:] != like.shape[1:]:
        message = f"{element} attribute {name!r} has mismatched shape {values.shape[1:]} vs {like.shape[1:]}"
        raise ValueError(message)
    values = np.asarray(values, dtype=like.dtype)
    return np.where(values >= 0, values + shift, values) if shift else values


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


def _part_normals(ctx: CombineContext, idx: int, element: _Element) -> NDArray[np.float32]:
    t = ctx.tables[idx]
    table = _table_of(t, element)
    if "normal" in table:
        return _unit_normals_f32(table["normal"])
    if not len(t.face.get("size", ())):
        return np.tile(_FALLBACK_NORMAL, (len(t.point["position"]), 1))
    normals = ctx.synthesize_normals(idx)
    return _unit_normals_f32(normals[table["point"]] if element == "corner" else normals)


def _filled(ctx: CombineContext, idx: int, element: _Element, name: str, values: NDArray[Any]) -> NDArray[Any]:
    """The column that a part lacks: made from its shape, or else the blank `values` of its rule."""
    t = ctx.tables[idx]
    rule = t.rule(element, name)
    if not len(values):
        return values
    if rule.get("space") == "position":
        values, how = t.point["position"], "filled from position"
    elif rule.get("transform") == "normal" and rule.get("sided"):
        values, how = _part_normals(ctx, idx, element), "filled from geometric normals"
    elif rule.get("transform") == "tangent":
        basis, how = None, "filled neutral unit tangents"
        if element == "corner" and "uv" in t.corner:
            basis, how = _uv_basis(t), "synthesized UV tangents"
        values = normals_kernel.unit_tangents(_part_normals(ctx, idx, element), values.shape[1], basis)
    elif "fill" in rule:
        how = f"filled with {rule['fill']}"
    else:
        return values
    ctx.warnings.append(f"part {ctx.names[idx]!r} has no {element}[{name!r}]; {how}")
    return values


def _uv_basis(t: MeshTables) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return normals_kernel.uv_corner_basis(
        np.asarray(t.point["position"], dtype=np.float64),
        np.asarray(t.corner["point"], dtype=np.intp),
        np.asarray(t.face["size"], dtype=np.int64),
        np.asarray(t.corner["uv"], dtype=np.float64),
    )


def _joined_columns(
    ctx: CombineContext,
    element: _Element,
    handled: set[str],
    counts: Sequence[int],
    offsets: Mapping[str, Sequence[int]],
) -> dict[str, NDArray[Any]]:
    """Every column that a part has, but for the `handled` ones, over the elements of all parts."""
    columns: dict[str, NDArray[Any]] = {}
    for name in sorted({name for t in ctx.tables for name in _table_of(t, element)} - handled):
        like = _sample_column(ctx.tables, element, name)
        shifts = offsets.get(name, [0] * len(counts))
        chunks = []
        for idx, (t, count, shift) in enumerate(zip(ctx.tables, counts, shifts, strict=True)):
            values = _part_column(t, element, name, like, shift)
            if values is None:
                values = _filled(ctx, idx, element, name, carry.blank(like, count, t.rule(element, name)))
            chunks.append(values)
        columns[name] = np.concatenate([np.asarray(chunk, dtype=like.dtype) for chunk in chunks])
    return columns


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
    skin_cols, unified_joints, joint_remap = _combine_skin(ctx)
    handled = {"id", "position", "skin_joint", "skin_weight"}
    full_cols = _joined_columns(ctx, "point", handled, pt_counts, offsets) | skin_cols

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
    return {
        "point": np.concatenate(remapped_pts, axis=0),
        **_joined_columns(ctx, "corner", {"point"}, corner_counts, {}),
    }


def _validate_part_materials(name: str, tables: MeshTables, part_mats: Sequence[str]) -> None:
    if "material" in tables.face:
        if not part_mats:
            message = f"part {name!r} has unnamed face['material'] while another part defines whole['materials']"
            raise ValueError(message)
        if len(tables.face["material"]) > 0 and int(np.max(tables.face["material"])) >= len(part_mats):
            message = f"part {name!r} has face['material'] index out of range for {len(part_mats)} materials"
            raise ValueError(message)
    elif len(part_mats) > 1:
        message = f"part {name!r} defines {len(part_mats)} whole['materials'] without face['material']"
        raise ValueError(message)


def _collect_materials(
    names: Sequence[str],
    tables_list: Sequence[MeshTables],
) -> tuple[list[str], dict[str, int], dict[str, list[int]]]:
    unified: list[str] = []
    mat_index: dict[str, int] = {}
    mat_remap: dict[str, list[int]] = {}
    for name, t in zip(names, tables_list, strict=True):
        part_mats = [str(m) for m in t.whole.get("materials", ())]
        _validate_part_materials(name, t, part_mats)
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
    if not has_named:
        return None, None, {}
    unified, mat_index, mat_remap = _collect_materials(ctx.names, ctx.tables)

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


def _part_regions(
    names: Sequence[str], tables_list: Sequence[MeshTables], face_counts: Sequence[int]
) -> dict[str, NDArray[np.bool_]]:
    """A region for each part, over its faces."""
    if taken := [name for name in names for t in tables_list if f"region/{name}" in t.face]:
        message = f"face['region/{taken[0]}'] already exists on an input part; set tag_parts=False or rename it"
        raise ValueError(message)
    part = np.repeat(np.arange(len(names)), face_counts)
    return {f"region/{name}": part == idx for idx, name in enumerate(names)}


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
    if tag_parts:
        face |= _part_regions(ctx.names, ctx.tables, face_counts)

    mat_col, unified_mats, mat_remap = _combine_materials(ctx, face_counts)
    if mat_col is not None:
        face["material"] = mat_col
    face |= _joined_columns(ctx, "face", set(face), face_counts, offsets)
    return face, unified_mats, mat_remap, face_id_remaps


def _part_lines(ctx: CombineContext, counts: Sequence[int]) -> dict[str, NDArray[np.bool_]]:
    """A name for the edges of each part, for parts without faces."""
    part = np.repeat(np.arange(len(ctx.names)), counts)
    if taken := [name for name in ctx.names for t in ctx.tables if f"region/{name}" in t.edge]:
        message = f"edge['region/{taken[0]}'] already exists on an input part; set tag_parts=False or rename it"
        raise ValueError(message)
    return {f"region/{name}": part == idx for idx, name in enumerate(ctx.names)}


def combine_edges(
    ctx: CombineContext,
    pt_offsets: Sequence[int],
    remap: NDArray[np.uint32],
    differing: dict[str, int],
    *,
    tag_parts: bool = False,
) -> dict[str, Any]:
    """Join the edge tables of all parts, with one row for edges that a weld made the same."""
    pairs = [np.asarray(t.edge.get("point", np.empty((0, 2))), dtype=np.intp) for t in ctx.tables]
    counts = [len(rows) for rows in pairs]
    columns = _joined_columns(ctx, "edge", {"point"}, counts, compute_discrete_id_offsets(ctx.tables))
    faced = [len(t.face.get("size", ())) > 0 for t in ctx.tables]
    if tag_parts and not any(faced):
        columns |= _part_lines(ctx, counts)
    points = remap[np.concatenate([rows + offset for rows, offset in zip(pairs, pt_offsets, strict=True)])]
    rows_by_edge: dict[tuple[int, int], int] = {}
    kept: list[int] = []
    lost: dict[str, int] = {}
    for row, ((u, v), undirected) in enumerate(zip(points.tolist(), np.repeat(faced, counts).tolist(), strict=True)):
        if u == v:
            continue
        first = rows_by_edge.setdefault((v, u) if undirected and u > v else (u, v), row)
        if first == row:
            kept.append(row)
            continue
        for name, column in columns.items():
            column[first], differs = carry.joined(column[first], column[row], ctx.tables[0].rule("edge", name))
            lost[name] = lost.get(name, 0) + differs
    for name, count in lost.items():
        if count:
            differing[f"edge/{name}"] = count
            ctx.warnings.append(f"deduplicated edges had {count} differing value(s) in edge[{name!r}]")
    if not kept:
        return {}
    return {"point": points[kept], **{name: column[kept] for name, column in columns.items()}}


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
        require_all = ctx.tables[0].rule("whole", key).get("merge") == "all_equal"
        if any(not _same_metadata(values[0], value) for value in values[1:]):
            ctx.warnings.append(f"input parts have conflicting whole[{key!r}]; dropped")
        elif require_all and len(values) != len(ctx.tables):
            ctx.warnings.append(f"some input parts lack whole[{key!r}]; dropped")
        else:
            whole[key] = values[0]
    return whole
