"""Pure-array attribute table builders for exact-boundary interior patch stitching."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.kernels import normals as normals_kernel
from kata.kernels.mesh.patch_stitch_match import undirected as _undirected
from kata.kernels.mesh.topology import TRIANGLE, MeshTables

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.patch_stitch_match import OpeningTopology, PatchTopology

    type SkinRemapFn = Callable[
        [NDArray[np.uint16], NDArray[np.float32], tuple[str, ...], tuple[str, ...], str],
        NDArray[np.uint16],
    ]
    type SynthesizeNormalsFn = Callable[[NDArray[np.float32], NDArray[np.uint32]], NDArray[np.float32]]

_UV_DIM = 2
_SKIN_NDIM = 2
_TRI_OFFSET = 2
_TANGENT4_DIM = 4
_NORM_EPS = 1e-8
_UV_SPLIT_TOL = 1e-5
_DEFAULT_UP_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_FALLBACK_NORMAL = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_FALLBACK_TANGENT3 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_UNIT_POINT_VECTORS = frozenset({"normal", "outline_normal", "curve_normal"})
_ZERO_INTERIOR_POINT_ATTRS = frozenset({"corner_sharpness"})
_LINEAR_POINT_ATTRS = frozenset(
    {
        "stiffness",
        "bending_scale",
        "surface_place",
        "curve_width",
        "curve_thickness",
        "curve_twist",
        "curve_untapered",
        "curve_taper_from",
        "curve_tip_width",
        "curve_cut",
        "curve_u",
        "curve_root_uv",
        "guide_weight",
        "barycentric",
        "ao",
        "mean_curvature",
        "gaussian_curvature",
        "hinge",
        "outline_width",
        "outline_z",
        "color",
    }
)
_MAJORITY_POINT_ATTRS = frozenset(
    {"curve_group", "curve_structure", "curve_member", "curve_bundle_role", "guide_index", "face_id", "region"}
)
_LINEAR_CORNER_ATTRS = frozenset({"flow", "color", "ao"})
_MAJORITY_FACE_ATTRS = frozenset({"curve_index", "curve_group", "curve_structure", "curve_member", "curve_bundle_role"})


@dataclass(frozen=True, slots=True)
class PatchStitchOptions:
    """Validated options and callbacks for exact-boundary interior patch stitching."""

    boundary_pairs: tuple[tuple[int, int], ...] | None
    uv_mode: Literal["auto", "fit", "patch"]
    point_id_start: int | None
    face_id_start: int | None
    remap_skin_joints: SkinRemapFn
    synthesize_normals: SynthesizeNormalsFn


@dataclass(frozen=True, slots=True)
class PatchStitchPlan:
    """Resolved row remaps, lazy harmonic weights, and allocated IDs for one patch stitch."""

    kept_rows: NDArray[np.intp]
    old_to_new: NDArray[np.int64]
    patch_interior_rows: NDArray[np.intp]
    patch_to_new: NDArray[np.int64]
    boundary_cage_rows: list[int]
    boundary_patch_rows: list[int]
    patch_to_cage: dict[int, int]
    max_gap_m: float
    _compute_harmonic: Callable[[], NDArray[np.float64]]
    new_point_ids: NDArray[np.uint64]
    new_face_ids: NDArray[np.uint64]
    patch_parent_removed: NDArray[np.intp]
    kept_faces_new: list[list[int]]
    stitched_patch_faces: list[list[int]]
    _harmonic_cache: list[NDArray[np.float64]] = field(default_factory=list, repr=False, compare=False)

    def harmonic_weights(self) -> NDArray[np.float64]:
        """Compute and cache positive mean-value harmonic weights on first use."""
        if not self._harmonic_cache:
            self._harmonic_cache.append(self._compute_harmonic())
        return self._harmonic_cache[0]


@dataclass(frozen=True, slots=True)
class PatchStitchContext:
    """Bundled inputs and plan for stitching attribute tables."""

    cage: MeshTables
    patch: MeshTables
    opening: OpeningTopology
    patch_topo: PatchTopology
    plan: PatchStitchPlan
    options: PatchStitchOptions


@dataclass(slots=True)
class _EdgeBuild:
    kept_edges_new: set[tuple[int, int]]
    patch_edges_new: set[tuple[int, int]]
    out_pairs: list[tuple[int, int]]
    edge_row_by_key: dict[tuple[int, int], int]


def _check_col_shape(level: str, name: str, cage_arr: NDArray[Any], patch_arr: NDArray[Any]) -> None:
    if patch_arr.shape[1:] != cage_arr.shape[1:]:
        message = f"{level} attribute {name!r} shape mismatch: cage {cage_arr.shape[1:]} vs patch {patch_arr.shape[1:]}"
        raise ValueError(message)


def _is_uv_column(name: str) -> bool:
    return name == "uv" or (name.startswith("uv") and name[2:].isascii() and name[2:].isdigit())


def _harmonic_skin(
    cage_joints: NDArray[np.uint16],
    cage_weights: NDArray[np.float32],
    boundary_rows: Sequence[int],
    harmonic: NDArray[np.float64],
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    n_int, width = harmonic.shape[0], cage_joints.shape[1]
    out_j = np.zeros((n_int, width), dtype=np.uint16)
    out_w = np.zeros((n_int, width), dtype=np.float32)
    b_j, b_w = cage_joints[list(boundary_rows)], cage_weights[list(boundary_rows)]
    for row in range(n_int):
        totals: dict[int, float] = {}
        for b_idx, h_val in enumerate(harmonic[row].tolist()):
            if h_val <= 0.0:
                continue
            for j_idx, weight in zip(b_j[b_idx].tolist(), b_w[b_idx].tolist(), strict=True):
                contrib = h_val * float(weight)
                if contrib > 0.0:
                    totals[int(j_idx)] = totals.get(int(j_idx), 0.0) + contrib
        top = sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))[:width]
        total = sum(w for _, w in top)
        if total > 0.0:
            for slot, (j_idx, w_val) in enumerate(top):
                out_j[row, slot] = j_idx
                out_w[row, slot] = w_val / total
    return out_j, out_w


def _align_skin_width(
    raw_j: NDArray[np.uint16],
    raw_w: NDArray[np.float32],
    width: int,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    if raw_j.shape[1] < width:
        pad = width - raw_j.shape[1]
        return (
            np.pad(raw_j, ((0, 0), (0, pad)), constant_values=0),
            np.pad(raw_w, ((0, 0), (0, pad)), constant_values=0.0),
        )
    if raw_j.shape[1] > width:
        order = np.argsort(-raw_w, axis=1)[:, :width]
        top_j = np.take_along_axis(raw_j, order, axis=1)
        top_w = np.take_along_axis(raw_w, order, axis=1)
        sums = top_w.sum(axis=1, keepdims=True)
        np.divide(top_w, sums, out=top_w, where=sums > 0.0)
        return top_j, top_w
    return raw_j, raw_w


def _validate_skin_side(label: str, tables: MeshTables, *, has_named: bool) -> bool:
    has_j, has_w = "skin_joint" in tables.point, "skin_weight" in tables.point
    if has_j != has_w:
        message = f"{label} must have both skin_joint and skin_weight or neither"
        raise ValueError(message)
    if not has_j:
        return False
    j_arr = np.asarray(tables.point["skin_joint"])
    w_arr = np.asarray(tables.point["skin_weight"])
    if j_arr.ndim != _SKIN_NDIM or w_arr.ndim != _SKIN_NDIM or j_arr.shape != w_arr.shape:
        message = f"{label} skin_joint {j_arr.shape} and skin_weight {w_arr.shape} must be matching 2D arrays"
        raise ValueError(message)
    has_own_named = "joints" in tables.whole and len(tables.whole["joints"]) > 0
    if has_named and not has_own_named:
        other = "patch" if label == "cage" else "cage"
        message = f"{label} has unnamed skin_joint while {other} defines whole['joints']"
        raise ValueError(message)
    return True


def _merge_skin_columns(ctx: PatchStitchContext) -> tuple[dict[str, NDArray[Any]], list[str] | None]:
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    has_named = bool(cage.whole.get("joints")) or bool(patch.whole.get("joints"))
    cage_skinned = _validate_skin_side("cage", cage, has_named=has_named)
    patch_skinned = _validate_skin_side("patch", patch, has_named=has_named)
    if not cage_skinned:
        return {}, None
    kept_j = np.asarray(cage.point["skin_joint"])[plan.kept_rows]
    kept_w = np.asarray(cage.point["skin_weight"])[plan.kept_rows]
    if len(plan.patch_interior_rows) == 0:
        return {"skin_joint": kept_j, "skin_weight": kept_w}, None
    if not patch_skinned:
        int_j, int_w = _harmonic_skin(
            np.asarray(cage.point["skin_joint"], dtype=np.uint16),
            np.asarray(cage.point["skin_weight"], dtype=np.float32),
            plan.boundary_cage_rows,
            plan.harmonic_weights(),
        )
        return {
            "skin_joint": np.concatenate([kept_j, int_j.astype(kept_j.dtype)], axis=0),
            "skin_weight": np.concatenate([kept_w, int_w.astype(kept_w.dtype)], axis=0),
        }, None
    raw_j = np.asarray(patch.point["skin_joint"], dtype=np.uint16)[plan.patch_interior_rows]
    raw_w = np.asarray(patch.point["skin_weight"], dtype=np.float32)[plan.patch_interior_rows]
    unified_joints: list[str] | None = None
    if has_named:
        cage_j = [str(j) for j in cage.whole["joints"]]
        patch_j = [str(j) for j in patch.whole["joints"]]
        unified = list(dict.fromkeys([*cage_j, *patch_j]))
        raw_j = ctx.options.remap_skin_joints(raw_j, raw_w, tuple(patch_j), tuple(unified), "patch")
        if len(unified) > len(cage_j):
            unified_joints = unified
    raw_j, raw_w = _align_skin_width(raw_j, raw_w, kept_j.shape[1])
    return {
        "skin_joint": np.concatenate([kept_j, raw_j.astype(kept_j.dtype)], axis=0),
        "skin_weight": np.concatenate([kept_w, raw_w.astype(kept_w.dtype)], axis=0),
    }, unified_joints


def _harmonic_interior_column(name: str, cage_arr: NDArray[Any], plan: PatchStitchPlan) -> NDArray[Any]:
    n_int, tail = len(plan.patch_interior_rows), cage_arr.shape[1:]
    if n_int == 0 or name in _ZERO_INTERIOR_POINT_ATTRS:
        return np.zeros((n_int, *tail), dtype=cage_arr.dtype)
    if name in _MAJORITY_POINT_ATTRS:
        harmonic = plan.harmonic_weights()
        b_vals = cage_arr[plan.boundary_cage_rows]
        out = np.empty((n_int, *tail), dtype=cage_arr.dtype)
        for row in range(n_int):
            votes: dict[Any, float] = {}
            for b_idx, weight in enumerate(harmonic[row].tolist()):
                val = b_vals[b_idx].item() if not tail else tuple(b_vals[b_idx].tolist())
                votes[val] = votes.get(val, 0.0) + weight
            out[row] = max(votes, key=votes.__getitem__)
        return out
    is_linear = (
        name.startswith("morph/") or name in _LINEAR_POINT_ATTRS or name in _UNIT_POINT_VECTORS
    ) and np.issubdtype(cage_arr.dtype, np.floating)
    if not is_linear:
        return np.zeros((n_int, *tail), dtype=cage_arr.dtype)
    flat_b = np.asarray(cage_arr[plan.boundary_cage_rows], dtype=np.float64).reshape(len(plan.boundary_cage_rows), -1)
    solved = (plan.harmonic_weights() @ flat_b).reshape((n_int, *tail))
    if name in _UNIT_POINT_VECTORS:
        norms = np.linalg.norm(solved, axis=1, keepdims=True)
        valid = norms[:, 0] > _NORM_EPS
        solved[valid] /= norms[valid]
        solved[~valid] = _FALLBACK_NORMAL
    return solved.astype(cage_arr.dtype)


def _point_interior_values(
    ctx: PatchStitchContext,
    name: str,
    cage_arr: NDArray[Any],
    kept_col: NDArray[Any],
    int_pos: NDArray[Any],
) -> NDArray[Any]:
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    if name in patch.point:
        patch_arr = np.asarray(patch.point[name])[plan.patch_interior_rows]
        _check_col_shape("point", name, kept_col, patch_arr)
        return patch_arr.astype(kept_col.dtype)
    if name == "rest":
        b_delta = np.asarray(cage_arr[plan.boundary_cage_rows], dtype=np.float64) - np.asarray(
            cage.point["position"][plan.boundary_cage_rows], dtype=np.float64
        )
        return np.asarray((int_pos.astype(np.float64) + plan.harmonic_weights() @ b_delta).astype(kept_col.dtype))
    return _harmonic_interior_column(name, np.asarray(cage_arr), plan)


def build_point_table(ctx: PatchStitchContext) -> tuple[dict[str, Any], list[str] | None]:
    """Build stitched point table keeping outside point columns bit-for-bit identical."""
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    kept_pos = np.asarray(cage.point["position"])[plan.kept_rows]
    int_pos = np.asarray(patch.point["position"], dtype=kept_pos.dtype)[plan.patch_interior_rows]
    point: dict[str, Any] = {
        "id": np.concatenate([np.asarray(cage.point["id"], dtype=np.uint64)[plan.kept_rows], plan.new_point_ids]),
        "position": np.concatenate([kept_pos, int_pos], axis=0),
    }
    skin_cols, unified_joints = _merge_skin_columns(ctx)
    point.update(skin_cols)
    skip = {"id", "position", "skin_joint", "skin_weight"}
    n_int = len(plan.patch_interior_rows)
    for name, cage_arr in cage.point.items():
        if name in skip:
            continue
        kept_col = np.asarray(cage_arr)[plan.kept_rows]
        if n_int == 0:
            point[name] = kept_col
        else:
            int_col = _point_interior_values(ctx, name, np.asarray(cage_arr), kept_col, int_pos)
            point[name] = np.concatenate([kept_col, int_col], axis=0)
    n_kept = len(plan.kept_rows)
    for name, patch_arr in patch.point.items():
        if name not in skip and name not in point and (name == "corner_sharpness" or name.startswith("morph/")):
            arr = np.asarray(patch_arr)
            point[name] = np.concatenate(
                [np.zeros((n_kept, *arr.shape[1:]), dtype=arr.dtype), arr[plan.patch_interior_rows]], axis=0
            )
    return point, unified_joints


def _check_material_indices(label: str, raw: NDArray[Any], n_mats: int) -> None:
    if n_mats == 0 or len(raw) == 0:
        return
    if not np.issubdtype(raw.dtype, np.integer):
        message = f"{label} face['material'] must have integer dtype, got {raw.dtype}"
        raise ValueError(message)
    if int(raw.min()) < 0 or int(raw.max()) >= n_mats:
        message = f"{label} has face['material'] index out of range for {n_mats} material(s)"
        raise ValueError(message)


def _validate_material_side(label: str, face: Mapping[str, Any], mats: Sequence[str], *, has_named: bool) -> None:
    if "material" in face:
        raw = np.asarray(face["material"])
        if raw.ndim != 1:
            message = f"face attribute 'material' shape mismatch: {label} expected 1D, got shape {raw.shape}"
            raise ValueError(message)
        if has_named and not mats:
            other = "patch" if label == "cage" else "cage"
            message = f"{label} has unnamed face['material'] while {other} defines whole['materials']"
            raise ValueError(message)
        _check_material_indices(label, raw, len(mats))
    elif len(mats) > 1:
        message = f"{label} defines {len(mats)} whole['materials'] without face['material']"
        raise ValueError(message)


def _remap_named_patch_materials(
    cage_mats: list[str],
    patch_mats: list[str],
    patch_face: Mapping[str, Any],
    n_patch: int,
    dtype: np.dtype[Any],
) -> tuple[NDArray[Any], list[str] | None]:
    unified = list(dict.fromkeys([*cage_mats, *patch_mats]))
    mat_idx = {m: i for i, m in enumerate(unified)}
    unified_out = unified if len(unified) > len(cage_mats) else None
    if "material" in patch_face:
        lut = np.asarray([mat_idx[m] for m in patch_mats], dtype=dtype)
        return lut[np.asarray(patch_face["material"], dtype=np.intp)], unified_out
    return np.full(n_patch, mat_idx[patch_mats[0]], dtype=dtype), unified_out


def _merge_implicit_cage_material(
    cage_mats: list[str],
    patch_mats: list[str],
    patch_face: Mapping[str, Any],
    counts: tuple[int, int],
) -> tuple[NDArray[Any] | None, list[str] | None]:
    n_kept, n_patch = counts
    if not cage_mats or not patch_mats:
        return None, None
    if "material" not in patch_face and patch_mats == cage_mats:
        return None, None
    kept_mat = np.zeros(n_kept, dtype=np.uint16)
    patch_mat, unified_mats = _remap_named_patch_materials(cage_mats, patch_mats, patch_face, n_patch, kept_mat.dtype)
    return np.concatenate([kept_mat, patch_mat], axis=0), unified_mats


def _merge_face_material(ctx: PatchStitchContext) -> tuple[NDArray[Any] | None, list[str] | None]:
    cage, patch, opening, plan = ctx.cage, ctx.patch, ctx.opening, ctx.plan
    cage_mats = [str(m) for m in cage.whole.get("materials", ())]
    patch_mats = [str(m) for m in patch.whole.get("materials", ())]
    has_named = bool(cage_mats or patch_mats)
    _validate_material_side("cage", cage.face, cage_mats, has_named=has_named)
    _validate_material_side("patch", patch.face, patch_mats, has_named=has_named)

    n_kept, n_patch = int(opening.kept_face_mask.sum()), len(plan.stitched_patch_faces)
    if "material" not in cage.face:
        return _merge_implicit_cage_material(cage_mats, patch_mats, patch.face, (n_kept, n_patch))
    kept_mat = np.asarray(cage.face["material"])[opening.kept_face_mask]
    if "material" not in patch.face and not patch_mats:
        patch_mat = np.asarray(cage.face["material"], dtype=kept_mat.dtype)[plan.patch_parent_removed]
        return np.concatenate([kept_mat, patch_mat], axis=0), None
    if has_named:
        patch_mat, unified_mats = _remap_named_patch_materials(
            cage_mats, patch_mats, patch.face, n_patch, kept_mat.dtype
        )
        return np.concatenate([kept_mat, patch_mat], axis=0), unified_mats
    return np.concatenate([kept_mat, np.asarray(patch.face["material"], dtype=kept_mat.dtype)], axis=0), None


def _merge_face_regions(ctx: PatchStitchContext) -> tuple[dict[str, NDArray[np.bool_]], list[str]]:
    cage, patch, opening, plan = ctx.cage, ctx.patch, ctx.opening, ctx.plan
    kept_mask = opening.kept_face_mask
    n_kept, n_patch = int(kept_mask.sum()), len(plan.stitched_patch_faces)
    patch_has_regions = any(k.startswith("region/") for k in patch.face)
    region_keys = sorted({k for k in (*cage.face, *patch.face) if k.startswith("region/")})
    regions: dict[str, NDArray[np.bool_]] = {}
    for key in region_keys:
        kept_col = (
            np.asarray(cage.face[key], dtype=bool)[kept_mask] if key in cage.face else np.zeros(n_kept, dtype=bool)
        )
        if key in patch.face:
            patch_raw = np.asarray(patch.face[key])
            _check_col_shape("face", key, kept_col, patch_raw)
            patch_col = patch_raw.astype(bool)
        elif patch_has_regions:
            fill = bool(np.asarray(cage.face[key], dtype=bool)[opening.removed_face_rows].all())
            patch_col = np.full(n_patch, fill, dtype=bool)
        else:
            patch_col = np.asarray(cage.face[key], dtype=bool)[plan.patch_parent_removed]
        regions[key] = np.concatenate([kept_col, patch_col], axis=0)
    return regions, region_keys


def build_face_table(ctx: PatchStitchContext) -> tuple[dict[str, Any], list[str] | None]:
    """Build stitched face table keeping outside face columns bit-for-bit identical."""
    cage, patch, opening, plan = ctx.cage, ctx.patch, ctx.opening, ctx.plan
    kept_mask = opening.kept_face_mask
    n_patch = len(plan.stitched_patch_faces)
    face: dict[str, Any] = {
        "id": np.concatenate([np.asarray(cage.face["id"], dtype=np.uint64)[kept_mask], plan.new_face_ids]),
        "size": np.concatenate(
            [
                np.asarray(cage.face["size"], dtype=np.uint32)[kept_mask],
                np.asarray(patch.face["size"], dtype=np.uint32),
            ]
        ),
    }
    regions, region_keys = _merge_face_regions(ctx)
    face.update(regions)
    mat_col, unified_mats = _merge_face_material(ctx)
    if mat_col is not None:
        face["material"] = mat_col
    skip = {"id", "size", "material", *region_keys}
    for name, cage_arr in cage.face.items():
        if name in skip:
            continue
        kept_col = np.asarray(cage_arr)[kept_mask]
        if name in patch.face:
            patch_raw = np.asarray(patch.face[name])
            _check_col_shape("face", name, kept_col, patch_raw)
            patch_col = patch_raw.astype(kept_col.dtype)
        elif name in _MAJORITY_FACE_ATTRS:
            patch_col = np.asarray(cage_arr)[plan.patch_parent_removed]
        else:
            patch_col = np.zeros((n_patch, *kept_col.shape[1:]), dtype=kept_col.dtype)
        face[name] = np.concatenate([kept_col, patch_col], axis=0)
    return face, unified_mats


def _accumulate_boundary_corner(
    accum: dict[int, tuple[NDArray[np.float64], int]],
    vert: int,
    val: NDArray[np.float64],
    meta: tuple[str, int, bool],
) -> None:
    col, point_id, check_split = meta
    if vert not in accum:
        accum[vert] = (val, 1)
        return
    total, count = accum[vert]
    if check_split and float(np.linalg.norm(val - total / count)) > _UV_SPLIT_TOL:
        message = (
            f"cannot fit corner[{col!r}] into replaced boundary frame: UV seam splits opening boundary "
            f"at cage point ID {point_id}; provide patch corner[{col!r}] (uv='patch') "
            "or select faces within one UV island"
        )
        raise ValueError(message)
    accum[vert] = (total + val, count + 1)


def _boundary_corner_values(
    ctx: PatchStitchContext,
    col: str,
    *,
    check_split: bool,
) -> dict[int, NDArray[np.float64]]:
    cage = ctx.cage
    sizes = np.asarray(cage.face["size"], dtype=np.intp)
    starts = np.cumsum(sizes) - sizes
    corner_pts = np.asarray(cage.corner["point"], dtype=np.intp)
    values = np.asarray(cage.corner[col], dtype=np.float64)
    cage_ids = np.asarray(cage.point["id"], dtype=np.uint64)
    opening_verts = {v for loop in ctx.opening.loops for v in loop}
    accum: dict[int, tuple[NDArray[np.float64], int]] = {}
    for f_row in ctx.opening.removed_face_rows.tolist():
        start = int(starts[f_row])
        for c_idx in range(start, start + int(sizes[f_row])):
            vert = int(corner_pts[c_idx])
            if vert in opening_verts:
                _accumulate_boundary_corner(accum, vert, values[c_idx], (col, int(cage_ids[vert]), check_split))
    return {vert: total / count for vert, (total, count) in accum.items()}


def _harmonic_corner_column(ctx: PatchStitchContext, col: str, *, check_split: bool) -> NDArray[Any]:
    plan = ctx.plan
    bnd_map = _boundary_corner_values(ctx, col, check_split=check_split)
    cage_arr = np.asarray(ctx.cage.corner[col])
    vert_vals = np.zeros((len(ctx.patch.point["position"]), *cage_arr.shape[1:]), dtype=np.float64)
    bnd_vals = np.stack([bnd_map[c_row] for c_row in plan.boundary_cage_rows], axis=0)
    for b_idx, p_row in enumerate(plan.boundary_patch_rows):
        vert_vals[p_row] = bnd_vals[b_idx]
    if len(plan.patch_interior_rows) > 0:
        flat_b = bnd_vals.reshape(len(plan.boundary_cage_rows), -1)
        vert_vals[plan.patch_interior_rows] = (plan.harmonic_weights() @ flat_b).reshape(
            (len(plan.patch_interior_rows), *cage_arr.shape[1:])
        )
    return np.asarray(vert_vals[np.asarray(ctx.patch.corner["point"], dtype=np.intp)], dtype=cage_arr.dtype)


def _fan_triangles(faces: Sequence[Sequence[int]]) -> NDArray[np.uint32]:
    tris = [[poly[0], poly[k], poly[k + 1]] for poly in faces for k in range(1, len(poly) - 1)]
    return np.asarray(tris, dtype=np.uint32).reshape(-1, TRIANGLE)


def _patch_uv_tangents(
    ctx: PatchStitchContext,
    out_pos: NDArray[np.float32],
    patch_pts_new: NDArray[np.uint32],
    patch_normals: NDArray[np.float32],
    patch_uv: NDArray[Any] | None,
) -> NDArray[np.float32]:
    tail = np.asarray(ctx.cage.corner["tangent"]).shape[1:]
    n_f64 = patch_normals.astype(np.float64)
    if patch_uv is not None and tail in {(TRIANGLE,), (_TANGENT4_DIM,)}:
        e_u, e_v = normals_kernel.uv_corner_basis(
            out_pos.astype(np.float64),
            patch_pts_new.astype(np.intp),
            np.asarray(ctx.patch.face["size"], dtype=np.int64),
            patch_uv.astype(np.float64),
        )
        tan3 = normals_kernel.orthogonalize_tangents(e_u, n_f64, _DEFAULT_UP_AXIS)
        if tail == (_TANGENT4_DIM,):
            sign = np.where(np.einsum("ij,ij->i", np.cross(n_f64, tan3), e_v) < 0.0, -1.0, 1.0)
            return np.column_stack([tan3, sign]).astype(np.float32)
        return tan3.astype(np.float32)
    tan3 = normals_kernel.orthogonalize_tangents(
        np.broadcast_to(_FALLBACK_TANGENT3, (len(patch_pts_new), TRIANGLE)), n_f64, _DEFAULT_UP_AXIS
    )
    if tail == (_TANGENT4_DIM,):
        return np.column_stack([tan3, np.ones(len(patch_pts_new), dtype=np.float64)]).astype(np.float32)
    return tan3.astype(np.float32)


def _single_uv_column(
    ctx: PatchStitchContext,
    col: str,
    kept_mask: NDArray[np.bool_],
) -> tuple[NDArray[Any], NDArray[Any], str]:
    kept_uv = np.asarray(ctx.cage.corner[col])[kept_mask]
    mode = ctx.options.uv_mode
    take_patch = mode == "patch" or (mode == "auto" and col in ctx.patch.corner)
    if not take_patch:
        patch_uv = _harmonic_corner_column(ctx, col, check_split=True)
        return np.concatenate([kept_uv, patch_uv], axis=0), patch_uv, "fit"
    if col not in ctx.patch.corner:
        message = f"uv='patch' requires corner[{col!r}] on patch"
        raise ValueError(message)
    patch_raw = np.asarray(ctx.patch.corner[col])
    _check_col_shape("corner", col, kept_uv, patch_raw)
    patch_uv = patch_raw.astype(kept_uv.dtype)
    return np.concatenate([kept_uv, patch_uv], axis=0), patch_uv, "patch"


def _merge_uv_columns(
    ctx: PatchStitchContext,
    kept_mask: NDArray[np.bool_],
) -> tuple[dict[str, NDArray[Any]], str, NDArray[Any] | None]:
    mode = ctx.options.uv_mode
    if mode in ("fit", "patch") and "uv" not in ctx.cage.corner:
        message = f"uv={mode!r} requires corner['uv'] on cage"
        raise ValueError(message)
    if mode == "patch" and "uv" not in ctx.patch.corner:
        message = "uv='patch' requires corner['uv'] on patch"
        raise ValueError(message)
    out: dict[str, NDArray[Any]] = {}
    used_uv_mode = "none"
    patch_uv_primary: NDArray[Any] | None = None
    for col in sorted(k for k in ctx.cage.corner if _is_uv_column(k)):
        merged, patch_uv, col_mode = _single_uv_column(ctx, col, kept_mask)
        out[col] = merged
        if col == "uv":
            used_uv_mode = col_mode
            patch_uv_primary = patch_uv
    return out, used_uv_mode, patch_uv_primary


def _merge_shading_corners(
    ctx: PatchStitchContext,
    out_pos: NDArray[np.float32],
    kept_mask: NDArray[np.bool_],
    patch_pts_new: NDArray[np.uint32],
    patch_uv_primary: NDArray[Any] | None,
) -> dict[str, NDArray[Any]]:
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    out: dict[str, NDArray[Any]] = {}
    if not any(k in cage.corner for k in ("normal", "shading_normal", "tangent")):
        return out
    all_tris = _fan_triangles([*plan.kept_faces_new, *plan.stitched_patch_faces])
    v_normals = ctx.options.synthesize_normals(out_pos, all_tris)
    patch_c_normals: NDArray[np.float32] | None = None
    for norm_col in ("normal", "shading_normal"):
        if norm_col not in cage.corner:
            continue
        kept_n = np.asarray(cage.corner[norm_col])[kept_mask]
        if norm_col in patch.corner:
            patch_raw = np.asarray(patch.corner[norm_col])
            _check_col_shape("corner", norm_col, kept_n, patch_raw)
            patch_n = patch_raw.astype(kept_n.dtype)
        else:
            patch_n = v_normals[patch_pts_new].astype(kept_n.dtype)
        if norm_col == "normal":
            patch_c_normals = patch_n
        out[norm_col] = np.concatenate([kept_n, patch_n], axis=0)
    if "tangent" in cage.corner:
        kept_t = np.asarray(cage.corner["tangent"])[kept_mask]
        if "tangent" in patch.corner:
            patch_raw_t = np.asarray(patch.corner["tangent"])
            _check_col_shape("corner", "tangent", kept_t, patch_raw_t)
            patch_t = patch_raw_t.astype(kept_t.dtype)
        else:
            base_n = patch_c_normals if patch_c_normals is not None else v_normals[patch_pts_new]
            patch_t = _patch_uv_tangents(ctx, out_pos, patch_pts_new, base_n, patch_uv_primary).astype(kept_t.dtype)
        out["tangent"] = np.concatenate([kept_t, patch_t], axis=0)
    return out


def build_corner_table(ctx: PatchStitchContext, out_pos: NDArray[np.float32]) -> tuple[dict[str, Any], str]:
    """Build stitched corner table keeping outside corner columns bit-for-bit identical."""
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    kept_mask = np.repeat(ctx.opening.kept_face_mask, cage.face["size"])
    kept_pts_new = plan.old_to_new[np.asarray(cage.corner["point"], dtype=np.intp)[kept_mask]].astype(np.uint32)
    patch_pts_new = plan.patch_to_new[np.asarray(patch.corner["point"], dtype=np.intp)].astype(np.uint32)
    corner: dict[str, Any] = {"point": np.concatenate([kept_pts_new, patch_pts_new], axis=0)}

    uv_cols, used_uv_mode, patch_uv_primary = _merge_uv_columns(ctx, kept_mask)
    corner.update(uv_cols)
    corner.update(_merge_shading_corners(ctx, out_pos, kept_mask, patch_pts_new, patch_uv_primary))

    skip = {"point", "normal", "shading_normal", "tangent", *uv_cols}
    for col, cage_arr in cage.corner.items():
        if col in skip:
            continue
        kept_col = np.asarray(cage_arr)[kept_mask]
        if col in patch.corner:
            patch_raw = np.asarray(patch.corner[col])
            _check_col_shape("corner", col, kept_col, patch_raw)
            patch_col = patch_raw.astype(kept_col.dtype)
        elif col in _LINEAR_CORNER_ATTRS and np.issubdtype(kept_col.dtype, np.floating):
            patch_col = _harmonic_corner_column(ctx, col, check_split=False)
        else:
            patch_col = np.zeros((len(patch_pts_new), *kept_col.shape[1:]), dtype=kept_col.dtype)
        corner[col] = np.concatenate([kept_col, patch_col], axis=0)
    return corner, used_uv_mode


def _collect_surviving_edges(
    cage: MeshTables,
    plan: PatchStitchPlan,
    kept_edges_new: set[tuple[int, int]],
) -> tuple[list[int], list[tuple[int, int]], dict[tuple[int, int], int]]:
    surviving_indices: list[int] = []
    out_pairs: list[tuple[int, int]] = []
    edge_row_by_key: dict[tuple[int, int], int] = {}
    if "point" not in cage.edge or len(cage.edge) <= 1:
        return surviving_indices, out_pairs, edge_row_by_key
    for idx, (u_old, v_old) in enumerate(np.asarray(cage.edge["point"], dtype=np.intp).tolist()):
        u_new, v_new = int(plan.old_to_new[u_old]), int(plan.old_to_new[v_old])
        if u_new < 0 or v_new < 0:
            continue
        key = _undirected(u_new, v_new)
        if key in kept_edges_new:
            edge_row_by_key[key] = len(out_pairs)
            surviving_indices.append(idx)
            out_pairs.append((u_new, v_new))
    return surviving_indices, out_pairs, edge_row_by_key


def _classify_patch_edges(
    patch: MeshTables,
    plan: PatchStitchPlan,
    state: _EdgeBuild,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    patch_append: list[tuple[int, int]] = []
    boundary_updates: list[tuple[int, int]] = []
    if "point" not in patch.edge or len(patch.edge) <= 1:
        return patch_append, boundary_updates
    patch_cols = [k for k in patch.edge if k != "point"]
    for p_idx, (u_p, v_p) in enumerate(np.asarray(patch.edge["point"], dtype=np.intp).tolist()):
        u_new, v_new = int(plan.patch_to_new[u_p]), int(plan.patch_to_new[v_p])
        key = _undirected(u_new, v_new)
        if key not in state.patch_edges_new:
            continue
        if key in state.edge_row_by_key:
            boundary_updates.append((state.edge_row_by_key[key], p_idx))
        elif key in state.kept_edges_new:
            if any(bool(np.any(np.asarray(patch.edge[c])[p_idx])) for c in patch_cols):
                out_row = len(state.out_pairs)
                state.edge_row_by_key[key] = out_row
                state.out_pairs.append((u_new, v_new))
                boundary_updates.append((out_row, p_idx))
        else:
            out_row = len(state.out_pairs)
            state.edge_row_by_key[key] = out_row
            state.out_pairs.append((u_new, v_new))
            patch_append.append((out_row, p_idx))
    return patch_append, boundary_updates


def _apply_boundary_edge_updates(
    col: str,
    column: NDArray[Any],
    p_arr: NDArray[Any],
    boundary_updates: Sequence[tuple[int, int]],
) -> None:
    is_flag = col == "seam" or col.startswith("region/") or column.dtype == np.dtype(bool)
    for out_r, p_r in boundary_updates:
        p_val = p_arr[p_r]
        if is_flag:
            if bool(np.any(p_val)):
                column[out_r] = np.logical_or(column[out_r], p_val)
        elif col == "crease":
            column[out_r] = max(column[out_r], p_val)
        elif not bool(np.any(column[out_r])):
            column[out_r] = p_val


def build_edge_table(ctx: PatchStitchContext) -> dict[str, Any]:
    """Build stitched edge table keeping surviving outside edge columns bit-for-bit identical."""
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    cage_has = "point" in cage.edge and len(cage.edge) > 1
    patch_has = "point" in patch.edge and len(patch.edge) > 1
    if not cage_has and not patch_has:
        return {}
    kept_edges_new = {_undirected(int(plan.old_to_new[u]), int(plan.old_to_new[v])) for u, v in ctx.opening.kept_edges}
    patch_edges_new = {
        _undirected(int(plan.patch_to_new[u]), int(plan.patch_to_new[v])) for u, v in ctx.patch_topo.all_edges
    }
    surviving_indices, out_pairs, edge_row_by_key = _collect_surviving_edges(cage, plan, kept_edges_new)
    cage_col_set = {k for k in cage.edge if k != "point"} if cage_has else set()
    patch_col_set = {k for k in patch.edge if k != "point"} if patch_has else set()
    state = _EdgeBuild(kept_edges_new, patch_edges_new, out_pairs, edge_row_by_key)
    patch_append, boundary_updates = _classify_patch_edges(patch, plan, state)

    n_total, n_surviving = len(out_pairs), len(surviving_indices)
    out_edge: dict[str, Any] = {"point": np.asarray(out_pairs, dtype=np.uint32).reshape(-1, _UV_DIM)}
    surv_arr = np.asarray(surviving_indices, dtype=np.intp)
    append_out = [r for r, _ in patch_append]
    append_patch = [p for _, p in patch_append]
    for col in sorted(cage_col_set | patch_col_set):
        sample = np.asarray(cage.edge[col] if col in cage_col_set else patch.edge[col])
        column = np.zeros((n_total, *sample.shape[1:]), dtype=sample.dtype)
        if col in cage_col_set and n_surviving > 0:
            column[:n_surviving] = np.asarray(cage.edge[col])[surv_arr]
        if col in patch_col_set:
            p_raw = np.asarray(patch.edge[col])
            if col in cage_col_set:
                _check_col_shape("edge", col, sample, p_raw)
            p_arr = p_raw.astype(sample.dtype)
            if append_out:
                column[append_out] = p_arr[append_patch]
            if boundary_updates:
                _apply_boundary_edge_updates(col, column, p_arr, boundary_updates)
        out_edge[col] = column
    return out_edge


def _project_point_to_tri(point: NDArray[np.float64], tri: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    uv = np.linalg.lstsq((tri[1:] - tri[0]).T, point - tri[0], rcond=None)[0]
    bary = np.r_[1.0 - uv.sum(), uv]
    if np.any(bary < 0.0):
        delta = np.roll(tri, -1, axis=0) - tri
        denom = np.sum(delta * delta, axis=1)
        t = np.divide(np.sum((point - tri) * delta, axis=1), denom, out=np.zeros_like(denom), where=denom > 0.0)
        np.clip(t, 0.0, 1.0, out=t)
        candidates = np.diag(1.0 - t) + np.roll(np.diag(t), 1, axis=1)
        bary = candidates[int(np.argmin(np.linalg.norm(candidates @ tri - point, axis=1)))]
    return float(np.linalg.norm(bary @ tri - point)), bary


def _resolve_patch_landmarks(
    patch: MeshTables,
    plan: PatchStitchPlan,
    patch_marks: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    patch_face_row = {int(fid): idx for idx, fid in enumerate(np.asarray(patch.face["id"], dtype=np.uint64).tolist())}
    resolved: dict[str, dict[str, Any]] = {}
    for raw_name, anchor in patch_marks.items():
        name = str(raw_name)
        p_fid = int(anchor["face"])
        if p_fid not in patch_face_row:
            message = f"patch landmark {name!r} references unknown face ID {p_fid}"
            raise ValueError(message)
        new_fid = int(plan.new_face_ids[patch_face_row[p_fid]])
        resolved[name] = {**dict(anchor), "face": new_fid}
    return resolved


def _project_cage_landmarks(
    ctx: PatchStitchContext,
    cage_marks: Mapping[str, Any],
    patch_tris: Sequence[Sequence[NDArray[np.float64]]],
    patch_resolved: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    cage, opening, plan = ctx.cage, ctx.opening, ctx.plan
    cage_face_ids = np.asarray(cage.face["id"], dtype=np.uint64)
    kept_ids = {int(fid) for fid in cage_face_ids[opening.kept_face_mask].tolist()}
    cage_face_row = {int(fid): idx for idx, fid in enumerate(cage_face_ids.tolist())}
    cage_pos_f64 = np.asarray(cage.point["position"], dtype=np.float64)
    landmarks: dict[str, Any] = {}
    for raw_name, anchor in cage_marks.items():
        name = str(raw_name)
        fid = int(anchor["face"])
        if fid not in cage_face_row:
            message = f"cage landmark {name!r} references unknown face ID {fid}"
            raise ValueError(message)
        if fid in kept_ids:
            landmarks[name] = anchor
            continue
        if name in patch_resolved:
            landmarks[name] = patch_resolved[name]
            continue
        old_poly = opening.cage_faces[cage_face_row[fid]]
        tri_k = int(anchor["triangle"])
        if tri_k < 0 or tri_k + _TRI_OFFSET >= len(old_poly):
            message = f"cage landmark {name!r} triangle index {tri_k} is out of range for face {fid}"
            raise ValueError(message)
        pt = (
            np.asarray(anchor["barycentric"], dtype=np.float64)
            @ cage_pos_f64[[old_poly[0], old_poly[tri_k + 1], old_poly[tri_k + _TRI_OFFSET]]]
        )
        hits = (
            (f_i, t_i, _project_point_to_tri(pt, tri))
            for f_i, tris in enumerate(patch_tris)
            for t_i, tri in enumerate(tris)
        )
        best_f, best_t, (_, best_bary) = min(hits, key=lambda hit: hit[2][0])
        landmarks[name] = {
            "face": int(plan.new_face_ids[best_f]),
            "triangle": int(best_t),
            "barycentric": [float(w) for w in best_bary],
        }
    return landmarks


def build_whole_table(
    ctx: PatchStitchContext,
    out_pos: NDArray[np.float32],
    unified_joints: list[str] | None,
    unified_mats: list[str] | None,
) -> dict[str, Any]:
    """Build stitched `whole` metadata, preserving untouched landmarks and projecting replaced ones."""
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    whole: dict[str, Any] = dict(cage.whole)
    if unified_joints is not None:
        whole["joints"] = tuple(unified_joints)
    if unified_mats is not None:
        whole["materials"] = tuple(unified_mats)
    cage_marks = cage.whole.get("landmarks")
    patch_marks = patch.whole.get("landmarks")
    if not cage_marks and not patch_marks:
        return whole

    out_pos_f64 = out_pos.astype(np.float64)
    patch_tris = [
        [out_pos_f64[[poly[0], poly[k], poly[k + 1]]] for k in range(1, len(poly) - 1)]
        for poly in plan.stitched_patch_faces
    ]
    patch_resolved = _resolve_patch_landmarks(patch, plan, patch_marks) if isinstance(patch_marks, Mapping) else {}
    landmarks = (
        _project_cage_landmarks(ctx, cage_marks, patch_tris, patch_resolved) if isinstance(cage_marks, Mapping) else {}
    )
    for name, anchor in patch_resolved.items():
        if name not in landmarks:
            landmarks[name] = anchor
    whole["landmarks"] = landmarks
    return whole


def collect_dropped_attributes(patch: MeshTables, out_tables: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Report patch-only attributes omitted from output because `cage` lacks them."""
    dropped: list[str] = []
    for level, patch_tbl in (
        ("point", patch.point),
        ("corner", patch.corner),
        ("face", patch.face),
        ("edge", patch.edge),
        ("whole", patch.whole),
    ):
        out_tbl = out_tables[level]
        for key in patch_tbl:
            if level == "edge" and key == "point":
                continue
            if level == "whole" and key == "landmarks" and not patch_tbl[key]:
                continue
            if key not in out_tbl:
                dropped.append(f"{level}.{key}")
    return sorted(dropped)
