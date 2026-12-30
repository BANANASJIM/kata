"""Pure-array attribute table builders for exact-boundary interior patch stitching."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.kernels import normals as normals_kernel
from kata.kernels.mesh import carry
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
_UV_SPLIT_TOL = 1e-5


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


def _patch_skin(ctx: PatchStitchContext) -> tuple[dict[str, NDArray[Any]], list[str] | None]:
    """The skin of the patch over the joints of both, where both have one, and those joints when there are more."""
    cage, patch = ctx.cage, ctx.patch
    has_named = bool(cage.whole.get("joints")) or bool(patch.whole.get("joints"))
    cage_skinned = _validate_skin_side("cage", cage, has_named=has_named)
    patch_skinned = _validate_skin_side("patch", patch, has_named=has_named)
    if not (cage_skinned and patch_skinned):
        return {}, None
    joints = np.asarray(patch.point["skin_joint"], dtype=np.uint16)[ctx.plan.patch_interior_rows]
    weights = np.asarray(patch.point["skin_weight"], dtype=np.float32)[ctx.plan.patch_interior_rows]
    unified_joints: list[str] | None = None
    if has_named and len(joints):
        cage_j = [str(j) for j in cage.whole["joints"]]
        patch_j = [str(j) for j in patch.whole["joints"]]
        unified = list(dict.fromkeys([*cage_j, *patch_j]))
        joints = ctx.options.remap_skin_joints(joints, weights, tuple(patch_j), tuple(unified), "patch")
        unified_joints = unified if len(unified) > len(cage_j) else None
    joints, weights = _align_skin_width(joints, weights, cage.point["skin_joint"].shape[1])
    return {"skin_joint": joints, "skin_weight": weights}, unified_joints


def _merged(
    ctx: PatchStitchContext,
    element: str,
    rows: tuple[NDArray[Any], NDArray[Any] | slice],
    made: Mapping[str, NDArray[Any]],
    sources: Callable[[], carry.Sources],
) -> dict[str, NDArray[Any]]:
    """The columns of an element over the kept `rows` of the cage and then those of the patch.

    New rows are the `made` ones, else what the patch has, else carried from the cage by `sources`. A column that only
    the patch has stays when its rule says what an element without a value has.
    """
    old, new = getattr(ctx.cage, element), getattr(ctx.patch, element)
    kept, inner = rows
    added = dict(made)
    for name in sorted((old.keys() & new.keys()) - made.keys()):
        _check_col_shape(element, name, old[name], new[name])
        added[name] = new[name][inner]
    if missing := sorted(old.keys() - added.keys()):
        added |= carry.carried(ctx.cage, element, missing, sources(), made.get("position"))
    out = {name: np.concatenate([old[name][kept], np.asarray(added[name], dtype=old[name].dtype)]) for name in old}
    for name in sorted(new.keys() - old.keys()):
        rule = ctx.cage.rule(element, name)
        if "default" in rule:
            values = new[name][inner]
            out[name] = np.concatenate([carry.blank(values, len(old["id"][kept]), rule), values])
    return out


def build_point_table(ctx: PatchStitchContext) -> tuple[dict[str, Any], list[str] | None]:
    """Build stitched point table keeping outside point columns bit-for-bit identical."""
    plan = ctx.plan
    skin, unified_joints = _patch_skin(ctx)
    made = {"id": plan.new_point_ids, "position": ctx.patch.point["position"][plan.patch_interior_rows], **skin}
    point = _merged(
        ctx,
        "point",
        (plan.kept_rows, plan.patch_interior_rows),
        made,
        lambda: carry.weighted(plan.harmonic_weights(), np.asarray(plan.boundary_cage_rows)),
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


def _patch_regions(ctx: PatchStitchContext) -> dict[str, NDArray[np.bool_]]:
    """Which regions of the cage the faces of the patch are in, where the patch does not say."""
    cage, patch, opening, plan = ctx.cage, ctx.patch, ctx.opening, ctx.plan
    keys = [name for name in cage.face if name.startswith("region/") and name not in patch.face]
    if any(name.startswith("region/") for name in patch.face):
        count = len(plan.stitched_patch_faces)
        return {key: np.full(count, cage.face[key][opening.removed_face_rows].all()) for key in keys}
    return {key: cage.face[key][plan.patch_parent_removed] for key in keys}


def build_face_table(ctx: PatchStitchContext) -> tuple[dict[str, Any], list[str] | None]:
    """Build stitched face table keeping outside face columns bit-for-bit identical."""
    material, unified_mats = _merge_face_material(ctx)
    made = {"id": ctx.plan.new_face_ids, **_patch_regions(ctx)}
    face = _merged(
        ctx,
        "face",
        (ctx.opening.kept_face_mask, slice(None)),
        made,
        lambda: carry.copies(ctx.plan.patch_parent_removed),
    )
    return face | ({} if material is None else {"material": material}), unified_mats


def _corner_sources(ctx: PatchStitchContext) -> carry.Sources:
    """Where the corners of the patch come from: the removed corners around the opening, spread over the patch."""
    plan = ctx.plan
    corners, columns = _opening_corners(ctx)
    at_rim = np.zeros((len(plan.boundary_cage_rows), len(corners)))
    at_rim[columns, np.arange(len(corners))] = 1.0
    at_rim /= at_rim.sum(axis=1, keepdims=True)
    at_point = np.zeros((len(ctx.patch.point["id"]), len(corners)))
    at_point[plan.boundary_patch_rows] = at_rim
    at_point[plan.patch_interior_rows] = plan.harmonic_weights() @ at_rim
    return carry.weighted(at_point[ctx.patch.corner["point"]], corners)


def _opening_corners(ctx: PatchStitchContext) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The corners of removed faces at the opening, and which of its points each one is at."""
    points = np.asarray(ctx.cage.corner["point"], dtype=np.intp)
    column = np.full(len(ctx.cage.point["id"]), -1, dtype=np.intp)
    column[ctx.plan.boundary_cage_rows] = np.arange(len(ctx.plan.boundary_cage_rows))
    removed = np.repeat(~ctx.opening.kept_face_mask, ctx.cage.face["size"])
    corners = np.flatnonzero(removed & (column[points] >= 0))
    return corners, column[points[corners]]


def _check_one_island(ctx: PatchStitchContext, name: str) -> None:
    corners, columns = _opening_corners(ctx)
    values = np.asarray(ctx.cage.corner[name], dtype=np.float64)[corners]
    _, first = np.unique(columns, return_index=True)
    split = np.linalg.norm(values - values[first][columns], axis=1) > _UV_SPLIT_TOL
    if split.any():
        point_id = int(ctx.cage.point["id"][ctx.plan.boundary_cage_rows[columns[np.argmax(split)]]])
        message = (
            f"cannot fit corner[{name!r}] into replaced boundary frame: UV seam splits opening boundary "
            f"at cage point ID {point_id}; provide patch corner[{name!r}] (uv='patch') "
            "or select faces within one UV island"
        )
        raise ValueError(message)


def _fitted_uvs(ctx: PatchStitchContext) -> tuple[list[str], str]:
    """The UV columns that do not come from the patch, and the mode that `uv` gets."""
    mode, held, given = ctx.options.uv_mode, ctx.cage.corner, ctx.patch.corner
    if mode != "auto" and "uv" not in held:
        message = f"uv={mode!r} requires corner['uv'] on cage"
        raise ValueError(message)
    names = sorted(name for name in held if carry.is_uv(name))
    if mode == "patch" and (missing := [name for name in names if name not in given]):
        message = f"uv='patch' requires corner[{missing[0]!r}] on patch"
        raise ValueError(message)
    fitted = [name for name in names if mode == "fit" or name not in given]
    if "uv" not in held:
        return fitted, "none"
    return fitted, "fit" if "uv" in fitted else "patch"


def _fan_triangles(faces: Sequence[Sequence[int]]) -> NDArray[np.uint32]:
    tris = [[poly[0], poly[k], poly[k + 1]] for poly in faces for k in range(1, len(poly) - 1)]
    return np.asarray(tris, dtype=np.uint32).reshape(-1, TRIANGLE)


def _patch_surface(
    ctx: PatchStitchContext, positions: NDArray[np.float32], points: NDArray[np.uint32], uv: NDArray[Any] | None
) -> dict[str, NDArray[Any]]:
    """The normals and tangents of the patch that it does not bring itself."""
    needed = carry.on_surface(ctx.cage, "corner", np.empty((0, TRIANGLE))).keys()
    if needed <= ctx.patch.corner.keys():
        return {}
    faces = [*ctx.plan.kept_faces_new, *ctx.plan.stitched_patch_faces]
    normals = ctx.options.synthesize_normals(positions, _fan_triangles(faces))[points]
    basis = None
    if uv is not None:
        sizes = np.asarray(ctx.patch.face["size"], dtype=np.int64)
        basis = normals_kernel.uv_corner_basis(
            positions.astype(np.float64), points.astype(np.intp), sizes, uv.astype(np.float64)
        )
    made = carry.on_surface(ctx.cage, "corner", ctx.patch.corner.get("normal", normals), basis)
    return {name: made[name] for name in needed - ctx.patch.corner.keys()}


def build_corner_table(ctx: PatchStitchContext, out_pos: NDArray[np.float32]) -> tuple[dict[str, Any], str]:
    """Build stitched corner table keeping outside corner columns bit-for-bit identical."""
    cage, patch, plan = ctx.cage, ctx.patch, ctx.plan
    kept = np.repeat(ctx.opening.kept_face_mask, cage.face["size"])
    points = plan.patch_to_new[patch.corner["point"]].astype(np.uint32)
    fitted, uv_mode = _fitted_uvs(ctx)
    for name in fitted:
        _check_one_island(ctx, name)
    sources = functools.cache(lambda: _corner_sources(ctx))
    made = carry.carried(cage, "corner", fitted, sources()) if fitted else {}
    uv = made.get("uv", patch.corner.get("uv")) if "uv" in cage.corner else None
    made |= {"point": points, **_patch_surface(ctx, out_pos, points, uv)}
    corner = _merged(ctx, "corner", (kept, slice(None)), made, sources)
    corner["point"] = np.concatenate([plan.old_to_new[cage.corner["point"][kept]].astype(np.uint32), points])
    return corner, uv_mode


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
            if any(np.any(patch.edge[c][p_idx] != carry.nothing(patch.rule("edge", c))) for c in patch_cols):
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
        rule = cage.rule("edge", col)
        column = carry.blank(sample, n_total, rule)
        if col in cage_col_set and n_surviving > 0:
            column[:n_surviving] = np.asarray(cage.edge[col])[surv_arr]
        if col in patch_col_set:
            p_raw = np.asarray(patch.edge[col])
            if col in cage_col_set:
                _check_col_shape("edge", col, sample, p_raw)
            p_arr = p_raw.astype(sample.dtype)
            if append_out:
                column[append_out] = p_arr[append_patch]
            for out_row, patch_row in boundary_updates:
                column[out_row], _ = carry.joined(column[out_row], p_arr[patch_row], rule)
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
