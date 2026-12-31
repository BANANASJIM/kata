"""Pure-array skin weight painting, palette cleanup, polygon adjacency, and Laplacian smoothing."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

_MIN_POLY_EDGES = 2
_EDGE_PAIR = np.dtype([("a", np.uint64), ("b", np.uint64)])
_UINT16_MAX = int(np.iinfo(np.uint16).max)
_P95_PERCENTILE = 95


@dataclass(frozen=True, slots=True)
class SmoothParams:
    """Scalar parameters for Laplacian 1-ring weight smoothing."""

    iterations: int
    relax: float
    limit: int


@dataclass(slots=True)
class _PaintTarget:
    joints: NDArray[np.uint16]
    weights: NDArray[np.float32]
    overwritten: NDArray[np.bool_]
    rows_by_id: Mapping[int, list[int]]
    joint_index: Mapping[str, int] | None
    seen: set[int]


@dataclass(frozen=True, slots=True)
class _SmoothSubgraph:
    first: NDArray[np.uint32]
    sub_pts: NDArray[np.intp]
    sub_selected: NDArray[np.bool_]
    edge_u: NDArray[np.intp]
    edge_v: NDArray[np.intp]
    active_joints: NDArray[np.uint16]
    w_init: NDArray[np.float64]


def joint_index(names: Sequence[str], name: str, *, label: str = "skeleton") -> int:
    """Resolve `name` in `names` or raise ValueError listing the available joints."""
    try:
        return names.index(name)
    except ValueError as err:
        message = f"unknown joint {name!r} in {label}; available joints: {list(names)}"
        raise ValueError(message) from err


def paint_indices(
    values: Mapping[str, Any], joint_index: Mapping[str, int] | None, max_joint: int
) -> NDArray[np.int64]:
    if joint_index is not None:
        resolved: list[int] = []
        for name in values:
            idx = joint_index.get(name)
            if idx is None:
                known = sorted(joint_index)
                close = difflib.get_close_matches(str(name), known, n=3)
                hint = f"; did you mean {' or '.join(map(repr, close))}?" if close else ""
                message = f"Unknown joint {name!r}{hint}; available joints: {known}"
                raise ValueError(message)
            resolved.append(idx)
        return np.asarray(resolved, dtype=np.int64)
    resolved_idx: list[int] = []
    for j in values:
        idx = int(j)
        if idx < 0 or idx > max_joint:
            message = "Supply joint indices that fit uint16"
            raise ValueError(message)
        resolved_idx.append(idx)
    return np.asarray(resolved_idx, dtype=np.int64)


def _valid_paint_weights(w: NDArray[np.float32]) -> bool:
    return bool(np.isfinite(w).all()) and not bool((w < 0).any()) and float(w.sum()) > 0.0


def _apply_paint_row(target: _PaintTarget, row: Mapping[str, Any]) -> None:
    key = row["point"]
    pid = int(key) if isinstance(key, int | np.integer) and not isinstance(key, bool | np.bool_) else None
    found = None if pid is None else target.rows_by_id.get(pid)
    values = row["weights"]
    indices = paint_indices(values, target.joint_index, _UINT16_MAX)
    w = np.asarray(list(values.values()), np.float32)
    if pid is None or pid in target.seen or found is None or not _valid_paint_weights(w):
        message = f"Supply each existing point once with nonnegative weights and positive mass: {key}"
        raise ValueError(message)
    target.seen.add(pid)
    row_sel: int | list[int] = found[0] if len(found) == 1 else found
    target.overwritten[row_sel] = True
    order = np.lexsort((indices, -w))
    order = order[w[order] > 0]
    w_pos = w[order]
    target.joints[row_sel] = 0
    target.weights[row_sel] = 0.0
    target.joints[row_sel, : len(order)] = indices[order]
    target.weights[row_sel, : len(order)] = w_pos / w_pos.sum()


def paint_weights(
    n_points: int,
    rows_by_id: Mapping[int, list[int]],
    rows: Sequence[Mapping[str, Any]],
    *,
    old_skin: tuple[NDArray[Any] | None, NDArray[Any] | None] = (None, None),
    joint_index: Mapping[str, int] | None = None,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], bool] | None:
    """Apply per-point painted weights onto dense `(joints, weights)` arrays; returns None if width is 0."""
    old_joints, old_weights = old_skin
    width = max(
        [
            old_joints.shape[1] if old_joints is not None else 0,
            *(len(row["weights"]) for row in rows),
        ]
    )
    if width == 0:
        return None
    joints = np.zeros((n_points, width), np.uint16)
    weights = np.zeros_like(joints, dtype=np.float32)
    if old_joints is not None:
        joints[:, : old_joints.shape[1]] = old_joints
    if old_weights is not None:
        weights[:, : old_weights.shape[1]] = old_weights
    target = _PaintTarget(
        joints=joints,
        weights=weights,
        overwritten=np.zeros(n_points, dtype=bool),
        rows_by_id=rows_by_id,
        joint_index=joint_index,
        seen=set(),
    )
    for row in rows:
        _apply_paint_row(target, row)
    zero_rows = np.flatnonzero(weights.sum(axis=1) <= 0.0)
    if len(zero_rows) > 0:
        message = (
            f"skin_paint left {len(zero_rows)} of {n_points} point(s) with zero skin weight; "
            "paint every point on an unskinned geometry or bind weights before partial painting"
        )
        raise ValueError(message)
    return joints, weights, bool(target.overwritten.all())


def validate_extend_skin(*, has_joint: bool, has_weight: bool, names: Sequence[str]) -> None:
    """Validate paired skin columns and skeleton joint palette for `extend_joints`."""
    if has_joint != has_weight:
        message = "geometry must carry both skin_joint and skin_weight, or neither"
        raise ValueError(message)
    validate_skeleton_palette(names)


def validate_unique_palette(names: Sequence[str]) -> None:
    """Ensure geometry `whole['joints']` contains unique joint names."""
    if len(set(names)) != len(names):
        message = "geometry whole['joints'] must contain unique joint names"
        raise ValueError(message)


def validate_skeleton_palette(names: Sequence[str]) -> None:
    """Ensure skeleton joint names are unique and fit within `uint16` indices."""
    if len(set(names)) != len(names):
        message = "Skeleton joint names must be unique"
        raise ValueError(message)
    if len(names) > _UINT16_MAX + 1:
        message = "Skeleton joint count exceeds uint16 capacity"
        raise ValueError(message)


_SKIN_NDIM = 2


def influence_rows(
    raw_joints: NDArray[np.uint16], raw_weights: NDArray[np.float32]
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Keep a single influence per point as a one-column matrix."""
    joints = raw_joints[:, np.newaxis] if raw_joints.ndim == 1 else raw_joints
    weights = raw_weights[:, np.newaxis] if raw_weights.ndim == 1 else raw_weights
    if joints.ndim != _SKIN_NDIM or joints.shape != weights.shape:
        message = f"skin_joint shape {raw_joints.shape} does not match skin_weight shape {raw_weights.shape}"
        raise ValueError(message)
    return joints, weights


def skin_rows(
    point_ids: NDArray[Any], raw_joints: NDArray[np.uint16], raw_weights: NDArray[np.float32]
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    joints, weights = influence_rows(raw_joints, raw_weights)
    if len(weights) == 0:
        return joints, weights
    if not bool(np.isfinite(weights).all()) or bool((weights < 0.0).any()):
        message = "skin_weight values must be finite and nonnegative"
        raise ValueError(message)
    zero_rows = np.flatnonzero(weights.astype(np.float64).sum(axis=1) <= 0.0)
    if len(zero_rows) > 0:
        sample_ids = point_ids[zero_rows[:8]].tolist()
        message = (
            f"Found {len(zero_rows)} vertex(es) with zero total skin_weight "
            f"(sample point IDs: {sample_ids}); bind or paint all vertices before posing"
        )
        raise ValueError(message)
    return joints, weights


def bind_rigid_rows(
    point: Mapping[str, NDArray[Any]], mask: NDArray[np.bool_], joint: int, joint_count: int
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    joints, weights = point["skin_joint"].copy(), point["skin_weight"].copy()
    if not joints.size or joints.shape != weights.shape or joints.ndim not in (1, _SKIN_NDIM):
        message = "skin_joint and skin_weight need matching nonempty rows"
        raise ValueError(message)
    joints = joints.reshape(len(mask), -1)
    weights = weights.reshape(len(mask), -1)
    joints[mask] = 0
    weights[mask] = 0
    joints[mask, 0] = joint
    weights[mask, 0] = 1
    skin_rows(point["id"], joints, weights)
    if ((joints >= joint_count) & (weights > 0)).any():
        message = "weighted skin_joint indices out of range for skeleton"
        raise ValueError(message)
    return joints, weights


def clean_unpaletted_joints(
    joints: NDArray[np.uint16], weights: NDArray[np.float32], n_joints: int
) -> NDArray[np.uint16] | None:
    """Validate active joint indices against `n_joints` and zero nonzero joint indices on zero-weight slots."""
    weighted = weights > 0
    oob = (joints >= n_joints) & weighted
    if bool(oob.any()):
        bad = np.unique(joints[oob]).tolist()
        message = f"geometry has weighted skin_joint indices {bad} out of range for {n_joints} joints"
        raise ValueError(message)
    dirty = (~weighted) & (joints != 0)
    if not bool(dirty.any()):
        return None
    cleaned = joints.copy()
    cleaned[dirty] = 0
    return cleaned


def distance_to_segments(point: NDArray[np.float64], segments: NDArray[np.float64]) -> float:
    """How far a point is from the nearest of the segments `(S, 2, 3)`."""
    start, way = segments[:, 0], segments[:, 1] - segments[:, 0]
    length = np.maximum((way * way).sum(axis=1), np.finfo(np.float64).tiny)
    along = np.clip(((point - start) * way).sum(axis=1) / length, 0, 1)
    return float(np.linalg.norm(start + along[:, None] * way - point, axis=1).min())


def strongest(shares: NDArray[np.float64], limit: int) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """The `limit` largest of the shares `(points, joints)`, largest first, summing to one, and their joints."""
    order = np.argsort(-shares, axis=1, kind="stable")[:, :limit]
    weights = np.take_along_axis(shares, order, axis=1)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.where(weights > 0, order, 0).astype(np.uint16), weights.astype(np.float32)


def polygon_edges(corner_points: NDArray[Any], face_sizes: NDArray[Any]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Unique undirected original polygon edges `(u, v)` excluding fan triangulation diagonals."""
    if len(face_sizes) == 0 or len(corner_points) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    sizes = np.asarray(face_sizes, dtype=np.int64)
    corners = np.asarray(corner_points, dtype=np.intp)
    valid = sizes >= _MIN_POLY_EDGES
    if not bool(valid.any()):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    starts = np.cumsum(sizes) - sizes
    ends = starts + sizes
    nxt = np.arange(len(corners), dtype=np.int64) + 1
    nxt[ends[valid] - 1] = starts[valid]
    if bool(valid.all()):
        u_raw = corners
        v_raw = corners[nxt]
    else:
        keep = np.repeat(valid, sizes)
        u_raw = corners[keep]
        v_raw = corners[nxt[keep]]
    non_self = u_raw != v_raw
    u_raw = u_raw[non_self]
    v_raw = v_raw[non_self]
    if len(u_raw) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    lo = np.minimum(u_raw, v_raw)
    hi = np.maximum(u_raw, v_raw)
    pairs = np.stack([lo.astype(np.uint64), hi.astype(np.uint64)], axis=1)
    keys = np.ascontiguousarray(pairs).view(_EDGE_PAIR).ravel()
    _, unique_idx = np.unique(keys, return_index=True)
    return np.asarray(lo[unique_idx], dtype=np.intp), np.asarray(hi[unique_idx], dtype=np.intp)


def select_point_ids(n_pts: int, rows_by_id: Mapping[int, list[int]], wanted: NDArray[np.uint64]) -> NDArray[np.bool_]:
    """Boolean vertex selection mask from validated uint64 point IDs."""
    selected = np.zeros(n_pts, dtype=bool)
    if len(wanted) == 0:
        return selected
    missing = [int(pid) for pid in wanted if int(pid) not in rows_by_id]
    if missing:
        message = f"Unknown point IDs: {missing}"
        raise ValueError(message)
    for pid in wanted:
        selected[rows_by_id[int(pid)]] = True
    return selected


def select_region_points(
    n_pts: int,
    corner_points: NDArray[Any],
    face_sizes: NDArray[Any],
    face_mask: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Boolean vertex selection mask for all points incident to `face_mask`."""
    selected = np.zeros(n_pts, dtype=bool)
    if bool(face_mask.any()):
        sizes = np.asarray(face_sizes, dtype=np.int64)
        corner_mask = np.repeat(face_mask, sizes)
        selected[np.asarray(corner_points, dtype=np.intp)[corner_mask]] = True
    return selected


def _prune_one_row(
    row_w: NDArray[np.float64], active_joints: NDArray[np.uint16], limit: int
) -> tuple[NDArray[np.uint16], NDArray[np.float32], float]:
    pos_idx = np.flatnonzero(row_w > 0.0)
    if len(pos_idx) == 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.float32), 0.0
    pos_w = row_w[pos_idx]
    pos_j = active_joints[pos_idx]
    order = np.lexsort((pos_j, -pos_w))[:limit]
    kept_j = pos_j[order]
    kept_w = pos_w[order]
    kept_sum = float(kept_w.sum())
    if kept_sum <= 0.0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.float32), 0.0
    dropped = max(0.0, float(pos_w.sum()) - kept_sum)
    norm_w = (kept_w / kept_sum).astype(np.float32)
    nz = norm_w > 0.0
    kept_j = kept_j[nz]
    norm_w = norm_w[nz]
    return np.asarray(kept_j, dtype=np.uint16), np.asarray(norm_w / norm_w.sum(), dtype=np.float32), dropped


def _laplacian_smooth(graph: _SmoothSubgraph, iterations: int, relax: float) -> NDArray[np.float64]:
    n_sub = len(graph.sub_pts)
    remap = np.full(len(graph.first), -1, dtype=np.intp)
    remap[graph.sub_pts] = np.arange(n_sub, dtype=np.intp)
    u_sub = remap[graph.edge_u]
    v_sub = remap[graph.edge_v]
    u_sel = graph.sub_selected[u_sub]
    v_sel = graph.sub_selected[v_sub]
    src = np.concatenate([v_sub[u_sel], u_sub[v_sel]])
    dst = np.concatenate([u_sub[u_sel], v_sub[v_sel]])
    deg = np.bincount(dst, minlength=n_sub)
    has_nb = graph.sub_selected & (deg > 0)
    inv_deg = np.zeros(n_sub, dtype=np.float64)
    inv_deg[has_nb] = 1.0 / deg[has_nb]
    # One row per cut point before the first round, with each distinct neighbor counted just once.
    leader = remap[graph.first[graph.sub_pts]]
    out = np.zeros_like(graph.w_init)
    np.add.at(out, leader, graph.w_init)
    out /= np.bincount(leader, minlength=n_sub).clip(min=1)[:, None]
    for _ in range(iterations):
        neighbor_sum = np.zeros_like(out)
        np.add.at(neighbor_sum, dst, out[src])
        out[has_nb] = (1.0 - relax) * out[has_nb] + relax * (neighbor_sum[has_nb] * inv_deg[has_nb, None])
    return out[leader]


def _prune_selected_rows(
    graph: _SmoothSubgraph,
    w_smooth: NDArray[np.float64],
    sel_local: NDArray[np.intp],
    limit: int,
) -> tuple[list[NDArray[np.uint16]], list[NDArray[np.float32]], dict[str, float]]:
    chosen_j: list[NDArray[np.uint16]] = []
    chosen_w: list[NDArray[np.float32]] = []
    max_delta = 0.0
    sum_delta = 0.0
    max_dropped = 0.0
    act_index = {int(j): col for col, j in enumerate(graph.active_joints)}
    for local_v in sel_local:
        kept_j, norm_w, dropped = _prune_one_row(w_smooth[local_v], graph.active_joints, limit)
        chosen_j.append(kept_j)
        chosen_w.append(norm_w)
        max_dropped = max(max_dropped, dropped)
        final_dense = np.zeros(len(graph.active_joints), dtype=np.float64)
        for j_idx, weight_val in zip(kept_j, norm_w, strict=True):
            final_dense[act_index[int(j_idx)]] = float(weight_val)
        delta = float(np.max(np.abs(final_dense - graph.w_init[local_v])))
        max_delta = max(max_delta, delta)
        sum_delta += delta
    mean_delta = sum_delta / len(sel_local) if len(sel_local) else 0.0
    stats = {
        "max_weight_delta": max_delta,
        "mean_weight_delta": mean_delta,
        "max_dropped_weight": max_dropped,
    }
    return chosen_j, chosen_w, stats


def _prune_smoothed_rows(
    orig_j: NDArray[np.uint16],
    orig_w: NDArray[np.float32],
    graph: _SmoothSubgraph,
    w_smooth: NDArray[np.float64],
    limit: int,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], dict[str, float]]:
    sel_local = np.flatnonzero(graph.sub_selected)
    chosen_j, chosen_w, stats = _prune_selected_rows(graph, w_smooth, sel_local, limit)
    max_k = max((len(arr) for arr in chosen_j), default=0)
    full_selection = len(sel_local) == len(orig_j)
    width = max(1, max_k) if full_selection else max(orig_j.shape[1], max_k)
    out_j = np.zeros((len(orig_j), width), dtype=np.uint16)
    out_w = np.zeros((len(orig_j), width), dtype=np.float32)
    if not full_selection:
        out_j[:, : orig_j.shape[1]] = orig_j
        out_w[:, : orig_w.shape[1]] = orig_w
    for local_v, kj, kw in zip(sel_local, chosen_j, chosen_w, strict=True):
        global_v = int(graph.sub_pts[local_v])
        out_j[global_v] = 0
        out_w[global_v] = 0.0
        if len(kj):
            out_j[global_v, : len(kj)] = kj
            out_w[global_v, : len(kj)] = kw
    return out_j, out_w, stats


def validate_smooth_skin(
    raw_joints: NDArray[Any] | None, raw_weights: NDArray[Any] | None, n_joints: int
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Validate presence and index bounds of skin arrays for `smooth_weights`."""
    if raw_joints is None or raw_weights is None:
        message = "geometry must carry skin_joint and skin_weight"
        raise ValueError(message)
    joints, weights = influence_rows(np.asarray(raw_joints, dtype=np.uint16), np.asarray(raw_weights, dtype=np.float32))
    if bool(((joints >= n_joints) & (weights > 0)).any()):
        message = "skin_joint index out of range for skeleton"
        raise ValueError(message)
    return joints, weights


def smooth_skin_weights(
    original: tuple[NDArray[np.uint16], NDArray[np.float32]],
    selected: NDArray[np.bool_],
    topology: tuple[NDArray[np.uint32], NDArray[np.uint32]],
    params: SmoothParams,
    seams: tuple[NDArray[np.uint32], Sequence[tuple[int, float]]],
) -> tuple[tuple[NDArray[np.uint16], NDArray[np.float32]] | None, dict[str, Any]]:
    """Run Laplacian 1-ring weight smoothing on selected vertices and return `(updated_skin_or_none, report)`."""
    orig_j, orig_w = original
    first, undecided = seams
    locked = np.zeros(len(first), dtype=bool)
    locked[first[~selected]] = True
    selected = ~locked[first]
    n_selected = int(np.count_nonzero(selected))
    report: dict[str, Any] = {
        "smoothed_points": n_selected,
        "undecided": [],
        "seam_groups_welded": 0,
        "seam_vertices_welded": 0,
        "iterations": params.iterations,
        "relax": params.relax,
        "limit": params.limit,
        "max_weight_delta": 0.0,
        "mean_weight_delta": 0.0,
        "max_dropped_weight": 0.0,
    }
    if n_selected == 0 or params.iterations == 0 or params.relax == 0.0:
        return None, report

    corner_points, face_sizes = topology
    counts = np.bincount(first[selected])
    report["seam_groups_welded"] = int((counts > 1).sum())
    report["seam_vertices_welded"] = int(counts[counts > 1].sum())
    edge_u, edge_v = polygon_edges(first[corner_points], face_sizes)
    touch = selected[edge_u] | selected[edge_v]
    sub_mask = selected.copy()
    sub_mask[edge_u[touch]] = True
    sub_mask[edge_v[touch]] = True
    sub_pts = np.flatnonzero(sub_mask[first])
    sub_selected = selected[sub_pts]

    sub_j, sub_w = orig_j[sub_pts], orig_w[sub_pts]
    active_joints = np.unique(sub_j[sub_w > 0]).astype(np.uint16)
    if len(active_joints) == 0:
        return None, report

    w_init = np.zeros((len(sub_pts), len(active_joints)), dtype=np.float64)
    pos_rows, pos_cols = np.nonzero(sub_w > 0)
    np.add.at(
        w_init,
        (pos_rows, np.searchsorted(active_joints, sub_j[pos_rows, pos_cols])),
        sub_w[pos_rows, pos_cols].astype(np.float64),
    )
    graph = _SmoothSubgraph(
        first=first,
        sub_pts=sub_pts,
        sub_selected=sub_selected,
        edge_u=edge_u[touch],
        edge_v=edge_v[touch],
        active_joints=active_joints,
        w_init=w_init,
    )
    w_smooth = _laplacian_smooth(graph, params.iterations, params.relax)
    out_j, out_w, stats = _prune_smoothed_rows(orig_j, orig_w, graph, w_smooth, params.limit)
    report["undecided"] = [(i, apart) for i, apart in undecided if selected[i]]
    return (out_j, out_w), report | stats


def order_by_id(
    geom_ids: NDArray[Any], target_ids: NDArray[Any], target_rows_by_id: Mapping[int, list[int]]
) -> NDArray[np.intp]:
    """Map each geometry point ID to its unique row in `target_ids`, raising ValueError on duplicates or misses."""
    if len(target_rows_by_id) != len(target_ids):
        message = "Target needs one row per stable point ID"
        raise ValueError(message)
    try:
        return np.asarray([target_rows_by_id[int(key)][0] for key in geom_ids], dtype=np.intp)
    except KeyError as err:
        message = "Target needs one row per stable point ID"
        raise ValueError(message) from err


def pose_error_stats(name: str, point_ids: NDArray[Any], before: NDArray[Any], after: NDArray[Any]) -> dict[str, Any]:
    """Per-pose compression error metrics between original and compressed skinned positions."""
    delta = np.linalg.norm(before - after, axis=1)
    return {
        "name": name,
        "errors_m": delta.tolist(),
        "p95_m": float(np.percentile(delta, _P95_PERCENTILE)),
        "max_m": float(delta.max()),
        "worst_point_id": int(point_ids[delta.argmax()]),
    }
