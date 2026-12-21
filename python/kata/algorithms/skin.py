"""Skin weights, posed samples and surface errors."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native

_SEED_AMPLITUDE = 0.5
_ZERO_WEIGHT_EPS = 1e-8
_SIGMA_EPS = 1e-6
_MIN_SIGMA = 1e-3
_RMSE_WARN_TOL = 1e-7
_MIN_POLY_EDGES = 2


def _matrices(skeleton: Skeleton, rest: Skeleton | None) -> NDArray[Any]:
    world = native.world_matrices(packing.from_skeleton(skeleton))
    inverse = skeleton.joint["inverse_bind"]
    if rest is not None:
        order = [rest.names.index(name) for name in skeleton.names]
        inverse = np.linalg.inv(native.world_matrices(packing.from_skeleton(rest))[order])
    return np.asarray(world @ inverse)


@register(id="pose_skin", live=("skeleton",))
def pose_skin(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    pose: Data | None = None,
    morphs: Mapping[str, float] | None = None,
    part: str | None = None,
    rest: Skeleton | None = None,
    bake: bool = False,
) -> Geometry:
    """Apply morphs before skinning with an already posed skeleton. Bake also carries morph directions.

    The `part` filter matches the `slot` key in pose morphs from `rig_pose` and `expression_mix`.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> pose_skin(g, s).point["position"].shape
    (1, 3)
    """
    if pose is not None and morphs is not None:
        message = "Choose pose or morphs"
        raise ValueError(message)
    active = dict(morphs or {})
    if pose is not None:
        for bind in pose.value.get("morphs", ()):
            name = bind["morph"]
            if part is None or bind["slot"] == part:
                active[name] = active.get(name, 0.0) + bind["weight"]
    mesh = native.pose_skin(packing.from_geometry(geometry), _matrices(skeleton, rest), active, bake=bake)
    return packing.to_geometry(mesh, geometry.whole)


def _faces(g: Geometry, region: str | None) -> NDArray[Any]:
    faces = packing.triangle_faces(g)
    if region is None:
        return np.arange(len(faces))
    return np.flatnonzero(g.face["region/" + region][faces])


def _mesh(g: Geometry) -> dict[str, Any]:
    return packing.surface(g) | {"point_ids": g.point["id"]}


@query(id="closest_points")
def closest_points(geometry: Geometry, points: ArrayLike, *, region: str | None = None) -> dict[str, NDArray[Any]]:
    """Closest points and barycentric coordinates. Triangle rows index packing.triangles.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> closest_points(g, [[0,0,1]])["distance"].tolist()
    [1.0]
    """
    return native.closest_points(_mesh(geometry), points, _faces(geometry, region))


def _weighted(
    g: Geometry, columns: dict[str, Any], *, whole: Mapping[str, Any] | None = None
) -> tuple[Geometry, dict[str, Any]]:
    point = {name: columns.pop(name) for name in ("skin_joint", "skin_weight")}
    return g.replace(point=point, whole=whole or {}), {"point_ids": g.point["id"].tolist(), **columns}


def _check_joint_palette(geometry: Geometry, skeleton: Skeleton, *, partial: bool) -> None:
    if (
        partial
        and "skin_joint" in geometry.point
        and "joints" in geometry.whole
        and tuple(geometry.whole["joints"]) != skeleton.names
    ):
        message = "Cannot preserve untouched skin rows from a different joint palette"
        raise ValueError(message)


@register(id="transfer_weights")
def transfer_weights(
    geometry: Geometry, source: Geometry, *, region: str | None = None, limit: int = 4
) -> tuple[Geometry, dict[str, Any]]:
    """Interpolate the source skin at the closest point of each target vertex, propagating or clearing whole["joints"].

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> source = g.replace(point={"skin_joint":[[0]]*3,"skin_weight":[[1.]]*3})
    >>> transfer_weights(g,source)[1]["dropped"] == [0.0, 0.0, 0.0]
    True
    """
    whole = {"joints": tuple(source.whole["joints"]) if "joints" in source.whole else None}
    return _weighted(
        geometry,
        native.transfer_weights(_mesh(source), geometry.point["position"], _faces(source, region), limit),
        whole=whole,
    )


def _paint_indices(
    values: Mapping[str, Any], joint_index: Mapping[str, int] | None, max_joint: int
) -> NDArray[np.int64]:
    if joint_index is not None:
        resolved: list[int] = []
        for name in values:
            idx = joint_index.get(name)
            if idx is None:
                message = f"Unknown joint {name!r}"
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


@register(id="skin_paint")
def skin_paint(geometry: Geometry, skeleton: Skeleton | None = None, *, rows: Sequence[Mapping[str, Any]]) -> Geometry:
    """Replace rows by stable ID. Use joint names with a skeleton (setting whole["joints"]) or indices without one.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> skin_paint(g,rows=[{"point":0,"weights":{"1":2}}]).point["skin_weight"].tolist()
    [[1.0]]
    """
    ids = geometry.point["id"]
    width = max(
        [
            geometry.point["skin_joint"].shape[1] if "skin_joint" in geometry.point else 0,
            *(len(row["weights"]) for row in rows),
        ]
    )
    if width == 0:
        return geometry
    joints = np.zeros((len(ids), width), np.uint16)
    weights = np.zeros_like(joints, dtype=np.float32)
    for name, out in (("skin_joint", joints), ("skin_weight", weights)):
        if name in geometry.point:
            old = geometry.point[name]
            out[:, : old.shape[1]] = old
    row_by_id: dict[int, int] = {int(pid): i for i, pid in enumerate(ids)}
    dup_rows = packing.rows_by_id(ids) if len(row_by_id) != len(ids) else None
    joint_index = {name: i for i, name in enumerate(skeleton.names)} if skeleton is not None else None
    max_joint = np.iinfo(joints.dtype).max
    seen: set[int] = set()
    overwritten = np.zeros(len(ids), dtype=bool)
    for row in rows:
        key = row["point"]
        pid = int(key) if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)) else None
        row_sel: int | list[int] | None = (
            None if pid is None else (dup_rows.get(pid) if dup_rows is not None else row_by_id.get(pid))
        )
        values = row["weights"]
        indices = _paint_indices(values, joint_index, max_joint)
        w = np.asarray(list(values.values()), np.float32)
        if pid is None or pid in seen or row_sel is None or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            message = f"Supply each existing point once with nonnegative weights and positive mass: {key}"
            raise ValueError(message)
        seen.add(pid)
        overwritten[row_sel] = True
        order = np.lexsort((indices, -w))
        order = order[w[order] > 0]
        w_pos = w[order]
        joints[row_sel] = 0
        weights[row_sel] = 0.0
        joints[row_sel, : len(order)] = indices[order]
        weights[row_sel, : len(order)] = w_pos / w_pos.sum()
    whole: dict[str, Any] = {}
    if skeleton is not None:
        _check_joint_palette(geometry, skeleton, partial=bool(~overwritten.all()))
        whole["joints"] = skeleton.names
    return geometry.replace(point={"skin_joint": joints, "skin_weight": weights}, whole=whole)


def _clean_unpaletted_joints(
    joints: NDArray[np.uint16], weights: NDArray[np.float32], n_joints: int
) -> NDArray[np.uint16] | None:
    oob = joints >= n_joints
    if bool((oob & (weights > 0)).any()):
        bad = np.unique(joints[oob & (weights > 0)]).tolist()
        message = f"geometry has weighted skin_joint indices {bad} out of range for {n_joints} joints"
        raise ValueError(message)
    if not bool(oob.any()):
        return None
    cleaned = joints.copy()
    cleaned[oob] = 0
    return cleaned


@register(id="extend_joints")
def extend_joints(geometry: Geometry, skeleton: Skeleton) -> Geometry:
    """Remap `point["skin_joint"]` and set `whole["joints"]` to match `skeleton.names` without altering weights.

    >>> from kata.algorithms.rig import append_chains
    >>> s1 = append_chains(chains=[[("root", [0, 0, 0])]])
    >>> s2 = append_chains(chains=[[("extra", [0, 1, 0]), ("root", [0, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0]], []).replace(
    ...     point={"skin_joint": [[0]], "skin_weight": [[1.0]]}, whole={"joints": s1.names}
    ... )
    >>> out = extend_joints(g, s2)
    >>> out.whole["joints"], out.point["skin_joint"].tolist()
    (('extra', 'root'), [[1]])
    """
    has_joint = "skin_joint" in geometry.point
    has_weight = "skin_weight" in geometry.point
    if has_joint != has_weight:
        message = "geometry must carry both skin_joint and skin_weight, or neither"
        raise ValueError(message)
    if len(set(skeleton.names)) != len(skeleton.names):
        message = "Skeleton joint names must be unique"
        raise ValueError(message)
    if len(skeleton.names) > np.iinfo(np.uint16).max + 1:
        message = "Skeleton joint count exceeds uint16 capacity"
        raise ValueError(message)
    if not has_joint:
        return (
            geometry
            if geometry.whole.get("joints") == skeleton.names
            else geometry.replace(whole={"joints": skeleton.names})
        )
    joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        if len(set(local_names)) != len(local_names):
            message = "geometry whole['joints'] must contain unique joint names"
            raise ValueError(message)
        remapped = packing.remap_skin_joints(joints, weights, local_names, skeleton.names, "geometry")
        if local_names == skeleton.names:
            return geometry
        return geometry.replace(point={"skin_joint": remapped}, whole={"joints": skeleton.names})
    cleaned = _clean_unpaletted_joints(joints, weights, len(skeleton.names))
    if cleaned is not None:
        return geometry.replace(point={"skin_joint": cleaned}, whole={"joints": skeleton.names})
    return geometry.replace(whole={"joints": skeleton.names})


def _polygon_edges(geometry: Geometry) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Unique undirected original polygon edges `(u, v)` excluding fan triangulation diagonals."""
    if "size" not in geometry.face or len(geometry.face["size"]) == 0 or "point" not in geometry.corner:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    corners = np.asarray(geometry.corner["point"], dtype=np.intp)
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
    keys = np.ascontiguousarray(pairs).view(packing.EDGE_PAIR).ravel()
    _, unique_idx = np.unique(keys, return_index=True)
    return lo[unique_idx], hi[unique_idx]


def _select_point_ids(geometry: Geometry, ids: ArrayLike) -> NDArray[np.bool_]:
    n_pts = len(geometry.point["id"])
    selected = np.zeros(n_pts, dtype=bool)
    wanted = packing.parse_uint64_ids(ids, name="ids", allow_empty=True)
    if len(wanted) == 0:
        return selected
    rows_by_id = packing.rows_by_id(geometry.point["id"])
    missing = [int(pid) for pid in wanted if int(pid) not in rows_by_id]
    if missing:
        message = f"Unknown point IDs: {missing}"
        raise ValueError(message)
    for pid in wanted:
        selected[rows_by_id[int(pid)]] = True
    return selected


def _smooth_selection(geometry: Geometry, ids: ArrayLike | None, region: str | None) -> NDArray[np.bool_]:
    if ids is not None and region is not None:
        message = "Choose ids or region"
        raise ValueError(message)
    if ids is not None:
        return _select_point_ids(geometry, ids)
    if region is None:
        return np.ones(len(geometry.point["id"]), dtype=bool)
    key = f"region/{region}"
    if key not in geometry.face:
        message = f"Unknown face region {region!r}"
        raise ValueError(message)
    selected = np.zeros(len(geometry.point["id"]), dtype=bool)
    face_mask = np.asarray(geometry.face[key], dtype=bool)
    if bool(face_mask.any()):
        sizes = np.asarray(geometry.face["size"], dtype=np.int64)
        corner_mask = np.repeat(face_mask, sizes)
        selected[np.asarray(geometry.corner["point"], dtype=np.intp)[corner_mask]] = True
    return selected


def _validate_smooth_args(
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    iterations: int,
    relax: float,
    limit: int,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    if "skin_joint" not in geometry.point or "skin_weight" not in geometry.point:
        message = "geometry must carry skin_joint and skin_weight"
        raise ValueError(message)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        message = "iterations must be a nonnegative integer"
        raise ValueError(message)
    if isinstance(relax, bool) or not np.isfinite(relax) or not 0.0 <= float(relax) <= 1.0:
        message = "relax must be finite and in [0, 1]"
        raise ValueError(message)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        message = "limit must be an integer >= 1"
        raise ValueError(message)
    _check_joint_palette(geometry, skeleton, partial=True)
    joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    if bool(((joints >= len(skeleton.names)) & (weights > 0)).any()):
        message = "skin_joint index out of range for skeleton"
        raise ValueError(message)
    return joints, weights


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
    return kept_j, norm_w / norm_w.sum(), dropped


def _prune_smoothed_rows(  # noqa: PLR0913
    orig_j: NDArray[np.uint16],
    orig_w: NDArray[np.float32],
    *,
    sub_pts: NDArray[np.intp],
    sub_selected: NDArray[np.bool_],
    active_joints: NDArray[np.uint16],
    w_init: NDArray[np.float64],
    w_smooth: NDArray[np.float64],
    limit: int,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], float, float, float]:
    sel_local = np.flatnonzero(sub_selected)
    chosen_j: list[NDArray[np.uint16]] = []
    chosen_w: list[NDArray[np.float32]] = []
    max_delta = 0.0
    sum_delta = 0.0
    max_dropped = 0.0
    act_index = {int(j): col for col, j in enumerate(active_joints)}
    for local_v in sel_local:
        kept_j, norm_w, dropped = _prune_one_row(w_smooth[local_v], active_joints, limit)
        chosen_j.append(kept_j)
        chosen_w.append(norm_w)
        max_dropped = max(max_dropped, dropped)
        final_dense = np.zeros(len(active_joints), dtype=np.float64)
        for j_idx, weight_val in zip(kept_j, norm_w, strict=True):
            final_dense[act_index[int(j_idx)]] = float(weight_val)
        delta = float(np.max(np.abs(final_dense - w_init[local_v])))
        max_delta = max(max_delta, delta)
        sum_delta += delta

    max_k = max((len(arr) for arr in chosen_j), default=0)
    full_selection = len(sel_local) == len(orig_j)
    width = max(1, max_k) if full_selection else max(orig_j.shape[1], max_k)
    out_j = np.zeros((len(orig_j), width), dtype=np.uint16)
    out_w = np.zeros((len(orig_j), width), dtype=np.float32)
    if not full_selection:
        out_j[:, : orig_j.shape[1]] = orig_j
        out_w[:, : orig_w.shape[1]] = orig_w
    for local_v, kj, kw in zip(sel_local, chosen_j, chosen_w, strict=True):
        global_v = int(sub_pts[local_v])
        out_j[global_v] = 0
        out_w[global_v] = 0.0
        if len(kj):
            out_j[global_v, : len(kj)] = kj
            out_w[global_v, : len(kj)] = kw
    mean_delta = sum_delta / len(sel_local) if len(sel_local) else 0.0
    return out_j, out_w, max_delta, mean_delta, max_dropped


def _laplacian_smooth(  # noqa: PLR0913
    n_pts: int,
    sub_pts: NDArray[np.intp],
    sub_selected: NDArray[np.bool_],
    *,
    edge_u: NDArray[np.intp],
    edge_v: NDArray[np.intp],
    w_dense: NDArray[np.float64],
    iterations: int,
    relax: float,
) -> NDArray[np.float64]:
    n_sub = len(sub_pts)
    remap = np.full(n_pts, -1, dtype=np.intp)
    remap[sub_pts] = np.arange(n_sub, dtype=np.intp)
    u_sub = remap[edge_u]
    v_sub = remap[edge_v]
    u_sel = sub_selected[u_sub]
    v_sel = sub_selected[v_sub]
    src = np.concatenate([v_sub[u_sel], u_sub[v_sel]])
    dst = np.concatenate([u_sub[u_sel], v_sub[v_sel]])
    deg = np.bincount(dst, minlength=n_sub)
    has_nb = sub_selected & (deg > 0)
    inv_deg = np.zeros(n_sub, dtype=np.float64)
    inv_deg[has_nb] = 1.0 / deg[has_nb]
    out = w_dense.copy()
    alpha = float(relax)
    for _ in range(iterations):
        neighbor_sum = np.zeros_like(out)
        np.add.at(neighbor_sum, dst, out[src])
        out[has_nb] = (1.0 - alpha) * out[has_nb] + alpha * (neighbor_sum[has_nb] * inv_deg[has_nb, None])
    return out


@register(id="smooth_weights")
def smooth_weights(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    ids: ArrayLike | None = None,
    region: str | None = None,
    iterations: int = 3,
    relax: float = 0.5,
    limit: int = 4,
) -> tuple[Geometry, dict[str, Any]]:
    """Laplacian 1-ring weight smoothing on original polygon adjacency, locking unselected vertices bit-for-bit.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0]), ("b", [1, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 4).replace(
    ...     point={"skin_joint": [[0], [1], [0], [1]], "skin_weight": [[1.0]] * 4}, whole={"joints": s.names}
    ... )
    >>> out, report = smooth_weights(g, s, ids=[0], iterations=1, relax=0.5)
    >>> out.point["skin_weight"][0].tolist()
    [0.5, 0.5]
    """
    orig_j, orig_w = _validate_smooth_args(geometry, skeleton, iterations=iterations, relax=relax, limit=limit)
    selected = _smooth_selection(geometry, ids, region)
    n_selected = int(np.count_nonzero(selected))
    base_report: dict[str, Any] = {
        "smoothed_points": n_selected,
        "iterations": iterations,
        "relax": float(relax),
        "limit": limit,
        "max_weight_delta": 0.0,
        "mean_weight_delta": 0.0,
        "max_dropped_weight": 0.0,
    }
    whole_update = {"joints": skeleton.names} if "joints" not in geometry.whole else {}
    if n_selected == 0 or iterations == 0 or relax == 0.0:
        return (geometry.replace(whole=whole_update) if whole_update else geometry), base_report

    edge_u, edge_v = _polygon_edges(geometry)
    touch = selected[edge_u] | selected[edge_v]
    sub_mask = selected.copy()
    sub_mask[edge_u[touch]] = True
    sub_mask[edge_v[touch]] = True
    sub_pts = np.flatnonzero(sub_mask)
    sub_selected = selected[sub_pts]

    sub_j, sub_w = orig_j[sub_pts], orig_w[sub_pts]
    active_joints = np.unique(sub_j[sub_w > 0]).astype(np.uint16)
    if len(active_joints) == 0:
        return (geometry.replace(whole=whole_update) if whole_update else geometry), base_report

    w_init = np.zeros((len(sub_pts), len(active_joints)), dtype=np.float64)
    pos_rows, pos_cols = np.nonzero(sub_w > 0)
    np.add.at(
        w_init,
        (pos_rows, np.searchsorted(active_joints, sub_j[pos_rows, pos_cols])),
        sub_w[pos_rows, pos_cols].astype(np.float64),
    )
    w_smooth = _laplacian_smooth(
        len(orig_j),
        sub_pts,
        sub_selected,
        edge_u=edge_u[touch],
        edge_v=edge_v[touch],
        w_dense=w_init,
        iterations=iterations,
        relax=relax,
    )
    out_j, out_w, max_delta, mean_delta, max_dropped = _prune_smoothed_rows(
        orig_j,
        orig_w,
        sub_pts=sub_pts,
        sub_selected=sub_selected,
        active_joints=active_joints,
        w_init=w_init,
        w_smooth=w_smooth,
        limit=limit,
    )
    updated = geometry.replace(point={"skin_joint": out_j, "skin_weight": out_w}, whole={"joints": skeleton.names})
    return updated, base_report | {
        "max_weight_delta": max_delta,
        "mean_weight_delta": mean_delta,
        "max_dropped_weight": max_dropped,
    }


@register(id="skin_compress")
def skin_compress(
    geometry: Geometry, *, limit: int = 4, rest: Skeleton | None = None, **poses: Skeleton
) -> tuple[Geometry, dict[str, Any]]:
    """Rank influences and measure the loss at each supplied pose.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], []).replace(point={"skin_joint":[[0]],"skin_weight":[[1.]]})
    >>> compressed, report = skin_compress(g, limit=1)  # doctest: +SKIP
    """
    rows = native.skin_compress(_mesh(geometry), limit)
    result, report = _weighted(geometry, rows)
    errors = []
    for name, skeleton in poses.items():
        before, after = (pose_skin(g, skeleton, rest=rest).point["position"] for g in (geometry, result))
        delta = np.linalg.norm(before - after, axis=1)
        errors.append(
            {
                "name": name,
                "errors_m": delta.tolist(),
                "p95_m": float(np.percentile(delta, 95)),
                "max_m": float(delta.max()),
                "worst_point_id": int(geometry.point["id"][delta.argmax()]),
            }
        )
    return result, report | {"pose_errors": errors}


@register(id="skin_sample")
def skin_sample(
    target: Data | Geometry,
    skeleton: Skeleton | None = None,
    *,
    rest: Skeleton | None = None,
    matrices: Mapping[str, ArrayLike] | None = None,
    importance: ArrayLike | None = None,
) -> Data:
    """Pair solver or posed point IDs and positions with named skin transforms.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> import numpy as np
    >>> skin_sample(g, matrices={"a":np.eye(4)}).arrays["id"].tolist()
    [0]
    """
    source = target.point if isinstance(target, Geometry) else target.arrays
    arrays = {key: source[key] for key in ("id", "position")}
    if skeleton is not None and matrices is None:
        names = list(skeleton.names)
        arrays["matrices"] = _matrices(skeleton, rest)
    elif matrices and skeleton is None and rest is None:
        names = list(matrices)
        arrays["matrices"] = np.asarray(list(matrices.values()), np.float32)
        if (
            arrays["matrices"].shape != (len(names), 4, 4)
            or not np.isfinite(arrays["matrices"]).all()
            or not np.allclose(arrays["matrices"][:, 3], [0, 0, 0, 1], rtol=0, atol=float(np.finfo(np.float32).eps))
        ):
            message = "Supply affine 4 by 4 matrices"
            raise ValueError(message)
    else:
        message = "Supply a posed skeleton with optional rest or explicit matrices"
        raise ValueError(message)
    if importance is not None:
        weights = np.asarray(importance, np.float32)
        if weights.shape != arrays["id"].shape or not np.isfinite(weights).all() or not np.all(weights > 0):
            message = "Supply positive importance per point"
            raise ValueError(message)
        arrays["importance"] = weights
    return Data({"names": names}, arrays)


def _order(g: Geometry, target: Geometry | Data) -> NDArray[Any]:
    ids = target.point["id"] if isinstance(target, Geometry) else target.arrays["id"]
    index = {int(key): i for i, key in enumerate(ids)}
    if len(index) != len(ids) or not np.isin(g.point["id"], ids).all():
        message = "Target needs one row per stable point ID"
        raise ValueError(message)
    return np.asarray([index[int(key)] for key in g.point["id"]], dtype=np.intp)


def _frame(
    g: Geometry, s: Skeleton, sample: Data, *, fit: bool
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any] | None]:
    order = _order(g, sample)
    arrays = sample.arrays
    joints = [sample.value["names"].index(name) for name in s.names]
    return (
        arrays["matrices"][joints],
        arrays["position"][order],
        arrays["importance"][order] if fit and "importance" in arrays else None,
    )


@register(id="skin_fit")
def skin_fit(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    joints: Sequence[str],
    prior_m: float = 0.0,
    limit: int = 4,
    region: str | None = None,
    strain: Mapping[str, Any] | None = None,
    **samples: Data,
) -> tuple[Geometry, dict[str, Any]]:
    """Fit weights to named skin samples (setting whole["joints"]), optionally within a face region.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a",[0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> from kata.algorithms.skin import skin_sample
    >>> fitted, report = skin_fit(g,s,joints=["a"],bind=skin_sample(g,s))  # doctest: +SKIP
    """
    if len(set(joints)) != len(joints):
        message = "Supply distinct candidate joints"
        raise ValueError(message)
    selection = None
    if region is not None:
        selection = np.unique(geometry.point["id"][packing.triangles(geometry)[_faces(geometry, region)]]).tolist()
    seed = strain.get("seed") if strain else None
    settings = {
        "candidates": [skeleton.names.index(j) for j in joints],
        "limit": limit,
        "prior_m": prior_m,
        "selection": selection,
        "strain": dict(strain) if strain else None,
        "seed": None if seed is None else [skeleton.names.index(j) for j in seed],
    }
    _check_joint_palette(geometry, skeleton, partial=region is not None)
    mesh, report = native.skin_fit(
        _mesh(geometry), [_frame(geometry, skeleton, v, fit=True) for v in samples.values()], settings
    )
    return (
        geometry.replace(
            point={"skin_joint": mesh["joints"], "skin_weight": mesh["weights"]},
            whole={"joints": skeleton.names},
        ),
        report,
    )


def _check_nonneg_finite(params: Mapping[str, Any], keys: Sequence[str]) -> None:
    for key in keys:
        val = float(params[key])
        if not np.isfinite(val) or val < 0.0:
            message = f"{key} must be finite and nonnegative"
            raise ValueError(message)


def _validate_bone_fit_args(
    skeleton: Skeleton,
    joints: Sequence[str],
    candidates: Sequence[str] | None,
    samples: Mapping[str, Data],
    params: Mapping[str, Any],
) -> tuple[list[int], list[int]]:
    if not samples or "geometry" in samples:
        message = "Supply at least one named sample and do not name a sample 'geometry'"
        raise ValueError(message)
    if not joints or len(set(joints)) != len(joints):
        message = "Supply at least one distinct free joint"
        raise ValueError(message)
    if candidates is not None and len(set(candidates)) != len(candidates):
        message = "Supply distinct candidate joints"
        raise ValueError(message)
    iter_min = min(params["iterations"], params["transform_iterations"], params["weight_iterations"])
    if params["limit"] < 1 or iter_min < 0:
        message = "limit must be >= 1 and iteration counts must be >= 0"
        raise ValueError(message)
    _check_nonneg_finite(params, ("weights_smooth", "weights_smooth_step", "trans_affine"))
    affine_norm = float(params["trans_affine_norm"])
    prior_lock = float(params["prior_lock"])
    if not np.isfinite(affine_norm) or affine_norm <= 0.0:
        message = "affine_norm must be finite and positive"
        raise ValueError(message)
    if not np.isfinite(prior_lock) or not 0.0 <= prior_lock <= 1.0:
        message = "prior_lock must be finite and in [0, 1]"
        raise ValueError(message)
    free_indices = [skeleton.names.index(name) for name in joints]
    cand_indices = [] if candidates is None else [skeleton.names.index(name) for name in candidates]
    return free_indices, cand_indices


def _extract_submesh(
    geometry: Geometry, region: str | None, prior_lock: float
) -> tuple[NDArray[np.intp], NDArray[np.bool_], NDArray[np.uint32], NDArray[np.float64]]:
    tris = packing.triangles(geometry)
    n_pts = len(geometry.point["id"])
    if region is None:
        return (
            np.arange(n_pts, dtype=np.intp),
            np.ones(n_pts, dtype=bool),
            np.asarray(tris, dtype=np.uint32),
            np.full(n_pts, float(prior_lock), dtype=np.float64),
        )
    if f"region/{region}" not in geometry.face:
        message = f"Unknown face region {region!r}"
        raise ValueError(message)
    reg_tris = _faces(geometry, region)
    if len(reg_tris) == 0:
        message = f"Region {region!r} has no faces"
        raise ValueError(message)
    region_pts = np.unique(tris[reg_tris])
    in_region = np.zeros(n_pts, dtype=bool)
    in_region[region_pts] = True
    touch = in_region[tris].any(axis=1)
    sub_pts = np.unique(tris[touch]).astype(np.intp)
    region_local = in_region[sub_pts]
    remap = np.full(n_pts, -1, dtype=np.intp)
    remap[sub_pts] = np.arange(len(sub_pts), dtype=np.intp)
    sub_tris = remap[tris[touch]].astype(np.uint32)
    lock_w = np.where(region_local, float(prior_lock), 1.0).astype(np.float64)
    return sub_pts, region_local, sub_tris, lock_w


def _prepare_initial_skin(
    geometry: Geometry,
    skeleton: Skeleton,
    sub_pts: NDArray[np.intp],
    region_local: NDArray[np.bool_],
    *,
    partial: bool,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    _check_joint_palette(geometry, skeleton, partial=partial)
    if "skin_joint" not in geometry.point or "skin_weight" not in geometry.point:
        if partial:
            message = "Region fit requires existing skin weights"
            raise ValueError(message)
        return np.zeros((len(sub_pts), 1), dtype=np.uint16), np.zeros((len(sub_pts), 1), dtype=np.float32)
    joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    if "joints" in geometry.whole and tuple(geometry.whole["joints"]) != skeleton.names:
        joints = packing.remap_skin_joints(joints, weights, tuple(geometry.whole["joints"]), skeleton.names, "geometry")
    if bool(((joints >= len(skeleton.names)) & (weights > 0)).any()):
        message = "skin_joint index out of range for skeleton"
        raise ValueError(message)
    sub_j = joints[sub_pts].copy()
    sub_w = weights[sub_pts].copy()
    boundary = ~region_local
    if bool(boundary.any()) and bool((sub_w[boundary].sum(axis=1) <= _ZERO_WEIGHT_EPS).any()):
        message = "1-ring boundary vertices around region must carry positive skin weights"
        raise ValueError(message)
    return sub_j, sub_w


def _voronoi_seed_profile(
    reg_pos: NDArray[np.float64],
    pivots: NDArray[np.float64],
    seeded_act: Sequence[int],
) -> tuple[NDArray[np.intp], NDArray[np.float64], list[tuple[int, int]]]:
    dists = np.linalg.norm(reg_pos[:, None, :] - pivots[None, :, :], axis=2)
    nearest = np.asarray(np.argmin(dists, axis=1), dtype=np.intp)
    min_d = dists[np.arange(len(reg_pos)), nearest]
    centered = reg_pos - reg_pos.mean(axis=0, keepdims=True)
    fallback_sigma = max(float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))), _MIN_SIGMA)
    alpha = np.zeros(len(reg_pos), dtype=np.float64)
    extra_seeds: list[tuple[int, int]] = []
    for slot, bone in enumerate(seeded_act):
        cell = nearest == slot
        if bool(cell.any()):
            med = float(np.median(min_d[cell]))
            sigma = med if med > _SIGMA_EPS else fallback_sigma
            alpha[cell] = _SEED_AMPLITUDE * np.exp(-0.5 * (min_d[cell] / sigma) ** 2)
        else:
            extra_seeds.append((int(np.argmin(dists[:, slot])), bone))
    return nearest, alpha, extra_seeds


def _apply_seeds(  # noqa: PLR0913
    sub_j_active: NDArray[np.uint16],
    sub_w: NDArray[np.float32],
    *,
    reg_idx: NDArray[np.intp],
    seeded_act: Sequence[int],
    nearest: NDArray[np.intp],
    alpha: NDArray[np.float64],
    extra_seeds: Sequence[tuple[int, int]],
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    by_vertex: dict[int, list[int]] = {}
    for r, bone in extra_seeds:
        by_vertex.setdefault(r, []).append(bone)
    extra_cols = 1 + max((len(bones) for bones in by_vertex.values()), default=0)
    old_w = sub_j_active.shape[1]
    out_j = np.zeros((len(sub_j_active), old_w + extra_cols), dtype=np.uint16)
    out_w = np.zeros((len(sub_j_active), old_w + extra_cols), dtype=np.float32)
    out_j[:, :old_w] = sub_j_active
    out_w[:, :old_w] = sub_w
    for r, v in enumerate(reg_idx):
        a = float(alpha[r])
        bone = seeded_act[int(nearest[r])]
        row_sum = float(out_w[v, :old_w].sum())
        if row_sum > _ZERO_WEIGHT_EPS:
            out_w[v, :old_w] = (out_w[v, :old_w] / row_sum) * np.float32(1.0 - a)
            out_j[v, old_w] = np.uint16(bone)
            out_w[v, old_w] = np.float32(a)
        else:
            out_j[v, 0] = np.uint16(bone)
            out_w[v, 0] = np.float32(1.0)
    for r, bones in by_vertex.items():
        v = int(reg_idx[r])
        share = _SEED_AMPLITUDE / len(bones)
        out_w[v, : old_w + 1] *= np.float32(1.0 - _SEED_AMPLITUDE)
        for slot, bone in enumerate(bones):
            out_j[v, old_w + 1 + slot] = np.uint16(bone)
            out_w[v, old_w + 1 + slot] = np.float32(share)
    return out_j, out_w


def _seed_zero_weight_bones(  # noqa: PLR0913
    skeleton: Skeleton,
    rest_sub: NDArray[np.float64],
    region_local: NDArray[np.bool_],
    *,
    free_indices: Sequence[int],
    skel_to_active: Mapping[int, int],
    sub_j_active: NDArray[np.uint16],
    sub_w: NDArray[np.float32],
    fit_weights: bool,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], list[str]]:
    reg_idx = np.flatnonzero(region_local)
    reg_j, reg_w = sub_j_active[reg_idx], sub_w[reg_idx]
    seeded_skel = [i for i in free_indices if float(reg_w[reg_j == skel_to_active[i]].sum()) <= _ZERO_WEIGHT_EPS]
    if not seeded_skel:
        return sub_j_active, sub_w, []
    seeded_names = [skeleton.names[i] for i in seeded_skel]
    if not fit_weights:
        message = f"Free joints {seeded_names} have zero skin weight; set fit_weights=True to seed them"
        raise ValueError(message)
    pivots = native.world_matrices(packing.from_skeleton(skeleton))[:, :3, 3].astype(np.float64)[seeded_skel]
    seeded_act = [skel_to_active[i] for i in seeded_skel]
    nearest, alpha, extra_seeds = _voronoi_seed_profile(rest_sub[reg_idx], pivots, seeded_act)
    out_j, out_w = _apply_seeds(
        sub_j_active,
        sub_w,
        reg_idx=reg_idx,
        seeded_act=seeded_act,
        nearest=nearest,
        alpha=alpha,
        extra_seeds=extra_seeds,
    )
    return out_j, out_w, seeded_names


def _lbs_metrics(  # noqa: PLR0913
    rest_pos: NDArray[np.float64],
    skin_joint: NDArray[np.uint16],
    skin_weight: NDArray[np.float32],
    *,
    frames_pos: NDArray[np.float64],
    frames_mats: NDArray[np.float64],
    sample_names: Sequence[str],
) -> tuple[float, dict[str, float], dict[str, float]]:
    w = skin_weight.astype(np.float64)
    per_rmse: dict[str, float] = {}
    per_max: dict[str, float] = {}
    sq_sum = 0.0
    total = 0
    for k, name in enumerate(sample_names):
        blended = np.einsum("vw,vwab->vab", w, frames_mats[k][skin_joint])
        pred = np.einsum("vab,vb->va", blended[:, :3, :3], rest_pos) + blended[:, :3, 3]
        err = np.linalg.norm(pred - frames_pos[k], axis=1)
        sq = float(np.sum(err**2))
        sq_sum += sq
        total += len(err)
        per_rmse[name] = float(np.sqrt(sq / len(err))) if len(err) else 0.0
        per_max[name] = float(np.max(err)) if len(err) else 0.0
    overall = float(np.sqrt(sq_sum / total)) if total else 0.0
    return overall, per_rmse, per_max


def _merge_fitted_weights(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    sub_pts: NDArray[np.intp],
    region_local: NDArray[np.bool_],
    fitted_j_skel: NDArray[np.uint16],
    fitted_w: NDArray[np.float32],
    fit_weights: bool,
    region: str | None,
) -> Geometry:
    if not fit_weights:
        whole = {"joints": skeleton.names} if "joints" not in geometry.whole else {}
        return geometry.replace(whole=whole) if whole else geometry
    if region is None:
        return geometry.replace(
            point={"skin_joint": fitted_j_skel, "skin_weight": fitted_w},
            whole={"joints": skeleton.names},
        )
    orig_j = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    orig_w = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    old_width, new_width = orig_j.shape[1], fitted_j_skel.shape[1]
    width = max(old_width, new_width)
    out_j = np.zeros((len(geometry.point["id"]), width), dtype=np.uint16)
    out_w = np.zeros((len(geometry.point["id"]), width), dtype=np.float32)
    out_j[:, :old_width] = orig_j
    out_w[:, :old_width] = orig_w
    reg_global = sub_pts[region_local]
    out_j[reg_global] = 0
    out_w[reg_global] = 0.0
    out_j[reg_global, :new_width] = fitted_j_skel[region_local]
    out_w[reg_global, :new_width] = fitted_w[region_local]
    return geometry.replace(
        point={"skin_joint": out_j, "skin_weight": out_w},
        whole={"joints": skeleton.names},
    )


def _compact_active_bones(
    sub_j_skel: NDArray[np.uint16],
    sub_w: NDArray[np.float32],
    cand_indices: Sequence[int],
    free_indices: Sequence[int],
) -> tuple[list[int], dict[int, int], NDArray[np.uint16]]:
    used_indices = {int(j) for j in np.unique(sub_j_skel[sub_w > 0])}
    active_indices = sorted(used_indices | set(cand_indices) | set(free_indices))
    skel_to_active = {skel_idx: act_idx for act_idx, skel_idx in enumerate(active_indices)}
    sub_j_active = np.zeros_like(sub_j_skel)
    for skel_idx, act_idx in skel_to_active.items():
        sub_j_active[sub_j_skel == skel_idx] = np.uint16(act_idx)
    return active_indices, skel_to_active, sub_j_active


def _build_bone_fit_samples(  # noqa: PLR0913
    skeleton: Skeleton,
    joints: Sequence[str],
    *,
    free_indices: Sequence[int],
    active_indices: Sequence[int],
    samples: Mapping[str, Data],
    frames_mats_full: NDArray[np.float64],
    solved_mats: NDArray[np.float64],
) -> tuple[dict[str, Data], dict[str, dict[str, dict[str, list[float]]]], list[str]]:
    free_set = set(free_indices)
    out_samples: dict[str, Data] = {}
    local_transforms: dict[str, dict[str, dict[str, list[float]]]] = {}
    warnings: list[str] = []
    for k, (sample_name, sample) in enumerate(samples.items()):
        mats_out = frames_mats_full[k].copy()
        for act_idx, skel_idx in enumerate(active_indices):
            if skel_idx in free_set:
                mats_out[skel_idx] = solved_mats[k, act_idx]
        trans, rot = packing.local_rigid_trs(skeleton, mats_out)
        local_transforms[sample_name] = {
            name: {"translation": trans[idx].tolist(), "rotation": rot[idx].tolist()}
            for name, idx in zip(joints, free_indices, strict=True)
        }
        out_arrays: dict[str, Any] = {
            "id": sample.arrays["id"],
            "position": sample.arrays["position"],
            "matrices": mats_out.astype(np.float32),
        }
        if "importance" in sample.arrays:
            imp = np.asarray(sample.arrays["importance"], dtype=np.float64)
            out_arrays["importance"] = sample.arrays["importance"]
            if len(imp) > 1 and not np.allclose(imp, imp[0]):
                warnings.append(f"sample {sample_name!r} carries non-uniform importance; Dem Bones weights uniformly")
        out_samples[sample_name] = Data({"names": list(skeleton.names), "fitted_joints": list(joints)}, out_arrays)
    return out_samples, local_transforms, warnings


def _collect_fit_warnings(  # noqa: PLR0913
    joints: Sequence[str],
    *,
    free_indices: Sequence[int],
    skel_to_active: Mapping[int, int],
    eval_j: NDArray[np.uint16],
    eval_w: NDArray[np.float32],
    init_rmse_m: float,
    rmse_m: float,
    seeded_joints: Sequence[str],
    fit_weights: bool,
) -> list[str]:
    warnings: list[str] = []
    if fit_weights:
        for name, skel_idx in zip(joints, free_indices, strict=True):
            if float(eval_w[eval_j == skel_to_active[skel_idx]].sum()) <= _ZERO_WEIGHT_EPS:
                warnings.append(f"fitted joint {name!r} ended with zero skin weight in solved region")
    if rmse_m > init_rmse_m + _RMSE_WARN_TOL and not seeded_joints:
        warnings.append(f"final RMSE ({rmse_m:.6f} m) exceeded initial RMSE ({init_rmse_m:.6f} m)")
    return warnings


def _stack_frames(
    geometry: Geometry,
    skeleton: Skeleton,
    samples: Mapping[str, Data],
    sub_pts: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    frames = [_frame(geometry, skeleton, sample, fit=True) for sample in samples.values()]
    mats = np.stack([np.asarray(m, dtype=np.float64) for m, _, _ in frames], axis=0)
    pos = np.stack([np.asarray(p, dtype=np.float64)[sub_pts] for _, p, _ in frames], axis=0)
    return mats, pos


@register(id="fit_bone_transforms")
def fit_bone_transforms(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    joints: Sequence[str],
    candidates: Sequence[str] | None = None,
    region: str | None = None,
    fit_weights: bool = True,
    limit: int = 4,
    iterations: int = 30,
    transform_iterations: int = 5,
    weight_iterations: int = 3,
    smooth: float = 1e-4,
    smooth_step: float = 1.0,
    affine: float = 10.0,
    affine_norm: float = 4.0,
    prior_lock: float = 0.0,
    **samples: Data,
) -> tuple[dict[str, Geometry | Data], dict[str, Any]]:
    """Fit rigid relative transforms for free joints and optional sparse weights via Dem Bones SSDR.

    Locked joints keep their input sample transforms. Zero-weight free joints are cold-start seeded
    using Voronoi + Gaussian falloff when `fit_weights=True`, or refused when `fit_weights=False`.
    When `region` is given, a 1-ring locked boundary preserves outer vertices bit-for-bit.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0]), ("b", [1, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> g = g.replace(point={"skin_joint": [[0]] * 3, "skin_weight": [[1.0]] * 3})
    >>> from kata.algorithms.skin import skin_sample
    >>> out, report = fit_bone_transforms(g, s, joints=["a"], iterations=1, rest=skin_sample(g, s))
    >>> report["rmse_m"] < 1e-5
    True
    """
    solver_params = {
        "iterations": iterations,
        "transform_iterations": transform_iterations,
        "weight_iterations": weight_iterations,
        "limit": limit,
        "fit_weights": fit_weights,
        "weights_smooth": smooth,
        "weights_smooth_step": smooth_step,
        "trans_affine": affine,
        "trans_affine_norm": affine_norm,
        "prior_lock": prior_lock,
    }
    free_indices, cand_indices = _validate_bone_fit_args(skeleton, joints, candidates, samples, solver_params)
    sub_pts, region_local, sub_tris, lock_w = _extract_submesh(geometry, region, prior_lock)
    sub_j_skel, sub_w = _prepare_initial_skin(geometry, skeleton, sub_pts, region_local, partial=region is not None)

    sample_names = list(samples)
    frames_mats_full, frames_pos_sub = _stack_frames(geometry, skeleton, samples, sub_pts)
    rest_sub = np.asarray(geometry.point["position"][sub_pts], dtype=np.float64)

    active_indices, skel_to_active, sub_j_active = _compact_active_bones(sub_j_skel, sub_w, cand_indices, free_indices)
    seeded_j, seeded_w, seeded_joints = _seed_zero_weight_bones(
        skeleton,
        rest_sub,
        region_local,
        free_indices=free_indices,
        skel_to_active=skel_to_active,
        sub_j_active=sub_j_active,
        sub_w=sub_w,
        fit_weights=fit_weights,
    )
    has_orig_skin = bool((sub_w[region_local].sum(axis=1) > _ZERO_WEIGHT_EPS).all())
    init_j, init_w = (
        (sub_j_active[region_local], sub_w[region_local])
        if has_orig_skin
        else (seeded_j[region_local], seeded_w[region_local])
    )
    init_rmse_m, _, _ = _lbs_metrics(
        rest_sub[region_local],
        init_j,
        init_w,
        frames_pos=frames_pos_sub[:, region_local],
        frames_mats=frames_mats_full[:, active_indices],
        sample_names=sample_names,
    )

    free_set = set(free_indices)
    lock_m = np.asarray([skel_idx not in free_set for skel_idx in active_indices], dtype=bool)
    kernel_settings = dict(solver_params)
    kernel_settings.pop("prior_lock")
    solved = native.fit_bone_transforms(
        rest_sub,
        sub_tris,
        frame_positions=frames_pos_sub,
        init_matrices=frames_mats_full[:, active_indices],
        skin_joints=seeded_j,
        skin_weights=seeded_w,
        lock_m=lock_m,
        lock_w=lock_w,
        settings=kernel_settings,
    )

    fitted_j_active = np.asarray(solved["skin_joint"], dtype=np.uint16)
    fitted_w = np.asarray(solved["skin_weight"], dtype=np.float32)
    fitted_j_skel = np.asarray(active_indices, dtype=np.uint16)[fitted_j_active]
    eval_j, eval_w = (
        (fitted_j_active[region_local], fitted_w[region_local])
        if fit_weights
        else (sub_j_active[region_local], sub_w[region_local])
    )
    solved_mats = np.asarray(solved["matrices"], dtype=np.float64)
    rmse_m, per_sample_rmse_m, per_sample_max_m = _lbs_metrics(
        rest_sub[region_local],
        eval_j,
        eval_w,
        frames_pos=frames_pos_sub[:, region_local],
        frames_mats=solved_mats,
        sample_names=sample_names,
    )

    updated_geo = _merge_fitted_weights(
        geometry,
        skeleton,
        sub_pts=sub_pts,
        region_local=region_local,
        fitted_j_skel=fitted_j_skel,
        fitted_w=fitted_w,
        fit_weights=fit_weights,
        region=region,
    )
    out_samples, local_transforms, sample_warnings = _build_bone_fit_samples(
        skeleton,
        joints,
        free_indices=free_indices,
        active_indices=active_indices,
        samples=samples,
        frames_mats_full=frames_mats_full,
        solved_mats=solved_mats,
    )
    warnings = sample_warnings + _collect_fit_warnings(
        joints,
        free_indices=free_indices,
        skel_to_active=skel_to_active,
        eval_j=eval_j,
        eval_w=eval_w,
        init_rmse_m=init_rmse_m,
        rmse_m=rmse_m,
        seeded_joints=seeded_joints,
        fit_weights=fit_weights,
    )
    report: dict[str, Any] = {
        "initial_rmse_m": init_rmse_m,
        "rmse_m": rmse_m,
        "per_sample_rmse_m": per_sample_rmse_m,
        "per_sample_max_m": per_sample_max_m,
        "fitted_joints": list(joints),
        "seeded_joints": seeded_joints,
        "local_transforms": local_transforms,
    }
    if warnings:
        report["warnings"] = warnings
    outputs: dict[str, Geometry | Data] = {"geometry": updated_geo, **out_samples}
    return outputs, report


def _validate_morph_weights(geometry: Geometry, weights: Mapping[str, Any]) -> dict[str, float]:
    resolved: dict[str, float] = {}
    for morph_name, raw in weights.items():
        if packing.MORPH + morph_name not in geometry.point:
            message = f"Unknown base morph {morph_name!r}"
            raise ValueError(message)
        if (
            isinstance(raw, (bool, np.bool_))
            or not isinstance(raw, (int, float, np.floating, np.integer))
            or not np.isfinite(raw)
        ):
            message = f"Base morph {morph_name!r} weight must be a finite number"
            raise ValueError(message)
        resolved[morph_name] = float(raw)
    return resolved


def _resolve_base_morphs(
    geometry: Geometry,
    samples: Mapping[str, Data],
    base_morphs: Mapping[str, Any] | None,
) -> dict[str, dict[str, float]]:
    if not base_morphs:
        return {name: {} for name in samples}
    mapping_count = sum(isinstance(val, Mapping) for val in base_morphs.values())
    if 0 < mapping_count < len(base_morphs):
        message = "base_morphs cannot mix flat morph weights with per-sample mappings"
        raise ValueError(message)
    if mapping_count == len(base_morphs):
        unknown = sorted(set(base_morphs) - set(samples))
        if unknown:
            message = f"Unknown sample keys in base_morphs: {unknown}"
            raise ValueError(message)
        return {name: _validate_morph_weights(geometry, base_morphs.get(name, {})) for name in samples}
    flat = _validate_morph_weights(geometry, base_morphs)
    return dict.fromkeys(samples, flat)


def _validate_corrective_inputs(
    geometry: Geometry,
    skeleton: Skeleton,
    samples: Mapping[str, Data],
    mask: ArrayLike | None,
    threshold_m: float,
) -> None:
    if not samples or any(not name or packing.MORPH + name in geometry.point for name in samples):
        message = "Supply samples with new, nonempty morph names"
        raise ValueError(message)
    _check_joint_palette(geometry, skeleton, partial=True)
    if isinstance(threshold_m, bool) or not np.isfinite(threshold_m) or threshold_m < 0.0:
        message = "threshold_m must be finite and nonnegative"
        raise ValueError(message)
    if mask is not None:
        coefficients = np.asarray(mask)
        if coefficients.shape != geometry.point["id"].shape or not np.all((coefficients >= 0) & (coefficients <= 1)):
            message = "Supply one mask weight in [0,1] per point"
            raise ValueError(message)


@register(id="skin_correctives")
def skin_correctives(
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    mask: ArrayLike | None = None,
    base_morphs: Mapping[str, float] | Mapping[str, Mapping[str, float]] | None = None,
    threshold_m: float = 0.0,
    **samples: Data,
) -> tuple[Geometry, dict[str, Any]]:
    """Store each inverse-skinned residual as a morph named after its sample.

    Optional `base_morphs` applies existing morphs before solving residuals (either a flat
    `{morph: weight}` mapping for all samples or `{sample: {morph: weight}}` per sample).
    Deltas with Euclidean magnitude below `threshold_m` are zeroed.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a",[0,0,0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], []).replace(point={"skin_joint":[[0]],"skin_weight":[[1.]]})
    >>> from kata.algorithms.skin import skin_sample
    >>> corrected, report = skin_correctives(g,s,lift=skin_sample(g,s))  # doctest: +SKIP
    """
    _validate_corrective_inputs(geometry, skeleton, samples, mask, threshold_m)
    per_sample_base = _resolve_base_morphs(geometry, samples, base_morphs)
    point: dict[str, NDArray[np.float32]] = {}
    max_delta_m: dict[str, float] = {}
    active_points: dict[str, int] = {}
    for name, sample in samples.items():
        matrices, positions, _ = _frame(geometry, skeleton, sample, fit=False)
        delta = native.skin_correctives(_mesh(geometry), matrices, positions, mask, per_sample_base[name] or None)
        norms = np.linalg.norm(delta, axis=1)
        if threshold_m > 0.0:
            delta = delta.copy()
            delta[norms < threshold_m] = 0.0
            norms = np.linalg.norm(delta, axis=1)
        max_delta_m[name] = float(norms.max()) if len(norms) else 0.0
        active_points[name] = int(np.count_nonzero(norms > 0.0))
        point[packing.MORPH + name] = delta
    return geometry.replace(point=point), {
        "morphs": list(samples),
        "max_delta_m": max_delta_m,
        "active_points": active_points,
    }


def _positions(g: Geometry, value: Geometry | Data | ArrayLike) -> ArrayLike:
    if isinstance(value, (Geometry, Data)):
        arrays = value.point if isinstance(value, Geometry) else value.arrays
        return np.asarray(arrays["position"][_order(g, value)])
    return value


@query(id="skin_report")
def skin_report(
    geometry: Geometry,
    positions: Geometry | Data | ArrayLike,
    reference: Geometry | Data | ArrayLike,
    *,
    region: str | None = None,
) -> dict[str, Any]:
    """Measure point errors, stretch, surface gradients and bending against a reference.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> report = skin_report(g,g,g)  # doctest: +SKIP
    """
    return native.skin_report(
        _mesh(geometry), _positions(geometry, positions), _positions(geometry, reference), _faces(geometry, region)
    )
