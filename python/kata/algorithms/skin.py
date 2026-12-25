"""Skin weights, posed samples and surface errors."""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection, transfer
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native
from kata.kernels import skin as skin_kernel
from kata.kernels.cage import split_components
from kata.kernels.mesh import extract as mesh_extract
from kata.kernels.mesh import topology as mesh_topology

_MIN_CHAIN_JOINTS = 2
_INFLUENCES = 4
_FEW = 8
_WHOLE_EPS = 1e-3
_AHEAD = 1e3
_NO_WAY = 1e-3
# How far a line may lie from its joint, in widths of the line.
_FAR_WIDTHS = 0.5
_MAX_ANGLE_DEG = 180.0
_STRUCTURAL_GROUP_ATTRS = ("curve_structure", "curve_group")
_SURFACE_SIDE_REGIONS = frozenset({"inner", "outer"})
_CLUSTER_SUFFIX_RE = re.compile(r"(?:_[LRC])?_\d+$")


def _matrices(skeleton: Skeleton, rest: Skeleton | None) -> NDArray[Any]:
    rest_rig = None if rest is None else packing.from_skeleton(rest)
    return skin_kernel.skin_matrices(packing.from_skeleton(skeleton), rest_rig)


def _faces(g: Geometry, region: str | None) -> NDArray[Any]:
    return np.arange(len(packing.triangles(g))) if region is None else selection.region_triangles(g, region)


def _mesh(g: Geometry) -> dict[str, Any]:
    return packing.surface(g) | {"point_ids": g.point["id"]}


def _weighted(
    g: Geometry, columns: dict[str, Any], *, whole: Mapping[str, Any] | None = None
) -> tuple[Geometry, dict[str, Any]]:
    point = {name: columns.pop(name) for name in ("skin_joint", "skin_weight")}
    return g.replace(point=point, whole=whole or {}), {"point_ids": g.point["id"].tolist(), **columns}


def _with_skin(geometry: Geometry, skeleton: Skeleton, joints: Any, weights: Any) -> Geometry:
    return geometry.replace(point={"skin_joint": joints, "skin_weight": weights}, whole={"joints": skeleton.names})


def _check_joint_palette(geometry: Geometry, skeleton: Skeleton, *, partial: bool) -> None:
    joints = geometry.whole.get("joints")
    if partial and "skin_joint" in geometry.point and joints is not None and tuple(joints) != skeleton.names:
        message = (
            "Cannot preserve untouched skin rows from a different joint palette; "
            "call skin.extend_joints(geometry, skeleton) or rig.retarget(...) first"
        )
        raise ValueError(message)


def _order(g: Geometry, target: Geometry | Data) -> NDArray[Any]:
    ids = target.point["id"] if isinstance(target, Geometry) else target.arrays["id"]
    return skin_kernel.order_by_id(g.point["id"], ids, packing.rows_by_id(ids))


def _frame(
    g: Geometry, s: Skeleton, sample: Data, *, fit: bool
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any] | None]:
    order, arrays = _order(g, sample), sample.arrays
    joints = [skin_kernel.joint_index(sample.value["names"], name, label="sample") for name in s.names]
    imp = arrays["importance"][order] if fit and "importance" in arrays else None
    return arrays["matrices"][joints], arrays["position"][order], imp


_SKIN_NDIM = 2


def _validate_pose_skin_weights(
    geometry: Geometry, raw_joints: NDArray[np.uint16], raw_weights: NDArray[np.float32]
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    joints = raw_joints[:, np.newaxis] if raw_joints.ndim == 1 else raw_joints
    weights = raw_weights[:, np.newaxis] if raw_weights.ndim == 1 else raw_weights
    if joints.ndim != _SKIN_NDIM or joints.shape != weights.shape:
        message = f"skin_joint shape {raw_joints.shape} does not match skin_weight shape {raw_weights.shape}"
        raise ValueError(message)
    if len(weights) == 0:
        return joints, weights
    if not bool(np.isfinite(weights).all()) or bool((weights < 0.0).any()):
        message = "skin_weight values must be finite and nonnegative"
        raise ValueError(message)
    zero_rows = np.flatnonzero(weights.astype(np.float64).sum(axis=1) <= 0.0)
    if len(zero_rows) > 0:
        sample_ids = geometry.point["id"][zero_rows[:8]].tolist()
        message = (
            f"pose_skin found {len(zero_rows)} vertex(es) with zero total skin_weight "
            f"(sample point IDs: {sample_ids}); bind or paint all vertices before posing"
        )
        raise ValueError(message)
    return joints, weights


def _prepare_pose_skin(geometry: Geometry, skeleton: Skeleton) -> tuple[Geometry, Mapping[str, Any]]:
    has_joint = "skin_joint" in geometry.point
    has_weight = "skin_weight" in geometry.point
    if not has_joint and not has_weight:
        return geometry, geometry.whole
    if has_joint != has_weight:
        message = "geometry must carry both skin_joint and skin_weight, or neither"
        raise ValueError(message)
    raw_joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    raw_weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    joints, weights = _validate_pose_skin_weights(geometry, raw_joints, raw_weights)
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        skin_kernel.validate_unique_palette(local_names)
        remapped = packing.remap_skin_joints(joints, weights, local_names, skeleton.names, "geometry")
        out_joints = remapped[:, 0] if raw_joints.ndim == 1 else remapped
        working = (
            geometry if np.array_equal(out_joints, raw_joints) else geometry.replace(point={"skin_joint": out_joints})
        )
        out_whole = (
            geometry.whole if local_names == skeleton.names else (dict(geometry.whole) | {"joints": skeleton.names})
        )
        return working, out_whole
    cleaned = skin_kernel.clean_unpaletted_joints(joints, weights, len(skeleton.names))
    if cleaned is None:
        return geometry, geometry.whole
    out_cleaned = cleaned[:, 0] if raw_joints.ndim == 1 else cleaned
    return geometry.replace(point={"skin_joint": out_cleaned}), geometry.whole


@register(id="pose_skin", live=("skeleton",), parallel=True)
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
    Authored normals and tangents turn with the morphed surface.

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
    working, out_whole = _prepare_pose_skin(geometry, skeleton)
    pose_morphs = None if pose is None else pose.value.get("morphs", ())
    active = skin_kernel.collect_active_morphs(morphs, pose_morphs, part)
    mesh = native.pose_skin(packing.from_geometry(working), _matrices(skeleton, rest), active, bake=bake)
    return packing.to_geometry(mesh, out_whole)


@query(id="closest_points")
def closest_points(geometry: Geometry, points: ArrayLike, *, region: str | None = None) -> dict[str, NDArray[Any]]:
    """Closest place on a surface for each point: where it is, how far, and on which side of the surface the point lies.

    The result has a row per point: `point`, the XYZ of the closest place, `distance`, `signed_distance`, and the place
    as `triangle`, a row of `packing.triangles(geometry)`, with its `barycentric` weights.
    `signed_distance` is positive on the side the faces turn to and negative behind them, in a closed surface outside
    and inside. It is NaN where no side can be told: the closest place is on the open border of the surface, beyond
    which there is nothing to compare with, or on two faces that lie on one another and face both ways.

    To see how far a model is from a reference, and whether it is in or out, colour the model by it: red out, blue in,
    white where they meet, gray where the reference ends.

        reference = round_facets(mesh.combine(face=face, neck=neck)[0])[0]
        off = closest_points(reference, head.point["position"])["signed_distance"]
        look = {"shader": "attribute", "attribute": "off", "colormap": "diverging", "range": [-0.002, 0.002]}
        kata.render({"head": head.replace(point={"off": off})}, camera, look=look)

    Look at the reference first. It has to face outward: with `{"cull": "back"}` it still shows, and otherwise red and
    blue are swapped. Of a reference with an outer and an inner layer give the outer one alone
    (`mesh.extract_faces`), or a point that lies deep is compared with the inner one. Where the reference has nothing
    near a point, the closest place is on some other part of it and says little.

    See also: `surface.round_facets`, `mesh.ray_hits`, `Picture.points_at`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> found = closest_points(g, [[0.2, 0.2, 1], [0.2, 0.2, -1], [2, 0, 0]])
    >>> found["distance"].tolist(), found["signed_distance"].tolist()
    ([1.0, 1.0, 1.0], [1.0, -1.0, nan])
    """
    mesh = _mesh(geometry) | {"polygon_sizes": geometry.face["size"]}
    return native.closest_points(mesh, points, _faces(geometry, region))


@register(id="transfer_weights")
def transfer_weights(  # noqa: PLR0913
    geometry: Geometry,
    source: Geometry,
    *,
    region: str | None = None,
    limit: int = 4,
    method: Literal["robust", "closest"] = "robust",
    max_distance_ratio: float = 0.05,
    max_normal_angle_deg: float = 30.0,
) -> tuple[Geometry, dict[str, Any]]:
    """Interpolate source skin weights onto `geometry`, propagating or clearing `whole["joints"]`.

    With `method="robust"` (default), applies distance (`max_distance_ratio` of target bbox diagonal) and
    normal-angle (`max_normal_angle_deg`) confidence gating, solves harmonic (`L w = 0`) cotangent-Laplacian
    inpainting from confident vertices (with graph-Laplacian fallback on non-manifold edges, guaranteeing `[0, 1]`
    weights), and prunes/normalizes every row to unit sum. Compose with `skin.smooth_weights` if additional
    smoothing is desired. Pass `method="closest"` for direct closest-surface barycentric interpolation.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2])
    >>> source = g.replace(point={"skin_joint":[[0]]*3,"skin_weight":[[1.]]*3})
    >>> transfer_weights(g,source)[1]["dropped"] == [0.0, 0.0, 0.0]
    True
    """
    if method not in ("robust", "closest"):
        message = f"method must be 'robust' or 'closest', got {method!r}"
        raise ValueError(message)
    whole = {"joints": tuple(source.whole["joints"]) if "joints" in source.whole else None}
    if method == "closest":
        transferred = native.transfer_weights(_mesh(source), geometry.point["position"], _faces(source, region), limit)
        return _weighted(geometry, transferred, whole=whole)
    if (
        isinstance(max_distance_ratio, bool | np.bool_)
        or not isinstance(max_distance_ratio, int | float | np.integer | np.floating)
        or not np.isfinite(max_distance_ratio)
        or float(max_distance_ratio) < 0.0
    ):
        message = f"max_distance_ratio must be finite and >= 0.0, got {max_distance_ratio!r}"
        raise ValueError(message)
    if (
        isinstance(max_normal_angle_deg, bool | np.bool_)
        or not isinstance(max_normal_angle_deg, int | float | np.integer | np.floating)
        or not np.isfinite(max_normal_angle_deg)
        or not (0.0 <= float(max_normal_angle_deg) <= _MAX_ANGLE_DEG)
    ):
        message = f"max_normal_angle_deg must be finite in [0.0, {_MAX_ANGLE_DEG}], got {max_normal_angle_deg!r}"
        raise ValueError(message)
    transferred = native.transfer_weights_robust(
        _mesh(source),
        np.asarray(geometry.point["position"], dtype=np.float32),
        np.asarray(packing.triangles(geometry), dtype=np.uint32),
        _faces(source, region),
        limit,
        max_distance_ratio=float(max_distance_ratio),
        max_normal_angle_deg=float(max_normal_angle_deg),
    )
    return _weighted(geometry, transferred, whole=whole)


def _validate_chain_lists(
    chains: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    skeleton: Skeleton,
    root_joint: str,
) -> list[list[str]]:
    if isinstance(chains, str | bytes | bytearray):
        message = "chains must be a mapping of chain names or sequence of joint-name sequences"
        raise TypeError(message)
    raw_chains = list(chains.values()) if isinstance(chains, Mapping) else list(chains)
    if not raw_chains:
        message = "chains must contain at least one chain"
        raise ValueError(message)
    chain_lists: list[list[str]] = []
    for idx, chain in enumerate(raw_chains):
        if isinstance(chain, str | bytes | bytearray) or not isinstance(chain, Sequence):
            message = f"chains[{idx}] must be a sequence of joint names"
            raise TypeError(message)
        names_list = [str(j) for j in chain]
        if len(names_list) < _MIN_CHAIN_JOINTS:
            message = f"chains[{idx}] must contain at least 2 joints (including leaf)"
            raise ValueError(message)
        for jname in names_list:
            skin_kernel.joint_index(skeleton.names, jname)
        chain_lists.append(names_list)
    skin_kernel.joint_index(skeleton.names, root_joint)
    return chain_lists


def _validate_bind_scalars(
    falloff_m: float,
    root_blend_m: float,
    smooth_iters: int,
    max_influences: int,
) -> tuple[float, float, int, int]:
    if (
        isinstance(falloff_m, bool | np.bool_)
        or not isinstance(falloff_m, int | float | np.integer | np.floating)
        or not np.isfinite(falloff_m)
        or float(falloff_m) <= 0.0
    ):
        message = f"falloff_m must be finite and > 0.0, got {falloff_m!r}"
        raise ValueError(message)
    if (
        isinstance(root_blend_m, bool | np.bool_)
        or not isinstance(root_blend_m, int | float | np.integer | np.floating)
        or not np.isfinite(root_blend_m)
        or float(root_blend_m) < 0.0
    ):
        message = f"root_blend_m must be finite and >= 0.0, got {root_blend_m!r}"
        raise ValueError(message)
    if isinstance(smooth_iters, bool | np.bool_) or not isinstance(smooth_iters, int | np.integer) or smooth_iters < 0:
        message = f"smooth_iters must be a non-negative integer, got {smooth_iters!r}"
        raise ValueError(message)
    if (
        isinstance(max_influences, bool | np.bool_)
        or not isinstance(max_influences, int | np.integer)
        or max_influences < 1
    ):
        message = f"max_influences must be an integer >= 1, got {max_influences!r}"
        raise ValueError(message)
    return float(falloff_m), float(root_blend_m), int(smooth_iters), int(max_influences)


def _match_region_token(chain_name: str, candidates: Sequence[str]) -> str | None:
    ordered = sorted(candidates, key=lambda s: (-len(s), s))
    stripped = _CLUSTER_SUFFIX_RE.sub("", chain_name)
    has_cluster_suffix = stripped != chain_name
    for region_name in ordered:
        if region_name in (stripped, chain_name):
            return region_name
    for region_name in ordered:
        if stripped.endswith(f"_{region_name}") or chain_name.endswith(f"_{region_name}"):
            return region_name
    for region_name in ordered:
        if f"_{region_name}_" in stripped:
            return region_name
    if not has_cluster_suffix:
        for region_name in ordered:
            if chain_name.startswith(f"{region_name}_"):
                return region_name
    return None


def _normalize_int_group_label(raw: str | int, *, has_ungrouped: bool) -> str:
    if isinstance(raw, bool | np.bool_):
        message = f"group ID cannot be bool: {raw!r}"
        raise TypeError(message)
    if isinstance(raw, int | np.integer):
        return str(int(raw))
    text = str(raw).removeprefix(selection.REGION_PREFIX)
    if has_ungrouped and text == "ungrouped":
        return "-1"
    if text.startswith("g") and len(text) > 1 and text[1:].isascii() and text[1:].isdigit():
        return text[1:]
    return text


def _match_int_group_token(chain_name: str, unique_pos: Sequence[int], *, has_ungrouped: bool) -> str | None:
    prefixed = [f"g{val}" for val in unique_pos]
    hit = _match_region_token(chain_name, prefixed)
    if hit is not None:
        return hit[1:]
    if has_ungrouped and _match_region_token(chain_name, ("ungrouped",)) is not None:
        return "-1"
    return _match_region_token(chain_name, [str(val) for val in unique_pos])


def _resolve_chain_group_labels(  # noqa: PLR0913
    chains: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    chain_count: int,
    chain_groups: Mapping[str, str | int] | Sequence[str | int] | None,
    candidates: Sequence[str],
    *,
    int_groups: Sequence[int] | None = None,
    has_ungrouped: bool = False,
) -> tuple[list[str], list[str | None]]:
    chain_names = (
        [str(k) for k in chains] if isinstance(chains, Mapping) else [f"chain[{i}]" for i in range(chain_count)]
    )
    if chain_groups is not None:
        if isinstance(chain_groups, Mapping):
            if not isinstance(chains, Mapping):
                message = "chain_groups mapping requires chains to be a named mapping"
                raise TypeError(message)
            unknown = sorted(set(chain_groups) - set(chains))
            if unknown:
                message = f"chain_groups references unknown chain(s): {unknown}"
                raise ValueError(message)
            raw_items: list[str | int | None] = [chain_groups.get(cname) for cname in chains]
        else:
            if isinstance(chain_groups, str | bytes | bytearray):
                message = "chain_groups must be a mapping or sequence of group names/IDs"
                raise TypeError(message)
            raw_items = list(chain_groups)
            if len(raw_items) != chain_count:
                message = f"chain_groups length ({len(raw_items)}) does not match chain count ({chain_count})"
                raise ValueError(message)
        if int_groups is not None:
            labels = [
                None if item is None else _normalize_int_group_label(item, has_ungrouped=has_ungrouped)
                for item in raw_items
            ]
        else:
            labels = [None if item is None else str(item).removeprefix(selection.REGION_PREFIX) for item in raw_items]
        return chain_names, labels
    if not isinstance(chains, Mapping):
        message = "isolate_groups=True requires chains as a named mapping or explicit chain_groups"
        raise TypeError(message)
    if int_groups is not None:
        return chain_names, [
            _match_int_group_token(cname, int_groups, has_ungrouped=has_ungrouped) for cname in chain_names
        ]
    return chain_names, [_match_region_token(cname, candidates) for cname in chain_names]


def _point_groups_from_attr(
    geometry: Geometry, group_attr: str
) -> tuple[NDArray[np.int32], dict[str, int], list[int], NDArray[np.bool_]]:
    if not isinstance(group_attr, str) or not group_attr:
        message = f"group_attr must be a non-empty string, got {group_attr!r}"
        raise ValueError(message)
    n_pts = len(geometry.point["position"])
    if group_attr in geometry.point:
        raw = np.asarray(geometry.point[group_attr])
        if raw.ndim != 1 or len(raw) != n_pts or not np.issubdtype(raw.dtype, np.integer):
            message = f"point[{group_attr!r}] must be a 1D integer array of length {n_pts}"
            raise ValueError(message)
        raw_i64 = raw.astype(np.int64)
    elif group_attr in geometry.face:
        face_raw = np.asarray(geometry.face[group_attr])
        n_faces = len(geometry.face.get("size", ()))
        if face_raw.ndim != 1 or len(face_raw) != n_faces or not np.issubdtype(face_raw.dtype, np.integer):
            message = f"face[{group_attr!r}] must be a 1D integer array of length {n_faces}"
            raise ValueError(message)
        raw_i64 = np.full(n_pts, -1, dtype=np.int64)
        if n_faces > 0 and "point" in geometry.corner:
            corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
            corner_vals = np.repeat(face_raw.astype(np.int64), np.asarray(geometry.face["size"], dtype=np.intp))
            raw_i64[corner_pts] = corner_vals
    else:
        message = f"unknown group_attr {group_attr!r} on geometry.point or geometry.face"
        raise ValueError(message)
    unique_pos = sorted(int(v) for v in np.unique(raw_i64) if v >= 0)
    label_to_id = {str(val): idx for idx, val in enumerate(unique_pos)}
    out = np.full(n_pts, -1, dtype=np.int32)
    for val, idx in zip(unique_pos, range(len(unique_pos)), strict=True):
        out[raw_i64 == val] = idx
    return out, label_to_id, unique_pos, (raw_i64 < 0)


def _region_columns(
    geometry: Geometry,
    group_regions: Sequence[str] | None,
) -> tuple[bool, list[str]]:
    has_faces = "size" in geometry.face and len(geometry.face["size"]) > 0 and "point" in geometry.corner
    table = geometry.face if has_faces else geometry.edge
    if group_regions is not None:
        cols: list[str] = []
        for name in group_regions:
            if not isinstance(name, str) or not name:
                message = f"group_regions entries must be non-empty strings, got {name!r}"
                raise ValueError(message)
            col = name if name.startswith(selection.REGION_PREFIX) else f"{selection.REGION_PREFIX}{name}"
            if col not in table:
                message = f"unknown region {name!r} in group_regions"
                raise ValueError(message)
            if col not in cols:
                cols.append(col)
        return has_faces, cols
    all_cols = [name for name in sorted(table) if name.startswith(selection.REGION_PREFIX)]
    cols = [name for name in all_cols if name.removeprefix(selection.REGION_PREFIX) not in _SURFACE_SIDE_REGIONS]
    if cols:
        primary = [c for c in cols if not c.removeprefix(selection.REGION_PREFIX).startswith("bundle_")]
        if primary:
            cols = primary
    if not cols:
        ignored = [name.removeprefix(selection.REGION_PREFIX) for name in all_cols]
        extra = f" (ignored surface-side region/* columns {ignored})" if ignored else ""
        message = (
            "isolate_groups=True requires a structural group attribute "
            f"({', '.join(_STRUCTURAL_GROUP_ATTRS)}) or structural region/* columns on geometry{extra}; "
            "pass group_attr= or explicit group_regions="
        )
        raise ValueError(message)
    return has_faces, cols


def _assign_point_regions(
    geometry: Geometry,
    region_cols: Sequence[str],
    preferred: set[str],
    *,
    has_faces: bool,
    explicit_priority: bool,
) -> tuple[NDArray[np.int32], dict[str, int]]:
    n_pts = len(geometry.point["position"])
    names = [col.removeprefix(selection.REGION_PREFIX) for col in region_cols]
    label_to_id = {name: idx for idx, name in enumerate(names)}
    best_pref = np.full(n_pts, -1, dtype=np.int8)
    best_hits = np.zeros(n_pts, dtype=np.intp)
    best_rank = np.full(n_pts, np.iinfo(np.intp).max, dtype=np.intp)
    point_groups = np.full(n_pts, -1, dtype=np.int32)

    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp) if has_faces else np.empty(0, dtype=np.intp)
    corner_face = (
        np.repeat(
            np.arange(len(geometry.face["size"]), dtype=np.intp),
            np.asarray(geometry.face["size"], dtype=np.intp),
        )
        if has_faces
        else np.empty(0, dtype=np.intp)
    )
    edge_pts = (
        np.asarray(geometry.edge["point"], dtype=np.intp)
        if not has_faces and "point" in geometry.edge and len(geometry.edge["point"]) > 0
        else np.empty((0, 2), dtype=np.intp)
    )
    table = geometry.face if has_faces else geometry.edge
    for gid, (col, rname) in enumerate(zip(region_cols, names, strict=True)):
        mask = np.asarray(table[col], dtype=bool)
        support = int(mask.sum())
        if support == 0:
            continue
        if has_faces:
            hits = np.bincount(corner_pts[mask[corner_face]], minlength=n_pts)
        elif len(edge_pts) > 0:
            hits = np.bincount(edge_pts[mask].ravel(), minlength=n_pts)
        else:
            continue
        pref = 1 if rname in preferred else 0
        rank = gid if explicit_priority else support
        has_hit = hits > 0
        better = has_hit & (
            (pref > best_pref)
            | ((pref == best_pref) & (hits > best_hits))
            | ((pref == best_pref) & (hits == best_hits) & (rank < best_rank))
        )
        point_groups[better] = gid
        best_pref[better] = pref
        best_hits[better] = hits[better]
        best_rank[better] = rank
    return point_groups, label_to_id


def _check_group_coverage(  # noqa: PLR0913
    *,
    active_groups: NDArray[np.int32],
    valid_gids: set[int],
    label_to_id: Mapping[str, int],
    chain_labels: Sequence[str | None],
    group_source: str,
    explicit_group_regions: bool,
    root_joint: str,
) -> list[str]:
    if int(np.isin(active_groups, list(valid_gids)).sum()) == 0:
        message = (
            f"group isolation ({group_source}) matched 0 active vertices to any chain group "
            f"(chain groups: {sorted({lbl for lbl in chain_labels if lbl is not None})}, "
            f"available geometry groups: {sorted(label_to_id)}); "
            "refusing to silently weld 100% of vertices to root_joint"
        )
        raise ValueError(message)

    unmapped: dict[str, int] = {}
    empty_chain_groups: list[str] = []
    for label, gid in sorted(label_to_id.items()):
        count = int((active_groups == gid).sum())
        if gid in valid_gids:
            if count == 0:
                empty_chain_groups.append(label)
        elif count > 0:
            unmapped[label] = count

    warnings: list[str] = []
    if unmapped:
        if explicit_group_regions:
            message = (
                f"group isolation ({group_source}): requested group_regions {sorted(unmapped)} "
                f"have active vertices ({unmapped}) with no matching chains; "
                "refusing to silently weld them 100% to root_joint"
            )
            raise ValueError(message)
        warnings.append(
            f"group isolation ({group_source}): geometry group(s) {unmapped} have no matching chains "
            f"and will be bound 100% to root_joint {root_joint!r}"
        )
    if empty_chain_groups:
        warnings.append(
            f"group isolation ({group_source}): chain group(s) {empty_chain_groups} matched 0 active vertices"
        )
    return warnings


def _validate_resolved_bind_groups(  # noqa: PLR0913
    *,
    n_pts: int,
    mask_weights: NDArray[np.float64] | None,
    group_source: str,
    label_to_id: Mapping[str, int],
    chain_names: Sequence[str],
    chain_labels: Sequence[str | None],
    explicit_chain_groups: bool,
    explicit_group_regions: bool,
    root_joint: str,
    point_groups: NDArray[np.int32],
) -> tuple[NDArray[np.int32], list[str]]:
    if explicit_chain_groups:
        unknown_labels = sorted({label for label in chain_labels if label is not None and label not in label_to_id})
        if unknown_labels:
            message = f"chain_groups references unknown group(s): {unknown_labels}; available: {sorted(label_to_id)}"
            raise ValueError(message)

    resolved_chain_groups = np.array(
        [-1 if label is None else label_to_id.get(label, -1) for label in chain_labels],
        dtype=np.int32,
    )
    unmatched = [cname for cname, gid in zip(chain_names, resolved_chain_groups.tolist(), strict=True) if gid < 0]
    if unmatched:
        message = (
            f"group isolation ({group_source}) failed to match chain(s) {unmatched}; "
            f"available geometry groups: {sorted(label_to_id)}; "
            "pass chain_groups=cluster_report['chain_groups'] or check group_attr / group_regions"
        )
        raise ValueError(message)

    if n_pts == 0:
        return resolved_chain_groups, []
    active = np.ones(n_pts, dtype=bool) if mask_weights is None else (mask_weights > 0.0)
    if not bool(active.any()):
        return resolved_chain_groups, []
    warnings = _check_group_coverage(
        active_groups=point_groups[active],
        valid_gids=set(resolved_chain_groups.tolist()),
        label_to_id=label_to_id,
        chain_labels=chain_labels,
        group_source=group_source,
        explicit_group_regions=explicit_group_regions,
        root_joint=root_joint,
    )
    return resolved_chain_groups, warnings


def _resolve_bind_groups(  # noqa: PLR0913
    geometry: Geometry,
    chains: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    *,
    mask_weights: NDArray[np.float64] | None,
    root_joint: str,
    isolate_groups: bool,
    group_attr: str | None,
    group_regions: Sequence[str] | None,
    chain_groups: Mapping[str, str | int] | Sequence[str | int] | None,
) -> tuple[NDArray[np.int32] | None, NDArray[np.int32] | None, str, list[str]]:
    if not isolate_groups and group_attr is None and group_regions is None and chain_groups is None:
        return None, None, "none", []
    if group_attr is not None and group_regions is not None:
        message = "pass either group_attr or group_regions, not both"
        raise ValueError(message)

    chosen_attr = group_attr
    group_source = f"attr:{group_attr}" if group_attr is not None else ""
    attr_resolved: tuple[NDArray[np.int32], dict[str, int], list[int], NDArray[np.bool_]] | None = None
    if chosen_attr is not None:
        attr_resolved = _point_groups_from_attr(geometry, chosen_attr)
    elif group_regions is None:
        for candidate in _STRUCTURAL_GROUP_ATTRS:
            if candidate in geometry.point or candidate in geometry.face:
                resolved = _point_groups_from_attr(geometry, candidate)
                if resolved[2]:
                    chosen_attr = candidate
                    group_source = f"auto:attr:{candidate}"
                    attr_resolved = resolved
                    break

    if attr_resolved is not None:
        point_groups, label_to_id, unique_pos, neg_mask = attr_resolved
        has_ungrouped = bool(neg_mask.any())
        chain_names, chain_labels = _resolve_chain_group_labels(
            chains,
            len(chains),
            chain_groups,
            sorted(label_to_id),
            int_groups=unique_pos,
            has_ungrouped=has_ungrouped,
        )
        if has_ungrouped and "-1" in chain_labels:
            ungrouped_id = len(label_to_id)
            label_to_id["-1"] = ungrouped_id
            point_groups = point_groups.copy()
            point_groups[neg_mask] = ungrouped_id
    else:
        has_faces, region_cols = _region_columns(geometry, group_regions)
        group_source = "regions" if group_regions is not None else "auto:regions"
        region_names = [col.removeprefix(selection.REGION_PREFIX) for col in region_cols]
        chain_names, chain_labels = _resolve_chain_group_labels(chains, len(chains), chain_groups, region_names)
        matched_names = {label for label in chain_labels if label is not None}
        point_groups, label_to_id = _assign_point_regions(
            geometry,
            region_cols,
            matched_names,
            has_faces=has_faces,
            explicit_priority=group_regions is not None,
        )

    resolved_chain_groups, group_warnings = _validate_resolved_bind_groups(
        n_pts=len(geometry.point["position"]),
        mask_weights=mask_weights,
        group_source=group_source,
        label_to_id=label_to_id,
        chain_names=chain_names,
        chain_labels=chain_labels,
        explicit_chain_groups=chain_groups is not None,
        explicit_group_regions=group_regions is not None,
        root_joint=root_joint,
        point_groups=point_groups,
    )
    return point_groups, resolved_chain_groups, group_source, group_warnings


@register(id="bind_chains")
def bind_chains(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    chains: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    root_joint: str,
    falloff_m: float = 0.04,
    root_blend_m: float = 0.03,
    smooth_iters: int = 2,
    max_influences: int = 4,
    ids: str | Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    isolate_groups: bool = False,
    group_attr: str | None = None,
    group_regions: Sequence[str] | None = None,
    chain_groups: Mapping[str, str | int] | Sequence[str | int] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Bind vertices smoothly across multiple joint chains with capsule-segment Gaussian falloff and root blending.

    It goes by the distance to a bone, for hair, tails and cloth. Fingers, toes, elbows and knees take weight from what
    lies close by and bulge: bind those with `bind_lines`, at the lines where they bend.

    Computes shortest point-to-segment distances to every non-leaf bone segment across `chains`, assigns smooth
    Gaussian weights `exp(-(d / falloff_m)^2)` across neighboring chains, smoothly transitions near-root vertices
    into `root_joint` over `root_blend_m`, runs `smooth_iters` passes of polygon 1-ring Laplacian smoothing, clamps
    each vertex to at most `max_influences` (default 4) joints, and renormalizes strictly to `1.0`. Preserves all
    upstream geometry attributes (`id`, polygons, UVs, normals, `shading_normal`, `outline_normal`, morphs, `rest`).

    Optional `ids` (stable, or names of lines and landmarks), `region`, or `weights` restrict binding to a subset or
    weighted mask while keeping untouched vertices' existing skin weights bit-for-bit. Set `isolate_groups=True` (or
    supply `group_attr`, `group_regions`, or `chain_groups`) to isolate independent structures by integer group columns
    or ordered `region/*` masks so adjacent structures never bleed weights across each other during binding or
    smoothing.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.core.value import Geometry
    >>> chain = [("root", [0, 1, 0]), ("c0", [0, 0.9, 0]), ("c1", [0, 0.7, 0]), ("c_leaf", [0, 0.6, 0])]
    >>> s = append_chains(chains=[chain])
    >>> g = Geometry.polygons([[0, 0.9, 0], [0.05, 0.9, 0], [0, 0.7, 0]], [0, 1, 2])
    >>> out, report = bind_chains(g, s, chains=[["c0", "c1", "c_leaf"]], root_joint="root")
    >>> out.point["skin_weight"].sum(axis=1).round(5).tolist(), report["bound_points"]
    ([1.0, 1.0, 1.0], 3)
    """
    chain_lists = _validate_chain_lists(chains, skeleton, root_joint)
    falloff_val, root_blend_val, smooth_val, max_inf_val = _validate_bind_scalars(
        falloff_m, root_blend_m, smooth_iters, max_influences
    )

    partial = ids is not None or region is not None or weights is not None
    _check_joint_palette(geometry, skeleton, partial=partial)
    mask_weights, _ = selection.resolve_point_weights(
        geometry, ids=ids, region=region, weights=weights, default_all=False
    )
    point_groups, resolved_chain_groups, group_source, group_warnings = _resolve_bind_groups(
        geometry,
        chains,
        mask_weights=mask_weights,
        root_joint=root_joint,
        isolate_groups=isolate_groups,
        group_attr=group_attr,
        group_regions=group_regions,
        chain_groups=chain_groups,
    )

    existing_joints = None
    existing_weights = None
    if partial and "skin_joint" in geometry.point and "skin_weight" in geometry.point:
        existing_joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
        existing_weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)

    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.uint32)
    face_sizes = np.asarray(geometry.face.get("size", ()), dtype=np.uint32)
    out_joints, out_weights, report = native.bind_chains(
        geometry.point["position"],
        corner_pts,
        face_sizes,
        packing.from_skeleton(skeleton),
        chains=chain_lists,
        root_joint=root_joint,
        falloff_m=falloff_val,
        root_blend_m=root_blend_val,
        smooth_iters=smooth_val,
        max_influences=max_inf_val,
        mask_weights=mask_weights,
        existing_joints=existing_joints,
        existing_weights=existing_weights,
        point_groups=point_groups,
        chain_groups=resolved_chain_groups,
    )
    report["group_source"] = group_source
    report["warnings"] = group_warnings
    return _with_skin(geometry, skeleton, out_joints, out_weights), report


def _beyond(geometry: Geometry, joint: str, line: NDArray[np.intp], toward: NDArray[Any]) -> NDArray[np.bool_]:
    """The points past a closed line of point row pairs, on the side of it that `toward` points to, with the line."""
    tables = mesh_topology.MeshTables(geometry.point, geometry.corner, geometry.face, geometry.edge, geometry.whole)
    try:
        far = mesh_extract.mask_past_line(tables, line, toward)
    except ValueError as err:
        message = f"lines[{joint!r}]: {err}; a joint bends at a line that goes all the way round"
        raise ValueError(message) from err
    points = np.zeros(len(geometry.point["id"]), dtype=bool)
    points[geometry.corner["point"][np.repeat(far, geometry.face["size"])]] = True
    points[line] = True
    return points


def _held_shares(geometry: Geometry, skeleton: Skeleton) -> tuple[NDArray[np.float64], list[str]]:
    """The skin weights a geometry has, a column per joint and one in all per point, and what to know of them."""
    shares = np.zeros((len(geometry.point["id"]), len(skeleton.names)))
    if "skin_joint" not in geometry.point:
        return shares, []
    _check_joint_palette(geometry, skeleton, partial=True)
    rows = np.arange(len(shares))[:, None]
    np.add.at(shares, (rows, geometry.point["skin_joint"]), geometry.point["skin_weight"])
    whole, ids = shares.sum(axis=1), geometry.point["id"]
    if not whole.any():
        return shares, []
    if len(bare := ids[whole <= 0]):
        message = (
            f"{len(bare)} points have no weight on any joint, such as {bare[:_FEW].tolist()}, and the others have; "
            "paint those too, or bind before painting"
        )
        raise ValueError(message)
    off, told = np.flatnonzero(np.abs(whole - 1) > _WHOLE_EPS), []
    if len(off):
        such = f"{whole[off[0]]:.3g} at point {ids[off[0]]}"
        told.append(f"the weights of {len(off)} points summed to other than 1, such as {such}, and count as whole")
    return shares / whole[:, None], told


def _bones(skeleton: Skeleton, joint: int) -> NDArray[np.float64]:
    """The bones that meet at a joint, `(B, 2, 3)`: on to its children or straight ahead, and its parent."""
    at = native.world_matrices(packing.from_skeleton(skeleton))[:, :3, 3].astype(np.float64)
    parents = skeleton.joint["parent"]
    here, above = at[joint], at[parents[joint]] if parents[joint] >= 0 else None
    ends = list(at[np.flatnonzero(parents == joint)])
    if above is not None:
        ends = [*(ends or [here + _AHEAD * (here - above)]), above]
    if not ends:
        message = f"lines[{skeleton.names[joint]!r}]: this joint has no parent and no child, so no way that it bends"
        raise ValueError(message)
    return np.array([[here, end] for end in ends])


def _toward(skeleton: Skeleton, joint: int) -> NDArray[np.float64]:
    """The way a joint leads, of length one: to the middle of its children, or for the last of a chain on ahead."""
    bones = _bones(skeleton, joint)
    on = bones[:-1] if skeleton.joint["parent"][joint] >= 0 else bones
    ways = on[:, 1] - on[:, 0]
    way, longest = ways.mean(axis=0), np.linalg.norm(ways, axis=1).max()
    if not np.linalg.norm(way) > _NO_WAY * longest:
        message = (
            f"lines[{skeleton.names[joint]!r}]: this joint leads nowhere: its bones have no length or point opposite "
            "ways, so nothing says which side of the line is its own; move it, or give lines to its children instead"
        )
        raise ValueError(message)
    return np.asarray(way / np.linalg.norm(way))


def _ancestors(skeleton: Skeleton, joint: int) -> list[int]:
    """The joints above one, its parent first."""
    found = []
    while (joint := int(skeleton.joint["parent"][joint])) >= 0:
        found.append(joint)
    return found


def _blend(geometry: Geometry, line: NDArray[np.intp], beyond: NDArray[np.bool_], rows: int) -> NDArray[np.float64]:
    """The share of each point past a line: half on it, and a smooth step over `rows` rows on both sides."""
    steps = np.full(len(beyond), rows + 1)
    steps[line] = 0
    a, b = skin_kernel.polygon_edges(geometry.corner["point"], geometry.face["size"])
    ends, others = np.concatenate([a, b]), np.concatenate([b, a])
    for _ in range(rows):
        np.minimum.at(steps, ends, steps[others] + 1)
    ramp = 0.5 + 0.5 * np.where(beyond, steps, -steps) / (rows + 1)
    return np.asarray(ramp * ramp * (3 - 2 * ramp), dtype=np.float64)


@dataclass(frozen=True)
class _Bend:
    joint: int
    label: str
    line: NDArray[np.intp]
    beyond: NDArray[np.bool_]
    share: NDArray[np.float64]


def _bends(
    geometry: Geometry, skeleton: Skeleton, lines: Mapping[str, str | Sequence[str]], rows: int
) -> dict[str, _Bend]:
    found = {}
    for name, given in lines.items():
        joint = skin_kernel.joint_index(skeleton.names, name)
        ids, closed = selection.chain_ids(geometry, given, label=f"lines[{name!r}]")
        line = transfer.pairs_along(packing.id_rows(geometry.point["id"], np.asarray(ids, np.uint64)), closed=closed)
        beyond = _beyond(geometry, name, line, _toward(skeleton, joint))
        label = given if isinstance(given, str) else " + ".join(map(str, given))
        found[name] = _Bend(joint, label, np.unique(line), beyond, _blend(geometry, line, beyond, rows))
    return found


def _ahead(geometry: Geometry, skeleton: Skeleton, bend: _Bend) -> tuple[float, float]:
    """How far the middle of a line lies beyond its joint along the bone, and how wide the line is."""
    ring = geometry.point["position"][bend.line].astype(np.float64)
    middle = ring.mean(axis=0)
    ahead = (middle - _bones(skeleton, bend.joint)[0, 0]) @ _toward(skeleton, bend.joint)
    return float(ahead), 2 * float(np.linalg.norm(ring - middle, axis=1).mean())


def _odd_lines(geometry: Geometry, skeleton: Skeleton, bends: Mapping[str, _Bend]) -> list[str]:
    """Lines that do not fit their joints: out of the order of the chain, not around the bone, or far from the joint."""
    told, far = [], []
    for name, bend in bends.items():
        above = next((up for row in _ancestors(skeleton, bend.joint) if (up := skeleton.names[row]) in bends), None)
        if above is not None and np.array_equal(bend.beyond, bends[above].beyond):
            told.append(
                f"{name}: its line {bend.label} is that of {above} above it in the skeleton, so the two share what "
                "lies past it; give each the line where it bends"
            )
        elif above is not None and (bend.beyond & ~bends[above].beyond).any():
            told.append(
                f"{name}: its line {bend.label} is not past {bends[above].label}, the line of {above} above it in the "
                "skeleton; look whether the two are swapped"
            )
        if not (bend.share > 0.5).any():  # noqa: PLR2004
            told.append(
                f"{name}: nothing lies past its line {bend.label}, which is on an open edge of the mesh, so it only "
                "moves that edge by half; take a line further in"
            )
        middle = geometry.point["position"][bend.line].astype(np.float64).mean(axis=0)
        ahead, width = _ahead(geometry, skeleton, bend)
        off = skin_kernel.distance_to_segments(middle, _bones(skeleton, bend.joint))
        if off > width / 2:
            told.append(
                f"{name}: its line {bend.label} does not go round its bone, which passes {off * 1000:.1f} mm from the "
                f"middle of a line {width * 1000:.1f} mm wide; look whether it is the line of another joint"
            )
        elif abs(ahead) > _FAR_WIDTHS * width:
            side = "beyond" if ahead > 0 else "before"
            far.append(f"{name} {abs(ahead) * 1000:.1f} mm {side}, {abs(ahead) / width:.1f} widths of {bend.label}")
    if far:
        told.append(
            f"lines that lie far from where their joint turns: {'; '.join(far)}. The skin bulges and pinches there "
            "when the joint bends; take or name a line that goes round the joint"
        )
    return told


def _before_lines(skeleton: Skeleton, bends: Mapping[str, _Bend]) -> int:
    """The joint for the points before every line: the parent of the first joints that have one."""
    joints = {bend.joint for bend in bends.values()}
    ways = {bend.joint: _ancestors(skeleton, bend.joint) for bend in bends.values()}
    first = {joint: way for joint, way in ways.items() if not joints & set(way)}
    parents = {way[0] if way else -1 for way in first.values()}
    if len(parents) == 1 and -1 not in parents:
        return parents.pop()
    names = skeleton.names
    under = ", ".join(f"{names[joint]} is under {names[way[0]] if way else 'nothing'}" for joint, way in first.items())
    shared = [up for up in next(iter(first.values())) if all(up in way for way in first.values())]
    # Below the joint they share, each needs a line where its branch leaves.
    branches = {([joint, *way][way.index(shared[0])]) for joint, way in first.items()} - joints if shared else set()
    advice = (
        f"Give {' and '.join(sorted(names[row] for row in branches))} a line too, for {names[shared[0]]} to take what "
        "lies before, or paint"
        if shared
        else "Paint"
    )
    message = (
        f"no one joint is above all to take the points before the lines: {under}. {advice} every point first with "
        "skin_paint, and bind_lines goes over it"
    )
    raise ValueError(message)


def _apart(geometry: Geometry, bends: Mapping[str, _Bend]) -> list[dict[str, int]]:
    """The pieces of the mesh, not joined to the rest by faces, that no line is on."""
    near = np.concatenate([bend.line for bend in bends.values()])
    pieces = split_components(len(geometry.point["id"]), packing.triangles(geometry))
    return [
        {"points": len(piece), "point": int(geometry.point["id"][piece[0]])}
        for piece, _ in pieces
        if not np.isin(piece, near).any()
    ]


@register(id="bind_lines")
def bind_lines(
    geometry: Geometry, skeleton: Skeleton, *, lines: Mapping[str, str | Sequence[str]], rows: int = 1
) -> tuple[Geometry, dict[str, Any]]:
    """Skin weights from the lines where joints bend: finger and toe bones, an elbow, a knee, a twist, a sleeve.

    `lines` gives each joint the named line, all the way round, across which it bends:

        lines = {"finger.L.index.01": "index_root.L", "finger.L.index.02": "index_pip.L", ...}

    What lies past the line goes with the joint, or with one whose line lies further out. The points of the line go
    halfway, and `rows` rows on both sides blend. Weights follow the mesh and not the distance to a bone, so a thumb
    takes nothing of the finger beside it; from 3 rows on, the blend of a finger reaches the roots of its neighbours.
    Points before every line keep the weights they had, or without any go to the parent of the first joints.
    A joint that no line goes round gets nothing here, such as the first bone of a thumb: bind first, then give it its
    points with `skin_paint` and `smooth_weights`.
    Weights stay through pulls, subdivision and mirroring: bind the cage once.

    A line belongs where the joint turns. The first joint of a finger turns at the knuckle, in the palm: a line further
    out, at the web of the fingers, makes the palm side bulge and pinch when it bends.

    The report has `ahead_m`, how far each line lies from its joint along the bone, below 0 before it: the nearer to 0
    the better, and it warns of more than half the width of the line. It has `past`, how many points each joint leads,
    and `apart`, the pieces that no line is on, such as a cuff or a nail of its own, by size and the ID of a point. It
    also warns of a line that is not past the line of the joint above, or not around the bone of its joint.
    See also: `mesh.tag_region`, to name a line, `bind_chains`, which goes by distance, for hair and cloth.
    `look={"shader": "attribute", "attribute": "weight/<joint>"}` shows the weights of a joint.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.algorithms.surface import surface_loft
    >>> square = [[1, 0], [0, -1], [-1, 0], [0, 1]]
    >>> def ring(y):
    ...     return {"order": [*"abcd"], "controls": {k: [x, y, z] for k, (x, z) in zip("abcd", square)}, "closed": True}
    >>> sleeve, _ = surface_loft({f"r{y}": ring(y) for y in range(5)}, [f"r{y}" for y in range(5)], columns=4, rows=1)
    >>> s = append_chains(chains=[[("arm", [0, 0, 0]), ("hand", [0, 2, 0])]])
    >>> bound, report = bind_lines(sleeve, s, lines={"hand": "r2"})
    >>> hand = (bound.point["skin_joint"] * bound.point["skin_weight"]).sum(axis=1).reshape(5, -1)[:, 0]
    >>> [round(float(share), 2) for share in hand]
    [0.0, 0.16, 0.5, 0.84, 1.0]
    """
    if not lines or rows != int(rows) or rows < 0:
        message = f"give lines as {{joint: name of the line where it bends}}, and rows as 0, 1, 2 or more, got {rows}"
        raise ValueError(message)
    bends = _bends(geometry, skeleton, lines, int(rows))
    warnings = _odd_lines(geometry, skeleton, bends)
    shares, told = _held_shares(geometry, skeleton)
    warnings += told
    apart = _apart(geometry, bends)
    if not shares.any():
        rest = _before_lines(skeleton, bends)
        shares[:, rest] = 1.0
        if apart:
            pieces = ", ".join(f"{piece['points']} points at {piece['point']}" for piece in apart[:_FEW])
            warnings.append(
                f"{len(apart)} piece(s) that no line is on went whole to {skeleton.names[rest]}: {pieces}; take their "
                "weights from what they lie on with skin.transfer_weights, or paint them"
            )
    # The shape says which line lies further out, not the skeleton: twist joints stand beside the hand they lead to.
    levels: defaultdict[int, list[_Bend]] = defaultdict(list)
    for bend in bends.values():
        inside = (other for other in bends.values() if not (bend.beyond & ~other.beyond).any())
        levels[sum(bool((other.beyond & ~bend.beyond).any()) for other in inside)].append(bend)
    for _, level in sorted(levels.items()):
        joints, taken = [bend.joint for bend in level], np.stack([bend.share for bend in level], axis=1)
        whole = taken.sum(axis=1, keepdims=True)
        shares *= np.maximum(1 - whole, 0)
        shares[:, joints] += taken / np.maximum(whole, 1)
    joint_rows, weights = skin_kernel.strongest(shares, _INFLUENCES)
    past = {name: int((bend.share > 0.5).sum()) for name, bend in bends.items()}  # noqa: PLR2004
    ahead = {name: _ahead(geometry, skeleton, bend)[0] for name, bend in bends.items()}
    report = {"past": past, "ahead_m": ahead, "apart": apart} | ({"warnings": warnings} if warnings else {})
    return _with_skin(geometry, skeleton, joint_rows, weights), report


@register(id="skin_paint")
def skin_paint(geometry: Geometry, skeleton: Skeleton | None = None, *, rows: Sequence[Mapping[str, Any]]) -> Geometry:
    """Replace rows by stable ID. Use joint names with a skeleton (setting whole["joints"]) or indices without one.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], [])
    >>> skin_paint(g,rows=[{"point":0,"weights":{"1":2}}]).point["skin_weight"].tolist()
    [[1.0]]
    """
    ids = geometry.point["id"]
    joint_index = {name: i for i, name in enumerate(skeleton.names)} if skeleton is not None else None
    old_skin = (geometry.point.get("skin_joint"), geometry.point.get("skin_weight"))
    painted = skin_kernel.paint_weights(
        len(ids), packing.rows_by_id(ids), rows, old_skin=old_skin, joint_index=joint_index
    )
    if painted is None:
        return geometry
    joints, weights, overwritten_all = painted
    if skeleton is None:
        return geometry.replace(point={"skin_joint": joints, "skin_weight": weights})
    _check_joint_palette(geometry, skeleton, partial=not overwritten_all)
    return _with_skin(geometry, skeleton, joints, weights)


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
    has_joint, has_weight = "skin_joint" in geometry.point, "skin_weight" in geometry.point
    skin_kernel.validate_extend_skin(has_joint=has_joint, has_weight=has_weight, names=skeleton.names)
    w = {"joints": skeleton.names}
    if not has_joint:
        return geometry if geometry.whole.get("joints") == skeleton.names else geometry.replace(whole=w)
    joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        skin_kernel.validate_unique_palette(local_names)
        remapped = packing.remap_skin_joints(joints, weights, local_names, skeleton.names, "geometry")
        if local_names == skeleton.names and np.array_equal(remapped, joints):
            return geometry
        return geometry.replace(point={"skin_joint": remapped}, whole=w)
    cleaned = skin_kernel.clean_unpaletted_joints(joints, weights, len(skeleton.names))
    return geometry.replace(whole=w) if cleaned is None else geometry.replace(point={"skin_joint": cleaned}, whole=w)


def _smooth_selection(geometry: Geometry, ids: str | ArrayLike | None, region: str | None) -> NDArray[np.bool_]:
    if ids is not None and region is not None:
        message = "Choose ids or region"
        raise ValueError(message)
    point_ids = geometry.point["id"]
    if ids is not None:
        wanted = packing.parse_uint64_ids(selection.point_ids(geometry, ids), name="ids", allow_empty=True)
        return skin_kernel.select_point_ids(len(point_ids), packing.rows_by_id(point_ids), wanted)
    if region is None:
        return np.ones(len(point_ids), dtype=bool)
    return skin_kernel.select_region_points(
        len(point_ids), geometry.corner["point"], geometry.face["size"], selection.region_face_mask(geometry, region)
    )


@register(id="smooth_weights")
def smooth_weights(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    ids: str | ArrayLike | None = None,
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
    params = skin_kernel.validate_smooth_params(iterations, relax, limit)
    _check_joint_palette(geometry, skeleton, partial=True)
    orig_j, orig_w = skin_kernel.validate_smooth_skin(
        geometry.point.get("skin_joint"), geometry.point.get("skin_weight"), len(skeleton.names)
    )
    selected = _smooth_selection(geometry, ids, region)
    topology = (geometry.corner.get("point"), geometry.face.get("size"))
    smoothed, report = skin_kernel.smooth_skin_weights(orig_j, orig_w, selected, topology, params)
    if smoothed is None:
        return (geometry if "joints" in geometry.whole else geometry.replace(whole={"joints": skeleton.names})), report
    return _with_skin(geometry, skeleton, smoothed[0], smoothed[1]), report


@register(id="skin_compress")
def skin_compress(
    geometry: Geometry, *, limit: int = 4, rest: Skeleton | None = None, **poses: Skeleton
) -> tuple[Geometry, dict[str, Any]]:
    """Rank influences and measure the loss at each supplied pose.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0,0,0]], []).replace(point={"skin_joint":[[0]],"skin_weight":[[1.]]})
    >>> compressed, report = skin_compress(g, limit=1)  # doctest: +SKIP
    """
    result, report = _weighted(geometry, native.skin_compress(_mesh(geometry), limit))
    errors = [
        skin_kernel.pose_error_stats(
            name,
            geometry.point["id"],
            pose_skin(geometry, skeleton, rest=rest).point["position"],
            pose_skin(result, skeleton, rest=rest).point["position"],
        )
        for name, skeleton in poses.items()
    ]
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
        names, arrays["matrices"] = list(skeleton.names), _matrices(skeleton, rest)
    elif matrices and skeleton is None and rest is None:
        names, arrays["matrices"] = skin_kernel.validate_explicit_matrices(matrices)
    else:
        message = "Supply a posed skeleton with optional rest or explicit matrices"
        raise ValueError(message)
    if importance is not None:
        arrays["importance"] = skin_kernel.validate_importance(importance, arrays["id"].shape)
    return Data({"names": names}, arrays)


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
    selection = None
    if region is not None:
        selection = np.unique(geometry.point["id"][packing.triangles(geometry)[_faces(geometry, region)]]).tolist()
    opts = skin_kernel.SkinFitOptions(limit, prior_m, selection, strain)
    settings = skin_kernel.prepare_skin_fit_settings(skeleton.names, joints, opts)
    _check_joint_palette(geometry, skeleton, partial=region is not None)
    frames = [_frame(geometry, skeleton, v, fit=True) for v in samples.values()]
    mesh, report = native.skin_fit(_mesh(geometry), frames, settings)
    return _with_skin(geometry, skeleton, mesh["joints"], mesh["weights"]), report


def _build_bone_fit_submesh(
    geometry: Geometry, skeleton: Skeleton, region: str | None, prior_lock: float
) -> skin_kernel.BoneFitSubmesh:
    partial = region is not None
    reg_tris = None
    if region is not None:
        reg_tris = _faces(geometry, region)
    sub_pts, region_local, sub_tris, lock_w = skin_kernel.extract_submesh(
        packing.triangles(geometry), len(geometry.point["id"]), reg_tris, prior_lock, region
    )
    _check_joint_palette(geometry, skeleton, partial=partial)
    orig_skin = (geometry.point.get("skin_joint"), geometry.point.get("skin_weight"))
    raw_j, raw_w = orig_skin
    local_joints = geometry.whole.get("joints")
    if raw_j is not None and raw_w is not None and local_joints is not None and tuple(local_joints) != skeleton.names:
        j_arr, w_arr = np.asarray(raw_j, dtype=np.uint16), np.asarray(raw_w, dtype=np.float32)
        raw_j = packing.remap_skin_joints(j_arr, w_arr, tuple(local_joints), skeleton.names, "geometry")
    sub_j, sub_w = skin_kernel.prepare_submesh_skin(
        (raw_j, raw_w), len(skeleton.names), sub_pts, region_local, partial=partial
    )
    rest_sub = np.asarray(geometry.point["position"][sub_pts], dtype=np.float64)
    return skin_kernel.BoneFitSubmesh(
        sub_pts, rest_sub, sub_tris, region_local, lock_w, sub_j, sub_w, orig_skin, is_regional=partial
    )


def _build_bone_fit_outputs(
    skeleton: Skeleton,
    spec: skin_kernel.BoneFitSpec,
    samples: Mapping[str, Data],
    frames_mats_full: NDArray[np.float64],
    fit_res: skin_kernel.BoneFitSolved,
) -> tuple[dict[str, Data], dict[str, Any]]:
    patched = skin_kernel.patch_all_frames(
        frames_mats_full, fit_res.solved_mats, fit_res.active_indices, spec.free_indices
    )
    out_samples: dict[str, Data] = {}
    local_transforms: dict[str, dict[str, dict[str, list[float]]]] = {}
    warnings: list[str] = []
    meta = {"names": list(skeleton.names), "fitted_joints": list(spec.joints)}
    for (sample_name, sample), mats_out in zip(samples.items(), patched, strict=True):
        trans, rot = packing.local_rigid_trs(skeleton, mats_out)
        local_transforms[sample_name] = skin_kernel.format_local_transforms(spec.joints, spec.free_indices, trans, rot)
        out_arrays, warn = skin_kernel.build_sample_arrays(sample_name, sample.arrays, mats_out)
        if warn is not None:
            warnings.append(warn)
        out_samples[sample_name] = Data(meta, out_arrays)
    report: dict[str, Any] = {**fit_res.report, "local_transforms": local_transforms}
    if all_warnings := warnings + fit_res.warnings:
        report["warnings"] = all_warnings
    return out_samples, report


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
    """Fit rigid relative transforms for free joints and optional sparse skinning weights.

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
    spec = skin_kernel.prepare_bone_fit_spec(skeleton.names, joints, candidates, list(samples), solver_params)
    submesh = _build_bone_fit_submesh(geometry, skeleton, region, prior_lock)
    frames_mats_full, frames_pos_sub = skin_kernel.stack_frame_arrays(
        [_frame(geometry, skeleton, sample, fit=True) for sample in samples.values()], submesh.sub_pts
    )
    rig_dict = packing.from_skeleton(skeleton)
    solved = skin_kernel.run_bone_fit(rig_dict, submesh, (frames_mats_full, frames_pos_sub), spec)
    updated_geo = (
        _with_skin(geometry, skeleton, solved.out_skin[0], solved.out_skin[1])
        if solved.out_skin is not None
        else (geometry if "joints" in geometry.whole else geometry.replace(whole={"joints": skeleton.names}))
    )
    out_samples, report = _build_bone_fit_outputs(skeleton, spec, samples, frames_mats_full, solved)
    return {"geometry": updated_geo, **out_samples}, report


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
    skin_kernel.validate_corrective_names(geometry.point.keys(), samples.keys(), packing.MORPH)
    _check_joint_palette(geometry, skeleton, partial=True)
    inputs = skin_kernel.CorrectiveInputs(mask, geometry.point["id"].shape, threshold_m, base_morphs)
    base = skin_kernel.prepare_corrective_base_morphs(geometry.point.keys(), samples.keys(), packing.MORPH, inputs)
    mesh = _mesh(geometry)
    raw_deltas: dict[str, NDArray[np.float32]] = {}
    for name, sample in samples.items():
        matrices, positions, _ = _frame(geometry, skeleton, sample, fit=False)
        raw_deltas[name] = native.skin_correctives(mesh, matrices, positions, mask, base[name] or None)
    point, report = skin_kernel.summarize_correctives(raw_deltas, threshold_m, packing.MORPH)
    return geometry.replace(point=point), report


def _positions(g: Geometry, value: Geometry | Data | ArrayLike) -> ArrayLike:
    if not isinstance(value, Geometry | Data):
        return value
    return np.asarray((value.point if isinstance(value, Geometry) else value.arrays)["position"][_order(g, value)])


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
