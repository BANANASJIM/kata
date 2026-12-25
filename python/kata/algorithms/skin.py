"""Skin weights, posed samples and surface errors."""

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native
from kata.kernels import skin as skin_kernel

_MIN_CHAIN_JOINTS = 2
_MAX_ANGLE_DEG = 180.0
_STRUCTURAL_GROUP_ATTRS = ("curve_structure", "curve_group")
_SURFACE_SIDE_REGIONS = frozenset({"inner", "outer"})
_CLUSTER_SUFFIX_RE = re.compile(r"(?:_[LRC])?_\d+$")


def _matrices(skeleton: Skeleton, rest: Skeleton | None) -> NDArray[Any]:
    rest_rig = None if rest is None else packing.from_skeleton(rest)
    return skin_kernel.skin_matrices(packing.from_skeleton(skeleton), rest_rig)


def _region_mask(geometry: Geometry, region: str) -> NDArray[np.bool_]:
    face_mask = geometry.face.get(f"region/{region}")
    if face_mask is None:
        message = f"Unknown face region {region!r}"
        raise ValueError(message)
    return np.asarray(face_mask, dtype=bool)


def _faces(g: Geometry, region: str | None) -> NDArray[Any]:
    faces = packing.triangle_faces(g)
    return np.arange(len(faces)) if region is None else np.flatnonzero(g.face["region/" + region][faces])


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
    ids: Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    isolate_groups: bool = False,
    group_attr: str | None = None,
    group_regions: Sequence[str] | None = None,
    chain_groups: Mapping[str, str | int] | Sequence[str | int] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Bind vertices smoothly across multiple joint chains with capsule-segment Gaussian falloff and root blending.

    Computes shortest point-to-segment distances to every non-leaf bone segment across `chains`, assigns smooth
    Gaussian weights `exp(-(d / falloff_m)^2)` across neighboring chains, smoothly transitions near-root vertices
    into `root_joint` over `root_blend_m`, runs `smooth_iters` passes of polygon 1-ring Laplacian smoothing, clamps
    each vertex to at most `max_influences` (default 4) joints, and renormalizes strictly to `1.0`. Preserves all
    upstream geometry attributes (`id`, polygons, UVs, normals, `shading_normal`, `outline_normal`, morphs, `rest`).

    Optional `ids`, `region`, or `weights` restrict binding to a subset or weighted mask while keeping untouched
    vertices' existing skin weights bit-for-bit. Set `isolate_groups=True` (or supply `group_attr`,
    `group_regions`, or `chain_groups`) to isolate independent structures by integer group columns or ordered
    `region/*` masks so adjacent structures never bleed weights across each other during binding or smoothing.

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


def _smooth_selection(geometry: Geometry, ids: ArrayLike | None, region: str | None) -> NDArray[np.bool_]:
    if ids is not None and region is not None:
        message = "Choose ids or region"
        raise ValueError(message)
    point_ids = geometry.point["id"]
    if ids is not None:
        wanted = packing.parse_uint64_ids(ids, name="ids", allow_empty=True)
        return skin_kernel.select_point_ids(len(point_ids), packing.rows_by_id(point_ids), wanted)
    if region is None:
        return np.ones(len(point_ids), dtype=bool)
    return skin_kernel.select_region_points(
        len(point_ids), geometry.corner["point"], geometry.face["size"], _region_mask(geometry, region)
    )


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
        _region_mask(geometry, region)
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
