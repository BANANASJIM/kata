"""Skeleton construction, binding and posing."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Required, TypedDict

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native
from kata.kernels import skin as skin_kernel
from kata.kernels import spring as spring_kernel

type Settings = Mapping[str, Any]
_MAT_NDIM = 3
_MAT_SIZE = 4
_MIN_CHAIN_JOINTS = 2
_AXES = 3
_ROLL_AXES = ("X", "Y", "Z")
_STRUCTURAL_GROUP_ATTRS = ("curve_structure", "curve_group")


def _columns(skeleton: Skeleton) -> Settings:
    return packing.from_skeleton(skeleton) if skeleton.names else {"names": []}


def _updated(s: Skeleton, rig: Settings) -> Skeleton:
    return Skeleton(s.names, dict(s.joint) | {key: rig[field] for key, field in packing.JOINT_FIELDS.items()})


@query(id="world_matrices")
def world_matrices(skeleton: Skeleton) -> NDArray[np.float32]:
    """Return model matrices in joint order.

    >>> from kata.algorithms.rig import append_chains
    >>> world_matrices(append_chains(chains=[[("a", [0, 0, 0])]])).shape
    (1, 4, 4)
    """
    return native.world_matrices(_columns(skeleton))


@query(id="joint_frames")
def joint_frames(
    skeleton: Skeleton | None = None,
    *,
    joints: Settings | None = None,
    transforms: Settings | None = None,
    targets: Sequence[Settings] | None = None,
) -> dict[str, Any]:
    """Solve transforms and reach targets from a skeleton or explicit joint frames.

    Each frame has a pivot and optional parent and axes. The solution includes model-space
    matrices, positions in metres and the residual distance to each reach target.

    >>> from kata.algorithms.rig import append_chains
    >>> joint_frames(append_chains(chains=[[("a", [0, 0, 0])]]))["joints"]["a"]["pivot"]
    [0.0, 0.0, 0.0]
    """
    if (skeleton is None) == (joints is None):
        message = "Give a skeleton or explicit joints"
        raise ValueError(message)
    return native.joint_frames(
        None if skeleton is None else _columns(skeleton), joints, transforms or {}, targets or ()
    )


@register(id="rig_pose")
def rig_pose(skeleton: Skeleton, *, couplings: Settings, controls: Settings) -> Data:
    """Sample two-axis coupling grids and apply their glide constraints.

    Each control supplies a pair of coordinates. Its coupling defines the bind pair, two
    grids and a chain of joint names, axes and angle triples in degrees, first axis varying
    fastest. The result holds joint turns and any driven morph weights.
    Each driven morph identifies its geometry with `slot`, as expected by `pose_skin`.

    >>> from kata.algorithms.rig import append_chains
    >>> rig_pose(append_chains(chains=[[("a", [0, 0, 0])]]), couplings={}, controls={}).value["name"]
    ''
    """
    raw = native.coupling(_columns(skeleton), couplings, controls)
    if "morphs" in raw:
        raw = {
            **raw,
            "morphs": [
                {"slot": bind["part"], "morph": bind["morph"], "weight": bind["weight"]} for bind in raw["morphs"]
            ],
        }
    return Data(raw)


@register(id="append_chains")
def append_chains(
    skeleton: Skeleton | None = None,
    *,
    parent: str | None = None,
    chains: Sequence[Sequence[tuple[str, Sequence[float]]]],
) -> Skeleton:
    """Append chains of named model-space pivots under a common parent: bones for fingers, hair, a tail or a skirt.

    >>> append_chains(chains=[[("root", [0, 0, 0])]]).names
    ('root',)
    """
    names = () if skeleton is None else skeleton.names
    index = None if parent is None else skin_kernel.joint_index(names, parent)
    return packing.appended_skeleton(
        skeleton, native.append_chains(_columns(skeleton) if skeleton is not None else None, index, chains)
    )


@register(id="attach_joints")
def attach_joints(skeleton: Skeleton, branch: Skeleton, *, joint: str) -> tuple[Skeleton, dict[str, Any]]:
    """Hang the joints another skeleton has below `joint` under the same joint here, as they stand relative to it.

    For a piece made with a small skeleton of its own, such as a head rigged with `head`, `eye.L` and `eye.R`. Bring its
    parts along with `pose_rigid(part, skeleton, joint=joint, rest=branch)`; their weights go by joint name. The report
    lists the joints `added`, and warns of the branch's joints beside `joint`, which are left behind.

    >>> from kata.algorithms.rig import append_chains, world_matrices
    >>> body = append_chains(chains=[[("neck", [0, 1, 0]), ("head", [0, 1.5, 0])]])
    >>> eyes = append_chains(chains=[[("head", [0, 0, 0]), ("eye", [0, 0.1, 0.1])]])
    >>> whole, _ = attach_joints(body, eyes, joint="head")
    >>> whole.names, world_matrices(whole)[-1][:3, 3].round(3).tolist()
    (('neck', 'head', 'eye'), [0.0, 1.600000023841858, 0.10000000149011612])
    """
    here = skin_kernel.joint_index(skeleton.names, joint)
    there = skin_kernel.joint_index(branch.names, joint, label="branch skeleton")
    added: list[int] = []
    fresh = [there]
    while fresh := np.flatnonzero(np.isin(branch.joint["parent"], fresh)).tolist():
        added += fresh
    if taken := [branch.names[row] for row in added if branch.names[row] in skeleton.names]:
        message = f"both skeletons have {taken} below {joint!r}; rename or prune one side first"
        raise ValueError(message)
    placed = {there: here} | {row: len(skeleton.names) + k for k, row in enumerate(added)}
    ours, theirs = (packing.to_skeleton(_columns(item)).joint for item in (skeleton, branch))
    move = world_matrices(branch)[there] @ np.linalg.inv(world_matrices(skeleton)[here])
    columns = {name: column[added] for name, column in theirs.items()}
    columns["parent"] = np.array([placed[row] for row in theirs["parent"][added]])
    columns["follow"] = np.array([placed.get(row, -1) for row in theirs["follow"][added]])
    columns["inverse_bind"] = theirs["inverse_bind"][added] @ move
    names = (*skeleton.names, *(branch.names[row] for row in added))
    whole = Skeleton(names, {name: np.concatenate((ours[name], columns[name])) for name in ours})
    kept = {there, *added}
    above = there
    while (above := int(branch.joint["parent"][above])) >= 0:
        kept.add(above)
    beside = [name for row, name in enumerate(branch.names) if row not in kept and name not in skeleton.names]
    told = [f"{', '.join(beside)} of the branch are not below {joint} and are left behind"] if beside else []
    return whole, {"added": [branch.names[row] for row in added], "warnings": told}


def _validated_edge_graph(n_pts: int, edges: NDArray[np.uint32]) -> tuple[list[list[tuple[int, list[int]]]], list[int]]:
    if edges.ndim != _MIN_CHAIN_JOINTS or edges.shape[1] != _MIN_CHAIN_JOINTS:
        message = f"edge['point'] must have shape (E, 2), got {edges.shape}"
        raise ValueError(message)
    pair_indices: dict[tuple[int, int], list[int]] = {}
    in_deg = [0] * n_pts
    for ei, (u, v) in enumerate(edges.tolist()):
        if u < 0 or v < 0 or u >= n_pts or v >= n_pts:
            message = f"edge {ei} references vertex out of range ({u}, {v}) for {n_pts} points"
            raise ValueError(message)
        if u == v:
            message = f"edge {ei} is a self-loop on vertex {u}"
            raise ValueError(message)
        pair_indices.setdefault((u, v), []).append(ei)
        in_deg[v] += 1
    out_edges: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_pts)]
    for (u, v), idxs in sorted(pair_indices.items()):
        out_edges[u].append((v, idxs))
    return out_edges, in_deg


def _trace_curve_polylines(n_pts: int, edges: NDArray[np.uint32]) -> tuple[list[list[int]], list[list[int]]]:
    out_edges, in_deg = _validated_edge_graph(n_pts, edges)
    roots = [u for u in range(n_pts) if in_deg[u] == 0 and out_edges[u]]
    curve_edge_lists: list[list[int]] = []
    curve_vert_lists: list[list[int]] = []

    def _walk(u: int, e_acc: list[int], v_acc: list[int], stack: set[int]) -> None:
        if u in stack:
            return
        if not out_edges[u]:
            if e_acc:
                curve_edge_lists.append(list(e_acc))
                curve_vert_lists.append(list(v_acc))
            return
        stack.add(u)
        for nxt, idxs in out_edges[u]:
            e_acc.extend(idxs)
            v_acc.append(nxt)
            _walk(nxt, e_acc, v_acc, stack)
            v_acc.pop()
            del e_acc[-len(idxs) :]
        stack.remove(u)

    for root in roots:
        _walk(root, [], [root], set())
    return curve_edge_lists, curve_vert_lists


def _curve_groups_from_attr(
    curves: Geometry,
    edges: NDArray[np.uint32],
    attr_name: str,
) -> tuple[dict[str, list[int]] | None, dict[int, int]]:
    if not isinstance(attr_name, str) or not attr_name:
        message = f"group_attr must be a non-empty string or None, got {attr_name!r}"
        raise ValueError(message)
    n_pts = len(curves.point["position"])
    curve_edges, curve_verts = _trace_curve_polylines(n_pts, edges)
    if attr_name in curves.edge:
        raw = np.asarray(curves.edge[attr_name])
        if raw.ndim != 1 or len(raw) != len(edges) or not np.issubdtype(raw.dtype, np.integer):
            message = f"edge[{attr_name!r}] must be a 1D integer array of length {len(edges)}"
            raise ValueError(message)
        samples = [raw[e_ids] for e_ids in curve_edges]
    elif attr_name in curves.point:
        raw = np.asarray(curves.point[attr_name])
        if raw.ndim != 1 or len(raw) != n_pts or not np.issubdtype(raw.dtype, np.integer):
            message = f"point[{attr_name!r}] must be a 1D integer array of length {n_pts}"
            raise ValueError(message)
        samples = [raw[v_ids] for v_ids in curve_verts]
    else:
        message = f"unknown group_attr {attr_name!r} on curves.edge or curves.point"
        raise ValueError(message)
    grouped: dict[str, list[int]] = {}
    curve_to_group: dict[int, int] = {}
    for ci, vals in enumerate(samples):
        if len(vals) == 0:
            continue
        uniq, counts = np.unique(vals, return_counts=True)
        winner = int(uniq[int(np.argmax(counts))])
        if winner >= 0:
            grouped.setdefault(f"g{winner}", []).append(ci)
            curve_to_group[ci] = winner
    return (grouped or None), curve_to_group


def _explicit_edge_region_cols(curves: Geometry, group_regions: Sequence[str]) -> list[str]:
    cols: list[str] = []
    for name in group_regions:
        if not isinstance(name, str) or not name:
            message = f"group_regions entries must be non-empty strings, got {name!r}"
            raise ValueError(message)
        col = name if name.startswith(selection.REGION_PREFIX) else f"{selection.REGION_PREFIX}{name}"
        if col not in curves.edge:
            message = f"unknown edge region {name!r} in group_regions"
            raise ValueError(message)
        if col not in cols:
            cols.append(col)
    return cols


def _select_edge_region_cols(
    curves: Geometry,
    group_regions: Sequence[str] | None,
    group_prefix: str | None,
) -> list[str]:
    if group_regions is not None:
        return _explicit_edge_region_cols(curves, group_regions)
    cols = [
        name
        for name in sorted(curves.edge)
        if name.startswith(selection.REGION_PREFIX)
        and (group_prefix is None or name.removeprefix(selection.REGION_PREFIX).startswith(group_prefix))
    ]
    if group_prefix is None and cols:
        primary = [c for c in cols if not c.removeprefix(selection.REGION_PREFIX).startswith("bundle_")]
        if primary:
            return primary
    return cols


def _region_spatial_spread(
    region_cols: Sequence[str],
    masks: Mapping[str, NDArray[np.bool_]],
    curve_edges: Sequence[Sequence[int]],
    curve_roots: NDArray[np.float64],
) -> dict[str, float]:
    spread: dict[str, float] = {}
    for col in region_cols:
        mask = masks[col]
        members = [ci for ci, e_ids in enumerate(curve_edges) if bool(mask[e_ids].any())]
        if len(members) <= 1:
            spread[col] = 0.0
        else:
            pts = curve_roots[members]
            centered = pts - pts.mean(axis=0, keepdims=True)
            spread[col] = float(np.mean(np.sum(centered * centered, axis=1)))
    return spread


def _edge_region_groups(
    curves: Geometry,
    edges: NDArray[np.uint32],
    *,
    group_regions: Sequence[str] | None = None,
    group_prefix: str | None = None,
) -> dict[str, list[int]] | None:
    region_cols = _select_edge_region_cols(curves, group_regions, group_prefix)
    if not region_cols or len(edges) == 0:
        return None
    masks = {col: np.asarray(curves.edge[col], dtype=bool) for col in region_cols}
    totals = {col: int(mask.sum()) for col, mask in masks.items()}
    positions = np.asarray(curves.point["position"], dtype=np.float64)
    curve_edges, curve_verts = _trace_curve_polylines(len(positions), edges)
    curve_roots = np.array([positions[v_ids[0]] for v_ids in curve_verts], dtype=np.float64)
    explicit_priority = group_regions is not None
    spread = {} if explicit_priority else _region_spatial_spread(region_cols, masks, curve_edges, curve_roots)
    grouped: dict[str, list[int]] = {}
    for ci, edge_ids in enumerate(curve_edges):
        if explicit_priority:
            best_hits, _, best_col = max(
                ((int(masks[col][edge_ids].sum()), -priority, col) for priority, col in enumerate(region_cols)),
                key=lambda item: (item[0], item[1]),
            )
        else:
            best_hits, _, _, best_col = max(
                ((int(masks[col][edge_ids].sum()), -round(spread[col], 12), -totals[col], col) for col in region_cols),
                key=lambda item: (item[0], item[1], item[2]),
            )
        if best_hits > 0:
            grouped.setdefault(best_col.removeprefix(selection.REGION_PREFIX), []).append(ci)
    return grouped or None


def _validate_cluster_params(
    count: int,
    joints_per_chain: int,
    prefix: str,
    symmetry_axis: str | None,
) -> None:
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        message = f"count must be an integer >= 1, got {count!r}"
        raise ValueError(message)
    if (
        isinstance(joints_per_chain, bool)
        or not isinstance(joints_per_chain, int)
        or joints_per_chain < _MIN_CHAIN_JOINTS
    ):
        message = f"joints_per_chain must be an integer >= 2, got {joints_per_chain!r}"
        raise ValueError(message)
    if not isinstance(prefix, str) or not prefix:
        message = f"prefix must be a non-empty string, got {prefix!r}"
        raise ValueError(message)
    if symmetry_axis is not None and symmetry_axis.lower() not in ("x", "y", "z"):
        message = f"symmetry_axis must be 'x', 'y', 'z', or None, got {symmetry_axis!r}"
        raise ValueError(message)


def _auto_cluster_groups(
    curves: Geometry,
    edges: NDArray[np.uint32],
) -> tuple[dict[str, list[int]] | None, str, dict[int, str | int], bool]:
    for attr_name in _STRUCTURAL_GROUP_ATTRS:
        if attr_name in curves.edge or attr_name in curves.point:
            attr_groups, int_map = _curve_groups_from_attr(curves, edges, attr_name)
            if attr_groups is not None:
                return attr_groups, f"auto:attr:{attr_name}", dict(int_map), True
    reg_groups = _edge_region_groups(curves, edges)
    if reg_groups is not None:
        curve_map: dict[int, str | int] = {ci: gname for gname, idxs in reg_groups.items() for ci in idxs}
        return reg_groups, "auto:regions", curve_map, False
    return None, "none", {}, False


def _resolve_cluster_groups(  # noqa: PLR0913
    curves: Geometry,
    edges: NDArray[np.uint32],
    *,
    groups: Mapping[str, Sequence[int]] | None,
    group_attr: str | None,
    group_regions: Sequence[str] | None,
    group_prefix: str | None,
) -> tuple[dict[str, list[int]] | None, str, dict[int, str | int], bool]:
    if sum(x is not None for x in (groups, group_attr, group_regions, group_prefix)) > 1:
        message = "pass at most one of groups, group_attr, group_regions, or group_prefix"
        raise ValueError(message)
    if group_prefix is not None and (not isinstance(group_prefix, str) or not group_prefix):
        message = f"group_prefix must be a non-empty string or None, got {group_prefix!r}"
        raise ValueError(message)
    if groups is not None:
        if not isinstance(groups, Mapping):
            message = f"groups must be a mapping or None, got {type(groups).__name__}"
            raise TypeError(message)
        parsed = {str(k): [int(i) for i in v] for k, v in groups.items()}
        curve_map: dict[int, str | int] = {ci: gname for gname, idxs in parsed.items() for ci in idxs}
        return parsed, "groups", curve_map, False
    if group_attr is not None:
        attr_groups, int_map = _curve_groups_from_attr(curves, edges, group_attr)
        return attr_groups, f"attr:{group_attr}", dict(int_map), True
    if group_regions is not None or group_prefix is not None:
        reg_groups = _edge_region_groups(curves, edges, group_regions=group_regions, group_prefix=group_prefix)
        source = "regions" if group_regions is not None else f"region_prefix:{group_prefix}"
        curve_map = {ci: gname for gname, idxs in (reg_groups or {}).items() for ci in idxs}
        return reg_groups, source, curve_map, False
    return _auto_cluster_groups(curves, edges)


@register(id="cluster_chains")
def cluster_chains(  # noqa: PLR0913
    curves: Geometry,
    skeleton: Skeleton,
    *,
    parent: str,
    count: int,
    joints_per_chain: int = 5,
    prefix: str = "chain",
    symmetry_axis: Literal["x", "y", "z"] | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
    group_attr: str | None = None,
    group_regions: Sequence[str] | None = None,
    group_prefix: str | None = None,
) -> tuple[Skeleton, dict[str, Any]]:
    """Cluster directed edge polylines into disjoint VRM-1.0-compliant joint chains under `parent`.

    Extracts ordered root-to-tip polylines from `curves.edge["point"]`, resamples each curve to uniform arc
    stations, runs deterministic Ward hierarchical clustering on `(root_azimuth, sampled_curve_L2)` within each
    isolated group/hemisphere bucket, computes each cluster's arc-length-weighted centroid polyline, samples
    `joints_per_chain` active joints plus one terminal leaf joint along the end tangent, and appends strict
    non-overlapping descendant chains under `parent`.

    When `symmetry_axis` is `"x"`, `"y"`, or `"z"`, curves on opposite sides of the symmetry plane are isolated
    and never merged across zero. Curves can be grouped explicitly via `groups` (`{name: [curve_indices]}`),
    `group_attr` (an integer column on `curves.edge` or `curves.point`), `group_regions` (an ordered list of
    `edge["region/*"]` names defining both selection and tie-break priority), or `group_prefix` (matching
    `edge["region/<group_prefix>*"]`). When none is supplied, canonical structural attributes
    (`curve_structure`, `curve_group`) take precedence over `edge["region/*"]` (ignoring secondary `bundle_*`
    role masks whenever primary regions exist), and overlapping regions break equal-hit ties by spatial compactness.

    Returns `(skeleton, report)` where `report` contains `chains` (`{chain_name: [joint_names...]}`),
    `chain_groups` (`{chain_name: group_id_or_name}` ready for `skin.bind_chains(..., chain_groups=...)`),
    `group_source` (which grouping source was selected), `cluster_sizes` (`{chain_name: int}`),
    `leaf_joints` (`[leaf_joint_name, ...]`), and `curve_assignments` (`[chain_name_for_curve_i, ...]`).

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.core.value import Geometry
    >>> skel = append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    >>> pts = [[0.1, 1.0, 0.0], [0.1, 0.7, 0.0], [-0.1, 1.0, 0.0], [-0.1, 0.7, 0.0]]
    >>> curves = Geometry(point={"id": [0, 1, 2, 3], "position": pts}, edge={"point": [[0, 1], [2, 3]]})
    >>> out, report = cluster_chains(curves, skel, parent="root", count=2, joints_per_chain=3, symmetry_axis="x")
    >>> len(report["chains"]), len(report["leaf_joints"]), report["group_source"]
    (2, 2, 'none')
    """
    _validate_cluster_params(count, joints_per_chain, prefix, symmetry_axis)
    skin_kernel.joint_index(skeleton.names, parent)
    if "point" not in curves.edge or len(curves.edge["point"]) == 0:
        message = "curves geometry must contain at least one edge in edge['point']"
        raise ValueError(message)

    edges = np.asarray(curves.edge["point"], dtype=np.uint32)
    resolved_groups, group_source, curve_to_group, is_int_group = _resolve_cluster_groups(
        curves,
        edges,
        groups=groups,
        group_attr=group_attr,
        group_regions=group_regions,
        group_prefix=group_prefix,
    )

    raw_rig, report = native.cluster_chains(
        curves.point["position"],
        edges,
        _columns(skeleton),
        parent,
        count,
        joints_per_chain=joints_per_chain,
        prefix=prefix,
        symmetry_axis=None if symmetry_axis is None else symmetry_axis.lower(),
        groups=resolved_groups,
    )
    chain_groups: dict[str, str | int] = {}
    if resolved_groups is not None:
        first_curve: dict[str, int] = {}
        for ci, cname in enumerate(report["curve_assignments"]):
            first_curve.setdefault(cname, ci)
        fallback_group: str | int = -1 if is_int_group else "ungrouped"
        for cname in report["chains"]:
            first_ci = first_curve.get(cname)
            chain_groups[cname] = fallback_group if first_ci is None else curve_to_group.get(first_ci, fallback_group)
    report["chain_groups"] = chain_groups
    report["group_source"] = group_source
    return packing.appended_skeleton(skeleton, raw_rig), report


def _region_point_indices(geometry: Geometry, region_name: str) -> list[int]:
    face_mask = selection.region_face_mask(geometry, region_name)
    tris = packing.triangles(geometry)
    tri_faces = packing.triangle_faces(geometry)
    sel_tris = tris[face_mask[tri_faces]]
    if len(sel_tris) == 0:
        return []
    return [int(v) for v in np.unique(sel_tris)]


def _subsets_from_mapping(
    geometry: Geometry,
    skeleton: Skeleton,
    mapping: Mapping[str, str | Sequence[int]],
) -> dict[str, list[int]]:
    point_ids = geometry.point["id"]
    subsets: dict[str, list[int]] = {}
    for joint_name, target in mapping.items():
        skin_kernel.joint_index(skeleton.names, joint_name)
        if isinstance(target, str):
            subsets[joint_name] = _region_point_indices(geometry, target)
        else:
            rows, _ = selection.lookup_ids(
                point_ids,
                target,
                name=f"joints[{joint_name!r}]",
                label="point",
                allow_empty=True,
                require_unique=False,
            )
            subsets[joint_name] = [int(r) for r in np.unique(rows)]
    return subsets


def _subsets_from_skin(
    geometry: Geometry,
    skeleton: Skeleton,
    target_names: list[str],
    min_weight: float,
) -> dict[str, list[int]]:
    target_indices = {skeleton.names.index(name): name for name in target_names}
    joints_arr = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights_arr = np.asarray(geometry.point["skin_weight"], dtype=np.float32)
    if "joints" in geometry.whole:
        local_names = tuple(geometry.whole["joints"])
        joints_arr = packing.remap_skin_joints(joints_arr, weights_arr, local_names, skeleton.names, "geometry")
    subsets: dict[str, list[int]] = {name: [] for name in target_names}
    for vi, (row_j, row_w) in enumerate(zip(joints_arr.tolist(), weights_arr.tolist(), strict=True)):
        for ji, w in zip(row_j, row_w, strict=True):
            if w > 0.0 and w >= min_weight and ji in target_indices:
                subsets[target_indices[ji]].append(vi)
    return subsets


def _subsets_from_voronoi(
    geometry: Geometry,
    skeleton: Skeleton,
    target_names: list[str],
) -> dict[str, list[int]]:
    if not target_names or not skeleton.names:
        return {}
    all_pivots = world_matrices(skeleton)[:, :3, 3].astype(np.float64)
    pts = np.asarray(geometry.point["position"], dtype=np.float64)
    dists = np.linalg.norm(pts[:, None, :] - all_pivots[None, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)
    wanted = set(target_names)
    subsets: dict[str, list[int]] = {name: [] for name in target_names}
    for vi, col in enumerate(nearest.tolist()):
        jname = skeleton.names[col]
        if jname in wanted:
            subsets[jname].append(vi)
    return subsets


def _subsets_from_skin_or_voronoi(
    geometry: Geometry,
    skeleton: Skeleton,
    requested: Sequence[str] | None,
    min_weight: float,
) -> dict[str, list[int]]:
    if requested is not None:
        target_names = [str(name) for name in requested]
        for name in target_names:
            skin_kernel.joint_index(skeleton.names, name)
    else:
        target_names = list(skeleton.names)

    if "skin_joint" in geometry.point and "skin_weight" in geometry.point:
        subsets = _subsets_from_skin(geometry, skeleton, target_names, min_weight)
    else:
        subsets = _subsets_from_voronoi(geometry, skeleton, target_names)
    return {name: idxs for name, idxs in subsets.items() if idxs} if requested is None else subsets


def _twist_shares(count: int, weights: Sequence[float] | None) -> NDArray[np.float64]:
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        message = f"count must be an integer >= 1, got {count!r}"
        raise ValueError(message)
    if weights is None:
        return np.arange(1, count + 1) / (count + 1)
    return selection.parse_unit_weights(weights, count)


@register(id="twist_chain")
def twist_chain(  # noqa: PLR0913
    skeleton: Skeleton,
    parent: str,
    child: str,
    *,
    count: int = 2,
    prefix: str | None = None,
    axis: Literal["X", "Y", "Z"] | None = None,
    weights: Sequence[float] | None = None,
    base: Data | Settings | None = None,
) -> dict[str, Skeleton | Data]:
    """Add evenly spaced twist joints from `parent` to its child joint, and the drivers that share out the child's roll.

    The joints are named `{prefix}.01` and on from the parent, with `twist.{parent}` as the default prefix. Each takes
    its share in `weights` of the child's roll about the line between the two pivots and none of its swing. The shares
    default to how far along the line each joint sits: 1/3 and 2/3 for two.
    They are children of `parent` beside `child`, so the hierarchy between the two stays as it was. `axis` names the
    local axis laid along that line; without it, the one that needs the least turning.

    Roll of `parent` itself moves the whole segment and is not shared out. Give the skeleton in its rest pose. Pass
    `base` to add to the drivers of an earlier call, and the drivers to `pose_skeleton` or an export. Skin the
    segment to the new joints afterwards, for example with `extend_joints` and `skin_paint`.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("forearm", [0, 0, 0]), ("hand", [3, 0, 0])]])
    >>> out = twist_chain(s, "forearm", "hand")
    >>> out["skeleton"].names[2:], out["drivers"].value["twist.forearm.01"]["roll"]
    (('twist.forearm.01', 'twist.forearm.02'), 'X')
    """
    shares = _twist_shares(count, weights)
    above, below = (skin_kernel.joint_index(skeleton.names, name) for name in (parent, child))
    if skeleton.joint["parent"][below] != above:
        message = f"{child!r} must be a direct child of {parent!r}"
        raise ValueError(message)
    offset = np.asarray(skeleton.joint["translation"][below], dtype=np.float64)
    length = float(np.linalg.norm(offset))
    if length == 0.0:
        message = f"{parent!r} and {child!r} share a pivot, so there is no line to twist about"
        raise ValueError(message)
    line = offset / length
    if axis is None:
        along = int(np.argmax(np.abs(line)))
    elif axis in _ROLL_AXES:
        along = _ROLL_AXES.index(axis)
    else:
        message = f"axis must be one of {_ROLL_AXES} or None, got {axis!r}"
        raise ValueError(message)
    # Roll about an axis and about its opposite is the same turn, so the nearer end of the axis goes on the line.
    near = np.copysign(np.eye(3)[along], line[along])
    arc = np.append(np.cross(near, line), 1.0 + near @ line)

    names = [f"{prefix or f'twist.{parent}'}.{i:02d}" for i in range(1, count + 1)]
    start, end = world_matrices(skeleton)[[above, below], :3, 3]
    steps = np.arange(1, count + 1)[:, None] / (count + 1)
    grown = append_chains(
        skeleton,
        parent=parent,
        chains=[[(name, at)] for name, at in zip(names, (start + steps * (end - start)).tolist(), strict=True)],
    )
    rotation, bind = grown.joint["rotation"].copy(), grown.joint["inverse_bind"].copy()
    rotation[-count:] = arc / np.linalg.norm(arc)
    turned = Skeleton(grown.names, dict(grown.joint) | {"rotation": rotation})
    bind[-count:] = np.linalg.inv(world_matrices(turned)[-count:])
    drivers = {} if base is None else _unwrap_plain_mapping(base, "base")
    drivers |= {
        name: {"source": child, "weight": float(share), "roll": _ROLL_AXES[along]}
        for name, share in zip(names, shares, strict=True)
    }
    return {
        "skeleton": Skeleton(turned.names, dict(turned.joint) | {"inverse_bind": bind}),
        "drivers": Data(drivers),
    }


@register(id="fit_colliders")
def fit_colliders(  # noqa: PLR0913
    geometry: Geometry,
    skeleton: Skeleton,
    *,
    joints: Sequence[str] | Mapping[str, str | Sequence[int]] | None = None,
    regions: Mapping[str, str] | None = None,
    kind: Literal["auto", "sphere", "capsule"] = "auto",
    margin_m: float = 0.005,
    max_colliders_per_joint: int = 1,
    capsule_aspect: float = 1.35,
    min_weight: float = 0.25,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[Data, dict[str, Any]]:
    """Fit tight VRM-1.0-compatible sphere and capsule colliders in joint-local frames.

    Associates mesh vertices with skeleton joints via explicit `regions` (`{joint: region_name}`), an explicit
    `joints` mapping (`{joint: region_name | [point_ids]}`), a `joints` sequence using skin weights (`>= min_weight`)
    or nearest-joint assignment when unskinned, or `None` to fit every weighted joint. Computes exact local-space
    offsets, tails, and radii relative to each joint's world transform.

    Returns `(Data(spring_bones), report)` where `Data.value` matches the `VRMC_springBone` 1.0 schema consumed
    directly by `kata.export_vrm(..., spring_bones=...)` and `simulate.spring_settle`.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.core.value import Geometry
    >>> s = append_chains(chains=[[("root", [0.0, 1.0, 0.0])]])
    >>> g = Geometry.polygons(
    ...     [[0.05, 1.0, 0.0], [-0.05, 1.0, 0.0], [0.0, 1.05, 0.0], [0.0, 0.95, 0.0]],
    ...     [[0, 1, 2], [0, 2, 3]],
    ... )
    >>> cols, report = fit_colliders(g, s, joints=["root"], kind="sphere", margin_m=0.005)
    >>> report["sphere_count"], "root_col" in cols.value["colliders"]
    (1, True)
    """
    if kind not in ("sphere", "capsule", "auto"):
        message = f"kind must be 'sphere', 'capsule', or 'auto'; got {kind!r}"
        raise ValueError(message)
    if (
        isinstance(max_colliders_per_joint, bool)
        or not isinstance(max_colliders_per_joint, int)
        or max_colliders_per_joint < 1
    ):
        message = f"max_colliders_per_joint must be an integer >= 1, got {max_colliders_per_joint!r}"
        raise ValueError(message)
    if not np.isfinite(min_weight) or not (0.0 <= float(min_weight) <= 1.0):
        message = f"min_weight must be in [0, 1], got {min_weight!r}"
        raise ValueError(message)

    joint_subsets: dict[str, list[int]]
    if regions is not None:
        if isinstance(joints, Mapping):
            message = "pass either a joints mapping or regions, not both"
            raise ValueError(message)
        joint_subsets = _subsets_from_mapping(geometry, skeleton, regions)
        if joints is not None:
            extra_names = [name for name in joints if name not in joint_subsets]
            if extra_names:
                joint_subsets |= _subsets_from_skin_or_voronoi(geometry, skeleton, extra_names, float(min_weight))
    elif isinstance(joints, Mapping):
        joint_subsets = _subsets_from_mapping(geometry, skeleton, joints)
    else:
        joint_subsets = _subsets_from_skin_or_voronoi(geometry, skeleton, joints, float(min_weight))

    parsed_groups = None if groups is None else {str(k): [str(j) for j in v] for k, v in groups.items()}
    sb_dict, report = native.fit_colliders(
        geometry.point["position"],
        _columns(skeleton),
        joint_subsets,
        kind=kind,
        margin_m=float(margin_m),
        max_colliders_per_joint=int(max_colliders_per_joint),
        capsule_aspect=float(capsule_aspect),
        groups=parsed_groups,
    )
    return Data(sb_dict), report


def _unwrap_plain_mapping(raw: Data | Mapping[str, Any], label: str) -> dict[str, Any]:
    if isinstance(raw, Data):
        if not isinstance(raw.value, Mapping):
            message = f"{label} Data must wrap a mapping, got {type(raw.value).__name__}"
            raise TypeError(message)
        return dict(raw.to_plain())
    if isinstance(raw, Mapping):
        return dict(raw)
    message = f"{label} must be a Data or mapping, got {type(raw).__name__}"
    raise TypeError(message)


def _validate_spring_bones_against_skeleton(skeleton: Skeleton, sb: Mapping[str, Any]) -> None:
    for col_name, col in sb.get("colliders", {}).items():
        if isinstance(col, Mapping) and "joint" in col:
            skin_kernel.joint_index(skeleton.names, str(col["joint"]), label=f"collider {col_name!r}")
    for idx, spring in enumerate(sb.get("springs", ())):
        joints = spring.get("joints", ())
        if len(joints) < _MIN_CHAIN_JOINTS:
            message = f"spring[{idx}] must contain at least {_MIN_CHAIN_JOINTS} joints; got {len(joints)}"
            raise ValueError(message)
        for entry in joints:
            skin_kernel.joint_index(skeleton.names, str(entry["joint"]), label=f"spring[{idx}]")
        center = spring.get("center")
        if center is not None:
            skin_kernel.joint_index(skeleton.names, str(center), label=f"spring[{idx}].center")


@register(id="spring_bones")
def spring_bones(  # noqa: PLR0913
    skeleton: Skeleton | None = None,
    *,
    chains: Mapping[str, Sequence[str]] | Sequence[Sequence[str]] | None = None,
    colliders: Data | Mapping[str, Any] | None = None,
    base: Data | Mapping[str, Any] | None = None,
    collider_groups: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    stiffness_force: float | Sequence[float] = 1.0,
    drag_force: float | Sequence[float] = 0.4,
    gravity_power: float | Sequence[float] = 0.5,
    gravity_dir: Sequence[float] = (0.0, -1.0, 0.0),
    hit_radius: float | Sequence[float] = 0.02,
    center: str | None = None,
) -> tuple[Data, dict[str, Any]]:
    """Build or merge a `VRMC_springBone` 1.0 `Data` value from chains and optional colliders.

    With it hair, skirts, ears and other soft parts sway, bounce and jiggle in a game engine.
    Shares the exact `(root, tip)` linear ramp / per-joint profile interpolation (`stiffness_force`, `drag_force`,
    `gravity_power`, `hit_radius`) and `center` reference-frame normalization with `simulate.spring_settle`, so
    preview and VRM/GLB export use one consistent spring-bone definition. Pass `base` to append additional spring
    chains or colliders onto an existing `spring_bones` `Data`. When `skeleton` is provided, every referenced
    joint name is validated against `skeleton.names`.

    >>> from kata.algorithms.rig import append_chains, spring_bones
    >>> s = append_chains(chains=[[("root", [0, 1, 0]), ("c0", [0, 0.9, 0]), ("c1", [0, 0.7, 0])]])
    >>> sb, rep = spring_bones(s, chains={"strand": ["c0", "c1"]}, stiffness_force=(1.2, 0.4), center="root")
    >>> rep["springs"], [j["stiffness"] for j in sb.value["springs"][0]["joints"]]
    (1, [1.2, 0.4])
    """
    if chains is None and colliders is None and base is None:
        message = "provide at least one of chains, colliders, or base"
        raise ValueError(message)
    if chains is None and center is not None:
        message = "center can only be set when building springs from chains"
        raise ValueError(message)
    sb = spring_kernel.merge_spring_bones(
        chains=chains,
        base_spring_bones=None if base is None else _unwrap_plain_mapping(base, "base"),
        colliders=None if colliders is None else _unwrap_plain_mapping(colliders, "colliders"),
        collider_groups=collider_groups,
        stiffness_force=stiffness_force,
        drag_force=drag_force,
        gravity_power=gravity_power,
        gravity_dir=gravity_dir,
        hit_radius=hit_radius,
        center=center,
    )
    if skeleton is not None:
        _validate_spring_bones_against_skeleton(skeleton, sb)
    report = {
        "springs": len(sb["springs"]),
        "spring_joints": sum(len(s.get("joints", ())) for s in sb["springs"]),
        "colliders": len(sb["colliders"]),
        "collider_groups": sorted(sb["collider_groups"]),
    }
    return Data(sb), report


def _anchor(spec: Settings, refs: Mapping[str, Geometry], pivots: Settings) -> NDArray[np.float64]:
    if "point" in spec:
        return np.asarray(spec["point"], float)
    if "joint" in spec:
        return np.asarray(pivots[spec["joint"]], float)
    if "mix" in spec:
        points, weights = zip(*spec["mix"], strict=True)
        if not np.isclose(sum(weights), 1):
            message = "Anchor weights must sum to one"
            raise ValueError(message)
        return np.asarray(weights, float) @ np.stack([_anchor(point, refs, pivots) for point in points])
    if "center" in spec or "region" in spec:
        ref, region = spec["region"] if "region" in spec else (spec["center"], None)
        g = refs[ref]
        triangles = packing.triangles(g)
        if region is not None:
            triangles = triangles[selection.region_triangles(g, region)]
        if not len(triangles):
            message = "An anchor center needs faces"
            raise ValueError(message)
        return np.asarray(g.point["position"][np.unique(triangles)], float).mean(axis=0)
    ref, key = spec["landmark"]
    g = refs[ref]
    (anchor,) = packing.anchor_rows(g, [g.whole["landmarks"][key]])
    corners = np.asarray(g.point["position"][packing.triangles(g)[anchor["face"]]], float)
    return np.asarray(anchor["barycentric"], float) @ corners


@register(id="rig_refit")
def rig_refit(skeleton: Skeleton, *, anchors: Settings, **refs: Geometry) -> Skeleton:
    """Resolve points, joint pivots, centers, regions, landmarks and weighted mixtures before moving any pivot.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0])]])
    >>> rig_refit(s, anchors={"a": {"point": [1, 0, 0]}}).joint["translation"].tolist()
    [[1.0, 0.0, 0.0]]
    """
    rest = world_matrices(skeleton)[:, :3, 3]
    pivots = dict(zip(skeleton.names, rest, strict=True))
    shifts = np.zeros_like(rest)
    for name, spec in anchors.items():
        i = skin_kernel.joint_index(skeleton.names, name)
        shifts[i] = _anchor(spec, refs, pivots) - rest[i]
    return _updated(skeleton, native.refit(_columns(skeleton), shifts))


@register(id="prune_joints")
def prune_joints(skeleton: Skeleton, *, keep: Sequence[str]) -> Skeleton:
    """Keep named joints in hierarchy order while preserving model-space frames.

    >>> from kata.algorithms.rig import append_chains
    >>> prune_joints(append_chains(chains=[[("a", [0, 0, 0])]]), keep=[]).names
    ()
    """
    out = packing.to_skeleton(native.prune(_columns(skeleton), keep))
    rows = [skeleton.names.index(name) for name in out.names]
    joint = dict(out.joint)
    if "inherit_scale" in skeleton.joint:
        joint["inherit_scale"] = skeleton.joint["inherit_scale"][rows]
    if "follow" in skeleton.joint:
        indices = {old: new for new, old in enumerate(rows)}
        joint["follow"] = [indices.get(i, -1) for i in skeleton.joint["follow"][rows]]
    return Skeleton(out.names, joint)


@register(id="rename_joints")
def rename_joints(skeleton: Skeleton, *, names: Mapping[str, str]) -> Skeleton:
    """Rename joints without changing the rows.

    >>> from kata.algorithms.rig import append_chains
    >>> rename_joints(append_chains(chains=[[("a", [0, 0, 0])]]), names={"a": "b"}).names
    ('b',)
    """
    renamed = tuple(names.get(n, n) for n in skeleton.names)
    if names.keys() - set(skeleton.names) or len(set(renamed)) != len(renamed):
        message = "Unknown joint or duplicate joint name"
        raise ValueError(message)
    return Skeleton(renamed, skeleton.joint)


@register(id="retarget")
def retarget(
    geometry: Geometry, source: Skeleton, target: Skeleton, *, joints: Mapping[str, str] | None = None
) -> Geometry:
    """Merge weights onto the nearest mapped ancestor and replace the skin palette.

    Omit joints to match names. An explicit mapping lists all retained source joints
    and their target names. A weighted joint needs a match or a mapped ancestor.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> g = g.replace(point={"skin_joint": [[0]] * 3, "skin_weight": [[1.0]] * 3}, whole={"joints": ["a"]})
    >>> retarget(g, s, s).whole["joints"]
    ('a',)
    """
    skin = native.retarget(
        geometry.point,
        _columns(source),
        _columns(target),
        geometry.whole["joints"],
        joints,
    )
    return geometry.replace(point=skin, whole={"joints": target.names})


class Turn(TypedDict):
    """A turn about an axis through the joint, in model axes and degrees, on top of what its parents do."""

    axis: Sequence[float]
    degrees: float


type Rotation = Turn | Sequence[float]


class Move(TypedDict, total=False):
    """What `transforms` does to a joint: `move` in metres and `rotation`, a `Turn`, XYZ degrees or a quaternion."""

    move: Sequence[float]
    rotation: Rotation
    local: bool
    near: Turn


class Reach(TypedDict, total=False):
    """A chain of two bones that puts its `end` joint `at` a place, its `middle` joint bent toward `pole`."""

    middle: Required[str]
    end: Required[str]
    at: Required[Sequence[float]]
    pole: Required[Sequence[float]]
    normal: Sequence[float]
    orient: Rotation


def _check_turns(skeleton: Skeleton, turns: Mapping[str, Any], drivers: Mapping[str, Any]) -> None:
    for name, turn in turns.items():
        if name not in skeleton.names:
            hint = selection.did_you_mean(name, skeleton.names)
            message = f"turns: no joint {name!r} in the skeleton{hint}; it has {list(skeleton.names)}"
            raise ValueError(message)
        if name in drivers:
            message = f"turns: {name!r} is moved by its driver; turn {drivers[name]['source']!r}, which it follows"
            raise ValueError(message)
        fit = isinstance(turn, Mapping) and turn.keys() == {"axis", "degrees"} and np.shape(turn["axis"]) == (_AXES,)
        if not fit or not np.any(turn["axis"]) or not np.isfinite([*turn["axis"], turn["degrees"]]).all():
            message = f'turns[{name!r}] is {{"axis": [x, y, z], "degrees": 30}}, an axis in the model, got {turn!r}'
            raise ValueError(message)


def _pose_from_sample(skeleton: Skeleton, sample: Data, *, bake: bool) -> Skeleton:
    if not isinstance(sample.value, Mapping) or "names" not in sample.value or "matrices" not in sample.arrays:
        message = "sample must supply value['names'] and arrays['matrices']"
        raise ValueError(message)
    sample_names = list(sample.value["names"])
    try:
        order = [sample_names.index(name) for name in skeleton.names]
    except ValueError as err:
        message = f"sample is missing a skeleton joint: {err}"
        raise ValueError(message) from err
    raw_matrices = np.asarray(sample.arrays["matrices"])
    if raw_matrices.ndim != _MAT_NDIM or raw_matrices.shape != (len(sample_names), _MAT_SIZE, _MAT_SIZE):
        message = f"sample matrices must have shape ({len(sample_names)}, 4, 4); got {raw_matrices.shape}"
        raise ValueError(message)
    matrices = raw_matrices[order]
    translations, rotations = packing.local_rigid_trs(skeleton, matrices)
    joint = dict(skeleton.joint) | {"translation": translations, "rotation": rotations}
    posed = Skeleton(skeleton.names, joint)
    if bake and skeleton.names:
        return _updated(posed, native.pose_skeleton(_columns(posed), {}, None, None, {}, bake=True))
    return posed


@register(id="pose_skeleton")
def pose_skeleton(  # noqa: PLR0913
    skeleton: Skeleton,
    *,
    pose: Data | None = None,
    sample: Data | None = None,
    turns: Mapping[str, Turn] | None = None,
    transforms: Mapping[str, Move] | None = None,
    targets: Sequence[Reach] | None = None,
    drivers: Data | Settings | None = None,
    bake: bool = False,
) -> Skeleton:
    """Pose a skeleton: turn joints by name, reach for places, or take a pose from `rig_pose` or a fitted sample.

        bent = pose_skeleton(s, turns={"finger.L.index.02": {"axis": [1, 0, 0], "degrees": 60}}, drivers=drivers)

    `turns` gives each joint an `axis` in the model at rest and `degrees`, right-handed about it. A parent takes its
    children along, so the turn of a child is on top. For the other side, turn one and `mesh.mirror` the result.
    `transforms` moves and rotates joints, and `targets` puts the end of an arm or leg at a place; the two go together.
    `drivers`, from `twist_chain`, apply afterwards. Scale is unsupported. A `sample` reconstructs local rigid joint
    transforms from relative skinning matrices, preserving rest scale. `bake` makes the pose the new rest.
    See also: `skin.pose_skin`, which moves the parts, `pose_rigid`.

    >>> from kata.algorithms.rig import append_chains, world_matrices
    >>> s = append_chains(chains=[[("arm", [0, 0, 0]), ("hand", [1, 0, 0])]])
    >>> up = pose_skeleton(s, turns={"arm": {"axis": [0, 0, 1], "degrees": 90}})
    >>> float(world_matrices(up)[1, 1, 3].round(3))
    1.0
    """
    sources = (pose is not None, sample is not None, turns is not None, transforms is not None or targets is not None)
    if sum(sources) > 1:
        message = "Choose one of pose, sample, turns or transforms and targets"
        raise ValueError(message)
    driven = {} if drivers is None else _unwrap_plain_mapping(drivers, "drivers")
    if sample is not None:
        if driven:
            message = "pose_skeleton does not support drivers with sample"
            raise ValueError(message)
        return _pose_from_sample(skeleton, sample, bake=bake)
    if transforms and any("scale" in transform for transform in transforms.values()):
        message = "pose_skeleton does not support scale transforms"
        raise ValueError(message)
    resolved = pose.value.get("joints", {}) if pose is not None else turns or {}
    _check_turns(skeleton, resolved, driven)
    return _updated(
        skeleton,
        native.pose_skeleton(_columns(skeleton), resolved, transforms, targets, driven, bake=bake),
    )


def _transform_tangents(
    raw: NDArray[Any],
    linear: NDArray[Any],
    det_linear: float,
) -> NDArray[np.float32]:
    tangents = np.asarray(raw, dtype=np.float64)
    xyz = tangents[:, :3] @ linear.T
    lengths = np.linalg.norm(xyz, axis=1, keepdims=True)
    unit_xyz = np.divide(xyz, lengths, out=np.zeros_like(xyz), where=lengths > 0)
    if tangents.shape[1] == _MAT_SIZE:
        handed = -tangents[:, 3:4] if det_linear < 0.0 else tangents[:, 3:4]
        return np.concatenate([unit_xyz, handed], axis=1).astype(np.float32)
    return np.asarray(unit_xyz, dtype=np.float32)


@register(id="pose_rigid", live=("skeleton",), parallel=True)
def pose_rigid(geometry: Geometry, skeleton: Skeleton, *, joint: str, rest: Skeleton | None = None) -> Geometry:
    """Move a rigid geometry from a rest frame or the joint's bind frame.

    >>> from kata.algorithms.rig import append_chains
    >>> s = append_chains(chains=[[("a", [0, 0, 0])]])
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> pose_rigid(g, s, joint="a").point["position"].shape
    (3, 3)
    """
    i = skin_kernel.joint_index(skeleton.names, joint)
    inverse = (
        skeleton.joint["inverse_bind"][i]
        if rest is None
        else np.linalg.inv(world_matrices(rest)[skin_kernel.joint_index(rest.names, joint, label="rest skeleton")])
    )
    m = world_matrices(skeleton)[i] @ inverse
    linear = m[:3, :3]
    point = {key: offset @ linear.T for key, offset in geometry.point.items() if packing.is_step(key)}
    point["position"] = geometry.point["position"] @ linear.T + m[:3, 3]
    corner: dict[str, Any] = {}
    if (
        "normal" in geometry.corner
        or "shading_normal" in geometry.corner
        or "normal" in geometry.point
        or "outline_normal" in geometry.point
        or "curve_normal" in geometry.point
    ):
        normal_matrix = np.linalg.inv(linear.astype(np.float64)).T
        for columns, updates, key in (
            (geometry.corner, corner, "normal"),
            (geometry.corner, corner, "shading_normal"),
            (geometry.point, point, "normal"),
            (geometry.point, point, "outline_normal"),
            (geometry.point, point, "curve_normal"),
        ):
            if key in columns:
                rows = columns[key].astype(np.float64) @ normal_matrix.T
                lengths = np.linalg.norm(rows, axis=1, keepdims=True)
                updates[key] = np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 0).astype(np.float32)
    det_linear = float(np.linalg.det(linear))
    if "tangent" in geometry.corner:
        corner["tangent"] = _transform_tangents(geometry.corner["tangent"], linear, det_linear)
    if "tangent" in geometry.point:
        point["tangent"] = _transform_tangents(geometry.point["tangent"], linear, det_linear)
    if det_linear < 0.0 and "curve_twist" in geometry.point:
        point["curve_twist"] = -geometry.point["curve_twist"]
    whole: dict[str, Any] = {}
    if det_linear < 0.0 and "point" in geometry.corner and "size" in geometry.face and len(geometry.face["size"]) > 0:
        corner, whole = packing.flip_winding(geometry, corner)
    return geometry.replace(point=point, corner=corner, whole=whole)
