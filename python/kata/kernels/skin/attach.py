"""Pure-array skeleton attachment, rigid/similarity transform, overlap merging, sibling matching, and driver merging."""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.geometry import closest_rotation, rotation_quaternion
from kata.kernels.skin.weights import joint_index

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_OVERLAP_MODES = frozenset({"refuse", "merge", "replace"})
_MAT4_DIM = 4
_DET_EPS = 1e-12
_SCALE_EPS = 1e-12
_FRAME_TOL = 1e-5


@dataclass(frozen=True, slots=True)
class SkeletonArrays:
    """Plain joint names, column arrays, and world matrices of a skeleton."""

    names: tuple[str, ...]
    joint: Mapping[str, NDArray[Any]]
    worlds: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class AttachOptions:
    """Options controlling skeleton attachment."""

    joint: str | None = None
    overlap: str = "refuse"
    transform: Any | None = None
    include_siblings: Sequence[str] = ()


def parse_transform(raw: Any) -> NDArray[np.float64]:
    """Validate a rigid or positive similarity/affine 4x4 transform matrix."""
    mat = np.asarray(raw, dtype=np.float64)
    if mat.shape != (_MAT4_DIM, _MAT4_DIM) or not bool(np.isfinite(mat).all()):
        message = f"transform must be a finite (4, 4) matrix, got shape {mat.shape}"
        raise ValueError(message)
    if not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=_FRAME_TOL):
        message = f"transform bottom row must be [0, 0, 0, 1], got {mat[3].tolist()}"
        raise ValueError(message)
    det = float(np.linalg.det(mat[:3, :3]))
    if det <= _DET_EPS:
        message = f"transform upper-left 3x3 must have positive determinant, got {det:.6g}"
        raise ValueError(message)
    return mat


def _transform_world(
    mat: NDArray[np.float64],
    rot_m: NDArray[np.float64],
    world: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Transform a joint world frame by rigid/similarity `mat`, scaling pivots while keeping joint scales clean."""
    out = np.eye(_MAT4_DIM, dtype=np.float64)
    out[:3, :3] = rot_m @ world[:3, :3]
    out[:3, 3] = mat[:3, :3] @ world[:3, 3] + mat[:3, 3]
    return out


def _decompose_local_trs(
    local: NDArray[np.float64],
    ref_rot: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Decompose a local affine 4x4 matrix into `(translation, quaternion_xyzw, scale)`."""
    trans = local[:3, 3].astype(np.float32)
    linear = local[:3, :3]
    scales = np.linalg.norm(linear, axis=0)
    if np.any(scales <= _SCALE_EPS):
        message = "cannot attach a joint with singular local scale"
        raise ValueError(message)
    if np.linalg.det(linear) < 0:
        scales[0] *= -1
    axes = linear / scales[None, :]
    rot = closest_rotation(axes)
    if not np.allclose(axes, rot, atol=_FRAME_TOL, rtol=0):
        message = "joint attachment requires local shear. Remove non-uniform parent scale or realign the branch"
        raise ValueError(message)
    quat = rotation_quaternion(rot)
    if float(np.dot(quat, ref_rot)) < 0.0:
        quat = -quat
    return trans, quat.astype(np.float32), scales.astype(np.float32)


def _bfs_descendants(parents: NDArray[Any], roots: Sequence[int]) -> list[int]:
    collected: list[int] = []
    frontier = list(roots)
    while frontier := np.flatnonzero(np.isin(parents, frontier)).tolist():
        collected.extend(int(r) for r in frontier)
    return collected


def _normalize_sibling_patterns(raw: Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        return [raw]
    return [str(pat) for pat in raw]


def _topological_sort_columns(
    names: list[str],
    columns: dict[str, NDArray[Any]],
) -> tuple[tuple[str, ...], dict[str, NDArray[Any]]]:
    """Ensure `parent[i] < i` for every joint, preserving order when already topological."""
    parents = columns["parent"].tolist()
    if all(p < i for i, p in enumerate(parents)):
        return tuple(names), columns
    n = len(names)
    children: list[list[int]] = [[] for _ in range(n)]
    roots: list[int] = []
    for idx, p in enumerate(parents):
        if p < 0:
            roots.append(idx)
        else:
            children[p].append(idx)
    order: list[int] = []
    stack = list(reversed(roots))
    while stack:
        cur = stack.pop()
        order.append(cur)
        stack.extend(reversed(children[cur]))
    if len(order) != n:
        message = "attached skeleton contains a parent cycle"
        raise ValueError(message)
    remap = {old: new for new, old in enumerate(order)}
    out = {key: col[order].copy() for key, col in columns.items()}
    out["parent"] = np.array([remap[int(p)] if int(p) >= 0 else -1 for p in out["parent"]], dtype=np.int32)
    out["follow"] = np.array([remap[int(f)] if int(f) >= 0 else -1 for f in out["follow"]], dtype=np.int32)
    return tuple(names[i] for i in order), out


def _validate_overlap(overlap: str) -> None:
    if overlap not in _OVERLAP_MODES:
        message = f"overlap must be one of {sorted(_OVERLAP_MODES)}, got {overlap!r}"
        raise ValueError(message)


def merge_drivers(
    whole_names: tuple[str, ...],
    drivers: Mapping[str, Any],
    branch_drivers: Mapping[str, Any],
    overlap: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Combine drivers by joint name, reporting branch entries the assembled skeleton cannot use."""
    _validate_overlap(overlap)
    merged = dict(drivers)
    warnings: list[str] = []
    valid_names = set(whole_names)
    added: list[str] = []
    for drv_name, spec in branch_drivers.items():
        if drv_name not in valid_names:
            warnings.append(f"branch driver for {drv_name!r} skipped because joint {drv_name!r} was not attached")
            continue
        if isinstance(spec, Mapping) and isinstance(spec.get("source"), str) and spec["source"] not in valid_names:
            warnings.append(
                f"branch driver for {drv_name!r} skipped because source joint {spec['source']!r} is not in skeleton"
            )
            continue
        entry = dict(spec) if isinstance(spec, Mapping) else spec
        if drv_name in merged:
            if overlap == "refuse":
                message = f"driver for joint {drv_name!r} already exists in drivers; pass overlap='merge' or 'replace'"
                raise ValueError(message)
            if overlap == "merge":
                if merged[drv_name] != entry:
                    warnings.append(f"kept existing driver for {drv_name!r} (differed from branch_drivers)")
                continue
        merged[drv_name] = entry
        added.append(drv_name)
    return merged, {"drivers_added": added, "warnings": warnings}


def _attach_disjoint_roots(
    skel: SkeletonArrays,
    branch: SkeletonArrays,
    mat: NDArray[np.float64] | None,
) -> tuple[tuple[str, ...], dict[str, NDArray[Any]], dict[str, Any]]:
    if dups := [name for name in branch.names if name in skel.names]:
        message = f"both skeletons have duplicate joint(s) {dups}; pass joint=... or rename one side first"
        raise ValueError(message)
    n_s, n_b = len(skel.names), len(branch.names)
    rot_m = None if mat is None else closest_rotation(mat[:3, :3])
    b_cols = {k: np.asarray(v).copy() for k, v in branch.joint.items()}
    if n_b > 0:
        b_cols["parent"] = np.where(b_cols["parent"] >= 0, b_cols["parent"] + n_s, -1).astype(np.int32)
        b_cols["follow"] = np.where(b_cols["follow"] >= 0, b_cols["follow"] + n_s, -1).astype(np.int32)
        if mat is not None and rot_m is not None:
            new_worlds = np.stack([_transform_world(mat, rot_m, branch.worlds[r]) for r in range(n_b)], axis=0)
            for r in range(n_b):
                p_b = int(branch.joint["parent"][r])
                local = new_worlds[r] if p_b < 0 else np.linalg.solve(new_worlds[p_b], new_worlds[r])
                t, q, sc = _decompose_local_trs(local, np.asarray(branch.joint["rotation"][r], dtype=np.float64))
                b_cols["translation"][r] = t
                b_cols["rotation"][r] = q
                b_cols["scale"][r] = sc

    if n_s == 0:
        whole_names: tuple[str, ...] = branch.names
        whole_cols = b_cols
    elif n_b == 0:
        whole_names = skel.names
        whole_cols = {k: np.asarray(v).copy() for k, v in skel.joint.items()}
    else:
        whole_names = (*skel.names, *branch.names)
        whole_cols = {k: np.concatenate([skel.joint[k], b_cols[k]], axis=0) for k in skel.joint}

    return whole_names, whole_cols, {"added": list(branch.names), "warnings": []}


@dataclass(frozen=True, slots=True)
class _AnchoredPlan:
    here: int
    there: int
    candidates: list[int]
    sib_set: set[int]
    parent_override: dict[int, int]
    placed: dict[int, int]
    added_rows: list[int]
    merged_rows: list[int]
    replaced_rows: list[int]


def _sibling_roots(branch: SkeletonArrays, anchor: int, patterns: Sequence[str], warnings: list[str]) -> list[int]:
    if not patterns:
        return []
    parents = branch.joint["parent"]
    siblings = [r for r in range(len(branch.names)) if r != anchor and parents[r] == parents[anchor]]
    matched: set[int] = set()
    for pattern in patterns:
        hits = [r for r in siblings if fnmatch.fnmatchcase(branch.names[r], pattern)]
        if not hits:
            warnings.append(f"include_siblings pattern {pattern!r} matched no sibling of {branch.names[anchor]!r}")
        matched.update(hits)
    return [r for r in siblings if r in matched]


def _plan_anchored(
    skel: SkeletonArrays,
    branch: SkeletonArrays,
    joint: str,
    overlap: str,
    patterns: Sequence[str],
) -> tuple[_AnchoredPlan, list[str]]:
    here = joint_index(skel.names, joint)
    there = joint_index(branch.names, joint, label="branch skeleton")
    warnings: list[str] = []
    b_parents = branch.joint["parent"]
    descendants = _bfs_descendants(b_parents, [there])

    b_parent = int(b_parents[there])
    s_parent = int(skel.joint["parent"][here])
    sibling_roots = _sibling_roots(branch, there, patterns, warnings)
    parent_override = dict.fromkeys(sibling_roots, s_parent)
    sibling_rows = [*sibling_roots, *_bfs_descendants(b_parents, sibling_roots)] if sibling_roots else []
    candidates = [*descendants, *sibling_rows]
    skel_index = {name: i for i, name in enumerate(skel.names)}
    overlapping = [r for r in candidates if branch.names[r] in skel_index]
    if overlapping and overlap == "refuse":
        taken = [branch.names[r] for r in overlapping]
        message = (
            f"both skeletons have {taken} below {joint!r}; "
            "rename or prune one side first, or pass overlap='merge' or 'replace'"
        )
        raise ValueError(message)

    placed: dict[int, int] = {there: here}
    if b_parent >= 0 and s_parent >= 0 and branch.names[b_parent] == skel.names[s_parent]:
        placed[b_parent] = s_parent

    added_rows: list[int] = []
    merged_rows: list[int] = []
    replaced_rows: list[int] = []
    for r in candidates:
        name = branch.names[r]
        if name not in skel_index:
            placed[r] = len(skel.names) + len(added_rows)
            added_rows.append(r)
        else:
            placed[r] = skel_index[name]
            (merged_rows if overlap == "merge" else replaced_rows).append(r)

    return (
        _AnchoredPlan(
            here, there, candidates, set(sibling_rows), parent_override, placed, added_rows, merged_rows, replaced_rows
        ),
        warnings,
    )


def _nearest_fixed_ancestor(
    row: int,
    branch_parents: NDArray[Any],
    there: int,
    fixed_branch_rows: set[int],
) -> int:
    cur = int(branch_parents[row])
    while cur >= 0 and cur not in fixed_branch_rows:
        cur = int(branch_parents[cur])
    return cur if cur >= 0 else there


def _target_world_for_row(
    row: int,
    skel: SkeletonArrays,
    branch: SkeletonArrays,
    plan: _AnchoredPlan,
    mat_pair: tuple[NDArray[np.float64] | None, NDArray[np.float64] | None],
) -> NDArray[np.float64]:
    mat, rot_m = mat_pair
    if mat is not None and rot_m is not None:
        return _transform_world(mat, rot_m, branch.worlds[row])
    if row in plan.sib_set:
        b_parent = int(branch.joint["parent"][plan.there])
        s_parent = int(skel.joint["parent"][plan.here])
        if b_parent >= 0 and s_parent >= 0 and branch.names[b_parent] == skel.names[s_parent]:
            return np.asarray(skel.worlds[s_parent] @ np.linalg.inv(branch.worlds[b_parent]) @ branch.worlds[row])
        return np.asarray(skel.worlds[plan.here] @ np.linalg.inv(branch.worlds[plan.there]) @ branch.worlds[row])
    fixed_rows = {plan.there, *plan.merged_rows}
    anchor = _nearest_fixed_ancestor(row, branch.joint["parent"], plan.there, fixed_rows)
    return np.asarray(skel.worlds[plan.placed[anchor]] @ np.linalg.inv(branch.worlds[anchor]) @ branch.worlds[row])


def _populate_anchored_columns(
    skel: SkeletonArrays,
    branch: SkeletonArrays,
    plan: _AnchoredPlan,
    mat: NDArray[np.float64] | None,
) -> dict[str, NDArray[Any]]:
    n_s = len(skel.names)
    cols: dict[str, NDArray[Any]] = {
        key: np.concatenate([s_col, branch.joint[key][plan.added_rows]], axis=0)
        if plan.added_rows
        else np.asarray(s_col).copy()
        for key, s_col in skel.joint.items()
    }
    whole_worlds = np.empty((n_s + len(plan.added_rows), _MAT4_DIM, _MAT4_DIM), dtype=np.float64)
    whole_worlds[:n_s] = skel.worlds
    rot_m = None if mat is None else closest_rotation(mat[:3, :3])
    fixed_rows = {plan.there, *plan.merged_rows}
    merged_set, replaced_set = set(plan.merged_rows), set(plan.replaced_rows)

    for r in plan.candidates:
        if r in merged_set:
            continue
        dst = plan.placed[r]
        p_new = (
            plan.parent_override[r]
            if r in plan.parent_override
            else plan.placed.get(int(branch.joint["parent"][r]), -1)
        )
        cols["parent"][dst] = p_new
        cols["follow"][dst] = plan.placed.get(int(branch.joint["follow"][r]), -1)
        cols["inherit_scale"][dst] = branch.joint["inherit_scale"][r]

        w_target = _target_world_for_row(r, skel, branch, plan, (mat, rot_m))
        whole_worlds[dst] = w_target
        w_parent = np.eye(_MAT4_DIM, dtype=np.float64) if p_new < 0 else whole_worlds[p_new]
        if mat is None and r not in plan.parent_override and r not in replaced_set and r not in plan.sib_set:
            anchor = _nearest_fixed_ancestor(r, branch.joint["parent"], plan.there, fixed_rows)
            move = branch.worlds[anchor] @ np.linalg.inv(skel.worlds[plan.placed[anchor]])
            cols["inverse_bind"][dst] = (np.asarray(branch.joint["inverse_bind"][r], dtype=np.float64) @ move).astype(
                np.float32
            )
        else:
            local = np.linalg.solve(w_parent, w_target)
            t, q, sc = _decompose_local_trs(local, np.asarray(branch.joint["rotation"][r], dtype=np.float64))
            cols["translation"][dst], cols["rotation"][dst], cols["scale"][dst] = t, q, sc

    replaced_dsts = {plan.placed[r] for r in plan.replaced_rows}
    for idx in range(n_s):
        if replaced_dsts and idx not in replaced_dsts and int(cols["parent"][idx]) in replaced_dsts:
            local = np.linalg.solve(whole_worlds[int(cols["parent"][idx])], skel.worlds[idx])
            t, q, sc = _decompose_local_trs(local, np.asarray(skel.joint["rotation"][idx], dtype=np.float64))
            cols["translation"][idx], cols["rotation"][idx], cols["scale"][idx] = t, q, sc
    return cols


def attach_skeleton_tables(
    skel: SkeletonArrays,
    branch: SkeletonArrays,
    opts: AttachOptions,
) -> tuple[tuple[str, ...], dict[str, NDArray[Any]], dict[str, Any]]:
    """Attach `branch` onto `skel` at `joint` (or as disjoint roots when `joint is None`)."""
    _validate_overlap(opts.overlap)
    patterns = _normalize_sibling_patterns(opts.include_siblings)
    mat = None if opts.transform is None else parse_transform(opts.transform)

    if opts.joint is None:
        if patterns:
            message = "include_siblings requires joint to be specified"
            raise ValueError(message)
        return _attach_disjoint_roots(skel, branch, mat)

    plan, warnings = _plan_anchored(skel, branch, opts.joint, opts.overlap, patterns)
    cols = _populate_anchored_columns(skel, branch, plan, mat)
    whole_names, cols = _topological_sort_columns([*skel.names, *(branch.names[r] for r in plan.added_rows)], cols)

    kept = {plan.there, *plan.candidates}
    above = plan.there
    while (above := int(branch.joint["parent"][above])) >= 0:
        kept.add(above)
    beside = [name for row, name in enumerate(branch.names) if row not in kept and name not in skel.names]
    if beside:
        warnings.append(f"{', '.join(beside)} of the branch are not below {opts.joint} and are left behind")

    report: dict[str, Any] = {"added": [branch.names[r] for r in plan.added_rows], "warnings": warnings}
    if opts.overlap != "refuse":
        report["merged"] = [branch.names[r] for r in plan.merged_rows]
        report["replaced"] = [branch.names[r] for r in plan.replaced_rows]
    if patterns:
        report["siblings_added"] = [branch.names[r] for r in plan.added_rows if r in plan.sib_set]
    return whole_names, cols, report
