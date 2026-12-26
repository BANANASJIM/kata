from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.usd._pxr import load_pxr
from kata.kernels.usd.kinematics import write_kinematics
from kata.kernels.usd.paths import ScopeNamer

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def topological_joint_order(parents: Sequence[int]) -> tuple[list[int], list[int]]:
    """Return `(new_order, old_to_new)` with parents before children, preserving input order where valid."""
    count = len(parents)
    children: list[list[int]] = [[] for _ in range(count)]
    ready: list[int] = []
    for idx, parent in enumerate(parents):
        if parent == idx or parent < -1 or parent >= count:
            message = f"invalid skeleton parent index {parent} for joint {idx} (count={count})"
            raise ValueError(message)
        if parent < 0:
            heapq.heappush(ready, idx)
        else:
            children[parent].append(idx)

    new_order: list[int] = []
    while ready:
        current = heapq.heappop(ready)
        new_order.append(current)
        for child in children[current]:
            heapq.heappush(ready, child)

    if len(new_order) != count:
        message = "skeleton parent hierarchy contains a cycle"
        raise ValueError(message)

    old_to_new = [0] * count
    for new_idx, old_idx in enumerate(new_order):
        old_to_new[old_idx] = new_idx
    return new_order, old_to_new


def _build_joint_paths(
    names: Sequence[str],
    parents: Sequence[int],
    new_order: Sequence[int],
    old_to_new: Sequence[int],
) -> list[str]:
    by_parent: dict[int, list[int]] = {}
    for new_idx, old_idx in enumerate(new_order):
        parent_old = parents[old_idx]
        parent_new = -1 if parent_old < 0 else old_to_new[parent_old]
        by_parent.setdefault(parent_new, []).append(new_idx)

    segments = [""] * len(new_order)
    for group in by_parent.values():
        assigned = ScopeNamer(fallback="joint").assign_keyed((new_idx, names[new_order[new_idx]]) for new_idx in group)
        for new_idx, seg in assigned.items():
            segments[new_idx] = seg

    paths = [""] * len(new_order)
    for new_idx, old_idx in enumerate(new_order):
        parent_old = parents[old_idx]
        if parent_old < 0:
            paths[new_idx] = segments[new_idx]
        else:
            paths[new_idx] = f"{paths[old_to_new[parent_old]]}/{segments[new_idx]}"
    return paths


def _matrix4d_from_row_array(gf: Any, mat: Any) -> Any:
    return gf.Matrix4d(*(float(v) for v in mat.ravel()))


def _bind_transform(gf: Any, inv_bind: Any, name: str) -> Any:
    try:
        bind_col = np.linalg.inv(np.asarray(inv_bind, dtype=np.float64))
    except np.linalg.LinAlgError as error:
        message = f"skeleton joint {name!r} has non-invertible inverse_bind matrix"
        raise ValueError(message) from error
    return _matrix4d_from_row_array(gf, bind_col.T)


def _rest_transform(gf: Any, trans: Any, rot: Any, scale: Any) -> Any:
    mat_scale = gf.Matrix4d(1.0).SetScale(gf.Vec3d(float(scale[0]), float(scale[1]), float(scale[2])))
    quat = gf.Quatd(float(rot[3]), float(rot[0]), float(rot[1]), float(rot[2]))
    quat = quat.GetNormalized() if quat.GetLength() > 0.0 else gf.Quatd.GetIdentity()
    mat_rot = gf.Matrix4d(1.0).SetRotate(quat)
    mat_trans = gf.Matrix4d(1.0).SetTranslate(gf.Vec3d(float(trans[0]), float(trans[1]), float(trans[2])))
    return mat_scale * mat_rot * mat_trans


def build_skeleton(
    stage: Any,
    prim_path: str,
    skeleton: Mapping[str, Any],
) -> tuple[Any, list[int], list[int]]:
    """Author a `UsdSkel.Skeleton` prim and return `(skeleton_prim, new_order, old_to_new)`."""
    pxr = load_pxr()
    names = [str(n) for n in skeleton["names"]]
    parents = [int(p) for p in skeleton["parents"]]
    new_order, old_to_new = topological_joint_order(parents)
    joint_paths = _build_joint_paths(names, parents, new_order, old_to_new)

    token_paths = pxr.vt.TokenArray(joint_paths)
    valid, reason = pxr.usd_skel.Topology(token_paths).Validate()
    if not valid:
        message = f"invalid UsdSkel topology: {reason}"
        raise ValueError(message)

    translations = np.asarray(skeleton["translations"], dtype=np.float64)
    rotations = np.asarray(skeleton["rotations"], dtype=np.float64)
    scales = np.asarray(skeleton["scales"], dtype=np.float64)
    inv_binds = np.asarray(skeleton["inverse_binds"], dtype=np.float64)

    bind_transforms = [_bind_transform(pxr.gf, inv_binds[old_idx], names[old_idx]) for old_idx in new_order]
    rest_transforms = [
        _rest_transform(pxr.gf, translations[old_idx], rotations[old_idx], scales[old_idx]) for old_idx in new_order
    ]

    skel = pxr.usd_skel.Skeleton.Define(stage, prim_path)
    skel.CreateJointsAttr().Set(token_paths)
    skel.CreateJointNamesAttr().Set(pxr.vt.TokenArray([names[old_idx] for old_idx in new_order]))
    skel.CreateBindTransformsAttr().Set(pxr.vt.Matrix4dArray(bind_transforms))
    skel.CreateRestTransformsAttr().Set(pxr.vt.Matrix4dArray(rest_transforms))
    write_kinematics(pxr, skel.GetPrim(), skeleton, new_order, old_to_new)
    return skel.GetPrim(), new_order, old_to_new
