"""Skeleton packing, skin joint remapping, and local rigid TRS reconstruction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core.value import Skeleton, checked_int_array

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

JOINT_FIELDS = {
    "parent": "parents",
    "translation": "translations",
    "rotation": "rotations",
    "scale": "scales",
    "inverse_bind": "inverse_binds",
}
OPTIONAL_JOINT_FIELDS = {
    "inherit_scale": "inherit_scales",
    "follow": "follows",
}
_VEC3_DIM = 3
_QUAT_DIAG = 0.25
_SCALE_EPS = 1e-12
_MAT_DIM = 4


def from_skeleton(skeleton: Skeleton) -> dict[str, Any]:
    """The kernel skeleton: the fields `kata._kata.Skeleton` takes, including `inherit_scale` and `follow`."""
    missing = [name for name in JOINT_FIELDS if name not in skeleton.joint]
    if missing:
        message = (
            f"skeleton is missing required joint column(s) {missing}; "
            "construct skeletons with rig.append_chains(...) or kata.io.external.read(...)"
        )
        raise ValueError(message)
    rig: dict[str, Any] = {"names": list(skeleton.names)} | {
        field: skeleton.joint[name] for name, field in JOINT_FIELDS.items()
    }
    for name, field in OPTIONAL_JOINT_FIELDS.items():
        if name in skeleton.joint:
            rig[field] = skeleton.joint[name]
    return rig


def to_skeleton(rig: Mapping[str, Any]) -> Skeleton:
    """The skeleton of a kernel skeleton; defaults `inherit_scale` to True and `follow` to -1 when absent."""
    count = len(rig["names"])
    joint = {name: rig[field] for name, field in JOINT_FIELDS.items()}
    inherit = rig.get("inherit_scales")
    follow = rig.get("follows")
    joint["inherit_scale"] = np.ones(count, bool) if inherit is None else np.asarray(inherit, dtype=bool)
    joint["follow"] = np.full(count, -1, dtype=np.int32) if follow is None else follow
    return Skeleton(rig["names"], joint)


def _rot_to_quat(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = 2.0 * float(np.sqrt(trace + 1.0))
        q = np.array(
            [(rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s, _QUAT_DIAG * s]
        )
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]))
        q = np.array(
            [_QUAT_DIAG * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[2, 1] - rot[1, 2]) / s]
        )
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]))
        q = np.array(
            [(rot[0, 1] + rot[1, 0]) / s, _QUAT_DIAG * s, (rot[1, 2] + rot[2, 1]) / s, (rot[0, 2] - rot[2, 0]) / s]
        )
    else:
        s = 2.0 * float(np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]))
        q = np.array(
            [(rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, _QUAT_DIAG * s, (rot[1, 0] - rot[0, 1]) / s]
        )
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 0.0 else np.array([0.0, 0.0, 0.0, 1.0])


def local_rigid_trs(skeleton: Skeleton, matrices: NDArray[Any]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Reconstruct local rigid (translation, rotation) from relative skinning matrices, preserving rest scale."""
    count = len(skeleton.names)
    if count == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float32), np.empty((0, _MAT_DIM), dtype=np.float32)
    rel = np.asarray(matrices, dtype=np.float64)
    if rel.shape != (count, _MAT_DIM, _MAT_DIM) or not np.isfinite(rel).all():
        message = f"Expected finite ({count}, 4, 4) skinning matrices; got shape {rel.shape}"
        raise ValueError(message)
    binds = np.linalg.inv(np.asarray(skeleton.joint["inverse_bind"], dtype=np.float64))
    world = rel @ binds
    parents = np.asarray(skeleton.joint["parent"], dtype=np.int64)
    rest_rot = np.asarray(skeleton.joint["rotation"], dtype=np.float64)
    rest_scale = np.asarray(skeleton.joint["scale"], dtype=np.float64)
    translations = np.empty((count, _VEC3_DIM), dtype=np.float32)
    rotations = np.empty((count, _MAT_DIM), dtype=np.float32)
    for j in range(count):
        parent = int(parents[j])
        local = world[j] if parent < 0 else np.linalg.solve(world[parent], world[j])
        translations[j] = local[:3, 3].astype(np.float32)
        linear = local[:3, :3]
        scale = rest_scale[j]
        if bool(np.all(np.abs(scale) > _SCALE_EPS)):
            linear = linear / scale[None, :]
        u, _, vt = np.linalg.svd(linear)
        rot = u @ vt
        if float(np.linalg.det(rot)) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vt
        quat = _rot_to_quat(rot)
        if float(np.dot(quat, rest_rot[j])) < 0.0:
            quat = -quat
        rotations[j] = quat.astype(np.float32)
    return translations, rotations


def remap_skin_joints(
    joints: NDArray[np.uint16],
    weights: NDArray[np.float32],
    local_names: tuple[str, ...],
    names: tuple[str, ...],
    subject: str,
) -> NDArray[np.uint16]:
    """Remap per-vertex skin joint indices from `local_names` into target palette `names`."""
    weighted = weights > 0
    active = checked_int_array(joints[weighted], np.dtype(np.uint16), name=f"{subject} skin_joint")
    invalid = active >= len(local_names)
    if invalid.any():
        bad = np.unique(active[invalid]).tolist()
        message = f"{subject} has weighted skin_joint indices {bad} out of range for {len(local_names)} joints"
        raise ValueError(message)
    remapped = np.zeros(joints.shape, dtype=np.uint16)
    if local_names == names:
        remapped[weighted] = active
        return remapped
    index = {name: i for i, name in enumerate(names)}
    used, inverse = np.unique(active, return_inverse=True)
    missing = [local_names[i] for i in used if local_names[i] not in index]
    if missing:
        message = (
            f"{subject} has skin weight on joint(s) {missing} that are not in the skeleton; "
            "add them to the skeleton (rig.append_chains), or move their weight to joints it has: "
            "rig.retarget(geometry, source, target), where source is the skeleton that still has them "
            "(joints= maps renamed joints), or skin.skin_paint over every point"
        )
        raise ValueError(message)
    target = checked_int_array([index[local_names[i]] for i in used], np.dtype(np.uint16), name=f"{subject} skin_joint")
    remapped[weighted] = target[inverse]
    return remapped


def appended_skeleton(skeleton: Skeleton | None, rig: Mapping[str, Any]) -> Skeleton:
    """Keep existing joint settings when a kernel appends chains."""
    out = to_skeleton(rig)
    joint = dict(out.joint)
    for key in ("inherit_scale", "follow"):
        if skeleton and key in skeleton.joint:
            joint[key] = np.concatenate((skeleton.joint[key], joint[key][len(skeleton.names) :]))
    return Skeleton(out.names, joint)
