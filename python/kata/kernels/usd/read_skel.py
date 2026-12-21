"""OpenUSD `UsdSkel` reader helpers: skeletons, skin bindings, and blendshapes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.kernels.usd._pxr import PxrModules

_VEC3_LEN = 3
_QUAT_DIAG = 0.25
_SINGULAR_TOL = 1e-12
_SCALE_EPS = 1e-12
_WEIGHT_NORM_TOL = 1e-4


def mat4d_to_col(mat: Any) -> NDArray[np.float64]:
    """Convert a USD row-vector `Gf.Matrix4d` to a column-vector `(4, 4)` float64 NumPy matrix."""
    arr = np.array([[float(mat[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
    return arr.T


def _rot_to_quat_xyzw(rot: NDArray[np.float64]) -> NDArray[np.float64]:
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
    return q / norm if norm > 0.0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _decompose_trs(
    mat_col: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    trans = mat_col[:3, 3].astype(np.float32)
    linear = mat_col[:3, :3]
    c0, c1, c2 = linear[:, 0], linear[:, 1], linear[:, 2]
    sx = float(np.linalg.norm(c0))
    sy = float(np.linalg.norm(c1))
    sz = float(np.linalg.norm(c2))
    if float(np.linalg.det(linear)) < 0.0:
        sx = -sx
    scale = np.array([sx, sy, sz], dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    if abs(sx) > _SCALE_EPS and abs(sy) > _SCALE_EPS and abs(sz) > _SCALE_EPS:
        cand = np.column_stack([c0 / sx, c1 / sy, c2 / sz])
        u, _, vt = np.linalg.svd(cand)
        rot = u @ vt
        if float(np.linalg.det(rot)) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vt
    return trans, _rot_to_quat_xyzw(rot).astype(np.float32), scale.astype(np.float32)


def _derive_rest_cols(bind_cols: list[NDArray[np.float64]], parents: NDArray[np.int32]) -> list[NDArray[np.float64]]:
    rest_cols: list[NDArray[np.float64]] = []
    for i, bind in enumerate(bind_cols):
        parent = int(parents[i])
        if parent < 0:
            rest_cols.append(bind)
            continue
        try:
            rest_cols.append(np.linalg.solve(bind_cols[parent], bind))
        except np.linalg.LinAlgError:
            rest_cols.append(bind)
    return rest_cols


def _raw_skeleton_matrices(
    skel: Any,
    parents: NDArray[np.int32],
    report: dict[str, list[str]],
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    count = len(parents)
    raw_binds = skel.GetBindTransformsAttr().Get()
    if not raw_binds or len(raw_binds) != count:
        report["defaults"].append("USD skeleton: missing bindTransforms; defaulted to identity")
        bind_cols = [np.eye(4, dtype=np.float64) for _ in range(count)]
    else:
        bind_cols = [mat4d_to_col(m) for m in raw_binds]

    raw_rests = skel.GetRestTransformsAttr().Get()
    if not raw_rests or len(raw_rests) != count:
        report["defaults"].append("USD skeleton: missing restTransforms; derived from bindTransforms")
        rest_cols = _derive_rest_cols(bind_cols, parents)
    else:
        rest_cols = [mat4d_to_col(m) for m in raw_rests]
    return bind_cols, rest_cols


def read_skeleton(
    pxr: PxrModules,
    skel_prim: Any,
    skel_world_col: NDArray[np.float64],
    stage_xform: tuple[NDArray[np.float64], float],
    report: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, int], list[str]] | None:
    """Read a `UsdSkel.Skeleton` prim into plain NumPy arrays normalized to Y-up meters."""
    skel = pxr.usd_skel.Skeleton(skel_prim)
    raw_joints = skel.GetJointsAttr().Get()
    if not raw_joints:
        return None
    axis_rot, meters_per_unit = stage_xform
    joint_tokens = [str(tok) for tok in raw_joints]
    count = len(joint_tokens)
    topo = pxr.usd_skel.Topology(raw_joints)
    parents = np.array([int(topo.GetParent(i)) for i in range(count)], dtype=np.int32)
    raw_names = skel.GetJointNamesAttr().Get()
    names = (
        [str(n) for n in raw_names]
        if raw_names and len(raw_names) == count
        else [tok.rsplit("/", 1)[-1] for tok in joint_tokens]
    )

    lin_skel = axis_rot @ skel_world_col[:3, :3]
    trans_skel = meters_per_unit * (axis_rot @ skel_world_col[:3, 3])
    bind_cols, rest_cols = _raw_skeleton_matrices(skel, parents, report)

    inv_binds = np.empty((count, 4, 4), dtype=np.float32)
    translations = np.empty((count, 3), dtype=np.float32)
    rotations = np.empty((count, 4), dtype=np.float32)
    scales = np.empty((count, 3), dtype=np.float32)
    singular_binds = 0

    for i in range(count):
        bind_m = np.eye(4, dtype=np.float64)
        bind_m[:3, :3] = lin_skel @ bind_cols[i][:3, :3]
        bind_m[:3, 3] = meters_per_unit * (lin_skel @ bind_cols[i][:3, 3]) + trans_skel
        det = float(np.linalg.det(bind_m[:3, :3]))
        if not np.isfinite(det) or abs(det) <= _SINGULAR_TOL:
            singular_binds += 1
            inv_binds[i] = np.eye(4, dtype=np.float32)
        else:
            inv_binds[i] = np.linalg.inv(bind_m).astype(np.float32)

        local_m = np.eye(4, dtype=np.float64)
        if int(parents[i]) < 0:
            local_m[:3, :3] = lin_skel @ rest_cols[i][:3, :3]
            local_m[:3, 3] = meters_per_unit * (lin_skel @ rest_cols[i][:3, 3]) + trans_skel
        else:
            local_m[:3, :3] = rest_cols[i][:3, :3]
            local_m[:3, 3] = meters_per_unit * rest_cols[i][:3, 3]
        translations[i], rotations[i], scales[i] = _decompose_trs(local_m)

    if singular_binds > 0:
        report["losses"].append(f"USD skeleton: {singular_binds} joint(s) had singular bindTransforms (used identity)")

    skel_dict = {
        "names": names,
        "parents": parents,
        "translations": translations,
        "rotations": rotations,
        "scales": scales,
        "inverse_binds": inv_binds,
    }
    return skel_dict, {tok: idx for idx, tok in enumerate(joint_tokens)}, names


def _extract_raw_skin_arrays(
    binding: Any, n_points: int, subject: str, report: dict[str, list[str]]
) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
    j_pv = binding.GetJointIndicesPrimvar()
    w_pv = binding.GetJointWeightsPrimvar()
    if not (j_pv and w_pv and j_pv.HasAuthoredValue() and w_pv.HasAuthoredValue()):
        return None
    j_flat, w_flat = j_pv.ComputeFlattened(), w_pv.ComputeFlattened()
    if j_flat is None or w_flat is None:
        return None
    j_width = max(int(j_pv.GetElementSize()), 1)
    w_width = max(int(w_pv.GetElementSize()), 1)
    if j_width != w_width or len(j_flat) % j_width != 0 or len(w_flat) % w_width != 0:
        report["losses"].append(f"{subject}: mismatched UsdSkel jointIndices/jointWeights elementSize or length")
        return None

    j_arr = np.asarray(j_flat, dtype=np.int64).reshape(-1, j_width)
    w_arr = np.asarray(w_flat, dtype=np.float64).reshape(-1, w_width)
    if str(j_pv.GetInterpolation()) == "constant" and len(j_arr) == 1:
        j_arr = np.broadcast_to(j_arr, (n_points, j_width)).copy()
    if str(w_pv.GetInterpolation()) == "constant" and len(w_arr) == 1:
        w_arr = np.broadcast_to(w_arr, (n_points, w_width)).copy()
    if len(j_arr) != n_points or len(w_arr) != n_points:
        report["losses"].append(
            f"{subject}: UsdSkel skin rows ({len(j_arr)}, {len(w_arr)}) do not match point count ({n_points})"
        )
        return None
    return j_arr, w_arr


def _remap_and_sanitize_skin(  # noqa: PLR0913
    binding: Any,
    j_arr: NDArray[np.int64],
    w_arr: NDArray[np.float64],
    *,
    skel_joint_tokens: dict[str, int],
    skel_joint_names: list[str],
    subject: str,
    report: dict[str, list[str]],
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    bad_w = ~np.isfinite(w_arr) | (w_arr < 0.0)
    if bool(bad_w.any()):
        w_arr = np.where(bad_w, 0.0, w_arr)
        report["losses"].append(f"{subject}: zeroed {int(bad_w.sum())} non-finite or negative skin weight(s)")

    override = binding.GetJointsAttr().Get()
    if override:
        remap = np.array([skel_joint_tokens.get(str(tok), -1) for tok in override], dtype=np.int64)
        oob_local = (j_arr < 0) | (j_arr >= len(remap))
        safe_local = np.where(oob_local, 0, j_arr)
        mapped = np.where(oob_local, -1, remap[safe_local]) if len(remap) > 0 else np.full_like(j_arr, -1)
        bad_override = (w_arr > 0.0) & (mapped < 0)
        if bool(bad_override.any()):
            w_arr = np.where(bad_override, 0.0, w_arr)
            report["losses"].append(
                f"{subject}: zeroed {int(bad_override.sum())} skin influence(s) "
                "referencing unknown/OOB override joint(s)"
            )
        j_arr = np.where(w_arr > 0.0, mapped, 0)

    n_joints = len(skel_joint_names)
    bad_joint = (w_arr > 0.0) & ((j_arr < 0) | (j_arr >= n_joints))
    if bool(bad_joint.any()):
        w_arr = np.where(bad_joint, 0.0, w_arr)
        report["losses"].append(
            f"{subject}: zeroed {int(bad_joint.sum())} skin influence(s) with out-of-range joint index"
        )
    j_arr = np.where(w_arr > 0.0, j_arr, 0)

    sums = w_arr.sum(axis=1)
    nonzero = sums > 0.0
    need_norm = nonzero & (np.abs(sums - 1.0) > _WEIGHT_NORM_TOL)
    if bool(need_norm.any()):
        w_arr = w_arr.copy()
        w_arr[need_norm] /= sums[need_norm, np.newaxis]
        report["losses"].append(f"{subject}: renormalized skin weights on {int(need_norm.sum())} vertex row(s)")
    if bool((~nonzero).any()):
        report["warnings"].append(f"{subject}: {int((~nonzero).sum())} vertex row(s) have zero total skin weight")
    return j_arr.astype(np.uint16), w_arr.astype(np.float32)


def read_skin(  # noqa: PLR0913
    binding: Any,
    skel_prim: Any | None,
    n_points: int,
    *,
    skel_joint_tokens: dict[str, int],
    skel_joint_names: list[str],
    subject: str,
    report: dict[str, list[str]],
) -> tuple[NDArray[np.uint16] | None, NDArray[np.float32] | None]:
    """Read, remap, and sanitize per-vertex `UsdSkel` skin joint indices and weights."""
    if skel_prim is None or not skel_joint_names:
        return None, None
    extracted = _extract_raw_skin_arrays(binding, n_points, subject, report)
    if extracted is None:
        return None, None
    return _remap_and_sanitize_skin(
        binding,
        extracted[0],
        extracted[1],
        skel_joint_tokens=skel_joint_tokens,
        skel_joint_names=skel_joint_names,
        subject=subject,
        report=report,
    )


def _read_single_morph(
    bs: Any,
    tok: str,
    target: tuple[int, NDArray[np.float64]],
    subject: str,
    report: dict[str, list[str]],
) -> tuple[NDArray[np.float32] | None, bool]:
    n_points, linear_world = target
    raw_offsets = bs.GetOffsetsAttr().Get()
    if raw_offsets is None:
        return None, False
    transformed = (np.asarray(raw_offsets, dtype=np.float64).reshape(-1, _VEC3_LEN) @ linear_world.T).astype(np.float32)
    raw_idx = bs.GetPointIndicesAttr().Get()
    if raw_idx is not None:
        idx_arr = np.asarray(raw_idx, dtype=np.int64).reshape(-1)
        if len(idx_arr) != len(transformed):
            report["losses"].append(
                f"{subject}: skipped morph {tok!r} (pointIndices len {len(idx_arr)} != offsets len {len(transformed)})"
            )
            return None, False
        valid = (idx_arr >= 0) & (idx_arr < n_points)
        if not bool(valid.all()):
            bad = int((~valid).sum())
            report["losses"].append(f"{subject}: dropped {bad} out-of-range pointIndices in morph {tok!r}")
        dense = np.zeros((n_points, _VEC3_LEN), dtype=np.float32)
        dense[idx_arr[valid]] = transformed[valid]
    elif len(transformed) != n_points:
        report["losses"].append(
            f"{subject}: skipped morph {tok!r} (dense offsets len {len(transformed)} != point count {n_points})"
        )
        return None, False
    else:
        dense = transformed

    inbetweens = bs.GetInbetweens()
    if inbetweens:
        report["losses"].append(f"{subject}: dropped {len(inbetweens)} in-between blendshape(s) on morph {tok!r}")
    norm_off = bs.GetNormalOffsetsAttr().Get()
    has_norm_off = norm_off is not None and len(norm_off) > 0
    return dense, has_norm_off


def read_morphs(  # noqa: PLR0913
    pxr: PxrModules,
    stage: Any,
    binding: Any,
    *,
    n_points: int,
    linear_world: NDArray[np.float64],
    subject: str,
    report: dict[str, list[str]],
) -> dict[str, NDArray[np.float32]]:
    """Read `UsdSkel.BlendShape` targets bound to a mesh into dense `(N, 3)` float32 arrays."""
    morphs: dict[str, NDArray[np.float32]] = {}
    bs_tokens = binding.GetBlendShapesAttr().Get()
    bs_targets = binding.GetBlendShapeTargetsRel().GetTargets()
    if not (bs_tokens and bs_targets):
        return morphs
    dropped_normal_offsets = 0
    for tok, target_path in zip(bs_tokens, bs_targets, strict=False):
        bs_prim = stage.GetPrimAtPath(target_path)
        if not bs_prim or not bs_prim.IsValid():
            continue
        dense, has_norm_off = _read_single_morph(
            pxr.usd_skel.BlendShape(bs_prim), str(tok), (n_points, linear_world), subject, report
        )
        if dense is not None:
            morphs[str(tok)] = dense
            dropped_normal_offsets += int(has_norm_off)
    if dropped_normal_offsets > 0:
        report["losses"].append(f"{subject}: dropped morph normal offsets on {dropped_normal_offsets} morph(s)")
    return morphs
