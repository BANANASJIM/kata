"""Pure-array helpers for bone transform fitting, Voronoi cold-start seeding, and LBS error metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.skin.weights import joint_index

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from numpy.typing import NDArray

_SEED_AMPLITUDE = 0.5
_ZERO_WEIGHT_EPS = 1e-8
_SIGMA_EPS = 1e-6
_MIN_SIGMA = 1e-3
_RMSE_WARN_TOL = 1e-7


@dataclass(frozen=True, slots=True)
class _SeedPlan:
    reg_idx: NDArray[np.intp]
    seeded_act: Sequence[int]
    nearest: NDArray[np.intp]
    alpha: NDArray[np.float64]
    extra_seeds: Sequence[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class BoneFitSubmesh:
    """Extracted submesh arrays and initial skin for `run_bone_fit`."""

    sub_pts: NDArray[np.intp]
    rest_sub: NDArray[np.float64]
    sub_tris: NDArray[np.uint32]
    region_local: NDArray[np.bool_]
    lock_w: NDArray[np.float64]
    sub_j_skel: NDArray[np.uint16]
    sub_w: NDArray[np.float32]
    orig_skin: tuple[NDArray[Any] | None, NDArray[Any] | None]
    is_regional: bool


@dataclass(frozen=True, slots=True)
class BoneFitSpec:
    """Joint selection, sample names, and solver settings for `run_bone_fit`."""

    joints: Sequence[str]
    free_indices: Sequence[int]
    cand_indices: Sequence[int]
    sample_names: Sequence[str]
    solver_params: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class BoneFitSolved:
    """Solved bone transforms, weights, diagnostics, and warnings from `run_bone_fit`."""

    active_indices: list[int]
    solved_mats: NDArray[np.float64]
    fitted_j_skel: NDArray[np.uint16]
    fitted_w: NDArray[np.float32]
    out_skin: tuple[NDArray[np.uint16], NDArray[np.float32]] | None
    report: dict[str, Any]
    warnings: list[str]


def _check_nonneg_finite(params: Mapping[str, Any], keys: Sequence[str]) -> None:
    for key in keys:
        val = float(params[key])
        if not np.isfinite(val) or val < 0.0:
            message = f"{key} must be finite and nonnegative"
            raise ValueError(message)


def _validate_bone_fit_params(params: Mapping[str, Any]) -> None:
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


def prepare_bone_fit_spec(
    joint_names: Sequence[str],
    joints: Sequence[str],
    candidates: Sequence[str] | None,
    sample_names: Sequence[str],
    params: Mapping[str, Any],
) -> BoneFitSpec:
    """Validate `fit_bone_transforms` inputs and return a resolved `BoneFitSpec`."""
    free_indices, cand_indices = validate_bone_fit_args(joint_names, joints, candidates, sample_names, params)
    return BoneFitSpec(joints, free_indices, cand_indices, sample_names, params)


def validate_bone_fit_args(
    joint_names: Sequence[str],
    joints: Sequence[str],
    candidates: Sequence[str] | None,
    sample_names: Collection[str],
    params: Mapping[str, Any],
) -> tuple[list[int], list[int]]:
    """Validate `fit_bone_transforms` arguments and resolve `(free_indices, cand_indices)`."""
    if not sample_names or "geometry" in sample_names:
        message = "Supply at least one named sample and do not name a sample 'geometry'"
        raise ValueError(message)
    if not joints or len(set(joints)) != len(joints):
        message = "Supply at least one distinct free joint"
        raise ValueError(message)
    if candidates is not None and len(set(candidates)) != len(candidates):
        message = "Supply distinct candidate joints"
        raise ValueError(message)
    _validate_bone_fit_params(params)
    free_indices = [joint_index(joint_names, name) for name in joints]
    cand_indices = [] if candidates is None else [joint_index(joint_names, name) for name in candidates]
    return free_indices, cand_indices


def extract_submesh(
    tris: NDArray[Any],
    n_pts: int,
    reg_tris: NDArray[Any] | None,
    prior_lock: float,
    region_name: str | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.bool_], NDArray[np.uint32], NDArray[np.float64]]:
    """Extract whole mesh or 1-ring padded submesh around `reg_tris` with per-vertex lock weights."""
    if reg_tris is None:
        return (
            np.arange(n_pts, dtype=np.intp),
            np.ones(n_pts, dtype=bool),
            np.asarray(tris, dtype=np.uint32),
            np.full(n_pts, float(prior_lock), dtype=np.float64),
        )
    if len(reg_tris) == 0:
        message = f"Region {region_name!r} has no faces"
        raise ValueError(message)
    region_pts = np.unique(tris[reg_tris])
    in_region = np.zeros(n_pts, dtype=bool)
    in_region[region_pts] = True
    touch = in_region[tris].any(axis=1)
    sub_pts = np.asarray(np.unique(tris[touch]), dtype=np.intp)
    region_local = np.asarray(in_region[sub_pts], dtype=bool)
    remap = np.full(n_pts, -1, dtype=np.intp)
    remap[sub_pts] = np.arange(len(sub_pts), dtype=np.intp)
    sub_tris = np.asarray(remap[tris[touch]], dtype=np.uint32)
    lock_w = np.asarray(np.where(region_local, float(prior_lock), 1.0), dtype=np.float64)
    return sub_pts, region_local, sub_tris, lock_w


def stack_frame_arrays(
    frames: Sequence[tuple[NDArray[Any], NDArray[Any], NDArray[Any] | None]],
    sub_pts: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Stack per-sample transform matrices and submesh vertex positions into `(K, J, 4, 4)` and `(K, V, 3)`."""
    mats = np.stack([np.asarray(m, dtype=np.float64) for m, _, _ in frames], axis=0)
    pos = np.stack([np.asarray(p, dtype=np.float64)[sub_pts] for _, p, _ in frames], axis=0)
    return mats, pos


def prepare_submesh_skin(
    orig_skin: tuple[NDArray[Any] | None, NDArray[Any] | None],
    n_joints: int,
    sub_pts: NDArray[np.intp],
    region_local: NDArray[np.bool_],
    *,
    partial: bool,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Validate and slice initial skin arrays onto `sub_pts`, or create empty skin for full-mesh cold start."""
    raw_j, raw_w = orig_skin
    if raw_j is None or raw_w is None:
        if partial:
            message = "Region fit requires existing skin weights"
            raise ValueError(message)
        return np.zeros((len(sub_pts), 1), dtype=np.uint16), np.zeros((len(sub_pts), 1), dtype=np.float32)
    return slice_and_validate_submesh_skin(
        np.asarray(raw_j, dtype=np.uint16), np.asarray(raw_w, dtype=np.float32), n_joints, sub_pts, region_local
    )


def slice_and_validate_submesh_skin(
    joints: NDArray[np.uint16],
    weights: NDArray[np.float32],
    n_joints: int,
    sub_pts: NDArray[np.intp],
    region_local: NDArray[np.bool_],
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Validate joint index range and 1-ring boundary skin weights, then slice to `sub_pts`."""
    if bool(((joints >= n_joints) & (weights > 0)).any()):
        message = "skin_joint index out of range for skeleton"
        raise ValueError(message)
    sub_j = joints[sub_pts].copy()
    sub_w = weights[sub_pts].copy()
    boundary = ~region_local
    if bool(boundary.any()) and bool((sub_w[boundary].sum(axis=1) <= _ZERO_WEIGHT_EPS).any()):
        message = "1-ring boundary vertices around region must carry positive skin weights"
        raise ValueError(message)
    return sub_j, sub_w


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


def _apply_seeds(
    sub_j_active: NDArray[np.uint16],
    sub_w: NDArray[np.float32],
    plan: _SeedPlan,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    by_vertex: dict[int, list[int]] = {}
    for r, bone in plan.extra_seeds:
        by_vertex.setdefault(r, []).append(bone)
    extra_cols = 1 + max((len(bones) for bones in by_vertex.values()), default=0)
    old_w = sub_j_active.shape[1]
    out_j = np.zeros((len(sub_j_active), old_w + extra_cols), dtype=np.uint16)
    out_w = np.zeros((len(sub_j_active), old_w + extra_cols), dtype=np.float32)
    out_j[:, :old_w] = sub_j_active
    out_w[:, :old_w] = sub_w
    for r, v in enumerate(plan.reg_idx):
        a = float(plan.alpha[r])
        bone = plan.seeded_act[int(plan.nearest[r])]
        row_sum = float(out_w[v, :old_w].sum())
        if row_sum > _ZERO_WEIGHT_EPS:
            out_w[v, :old_w] = (out_w[v, :old_w] / row_sum) * np.float32(1.0 - a)
            out_j[v, old_w] = np.uint16(bone)
            out_w[v, old_w] = np.float32(a)
        else:
            out_j[v, 0] = np.uint16(bone)
            out_w[v, 0] = np.float32(1.0)
    for r, bones in by_vertex.items():
        v = int(plan.reg_idx[r])
        share = _SEED_AMPLITUDE / len(bones)
        out_w[v, : old_w + 1] *= np.float32(1.0 - _SEED_AMPLITUDE)
        for slot, bone in enumerate(bones):
            out_j[v, old_w + 1 + slot] = np.uint16(bone)
            out_w[v, old_w + 1 + slot] = np.float32(share)
    return out_j, out_w


def _seed_zero_weight_bones(
    rig: Mapping[str, Any],
    submesh: BoneFitSubmesh,
    skel_to_active: Mapping[int, int],
    sub_j_active: NDArray[np.uint16],
    spec: BoneFitSpec,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], list[str]]:
    reg_idx = np.flatnonzero(submesh.region_local)
    reg_j, reg_w = sub_j_active[reg_idx], submesh.sub_w[reg_idx]
    seeded_skel = [i for i in spec.free_indices if float(reg_w[reg_j == skel_to_active[i]].sum()) <= _ZERO_WEIGHT_EPS]
    if not seeded_skel:
        return sub_j_active, submesh.sub_w, []
    names = rig["names"]
    seeded_names = [str(names[i]) for i in seeded_skel]
    if not spec.solver_params["fit_weights"]:
        message = f"Free joints {seeded_names} have zero skin weight; set fit_weights=True to seed them"
        raise ValueError(message)
    pivots = native.world_matrices(rig)[:, :3, 3].astype(np.float64)[seeded_skel]
    seeded_act = [skel_to_active[i] for i in seeded_skel]
    nearest, alpha, extra_seeds = _voronoi_seed_profile(submesh.rest_sub[reg_idx], pivots, seeded_act)
    plan = _SeedPlan(reg_idx=reg_idx, seeded_act=seeded_act, nearest=nearest, alpha=alpha, extra_seeds=extra_seeds)
    out_j, out_w = _apply_seeds(sub_j_active, submesh.sub_w, plan)
    return out_j, out_w, seeded_names


def lbs_vertex_errors(
    rest_pos: NDArray[np.float64],
    skin: tuple[NDArray[np.uint16], NDArray[np.float32]],
    matrices: NDArray[np.float64],
    positions: NDArray[np.float64],
) -> NDArray[np.float64]:
    joints, weights = skin
    blended = np.einsum("vw,vwab->vab", weights, matrices[joints])
    pred = np.einsum("vab,vb->va", blended[:, :3, :3], rest_pos) + blended[:, :3, 3]
    return np.asarray(np.linalg.norm(pred - positions, axis=1), dtype=np.float64)


def _lbs_metrics(
    rest_pos: NDArray[np.float64],
    skin: tuple[NDArray[np.uint16], NDArray[np.float32]],
    frames_pos: NDArray[np.float64],
    frames_mats: NDArray[np.float64],
    sample_names: Sequence[str],
) -> tuple[float, dict[str, float], dict[str, float]]:
    per_rmse: dict[str, float] = {}
    per_max: dict[str, float] = {}
    sq_sum = 0.0
    total = 0
    for k, name in enumerate(sample_names):
        err = lbs_vertex_errors(rest_pos, skin, frames_mats[k], frames_pos[k])
        sq = float(np.sum(err**2))
        sq_sum += sq
        total += len(err)
        per_rmse[name] = float(np.sqrt(sq / len(err))) if len(err) else 0.0
        per_max[name] = float(np.max(err)) if len(err) else 0.0
    overall = float(np.sqrt(sq_sum / total)) if total else 0.0
    return overall, per_rmse, per_max


def _collect_fit_warnings(
    joints: Sequence[str],
    free_indices: Sequence[int],
    skel_to_active: Mapping[int, int],
    eval_skin: tuple[NDArray[np.uint16], NDArray[np.float32]],
    rmse_info: tuple[float, float, Sequence[str], bool],
) -> list[str]:
    eval_j, eval_w = eval_skin
    init_rmse_m, rmse_m, seeded_joints, fit_weights = rmse_info
    warnings: list[str] = []
    if fit_weights:
        for name, skel_idx in zip(joints, free_indices, strict=True):
            if float(eval_w[eval_j == skel_to_active[skel_idx]].sum()) <= _ZERO_WEIGHT_EPS:
                warnings.append(f"fitted joint {name!r} ended with zero skin weight in solved region")
    if rmse_m > init_rmse_m + _RMSE_WARN_TOL and not seeded_joints:
        warnings.append(f"final RMSE ({rmse_m:.6f} m) exceeded initial RMSE ({init_rmse_m:.6f} m)")
    return warnings


def run_bone_fit(
    rig: Mapping[str, Any],
    submesh: BoneFitSubmesh,
    frames: tuple[NDArray[np.float64], NDArray[np.float64]],
    spec: BoneFitSpec,
) -> BoneFitSolved:
    """Compact active bones, cold-start seed, invoke the skinning solver, and evaluate LBS error metrics."""
    frames_mats_full, frames_pos_sub = frames
    active_indices, skel_to_active, sub_j_active = _compact_active_bones(
        submesh.sub_j_skel, submesh.sub_w, spec.cand_indices, spec.free_indices
    )
    seeded_j, seeded_w, seeded_joints = _seed_zero_weight_bones(rig, submesh, skel_to_active, sub_j_active, spec)
    reg = submesh.region_local
    has_orig_skin = bool((submesh.sub_w[reg].sum(axis=1) > _ZERO_WEIGHT_EPS).all())
    init_skin = (sub_j_active[reg], submesh.sub_w[reg]) if has_orig_skin else (seeded_j[reg], seeded_w[reg])
    init_rmse_m, _, _ = _lbs_metrics(
        submesh.rest_sub[reg], init_skin, frames_pos_sub[:, reg], frames_mats_full[:, active_indices], spec.sample_names
    )

    free_set = set(spec.free_indices)
    lock_m = np.asarray([skel_idx not in free_set for skel_idx in active_indices], dtype=bool)
    kernel_settings = {k: v for k, v in spec.solver_params.items() if k != "prior_lock"}
    solved = native.fit_bone_transforms(
        submesh.rest_sub,
        submesh.sub_tris,
        frame_positions=frames_pos_sub,
        init_matrices=frames_mats_full[:, active_indices],
        skin_joints=seeded_j,
        skin_weights=seeded_w,
        lock_m=lock_m,
        lock_w=submesh.lock_w,
        settings=kernel_settings,
    )
    fitted_j_active = np.asarray(solved["skin_joint"], dtype=np.uint16)
    fitted_w = np.asarray(solved["skin_weight"], dtype=np.float32)
    fitted_j_skel = np.asarray(active_indices, dtype=np.uint16)[fitted_j_active]
    fit_weights = bool(spec.solver_params["fit_weights"])
    eval_skin = (fitted_j_active[reg], fitted_w[reg]) if fit_weights else (sub_j_active[reg], submesh.sub_w[reg])
    solved_mats = np.asarray(solved["matrices"], dtype=np.float64)
    rmse_m, per_sample_rmse_m, per_sample_max_m = _lbs_metrics(
        submesh.rest_sub[reg], eval_skin, frames_pos_sub[:, reg], solved_mats, spec.sample_names
    )
    warnings = _collect_fit_warnings(
        spec.joints, spec.free_indices, skel_to_active, eval_skin, (init_rmse_m, rmse_m, seeded_joints, fit_weights)
    )
    report: dict[str, Any] = {
        "initial_rmse_m": init_rmse_m,
        "rmse_m": rmse_m,
        "per_sample_rmse_m": per_sample_rmse_m,
        "per_sample_max_m": per_sample_max_m,
        "fitted_joints": list(spec.joints),
        "seeded_joints": seeded_joints,
    }
    out_skin = resolve_fitted_skin(
        submesh.orig_skin,
        (submesh.sub_pts, reg),
        (fitted_j_skel, fitted_w),
        fit_weights=fit_weights,
        is_regional=submesh.is_regional,
    )
    return BoneFitSolved(
        active_indices=active_indices,
        solved_mats=solved_mats,
        fitted_j_skel=fitted_j_skel,
        fitted_w=fitted_w,
        out_skin=out_skin,
        report=report,
        warnings=warnings,
    )


def merge_region_weights(
    orig_j: NDArray[np.uint16],
    orig_w: NDArray[np.float32],
    sub_pts: NDArray[np.intp],
    region_local: NDArray[np.bool_],
    fitted: tuple[NDArray[np.uint16], NDArray[np.float32]],
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    """Merge regional fitted weights into original whole-mesh arrays while locking outer vertices bit-for-bit."""
    fitted_j_skel, fitted_w = fitted
    old_width, new_width = orig_j.shape[1], fitted_j_skel.shape[1]
    width = max(old_width, new_width)
    out_j = np.zeros((len(orig_j), width), dtype=np.uint16)
    out_w = np.zeros((len(orig_j), width), dtype=np.float32)
    out_j[:, :old_width] = orig_j
    out_w[:, :old_width] = orig_w
    reg_global = sub_pts[region_local]
    out_j[reg_global] = 0
    out_w[reg_global] = 0.0
    out_j[reg_global, :new_width] = fitted_j_skel[region_local]
    out_w[reg_global, :new_width] = fitted_w[region_local]
    return out_j, out_w


def resolve_fitted_skin(
    orig_skin: tuple[NDArray[Any] | None, NDArray[Any] | None],
    submesh_mask: tuple[NDArray[np.intp], NDArray[np.bool_]],
    fitted: tuple[NDArray[np.uint16], NDArray[np.float32]],
    *,
    fit_weights: bool,
    is_regional: bool,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]] | None:
    """Return final whole-mesh `(skin_joint, skin_weight)` after bone fitting, or None if weights were locked."""
    if not fit_weights:
        return None
    if not is_regional:
        return fitted
    sub_pts, region_local = submesh_mask
    orig_j, orig_w = orig_skin
    return merge_region_weights(
        np.asarray(orig_j, dtype=np.uint16),
        np.asarray(orig_w, dtype=np.float32),
        sub_pts,
        region_local,
        fitted,
    )
