"""Pose-space RBF interpolation of local rigid joint transforms and corrective weights."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

POSE_DRIVER = "pose_driver"
KERNELS = ("wendland", "thin_plate", "multiquadric")
_QUAT_EPS = 1e-12
_NO_ROLL = 1e-6
_DUP_FEATURE_EPS = 1e-7
_MOVE_EPS_M = 1e-7
# What single precision adds to a place of a joint below a long chain of others, for each metre.
_ROUNDING = 1e-5
_TURN_EPS_RAD = 1e-8
_REST_TARGET_EPS = 1e-5
_ZERO_TRANS_M = 5e-5
_HULL_TOL = 1e-4
_HULL_GAP_TOL = 1e-12
_SVD_RANK_TOL = 1e-10
_MIN_RADIUS = 1e-3
_AUTO_RADIUS_SCALE = 2.5
_WENDLAND_DIAM_SCALE = 1.5
_MM_PER_M = 1000.0
_TRS_WIDTH = 6
_QUAT_WIDTH = 4
_VEC3_WIDTH = 3
_ONE_SAMPLE_CENTERS = 2


@dataclass(frozen=True, slots=True)
class RbfOptions:
    """RBF kernel, radius, regularization, and morph-clamping settings."""

    kernel: str
    radius: float | None
    regularization: float
    clamp_morphs: bool


@dataclass(frozen=True, slots=True)
class DriverFitInputs:
    """Encoded training arrays and joint metadata for `fit_driver`."""

    sample_names: tuple[str, ...]
    features: NDArray[np.float64]
    targets: NDArray[np.float64]
    rest_trans: NDArray[np.float64]
    rest_rots: NDArray[np.float64]
    driven_joints: tuple[str, ...]
    morphs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FittedDriver:
    """Solved pose-space RBF interpolator parameters and basis matrices."""

    kernel: str
    radius: float
    regularization: float
    wendland_exp: int
    clamp_morphs: bool
    centers: NDArray[np.float64]
    weights: NDArray[np.float64]
    poly_basis: NDArray[np.float64]
    poly_coeffs: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    """Proximity and convex-hull extrapolation diagnostics for a pose driver query."""

    nearest_sample: str
    nearest_distance: float
    hull_distance: float
    extrapolating: bool


def normalize_quat(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalize a finite nonzero XYZW quaternion."""
    arr = np.asarray(q, dtype=np.float64).reshape(_QUAT_WIDTH)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= _QUAT_EPS:
        message = "joint rotation must be a finite nonzero XYZW quaternion"
        raise ValueError(message)
    return arr / norm


def quat_conj(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Inverse of a unit XYZW quaternion."""
    arr = normalize_quat(q)
    return np.array([-arr[0], -arr[1], -arr[2], arr[3]], dtype=np.float64)


def quat_mul(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Hamilton product of two XYZW quaternions."""
    ax, ay, az, aw = (float(a[i]) for i in range(_QUAT_WIDTH))
    bx, by, bz, bw = (float(b[i]) for i in range(_QUAT_WIDTH))
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def canonicalize_quat(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Canonicalize an XYZW unit quaternion to a unique hemisphere (w >= 0)."""
    unit = normalize_quat(q)
    if unit[3] < -_QUAT_EPS:
        return -unit
    if abs(float(unit[3])) <= _QUAT_EPS:
        for comp in unit[:3]:
            if abs(float(comp)) > _QUAT_EPS:
                return -unit if float(comp) < 0.0 else unit
    return unit


def quat_log(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """SO(3) logarithm (rotation vector in radians) of a canonicalized XYZW unit quaternion."""
    unit = canonicalize_quat(q)
    vec = unit[:3]
    v_norm = float(np.linalg.norm(vec))
    if v_norm < _QUAT_EPS:
        return 2.0 * vec
    return (2.0 * math.atan2(v_norm, float(unit[3])) / v_norm) * vec


def quat_exp(rotvec: NDArray[np.float64]) -> NDArray[np.float64]:
    """SO(3) exponential map from a 3D rotation vector in radians to a unit XYZW quaternion."""
    vec = np.asarray(rotvec, dtype=np.float64).reshape(_VEC3_WIDTH)
    angle = float(np.linalg.norm(vec))
    if angle < _QUAT_EPS:
        return normalize_quat(
            np.array([0.5 * vec[0], 0.5 * vec[1], 0.5 * vec[2], 1.0 - 0.125 * angle * angle], dtype=np.float64)
        )
    half = 0.5 * angle
    scale = math.sin(half) / angle
    return normalize_quat(np.array([vec[0] * scale, vec[1] * scale, vec[2] * scale, math.cos(half)], dtype=np.float64))


def quat_angle_deg(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Geodesic angular distance in degrees between two XYZW unit quaternions."""
    return math.degrees(float(np.linalg.norm(quat_log(quat_mul(quat_conj(a), b)))))


def joint_rules(drivers: Mapping[str, Any]) -> dict[str, Any]:
    """The joints that follow others among what a slot of drivers holds, which can be a fitted pose driver instead."""
    if drivers.get("kind") == POSE_DRIVER:
        return {}
    return {
        joint: rule
        for joint, rule in drivers.items()
        if not (isinstance(rule, Mapping) and rule.get("kind") == POSE_DRIVER)
    }


def diff_transforms(
    rest: Mapping[str, Any],
    translations: NDArray[np.float64],
    rotations: NDArray[np.float64],
    worlds: Callable[[Mapping[str, Any]], NDArray[np.float32]],
) -> dict[str, dict[str, Any]]:
    """Invert the native joint solver's rest-frame turns and displacements for a set of local TRS rows.

    A joint whose row is that of the rest moves only if the scale of its parents asks for it, and not by rounding.
    """
    if not rest["names"]:
        return {}
    parents = rest["parents"]
    rest_world = worlds(rest).astype(np.float64)
    u, _, vt = np.linalg.svd(rest_world[:, :3, :3])
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    axes = np.concatenate((u @ vt, np.eye(3)[None]))
    # The solver conjugates each turn by the joint frame, then removes the parent's rest frame.
    relative = [quat_log(quat_mul(q, quat_conj(r))) for q, r in zip(rotations, rest["rotations"], strict=True)]
    turns = np.einsum("nij,nj->ni", axes[parents], relative)
    # Inherited motion is rigid even when the parent has nonuniform rest scale.
    deltas = np.stack([quat_exp(turn) for turn in turns]).astype(np.float32)
    inherited = worlds({**rest, "rotations": deltas, "scales": np.ones_like(rest["scales"])})
    parent_axes = np.concatenate((inherited[:, :3, :3], np.eye(3)[None]))[parents]
    posed = worlds({**rest, "translations": translations.astype(np.float32), "rotations": rotations.astype(np.float32)})
    offsets = np.vstack((posed[:, :3, 3], np.zeros(3)))
    pivots = np.vstack((rest_world[:, :3, 3], np.zeros(3)))
    moves = np.einsum("nji,nj->ni", parent_axes, offsets[:-1] - offsets[parents]) - (pivots[:-1] - pivots[parents])
    same = (translations.astype(np.float32) == rest["translations"]).all(1)
    same &= (rotations.astype(np.float32) == rest["rotations"]).all(1)
    least = np.where(same, _ROUNDING * max(1.0, float(abs(rest_world[:, :3, 3]).max())), _MOVE_EPS_M)
    return {
        name: {
            "local": True,
            "move": (axes[i].T @ moves[i]).tolist(),
            "rotation": quat_exp(axes[i].T @ turns[i]).tolist(),
        }
        for i, name in enumerate(rest["names"])
        if np.linalg.norm(moves[i]) > least[i] or np.linalg.norm(turns[i]) > _TURN_EPS_RAD
    }


def without_roll(turn: NDArray[np.float64], axis: NDArray[np.float64]) -> NDArray[np.float64]:
    """The turn that brings `axis` where `turn` (XYZW) brings it, by the shortest way."""
    roll = np.append(axis * (turn[:3] @ axis), turn[3])
    size = float(np.linalg.norm(roll))
    # A half turn to the opposite direction has no roll of its own.
    return turn if size < _NO_ROLL else quat_mul(turn, quat_conj(roll / size))


def encode_driver_feature(
    rest_rots: NDArray[np.float64],
    sample_rots: NDArray[np.float64],
    control_vals: NDArray[np.float64],
    axes: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Encode rest-relative SO(3) log-rotations of driver joints concatenated with scalar controls.

    With `axes`, the length of each joint in its own frame, a roll about it does not count.
    """
    turns = [quat_mul(quat_conj(rest_rots[i]), sample_rots[i]) for i in range(len(rest_rots))]
    if axes is not None:
        turns = [without_roll(turn, axis) for turn, axis in zip(turns, axes, strict=True)]
    parts = [quat_log(turn) for turn in turns]
    if len(control_vals):
        parts.append(np.asarray(control_vals, dtype=np.float64))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def encode_driven_target(
    rest_trans: NDArray[np.float64],
    rest_rots: NDArray[np.float64],
    sample_trans: NDArray[np.float64],
    sample_rots: NDArray[np.float64],
    morph_vals: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Encode rest-relative driven joint (delta_translation, log_rotation) and morph weights."""
    parts: list[NDArray[np.float64]] = []
    for i in range(len(rest_trans)):
        dt = np.asarray(sample_trans[i], dtype=np.float64) - np.asarray(rest_trans[i], dtype=np.float64)
        dw = quat_log(quat_mul(quat_conj(rest_rots[i]), sample_rots[i]))
        parts.extend((dt, dw))
    if len(morph_vals):
        parts.append(np.asarray(morph_vals, dtype=np.float64))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def decode_driven_outputs(
    raw_target: NDArray[np.float64],
    rest_trans: NDArray[np.float64],
    rest_rots: NDArray[np.float64],
    *,
    clamp_morphs: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Decode raw RBF target output into rigid local (translations, unit_rotations) and morph weights."""
    n_driven = len(rest_trans)
    translations = np.empty((n_driven, _VEC3_WIDTH), dtype=np.float64)
    rotations = np.empty((n_driven, _QUAT_WIDTH), dtype=np.float64)
    for i in range(n_driven):
        base = i * _TRS_WIDTH
        translations[i] = rest_trans[i] + raw_target[base : base + _VEC3_WIDTH]
        rotations[i] = normalize_quat(
            quat_mul(rest_rots[i], quat_exp(raw_target[base + _VEC3_WIDTH : base + _TRS_WIDTH]))
        )
    morphs = np.asarray(raw_target[n_driven * _TRS_WIDTH :], dtype=np.float64).copy()
    if clamp_morphs and len(morphs):
        np.clip(morphs, 0.0, 1.0, out=morphs)
    return translations, rotations, morphs


def _pairwise_distances(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2), dtype=np.float64)


def _wendland_exponent(dimension: int) -> int:
    return dimension // 2 + 3


def _auto_radius(centers: NDArray[np.float64], kernel: str, wendland_exp: int) -> float:
    if len(centers) < _ONE_SAMPLE_CENTERS:
        return 1.0
    dists = _pairwise_distances(centers, centers)
    diam = float(np.max(dists))
    np.fill_diagonal(dists, np.inf)
    nn_max = float(np.max(np.min(dists, axis=1)))
    if kernel == "wendland":
        return max(float(wendland_exp) * nn_max, _WENDLAND_DIAM_SCALE * diam, _MIN_RADIUS)
    return max(_AUTO_RADIUS_SCALE * nn_max, _MIN_RADIUS)


def _eval_kernel(dists: NDArray[np.float64], kernel: str, radius: float, wendland_exp: int) -> NDArray[np.float64]:
    scaled = dists / radius
    if kernel == "wendland":
        one_minus = np.maximum(1.0 - scaled, 0.0)
        return np.asarray((one_minus**wendland_exp) * (wendland_exp * scaled + 1.0), dtype=np.float64)
    if kernel == "thin_plate":
        safe = np.where(scaled > 0.0, scaled, 1.0)
        return np.asarray(np.where(scaled > 0.0, (scaled * scaled) * np.log(safe), 0.0), dtype=np.float64)
    if kernel == "multiquadric":
        return np.asarray(-np.sqrt(1.0 + scaled * scaled), dtype=np.float64)
    message = f"unknown kernel {kernel!r}; expected one of {KERNELS}"
    raise ValueError(message)


def _poly_design(centers: NDArray[np.float64], kernel: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_centers, dim = centers.shape
    if kernel == "wendland":
        return np.empty((dim, 0), dtype=np.float64), np.empty((n_centers, 0), dtype=np.float64)
    if kernel == "multiquadric":
        return np.empty((dim, 0), dtype=np.float64), np.ones((n_centers, 1), dtype=np.float64)
    _, singular, vt = np.linalg.svd(centers, full_matrices=False)
    top = float(singular[0]) if len(singular) else 0.0
    rank = min(int(np.sum(singular > _SVD_RANK_TOL * max(top, 1.0))), max(n_centers - 1, 0))
    basis = np.asarray(vt[:rank].T, dtype=np.float64)
    return basis, np.hstack([np.ones((n_centers, 1), dtype=np.float64), centers @ basis])


def _solve_linear(matrix: NDArray[np.float64], rhs: NDArray[np.float64]) -> NDArray[np.float64]:
    try:
        sol = np.linalg.solve(matrix, rhs)
        if bool(np.isfinite(sol).all()):
            return np.asarray(sol, dtype=np.float64)
    except np.linalg.LinAlgError:
        pass
    return np.asarray(np.linalg.lstsq(matrix, rhs, rcond=None)[0], dtype=np.float64)


def _solve_rbf(
    centers: NDArray[np.float64], targets: NDArray[np.float64], opts: RbfOptions, radius: float
) -> FittedDriver:
    n_centers, dim = centers.shape
    n_targets = targets.shape[1]
    wendland_exp = _wendland_exponent(dim)
    phi = _eval_kernel(_pairwise_distances(centers, centers), opts.kernel, radius, wendland_exp)
    if n_centers > 1 and opts.regularization > 0.0:
        # Leave index 0 (implicit rest) unregularized so f(0) == 0 reproduces identically.
        idx = np.arange(1, n_centers)
        phi[idx, idx] += opts.regularization
    poly_basis, poly_design = _poly_design(centers, opts.kernel)
    n_poly = poly_design.shape[1]
    if n_poly == 0:
        weights = _solve_linear(phi, targets)
        poly_coeffs = np.empty((0, n_targets), dtype=np.float64)
    else:
        system = np.zeros((n_centers + n_poly, n_centers + n_poly), dtype=np.float64)
        system[:n_centers, :n_centers] = phi
        system[:n_centers, n_centers:] = poly_design
        system[n_centers:, :n_centers] = poly_design.T
        rhs = np.zeros((n_centers + n_poly, n_targets), dtype=np.float64)
        rhs[:n_centers] = targets
        sol = _solve_linear(system, rhs)
        weights, poly_coeffs = sol[:n_centers], sol[n_centers:]
    return FittedDriver(
        opts.kernel,
        radius,
        opts.regularization,
        wendland_exp,
        opts.clamp_morphs,
        centers,
        weights,
        poly_basis,
        poly_coeffs,
    )


def eval_rbf(driver: FittedDriver, query: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate a fitted pose-space RBF interpolator at feature vector `query`."""
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    if float(np.linalg.norm(q)) <= _DUP_FEATURE_EPS:
        return np.zeros(driver.weights.shape[1], dtype=np.float64)
    dists = np.linalg.norm(driver.centers - q[None, :], axis=1)
    out = np.asarray(
        _eval_kernel(dists, driver.kernel, driver.radius, driver.wendland_exp) @ driver.weights, dtype=np.float64
    )
    if driver.poly_coeffs.shape[0] > 0:
        p_vec = (
            np.concatenate([[1.0], q @ driver.poly_basis])
            if driver.poly_basis.shape[1] > 0
            else np.array([1.0], dtype=np.float64)
        )
        out = out + np.asarray(p_vec @ driver.poly_coeffs, dtype=np.float64)
    return out


def _hull_distance(points: NDArray[np.float64], nearest: int) -> float:
    """Wolfe's minimum-norm point algorithm on centers translated by the query."""
    active = np.array([nearest], dtype=np.intp)
    weights = np.ones(1)
    previous = math.inf
    while True:
        vertices = points[active]
        residual = weights @ vertices
        squared = float(residual @ residual)
        products = points @ residual
        candidate = int(np.argmin(products))
        if (
            squared >= previous
            or candidate in active
            or squared - products[candidate] <= _HULL_GAP_TOL * max(1.0, squared)
        ):
            distance = math.sqrt(squared)
            roundoff = np.finfo(float).eps * len(active) * np.linalg.norm(weights @ np.abs(vertices))
            return 0.0 if distance <= roundoff else distance
        previous = squared
        active = np.append(active, candidate)
        weights = np.append(weights, 0.0)
        while True:
            vertices = points[active]
            coords = np.linalg.lstsq((vertices[1:] - vertices[0]).T, -vertices[0], rcond=None)[0]
            affine = np.append(1.0 - coords.sum(), coords)
            nonpositive = affine <= 0
            if not nonpositive.any():
                weights = affine
                break
            current = weights[nonpositive]
            decrease = current - affine[nonpositive]
            ratios = np.divide(current, decrease, out=np.zeros_like(current), where=decrease > 0)
            weights += ratios.min() * (affine - weights)
            # A zero-length step must keep the incoming vertex when its affine weight is positive.
            drop = nonpositive & (weights <= np.finfo(float).eps)
            if not drop.any():
                drop[np.flatnonzero(nonpositive)[ratios.argmin()]] = True
            active, weights = active[~drop], np.maximum(weights[~drop], 0.0)
            weights /= weights.sum()


def query_proximity(
    centers: NDArray[np.float64],
    sample_names: Sequence[str],
    query: NDArray[np.float64],
) -> EvalMetrics:
    """Compute nearest training sample and convex-hull extrapolation metrics for `query`."""
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    relative = centers - q
    dists = np.linalg.norm(relative, axis=1)
    nearest_idx = int(np.argmin(dists))
    hull_dist = _hull_distance(relative, nearest_idx)
    diam = float(np.max(np.linalg.norm(centers - centers[0:1], axis=1))) if len(centers) > 1 else 0.0
    return EvalMetrics(
        nearest_sample=str(sample_names[nearest_idx]),
        nearest_distance=float(dists[nearest_idx]),
        hull_distance=hull_dist,
        extrapolating=hull_dist > _HULL_TOL * max(diam, 1.0),
    )


def _sample_error(
    true_target: NDArray[np.float64],
    pred_target: NDArray[np.float64],
    rest_trans: NDArray[np.float64],
    rest_rots: NDArray[np.float64],
    *,
    clamp_morphs: bool,
) -> tuple[float, float, float]:
    true_t, true_q, true_m = decode_driven_outputs(true_target, rest_trans, rest_rots, clamp_morphs=False)
    pred_t, pred_q, pred_m = decode_driven_outputs(pred_target, rest_trans, rest_rots, clamp_morphs=clamp_morphs)
    trans_mm = float(np.max(np.linalg.norm(pred_t - true_t, axis=1)) * _MM_PER_M) if len(rest_trans) else 0.0
    rot_deg = max((quat_angle_deg(pred_q[i], true_q[i]) for i in range(len(rest_rots))), default=0.0)
    morph_delta = float(np.max(np.abs(pred_m - true_m))) if len(true_m) else 0.0
    return trans_mm, rot_deg, morph_delta


def _deduplicate_samples(
    sample_names: Sequence[str],
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
    center_names: list[str] = ["rest"]
    center_rows: list[NDArray[np.float64]] = [np.zeros(features.shape[1], dtype=np.float64)]
    target_rows: list[NDArray[np.float64]] = [np.zeros(targets.shape[1], dtype=np.float64)]
    for name, feat, tgt in zip(sample_names, features, targets, strict=True):
        if float(np.linalg.norm(feat)) <= _DUP_FEATURE_EPS:
            if float(np.max(np.abs(tgt))) > _REST_TARGET_EPS:
                message = (
                    f"sample {name!r} has zero driver pose and zero scalar controls with a non-zero target; "
                    "add scalar_controls to distinguish it from the rest pose"
                )
                raise ValueError(message)
            continue
        for existing_name, existing_feat in zip(center_names[1:], center_rows[1:], strict=True):
            if float(np.linalg.norm(feat - existing_feat)) <= _DUP_FEATURE_EPS:
                message = (
                    f"samples {existing_name!r} and {name!r} have identical driver features; "
                    "pass scalar_controls to disambiguate them"
                )
                raise ValueError(message)
        center_names.append(str(name))
        center_rows.append(feat)
        target_rows.append(tgt)
    return center_names, np.stack(center_rows, axis=0), np.stack(target_rows, axis=0)


def _compute_loo(
    driver: FittedDriver,
    center_names: Sequence[str],
    targets: NDArray[np.float64],
    rest_trans: NDArray[np.float64],
    rest_rots: NDArray[np.float64],
) -> dict[str, Any]:
    n_centers = len(driver.centers)
    opts = RbfOptions(driver.kernel, driver.radius, driver.regularization, driver.clamp_morphs)
    per_sample: dict[str, dict[str, float]] = {}
    max_t = max_r = max_m = 0.0
    for i in range(1, n_centers):
        if n_centers == _ONE_SAMPLE_CENTERS:
            pred = np.zeros(targets.shape[1], dtype=np.float64)
        else:
            keep = [row for row in range(n_centers) if row != i]
            pred = eval_rbf(_solve_rbf(driver.centers[keep], targets[keep], opts, driver.radius), driver.centers[i])
        t_mm, r_deg, m_delta = _sample_error(targets[i], pred, rest_trans, rest_rots, clamp_morphs=driver.clamp_morphs)
        per_sample[str(center_names[i])] = {"translation_mm": t_mm, "rotation_deg": r_deg, "morph_delta": m_delta}
        max_t, max_r, max_m = max(max_t, t_mm), max(max_r, r_deg), max(max_m, m_delta)
    return {
        "max_translation_mm": max_t,
        "max_rotation_deg": max_r,
        "max_morph_delta": max_m,
        "per_sample": per_sample,
    }


def _exportability_report(
    driven_joints: Sequence[str],
    morphs: Sequence[str],
    targets: NDArray[np.float64],
) -> dict[str, Any]:
    rot_only: list[str] = []
    translating: list[str] = []
    max_t_mm: dict[str, float] = {}
    for idx, name in enumerate(driven_joints):
        base = idx * _TRS_WIDTH
        delta_t = targets[:, base : base + _VEC3_WIDTH]
        peak_m = float(np.max(np.linalg.norm(delta_t, axis=1))) if len(delta_t) else 0.0
        max_t_mm[str(name)] = peak_m * _MM_PER_M
        (rot_only if peak_m <= _ZERO_TRANS_M else translating).append(str(name))
    notes: list[str] = []
    if rot_only:
        notes.append(f"zero-translation joints eligible for rotation constraints: {', '.join(rot_only)}")
    if translating:
        notes.append(f"translating joints require runtime pose-space RBF evaluation: {', '.join(translating)}")
    if morphs:
        notes.append(f"driven morphs require runtime pose-space evaluation: {', '.join(morphs)}")
    return {
        "rotation_only_joints": rot_only,
        "translating_joints": translating,
        "vrm_constraint_candidates": list(rot_only),
        "morphs": [str(m) for m in morphs],
        "max_translation_mm_by_joint": max_t_mm,
        "requires_runtime_psd": bool(translating or morphs),
        "notes": notes,
    }


def fit_driver(inputs: DriverFitInputs, options: RbfOptions) -> tuple[FittedDriver, list[str], dict[str, Any]]:
    """Fit a pose-space RBF driver and compute training error, LOO error, and exportability diagnostics."""
    center_names, centers, center_targets = _deduplicate_samples(inputs.sample_names, inputs.features, inputs.targets)
    wendland_exp = _wendland_exponent(centers.shape[1])
    resolved_radius = (
        _auto_radius(centers, options.kernel, wendland_exp) if options.radius is None else float(options.radius)
    )
    driver = _solve_rbf(centers, center_targets, options, resolved_radius)
    max_t = max_r = max_m = 0.0
    for feat, tgt in zip(inputs.features, inputs.targets, strict=True):
        t_mm, r_deg, m_delta = _sample_error(
            tgt, eval_rbf(driver, feat), inputs.rest_trans, inputs.rest_rots, clamp_morphs=options.clamp_morphs
        )
        max_t, max_r, max_m = max(max_t, t_mm), max(max_r, r_deg), max(max_m, m_delta)
    rest_t, rest_r, rest_m = _sample_error(
        np.zeros(inputs.targets.shape[1], dtype=np.float64),
        eval_rbf(driver, np.zeros(inputs.features.shape[1], dtype=np.float64)),
        inputs.rest_trans,
        inputs.rest_rots,
        clamp_morphs=options.clamp_morphs,
    )
    metrics = {
        "training_error": {
            "max_translation_mm": max_t,
            "max_rotation_deg": max_r,
            "max_morph_delta": max_m,
            "rest_translation_mm": rest_t,
            "rest_rotation_deg": rest_r,
            "rest_morph_delta": rest_m,
        },
        "loo_error": _compute_loo(driver, center_names, center_targets, inputs.rest_trans, inputs.rest_rots),
        "exportability": _exportability_report(inputs.driven_joints, inputs.morphs, center_targets),
    }
    return driver, center_names, metrics
