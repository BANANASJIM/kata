"""Pure-array helpers for skinning matrices, morph collection, sample validation, skin_fit, and correctives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.skin.weights import joint_index

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from numpy.typing import ArrayLike, NDArray

_MAT_DIM = 4
_VEC3_DIM = 3


@dataclass(frozen=True, slots=True)
class SkinFitOptions:
    """Scalar and selection options for `skin_fit`."""

    limit: int
    prior_m: float
    selection: list[int] | None
    strain: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class CorrectiveInputs:
    """Validated inputs for `skin_correctives`."""

    mask: ArrayLike | None
    point_shape: tuple[int, ...]
    threshold_m: float
    base_morphs: Mapping[str, Any] | None


def skin_matrices(rig: Mapping[str, Any], rest: Mapping[str, Any] | None = None) -> NDArray[Any]:
    """Relative skinning matrices `world @ inverse_bind`, or `world @ inv(rest_world)` when `rest` is given."""
    world = native.world_matrices(rig)
    inverse: NDArray[Any] = np.asarray(rig["inverse_binds"])
    if rest is not None:
        rest_names = list(rest["names"])
        order = [joint_index(rest_names, name, label="rest skeleton") for name in rig["names"]]
        inverse = np.linalg.inv(native.world_matrices(rest)[order])
    return np.asarray(world @ inverse)


def _norm_slot(slot: str) -> str:
    return slot.removeprefix("part/").replace("/", ".")


def collect_active_morphs(
    morphs: Mapping[str, float] | None,
    pose_morphs: Sequence[Mapping[str, Any]] | None,
    part: str | None,
) -> dict[str, float]:
    """Resolve active morph weights from explicit `morphs` or pose morph bindings filtered by `part`."""
    if pose_morphs is not None and morphs is not None:
        message = "Choose pose or morphs"
        raise ValueError(message)
    if pose_morphs is None:
        return dict(morphs or {})
    if part is None:
        active: dict[str, float] = {}
        for bind in pose_morphs:
            name = str(bind["morph"])
            active[name] = active.get(name, 0.0) + float(bind["weight"])
        return active
    target = _norm_slot(part)
    scoped: dict[str, float] = {}
    unscoped: dict[str, float] = {}
    for bind in pose_morphs:
        name = str(bind["morph"])
        weight = float(bind["weight"])
        slot = bind.get("slot")
        if slot is None:
            unscoped[name] = unscoped.get(name, 0.0) + weight
        elif _norm_slot(str(slot)) == target:
            scoped[name] = scoped.get(name, 0.0) + weight
    return {**unscoped, **scoped}


def aligned_matrices(
    names: Sequence[str],
    parents: NDArray[Any],
    sample_names: Sequence[str],
    matrices: NDArray[Any],
    *,
    inherit: Collection[int] = (),
) -> NDArray[Any]:
    """Align by joint name, initializing missing free joints from the nearest sampled ancestor."""
    index = {name: i for i, name in enumerate(sample_names)}
    if len(index) != len(sample_names):
        message = "sample joint names must be unique"
        raise ValueError(message)
    if matrices.shape != (len(index), _MAT_DIM, _MAT_DIM) or not np.isfinite(matrices).all():
        message = f"sample matrices must be finite with shape ({len(index)}, 4, 4), got {matrices.shape}"
        raise ValueError(message)
    out = np.empty((len(names), _MAT_DIM, _MAT_DIM), dtype=matrices.dtype)
    for i, name in enumerate(names):
        if name not in index and i not in inherit:
            message = f"sample is missing a skeleton joint: {name!r}"
            raise ValueError(message)
        ancestor = i
        while ancestor >= 0 and names[ancestor] not in index:
            ancestor = int(parents[ancestor])
        out[i] = matrices[index[names[ancestor]]] if ancestor >= 0 else np.eye(_MAT_DIM)
    return out


def validate_explicit_matrices(matrices: Mapping[str, ArrayLike]) -> tuple[list[str], NDArray[np.float32]]:
    """Validate explicit `{name: 4x4 affine}` skin matrices and return `(names, array)`."""
    names = list(matrices)
    arr = np.asarray(list(matrices.values()), np.float32)
    if (
        arr.shape != (len(names), _MAT_DIM, _MAT_DIM)
        or not np.isfinite(arr).all()
        or not np.allclose(arr[:, _VEC3_DIM], [0, 0, 0, 1], rtol=0, atol=float(np.finfo(np.float32).eps))
    ):
        message = "Supply affine 4 by 4 matrices"
        raise ValueError(message)
    return names, arr


def validate_importance(importance: ArrayLike, expected_shape: tuple[int, ...]) -> NDArray[np.float32]:
    """Validate strictly positive finite per-point importance weights."""
    weights = np.asarray(importance, np.float32)
    if weights.shape != expected_shape or not np.isfinite(weights).all() or not np.all(weights > 0):
        message = "Supply positive importance per point"
        raise ValueError(message)
    return weights


def prepare_skin_fit_settings(
    joint_names: Sequence[str],
    joints: Sequence[str],
    options: SkinFitOptions,
) -> dict[str, Any]:
    """Validate candidate joints and build the native `skin_fit` settings dictionary."""
    if len(set(joints)) != len(joints):
        message = "Supply distinct candidate joints"
        raise ValueError(message)
    seed = options.strain.get("seed") if options.strain else None
    return {
        "candidates": [joint_index(joint_names, j) for j in joints],
        "limit": options.limit,
        "prior_m": options.prior_m,
        "selection": options.selection,
        "strain": dict(options.strain) if options.strain else None,
        "seed": None if seed is None else [joint_index(joint_names, j) for j in seed],
    }


def validate_morph_weights(available_morphs: Collection[str], weights: Mapping[str, Any]) -> dict[str, float]:
    """Validate `{morph_name: weight}` entries against `available_morphs`."""
    resolved: dict[str, float] = {}
    for morph_name, raw in weights.items():
        if morph_name not in available_morphs:
            message = f"Unknown base morph {morph_name!r}"
            raise ValueError(message)
        if (
            isinstance(raw, bool | np.bool_)
            or not isinstance(raw, int | float | np.floating | np.integer)
            or not np.isfinite(raw)
        ):
            message = f"Base morph {morph_name!r} weight must be a finite number"
            raise ValueError(message)
        resolved[morph_name] = float(raw)
    return resolved


def resolve_base_morphs(
    available_morphs: Collection[str],
    sample_names: Collection[str],
    base_morphs: Mapping[str, Any] | None,
) -> dict[str, dict[str, float]]:
    """Resolve flat or per-sample `base_morphs` mappings into `{sample: {morph: float}}`."""
    if not base_morphs:
        return {name: {} for name in sample_names}
    mapping_count = sum(isinstance(val, Mapping) for val in base_morphs.values())
    if 0 < mapping_count < len(base_morphs):
        message = "base_morphs cannot mix flat morph weights with per-sample mappings"
        raise ValueError(message)
    if mapping_count == len(base_morphs):
        unknown = sorted(set(base_morphs) - set(sample_names))
        if unknown:
            message = f"Unknown sample keys in base_morphs: {unknown}"
            raise ValueError(message)
        return {name: validate_morph_weights(available_morphs, base_morphs.get(name, {})) for name in sample_names}
    flat = validate_morph_weights(available_morphs, base_morphs)
    return dict.fromkeys(sample_names, flat)


def validate_corrective_names(point_keys: Collection[str], sample_names: Collection[str], morph_prefix: str) -> None:
    """Validate that `skin_correctives` sample names are nonempty and not already morphs."""
    if not sample_names or any(not name or morph_prefix + name in point_keys for name in sample_names):
        message = "Supply samples with new, nonempty morph names"
        raise ValueError(message)


def prepare_corrective_base_morphs(
    point_keys: Collection[str],
    sample_names: Collection[str],
    morph_prefix: str,
    inputs: CorrectiveInputs,
) -> dict[str, dict[str, float]]:
    """Validate corrective mask, threshold, and base morph weights, returning per-sample base morphs."""
    if isinstance(inputs.threshold_m, bool) or not np.isfinite(inputs.threshold_m) or inputs.threshold_m < 0.0:
        message = "threshold_m must be finite and nonnegative"
        raise ValueError(message)
    if inputs.mask is not None:
        coefficients = np.asarray(inputs.mask)
        if coefficients.shape != inputs.point_shape or not np.all((coefficients >= 0) & (coefficients <= 1)):
            message = "Supply one mask weight in [0,1] per point"
            raise ValueError(message)
    available_morphs = {key.removeprefix(morph_prefix) for key in point_keys if key.startswith(morph_prefix)}
    return resolve_base_morphs(available_morphs, sample_names, inputs.base_morphs)


def apply_corrective_threshold(
    delta: NDArray[np.float32], threshold_m: float
) -> tuple[NDArray[np.float32], float, int]:
    """Zero corrective deltas below `threshold_m` and return `(delta, max_delta_m, active_points)`."""
    norms = np.linalg.norm(delta, axis=1)
    if threshold_m > 0.0:
        delta = delta.copy()
        delta[norms < threshold_m] = 0.0
        norms = np.linalg.norm(delta, axis=1)
    max_delta = float(norms.max()) if len(norms) else 0.0
    active = int(np.count_nonzero(norms > 0.0))
    return delta, max_delta, active


def format_local_transforms(
    joints: Sequence[str],
    free_indices: Sequence[int],
    trans: NDArray[np.float32],
    rot: NDArray[np.float32],
) -> dict[str, dict[str, list[float]]]:
    """Serialize solved local rigid `(translation, rotation)` for free joints."""
    return {
        name: {"translation": trans[idx].tolist(), "rotation": rot[idx].tolist()}
        for name, idx in zip(joints, free_indices, strict=True)
    }


def patch_all_frames(
    frames_mats_full: NDArray[np.float64],
    solved_mats: NDArray[np.float64],
    active_indices: Sequence[int],
    free_indices: Sequence[int],
) -> list[NDArray[np.float64]]:
    """Patch solved free-joint matrices into every sample frame."""
    free_set = set(free_indices)
    return [
        patch_frame_matrices(frames_mats_full[k], solved_mats[k], active_indices, free_set)
        for k in range(len(frames_mats_full))
    ]


def patch_frame_matrices(
    frame_mats: NDArray[np.float64],
    solved_frame: NDArray[np.float64],
    active_indices: Sequence[int],
    free_set: Collection[int],
) -> NDArray[np.float64]:
    """Overwrite only `free_set` joint rows of `frame_mats` with their solved active-bone matrices."""
    mats_out = frame_mats.copy()
    for act_idx, skel_idx in enumerate(active_indices):
        if skel_idx in free_set:
            mats_out[skel_idx] = solved_frame[act_idx]
    return mats_out


def importance_uniformity_warning(sample_name: str, importance: NDArray[Any]) -> str | None:
    """Return a warning when sample importance weights are non-uniform."""
    imp = np.asarray(importance, dtype=np.float64)
    if len(imp) > 1 and not np.allclose(imp, imp[0]):
        return f"sample {sample_name!r} carries non-uniform importance; the skinning solver weights uniformly"
    return None


def build_sample_arrays(
    sample_name: str,
    sample_arrays: Mapping[str, Any],
    mats_out: NDArray[np.float64],
) -> tuple[dict[str, Any], str | None]:
    """Assemble output sample arrays and optional non-uniform importance warning."""
    out_arrays: dict[str, Any] = {
        "id": sample_arrays["id"],
        "position": sample_arrays["position"],
        "matrices": mats_out.astype(np.float32),
    }
    warning: str | None = None
    if "importance" in sample_arrays:
        out_arrays["importance"] = sample_arrays["importance"]
        warning = importance_uniformity_warning(sample_name, sample_arrays["importance"])
    return out_arrays, warning


def summarize_correctives(
    raw_deltas: Mapping[str, NDArray[np.float32]],
    threshold_m: float,
    morph_prefix: str,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
    """Threshold per-sample corrective deltas and build `(point_morph_columns, report)`."""
    point: dict[str, NDArray[np.float32]] = {}
    max_delta_m: dict[str, float] = {}
    active_points: dict[str, int] = {}
    for name, raw_delta in raw_deltas.items():
        delta, max_delta_m[name], active_points[name] = apply_corrective_threshold(raw_delta, threshold_m)
        point[morph_prefix + name] = delta
    return point, {
        "morphs": list(raw_deltas),
        "max_delta_m": max_delta_m,
        "active_points": active_points,
    }
