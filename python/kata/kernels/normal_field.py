"""Spatial normal-field parsing, lattice fitting, evaluation, and angular residual summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from kata.kernels import normals as normals_kernel

if TYPE_CHECKING:
    from numpy.typing import NDArray

_TABLE_NDIM = 2
_VEC3_DIM = 3
_NORM_EPS = 1e-12
_EXTENT_EPS = 1e-9
_AUTO_SCALE_DIV = 16.0
_MIN_SCALE_M = 1e-4
_AFFINE_REG_FLOOR = 1e-8
_RIDGE_FLOOR = 1e-10
_CHUNK_FIT = 4096
_CHUNK_EVAL = 8192
_REQUIRED_FIELD_KEYS = frozenset({"origin", "scale", "centers", "coefficients"})
_ALLOWED_FIELD_KEYS = _REQUIRED_FIELD_KEYS | frozenset({"bias", "linear", "mirror"})


@dataclass(frozen=True, slots=True)
class ParsedNormalField:
    """Validated numeric representation of a compact spatial normal field."""

    origin: NDArray[np.float64]
    scale: NDArray[np.float64]
    centers: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    bias: NDArray[np.float64]
    linear: NDArray[np.float64]
    mirror: bool


def _to_finite_float64(raw: Any, label: str) -> NDArray[np.float64]:
    if isinstance(raw, bool | np.bool_ | str | bytes | bytearray):
        message = f"{label} must be numeric, got {type(raw).__name__}"
        raise TypeError(message)
    obj = np.asarray(raw, dtype=object)
    if any(isinstance(item, bool | np.bool_) for item in obj.flat):
        message = f"{label} must be numeric, not bool"
        raise TypeError(message)
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as error:
        message = f"{label} must contain finite real numbers"
        raise TypeError(message) from error
    if not bool(np.isfinite(arr).all()):
        message = f"{label} must be finite"
        raise ValueError(message)
    return arr


def _as_finite_array(raw: Any, label: str, shape: tuple[int, ...]) -> NDArray[np.float64]:
    arr = _to_finite_float64(raw, label)
    if arr.shape != shape:
        message = f"{label} must have shape {shape}, got {arr.shape}"
        raise ValueError(message)
    return arr


def _as_table_3(raw: Any, label: str) -> NDArray[np.float64]:
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence | np.ndarray):
        message = f"{label} must be a sequence of 3D vectors, got {type(raw).__name__}"
        raise TypeError(message)
    if len(raw) == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float64)
    arr = _to_finite_float64(raw, label)
    if arr.ndim != _TABLE_NDIM or arr.shape[1] != _VEC3_DIM:
        message = f"{label} must have shape (K, 3), got {arr.shape}"
        raise ValueError(message)
    return arr


def parse_normal_field(raw: Mapping[str, Any], *, label: str = "field") -> ParsedNormalField:
    """Validate and unpack a plain `NormalFieldSpec` mapping into float64 arrays."""
    if not isinstance(raw, Mapping):
        message = f"{label} must be a mapping or Data, got {type(raw).__name__}"
        raise TypeError(message)
    if "field" in raw and isinstance(raw["field"], Mapping):
        message = f'{label} looks like the full result of shading.fit_normal_field; pass fit["field"] instead'
        raise ValueError(message)
    unknown = sorted(set(raw) - _ALLOWED_FIELD_KEYS)
    if unknown:
        message = f"{label} has unknown keys {unknown}; allowed: {sorted(_ALLOWED_FIELD_KEYS)}"
        raise ValueError(message)
    missing = sorted(_REQUIRED_FIELD_KEYS - set(raw))
    if missing:
        message = f"{label} is missing required keys {missing}"
        raise ValueError(message)
    origin = _as_finite_array(raw["origin"], f"{label}.origin", (_VEC3_DIM,))
    scale = _as_finite_array(raw["scale"], f"{label}.scale", (_VEC3_DIM,))
    if not bool((scale > 0.0).all()):
        message = f"{label}.scale components must be positive, got {scale.tolist()}"
        raise ValueError(message)
    centers = _as_table_3(raw["centers"], f"{label}.centers")
    coefficients = _as_table_3(raw["coefficients"], f"{label}.coefficients")
    if len(centers) != len(coefficients):
        message = (
            f"{label}.centers length ({len(centers)}) does not match {label}.coefficients length ({len(coefficients)})"
        )
        raise ValueError(message)
    bias = (
        _as_finite_array(raw["bias"], f"{label}.bias", (_VEC3_DIM,))
        if "bias" in raw and raw["bias"] is not None
        else np.zeros(_VEC3_DIM, dtype=np.float64)
    )
    linear = (
        _as_finite_array(raw["linear"], f"{label}.linear", (_VEC3_DIM, _VEC3_DIM))
        if "linear" in raw and raw["linear"] is not None
        else np.zeros((_VEC3_DIM, _VEC3_DIM), dtype=np.float64)
    )
    mirror_raw = raw.get("mirror", False)
    if not isinstance(mirror_raw, bool | np.bool_):
        message = f"{label}.mirror must be a bool, got {type(mirror_raw).__name__}"
        raise TypeError(message)
    if len(centers) == 0 and not bool(np.any(bias != 0.0) or np.any(linear != 0.0)):
        message = f"{label} has no centers and no affine trend; fit a field with shading.fit_normal_field"
        raise ValueError(message)
    return ParsedNormalField(
        origin=origin,
        scale=scale,
        centers=centers,
        coefficients=coefficients,
        bias=bias,
        linear=linear,
        mirror=bool(mirror_raw),
    )


def _solve_ridge(ata: NDArray[np.float64], aty: NDArray[np.float64], reg: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.linalg.solve(ata + np.diag(reg), aty), dtype=np.float64)


def _fit_symmetric_lattice(
    q: NDArray[np.float64],
    normals: NDArray[np.float64],
    regularization: float,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    q_pos = np.column_stack([np.abs(q[:, 0]), q[:, 1], q[:, 2]])
    centers = np.unique(np.round(q_pos).astype(np.int64), axis=0)
    c_f = centers.astype(np.float64)
    k = len(centers)
    # Odd basis (phi_p - phi_m) vanishes identically on the midline c_x == 0, so fit only c_x > 0 for X.
    pos_x = centers[:, 0] > 0
    k_x = int(pos_x.sum())
    ata_x = np.zeros((1 + k_x, 1 + k_x), dtype=np.float64)
    aty_x = np.zeros(1 + k_x, dtype=np.float64)
    ata_yz = np.zeros((3 + k, 3 + k), dtype=np.float64)
    aty_yz = np.zeros((3 + k, 2), dtype=np.float64)
    tr_x = 0.0
    tr_yz = 0.0

    for start in range(0, len(q), _CHUNK_FIT):
        qc = q[start : start + _CHUNK_FIT]
        nc = normals[start : start + _CHUNK_FIT]
        dyz2 = (qc[:, 1:2] - c_f[None, :, 1]) ** 2 + (qc[:, 2:3] - c_f[None, :, 2]) ** 2
        phi_p = np.exp(-((qc[:, 0:1] - c_f[None, :, 0]) ** 2 + dyz2))
        phi_m = np.exp(-((qc[:, 0:1] + c_f[None, :, 0]) ** 2 + dyz2))
        b_odd = phi_p[:, pos_x] - phi_m[:, pos_x]
        b_even = phi_p + phi_m
        tr_x += float(np.sum(b_odd * b_odd))
        tr_yz += float(np.sum(b_even * b_even))

        ax = np.column_stack([qc[:, 0:1], b_odd])
        ata_x += ax.T @ ax
        aty_x += ax.T @ nc[:, 0]

        ayz = np.column_stack([np.ones((len(qc), 1), dtype=np.float64), qc[:, 1:3], b_even])
        ata_yz += ayz.T @ ayz
        aty_yz += ayz.T @ nc[:, 1:3]

    n_rows = float(len(q))
    reg_eff = max(regularization, _RIDGE_FLOOR)
    scale_x = max(tr_x / max(k_x, 1), 1.0)
    rx = np.full(1 + k_x, reg_eff * scale_x, dtype=np.float64)
    rx[0] = max(regularization * n_rows, _AFFINE_REG_FLOOR * scale_x)
    sol_x = _solve_ridge(ata_x, aty_x, rx)

    scale_yz = max(tr_yz / max(k, 1), 1.0)
    ryz = np.full(3 + k, reg_eff * scale_yz, dtype=np.float64)
    ryz[0] = _AFFINE_REG_FLOOR * scale_yz
    ryz[1:3] = max(regularization * n_rows, _AFFINE_REG_FLOOR * scale_yz)
    sol_yz = _solve_ridge(ata_yz, aty_yz, ryz)

    bias = np.array([0.0, sol_yz[0, 0], sol_yz[0, 1]], dtype=np.float64)
    linear = np.array(
        [
            [sol_x[0], 0.0, 0.0],
            [0.0, sol_yz[1, 0], sol_yz[1, 1]],
            [0.0, sol_yz[2, 0], sol_yz[2, 1]],
        ],
        dtype=np.float64,
    )
    coeff_x = np.zeros(k, dtype=np.float64)
    coeff_x[pos_x] = sol_x[1:]
    coeff = np.column_stack([coeff_x, sol_yz[3:]])
    return centers, coeff, bias, linear


def _fit_general_lattice(
    q: NDArray[np.float64],
    normals: NDArray[np.float64],
    regularization: float,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    centers = np.unique(np.round(q).astype(np.int64), axis=0)
    c_f = centers.astype(np.float64)
    c2 = (c_f * c_f).sum(axis=1)[None, :]
    k = len(centers)
    ata = np.zeros((4 + k, 4 + k), dtype=np.float64)
    aty = np.zeros((4 + k, _VEC3_DIM), dtype=np.float64)
    tr_k = 0.0

    for start in range(0, len(q), _CHUNK_FIT):
        qc = q[start : start + _CHUNK_FIT]
        nc = normals[start : start + _CHUNK_FIT]
        d2 = np.maximum((qc * qc).sum(axis=1)[:, None] + c2 - 2.0 * (qc @ c_f.T), 0.0)
        k_mat = np.exp(-d2)
        tr_k += float(np.sum(k_mat * k_mat))
        a = np.column_stack([np.ones((len(qc), 1), dtype=np.float64), qc, k_mat])
        ata += a.T @ a
        aty += a.T @ nc

    scale_k = max(tr_k / max(k, 1), 1.0)
    reg = np.full(4 + k, max(regularization, _RIDGE_FLOOR) * scale_k, dtype=np.float64)
    reg[0] = _AFFINE_REG_FLOOR * scale_k
    reg[1:4] = max(regularization * float(len(q)), _AFFINE_REG_FLOOR * scale_k)
    sol = _solve_ridge(ata, aty, reg)
    return centers, sol[4:], sol[0], sol[1:4]


def resolve_field_scale(
    positions: NDArray[np.float64],
    spacing_m: float | Sequence[float] | None,
) -> NDArray[np.float64]:
    """Choose isotropic or anisotropic lattice spacing in metres from explicit input or sample extent."""
    if spacing_m is not None:
        if isinstance(spacing_m, Sequence):
            return np.asarray(spacing_m, dtype=np.float64)
        s = float(spacing_m)
        return np.array([s, s, s], dtype=np.float64)
    extent = positions.max(axis=0) - positions.min(axis=0) if len(positions) else np.zeros(_VEC3_DIM)
    diag = float(np.linalg.norm(extent))
    s = max(diag / _AUTO_SCALE_DIV, _MIN_SCALE_M)
    return np.array([s, s, s], dtype=np.float64)


def fit_normal_field(  # noqa: PLR0913
    positions: NDArray[np.float64],
    normals: NDArray[np.float64],
    *,
    spacing_m: float | Sequence[float] | None = None,
    regularization: float = 1e-3,
    mirror: bool = False,
    origin: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Fit a compact topology-independent affine + Gaussian-lattice spatial normal field."""
    pts = np.asarray(positions, dtype=np.float64)
    unit_n, ok = normals_kernel.safe_normalize(np.asarray(normals, dtype=np.float64))
    pts, unit_n = pts[ok], unit_n[ok]
    if len(pts) == 0:
        message = "no valid nonzero normals to fit"
        raise ValueError(message)

    resolved_origin = pts.mean(axis=0) if origin is None else np.asarray(origin, dtype=np.float64).copy()
    if mirror and origin is None:
        resolved_origin[0] = 0.0
    scale = resolve_field_scale(pts, spacing_m)
    extent = pts.max(axis=0) - pts.min(axis=0)
    if float(np.linalg.norm(extent)) <= _EXTENT_EPS:
        mean_n, mean_ok = normals_kernel.safe_normalize(unit_n.mean(axis=0, keepdims=True))
        bias = mean_n[0] if bool(mean_ok[0]) else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if mirror:
            bias[0] = 0.0
            norm_yz = float(np.linalg.norm(bias))
            bias = bias / norm_yz if norm_yz > _NORM_EPS else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return {
            "origin": resolved_origin.tolist(),
            "scale": scale.tolist(),
            "centers": [],
            "coefficients": [],
            "bias": bias.tolist(),
            "linear": np.zeros((_VEC3_DIM, _VEC3_DIM), dtype=np.float64).tolist(),
            "mirror": bool(mirror),
        }

    q = (pts - resolved_origin[None, :]) / scale[None, :]
    if mirror:
        centers, coeff, bias, linear = _fit_symmetric_lattice(q, unit_n, regularization)
    else:
        centers, coeff, bias, linear = _fit_general_lattice(q, unit_n, regularization)
    return {
        "origin": resolved_origin.tolist(),
        "scale": scale.tolist(),
        "centers": centers.tolist(),
        "coefficients": coeff.tolist(),
        "bias": bias.tolist(),
        "linear": linear.tolist(),
        "mirror": bool(mirror),
    }


@overload
def evaluate_normal_field(
    positions: NDArray[np.float64],
    field: ParsedNormalField,
    fallback: NDArray[np.float64],
    *,
    return_magnitudes: Literal[False] = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


@overload
def evaluate_normal_field(
    positions: NDArray[np.float64],
    field: ParsedNormalField,
    fallback: NDArray[np.float64],
    *,
    return_magnitudes: Literal[True],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...


def evaluate_normal_field(
    positions: NDArray[np.float64],
    field: ParsedNormalField,
    fallback: NDArray[np.float64],
    *,
    return_magnitudes: bool = False,
) -> tuple[NDArray[np.float64], ...]:
    """Evaluate a parsed spatial normal field at 3D positions, returning `(unit_normals, center_distances_m)`."""
    pts = np.asarray(positions, dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        empty_n = np.empty((0, _VEC3_DIM), dtype=np.float64)
        empty_d = np.empty(0, dtype=np.float64)
        return (empty_n, empty_d, empty_d) if return_magnitudes else (empty_n, empty_d)

    q = (pts - field.origin[None, :]) / field.scale[None, :]
    raw = np.empty((n_pts, _VEC3_DIM), dtype=np.float64)
    distances = np.zeros(n_pts, dtype=np.float64)
    has_centers = len(field.centers) > 0
    centers = field.centers
    c2 = (centers * centers).sum(axis=1)[None, :] if has_centers else np.empty((1, 0), dtype=np.float64)
    world_centers = (
        field.origin[None, :] + centers * field.scale[None, :]
        if has_centers
        else np.empty((0, _VEC3_DIM), dtype=np.float64)
    )
    wc2 = (world_centers * world_centers).sum(axis=1)[None, :] if has_centers else np.empty((1, 0), dtype=np.float64)

    for start in range(0, n_pts, _CHUNK_EVAL):
        end = min(start + _CHUNK_EVAL, n_pts)
        qc = q[start:end]
        v = field.bias[None, :] + qc @ field.linear
        if has_centers:
            if field.mirror:
                dyz2 = (qc[:, 1:2] - centers[None, :, 1]) ** 2 + (qc[:, 2:3] - centers[None, :, 2]) ** 2
                phi_p = np.exp(-((qc[:, 0:1] - centers[None, :, 0]) ** 2 + dyz2))
                phi_m = np.exp(-((qc[:, 0:1] + centers[None, :, 0]) ** 2 + dyz2))
                v[:, 0] += (phi_p - phi_m) @ field.coefficients[:, 0]
                v[:, 1:] += (phi_p + phi_m) @ field.coefficients[:, 1:]
                pc = pts[start:end].copy()
                pc[:, 0] = field.origin[0] + np.abs(pc[:, 0] - field.origin[0])
            else:
                d2 = np.maximum((qc * qc).sum(axis=1)[:, None] + c2 - 2.0 * (qc @ centers.T), 0.0)
                v += np.exp(-d2) @ field.coefficients
                pc = pts[start:end]
            wd2 = np.maximum((pc * pc).sum(axis=1)[:, None] + wc2 - 2.0 * (pc @ world_centers.T), 0.0)
            distances[start:end] = np.sqrt(wd2.min(axis=1))
        raw[start:end] = v

    magnitudes = np.asarray(np.linalg.norm(raw, axis=1), dtype=np.float64)
    unit, ok = normals_kernel.safe_normalize(raw)
    if not bool(ok.all()):
        fb_unit, fb_ok = normals_kernel.safe_normalize(fallback[~ok])
        fb_unit[~fb_ok] = (0.0, 0.0, 1.0)
        unit[~ok] = fb_unit
    if return_magnitudes:
        return unit, distances, magnitudes
    return unit, distances


def angular_error_stats(pred: NDArray[np.float64], target: NDArray[np.float64]) -> dict[str, Any]:
    """Summarize angular discrepancies in degrees (`count`, `median`, `p95`, `max`)."""
    p_unit, _ = normals_kernel.safe_normalize(pred)
    t_unit, _ = normals_kernel.safe_normalize(target)
    dots = np.clip(np.einsum("ij,ij->i", p_unit, t_unit), -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    if len(angles) == 0:
        return {"count": 0, "median": 0.0, "p95": 0.0, "max": 0.0}
    med, p95 = np.percentile(angles, [50.0, 95.0])
    return {
        "count": len(angles),
        "median": float(med),
        "p95": float(p95),
        "max": float(angles.max()),
    }
