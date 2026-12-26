"""Rigid and similarity transforms and UV alignment for matched seam loops."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals
from kata.kernels.mesh.seam import SeamUV, compare_uv_edges, loop_uv_edges
from kata.kernels.mesh.topology import EPS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.seam import SeamMesh

_MAT4_DIM = 4
_TANGENT4_DIM = 4
_UV_DIM = 2
_MORPH_PREFIX = "morph/"
_TIE_REL_TOL = 1e-3
_TIE_ABS_TOL = 1e-6
_MIN_ROT_TRACE = -1.0
_MAX_ROT_TRACE = 3.0
_POINT_NORMAL_COLS = ("normal", "outline_normal", "curve_normal")
_CORNER_NORMAL_COLS = ("normal", "shading_normal")


def _rotation_angle(rot: NDArray[np.float64]) -> float:
    trace = float(np.clip(np.trace(rot), _MIN_ROT_TRACE, _MAX_ROT_TRACE))
    return math.acos(max(-1.0, min(1.0, 0.5 * (trace - 1.0))))


def _fit_umeyama(
    src: NDArray[np.float64],
    dst: NDArray[np.float64],
    *,
    allow_scale: bool,
) -> tuple[NDArray[np.float64], float, float]:
    """Fit proper rigid (`det=+1`) or uniform similarity 4x4 transform mapping `src` -> `dst`."""
    mean_s = src.mean(axis=0)
    mean_d = dst.mean(axis=0)
    cs = src - mean_s
    cd = dst - mean_d
    n = float(len(src))
    cov = (cd.T @ cs) / n
    u, singular, vt = np.linalg.svd(cov)
    sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    diag = np.array([1.0, 1.0, sign], dtype=np.float64)
    rot = u @ np.diag(diag) @ vt
    if allow_scale:
        var_s = float(np.einsum("ij,ij->", cs, cs)) / n
        trace_ds = float(np.dot(diag, singular))
        scale = trace_ds / var_s if var_s > EPS * EPS and trace_ds > EPS else 1.0
    else:
        scale = 1.0
    trans = mean_d - scale * (rot @ mean_s)
    mat = np.eye(_MAT4_DIM, dtype=np.float64)
    mat[:3, :3] = scale * rot
    mat[:3, 3] = trans
    mapped = (src @ mat[:3, :3].T) + trans
    rmsd = float(np.sqrt(np.mean(np.sum((mapped - dst) ** 2, axis=1))))
    return mat, scale, rmsd


def fit_loop_alignment(
    target_pts: NDArray[np.float64],
    source_pts: NDArray[np.float64],
    *,
    align: str,
) -> tuple[int, NDArray[np.float64], float]:
    """Find optimal cyclic shift of `source_pts` and 4x4 transform mapping `source_pts` -> `target_pts`.

    For `"rigid"` and `"similarity"`, minimizes post-alignment RMSD with proper rotations (`det > 0`) and breaks
    symmetry ties by minimal rotation angle so circular loops do not spin arbitrarily. For `"none"`, returns identity
    and minimizes `(max_gap, mean_gap)`.
    """
    count = len(target_pts)
    if align == "none":
        best_shift = 0
        best_key = (math.inf, math.inf)
        for shift in range(count):
            rolled = np.roll(source_pts, -shift, axis=0)
            gaps = np.asarray(np.linalg.norm(target_pts - rolled, axis=1), dtype=np.float64)
            key = (float(gaps.max()), float(gaps.mean()))
            if key < best_key:
                best_key = key
                best_shift = shift
        return best_shift, np.eye(_MAT4_DIM, dtype=np.float64), 1.0

    allow_scale = align == "similarity"
    radius = float(np.linalg.norm(target_pts - target_pts.mean(axis=0), axis=1).mean())
    tie_tol = max(_TIE_ABS_TOL, _TIE_REL_TOL * radius)

    candidates: list[tuple[int, NDArray[np.float64], float, float, float]] = []
    min_rmsd = math.inf
    for shift in range(count):
        rolled = np.roll(source_pts, -shift, axis=0)
        mat, scale, rmsd = _fit_umeyama(rolled, target_pts, allow_scale=allow_scale)
        rot = mat[:3, :3] / scale
        angle = _rotation_angle(rot)
        candidates.append((shift, mat, scale, rmsd, angle))
        min_rmsd = min(min_rmsd, rmsd)

    near_opt = [cand for cand in candidates if cand[3] <= min_rmsd + tie_tol]
    best_shift, best_mat, best_scale, _, _ = min(near_opt, key=lambda item: (item[4], item[3], item[0]))
    return best_shift, best_mat, best_scale


def _transform_normals_f32(raw: NDArray[Any], normal_mat: NDArray[np.float64]) -> NDArray[np.float32]:
    return normals.safe_normalize(np.asarray(raw, dtype=np.float64) @ normal_mat.T)[0].astype(np.float32)


def _transform_tangents_f32(raw: NDArray[Any], linear: NDArray[np.float64]) -> NDArray[np.float32]:
    arr = np.asarray(raw, dtype=np.float64)
    xyz = normals.safe_normalize(arr[:, :3] @ linear.T)[0].astype(np.float32)
    if arr.ndim == _UV_DIM and arr.shape[1] == _TANGENT4_DIM:
        return np.column_stack([xyz, arr[:, 3].astype(np.float32)]).astype(np.float32)
    return xyz


def _transform_point_table(
    point: Mapping[str, Any],
    linear: NDArray[np.float64],
    trans: NDArray[np.float64],
    normal_mat: NDArray[np.float64],
) -> dict[str, Any]:
    updates: dict[str, Any] = {
        "position": (np.asarray(point["position"], dtype=np.float64) @ linear.T + trans).astype(np.float32)
    }
    if "rest" in point:
        updates["rest"] = (np.asarray(point["rest"], dtype=np.float64) @ linear.T + trans).astype(np.float32)
    for key, val in point.items():
        if key.startswith(_MORPH_PREFIX):
            updates[key] = (np.asarray(val, dtype=np.float64) @ linear.T).astype(np.float32)
    for key in _POINT_NORMAL_COLS:
        if key in point:
            updates[key] = _transform_normals_f32(point[key], normal_mat)
    if "tangent" in point:
        updates["tangent"] = _transform_tangents_f32(point["tangent"], linear)
    return updates


def transform_changes(
    tables: SeamMesh,
    matrix: NDArray[np.float64],
) -> dict[str, dict[str, Any]]:
    """Apply a proper rigid or similarity 4x4 matrix to positions, rest, morphs, normals, and tangents."""
    if np.array_equal(matrix, np.eye(_MAT4_DIM, dtype=np.float64)):
        return {}
    linear = matrix[:3, :3].astype(np.float64)
    trans = matrix[:3, 3].astype(np.float64)
    normal_mat = np.linalg.inv(linear).T

    point_updates = _transform_point_table(tables.point, linear, trans, normal_mat)
    corner_updates: dict[str, Any] = {
        key: _transform_normals_f32(tables.corner[key], normal_mat)
        for key in _CORNER_NORMAL_COLS
        if key in tables.corner
    }
    if "tangent" in tables.corner:
        corner_updates["tangent"] = _transform_tangents_f32(tables.corner["tangent"], linear)

    changes: dict[str, dict[str, Any]] = {"point": point_updates}
    if corner_updates:
        changes["corner"] = corner_updates
    return changes


def _uv_rotation(host: NDArray[np.float64], part: NDArray[np.float64]) -> NDArray[np.float64]:
    """Proper 2D rotation maximizing agreement of corresponding UV edge directions."""
    host_dirs, ok_h = normals.safe_normalize(host[:, 1] - host[:, 0])
    part_dirs, ok_p = normals.safe_normalize(part[:, 1] - part[:, 0])
    valid = ok_h & ok_p
    ha, pb = host_dirs[valid], part_dirs[valid]
    c_sum = float(np.sum(ha[:, 0] * pb[:, 0] + ha[:, 1] * pb[:, 1]))
    s_sum = float(np.sum(ha[:, 1] * pb[:, 0] - ha[:, 0] * pb[:, 1]))
    theta = math.atan2(s_sum, c_sum)
    return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)


def _rotate_tangents_for_uv(
    corner: Mapping[str, Any],
    mask: NDArray[np.bool_],
    mat_2d: NDArray[np.float64],
    *,
    is_reflection: bool,
) -> NDArray[np.float32]:
    """Update tangent frames on UV-transformed corners to remain consistent with new UV axes."""
    orig = np.asarray(corner["tangent"], dtype=np.float32)
    out = orig.copy()
    idx = np.flatnonzero(mask)
    if len(idx) == 0 or "normal" not in corner:
        if is_reflection and out.ndim == _UV_DIM and out.shape[1] == _TANGENT4_DIM:
            out[idx, 3] = -out[idx, 3]
        return out
    t_xyz = orig[idx, :3].astype(np.float64)
    n_xyz = np.asarray(corner["normal"][idx], dtype=np.float64)
    has_w = out.ndim == _UV_DIM and out.shape[1] == _TANGENT4_DIM
    w = orig[idx, 3:4].astype(np.float64) if has_w else np.ones((len(idx), 1))
    b_xyz = w * np.cross(n_xyz, t_xyz)
    # du' = m00 du + m01 dv, dv' = m10 du + m11 dv => T' = dP/du' = m00 T + m01 B (since mat_2d is orthogonal).
    t_new = mat_2d[0, 0] * t_xyz + mat_2d[0, 1] * b_xyz
    out[idx, :3] = normals.safe_normalize(t_new)[0]
    if out.ndim == _UV_DIM and out.shape[1] == _TANGENT4_DIM and is_reflection:
        out[idx, 3] = -out[idx, 3]
    return out


def _uv_report(before: SeamUV, after: SeamUV | None = None) -> tuple[dict[str, Any], list[str]]:
    result = before if after is None else after
    return {
        "uv_gap": result.gap,
        "uv_classification": result.classification,
        "uv_oriented_before": before.oriented,
        "uv_oriented_after": result.oriented,
        "uv_flipped_triangles_before": before.flipped_triangles,
        "uv_flipped_triangles_after": result.flipped_triangles,
        "uv_synced": after is not None,
    }, [result.issue] if result.issue else []


def align_seam_uv_orientation(
    host: SeamMesh,
    rows_h: Sequence[int],
    part: SeamMesh,
    rows_p: Sequence[int],
    *,
    sync_uv_orientation: bool,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Check the same UV islands before and after a proposed alignment."""
    if "uv" not in host.corner or "uv" not in part.corner:
        return {}, *_uv_report(SeamUV())
    count = max(len(rows_h), len(rows_p))
    h = loop_uv_edges(host, rows_h, count).whole_islands()
    p = loop_uv_edges(part, rows_p, count).whole_islands()
    before = compare_uv_edges(h, p)
    if before.oriented or not sync_uv_orientation:
        return {}, *_uv_report(before)

    if before.reflect_part:
        mat_2d = np.diag([-1.0, 1.0])
    elif before.classification == "shared_uv_island" and not before.flipped_triangles:
        mat_2d = _uv_rotation(h.endpoints, p.endpoints)
    else:
        return {}, *_uv_report(before)
    island_mask = np.repeat(p.face_mask, part.face["size"])
    new_uv = np.asarray(part.corner["uv"], dtype=np.float32).copy()
    island_uv = new_uv[island_mask].astype(np.float64)
    center = 0.5 * (island_uv.min(axis=0) + island_uv.max(axis=0))
    new_uv[island_mask] = ((island_uv - center) @ mat_2d.T + center).astype(np.float32)

    updated = replace(part, corner={**part.corner, "uv": new_uv})
    candidate = replace(loop_uv_edges(updated, rows_p, count), face_mask=p.face_mask)
    after = compare_uv_edges(h, candidate)
    if not after.oriented or after.classification != before.classification:
        return {}, *_uv_report(before)

    corner_updates: dict[str, Any] = {"uv": new_uv}
    if "tangent" in part.corner:
        corner_updates["tangent"] = _rotate_tangents_for_uv(
            part.corner, island_mask, mat_2d, is_reflection=before.reflect_part
        )
    return corner_updates, *_uv_report(before, after)
