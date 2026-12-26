"""Cross-seam texture bleed / dilation across 3D welded UV seam edges."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.uv.islands import UV_WELD_EPS, face_starts

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_NORM_EPS = 1e-12
_OUTWARD_EPS = -1e-6
_MANIFOLD_PAIR = 2
_UV_DIM = 2
_NDIM_2D = 2
_EDGE_OWNERSHIP_SLACK_PX = 0.75
_MIN_INWARD_PX = 0.5


@dataclass(frozen=True, slots=True)
class _SeamHalfPair:
    """Directed seam edge `a0 -> a1` (in pixel space) mapped to opposing seam edge `b0 -> b1`."""

    a0: NDArray[np.float64]
    a1: NDArray[np.float64]
    n_out_a: NDArray[np.float64]
    b0: NDArray[np.float64]
    b1: NDArray[np.float64]
    n_in_b: NDArray[np.float64]


def _edge_normal(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    face_center: NDArray[np.float64],
    *,
    inward: bool,
) -> NDArray[np.float64] | None:
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length <= _NORM_EPS:
        return None
    perp = np.array([-d[1] / length, d[0] / length], dtype=np.float64)
    to_center = face_center - 0.5 * (p0 + p1)
    dot = float(np.dot(perp, to_center))
    if (inward and dot < 0.0) or (not inward and dot > 0.0):
        perp = -perp
    return perp


def _find_seam_half_pairs(
    face_sizes: NDArray[np.int64],
    corners: NDArray[np.intp],
    corner_uvs: NDArray[np.float64],
    width: int,
    height: int,
) -> tuple[list[_SeamHalfPair], int]:
    """Identify all 3D-welded edges whose corner UVs are split across a seam."""
    starts = face_starts(face_sizes)
    scale = np.array([float(width), float(height)], dtype=np.float64)
    incidences: dict[tuple[int, int], list[tuple[int, int, bool]]] = {}
    for f in range(len(face_sizes)):
        sz, st = int(face_sizes[f]), int(starts[f])
        for e in range(sz):
            u, v = int(corners[st + e]), int(corners[st + (e + 1) % sz])
            incidences.setdefault((u, v) if u < v else (v, u), []).append((f, e, u < v))

    face_centers = np.zeros((len(face_sizes), _UV_DIM), dtype=np.float64)
    for f in range(len(face_sizes)):
        st, sz = int(starts[f]), int(face_sizes[f])
        face_centers[f] = corner_uvs[st : st + sz].mean(axis=0) * scale

    pairs: list[_SeamHalfPair] = []
    unique_seams = 0
    for inc in incidences.values():
        if len(inc) != _MANIFOLD_PAIR:
            continue
        (f0, e0, d0), (f1, e1, d1) = inc
        if f0 == f1 or d0 == d1:
            continue
        s0, sz0 = int(starts[f0]), int(face_sizes[f0])
        s1, sz1 = int(starts[f1]), int(face_sizes[f1])
        uv_a0, uv_a1 = corner_uvs[s0 + e0], corner_uvs[s0 + (e0 + 1) % sz0]
        uv_b1, uv_b0 = corner_uvs[s1 + e1], corner_uvs[s1 + (e1 + 1) % sz1]
        close = (
            abs(float(uv_a0[0] - uv_b0[0])) <= UV_WELD_EPS
            and abs(float(uv_a0[1] - uv_b0[1])) <= UV_WELD_EPS
            and abs(float(uv_a1[0] - uv_b1[0])) <= UV_WELD_EPS
            and abs(float(uv_a1[1] - uv_b1[1])) <= UV_WELD_EPS
        )
        if close:
            continue

        unique_seams += 1
        a0_px, a1_px = uv_a0 * scale, uv_a1 * scale
        b0_px, b1_px = uv_b0 * scale, uv_b1 * scale
        n_out_a = _edge_normal(a0_px, a1_px, face_centers[f0], inward=False)
        n_in_b = _edge_normal(b0_px, b1_px, face_centers[f1], inward=True)
        n_out_b = _edge_normal(b0_px, b1_px, face_centers[f1], inward=False)
        n_in_a = _edge_normal(a0_px, a1_px, face_centers[f0], inward=True)
        if n_out_a is not None and n_in_b is not None:
            pairs.append(_SeamHalfPair(a0_px, a1_px, n_out_a, b0_px, b1_px, n_in_b))
        if n_out_b is not None and n_in_a is not None:
            pairs.append(_SeamHalfPair(b0_px, b1_px, n_out_b, a0_px, a1_px, n_in_a))
    return pairs, unique_seams


def _sample_masked_bilinear(
    src_3d: NDArray[np.float32],
    bled_3d: NDArray[np.float32],
    mask_bool: NDArray[np.bool_],
    px_xy: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Bilinearly sample `src_3d` at continuous pixel positions `(N, 2)`, ignoring unmasked gutter texels."""
    height, width, channels = src_3d.shape
    fx = px_xy[:, 0] - 0.5
    fy = px_xy[:, 1] - 0.5
    x0 = np.floor(fx).astype(np.intp)
    y0 = np.floor(fy).astype(np.intp)
    tx = (fx - x0).astype(np.float64)
    ty = (fy - y0).astype(np.float64)

    accum = np.zeros((len(px_xy), channels), dtype=np.float64)
    w_sum = np.zeros(len(px_xy), dtype=np.float64)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        w = ((1.0 - tx) if dx == 0 else tx) * ((1.0 - ty) if dy == 0 else ty)
        xc = np.clip(x0 + dx, 0, width - 1)
        yc = np.clip(y0 + dy, 0, height - 1)
        eff_w = np.where(mask_bool[yc, xc], w, 0.0)
        accum += eff_w[:, None] * src_3d[yc, xc].astype(np.float64)
        w_sum += eff_w

    out = np.empty((len(px_xy), channels), dtype=np.float32)
    has_hit = w_sum > _NORM_EPS
    if bool(has_hit.any()):
        out[has_hit] = (accum[has_hit] / w_sum[has_hit, None]).astype(np.float32)
    if not bool(has_hit.all()):
        miss = ~has_hit
        xm = np.clip(np.floor(px_xy[miss, 0]).astype(np.intp), 0, width - 1)
        ym = np.clip(np.floor(px_xy[miss, 1]).astype(np.intp), 0, height - 1)
        out[miss] = bled_3d[ym, xm]
    return out


@dataclass(frozen=True, slots=True)
class _StitchState:
    dilated_mask: NDArray[np.bool_]
    mask_bool: NDArray[np.bool_]
    dist_to_mask: NDArray[np.float64]
    radius_f: float
    best_dist: NDArray[np.float64]
    sample_x: NDArray[np.float64]
    sample_y: NDArray[np.float64]


def _project_seam_pair(pair: _SeamHalfPair, state: _StitchState) -> None:
    height, width = state.dilated_mask.shape
    radius_f = state.radius_f
    e_a = pair.a1 - pair.a0
    len_a = float(np.linalg.norm(e_a))
    e_b = pair.b1 - pair.b0
    len_b = float(np.linalg.norm(e_b))
    if len_a <= _NORM_EPS or len_b <= _NORM_EPS:
        return
    t_a = e_a / len_a

    x_lo = max(0, math.floor(min(float(pair.a0[0]), float(pair.a1[0])) - radius_f - 1.0))
    x_hi = min(width, math.ceil(max(float(pair.a0[0]), float(pair.a1[0])) + radius_f + 1.0))
    y_lo = max(0, math.floor(min(float(pair.a0[1]), float(pair.a1[1])) - radius_f - 1.0))
    y_hi = min(height, math.ceil(max(float(pair.a0[1]), float(pair.a1[1])) + radius_f + 1.0))
    if x_lo >= x_hi or y_lo >= y_hi:
        return

    sub_dilated = state.dilated_mask[y_lo:y_hi, x_lo:x_hi]
    if not bool(sub_dilated.any()):
        return
    ly, lx = np.nonzero(sub_dilated)
    gx, gy = lx + x_lo, ly + y_lo
    qx, qy = gx.astype(np.float64) + 0.5, gy.astype(np.float64) + 0.5

    rel_x, rel_y = qx - float(pair.a0[0]), qy - float(pair.a0[1])
    d_out = rel_x * float(pair.n_out_a[0]) + rel_y * float(pair.n_out_a[1])
    t_clamped = np.clip((rel_x * float(t_a[0]) + rel_y * float(t_a[1])) / len_a, 0.0, 1.0)
    seg_dist = np.hypot(
        qx - (float(pair.a0[0]) + t_clamped * float(e_a[0])), qy - (float(pair.a0[1]) + t_clamped * float(e_a[1]))
    )

    cand = (
        (d_out > _OUTWARD_EPS)
        & (seg_dist <= radius_f + 0.5)
        & (seg_dist <= state.dist_to_mask[gy, gx] + _EDGE_OWNERSHIP_SLACK_PX)
        & (seg_dist < state.best_dist[gy, gx])
    )
    if not bool(cand.any()):
        return

    gx_c, gy_c = gx[cand], gy[cand]
    state.best_dist[gy_c, gx_c] = seg_dist[cand]
    t_c = t_clamped[cand]
    d_step = np.maximum(_MIN_INWARD_PX, np.maximum(d_out[cand], _MIN_INWARD_PX) * (len_b / len_a))
    base_bx = float(pair.b0[0]) + t_c * float(e_b[0])
    base_by = float(pair.b0[1]) + t_c * float(e_b[1])
    bx = base_bx + d_step * float(pair.n_in_b[0])
    by = base_by + d_step * float(pair.n_in_b[1])

    bxi = np.clip(np.floor(bx).astype(np.intp), 0, width - 1)
    byi = np.clip(np.floor(by).astype(np.intp), 0, height - 1)
    outside_b = ~state.mask_bool[byi, bxi]
    if bool(outside_b.any()):
        bx = np.where(outside_b, base_bx + _MIN_INWARD_PX * float(pair.n_in_b[0]), bx)
        by = np.where(outside_b, base_by + _MIN_INWARD_PX * float(pair.n_in_b[1]), by)
    state.sample_x[gy_c, gx_c] = bx
    state.sample_y[gy_c, gx_c] = by


def _gutter_distance_map(mask: NDArray[np.uint8], radius: int) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    height, width = mask.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nearest_xy = native.uv_bleed(np.stack([xx, yy], axis=-1), mask, radius=radius)
    dist_to_mask = np.hypot(
        nearest_xy[..., 0].astype(np.float64) - xx.astype(np.float64),
        nearest_xy[..., 1].astype(np.float64) - yy.astype(np.float64),
    )
    dilated_mask = (mask == 0) & (dist_to_mask > 0.0)
    return dist_to_mask, dilated_mask


def uv_bleed_seams(  # noqa: PLR0913
    pixels: NDArray[np.float32],
    mask: NDArray[np.uint8],
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    radius: int = 8,
    stitch_seams: bool = True,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Dilate island boundaries outward by `radius` pixels and optionally sample across 3D welded seams."""
    was_2d = pixels.ndim == _NDIM_2D
    height, width = int(pixels.shape[0]), int(pixels.shape[1])
    src_3d = pixels[..., None] if was_2d else pixels
    mask_bool = mask > 0

    if radius == 0 or not bool(mask_bool.any()):
        return pixels.copy(), {
            "pixels": radius,
            "stitch_seams": stitch_seams,
            "seam_edges": 0,
            "dilated_pixels": 0,
            "stitched_pixels": 0,
        }

    bled_raw = native.uv_bleed(pixels, mask, radius=radius)
    bled_3d = bled_raw[..., None].copy() if was_2d else bled_raw.copy()
    dist_to_mask, dilated_mask = _gutter_distance_map(mask, radius)
    dilated_pixels = int(np.count_nonzero(dilated_mask))

    stitched_pixels = 0
    unique_seams = 0
    if stitch_seams and dilated_pixels > 0:
        sizes = np.asarray(face_sizes, dtype=np.int64).reshape(-1)
        c_arr = np.asarray(corners, dtype=np.intp).reshape(-1)
        uv_arr = np.asarray(corner_uvs, dtype=np.float64).reshape(-1, _UV_DIM)
        half_pairs, unique_seams = _find_seam_half_pairs(sizes, c_arr, uv_arr, width, height)
        if half_pairs:
            state = _StitchState(
                dilated_mask=dilated_mask,
                mask_bool=mask_bool,
                dist_to_mask=dist_to_mask,
                radius_f=float(radius),
                best_dist=np.full((height, width), np.inf, dtype=np.float64),
                sample_x=np.full((height, width), -1.0, dtype=np.float64),
                sample_y=np.full((height, width), -1.0, dtype=np.float64),
            )
            for pair in half_pairs:
                _project_seam_pair(pair, state)
            stitched_mask = np.isfinite(state.best_dist)
            stitched_pixels = int(np.count_nonzero(stitched_mask))
            if stitched_pixels > 0:
                sy, sx = np.nonzero(stitched_mask)
                pts_b = np.column_stack([state.sample_x[sy, sx], state.sample_y[sy, sx]])
                bled_3d[sy, sx] = _sample_masked_bilinear(src_3d, bled_3d, mask_bool, pts_b)

    out_arr = bled_3d[..., 0] if was_2d else bled_3d
    return out_arr.astype(np.float32), {
        "pixels": radius,
        "stitch_seams": stitch_seams,
        "seam_edges": unique_seams,
        "dilated_pixels": dilated_pixels,
        "stitched_pixels": stitched_pixels,
    }
