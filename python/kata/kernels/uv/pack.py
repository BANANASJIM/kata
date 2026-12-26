"""Conservative 2D bitmap UV packing for arbitrary sub-boxes and mirror-symmetric layouts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.uv.islands import (
    AREA_EPS,
    IslandData,
    rotate_uvs_2d,
    tri_signed_areas_2d,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

_NORM_EPS = 1e-12
_SCALE_EPS = 1e-9
_RASTER_EDGE_EPS = -1e-9
_FFT_ZERO_THRESH = 0.5
_BINARY_STEPS = 12
_MIN_GRID = 64


@dataclass(frozen=True, slots=True)
class _GridSpec:
    grid_w: int
    grid_h: int
    cell_u: float
    cell_v: float
    pad_cells: int
    bx_left: int
    bx_right: int
    by: int


def _rasterize_scaled_tris(
    scaled: NDArray[np.float64],
    triangles: NDArray[np.intp],
    width: int,
    height: int,
) -> NDArray[np.bool_]:
    mask = np.zeros((height, width), dtype=bool)
    for t0, t1, t2 in triangles.tolist():
        p0, p1, p2 = scaled[t0], scaled[t1], scaled[t2]
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) < 0.0:
            p1, p2 = p2, p1
        x0 = max(0, math.floor(min(float(p0[0]), float(p1[0]), float(p2[0]))))
        x1 = min(width - 1, math.floor(max(float(p0[0]), float(p1[0]), float(p2[0]))))
        y0 = max(0, math.floor(min(float(p0[1]), float(p1[1]), float(p2[1]))))
        y1 = min(height - 1, math.floor(max(float(p0[1]), float(p1[1]), float(p2[1]))))
        if x0 > x1 or y0 > y1:
            continue
        cx0 = np.arange(x0, x1 + 1, dtype=np.float64)[None, :]
        cy0 = np.arange(y0, y1 + 1, dtype=np.float64)[:, None]
        inside = np.ones((y1 - y0 + 1, x1 - x0 + 1), dtype=bool)
        for a, b in ((p0, p1), (p1, p2), (p2, p0)):
            nx, ny = -(b[1] - a[1]), b[0] - a[0]
            sx = cx0 + (1.0 if nx >= 0.0 else 0.0)
            sy = cy0 + (1.0 if ny >= 0.0 else 0.0)
            inside &= (nx * (sx - a[0]) + ny * (sy - a[1])) >= _RASTER_EDGE_EPS
        mask[y0 : y1 + 1, x0 : x1 + 1] |= inside
    return mask


def _rasterize_island_mask(
    uvs: NDArray[np.float64],
    triangles: NDArray[np.intp],
    scale: float,
    spec: _GridSpec,
) -> NDArray[np.bool_] | None:
    if len(uvs) == 0:
        return None
    scaled = np.column_stack([uvs[:, 0] * (scale / spec.cell_u), uvs[:, 1] * (scale / spec.cell_v)])
    max_x, max_y = float(scaled[:, 0].max()), float(scaled[:, 1].max())
    if not (math.isfinite(max_x) and math.isfinite(max_y)):
        return None
    w, h = max(1, math.ceil(max_x)), max(1, math.ceil(max_y))
    if w > spec.grid_w or h > spec.grid_h:
        return None
    return _rasterize_scaled_tris(scaled, triangles, w, h)


def _dilate_canvas_inplace(canvas: NDArray[np.bool_], mask: NDArray[np.bool_], ox: int, oy: int, pad: int) -> None:
    """Blit `mask` at `(ox, oy)` into `canvas`, dilated by Chebyshev radius `pad`."""
    gh, gw = canvas.shape
    mh, mw = mask.shape
    if pad <= 0:
        canvas[oy : oy + mh, ox : ox + mw] |= mask
        return

    y0, y1 = max(0, oy - pad), min(gh, oy + mh + pad)
    x0, x1 = max(0, ox - pad), min(gw, ox + mw + pad)
    sub_h, sub_w = y1 - y0, x1 - x0
    tmp = np.zeros((sub_h, sub_w), dtype=np.int32)
    tmp[oy - y0 : oy - y0 + mh, ox - x0 : ox - x0 + mw] = mask.astype(np.int32)

    cs_x = np.pad(tmp, ((0, 0), (1, 0))).cumsum(axis=1)
    lo_x = np.maximum(0, np.arange(sub_w) - pad)
    hi_x = np.minimum(sub_w, np.arange(sub_w) + pad + 1)
    horiz = (cs_x[:, hi_x] - cs_x[:, lo_x]) > 0

    cs_y = np.pad(horiz.astype(np.int32), ((1, 0), (0, 0))).cumsum(axis=0)
    lo_y = np.maximum(0, np.arange(sub_h) - pad)
    hi_y = np.minimum(sub_h, np.arange(sub_h) + pad + 1)
    canvas[y0:y1, x0:x1] |= (cs_y[hi_y, :] - cs_y[lo_y, :]) > 0


def rasterize_world_island(
    canvas: NDArray[np.bool_],
    island: IslandData,
    bounds: tuple[float, float, float, float],
    pad_cells: int,
) -> None:
    """Blit an already-positioned island (in world UV coordinates) onto `canvas` with `pad_cells` dilation."""
    u0, v0, u1, v1 = bounds
    gh, gw = canvas.shape
    cell_u, cell_v = (u1 - u0) / float(gw), (v1 - v0) / float(gh)
    rel = np.column_stack([(island.uvs[:, 0] - u0) / cell_u, (island.uvs[:, 1] - v0) / cell_v])
    lo_x = max(0, math.floor(float(rel[:, 0].min())))
    lo_y = max(0, math.floor(float(rel[:, 1].min())))
    shifted = rel - np.array([float(lo_x), float(lo_y)], dtype=np.float64)
    w = min(gw - lo_x, max(1, math.ceil(float(shifted[:, 0].max()))))
    h = min(gh - lo_y, max(1, math.ceil(float(shifted[:, 1].max()))))
    if w <= 0 or h <= 0:
        return
    mask = _rasterize_scaled_tris(shifted, island.triangles, w, h)
    _dilate_canvas_inplace(canvas, mask, lo_x, lo_y, pad_cells)


def _find_placement(
    canvas: NDArray[np.bool_],
    mask: NDArray[np.bool_],
    border_x: tuple[int, int],
    border_y: tuple[int, int],
) -> tuple[int, int] | None:
    """Find collision-free `(ox, oy)` minimizing compact placement score, supporting concave nesting."""
    gh, gw = canvas.shape
    mh, mw = mask.shape
    x_min, x_max = border_x[0], gw - border_x[1] - mw
    y_min, y_max = border_y[0], gh - border_y[1] - mh
    if x_min > x_max or y_min > y_max:
        return None

    sat = np.pad(canvas.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    ys, xs = slice(y_min, y_max + 1), slice(x_min, x_max + 1)
    y_hi, x_hi = slice(y_min + mh, y_max + 1 + mh), slice(x_min + mw, x_max + 1 + mw)
    box_sum = sat[y_hi, x_hi] - sat[ys, x_hi] - sat[y_hi, xs] + sat[ys, xs]
    free_y, free_x = np.nonzero(box_sum == 0)
    if len(free_y) > 0:
        score = (free_y + y_min) + (free_x + x_min) + np.maximum(free_y + y_min + mh, free_x + x_min + mw)
        best = int(np.argmin(score))
        return int(free_x[best] + x_min), int(free_y[best] + y_min)

    # Concave nesting fallback via FFT cross-correlation verified with exact boolean `&`.
    fa = np.fft.rfft2(canvas.astype(np.float64), s=(gh, gw))
    kernel = np.zeros((gh, gw), dtype=np.float64)
    kernel[:mh, :mw] = mask.astype(np.float64)
    corr = np.fft.irfft2(fa * np.conj(np.fft.rfft2(kernel)), s=(gh, gw))
    cy, cx = np.nonzero(corr[y_min : y_max + 1, x_min : x_max + 1] < _FFT_ZERO_THRESH)
    if len(cy) == 0:
        return None
    scores = (cy + y_min) + (cx + x_min) + np.maximum(cy + y_min + mh, cx + x_min + mw)
    for idx in np.argsort(scores):
        ox, oy = int(cx[idx] + x_min), int(cy[idx] + y_min)
        if not bool((canvas[oy : oy + mh, ox : ox + mw] & mask).any()):
            return ox, oy
    return None


def _rotation_angles(rotation: str) -> list[float]:
    if rotation == "none":
        return [0.0]
    if rotation == "cardinal":
        return [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]
    return [k * (2.0 * math.pi / 16.0) for k in range(16)]


def _normalize_zero(uvs: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    shifted = uvs - uvs.min(axis=0)
    return shifted, shifted.max(axis=0)


def _binary_search_scale[T](s_hi: float, try_fn: object) -> tuple[float, T | None]:
    # Callable protocol avoided here via direct invocation on passed closure.
    fn = try_fn
    assert callable(fn)  # noqa: S101
    full: T | None = fn(s_hi)
    if full is not None:
        return s_hi, full
    best_scale = 0.0
    best_res: T | None = None
    lo, hi = 0.0, s_hi
    for _ in range(_BINARY_STEPS):
        mid = 0.5 * (lo + hi)
        if mid <= _SCALE_EPS:
            break
        attempt: T | None = fn(mid)
        if attempt is not None:
            best_scale, best_res = mid, attempt
            lo = mid
        else:
            hi = mid
    return best_scale, best_res


def _build_box_grid(
    bounds: tuple[float, float, float, float],
    *,
    margin: float,
    border_pad: float,
    grid_size: int,
) -> tuple[_GridSpec, float, float]:
    u0, v0, u1, v1 = bounds
    box_w, box_h = u1 - u0, v1 - v0
    if box_w <= 0.0 or box_h <= 0.0:
        message = f"uv_bounds must satisfy u0 < u1 and v0 < v1, got {bounds!r}"
        raise ValueError(message)
    if 2.0 * border_pad >= min(box_w, box_h):
        message = f"margin/padding ({border_pad}) exceeds available box size ({box_w:.4f} x {box_h:.4f})"
        raise ValueError(message)

    cell_uv = max(box_w, box_h) / float(grid_size)
    grid_w = max(_MIN_GRID, round(box_w / cell_uv))
    grid_h = max(_MIN_GRID, round(box_h / cell_uv))
    cell_u, cell_v = box_w / float(grid_w), box_h / float(grid_h)
    pad_cells = math.ceil(margin / min(cell_u, cell_v) + 1e-4) if margin > 0.0 else 0
    bx = math.ceil(border_pad / cell_u) if border_pad > 0.0 else 0
    by = math.ceil(border_pad / cell_v) if border_pad > 0.0 else 0
    avail_u = box_w - 2.0 * bx * cell_u
    avail_v = box_h - 2.0 * by * cell_v
    if avail_u <= max(cell_u, cell_v) or avail_v <= max(cell_u, cell_v):
        message = f"margin ({margin}) leaves no packable area in box {bounds!r}"
        raise ValueError(message)
    return _GridSpec(grid_w, grid_h, cell_u, cell_v, pad_cells, bx, bx, by), avail_u, avail_v


def _place_island_candidates(
    canvas: NDArray[np.bool_],
    island: IslandData,
    cands: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    spec: _GridSpec,
    scale_and_avail: tuple[float, float, float],
) -> tuple[int, int, NDArray[np.float64], NDArray[np.bool_]] | None:
    scale, avail_u, avail_v = scale_and_avail
    best_hit: tuple[int, int, int, NDArray[np.float64], NDArray[np.bool_]] | None = None
    for rot_uv, ext in cands:
        if float(ext[0]) * scale > avail_u + _NORM_EPS or float(ext[1]) * scale > avail_v + _NORM_EPS:
            continue
        mask = _rasterize_island_mask(rot_uv, island.triangles, scale, spec)
        if mask is None:
            continue
        pos = _find_placement(canvas, mask, (spec.bx_left, spec.bx_right), (spec.by, spec.by))
        if pos is None:
            continue
        ox, oy = pos
        score = oy + ox + max(oy + mask.shape[0], ox + mask.shape[1])
        if best_hit is None or score < best_hit[0]:
            best_hit = (score, ox, oy, rot_uv, mask)
    return None if best_hit is None else (best_hit[1], best_hit[2], best_hit[3], best_hit[4])


def pack_islands_in_box(  # noqa: PLR0913
    islands: list[IslandData],
    bounds: tuple[float, float, float, float],
    *,
    margin: float = 0.004,
    rotation: str = "none",
    grid_size: int = 512,
    border_pad: float | None = None,
    preoccupied: NDArray[np.bool_] | None = None,
    max_scale: float | None = None,
) -> float:
    """Pack `islands` isotropically inside `bounds = (u0, v0, u1, v1)` with exact `margin` gap."""
    if not islands:
        return 1.0
    b_pad = margin if border_pad is None else border_pad
    spec, avail_u, avail_v = _build_box_grid(bounds, margin=margin, border_pad=b_pad, grid_size=grid_size)
    angles = _rotation_angles(rotation)
    candidates = [[_normalize_zero(rotate_uvs_2d(isl.uvs, ang)) for ang in angles] for isl in islands]
    order = sorted(
        range(len(islands)),
        key=lambda i: max(float(candidates[i][0][1][0]), float(candidates[i][0][1][1])),
        reverse=True,
    )

    total_area = sum(max(isl.area_2d, AREA_EPS) for isl in islands)
    s_hi = math.sqrt((avail_u * avail_v) / max(total_area, AREA_EPS))
    for cands in candidates:
        per_isl = max(
            min(avail_u / max(float(ext[0]), _NORM_EPS), avail_v / max(float(ext[1]), _NORM_EPS)) for _, ext in cands
        )
        s_hi = min(s_hi, per_isl)
    if max_scale is not None:
        s_hi = min(s_hi, max_scale)

    def _try_scale(scale: float) -> list[tuple[int, NDArray[np.float64], int, int]] | None:
        if preoccupied is not None and preoccupied.shape == (spec.grid_h, spec.grid_w):
            canvas = preoccupied.copy()
        else:
            canvas = np.zeros((spec.grid_h, spec.grid_w), dtype=bool)
        placed: list[tuple[int, NDArray[np.float64], int, int]] = []
        for idx in order:
            hit = _place_island_candidates(canvas, islands[idx], candidates[idx], spec, (scale, avail_u, avail_v))
            if hit is None:
                return None
            ox, oy, rot_uv, mask = hit
            _dilate_canvas_inplace(canvas, mask, ox, oy, spec.pad_cells)
            placed.append((idx, rot_uv, ox, oy))
        return placed

    best_scale, best_placed = _binary_search_scale(s_hi, _try_scale)
    if best_placed is None:
        message = f"could not pack {len(islands)} island(s) into box {bounds!r} with margin {margin}"
        raise ValueError(message)

    u0, v0 = bounds[0], bounds[1]
    for idx, rot_uv, ox, oy in best_placed:
        islands[idx].uvs = np.column_stack(
            [u0 + ox * spec.cell_u + rot_uv[:, 0] * best_scale, v0 + oy * spec.cell_v + rot_uv[:, 1] * best_scale]
        )
        islands[idx].area_2d = float(
            np.maximum(tri_signed_areas_2d(islands[idx].uvs, islands[idx].triangles), 0.0).sum()
        )
    return best_scale


@dataclass(frozen=True, slots=True)
class _SymPackData:
    center_islands: list[IslandData]
    center_prep: list[tuple[NDArray[np.float64], float, float]]
    left_islands: list[IslandData]
    left_prep: list[tuple[NDArray[np.float64], NDArray[np.float64]]]
    center_order: list[int]
    left_order: list[int]


def _symmetric_grid_and_upper_scale(
    data: _SymPackData,
    *,
    bounds: tuple[float, float, float, float],
    margin: float,
    grid_size: int,
) -> tuple[_GridSpec, tuple[float, float, float], float]:
    u0, v0, u1, v1 = bounds
    half_w, box_h = 0.5 * (u1 - u0), v1 - v0
    if 2.0 * margin >= min(2.0 * half_w, box_h):
        message = f"margin ({margin}) exceeds available symmetric box size"
        raise ValueError(message)

    grid_h = max(_MIN_GRID, grid_size)
    cell_v = box_h / float(grid_h)
    grid_w = max(_MIN_GRID // 2, round(half_w / cell_v))
    cell_u = half_w / float(grid_w)
    pad_cells = math.ceil(margin / min(cell_u, cell_v) + 1e-4) if margin > 0.0 else 0
    half_pad_x = math.ceil(0.5 * margin / cell_u + 1e-4) if margin > 0.0 else 0
    bx_right = math.ceil(margin / cell_u) if margin > 0.0 else 0
    by = math.ceil(margin / cell_v) if margin > 0.0 else 0
    spec = _GridSpec(grid_w, grid_h, cell_u, cell_v, pad_cells, half_pad_x, bx_right, by)

    avail_u_center = half_w - bx_right * cell_u
    avail_u_side = half_w - (half_pad_x + bx_right) * cell_u
    avail_v = box_h - 2.0 * by * cell_v
    total_half_area = sum(0.5 * max(isl.area_2d, AREA_EPS) for isl in data.center_islands) + sum(
        max(isl.area_2d, AREA_EPS) for isl in data.left_islands
    )
    s_hi = math.sqrt((half_w * avail_v) / max(total_half_area, AREA_EPS))
    for _, half_u, span_v in data.center_prep:
        s_hi = min(s_hi, avail_u_center / max(half_u, _NORM_EPS), avail_v / max(span_v, _NORM_EPS))
    for _, ext in data.left_prep:
        s_hi = min(s_hi, avail_u_side / max(float(ext[0]), _NORM_EPS), avail_v / max(float(ext[1]), _NORM_EPS))
    if data.center_prep:
        avail_cv = avail_v - max(0, len(data.center_prep) - 1) * margin
        if avail_cv <= 0.0:
            message = "too many center islands to fit vertically with requested margin"
            raise ValueError(message)
        s_hi = min(s_hi, avail_cv / max(sum(item[2] for item in data.center_prep), _NORM_EPS))
    return spec, (avail_u_center, avail_u_side, avail_v), s_hi


def _place_center_half_stack(
    canvas: NDArray[np.bool_],
    data: _SymPackData,
    scale: float,
    spec: _GridSpec,
    avail_u_center: float,
) -> list[tuple[int, int]] | None:
    center_pos: list[tuple[int, int]] = []
    cursor_y = spec.by
    for idx in data.center_order:
        shifted, half_u, _span_v = data.center_prep[idx]
        if half_u * scale > avail_u_center + _NORM_EPS:
            return None
        clipped = np.column_stack([np.maximum(shifted[:, 0], 0.0), shifted[:, 1]])
        mask = _rasterize_island_mask(clipped, data.center_islands[idx].triangles, scale, spec)
        if mask is None:
            return None
        mh, mw = mask.shape
        fits = cursor_y + mh <= spec.grid_h - spec.by and mw <= spec.grid_w - spec.bx_right
        if not fits or bool((canvas[cursor_y : cursor_y + mh, 0:mw] & mask).any()):
            return None
        _dilate_canvas_inplace(canvas, mask, 0, cursor_y, spec.pad_cells)
        center_pos.append((idx, cursor_y))
        cursor_y += mh + spec.pad_cells
    return center_pos


def _try_pack_half_canvas(
    data: _SymPackData,
    scale: float,
    spec: _GridSpec,
    limits: tuple[float, float, float],
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]]] | None:
    avail_u_center, avail_u_side, avail_v = limits
    canvas = np.zeros((spec.grid_h, spec.grid_w), dtype=bool)
    center_pos = _place_center_half_stack(canvas, data, scale, spec, avail_u_center)
    if center_pos is None:
        return None

    left_pos: list[tuple[int, int, int]] = []
    for idx in data.left_order:
        norm_uv, ext = data.left_prep[idx]
        if float(ext[0]) * scale > avail_u_side + _NORM_EPS or float(ext[1]) * scale > avail_v + _NORM_EPS:
            return None
        mask = _rasterize_island_mask(norm_uv, data.left_islands[idx].triangles, scale, spec)
        if mask is None:
            return None
        pos = _find_placement(canvas, mask, (spec.bx_left, spec.bx_right), (spec.by, spec.by))
        if pos is None:
            return None
        ox, oy = pos
        _dilate_canvas_inplace(canvas, mask, ox, oy, spec.pad_cells)
        left_pos.append((idx, ox, oy))
    return center_pos, left_pos


def pack_symmetric_islands(  # noqa: PLR0913
    center_islands: list[IslandData],
    left_islands: list[IslandData],
    right_islands: list[IslandData],
    unpaired_islands: list[IslandData],
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    *,
    margin: float = 0.004,
    grid_size: int = 512,
) -> float:
    """Pack center islands on `u_mid` and `.L`/`.R` pairs symmetrically across `u_mid` with zero overlap."""
    center_prep = [
        (
            shifted := np.column_stack([isl.uvs[:, 0], isl.uvs[:, 1] - float(isl.uvs[:, 1].min())]),
            float(np.abs(shifted[:, 0]).max()),
            float(shifted[:, 1].max()),
        )
        for isl in center_islands
    ]
    left_prep = [_normalize_zero(isl.uvs) for isl in left_islands]
    center_order = sorted(range(len(center_islands)), key=lambda i: center_prep[i][2], reverse=True)
    left_order = sorted(
        range(len(left_islands)),
        key=lambda i: max(float(left_prep[i][1][0]), float(left_prep[i][1][1])),
        reverse=True,
    )

    sym_data = _SymPackData(center_islands, center_prep, left_islands, left_prep, center_order, left_order)
    spec, limits, s_hi = _symmetric_grid_and_upper_scale(sym_data, bounds=bounds, margin=margin, grid_size=grid_size)

    def _try(scale: float) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]]] | None:
        return _try_pack_half_canvas(sym_data, scale, spec, limits)

    best_scale, best_layout = _binary_search_scale(s_hi, _try)
    if best_layout is None:
        message = f"could not pack symmetric islands into {bounds!r} with margin {margin}"
        raise ValueError(message)

    u0, v0, u1, _v1 = bounds
    u_mid = 0.5 * (u0 + u1)
    center_pos, left_pos = best_layout
    for idx, oy in center_pos:
        shifted = center_prep[idx][0]
        center_islands[idx].uvs = np.column_stack(
            [u_mid + shifted[:, 0] * best_scale, v0 + oy * spec.cell_v + shifted[:, 1] * best_scale]
        )
        center_islands[idx].area_2d = float(
            np.maximum(tri_signed_areas_2d(center_islands[idx].uvs, center_islands[idx].triangles), 0.0).sum()
        )

    for idx, ox, oy in left_pos:
        norm_uv = left_prep[idx][0]
        left_islands[idx].uvs = np.column_stack(
            [u_mid + ox * spec.cell_u + norm_uv[:, 0] * best_scale, v0 + oy * spec.cell_v + norm_uv[:, 1] * best_scale]
        )
        left_islands[idx].area_2d = float(
            np.maximum(tri_signed_areas_2d(left_islands[idx].uvs, left_islands[idx].triangles), 0.0).sum()
        )
        if idx < len(right_islands):
            uv_r = right_islands[idx].uvs
            pre_l_min_u, pre_l_min_v = float(-uv_r[:, 0].max()), float(uv_r[:, 1].min())
            u_r_world = 2.0 * u_mid - (u_mid + ox * spec.cell_u + (-uv_r[:, 0] - pre_l_min_u) * best_scale)
            v_r_world = v0 + oy * spec.cell_v + (uv_r[:, 1] - pre_l_min_v) * best_scale
            right_islands[idx].uvs = np.column_stack([u_r_world, v_r_world])
            right_islands[idx].area_2d = float(
                np.maximum(tri_signed_areas_2d(right_islands[idx].uvs, right_islands[idx].triangles), 0.0).sum()
            )

    if unpaired_islands:
        full_w = max(_MIN_GRID, round((u1 - u0) / spec.cell_v))
        full_canvas = np.zeros((spec.grid_h, full_w), dtype=bool)
        for isl in (*center_islands, *left_islands, *right_islands):
            rasterize_world_island(full_canvas, isl, bounds, spec.pad_cells)
        pack_islands_in_box(
            unpaired_islands, bounds, margin=margin, rotation="none", grid_size=grid_size, preoccupied=full_canvas
        )
    return best_scale
