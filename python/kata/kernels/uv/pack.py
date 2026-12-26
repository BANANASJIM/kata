"""Conservative 2D bitmap UV packing for arbitrary sub-boxes and mirror-symmetric layouts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.uv.islands import (
    AREA_EPS,
    rotate_uvs_2d,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.uv.islands import IslandData

_NORM_EPS = 1e-12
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
    bx: int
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


def _rasterize_pin(
    canvas: NDArray[np.bool_],
    island: IslandData,
    bounds: Box,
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

    if not (canvas[y_min : y_min + mh, x_min : x_min + mw] & mask).any():
        return x_min, y_min

    sat = np.pad(canvas.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    ys, xs = slice(y_min, y_max + 1), slice(x_min, x_max + 1)
    y_hi, x_hi = slice(y_min + mh, y_max + 1 + mh), slice(x_min + mw, x_max + 1 + mw)
    box_sum = sat[y_hi, x_hi] - sat[ys, x_hi] - sat[y_hi, xs] + sat[ys, xs]
    free_y, free_x = np.nonzero(box_sum == 0)
    if len(free_y) > 0:
        score = (free_y + y_min) + (free_x + x_min) + np.maximum(free_y + y_min + mh, free_x + x_min + mw)
        best = int(np.argmin(score))
        return int(free_x[best] + x_min), int(free_y[best] + y_min)

    if mask.all() or canvas.all():
        return None
    return _nest_concave(canvas, mask, (x_min, y_min, x_max, y_max))


def _nest_concave(canvas: NDArray[np.bool_], mask: NDArray[np.bool_], offsets: _Window) -> tuple[int, int] | None:
    """Find candidates by FFT cross-correlation and verify with exact boolean intersection."""
    x_min, y_min, x_max, y_max = offsets
    gh, gw = canvas.shape
    mh, mw = mask.shape
    fa = np.fft.rfft2(canvas.astype(np.float64), s=(gh, gw))
    kernel = np.zeros((gh, gw), dtype=np.float64)
    kernel[:mh, :mw] = mask.astype(np.float64)
    corr = np.fft.irfft2(fa * np.conj(np.fft.rfft2(kernel)), s=(gh, gw))
    cy, cx = np.nonzero(corr[y_min : y_max + 1, x_min : x_max + 1] < _FFT_ZERO_THRESH)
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


type Box = tuple[float, float, float, float]
type _Window = tuple[int, int, int, int]
type _Placement = tuple[IslandData, NDArray[np.float64]]


@dataclass(frozen=True, slots=True)
class PackItem:
    island: IslandData
    dock: Box | None = None
    centered: bool = False
    partner: IslandData | None = None


@dataclass(frozen=True, slots=True)
class _Candidate:
    island: IslandData
    uv: NDArray[np.float64]
    partner: _Placement | None = None


@dataclass(frozen=True, slots=True)
class _Hit:
    placement: _Placement
    mask: NDArray[np.bool_]
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class _Job:
    candidates: list[_Candidate]
    window: _Window
    centered: bool
    max_scale: float


def _build_box_grid(
    bounds: Box,
    *,
    margin: float,
    grid_size: int,
) -> _GridSpec:
    u0, v0, u1, v1 = bounds
    box_w, box_h = u1 - u0, v1 - v0
    if box_w <= 0.0 or box_h <= 0.0:
        message = f"uv_bounds must satisfy u0 < u1 and v0 < v1, got {bounds!r}"
        raise ValueError(message)
    if 2.0 * margin >= min(box_w, box_h):
        message = f"margin/padding ({margin}) exceeds available box size ({box_w:.4f} x {box_h:.4f})"
        raise ValueError(message)

    cell_uv = max(box_w, box_h) / float(grid_size)
    grid_w = max(_MIN_GRID, round(box_w / cell_uv))
    grid_w += grid_w % 2
    grid_h = max(_MIN_GRID, round(box_h / cell_uv))
    cell_u, cell_v = box_w / float(grid_w), box_h / float(grid_h)
    pad_cells = math.ceil(margin / min(cell_u, cell_v) + 1e-4)
    bx = math.ceil(margin / cell_u)
    by = math.ceil(margin / cell_v)
    avail_u = box_w - 2.0 * bx * cell_u
    avail_v = box_h - 2.0 * by * cell_v
    if avail_u <= max(cell_u, cell_v) or avail_v <= max(cell_u, cell_v):
        message = f"margin ({margin}) leaves no packable area in box {bounds!r}"
        raise ValueError(message)
    return _GridSpec(grid_w, grid_h, cell_u, cell_v, pad_cells, bx, by)


def _window(item: PackItem, spec: _GridSpec, margin: float) -> _Window:
    x0, y0, x1, y1 = spec.bx, spec.by, spec.grid_w - spec.bx, spec.grid_h - spec.by
    if item.dock is not None:
        u0, v0, u1, v1 = item.dock
        inset = margin * 0.5
        x0, y0 = math.ceil((u0 + inset) / spec.cell_u), math.ceil((v0 + inset) / spec.cell_v)
        x1, y1 = math.floor((u1 - inset) / spec.cell_u), math.floor((v1 - inset) / spec.cell_v)
    if item.partner is not None:
        mid = spec.grid_w // 2
        x0, x1 = max(x0 - mid, (spec.pad_cells + 1) // 2), x1 - mid
    if x1 <= x0 or y1 <= y0:
        message = f"no space to pack island in {item.dock!r} with margin {margin} at this grid size"
        raise ValueError(message)
    return x0, y0, x1, y1


def _prepare_job(item: PackItem, spec: _GridSpec, margin: float, angles: list[float]) -> _Job:
    window = _window(item, spec, margin)
    x0, y0, x1, y1 = window
    available = np.array([x1 - x0, y1 - y0])
    cell = np.array([spec.cell_u, spec.cell_v])
    partner = None
    if item.partner is not None:
        reflected = item.partner.uvs * [-1, 1]
        partner = (item.partner, (reflected - reflected.min(axis=0)) / cell)

    candidates: list[_Candidate] = []
    max_scale = 0.0
    for angle in angles:
        uv = rotate_uvs_2d(item.island.uvs, angle) / cell
        uv[:, 1] -= uv[:, 1].min()
        if not item.centered:
            uv[:, 0] -= uv[:, 0].min()
        extent = uv.max(axis=0)
        if item.centered:
            extent[0] = 2 * np.abs(uv[:, 0]).max()
        if partner is not None:
            extent = np.maximum(extent, partner[1].max(axis=0))
        max_scale = max(max_scale, float(np.min(available / np.maximum(extent, _NORM_EPS))))
        candidates.append(_Candidate(item.island, uv, partner))
    return _Job(candidates, window, item.centered, max_scale)


def _mask(island: IslandData, scaled: NDArray[np.float64]) -> NDArray[np.bool_]:
    w, h = np.maximum(1, np.ceil(scaled.max(axis=0))).astype(np.intp)
    return _rasterize_scaled_tris(scaled, island.triangles, int(w), int(h))


def _place_candidate(
    canvas: NDArray[np.bool_], candidate: _Candidate, job: _Job, scale: float
) -> tuple[int, list[_Hit]] | None:
    x0, y0, x1, y1 = job.window
    scaled = candidate.uv * scale
    if job.centered:
        scaled[:, 0] += canvas.shape[1] // 2
        x0 = math.floor(float(scaled[:, 0].min()))
        scaled[:, 0] -= x0
        x1 = x0 + math.ceil(float(scaled[:, 0].max()))
    if np.any(scaled.max(axis=0) > [x1 - x0, y1 - y0]):
        return None
    mask = _mask(candidate.island, scaled)
    footprint = mask
    if candidate.partner is not None:
        # Fold both obstacles and footprints onto the same half before choosing a shared offset.
        mid = canvas.shape[1] // 2
        canvas = canvas[:, mid:] | canvas[:, :mid][:, ::-1]
        right, reflected = candidate.partner
        other = _mask(right, reflected * scale)
        footprint = np.zeros(np.maximum(mask.shape, other.shape), dtype=bool)
        for half in (mask, other):
            footprint[: half.shape[0], : half.shape[1]] |= half
    pos = _find_placement(canvas, footprint, (x0, canvas.shape[1] - x1), (y0, canvas.shape[0] - y1))
    if pos is None:
        return None
    ox, oy = pos
    score = oy + ox + max(oy + footprint.shape[0], ox + footprint.shape[1])
    if candidate.partner is None:
        return score, [_Hit((candidate.island, scaled + pos), mask, ox, oy)]
    left_uv = scaled + np.array([mid + ox, oy])
    right_uv = (reflected * scale + pos) * (-1, 1) + (mid, 0)
    return score, [
        _Hit((candidate.island, left_uv), mask, mid + ox, oy),
        _Hit((right, right_uv), other[:, ::-1], mid - ox - other.shape[1], oy),
    ]


def _try_layout(jobs: list[_Job], occupied: NDArray[np.bool_], pad: int, scale: float) -> list[_Placement] | None:
    canvas = occupied.copy()
    placed: list[_Placement] = []
    for job in jobs:
        hits = (_place_candidate(canvas, candidate, job, scale) for candidate in job.candidates)
        best = min((hit for hit in hits if hit is not None), key=lambda hit: hit[0], default=None)
        if best is None:
            return None
        for hit in best[1]:
            _dilate_canvas_inplace(canvas, hit.mask, hit.x, hit.y, pad)
            placed.append(hit.placement)
    return placed


def pack_islands_in_box(  # noqa: PLR0913
    items: list[PackItem],
    bounds: Box,
    *,
    margin: float,
    grid_size: int,
    rotation: str = "none",
    pinned: Sequence[IslandData] = (),
) -> None:
    """Find one feasible scale for all movable islands, committing only a complete layout."""
    if not items:
        return
    spec = _build_box_grid(bounds, margin=margin, grid_size=grid_size)
    occupied = np.zeros((spec.grid_h, spec.grid_w), dtype=bool)
    for pin in pinned:
        _rasterize_pin(occupied, pin, bounds, spec.pad_cells)

    angles = _rotation_angles(rotation)
    items.sort(
        key=lambda it: (it.dock is None, not it.centered, it.partner is None, -np.ptp(it.island.uvs, axis=0).max())
    )
    jobs = [_prepare_job(item, spec, margin, angles) for item in items]
    total_area = sum(it.island.area_2d + (it.partner.area_2d if it.partner is not None else 0.0) for it in items)
    upper = min(job.max_scale for job in jobs)
    upper = min(upper, math.sqrt((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) / max(total_area, AREA_EPS)))
    layout = _try_layout(jobs, occupied, spec.pad_cells, upper)
    if layout is None:
        lower = 0.0
        for _ in range(_BINARY_STEPS):
            scale = (lower + upper) * 0.5
            trial = _try_layout(jobs, occupied, spec.pad_cells, scale)
            if trial is None:
                upper = scale
            else:
                lower, layout = scale, trial
    if layout is None:
        message = f"could not pack islands into box {bounds!r} with margin {margin}"
        raise ValueError(message)
    for island, uv in layout:
        island.uvs = uv * [spec.cell_u, spec.cell_v] + bounds[:2]
