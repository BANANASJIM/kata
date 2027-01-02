"""Cross-seam texture bleed / dilation across 3D welded UV seam edges."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.uv.islands import face_starts, tri_signed_areas_2d, uv_edge_links, uv_face_labels

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_NORM_EPS = 1e-12
_OUTWARD_EPS = -1e-6
_NDIM_2D = 2
_EDGE_OWNERSHIP_SLACK_PX = 0.75
_MIN_INWARD_PX = 0.5


@dataclass(frozen=True, slots=True)
class _SeamHalfPair:
    """Directed seam edge `a0 -> a1` (in pixel space) mapped to opposing seam edge `b0 -> b1`."""

    island_a: int
    island_b: int
    a0: NDArray[np.float64]
    a1: NDArray[np.float64]
    n_out_a: NDArray[np.float64]
    b0: NDArray[np.float64]
    b1: NDArray[np.float64]
    n_in_b: NDArray[np.float64]


def _outward_normal(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    winding: float,
) -> NDArray[np.float64] | None:
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length <= _NORM_EPS or winding == 0:
        return None
    return np.array([-d[1], d[0]], dtype=np.float64) * (winding / length)


def _find_seam_half_pairs(
    face_sizes: NDArray[np.int64],
    corners: NDArray[np.intp],
    corner_uvs: NDArray[np.float64],
    triangles: NDArray[np.uint32],
    size: tuple[int, int],
) -> tuple[list[_SeamHalfPair], int, NDArray[np.float32]]:
    """Identify all 3D-welded edges whose corner UVs are split across a seam."""
    starts = face_starts(face_sizes)
    links, seams = uv_edge_links(face_sizes, starts, corners, corner_uvs)
    labels = uv_face_labels(len(face_sizes), links)
    owners = native.uv_bake_attribute(corner_uvs, np.repeat(labels, face_sizes), triangles, *size, bleed_radius=0)
    scale = np.array(size, dtype=np.float64)
    areas = tri_signed_areas_2d(corner_uvs, triangles.astype(np.intp))
    winding = np.sign(np.add.reduceat(areas, face_starts(face_sizes - 2)))

    pairs: list[_SeamHalfPair] = []
    for f0, e0, f1, e1 in seams:
        a, b = int(labels[f0]), int(labels[f1])
        s0, sz0 = int(starts[f0]), int(face_sizes[f0])
        s1, sz1 = int(starts[f1]), int(face_sizes[f1])
        uv_a0, uv_a1 = corner_uvs[s0 + e0], corner_uvs[s0 + (e0 + 1) % sz0]
        uv_b1, uv_b0 = corner_uvs[s1 + e1], corner_uvs[s1 + (e1 + 1) % sz1]
        a0_px, a1_px = uv_a0 * scale, uv_a1 * scale
        b0_px, b1_px = uv_b0 * scale, uv_b1 * scale
        n_out_a = _outward_normal(a0_px, a1_px, winding[f0])
        n_out_b = _outward_normal(b1_px, b0_px, winding[f1])
        if n_out_a is not None and n_out_b is not None:
            pairs.append(_SeamHalfPair(a, b, a0_px, a1_px, n_out_a, b0_px, b1_px, -n_out_b))
            pairs.append(_SeamHalfPair(b, a, b0_px, b1_px, n_out_b, a0_px, a1_px, -n_out_a))
    return pairs, len(seams), owners


def _sample_masked_bilinear(
    src_3d: NDArray[np.float32],
    owners: NDArray[np.float32],
    island: int,
    px_xy: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
    """Renormalize the bilinear weights over texels belonging to the paired island."""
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
        eff_w = np.where(owners[yc, xc] == island, w, 0.0)
        accum += eff_w[:, None] * src_3d[yc, xc].astype(np.float64)
        w_sum += eff_w

    hit = w_sum > _NORM_EPS
    return hit, (accum[hit] / w_sum[hit, None]).astype(np.float32)


@dataclass(frozen=True, slots=True)
class _StitchState:
    owners: NDArray[np.float32]
    gutter_owners: NDArray[np.float32]
    dist_to_mask: NDArray[np.float32]
    radius_f: float
    best_dist: NDArray[np.float64]
    source: NDArray[np.float32]
    output: NDArray[np.float32]


def _project_seam_pair(pair: _SeamHalfPair, state: _StitchState) -> None:
    height, width = state.owners.shape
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

    sub_dilated = state.gutter_owners[y_lo:y_hi, x_lo:x_hi] == pair.island_a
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
    t_c = t_clamped[cand]
    d_step = np.maximum(_MIN_INWARD_PX, np.maximum(d_out[cand], _MIN_INWARD_PX) * (len_b / len_a))
    base_bx = float(pair.b0[0]) + t_c * float(e_b[0])
    base_by = float(pair.b0[1]) + t_c * float(e_b[1])
    bx = base_bx + d_step * float(pair.n_in_b[0])
    by = base_by + d_step * float(pair.n_in_b[1])

    bxi = np.clip(np.floor(bx).astype(np.intp), 0, width - 1)
    byi = np.clip(np.floor(by).astype(np.intp), 0, height - 1)
    outside_b = state.owners[byi, bxi] != pair.island_b
    if bool(outside_b.any()):
        bx = np.where(outside_b, base_bx + _MIN_INWARD_PX * float(pair.n_in_b[0]), bx)
        by = np.where(outside_b, base_by + _MIN_INWARD_PX * float(pair.n_in_b[1]), by)
    hit, colors = _sample_masked_bilinear(state.source, state.owners, pair.island_b, np.column_stack([bx, by]))
    state.best_dist[gy_c[hit], gx_c[hit]] = seg_dist[cand][hit]
    state.output[gy_c[hit], gx_c[hit]] = colors


def uv_bleed_seams(  # noqa: PLR0913
    pixels: NDArray[np.float32],
    triangles: NDArray[np.uint32],
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    radius: int = 8,
    stitch_seams: bool = True,
    coverage_mask: NDArray[np.uint8] | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Dilate island boundaries outward by `radius` pixels and optionally sample across 3D welded seams."""
    was_2d = pixels.ndim == _NDIM_2D
    height, width = int(pixels.shape[0]), int(pixels.shape[1])
    src_3d = pixels[..., None] if was_2d else pixels
    cov_mask: NDArray[np.uint8] | None = None
    if coverage_mask is not None:
        cov_mask = (np.asarray(coverage_mask) != 0).astype(np.uint8)
        if cov_mask.shape != (height, width):
            message = f"coverage_mask shape {cov_mask.shape} does not match image {(height, width)}"
            raise ValueError(message)

    pairs: list[_SeamHalfPair] = []
    unique_seams = 0
    if stitch_seams and radius:
        pairs, unique_seams, owners = _find_seam_half_pairs(
            np.asarray(face_sizes, dtype=np.int64),
            np.asarray(corners, dtype=np.intp),
            np.asarray(corner_uvs, dtype=np.float64),
            triangles,
            (width, height),
        )
        owner_mask = (owners > 0).astype(np.uint8)
    else:
        owner_mask = native.uv_mask(corner_uvs, triangles, width, height) if cov_mask is None else cov_mask

    # One Voronoi lookup seeds base dilation (from caller's supersampled coverage_mask when provided).
    base_mask = owner_mask if cov_mask is None else cov_mask
    yy, xx = np.indices(base_mask.shape, dtype=np.float32)
    nearest = native.uv_bleed(np.stack([xx, yy], axis=-1), base_mask, radius=radius)
    dist = np.hypot(nearest[..., 0] - xx, nearest[..., 1] - yy)
    nx, ny = nearest.astype(np.intp).transpose(2, 0, 1)
    output = src_3d[ny, nx]
    stitched_pixels = 0
    if pairs:
        if cov_mask is None:
            sample_owners = owners
            owner_dist = dist
            gutter_owners = np.where(dist > 0, owners[ny, nx], 0)
        else:
            sample_owners = np.where(cov_mask != 0, owners, np.float32(0.0))
            owner_nearest = native.uv_bleed(np.stack([xx, yy], axis=-1), owner_mask, radius=radius)
            owner_dist = np.hypot(owner_nearest[..., 0] - xx, owner_nearest[..., 1] - yy)
            owner_x, owner_y = owner_nearest.astype(np.intp).transpose(2, 0, 1)
            gutter_owners = np.where((cov_mask == 0) & (owner_dist > 0), owners[owner_y, owner_x], 0)
        state = _StitchState(
            sample_owners,
            gutter_owners,
            owner_dist,
            float(radius),
            np.full(base_mask.shape, np.inf),
            src_3d,
            output,
        )
        for pair in pairs:
            _project_seam_pair(pair, state)
        stitched_pixels = int(np.count_nonzero(np.isfinite(state.best_dist)))

    return (output[..., 0] if was_2d else output), {
        "bleed_px": radius,
        "stitch_seams": stitch_seams,
        "seam_edges": unique_seams,
        "dilated_pixels": int(np.count_nonzero(dist)),
        "stitched_pixels": stitched_pixels,
    }
