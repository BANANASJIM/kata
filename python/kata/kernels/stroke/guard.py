"""Shared clearance smoothing, triangle-crossing depth, and self-fold guards for strokes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.native.mesh import intersecting_faces, intersection_segments
from kata.kernels.stroke.line import REST, XYZ, Surface, unit

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

type Array = NDArray[np.float64]

# Extra safety headroom above `_OVER` so f32 roundoff keeps zero crossings and zero touches.
HEADROOM = 1.5
# Maximum clearance slope along a strip (dz / ds) so localized lifts never shear a thick strip into itself.
MAX_SLOPE = 0.25
# Quadratic arc trajectory samples w in (0, 1) where arc weight is 4 * w * (1 - w).
ARC_WEIGHTS = (0.125, 0.25, 0.375, 0.5, 0.625, 0.7, 0.75, 0.8, 0.85, 0.9)
# Sample weights along each single pose, including late closure (last tenth).
CLOSURE_WEIGHTS = (0.25, 0.5, 0.75, 0.9, 1.0)
_MIN_MIX = 2
_AXIS_DOT_LIMIT = 0.9
_DET_EPS = 1e-12
_CLIP_EPS = 1e-15
_TRI_CORNERS = 3
_AREA_EPS = 1e-14
_FOLD_DOT = -0.5
_CREASES_COS = 0.95
_EDGE_EPS = 1e-9
_MIN_GRID = 2
_MIN_CLOSED_COLS = 4
_MAX_CUT_PASSES = 64
_LOCAL_GUARD_ROUNDS = 5


def _cap_triangles(rows: int, cols: int) -> NDArray[np.uint32]:
    """Start and end ladder-cap triangles matching `sheets.rs` for a closed `(rows, cols)` ring."""
    half = cols // 2
    row_end = (rows - 1) * cols
    caps: list[list[int]] = []
    for j in range(max(0, half - 1)):
        f0, f1 = j, j + 1
        b1, b0 = cols - 2 - j, cols - 1 - j
        caps.extend(
            [
                [f0, f1, b1],
                [f0, b1, b0],
                [row_end + f0, row_end + b1, row_end + f1],
                [row_end + f0, row_end + b0, row_end + b1],
            ]
        )
    if cols % 2 == 1:
        f_last, mid, b_last = half - 1, half, half + 1
        caps.extend([[f_last, mid, b_last], [row_end + f_last, row_end + b_last, row_end + mid]])
    return np.asarray(caps, dtype=np.uint32) if caps else np.empty((0, 3), dtype=np.uint32)


def grid_triangles(states: Mapping[str, Array], *, closed: bool) -> NDArray[np.uint32]:
    """Non-degenerate triangle indices matching `sheets` triangulation over a `(rows, cols, 3)` grid."""
    rest = states[REST]
    rows, cols = rest.shape[:2]
    col_count = cols if closed else cols - 1
    if rows < _MIN_GRID or col_count < 1:
        return np.empty((0, 3), dtype=np.uint32)
    r = np.arange(rows - 1, dtype=np.uint32)[:, None]
    c = np.arange(col_count, dtype=np.uint32)[None, :]
    c_next = (c + 1) % cols
    a_col = np.broadcast_to(c, (rows - 1, col_count))
    a1_col = np.broadcast_to(c_next, (rows - 1, col_count))
    b_col = a_col
    b1_col = a1_col
    stacked = np.stack([pts.reshape(-1, XYZ).astype(np.float32) for pts in states.values()], axis=0)
    skip_quad = np.zeros((rows - 1, col_count), dtype=bool)
    use_alt = np.zeros((rows - 1, col_count), dtype=bool)
    if closed and cols >= _MIN_CLOSED_COLS and cols % 2 == 0:
        half = cols // 2
        grid_f32 = stacked.reshape(len(states), rows, cols, XYZ)
        pinched = np.all(grid_f32[:, :, :half] == grid_f32[:, :, cols - 1 : half - 1 : -1], axis=(0, 3))
        quad_empty = pinched[:-1, :-1] & pinched[:-1, 1:] & pinched[1:, :-1] & pinched[1:, 1:]
        skip_quad[:, : half - 1] = quad_empty
        skip_quad[:, half : cols - 1] = quad_empty[:, ::-1]
        span_active = ~np.all(quad_empty, axis=1)
        waists = np.zeros(rows, dtype=bool)
        if rows > _MIN_GRID:
            waists[1:-1] = np.all(pinched[1:-1], axis=1) & span_active[:-1] & span_active[1:]
        pair = np.where(c < half, c, cols - 1 - c).astype(np.uint32)
        pair_next = np.where(c_next < half, c_next, cols - 1 - c_next).astype(np.uint32)
        a_col = np.where(waists[:-1, None], (cols - 1 - pair).astype(np.uint32), a_col)
        a1_col = np.where(waists[:-1, None], (cols - 1 - pair_next).astype(np.uint32), a1_col)
        b_col = np.where(waists[1:, None], pair, b_col)
        b1_col = np.where(waists[1:, None], pair_next, b1_col)
        flip_j = pinched[:-1, 1:] & pinched[1:, :-1] & (pinched[:-1, :-1] != pinched[1:, 1:])
        use_alt[:, : half - 1] = flip_j
        use_alt[:, half : cols - 1] = ~flip_j[:, ::-1]
    a = r * cols + a_col
    b = (r + 1) * cols + b_col
    a1 = r * cols + a1_col
    b1 = (r + 1) * cols + b1_col
    tri0 = np.where(use_alt[..., None], np.stack([a, b, b1], axis=-1), np.stack([a, b, a1], axis=-1))
    tri1 = np.where(use_alt[..., None], np.stack([a, b1, a1], axis=-1), np.stack([a1, b, b1], axis=-1))
    tris = np.stack([tri0, tri1], axis=-2)[~skip_quad].reshape(-1, 3)
    if closed and cols >= _TRI_CORNERS:
        caps = _cap_triangles(rows, cols)
        if len(caps):
            tris = np.concatenate([tris, caps], axis=0)
    # Match `sheets.rs`: drop triangles whose corners collapse across rest and every state.
    p0, p1, p2 = stacked[:, tris[:, 0]], stacked[:, tris[:, 1]], stacked[:, tris[:, 2]]
    keep = ~(np.all(p0 == p1, axis=(0, 2)) | np.all(p1 == p2, axis=(0, 2)) | np.all(p2 == p0, axis=(0, 2)))
    return np.asarray(tris[keep], dtype=np.uint32)


def _creased(edge: Array, prev_arm: Array, next_arm: Array) -> NDArray[np.bool_]:
    """True where two adjacent quads fold back onto the same side of their shared edge."""
    elen = np.linalg.norm(edge, axis=-1, keepdims=True)
    e = np.divide(edge, elen, out=np.zeros_like(edge), where=elen > _EDGE_EPS)
    w_prev = prev_arm - (prev_arm * e).sum(axis=-1, keepdims=True) * e
    w_next = next_arm - (next_arm * e).sum(axis=-1, keepdims=True) * e
    lp = np.linalg.norm(w_prev, axis=-1)
    ln = np.linalg.norm(w_next, axis=-1)
    ok = (elen[..., 0] > _EDGE_EPS) & (lp > _EDGE_EPS) & (ln > _EDGE_EPS)
    cos = np.divide((w_prev * w_next).sum(axis=-1), lp * ln, out=np.zeros(lp.shape), where=ok)
    return np.asarray(ok & (cos > _CREASES_COS), dtype=bool)


def _sheet_part_fold_mask(sheet: Array) -> NDArray[np.bool_]:
    """Boolean `(rows - 1, cols - 1, 2)` mask of triangles that invert or crease within one open sheet."""
    rows, cols = sheet.shape[:2]
    if rows < _MIN_GRID or cols < _MIN_GRID:
        return np.zeros((max(0, rows - 1), max(0, cols - 1), 2), dtype=bool)
    a = sheet[:-1, :-1]
    b = sheet[1:, :-1]
    a1 = sheet[:-1, 1:]
    b1 = sheet[1:, 1:]
    n0 = np.cross(b - a, a1 - a)
    n1 = np.cross(b - a1, b1 - a1)
    normals = np.stack([n0, n1], axis=2)
    lengths = np.linalg.norm(normals, axis=-1)
    valid = lengths > _AREA_EPS
    unit_n = np.divide(normals, lengths[..., None], out=np.zeros_like(normals), where=valid[..., None])
    folded = np.zeros(valid.shape, dtype=bool)
    within = valid[:, :, 0] & valid[:, :, 1] & ((unit_n[:, :, 0] * unit_n[:, :, 1]).sum(axis=-1) < _FOLD_DOT)
    folded[:, :, 0] |= within
    folded[:, :, 1] |= within
    if rows > _MIN_GRID:
        shared = sheet[1:-1, 1:] - sheet[1:-1, :-1]
        prev_mid = 0.5 * (sheet[:-2, :-1] + sheet[:-2, 1:]) - sheet[1:-1, :-1]
        next_mid = 0.5 * (sheet[2:, :-1] + sheet[2:, 1:]) - sheet[1:-1, :-1]
        row_flip = valid[1:] & valid[:-1] & _creased(shared, prev_mid, next_mid)[:, :, None]
        folded[1:] |= row_flip
        folded[:-1] |= row_flip
    if cols > _MIN_GRID:
        shared = sheet[1:, 1:-1] - sheet[:-1, 1:-1]
        prev_mid = 0.5 * (sheet[:-1, :-2] + sheet[1:, :-2]) - sheet[:-1, 1:-1]
        next_mid = 0.5 * (sheet[:-1, 2:] + sheet[1:, 2:]) - sheet[:-1, 1:-1]
        col_flip = valid[:, 1:] & valid[:, :-1] & _creased(shared, prev_mid, next_mid)[:, :, None]
        folded[:, 1:] |= col_flip
        folded[:, :-1] |= col_flip
    return folded


def sheet_folded_triangles(grid: Array, *, closed: bool) -> int:
    """Count folded triangles within each sheet face (front and back checked separately when closed)."""
    if closed and grid.shape[1] >= _MIN_CLOSED_COLS and grid.shape[1] % 2 == 0:
        half = grid.shape[1] // 2
        return int(_sheet_part_fold_mask(grid[:, :half]).sum() + _sheet_part_fold_mask(grid[:, half:][:, ::-1]).sum())
    return int(_sheet_part_fold_mask(grid).sum())


def _sheet_folded_rows(grid: Array, *, closed: bool) -> NDArray[np.bool_]:
    """Per-row mask of rows adjacent to any folded triangle in `grid`."""
    mask = np.zeros(grid.shape[0], dtype=bool)
    if closed and grid.shape[1] >= _MIN_CLOSED_COLS and grid.shape[1] % 2 == 0:
        half = grid.shape[1] // 2
        quad_bad = _sheet_part_fold_mask(grid[:, :half]).any(axis=(1, 2)) | _sheet_part_fold_mask(
            grid[:, half:][:, ::-1]
        ).any(axis=(1, 2))
    else:
        quad_bad = _sheet_part_fold_mask(grid).any(axis=(1, 2))
    if len(quad_bad):
        mask[:-1] |= quad_bad
        mask[1:] |= quad_bad
    return mask


def row_steps(rest: Array) -> Array:
    """Minimum physical edge length between consecutive rows so inner bend edges never shear into folds."""
    return np.asarray(np.linalg.norm(np.diff(rest, axis=0), axis=2).min(axis=1), dtype=float)


def smooth_rows(extra: Array, steps: Array, max_slope: float = MAX_SLOPE) -> Array:
    """Lipschitz-bounded row envelope: never lowers clearance and caps slope to prevent shear self-folds."""
    if not float(extra.max(initial=0.0)):
        return extra
    smoothed = extra.copy()
    for i in range(1, len(smoothed)):
        smoothed[i] = max(smoothed[i], smoothed[i - 1] - max_slope * float(steps[i - 1]))
    for i in range(len(smoothed) - 2, -1, -1):
        smoothed[i] = max(smoothed[i], smoothed[i + 1] - max_slope * float(steps[i]))
    return smoothed


def smooth_cut(
    extra: Array,
    edges: tuple[NDArray[np.intp], NDArray[np.intp], Array],
    max_slope: float = MAX_SLOPE,
) -> Array:
    """Lipschitz-bounded vertex envelope over Cut mesh edges so isolated vertices never spike."""
    if not float(extra.max(initial=0.0)):
        return extra
    u, v, lengths = edges
    if not len(u):
        return extra
    drop = max_slope * lengths
    smoothed = extra.copy()
    for _ in range(min(len(smoothed), _MAX_CUT_PASSES)):
        before = smoothed.copy()
        np.maximum.at(smoothed, v, before[u] - drop)
        np.maximum.at(smoothed, u, before[v] - drop)
        if np.allclose(smoothed, before, rtol=0.0, atol=1e-9):
            break
    return smoothed


def _plane_eval(tri_2d: Array, heights: Array, pts_2d: Array) -> Array | None:
    """Evaluate linear height of `tri_2d` at 2D points via barycentric coordinates, or None if edge-on."""
    e0 = tri_2d[1] - tri_2d[0]
    e1 = tri_2d[2] - tri_2d[0]
    det = float(e0[0] * e1[1] - e0[1] * e1[0])
    if abs(det) <= _DET_EPS:
        return None
    d = pts_2d - tri_2d[0]
    u = (d[:, 0] * e1[1] - d[:, 1] * e1[0]) / det
    v = (e0[0] * d[:, 1] - e0[1] * d[:, 0]) / det
    return np.asarray(heights[0] + u * (heights[1] - heights[0]) + v * (heights[2] - heights[0]), dtype=float)


def _clip_2d(poly: list[Array], tri_2d: Array) -> list[Array]:
    """Clip a 2D polygon to the interior of `tri_2d` (handling either winding)."""
    e0 = tri_2d[1] - tri_2d[0]
    e1 = tri_2d[2] - tri_2d[0]
    sign = 1.0 if float(e0[0] * e1[1] - e0[1] * e1[0]) >= 0.0 else -1.0
    for i in range(_TRI_CORNERS):
        if not poly:
            return []
        p0, p1 = tri_2d[i], tri_2d[(i + 1) % _TRI_CORNERS]
        edge = p1 - p0
        out: list[Array] = []
        prev = poly[-1]
        prev_d = sign * float(edge[0] * (prev[1] - p0[1]) - edge[1] * (prev[0] - p0[0]))
        for curr in poly:
            curr_d = sign * float(edge[0] * (curr[1] - p0[1]) - edge[1] * (curr[0] - p0[0]))
            if (curr_d >= 0.0) != (prev_d >= 0.0):
                denom = prev_d - curr_d
                if abs(denom) > _CLIP_EPS:
                    out.append(prev + (prev_d / denom) * (curr - prev))
            if curr_d >= 0.0:
                out.append(curr)
            prev, prev_d = curr, curr_d
        poly = out
    return poly


def overlap_depth(b_tri: Array, a_tri: Array, direction: Array) -> float:
    """Exact maximum shift along `direction` needed so `b_tri` clears `a_tri` over their projected overlap."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(direction[0])) < _AXIS_DOT_LIMIT else np.array([0.0, 1.0, 0.0])
    u = unit(np.cross(direction, ref))
    v = np.cross(direction, u)
    b2 = np.column_stack([b_tri @ u, b_tri @ v])
    a2 = np.column_stack([a_tri @ u, a_tri @ v])
    hb = b_tri @ direction
    ha = a_tri @ direction
    poly = _clip_2d([b2[0], b2[1], b2[2]], a2)
    if poly:
        pts = np.asarray(poly, dtype=float)
        zb = _plane_eval(b2, hb, pts)
        za = _plane_eval(a2, ha, pts)
        if zb is not None and za is not None:
            return max(0.0, float((za - zb).max()))
    return max(0.0, float(ha.max() - hb.min()))


@dataclass(frozen=True)
class CrossSpec:
    """Target mesh topology, outward directions, and gap parameters for batched crossing clearance."""

    tris: NDArray[np.uint32]
    out: Array
    clear_gap: float
    cols: int | None = None
    include_coplanar: bool = True


@dataclass(frozen=True)
class ShiftGuard:
    """Mesh topology and smoothing parameters for localized fold-safe forward shifts."""

    tris: NDArray[np.uint32]
    out: Array
    closed: bool = False
    steps: Array | None = None
    edges: tuple[NDArray[np.intp], NDArray[np.intp], Array] | None = None


def apply_shift(points: Array, out: Array, shift: Array) -> Array:
    """Apply per-row (3D grid) or per-vertex (2D cut) forward shifts along `out`."""
    if points.ndim == XYZ:
        return np.asarray(points + out[:, None] * shift[:, None, None])
    return np.asarray(points + out * shift[:, None])


def _dilate_mask(
    mask: NDArray[np.bool_],
    edges: tuple[NDArray[np.intp], NDArray[np.intp], Array] | None,
) -> NDArray[np.bool_]:
    out = mask.copy()
    if edges is not None:
        u, v, _ = edges
        if len(u):
            out[v] |= mask[u]
            out[u] |= mask[v]
    elif len(mask) > 1:
        out[:-1] |= mask[1:]
        out[1:] |= mask[:-1]
    return out


def _bad_region(
    hits: NDArray[np.uint32],
    before_pairs: set[tuple[int, int]],
    pts: Array,
    before_fold_rows: NDArray[np.bool_],
    guard: ShiftGuard,
) -> NDArray[np.bool_]:
    n = len(before_fold_rows)
    mask = np.zeros(n, dtype=bool)
    cols = pts.shape[1] if pts.ndim == XYZ else None
    if len(hits) > len(before_pairs):
        fresh = [pair for pair in hits if (int(pair[0]), int(pair[1])) not in before_pairs]
        chosen = np.asarray(fresh, dtype=np.uint32) if fresh else hits
        verts = guard.tris[chosen.reshape(-1)].reshape(-1)
        mask[verts // cols if cols is not None else verts] = True
    if pts.ndim == XYZ:
        after_rows = _sheet_folded_rows(pts, closed=guard.closed)
        fresh_rows = after_rows & ~before_fold_rows
        if fresh_rows.any():
            mask |= fresh_rows
        elif int(after_rows.sum()) > int(before_fold_rows.sum()):
            mask |= after_rows
    return mask


def guard_shift(orig: Array, total: Array, guard: ShiftGuard) -> tuple[Array, Array, NDArray[np.bool_]]:
    """Apply `total` along `guard.out`, smoothing locally around induced folds before falling back to uniform."""
    moved = apply_shift(orig, guard.out, total)
    n = len(total)
    empty = np.zeros(n, dtype=bool)
    if float(total.max() - total.min()) <= 0.0 or not len(guard.tris):
        return total, moved, empty
    before_hits = intersecting_faces(orig.reshape(-1, XYZ).astype(np.float32), guard.tris, touch=0.0)["crossing"]
    after_hits = intersecting_faces(moved.reshape(-1, XYZ).astype(np.float32), guard.tris, touch=0.0)["crossing"]
    before_folds = sheet_folded_triangles(orig, closed=guard.closed) if orig.ndim == XYZ else 0
    after_folds = sheet_folded_triangles(moved, closed=guard.closed) if orig.ndim == XYZ else 0
    if len(after_hits) <= len(before_hits) and after_folds <= before_folds:
        return total, moved, empty

    before_pairs = {(int(a), int(b)) for a, b in before_hits}
    before_fold_rows = _sheet_folded_rows(orig, closed=guard.closed) if orig.ndim == XYZ else empty
    bad = _bad_region(after_hits, before_pairs, moved, before_fold_rows, guard)
    window = _dilate_mask(bad, guard.edges) if bad.any() else np.ones(n, dtype=bool)
    row_step = (row_steps(orig) if guard.steps is None else guard.steps) if orig.ndim == XYZ else None

    for step_idx in range(_LOCAL_GUARD_ROUNDS):
        local_peak = float(total[window].max())
        slope = MAX_SLOPE * (0.5**step_idx)
        seed = np.where(window, local_peak, 0.0)
        if row_step is not None:
            wing = smooth_rows(seed, row_step, max_slope=slope)
        elif guard.edges is not None:
            wing = smooth_cut(seed, guard.edges, max_slope=slope)
        else:
            wing = seed
        cand = np.maximum(total, wing)
        cand_moved = apply_shift(orig, guard.out, cand)
        cand_hits = intersecting_faces(cand_moved.reshape(-1, XYZ).astype(np.float32), guard.tris, touch=0.0)[
            "crossing"
        ]
        cand_folds = sheet_folded_triangles(cand_moved, closed=guard.closed) if orig.ndim == XYZ else 0
        if len(cand_hits) <= len(before_hits) and cand_folds <= before_folds:
            return cand, cand_moved, window
        if float(cand.max() - cand.min()) <= 0.0:
            return cand, cand_moved, np.ones(n, dtype=bool)
        next_bad = _bad_region(cand_hits, before_pairs, cand_moved, before_fold_rows, guard)
        window |= _dilate_mask(next_bad, guard.edges) if next_bad.any() else _dilate_mask(window, guard.edges)

    uniform = np.full_like(total, float(total.max()))
    return uniform, apply_shift(orig, guard.out, uniform), np.ones(n, dtype=bool)


def safe_shift(orig: Array, total: Array, guard: ShiftGuard) -> tuple[Array, Array]:
    """Apply `total` along `guard.out`, smoothing locally around induced folds before falling back to uniform."""
    guarded, moved, _ = guard_shift(orig, total, guard)
    return guarded, moved


def distribute_guard_delta(
    terms: Sequence[tuple[str, float]],
    corrections: Mapping[str, Array],
    delta: Array,
    window: NDArray[np.bool_],
) -> dict[str, Array]:
    """Distribute localized fold-guard `delta` across morphs bounded by each morph's own local crest."""
    if not float(delta.max(initial=0.0)):
        return {}
    slacks = {m: np.maximum(float(corrections[m][window].max(initial=0.0)) - corrections[m], 0.0) for m, _ in terms}
    cap = np.zeros_like(delta)
    for m, w in terms:
        cap += w * slacks[m]
    ratio = np.minimum(np.divide(delta, cap, out=np.zeros_like(delta), where=cap > 0.0), 1.0)
    out: dict[str, Array] = {}
    for m, _ in terms:
        extra = ratio * slacks[m]
        if float(extra.max(initial=0.0)) > 0.0:
            out[m] = extra
    covered = np.zeros_like(delta)
    for m, w in terms:
        if m in out:
            covered += w * out[m]
    residual = np.maximum(delta - covered, 0.0)
    if float(residual.max(initial=0.0)) > _CLIP_EPS:
        active = [(m, w) for m, w in terms if float(corrections[m][window].max(initial=0.0)) > 0.0] or list(terms)
        denom = sum(w * w for _, w in active)
        for m, w in active:
            add = residual * (w / denom)
            out[m] = out[m] + add if m in out else add
    return out


def guard_arc_deltas(
    orig_targets: Mapping[str, Array],
    rest: Array,
    pair: tuple[str, str],
    corrections: Mapping[str, Array],
    guard: ShiftGuard,
) -> dict[str, Array]:
    """Return localized lift deltas for `(linear, arc)` if any quadratic arc weight induces a self-fold."""
    linear, arc = pair
    c_lin, c_arc = corrections[linear], corrections[arc]
    if float(c_lin.max() - c_lin.min()) <= 0.0 and float(c_arc.max() - c_arc.min()) <= 0.0:
        return {}
    if not len(guard.tris):
        return {}
    lin_orig = orig_targets[linear] - rest
    arc_orig = orig_targets[arc] - rest
    accum: dict[str, Array] = {}
    for w in ARC_WEIGHTS:
        aw = 4.0 * w * (1.0 - w)
        comb = w * c_lin + aw * c_arc
        if float(comb.max() - comb.min()) <= 0.0:
            continue
        base = rest + w * lin_orig + aw * arc_orig
        w_guard = (
            guard
            if guard.steps is None
            else replace(guard, steps=np.asarray(np.minimum(guard.steps, row_steps(base)), dtype=float))
        )
        guarded, _, window = guard_shift(base, comb, w_guard)
        delta = np.maximum(guarded - comb, 0.0)
        if float(delta.max(initial=0.0)) > 0.0:
            for m, extra in distribute_guard_delta(((linear, w), (arc, aw)), corrections, delta, window).items():
                accum[m] = np.maximum(accum[m], extra) if m in accum else extra
    return accum


type _PoseEntry = tuple[int, Array, Array, NDArray[np.uint32]]


def _build_cross_batch(
    poses: Sequence[tuple[Array, Sequence[tuple[Array, NDArray[np.uint32]]]]],
    spec: CrossSpec,
) -> tuple[
    list[tuple[NDArray[np.float32], NDArray[np.uint32]]],
    list[NDArray[np.uint32]],
    list[tuple[int, int]],
    dict[tuple[int, int], _PoseEntry],
]:
    meshes: list[tuple[NDArray[np.float32], NDArray[np.uint32]]] = []
    parents: list[NDArray[np.uint32]] = []
    pairs: list[tuple[int, int]] = []
    meta: dict[tuple[int, int], _PoseEntry] = {}
    b_parents = np.arange(len(spec.tris), dtype=np.uint32)
    for pose_idx, (b_pts, occluders) in enumerate(poses):
        b_flat = b_pts.reshape(-1, XYZ)
        b_min, b_max = b_flat.min(axis=0), b_flat.max(axis=0) + spec.clear_gap
        b_mesh_idx: int | None = None
        for a_pts, a_tris in occluders:
            if not len(a_tris):
                continue
            a_flat = a_pts.reshape(-1, XYZ)
            if (b_max < a_flat.min(axis=0)).any() or (a_flat.max(axis=0) + spec.clear_gap < b_min).any():
                continue
            if b_mesh_idx is None:
                b_mesh_idx = len(meshes)
                meshes.append((b_flat.astype(np.float32), spec.tris))
                parents.append(b_parents)
            a_mesh_idx = len(meshes)
            meshes.append((a_flat.astype(np.float32), a_tris))
            parents.append(np.arange(len(a_tris), dtype=np.uint32))
            pair = (b_mesh_idx, a_mesh_idx)
            pairs.append(pair)
            meta[pair] = (pose_idx, b_flat, a_flat, a_tris)
    return meshes, parents, pairs, meta


def _apply_cross_report(report: Mapping[str, Any], entry: _PoseEntry, spec: CrossSpec, extra: Array) -> None:
    _, b_flat, a_flat, a_tris = entry
    hit_pairs = [
        (int(seg["triangles"][0]), int(seg["triangles"][1])) for seg in report["segments"] if seg["kind"] == "cross"
    ]
    if spec.include_coplanar:
        hit_pairs.extend((int(bi), int(ai)) for bi, ai in report["coplanar"])
    for bi, ai in hit_pairs:
        b_verts = spec.tris[bi]
        b_tri, a_tri = b_flat[b_verts], a_flat[a_tris[ai]]
        indices = np.unique(b_verts // spec.cols) if spec.cols is not None else b_verts
        for raw_idx in indices:
            idx = int(raw_idx)
            extra[idx] = max(extra[idx], overlap_depth(b_tri, a_tri, spec.out[idx]) + spec.clear_gap)


def canonical_morph_key(name: str, side: str | None = None) -> tuple[int, str, str]:
    """Side-symmetric sort key ranking unsided (0), ipsilateral (1), and contralateral (2) morphs."""
    if name.endswith((".L", ".R")):
        if side is None:
            return (1, name[:-2], name)
        return (1 if name[-1] == side else 2, name[:-2], "")
    return (0, name, name if side is None else "")


def active_mixes(
    surface: Surface,
    names: set[str],
    *,
    side: str | None = None,
) -> list[tuple[tuple[str, float], ...]]:
    """Deduplicated active weighted morph combinations, ordered subsets before supersets."""
    arc_sets = {frozenset(pair) for pair in surface.arc_pairs}
    order = (lambda item: (canonical_morph_key(item[0], side), item[1])) if side is not None else None
    raw: list[tuple[tuple[str, float], ...]] = [
        tuple(sorted(((a, 1.0), (b, 1.0)), key=order))
        for a, b in surface.co_active
        if a in names and b in names and frozenset((a, b)) not in arc_sets
    ]
    for mix in surface.co_mixes:
        active = tuple(sorted(((m, w) for m, w in mix if m in names and w > 0.0), key=order))
        if len(active) >= _MIN_MIX and frozenset(m for m, _ in active) not in arc_sets:
            raw.append(active)
    return sorted(
        dict.fromkeys(raw),
        key=lambda mix: (len(mix), tuple((canonical_morph_key(m, side), w) for m, w in mix)),
    )


def max_clearance_shift(
    rest_shift: Array,
    morph_deltas: Mapping[str, Array],
    surface: Surface,
    active_set: set[str],
    mixes: Sequence[tuple[tuple[str, float], ...]] | None = None,
) -> float:
    """Maximum forward clearance shift across rest, single morphs, blink arcs, and active mixes."""
    peak = float(rest_shift.max(initial=0.0))
    for delta in morph_deltas.values():
        peak = max(peak, float((rest_shift + delta).max(initial=0.0)))
    for linear, arc in surface.arc_pairs:
        if linear in active_set and arc in active_set:
            d_lin, d_arc = morph_deltas[linear], morph_deltas[arc]
            if np.any(d_lin) or np.any(d_arc):
                for w in ARC_WEIGHTS:
                    peak = max(peak, float((rest_shift + w * d_lin + 4.0 * w * (1.0 - w) * d_arc).max(initial=0.0)))
    checked = active_mixes(surface, active_set) if mixes is None else mixes
    for mix in checked:
        comb = rest_shift.copy()
        for m, w in mix:
            comb += w * morph_deltas[m]
        peak = max(peak, float(comb.max(initial=0.0)))
    return peak


def batch_cross_shifts(
    poses: Sequence[tuple[Array, Sequence[tuple[Array, NDArray[np.uint32]]]]],
    spec: CrossSpec,
) -> list[Array]:
    """Compute per-row (`spec.cols` set) or per-vertex clearance needed for posed checks in one BVH batch."""
    results = [np.zeros(len(spec.out), dtype=float) for _ in poses]
    if not len(spec.tris) or not poses:
        return results
    meshes, parents, pairs, meta = _build_cross_batch(poses, spec)
    if not pairs:
        return results
    for bi_mesh, ai_mesh, report in intersection_segments(meshes, parents, pairs):
        entry = meta[bi_mesh, ai_mesh]
        _apply_cross_report(report, entry, spec, results[entry[0]])
    return results
