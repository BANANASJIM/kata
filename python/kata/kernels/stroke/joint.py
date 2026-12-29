"""Joint multi-strip closure clearance so later strokes stay clear of earlier strokes across rest and poses."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import intersecting_faces, intersection_segments
from kata.kernels.stroke.band import faces_front
from kata.kernels.stroke.check import stroke_triangles
from kata.kernels.stroke.cut import Cut
from kata.kernels.stroke.line import REST, XYZ, Surface, unit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.stroke.draw import Drawn

type Array = NDArray[np.float64]

# Sample weights along each pose, including late closure (last tenth).
_CLOSURE_WEIGHTS = (0.25, 0.5, 0.75, 0.9, 1.0)
_MAX_ROUNDS = 8
_COACTIVE_ROUNDS = 6
# Extra safety headroom above `_OVER` so f32 roundoff keeps zero crossings and zero touches.
_HEADROOM = 1.5
# Maximum clearance slope along a strip (dz / ds) so localized lifts never shear a thick strip into itself.
_MAX_SLOPE = 0.25


@dataclass(frozen=True)
class _Target:
    """Stroke geometry and earlier occluders shared across rest, pose, and co-active clearance passes."""

    tris: NDArray[np.uint32]
    occluders: Sequence[tuple[Drawn | Cut, NDArray[np.uint32]]]
    out: Array
    clear_gap: float
    cols: int | None
    steps: Array | None

    @property
    def is_drawn(self) -> bool:
        return self.cols is not None


def _out_vectors(line: Drawn | Cut) -> Array:
    """Unit outward clearance direction per row (`Drawn`) or per vertex (`Cut`)."""
    if isinstance(line, Cut):
        facing = unit(line.normals)
    elif line.facing is not None:
        facing = unit(line.facing)
    elif line.front is not None:
        facing = unit(line.front.mean(axis=1))
    else:
        facing = np.broadcast_to([0.0, 0.0, 1.0], (line.states[REST].shape[0], XYZ)).copy()
    if faces_front(facing):
        return np.broadcast_to([0.0, 0.0, 1.0], facing.shape).copy()
    return facing


def _row_steps(rest: Array) -> Array:
    """Minimum physical edge length between consecutive rows so inner bend edges never shear into folds."""
    return np.asarray(np.linalg.norm(np.diff(rest, axis=0), axis=2).min(axis=1), dtype=float)


def _smooth_rows(extra: Array, steps: Array) -> Array:
    """Lipschitz-bounded row envelope: never lowers clearance and caps slope to prevent shear self-folds."""
    if not float(extra.max(initial=0.0)):
        return extra
    smoothed = extra.copy()
    for i in range(1, len(smoothed)):
        smoothed[i] = max(smoothed[i], smoothed[i - 1] - _MAX_SLOPE * float(steps[i - 1]))
    for i in range(len(smoothed) - 2, -1, -1):
        smoothed[i] = max(smoothed[i], smoothed[i + 1] - _MAX_SLOPE * float(steps[i]))
    return smoothed


def _contact_pairs(
    b_pts: NDArray[np.float32],
    b_tris: NDArray[np.uint32],
    a_pts: NDArray[np.float32],
    a_tris: NDArray[np.uint32],
) -> list[tuple[int, int]]:
    """Intersecting or coplanar overlapping triangle pairs between `b` and `a`."""
    hits = intersecting_faces(b_pts, b_tris, a_pts, a_tris, touch=0.0)
    crossing = hits["crossing"]
    if len(crossing):
        return [(int(bi), int(ai)) for bi, ai in crossing]
    seg_hits = intersection_segments(
        [(b_pts, b_tris), (a_pts, a_tris)],
        [np.arange(len(b_tris), dtype=np.uint32), np.arange(len(a_tris), dtype=np.uint32)],
        [(0, 1)],
    )
    if not seg_hits:
        return []
    report = seg_hits[0][2]
    pairs = [(int(seg["triangles"][0]), int(seg["triangles"][1])) for seg in report["segments"]]
    pairs.extend((int(bi), int(ai)) for bi, ai in report["coplanar"])
    return pairs


def _pair_shift(ctx: _Target, b_pts: Array, a_pts: Array, a_tris: NDArray[np.uint32]) -> Array:
    """Forward clearance needed along `ctx.out` for `b` to clear `a` in one pose."""
    extra = np.zeros(len(ctx.out), dtype=float)
    b_flat = b_pts.reshape(-1, XYZ)
    a_flat = a_pts.reshape(-1, XYZ)
    if (b_flat.max(axis=0) + ctx.clear_gap < a_flat.min(axis=0)).any() or (
        a_flat.max(axis=0) + ctx.clear_gap < b_flat.min(axis=0)
    ).any():
        return extra
    pairs = _contact_pairs(b_flat.astype(np.float32), ctx.tris, a_flat.astype(np.float32), a_tris)
    if not pairs:
        return extra
    for bi, ai in pairs:
        b_verts = ctx.tris[bi]
        a_verts = a_tris[ai]
        if ctx.cols is not None:
            for row in np.unique(b_verts // ctx.cols):
                direction = ctx.out[int(row)]
                b_proj = float((b_flat[b_verts] @ direction).min())
                a_proj = float((a_flat[a_verts] @ direction).max())
                need = max(0.0, a_proj - b_proj) + ctx.clear_gap
                extra[int(row)] = max(extra[int(row)], need)
        else:
            for vertex in b_verts:
                idx = int(vertex)
                direction = ctx.out[idx]
                b_proj = float(b_flat[idx] @ direction)
                a_proj = float((a_flat[a_verts] @ direction).max())
                need = max(0.0, a_proj - b_proj) + ctx.clear_gap
                extra[idx] = max(extra[idx], need)
    return extra


def _apply_shift(points: Array, ctx: _Target, shift: Array) -> Array:
    if ctx.is_drawn:
        return np.asarray(points + ctx.out[:, None] * shift[:, None, None])
    return np.asarray(points + ctx.out * shift[:, None])


def _safe_total(orig: Array, ctx: _Target, total: Array) -> tuple[Array, Array]:
    """Apply `total`, falling back to a uniform shift if uneven row shifts would fold a thick strip."""
    moved = _apply_shift(orig, ctx, total)
    if ctx.is_drawn and float(total.max() - total.min()) > 0.0:
        before = len(intersecting_faces(orig.reshape(-1, XYZ).astype(np.float32), ctx.tris, touch=0.0)["crossing"])
        after = len(intersecting_faces(moved.reshape(-1, XYZ).astype(np.float32), ctx.tris, touch=0.0)["crossing"])
        if after > before:
            total = np.full_like(total, float(total.max()))
            moved = _apply_shift(orig, ctx, total)
    return total, moved


def _resolve_rest(ctx: _Target, states: dict[str, Array]) -> float:
    base = {k: v.copy() for k, v in states.items()}
    total = np.zeros(len(ctx.out), dtype=float)
    for _ in range(_MAX_ROUNDS):
        step = np.zeros(len(ctx.out), dtype=float)
        for other, a_tris in ctx.occluders:
            step = np.maximum(step, _pair_shift(ctx, states[REST], other.states[REST], a_tris))
        if not float(step.max(initial=0.0)):
            break
        total = total + step
        if ctx.steps is not None:
            total = _smooth_rows(total, ctx.steps)
        for orig in base.values():
            total, _ = _safe_total(orig, ctx, total)
            if float(total.max() - total.min()) == 0.0:
                break
        for key, orig in base.items():
            states[key] = _apply_shift(orig, ctx, total)
    return float(total.max(initial=0.0))


def _resolve_state(ctx: _Target, name: str, states: dict[str, Array]) -> float:
    rest = states[REST]
    orig = states.get(name, rest).copy()
    target = orig.copy()
    state_steps = None if ctx.steps is None else np.minimum(ctx.steps, _row_steps(orig))
    total = np.zeros(len(ctx.out), dtype=float)
    for _ in range(_MAX_ROUNDS):
        step = np.zeros(len(ctx.out), dtype=float)
        for weight in _CLOSURE_WEIGHTS:
            b_at = rest * (1.0 - weight) + target * weight
            for other, a_tris in ctx.occluders:
                a_rest = other.states[REST]
                a_end = other.states.get(name, a_rest)
                a_at = a_rest * (1.0 - weight) + a_end * weight
                step = np.maximum(step, _pair_shift(ctx, b_at, a_at, a_tris) / weight)
        if not float(step.max(initial=0.0)):
            break
        total = total + step
        if state_steps is not None:
            total = _smooth_rows(total, state_steps)
        total, target = _safe_total(orig, ctx, total)
    peak = float(total.max(initial=0.0))
    if peak > 0.0:
        states[name] = target
    return peak


def _resolve_coactive(ctx: _Target, pair: tuple[str, str], states: dict[str, Array]) -> float:
    first, second = pair
    rest = states[REST]
    active = [key for key in pair if key in states] or list(pair)
    orig = {key: states.get(key, rest).copy() for key in active}
    comb_orig = states.get(first, rest) + states.get(second, rest) - rest
    pair_steps = None if ctx.steps is None else np.minimum(ctx.steps, _row_steps(comb_orig))
    total = np.zeros(len(ctx.out), dtype=float)
    for _ in range(_COACTIVE_ROUNDS):
        b_comb = states.get(first, rest) + states.get(second, rest) - rest
        step = np.zeros(len(ctx.out), dtype=float)
        for other, a_tris in ctx.occluders:
            a_rest = other.states[REST]
            a_comb = other.states.get(first, a_rest) + other.states.get(second, a_rest) - a_rest
            step = np.maximum(step, _pair_shift(ctx, b_comb, a_comb, a_tris))
        if not float(step.max(initial=0.0)):
            break
        total = total + step
        if pair_steps is not None:
            total = _smooth_rows(total, pair_steps)
        total, _ = _safe_total(comb_orig, ctx, total)
        share = total / len(active)
        for key in active:
            share_k, _ = _safe_total(orig[key], ctx, share)
            if float(share_k.min()) > float(share.min()):
                total = share_k * len(active)
                share = share_k
        for key in active:
            states[key] = _apply_shift(orig[key], ctx, share)
    return float(total.max(initial=0.0))


def clear_strokes(
    target: Drawn | Cut,
    earlier: Sequence[Drawn | Cut],
    surface: Surface,
    gap: float,
) -> Drawn | Cut:
    """Shift `target` forward along its outward direction wherever it crosses an earlier stroke."""
    if not earlier:
        return target
    b_tris = stroke_triangles(target)
    if not len(b_tris):
        return target
    occluders = [(other, tris) for other in earlier if len(tris := stroke_triangles(other))]
    if not occluders:
        return target
    ctx = _Target(
        tris=b_tris,
        occluders=occluders,
        out=_out_vectors(target),
        clear_gap=gap * _HEADROOM,
        cols=None if isinstance(target, Cut) else target.states[REST].shape[1],
        steps=None if isinstance(target, Cut) else _row_steps(target.states[REST]),
    )
    states = {k: v.copy() for k, v in target.states.items()}
    peak = _resolve_rest(ctx, states)
    names = sorted(({*states} | {s for other, _ in occluders for s in other.states}) - {REST})
    for name in names:
        peak = max(peak, _resolve_state(ctx, name, states))
    active_set = set(names)
    for pair in surface.co_active:
        if pair[0] in active_set or pair[1] in active_set:
            peak = max(peak, _resolve_coactive(ctx, pair, states))
    if peak == 0.0:
        return target
    if isinstance(target, Cut):
        return replace(target, states=states, clearance=target.clearance + peak)
    body = target.body
    if body is not None:
        front_cols = body.grids[REST].shape[1]
        body = replace(body, grids={k: v[:, :front_cols] for k, v in states.items()})
    normals = {k: surface.transferred(v, k) for k, v in states.items()} if target.normals else target.normals
    return replace(target, states=states, body=body, normals=normals, clearance=target.clearance + peak)
