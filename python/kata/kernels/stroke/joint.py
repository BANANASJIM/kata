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
_AXIS_DOT_LIMIT = 0.9
_DET_EPS = 1e-12
_CLIP_EPS = 1e-15
_TRI_CORNERS = 3
_MAX_CUT_PASSES = 64


@dataclass(frozen=True)
class _Target:
    """Stroke geometry and earlier occluders shared across rest, pose, and co-active clearance passes."""

    tris: NDArray[np.uint32]
    occluders: Sequence[tuple[Drawn | Cut, NDArray[np.uint32]]]
    out: Array
    clear_gap: float
    cols: int | None
    steps: Array | None
    edges: tuple[NDArray[np.intp], NDArray[np.intp], Array] | None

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


def _cut_edges(rest: Array, tris: NDArray[np.uint32]) -> tuple[NDArray[np.intp], NDArray[np.intp], Array]:
    """Undirected mesh edges and lengths of a Cut stroke for Lipschitz-bounded vertex smoothing."""
    if not len(tris):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=float)
    raw = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    ordered = np.sort(raw, axis=1)
    unique = np.unique(ordered, axis=0)
    u = unique[:, 0].astype(np.intp)
    v = unique[:, 1].astype(np.intp)
    lengths = np.asarray(np.linalg.norm(rest[v] - rest[u], axis=1), dtype=float)
    return u, v, lengths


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


def _smooth_cut(extra: Array, edges: tuple[NDArray[np.intp], NDArray[np.intp], Array]) -> Array:
    """Lipschitz-bounded vertex envelope over Cut mesh edges so isolated vertices never spike."""
    if not float(extra.max(initial=0.0)):
        return extra
    u, v, lengths = edges
    if not len(u):
        return extra
    drop = _MAX_SLOPE * lengths
    smoothed = extra.copy()
    for _ in range(min(len(smoothed), _MAX_CUT_PASSES)):
        before = smoothed.copy()
        np.maximum.at(smoothed, v, before[u] - drop)
        np.maximum.at(smoothed, u, before[v] - drop)
        if np.allclose(smoothed, before, rtol=0.0, atol=1e-9):
            break
    return smoothed


def _smooth(ctx: _Target, total: Array, row_steps: Array | None) -> Array:
    if row_steps is not None:
        return _smooth_rows(total, row_steps)
    if ctx.edges is not None:
        return _smooth_cut(total, ctx.edges)
    return total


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


def _overlap_depth(b_tri: Array, a_tri: Array, direction: Array) -> float:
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


def _batch_shift(ctx: _Target, b_pts: Array, occluder_poses: Sequence[tuple[Array, NDArray[np.uint32]]]) -> Array:
    """Forward clearance needed along `ctx.out` for `b` to clear all overlapping occluders in one batched BVH call."""
    extra = np.zeros(len(ctx.out), dtype=float)
    b_flat = b_pts.reshape(-1, XYZ)
    b_min = b_flat.min(axis=0)
    b_max = b_flat.max(axis=0) + ctx.clear_gap
    kept: list[tuple[Array, NDArray[np.uint32]]] = []
    meshes: list[tuple[NDArray[np.float32], NDArray[np.uint32]]] = [(b_flat.astype(np.float32), ctx.tris)]
    parents: list[NDArray[np.uint32]] = [np.arange(len(ctx.tris), dtype=np.uint32)]
    for a_pts, a_tris in occluder_poses:
        a_flat = a_pts.reshape(-1, XYZ)
        if (b_max < a_flat.min(axis=0)).any() or (a_flat.max(axis=0) + ctx.clear_gap < b_min).any():
            continue
        kept.append((a_flat, a_tris))
        meshes.append((a_flat.astype(np.float32), a_tris))
        parents.append(np.arange(len(a_tris), dtype=np.uint32))
    if not kept:
        return extra
    pairs = [(0, i + 1) for i in range(len(kept))]
    for _, idx, report in intersection_segments(meshes, parents, pairs):
        a_flat, a_tris = kept[idx - 1]
        hit_pairs = [
            (int(seg["triangles"][0]), int(seg["triangles"][1])) for seg in report["segments"] if seg["kind"] == "cross"
        ]
        hit_pairs.extend((int(bi), int(ai)) for bi, ai in report["coplanar"])
        for bi, ai in hit_pairs:
            b_verts = ctx.tris[bi]
            a_verts = a_tris[ai]
            b_tri = b_flat[b_verts]
            a_tri = a_flat[a_verts]
            if ctx.cols is not None:
                for row in np.unique(b_verts // ctx.cols):
                    direction = ctx.out[int(row)]
                    need = _overlap_depth(b_tri, a_tri, direction) + ctx.clear_gap
                    extra[int(row)] = max(extra[int(row)], need)
            else:
                for vertex in b_verts:
                    v_idx = int(vertex)
                    direction = ctx.out[v_idx]
                    need = _overlap_depth(b_tri, a_tri, direction) + ctx.clear_gap
                    extra[v_idx] = max(extra[v_idx], need)
    return extra


def _apply_shift(points: Array, ctx: _Target, shift: Array) -> Array:
    if ctx.is_drawn:
        return np.asarray(points + ctx.out[:, None] * shift[:, None, None])
    return np.asarray(points + ctx.out * shift[:, None])


def _safe_total(orig: Array, ctx: _Target, total: Array) -> tuple[Array, Array]:
    """Apply `total`, falling back to a uniform shift if uneven shifts would fold a strip."""
    moved = _apply_shift(orig, ctx, total)
    if float(total.max() - total.min()) > 0.0:
        before = len(intersecting_faces(orig.reshape(-1, XYZ).astype(np.float32), ctx.tris, touch=0.0)["crossing"])
        after = len(intersecting_faces(moved.reshape(-1, XYZ).astype(np.float32), ctx.tris, touch=0.0)["crossing"])
        if after > before:
            total = np.full_like(total, float(total.max()))
            moved = _apply_shift(orig, ctx, total)
    return total, moved


def _resolve_rest(ctx: _Target, states: dict[str, Array]) -> float:
    base = {k: v.copy() for k, v in states.items()}
    total = np.zeros(len(ctx.out), dtype=float)
    rest_occluders = [(other.states[REST], a_tris) for other, a_tris in ctx.occluders]
    for _ in range(_MAX_ROUNDS):
        step = _batch_shift(ctx, states[REST], rest_occluders)
        if not float(step.max(initial=0.0)):
            break
        total = _smooth(ctx, total + step, ctx.steps)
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
            occluder_poses = [
                (other.states[REST] * (1.0 - weight) + other.states.get(name, other.states[REST]) * weight, a_tris)
                for other, a_tris in ctx.occluders
            ]
            step = np.maximum(step, _batch_shift(ctx, b_at, occluder_poses) / weight)
        if not float(step.max(initial=0.0)):
            break
        total = _smooth(ctx, total + step, state_steps)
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
    occluder_poses = [
        (
            other.states.get(first, other.states[REST])
            + other.states.get(second, other.states[REST])
            - other.states[REST],
            a_tris,
        )
        for other, a_tris in ctx.occluders
    ]
    total = np.zeros(len(ctx.out), dtype=float)
    for _ in range(_COACTIVE_ROUNDS):
        b_comb = states.get(first, rest) + states.get(second, rest) - rest
        step = _batch_shift(ctx, b_comb, occluder_poses)
        if not float(step.max(initial=0.0)):
            break
        total = _smooth(ctx, total + step, pair_steps)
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
    # Skin-laid Cut strokes only clear other Cut strokes; overhanging Drawn cards clear Cuts instead.
    eligible = [other for other in earlier if isinstance(other, Cut)] if isinstance(target, Cut) else earlier
    occluders = [(other, tris) for other in eligible if len(tris := stroke_triangles(other))]
    if not occluders:
        return target
    is_cut = isinstance(target, Cut)
    ctx = _Target(
        tris=b_tris,
        occluders=occluders,
        out=_out_vectors(target),
        clear_gap=gap * _HEADROOM,
        cols=None if is_cut else target.states[REST].shape[1],
        steps=None if is_cut else _row_steps(target.states[REST]),
        edges=_cut_edges(target.states[REST], b_tris) if is_cut else None,
    )
    states = {k: v.copy() for k, v in target.states.items()}
    peak = _resolve_rest(ctx, states)
    names = sorted(({*states} | {s for other, _ in occluders for s in other.states}) - {REST})
    for name in names:
        peak = max(peak, _resolve_state(ctx, name, states))
    active_set = set(names)
    for pair in surface.co_active:
        if pair[0] in active_set and pair[1] in active_set:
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
