"""Joint multi-strip closure clearance so later strokes stay clear of earlier strokes across rest and poses."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.stroke.band import faces_front
from kata.kernels.stroke.check import stroke_triangles
from kata.kernels.stroke.cut import Cut
from kata.kernels.stroke.guard import (
    ARC_WEIGHTS,
    HEADROOM,
    MAX_SLOPE,
    CrossSpec,
    apply_shift,
    batch_cross_shifts,
    row_steps,
    safe_shift,
    smooth_rows,
)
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
_MAX_CUT_PASSES = 64
_MIN_MIX = 2


@dataclass(frozen=True)
class _Target:
    """Stroke geometry and earlier occluders shared across rest, pose, and co-active clearance passes."""

    spec: CrossSpec
    occluders: Sequence[tuple[Drawn | Cut, NDArray[np.uint32]]]
    closed: bool
    steps: Array | None
    edges: tuple[NDArray[np.intp], NDArray[np.intp], Array] | None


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


def _smooth_cut(extra: Array, edges: tuple[NDArray[np.intp], NDArray[np.intp], Array]) -> Array:
    """Lipschitz-bounded vertex envelope over Cut mesh edges so isolated vertices never spike."""
    if not float(extra.max(initial=0.0)):
        return extra
    u, v, lengths = edges
    if not len(u):
        return extra
    drop = MAX_SLOPE * lengths
    smoothed = extra.copy()
    for _ in range(min(len(smoothed), _MAX_CUT_PASSES)):
        before = smoothed.copy()
        np.maximum.at(smoothed, v, before[u] - drop)
        np.maximum.at(smoothed, u, before[v] - drop)
        if np.allclose(smoothed, before, rtol=0.0, atol=1e-9):
            break
    return smoothed


def _smooth(ctx: _Target, total: Array, steps: Array | None) -> Array:
    if steps is not None:
        return smooth_rows(total, steps)
    if ctx.edges is not None:
        return _smooth_cut(total, ctx.edges)
    return total


def _guard(orig: Array, ctx: _Target, total: Array) -> tuple[Array, Array]:
    return safe_shift(orig, ctx.spec.tris, ctx.spec.out, total, closed=ctx.closed)


def _resolve_rest(ctx: _Target, states: dict[str, Array]) -> float:
    base = {k: v.copy() for k, v in states.items()}
    total = np.zeros(len(ctx.spec.out), dtype=float)
    rest_occluders = [(other.states[REST], a_tris) for other, a_tris in ctx.occluders]
    for _ in range(_MAX_ROUNDS):
        step = batch_cross_shifts([(states[REST], rest_occluders)], ctx.spec)[0]
        if not float(step.max(initial=0.0)):
            break
        total = _smooth(ctx, total + step, ctx.steps)
        for orig in base.values():
            total, _ = _guard(orig, ctx, total)
            if float(total.max() - total.min()) == 0.0:
                break
        for key, orig in base.items():
            states[key] = apply_shift(orig, ctx.spec.out, total)
    return float(total.max(initial=0.0))


def _resolve_state(ctx: _Target, name: str, states: dict[str, Array]) -> float:
    rest = states[REST]
    orig = states.get(name, rest).copy()
    target = orig.copy()
    state_steps = None if ctx.steps is None else np.minimum(ctx.steps, row_steps(orig))
    total = np.zeros(len(ctx.spec.out), dtype=float)
    for _ in range(_MAX_ROUNDS):
        poses = [
            (
                rest * (1.0 - w) + target * w,
                [
                    (other.states[REST] * (1.0 - w) + other.states.get(name, other.states[REST]) * w, a_tris)
                    for other, a_tris in ctx.occluders
                ],
            )
            for w in _CLOSURE_WEIGHTS
        ]
        shifts = batch_cross_shifts(poses, ctx.spec)
        step = np.zeros(len(ctx.spec.out), dtype=float)
        for w, found in zip(_CLOSURE_WEIGHTS, shifts, strict=True):
            step = np.maximum(step, found / w)
        if not float(step.max(initial=0.0)):
            break
        total = _smooth(ctx, total + step, state_steps)
        total, target = _guard(orig, ctx, total)
    peak = float(total.max(initial=0.0))
    if peak > 0.0:
        states[name] = target
    return peak


def _resolve_arc(ctx: _Target, linear: str, arc: str, states: dict[str, Array]) -> float:
    rest = states[REST]
    orig_arc = states.get(arc, rest).copy()
    lin_delta = states.get(linear, rest) - rest
    half_orig = rest + 0.5 * lin_delta + (orig_arc - rest)
    arc_steps = (
        None if ctx.steps is None else np.minimum(ctx.steps, np.minimum(row_steps(orig_arc), row_steps(half_orig)))
    )
    total = np.zeros(len(ctx.spec.out), dtype=float)
    target_arc = orig_arc.copy()
    for _ in range(_COACTIVE_ROUNDS):
        arc_delta = target_arc - rest
        poses = [
            (
                rest + w * lin_delta + 4.0 * w * (1.0 - w) * arc_delta,
                [
                    (
                        other.states[REST]
                        + w * (other.states.get(linear, other.states[REST]) - other.states[REST])
                        + 4.0 * w * (1.0 - w) * (other.states.get(arc, other.states[REST]) - other.states[REST]),
                        a_tris,
                    )
                    for other, a_tris in ctx.occluders
                ],
            )
            for w in ARC_WEIGHTS
        ]
        shifts = batch_cross_shifts(poses, ctx.spec)
        step = np.zeros(len(ctx.spec.out), dtype=float)
        for w, found in zip(ARC_WEIGHTS, shifts, strict=True):
            step = np.maximum(step, found / (4.0 * w * (1.0 - w)))
        if not float(step.max(initial=0.0)):
            break
        total = _smooth(ctx, total + step, arc_steps)
        total, _ = _guard(half_orig, ctx, total)
        total, target_arc = _guard(orig_arc, ctx, total)
    peak = float(total.max(initial=0.0))
    if peak > 0.0:
        states[arc] = target_arc
    return peak


def _combined_pose(states: dict[str, Array], mix: Sequence[tuple[str, float]]) -> Array:
    rest = states[REST]
    return np.asarray(rest + sum(w * (states.get(m, rest) - rest) for m, w in mix))


def _resolve_mix(ctx: _Target, mix: tuple[tuple[str, float], ...], states: dict[str, Array]) -> float:
    rest = states[REST]
    receivers = [(m, w) for m, w in mix if m in states] or list(mix)
    orig = {m: states.get(m, rest).copy() for m, _ in receivers}
    comb_orig = _combined_pose(states, mix)
    mix_steps = None if ctx.steps is None else np.minimum(ctx.steps, row_steps(comb_orig))
    occluder_poses = [(_combined_pose(dict(other.states), mix), a_tris) for other, a_tris in ctx.occluders]
    denom = sum(w * w for _, w in receivers)
    total = np.zeros(len(ctx.spec.out), dtype=float)
    for _ in range(_COACTIVE_ROUNDS):
        b_comb = _combined_pose(states, mix)
        step = batch_cross_shifts([(b_comb, occluder_poses)], ctx.spec)[0]
        if not float(step.max(initial=0.0)):
            break
        total = _smooth(ctx, total + step, mix_steps)
        total, _ = _guard(comb_orig, ctx, total)
        for m, w in receivers:
            share = total * (w / denom)
            safe_m, _ = _guard(orig[m], ctx, share)
            if float(safe_m.min()) > float(share.min()):
                total = safe_m * (denom / w)
        for m, w in receivers:
            states[m] = apply_shift(orig[m], ctx.spec.out, total * (w / denom))
    return max((float((total * (w / denom)).max(initial=0.0)) for _, w in receivers), default=0.0)


def _active_mixes(surface: Surface, active_set: set[str]) -> list[tuple[tuple[str, float], ...]]:
    raw: list[tuple[tuple[str, float], ...]] = [
        tuple(sorted(((a, 1.0), (b, 1.0)))) for a, b in surface.co_active if a in active_set and b in active_set
    ]
    for mix in surface.co_mixes:
        active = tuple(sorted((m, w) for m, w in mix if m in active_set and w > 0.0))
        if len(active) >= _MIN_MIX:
            raw.append(active)
    return sorted(dict.fromkeys(raw), key=len)


def _resolve_mixes(ctx: _Target, surface: Surface, active_set: set[str], states: dict[str, Array]) -> float:
    mixes = _active_mixes(surface, active_set)
    if not mixes:
        return 0.0
    # Batch-check all active mixes in one BVH pass so already-clear mixes cost zero per-mix calls.
    poses = [
        (
            _combined_pose(states, mix),
            [(_combined_pose(dict(other.states), mix), a_tris) for other, a_tris in ctx.occluders],
        )
        for mix in mixes
    ]
    initial = batch_cross_shifts(poses, ctx.spec)
    peak = 0.0
    for mix, hit in zip(mixes, initial, strict=True):
        if float(hit.max(initial=0.0)):
            peak = max(peak, _resolve_mix(ctx, mix, states))
    return peak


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
    spec = CrossSpec(
        tris=b_tris,
        out=_out_vectors(target),
        clear_gap=gap * HEADROOM,
        cols=None if isinstance(target, Cut) else target.states[REST].shape[1],
    )
    ctx = _Target(
        spec=spec,
        occluders=occluders,
        closed=False if isinstance(target, Cut) else target.front is None,
        steps=None if isinstance(target, Cut) else row_steps(target.states[REST]),
        edges=_cut_edges(target.states[REST], b_tris) if isinstance(target, Cut) else None,
    )
    states = {k: v.copy() for k, v in target.states.items()}
    peak = _resolve_rest(ctx, states)
    names = sorted(({*states} | {s for other, _ in occluders for s in other.states}) - {REST})
    for name in names:
        peak = max(peak, _resolve_state(ctx, name, states))
    active_set = set(names)
    for linear, arc in surface.arc_pairs:
        if linear in active_set and arc in active_set:
            peak = max(peak, _resolve_arc(ctx, linear, arc, states))
    peak = max(peak, _resolve_mixes(ctx, surface, active_set, states))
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
