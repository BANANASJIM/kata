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
    CLOSURE_WEIGHTS,
    HEADROOM,
    CrossSpec,
    ShiftGuard,
    active_mixes,
    apply_shift,
    batch_cross_shifts,
    canonical_morph_key,
    distribute_guard_delta,
    guard_arc_deltas,
    guard_shift,
    max_clearance_shift,
    row_steps,
    safe_shift,
    smooth_cut,
    smooth_rows,
)
from kata.kernels.stroke.line import REST, XYZ, Surface, unit

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.stroke.draw import Drawn

type Array = NDArray[np.float64]

_MAX_ROUNDS = 8
_COACTIVE_ROUNDS = 6
_CONVERGE_ROUNDS = 4
_RAY_EPS = 1e-9


@dataclass(frozen=True)
class _Target:
    """Stroke geometry and earlier occluders shared across rest, pose, and co-active clearance passes."""

    spec: CrossSpec
    guard: ShiftGuard
    occluders: Sequence[tuple[Drawn | Cut, NDArray[np.uint32]]]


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


def _smooth(ctx: _Target, total: Array, steps: Array | None) -> Array:
    if steps is not None:
        return smooth_rows(total, steps)
    if ctx.guard.edges is not None:
        return smooth_cut(total, ctx.guard.edges)
    return total


def _guard(orig: Array, ctx: _Target, total: Array, steps: Array | None = None) -> tuple[Array, Array]:
    guard = ctx.guard if steps is None else replace(ctx.guard, steps=steps)
    return safe_shift(orig, total, guard)


def _min_steps(a: Array | None, b: Array | None) -> Array | None:
    if a is None:
        return b
    if b is None:
        return a
    return np.asarray(np.minimum(a, b), dtype=float)


def _combined_pose(states: Mapping[str, Array], mix: Sequence[tuple[str, float]]) -> Array:
    rest = states[REST]
    out = rest.copy()
    for m, w in mix:
        if m in states:
            out += w * (states[m] - rest)
    return out


class _Joint:
    """Cumulative, fold-guarded clearance solver for one stroke against earlier strokes."""

    def __init__(self, ctx: _Target, target: Drawn | Cut, surface: Surface, *, side: str | None = None) -> None:
        self.ctx = ctx
        self.surface = surface
        self.side = side
        self.n = len(ctx.spec.out)
        self.states = {k: v.copy() for k, v in target.states.items()}
        self.orig_keys = set(self.states)
        self.names = sorted(
            (self.orig_keys | {s for other, _ in ctx.occluders for s in other.states}) - {REST},
            key=lambda m: canonical_morph_key(m, side),
        )
        self.active_set = set(self.names)
        self.arc_pairs = sorted(
            (
                (linear, arc)
                for linear, arc in self.surface.arc_pairs
                if linear in self.active_set and arc in self.active_set
            ),
            key=lambda pair: (canonical_morph_key(pair[0], side), canonical_morph_key(pair[1], side)),
        )
        self.rest_shift = np.zeros(self.n, dtype=float)
        self.orig_targets: dict[str, Array] = {}
        self.state_steps: dict[str, Array | None] = {}
        self.corr: dict[str, Array] = {}
        self._stalled_mixes: set[tuple[tuple[str, float], ...]] = set()

    def _init_morphs(self) -> None:
        rest = self.states[REST]
        for name in self.names:
            orig = self.states.get(name, rest).copy()
            self.orig_targets[name] = orig
            self.state_steps[name] = (
                None if self.ctx.guard.steps is None else np.minimum(self.ctx.guard.steps, row_steps(orig))
            )
            self.corr[name] = np.zeros(self.n, dtype=float)

    def _update(self, name: str, extra: Array, steps: Array | None = None) -> bool:
        if not float(extra.max(initial=0.0)):
            return False
        before = self.corr[name]
        use_steps = self.state_steps[name] if steps is None else steps
        total = _smooth(self.ctx, before + extra, use_steps)
        total, moved = _guard(self.orig_targets[name], self.ctx, total, use_steps)
        changed = not np.array_equal(total, before)
        self.corr[name] = total
        self.states[name] = moved
        return changed

    def _stalled_span(
        self,
        poses: Sequence[tuple[Array, Sequence[tuple[Array, NDArray[np.uint32]]]]],
        hit_mask: NDArray[np.bool_],
    ) -> NDArray[np.bool_]:
        """Rows or vertices of target whose forward `+out` extrusion overlaps occluders touching `hit_mask`."""
        span = hit_mask.copy()
        gap = self.ctx.spec.clear_gap
        out = self.ctx.spec.out
        nz = np.abs(out) > _RAY_EPS
        inv = np.divide(1.0, out, out=np.zeros_like(out), where=nz)
        for b_pts, occluders in poses:
            b_hit = b_pts[hit_mask].reshape(-1, XYZ)
            h_min = b_hit.min(axis=0) - gap
            h_max = b_hit.max(axis=0) + gap
            row_min, row_max = (b_pts.min(axis=1), b_pts.max(axis=1)) if b_pts.ndim == XYZ else (b_pts, b_pts)
            for a_pts, a_tris in occluders:
                if not len(a_tris):
                    continue
                a_flat = a_pts.reshape(-1, XYZ)
                a_min, a_max = a_flat.min(axis=0), a_flat.max(axis=0)
                if (h_max < a_min).any() or (a_max < h_min).any():
                    continue
                d0 = a_min - gap - row_max
                d1 = a_max + gap - row_min
                t0, t1 = d0 * inv, d1 * inv
                axis_ok = (d0 <= 0.0) & (d1 >= 0.0)
                t_lo = np.where(nz, np.minimum(t0, t1), np.where(axis_ok, -np.inf, np.inf))
                t_hi = np.where(nz, np.maximum(t0, t1), np.where(axis_ok, np.inf, -np.inf))
                t_hi_min = t_hi.min(axis=1)
                span |= (t_lo.max(axis=1) <= t_hi_min) & (t_hi_min >= 0.0)
        return span

    def _flatten_morphs(
        self,
        names: Sequence[str],
        hit_mask: NDArray[np.bool_],
        poses: Sequence[tuple[Array, Sequence[tuple[Array, NDArray[np.uint32]]]]],
    ) -> bool:
        """Promote stalled uneven lifts across the overlapping occluder span using the stalled wave crest."""
        if not hit_mask.any():
            return False
        floors = {name: float(self.corr[name][hit_mask].max(initial=0.0)) for name in names}
        if not any(floor > 0.0 for floor in floors.values()):
            return False
        span = self._stalled_span(poses, hit_mask)
        changed = False
        for name, floor in floors.items():
            if floor <= 0.0:
                continue
            extra = np.where(span, np.maximum(floor - self.corr[name], 0.0), 0.0)
            if self._update(name, extra):
                changed = True
        return changed

    def _resolve_rest(self) -> None:
        base = {k: v.copy() for k, v in self.states.items()}
        total = np.zeros(self.n, dtype=float)
        rest_occluders = [(other.states[REST], a_tris) for other, a_tris in self.ctx.occluders]
        for _ in range(_MAX_ROUNDS):
            step = batch_cross_shifts([(self.states[REST], rest_occluders)], self.ctx.spec)[0]
            if not float(step.max(initial=0.0)):
                break
            total = _smooth(self.ctx, total + step, self.ctx.guard.steps)
            for orig in base.values():
                total, _ = _guard(orig, self.ctx, total)
                if float(total.max() - total.min()) == 0.0:
                    break
            for key, orig in base.items():
                self.states[key] = apply_shift(orig, self.ctx.spec.out, total)
        self.rest_shift = total

    def _resolve_state(self, name: str, *, flatten_on_stall: bool = False) -> bool:
        rest = self.states[REST]
        changed = False
        hit_mask = np.zeros(self.n, dtype=bool)
        last_poses: list[tuple[Array, list[tuple[Array, NDArray[np.uint32]]]]] = []
        for _ in range(_MAX_ROUNDS):
            target = self.states.get(name, rest)
            poses = [
                (
                    rest * (1.0 - w) + target * w,
                    [
                        (other.states[REST] * (1.0 - w) + other.states.get(name, other.states[REST]) * w, a_tris)
                        for other, a_tris in self.ctx.occluders
                    ],
                )
                for w in CLOSURE_WEIGHTS
            ]
            shifts = batch_cross_shifts(poses, self.ctx.spec)
            step = np.zeros(self.n, dtype=float)
            for w, found in zip(CLOSURE_WEIGHTS, shifts, strict=True):
                step = np.maximum(step, found / w)
            if not float(step.max(initial=0.0)):
                return changed
            hit_mask |= step > 0.0
            last_poses = poses
            if self._update(name, step):
                changed = True
        if flatten_on_stall and self._flatten_morphs((name,), hit_mask, last_poses):
            changed = True
            self._resolve_state(name)
        return changed

    def _guard_arc(self, linear: str, arc: str) -> set[str]:
        rest = self.states[REST]
        mutated: set[str] = set()
        for _ in range(_CONVERGE_ROUNDS):
            deltas = guard_arc_deltas(self.orig_targets, rest, (linear, arc), self.corr, self.ctx.guard)
            if not deltas:
                break
            pass_changed = {m for m, extra in deltas.items() if self._update(m, extra)}
            mutated.update(pass_changed)
            if not pass_changed:
                break
        return mutated

    def _guard_active_arcs(self) -> set[str]:
        mutated: set[str] = set()
        for linear, arc in self.arc_pairs:
            mutated.update(self._guard_arc(linear, arc))
        return mutated

    def _resolve_arc(self, linear: str, arc: str, *, flatten_on_stall: bool = False) -> set[str]:
        rest = self.states[REST]
        half_orig = rest + 0.5 * (self.orig_targets[linear] - rest) + (self.orig_targets[arc] - rest)
        arc_steps = _min_steps(self.state_steps[arc], None if self.ctx.guard.steps is None else row_steps(half_orig))
        mutated = self._guard_arc(linear, arc)
        hit_mask = np.zeros(self.n, dtype=bool)
        last_poses: list[tuple[Array, list[tuple[Array, NDArray[np.uint32]]]]] = []
        for _ in range(_COACTIVE_ROUNDS):
            lin_delta = self.states.get(linear, rest) - rest
            arc_delta = self.states.get(arc, rest) - rest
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
                        for other, a_tris in self.ctx.occluders
                    ],
                )
                for w in ARC_WEIGHTS
            ]
            shifts = batch_cross_shifts(poses, self.ctx.spec)
            step = np.zeros(self.n, dtype=float)
            for w, found in zip(ARC_WEIGHTS, shifts, strict=True):
                step = np.maximum(step, found / (4.0 * w * (1.0 - w)))
            if not float(step.max(initial=0.0)):
                return mutated
            hit_mask |= step > 0.0
            last_poses = poses
            if self._update(arc, step, arc_steps):
                mutated.add(arc)
                mutated.update(self._guard_arc(linear, arc))
        if flatten_on_stall and self._flatten_morphs((arc,), hit_mask, last_poses):
            mutated.add(arc)
            mutated.update(self._resolve_arc(linear, arc))
        return mutated

    def _mix_receivers(
        self,
        mix: tuple[tuple[str, float], ...],
        b_comb: Array,
        occluder_poses: Sequence[tuple[Array, NDArray[np.uint32]]],
    ) -> list[tuple[str, float]]:
        # Include morphs active on target or overlapping occluders so low-weight gaze morphs never absorb full lifts.
        b_flat = b_comb.reshape(-1, XYZ)
        b_min, b_max = b_flat.min(axis=0), b_flat.max(axis=0) + self.ctx.spec.clear_gap
        relevant = set(self.states)
        for (other, _), (a_pts, _) in zip(self.ctx.occluders, occluder_poses, strict=True):
            a_flat = a_pts.reshape(-1, XYZ)
            if not ((b_max < a_flat.min(axis=0)).any() or (a_flat.max(axis=0) + self.ctx.spec.clear_gap < b_min).any()):
                relevant.update(other.states)
        return [(m, w) for m, w in mix if m in relevant] or list(mix)

    def _apply_mix_lift(
        self,
        mix: tuple[tuple[str, float], ...],
        receivers: Sequence[tuple[str, float]],
        comb_orig: Array,
        mix_steps: Array | None,
        need: Array,
    ) -> set[str]:
        mutated: set[str] = set()
        comb_corr = np.zeros(self.n, dtype=float)
        for m, w in mix:
            comb_corr += w * self.corr[m]
        target = _smooth(self.ctx, comb_corr + need, mix_steps)
        target, _ = _guard(comb_orig, self.ctx, target, mix_steps)
        delta = np.maximum(target - comb_corr, 0.0)
        denom = sum(w * w for _, w in receivers)
        for m, w in receivers:
            if self._update(m, delta * (w / denom), _min_steps(self.state_steps[m], mix_steps)):
                mutated.add(m)
        after = np.zeros(self.n, dtype=float)
        for m, w in mix:
            after += w * self.corr[m]
        if float(after.max() - after.min()) > 0.0:
            mix_guard = self.ctx.guard if mix_steps is None else replace(self.ctx.guard, steps=mix_steps)
            safe_after, _, window = guard_shift(comb_orig, after, mix_guard)
            top_up = np.maximum(safe_after - after, 0.0)
            for m, extra in distribute_guard_delta(mix, self.corr, top_up, window).items():
                if self._update(m, extra, _min_steps(self.state_steps[m], mix_steps)):
                    mutated.add(m)
        return mutated

    def _resolve_mix(
        self,
        mix: tuple[tuple[str, float], ...],
        *,
        flatten_on_stall: bool = False,
    ) -> tuple[set[str], bool]:
        rest = self.states[REST]
        comb_orig = rest.copy()
        for m, w in mix:
            comb_orig += w * (self.orig_targets[m] - rest)
        mix_steps = _min_steps(self.ctx.guard.steps, None if self.ctx.guard.steps is None else row_steps(comb_orig))
        occluder_poses = [(_combined_pose(other.states, mix), a_tris) for other, a_tris in self.ctx.occluders]
        receivers: list[tuple[str, float]] | None = None
        mutated: set[str] = set()
        hit_mask = np.zeros(self.n, dtype=bool)
        last_pose: tuple[Array, list[tuple[Array, NDArray[np.uint32]]]] | None = None
        for _ in range(_COACTIVE_ROUNDS):
            b_comb = _combined_pose(self.states, mix)
            step = batch_cross_shifts([(b_comb, occluder_poses)], self.ctx.spec)[0]
            if not float(step.max(initial=0.0)):
                return mutated, True
            hit_mask |= step > 0.0
            last_pose = (b_comb, occluder_poses)
            if receivers is None:
                receivers = self._mix_receivers(mix, b_comb, occluder_poses)
            mutated.update(self._apply_mix_lift(mix, receivers, comb_orig, mix_steps, step))
        if flatten_on_stall and receivers is not None and last_pose is not None:
            names = [m for m, _ in receivers]
            if self._flatten_morphs(names, hit_mask, (last_pose,)):
                mutated.update(names)
                extra, converged = self._resolve_mix(mix)
                return mutated | extra, converged
        return mutated, False

    def _resolve_mixes(
        self,
        mixes: Sequence[tuple[tuple[str, float], ...]],
        *,
        induced: bool = False,
    ) -> set[str]:
        if not mixes:
            return set()
        mutated_all: set[str] = set()
        seen_hit: set[tuple[tuple[str, float], ...]] = set()
        for pass_idx in range(_CONVERGE_ROUNDS):
            check = [mix for mix in mixes if mix not in self._stalled_mixes]
            if not check:
                break
            # Re-batch live states after any mix mutates corr so newly induced crossings in other mixes are not skipped.
            poses = [
                (
                    _combined_pose(self.states, mix),
                    [(_combined_pose(other.states, mix), a_tris) for other, a_tris in self.ctx.occluders],
                )
                for mix in check
            ]
            hits = batch_cross_shifts(poses, self.ctx.spec)
            pass_mutated: set[str] = set()
            for mix, hit in zip(check, hits, strict=True):
                if float(hit.max(initial=0.0)):
                    newly_induced = induced or (pass_idx > 0 and mix not in seen_hit)
                    seen_hit.add(mix)
                    changed, converged = self._resolve_mix(mix, flatten_on_stall=newly_induced)
                    pass_mutated.update(changed)
                    if not converged:
                        self._stalled_mixes.add(mix)
            mutated_all.update(pass_mutated)
            if not pass_mutated:
                break
        return mutated_all

    def _resolve_active_arcs(self, trigger: set[str] | None = None, *, flatten_on_stall: bool = False) -> set[str]:
        mutated: set[str] = set()
        for linear, arc in self.arc_pairs:
            if trigger is not None and linear not in trigger and arc not in trigger:
                continue
            mutated.update(self._resolve_arc(linear, arc, flatten_on_stall=flatten_on_stall))
        return mutated

    def _guard_mixes(self, mixes: Sequence[tuple[tuple[str, float], ...]]) -> set[str]:
        if not mixes or not len(self.ctx.spec.tris):
            return set()
        rest = self.states[REST]
        mutated: set[str] = set()
        for _ in range(_CONVERGE_ROUNDS):
            pass_mutated: set[str] = set()
            for mix in mixes:
                comb_corr = np.zeros(self.n, dtype=float)
                for m, w in mix:
                    comb_corr += w * self.corr[m]
                if float(comb_corr.max() - comb_corr.min()) <= 0.0:
                    continue
                comb_orig = rest.copy()
                for m, w in mix:
                    comb_orig += w * (self.orig_targets[m] - rest)
                mix_steps = _min_steps(
                    self.ctx.guard.steps, None if self.ctx.guard.steps is None else row_steps(comb_orig)
                )
                mix_guard = self.ctx.guard if mix_steps is None else replace(self.ctx.guard, steps=mix_steps)
                safe_comb, _, window = guard_shift(comb_orig, comb_corr, mix_guard)
                delta = np.maximum(safe_comb - comb_corr, 0.0)
                for m, extra in distribute_guard_delta(mix, self.corr, delta, window).items():
                    if self._update(m, extra, _min_steps(self.state_steps[m], mix_steps)):
                        pass_mutated.add(m)
            mutated.update(pass_mutated)
            if not pass_mutated:
                break
        return mutated

    def _guard_all(self, mixes: Sequence[tuple[tuple[str, float], ...]]) -> set[str]:
        mutated: set[str] = set()
        for _ in range(_CONVERGE_ROUNDS):
            step = self._guard_mixes(mixes) | self._guard_active_arcs()
            mutated.update(step)
            if not step:
                break
        return mutated

    def run(self) -> float:
        self._resolve_rest()
        self._init_morphs()
        for name in self.names:
            self._resolve_state(name)
        mixes = active_mixes(self.surface, self.active_set, side=self.side)
        arc_changed = self._resolve_active_arcs()
        mix_changed = self._resolve_mixes(mixes)
        guard_changed = self._guard_all(mixes)
        pending_states = arc_changed | mix_changed | guard_changed
        pending_mixes = bool(guard_changed)
        for _ in range(_CONVERGE_ROUNDS):
            if not pending_states and not pending_mixes:
                break
            state_changed = {
                name
                for name in sorted(pending_states, key=lambda m: canonical_morph_key(m, self.side))
                if self._resolve_state(name, flatten_on_stall=True)
            }
            arc_changed = self._resolve_active_arcs(pending_states | state_changed, flatten_on_stall=True)
            need_mix = pending_mixes or bool(state_changed or arc_changed)
            mix_changed = self._resolve_mixes(mixes, induced=True) if need_mix else set()
            guard_changed = self._guard_all(mixes) if (state_changed or arc_changed or mix_changed) else set()
            pending_states = arc_changed | mix_changed | guard_changed
            pending_mixes = bool(guard_changed)
        return max_clearance_shift(self.rest_shift, self.corr, self.surface, self.active_set, mixes)


def clear_strokes(
    target: Drawn | Cut,
    earlier: Sequence[Drawn | Cut],
    surface: Surface,
    gap: float,
    *,
    side: str | None = None,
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
    guard = ShiftGuard(
        tris=b_tris,
        out=spec.out,
        closed=False if isinstance(target, Cut) else target.front is None,
        steps=None if isinstance(target, Cut) else row_steps(target.states[REST]),
        edges=_cut_edges(target.states[REST], b_tris) if isinstance(target, Cut) else None,
    )
    ctx = _Target(spec=spec, guard=guard, occluders=occluders)
    solver = _Joint(ctx, target, surface, side=side)
    peak = solver.run()
    if peak == 0.0:
        return target
    states = solver.states
    if isinstance(target, Cut):
        return replace(target, states=states, clearance=target.clearance + peak)
    body = target.body
    if body is not None:
        front_cols = body.grids[REST].shape[1]
        body = replace(body, grids={k: v[:, :front_cols] for k, v in states.items()})
    normals = {k: surface.transferred(v, k) for k, v in states.items()} if target.normals else target.normals
    return replace(target, states=states, body=body, normals=normals, clearance=target.clearance + peak)
