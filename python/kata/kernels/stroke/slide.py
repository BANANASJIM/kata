"""Strokes that slide independently over the surface.

Such a stroke has places of its own in some states. It is a sheet of its own, not a piece of the skin: the skin it comes
to lie over there goes on moving, so it stays in front of all that this skin does.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import ray_hits
from kata.kernels.stroke.band import OnSkin, faces_front
from kata.kernels.stroke.guard import (
    ARC_WEIGHTS,
    CLOSURE_WEIGHTS,
    CrossSpec,
    ShiftGuard,
    active_mixes,
    batch_cross_shifts,
    canonical_morph_key,
    distribute_guard_delta,
    grid_triangles,
    guard_arc_deltas,
    guard_shift,
    max_clearance_shift,
    row_steps,
    safe_shift,
    smooth_rows,
)
from kata.kernels.stroke.line import REST, SMOOTH, XY, XYZ, Anchors, crown, profile, unit

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.stroke.line import Surface

type Array = NDArray[np.float64]
# How far the stroke is on its way, and how far a state of the skin is, where it is looked at whether it is covered.
_ON_THE_WAY = (0.25, 0.5, 0.75, 1.0)
_HALFWAY = (0.5, 1.0)
# How much of one pose there is while it gives way to another.
_BETWEEN = (0.25, 0.5, 0.75)
# How far around the stroke skin counts, and from how far in front it is looked for, in metres.
_AROUND = 0.004
_BEFORE = 0.02
# How many times its lift one that goes with the skin may stand off that where it arrives, for what is on the way.
_SPARE = 2.0
# A state that moves the skin around it less than this does nothing to it.
_STILL = 1e-5
# Steps over which what the skin does is evened out along it.
_EVEN = 2.0
# Iterative triangle-vs-skin crossing refinement rounds and minimum crossing clearance headroom.
_REFINE_ROUNDS = 4
_CROSS_GAP = 2e-5
_MIN_MIX = 2


def _family(state: str) -> str:
    """States with the same first segment replace one another."""
    return state.split(".", maxsplit=1)[0]


class Sliding(OnSkin):
    """A stroke with places of its own in some states."""

    def grids(self) -> tuple[dict[str, Array], Anchors, dict[str, float]]:
        """Its points in every state, where they are on the skin at rest, and how far off the skin its poses have it."""
        stroke, surface = self.stroke, self.surface
        shape = (len(self.at), len(self.x), XYZ)
        depth = (profile(stroke.depth, self.at)[:, None] * crown(self.x, stroke.bevel)[None, :])[..., None] * (
            1 - stroke.rear_share
        )
        places = self._places(np.ones(shape[0]))
        drawn = places.read(surface.at(stroke.base)).reshape(shape)

        def on_skin(places: Anchors, state: str) -> tuple[Array, Array]:
            """The sheet without its thickness, and which way that goes."""
            up = unit(places.read(surface.normals(state))).reshape(shape)
            return places.read(surface.at(state)).reshape(shape) + up * stroke.lift, up

        rest, up = on_skin(places, REST)
        states, off, carried = {REST: rest + up * depth}, {}, {}
        own = {_family(name) for name in stroke.states}
        for name, shift in sorted(surface.states.items()):
            if name in stroke.states or not np.any(moved := places.read(shift)):
                continue
            if _family(name) in own:
                share = self._narrower(drawn, places.read(surface.at(name)).reshape(shape))
                sheet, way = on_skin(self._places(share), name)
            else:
                # It is carried along as one thing, and does not take on the waves of the skin below.
                place, out, way = rest + self._evened(moved.reshape(shape)), self.band(REST).out, up
                height, _ = self._height(place, out, rest, _Skin(surface, np.stack([rest, place])).only(name))
                sheet = place + out[:, None] * np.maximum(height, 0)[..., None]
            states[name], carried[name] = sheet + way * depth, sheet - rest
        poses = {}
        for name in stroke.states:
            band = self.band(name)
            place = band.line[:, None] + band.across[:, None] * (self.half[:, None] * self.x)[..., None]
            skin = _Skin(surface, np.stack([rest, place]), flat=self.front(name)).under(name, carried)
            poses[name] = _Pose(place, band.out[:, None], *self._height(place, band.out, rest, skin))
        for one, other in combinations(poses, 2):
            if _family(one) == _family(other):
                self._between((one, other), poses, rest, carried)
        for name, pose in poses.items():
            states[name] = pose.place + pose.out * (pose.height[..., None] + depth)
            off[name] = float(np.nan_to_num(pose.height - pose.alone).max(initial=0.0))
        return states, places, off

    @cached_property
    def landed(self) -> float:
        """How much of the sheet has skin behind it at rest, 0 to 1."""
        base = self.stroke.base
        if not self.front(base):
            return 1.0
        band = self.band(base)
        place = band.line[:, None] + band.across[:, None] * (self.half[:, None] * self.x)[..., None]
        _, missed = self.surface.seen(place.reshape(-1, XYZ)[:, :XY], base)
        weight = np.repeat(self.half, len(self.x))
        return float(weight[~missed].sum() / weight.sum())

    @cached_property
    def x(self) -> Array:
        """How far across each column is, -1 to 1."""
        steps = int(np.ceil(float(self.width.max()) / self.stroke.spacing / 2))
        return np.linspace(-1, 1, 2 * max(1, steps) + 1)

    def _places(self, share: Array) -> Anchors:
        """Where the sheet is on the skin it was drawn on, each row so much narrower."""
        band = self.band(self.stroke.base)
        wide = band.across[:, None] * (self.half * share)[:, None, None] * self.x[None, :, None]
        return self.under((band.line[:, None] + wide).reshape(-1, XYZ), self.stroke.base)

    def _evened(self, moved: Array) -> Array:
        """How the skin moves the whole stroke, row by row, without what it does to parts of a row."""
        near = np.exp(-(((self.at[:, None] - self.at) / SMOOTH) ** 2))
        row = near @ moved.mean(axis=1) / near.sum(axis=1, keepdims=True)
        return np.asarray(np.broadcast_to(row[:, None], moved.shape))

    def _narrower(self, drawn: Array, now: Array) -> Array:
        """How much of its width each row takes to be no wider than drawn where the skin is stretched."""
        wide = []
        for grid in (drawn, now):
            ahead = unit(np.gradient(grid[:, len(self.x) // 2], axis=0))[:, None]
            wide.append(np.linalg.norm(np.cross(np.diff(grid, axis=1), ahead), axis=2).sum(axis=1))
        rows = np.arange(len(drawn))
        near = np.exp(-(((rows[:, None] - rows) / _EVEN) ** 2))
        return np.asarray(np.minimum(1.0, near @ wide[0] / np.maximum(near @ wide[1], np.finfo(float).tiny)))

    def _height(self, place: Array, out: Array, rest: Array, moves: Sequence[_Move]) -> tuple[Array, Array]:
        """How far in front of some places the sheet has to be to stay before the skin, and to stay so with no move."""
        ways = np.array(_ON_THE_WAY)[:, None, None, None]
        out = np.broadcast_to(out[:, None], place.shape)
        between = (1 - ways) * rest + ways * place
        height = np.full(place.shape[:2], np.nan)
        alone = height
        for move in moves:
            at = between + (0.0 if move.carried is None else move.carried)
            front = move.front(at, np.broadcast_to(out, at.shape))
            need = (front + self.stroke.lift) / ways[..., 0]
            most = np.fmax.reduce(need, axis=0)
            if move.along is not None:
                # One that goes with the skin crosses its folds on the way, and is not held off it afterwards for that.
                most = np.fmin(most, need[-1] + _SPARE * self.stroke.lift)
            height = np.fmax(height, most)
            if move.alone:
                alone = need[-1]
        return _filled(height), alone

    def _between(
        self, names: tuple[str, str], poses: Mapping[str, _Pose], rest: Array, carried: Mapping[str, Array]
    ) -> None:
        """Move two poses forward by what the stroke lacks to stay before the skin while one gives way to the other."""
        ends = [poses[name] for name in names]
        flat = all(self.front(name) for name in names)
        skin = _Skin(self.surface, np.stack([rest, *(end.place for end in ends)]), flat=flat)
        still = np.zeros_like(skin.points)
        moves = skin.under(names[0], carried)
        for share in _BETWEEN:
            parts = (share, 1 - share)
            at, out, height = (
                sum(part * value for part, value in zip(parts, values, strict=True))
                for values in zip(*((end.place, end.out, end.height) for end in ends), strict=True)
            )
            out = np.broadcast_to(unit(out), at.shape)
            own = sum(
                (part * skin.states[name] for part, name in zip(parts, names, strict=True) if name in skin.states),
                still,
            )
            for move in moves:
                front = skin.front(at if move.carried is None else at + move.carried, out, move.there + own)
                lack = np.maximum(np.nan_to_num(front + self.stroke.lift - height), 0)
                height = height + lack
                for end in ends:
                    end.height += lack


class _Clearance:
    """Smooth, fold-guarded, triangle-refined clearance solver for one drawn sheet against local skin."""

    def __init__(  # noqa: PLR0913
        self,
        surface: Surface,
        grids: dict[str, Array],
        facing: Array,
        lift: float,
        *,
        closed: bool = False,
        side: str | None = None,
    ) -> None:
        flat = faces_front(facing)
        self.surface, self.grids, self.lift, self.closed, self.side = surface, grids, lift, closed, side
        self.out = np.broadcast_to([0.0, 0.0, 1.0], facing.shape) if flat else facing
        self.skin = _Skin(surface, np.stack(list(grids.values())), flat=flat)
        self.still = np.zeros_like(self.skin.points)
        rest = grids[REST]
        self.rows = len(rest)
        self.rest_steps = row_steps(rest)
        tris = grid_triangles(grids, closed=closed)
        self.spec = CrossSpec(
            tris=tris,
            out=self.out,
            clear_gap=max(lift, _CROSS_GAP),
            cols=rest.shape[1],
            include_coplanar=lift > 0.0,
        )
        self.guard = ShiftGuard(tris=tris, out=self.out, closed=closed, steps=self.rest_steps)
        self.orig = set(grids)
        self.names = (self.orig | self.skin.states.keys()) - {REST}
        self.arc_pairs = sorted(
            ((linear, arc) for linear, arc in self.surface.arc_pairs if linear in self.names and arc in self.names),
            key=lambda pair: (canonical_morph_key(pair[0], side), canonical_morph_key(pair[1], side)),
        )
        self.orig_targets: dict[str, Array] = {}
        self.state_steps: dict[str, Array] = {}
        self.corrections: dict[str, Array] = {}

    @property
    def _can_refine(self) -> bool:
        return bool(len(self.spec.tris) and len(self.skin.triangles))

    def _gaps(self, grid: Array, shift: Array) -> Array:
        # Look between rows and across each face as well as at the rim and outer edge.
        across = np.concatenate([grid, (grid[:, 1:] + grid[:, :-1]) / 2], axis=1)
        sample = np.concatenate([across, (across[1:] + across[:-1]) / 2])
        ways = np.concatenate([self.out, unit(self.out[1:] + self.out[:-1])])
        return self.skin.front(sample, np.broadcast_to(ways[:, None], sample.shape), shift)

    def _required_rows(self, gap: Array) -> Array:
        extra = np.fmax.reduce(gap + self.lift, axis=1, initial=0.0)
        extra = np.where(extra > np.finfo(np.float32).eps, extra, 0.0)
        rows, between = extra[: self.rows].copy(), extra[self.rows :]
        rows[:-1] = np.maximum(rows[:-1], between)
        rows[1:] = np.maximum(rows[1:], between)
        return np.asarray(rows, dtype=float)

    def _update(self, name: str, extra: Array, steps: Array | None = None) -> bool:
        if not float(extra.max(initial=0.0)):
            return False
        before = self.corrections[name]
        use_steps = self.state_steps[name] if steps is None else steps
        total = smooth_rows(before + extra, use_steps)
        total, moved = safe_shift(self.orig_targets[name], total, replace(self.guard, steps=use_steps))
        changed = not np.array_equal(total, before)
        self.corrections[name] = total
        self.grids[name] = moved
        return changed

    def _resolve_rest(self) -> tuple[float, Array]:
        rest = self.grids[REST]
        base = self._gaps(rest, self.still)
        landed = float(np.isfinite(base[: self.rows, : rest.shape[1]]).mean())
        height = smooth_rows(self._required_rows(base), self.rest_steps)
        height, rest_now = safe_shift(rest, height, self.guard)
        if self._can_refine:
            for _ in range(_REFINE_ROUNDS):
                step = batch_cross_shifts([(rest_now, [(self.skin.points, self.skin.triangles)])], self.spec)[0]
                if not float(step.max(initial=0.0)):
                    break
                height = smooth_rows(height + step, self.rest_steps)
                height, rest_now = safe_shift(rest, height, self.guard)
        self.grids[REST] = rest_now
        return landed, height

    def _init_singles(self) -> None:
        rest = self.grids[REST]
        for name in sorted(self.names, key=lambda m: canonical_morph_key(m, self.side)):
            orig = self.grids.get(name, rest)
            self.orig_targets[name] = orig
            self.state_steps[name] = np.minimum(self.rest_steps, row_steps(orig))
            self.corrections[name] = np.zeros(self.rows, dtype=float)
            self.grids[name] = orig

    def _resolve_one_single(self, name: str) -> bool:
        rest = self.grids[REST]
        shift = self.skin.states.get(name, self.still)
        changed = False
        raw = np.zeros(self.rows, dtype=float)
        now = self.grids[name]
        for w in CLOSURE_WEIGHTS:
            between = rest * (1.0 - w) + now * w
            raw = np.maximum(raw, self._required_rows(self._gaps(between, shift * w)) / w)
        if self._update(name, raw):
            changed = True
        if self._can_refine:
            for _ in range(_REFINE_ROUNDS):
                now = self.grids[name]
                poses = [
                    (rest * (1.0 - w) + now * w, [(self.skin.points + shift * w, self.skin.triangles)])
                    for w in CLOSURE_WEIGHTS
                ]
                step = np.zeros(self.rows, dtype=float)
                for w, found in zip(CLOSURE_WEIGHTS, batch_cross_shifts(poses, self.spec), strict=True):
                    step = np.maximum(step, found / w)
                if not float(step.max(initial=0.0)):
                    break
                if self._update(name, step):
                    changed = True
        return changed

    def _guard_arc(self, linear: str, arc: str) -> set[str]:
        rest = self.grids[REST]
        mutated: set[str] = set()
        for _ in range(_REFINE_ROUNDS):
            deltas = guard_arc_deltas(self.orig_targets, rest, (linear, arc), self.corrections, self.guard)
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

    def _resolve_one_arc(self, linear: str, arc: str) -> set[str]:
        rest = self.grids[REST]
        l_shift = self.skin.states.get(linear, self.still)
        a_shift = self.skin.states.get(arc, self.still)
        half_orig = rest + 0.5 * (self.orig_targets[linear] - rest) + (self.orig_targets[arc] - rest)
        arc_steps = np.minimum(self.state_steps[arc], row_steps(half_orig))
        mutated = self._guard_arc(linear, arc)

        raw = np.zeros(self.rows, dtype=float)
        for w in ARC_WEIGHTS:
            aw = 4.0 * w * (1.0 - w)
            comb = rest + w * (self.grids[linear] - rest) + aw * (self.grids[arc] - rest)
            raw = np.maximum(raw, self._required_rows(self._gaps(comb, w * l_shift + aw * a_shift)) / aw)
        if self._update(arc, raw, arc_steps):
            mutated.add(arc)
            mutated.update(self._guard_arc(linear, arc))
        if not self._can_refine:
            return mutated
        for _ in range(_REFINE_ROUNDS):
            poses = [
                (
                    rest + w * (self.grids[linear] - rest) + 4.0 * w * (1.0 - w) * (self.grids[arc] - rest),
                    [(self.skin.points + w * l_shift + 4.0 * w * (1.0 - w) * a_shift, self.skin.triangles)],
                )
                for w in ARC_WEIGHTS
            ]
            step = np.zeros(self.rows, dtype=float)
            for w, found in zip(ARC_WEIGHTS, batch_cross_shifts(poses, self.spec), strict=True):
                step = np.maximum(step, found / (4.0 * w * (1.0 - w)))
            if not float(step.max(initial=0.0)):
                break
            if self._update(arc, step, arc_steps):
                mutated.add(arc)
                mutated.update(self._guard_arc(linear, arc))
        return mutated

    def _resolve_active_arcs(self, trigger: set[str] | None = None) -> set[str]:
        mutated: set[str] = set()
        for linear, arc in self.arc_pairs:
            if trigger is not None and linear not in trigger and arc not in trigger:
                continue
            mutated.update(self._resolve_one_arc(linear, arc))
        return mutated

    def _apply_mix_lift(
        self,
        mix: tuple[tuple[str, float], ...],
        need: Array,
    ) -> set[str]:
        rest = self.grids[REST]
        comb_orig = np.asarray(rest + sum(w * (self.orig_targets[m] - rest) for m, w in mix), dtype=float)
        mix_steps = np.minimum(self.rest_steps, row_steps(comb_orig))
        zero = np.zeros(self.rows, dtype=float)
        comb_corr = np.asarray(sum((w * self.corrections[m] for m, w in mix), zero), dtype=float)
        mix_guard = replace(self.guard, steps=mix_steps)
        target = smooth_rows(comb_corr + need, mix_steps)
        target, _ = safe_shift(comb_orig, target, mix_guard)
        delta = np.maximum(target - comb_corr, 0.0)
        denom = sum(w * w for _, w in mix)
        mutated = {
            m for m, w in mix if self._update(m, delta * (w / denom), np.minimum(self.state_steps[m], mix_steps))
        }
        after = np.asarray(sum((w * self.corrections[m] for m, w in mix), zero), dtype=float)
        if float(after.max() - after.min()) > 0.0:
            safe_after, _, window = guard_shift(comb_orig, after, mix_guard)
            top_up = np.maximum(safe_after - after, 0.0)
            for m, extra in distribute_guard_delta(mix, self.corrections, top_up, window).items():
                if self._update(m, extra, np.minimum(self.state_steps[m], mix_steps)):
                    mutated.add(m)
        return mutated

    def _resolve_one_mix(self, mix: tuple[tuple[str, float], ...], skin_shift: Array) -> set[str]:
        rest = self.grids[REST]
        skin_pose = (self.skin.points + skin_shift, self.skin.triangles)
        mutated: set[str] = set()
        for _ in range(_REFINE_ROUNDS):
            comb = np.asarray(rest + sum(w * (self.grids[m] - rest) for m, w in mix), dtype=float)
            step = batch_cross_shifts([(comb, [skin_pose])], self.spec)[0]
            if not float(step.max(initial=0.0)):
                break
            mutated.update(self._apply_mix_lift(mix, step))
        return mutated

    def _resolve_mixes(self, mixes: Sequence[tuple[tuple[str, float], ...]]) -> set[str]:
        if not mixes:
            return set()
        rest = self.grids[REST]
        shifts = [
            np.asarray(sum((w * self.skin.states.get(m, self.still) for m, w in mix), self.still), dtype=float)
            for mix in mixes
        ]
        mutated: set[str] = set()
        for mix, shift in zip(mixes, shifts, strict=True):
            comb = np.asarray(rest + sum(w * (self.grids[m] - rest) for m, w in mix), dtype=float)
            lack = self._required_rows(self._gaps(comb, shift))
            if float(lack.max(initial=0.0)):
                mutated.update(self._apply_mix_lift(mix, lack))
        if not self._can_refine:
            return mutated
        # Batch pre-check all mixes in one BVH pass, then resolve only hitting mixes sequentially on live grids.
        poses = [
            (
                np.asarray(rest + sum(w * (self.grids[m] - rest) for m, w in mix), dtype=float),
                [(self.skin.points + shift, self.skin.triangles)],
            )
            for mix, shift in zip(mixes, shifts, strict=True)
        ]
        for mix, shift, hit in zip(mixes, shifts, batch_cross_shifts(poses, self.spec), strict=True):
            if float(hit.max(initial=0.0)):
                mutated.update(self._resolve_one_mix(mix, shift))
        return mutated

    def _guard_mixes(self, mixes: Sequence[tuple[tuple[str, float], ...]]) -> set[str]:
        if not mixes or not len(self.spec.tris):
            return set()
        rest = self.grids[REST]
        zero = np.zeros(self.rows, dtype=float)
        mutated: set[str] = set()
        for _ in range(_REFINE_ROUNDS):
            pass_mutated: set[str] = set()
            for mix in mixes:
                comb_corr = np.asarray(sum((w * self.corrections[m] for m, w in mix), zero), dtype=float)
                if float(comb_corr.max() - comb_corr.min()) <= 0.0:
                    continue
                comb_orig = np.asarray(rest + sum(w * (self.orig_targets[m] - rest) for m, w in mix), dtype=float)
                mix_steps = np.minimum(self.rest_steps, row_steps(comb_orig))
                safe_comb, _, window = guard_shift(comb_orig, comb_corr, replace(self.guard, steps=mix_steps))
                delta = np.maximum(safe_comb - comb_corr, 0.0)
                for m, extra in distribute_guard_delta(mix, self.corrections, delta, window).items():
                    if self._update(m, extra, np.minimum(self.state_steps[m], mix_steps)):
                        pass_mutated.add(m)
            mutated.update(pass_mutated)
            if not pass_mutated:
                break
        return mutated

    def _guard_all(self, mixes: Sequence[tuple[tuple[str, float], ...]]) -> set[str]:
        mutated: set[str] = set()
        for _ in range(_REFINE_ROUNDS):
            step = self._guard_mixes(mixes) | self._guard_active_arcs()
            mutated.update(step)
            if not step:
                break
        return mutated

    def run(self) -> tuple[float, float]:
        landed, height = self._resolve_rest()
        self._init_singles()
        for name in sorted(self.names, key=lambda m: canonical_morph_key(m, self.side)):
            self._resolve_one_single(name)
        mixes = active_mixes(self.surface, self.names, side=self.side)
        arc_changed = self._resolve_active_arcs()
        mix_changed = self._resolve_mixes(mixes)
        guard_changed = self._guard_all(mixes)
        pending_states = arc_changed | mix_changed | guard_changed
        pending_mixes = bool(mix_changed or guard_changed)
        for _ in range(_REFINE_ROUNDS):
            if not pending_states and not pending_mixes:
                break
            state_changed = {
                name
                for name in sorted(pending_states, key=lambda m: canonical_morph_key(m, self.side))
                if self._resolve_one_single(name)
            }
            arc_changed = self._resolve_active_arcs(pending_states | state_changed)
            need_mix = pending_mixes or bool(state_changed or arc_changed)
            mix_changed = self._resolve_mixes(mixes) if need_mix else set()
            guard_changed = self._guard_all(mixes) if (state_changed or arc_changed or mix_changed) else set()
            pending_states = arc_changed | mix_changed | guard_changed
            pending_mixes = bool(mix_changed or guard_changed)
        for name in self.names - self.orig:
            if not np.any(self.corrections[name]):
                del self.grids[name]
        morph_deltas = {
            m: (self.corrections[m] - height if m in self.orig else self.corrections[m]) for m in self.names
        }
        return landed, max_clearance_shift(height, morph_deltas, self.surface, self.names, mixes)


def clearance(  # noqa: PLR0913
    surface: Surface,
    grids: dict[str, Array],
    facing: Array,
    lift: float,
    *,
    closed: bool = False,
    side: str | None = None,
) -> tuple[float, float]:
    """Move whole cross sections forward, preserving the thickness and the parent edge in each pose."""
    return _Clearance(surface, grids, facing, lift, closed=closed, side=side).run()


class _Skin:
    """The skin around some places and between them, with what each state does to it."""

    def __init__(self, surface: Surface, places: Array, *, flat: bool = False) -> None:
        self.flat = flat
        self.co_active = surface.co_active
        self.co_mixes = surface.co_mixes
        self.arc_pairs = surface.arc_pairs
        axes = slice(XY) if flat else slice(XYZ)
        spots = places.reshape(-1, XYZ)[:, axes]
        around = _AROUND if flat else _BEFORE
        low, high = spots.min(axis=0) - around, spots.max(axis=0) + around
        tri_first, tri_last = surface.swept_bounds(flat=flat)
        inside = ((tri_last >= low) & (tri_first <= high)).all(axis=1)
        triangles = surface.triangles[inside]
        points, corners = np.unique(triangles, return_inverse=True)
        self.points, self.triangles = surface.positions[points], corners.reshape(-1, 3).astype(np.uint32)
        self.states = {
            name: shift[points]
            for name, shift in sorted(surface.states.items())
            if np.linalg.norm(shift[points], axis=1).max(initial=0) > _STILL
        }

    def under(self, pose: str, carried: Mapping[str, Array]) -> list[_Move]:
        """All the skin may do while a stroke goes into a pose, and how that carries the stroke along."""
        still = np.zeros_like(self.points)
        others = [name for name in self.states if _family(name) != _family(pose)]
        mixes: list[dict[str, float]] = [{name: part} for name in others for part in _HALFWAY]
        mixes.extend({a: 1.0, b: 1.0} for a, b in self.co_active if a in others and b in others)
        mixes.extend({linear: 0.5, arc: 1.0} for linear, arc in self.arc_pairs if linear in others and arc in others)
        for co_mix in self.co_mixes:
            present = {m: w for m, w in co_mix if m in others}
            if len(present) >= _MIN_MIX:
                mixes.append(present)
        own = self.states.get(pose)
        found = [_Move(self, own, still)]
        for mix in mixes:
            shift = np.asarray(sum((part * self.states[name] for name, part in mix.items()), still), dtype=float)
            grids = [part * carried[name] for name, part in mix.items() if name in carried]
            found.append(_Move(self, own, shift, np.sum(grids, axis=0) if grids else None, alone=False))
        return found

    def only(self, state: str) -> list[_Move]:
        """One state of the skin that comes as the stroke goes along with it."""
        return [_Move(self, self.states.get(state), np.zeros_like(self.points))]

    def front(self, places: Array, out: Array, shift: Array) -> Array:
        """How far in front of some places the skin comes that faces the same way, nan where there is none."""
        at, to, points = places.reshape(-1, XYZ), out.reshape(-1, XYZ), self.points + shift
        if not len(points):
            return np.full(places.shape[:-1], np.nan)
        before = points[:, 2].max() - at[:, 2] + _BEFORE if self.flat else np.full(len(at), _BEFORE)
        hits = ray_hits(points.astype(np.float32), self.triangles, at + to * before[:, None], -to, all_hits=True)
        ray, distance, triangle = (np.asarray(hits[key]) for key in ("ray", "distance", "triangle_row"))
        corners = points[self.triangles[triangle]]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        faces = (normals * to[ray]).sum(axis=1) > 0
        found = np.full(len(at), np.inf)
        np.minimum.at(found, ray[faces], distance[faces])
        if not self.flat:
            found[found > 2 * _BEFORE] = np.inf
        return np.where(np.isfinite(found), before - found, np.nan).reshape(places.shape[:-1])


@dataclass
class _Pose:
    """A sheet where it was drawn for a state, and how far in front of that it is."""

    place: Array
    out: Array
    height: Array
    # The least it could be if the skin did nothing else, nan over an opening.
    alone: Array


@dataclass(frozen=True)
class _Move:
    """Something the skin does under a stroke."""

    skin: _Skin
    # What comes with the stroke, as far along as that is, and what is there all the way.
    along: Array | None
    there: Array
    # What it does to the stroke by carrying it along.
    carried: Array | None = None
    # Nothing else happens but the pose.
    alone: bool = True

    def front(self, places: Array, out: Array) -> Array:
        """How far the skin comes in front of places on the way, the first axis of which is how far along they are."""
        if self.along is None:
            return self.skin.front(places, out, self.there)
        return np.stack(
            [
                self.skin.front(at, to, self.there + self.along * way)
                for at, to, way in zip(places, out, _ON_THE_WAY, strict=True)
            ]
        )


def _filled(height: Array) -> Array:
    """Heights with those over an opening taken from around them."""
    known = np.isfinite(height)
    if known.all() or not known.any():
        return np.nan_to_num(height)
    here, there = np.argwhere(~known), np.argwhere(known)
    off = np.linalg.norm(here[:, None] - there, axis=2)
    weight = 1 / np.maximum(off, 1) ** 4
    filled = height.copy()
    filled[~known] = weight @ height[known] / weight.sum(axis=1)
    return filled
