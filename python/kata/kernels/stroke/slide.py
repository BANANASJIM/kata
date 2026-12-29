"""Strokes that slide independently over the surface.

Such a stroke has places of its own in some states. It is a sheet of its own, not a piece of the skin: the skin it comes
to lie over there goes on moving, so it stays in front of all that this skin does.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import ray_hits
from kata.kernels.stroke.band import OnSkin, faces_front
from kata.kernels.stroke.line import REST, SMOOTH, XY, XYZ, Anchors, profile, unit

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


def _family(state: str) -> str:
    """States with the same first segment replace one another."""
    return state.split(".", maxsplit=1)[0]


class Sliding(OnSkin):
    """A stroke with places of its own in some states."""

    def grids(self) -> tuple[dict[str, Array], Anchors, dict[str, float]]:
        """Its points in every state, where they are on the skin at rest, and how far off the skin its poses have it."""
        stroke, surface = self.stroke, self.surface
        shape = (len(self.at), len(self.x), XYZ)
        depth = profile(stroke.depth, self.at)[:, None, None] * (1 - stroke.rear_share)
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


def clearance(surface: Surface, grids: dict[str, Array], facing: Array, lift: float) -> tuple[float, float]:
    """Move whole cross sections forward, preserving the thickness and the parent edge in each pose."""
    flat = faces_front(facing)
    out = np.broadcast_to([0.0, 0.0, 1.0], facing.shape) if flat else facing
    skin = _Skin(surface, np.stack(list(grids.values())), flat=flat)
    still = np.zeros_like(skin.points)
    rest = grids[REST]

    def gaps(grid: Array, shift: Array) -> Array:
        # Look between rows and across each face as well as at the rim and outer edge.
        across = np.concatenate([grid, (grid[:, 1:] + grid[:, :-1]) / 2], axis=1)
        sample = np.concatenate([across, (across[1:] + across[:-1]) / 2])
        ways = np.concatenate([out, unit(out[1:] + out[:-1])])
        return skin.front(sample, np.broadcast_to(ways[:, None], sample.shape), shift)

    def required(gap: Array) -> Array:
        extra = np.fmax.reduce(gap + lift, axis=1, initial=0.0)
        extra = np.where(extra > np.finfo(np.float32).eps, extra, 0.0)
        rows, between = extra[: len(rest)], extra[len(rest) :]
        rows[:-1] = np.maximum(rows[:-1], between)
        rows[1:] = np.maximum(rows[1:], between)
        return np.asarray(rows[:, None, None])

    orig = set(grids)
    base = gaps(rest, still)
    landed = float(np.isfinite(base[: len(rest), : rest.shape[1]]).mean())
    height = required(base)
    direction = out[:, None]
    grids[REST] = rest + direction * height
    names = (orig | skin.states.keys()) - {REST}
    corrections: dict[str, Array] = {}
    for name in sorted(names):
        target = grids.get(name, grids[REST])
        shift = skin.states.get(name, still)
        extra = np.zeros_like(height)
        for weight in _ON_THE_WAY:
            between = grids[REST] * (1 - weight) + target * weight
            extra = np.maximum(extra, required(gaps(between, shift * weight)) / weight)
        corrections[name] = extra
        grids[name] = target + direction * extra

    for a, b in surface.co_active:
        if a in names and b in names:
            combined = grids[a] + grids[b] - grids[REST]
            shift = skin.states.get(a, still) + skin.states.get(b, still)
            lack = required(gaps(combined, shift)) / 2
            for name in (a, b):
                corrections[name] += lack
                grids[name] += direction * lack
    for name in names - orig:
        if not np.any(corrections[name]):
            del grids[name]
    return landed, max(float(h.max()) for h in (height, *corrections.values()))


class _Skin:
    """The skin around some places and between them, with what each state does to it."""

    def __init__(self, surface: Surface, places: Array, *, flat: bool = False) -> None:
        self.flat = flat
        self.co_active = surface.co_active
        axes = slice(XY) if flat else slice(XYZ)
        spots = places.reshape(-1, XYZ)[:, axes]
        around = _AROUND if flat else _BEFORE
        low, high = spots.min(axis=0) - around, spots.max(axis=0) + around
        shifts = {name: shift[:, axes] for name, shift in surface.states.items()}
        still = np.zeros_like(surface.positions[:, axes])
        # Wherever a state takes a point, it is there on the way.
        first = surface.positions[:, axes] + np.minimum.reduce([still, *shifts.values()])
        last = surface.positions[:, axes] + np.maximum.reduce([still, *shifts.values()])
        for a, b in surface.co_active:
            if a in shifts and b in shifts:
                together = surface.positions[:, axes] + shifts[a] + shifts[b]
                first, last = np.minimum(first, together), np.maximum(last, together)
        triangles = surface.triangles
        inside = ((last[triangles].max(axis=1) >= low) & (first[triangles].min(axis=1) <= high)).all(axis=1)
        triangles = triangles[inside]
        points, corners = np.unique(triangles, return_inverse=True)
        self.points, self.triangles = surface.positions[points], corners.reshape(-1, 3).astype(np.uint32)
        self.states = {
            name: shift[points]
            for name, shift in surface.states.items()
            if np.linalg.norm(shift[points], axis=1).max(initial=0) > _STILL
        }

    def under(self, pose: str, carried: Mapping[str, Array]) -> list[_Move]:
        """All the skin may do while a stroke goes into a pose, and how that carries the stroke along."""
        still = np.zeros_like(self.points)
        others = [name for name in self.states if _family(name) != _family(pose)]
        mixes = [{name: part} for name in others for part in _HALFWAY]
        mixes.extend({a: 1.0, b: 1.0} for a, b in self.co_active if a in others and b in others)
        own = self.states.get(pose)
        found = [_Move(self, own, still)]
        for mix in mixes:
            shift = sum((part * self.states[name] for name, part in mix.items()), still)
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
