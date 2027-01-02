"""A driver with its states, lines on it, and the turning and smoothing strokes need."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from kata.kernels.native.mesh import ray_hits, vertex_normals
from kata.kernels.native.rig import closest_points

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

type Array = NDArray[np.float64]
REST = ""
XY = 2
XYZ = 3
# How far around it a stroke looks for the skin at first, in metres, and how much farther each time it finds none.
_NEAR = 0.01
_WIDER = 4.0
# How far along a curve its small waves are evened out, and how far around it the skin counts for which way it faces,
# as shares of its length.
SMOOTH = 0.15
_AROUND = 0.3
_ZERO = 1e-6


def unit(vectors: Array) -> Array:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)


def dot(a: Array, b: Array) -> Array:
    return np.asarray((a * b).sum(axis=-1, keepdims=True))


def crown(x: Array, bevel: float) -> Array:
    """Smooth transverse thickness crown in `[1 - bevel, 1]` across `x in [-1, 1]`."""
    if bevel == 0.0:
        return np.ones_like(x, dtype=float)
    return np.asarray(1.0 - 0.5 * bevel * (1.0 - np.cos(np.pi * np.clip(x, -1.0, 1.0))), dtype=float)


def share_along(points: Array) -> Array:
    """Distance along a line, 0 to 1."""
    steps = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if steps[-1] == 0:
        message = "the points lie on one another"
        raise ValueError(message)
    return np.asarray(steps / steps[-1])


def knots(points: Array) -> Array:
    """Where the places a stroke was given stand along it, 0 to 1, each further than the one before."""
    at = share_along(points)
    if len(same := np.flatnonzero(np.diff(at) <= np.finfo(np.float32).eps)):
        message = f"points {same[0]} and {same[0] + 1}, counted from 0, are the same place; leave one out"
        raise ValueError(message)
    return at


def profile(values: Array | None, at: Array) -> Array:
    """Values given at even steps along a stroke, read smoothly and never beyond the ones around."""
    if values is None:
        return np.zeros(len(at))
    if len(values) == 1:
        return np.full(len(at), values[0])
    # A monotone cubic: level at each peak, and its slope elsewhere the harmonic mean of those beside it.
    rise = np.diff(values)
    before, after = rise[:-1], rise[1:]
    even = before * after > 0
    middle = np.divide(2 * before * after, before + after, out=np.zeros(len(before)), where=even)
    ends = [(3 * rise[i] - rise[j]) / 2 if len(rise) > 1 else rise[0] for i, j in ((0, 1), (-1, -2))]
    bounded = [np.clip(end, *sorted((0.0, 3 * rise[i]))) for end, i in zip(ends, (0, -1), strict=True)]
    slope = np.r_[bounded[0], middle, bounded[1]]
    x = np.asarray(at, dtype=float) * len(rise)
    i = np.clip(x.astype(int), 0, len(rise) - 1)
    u = x - i
    return np.asarray(
        values[i] + rise[i] * u**2 * (3 - 2 * u) + slope[i] * u * (1 - u) ** 2 - slope[i + 1] * u**2 * (1 - u)
    )


def read_at(values: Array, at: Array, where: Array | float) -> Array:
    """Rows of `values`, which stand at `at`, read at other places."""
    where = np.asarray(where, dtype=float)
    columns = [np.interp(where, at, column) for column in values.reshape(len(values), -1).T]
    return np.stack(columns, axis=-1).reshape(*where.shape, *values.shape[1:])


def _clamped_slopes(points: Array, knots: Array) -> Array:
    """Chord-clamped cubic Hermite tangents preventing overshoot or loopback on compressed intervals."""
    span = np.diff(knots)
    secant = np.diff(points, axis=0) / span[:, None]
    if len(points) <= XY:
        return np.repeat(secant, 2, axis=0)
    slope = np.gradient(points, knots, axis=0, edge_order=2)
    # Quadratic endpoint extrapolation can flip backward against a compressed end chord; fall back to the end secant.
    for end, seg in ((0, 0), (-1, -1)):
        if float(np.dot(slope[end], secant[seg])) < 0.0:
            slope[end] = secant[seg]
    speed = np.linalg.norm(secant, axis=1)
    cap = np.empty(len(points), dtype=float)
    cap[0], cap[-1] = 3.0 * speed[0], 3.0 * speed[-1]
    cap[1:-1] = 3.0 * np.minimum(speed[:-1], speed[1:])
    mag = np.linalg.norm(slope, axis=1)
    scale = np.divide(cap, mag, out=np.ones_like(mag), where=mag > cap)
    slope = slope * scale[:, None]
    mag = np.linalg.norm(slope, axis=1)
    pair = np.hypot(mag[:-1], mag[1:])
    limit = 3.0 * speed
    tau_seg = np.divide(limit, pair, out=np.ones_like(speed), where=pair > limit)
    tau = np.ones(len(points), dtype=float)
    tau[:-1] = np.minimum(tau[:-1], tau_seg)
    tau[1:] = np.minimum(tau[1:], tau_seg)
    return np.asarray(slope * tau[:, None], dtype=float)


def spline(points: Array, knots: Array, at: Array) -> Array:
    """A smooth line through `points`, which stand at `knots`."""
    slope = _clamped_slopes(points, knots)
    i = np.clip(np.searchsorted(knots, at, side="right") - 1, 0, len(knots) - 2)
    span = (knots[i + 1] - knots[i])[:, None]
    u = (at - knots[i])[:, None] / span
    a, b, da, db = points[i], points[i + 1], slope[i] * span, slope[i + 1] * span
    return np.asarray(
        a * (1 + 2 * u) * (1 - u) ** 2 + da * u * (1 - u) ** 2 + b * u**2 * (3 - 2 * u) - db * u**2 * (1 - u)
    )


def turned(vectors: Array, before: Array, after: Array) -> Array:
    """Vectors carried by the least turn that takes the direction `before` to `after`."""
    a, b = unit(before), unit(after)
    axis, cosine = np.cross(a, b), dot(a, b)
    # At a full reversal every axis across `a` turns as little. Lines that meet there keep the vectors as they are.
    share = np.divide(1.0, 1.0 + cosine, out=np.zeros_like(cosine), where=cosine > -1 + 1e-9)
    return np.asarray(vectors * cosine + np.cross(axis, vectors) + axis * dot(axis, vectors) * share)


@dataclass(frozen=True)
class Surface:
    """The driver: its triangles, its points in each state, and what each point hangs on."""

    positions: Array
    triangles: NDArray[Any]
    states: Mapping[str, Array]
    # From a point to the centre its skin turns about. Zero for skin that only shifts.
    hinge: Array
    co_active: tuple[tuple[str, str], ...] = ()
    co_mixes: tuple[tuple[tuple[str, float], ...], ...] = ()
    arc_pairs: tuple[tuple[str, str], ...] = ()
    shading: Array | None = None
    # Shapes it is drawn on that are no states of what is drawn.
    poses: dict[str, Array] = field(default_factory=dict)
    _points: dict[str, Array] = field(default_factory=dict)
    _normals: dict[str, Array] = field(default_factory=dict)
    _bounds: dict[bool, tuple[Array, Array]] = field(default_factory=dict)
    _shift_extent: dict[str, Array] = field(default_factory=dict)

    @cached_property
    def _rest_tri_bounds(self) -> tuple[Array, Array]:
        corners = self.positions[self.triangles]
        return np.asarray(corners.min(axis=1)), np.asarray(corners.max(axis=1))

    def _state_extent(self, state: str) -> Array:
        if state not in self._shift_extent:
            shift = self.states.get(state, self.poses.get(state))
            self._shift_extent[state] = (
                np.zeros(XYZ, dtype=float) if shift is None or not len(shift) else np.asarray(np.abs(shift).max(axis=0))
            )
        return self._shift_extent[state]

    def swept_bounds(self, *, flat: bool) -> tuple[Array, Array]:
        """Per-triangle AABB bounds across rest, single morphs, arcs, and co-active combinations."""
        if flat not in self._bounds:
            axes = slice(XY) if flat else slice(XYZ)
            pos = self.positions[:, axes]
            shifts = {name: shift[:, axes] for name, shift in self.states.items()}
            still = np.zeros_like(pos)
            first = pos + np.minimum.reduce([still, *shifts.values()])
            last = pos + np.maximum.reduce([still, *shifts.values()])
            for a, b in self.co_active:
                if a in shifts and b in shifts:
                    together = pos + shifts[a] + shifts[b]
                    first, last = np.minimum(first, together), np.maximum(last, together)
            for linear, arc in self.arc_pairs:
                if linear in shifts and arc in shifts:
                    # Bezier middle control point C1 = pos + 0.5*L + 2*A bounds w*L + 4*w*(1-w)*A for all w in [0, 1].
                    hull = pos + 0.5 * shifts[linear] + 2.0 * shifts[arc]
                    first, last = np.minimum(first, hull), np.maximum(last, hull)
            for mix in self.co_mixes:
                present = [(m, w) for m, w in mix if m in shifts]
                if len(present) >= XY:
                    together = pos + sum((w * shifts[m] for m, w in present), still)
                    first, last = np.minimum(first, together), np.maximum(last, together)
            self._bounds[flat] = (
                np.asarray(first[self.triangles].min(axis=1)),
                np.asarray(last[self.triangles].max(axis=1)),
            )
        return self._bounds[flat]

    def at(self, state: str) -> Array:
        """The points in one state."""
        shift = self.states.get(state, self.poses.get(state))
        if shift is None:
            return self.positions
        if state not in self._points:
            self._points[state] = self.positions + shift
        return self._points[state]

    def normals(self, state: str) -> Array:
        """Smooth normals in one state."""
        if state not in self._normals:
            points = self.at(state).astype(np.float32)
            self._normals[state] = np.asarray(vertex_normals(points, self.triangles), dtype=float)
        return self._normals[state]

    def nearest(self, points: Array, state: str = REST) -> Anchors:
        """The places closest to some points."""
        return self._closest(points, state)[0]

    def transferred(self, grid: Array, state: str) -> Array:
        """Sample the actual triangle corners so a split shading normal stays on its side of the seam."""
        anchors, rows = self._closest(grid.reshape(-1, XYZ), state)
        if self.shading is None:
            normals = anchors.read(self.normals(state))
        else:
            normals = np.einsum("nk,nkc->nc", anchors.weights, self.shading[rows])
            length = np.linalg.norm(normals, axis=-1, keepdims=True)
            invalid = ~np.isfinite(length) | (length <= _ZERO)
            if invalid.any():
                normals = np.where(invalid, anchors.read(self.normals(state)), normals)
        return unit(normals).reshape(grid.shape)

    def _closest(self, points: Array, state: str) -> tuple[Anchors, NDArray[Any]]:
        low, high = self._rest_tri_bounds
        extent = self._state_extent(state)
        p_min, p_max = points.min(axis=0), points.max(axis=0)
        at_state = self.at(state)
        reach = _NEAR
        while True:
            # Only the triangles around can be closest, once none beyond them could be.
            pad = reach + extent
            beside = (high >= p_min - pad) & (low <= p_max + pad)
            rows = np.flatnonzero(beside.all(axis=1))
            if len(rows):
                sub = at_state[self.triangles[rows]]
                mesh = {"positions": sub.reshape(-1, XYZ).astype(np.float32)}
                mesh["indices"] = np.arange(3 * len(rows)).reshape(-1, 3)
                found = closest_points(mesh, points.astype(np.float32), np.arange(len(rows)))
                if len(rows) == len(self.triangles) or float(found["distance"].max()) <= reach:
                    weights = np.asarray(found["barycentric"], dtype=float)
                    chosen = rows[found["triangle"]]
                    return Anchors(self.triangles[chosen], weights), chosen
            reach *= _WIDER

    def seen(self, xy: Array, state: str = REST) -> tuple[Anchors, NDArray[np.bool_]]:
        """The frontmost places at some x and y, and which of them have none, so that their places mean nothing.

        Only skin that faces the front counts. Back faces may be visible through openings.
        """
        points = self.at(state)
        corners = points[self.triangles][..., :XY]
        beside = (corners.max(axis=1) >= xy.min(axis=0)) & (corners.min(axis=1) <= xy.max(axis=0))
        a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        triangles = self.triangles[beside.all(axis=1) & (a[:, 0] * b[:, 1] > a[:, 1] * b[:, 0])]
        origins = np.c_[xy, np.full(len(xy), float(points[:, 2].max()) + 1.0)]
        hits = ray_hits(points.astype(np.float32), triangles, origins, np.tile([0.0, 0.0, -1.0], (len(xy), 1)))
        order = np.lexsort((hits["distance"], hits["ray"]))
        ray, first = np.unique(hits["ray"][order], return_index=True)
        rows = order[first]
        places = Anchors(np.zeros((len(xy), 3), dtype=int), np.zeros((len(xy), 3)))
        places.points[ray] = triangles[hits["triangle_row"][rows]]
        places.weights[ray] = hits["barycentric"][rows]
        return places, np.isin(np.arange(len(xy)), ray, invert=True)


@dataclass(frozen=True)
class Anchors:
    """Places on the driver: three of its points and their weights for each."""

    points: NDArray[Any]
    weights: Array

    def read(self, values: Array) -> Array:
        """What the driver's points carry, at these places."""
        return np.asarray(np.einsum("nk,nkc->nc", self.weights, values[self.points]))


def nearest_share(line: Array, points: Array, at: Array | None = None) -> Array:
    """Project points onto segments and return the corresponding fractions of length."""
    if at is None:
        at = share_along(line)

    line = line[:, : points.shape[1]]
    k, fraction = nearest_segment(line[:-1], line[1:], points)
    return np.asarray(at[k] + fraction * np.diff(at)[k])


def nearest_segment(start: Array, end: Array, points: Array) -> tuple[NDArray[Any], Array]:
    """Project onto a set of segments, including disconnected runs on a fork."""
    step = end - start
    length = np.maximum((step * step).sum(axis=1), np.finfo(float).tiny)
    share = np.clip(np.einsum("nsc,sc->ns", points[:, None] - start, step) / length, 0, 1)
    off = np.linalg.norm(points[:, None] - start - share[..., None] * step, axis=2)
    k = off.argmin(axis=1)
    return k, np.asarray(share[np.arange(len(k)), k])


@dataclass(frozen=True)
class Curve:
    """A line of the driver, in order."""

    surface: Surface
    anchors: Anchors

    def points(self, state: str) -> Array:
        """The line in one state."""
        return self.anchors.read(self.surface.at(state))

    @cached_property
    def at(self) -> Array:
        """How far along each point stands, 0 to 1."""
        return share_along(self.points(REST))

    def on(self, t: Array, state: str) -> Array:
        """Places so far along the line in one state."""
        return read_at(self.points(state), self.at, t)

    def moves(self, state: str) -> bool:
        """Whether a state of the driver moves this line."""
        return state in self.surface.states and bool(np.any(self.anchors.read(self.surface.states[state])))

    def nearest(self, points: Array) -> Array:
        """How far along the line the places closest to some points are, for points of two or three numbers."""
        return nearest_share(self.points(REST), points, self.at)

    def carried(self, offsets: Array, t: Array, state: str) -> Array:
        """Offsets from places on the line, turned with the skin as it slides."""
        arm = read_at(self.anchors.read(self.surface.hinge), self.at, t)
        shift = read_at(self.points(state) - self.points(REST), self.at, t)
        return np.where(np.any(arm != 0, axis=1, keepdims=True), turned(offsets, -arm, shift - arm), offsets)

    @cached_property
    def _around(self) -> Array:
        """Which way the skin around each point faces, as at a rim it turns in and says little by itself."""
        line, surface = self.points(REST), self.surface
        reach = _AROUND * float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        near = np.flatnonzero(
            ((surface.positions >= line.min(axis=0) - reach) & (surface.positions <= line.max(axis=0) + reach)).all(
                axis=1
            )
        )
        off = np.linalg.norm(line[:, None] - surface.positions[near], axis=2)
        return np.asarray(np.maximum(0, 1 - off / reach) @ surface.normals(REST)[near])

    def facing(self, t: Array) -> Array:
        """Which way the skin along the line faces, without its small waves."""
        near = np.exp(-(((t[:, None] - self.at) / SMOOTH) ** 2)) * np.gradient(self.at)
        return unit(near @ self._around)

    def heading(self, t: Array) -> Array:
        """Which way the line runs."""
        return unit(read_at(np.gradient(self.points(REST), self.at, axis=0), self.at, t))


class StrokeSpec(Protocol):
    """Inputs for placing a band on a surface."""

    @property
    def surface(self) -> Surface: ...

    @property
    def places(self) -> Array: ...

    @property
    def states(self) -> Mapping[str, Array]: ...

    @property
    def width(self) -> Array | None: ...

    @property
    def depth(self) -> Array | None: ...

    @property
    def normals(self) -> str: ...

    @property
    def rear_share(self) -> float: ...

    @property
    def bevel(self) -> float: ...

    @property
    def snap_boundary(self) -> bool: ...

    @property
    def on(self) -> Curve | StrokeSpec | None: ...

    @property
    def sign(self) -> float: ...

    @property
    def lift(self) -> float: ...

    @property
    def spacing(self) -> float: ...

    @property
    def base(self) -> str: ...

    def place(self, rows: Array) -> Array: ...
    def rows(self, points: Array) -> Array: ...
