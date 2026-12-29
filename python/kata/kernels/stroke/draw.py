"""Ribbons, sheets and points drawn from a few places on a surface, in every state that surface takes.

A stroke lies on the surface, hangs on a curve of it, fills from such a curve out to the places given, or grows out of
another stroke. Each vertex keeps its place in every state, so the differences between states are morphs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.stroke.cut import Cut, Laid
from kata.kernels.stroke.line import (
    REST,
    SMOOTH,
    XYZ,
    Curve,
    Surface,
    dot,
    knots,
    profile,
    read_at,
    share_along,
    spline,
    turned,
    unit,
)
from kata.kernels.stroke.slide import Sliding, clearance

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

type Array = NDArray[np.float64]
# Rows a stroke has at least and at most.
_ROWS = (5, 129)
_SHEET = np.array([0.0, 0.2, 0.45, 0.75, 1.0])
_POINT = np.linspace(0.0, 1.0, 5)
# Share of a point over which its width turns perpendicular to its path.
_RISE = 0.3
# Beyond this lean a stroke runs along its curve rather than away from it.
_ALONG = (0.7, 0.98)


@dataclass(frozen=True)
class Stroke:
    """What to draw. Places are rows of two, three or four numbers, on the side `sign` gives."""

    surface: Surface
    places: Array
    states: Mapping[str, Array]
    width: Array | None
    depth: Array | None
    on: Curve | Stroke | None
    sign: float
    lift: float
    spacing: float
    # Lies on the skin though its places are given from a curve.
    laid: bool = False
    # The state its places are in.
    base: str = REST
    rear_share: float = 0.0
    normals: str = "skin"
    snap_boundary: bool = True
    under: float = 0.0

    @cached_property
    def drawn(self) -> Drawn | Cut:
        """The stroke in every state it takes: a grid of points, or a piece of the skin."""
        if isinstance(self.on, Stroke):
            grid = _Grown(self, self.on.drawn).build()
        elif self.on is None or self.laid:
            if not self.states:
                return Laid(self).build()
            grid = _slid(self)
        else:
            line = _Hanging(self, self.on)
            grid = line.sheet() if self.width is None else line.ribbon()
        if self.normals == "geometry":
            return grid
        normals = {name: self.surface.transferred(points, name) for name, points in grid.states.items()}
        return replace(grid, normals=normals)

    def place(self, rows: Array) -> Array:
        """Places as the caller wrote them, on this side."""
        x = 0 if rows.shape[1] < XYZ + 1 else 1
        signed = rows.copy()
        signed[:, x] *= self.sign
        return signed

    def rows(self, points: Array) -> Array:
        """Even steps along a line, 0 to 1."""
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        return np.linspace(0, 1, int(np.clip(np.ceil(length / self.spacing) + 1, *_ROWS)))


@dataclass(frozen=True)
class Drawn:
    """A grid of points per state, its UVs, and which way its front faces: None for a grid closed around itself.

    `follow` reads what the driver's points carry at each row and column. `relative` holds the places given as places on
    the curve, and `body` is what another stroke can grow out of.
    """

    states: Mapping[str, Array]
    uv: Array
    front: Array | None
    follow: Callable[[Array], Array]
    relative: Mapping[str, Array] = field(default_factory=dict)
    body: _Body | None = None
    # How far each pose has it stand off the skin, and how much of it is on the skin at rest, 0 to 1.
    off: Mapping[str, float] = field(default_factory=dict)
    landed: float = 1.0
    clearance: float = 0.0
    normals: Mapping[str, Array] = field(default_factory=dict)

    def sheet(self, uv: Array | None) -> dict[str, Any]:
        """The grid as `native.sheets` takes it, its UVs inside the box `uv` when one is given."""
        rest = self.states[REST]
        down, over = np.diff(rest, axis=0)[:, :-1], np.diff(rest, axis=1)[:-1]
        front = rest - rest.mean(axis=1, keepdims=True) if self.front is None else self.front
        outside = float(dot(np.cross(down, over), front[:-1, :-1]).sum()) > 0
        box = np.array([0.0, 0.0, 1.0, 1.0]) if uv is None else uv
        return {
            "rows": rest,
            "states": {name: points for name, points in self.states.items() if name != REST},
            "uvs": box[:2] + self.uv * (box[2:] - box[:2]),
            "closed": self.front is None,
            "normals": self.normals.get(REST),
            "state_normals": {name: normals for name, normals in self.normals.items() if name},
            "flip": not outside,
        }


class _Hanging:
    """A stroke on a curve of the driver."""

    def __init__(self, stroke: Stroke, curve: Curve) -> None:
        self.stroke = stroke
        self.curve = curve
        own, self.t, self.off = self._read(stroke.places)
        self.knots = knots(own)
        self.names = [REST, *sorted({n for n in curve.surface.states if curve.moves(n)} | stroke.states.keys())]
        self.at = stroke.rows(spline(own, self.knots, stroke.rows(own)))
        self.lines = {name: spline(self.controls(name), self.knots, self.at) for name in self.names}

    def _read(self, rows: Array, t: Array | None = None, state: str = REST) -> tuple[Array, Array, Array]:
        """Places as points, where they hang along the curve, and how far off it."""
        rows = self.stroke.place(rows)
        if rows.shape[1] > XYZ:
            t, off = rows[:, 0], rows[:, 1:]
            return self._on(t, state) + off, t, off
        t = self.curve.nearest(rows) if t is None else t
        base = self._on(t, state)
        if rows.shape[1] == XYZ:
            return rows, t, rows - base
        # As deep as the curve, unless the skin there comes further forward and would hide it.
        found, missed = self.stroke.surface.seen(rows, state)
        skin = found.read(self.stroke.surface.at(state))[:, 2] + self.stroke.lift
        points = np.c_[rows, np.where(missed, base[:, 2], np.maximum(base[:, 2], skin))]
        return points, t, points - base

    def _on(self, t: Array, state: str) -> Array:
        return self.curve.on(t, state)

    def controls(self, state: str) -> Array:
        """Where the places given are in a state: as drawn for it, or carried by the curve."""
        if state in self.stroke.states:
            return self._read(self.stroke.states[state], self.t, state)[0]
        return self._on(self.t, state) + (self.off if state == REST else self.curve.carried(self.off, self.t, state))

    def relative(self) -> dict[str, Array]:
        """Every place as how far along the curve it is and how far off, for use on another driver."""
        sign = np.array([self.stroke.sign, 1.0, 1.0])
        found = {REST: np.c_[self.t, self.off * sign]}
        for name in self.stroke.states:
            _, t, off = self._read(self.stroke.states[name], self.t, name)
            found[name] = np.c_[t, off * sign]
        return found

    def _follow(self, t: Array) -> Callable[[Array], Array]:
        nodes = self.curve.anchors
        return lambda values: read_at(nodes.read(values), self.curve.at, t)[:, None]

    def ribbon(self) -> Drawn:
        """A band of its own width about the line, flat or with a front and a back."""
        rest = self.lines[REST]
        t = read_at(self.t, self.knots, self.at)
        heading = unit(np.gradient(rest, axis=0))
        side, facing = self.curve.heading(t), self.curve.facing(t)
        lean = np.abs(dot(heading, side))
        run = np.clip((lean - _ALONG[0]) / (_ALONG[1] - _ALONG[0]), 0, 1)
        across = unit(side - heading * dot(side, heading))
        flat = unit(np.cross(facing, heading))
        across = across * np.where(dot(np.cross(heading, across), facing) < 0, -1, 1)
        # Turned over on the other side, so that a picture on the strokes is mirrored with them.
        across = self.stroke.sign * unit((1 - run) * across + run * flat)
        half = profile(self.stroke.width, self.at)[:, None] / 2
        columns = np.linspace(0, 1, 3)
        grids = {}
        for name, line in self.lines.items():
            ahead = unit(np.gradient(line, axis=0))
            over = turned(across, heading, ahead)
            wide = over * half
            grid = line[:, None] + wide[:, None] * (2 * columns - 1)[:, None]
            grids[name] = _card(self.stroke, grid, self.at, self.stroke.sign * np.cross(ahead, over))
        return self._finish(grids, t, columns)

    def sheet(self) -> Drawn:
        """Fill from the rim to the outer line, tapering any specified depth to zero at the edge."""
        t = np.maximum.accumulate(read_at(self.t, self.knots, self.at))
        facing = self.curve.facing(t)
        grids = {}
        near = np.exp(-(((self.at[:, None] - self.at) / SMOOTH) ** 2))
        edge = self.lines[REST]
        # Choose one face for the entire blade, including poses where it turns past the viewer.
        raw = np.cross(np.gradient(edge, axis=0), edge - self._on(t, REST))
        side = -1 if dot(raw, facing).sum() < 0 else 1
        for name, edge in self.lines.items():
            root = self._on(t, name)
            reach = edge - root
            raw = np.cross(np.gradient(edge, axis=0), reach)
            up = near @ raw
            up = side * unit(up - unit(reach) * dot(up, unit(reach)))
            grid = root[:, None] + reach[:, None] * _SHEET[:, None]
            grids[name] = _card(self.stroke, grid, self.at, up, 1 - _SHEET)
        return self._finish(grids, t, _SHEET)

    def _finish(self, grids: dict[str, Array], t: Array, columns: Array) -> Drawn:
        facing = self.curve.facing(t)
        landed, extra = clearance(self.stroke.surface, grids, facing, self.stroke.lift)
        follow = self._follow(t)
        body = _Body(
            facing, follow, {name: grid[:, : len(columns)] for name, grid in grids.items()}, self.stroke.width is None
        )
        uv, front = _layout(grids[REST], self.at, columns, facing)
        return Drawn(grids, uv, front, follow, self.relative(), body, landed=landed, clearance=extra)


def _card(stroke: Stroke, grid: Array, at: Array, front: Array, taper: Array | float = 1.0) -> Array:
    depth = profile(stroke.depth, at)
    if not depth.any():
        return grid
    offset = (depth[:, None] * taper)[..., None] * front[:, None]
    back = grid - stroke.rear_share * offset
    return np.concatenate([back + offset, back[:, ::-1]], axis=1)


def _layout(grid: Array, at: Array, columns: Array, facing: Array) -> tuple[Array, Array | None]:
    if grid.shape[1] == len(columns):
        return _uv(at, columns), np.broadcast_to(facing[:, None], grid.shape)
    return _uv(at, np.r_[columns / 2, 0.5 + (1 - columns[::-1]) / 2, 1.0]), None


@dataclass(frozen=True)
class _Body:
    """The front face after clearance, shared by the parent and its children."""

    front: Array
    follow: Callable[[Array], Array]
    grids: Mapping[str, Array]
    filling: bool

    def line(self, state: str) -> Array:
        grid = self.grids.get(state, self.grids[REST])
        return grid[:, -1 if self.filling else grid.shape[1] // 2]

    def arm(self, state: str) -> Array:
        grid = self.grids.get(state, self.grids[REST])
        return np.asarray(grid[:, -1] - grid[:, 0])

    @cached_property
    def orientation(self) -> int:
        normal = np.cross(np.gradient(self.line(REST), axis=0), self.arm(REST))
        return -1 if dot(normal, self.front).sum() < 0 else 1

    def out(self, state: str) -> Array:
        return self.orientation * unit(np.cross(np.gradient(self.line(state), axis=0), self.arm(state)))


class _Grown:
    """A stroke drawn out of the edge or the side of another, so that both are one piece."""

    def __init__(self, stroke: Stroke, parent: Drawn | Cut) -> None:
        if isinstance(parent, Cut) or parent.body is None:
            message = "a child stroke needs a parent hanging on a driver curve"
            raise ValueError(message)
        if stroke.width is None:
            message = "a stroke on another one needs a width: how much of the edge it takes, then narrower"
            raise ValueError(message)
        self.stroke, self.width, self.body = stroke, stroke.width, parent.body
        self.names = [REST, *sorted((parent.states.keys() | stroke.states.keys()) - {REST})]
        rest = self.body.line(REST)
        self.arc = share_along(rest)
        self.length = float(np.linalg.norm(np.diff(rest, axis=0), axis=1).sum())
        rows = stroke.place(stroke.places)
        if rows.shape[1] > XYZ:
            self.t, self.off = rows[:, 0], rows[:, 1:]
        else:
            count = rows.shape[1]
            near = np.linalg.norm(rest[None, :, :count] - rows[:, None], axis=2).argmin(axis=1)
            self.t = self.arc[near]
            self.off = np.zeros((len(rows), XYZ))
            self.off[:, :count] = rows - rest[near, :count]

    def _on(self, values: Array, t: Array | float) -> Array:
        return read_at(values, self.arc, t)

    def _controls(self, state: str) -> Array:
        base = self._on(self.body.line(state), self.t)
        if state in self.stroke.states:
            rows = self.stroke.place(self.stroke.states[state])
            if rows.shape[1] > XYZ:
                return np.asarray(self._on(self.body.line(state), rows[:, 0]) + rows[:, 1:])
            return rows if rows.shape[1] == XYZ else np.c_[rows, self._on(self.body.line(state), self.t)[:, 2]]
        arms = [self._on(self.body.arm(name), self.t) for name in (REST, state)]
        return np.asarray(base + (turned(self.off, *arms) if np.any(arms[0]) else self.off))

    def relative(self) -> dict[str, Array]:
        """Every place as how far along the edge or the line it is and how far off."""
        sign = np.array([self.stroke.sign, 1.0, 1.0])
        return {
            name: np.c_[self.t, (self._controls(name) - self._on(self.body.line(name), self.t)) * sign]
            for name in (REST, *self.stroke.states)
        }

    def build(self) -> Drawn:
        """Anchor the root across the actual outer edge and turn the width perpendicular to the tip."""
        start = float(self.t[0])
        broad = float(self.width[0] or self.width.max())
        span = np.clip(start + (_POINT - 0.5) * broad / self.length, 0, 1)
        side = 1.0
        if not self.body.filling:
            toward = self._controls(REST)[-1] - self._on(self.body.line(REST), start)
            if self._on(self.body.arm(REST), start) @ toward < 0:
                side = -1.0

        def root(state: str) -> Array:
            fraction = 0.0 if self.body.filling else 0.5
            edge = self.body.line(state) + side * (fraction - self.stroke.under) * self.body.arm(state)
            return np.asarray(self._on(edge + self.stroke.lift * self.body.out(state), span))

        def line(state: str) -> Array:
            return np.concatenate([root(state).mean(axis=0, keepdims=True), self._controls(state)[1:]])

        rest = line(REST)
        places = knots(rest)
        at = self.stroke.rows(spline(rest, places, self.stroke.rows(rest)))
        taper = (profile(self.width, at) / broad)[:, None, None]

        def grid(state: str) -> Array:
            base = root(state)
            off = base - base.mean(axis=0)
            path = spline(line(state), places, at)
            edge = unit(base[-1] - base[0])
            heading = unit(np.gradient(path, axis=0))
            out = unit(self._on(self.body.out(state), start))
            away = side * self._on(self.body.arm(state), start)
            flat_on = np.cross(out, heading) * (-1 if np.cross(out, away) @ edge < 0 else 1)
            up = 1 - np.linalg.norm(flat_on, axis=1, keepdims=True)
            square = unit(flat_on + up * (edge - heading * dot(edge, heading)))
            across = unit(edge + (square - edge) * np.minimum(1, at / _RISE)[:, None])
            wide = (off @ edge)[:, None]
            points = path[:, None] + (wide * (across[:, None] - edge) + off) * taper
            return _card(self.stroke, points, at, np.broadcast_to(out, path.shape))

        t = np.full(len(at), start)
        states = {name: grid(name) for name in self.names}
        facing = read_at(self.body.front, self.arc, t)
        landed, extra = clearance(self.stroke.surface, states, facing, self.stroke.lift)
        uv, front = _layout(states[REST], at, _POINT, facing)
        return Drawn(
            states,
            uv,
            front,
            lambda values: read_at(self.body.follow(values), self.arc, t),
            self.relative(),
            landed=landed,
            clearance=extra,
        )


def _slid(stroke: Stroke) -> Drawn:
    """A stroke that slides over the skin by itself."""
    sheet = Sliding(stroke)
    states, places, off = sheet.grids()
    shape = states[REST].shape
    uv = _uv(sheet.at, (sheet.x + 1) / 2)
    front = places.read(stroke.surface.normals(REST)).reshape(shape)

    def follow(values: Array) -> Array:
        return places.read(values).reshape(*shape[:2], -1)

    return Drawn(
        states,
        uv,
        front,
        follow,
        sheet.relative(),
        off=off,
        landed=sheet.landed,
        clearance=max(off.values(), default=0.0),
    )


def _uv(along: Array, across: Array) -> Array:
    return np.asarray(np.stack(np.broadcast_arrays(along[:, None], across[None]), axis=2))
