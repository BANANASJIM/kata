"""Ribbons, sheets and points drawn from a few places on a surface, in every state that surface takes.

A stroke lies on the surface, hangs on a curve of it, fills from such a curve out to the places given, or grows out of
another stroke. Each vertex keeps its place in every state, so the differences between states are morphs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.stroke.line import (
    REST,
    SMOOTH,
    XY,
    XYZ,
    Anchors,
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

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

type Array = NDArray[np.float64]
# Rows a stroke has at least and at most.
_ROWS = (5, 129)
# Share of a hanging stroke's thickness that lies in front of its line.
_FRONT = 0.6
# How a sheet thins from the curve it hangs on (0) to its edge (1).
_SHEET = np.array([0.0, 0.2, 0.45, 0.75, 1.0])
_THINNING = 1.6
# Thickness unless given: of a stroke for its width, and of a sheet where it hangs for how far it mostly reaches.
_THICK = 0.35
_WEDGE = 0.5
# Columns over the front of a point that grows from an edge, and how far under the edge it starts for its width.
_POINT = np.linspace(0.0, 1.0, 5)
_UNDER = 0.6
# How much of the body's thickness the first ring has, which keeps it out of sight.
_SUNK = 0.8
# Share of its length over which a point gets its own thickness and turns its width to the way it goes.
_RISE = 0.3
# Beyond this lean a stroke runs along its curve rather than away from it.
_ALONG = (0.7, 0.98)
# A band on the skin gets two more columns for each of these many rows' worth of width.
_COLUMN = 4
# Rows either way over which a band drawn in front view stays in front of a fold.
_BRIDGE = 2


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

    def _line(self) -> _Hanging | _Grown | _Laid:
        if isinstance(self.on, Stroke):
            return _Grown(self, self.on.drawn)
        return _Laid(self) if self.on is None else _Hanging(self, self.on)

    @cached_property
    def drawn(self) -> Drawn:
        """The stroke as a grid of points in every state it takes."""
        line = self._line()
        if isinstance(line, _Hanging):
            return line.sheet() if self.width is None else line.ribbon()
        return line.build()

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
    body: _Sheet | _Band | None = None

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
        return read_at(self.curve.points(state), self.curve.at, t)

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
        depth = _THICK * 2 * half if self.stroke.depth is None else profile(self.stroke.depth, self.at)[:, None]
        thick = bool(np.any(depth))

        def frame(line: Array) -> tuple[Array, Array]:
            ahead = unit(np.gradient(line, axis=0))
            over = turned(across, heading, ahead)
            return over * half, self.stroke.sign * np.cross(ahead, over) * depth

        def grid(line: Array) -> Array:
            wide, front = frame(line)
            rows = [line - wide, line + front * _FRONT, line + wide]
            return np.stack(rows + ([line - front * (1 - _FRONT)] if thick else []), axis=1)

        uv = _uv(self.at, np.array([0.0, 0.25, 0.5, 0.75, 1.0]) if thick else np.array([0.0, 0.5, 1.0]))
        states = {name: grid(line) for name, line in self.lines.items()}
        if not thick:
            front = np.broadcast_to(facing[:, None], states[REST].shape)
            return Drawn(states, uv, front, self._follow(t), self.relative())
        frames = {name: frame(line) for name, line in self.lines.items()}
        follow = self._follow(t)
        body = _Band(
            facing,
            follow,
            self.lines,
            {name: wide for name, (wide, _) in frames.items()},
            {name: front for name, (_, front) in frames.items()},
        )
        return Drawn(states, uv, None, follow, self.relative(), body)

    def sheet(self) -> Drawn:
        """A wedge from the curve out to the line: thick where it hangs, thin at its edge."""
        t = np.maximum.accumulate(read_at(self.t, self.knots, self.at))
        edges = self.lines
        roots = {name: self._on(t, name) for name in self.names}
        reached = np.linalg.norm(edges[REST] - roots[REST], axis=1, keepdims=True)
        given = self.stroke.depth
        # Fine at both ends unless told, as a liner is at the corners of an eye.
        fine = _WEDGE * float(np.median(reached)) * np.sqrt(np.sin(np.pi * self.at))
        thickness = np.minimum(reached, (fine if given is None else profile(given, self.at))[:, None])

        def thin(root: Array, edge: Array) -> Array:
            """Across the wedge, evened out along it so that a root that stops moving does not twist it."""
            reach = edge - root
            raw = -self.stroke.sign * np.cross(np.gradient(edge, axis=0), reach)
            near = np.exp(-(((self.at[:, None] - self.at) / SMOOTH) ** 2))
            up = near @ raw
            up = unit(up - unit(reach) * dot(up, unit(reach)))
            return np.asarray(up * thickness / 2)

        half = {name: thin(roots[name], edges[name]) for name in self.names}
        body = _Sheet(self.curve.facing(t), self._follow(t), roots, edges, half)
        flat = not np.any(thickness)
        q = _SHEET if flat else np.r_[_SHEET, _SHEET[-2::-1]]
        side = np.where(np.arange(len(q)) < len(_SHEET), -1.0, 1.0)
        states = {
            name: np.stack([body.inside(name, share, face) for share, face in zip(q, side, strict=True)], axis=1)
            for name in self.names
        }
        if flat:
            front = np.broadcast_to(body.front[:, None], states[REST].shape)
            return Drawn(states, _uv(self.at, q), front, body.follow, self.relative(), body)
        return Drawn(states, _uv(self.at, np.r_[_around(_SHEET), 1.0]), None, body.follow, self.relative(), body)


@dataclass(frozen=True)
class _Body:
    """What another stroke can grow out of. `follow` reads what the driver carries at each of its rows.

    `under` is how much of the way back from its edge a stroke starts at most.
    """

    front: Array
    follow: Callable[[Array], Array]


@dataclass(frozen=True)
class _Sheet(_Body):
    """A sheet from its roots out to its edge."""

    under = 0.6

    roots: Mapping[str, Array]
    outer: Mapping[str, Array]
    half: Mapping[str, Array]

    def line(self, state: str) -> Array:
        """The rows a stroke starts from."""
        return self.outer.get(state, self.outer[REST])

    def ahead(self, state: str) -> Array:
        """Where a stroke drawn in front view lies."""
        return self.line(state)

    def arm(self, state: str) -> Array:
        """What turns with the sheet from one state to another."""
        return self.line(state) - self.roots.get(state, self.roots[REST])

    def out(self, state: str) -> Array:
        """Which way its upper face faces."""
        return unit(self.half.get(state, self.half[REST]))

    def reach(self) -> Array:
        """How far each row goes."""
        return np.linalg.norm(self.arm(REST), axis=1)

    def inside(self, state: str, share: float, face: float, _toward: Array | None = None) -> Array:
        """Places `share` of the way out to the edge, on the lower face (-1) or the upper one (1)."""
        half = self.half.get(state, self.half[REST])
        return np.asarray(self.line(state) - self.arm(state) * (1 - share) + face * half * (1 - share**_THINNING))


@dataclass(frozen=True)
class _Band(_Body):
    """A thick band about a line, which a stroke leaves over the side it heads for."""

    under = 0.4

    lines: Mapping[str, Array]
    wide: Mapping[str, Array]
    thick: Mapping[str, Array]

    def line(self, state: str) -> Array:
        """The rows a stroke starts from."""
        return self.lines.get(state, self.lines[REST])

    def ahead(self, state: str) -> Array:
        """Where a stroke drawn in front view lies."""
        return self.line(state) + self.arm(state) * _FRONT

    def arm(self, state: str) -> Array:
        """What turns with the band from one state to another."""
        return self.thick.get(state, self.thick[REST])

    def out(self, state: str) -> Array:
        """Which way its back faces."""
        return -unit(self.arm(state))

    def reach(self) -> Array:
        """How wide each row is."""
        return 2 * np.linalg.norm(self.wide[REST], axis=1)

    def inside(self, state: str, share: float, face: float, toward: Array | None = None) -> Array:
        """Places `share` of the way across to the side that lies `toward`, on the front (-1) or the back (1)."""
        wide = self.wide.get(state, self.wide[REST])
        side = -1.0 if toward is not None and float((wide * toward).sum()) < 0 else 1.0
        x = 2 * share - 1
        thick = abs(face) * self.arm(state) * (_FRONT if face < 0 else _FRONT - 1) * (1 - abs(x))
        return np.asarray(self.line(state) + wide * side * x + thick)


class _Grown:
    """A stroke drawn out of the edge or the side of another, so that both are one piece."""

    def __init__(self, stroke: Stroke, parent: Drawn) -> None:
        if parent.body is None:
            message = (
                "a stroke grows out of a thick one that hangs on a curve; that one lies on the skin or has no depth"
            )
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
            if count == XY:
                self.off[:, 2] = (self.body.ahead(REST) - rest)[near, 2]

    def _on(self, values: Array, t: Array | float) -> Array:
        return read_at(values, self.arc, t)

    def _controls(self, state: str) -> Array:
        base = self._on(self.body.line(state), self.t)
        if state in self.stroke.states:
            rows = self.stroke.place(self.stroke.states[state])
            if rows.shape[1] > XYZ:
                return np.asarray(self._on(self.body.line(state), rows[:, 0]) + rows[:, 1:])
            return rows if rows.shape[1] == XYZ else np.c_[rows, self._on(self.body.ahead(state), self.t)[:, 2]]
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
        """A tapering point whose first ring lies in the skin of the sheet."""
        width, start = self.width, float(self.t[0])
        # One that starts from nothing still leaves the body where it would at its widest.
        broad = float(width[0] or width.max())
        span = np.clip(start + (_POINT - 0.5) * broad / self.length, 0, 1)
        reach = float(np.interp(start, self.arc, self.body.reach()))
        under = 1 - min(self.body.under, _UNDER * broad / reach)
        bulge = 4 * _POINT * (1 - _POINT)
        given = self.stroke.depth

        def ring(state: str) -> tuple[Array, Array]:
            toward = self._controls(state)[-1] - self._on(self.body.line(state), start)
            faces = [self._on(self.body.inside(state, under, face, toward), span) for face in (-_SUNK, _SUNK)]
            # Both ends lie inside the body, so no corner stands out of it.
            faces[0][[0, -1]] = (faces[0][[0, -1]] + faces[1][[0, -1]]) / 2
            out = unit(self._on(self.body.out(state), start))
            return faces[0] if flat else np.r_[faces[0], faces[1][-2:0:-1]], out

        def away(state: str) -> Array:
            """Which way leads out of the body where the point starts."""
            toward = self._controls(state)[-1] - self._on(self.body.line(state), start)
            near, far = (self._on(self.body.inside(state, share, 1.0, toward), start) for share in (under, 1.0))
            return np.asarray(far - near)

        def line(state: str) -> Array:
            controls = self._controls(state)
            first = ring(state)[0].mean(axis=0)[None]
            return np.concatenate((first, controls[1:] if len(controls) > 1 else controls))

        flat = not np.any(self.body.out(REST)) and (given is None or not np.any(given))
        rest = line(REST)
        places = knots(rest)
        at = self.stroke.rows(spline(rest, places, np.linspace(0, 1, 33)))
        taper = (profile(width, at) / broad)[:, None, None]
        own = _THICK * profile(width, at) if given is None else profile(given, at)
        # The ridge rises from the skin of the sheet, so nothing marks where the point begins.
        thick = (own * np.minimum(1, at / _RISE))[:, None, None]
        ridge = -bulge if flat else np.r_[-bulge, bulge[-2:0:-1]]

        def grid(state: str) -> Array:
            base, out = ring(state)
            off = base - base.mean(axis=0)
            path = spline(line(state), places, at)
            # The first ring runs along the edge. From there the point turns its width square to the way it goes and
            # keeps it in the face of the sheet, also where it runs along the edge.
            edge = unit(base[len(_POINT) - 1] - base[0])
            heading = unit(np.gradient(path, axis=0))
            flat_on = np.cross(out, heading) * (-1 if np.cross(out, away(state)) @ edge < 0 else 1)
            up = 1 - np.linalg.norm(flat_on, axis=1, keepdims=True)
            square = unit(flat_on + up * (edge - heading * dot(np.broadcast_to(edge, heading.shape), heading)))
            across = unit(edge + (square - edge) * np.minimum(1, at / _RISE)[:, None])
            wide = (off @ edge)[:, None]
            rest_of = off - wide * edge
            return np.asarray(
                path[:, None] + (wide * across[:, None] + rest_of) * taper + out * ridge[:, None] * thick / 2
            )

        t = np.full(len(at), start)
        states = {name: grid(name) for name in self.names}
        # A flat point faces as the sheet does, whose own front settles the rest.
        front = np.broadcast_to(read_at(self.body.front, self.arc, t)[:, None], states[REST].shape) if flat else None
        return Drawn(
            states,
            _uv(at, _POINT if flat else _around(_POINT)),
            front,
            lambda values: read_at(self.body.follow(values), self.arc, t),
            self.relative(),
        )


class _Laid:
    """A stroke on the skin itself."""

    def __init__(self, stroke: Stroke) -> None:
        if stroke.width is None:
            message = "a stroke on the skin needs a width; only one on a curve can fill from there"
            raise ValueError(message)
        self.stroke, self.width = stroke, stroke.width
        widest = float(self.width.max()) / stroke.spacing
        self.x = np.linspace(-1, 1, 3 + 2 * int(widest // _COLUMN))
        self.rest = self._line(REST)
        self.knots = knots(self.rest)
        self.at = stroke.rows(self.rest)

    def _rows(self, state: str) -> Array:
        rows = self.stroke.place(self.stroke.states.get(state, self.stroke.places))
        if rows.shape[1] > XYZ:
            message = "[t, out, up, forward] is a place on a curve; name the curve with 'on'"
            raise ValueError(message)
        return rows

    def _line(self, state: str) -> Array:
        """The places given as points on the skin."""
        surface, rows = self.stroke.surface, self._rows(state)
        if rows.shape[1] == XYZ:
            return surface.nearest(rows, state).read(surface.at(state))
        found, missed = surface.seen(rows, state)
        if missed.any():
            message = (
                f"no skin faces the front at {rows[missed].tolist()}, as over an open eye or beside the head; give "
                "[x, y, z] there, or a curve to hang on"
            )
            raise ValueError(message)
        return found.read(surface.at(state))

    def _under(self, points: Array, state: str, *, front: bool) -> Anchors:
        """The skin behind some points in front view, or else the nearest."""
        surface = self.stroke.surface
        if not front:
            return surface.nearest(points, state)
        found, missed = surface.seen(points[:, :XY], state)
        if missed.any():
            # Past the rim of an opening.
            beside = surface.nearest(points[missed], state)
            found.points[missed], found.weights[missed] = beside.points, beside.weights
        return found

    def _band(self, line: Array, state: str, *, front: bool) -> Anchors:
        """Where the band about a line lies on the skin, as wide as it was told whatever the skin does."""
        surface = self.stroke.surface
        # Places read off the front view are drawn there, width and all, however the skin leans.
        normal = (
            np.broadcast_to([0.0, 0.0, 1.0], line.shape)
            if front
            else surface.nearest(line, state).read(surface.normals(state))
        )
        across = self.stroke.sign * unit(np.cross(normal, np.gradient(line, axis=0)))
        half = profile(self.width, self.at)[:, None, None] / 2
        band = line[:, None] + across[:, None] * half * self.x[:, None]
        return self._under(band.reshape(-1, XYZ), state, front=front)

    def build(self) -> Drawn:
        """A band that keeps to the skin, a little above it."""
        surface = self.stroke.surface
        front = {state: self._rows(state).shape[1] == XY for state in (REST, *self.stroke.states)}
        middle = self._under(spline(self.rest, self.knots, self.at), REST, front=front[REST])
        shape = (len(self.at), len(self.x), XYZ)
        ridge = profile(self.stroke.depth, self.at)[:, None] * (1 - self.x**2)

        def lay(state: str) -> tuple[Anchors, bool]:
            seen = front.get(state, front[REST])
            drawn = state in self.stroke.states
            line = spline(self._line(state), self.knots, self.at) if drawn else middle.read(surface.at(state))
            return self._band(line, state, front=seen), seen

        def grid(state: str) -> Array:
            places, seen = lay(state)
            skin, up = places.read(surface.at(state)), unit(places.read(surface.normals(state)))
            up = up.reshape(shape)
            points = np.asarray(skin.reshape(shape) + up * self.stroke.lift)
            if seen:
                # Drawn in front view, the band bridges the folds it crosses rather than sinking into them.
                points[..., 2] = _bridged(points[..., 2])
            return points + up * ridge[..., None]

        rest = lay(REST)[0]
        moved = {name for name, shift in surface.states.items() if np.any(rest.read(shift))}
        return Drawn(
            {name: grid(name) for name in (REST, *sorted(moved | self.stroke.states.keys()))},
            _uv(self.at, (self.x + 1) / 2),
            rest.read(surface.normals(REST)).reshape(shape),
            lambda values: rest.read(values).reshape(*shape[:2], -1),
        )


def _bridged(depth: Array) -> Array:
    """A grid of depths that stays in front of its own steps."""
    rows, columns = (np.arange(-_BRIDGE, _BRIDGE + 1)[:, None] + np.arange(n) for n in depth.shape)
    near = [np.clip(at, 0, n - 1) for at, n in zip((rows, columns), depth.shape, strict=True)]
    front = depth[near[0]].max(axis=0)[:, near[1]].max(axis=1)
    return np.asarray(np.maximum(depth, front[near[0]].mean(axis=0)))


def _around(front: Array) -> Array:
    """The way around a thick stroke: over its front to a half, and over its back to the seam."""
    return np.concatenate((front / 2, 0.5 + front[1:] / 2))


def _uv(along: Array, across: Array) -> Array:
    return np.asarray(np.stack(np.broadcast_arrays(along[:, None], across[None]), axis=2))
