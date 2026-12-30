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
    crown,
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
# Minimum fraction of a row step every column of a grown child must advance along the path.
_ADVANCE = 0.05
_SEARCH_STEPS = 12
_STEP_MIN = 1e-9
_DEPTH_EPS = 1e-7
_CONCAVE_LIMIT = 0.75
_FRAME_MIN = 0.5
_RIBBON_COLS = 3
_BEVEL_RIBBON_COLS = 5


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
    bevel: float = 0.0
    normals: str = "skin"
    snap_boundary: bool = True
    under: float = 0.0
    side: str | None = None

    @property
    def is_cut(self) -> bool:
        """Whether this stroke cuts a piece of the skin directly rather than building a grid."""
        return not isinstance(self.on, Stroke) and (self.on is None or self.laid) and not self.states

    @cached_property
    def drawn(self) -> Drawn | Cut:
        """The stroke in every state it takes: a grid of points, or a piece of the skin."""
        return self.build()

    def build(self, parent: Drawn | Cut | None = None) -> Drawn | Cut:
        """Build the stroke, optionally growing from an already-cleared parent grid."""
        if isinstance(self.on, Stroke):
            grid = _Grown(self, self.on.drawn if parent is None else parent).build()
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
    facing: Array | None = None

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
            "cap_ends": self.front is None,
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
        has_depth = self.stroke.depth is not None and bool(self.stroke.depth.any())
        columns = np.linspace(0, 1, _BEVEL_RIBBON_COLS if self.stroke.bevel > 0.0 and has_depth else _RIBBON_COLS)
        taper = crown(2 * columns - 1, self.stroke.bevel)
        grids = {}
        for name, line in self.lines.items():
            ahead = unit(np.gradient(line, axis=0))
            over = turned(across, heading, ahead)
            wide = over * half
            grid = line[:, None] + wide[:, None] * (2 * columns - 1)[:, None]
            grids[name] = _card(self.stroke, grid, self.at, self.stroke.sign * np.cross(ahead, over), taper)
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
        taper = (1 - _SHEET) * crown(2 * _SHEET - 1, self.stroke.bevel)
        for name, edge in self.lines.items():
            root = self._on(t, name)
            reach = edge - root
            raw = np.cross(np.gradient(edge, axis=0), reach)
            up = near @ raw
            up = side * unit(up - unit(reach) * dot(up, unit(reach)))
            grid = root[:, None] + reach[:, None] * _SHEET[:, None]
            grids[name] = _card(self.stroke, grid, self.at, up, taper)
        return self._finish(grids, t, _SHEET)

    def _finish(self, grids: dict[str, Array], t: Array, columns: Array) -> Drawn:
        facing = self.curve.facing(t)
        landed, extra = clearance(
            self.stroke.surface,
            grids,
            facing,
            self.stroke.lift,
            closed=grids[REST].shape[1] != len(columns),
            side=self.stroke.side,
        )
        follow = self._follow(t)
        body = _Body(
            facing, follow, {name: grid[:, : len(columns)] for name, grid in grids.items()}, self.stroke.width is None
        )
        uv, front = _layout(grids[REST], self.at, columns, facing)
        return Drawn(grids, uv, front, follow, self.relative(), body, landed=landed, clearance=extra, facing=facing)


def _safe_extrude_depth(grid: Array, front: Array, depth: Array, rear_share: float) -> Array:
    """Cap thickness below the concave bend radius so tightly curled 3D strokes never fold across their evolute."""
    if len(depth) < len(("a", "b")) or not depth.any():
        return depth
    center = grid.mean(axis=1)
    step = np.diff(center, axis=0)
    ds = np.linalg.norm(step, axis=1)
    tangent = unit(step)
    turn = (np.diff(front, axis=0) * tangent).sum(axis=1)
    capped = depth.copy()
    front_share = 1.0 - rear_share
    for share, signed in ((front_share, -turn), (rear_share, turn)):
        if share <= 0.0:
            continue
        concave = (ds > _STEP_MIN) & (signed > _STEP_MIN)
        if not concave.any():
            continue
        limit = np.full_like(ds, np.inf)
        limit[concave] = _CONCAVE_LIMIT * ds[concave] / (signed[concave] * share)
        capped[:-1] = np.minimum(capped[:-1], limit)
        capped[1:] = np.minimum(capped[1:], limit)
    return capped


def _card(stroke: Stroke, grid: Array, at: Array, front: Array, taper: Array | float = 1.0) -> Array:
    depth = profile(stroke.depth, at)
    scale = np.asarray(taper, dtype=float)
    row_scale = scale.max(axis=1) if scale.ndim == len(("r", "c")) else 1.0
    depth = np.where(depth * row_scale < _DEPTH_EPS, 0.0, depth)
    if not depth.any():
        return grid
    depth = _safe_extrude_depth(grid, front, depth, stroke.rear_share)
    offset = (depth[:, None] * scale)[..., None] * front[:, None]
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

    def _frame(self, state: str) -> tuple[Array, NDArray[np.bool_]]:
        arm = unit(self._on(self.body.arm(state), self.t))
        out = unit(self._on(self.body.out(state), self.t))
        raw_edge = np.cross(out, arm)
        valid = np.asarray(np.linalg.norm(raw_edge, axis=1) > _FRAME_MIN, dtype=bool)
        edge = unit(raw_edge)
        return np.stack([arm, edge, unit(np.cross(arm, edge))], axis=1), valid

    def _controls(self, state: str) -> Array:
        base = self._on(self.body.line(state), self.t)
        if state in self.stroke.states:
            rows = self.stroke.place(self.stroke.states[state])
            if rows.shape[1] > XYZ:
                return np.asarray(self._on(self.body.line(state), rows[:, 0]) + rows[:, 1:])
            return rows if rows.shape[1] == XYZ else np.c_[rows, self._on(self.body.line(state), self.t)[:, 2]]
        if state == REST:
            return np.asarray(base + self.off)
        f0, ok0 = self._frame(REST)
        f1, ok1 = self._frame(state)
        rotated = np.einsum("nk,nkc->nc", np.einsum("nc,nkc->nk", self.off, f0), f1)
        arms = [self._on(self.body.arm(name), self.t) for name in (REST, state)]
        fallback = turned(self.off, *arms) if np.any(arms[0]) else self.off
        return np.asarray(base + np.where((ok0 & ok1)[:, None], rotated, fallback))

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

        root_depth = (
            float(
                profile(self.stroke.depth, np.array([0.0]))[0]
                * (float(self.width[0] / broad) if len(self.stroke.depth) == 1 else 1.0)
            )
            if self.stroke.depth is not None
            else 0.0
        )
        root_lift = self.stroke.lift + self.stroke.rear_share * root_depth

        def root(state: str) -> Array:
            fraction = 0.0 if self.body.filling else 0.5
            edge = self.body.line(state) + side * (fraction - self.stroke.under) * self.body.arm(state)
            return np.asarray(self._on(edge + root_lift * self.body.out(state), span))

        def line(state: str) -> Array:
            return np.concatenate([root(state).mean(axis=0, keepdims=True), self._controls(state)[1:]])

        rest = line(REST)
        places = knots(rest)
        at = self.stroke.rows(spline(rest, places, self.stroke.rows(rest)))
        width_share = profile(self.width, at) / broad
        taper = width_share[:, None, None]
        transverse = crown(2 * _POINT - 1, self.stroke.bevel)
        card_taper: Array = (
            width_share[:, None] * transverse[None, :]
            if self.stroke.depth is not None and len(self.stroke.depth) == 1
            else transverse
        )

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
            points, normals = _nonfolding_grown(_Sweep(path, base, off, edge, across, wide, taper, out))
            return _card(self.stroke, points, at, normals, card_taper)

        t = np.full(len(at), start)
        states = {name: grid(name) for name in self.names}
        facing = read_at(self.body.front, self.arc, t)
        landed, extra = clearance(
            self.stroke.surface,
            states,
            facing,
            self.stroke.lift,
            closed=states[REST].shape[1] != len(_POINT),
            side=self.stroke.side,
        )
        uv, front = _layout(states[REST], at, _POINT, facing)
        return Drawn(
            states,
            uv,
            front,
            lambda values: read_at(self.body.follow(values), self.arc, t),
            self.relative(),
            landed=landed,
            clearance=extra,
            facing=facing,
        )


def _bisect_safe(limit: float, test: Callable[[float], bool]) -> float:
    """Largest fraction in [0, limit] for which `test` holds."""
    lo, hi = 0.0, limit
    for _ in range(_SEARCH_STEPS):
        mid = (lo + hi) / 2
        if test(mid):
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class _Sweep:
    """Inputs for non-folding row sweep of a grown child tuft."""

    path: Array
    base: Array
    off: Array
    edge: Array
    across: Array
    wide: Array
    taper: Array
    out: Array


def _row_min_altitude(prev: Array, cand: Array, normal: Array) -> float:
    """Minimum signed in-plane altitude of non-degenerate triangles between two consecutive strip rows."""
    a, a1, b, b1 = prev[:-1], prev[1:], cand[:-1], cand[1:]
    e0 = a1 - a
    e1 = b1 - b
    len0 = np.linalg.norm(e0, axis=-1)
    len1 = np.linalg.norm(e1, axis=-1)
    parts: list[Array] = []
    valid0 = len0 > _STEP_MIN
    if valid0.any():
        parts.append((np.cross(b[valid0] - a[valid0], e0[valid0]) @ normal) / len0[valid0])
    valid1 = len1 > _STEP_MIN
    if valid1.any():
        parts.append((np.cross(b[valid1] - a1[valid1], e1[valid1]) @ normal) / len1[valid1])
    if not parts:
        return 0.0
    return float(np.concatenate(parts).min())


def _nudge_row(prev: Array, best: Array, vec: Array, normal: Array, gap: float) -> tuple[Array, Array]:
    """Minimally advance a row along its in-plane normal when a curved root dips behind a shallow sweep."""
    advance = unit(np.cross(vec, normal))
    if gap <= 0.0 or float(np.linalg.norm(advance)) <= _STEP_MIN:
        return best, np.zeros(XYZ, dtype=float)
    delta = gap * advance
    shifted = best + delta
    if _row_min_altitude(prev, shifted, normal) > _row_min_altitude(prev, best, normal):
        return shifted, delta
    return best, np.zeros(XYZ, dtype=float)


def _row_normal(step: Array, prev_across: Array, prev_normal: Array) -> Array:
    """Parallel-transport the local ribbon normal along a 3D curl without flipping on in-plane fold-backs."""
    raw = np.cross(step, prev_across)
    perp = float(np.linalg.norm(raw))
    step_len = float(np.linalg.norm(step))
    if perp > _STEP_MIN * step_len and float(raw @ prev_normal) >= 0.0:
        return np.asarray(raw / perp, dtype=float)
    return prev_normal


def _fit_grown_row(
    sweep: _Sweep,
    prev: Array,
    carry: tuple[Array, Array, float, Array],
    r: int,
) -> tuple[Array, tuple[Array, Array, float, Array]]:
    """Advance one row of a grown child tuft without inverting triangle orientation."""
    prev_across, prev_normal, max_scale, offset = carry
    scale = float(sweep.taper[r, 0, 0])
    target = sweep.across[r]
    if float(target @ prev_across) < 0.0:
        target = -target

    def row_at(vec: Array, width_scale: float) -> Array:
        return np.asarray(
            sweep.path[r] + offset + (sweep.wide * (vec - sweep.edge) + sweep.off) * (scale * width_scale)
        )

    step = sweep.path[r] - sweep.path[r - 1]
    step_len = float(np.linalg.norm(step))
    normal = _row_normal(step, prev_across, prev_normal)
    if scale == 0.0:
        return row_at(target, 1.0), (target, normal, max_scale, offset)
    cand = row_at(target, max_scale)
    floor = _ADVANCE * step_len
    cand_alt = _row_min_altitude(prev, cand, normal)
    if cand_alt >= floor:
        return cand, (target, normal, max_scale, offset)
    keep = row_at(prev_across, max_scale)
    keep_alt = _row_min_altitude(prev, keep, normal)
    if keep_alt >= floor:

        def _angle_ok(factor: float) -> bool:
            cand_vec = unit(prev_across + factor * (target - prev_across))
            return _row_min_altitude(prev, row_at(cand_vec, max_scale), normal) >= floor

        blend = _bisect_safe(1.0, _angle_ok)
        chosen = unit(prev_across + blend * (target - prev_across))
        return row_at(chosen, max_scale), (chosen, normal, max_scale, offset)
    vec = target if cand_alt > keep_alt else prev_across
    zero_alt = _row_min_altitude(prev, row_at(vec, 0.0), normal)
    if zero_alt > 0.0:
        width_floor = min(floor, 0.5 * zero_alt)

        def _width_ok(width_scale: float) -> bool:
            return _row_min_altitude(prev, row_at(vec, width_scale), normal) >= width_floor

        width_scale = _bisect_safe(max_scale, _width_ok)
        return row_at(vec, width_scale), (vec, normal, min(max_scale, width_scale), offset)
    best = keep if keep_alt >= cand_alt else cand
    gap = min(step_len, max(0.0, floor - max(keep_alt, cand_alt)))
    moved, delta = _nudge_row(prev, best, vec, normal, gap)
    return moved, (vec, normal, max_scale, offset + delta)


def _nonfolding_grown(sweep: _Sweep) -> tuple[Array, Array]:
    """Limit row-to-row across rotation and cusp width so wide bent child tufts keep positive triangle orientation."""
    points = np.empty((len(sweep.path), len(sweep.base), XYZ), dtype=float)
    points[0] = sweep.base
    first_step = sweep.path[1] - sweep.path[0]
    raw = np.cross(first_step, sweep.edge)
    raw_len = float(np.linalg.norm(raw))
    if raw_len <= _STEP_MIN * float(np.linalg.norm(first_step)):
        # Path nearly parallel to `edge`; fall back to unconstrained sweep without orientation inversion.
        unconstrained = np.asarray(
            sweep.path[:, None] + (sweep.wide * (sweep.across[:, None] - sweep.edge) + sweep.off) * sweep.taper
        )
        return unconstrained, np.broadcast_to(sweep.out, sweep.path.shape)
    normal = np.asarray(raw / raw_len, dtype=float)
    sign = -1.0 if float(normal @ sweep.out) < 0.0 else 1.0
    normals = np.empty((len(sweep.path), XYZ), dtype=float)
    normals[0] = sign * normal
    carry = (sweep.edge.copy(), normal, 1.0, np.zeros(XYZ, dtype=float))
    for r in range(1, len(sweep.path)):
        points[r], carry = _fit_grown_row(sweep, points[r - 1], carry, r)
        normals[r] = sign * carry[1]
    return points, normals


def _slid(stroke: Stroke) -> Drawn:
    """A stroke that slides over the skin by itself."""
    sheet = Sliding(stroke)
    states, places, off = sheet.grids()
    shape = states[REST].shape
    uv = _uv(sheet.at, (sheet.x + 1) / 2)
    front = places.read(stroke.surface.normals(REST)).reshape(shape)
    facing = unit(front.mean(axis=1))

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
        facing=facing,
    )


def _uv(along: Array, across: Array) -> Array:
    return np.asarray(np.stack(np.broadcast_arrays(along[:, None], across[None]), axis=2))
