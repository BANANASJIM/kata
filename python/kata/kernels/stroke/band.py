"""Where a stroke on the skin lies: its line, how wide it is there, and which way it faces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.stroke.line import (
    REST,
    XY,
    XYZ,
    Anchors,
    Curve,
    dot,
    knots,
    profile,
    spline,
    unit,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.kernels.stroke.line import StrokeSpec

type Array = NDArray[np.float64]
# Rows over which the way the skin faces is evened out where a stroke is not drawn in front view.
_EVEN = 2.0
# How much a curve faces the front to be thought of as it looks from there.
_AHEAD = 0.3


def faces_front(facing: Array) -> bool:
    return bool((facing[:, 2] > _AHEAD).all())


@dataclass(frozen=True)
class Band:
    """The stroke in one state: rows of a line, which way each is wide, and which way it faces."""

    line: Array
    across: Array
    out: Array


class OnSkin:
    """A stroke on the skin."""

    def __init__(self, stroke: StrokeSpec) -> None:
        if stroke.width is None:
            message = "a stroke on the skin needs a width; only one on a curve can fill from there"
            raise ValueError(message)
        self.stroke, self.width, self.surface = stroke, stroke.width, stroke.surface
        # A line of the face is thought of as it looks from the front, one round the back as it faces.
        self.ahead = isinstance(stroke.on, Curve) and faces_front(stroke.on.facing(stroke.on.at))
        controls = self._controls(stroke.base)
        self.knots = knots(controls)
        self.at = stroke.rows(controls)
        self.half = profile(self.width, self.at) / 2
        self.length = float(np.linalg.norm(np.diff(controls, axis=0), axis=1).sum())

    def _rows(self, state: str) -> Array:
        rows = self.stroke.place(self.stroke.states.get(state, self.stroke.places))
        if rows.shape[1] > XYZ and self.stroke.on is None:
            message = "[t, out, up, forward] is a place on a curve; name the curve with 'on'"
            raise ValueError(message)
        return rows

    def front(self, state: str) -> bool:
        """Whether places are drawn over the front view in a state."""
        return self.ahead or self._rows(state).shape[1] == XY

    def _controls(self, state: str) -> Array:
        """The places given, in front view without a depth or as points on the skin."""
        rows, curve = self._rows(state), self.stroke.on
        if rows.shape[1] > XYZ and isinstance(curve, Curve):
            rows = curve.on(rows[:, 0], state) + rows[:, 1:]
        if self.front(state):
            controls = np.c_[rows[:, :XY], np.zeros(len(rows))]
            if state == self.stroke.base:
                self._snap(controls, state)
            return np.asarray(controls)
        return self.surface.nearest(rows, state).read(self.surface.at(state))

    def _snap(self, controls: Array, state: str) -> None:
        ends = np.array([0, len(controls) - 1])
        _, missed = self.surface.seen(controls[ends, :XY], state)
        if not missed.any():
            return
        xy = controls[ends[missed], :XY]
        triangles = self.surface.at(state)[self.surface.triangles]
        a, b, c = triangles.transpose(1, 0, 2)
        front = triangles[np.cross(b - a, c - a)[:, 2] > 0, :, :XY]
        nearest = []
        if len(front):
            start = front.reshape(-1, XY)
            step = np.roll(front, -1, axis=1).reshape(-1, XY) - start
            for point in xy:
                share = np.clip(dot(point - start, step) / dot(step, step), 0, 1)
                on = start + share * step
                nearest.append(on[np.linalg.norm(on - point, axis=1).argmin()])
            limit = max(self.stroke.spacing, float(self.width.max()) / 2)
            if self.stroke.snap_boundary and np.all(np.linalg.norm(xy - nearest, axis=1) <= limit):
                controls[ends[missed], :XY] = nearest
                return
        at = self.stroke.rows(controls)
        line = spline(controls, knots(controls), at)
        _, gap = self.surface.seen(line[:, :XY], state)
        cuts = np.flatnonzero(np.diff(np.r_[False, gap, False])).reshape(-1, 2)
        intervals = at[cuts - [0, 1]].round(4).tolist()
        message = (
            f"no surface faces the camera at {xy.round(4).tolist()}. Nearest valid coordinates "
            f"{np.round(nearest, 6).tolist()}, sampled cut intervals along the stroke {intervals}"
        )
        raise ValueError(message)

    def band(self, state: str) -> Band:
        line = spline(self._controls(state), self.knots, self.at)
        if self.front(state):
            out = np.broadcast_to([0.0, 0.0, 1.0], line.shape)
        else:
            facing = self.surface.nearest(line, state).read(self.surface.normals(state))
            rows = np.arange(len(line))
            out = unit(np.exp(-(((rows[:, None] - rows) / _EVEN) ** 2)) @ facing)
        return Band(line, self.stroke.sign * unit(np.cross(out, np.gradient(line, axis=0))), out)

    def under(self, points: Array, state: str) -> Anchors:
        """The skin under some points of the band in a state."""
        if not self.front(state):
            return self.surface.nearest(points, state)
        found, missed = self.surface.seen(points[:, :XY], state)
        if missed.all():
            return self.surface.nearest(points, state)
        if missed.any():
            # Use the adjacent depth to avoid jumping to the opposite edge of an opening.
            off = np.linalg.norm(points[missed][:, None, :XY] - points[~missed][:, :XY], axis=2)
            depth = found.read(self.surface.at(state))[~missed, 2][off.argmin(axis=1)]
            beside = self.surface.nearest(np.c_[points[missed][:, :XY], depth], state)
            found.points[missed], found.weights[missed] = beside.points, beside.weights
        return found

    def relative(self) -> dict[str, Array]:
        """Every place as how far along the curve it is given from and how far off, or nothing without one."""
        curve = self.stroke.on
        if not isinstance(curve, Curve):
            return {}
        sign, found = np.array([self.stroke.sign, 1.0, 1.0]), {}
        for state in (self.stroke.base, *self.stroke.states):
            rows = self._rows(state)
            if rows.shape[1] > XYZ:
                t, off = rows[:, 0], rows[:, 1:]
            else:
                t = curve.nearest(rows)
                off = np.zeros((len(rows), XYZ))
                off[:, : rows.shape[1]] = rows - curve.on(t, state)[:, : rows.shape[1]]
            found[REST if state == self.stroke.base else state] = np.c_[t, off * sign]
        return found
