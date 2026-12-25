"""From places read off a picture to points: what a sight line meets, the edge beside it, where two of them cross."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from kata.view.plane import MM_PER_M, PicturePlane, first_hits

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.core.value import Geometry

# How far a place that is meant to be on an edge may be read beside it, and how near an edge a place is in doubt, in
# cells of the grid.
_EDGE_REACH = 0.25
_IN_DOUBT = 0.1
# The least step in depth that is an edge, in pixels: less is a crack between parts.
_LEAST_STEP_PX = 2
# Directions looked in round a place, looks along each, and how often the stretch with the step is cut into as many.
_WAYS = 16
_LOOKS = 8
_CUTS = 4
# From this angle between two sight lines on, a misread place is at most two and a half times as far off in depth.
_LEAST_ANGLE_DEG = 25
# How much steeper than this the front of the picture has to run from one edge to another for the two to be different
# edges and not one that runs at a slant.
_STEEP = 2


@dataclass(frozen=True)
class Edges:
    """The nearest edge beside each place, on the part before it. Without one `away_mm` is infinite."""

    mm: NDArray[np.float64]
    away_mm: NDArray[np.float64]
    part: NDArray[np.intp]
    """The part whose edge it is, by its row."""
    beyond: NDArray[np.bool_]
    """Whether the place itself is past the edge, on what lies behind it or on nothing."""
    rival: dict[int, tuple[int, float, float]]
    """For places with another edge about as near: the row of its part, how far away it is, and how much further back
    than the nearest one, in millimetres."""


@dataclass(frozen=True)
class Sight:
    """What can be seen in a picture along the sight line through any place of its plane."""

    plane: PicturePlane
    surfaces: Mapping[str, Geometry]
    drawn: Literal["front", "back"] | None

    def rays(self, mm: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """A point before everything drawn and the unit direction of the sight line through each place."""
        start, ray = self.plane.rays(mm)
        if self.plane.parallel and self.surfaces:
            forward = self.plane.forward
            ahead = min(float((g.point["position"] @ forward).min()) for g in self.surfaces.values()) - 1
            # Not back before a near plane that cuts the scene open.
            start += ray * ((ahead - start @ forward) / (ray @ forward)).clip(min=0)[:, None]
        return start, ray

    def meet(self, mm: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
        """The first point on each sight line, its depth in millimetres, infinite for none, and its part by its row."""
        start, ray = self.rays(mm)
        away = np.full((max(len(self.surfaces), 1), len(mm)), np.inf)
        for row, geometry in enumerate(self.surfaces.values()):
            away[row] = first_hits(geometry, start, ray, drawn=self.drawn)
        part = away.argmin(axis=0)
        away = away.min(axis=0)
        met = np.isfinite(away)
        points = start + ray * np.where(met, away, 0)[:, None]
        return points, np.where(met, points @ self.plane.forward * MM_PER_M, np.inf), part

    @property
    def edge_reach_mm(self) -> float:
        """How far from an edge a place that is meant to be on it may be read."""
        return _EDGE_REACH * self.plane.grid_mm

    @property
    def in_doubt_mm(self) -> float:
        """How near an edge a reading does not tell its two sides apart."""
        return _IN_DOUBT * self.plane.grid_mm

    def edges(self, mm: NDArray[np.float64], reach_mm: float) -> Edges:
        """The nearest place where the depth of the picture breaks off, within `reach_mm` of each place."""
        turn = np.arange(_WAYS) * 2 * np.pi / _WAYS
        ways = np.stack((np.cos(turn), np.sin(turn)), axis=1)
        looks = np.arange(_LOOKS + 1) / _LOOKS
        least = _LEAST_STEP_PX * self.plane.pixel_mm

        def depths(places: NDArray[np.float64]) -> NDArray[np.float64]:
            return self.meet(places.reshape(-1, 2))[1].reshape(places.shape[:-1])

        def steps(depth: NDArray[np.float64]) -> NDArray[np.float64]:
            with np.errstate(invalid="ignore"):
                return np.nan_to_num(np.diff(depth, axis=-1), nan=0.0, posinf=np.inf, neginf=-np.inf)

        fan = mm[:, None, None] + reach_mm * looks[:, None] * ways[:, None]
        place, way, look = np.nonzero(np.abs(steps(depths(fan))) > least)
        inner, outer = fan[place, way, look], fan[place, way, look + 1]
        for _ in range(_CUTS):
            cuts = inner[:, None] + (outer - inner)[:, None] * looks[:, None]
            step = steps(depths(cuts))
            rows, at = np.arange(len(cuts)), np.abs(step).argmax(axis=1)
            inner, outer, step = cuts[rows, at], cuts[rows, at + 1], step[rows, at]
        # A steep slope has no step left when looked at closely.
        broken = np.abs(step) > least if len(place) else np.zeros(0, dtype=bool)
        place, step, inner, outer = place[broken], step[broken], inner[broken], outer[broken]
        away = np.linalg.norm(inner - mm[place], axis=1)
        order = np.argsort(away, kind="stable")
        place, away, past = place[order], away[order], step[order] < 0
        front = np.where(past[:, None], outer[order], inner[order])
        _, depth, part = self.meet(front)

        found, first = np.unique(place, return_index=True)
        nearest = np.zeros(len(mm), dtype=np.intp)
        nearest[found] = first
        # Another edge is of another part, or its front lies deeper than a slant would bring it.
        chosen = nearest[place]
        apart = np.linalg.norm(front - front[chosen], axis=1)
        deeper = depth - depth[chosen]
        slant = np.where(part == part[chosen], _STEEP * apart, 0)
        other = np.abs(deeper) > slant + max(least, self.in_doubt_mm)
        close = np.flatnonzero(other & (away <= away[chosen] + self.in_doubt_mm))
        rival = {int(place[row]): (int(part[row]), float(away[row]), float(deeper[row])) for row in close[::-1]}

        edges = Edges(
            mm.copy(), np.full(len(mm), np.inf), np.zeros(len(mm), dtype=np.intp), np.zeros(len(mm), dtype=bool), rival
        )
        for column, values in ((edges.mm, front), (edges.away_mm, away), (edges.part, part), (edges.beyond, past)):
            column[found] = values[first]
        return edges


def crossing(
    one: tuple[NDArray[np.float64], NDArray[np.float64]], other: tuple[NDArray[np.float64], NDArray[np.float64]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The point midway between each two sight lines where they come nearest, and how many mm apart they are there."""
    (a, u), (b, v) = one, other
    across = np.cross(u, v)
    square = (across**2).sum(axis=1)
    if (square < np.sin(np.radians(_LEAST_ANGLE_DEG)) ** 2).any():
        message = (
            f"the two pictures look along lines less than {_LEAST_ANGLE_DEG} degrees apart, so that a place read a "
            "little off would be far off in depth; read the places in one taken from further to the side"
        )
        raise ValueError(message)
    on_one = a + u * ((np.cross(b - a, v) * across).sum(axis=1) / square)[:, None]
    on_other = b + v * ((np.cross(b - a, u) * across).sum(axis=1) / square)[:, None]
    return (on_one + on_other) / 2, np.linalg.norm(on_one - on_other, axis=1) * MM_PER_M


__all__ = ["Edges", "Sight", "crossing"]
