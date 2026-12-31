"""Where faces are on a mesh: which hang together, what the place is called, and from where it can be seen."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

_PREFIX = "region/"
# How many named lines beside a place are told.
_LINES_BESIDE = 3
# Triangles of a patch that are looked at, the least number of places looked at on them, how often at most each is split
# in four for that, and ways to look besides the straight one.
_LOOKED_AT = 48
_SPLITS = 3
_WAYS = 60
# The part of a patch that a way to look at it has to show, and the cosine of the steepest angle at which a face shows.
_ENOUGH = 0.5
_EDGE_ON = 0.2
# How far off its face a look starts and how far before a patch a cut goes, in sizes of the patch.
_OFF = 1e-3


@dataclass(frozen=True)
class Surface:
    """The columns of a polygon mesh and its triangles, with the row of the face each is of."""

    position: NDArray[np.float32]
    face: Mapping[str, NDArray[Any]]
    edge: Mapping[str, NDArray[Any]]
    triangles: NDArray[np.uint32]
    triangle_faces: NDArray[np.intp]

    def triangles_of(self, faces: NDArray[np.intp]) -> NDArray[np.intp]:
        """The rows of the triangles of some faces. Those of one face stand together."""
        first, last = (np.searchsorted(self.triangle_faces, faces, side=side) for side in ("left", "right"))
        return np.concatenate([np.arange(a, b) for a, b in zip(first, last, strict=True)])

    @cached_property
    def lines(self) -> dict[str, NDArray[np.intp]]:
        """The points of each line named in `edge['region/*']`."""
        return {
            name.removeprefix(_PREFIX): np.unique(self.edge["point"][self.edge[name]]).astype(np.intp)
            for name in sorted(self.edge)
            if name.startswith(_PREFIX) and self.edge[name].any()
        }

    @cached_property
    def line_points(self) -> NDArray[np.intp]:
        """The points of all lines."""
        return np.unique(np.concatenate([np.empty(0, dtype=np.intp), *self.lines.values()]))


def patches(corner_points: Sequence[NDArray[np.intp]]) -> list[list[int]]:
    """Which of these faces, each given by the points at its corners, hang together at a point; the largest first."""
    face_at: dict[int, list[int]] = {}
    for face, points in enumerate(corner_points):
        for point in points.tolist():
            face_at.setdefault(point, []).append(face)
    left, found = set(range(len(corner_points))), []
    while left:
        patch, reached = [], [min(left)]
        left.discard(reached[0])
        while reached:
            patch.append(face := reached.pop())
            beside = {other for point in corner_points[face].tolist() for other in face_at[point]} & left
            left -= beside
            reached += beside
        found.append(sorted(patch))
    return sorted(found, key=lambda patch: (-len(patch), patch))


def region_names(columns: Mapping[str, NDArray[Any]], faces: NDArray[np.intp]) -> list[str]:
    """Names of all regions on at least one of the given face rows."""
    return sorted(
        name.removeprefix(_PREFIX) for name, mask in columns.items() if name.startswith(_PREFIX) and mask[faces].any()
    )


def names(surface: Surface, faces: NDArray[np.intp]) -> dict[str, Any]:
    """What a place given as rows of faces is called: the `regions` it is in and the `lines` beside it.

    `lines` maps the nearest of the lines named in `edge['region/*']` to how far they are in metres, 0 where they pass.
    """
    regions = region_names(surface.face, faces)
    if len(faces) == 0 or not surface.lines:
        return {"regions": regions, "lines": {}}
    points, corners = np.unique(surface.triangles[surface.triangles_of(faces)], return_inverse=True)
    here = {"positions": surface.position[points], "indices": corners.reshape(-1, 3).astype(np.uint32)}
    ends = surface.line_points
    away = native.closest_points(here, surface.position[ends], np.arange(len(here["indices"])))["distance"]
    away = away.astype(np.float64)
    away[(passing := np.isin(ends, points))] = 0
    # Of the lines that pass, first those with the most points here.
    beside = {}
    for name, line in surface.lines.items():
        rows = np.searchsorted(ends, line)
        beside[name] = (float(away[rows].min()), -int(passing[rows].sum()))
    near = sorted(beside, key=lambda name: beside[name])[:_LINES_BESIDE]
    return {"regions": regions, "lines": {name: beside[name][0] for name in near}}


@dataclass(frozen=True)
class Look:
    """A way to look at a patch, and what of it that shows."""

    toward: NDArray[np.float64]
    """From the patch to the viewer."""
    shown: float
    cut_m: float | None
    """How far before the middle of the patch to cut the surface open, or None where that is not needed."""
    cut_away: NDArray[np.intp]
    """The faces before the patch that a cut takes away."""


@dataclass(frozen=True)
class _Patch:
    """Places on a patch with the way each faces and its part of the area, and all corners from the middle of it."""

    at: NDArray[np.float64]
    normal: NDArray[np.float64]
    part: NDArray[np.float64]
    corners: NDArray[np.float64]
    middle: NDArray[np.float64]
    size: float


def _sample(surface: Surface, faces: NDArray[np.intp]) -> _Patch:
    rows = surface.triangles_of(faces)
    points = surface.position[surface.triangles[rows]].astype(np.float64)
    low, high = points.min(axis=(0, 1)), points.max(axis=(0, 1))
    chosen = points[np.linspace(0, len(points) - 1, min(len(points), _LOOKED_AT)).round().astype(int)]
    for _ in range(_SPLITS):
        if len(chosen) >= _LOOKED_AT:
            break
        a, b, c = np.moveaxis(chosen, 1, 0)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        quarters = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        chosen = np.concatenate([np.stack(quarter, axis=1) for quarter in quarters])
    square = np.cross(chosen[:, 1] - chosen[:, 0], chosen[:, 2] - chosen[:, 0])
    area = np.linalg.norm(square, axis=1)
    kept = area > 0
    return _Patch(
        chosen[kept].mean(axis=1),
        square[kept] / area[kept, None],
        area[kept] / max(float(area.sum()), np.finfo(np.float64).tiny),
        points.reshape(-1, 3) - (low + high) / 2,
        (low + high) / 2,
        float(np.linalg.norm(high - low)),
    )


def _ways(straight: NDArray[np.float64]) -> NDArray[np.float64]:
    """Ways spread evenly over the sphere, from the straight one on by their angle to it."""
    rows = np.arange(_WAYS) + 0.5
    height, turn = 1 - 2 * rows / _WAYS, np.pi * (1 + 5**0.5) * rows
    ring = np.sqrt(1 - height**2)
    ways = np.stack((ring * np.cos(turn), ring * np.sin(turn), height), axis=1)
    return np.concatenate((straight[None], ways[np.argsort(-ways @ straight, kind="stable")]))


def _tried(surface: Surface, patches: Sequence[_Patch], ways: Sequence[NDArray[np.float64]]) -> list[list[Look]]:
    """For each patch how much of it each way shows, as the surface is and cut open before the patch or through it."""
    toward = [np.repeat(w, len(patch.at), axis=0) for patch, w in zip(patches, ways, strict=True)]
    start = [
        np.tile(patch.at, (len(w), 1)) + t * _OFF * patch.size
        for patch, w, t in zip(patches, ways, toward, strict=True)
    ]
    hits = native.ray_hits(
        surface.position, surface.triangles, np.concatenate(start), np.concatenate(toward), all_hits=True
    )
    order = np.argsort(hits["ray"], kind="stable")
    ray, distance, triangle = (hits[name][order] for name in ("ray", "distance", "triangle_row"))
    ends = np.cumsum([0, *map(len, start)])
    found = []
    for patch, w, t, s, first, last in zip(patches, ways, toward, start, ends, ends[1:], strict=False):
        mine = slice(*np.searchsorted(ray, (first, last)))
        rays, count = ray[mine] - first, len(patch.at)
        before = (patch.corners @ w.T).max(axis=0) + 2 * _OFF * patch.size
        depth = ((s - patch.middle) * t).sum(axis=1)
        facing = (np.tile(patch.normal, (len(w), 1)) * t).sum(axis=1) > _EDGE_ON
        looks = []
        for cut in (None, before, np.zeros(len(w))):
            left = np.full(len(w), np.inf) if cut is None else cut
            away = distance[mine] + depth[rays] > left[rays // count]
            shows = facing & (depth <= left.repeat(count))
            shows[rays[~away]] = False
            for row, shown in enumerate(shows.reshape(len(w), count) @ patch.part):
                faces = np.unique(surface.triangle_faces[triangle[mine][away & (rays // count == row)]])
                looks.append(Look(w[row], float(shown), None if cut is None else float(cut[row]), faces))
        found.append(looks)
    return found


def looks(surface: Surface, patches: Sequence[NDArray[np.intp]], straight: Sequence[NDArray[np.float64]]) -> list[Look]:
    """For each patch the way nearest to the straight one that shows at least half of it.

    Where there is none, as inside a closed mouth, it says where to cut the surface open: before the patch or, where
    this closes round on itself, through its middle.
    """
    samples = [_sample(surface, faces) for faces in patches]
    found = [ways[0] for ways in _tried(surface, samples, [way[None] for way in straight])] if samples else []
    hidden = [row for row, one in enumerate(found) if one.shown < _ENOUGH]
    if hidden:
        tried = _tried(surface, [samples[row] for row in hidden], [_ways(straight[row]) for row in hidden])
        for row, ways in zip(hidden, tried, strict=True):
            found[row] = next((one for one in ways if one.shown >= _ENOUGH), max(ways, key=lambda one: one.shown))
    return found


__all__ = ["Look", "Surface", "looks", "names", "patches", "region_names"]
