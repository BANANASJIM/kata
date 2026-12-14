"""Construction rows on one side of a welded, symmetric quad surface."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

type Points = NDArray[np.float64]
type Faces = NDArray[np.int64]
type Weights = dict[str, float]


@dataclass
class Cage:
    xyz: list[Points] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    skin: list[Weights] = field(default_factory=list)
    center: list[int] = field(default_factory=list)
    faces: list[list[int]] = field(default_factory=list)
    joints: dict[str, Points] = field(default_factory=dict)

    chart: dict[int, Points] = field(default_factory=dict)
    digits: dict[int, Points] = field(default_factory=dict)

    def row(self, name: str, points: Points, weights: Weights, *, midline: bool = False) -> list[int]:
        start = len(self.xyz)
        indices = list(range(start, start + len(points)))
        self.xyz.extend(points)
        self.skin.extend([weights] * len(points))
        self.names.extend(f"{name}.{i}" for i in range(len(points)))
        if midline:
            self.center.extend([indices[0], indices[-1]])
        return indices

    def join(self, a: list[int], b: list[int], *, closed: bool = True, reverse: bool = False) -> None:
        for i in range(-int(closed), len(a) - 1):
            quad = [a[i], a[i + 1], b[i + 1], b[i]]
            self.faces.append(quad[::-1] if reverse else quad)

    def close(self, ring: list[int], name: str, tip: Points, joint: str) -> None:
        (pole,) = self.row(name, tip[None], {joint: 1.0})
        for i in range(1, len(ring), 2):
            self.faces.append([ring[i - 1], ring[i], ring[(i + 1) % len(ring)], pole])

    @cached_property
    def paired(self) -> Faces:
        return np.setdiff1d(np.arange(len(self.xyz)), self.center)

    def mirror(self, values: Points) -> Points:
        return np.vstack((values, values[self.paired] * [-1, 1, 1]))

    @cached_property
    def quads(self) -> Faces:
        other = np.arange(len(self.xyz))
        other[self.paired] = len(other) + np.arange(len(self.paired))
        half = np.array(self.faces)
        return np.vstack((half, other[half[:, ::-1]]))


@dataclass
class Refine:
    """One uniform cubic subdivision step. The same stencil carries all linear fields."""

    quads: Faces

    def __post_init__(self) -> None:
        f = self.quads
        n = int(f.max()) + 1
        a = f.ravel()
        b = np.roll(f, -1, axis=1).ravel()
        pairs, e, count = np.unique(np.sort(np.stack((a, b), axis=1)), axis=0, return_inverse=True, return_counts=True)
        edge = e.reshape(f.shape) + n
        face = np.arange(len(f)) + n + len(pairs)
        self.result = np.stack(
            (f, edge, np.broadcast_to(face[:, None], f.shape), np.roll(edge, 1, axis=1)), axis=2
        ).reshape(-1, 4)

        # Face centroids, edge midpoints and the two incident face contributions.
        self.rows = [np.repeat(face, 4), np.repeat(edge.ravel(), 4), np.repeat(np.arange(len(pairs)) + n, 2)]
        self.cols = [a, np.repeat(f, 4, axis=0).ravel(), pairs.ravel()]
        self.coef = [np.full(len(a), 0.25), np.repeat((count[e.ravel()] > 1) / 16, 4), np.repeat(0.5 / count, 2)]

        # Interior: (F + 2R + (valence - 3)P) / valence. Smooth open neck.
        boundary = pairs[count == 1]
        rim = np.unique(boundary)
        inside = np.ones(n)
        inside[rim] = 0
        degree = np.bincount(a, minlength=n)
        d = inside[a] / degree[a] ** 2
        self.rows.extend([np.arange(n), a, np.repeat(a, 4), boundary.ravel()])
        self.cols.extend([np.arange(n), b, np.repeat(f, 4, axis=0).ravel(), boundary[:, ::-1].ravel()])
        self.coef.extend(
            [np.where(inside, 1 - 2 / degree, 0.75), d, np.repeat(d / 4, 4), np.full(boundary.size, 0.125)]
        )

    def stencil(self) -> tuple[Faces, Faces, Points]:
        return np.concatenate(self.rows), np.concatenate(self.cols), np.concatenate(self.coef)

    def apply(self, data: Points) -> Points:
        row, col, coef = self.stencil()
        return np.stack([np.bincount(row, coef * component[col]) for component in data.T], axis=1)
