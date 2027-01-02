"""The two sides of a place where a skin passes through itself: which part of the mesh belongs to each."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from kata.kernels.cage import split_components

type Rows = NDArray[np.intp]


class Net(NamedTuple):
    """The edges of a mesh from each point: the points they lead to, from `first[i]` up to `first[i + 1]`."""

    first: Rows
    to: Rows
    length: NDArray[np.float64]


def net(places: NDArray[np.float32], triangles: NDArray[np.uint32]) -> Net:
    """The edges of the triangles, both ways."""
    edges = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0).astype(np.intp)
    ways = np.concatenate([edges, edges[:, ::-1]])
    ways = ways[np.argsort(ways[:, 0], kind="stable")]
    first = np.searchsorted(ways[:, 0], np.arange(len(places) + 1))
    return Net(first, ways[:, 1], np.linalg.norm(places[ways[:, 0]].astype(np.float64) - places[ways[:, 1]], axis=1))


def _leading_on(mesh: Net, front: Rows) -> tuple[Rows, Rows]:
    """The edges that leave some points, and the point that each leaves."""
    counts = mesh.first[front + 1] - mesh.first[front]
    starts = np.repeat(mesh.first[front] - np.cumsum(counts) + counts, counts)
    return starts + np.arange(counts.sum()), np.repeat(front, counts)


def hanging_together(triangles: NDArray[np.uint32] | Rows) -> Rows:
    """A number for each triangle, the same for those that share points, directly or through others."""
    used, compact = np.unique(triangles, return_inverse=True)
    compact = compact.reshape(-1, 3)
    number = np.zeros(len(used), dtype=np.intp)
    for at, (piece, _) in enumerate(split_components(len(used), compact.astype(np.uint32))):
        number[piece] = at
    return np.asarray(number[compact[:, 0]])


def patches(triangles: NDArray[np.uint32], rows: NDArray[np.uint32]) -> list[Rows]:
    """Crossing pairs of triangles, sorted into the places that hang together."""
    pieces = hanging_together(triangles[rows].reshape(-1, 3)).reshape(-1, 2)
    number = hanging_together(np.c_[pieces, pieces[:, 1]])
    return [rows[number == each].astype(np.intp) for each in np.unique(number)]


def two_sides(crossing: Rows, bone: Rows) -> tuple[Rows, Rows]:
    """The points on either side of crossing pairs of triangles, `(pairs, 2, 3)`.

    What hangs together is one side. Where both sides do, as in a crease, the joints tell them apart.
    """
    pieces = hanging_together(crossing.reshape(-1, 3)).reshape(-1, 2)
    side = np.full(int(pieces.max()) + 1, -1)
    side[pieces[0, 0]] = 0
    while True:
        known = side[pieces]
        fresh = (known >= 0).sum(axis=1) == 1
        if not fresh.any():
            break
        side[pieces[fresh]] = np.where(known[fresh] >= 0, known[fresh], 1 - known[fresh].max(axis=1, keepdims=True))
    of_triangle = side[pieces]
    if (of_triangle[:, 0] == of_triangle[:, 1]).any():
        joints = bone[crossing[..., 0]]
        apart = joints[joints[:, 0] != joints[:, 1]]
        kinds, count = np.unique(np.sort(apart, axis=1), axis=0, return_counts=True)
        of_triangle = (joints != kinds[count.argmax()][0]).astype(int)
    first, second = (np.unique(crossing[of_triangle == each]) for each in (0, 1))
    return first, np.setdiff1d(second, first)


def nearer(mesh: Net, first: Rows, second: Rows) -> tuple[Rows, float]:
    """For each point the side it is nearer to along the skin, -1 where neither leads, and how far apart they are."""
    side = np.full(len(mesh.first) - 1, -1, dtype=np.intp)
    far = np.full(len(side), np.inf)
    side[first], side[second] = 0, 1
    far[first] = far[second] = 0
    front, apart = np.concatenate([first, second]), np.inf
    while len(front):
        edges, start = _leading_on(mesh, front)
        end, way = mesh.to[edges], far[start] + mesh.length[edges]
        meets = (side[end] >= 0) & (side[end] != side[start])
        apart = min(apart, float((way + far[end])[meets].min(initial=np.inf)))
        fresh = side[end] < 0
        order = np.argsort(way[fresh], kind="stable")
        points, at = np.unique(end[fresh][order], return_index=True)
        side[points], far[points] = side[start][fresh][order][at], way[fresh][order][at]
        front = points
    return side, apart


def grown_within(mesh: Net, allowed: NDArray[np.bool_], start: Rows) -> NDArray[np.bool_]:
    """The allowed points that hang together with some of the points they begin at."""
    out = np.zeros(len(allowed), dtype=bool)
    front = start[allowed[start]]
    while len(front):
        out[front] = True
        edges, _ = _leading_on(mesh, front)
        end = np.unique(mesh.to[edges])
        front = end[allowed[end] & ~out[end]]
    return out
