"""Point dependencies of line closure on the surface just before a meet."""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.topology import polygon_adjacency

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray


def _fade_paths(
    mesh: Mapping[str, Any], rows: dict[int, int], seam: set[int], reach: float, outside: set[int]
) -> dict[int, set[int]]:
    """The fade uses edge distance, with ties decided by the first used row, including at split IDs."""
    positions = np.asarray(mesh["positions"], dtype=np.float32)
    limit = np.float32(reach)
    neighbors = polygon_adjacency(mesh["point_ids"][mesh["indices"]].tolist())
    owners = {pid: pid for pid in seam}
    parents: dict[int, int] = {}
    distances = dict.fromkeys(seam, np.float32(0))
    queue = [(distances[pid], rows[pid], pid) for pid in seam]
    heapq.heapify(queue)
    while queue:
        distance, row, pid = heapq.heappop(queue)
        if distance != distances[pid]:
            continue
        for other in neighbors[pid]:
            # Match glam::Vec3::distance. A different reduction order can change the winning seam by one ULP.
            dx, dy, dz = positions[row] - positions[rows[other]]
            candidate = distance + np.sqrt((dx * dx + dy * dy) + dz * dz)
            if candidate < distances.get(other, limit):
                distances[other] = candidate
                owners[other] = owners[pid]
                parents[other] = pid
                heapq.heappush(queue, (candidate, rows[other], other))
    # The falloff depends on every edge of the winning path. Zero-distance copies take the full shift.
    paths: dict[int, set[int]] = {}
    for target in outside & parents.keys():
        path = paths.setdefault(owners[target], set())
        if distances[target] > 0:
            pid = parents[target]
            while pid in parents and pid not in path:
                path.add(pid)
                pid = parents[pid]
    return paths


def _fractions(points: NDArray[Any], line: Sequence[int], rows: dict[int, int]) -> NDArray[Any]:
    edges = np.diff(points[[rows[pid] for pid in line]], axis=0)
    lengths = np.cumsum(np.linalg.norm(edges, axis=1))
    return np.insert(lengths / lengths[-1], 0, 0)


def sources_before_meet(mesh: Mapping[str, Any], meet: Mapping[str, Any], wanted: set[int]) -> set[int]:
    """Trace each requested vertex to its interpolated pair or to the seam shift that fades onto it."""
    ids = mesh["point_ids"]
    rows = {int(ids[i]): int(i) for i in np.unique(mesh["indices"])[::-1]}
    a, b = meet["a"], meet["b"]
    seam = set(a).union(b)
    outside = wanted - seam
    paths = _fade_paths(mesh, rows, seam, meet["fade_m"], outside) if meet["fade_m"] and outside else {}
    points = mesh["positions"]
    if morph := meet.get("morph"):
        points = points + mesh["morphs"][morph]
    ta, tb = _fractions(points, a, rows), _fractions(points, b, rows)
    before = outside.copy()
    interior = False
    for line, other, ts, other_ts, share in ((a, b, ta, tb, meet["at"]), (b, a, tb, ta, 1 - meet["at"])):
        crosses = share != 0 or meet["gap_m"] != 0
        for pid, t in zip(line, ts, strict=True):
            if pid not in wanted and not (crosses and pid in paths):
                continue
            if share != 1 or meet["gap_m"] or morph or pid in paths:
                before.add(pid)
            if crosses:
                before.update(paths.get(pid, ()))
                # An interior fraction and its interpolation weights use both lines' total lengths.
                if 0 < t < 1:
                    interior = True
                else:
                    before.add(other[int(np.searchsorted(other_ts, t))])
    return before | seam if interior else before
