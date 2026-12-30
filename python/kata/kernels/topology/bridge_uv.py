"""Extend per-corner texture coordinates across the transition between two rims."""

from __future__ import annotations

from collections import deque
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh import carry, topology
from kata.kernels.mesh.patch_stitch import compute_harmonic_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables


type _Point = tuple[int, int]
type _Triangle = tuple[_Point, _Point, _Point]
type _Boundary = dict[tuple[int, int], tuple[int, int]]

# Scaling by a power of two maps every stored float32 UV to an exact integer, including shared-edge contacts.
_UV_UNITS = 1.0 / float(np.finfo(np.float32).smallest_subnormal)


class UnjoinedCutsError(ValueError):
    """The cuts of a UV set on one rim have no way to those on the other."""


def _path(
    start: int,
    rim: set[int],
    other: set[int],
    cuts: set[int],
    neighbors: dict[int, set[int]],
) -> list[int]:
    """Reach an available cut on the other rim without following either boundary."""
    queue = deque([start])
    parent = {start: start}
    while queue:
        v = queue.popleft()
        if v in other:
            if not cuts or v in cuts:
                break
            continue
        for w in sorted(neighbors[v]):
            if w not in parent and w not in rim:
                parent[w] = v
                queue.append(w)
    else:
        message = "cannot connect the UV cuts across this bridge. Add another row or unwrap a separate UV island"
        raise UnjoinedCutsError(message)
    path = [v]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path


def _cut_edges(faces: Sequence[Sequence[int]], anchors: dict[tuple[int, int], NDArray[Any]]) -> set[tuple[int, int]]:
    loops = topology.polygon_boundary_loops(faces)
    neighbors = topology.polygon_adjacency(faces)
    cuts = [
        {
            v
            for i, v in enumerate(loop)
            if not np.array_equal(anchors[v, loop[i - 1]], anchors[v, loop[(i + 1) % len(loop)]])
        }
        for loop in loops
    ]
    split: set[tuple[int, int]] = set()
    # Pair cuts from the less divided rim first. Extra cuts may end at an uncut point across the strip.
    for i in sorted(range(len(loops)), key=lambda index: len(cuts[index])):
        rim, other = set(loops[i]), set(loops[1 - i])
        for v in sorted(cuts[i]):
            path = _path(v, rim, other, cuts[1 - i], neighbors)
            cuts[i].remove(v)
            cuts[1 - i].discard(path[0])
            for a, b in pairwise(path):
                split.update(((a, b), (b, a)))
    return split


def _split_corners(faces: Sequence[Sequence[int]], split: set[tuple[int, int]]) -> tuple[list[list[int]], list[int]]:
    """Number the connected fans of corners at each point, stopping at each UV cut."""
    fans = topology.corner_links(faces, [v for face in faces for v in face], "bridge")
    indices: dict[tuple[int, int], int] = {}
    points: list[int] = []
    for v, links in fans.items():
        starts = set(links).difference(links.values()) | {w for w in links if (v, w) in split}
        for start in sorted(starts or [next(iter(links))]):
            w = start
            node = len(points)
            points.append(v)
            while w in links:
                indices[v, w] = node
                w = links.pop(w)
                if (v, w) in split:
                    break
    charts = [[indices[v, face[(i + 1) % len(face)]] for i, v in enumerate(face)] for face in faces]
    return charts, points


def _exact(uv: NDArray[Any]) -> _Point:
    return int(float(uv[0]) * _UV_UNITS), int(float(uv[1]) * _UV_UNITS)


def _orient(a: _Point, b: _Point, c: _Point) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _choose_diagonals(charts: list[list[int]], uv: Sequence[_Point]) -> None:
    """Select a nondegenerate fan on the emitted UVs, keeping the face winding."""
    for i, face in enumerate(charts):
        pts = [uv[row] for row in face]
        signed = [_orient(pts[k - 2], pts[k - 1], p) for k, p in enumerate(pts)]
        if signed[0] * signed[2] > 0:
            continue
        if len(face) != topology.TRIANGLE and signed[1] * signed[3] > 0:
            charts[i] = face[1:] + face[:1]
            continue
        message = "bridge UV triangles need nonzero area and consistent winding. Match cuts or use a separate UV island"
        raise ValueError(message)


def _check_rim_edges(
    tables: MeshTables,
    boundary: _Boundary,
    charts: Sequence[Sequence[int]],
    points: Sequence[int],
    uv: Sequence[_Point],
) -> None:
    """Across a shared UV edge, the retained and added fan triangles must occupy opposite half-planes."""
    original = tables.corner["uv"]
    sizes = tables.face["size"].astype(np.intp)
    starts = np.repeat(np.cumsum(sizes) - sizes, sizes)
    for face in charts:
        for i, end in enumerate(face):
            start = face[i - 1]
            u, v = points[start], points[end]
            edge = (u, v) if u < v else (v, u)
            if edge not in boundary:
                continue
            cu, cv = boundary[edge]
            if u > v:
                cu, cv = cv, cu
            a, b = uv[start], uv[end]
            if (a, b) != (_exact(original[cu]), _exact(original[cv])):
                continue
            retained = _fan_tip(int(starts[cu]), cu, cv)
            added = _fan_tip(0, (i - 1) % len(face), i)
            if _orient(a, b, _exact(original[retained])) * _orient(a, b, uv[face[added]]) >= 0:
                message = "bridge UVs fold over the retained rim. Repack the bands or unwrap a separate UV island"
                raise ValueError(message)


def _fan_tip(first: int, a: int, b: int) -> int:
    """Corner opposite a boundary edge of a polygon fanned from its first corner."""
    low, high = sorted((a, b))
    if low != first:
        return first
    return high + 1 if high == first + 1 else high - 1


def _overlap(left: _Triangle, right: _Triangle) -> bool:
    """Strict separating-axis test for two counterclockwise triangles."""
    for triangle, other in ((left, right), (right, left)):
        for i, end in enumerate(triangle):
            start = triangle[i - 1]
            if all(_orient(start, end, p) <= 0 for p in other):
                return False
    return True


def _check_strip_overlap(charts: Sequence[Sequence[int]], uv: Sequence[_Point]) -> None:
    """Sweep the strip's UV bounding boxes before testing candidate triangle pairs."""
    triangles = []
    for face in charts:
        a = uv[face[0]]
        for j, k in pairwise(face[1:]):
            b, c = uv[j], uv[k]
            triangle = (a, b, c) if _orient(a, b, c) > 0 else (a, c, b)
            x, y = zip(*triangle, strict=True)
            triangles.append((min(x), max(x), min(y), max(y), triangle))
    active: list[tuple[int, int, int, _Triangle]] = []
    for left, right, bottom, top, triangle in sorted(triangles):
        active = [entry for entry in active if entry[0] > left]
        for _, lo, hi, other in active:
            if hi > bottom and lo < top and _overlap(triangle, other):
                message = (
                    "bridge UV islands overlap. Align the rim cuts, add another row or unwrap a separate UV island"
                )
                raise ValueError(message)
        active.append((right, bottom, top, triangle))


def _fill(
    column: NDArray[Any], edges: _Boundary, positions: NDArray[Any], faces: Sequence[Sequence[int]]
) -> tuple[list[list[int]], list[int], NDArray[Any]]:
    """Pin both values of each rim edge, interpolate along cuts, and harmonically fill the strip.

    Gives the faces over rows that are split at the cuts, with the point and the value of each row.
    """
    anchors = {}
    for (u, v), (cu, cv) in edges.items():
        anchors[u, v] = column[cu]
        anchors[v, u] = column[cv]

    charts, points = _split_corners(faces, _cut_edges(faces, anchors))
    xyz = positions[points].astype(np.float64)
    uv = np.empty((len(points), column.shape[1]), dtype=np.float64)
    boundary = []
    for loop in topology.polygon_boundary_loops(charts):
        boundary.extend(loop)
        pinned = {}
        for i, v in enumerate(loop):
            j = (i + 1) % len(loop)
            a, b = points[v], points[loop[j]]
            if (a, b) in anchors:
                pinned[i], pinned[j] = anchors[a, b], anchors[b, a]
        lengths = np.linalg.norm(xyz[loop] - np.roll(xyz[loop], 1, axis=0), axis=1)
        distance = lengths.cumsum()
        for dim in range(uv.shape[1]):
            uv[loop, dim] = np.interp(
                distance, distance[list(pinned)], [value[dim] for value in pinned.values()], period=distance[-1]
            )
    inside = sorted(set(range(len(points))).difference(boundary))
    uv[inside] = compute_harmonic_weights(xyz, charts, boundary, inside) @ uv[boundary]
    return charts, points, uv.astype(column.dtype)


def other_uvs(
    tables: MeshTables, positions: NDArray[Any], faces: Sequence[Sequence[int]]
) -> tuple[dict[str, NDArray[Any]], list[str]]:
    """The UV sets beside `uv` for the corners of the strip, and those of which the cuts do not meet across it."""
    edges = topology.polygon_boundary_edge_corners(tables.corner, tables.face)
    filled: dict[str, NDArray[Any]] = {}
    unjoined = []
    for name in sorted(name for name in tables.corner if carry.is_uv(name) and name != "uv"):
        try:
            charts, _, uv = _fill(tables.corner[name], edges, positions, faces)
        except UnjoinedCutsError:
            unjoined.append(name)
        else:
            filled[name] = uv[[row for face in charts for row in face]]
    return filled, unjoined


def bridge_uvs(
    tables: MeshTables, positions: NDArray[Any], faces: Sequence[Sequence[int]]
) -> tuple[list[list[int]], NDArray[Any]]:
    """The faces of the strip, turned to split well in UV, and the UVs of their corners."""
    boundary_edges = topology.polygon_boundary_edge_corners(tables.corner, tables.face)
    charts, points, uv = _fill(tables.corner["uv"], boundary_edges, positions, faces)
    exact = [_exact(coord) for coord in uv]
    _choose_diagonals(charts, exact)
    _check_rim_edges(tables, boundary_edges, charts, points, exact)
    _check_strip_overlap(charts, exact)
    return [[points[row] for row in face] for face in charts], uv[[row for face in charts for row in face]]
