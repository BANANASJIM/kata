"""Resolve rectangular quad selections from stable point IDs or oriented region entry edges."""

import itertools
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata.kernels.mesh.topology import lookup_uint64_rows, polygon_faces

_QUAD = 4
_MIN_SIDE = 2


@dataclass(frozen=True, slots=True)
class OrderedGrid:
    points: NDArray[np.intp]
    faces: NDArray[np.intp]
    external: NDArray[np.bool_]
    forward: bool


def _check_unique_ids(ids: NDArray[np.uint64], wanted: NDArray[np.uint64]) -> None:
    known, counts = np.unique(ids, return_counts=True)
    if np.isin(wanted, known[counts > 1]).any():
        msg = "patch or path contains an ambiguous stable point ID"
        raise ValueError(msg)


def point_rows(ids: NDArray[np.uint64], wanted: Sequence[int]) -> NDArray[np.intp]:
    if any(
        isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= int(i) < 2**64
        for i in wanted
    ):
        msg = "expected unsigned stable point IDs"
        raise ValueError(msg)
    requested = np.asarray(wanted, dtype=np.uint64)
    _check_unique_ids(ids, requested)
    return lookup_uint64_rows(ids, requested, "point")


def _edge(a: int, b: int) -> tuple[int, int]:
    return min(a, b), max(a, b)


def _loop_edges(loop: Sequence[int]) -> frozenset[tuple[int, int]]:
    return frozenset(_edge(a, b) for a, b in zip(loop, [*loop[1:], loop[0]], strict=True))


def _entry_chain(root: NDArray[Any], links: Mapping[tuple[int, int], tuple[int, int]], region: str) -> list[int]:
    outgoing = {}
    incoming = set()
    for first, last in root.tolist():
        forward, reverse = (first, last) in links, (last, first) in links
        if forward == reverse:
            msg = f"region {region!r} root must lie on the region boundary"
            raise ValueError(msg)
        a, b = (last, first) if reverse else (first, last)
        if a in outgoing or b in incoming:
            msg = f"region {region!r} root is branched"
            raise ValueError(msg)
        outgoing[a] = b
        incoming.add(b)
    starts = outgoing.keys() - incoming
    if len(starts) != 1:
        msg = f"region {region!r} root needs one oriented open chain"
        raise ValueError(msg)
    chain = [starts.pop()]
    while chain[-1] in outgoing:
        chain.append(outgoing.pop(chain[-1]))
    if outgoing:
        msg = f"region {region!r} root is disconnected"
        raise ValueError(msg)
    return chain


def _walk(polygons: list[list[int]], selected: NDArray[np.intp], root: NDArray[Any], region: str) -> list[list[int]]:
    links = {}
    for face in selected:
        loop = polygons[face]
        if len(loop) != _QUAD or len(set(loop)) != _QUAD:
            msg = f"region {region!r} must contain quads"
            raise ValueError(msg)
        for a, b, c, d in (loop[i:] + loop[:i] for i in range(_QUAD)):
            if (a, b) in links:
                msg = f"region {region!r} has overlapping or inconsistently wound cells"
                raise ValueError(msg)
            links[a, b] = (d, c)
    rows = [_entry_chain(root, links, region)]
    seen = set(rows[0])
    while True:
        pairs = [links.get((a, b)) for a, b in itertools.pairwise(rows[-1])]
        opposite = [pair for pair in pairs if pair is not None]
        if not opposite:
            return rows
        if len(opposite) != len(pairs) or any(a[1] != b[0] for a, b in itertools.pairwise(opposite)):
            msg = f"region {region!r} is not a rectangular quad grid"
            raise ValueError(msg)
        row = [opposite[0][0], *(b for _, b in opposite)]
        if seen.intersection(row) or len(set(row)) != len(row):
            msg = f"region {region!r} grid revisits points"
            raise ValueError(msg)
        rows.append(row)
        seen.update(row)


def _cells(polygons: list[list[int]], rows: list[list[int]]) -> tuple[NDArray[np.intp], bool]:
    matches = defaultdict(list)
    for face, loop in enumerate(polygons):
        if len(loop) == _QUAD and len(set(loop)) == _QUAD:
            matches[_loop_edges(loop)].append(face)
    cells: list[list[int]] = []
    winding = set()
    for a, b in itertools.pairwise(rows):
        strip = []
        for c in range(len(a) - 1):
            loop = [a[c], a[c + 1], b[c + 1], b[c]]
            found = matches[_loop_edges(loop)]
            if len(found) != 1:
                msg = f"patch cell ({len(cells)}, {c}) must match exactly one quad"
                raise ValueError(msg)
            polygon = polygons[found[0]]
            winding.add(polygon[(polygon.index(loop[0]) + 1) % _QUAD] == loop[1])
            strip.append(found[0])
        cells.append(strip)
    if len(winding) != 1:
        msg = "patch quads must have consistent winding"
        raise ValueError(msg)
    return np.asarray(cells, dtype=np.intp), winding.pop()


def _external_mask(
    polygons: list[list[int]], points: NDArray[np.intp], cells: NDArray[np.intp], *, owns_exit: bool
) -> NDArray[np.bool_]:
    selected = set(cells.flat)
    external = set()
    exit_edges = {_edge(a, b) for a, b in itertools.pairwise(points[-1].tolist())} if owns_exit else set()
    earlier = set(points[:-1].flat)
    for face, loop in enumerate(polygons):
        if face in selected:
            continue
        held = set(loop)
        if exit_edges and earlier.isdisjoint(held):
            # Only an exit edge establishes downstream incidence. A point-only attachment still holds its point.
            shared = exit_edges & _loop_edges(loop)
            held.difference_update(itertools.chain.from_iterable(shared))
        external.update(held)
    return np.isin(points, list(external))


def _check_shape(rows: Sequence[Sequence[int]]) -> None:
    if len(rows) < _MIN_SIDE or len(rows[0]) < _MIN_SIDE or any(len(row) != len(rows[0]) for row in rows):
        msg = "patch needs a rectangular grid of at least two rows and columns"
        raise ValueError(msg)


def resolve(
    point_ids: NDArray[np.uint64],
    corner: Mapping[str, Any],
    face: Mapping[str, Any],
    edge: Mapping[str, Any],
    patch: str | Sequence[Sequence[int]],
) -> OrderedGrid:
    """Return mesh point rows, polygon rows per cell, and points held by external face incidence."""
    polygons = polygon_faces(corner, face)
    selected = None
    if isinstance(patch, str):
        tag = f"region/{patch}"
        root = f"{tag}/root"
        if tag not in face or root not in edge:
            msg = f"patch {patch!r} needs a face region and a root edge line"
            raise ValueError(msg)
        selected = np.flatnonzero(face[tag])
        rows = _walk(polygons, selected, edge["point"][edge[root]], patch)
        _check_shape(rows)
        points = np.asarray(rows, dtype=np.intp)
        _check_unique_ids(point_ids, point_ids[points])
    else:
        _check_shape(patch)
        points = point_rows(point_ids, list(itertools.chain.from_iterable(patch))).reshape(len(patch), len(patch[0]))
        rows = points.tolist()
    if len(np.unique(points)) != points.size:
        msg = "patch point IDs must be distinct"
        raise ValueError(msg)
    cells, forward = _cells(polygons, rows)
    if selected is not None and set(selected) != set(cells.flat):
        msg = f"grid does not cover every face in region {patch!r}"
        raise ValueError(msg)
    return OrderedGrid(points, cells, _external_mask(polygons, points, cells, owns_exit=selected is not None), forward)
