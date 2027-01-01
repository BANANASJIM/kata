"""Match runs of grid edges in panel coordinates, keeping the direction on each bank."""

from collections.abc import Iterator, Mapping
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

type Bank = tuple[str, str, int]


def _edges(grids: Mapping[str, NDArray[Any]]) -> Iterator[tuple[Bank, int, int]]:
    for panel, grid in grids.items():
        for edge, line in (("left", grid[:, 0]), ("right", grid[:, -1]), ("top", grid[0]), ("bottom", grid[-1])):
            for i, (a, b) in enumerate(pairwise(line)):
                yield (panel, edge, i), int(a), int(b)


def _runs(matches: dict[tuple[Bank, Bank, int], float]) -> list[dict[str, Any]]:
    runs = []
    while matches:
        (a, b, step), gap = matches.popitem()
        i, j = a[2], b[2] + int(step < 0)
        first, last = 0, 1
        for direction in (-1, 1):
            offset = direction
            while (key := ((*a[:2], i + offset), (*b[:2], b[2] + offset * step), step)) in matches:
                gap = max(gap, matches.pop(key))
                first, last = min(first, offset), max(last, offset + 1)
                offset += direction
        seam = [
            {"panel": a[0], "edge": a[1], "range": [i + first, i + last]},
            {"panel": b[0], "edge": b[1], "range": [j + step * first, j + step * last]},
        ]
        runs.append({"seam": seam, "max_m": gap})
    return runs


def _banks(
    grids: Mapping[str, NDArray[Any]],
) -> tuple[dict[tuple[int, int], tuple[Bank, tuple[int, int]]], dict[tuple[Bank, Bank, int], float]]:
    shared = {}
    open_edges: dict[tuple[int, int], tuple[Bank, tuple[int, int]]] = {}
    for bank, a, b in _edges(grids):
        key = min(a, b), max(a, b)
        if key in open_edges:
            other, (start, _) = open_edges.pop(key)
            shared[other, bank, 1 if start == a else -1] = 0.0
        else:
            open_edges[key] = bank, (a, b)
    return open_edges, shared


def sewn(
    grids: Mapping[str, NDArray[Any]],
) -> tuple[dict[str, NDArray[Any]], list[list[dict[str, Any]]]]:
    """Orient connected panels so the two faces at each shared edge traverse it in opposite directions."""
    _, matches = _banks(grids)
    neighbors: dict[str, set[tuple[str, bool]]] = {name: set() for name in grids}
    forward = {"left", "bottom"}
    for a, b, step in matches:
        same_direction = (a[1] in forward) == ((b[1] in forward) ^ (step < 0))
        neighbors[a[0]].add((b[0], same_direction))
        neighbors[b[0]].add((a[0], same_direction))
    flips: dict[str, bool] = {}
    for root in grids:
        if root in flips:
            continue
        flips[root] = False
        pending = [root]
        while pending:
            panel = pending.pop()
            for other, same_direction in neighbors[panel]:
                flip = flips[panel] ^ same_direction
                if other not in flips:
                    flips[other] = flip
                    pending.append(other)
                elif flips[other] != flip:
                    message = f"cannot orient panels {panel!r} and {other!r} consistently across their seams"
                    raise ValueError(message)
    oriented = {name: grid[:, ::-1] if flips[name] else grid for name, grid in grids.items()}
    if any(flips.values()):
        _, matches = _banks(oriented)
    return oriented, [run["seam"] for run in _runs(matches)]


def unsewn(grids: Mapping[str, NDArray[Any]], positions: NDArray[Any], tolerance: float) -> list[dict[str, Any]]:
    """Compare only open edges. Both endpoints must match, in either order."""
    open_edges, _ = _banks(grids)
    if not open_edges:
        return []
    banks, edges = zip(*open_edges.values(), strict=True)
    xyz = positions[np.asarray(edges)].astype(float)
    centers = xyz.mean(axis=1)
    axis = centers[:, np.ptp(centers, axis=0).argmax()]
    order = axis.argsort()
    low = np.searchsorted(axis[order], axis - tolerance)
    high = np.searchsorted(axis[order], axis + tolerance, side="right")
    nearest: dict[int, tuple[float, int, int]] = {}
    for i, bank in enumerate(banks):
        candidates = order[low[i] : high[i]]
        candidates = candidates[candidates > i]
        if not len(candidates):
            continue
        for step in (1, -1):
            gaps = np.linalg.norm(xyz[i] - xyz[candidates, ::step], axis=2).max(axis=1)
            for j in np.flatnonzero(gaps <= tolerance):
                k, gap = int(candidates[j]), float(gaps[j])
                if bank[:2] == banks[k][:2]:
                    continue
                for u, v in ((i, k), (k, i)):
                    choice = (gap, v, step)
                    if u not in nearest or choice < nearest[u]:
                        nearest[u] = choice
    matches = {(banks[i], banks[k], step): gap for i, (gap, k, step) in nearest.items() if i < k and nearest[k][1] == i}
    return _runs(matches)
