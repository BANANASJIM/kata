"""Polygon fans and split-edge connectivity for relief surfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels import native

if TYPE_CHECKING:
    from numpy.typing import NDArray

_TRIANGLE = 3
_PAIRED_INCIDENCES = 2


def fan_order(
    positions: NDArray[np.float64],
    corners: NDArray[np.uint32],
    sizes: NDArray[np.uint32],
    triangles: NDArray[np.int64],
) -> NDArray[np.intp] | None:
    """Rotate only unusable polygon fans, preserving the polygon layout expected by native fairing."""
    if not np.any(sizes > _TRIANGLE):
        return None
    counts = sizes.astype(np.intp) - 2
    starts = np.cumsum(counts) - counts
    a, b, c = positions[triangles].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area = np.add.reduceat(cross, starts, axis=0)
    signed = np.einsum("ij,ij->i", cross, np.repeat(area, counts, axis=0))
    bad = np.flatnonzero((sizes > _TRIANGLE) & (np.minimum.reduceat(signed, starts) <= 0))
    if not len(bad):
        return None

    order = np.arange(len(corners), dtype=np.intp)
    offsets = np.cumsum(sizes, dtype=np.intp) - sizes
    for face in bad:
        start = int(offsets[face])
        size = int(sizes[face])
        span = slice(start, start + size)
        for shift in range(1, size):
            rotated = np.roll(order[span], -shift)
            p = positions[corners[rotated]]
            edges = p[1:] - p[0]
            if np.all(np.cross(edges[:-1], edges[1:]) @ area[face] > 0):
                order[span] = rotated
                break
        else:
            message = f"face row {face} has no consistently oriented fan, triangulate it before using relief"
            raise ValueError(message)
    return order


def seam_rows(positions: NDArray[np.float64], triangles: NDArray[np.int64]) -> NDArray[np.intp]:
    """Join coincident rows only along paired, oppositely directed half-edges of a split seam."""
    same = native.position_remap(np.ascontiguousarray(positions, dtype=np.float32))
    rows = np.arange(len(positions), dtype=np.intp)
    if np.array_equal(same, rows) or not len(triangles):
        return rows

    # Coincident sheets share coordinates, but have four incidences per interior edge. At the rim
    # their two incident faces either run in the same direction or fold exactly back onto each other.
    edges = np.column_stack([triangles.ravel(), np.roll(triangles, -1, axis=1).ravel()])
    keys = same[edges]
    _, group, counts = np.unique(np.sort(keys, axis=1), axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(group, kind="stable")
    starts = (np.cumsum(counts) - counts)[counts == _PAIRED_INCIDENCES]
    left, right = order[starts], order[starts + 1]
    pairs = np.all(keys[left] == keys[right, ::-1], axis=1) & np.any(edges[left] != edges[right, ::-1], axis=1)
    left, right = left[pairs], right[pairs]
    a, b, c = positions[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    u, v = normals[left // _TRIANGLE], normals[right // _TRIANGLE]
    lengths = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    join = np.einsum("ij,ij->i", u, v) > -(1.0 - np.finfo(np.float32).eps) * lengths
    first, second = edges[left[join]].ravel(), edges[right[join], ::-1].ravel()
    while np.any(rows[first] != rows[second]):
        shared = np.minimum(rows[first], rows[second])
        np.minimum.at(rows, first, shared)
        np.minimum.at(rows, second, shared)
    return rows
