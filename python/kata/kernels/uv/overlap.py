"""Positive-area intersections between triangles of one UV island."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.uv.islands import tri_signed_areas_2d

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

_PAIR_BATCH = 16384


def _box_pairs(triangles: NDArray[np.float64]) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Sweep open bounding intervals, batching even when many boxes occupy the same strip."""
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    axis = int(np.argmin((high - low).sum(axis=0) / (high.max(axis=0) - low.min(axis=0))))
    other = 1 - axis
    order = low[:, axis].argsort()
    low, high = low[order], high[order]
    stops = np.searchsorted(low[:, axis], high[:, axis])
    # Each row i enumerates i+1 through stops[i]-1. Prefix sums index these rows without an N x N matrix.
    ends = np.cumsum(stops - np.arange(1, len(order) + 1))
    total = int(ends[-1])
    for start in range(0, total, _PAIR_BATCH):
        offsets = np.arange(start, min(start + _PAIR_BATCH, total))
        i = np.searchsorted(ends, offsets, side="right")
        j = stops[i] - (ends[i] - offsets)
        hit = (low[i, other] < high[j, other]) & (low[j, other] < high[i, other])
        if hit.any():
            yield order[i[hit]], order[j[hit]]


def _separated(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Does any directed edge of A have all of B on its exterior side or boundary?"""
    edges = np.roll(a, -1, axis=1) - a
    delta = b[:, None, :, :] - a[:, :, None, :]
    cross = edges[:, :, None, 0] * delta[..., 1] - edges[:, :, None, 1] * delta[..., 0]
    return np.all(cross >= 0.0, axis=2).any(axis=1)


def has_self_overlap(uvs: NDArray[np.float64], indices: NDArray[np.intp]) -> bool:
    """Test both triangles' separating axes, allowing edge and vertex contact."""
    areas = tri_signed_areas_2d(uvs, indices)
    triangles = uvs[indices]
    triangles[areas < 0] = triangles[areas < 0, ::-1]
    triangles = triangles[areas != 0]
    if len(triangles) <= 1:
        return False
    for i, j in _box_pairs(triangles):
        a, b = triangles[i], triangles[j]
        if np.any(~(_separated(a, b) | _separated(b, a))):
            return True
    return False
