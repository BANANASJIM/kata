"""Separate material points at panel boundaries and recover metric cuts from packed charts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

# A narrow opening lets the contact solver distinguish the two banks of a seam at startup.
_SEAM_INSET_M = 0.00005
_BANKS_PER_SEAM = 2


@dataclass(frozen=True)
class Cut:
    source: NDArray[np.intp]
    panel: NDArray[np.intp]
    corners: NDArray[np.uint32]
    rims: list[NDArray[np.intp]]
    edges: NDArray[np.intp]
    pairs: NDArray[np.intp]


def cut(corners: NDArray[Any], sizes: NDArray[Any], panels: NDArray[np.intp], borders: Sequence[Sequence[int]]) -> Cut:
    """Split each source point once per panel. Only shared edges create stitches."""
    keys = np.column_stack((np.repeat(panels, sizes), corners))
    unique, rows = np.unique(keys, axis=0, return_inverse=True)
    panel, source = unique.T
    starts = np.searchsorted(panel, np.arange(len(borders) + 1))
    rims = []
    banks: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for p, loop in enumerate(borders):
        first, end = starts[p : p + 2]
        rim = first + np.searchsorted(source[first:end], loop)
        rims.append(rim)
        for i in range(len(loop)):
            a, b = loop[i - 1], loop[i]
            u, v = rim[i - 1], rim[i]
            if a > b:
                a, b, u, v = b, a, v, u
            banks.setdefault((a, b), []).append((u, v))
    edges = []
    pairs: set[tuple[int, int]] = set()
    for edge, sides in banks.items():
        if len(sides) > _BANKS_PER_SEAM:
            message = f"non-manifold edge {edge} belongs to more than two panels"
            raise ValueError(message)
        if len(sides) == _BANKS_PER_SEAM:
            edges.extend(sides)
            (a, b), (c, d) = sides
            pairs.update(((a, c), (b, d)))
    return Cut(
        source,
        panel,
        rows.astype(np.uint32),
        rims,
        np.asarray(edges, dtype=np.intp).reshape(-1, 2),
        np.asarray(sorted(pairs), dtype=np.intp).reshape(-1, 2),
    )


def offset(
    layout: Cut,
    positions: NDArray[Any],
    proxy: NDArray[np.float64],
    normals: NDArray[np.float64],
    distances: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Bridge grooves without shrinking convex regions. Separate seam copies in the tangent plane."""
    directions = normals[layout.source]
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    if (lengths == 0).any():
        message = "undefined outward normal on selected faces, check winding or reduce smooth_iters"
        raise ValueError(message)
    directions /= lengths
    base = proxy[layout.source]
    shrink = np.sum((positions[layout.source] - base) * directions, axis=1).clip(min=0)
    result = base + directions * (distances[layout.panel] + shrink)[:, None]
    counts = np.bincount(layout.source)
    for rim in layout.rims:
        shared = counts[layout.source[rim]] > 1
        if not shared.any():
            continue
        tangent = result[np.roll(rim, -1)] - result[np.roll(rim, 1)]
        inward = np.cross(directions[rim], tangent)[shared]
        length = np.linalg.norm(inward, axis=1, keepdims=True)
        if (length == 0).any():
            message = "collapsed panel boundary, check the seam or reduce offset_m"
            raise ValueError(message)
        result[rim[shared]] += _SEAM_INSET_M * inward / length
    return np.asarray(result, dtype=np.float32)


def metric_pattern(
    positions: NDArray[Any],
    triangles: NDArray[Any],
    uv: NDArray[Any],
    panel: NDArray[np.intp],
    ease: NDArray[np.float64],
) -> tuple[NDArray[np.float32], float]:
    """Undo atlas scaling per disk before applying ease. Measure conformal distortion before ease."""
    xyz = positions[triangles].astype(np.float64)
    edges = xyz[:, 1:] - xyz[:, :1]
    area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    flat = uv.astype(np.float64)
    flat[:, 1] = 1.0 - flat[:, 1]
    chart = flat[triangles]
    basis = chart[:, 1:] - chart[:, :1]
    flat_area = np.linalg.det(basis)
    if (flat_area <= 0).any() or (area <= 0).any():
        message = "flipped or collapsed panel triangle, check face winding or cut an additional seam"
        raise ValueError(message)
    labels = panel[triangles[:, 0]]
    scale = np.sqrt(np.bincount(labels, area) / np.bincount(labels, flat_area))
    stretch = np.linalg.svdvals(np.linalg.solve(basis, edges))
    distortion = float(np.max(stretch[:, 0] / stretch[:, 1]))
    rest = np.zeros_like(positions, dtype=np.float32)
    rest[:, :2] = flat * scale[panel, None] * ease
    return rest, distortion
