"""Frustum clipping and pixel samples along directed polylines."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.core.packing.ids import edge_keys

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Geometry
    from kata.kernels.camera import CameraPlane
    from kata.view.named import Labels


def clipped(plane: CameraPlane, segments: NDArray[np.float64]) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Original indices and world endpoints of the portion inside the camera frustum."""
    clip = segments @ plane.matrix[:, :3].T + plane.matrix[:, 3]
    x, y, z, w = np.moveaxis(clip, -1, 0)
    # The depth range of the render projection is 0..W.
    sides = np.stack((w + x, w - x, w + y, w - y, z, w - z), axis=-1)
    start, end = sides[:, 0], sides[:, 1]
    enters = (start < 0) & (end >= 0)
    exits = (start >= 0) & (end < 0)
    t = np.divide(start, start - end, out=np.zeros_like(start), where=enters | exits)
    lo = np.where(enters, t, 0).max(axis=1)
    hi = np.where(exits, t, 1).min(axis=1)
    visible = (lo <= hi) & ~((start < 0) & (end < 0)).any(axis=1)
    t_visible = np.column_stack((lo[visible], hi[visible]))[..., None]
    clipped = segments[visible, :1] * (1 - t_visible) + segments[visible, 1:] * t_visible
    return np.flatnonzero(visible), clipped


def samples(
    plane: CameraPlane, labels: Labels, shown: Geometry
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Split into at most pixel-long segments with their line, centre depth and true start flag."""
    paths = labels.lines.values()
    count = np.array([len(path) - 1 for path in paths])
    pairs = np.concatenate([np.column_stack((path[:-1], path[1:])) for path in paths])
    which = np.repeat(np.arange(len(paths)), count)
    starts = np.zeros(len(pairs), dtype=bool)
    starts[np.cumsum(count) - count] = True
    # `only` and `hide` can cut a line into pieces. Keep its original direction and start.
    if shown is not labels.whole:
        kept = edge_keys(np.sort(shown.point["id"][shown.edge["point"]], axis=1))
        keep = np.isin(edge_keys(np.sort(labels.whole.point["id"][pairs], axis=1)), kept)
        pairs, which, starts = pairs[keep], which[keep], starts[keep]
    edges = labels.whole.point["position"][pairs].astype(np.float64)
    index, visible = clipped(plane, edges)
    pixels, depth = plane.pixels(visible)
    delta = pixels[:, 1] - pixels[:, 0]
    steps = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1)).astype(np.intp))
    row = np.repeat(np.arange(len(steps)), steps)
    first = np.cumsum(steps) - steps
    along = np.arange(len(row)) - first[row]
    start = starts[index] & (visible[:, 0] == edges[index, 0]).all(axis=1)
    centers = (along + 0.5) / steps[row]
    step = delta[row] / steps[row, None]
    origins = pixels[row, 0] + along[:, None] * step
    projected = np.stack((origins, origins + step), axis=1)
    # Perspective depth is linear in reciprocal space along the projected segment.
    z = depth if plane.parallel else 1 / depth
    middle = z[row, 0] + centers * (z[row, 1] - z[row, 0])
    line = which[index[row]]
    return line, projected, middle if plane.parallel else 1 / middle, start[row] & (along == 0)
