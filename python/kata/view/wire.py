"""Polygon edges and extraordinary vertices on the triangles that won the depth test."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.core import packing
from kata.kernels.symmetry import polygon_edges
from kata.view.colorize import is_faceless_curves

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import NDArray

    from kata.core.value import Geometry
    from kata.view.plane import PicturePlane

_INK = (15, 23, 42)
_WIRE_RADIUS = 0.8
_HALO = (220, 237, 255)
_HALO_OPACITY = 0.20
_WIRE_OPACITY = 0.87
_MANIFOLD_FACES = 2
_REGULAR = 4
_POLE_COLORS = np.array([(0, 163, 255), (255, 148, 0), (255, 39, 119)], dtype=np.uint8)
_POLE_RADIUS = 4.5
_RING = 1.0
_OPAQUE = 255


def _poles(part: Geometry) -> NDArray[np.intp]:
    """Palette index per original point, -1 for a regular point or an open or non-manifold edge."""
    edges = polygon_edges(part.corner["point"], part.face["size"])
    pairs, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    valence = np.bincount(pairs.ravel(), minlength=len(part.point["position"]))
    index = np.clip(valence - _REGULAR, 0, len(_POLE_COLORS) - 1)
    index[(valence == _REGULAR) | (valence == 0)] = -1
    index[pairs[count != _MANIFOLD_FACES]] = -1
    return index


def _project(plane: PicturePlane, points: NDArray[Any]) -> NDArray[np.float64]:
    """Homogeneous pixels (x*w, y*w, w) keep edges through the camera plane well defined."""
    matrix = plane.matrix[[0, 1, 3]]
    projected = points @ matrix[:, :3].T + matrix[:, 3]
    projected[:, :2] = (projected[:, :2] * [0.5, -0.5] + 0.5 * projected[:, 2:]) * plane.size
    return projected


def _segment_distance(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    ids: NDArray[Any],
    centres: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    x, y = centres
    nx, ny, offset = np.cross(a, b).T
    length = np.hypot(nx, ny)
    valid = (length > 0) & ((a[:, 2] > 0) | (b[:, 2] > 0))
    scale = np.divide(1, length, where=valid, out=np.zeros_like(length))
    nx, ny = nx * scale, ny * scale
    normal = nx[ids] * x + ny[ids] * y + np.where(valid, offset * scale, np.inf)[ids]

    # The tangent (ny, -nx) runs from a to b. An endpoint on or behind the camera leaves that end unbounded.
    def bound(point: NDArray[np.float64], limit: float) -> NDArray[np.float64]:
        u, v, w = point.T
        result = np.full(len(point), limit)
        np.divide(ny * u - nx * v, w, where=w > 0, out=result)
        return result

    along = ny[ids] * x - nx[ids] * y
    nearest = np.clip(along, bound(a, -np.inf)[ids], bound(b, np.inf)[ids])
    distance: NDArray[np.float64] = np.hypot(normal, along - nearest)
    return distance


def _edge_distance(
    part: Geometry,
    projected: NDArray[np.float64],
    triangles: NDArray[Any],
    ids: NDArray[Any],
    centres: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Distance to the sides of each visible triangle, excluding the diagonals of the polygon fan."""
    first = packing.triangle_starts(part)
    sides = np.ones(triangles.shape, dtype=bool)
    sides[:, (0, 2)] = False
    sides[first, 0] = True
    sides[np.roll(first, -1) - 1, 2] = True
    distance = np.full(len(ids), np.inf)
    for side in range(3):
        a, b = projected[triangles[:, side]], projected[triangles[:, (side + 1) % 3]]
        current = _segment_distance(a, b, ids, centres)
        np.minimum(distance, current, out=distance, where=sides[ids, side])
    return distance


def _lines(layer: NDArray[np.uint8], distance: NDArray[np.float64]) -> None:
    # A faint light rim keeps edges legible on dark surfaces.
    core = _WIRE_OPACITY * np.clip(_WIRE_RADIUS + 0.5 - distance, 0, 1)
    rim = _HALO_OPACITY * np.clip(_WIRE_RADIUS + 1.5 - distance, 0, 1) * (1 - core)
    alpha = core + rim
    visible = alpha > 0
    layer[visible, :3] = np.rint((_INK * core[visible, None] + _HALO * rim[visible, None]) / alpha[visible, None])
    layer[:, 3] = np.rint(_OPAQUE * alpha)


def _visible_poles(
    codes: NDArray[np.intp],
    pixels: NDArray[np.float64],
    triangles: NDArray[Any],
    hit: NDArray[np.int32],
    index: int,
) -> NDArray[np.intp]:
    size = np.array(hit.shape[1::-1])
    inside = (pixels >= 0) & (pixels < size)
    points = np.flatnonzero((codes >= 0) & inside.all(axis=1))
    visible = np.full_like(codes, -1)

    def sample(rows: NDArray[np.intp], locations: NDArray[np.intp]) -> NDArray[np.intp]:
        x, y = np.clip(locations, 0, size - 1).transpose(2, 0, 1)
        owner, face = hit[y, x].transpose(2, 0, 1)
        r, c = np.nonzero(owner == index)
        candidates = rows[r]
        seen = candidates[(triangles[face[r, c]] == candidates[:, None]).any(axis=1)]
        visible[seen] = codes[seen]
        # Only background permits another sample. Even a one-pixel foreground cover hides the pole.
        background: NDArray[np.intp] = rows[(owner < 0).all(axis=1)]
        return background

    missing = sample(points, pixels[points, None].astype(np.intp))
    lower = np.floor(pixels[missing] - 0.5).astype(np.intp)
    corners = np.indices((2, 2)).reshape(2, -1).T
    missing = sample(missing, lower[:, None] + corners)
    # A sharp silhouette can fall between all four straddling centres.
    if len(missing):
        neighbours = np.indices((3, 3)).reshape(2, -1).T - 1
        sample(missing, pixels[missing, None].astype(np.intp) + neighbours)
    return visible


def _dots(
    layer: NDArray[np.uint8],
    codes: NDArray[np.intp],
    pixels: NDArray[np.float64],
    vertices: NDArray[Any],
    centres: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    # A marker, like a wire, can cover only pixels showing an incident triangle.
    x, y = centres
    nearest = np.full(len(layer), np.inf)
    for vertex in vertices.T:
        rows = np.flatnonzero(codes[vertex] >= 0)
        u, v = pixels[vertex[rows]].T
        distance = np.hypot(x[rows] - u, y[rows] - v)
        close = (distance < nearest[rows]) & (distance < _POLE_RADIUS + 0.5)
        rows, distance = rows[close], distance[close]
        nearest[rows] = distance
        ink = np.clip(distance - (_POLE_RADIUS - _RING) + 0.5, 0, 1)[:, None]
        layer[rows, :3] = np.rint(_POLE_COLORS[codes[vertex[rows]]] * (1 - ink) + _INK * ink)
        layer[rows, 3] = np.rint(_OPAQUE * np.clip(_POLE_RADIUS + 0.5 - distance, 0, 1))


def _outlines(parts: NDArray[np.int32]) -> NDArray[np.bool_]:
    result = np.zeros(parts.shape, dtype=bool)
    for mask, ids in ((result, parts), (result.T, parts.T)):
        change = ids[1:] != ids[:-1]
        mask[1:] |= change
        mask[:-1] |= change
    return result


def raster(
    plane: PicturePlane, parts: Sequence[Geometry], hit: NDArray[np.int32], *, wireframe: bool, poles: bool
) -> NDArray[np.uint8]:
    """Use the geometry pass's depth-tested part and triangle IDs, including cutouts and culling."""
    output = np.zeros((*hit.shape[:2], 4), dtype=np.uint8)
    outline = _outlines(hit[..., 0]) if wireframe else None
    for index, part in enumerate(parts):
        if is_faceless_curves(part):
            continue
        row, column = np.nonzero(hit[..., 0] == index)
        if not len(row):
            continue
        ids = hit[row, column, 1]
        triangles = packing.triangles(part)
        projected = _project(plane, part.point["position"])
        centres = column + 0.5, row + 0.5
        layer = np.zeros((len(ids), 4), dtype=np.uint8)
        if outline is not None:
            distance = _edge_distance(part, projected, triangles, ids, centres)
            # At a silhouette only the inner half of the stroke can be drawn.
            distance -= 0.5 * outline[row, column]
            _lines(layer, distance)
        if poles:
            codes = _poles(part)
            w = projected[:, 2:]
            pixels = np.divide(projected[:, :2], w, where=w > 0, out=np.full_like(projected[:, :2], -1.0))
            visible = _visible_poles(codes, pixels, triangles, hit, index)
            if (visible >= 0).any():
                _dots(layer, visible, pixels, triangles[ids], centres)
        output[row, column] = layer
    return output
