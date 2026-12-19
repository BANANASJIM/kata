"""Changing where points are."""

from typing import Any

import numpy as np

from kata import packing
from kata.algorithm import register
from kata.kernels import native
from kata.value import Data, Geometry


def _rows(geometry: Geometry, ids: Any) -> tuple[Any, Any]:
    """The rows of the points with these stable IDs, and which of the IDs the geometry has."""
    ids = np.asarray(ids, dtype=np.uint64)
    order = np.argsort(geometry.point["id"])
    rows = order[np.searchsorted(geometry.point["id"], ids, sorter=order).clip(max=len(order) - 1)]
    found = geometry.point["id"][rows] == ids
    return rows[found], found


def _missing(ids: Any, found: Any) -> list[int]:
    return [int(point) for point in np.asarray(ids)[~found]]


@register(id="transform")
def transform(geometry: Geometry, *, matrix: Any) -> Geometry:
    """Move every point by a 4 by 4 matrix (row-major, applied to column vectors).

    >>> from kata.value import Data, Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> transform(g, matrix=[[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 5], [0, 0, 0, 1]]).point["position"][1].tolist()
    [2.0, 0.0, 5.0]
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    position = geometry.point["position"] @ matrix[:3, :3].T + matrix[:3, 3]
    return geometry.replace(point={"position": position})


@register(id="offset")
def offset(geometry: Geometry, *, ids: Any, delta: Any, frame: str = "surface") -> tuple[Geometry, dict[str, Any]]:
    """Move chosen points, named by stable ID, each by its own delta in meters.

    In the `surface` frame a delta is [along u, along v, along the normal] of the point's own surface frame, so
    the edit turns with the surface under it; in the `world` frame it is XYZ. IDs the geometry no longer has are
    left out and listed in the report as `missing`.
    """
    rows, found = _rows(geometry, ids)
    delta = np.asarray(delta, dtype=np.float64).reshape(-1, 3)[found]
    if frame == "surface":
        normal = native.vertex_normals(geometry.point["position"], packing.triangles(geometry))[rows].astype(np.float64)
        axis = np.eye(3)[np.abs(normal).argmin(axis=1)]
        u = np.cross(axis, normal)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        delta = delta[:, :1] * u + delta[:, 1:2] * np.cross(normal, u) + delta[:, 2:] * normal
    position = geometry.point["position"].copy()
    position[rows] += delta
    return geometry.replace(point={"position": position}), {"moved": len(rows), "missing": _missing(ids, found)}


@register(id="place")
def place(geometry: Geometry, result: Data) -> tuple[Geometry, dict[str, Any]]:
    """Put points where a result says: `result` holds the stable `id` and the `position` of each point it places.

    IDs the geometry no longer has are left out and listed in the report as `missing`.
    """
    rows, found = _rows(geometry, result.arrays["id"])
    position = geometry.point["position"].copy()
    position[rows] = result.arrays["position"][found]
    return geometry.replace(point={"position": position}), {
        "moved": len(rows),
        "missing": _missing(result.arrays["id"], found),
    }
