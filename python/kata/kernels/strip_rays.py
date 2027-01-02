"""Sample the nearest wall, an individual strip or all layers along a ray."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.kernels.stroke.line import Array

type Mesh = tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]


def layers(
    mesh: Mesh, starts: Array, directions: Array, owners: NDArray[Any], limit: float
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    hits = native.ray_hits(*mesh, starts, directions, all_hits=True)
    keep = hits["distance"] <= limit
    rays = hits["ray"][keep]
    pieces = owners[hits["triangle_row"][keep]]
    outer = np.full(len(starts), -1)
    last = np.flatnonzero(np.diff(rays, append=-1))
    outer[rays[last]] = pieces[last]
    return outer, rays, pieces


def depth(
    mesh: Mesh,
    start: Array,
    direction: Array,
    *,
    owners: NDArray[Any] | None = None,
    only: NDArray[Any] | None = None,
) -> tuple[Array, NDArray[Any]]:
    """Return the distance and face of the first matching layer. A miss has infinite depth."""
    hits = native.ray_hits(*mesh, start, np.broadcast_to(direction, start.shape), all_hits=owners is not None)
    rays = hits["ray"]
    tri = hits["triangle_row"]
    dist = hits["distance"]
    if owners is not None:
        keep = owners[tri] == np.asarray(only)[rays]
        first = np.flatnonzero(np.diff(rays[keep], prepend=-1))
        rays, tri, dist = rays[keep][first], tri[keep][first], dist[keep][first]
    distance = np.full(len(start), np.inf)
    face = np.full(len(start), -1)
    distance[rays] = dist
    face[rays] = tri
    return distance, face


def closest(mesh: Mesh, samples: NDArray[Any]) -> dict[str, NDArray[Any]]:
    p, t = mesh
    return native.closest_points({"positions": p, "indices": t}, samples, np.arange(len(t)))
