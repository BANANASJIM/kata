"""How wide a line of a mesh is, and how far other points are from it along the surface."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata.core import packing
from kata.core.value import Geometry
from kata.kernels import native
from kata.kernels.cage import split_components


def width(places: NDArray[Any]) -> float:
    """How wide a line is: twice the distance of its points from their middle."""
    at = np.asarray(places, dtype=np.float64)
    return 2 * float(np.linalg.norm(at - at.mean(axis=0), axis=1).mean())


def distance_along(geometry: Geometry, rows: NDArray[np.intp]) -> NDArray[np.float64]:
    """How far each point is from some along the surface, and endless on pieces of the mesh that have none of them.

    Heat finds the way along the surface, and far too short a one on a mesh that a pose has squashed. It is never
    shorter than the straight line.
    """
    far = np.zeros(len(geometry.point["id"]), dtype=bool)
    seeds = list(rows)
    for piece, _ in split_components(len(far), packing.triangles(geometry)):
        if not np.isin(piece, rows).any():
            far[piece] = True
            seeds.append(piece[0])
    places = geometry.point["position"].astype(np.float64)
    found = native.heat_distance(packing.surface(geometry), places[seeds])
    straight = np.full(len(far), np.inf)
    for place in places[rows]:
        straight = np.minimum(straight, np.linalg.norm(places - place, axis=1))
    return np.where(far, np.inf, np.maximum(found, straight))
