"""The millimetres a picture is read in, and the way from them to pixels and rays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from kata.core import packing
from kata.kernels import native
from kata.kernels.camera import MM_PER_M, CameraPlane
from kata.view import clip

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Geometry

PicturePlane = CameraPlane


def first_hits(
    geometry: Geometry,
    start: NDArray[np.float64],
    ray: NDArray[np.float64],
    *,
    drawn: Literal["front", "back"] | None,
    equation: NDArray[np.float32] | None,
) -> NDArray[np.float64]:
    """How far along each ray it meets the geometry, infinity where it does not.

    `drawn` counts only the faces that turn their front or their back to where the rays start.
    """
    points, triangles = geometry.point["position"], packing.triangles(geometry)
    hits = native.ray_hits(points, triangles, start, ray, all_hits=drawn is not None or equation is not None)
    against = (hits["normal"] * ray[hits["ray"]]).sum(axis=1) < 0
    kept = np.ones(len(against), dtype=bool) if drawn is None else against == (drawn == "front")
    if equation is not None:
        # Match the rasterizer even on a triangle exactly in the plane.
        corners = triangles[hits["triangle_row"]]
        distances = clip.distances(points[corners], equation)
        kept &= (distances * hits["barycentric"]).sum(axis=1) >= 0
    nearest = np.full(len(start), np.inf)
    np.minimum.at(nearest, hits["ray"][kept], hits["distance"][kept])
    return nearest


__all__ = ["MM_PER_M", "PicturePlane", "first_hits"]
