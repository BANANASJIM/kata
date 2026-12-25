"""The millimetres a picture is read in, and the way from them to pixels and rays."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core import packing
from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

    from kata.core.value import Geometry

MM_PER_M = 1000.0
# The cells of the grid have at least this many pixels, and one of these sizes times a power of ten.
_GRID_PX = 40
_GRID_STEPS = (1, 2, 5, 10)
_AXES = "xyz"
_AXIS_EPS = 5e-4


class PicturePlane:
    """The plane through `look_at` that faces the camera.

    A place on it is read in millimetres right and up from the world origin. With parallel rays every point of the
    scene under a pixel has the same reading, so that from the front it is the x and y of the point.
    """

    def __init__(self, camera: Mapping[str, Any], size: tuple[int, int]) -> None:
        self.size = size
        self.view = np.asarray(camera["view"], dtype=np.float64)
        self.projection = np.asarray(camera["projection"], dtype=np.float64)
        self.matrix = self.projection @ self.view
        self.parallel = bool(self.projection[3, 2] == 0)
        self.right, self.up, backward = self.view[:3, :3]
        self.forward = -backward
        self.look_at = camera["look_at"]

    def pixels(self, points: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Pixel positions of world points from the top left, and their depth along the view as `Picture` has it."""
        points = np.asarray(points, dtype=np.float64)
        clip = points @ self.matrix[:, :3].T + self.matrix[:, 3]
        seen = clip[..., :2] / clip[..., 3:]
        depth = -(points @ self.view[2, :3] + self.view[2, 3])
        return (seen * [0.5, -0.5] + 0.5) * self.size, depth

    @cached_property
    def origin(self) -> NDArray[np.float64]:
        """The point of the plane that is 0 right and 0 up."""
        if self.look_at is None:
            message = "millimetres are read in the plane through look_at, and this camera has none; add look_at to it"
            raise ValueError(message)
        nearest: NDArray[np.float64] = self.forward * (np.asarray(self.look_at) @ self.forward)
        return nearest

    def places(self, mm: NDArray[np.float64]) -> NDArray[np.float64]:
        """World points of the plane at `(right, up)` millimetres."""
        places: NDArray[np.float64] = self.origin + mm / MM_PER_M @ np.stack((self.right, self.up))
        return places

    def nearest(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """The points of the near plane that cover these in the picture."""
        clip = np.c_[points, np.ones(len(points))] @ self.matrix.T
        near = np.c_[clip[:, :2] / clip[:, 3:], np.zeros(len(points)), np.ones(len(points))]
        near = near @ np.linalg.inv(self.matrix).T
        places: NDArray[np.float64] = near[:, :3] / near[:, 3:]
        return places

    def rays(self, mm: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """A point and the unit direction away from the viewer of the ray through each place of the plane."""
        places = self.places(mm)
        start = self.nearest(places)
        ray = places - start
        ray *= np.where((ray @ self.forward)[:, None] < 0, -1, 1) / np.linalg.norm(ray, axis=1, keepdims=True)
        return start, ray

    def pixel_m(self, depth: NDArray[np.float64]) -> NDArray[np.float64]:
        """The side of a pixel at these depths, in metres."""
        spread = abs(np.linalg.det(self.projection[:2, :2])) * self.size[0] * self.size[1]
        return (1 if self.parallel else depth) * np.full(len(depth), 2 / np.sqrt(spread))

    @cached_property
    def to_pixels(self) -> NDArray[np.float64]:
        """The rows `right`, `up` and `1` that turn millimetres into pixel positions."""
        corners = self.pixels(self.places(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])))[0]
        return np.stack((corners[1] - corners[0], corners[2] - corners[0], corners[0]))

    @cached_property
    def pixel_mm(self) -> float:
        """The side of a pixel in the plane, in millimetres; the longer one where they differ."""
        return 1 / float(np.linalg.norm(self.to_pixels[:2], axis=1).min())

    @cached_property
    def grid_mm(self) -> float:
        """The side of a cell of the grid."""
        least = _GRID_PX * self.pixel_mm
        tens = 10.0 ** np.floor(np.log10(least))
        return float(next(tens * step for step in _GRID_STEPS if tens * step >= least))

    def axis(self, direction: NDArray[np.float64]) -> str:
        """A direction in terms of the world axes, such as `x`, `-z` or `0.71x-0.71z`."""
        named = [(value, axis) for value, axis in zip(direction, _AXES, strict=True) if abs(value) > _AXIS_EPS]
        if len(named) == 1:
            return ("-" if named[0][0] < 0 else "") + named[0][1]
        return "".join(f"{value:+.2f}{axis}" for value, axis in named).removeprefix("+")


def first_hits(
    geometry: Geometry, start: NDArray[np.float64], ray: NDArray[np.float64], *, drawn: Literal["front", "back"] | None
) -> NDArray[np.float64]:
    """How far along each ray it meets the geometry, infinity where it does not.

    `drawn` counts only the faces that turn their front or their back to where the rays start.
    """
    hits = native.ray_hits(
        geometry.point["position"], packing.triangles(geometry), start, ray, all_hits=drawn is not None
    )
    against = (hits["normal"] * ray[hits["ray"]]).sum(axis=1) < 0
    kept = np.ones(len(against), dtype=bool) if drawn is None else against == (drawn == "front")
    nearest = np.full(len(start), np.inf)
    np.minimum.at(nearest, hits["ray"][kept], hits["distance"][kept])
    return nearest
