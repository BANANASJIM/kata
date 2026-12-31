"""Align rows by moving their cameras, leaving each model and its picks in their own coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

from kata.kernels.camera import MM_PER_M, CameraPlane, finite_vector, positive_number

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class RowSettings(TypedDict, total=False):
    """The point at the shared origin, display magnification, and optional cut in this model's space."""

    origin: Sequence[float]
    scale: float
    clip: Mapping[str, Sequence[float]]


_ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Row:
    origin: tuple[float, ...]
    scale: float
    clip: Mapping[str, Any] | None

    @classmethod
    def read(cls, name: str, settings: RowSettings) -> Row:
        label = f"rows[{name!r}]"
        if not isinstance(settings, Mapping):
            message = f"{label} needs a mapping of origin, scale or clip"
            raise TypeError(message)
        if extra := settings.keys() - RowSettings.__annotations__.keys():
            message = f"{label} has unknown fields {sorted(extra)}. Give origin, scale or clip"
            raise ValueError(message)
        return cls(
            tuple(finite_vector(f"{label}.origin", settings.get("origin", _ZERO), len(_ZERO)).tolist()),
            positive_number(f"{label}.scale", settings.get("scale", 1.0)),
            settings.get("clip"),
        )

    def placed(self, points: NDArray[Any]) -> NDArray[Any]:
        """From the model to the common frame used for fitting and locating changes."""
        return points if self.origin == _ZERO and self.scale == 1 else (points - self.origin) * self.scale

    def look(self, given: Mapping[str, Any]) -> Mapping[str, Any]:
        return given if self.clip is None else {**given, "clip": self.clip}

    def view(self, given: Mapping[str, Any], size: tuple[int, int]) -> Mapping[str, Any]:
        if self.clip is not None:
            given = {**given, "look": self.look(given["look"])}
        if self.origin == _ZERO and self.scale == 1:
            return given
        plane = CameraPlane(given["camera"], size)
        # Keep the camera rigid. Its translations and depths are in model metres, so the lens accounts for scale.
        view, lens = plane.view.copy(), plane.projection.copy()
        view[:3, 3] = view[:3, 3] / self.scale - view[:3, :3] @ self.origin
        lens[:, :3] *= self.scale
        camera: dict[str, Any] = {"view": view.tolist(), "projection": lens.tolist(), "aspect": size[0] / size[1]}
        if plane.look_at is not None:
            camera["look_at"] = (np.asarray(plane.look_at) / self.scale + self.origin).tolist()
        return {"camera": camera, "look": given["look"]}


def length(camera: Mapping[str, Any], size: tuple[int, int], pixels: int) -> str:
    """The length of a horizontal scale bar at the target, or at one metre for a direction-only perspective."""
    plane = CameraPlane(camera, size)
    x, y = np.asarray(size) / 2
    depth = 1.0
    if plane.look_at is not None:
        _, depth_at = plane.pixels(plane.look_at)
        depth = float(depth_at)
    a, b = plane.unproject([[x - pixels / 2, y], [x + pixels / 2, y]], depth)
    suffix = "" if plane.parallel else " at target" if plane.look_at is not None else " at 1 m"
    mm = np.format_float_positional(np.linalg.norm(a - b) * MM_PER_M, precision=3, fractional=False, trim="-")
    return f"{mm} mm{suffix}"
