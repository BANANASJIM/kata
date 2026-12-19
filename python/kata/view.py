"""Pictures of values: draw geometry from a camera and trace a pixel back to what it shows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata import packing
from kata.kernels import native
from kata.value import Data, Geometry, Image

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@dataclass(frozen=True, eq=False)
class Picture:
    """One drawing: images by channel name, the camera that drew them, and the geometry each pixel shows."""

    images: Mapping[str, Image]
    camera: Data
    shown: Mapping[str, Geometry]
    png: bytes

    def save(self, file: str | Path) -> None:
        """Write the color image as a PNG."""
        with open(file, "wb") as out:  # noqa: PTH123
            out.write(self.png)

    def pick(self, x: int, y: int) -> dict[str, Any] | None:
        """What the pixel shows: its slot, the stable IDs of the face and its points, and the position.

        None where the pixel shows no geometry.
        """
        row, triangle = self.images["id"].pixels[y, x]
        if row < 0:
            return None
        slot = list(self.shown)[row]
        geometry = self.shown[slot]
        face = np.repeat(np.arange(len(geometry.face["size"])), geometry.face["size"] - 2)[triangle]
        return {
            "slot": slot,
            "face": int(geometry.face["id"][face]),
            "points": [int(point) for point in geometry.point["id"][packing.triangles(geometry)[triangle]]],
            "position": self.images["position"].pixels[y, x].tolist(),
        }


def render(values: Mapping[str, Any], camera: Any = None, *, size: tuple[int, int] | None = None) -> Picture:
    """Draw every Geometry among the values; other values are left out.

    `camera` is [yaw, pitch] in degrees, framing everything drawn ([0, 0] is the front), or the `camera.value` of
    an earlier picture to look again from the same place.
    """
    shown = {slot: value for slot, value in values.items() if isinstance(value, Geometry)}
    drawn = native.render({slot: packing.from_geometry(geometry) for slot, geometry in shown.items()}, camera, size)
    images = {name: Image(drawn[name], "srgb" if name == "color" else "linear") for name in (*native.CHANNELS, "id")}
    return Picture(images, Data(drawn["camera"]), shown, drawn["png"])
