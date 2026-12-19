"""Pictures of values: draw geometry from a camera and look, and trace a pixel back to what it shows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.value import Data, Geometry, Image

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_SKIP_POINT_ATTRS = frozenset({"id", "position", "rest", "normal", "uv"})
_DISPLAY_CHANNELS = frozenset({"color", "present"})


@dataclass(frozen=True, eq=False)
class Picture:
    """One drawing: channel images, camera, look, drawn geometry, PNG bytes and renderer report."""

    images: Mapping[str, Image]
    camera: Data
    look: Data
    shown: Mapping[str, Geometry]
    png: bytes
    report: Data = field(default_factory=lambda: Data({"warnings": [], "defaults": [], "losses": []}))

    def save(self, file: str | Path) -> None:
        """Write the displayed image (`present` when configured, else `color`) as a PNG."""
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
            "points": [int(point) for point in geometry.point["id"][geometry.triangles()[triangle]]],
            "position": self.images["position"].pixels[y, x].tolist(),
        }


def _mesh(slot: str, geometry: Geometry, assign: Mapping[str, str]) -> dict[str, Any]:
    mesh: dict[str, Any] = dict(geometry.mesh())
    if "normals" not in mesh and "normal" in geometry.point:
        mesh["normals"] = geometry.point["normal"]
    if "uvs" not in mesh and "uv" in geometry.point:
        mesh["uvs"] = geometry.point["uv"]
    attributes = dict(mesh.get("attributes") or {})
    for name, column in geometry.point.items():
        if (
            name not in _SKIP_POINT_ATTRS
            and name not in attributes
            and column.dtype.kind == "f"
            and column.ndim in (1, 2)
        ):
            attributes[name] = column
    if attributes:
        mesh["attributes"] = attributes
    material = assign.get(slot, geometry.whole.get("material"))
    if material is not None:
        mesh["material"] = material
    if "smooth_grazing" in geometry.whole:
        mesh["smooth_grazing"] = bool(geometry.whole["smooth_grazing"])
    return mesh


def render(
    values: Mapping[str, Any],
    camera: Any = None,
    *,
    look: Data | Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> Picture:
    """Draw the Geometry values from `camera` with `look`.

    `camera` is None (front view framing everything drawn), `[yaw, pitch]` in degrees, a direction vector, or
    camera fields (such as an earlier `picture.camera`). `look` is a `Data` or dict holding any of `only`, `hide`,
    `shader`, `lighting`, `outline`, `shadows`, `msaa`, `present`, `frames`, `base`, `background`, `backend`,
    `materials`, `images` and `assign`. Materials under `material/<name>` (`Data`) and textures under
    `image/<name>` (`Image`) in `values` are collected automatically and can be overridden in `look`.
    """
    camera_data = camera.value if isinstance(camera, Data) else camera
    if look is None:
        look_dict: dict[str, Any] = {}
        look_arrays: dict[str, Any] = {}
    elif isinstance(look, Data):
        look_dict = dict(look.value or {})
        look_arrays = dict(look.arrays)
    else:
        look_dict = dict(look)
        look_arrays = {}

    explicit_materials = look_dict.pop("materials", None) or {}
    explicit_images = look_dict.pop("images", None) or {}
    assign: dict[str, str] = dict(look_dict.pop("assign", None) or {})

    geometries = {slot: value for slot, value in values.items() if isinstance(value, Geometry)}
    materials: dict[str, Any] = {
        slot.removeprefix("material/"): value.value
        for slot, value in values.items()
        if isinstance(value, Data) and slot.startswith("material/")
    }
    look_materials = {
        name: (item.value if isinstance(item, Data) else item) for name, item in explicit_materials.items()
    }
    materials |= look_materials

    images: dict[str, Any] = {
        slot.removeprefix("image/"): value.pixels for slot, value in values.items() if isinstance(value, Image)
    }
    extra_images: dict[str, Any] = dict(look_arrays)
    for name, image in explicit_images.items():
        extra_images[name] = image.pixels if isinstance(image, Image) else image
    images |= extra_images

    meshes = {slot: _mesh(slot, geometry, assign) for slot, geometry in geometries.items()}
    drawn = native.render(
        {"meshes": meshes, "materials": materials, "images": images},
        camera_data,
        look=look_dict or None,
        size=size,
    )
    shown = {slot: geometries[slot] for slot in drawn["parts"]}
    channel_names = (*native.CHANNELS, "id", *(("present",) if "present" in drawn else ()))
    channel_images = {
        name: Image(drawn[name], "srgb" if name in _DISPLAY_CHANNELS else "linear") for name in channel_names
    }
    effective_look = dict(drawn["look"])
    if look_materials:
        effective_look["materials"] = look_materials
    if assign:
        effective_look["assign"] = assign
    return Picture(
        images=channel_images,
        camera=Data(drawn["camera"]),
        look=Data(effective_look, extra_images),
        shown=shown,
        png=drawn["png"],
        report=Data(drawn["report"]),
    )
