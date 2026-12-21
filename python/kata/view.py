"""Pictures of values: draw geometry from a camera and look, and trace a pixel back to what it shows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import events, packing
from kata.core.value import Data, Geometry, Image
from kata.kernels import native

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Protocol

    class _HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...


_MESH_FIELDS = ("positions", "indices", "polygon_sizes", "point_ids", "face_ids", "normals", "uvs")
_DISPLAY_CHANNELS = frozenset({"color", "present"})


@dataclass(frozen=True, eq=False)
class Picture:
    """One drawing: channel images, camera, look, drawn geometry, PNG bytes and renderer report."""

    images: Mapping[str, Image]
    camera: Data
    look: Data
    shown: Mapping[str, Geometry]
    png: bytes
    report: Data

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
        face = packing.triangle_faces(geometry)[triangle]
        return {
            "slot": slot,
            "face": int(geometry.face["id"][face]),
            "points": [int(point) for point in geometry.point["id"][packing.triangles(geometry)[triangle]]],
            "position": self.images["position"].pixels[y, x].tolist(),
        }


def _mesh(slot: str, geometry: Geometry, assign: Mapping[str, str]) -> dict[str, Any]:
    packed = packing.from_geometry(geometry)
    mesh: dict[str, Any] = {key: packed[key] for key in _MESH_FIELDS if key in packed}
    attributes = {
        name: spec["values"]
        for name, spec in packed["attributes"].items()
        if name != "rest"
        and spec["level"] in ("point", "corner")
        and spec["values"].dtype.kind == "f"
        and spec["values"].ndim in (1, 2)
    }
    if attributes:
        mesh["attributes"] = attributes
    if slot in assign:
        mesh["materials"] = [assign[slot]]
        mesh["triangle_materials"] = [0] * len(mesh["indices"])
    elif "material" in geometry.face:
        mesh["materials"] = geometry.whole["materials"]
        mesh["triangle_materials"] = geometry.face["material"][packing.triangle_faces(geometry)].tolist()
    if "smooth_grazing" in geometry.whole:
        mesh["smooth_grazing"] = bool(geometry.whole["smooth_grazing"])
    return mesh


def _image_entry(image: Any) -> tuple[Any, str]:
    if isinstance(image, Image):
        return (image.pixels, image.colorspace)
    pixels = np.asarray(image)
    return (pixels, "linear" if pixels.dtype.kind == "f" else "srgb")


def _resolve_values(values: Mapping[str, Any] | _HasValues) -> Mapping[str, Any]:
    if isinstance(values, Mapping):
        return values
    resolved = getattr(values, "values", None)
    if isinstance(resolved, Mapping):
        return resolved
    message = f"render expects a value mapping or Character, got {type(values).__name__}"
    raise TypeError(message)


def render(
    values: Mapping[str, Any] | _HasValues,
    camera: Any = None,
    *,
    look: Data | Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> Picture:
    """Draw the Geometry values from `camera` with `look`.

    `values` may be a mapping of slot paths to values or a `Character`. `camera` is None (front view framing
    everything drawn), `[yaw, pitch]` in degrees, a direction vector, or camera fields (such as an earlier
    `picture.camera`). `look` is a `Data` or dict holding any of `only`, `hide`, `shader`, `lighting`, `outline`,
    `shadows`, `msaa`, `present`, `frames`, `base`, `background`, `backend`, `materials`, `images` and `assign`.
    Built-in `look["shader"]` names: `"hybrid"` (default), `"clay"`, `"flat"`, `"toon"`, `"zebra"` (reflection-stripe
    continuity diagnostic), hybrid variants `"cel"`, `"pbr"`, `"mtoon"`, and `"debug.<channel>"` (`color`, `shadow`,
    `specular`, `matcap`, `rim`, `diffuse`, `outline`, `cast`, `subsurface`, `fuzz`, `ramp`, `coat`, `emitted`,
    `anisotropy`). Built-in `look["lighting"]` presets: `"studio"` (default) and `"character"`.
    Materials under `material/<name>` (`Data`) and textures under `image/<name>` (`Image`) in `values` are
    collected automatically and can be overridden in `look`.
    """
    values = _resolve_values(values)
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
    missing = sorted(assign.keys() - geometries.keys())
    if missing:
        known = ", ".join(sorted(geometries))
        message = f"look.assign names unknown geometry slot(s): {', '.join(missing)}; geometry slots: {known}"
        raise ValueError(message)

    materials: dict[str, Any] = {
        slot: value.value for slot, value in values.items() if isinstance(value, Data) and slot.startswith("material/")
    }
    look_materials = {
        name: (item.value if isinstance(item, Data) else item) for name, item in explicit_materials.items()
    }
    materials |= look_materials

    images: dict[str, tuple[Any, str]] = {
        slot: (value.pixels, value.colorspace)
        for slot, value in values.items()
        if isinstance(value, Image) and slot.startswith("image/")
    }
    extra_images: dict[str, tuple[Any, str]] = {}
    for key, pixels in look_arrays.items():
        colorspace, name = key.split(":", 1)
        extra_images[name] = (pixels, colorspace)
    for name, image in explicit_images.items():
        extra_images[name] = _image_entry(image)
    images |= extra_images

    meshes = {
        slot: _mesh(slot, geometry, assign) for slot, geometry in geometries.items() if len(geometry.face["size"])
    }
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
    look_image_arrays = {f"{colorspace}:{name}": pixels for name, (pixels, colorspace) in extra_images.items()}
    picture = Picture(
        images=channel_images,
        camera=Data(drawn["camera"]),
        look=Data(effective_look, look_image_arrays),
        shown=shown,
        png=drawn["png"],
        report=Data(drawn["report"]),
    )
    if events.has_listeners():
        events.emit("view.rendered", {"camera": drawn["camera"], "size": size, "png": picture.png, "values": values})
    return picture
