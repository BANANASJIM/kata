"""Pictures of values: draw geometry from a camera and look, and trace a pixel back to what it shows."""

from __future__ import annotations

import colorsys
import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import events, packing
from kata.core.value import Data, Geometry, Image
from kata.kernels import native

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Protocol

    from numpy.typing import NDArray

    class _HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...


_MESH_FIELDS = ("positions", "indices", "polygon_sizes", "point_ids", "face_ids", "normals", "uvs")
_DISPLAY_CHANNELS = frozenset({"color", "present"})
_NEUTRAL_GRAY_RGBA = np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)
_NONFINITE_RGBA = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
_UNASSIGNED_RGBA = np.array([0.18, 0.18, 0.18, 1.0], dtype=np.float32)
_BOOL_FALSE_RGBA = np.array([0.15, 0.17, 0.22, 1.0], dtype=np.float32)
_BOOL_TRUE_RGBA = np.array([0.95, 0.65, 0.08, 1.0], dtype=np.float32)
_GOLDEN_RATIO = 0.6180339887498949
_SCALAR_2D_NDIM = 2
_SRGB_LINEAR_THRESHOLD = 0.04045
_U32_MASK = 0xFFFFFFFF
_TOPOLOGY_COLUMNS = frozenset({("corner", "point"), ("edge", "point")})

# 9-stop Viridis colormap in sRGB, decoded to linear RGB for the linear renderer.
_VIRIDIS_SRGB = np.array(
    [
        [0.267004, 0.004874, 0.329415],
        [0.282327, 0.140926, 0.457517],
        [0.253935, 0.265254, 0.529983],
        [0.206756, 0.371758, 0.553117],
        [0.163625, 0.471133, 0.558148],
        [0.127568, 0.566949, 0.550556],
        [0.196571, 0.660163, 0.498115],
        [0.477504, 0.752499, 0.340666],
        [0.993248, 0.906157, 0.143936],
    ],
    dtype=np.float64,
)

# 16 high-contrast categorical sRGB swatches for integer ID visualization.
_CATEGORICAL_SRGB = np.array(
    [
        [0.122, 0.467, 0.706],
        [1.000, 0.498, 0.055],
        [0.173, 0.627, 0.173],
        [0.839, 0.153, 0.157],
        [0.580, 0.404, 0.741],
        [0.549, 0.337, 0.294],
        [0.890, 0.467, 0.761],
        [0.737, 0.741, 0.133],
        [0.090, 0.745, 0.812],
        [0.682, 0.780, 0.910],
        [1.000, 0.733, 0.471],
        [0.596, 0.875, 0.541],
        [1.000, 0.596, 0.588],
        [0.773, 0.690, 0.835],
        [0.969, 0.714, 0.824],
        [0.859, 0.859, 0.553],
    ],
    dtype=np.float64,
)


def _srgb_to_linear(rgb: NDArray[np.float64]) -> NDArray[np.float32]:
    clamped = np.clip(rgb, 0.0, 1.0)
    linear = np.where(clamped <= _SRGB_LINEAR_THRESHOLD, clamped / 12.92, ((clamped + 0.055) / 1.055) ** 2.4)
    return np.asarray(linear, dtype=np.float32)


_VIRIDIS_LINEAR = _srgb_to_linear(_VIRIDIS_SRGB)
_CATEGORICAL_LINEAR = _srgb_to_linear(_CATEGORICAL_SRGB)


def _is_faceless_curves(geometry: Geometry) -> bool:
    return (
        len(geometry.face.get("size", ())) == 0
        and "point" in geometry.edge
        and len(geometry.edge["point"]) > 0
        and "position" in geometry.point
        and len(geometry.point["position"]) > 0
    )


def _is_renderable_mesh(geometry: Geometry) -> bool:
    return (
        len(geometry.face.get("size", ())) > 0 and "position" in geometry.point and len(geometry.point["position"]) > 0
    )


def _matches_part_pattern(pattern: str, text: str) -> bool:
    prefixes = [text[:i] for i, ch in enumerate(text) if ch in (".", "/")]
    prefixes.append(text)
    return any(fnmatch.fnmatchcase(prefix, pattern) for prefix in prefixes)


def _pattern_list(raw: Any) -> list[str] | None:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None
    if not all(isinstance(item, str) for item in raw):
        return None
    return list(raw)


def _filter_hidden_empty(
    look_dict: Mapping[str, Any],
    meshes: Mapping[str, Any],
    skipped_empty: Sequence[str],
) -> dict[str, Any]:
    native_look = dict(look_dict)
    raw_hide = _pattern_list(native_look.get("hide"))
    if raw_hide is None or not skipped_empty:
        return native_look
    filtered_hide = [
        pat
        for pat in raw_hide
        if any(_matches_part_pattern(pat, slot) for slot in meshes)
        or not any(_matches_part_pattern(pat, slot) for slot in skipped_empty)
    ]
    if filtered_hide:
        native_look["hide"] = filtered_hide
    else:
        native_look.pop("hide", None)
    return native_look


def _is_slot_excluded(slot: str, look_dict: Mapping[str, Any]) -> bool:
    hide = _pattern_list(look_dict.get("hide")) or []
    if any(_matches_part_pattern(pat, slot) for pat in hide):
        return True
    raw_only = look_dict.get("only")
    if raw_only is None:
        return False
    only = _pattern_list(raw_only)
    if only is None:
        return False
    return not any(_matches_part_pattern(pat, slot) for pat in only)


def _visible_slots(slots: list[str], look_dict: Mapping[str, Any]) -> list[str] | None:
    hide = _pattern_list(look_dict.get("hide"))
    raw_only = look_dict.get("only")
    only = None if raw_only is None else _pattern_list(raw_only)
    if hide is None or (raw_only is not None and only is None):
        return None
    # Defer unknown patterns to native.render so kata-view reports its canonical pattern error.
    patterns = [*hide, *(only or ())]
    if any(not any(_matches_part_pattern(pat, slot) for slot in slots) for pat in patterns):
        return None
    visible: list[str] = []
    for slot in slots:
        if any(_matches_part_pattern(pat, slot) for pat in hide):
            continue
        if only is not None and not any(_matches_part_pattern(pat, slot) for pat in only):
            continue
        visible.append(slot)
    return visible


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
        """What the pixel shows: slot, face stable ID (None for faceless curves), point stable IDs, position and depth.

        None where the pixel shows no geometry.
        """
        row, prim = self.images["id"].pixels[y, x]
        if row < 0:
            return None
        slot = list(self.shown)[row]
        geometry = self.shown[slot]
        position = self.images["position"].pixels[y, x].tolist()
        depth = float(self.images["depth"].pixels[y, x])
        if _is_faceless_curves(geometry):
            u, v = geometry.edge["point"][prim]
            return {
                "slot": slot,
                "face": None,
                "points": [int(geometry.point["id"][u]), int(geometry.point["id"][v])],
                "position": position,
                "depth": depth,
            }
        face = packing.triangle_faces(geometry)[prim]
        return {
            "slot": slot,
            "face": int(geometry.face["id"][face]),
            "points": [int(point) for point in geometry.point["id"][packing.triangles(geometry)[prim]]],
            "position": position,
            "depth": depth,
        }


def _curve_mesh(slot: str, geometry: Geometry, assign: Mapping[str, str]) -> dict[str, Any]:
    positions = np.asarray(geometry.point["position"], dtype=np.float32)
    edges = np.asarray(geometry.edge["point"], dtype=np.uint32).reshape(-1, 2)
    mesh: dict[str, Any] = {
        "positions": positions,
        "indices": np.empty((0, 3), dtype=np.uint32),
        "edges": edges,
    }
    if "id" in geometry.point:
        mesh["point_ids"] = np.asarray(geometry.point["id"], dtype=np.uint64)
    curve_attrs = {
        name: np.asarray(arr).astype(np.float32, copy=False)
        for name, arr in geometry.point.items()
        if name not in ("id", "position", "rest")
        and np.asarray(arr).dtype.kind == "f"
        and np.asarray(arr).ndim in (1, 2)
    }
    if curve_attrs:
        mesh["attributes"] = curve_attrs
    if slot in assign:
        mesh["materials"] = [assign[slot]]
    elif mats := tuple(geometry.whole.get("materials", ())):
        mesh["materials"] = [mats[0]]
    return mesh


def _mesh(slot: str, geometry: Geometry, assign: Mapping[str, str]) -> dict[str, Any]:
    if _is_faceless_curves(geometry):
        return _curve_mesh(slot, geometry, assign)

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


def _lookup_scalar_attribute(
    slot: str,
    geometry: Geometry,
    attr_name: str,
) -> tuple[str, NDArray[Any]] | None:
    tables: tuple[tuple[str, Mapping[str, Any]], ...] = (
        (("point", geometry.point), ("edge", geometry.edge))
        if _is_faceless_curves(geometry)
        else (("point", geometry.point), ("face", geometry.face), ("corner", geometry.corner))
    )
    for level, table in tables:
        if (level, attr_name) in _TOPOLOGY_COLUMNS or attr_name not in table:
            continue
        arr = np.asarray(table[attr_name])
        if arr.ndim == _SCALAR_2D_NDIM and arr.shape[1] == 1:
            arr = arr.reshape(-1)
        if arr.ndim != 1:
            message = (
                f"attribute {attr_name!r} on {slot!r} ({level}) has shape {arr.shape}; "
                "'attribute' look requires a 1D scalar float, int, or bool column"
            )
            raise ValueError(message)
        if arr.dtype.kind not in ("f", "i", "u", "b"):
            message = (
                f"attribute {attr_name!r} on {slot!r} ({level}) has unsupported dtype {arr.dtype}; "
                "expected float, integer, or bool"
            )
            raise ValueError(message)
        return level, arr
    return None


def _available_scalar_attributes(geometries: Mapping[str, Geometry], slots: list[str]) -> list[str]:
    names: set[str] = set()
    for slot in slots:
        geometry = geometries[slot]
        tables: tuple[tuple[str, Mapping[str, Any]], ...] = (
            (("point", geometry.point), ("edge", geometry.edge))
            if _is_faceless_curves(geometry)
            else (("point", geometry.point), ("face", geometry.face), ("corner", geometry.corner))
        )
        for level, table in tables:
            for col, raw in table.items():
                if (level, col) in _TOPOLOGY_COLUMNS:
                    continue
                arr = np.asarray(raw)
                is_scalar = arr.ndim == 1 or (arr.ndim == _SCALAR_2D_NDIM and arr.shape[1] == 1)
                if is_scalar and arr.dtype.kind in ("f", "i", "u", "b"):
                    names.add(col)
    return sorted(names)


def _viridis_rgba(values: NDArray[np.float64], vmin: float, vmax: float) -> NDArray[np.float32]:
    n = len(values)
    out = np.empty((n, 4), dtype=np.float32)
    out[:, 3] = 1.0
    finite = np.isfinite(values)
    if bool((~finite).any()):
        out[~finite] = _NONFINITE_RGBA
    if not bool(finite.any()):
        return out
    fin = values[finite]
    if vmax > vmin:
        t = np.clip((fin - vmin) / (vmax - vmin), 0.0, 1.0)
    elif 0.0 <= vmin <= 1.0:
        t = np.full(len(fin), vmin, dtype=np.float64)
    else:
        t = np.full(len(fin), 0.5, dtype=np.float64)
    scaled = t * (len(_VIRIDIS_LINEAR) - 1)
    idx0 = np.floor(scaled).astype(np.intp)
    idx1 = np.minimum(idx0 + 1, len(_VIRIDIS_LINEAR) - 1)
    frac = (scaled - idx0)[:, None].astype(np.float32)
    out[finite, :3] = _VIRIDIS_LINEAR[idx0] * (1.0 - frac) + _VIRIDIS_LINEAR[idx1] * frac
    return out


def _categorical_color(code: int) -> NDArray[np.float32]:
    if code < 0:
        return _UNASSIGNED_RGBA
    if code < len(_CATEGORICAL_LINEAR):
        rgb = _CATEGORICAL_LINEAR[code]
        return np.array([rgb[0], rgb[1], rgb[2], 1.0], dtype=np.float32)
    # Fold 64-bit IDs into 32 bits before float multiplication so high-bit uint64 IDs retain full hue precision.
    folded = (code & _U32_MASK) ^ ((code >> 32) & _U32_MASK)
    hue = (folded * _GOLDEN_RATIO) % 1.0
    sat = 0.78 if (code % 2 == 0) else 0.58
    val = 0.90 if ((code // 2) % 2 == 0) else 0.72
    srgb = np.array(colorsys.hsv_to_rgb(hue, sat, val), dtype=np.float64)
    lin = _srgb_to_linear(srgb)
    return np.array([lin[0], lin[1], lin[2], 1.0], dtype=np.float32)


def _discrete_rgba(values: NDArray[Any]) -> NDArray[np.float32]:
    if values.dtype.kind == "b":
        out = np.empty((len(values), 4), dtype=np.float32)
        mask = np.asarray(values, dtype=bool)
        out[mask] = _BOOL_TRUE_RGBA
        out[~mask] = _BOOL_FALSE_RGBA
        return out
    typed = np.asarray(values, dtype=np.uint64 if values.dtype.kind == "u" else np.int64)
    unique, inv = np.unique(typed, return_inverse=True)
    palette = np.stack([_categorical_color(int(code)) for code in unique], axis=0)
    return np.asarray(palette[inv], dtype=np.float32)


def _map_attribute_rgba(arr: NDArray[Any], bounds: tuple[float, float] | None) -> NDArray[np.float32]:
    if bounds is not None:
        return _viridis_rgba(arr.astype(np.float64), bounds[0], bounds[1])
    return _discrete_rgba(arr)


def _assign_slot_attribute_color(
    attr_name: str,
    geometry: Geometry,
    mesh: dict[str, Any],
    hit: tuple[str, NDArray[Any]],
    bounds: tuple[float, float] | None,
) -> None:
    level, arr = hit
    rgba = _map_attribute_rgba(arr, bounds)
    if _is_faceless_curves(geometry):
        if level == "edge":
            mesh["edge_colors"] = rgba
        else:
            mesh.setdefault("attributes", {})["color"] = rgba
        return
    if level == "face":
        mesh["triangle_colors"] = rgba[packing.triangle_faces(geometry)]
        return
    if level == "point":
        packed_ids = mesh.get("point_ids")
        orig_ids = geometry.point.get("id")
        if packed_ids is not None and orig_ids is not None and not np.array_equal(packed_ids, orig_ids):
            rgba = rgba[packing.id_rows(orig_ids, packed_ids)]
        mesh.setdefault("attributes", {})["color"] = rgba
        return
    packed = packing.from_geometry(geometry)
    mesh.setdefault("attributes", {})["color"] = _map_attribute_rgba(
        packing.column(packed, "corner", attr_name)["values"], bounds
    )


def _apply_attribute_colors(
    attr_name: str,
    geometries: Mapping[str, Geometry],
    meshes: dict[str, dict[str, Any]],
    visible: list[str],
) -> tuple[list[str], list[str]]:
    found = {
        slot: hit
        for slot in visible
        if (hit := _lookup_scalar_attribute(slot, geometries[slot], attr_name)) is not None
    }
    if not found:
        avail = _available_scalar_attributes(geometries, visible)
        avail_text = ", ".join(avail) if avail else "(none)"
        message = f"attribute {attr_name!r} not found on any visible geometry; available scalar columns: {avail_text}"
        raise ValueError(message)

    is_continuous = any(arr.dtype.kind == "f" for _, arr in found.values())
    warnings: list[str] = []
    defaults: list[str] = []
    bounds: tuple[float, float] | None = None
    if is_continuous:
        chunks = [
            fin
            for _, arr in found.values()
            if len(arr) > 0 and len(fin := arr.astype(np.float64)[np.isfinite(arr.astype(np.float64))]) > 0
        ]
        vmin = float(min(c.min() for c in chunks)) if chunks else 0.0
        vmax = float(max(c.max() for c in chunks)) if chunks else 1.0
        bounds = (vmin, vmax)
        defaults.append(f"attribute {attr_name!r}: continuous range [{vmin:.6g}, {vmax:.6g}] (viridis)")
    else:
        unique_all = {int(code) for _, arr in found.values() for code in np.unique(arr)}
        defaults.append(f"attribute {attr_name!r}: categorical palette ({len(unique_all)} unique value(s))")

    for slot, mesh in meshes.items():
        if slot not in found:
            if slot in visible:
                warnings.append(f"attribute {attr_name!r} not found on slot {slot!r}; drawn in neutral gray")
            mesh.setdefault("attributes", {})["color"] = np.broadcast_to(
                _NEUTRAL_GRAY_RGBA, (len(mesh["positions"]), 4)
            ).copy()
            continue
        _assign_slot_attribute_color(attr_name, geometries[slot], mesh, found[slot], bounds)
    return warnings, defaults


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


@dataclass(frozen=True, slots=True)
class _ParsedLook:
    look_dict: dict[str, Any]
    look_materials: dict[str, Any]
    extra_images: dict[str, tuple[Any, str]]
    assign: dict[str, str]
    attribute: str | None


def _parse_look(look: Data | Mapping[str, Any] | None) -> _ParsedLook:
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
    attribute = look_dict.pop("attribute", None)
    shader = look_dict.get("shader")
    if shader == "attribute":
        if not isinstance(attribute, str) or not attribute.strip():
            message = (
                "look['shader'] == 'attribute' requires look['attribute'] naming a scalar point, face, corner, or "
                "edge column"
            )
            raise ValueError(message)
    elif attribute is not None:
        message = "look['attribute'] requires look['shader'] == 'attribute'"
        raise ValueError(message)

    look_materials = {
        name: (item.value if isinstance(item, Data) else item) for name, item in explicit_materials.items()
    }
    extra_images: dict[str, tuple[Any, str]] = {}
    for key, pixels in look_arrays.items():
        colorspace, name = key.split(":", 1)
        extra_images[name] = (pixels, colorspace)
    for name, image in explicit_images.items():
        extra_images[name] = _image_entry(image)
    return _ParsedLook(look_dict, look_materials, extra_images, assign, attribute)


def _build_picture(
    drawn: Mapping[str, Any],
    geometries: Mapping[str, Geometry],
    parsed: _ParsedLook,
    extra_warnings: list[str],
    extra_defaults: list[str],
) -> Picture:
    shown = {slot: geometries[slot] for slot in drawn["parts"]}
    channel_names = (*native.CHANNELS, "id", *(("present",) if "present" in drawn else ()))
    channel_images = {
        name: Image(drawn[name], "srgb" if name in _DISPLAY_CHANNELS else "linear") for name in channel_names
    }
    effective_look = dict(drawn["look"])
    if parsed.look_materials:
        effective_look["materials"] = parsed.look_materials
    if parsed.assign:
        effective_look["assign"] = parsed.assign
    if parsed.attribute is not None:
        effective_look["attribute"] = parsed.attribute
    look_image_arrays = {f"{colorspace}:{name}": pixels for name, (pixels, colorspace) in parsed.extra_images.items()}
    report = dict(drawn["report"])
    if extra_warnings:
        report["warnings"] = [*report.get("warnings", ()), *extra_warnings]
    if extra_defaults:
        report["defaults"] = [*report.get("defaults", ()), *extra_defaults]
    return Picture(
        images=channel_images,
        camera=Data(drawn["camera"]),
        look=Data(effective_look, look_image_arrays),
        shown=shown,
        png=drawn["png"],
        report=Data(report),
    )


def render(
    values: Mapping[str, Any] | _HasValues,
    camera: Any = None,
    *,
    look: Data | Mapping[str, Any] | None = None,
    size: tuple[int, int] | None = None,
) -> Picture:
    """Draw the Geometry values from `camera` with `look`.

    `values` may be a mapping of slot paths to values or a `Character`. Both polygon meshes and faceless
    edge-curve `Geometry` values (`edge["point"]` non-empty, no faces) are rendered; faceless edge curves expand
    into camera-facing ribbons using `point["curve_width"]` (falling back to a default width recorded in
    `report.defaults`). `camera` is None (front view framing everything drawn), `[yaw, pitch]` in degrees, a
    direction vector, or camera fields (such as an earlier `picture.camera`). `look` is a `Data` or dict holding
    any of `only`, `hide`, `shader`, `attribute`, `lighting`, `outline`, `shadows`, `msaa`, `present`, `frames`,
    `base`, `background`, `backend`, `materials`, `images` and `assign`.
    Built-in `look["shader"]` names: `"hybrid"` (default), `"clay"`, `"flat"`, `"toon"`, `"zebra"` (reflection-stripe
    continuity diagnostic), `"attribute"` (generic scalar `point`/`face`/`corner`/`edge` column visualization via
    `look["attribute"]` with Viridis colormap for floats and categorical palette for ints/bools), hybrid variants
    `"cel"`, `"pbr"`, `"mtoon"`, and `"debug.<channel>"` (`color`, `shadow`, `specular`, `matcap`, `rim`, `diffuse`,
    `outline`, `cast`, `subsurface`, `fuzz`, `ramp`, `coat`, `emitted`, `anisotropy`). Built-in `look["lighting"]`
    presets: `"studio"` (default) and `"character"`.
    Materials under `material/<name>` (`Data`) and textures under `image/<name>` (`Image`) in `values` are
    collected automatically and can be overridden in `look`.
    """
    values = _resolve_values(values)
    camera_data = camera.value if isinstance(camera, Data) else camera
    parsed = _parse_look(look)

    geometries = {slot: value for slot, value in values.items() if isinstance(value, Geometry)}
    missing = sorted(parsed.assign.keys() - geometries.keys())
    if missing:
        known = ", ".join(sorted(geometries))
        message = f"look.assign names unknown geometry slot(s): {', '.join(missing)}; geometry slots: {known}"
        raise ValueError(message)

    materials: dict[str, Any] = {
        slot: value.value for slot, value in values.items() if isinstance(value, Data) and slot.startswith("material/")
    } | parsed.look_materials
    images: dict[str, tuple[Any, str]] = {
        slot: (value.pixels, value.colorspace)
        for slot, value in values.items()
        if isinstance(value, Image) and slot.startswith("image/")
    } | parsed.extra_images

    meshes: dict[str, dict[str, Any]] = {}
    skipped_empty: list[str] = []
    for slot, geometry in geometries.items():
        if _is_renderable_mesh(geometry) or _is_faceless_curves(geometry):
            meshes[slot] = _mesh(slot, geometry, parsed.assign)
        else:
            skipped_empty.append(slot)

    warned_empty = [slot for slot in skipped_empty if not _is_slot_excluded(slot, parsed.look_dict)]
    extra_warnings = [f"skipped empty geometry slot {slot!r} (no faces or edges)" for slot in warned_empty]
    extra_defaults: list[str] = []
    native_look = _filter_hidden_empty(parsed.look_dict, meshes, skipped_empty)
    if parsed.attribute is not None:
        visible = _visible_slots(list(meshes), native_look)
        if visible:
            attr_warnings, attr_defaults = _apply_attribute_colors(parsed.attribute, geometries, meshes, visible)
            extra_warnings.extend(attr_warnings)
            extra_defaults.extend(attr_defaults)

    try:
        drawn = native.render(
            {"meshes": meshes, "materials": materials, "images": images},
            camera_data,
            look=native_look or None,
            size=size,
        )
    except ValueError as err:
        if warned_empty and "no geometry to frame" in str(err):
            detail = ", ".join(warned_empty)
            message = f"{err}; skipped empty geometry slot(s): {detail} (no faces or edges)"
            raise ValueError(message) from err
        raise

    picture = _build_picture(drawn, geometries, parsed, extra_warnings, extra_defaults)
    if events.has_listeners():
        events.emit("view.rendered", {"camera": drawn["camera"], "size": size, "png": picture.png, "values": values})
    return picture
