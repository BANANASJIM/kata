"""Diagnostic and polygroup color mapping for `kata.view`."""

from __future__ import annotations

import colorsys
import fnmatch
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing
from kata.kernels.color import linear_to_srgb, srgb_to_linear

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.core.value import Geometry

_NEUTRAL_GRAY_RGBA = np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)
_UNASSIGNED_RGBA = np.array([0.18, 0.18, 0.18, 1.0], dtype=np.float32)
_BOOL_FALSE_RGBA = np.array([0.15, 0.17, 0.22, 1.0], dtype=np.float32)
_BOOL_TRUE_RGBA = np.array([0.95, 0.65, 0.08, 1.0], dtype=np.float32)
_GOLDEN_RATIO = 0.6180339887498949
_SCALAR_2D_NDIM = 2
_U32_MASK = 0xFFFFFFFF
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_BYTE_MASK = 0xFF
_POLYGROUP_SAT_BASE = 0.26
_POLYGROUP_SAT_SPAN = 0.14
_POLYGROUP_VAL_BASE = 0.78
_POLYGROUP_VAL_SPAN = 0.12
_PREVIEW_LIMIT = 6
_GLOB_CHARS = frozenset("*?[")
_WEIGHT_PREFIX = "weight/"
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

# 9-stop perceptual Blue-White-Red diverging colormap in sRGB (pure neutral white at midpoint t = 0.5),
# decoded to linear RGB for signed scalar inspection (concave blue, flat white, convex red).
_DIVERGING_SRGB = np.array(
    [
        [0.129, 0.275, 0.675],
        [0.247, 0.447, 0.808],
        [0.435, 0.631, 0.902],
        [0.725, 0.824, 0.961],
        [1.000, 1.000, 1.000],
        [0.969, 0.788, 0.729],
        [0.910, 0.525, 0.431],
        [0.800, 0.255, 0.224],
        [0.651, 0.090, 0.145],
    ],
    dtype=np.float64,
)

COLORMAPS = frozenset({"viridis", "diverging"})

# 16 high-contrast categorical sRGB swatches for unlit attribute visualization.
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

# 24 low-saturation studio-clay pastel sRGB swatches ordered for perceptual contrast across adjacent IDs.
_POLYGROUP_SRGB = np.array(
    [
        [0.894, 0.659, 0.643],
        [0.620, 0.765, 0.871],
        [0.788, 0.851, 0.608],
        [0.780, 0.682, 0.859],
        [0.910, 0.784, 0.592],
        [0.588, 0.808, 0.765],
        [0.859, 0.655, 0.769],
        [0.698, 0.776, 0.620],
        [0.690, 0.710, 0.886],
        [0.886, 0.725, 0.608],
        [0.620, 0.812, 0.831],
        [0.851, 0.808, 0.588],
        [0.831, 0.631, 0.702],
        [0.561, 0.718, 0.800],
        [0.722, 0.800, 0.557],
        [0.710, 0.627, 0.812],
        [0.863, 0.659, 0.545],
        [0.549, 0.761, 0.706],
        [0.812, 0.651, 0.812],
        [0.639, 0.745, 0.588],
        [0.639, 0.659, 0.839],
        [0.839, 0.753, 0.596],
        [0.576, 0.753, 0.788],
        [0.871, 0.682, 0.690],
    ],
    dtype=np.float64,
)

# Neutral matte clay gray (#D6D8DB in sRGB) for unassigned or uncolored elements in polygroup mode.
_POLYGROUP_NEUTRAL_SRGB = np.array([214.0 / 255.0, 216.0 / 255.0, 219.0 / 255.0], dtype=np.float64)

_COLORMAP_RAMPS = {
    "viridis": srgb_to_linear(_VIRIDIS_SRGB).astype(np.float32),
    "diverging": srgb_to_linear(_DIVERGING_SRGB).astype(np.float32),
}
_CATEGORICAL_LINEAR = srgb_to_linear(_CATEGORICAL_SRGB)
_POLYGROUP_LINEAR = srgb_to_linear(_POLYGROUP_SRGB)
_POLYGROUP_NEUTRAL_RGB = srgb_to_linear(_POLYGROUP_NEUTRAL_SRGB)
_POLYGROUP_NEUTRAL_RGBA = np.array(
    [_POLYGROUP_NEUTRAL_RGB[0], _POLYGROUP_NEUTRAL_RGB[1], _POLYGROUP_NEUTRAL_RGB[2], 1.0],
    dtype=np.float32,
)


def is_faceless_curves(geometry: Geometry) -> bool:
    return (
        len(geometry.face.get("size", ())) == 0
        and "point" in geometry.edge
        and len(geometry.edge["point"]) > 0
        and "position" in geometry.point
        and len(geometry.point["position"]) > 0
    )


def _has_glob(pattern: str) -> bool:
    return any(ch in _GLOB_CHARS for ch in pattern)


def _mix_u64(value: int) -> int:
    x = (value + 0x9E3779B97F4A7C15) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (x ^ (x >> 31)) & _U64_MASK


def _normalize_continuous(fin: NDArray[np.float64], vmin: float, vmax: float, colormap: str) -> NDArray[np.float64]:
    if vmax <= vmin:
        if colormap != "diverging" and 0.0 <= vmin <= 1.0:
            return np.full(len(fin), vmin, dtype=np.float64)
        return np.full(len(fin), 0.5, dtype=np.float64)
    if colormap != "diverging":
        return np.clip((fin - vmin) / (vmax - vmin), 0.0, 1.0)
    # Piecewise TwoSlopeNorm anchoring 0.0 at neutral white (t = 0.5) even for asymmetric or single-sign ranges.
    if vmin < 0.0 < vmax:
        t = np.where(fin < 0.0, 0.5 * (fin - vmin) / (0.0 - vmin), 0.5 + 0.5 * fin / vmax)
        return np.clip(t, 0.0, 1.0)
    if vmin >= 0.0:
        return 0.5 + 0.5 * np.clip((fin - vmin) / (vmax - vmin), 0.0, 1.0)
    return 0.5 * np.clip((fin - vmin) / (vmax - vmin), 0.0, 1.0)


def _continuous_rgba(
    values: NDArray[np.float64], vmin: float, vmax: float, colormap: str = "viridis"
) -> NDArray[np.float32]:
    ramp = _COLORMAP_RAMPS[colormap]
    n = len(values)
    out = np.empty((n, 4), dtype=np.float32)
    out[:, 3] = 1.0
    finite = np.isfinite(values)
    if bool((~finite).any()):
        out[~finite] = _NEUTRAL_GRAY_RGBA
    if not bool(finite.any()):
        return out
    t = _normalize_continuous(values[finite], vmin, vmax, colormap)
    scaled = t * (len(ramp) - 1)
    idx0 = np.floor(scaled).astype(np.intp)
    idx1 = np.minimum(idx0 + 1, len(ramp) - 1)
    frac = (scaled - idx0)[:, None].astype(np.float32)
    out[finite, :3] = ramp[idx0] * (1.0 - frac) + ramp[idx1] * frac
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
    lin = srgb_to_linear(srgb)
    return np.array([lin[0], lin[1], lin[2], 1.0], dtype=np.float32)


def _polygroup_color(code: int) -> NDArray[np.float32]:
    if code < 0:
        return _POLYGROUP_NEUTRAL_RGBA
    if code < len(_POLYGROUP_LINEAR):
        rgb = _POLYGROUP_LINEAR[code]
        return np.array([rgb[0], rgb[1], rgb[2], 1.0], dtype=np.float32)
    folded = (code & _U32_MASK) ^ ((code >> 32) & _U32_MASK)
    mixed = _mix_u64(code)
    hue = (folded * _GOLDEN_RATIO) % 1.0
    sat = _POLYGROUP_SAT_BASE + ((mixed >> 8) & _BYTE_MASK) / 255.0 * _POLYGROUP_SAT_SPAN
    val = _POLYGROUP_VAL_BASE + ((mixed >> 16) & _BYTE_MASK) / 255.0 * _POLYGROUP_VAL_SPAN
    srgb = np.array(colorsys.hsv_to_rgb(hue, sat, val), dtype=np.float64)
    lin = srgb_to_linear(srgb)
    return np.array([lin[0], lin[1], lin[2], 1.0], dtype=np.float32)


def _discrete_rgba(values: NDArray[Any], *, polygroup: bool, force_int: bool = False) -> NDArray[np.float32]:
    if len(values) == 0:
        return np.empty((0, 4), dtype=np.float32)
    if values.dtype.kind == "b" and not force_int:
        out = np.empty((len(values), 4), dtype=np.float32)
        mask = np.asarray(values, dtype=bool)
        out[mask] = _polygroup_color(0) if polygroup else _BOOL_TRUE_RGBA
        out[~mask] = _POLYGROUP_NEUTRAL_RGBA if polygroup else _BOOL_FALSE_RGBA
        return out
    typed = np.asarray(values, dtype=np.uint64 if values.dtype.kind == "u" else np.int64)
    unique, inv = np.unique(typed, return_inverse=True)
    color_fn = _polygroup_color if polygroup else _categorical_color
    palette = np.stack([color_fn(int(code)) for code in unique], axis=0)
    return np.asarray(palette[inv], dtype=np.float32)


def _map_attribute_rgba(
    arr: NDArray[Any],
    bounds: tuple[float, float] | None,
    *,
    polygroup: bool,
    colormap: str = "viridis",
    force_int: bool = False,
) -> NDArray[np.float32]:
    if bounds is not None:
        return _continuous_rgba(arr.astype(np.float64), bounds[0], bounds[1], colormap=colormap)
    return _discrete_rgba(arr, polygroup=polygroup, force_int=force_int)


def _neutral_rgba(*, polygroup: bool) -> NDArray[np.float32]:
    return _POLYGROUP_NEUTRAL_RGBA if polygroup else _NEUTRAL_GRAY_RGBA


def _set_vertex_rgb(mesh: dict[str, Any], rgba: NDArray[np.float32]) -> None:
    """Write diagnostic vertex RGB while preserving any existing 4-channel vertex alpha for geometry picking."""
    out = np.asarray(rgba, dtype=np.float32).copy()
    attrs = mesh.setdefault("attributes", {})
    existing = attrs.get("color")
    if existing is not None:
        existing_arr = np.asarray(existing, dtype=np.float32)
        if existing_arr.ndim == _SCALAR_2D_NDIM and existing_arr.shape == (len(out), 4):
            out[:, 3] = existing_arr[:, 3]
    attrs["color"] = out


def _assign_level_rgba(
    geometry: Geometry,
    mesh: dict[str, Any],
    level: str,
    rgba: NDArray[np.float32],
) -> None:
    if is_faceless_curves(geometry):
        if level == "edge":
            mesh["edge_colors"] = rgba
        else:
            _set_vertex_rgb(mesh, rgba)
        return
    if level == "face":
        mesh["triangle_colors"] = rgba[packing.triangle_faces(geometry)]
        return
    packed_ids = mesh.get("point_ids")
    orig_ids = geometry.point.get("id")
    if packed_ids is not None and orig_ids is not None and not np.array_equal(packed_ids, orig_ids):
        rgba = rgba[packing.id_rows(orig_ids, packed_ids)]
    _set_vertex_rgb(mesh, rgba)


def _joint_weight(geometry: Geometry, joint: str) -> NDArray[np.float32] | None:
    """How much of each point's skin weight is on a joint, or None where the part does not know the joint."""
    names = tuple(geometry.whole.get("joints", ()))
    if joint not in names or "skin_joint" not in geometry.point:
        return None
    held = np.where(geometry.point["skin_joint"] == names.index(joint), geometry.point["skin_weight"], 0)
    return np.asarray(held.reshape(len(held), -1).sum(axis=1), dtype=np.float32)


def _weight_count(geometry: Geometry) -> NDArray[np.float32] | None:
    """Count of strictly positive influence slots per point (highlights >4-slot export overflows)."""
    if "skin_weight" not in geometry.point:
        return None
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float64)
    if len(weights) == 0:
        return np.empty(0, dtype=np.float32)
    return np.asarray((weights.reshape(len(weights), -1) > 0.0).sum(axis=1), dtype=np.float32)


def _weight_sum(geometry: Geometry) -> NDArray[np.float32] | None:
    """Total skin weight per point (1.0 when normalized)."""
    if "skin_weight" not in geometry.point:
        return None
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float64)
    if len(weights) == 0:
        return np.empty(0, dtype=np.float32)
    return np.asarray(weights.reshape(len(weights), -1).sum(axis=1), dtype=np.float32)


def _dominant_joint(geometry: Geometry) -> NDArray[np.int32] | None:
    """Index of the joint holding the largest total skin weight per point, or -1 where unweighted."""
    if "skin_joint" not in geometry.point or "skin_weight" not in geometry.point:
        return None
    joints = np.asarray(geometry.point["skin_joint"], dtype=np.int64)
    weights = np.asarray(geometry.point["skin_weight"], dtype=np.float64)
    n = len(weights)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    j2 = joints.reshape(n, -1)
    w2 = weights.reshape(n, -1)
    if j2.shape != w2.shape or j2.shape[1] == 0:
        return np.full(n, -1, dtype=np.int32)
    safe_w = np.where(np.isfinite(w2), w2, -1.0)
    pos = safe_w > 0.0
    has_any = pos.any(axis=1)
    if not bool(has_any.any()):
        return np.full(n, -1, dtype=np.int32)
    best_col = np.argmax(safe_w, axis=1)
    best_w = safe_w[np.arange(n), best_col]
    out = np.where(best_w > 0.0, j2[np.arange(n), best_col].astype(np.int32), np.int32(-1))
    if j2.shape[1] > 1:
        for row in np.flatnonzero(has_any):
            active = pos[row]
            rj = j2[row, active]
            if len(rj) > 1 and len(np.unique(rj)) < len(rj):
                rw = safe_w[row, active]
                uniq, inv = np.unique(rj, return_inverse=True)
                totals = np.bincount(inv, weights=rw)
                out[row] = np.int32(uniq[int(np.argmax(totals))])
    return out


_VIRTUAL_SKIN_FIELDS = {
    "weight_count": _weight_count,
    "weight_sum": _weight_sum,
    "dominant_joint": _dominant_joint,
}


def _lookup_scalar_attribute(
    slot: str,
    geometry: Geometry,
    attr_name: str,
) -> tuple[str, NDArray[Any]] | None:
    tables: tuple[tuple[str, Mapping[str, Any]], ...] = (
        (("point", geometry.point), ("edge", geometry.edge))
        if is_faceless_curves(geometry)
        else (("point", geometry.point), ("face", geometry.face), ("corner", geometry.corner))
    )
    if attr_name.startswith(_WEIGHT_PREFIX):
        weight = _joint_weight(geometry, attr_name.removeprefix(_WEIGHT_PREFIX))
        return None if weight is None else ("point", weight)
    if (virtual_fn := _VIRTUAL_SKIN_FIELDS.get(attr_name)) is not None:
        values = virtual_fn(geometry)
        return None if values is None else ("point", values)
    for level, table in tables:
        if (level, attr_name) in _TOPOLOGY_COLUMNS or attr_name not in table:
            continue
        arr = np.asarray(table[attr_name])
        if arr.ndim == _SCALAR_2D_NDIM and arr.shape[1] == 1:
            arr = arr.reshape(-1)
        if arr.ndim != 1:
            message = (
                f"attribute {attr_name!r} on {slot!r} ({level}) has shape {arr.shape}; "
                "requires a 1D scalar float, int, or bool column"
                + (f"; for one joint give '{_WEIGHT_PREFIX}<joint name>'" if attr_name.startswith("skin_") else "")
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
            if is_faceless_curves(geometry)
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
        if "skin_weight" in geometry.point:
            names.update(("weight_count", "weight_sum"))
        if "skin_joint" in geometry.point:
            if "skin_weight" in geometry.point:
                names.add("dominant_joint")
            names.update(_WEIGHT_PREFIX + joint for joint in geometry.whole.get("joints", ()))
    return sorted(names)


def _matching_bool_columns(
    slot: str,
    geometry: Geometry,
    pattern: str,
) -> tuple[str, list[str], Mapping[str, Any]] | None:
    tables: tuple[tuple[str, Mapping[str, Any]], ...] = (
        (("edge", geometry.edge), ("point", geometry.point))
        if is_faceless_curves(geometry)
        else (("face", geometry.face), ("point", geometry.point))
    )
    for level, table in tables:
        matched = sorted(
            col for col in table if (level, col) not in _TOPOLOGY_COLUMNS and fnmatch.fnmatchcase(col, pattern)
        )
        if not matched:
            continue
        for col in matched:
            arr = np.asarray(table[col])
            is_scalar = arr.ndim == 1 or (arr.ndim == _SCALAR_2D_NDIM and arr.shape[1] == 1)
            if not is_scalar or arr.dtype.kind != "b":
                message = (
                    f"mask pattern {pattern!r} matched non-boolean column {col!r} on {slot!r} ({level}) "
                    f"with dtype {arr.dtype} and shape {arr.shape}; glob patterns require 1D bool mask columns"
                )
                raise ValueError(message)
        return level, matched, table
    return None


def _available_bool_columns(geometries: Mapping[str, Geometry], slots: list[str]) -> list[str]:
    names: set[str] = set()
    for slot in slots:
        geometry = geometries[slot]
        tables: tuple[tuple[str, Mapping[str, Any]], ...] = (
            (("edge", geometry.edge), ("point", geometry.point))
            if is_faceless_curves(geometry)
            else (("face", geometry.face), ("point", geometry.point))
        )
        for level, table in tables:
            for col, raw in table.items():
                if (level, col) in _TOPOLOGY_COLUMNS:
                    continue
                arr = np.asarray(raw)
                is_scalar = arr.ndim == 1 or (arr.ndim == _SCALAR_2D_NDIM and arr.shape[1] == 1)
                if is_scalar and arr.dtype.kind == "b":
                    names.add(col)
    return sorted(names)


def _encode_bool_masks(
    cols: list[str],
    table: Mapping[str, Any],
) -> tuple[list[tuple[str, ...]], NDArray[np.intp]]:
    bits = np.stack([np.asarray(table[col], dtype=bool).reshape(-1) for col in cols], axis=1)
    if len(bits) == 0:
        return [], np.empty(0, dtype=np.intp)
    packed = np.packbits(bits, axis=1)
    _, first_idx, inv = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    row_keys = [tuple(cols[j] for j in np.flatnonzero(bits[idx])) for idx in first_idx]
    return row_keys, np.asarray(inv, dtype=np.intp)


def _format_mask_summary(pattern: str, sorted_keys: list[tuple[str, ...]]) -> str:
    if not sorted_keys:
        return f"masks {pattern!r}: 0 active group(s) (all unassigned)"
    labels = ["+".join(key) for key in sorted_keys[:_PREVIEW_LIMIT]]
    suffix = f", +{len(sorted_keys) - _PREVIEW_LIMIT} more" if len(sorted_keys) > _PREVIEW_LIMIT else ""
    return f"masks {pattern!r}: {len(sorted_keys)} active group(s) ({', '.join(labels)}{suffix})"


def apply_glob_mask_colors(
    pattern: str,
    geometries: Mapping[str, Geometry],
    meshes: dict[str, dict[str, Any]],
    visible: list[str],
    *,
    polygroup: bool,
) -> tuple[list[str], list[str]]:
    found = {
        slot: hit for slot in visible if (hit := _matching_bool_columns(slot, geometries[slot], pattern)) is not None
    }
    if not found:
        avail = _available_bool_columns(geometries, visible)
        avail_text = ", ".join(avail) if avail else "(none)"
        message = (
            f"no boolean mask columns matching {pattern!r} on any visible geometry; "
            f"available boolean columns: {avail_text}"
        )
        raise ValueError(message)

    slot_encodings: dict[str, tuple[str, list[tuple[str, ...]], NDArray[np.intp]]] = {}
    all_nonempty: set[tuple[str, ...]] = set()
    for slot, (level, cols, table) in found.items():
        row_keys, inv = _encode_bool_masks(cols, table)
        all_nonempty.update(key for key in row_keys if key)
        slot_encodings[slot] = (level, row_keys, inv)

    sorted_keys = sorted(all_nonempty)
    key_to_code = {key: idx for idx, key in enumerate(sorted_keys)}
    neutral = _neutral_rgba(polygroup=polygroup)
    warnings: list[str] = []

    for slot, mesh in meshes.items():
        if slot not in slot_encodings:
            if slot in visible:
                warnings.append(f"no boolean columns matching {pattern!r} on slot {slot!r}; drawn in neutral gray")
            _set_vertex_rgb(mesh, np.broadcast_to(neutral, (len(mesh["positions"]), 4)))
            continue
        level, row_keys, inv = slot_encodings[slot]
        row_codes = np.array([key_to_code.get(key, -1) for key in row_keys], dtype=np.int64)
        codes = row_codes[inv] if len(inv) > 0 else np.empty(0, dtype=np.int64)
        _assign_level_rgba(geometries[slot], mesh, level, _discrete_rgba(codes, polygroup=polygroup))

    return warnings, [_format_mask_summary(pattern, sorted_keys)]


def _packed_corner_values(geometry: Geometry, attr_name: str) -> NDArray[Any]:
    packed = packing.from_geometry(geometry)
    return np.asarray(packing.column(packed, "corner", attr_name)["values"]).reshape(-1)


@dataclass(frozen=True)
class Scale:
    """How the numbers of an attribute became colours, and what the numbers were."""

    attribute: str
    low: float
    high: float
    colormap: str
    values: str

    def colors(self, count: int) -> list[str]:
        """The colours of `count` even steps from `low` to `high`, as `#rrggbb`."""
        steps = _continuous_rgba(np.linspace(self.low, self.high, count), self.low, self.high, self.colormap)
        srgb = linear_to_srgb(steps[:, :3].astype(np.float64))
        return [f"#{red:02x}{green:02x}{blue:02x}" for red, green, blue in np.rint(srgb * 255).astype(int).tolist()]


def _resolve_scale(
    attr_name: str,
    found: Mapping[str, tuple[str, NDArray[Any]]],
    *,
    polygroup: bool,
    colormap: str | None,
    value_range: tuple[float, float] | None,
) -> tuple[Scale | None, list[str]]:
    """The scale of a continuous attribute, None for a discrete one, and what was chosen for the caller."""
    if not any(arr.dtype.kind == "f" for _, arr in found.values()):
        if colormap is not None or value_range is not None:
            message = (
                f"look['colormap'] and look['range'] require a continuous float attribute; {attr_name!r} is discrete"
            )
            raise ValueError(message)
        unique_all = {int(code) for _, arr in found.values() for code in np.unique(arr)}
        palette_name = "polygroup pastel" if polygroup else "categorical"
        return None, [f"attribute {attr_name!r}: {palette_name} palette ({len(unique_all)} unique value(s))"]
    active_cmap = "viridis" if colormap is None else colormap
    numbers = np.concatenate([arr.astype(np.float64) for _, arr in found.values()])
    finite = numbers[np.isfinite(numbers)]
    vmin, vmax = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 1.0)
    values = f"values {vmin:.4g} to {vmax:.4g}" if len(finite) else "no values"
    if missing := len(numbers) - len(finite):
        values += f", {missing} of {len(numbers)} not finite and gray"
    if value_range is not None:
        defaults = [f"attribute {attr_name!r}: colormap {active_cmap}"] if colormap is None else []
        return Scale(attr_name, *value_range, active_cmap, values), defaults
    if active_cmap == "diverging":
        abs_max = max(abs(vmin), abs(vmax)) or 1.0
        vmin, vmax = -abs_max, abs_max
    return Scale(attr_name, vmin, vmax, active_cmap, values), [
        f"attribute {attr_name!r}: continuous range [{vmin:.6g}, {vmax:.6g}] ({active_cmap})"
    ]


def attribute_span(
    attr_name: str, geometries: Mapping[str, Geometry], *, colormap: str | None
) -> tuple[float, float] | None:
    """The least and the greatest number that gets a colour, None for a discrete attribute or where no part has it."""
    if _has_glob(attr_name):
        return None
    hits = {slot: _lookup_scalar_attribute(slot, geometry, attr_name) for slot, geometry in geometries.items()}
    found = {slot: hit for slot, hit in hits.items() if hit is not None}
    if not any(arr.dtype.kind == "f" for _, arr in found.values()):
        return None
    scale, _ = _resolve_scale(attr_name, found, polygroup=False, colormap=colormap, value_range=None)
    return None if scale is None else (scale.low, scale.high)


def apply_attribute_colors(  # noqa: PLR0913
    attr_name: str,
    geometries: Mapping[str, Geometry],
    meshes: dict[str, dict[str, Any]],
    visible: list[str],
    *,
    polygroup: bool,
    colormap: str | None = None,
    value_range: tuple[float, float] | None = None,
) -> tuple[list[str], list[str], Scale | None]:
    if _has_glob(attr_name):
        if colormap is not None or value_range is not None:
            message = "look['colormap'] and look['range'] require a continuous float scalar attribute, not a mask glob"
            raise ValueError(message)
        return *apply_glob_mask_colors(attr_name, geometries, meshes, visible, polygroup=polygroup), None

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

    has_int = any(arr.dtype.kind in ("i", "u") for _, arr in found.values())
    scale, defaults = _resolve_scale(attr_name, found, polygroup=polygroup, colormap=colormap, value_range=value_range)
    bounds, active_cmap = ((scale.low, scale.high), scale.colormap) if scale else (None, "viridis")
    warnings: list[str] = []
    neutral = _neutral_rgba(polygroup=polygroup)
    for slot, mesh in meshes.items():
        if slot not in found:
            if slot in visible:
                warnings.append(f"attribute {attr_name!r} not found on slot {slot!r}; drawn in neutral gray")
            _set_vertex_rgb(mesh, np.broadcast_to(neutral, (len(mesh["positions"]), 4)))
            continue
        level, arr = found[slot]
        if level == "corner":
            rgba = _map_attribute_rgba(
                _packed_corner_values(geometries[slot], attr_name),
                bounds,
                polygroup=polygroup,
                colormap=active_cmap,
                force_int=has_int,
            )
            _set_vertex_rgb(mesh, rgba)
        else:
            rgba = _map_attribute_rgba(arr, bounds, polygroup=polygroup, colormap=active_cmap, force_int=has_int)
            _assign_level_rgba(geometries[slot], mesh, level, rgba)
    return warnings, defaults, scale


def apply_part_colors(
    meshes: dict[str, dict[str, Any]],
    visible: list[str],
) -> tuple[list[str], list[str]]:
    # Index against all non-empty slots in sorted order so hiding a part preserves remaining part colors.
    slot_order = {slot: idx for idx, slot in enumerate(sorted(meshes))}
    for slot, mesh in meshes.items():
        color = _polygroup_color(slot_order[slot])
        _set_vertex_rgb(mesh, np.broadcast_to(color, (len(mesh["positions"]), 4)))
    return [], [f"polygroup by part: {len(visible)} visible part(s)"]


def _connected_face_components(geometry: Geometry) -> tuple[NDArray[np.int64], int]:
    n_points = len(geometry.point["position"])
    sizes = np.asarray(geometry.face["size"], dtype=np.intp).tolist()
    corners = np.asarray(geometry.corner["point"], dtype=np.intp).tolist()
    parent = list(range(n_points))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    face_first: list[int] = []
    offset = 0
    for size in sizes:
        v0 = corners[offset]
        face_first.append(v0)
        r0 = find(v0)
        for corner_idx in range(offset + 1, offset + size):
            rv = find(corners[corner_idx])
            if rv != r0:
                parent[rv] = r0
        offset += size

    root_to_id: dict[int, int] = {}
    out = np.empty(len(sizes), dtype=np.int64)
    for face_idx, v0 in enumerate(face_first):
        root = find(v0)
        comp_id = root_to_id.get(root)
        if comp_id is None:
            comp_id = len(root_to_id)
            root_to_id[root] = comp_id
        out[face_idx] = comp_id
    return out, len(root_to_id)


def _connected_edge_components(geometry: Geometry) -> tuple[NDArray[np.int64], int]:
    n_points = len(geometry.point["position"])
    edges = np.asarray(geometry.edge["point"], dtype=np.intp).reshape(-1, 2).tolist()
    parent = list(range(n_points))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru

    root_to_id: dict[int, int] = {}
    out = np.empty(len(edges), dtype=np.int64)
    for edge_idx, (u, _) in enumerate(edges):
        root = find(u)
        comp_id = root_to_id.get(root)
        if comp_id is None:
            comp_id = len(root_to_id)
            root_to_id[root] = comp_id
        out[edge_idx] = comp_id
    return out, len(root_to_id)


def apply_component_colors(
    geometries: Mapping[str, Geometry],
    meshes: dict[str, dict[str, Any]],
    visible: list[str],
) -> tuple[list[str], list[str]]:
    next_id = 0
    for slot in sorted(visible):
        geometry = geometries[slot]
        mesh = meshes[slot]
        if is_faceless_curves(geometry):
            local_ids, count = _connected_edge_components(geometry)
            mesh["edge_colors"] = _discrete_rgba(local_ids + next_id, polygroup=True)
        else:
            local_ids, count = _connected_face_components(geometry)
            rgba = _discrete_rgba(local_ids + next_id, polygroup=True)
            mesh["triangle_colors"] = rgba[packing.triangle_faces(geometry)]
        next_id += count
    return [], [f"polygroup by component: {next_id} component(s) across {len(visible)} part(s)"]
