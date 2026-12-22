"""Visual inspection helpers: orbit cameras, image comparison, orbit sweeps, contact sheets, and offline review HTML."""

from __future__ import annotations

import base64
import html
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core.value import Data, Geometry, Image
from kata.kernels import native
from kata.view import Picture, render

if TYPE_CHECKING:
    from typing import Protocol

    from numpy.typing import NDArray

    class _HasValues(Protocol):
        @property
        def values(self) -> Mapping[str, Any]: ...


type CompareMode = Literal["triptych", "side_by_side", "red_cyan", "diff"]
type OverlayMode = Literal["red_cyan", "diff"]

_DEFAULT_DISTANCE_M = 2.5
_FULL_FRAME_HEIGHT_MM = 24.0
_FRAME_MARGIN = 0.05
_MIN_FALLBACK_RADIUS = 1e-3
_DIFF_GAIN = 4.0
_TEMPLATE_TOKEN_RE = re.compile(r"__TITLE__|__PLATES_JSON__")
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_COMPARE_MODES = frozenset({"triptych", "side_by_side", "red_cyan", "diff"})
_OVERLAY_MODES = frozenset({"red_cyan", "diff"})
_PLATE_KEYS = frozenset({"a", "b", "overlay", "label", "group", "label_a", "label_b", "notes"})
_MAX_U8 = 255
_MAX_U16 = 65535.0
_MAX_FOV_DEG = 180.0
_VEC3_LEN = 3
_SIZE_LEN = 2
_NDIM_2D = 2
_NDIM_3D = 3
_VALID_CHANNELS = frozenset({1, 3, 4})


def _plain(value: float) -> float:
    return float(value) + 0.0


def _finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        message = f"{name} must be a finite number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _positive_float(name: str, value: float) -> float:
    out = _finite_float(name, value)
    if out <= 0.0:
        message = f"{name} must be positive, got {value!r}"
        raise ValueError(message)
    return out


def _int_at_least(name: str, value: int, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        message = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(message)
    out = int(value)
    if out < minimum:
        message = f"{name} must be >= {minimum}, got {out}"
        raise ValueError(message)
    return out


def _vec3(name: str, value: Sequence[float] | NDArray[Any]) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (_VEC3_LEN,):
        message = f"{name} must be a 3-element vector, got shape {arr.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(arr).all()):
        message = f"{name} must contain only finite coordinates"
        raise ValueError(message)
    return (_plain(float(arr[0])), _plain(float(arr[1])), _plain(float(arr[2])))


def _resolve_fov(fov_deg: float, lens_mm: float | None) -> float:
    fov = _finite_float("fov_deg", fov_deg)
    if not (0.0 < fov < _MAX_FOV_DEG):
        message = f"fov_deg must be in (0, 180), got {fov_deg!r}"
        raise ValueError(message)
    if lens_mm is None:
        return fov
    focal = _positive_float("lens_mm", lens_mm)
    computed = 2.0 * math.degrees(math.atan(_FULL_FRAME_HEIGHT_MM / (2.0 * focal)))
    if not (0.0 < computed < _MAX_FOV_DEG):
        message = f"lens_mm {lens_mm!r} produces invalid vertical fov {computed!r}"
        raise ValueError(message)
    return computed


def _orbit_frame(
    azimuth_deg: float, elevation_deg: float, roll_deg: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Compose R_y(azimuth) * R_x(-elevation) analytically so the basis stays orthonormal at +-90 deg poles.
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    roll = math.radians(roll_deg)
    sin_az, cos_az = math.sin(az), math.cos(az)
    sin_el, cos_el = math.sin(el), math.cos(el)
    toward = np.array([cos_el * sin_az, sin_el, cos_el * cos_az], dtype=np.float64)
    up_level = np.array([-sin_el * sin_az, cos_el, -sin_el * cos_az], dtype=np.float64)
    right_level = np.array([cos_az, 0.0, -sin_az], dtype=np.float64)
    up = math.cos(roll) * up_level + math.sin(roll) * right_level
    return toward, up


def orbit_camera(  # noqa: PLR0913
    target: Sequence[float] | NDArray[Any],
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    distance_m: float | None = None,
    fov_deg: float = 35.0,
    lens_mm: float | None = None,
    roll_deg: float = 0.0,
    aspect: float = 1.0,
) -> dict[str, Any]:
    """Build a gimbal-lock-free orbit camera dict consumable directly by `kata.render`.

    `azimuth_deg` turns around +Y from +Z toward +X; `elevation_deg` tilts above the horizon and stays
    orthonormal at +-90 degree poles; `roll_deg` rolls around the view axis. When `lens_mm` is given, it
    overrides `fov_deg` using a 24 mm vertical full-frame sensor height.
    """
    tx, ty, tz = _vec3("target", target)
    az = _finite_float("azimuth_deg", azimuth_deg)
    el = _finite_float("elevation_deg", elevation_deg)
    roll = _finite_float("roll_deg", roll_deg)
    dist = _DEFAULT_DISTANCE_M if distance_m is None else _positive_float("distance_m", distance_m)
    fov = _resolve_fov(fov_deg, lens_mm)
    resolved_aspect = _positive_float("aspect", aspect)

    toward, up = _orbit_frame(az, el, roll)
    pos = np.array([tx, ty, tz], dtype=np.float64) + toward * dist
    return {
        "position": [_plain(float(pos[0])), _plain(float(pos[1])), _plain(float(pos[2]))],
        "look_at": [tx, ty, tz],
        "up": [_plain(float(up[0])), _plain(float(up[1])), _plain(float(up[2]))],
        "fov": _plain(fov),
        "aspect": _plain(resolved_aspect),
    }


def _extract_image(item: Image | Picture, name: str) -> Image:
    if isinstance(item, Picture):
        return item.images["present"] if "present" in item.images else item.images["color"]
    if isinstance(item, Image):
        return item
    message = f"{name} must be an Image or Picture, got {type(item).__name__}"
    raise TypeError(message)


def _to_u8(arr: NDArray[Any], name: str) -> NDArray[np.uint8]:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return np.rint(arr.astype(np.float32) * (_MAX_U8 / _MAX_U16)).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        if not bool(np.isfinite(arr).all()):
            message = f"{name} contains non-finite pixel values"
            raise ValueError(message)
        return np.rint(np.clip(arr.astype(np.float64), 0.0, 1.0) * _MAX_U8).astype(np.uint8)
    message = f"{name} has unsupported pixel dtype {arr.dtype}; expected uint8, uint16, or float"
    raise ValueError(message)


def _to_rgb_u8(item: Image | Picture, name: str = "image") -> NDArray[np.uint8]:
    arr = np.asarray(_extract_image(item, name).pixels)
    if arr.ndim == _NDIM_2D:
        height, width = arr.shape
        if height == 0 or width == 0:
            message = f"{name} dimensions must be positive, got {arr.shape}"
            raise ValueError(message)
        gray = _to_u8(arr, name)
        return np.ascontiguousarray(np.repeat(gray[:, :, None], _VEC3_LEN, axis=2))
    if arr.ndim == _NDIM_3D and arr.shape[2] in _VALID_CHANNELS:
        height, width, channels = arr.shape
        if height == 0 or width == 0:
            message = f"{name} dimensions must be positive, got {arr.shape}"
            raise ValueError(message)
        u8 = _to_u8(arr, name)
        if channels == 1:
            return np.ascontiguousarray(np.repeat(u8, _VEC3_LEN, axis=2))
        return np.ascontiguousarray(u8[:, :, :_VEC3_LEN])
    message = f"{name} pixels must have shape (H, W) or (H, W, 1|3|4), got {arr.shape}"
    raise ValueError(message)


def _red_cyan_overlay(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> NDArray[np.uint8]:
    lum_a = np.tensordot(a.astype(np.float32), _LUMA_WEIGHTS, axes=([-1], [0]))
    lum_b = np.tensordot(b.astype(np.float32), _LUMA_WEIGHTS, axes=([-1], [0]))
    red = np.rint(np.clip(lum_a, 0.0, _MAX_U8)).astype(np.uint8)
    cyan = np.rint(np.clip(lum_b, 0.0, _MAX_U8)).astype(np.uint8)
    return np.ascontiguousarray(np.stack((red, cyan, cyan), axis=-1))


def _diff_overlay(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> NDArray[np.uint8]:
    delta = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return np.ascontiguousarray(np.rint(np.clip(delta * _DIFF_GAIN, 0.0, _MAX_U8)).astype(np.uint8))


def compare_images(
    a: Image | Picture,
    b: Image | Picture,
    *,
    mode: CompareMode = "triptych",
    overlay: OverlayMode = "red_cyan",
) -> Image:
    """Compare two `Image` or `Picture` values visually.

    `mode` selects `"triptych"` (`[A | B | Overlay]`), `"side_by_side"` (`[A | B]`), `"red_cyan"`
    (identical pixels render grayscale, A excess renders red, B excess renders cyan), or `"diff"`
    (4x amplified RGB absolute delta). `overlay` chooses `"red_cyan"` or `"diff"` for triptych mode.
    """
    if mode not in _COMPARE_MODES:
        message = f"unknown compare mode {mode!r}; expected one of {sorted(_COMPARE_MODES)}"
        raise ValueError(message)
    if overlay not in _OVERLAY_MODES:
        message = f"unknown overlay mode {overlay!r}; expected one of {sorted(_OVERLAY_MODES)}"
        raise ValueError(message)
    rgb_a = _to_rgb_u8(a, "a")
    rgb_b = _to_rgb_u8(b, "b")
    if rgb_a.shape != rgb_b.shape:
        message = f"compare_images requires matching image dimensions; got {rgb_a.shape[:2]} and {rgb_b.shape[:2]}"
        raise ValueError(message)
    if mode == "side_by_side":
        return Image(np.ascontiguousarray(np.concatenate((rgb_a, rgb_b), axis=1)), "srgb")
    if mode == "red_cyan":
        return Image(_red_cyan_overlay(rgb_a, rgb_b), "srgb")
    if mode == "diff":
        return Image(_diff_overlay(rgb_a, rgb_b), "srgb")
    panel = _red_cyan_overlay(rgb_a, rgb_b) if overlay == "red_cyan" else _diff_overlay(rgb_a, rgb_b)
    return Image(np.ascontiguousarray(np.concatenate((rgb_a, rgb_b, panel), axis=1)), "srgb")


def _resolve_values(values: Mapping[str, Any] | _HasValues) -> Mapping[str, Any]:
    if isinstance(values, Mapping):
        return values
    resolved = getattr(values, "values", None)
    if isinstance(resolved, Mapping):
        return resolved
    message = f"render_orbit expects a value mapping or Character, got {type(values).__name__}"
    raise TypeError(message)


def _geometry_positions(values: Mapping[str, Any]) -> NDArray[np.float64]:
    chunks = [
        np.asarray(value.point["position"], dtype=np.float64)
        for value in values.values()
        if isinstance(value, Geometry)
        and "size" in value.face
        and len(value.face["size"]) > 0
        and "position" in value.point
        and len(value.point["position"]) > 0
    ]
    if not chunks:
        return np.empty((0, _VEC3_LEN), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(size, tuple) or len(size) != _SIZE_LEN:
        message = f"size must be a (width, height) tuple of positive ints, got {size!r}"
        raise ValueError(message)
    width = _int_at_least("size[0]", size[0], minimum=1)
    height = _int_at_least("size[1]", size[1], minimum=1)
    return (width, height)


def _infer_framing(
    values: Mapping[str, Any],
    target: Sequence[float] | NDArray[Any] | None,
    distance_m: float | None,
    fov_deg: float,
    aspect: float,
) -> tuple[tuple[float, float, float], float]:
    resolved_target = None if target is None else _vec3("target", target)
    resolved_distance = None if distance_m is None else _positive_float("distance_m", distance_m)
    if resolved_target is not None and resolved_distance is not None:
        return resolved_target, resolved_distance
    positions = _geometry_positions(values)
    if len(positions) == 0:
        message = "render_orbit requires at least one non-empty Geometry to infer target or distance_m"
        raise ValueError(message)
    if resolved_target is None:
        center = 0.5 * (positions.min(axis=0) + positions.max(axis=0))
        resolved_target = (_plain(float(center[0])), _plain(float(center[1])), _plain(float(center[2])))
    if resolved_distance is None:
        center_arr = np.array(resolved_target, dtype=np.float64)
        radius = float(np.linalg.norm(positions - center_arr, axis=1).max())
        padded = max(radius, _MIN_FALLBACK_RADIUS) * (1.0 + _FRAME_MARGIN)
        half_angle = math.atan(math.tan(math.radians(fov_deg) * 0.5) * min(aspect, 1.0))
        resolved_distance = padded / math.sin(half_angle)
    return resolved_target, resolved_distance


def render_orbit(  # noqa: PLR0913
    values: Mapping[str, Any] | _HasValues,
    *,
    target: Sequence[float] | NDArray[Any] | None = None,
    azimuths: Iterable[float] = range(0, 360, 30),
    elevation_deg: float = 0.0,
    distance_m: float | None = None,
    fov_deg: float = 35.0,
    looks: Sequence[Data | Mapping[str, Any] | None] = (None, {"shader": "zebra"}),
    size: tuple[int, int] = (512, 512),
) -> list[Picture]:
    """Render an orbit sweep across `azimuths` for each entry in `looks`.

    Infers `target` (geometry bounding-box center) and `distance_m` (bounding-sphere framing distance with
    margin) when omitted so every angle and look shares one consistent camera ring. Returns a `list[Picture]`
    ordered by look, then azimuth (`len(looks) * len(azimuths)` pictures).
    """
    resolved_values = _resolve_values(values)
    width, height = _validate_size(size)
    az_list = [_finite_float("azimuth", az) for az in azimuths]
    if not az_list:
        message = "render_orbit requires at least one azimuth angle"
        raise ValueError(message)
    look_list = list(looks)
    if not look_list:
        message = "render_orbit requires at least one look entry"
        raise ValueError(message)
    fov = _resolve_fov(fov_deg, None)
    aspect = width / height
    resolved_target, resolved_distance = _infer_framing(resolved_values, target, distance_m, fov, aspect)
    cameras = [
        orbit_camera(
            resolved_target,
            azimuth_deg=az,
            elevation_deg=elevation_deg,
            distance_m=resolved_distance,
            fov_deg=fov,
            aspect=aspect,
        )
        for az in az_list
    ]
    return [render(resolved_values, cam, look=look, size=(width, height)) for look in look_list for cam in cameras]


def _validate_background(background: Sequence[int]) -> tuple[int, int, int]:
    if len(background) != _VEC3_LEN:
        message = f"background must be a 3-element RGB tuple, got length {len(background)}"
        raise ValueError(message)
    channels: list[int] = []
    for idx, value in enumerate(background):
        channel = _int_at_least(f"background[{idx}]", value, minimum=0)
        if channel > _MAX_U8:
            message = f"background[{idx}] must be in 0..255, got {channel}"
            raise ValueError(message)
        channels.append(channel)
    return (channels[0], channels[1], channels[2])


def contact_sheet(
    images: Iterable[Image | Picture],
    *,
    columns: int = 4,
    pad: int = 4,
    background: tuple[int, int, int] = (28, 30, 36),
) -> Image:
    """Pack `Image` or `Picture` tiles into a single RGB contact sheet `Image`.

    Uses `min(columns, len(images))` columns, centers smaller tiles in their cell if dimensions vary, and
    fills gutters and trailing empty cells with `background`.
    """
    tiles = [_to_rgb_u8(item, f"images[{idx}]") for idx, item in enumerate(images)]
    if not tiles:
        message = "contact_sheet requires at least one image"
        raise ValueError(message)
    max_cols = _int_at_least("columns", columns, minimum=1)
    gutter = _int_at_least("pad", pad, minimum=0)
    bg = _validate_background(background)

    cols = min(max_cols, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    cell_h = max(tile.shape[0] for tile in tiles)
    cell_w = max(tile.shape[1] for tile in tiles)
    out_h = rows * cell_h + (rows + 1) * gutter
    out_w = cols * cell_w + (cols + 1) * gutter

    canvas = np.empty((out_h, out_w, _VEC3_LEN), dtype=np.uint8)
    canvas[:, :] = bg
    for idx, tile in enumerate(tiles):
        row, col = divmod(idx, cols)
        y0 = gutter + row * (cell_h + gutter) + (cell_h - tile.shape[0]) // 2
        x0 = gutter + col * (cell_w + gutter) + (cell_w - tile.shape[1]) // 2
        canvas[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]] = tile
    return Image(canvas, "srgb")


def _encode_png_data_uri(item: Image | Picture, name: str) -> str:
    png_bytes = item.png if isinstance(item, Picture) else native.encode_image(_to_rgb_u8(item, name), "png")
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _optional_str(plate: Mapping[str, Any], key: str, default: str, idx: int) -> str:
    raw = plate.get(key, default)
    if not isinstance(raw, str):
        message = f"plates[{idx}][{key!r}] must be a str, got {type(raw).__name__}"
        raise TypeError(message)
    return raw


def _serialize_plate(plate: Mapping[str, Any], idx: int) -> dict[str, Any]:
    if not isinstance(plate, Mapping):
        message = f"plates[{idx}] must be a mapping, got {type(plate).__name__}"
        raise TypeError(message)
    unknown = sorted(set(plate) - _PLATE_KEYS)
    if unknown:
        message = f"plates[{idx}] has unknown key(s): {', '.join(unknown)}; allowed: {sorted(_PLATE_KEYS)}"
        raise ValueError(message)
    if "a" not in plate or plate["a"] is None:
        message = f"plates[{idx}] requires key 'a' holding an Image or Picture"
        raise ValueError(message)
    img_a = plate["a"]
    img_b = plate.get("b")
    img_overlay = plate.get("overlay")
    a_src = _encode_png_data_uri(img_a, f"plates[{idx}]['a']")
    b_src = None if img_b is None else _encode_png_data_uri(img_b, f"plates[{idx}]['b']")
    if img_overlay is not None:
        overlay_src: str | None = _encode_png_data_uri(img_overlay, f"plates[{idx}]['overlay']")
    elif img_b is not None:
        overlay_src = _encode_png_data_uri(compare_images(img_a, img_b, mode="red_cyan"), f"plates[{idx}]['overlay']")
    else:
        overlay_src = None
    return {
        "label": _optional_str(plate, "label", f"Plate {idx + 1}", idx),
        "group": _optional_str(plate, "group", "", idx),
        "labelA": _optional_str(plate, "label_a", "A", idx),
        "labelB": _optional_str(plate, "label_b", "B", idx),
        "notes": _optional_str(plate, "notes", "", idx),
        "aSrc": a_src,
        "bSrc": b_src,
        "overlaySrc": overlay_src,
    }


def _safe_json_for_script(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_REVIEW_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg: #14161b; --panel: #1d2028; --border: #2f3542; --text: #e6e9ef;
  --muted: #9aa3b2; --accent: #4c8dff; --soft: #263b63; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); height: 100vh; overflow: hidden;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; display: flex; flex-direction: column; }
header, .controls, footer { background: var(--panel); border-color: var(--border); padding: 8px 14px;
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
header { border-bottom: 1px solid var(--border); justify-content: space-between; }
header h1 { margin: 0; font-size: 15px; font-weight: 600; }
.pills { display: flex; gap: 6px; flex-wrap: wrap; }
.pill, button { background: #252a35; color: var(--text); border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 10px; font-size: 12px; cursor: pointer; }
.pill.active, button.active { background: var(--soft); border-color: var(--accent); color: #fff; }
button:disabled { opacity: 0.45; cursor: not-allowed; }
.controls { border-bottom: 1px solid var(--border); font-size: 12px; }
.sep { width: 1px; height: 20px; background: var(--border); }
.slider-wrap, .check-wrap { display: inline-flex; align-items: center; gap: 6px; }
.slider-wrap input[type="range"] { width: 110px; }
.check-wrap { cursor: pointer; user-select: none; }
.muted { color: var(--muted); font-size: 12px; }
main { position: relative; flex: 1 1 auto; overflow: hidden; background: #0e1014;
  cursor: grab; user-select: none; touch-action: none; }
main.dragging { cursor: grabbing; }
.stage { position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; transform-origin: center center; }
.frame { position: relative; display: inline-block; line-height: 0; }
.frame img { display: block; max-width: 90vw; max-height: 70vh; pointer-events: none; }
.frame img.overlay { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; }
.badge { position: absolute; top: 10px; left: 12px; background: rgba(20, 22, 27, 0.82);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 9px; font-size: 12px; pointer-events: none; }
footer { border-top: 1px solid var(--border); flex-direction: column; align-items: stretch; gap: 6px; }
.meta-row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; font-size: 12px; }
.strip { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 2px; }
.thumb { flex: 0 0 auto; border: 1px solid var(--border); background: #171a21; border-radius: 5px; padding: 3px 6px;
  display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--text); cursor: pointer; }
.thumb.active { border-color: var(--accent); background: var(--soft); }
.thumb img { width: 32px; height: 32px; object-fit: contain; background: #0e1014; border-radius: 3px; }
</style>
</head>
<body>
<header><h1>__TITLE__</h1><div id="groupPills" class="pills"></div><span id="counter" class="muted"></span></header>
<div class="controls">
  <button id="prevBtn" type="button" title="Previous plate (Left Arrow)">Prev</button>
  <button id="nextBtn" type="button" title="Next plate (Right Arrow)">Next</button>
  <span class="sep"></span>
  <button id="abBtn" type="button" title="Toggle A/B (Space)">Show A</button>
  <span class="sep"></span>
  <button id="overlayBtn" type="button" title="Toggle Red-Cyan overlay (R)">Red-Cyan</button>
  <label class="slider-wrap"><span>Opacity</span>
    <input id="overlaySlider" type="range" min="0" max="100" value="0">
    <span id="overlayVal" class="muted">0%</span></label>
  <span class="sep"></span>
  <button id="resetZoomBtn" type="button" title="Reset zoom and pan (0)">Reset Zoom</button>
  <span id="zoomVal" class="muted">100%</span>
  <label class="check-wrap"><input id="keepZoom" type="checkbox"><span>Keep Zoom</span></label>
</div>
<main id="viewport">
  <div id="stage" class="stage"><div class="frame">
    <img id="baseImg" alt="Plate view">
    <img id="overlayImg" class="overlay" alt="Red-Cyan comparison overlay">
  </div></div>
  <div id="viewBadge" class="badge"></div>
</main>
<footer>
  <div class="meta-row"><strong id="plateLabel"></strong><span id="plateNotes" class="muted"></span></div>
  <div id="strip" class="strip"></div>
</footer>
<script>
(() => {
  const PLATES = __PLATES_JSON__;
  const state = {
    group: null, filtered: PLATES.map((_, i) => i), cursor: 0, side: "a",
    overlayOpacity: 0, lastOverlayOpacity: 80, zoom: 1, panX: 0, panY: 0,
    dragging: false, dragStartX: 0, dragStartY: 0,
  };
  const byId = (id) => document.getElementById(id);
  const el = {
    pills: byId("groupPills"), counter: byId("counter"), prevBtn: byId("prevBtn"),
    nextBtn: byId("nextBtn"), abBtn: byId("abBtn"), overlayBtn: byId("overlayBtn"),
    overlaySlider: byId("overlaySlider"), overlayVal: byId("overlayVal"),
    resetZoomBtn: byId("resetZoomBtn"), zoomVal: byId("zoomVal"), keepZoom: byId("keepZoom"),
    viewport: byId("viewport"), stage: byId("stage"), baseImg: byId("baseImg"),
    overlayImg: byId("overlayImg"), viewBadge: byId("viewBadge"),
    plateLabel: byId("plateLabel"), plateNotes: byId("plateNotes"), strip: byId("strip"),
  };
  const currentPlate = () => PLATES[state.filtered[state.cursor]];
  function applyTransform() {
    el.stage.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    el.zoomVal.textContent = `${Math.round(state.zoom * 100)}%`;
  }
  function resetView() { state.zoom = 1; state.panX = 0; state.panY = 0; applyTransform(); }
  function updateOverlay() {
    const plate = currentPlate(), hasOverlay = Boolean(plate.overlaySrc), pct = hasOverlay ? state.overlayOpacity : 0;
    el.overlayBtn.disabled = !hasOverlay; el.overlaySlider.disabled = !hasOverlay;
    el.overlaySlider.value = String(pct); el.overlayVal.textContent = `${pct}%`;
    el.overlayImg.style.opacity = String(pct / 100);
    el.overlayBtn.classList.toggle("active", hasOverlay && pct > 0);
  }
  function updateBadge() {
    const plate = currentPlate(), parts = [state.side === "b" && plate.bSrc ? plate.labelB : plate.labelA];
    if (plate.overlaySrc && state.overlayOpacity > 0) parts.push(`Red-Cyan ${state.overlayOpacity}%`);
    el.viewBadge.textContent = parts.join(" + ");
  }
  function renderStrip() {
    el.strip.textContent = "";
    state.filtered.forEach((plateIndex, pos) => {
      const plate = PLATES[plateIndex];
      const btn = document.createElement("button"), img = document.createElement("img");
      const span = document.createElement("span");
      btn.type = "button"; btn.className = pos === state.cursor ? "thumb active" : "thumb";
      img.src = plate.aSrc; img.alt = plate.label; span.textContent = plate.label;
      btn.appendChild(img); btn.appendChild(span);
      btn.addEventListener("click", () => selectCursor(pos));
      el.strip.appendChild(btn);
    });
  }
  function renderPlate() {
    const plate = currentPlate();
    if (!plate.bSrc) state.side = "a";
    el.baseImg.src = state.side === "b" && plate.bSrc ? plate.bSrc : plate.aSrc;
    if (plate.overlaySrc) { el.overlayImg.src = plate.overlaySrc; el.overlayImg.style.display = "block"; }
    else { el.overlayImg.removeAttribute("src"); el.overlayImg.style.display = "none"; }
    el.abBtn.disabled = !plate.bSrc;
    el.abBtn.textContent = plate.bSrc ? `${plate.labelA} / ${plate.labelB} (Space)` : plate.labelA;
    el.abBtn.classList.toggle("active", state.side === "b" && Boolean(plate.bSrc));
    el.counter.textContent = `${state.cursor + 1} / ${state.filtered.length}`;
    el.plateLabel.textContent = plate.group ? `[${plate.group}] ${plate.label}` : plate.label;
    el.plateNotes.textContent = plate.notes || "";
    el.prevBtn.disabled = state.filtered.length <= 1; el.nextBtn.disabled = state.filtered.length <= 1;
    updateOverlay(); updateBadge(); renderStrip(); applyTransform();
  }
  function selectCursor(nextPos) {
    const n = state.filtered.length;
    state.cursor = ((nextPos % n) + n) % n;
    if (!el.keepZoom.checked) resetView();
    renderPlate();
  }
  function toggleSide() {
    if (!currentPlate().bSrc) return;
    state.side = state.side === "a" ? "b" : "a"; renderPlate();
  }
  function toggleOverlay() {
    if (!currentPlate().overlaySrc) return;
    if (state.overlayOpacity > 0) { state.lastOverlayOpacity = state.overlayOpacity; state.overlayOpacity = 0; }
    else { state.overlayOpacity = state.lastOverlayOpacity || 80; }
    updateOverlay(); updateBadge();
  }
  function setGroup(group) {
    state.group = group;
    const prevIdx = state.filtered[state.cursor];
    state.filtered = PLATES.map((_, i) => i).filter((i) => group === null || PLATES[i].group === group);
    const keepPos = state.filtered.indexOf(prevIdx);
    state.cursor = keepPos >= 0 ? keepPos : 0;
    if (!el.keepZoom.checked) resetView();
    renderPills(); renderPlate();
  }
  function renderPills() {
    const groups = [null];
    PLATES.forEach((p) => { if (p.group && !groups.includes(p.group)) groups.push(p.group); });
    el.pills.textContent = "";
    groups.forEach((group) => {
      const pill = document.createElement("button");
      pill.type = "button"; pill.className = group === state.group ? "pill active" : "pill";
      pill.textContent = group === null ? "All" : group;
      pill.addEventListener("click", () => setGroup(group));
      el.pills.appendChild(pill);
    });
  }
  el.prevBtn.addEventListener("click", () => selectCursor(state.cursor - 1));
  el.nextBtn.addEventListener("click", () => selectCursor(state.cursor + 1));
  el.abBtn.addEventListener("click", toggleSide);
  el.overlayBtn.addEventListener("click", toggleOverlay);
  el.resetZoomBtn.addEventListener("click", resetView);
  el.overlaySlider.addEventListener("input", () => {
    const val = Number(el.overlaySlider.value);
    state.overlayOpacity = val;
    if (val > 0) state.lastOverlayOpacity = val;
    updateOverlay(); updateBadge();
  });
  el.viewport.addEventListener("wheel", (event) => {
    event.preventDefault();
    const nextZoom = Math.min(16, Math.max(0.25, state.zoom * (event.deltaY < 0 ? 1.15 : 1 / 1.15)));
    const rect = el.viewport.getBoundingClientRect();
    const cx = event.clientX - rect.left - rect.width / 2, cy = event.clientY - rect.top - rect.height / 2;
    const ratio = nextZoom / state.zoom;
    state.panX = cx - ratio * (cx - state.panX); state.panY = cy - ratio * (cy - state.panY); state.zoom = nextZoom;
    applyTransform();
  }, { passive: false });
  el.viewport.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    state.dragging = true; state.dragStartX = event.clientX - state.panX; state.dragStartY = event.clientY - state.panY;
    el.viewport.classList.add("dragging"); el.viewport.setPointerCapture(event.pointerId);
  });
  el.viewport.addEventListener("pointermove", (event) => {
    if (!state.dragging) return;
    state.panX = event.clientX - state.dragStartX; state.panY = event.clientY - state.dragStartY; applyTransform();
  });
  function stopDrag(event) {
    if (!state.dragging) return;
    state.dragging = false; el.viewport.classList.remove("dragging");
    if (el.viewport.hasPointerCapture(event.pointerId)) el.viewport.releasePointerCapture(event.pointerId);
  }
  el.viewport.addEventListener("pointerup", stopDrag);
  el.viewport.addEventListener("pointercancel", stopDrag);
  window.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target && event.target.tagName === "INPUT" && event.target.type === "range") return;
    if (event.code === "Space") { event.preventDefault(); toggleSide(); }
    else if (event.key === "ArrowLeft") { event.preventDefault(); selectCursor(state.cursor - 1); }
    else if (event.key === "ArrowRight") { event.preventDefault(); selectCursor(state.cursor + 1); }
    else if (event.key === "r" || event.key === "R") { event.preventDefault(); toggleOverlay(); }
    else if (event.key === "0") { event.preventDefault(); resetView(); }
  });
  renderPills(); renderPlate();
})();
</script>
</body>
</html>
"""


def write_review_html(
    plates: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    title: str = "Kata Visual Review",
) -> Path:
    """Write a self-contained offline HTML visual review viewer with base64 PNG plates.

    Each plate mapping requires `"a"` (`Image` or `Picture`) and accepts optional `"b"`, `"overlay"`
    (defaults to `compare_images(a, b, mode="red_cyan")` when `"b"` is provided), `"label"`, `"group"`,
    `"label_a"`, `"label_b"`, and `"notes"`. Includes Spacebar A/B toggle, Red-Cyan overlay opacity slider,
    wheel zoom, drag pan, Keep-Zoom lock, arrow-key navigation, and group filter pills.
    """
    if not isinstance(title, str):
        message = f"title must be a str, got {type(title).__name__}"
        raise TypeError(message)
    plate_list = list(plates)
    if not plate_list:
        message = "write_review_html requires at least one plate"
        raise ValueError(message)
    serialized = [_serialize_plate(plate, idx) for idx, plate in enumerate(plate_list)]
    replacements = {
        "__TITLE__": html.escape(title, quote=True),
        "__PLATES_JSON__": _safe_json_for_script(serialized),
    }
    document = _TEMPLATE_TOKEN_RE.sub(lambda match: replacements[match.group(0)], _REVIEW_HTML_TEMPLATE)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(document, encoding="utf-8")
    return out_path


__all__ = [
    "compare_images",
    "contact_sheet",
    "orbit_camera",
    "render_orbit",
    "write_review_html",
]
