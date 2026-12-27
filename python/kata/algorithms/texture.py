"""Procedural texture authoring: solid fills, SVG rasterization, 2D noise, compositing, packing and UV tools."""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal
from xml.etree import ElementTree as ET

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import points_by_output, points_from, query, register
from kata.core.value import Geometry, Image
from kata.kernels import native
from kata.kernels import uv as uv_kernels
from kata.kernels.uv import inspect as uv_inspect_kernel

_COLORSPACES = frozenset({"srgb", "linear"})
_BLEND_MODES = frozenset({"over", "multiply", "screen", "add", "overlay"})
_BLEED_DTYPES = frozenset({np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32)})
_MAX_U8 = 255.0
_MAX_U16 = 65535.0
_SRGB_SLOPE = 12.92
_SRGB_OFFSET = 0.055
_SRGB_GAMMA = 2.4
_SRGB_TO_LINEAR_CUTOFF = 0.04045
_LINEAR_TO_SRGB_CUTOFF = 0.0031308
_OVERLAY_MID = 0.5
_NDIM_2D = 2
_NDIM_3D = 3
_RGB_CHANNELS = 3
_RGBA_CHANNELS = 4
_UV_COMPONENTS = 2
_VALID_COLOR_COUNTS = frozenset({1, _RGB_CHANNELS, _RGBA_CHANNELS})


def _check_positive_size(width: int, height: int) -> None:
    if isinstance(width, bool) or isinstance(height, bool) or width <= 0 or height <= 0:
        message = f"width and height must be positive integers, got ({width!r}, {height!r})"
        raise ValueError(message)


def _check_colorspace(colorspace: str) -> None:
    if colorspace not in _COLORSPACES:
        message = f"unknown colorspace {colorspace!r}; choose 'srgb' or 'linear'"
        raise ValueError(message)


def _check_pair(values: Sequence[float], name: str) -> tuple[float, float]:
    if len(values) != _UV_COMPONENTS:
        message = f"{name} must have length 2, got {len(values)}"
        raise ValueError(message)
    first, second = float(values[0]), float(values[1])
    if not (math.isfinite(first) and math.isfinite(second)):
        message = f"{name} values must be finite"
        raise ValueError(message)
    return first, second


def _srgb_to_linear(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    clamped = np.clip(rgb, 0.0, 1.0)
    low = clamped / np.float32(_SRGB_SLOPE)
    scale = np.float32(1.0 + _SRGB_OFFSET)
    high = np.power((clamped + np.float32(_SRGB_OFFSET)) / scale, np.float32(_SRGB_GAMMA))
    return np.where(clamped <= np.float32(_SRGB_TO_LINEAR_CUTOFF), low, high).astype(np.float32)


def _linear_to_srgb(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    clamped = np.clip(rgb, 0.0, 1.0)
    low = clamped * np.float32(_SRGB_SLOPE)
    scale = np.float32(1.0 + _SRGB_OFFSET)
    inv_gamma = np.float32(1.0 / _SRGB_GAMMA)
    high = scale * np.power(clamped, inv_gamma) - np.float32(_SRGB_OFFSET)
    return np.where(clamped <= np.float32(_LINEAR_TO_SRGB_CUTOFF), low, high).astype(np.float32)


def _rgba_u8(color: Sequence[float], name: str, *, from_linear: bool = False) -> tuple[int, int, int, int]:
    if len(color) not in (_RGB_CHANNELS, _RGBA_CHANNELS):
        message = f"{name} must have 3 or 4 components, got {len(color)}"
        raise ValueError(message)
    floats = np.asarray(color, dtype=np.float32)
    if not bool(np.all(np.isfinite(floats))):
        message = f"{name} components must be finite"
        raise ValueError(message)
    rgb = _linear_to_srgb(floats[:_RGB_CHANNELS]) if from_linear else np.clip(floats[:_RGB_CHANNELS], 0.0, 1.0)
    alpha = float(np.clip(floats[_RGB_CHANNELS], 0.0, 1.0)) if len(color) == _RGBA_CHANNELS else 1.0
    rgb_u8 = np.rint(rgb * np.float32(_MAX_U8)).astype(np.uint8)
    alpha_u8 = round(alpha * _MAX_U8)
    return int(rgb_u8[0]), int(rgb_u8[1]), int(rgb_u8[2]), alpha_u8


def _as_unit_float(pixels: NDArray[Any], name: str) -> NDArray[np.float32]:
    if pixels.dtype == np.dtype(np.uint8):
        return (pixels.astype(np.float32) / np.float32(_MAX_U8)).astype(np.float32)
    if pixels.dtype == np.dtype(np.uint16):
        return (pixels.astype(np.float32) / np.float32(_MAX_U16)).astype(np.float32)
    if np.issubdtype(pixels.dtype, np.floating):
        arr = pixels.astype(np.float32)
        if not bool(np.all(np.isfinite(arr))):
            message = f"{name} contains non-finite values"
            raise ValueError(message)
        return arr
    message = f"{name} has unsupported dtype {pixels.dtype}; expected uint8, uint16 or float32"
    raise ValueError(message)


def _from_unit_float(values: NDArray[np.float32], dtype: np.dtype[Any]) -> NDArray[Any]:
    if dtype == np.dtype(np.uint8):
        return np.rint(np.clip(values, 0.0, 1.0) * np.float32(_MAX_U8)).astype(np.uint8)
    if dtype == np.dtype(np.uint16):
        return np.rint(np.clip(values, 0.0, 1.0) * np.float32(_MAX_U16)).astype(np.uint16)
    return values.astype(np.float32)


def _to_linear_rgba(image: Image, name: str) -> NDArray[np.float32]:
    _check_colorspace(image.colorspace)
    arr = _as_unit_float(image.pixels, name)
    if arr.ndim == _NDIM_2D:
        height, width = arr.shape
        rgb = np.repeat(arr[..., None], _RGB_CHANNELS, axis=-1)
        alpha = np.ones((height, width, 1), dtype=np.float32)
    elif arr.ndim == _NDIM_3D and arr.shape[2] in _VALID_COLOR_COUNTS:
        height, width, channels = arr.shape
        if channels == 1:
            rgb = np.repeat(arr, _RGB_CHANNELS, axis=-1)
            alpha = np.ones((height, width, 1), dtype=np.float32)
        elif channels == _RGB_CHANNELS:
            rgb = arr
            alpha = np.ones((height, width, 1), dtype=np.float32)
        else:
            rgb = arr[..., :_RGB_CHANNELS]
            alpha = arr[..., _RGB_CHANNELS:_RGBA_CHANNELS]
    else:
        message = f"{name} needs shape (H, W) or (H, W, 1|3|4); got {arr.shape}"
        raise ValueError(message)
    if image.colorspace == "srgb":
        rgb = _srgb_to_linear(rgb)
    return np.concatenate([rgb, alpha], axis=-1).astype(np.float32)


def _extract_scalar_channel(
    image: Image,
    name: str,
    *,
    target_colorspace: str,
    is_alpha: bool,
) -> NDArray[np.float32]:
    _check_colorspace(image.colorspace)
    arr = _as_unit_float(image.pixels, name)
    if arr.ndim == _NDIM_2D:
        channel = arr
    elif arr.ndim == _NDIM_3D and arr.shape[2] == 1:
        channel = arr[..., 0]
    else:
        message = f"{name} must be a single-channel image with shape (H, W) or (H, W, 1); got {arr.shape}"
        raise ValueError(message)
    if not is_alpha and image.colorspace != target_colorspace:
        channel = _srgb_to_linear(channel) if target_colorspace == "linear" else _linear_to_srgb(channel)
    return channel.astype(np.float32)


def _blend_rgb(dst: NDArray[np.float32], src: NDArray[np.float32], mode: str) -> NDArray[np.float32]:
    if mode == "over":
        return src
    if mode == "multiply":
        return (dst * src).astype(np.float32)
    if mode == "screen":
        return (dst + src - dst * src).astype(np.float32)
    if mode == "add":
        return (dst + src).astype(np.float32)
    if mode == "overlay":
        low = np.float32(2.0) * dst * src
        high = np.float32(1.0) - np.float32(2.0) * (np.float32(1.0) - dst) * (np.float32(1.0) - src)
        return np.where(dst <= np.float32(_OVERLAY_MID), low, high).astype(np.float32)
    message = f"unknown composite mode {mode!r}; allowed: {sorted(_BLEND_MODES)}"
    raise ValueError(message)


def _composite_weight(
    mask: Image | None,
    opacity: float,
    size: tuple[int, int],
) -> NDArray[np.float32] | np.float32:
    if mask is None:
        return np.float32(opacity)
    mask_scalar = _extract_scalar_channel(mask, "mask", target_colorspace="linear", is_alpha=False)
    if mask_scalar.shape != size:
        message = f"mask size {mask_scalar.shape} does not match base size {size}"
        raise ValueError(message)
    return (np.clip(mask_scalar, 0.0, 1.0)[..., None] * np.float32(opacity)).astype(np.float32)


def _is_single_channel(image: Image) -> bool:
    return image.pixels.ndim == _NDIM_2D or (image.pixels.ndim == _NDIM_3D and image.pixels.shape[2] == 1)


def _composite_channels(
    base: Image,
    overlay: Image,
    out_rgb: NDArray[np.float32],
    out_a: NDArray[np.float32],
) -> NDArray[np.float32]:
    if _is_single_channel(base) and _is_single_channel(overlay):
        if base.pixels.ndim == _NDIM_3D:
            return np.asarray(out_rgb[..., :1], dtype=np.float32)
        return np.asarray(out_rgb[..., 0], dtype=np.float32)
    if base.pixels.ndim == _NDIM_3D and base.pixels.shape[2] == _RGB_CHANNELS:
        return out_rgb
    return np.concatenate([out_rgb, np.clip(out_a, 0.0, 1.0)], axis=-1).astype(np.float32)


def _parse_pack_defaults(default: Sequence[float]) -> list[float]:
    if len(default) not in (_RGB_CHANNELS, _RGBA_CHANNELS):
        message = f"default must have 3 or 4 components, got {len(default)}"
        raise ValueError(message)
    defaults = [float(value) for value in default]
    if not all(math.isfinite(value) for value in defaults):
        message = "default channel values must be finite"
        raise ValueError(message)
    return defaults


def _collect_pack_planes(
    channels: Sequence[tuple[str, Image | None]],
    colorspace: str,
) -> tuple[dict[str, NDArray[np.float32]], tuple[int, int]]:
    extracted: dict[str, NDArray[np.float32]] = {}
    shape: tuple[int, int] | None = None
    for name, img in channels:
        if img is None:
            continue
        plane = _extract_scalar_channel(img, name, target_colorspace=colorspace, is_alpha=name == "a")
        if shape is None:
            shape = (plane.shape[0], plane.shape[1])
        elif plane.shape != shape:
            message = f"channel {name!r} size {plane.shape} does not match expected size {shape}"
            raise ValueError(message)
        extracted[name] = plane
    if shape is None:
        message = "provide at least one channel image among r, g, b and a"
        raise ValueError(message)
    return extracted, shape


def _mask_2d(mask: Image, expected_size: tuple[int, int]) -> NDArray[Any]:
    mask_px = mask.pixels
    if mask_px.ndim == _NDIM_3D and mask_px.shape[2] == 1:
        mask_2d: NDArray[Any] = mask_px[..., 0]
    elif mask_px.ndim == _NDIM_2D:
        mask_2d = mask_px
    else:
        message = f"mask needs shape (H, W) or (H, W, 1); got {mask_px.shape}"
        raise ValueError(message)
    if mask_2d.shape != expected_size:
        message = f"mask size {mask_2d.shape} does not match image size {expected_size}"
        raise ValueError(message)
    if np.issubdtype(mask_2d.dtype, np.floating) and not bool(np.all(np.isfinite(mask_2d))):
        message = "mask contains non-finite values"
        raise ValueError(message)
    return mask_2d


def _restore_bleed_dtype(bled: NDArray[np.float32], dtype: np.dtype[Any]) -> NDArray[Any]:
    if dtype == np.dtype(np.uint8):
        return np.rint(np.clip(bled, 0.0, _MAX_U8)).astype(np.uint8)
    if dtype == np.dtype(np.uint16):
        return np.rint(np.clip(bled, 0.0, _MAX_U16)).astype(np.uint16)
    return bled.astype(dtype)


def _region_face_mask(geometry: Geometry, region: str | None) -> NDArray[np.bool_] | None:
    return None if region is None else selection.region_face_mask(geometry, region, strip_prefix=True)


def _uv_array(geometry: Geometry, uv: str) -> NDArray[np.float32]:
    if uv not in geometry.corner:
        available = sorted(name for name in geometry.corner if name != "point")
        message = f"no corner UV column {uv!r} in geometry; available: {available}"
        raise ValueError(message)
    uvs = np.asarray(geometry.corner[uv], dtype=np.float32)
    if uvs.ndim != _NDIM_2D or uvs.shape[1] != _UV_COMPONENTS:
        message = f"corner[{uv!r}] needs shape (N, 2); got {uvs.shape}"
        raise ValueError(message)
    return uvs


def _replace_uv(
    geometry: Geometry,
    corner_updates: Mapping[str, Any],
    edge_updates: Mapping[str, Any] | None = None,
) -> Geometry:
    changes = dict(corner_updates)
    if "uv" in changes and "tangent" in geometry.corner:
        changes["tangent"] = None
    if edge_updates:
        return geometry.replace(corner=changes, edge=edge_updates)
    return geometry.replace(corner=changes)


def _polygon_corner_edges(sizes: NDArray[Any], face_mask: NDArray[np.bool_] | None) -> NDArray[np.uint32]:
    if len(sizes) == 0:
        return np.empty((0, _UV_COMPONENTS), dtype=np.uint32)
    sizes_i64 = sizes.astype(np.int64)
    starts = np.cumsum(sizes_i64) - sizes_i64
    face_indices = np.arange(len(sizes_i64)) if face_mask is None else np.flatnonzero(face_mask)
    if len(face_indices) == 0:
        return np.empty((0, _UV_COMPONENTS), dtype=np.uint32)
    sel_sizes = sizes_i64[face_indices]
    sel_starts = starts[face_indices]
    counts = np.repeat(sel_sizes, sel_sizes)
    bases = np.repeat(sel_starts, sel_sizes)
    local = np.arange(len(bases), dtype=np.int64) - np.repeat(np.cumsum(sel_sizes) - sel_sizes, sel_sizes)
    start_corners = bases + local
    end_corners = bases + (local + 1) % counts
    return np.stack([start_corners, end_corners], axis=1).astype(np.uint32)


@register(id="image_solid")
def image_solid(
    *,
    width: int,
    height: int,
    color: Sequence[float],
    colorspace: str = "srgb",
) -> Image:
    """Create a constant-color Image (`uint8` for `srgb`, `float32` for `linear`).

    >>> img = image_solid(width=4, height=2, color=[1.0, 0.5, 0.0])
    >>> img.pixels.shape, img.pixels.dtype.name, img.colorspace
    ((2, 4, 3), 'uint8', 'srgb')
    """
    return Image(_solid_pixels(width, height, color, colorspace), colorspace)


def _solid_pixels(width: int, height: int, color: Sequence[float], colorspace: str) -> NDArray[Any]:
    _check_positive_size(width, height)
    _check_colorspace(colorspace)
    if len(color) not in _VALID_COLOR_COUNTS:
        message = f"color must have 1, 3 or 4 components, got {len(color)}"
        raise ValueError(message)
    values = np.asarray(color, dtype=np.float32)
    if not bool(np.all(np.isfinite(values))):
        message = "color components must be finite"
        raise ValueError(message)
    if colorspace == "srgb":
        fill: NDArray[Any] = np.rint(np.clip(values, 0.0, 1.0) * np.float32(_MAX_U8)).astype(np.uint8)
    else:
        fill = values
    shape = (height, width) if len(color) == 1 else (height, width, len(color))
    return np.broadcast_to(fill[0] if len(color) == 1 else fill, shape).copy()


@register(id="image_from_svg")
def image_from_svg(
    *,
    svg: str,
    width: int,
    height: int,
    colorspace: str = "srgb",
    background: Sequence[float] | None = None,
) -> Image:
    """Rasterize an SVG document deterministically into a straight-alpha RGBA Image.

    Text is drawn in one bundled monospace font of printable ASCII, whatever family it names; other characters are
    refused, so draw them as paths.

    >>> svg = (
    ...     '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 4 4">'
    ...     '<rect width="4" height="4" fill="#ff0000"/></svg>'
    ... )
    >>> img = image_from_svg(svg=svg, width=4, height=4)
    >>> img.pixels.shape, img.pixels[0, 0].tolist(), img.colorspace
    ((4, 4, 4), [255, 0, 0, 255], 'srgb')
    """
    _check_positive_size(width, height)
    _check_colorspace(colorspace)
    bg_u8: tuple[int, int, int, int] | None = None
    if background is not None:
        bg_u8 = _rgba_u8(background, "background", from_linear=colorspace == "linear")
    rgba_u8 = native.svg_raster(svg, width, height, background=bg_u8)
    if colorspace == "srgb":
        return Image(rgba_u8, "srgb")
    unit = rgba_u8.astype(np.float32) / np.float32(_MAX_U8)
    linear_rgb = _srgb_to_linear(unit[..., :_RGB_CHANNELS])
    alpha = unit[..., _RGB_CHANNELS:_RGBA_CHANNELS]
    return Image(np.concatenate([linear_rgb, alpha], axis=-1).astype(np.float32), "linear")


@register(id="image_noise")
def image_noise(  # noqa: PLR0913
    *,
    width: int,
    height: int,
    kind: str = "simplex",
    seed: int = 0,
    frequency: float = 4.0,
    octaves: int = 1,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    scale: Sequence[float] = (1.0, 1.0),
    offset: Sequence[float] = (0.0, 0.0),
) -> Image:
    """Generate a deterministic linear float32 `(height, width)` procedural noise Image in `[0.0, 1.0]`.

    >>> img = image_noise(width=8, height=4, kind="simplex", seed=7)
    >>> img.pixels.shape, img.pixels.dtype.name, img.colorspace
    ((4, 8), 'float32', 'linear')
    """
    _check_positive_size(width, height)
    scale_pair = _check_pair(scale, "scale")
    offset_pair = _check_pair(offset, "offset")
    pixels = native.noise_2d(
        width,
        height,
        kind=kind,
        seed=seed,
        frequency=frequency,
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
        scale=scale_pair,
        offset=offset_pair,
    )
    return Image(pixels, "linear")


@register(id="image_composite")
def image_composite(
    base: Image,
    overlay: Image,
    *,
    mode: str = "over",
    opacity: float = 1.0,
    mask: Image | None = None,
) -> Image:
    """Composite `overlay` onto `base` in linear light and return the result in `base.colorspace`.

    Supports `over`, `multiply`, `screen`, `add` and `overlay` blend modes with optional `opacity` and
    single-channel `mask`.

    >>> import numpy as np
    >>> from kata.core.value import Image
    >>> base = Image(np.zeros((2, 2, 3), dtype=np.uint8), "srgb")
    >>> over = Image(np.full((2, 2, 4), [255, 0, 0, 255], dtype=np.uint8), "srgb")
    >>> out = image_composite(base, over, mode="over")
    >>> out.pixels[0, 0].tolist(), out.colorspace
    ([255, 0, 0], 'srgb')
    """
    return Image(_composite_pixels(base, overlay, mode, opacity, mask), base.colorspace)


def _composite_pixels(base: Image, overlay: Image, mode: str, opacity: float, mask: Image | None) -> NDArray[Any]:
    if mode not in _BLEND_MODES:
        message = f"unknown composite mode {mode!r}; allowed: {sorted(_BLEND_MODES)}"
        raise ValueError(message)
    if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
        message = f"opacity must be in [0.0, 1.0], got {opacity!r}"
        raise ValueError(message)
    base_rgba = _to_linear_rgba(base, "base")
    over_rgba = _to_linear_rgba(overlay, "overlay")
    if base_rgba.shape[:2] != over_rgba.shape[:2]:
        message = f"base size {base_rgba.shape[:2]} does not match overlay size {over_rgba.shape[:2]}"
        raise ValueError(message)
    weight = _composite_weight(mask, opacity, (base_rgba.shape[0], base_rgba.shape[1]))

    dst_rgb = base_rgba[..., :_RGB_CHANNELS]
    dst_a = np.clip(base_rgba[..., _RGB_CHANNELS:_RGBA_CHANNELS], 0.0, 1.0)
    src_rgb = over_rgba[..., :_RGB_CHANNELS]
    src_a = np.clip(over_rgba[..., _RGB_CHANNELS:_RGBA_CHANNELS], 0.0, 1.0) * weight

    inv_src_a = np.float32(1.0) - src_a
    out_a = src_a + dst_a * inv_src_a
    blended = _blend_rgb(dst_rgb, src_rgb, mode)
    out_premul = src_a * ((np.float32(1.0) - dst_a) * src_rgb + dst_a * blended) + dst_a * inv_src_a * dst_rgb
    out_rgb = np.divide(out_premul, out_a, out=np.zeros_like(out_premul), where=out_a > 0.0).astype(np.float32)

    if base.colorspace == "srgb":
        out_rgb = _linear_to_srgb(out_rgb)
    out_values = _composite_channels(base, overlay, out_rgb, out_a)
    target_dtype = np.dtype(np.float32) if base.pixels.dtype == np.dtype(np.float64) else base.pixels.dtype
    return _from_unit_float(out_values, target_dtype)


# Metres per pixel of the drawing `paint` lays on a surface, and its longest side in pixels.
_DRAWN = 8e-5
_DRAWN_MOST = 6144
# How far around the surface a drawing is looked for, in sizes of it, and in how many pixels.
_AROUND = 4.0
_LOOKED = 1024
# How much a surface has to face the front to take all of the drawing, and from where it takes some.
_FACING = (0.08, 0.35)
_CLEAR_M = 2e-5
# How far a painted island goes on past its edge, in pixels.
_BLEED = 8
# Pixels each way of a painted picture that has no base to take its size from.
_PAINTED = 2048
# Less of a drawing than this on the surface is told, and more than this left out or on pixels both sides share.
_LANDED = 0.5
_SHARED = 0.05
# SVG in units of a millimetre: some of its readers round what is smaller.
_UNIT = 1000.0


def _upright(elements: str) -> str:
    """SVG elements with y up whose text and pictures are not on their heads for it."""
    if "<svg" in elements:
        message = "give the elements that go inside an <svg>, with coordinates in metres of the head, y up"
        raise ValueError(message)
    try:
        root = ET.fromstring(f'<g xmlns:xlink="http://www.w3.org/1999/xlink">{elements}</g>')  # noqa: S314
    except ET.ParseError as error:
        message = f"svg is what goes inside an <svg>, as XML: {error}"
        raise ValueError(message) from error
    for tag in ("text", "image"):
        for one in root.iter(tag):
            foot = 2 * float(one.get("y", "0").split()[0]) + float(one.get("height", "0"))
            one.set("transform", f"{one.get('transform', '')} matrix(1 0 0 -1 0 {foot!r})".strip())
    return ET.tostring(root, encoding="unicode")


def _front_drawing(
    elements: str, low: NDArray[Any], high: NDArray[Any], fine: float, most: int
) -> tuple[NDArray[np.uint8], float]:
    """SVG elements in metres, y up, as a picture of a box, and its pixels per metre."""
    size = high - low
    scale = min(1.0 / fine, most / float(size.max()))
    width, height = (max(1, math.ceil(float(side) * scale)) for side in size)
    box = " ".join(repr(float(v) * _UNIT) for v in (low[0], -high[1], width / scale, height / scale))
    page = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">'
        f'<g transform="scale({_UNIT} {-_UNIT})">{elements}</g></svg>'
    )
    return np.asarray(native.svg_raster(page, width, height)), scale


def _sampled(picture: NDArray[np.uint8], at: NDArray[np.float64]) -> NDArray[np.float32]:
    """A picture read between its pixels at column and row places, as linear premultiplied RGBA; nothing outside it."""
    height, width = picture.shape[:2]
    corner = np.floor(at - 0.5).astype(np.int64)
    part = (at - 0.5 - corner).astype(np.float32)
    out = np.zeros((len(at), picture.shape[2]), dtype=np.float32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = corner[:, 0] + dx, corner[:, 1] + dy
        inside = np.flatnonzero((x >= 0) & (x < width) & (y >= 0) & (y < height))
        pixels = picture[y[inside], x[inside]]
        shown = pixels[:, _RGB_CHANNELS] > 0
        inside, values = inside[shown], _as_unit_float(pixels[shown], "svg")
        weight = np.abs(1 - dx - part[inside, 0]) * np.abs(1 - dy - part[inside, 1]) * values[:, _RGB_CHANNELS]
        out[inside, :_RGB_CHANNELS] += weight[:, None] * _srgb_to_linear(values[:, :_RGB_CHANNELS])
        out[inside, _RGB_CHANNELS] += weight
    return out


class _Drawing:
    """SVG elements laid on a surface from the front."""

    def __init__(
        self,
        points: NDArray[np.float64],
        faces: NDArray[Any],
        facing: NDArray[np.float64],
        elements: str,
        *,
        mirror: bool,
    ) -> None:
        self.points, self.faces, self.facing, self.elements, self.mirror = points, faces, facing, elements, mirror
        self.low, self.high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)

    def _hits(self, start: NDArray[np.float64], way: float) -> dict[str, Any]:
        ways = np.tile([0.0, 0.0, way], (len(start), 1))
        return native.ray_hits(self.points.astype(np.float32), self.faces, start, ways)

    def landed(self) -> tuple[float, float]:
        """How much of the drawing lies on the surface where that is seen and faces the front, and how much is left out.

        With `mirror` the right side is left out, unless it is drawn as the left one.
        """
        reach = _AROUND * float((self.high - self.low).max()) / 2
        middle = np.array([0.0 if self.mirror else (self.low[0] + self.high[0]) / 2, (self.low[1] + self.high[1]) / 2])
        picture, scale = _front_drawing(self.elements, middle - reach, middle + reach, 1e-12, _LOOKED)
        amount = picture[..., _RGB_CHANNELS].astype(float)
        if not (total := float(amount.sum())):
            return 0.0, 0.0
        out = 0.0
        if self.mirror:
            right = amount[:, : amount.shape[1] // 2]
            out = float(np.maximum(right - amount[:, ::-1][:, : amount.shape[1] // 2], 0).sum()) / total
            amount[:, : amount.shape[1] // 2] = 0
        rows, columns = np.nonzero(amount)
        x, y = middle[0] - reach + (columns + 0.5) / scale, middle[1] + reach - (rows + 0.5) / scale
        hits = self._hits(np.c_[x, y, np.full(len(x), self.points[:, 2].max() + 1.0)], -1.0)
        order = np.lexsort((hits["distance"], hits["ray"]))
        ray, first = np.unique(hits["ray"][order], return_index=True)
        good = ray[self.facing[self.faces[hits["triangle_row"][order[first]]]].mean(axis=1) > _FACING[0]]
        return float(amount[rows[good], columns[good]].sum() / max(float(amount.sum()), 1.0)), out

    def on(
        self, geometry: Geometry, uvs: NDArray[Any], mask: NDArray[np.bool_] | None, size: tuple[int, int]
    ) -> tuple[NDArray[np.float32], bool]:
        """The drawing as linear premultiplied RGBA at every pixel of a picture, and whether two sides share those."""
        corners = np.asarray(geometry.corner["point"], dtype=np.intp)
        values = np.c_[self.points, self.facing, np.ones(len(self.points))].astype(np.float32)[corners]
        nothing = [0.0] * values.shape[1]

        def baked(tris: NDArray[Any], bleed: int) -> NDArray[np.float32]:
            return np.asarray(
                native.uv_bake_attribute(uvs, values, tris, *size, bleed_radius=bleed, background=nothing)
            ).reshape(-1, values.shape[1])

        every = uv_kernels.uv_corner_triangles(uvs, geometry.face["size"], None)
        own = every if mask is None else uv_kernels.uv_corner_triangles(uvs, geometry.face["size"], mask)
        if len(own) == 0:
            message = "the region has no faces to paint"
            raise ValueError(message)
        taken = baked(every, 0)[:, 4] > 0
        picture, scale = _front_drawing(self.elements, self.low - _DRAWN, self.high + _DRAWN, _DRAWN, _DRAWN_MOST)
        color = np.zeros((size[0] * size[1], _RGBA_CHANNELS), dtype=np.float32)
        left = self.points[corners[own]][..., 0].mean(axis=1) > 0
        sides = [own[side] for side in (left, ~left) if side.any()]
        covered = [baked(tris, 0)[:, 4] > 0 for tris in sides]
        for tris, inside in zip(sides, covered, strict=True):
            # Past the edge of an island, but not into the next one.
            texels = baked(tris, _BLEED)
            rows = np.flatnonzero((texels[:, 4] > 0) & (inside | ~taken) & (texels[:, 3] > _FACING[0]))
            found = self._seen(texels[rows], picture, scale)
            stronger = found[:, _RGB_CHANNELS] > color[rows, _RGB_CHANNELS]
            color[rows[stronger]] = found[stronger]
        both = float(np.logical_and.reduce(covered).sum()) if len(covered) > 1 else 0.0
        return color, both > _SHARED * min(float(one.sum()) for one in covered)

    def _seen(self, texels: NDArray[np.float32], picture: NDArray[np.uint8], scale: float) -> NDArray[np.float32]:
        place = texels[:, :3].astype(np.float64)
        across = np.abs(place[:, 0]) if self.mirror else place[:, 0]
        at = np.c_[across - (self.low[0] - _DRAWN), self.high[1] + _DRAWN - place[:, 1]] * scale
        color = _sampled(picture, at)
        drawn = np.flatnonzero(color[:, _RGB_CHANNELS] > 0)
        color[drawn[np.unique(self._hits(place[drawn] + [0.0, 0.0, _CLEAR_M], 1.0)["ray"])]] = 0
        ease = np.clip((texels[:, 3] - _FACING[0]) / (_FACING[1] - _FACING[0]), 0, 1)
        return np.asarray(color * (ease * ease * (3 - 2 * ease))[:, None], dtype=np.float32)


def _ground(base: Image | Sequence[float] | None, width: int, height: int) -> tuple[NDArray[Any], str]:
    """Pixels to paint on, of at least three channels, and their colour space."""
    if base is None:
        return np.zeros((height, width, _RGBA_CHANNELS), dtype=np.uint8), "srgb"
    if isinstance(base, Image):
        pixels = base.pixels.reshape(height, width, -1)
        return np.repeat(pixels, _RGB_CHANNELS, axis=2) if pixels.shape[2] == 1 else pixels.copy(), base.colorspace
    solid = (*base, 1.0) if len(base) == _RGB_CHANNELS else base
    return _solid_pixels(width, height, solid, "srgb"), "srgb"


@register(id="paint")
def paint(  # noqa: PLR0913
    geometry: Geometry,
    *,
    svg: str,
    base: Image | Sequence[float] | None = None,
    state: str | Mapping[str, float] | None = None,
    mirror: bool = False,
    region: str | None = None,
    width: int | None = None,
    height: int | None = None,
    uv: str = "uv",
) -> tuple[Image, dict[str, Any]]:
    """Paint makeup on a face as it looks from the front: eyeshadow, blush, lip colour, freckles, a tattoo.

    `svg` is what goes inside an `<svg>`, drawn over the front view in metres, y up and x above 0 on the character's
    left, as `layer_strip` takes its points: `<circle cx=".03" cy=".05" r=".008" fill="#e8605a"/>`. The grid of
    `kata.render(..., look={"grid": True})` counts millimetres; put `<g transform="scale(.001)">` around what is
    written in those. The result is a picture for the UVs of the geometry, for `open_pbr.base_color`: over `base`, a
    picture or an sRGB colour, or transparent without one. The drawing goes on what faces the front and is seen from
    there, and fades out where the surface turns away.

    `state` paints on the geometry in one of its states: `"eye.blink"` for eyeshadow, which then lies right on the shut
    lid and folds away with it when the eye opens, or several by weight, `{"eye.blink": 0.5}`. `mirror` draws what is on
    the character's left on the right too. `region` keeps to one region of faces, such as `lips`. The picture is as
    large as `base`, or 2048 pixels each way.

    The report has `landed`, how much of the drawing is on the surface, 0 to 1, whatever the `region`. A warning says
    when that is little.

    See also: `layer.layer_strip` for lines with an edge, `image_composite` to put several on one another.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[-.01, 0, 0], [.01, 0, 0], [.01, .02, 0], [-.01, .02, 0]], [0, 1, 2, 3], 4)
    >>> g = g.replace(corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]})
    >>> spot = '<circle cx=".005" cy=".015" r=".003" fill="#ff0000"/>'
    >>> image, report = paint(g, svg=spot, base=[1, 1, 1], width=40, height=40)
    >>> image.pixels[10, 30].tolist(), image.pixels[30, 30].tolist()
    ([255, 0, 0, 255], [255, 255, 255, 255])
    """
    size = base.pixels.shape[1::-1] if isinstance(base, Image) else (_PAINTED, _PAINTED)
    width, height = (own if given is None else given for own, given in zip(size, (width, height), strict=True))
    _check_positive_size(width, height)
    if isinstance(base, Image) and (width, height) != size:
        message = f"base is {size[0]} by {size[1]} pixels; leave width and height out to paint on it"
        raise ValueError(message)
    points = np.asarray(geometry.point["position"], dtype=np.float64) + packing.in_state(geometry, state or {})
    faces = packing.triangles(geometry)
    normals = np.asarray(native.vertex_normals(points.astype(np.float32), faces), dtype=np.float64)
    mask = _region_face_mask(geometry, region)
    drawing = _Drawing(points, faces, normals[:, 2], _upright(svg), mirror=mirror)
    landed, out = drawing.landed()
    if not landed:
        low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
        message = (
            f"the drawing falls on no surface that faces the front. This geometry is seen from x {low[0]:.3g} to "
            f"{high[0]:.3g} and y {low[1]:.3g} to {high[1]:.3g} metres"
            + (", and drawn from x 0 up with mirror" if mirror else "")
            + '. Over an open eye there is none: draw in a state such as "eye.blink". Around what is written in '
            'millimetres put <g transform="scale(.001)">'
        )
        raise ValueError(message)
    color, shared = drawing.on(geometry, _uv_array(geometry, uv), mask, (width, height))
    seen = np.flatnonzero(color[:, _RGB_CHANNELS] > 0)
    if not len(seen):
        message = f"nothing of the drawing is on region {region!r}"
        raise ValueError(message)
    report: dict[str, Any] = {"landed": round(landed, 4)}
    warnings = []
    if landed < _LANDED:
        warnings.append(f"only {landed:.0%} of the drawing is on the surface where it is seen from the front")
    if out > _SHARED:
        warnings.append(
            f"{out:.0%} of the drawing is at x below 0 and left out, since mirror draws the left side twice"
        )
    if shared and not mirror:
        warnings.append("left and right share their UVs, so what is drawn on one shows on the other too")
    if warnings:
        report["warnings"] = warnings
    rgb = _linear_to_srgb(color[seen, :_RGB_CHANNELS] / color[seen, _RGB_CHANNELS:])
    strokes = _from_unit_float(np.c_[rgb, color[seen, _RGB_CHANNELS:]], np.dtype(np.uint8))
    pixels, space = _ground(base, width, height)
    # Only what the drawing covers changes.
    rows, columns = np.divmod(seen, width)
    under = Image(pixels[rows, columns][None], space)
    pixels[rows, columns] = _composite_pixels(under, Image(strokes[None], "srgb"), "over", 1.0, None)[0]
    return Image(pixels, space), report


@register(id="image_pack")
def image_pack(  # noqa: PLR0913
    r: Image | None = None,
    g: Image | None = None,
    b: Image | None = None,
    a: Image | None = None,
    *,
    colorspace: str = "linear",
    default: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
) -> Image:
    """Pack single-channel images into an RGB or RGBA Image (`float32` for `linear`, `uint8` for `srgb`).

    >>> import numpy as np
    >>> from kata.core.value import Image
    >>> rough = Image(np.full((2, 4), 0.5, dtype=np.float32), "linear")
    >>> packed = image_pack(g=rough, default=(1.0, 0.0, 0.0))
    >>> packed.pixels.shape, packed.pixels[0, 0].tolist(), packed.colorspace
    ((2, 4, 3), [1.0, 0.5, 0.0], 'linear')
    """
    _check_colorspace(colorspace)
    defaults = _parse_pack_defaults(default)
    extracted, shape = _collect_pack_planes((("r", r), ("g", g), ("b", b), ("a", a)), colorspace)
    channel_count = _RGB_CHANNELS if a is None and len(defaults) == _RGB_CHANNELS else _RGBA_CHANNELS
    if len(defaults) == _RGB_CHANNELS:
        defaults.append(1.0)
    names = ("r", "g", "b", "a")[:channel_count]
    planes = [
        extracted[name] if name in extracted else np.full(shape, defaults[idx], dtype=np.float32)
        for idx, name in enumerate(names)
    ]
    stacked = np.stack(planes, axis=-1).astype(np.float32)
    target_dtype = np.dtype(np.uint8) if colorspace == "srgb" else np.dtype(np.float32)
    return Image(_from_unit_float(stacked, target_dtype), colorspace)


@register(id="uv_mask")
def uv_mask(
    geometry: Geometry,
    *,
    width: int,
    height: int,
    uv: str = "uv",
    region: str | None = None,
) -> Image:
    """Rasterize a geometry's UV islands (or one named face region) into a linear `uint8` `(height, width)` mask.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4
    ... ).replace(corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]})
    >>> m = uv_mask(g, width=4, height=4)
    >>> m.pixels.shape, int(m.pixels.min()), int(m.pixels.max()), m.colorspace
    ((4, 4), 255, 255, 'linear')
    """
    _check_positive_size(width, height)
    uvs = _uv_array(geometry, uv)
    face_mask = _region_face_mask(geometry, region)
    tris = uv_kernels.uv_corner_triangles(uvs, geometry.face["size"], face_mask)
    mask = native.uv_mask(uvs, tris, width, height)
    return Image(mask, "linear")


@register(id="uv_bleed")
def uv_bleed(
    image: Image,
    geometry: Geometry,
    *,
    pixels: int = 8,
    stitch_seams: bool = True,
    uv_set: str = "uv",
) -> tuple[Image, dict[str, Any]]:
    """Dilate UV island boundaries into empty gutters and optionally sample across 3D welded seams.

    Rasterizes the island mask from `geometry.corner[uv_set]`, dilates island pixels outward by `pixels`
    via exact Voronoi copy, and when `stitch_seams=True` samples across corresponding 3D welded seam edges
    into opposing island gutters to prevent seam lines under mipmapping. Preserves `image.colorspace`,
    dtype (`uint8`, `uint16` or `float32`) and channel count.

    >>> import numpy as np
    >>> from kata.core.value import Geometry, Image
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
    ...     corner={"uv": [[0.25, 0.75], [0.75, 0.75], [0.75, 0.25], [0.25, 0.25]]}
    ... )
    >>> px = np.zeros((4, 4, 3), dtype=np.uint8)
    >>> px[1:3, 1:3] = [255, 10, 20]
    >>> out, report = uv_bleed(Image(px, "srgb"), g, pixels=2)
    >>> out.pixels[0, 0].tolist(), out.pixels.dtype.name, report["dilated_pixels"] > 0
    ([255, 10, 20], 'uint8', True)
    """
    _check_colorspace(image.colorspace)
    if not _is_strict_int(pixels) or pixels < 0:
        message = f"pixels must be a nonnegative integer, got {pixels!r}"
        raise ValueError(message)
    _check_uv_set_name(uv_set)
    arr = image.pixels
    if arr.ndim not in (_NDIM_2D, _NDIM_3D):
        message = f"image needs shape (H, W) or (H, W, C); got {arr.shape}"
        raise ValueError(message)
    if arr.dtype not in _BLEED_DTYPES:
        message = f"image has unsupported dtype {arr.dtype}; expected uint8, uint16 or float32"
        raise ValueError(message)
    if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
        message = "image contains non-finite values"
        raise ValueError(message)

    height, width = int(arr.shape[0]), int(arr.shape[1])
    _check_positive_size(width, height)
    uvs = _uv_array(geometry, uv_set)
    tris = uv_kernels.uv_corner_triangles(uvs, geometry.face["size"], None)
    bled, report = uv_kernels.uv_bleed_seams(
        arr.astype(np.float32),
        tris,
        geometry.face["size"],
        geometry.corner["point"],
        uvs,
        radius=int(pixels),
        stitch_seams=bool(stitch_seams),
    )
    report["uv_set"] = uv_set
    return Image(_restore_bleed_dtype(bled, arr.dtype), image.colorspace), report


@query(id="uv_template")
def uv_template(  # noqa: PLR0913
    geometry: Geometry,
    *,
    width: int,
    height: int,
    uv: str = "uv",
    region: str | None = None,
    line_color: Sequence[float] = (0.1, 0.1, 0.1, 1.0),
    fill_color: Sequence[float] = (0.85, 0.85, 0.85, 1.0),
    background: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
) -> Image:
    """Render an inspection UV wireframe template over optional island fill into an sRGB RGBA8 Image.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4
    ... ).replace(corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]})
    >>> tpl = uv_template(g, width=8, height=8)
    >>> tpl.pixels.shape, tpl.pixels.dtype.name, tpl.colorspace
    ((8, 8, 4), 'uint8', 'srgb')
    """
    _check_positive_size(width, height)
    uvs = _uv_array(geometry, uv)
    face_mask = _region_face_mask(geometry, region)
    sizes = geometry.face["size"]
    tris = uv_kernels.uv_corner_triangles(uvs, sizes, face_mask)
    edges = _polygon_corner_edges(sizes, face_mask)
    line_u8 = _rgba_u8(line_color, "line_color")
    fill_u8 = _rgba_u8(fill_color, "fill_color")
    bg_u8 = _rgba_u8(background, "background")
    fill_mask = native.uv_mask(uvs, tris, width, height) if fill_u8[3] > 0 else None
    rgba = native.uv_wireframe(
        uvs,
        edges,
        width,
        height,
        line_color=line_u8,
        background=bg_u8,
        fill_mask=fill_mask,
        fill_color=fill_u8 if fill_mask is not None else None,
    )
    return Image(rgba, "srgb")


_UV_MATCH_MODES = frozenset({"auto", "id", "topology"})


def _uv_columns(geometry: Geometry) -> list[str]:
    cols = [
        name
        for name in sorted(geometry.corner)
        if name == "uv" or (name.startswith("uv") and len(name) > len("uv") and name[2:].isdigit())
    ]
    if "uv" in cols:
        cols.remove("uv")
        cols.insert(0, "uv")
    return cols


def _cyclic_corner_offset(dst_pids: list[int], src_pids: list[int]) -> int | None:
    size = len(dst_pids)
    if len(src_pids) != size or size == 0:
        return None
    first = dst_pids[0]
    for shift in range(size):
        if src_pids[shift] == first and all(src_pids[(shift + k) % size] == dst_pids[k] for k in range(size)):
            return shift
    return None


def _unique_face_row_map(face_ids: NDArray[np.uint64]) -> tuple[dict[int, int] | None, str | None]:
    row_map: dict[int, int] = {}
    for row, fid in enumerate(face_ids):
        key = int(fid)
        if key in row_map:
            return None, f"duplicate face ID {key} in uv_source"
        row_map[key] = row
    return row_map, None


def _map_face_corners_by_id(
    geometry: Geometry,
    uv_source: Geometry,
    src_face_row: dict[int, int],
) -> tuple[NDArray[np.intp] | None, dict[int, int] | None, str | None]:
    dst_fids = np.asarray(geometry.face["id"], dtype=np.uint64)
    dst_sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    src_sizes = np.asarray(uv_source.face["size"], dtype=np.int64)
    dst_corners = np.asarray(geometry.corner["point"], dtype=np.int64)
    src_corners = np.asarray(uv_source.corner["point"], dtype=np.int64)
    dst_pids = np.asarray(geometry.point["id"], dtype=np.uint64)
    src_pids = np.asarray(uv_source.point["id"], dtype=np.uint64)
    dst_starts = np.cumsum(dst_sizes) - dst_sizes
    src_starts = np.cumsum(src_sizes) - src_sizes

    corner_map = np.empty(len(dst_corners), dtype=np.intp)
    src_pt_to_dst_pt: dict[int, int] = {}
    for df in range(len(dst_fids)):
        sf = src_face_row.get(int(dst_fids[df]))
        if sf is None or int(dst_sizes[df]) != int(src_sizes[sf]):
            return None, None, f"face ID {int(dst_fids[df])} missing or size differs in uv_source"
        d_sz = int(dst_sizes[df])
        d0, s0 = int(dst_starts[df]), int(src_starts[sf])
        d_pts = dst_corners[d0 : d0 + d_sz]
        s_pts = src_corners[s0 : s0 + d_sz]
        shift = _cyclic_corner_offset([int(dst_pids[p]) for p in d_pts], [int(src_pids[p]) for p in s_pts])
        if shift is None:
            return None, None, f"face ID {int(dst_fids[df])} corner point IDs or winding differ"
        for k in range(d_sz):
            src_local = (shift + k) % d_sz
            corner_map[d0 + k] = s0 + src_local
            src_pt_to_dst_pt[int(s_pts[src_local])] = int(d_pts[k])
    return corner_map, src_pt_to_dst_pt, None


def _match_corners_by_id(
    geometry: Geometry,
    uv_source: Geometry,
) -> tuple[NDArray[np.intp] | None, dict[int, int] | None, str | None]:
    has_ids = all("id" in table for table in (geometry.face, uv_source.face, geometry.point, uv_source.point))
    if not has_ids:
        return None, None, "missing stable point['id'] or face['id'] columns"
    if len(geometry.face["id"]) != len(uv_source.face["id"]):
        return None, None, f"face count differs ({len(geometry.face['id'])} vs {len(uv_source.face['id'])})"
    if len(geometry.corner["point"]) != len(uv_source.corner["point"]):
        return None, None, f"corner count differs ({len(geometry.corner['point'])} vs {len(uv_source.corner['point'])})"
    src_face_row, dup_err = _unique_face_row_map(np.asarray(uv_source.face["id"], dtype=np.uint64))
    if src_face_row is None:
        return None, None, dup_err
    return _map_face_corners_by_id(geometry, uv_source, src_face_row)


def _topology_mismatch_reason(geometry: Geometry, uv_source: Geometry) -> str | None:
    dst_pts = len(geometry.point["position"])
    src_pts = len(uv_source.point["position"])
    if dst_pts != src_pts:
        return f"point count differs ({dst_pts} vs {src_pts})"
    dst_sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    src_sizes = np.asarray(uv_source.face["size"], dtype=np.int64)
    if len(dst_sizes) != len(src_sizes):
        return f"face count differs ({len(dst_sizes)} vs {len(src_sizes)})"
    if not np.array_equal(dst_sizes, src_sizes):
        return "polygon face sizes differ"
    dst_corners = np.asarray(geometry.corner["point"], dtype=np.int64)
    src_corners = np.asarray(uv_source.corner["point"], dtype=np.int64)
    if not np.array_equal(dst_corners, src_corners):
        return "corner vertex indices or polygon winding differ"
    return None


def _extract_seam_pairs(
    uv_source: Geometry,
    src_pt_to_dst_pt: dict[int, int] | None,
) -> set[tuple[int, int]]:
    src_edges = np.asarray(uv_source.edge["point"], dtype=np.int64)
    src_seams = np.asarray(uv_source.edge["seam"], dtype=bool)
    seam_pairs: set[tuple[int, int]] = set()
    for (u_raw, v_raw), is_seam in zip(src_edges, src_seams, strict=True):
        if not bool(is_seam):
            continue
        u = src_pt_to_dst_pt.get(int(u_raw)) if src_pt_to_dst_pt is not None else int(u_raw)
        v = src_pt_to_dst_pt.get(int(v_raw)) if src_pt_to_dst_pt is not None else int(v_raw)
        if u is not None and v is not None:
            seam_pairs.add((u, v) if u <= v else (v, u))
    return seam_pairs


def _write_seam_edges(geometry: Geometry, seam_pairs: set[tuple[int, int]]) -> dict[str, Any]:
    if "point" not in geometry.edge or len(geometry.edge["point"]) == 0:
        if not seam_pairs:
            return {}
        ordered = sorted(seam_pairs)
        out_edges: dict[str, Any] = {
            "point": np.asarray(ordered, dtype=np.uint32),
            "seam": np.ones(len(ordered), dtype=bool),
        }
        for col, arr in geometry.edge.items():
            if col not in ("point", "seam"):
                out_edges[col] = np.zeros((len(ordered), *arr.shape[1:]), dtype=arr.dtype)
        return out_edges

    existing_pts = np.asarray(geometry.edge["point"], dtype=np.int64)
    existing_keys = [(int(u), int(v)) if u <= v else (int(v), int(u)) for u, v in existing_pts]
    added = sorted(seam_pairs - set(existing_keys))
    all_pts = (
        np.concatenate([existing_pts, np.asarray(added, dtype=np.int64)], axis=0).astype(np.uint32)
        if added
        else existing_pts.astype(np.uint32)
    )
    out_edges = {
        "point": all_pts,
        "seam": np.array([key in seam_pairs for key in existing_keys + added], dtype=bool),
    }
    for col, arr in geometry.edge.items():
        if col not in ("point", "seam"):
            out_edges[col] = (
                np.concatenate([arr, np.zeros((len(added), *arr.shape[1:]), dtype=arr.dtype)], axis=0) if added else arr
            )
    return out_edges


def _merge_seams(
    geometry: Geometry,
    uv_source: Geometry,
    src_pt_to_dst_pt: dict[int, int] | None,
) -> tuple[dict[str, Any], int]:
    if "seam" not in uv_source.edge or "point" not in uv_source.edge:
        return {}, 0
    seam_pairs = _extract_seam_pairs(uv_source, src_pt_to_dst_pt)
    return _write_seam_edges(geometry, seam_pairs), len(seam_pairs)


def _validate_uv_source_columns(uv_source: Geometry) -> list[str]:
    uv_cols = _uv_columns(uv_source)
    if not uv_cols:
        message = "uv_source has no corner UV columns ('uv', 'uv1', ...)"
        raise ValueError(message)
    for col in uv_cols:
        arr = np.asarray(uv_source.corner[col], dtype=np.float32)
        if arr.ndim != _NDIM_2D or arr.shape[1] != _UV_COMPONENTS or not bool(np.all(np.isfinite(arr))):
            message = f"uv_source corner[{col!r}] must be finite with shape (C, 2); got {arr.shape}"
            raise ValueError(message)
    return uv_cols


def _resolve_uv_match(
    geometry: Geometry,
    uv_source: Geometry,
    match: str,
) -> tuple[str, NDArray[np.intp] | None, dict[int, int] | None]:
    if match == "id":
        corner_map, src_pt_to_dst_pt, err = _match_corners_by_id(geometry, uv_source)
        if corner_map is None:
            message = f"apply_uv (match='id') failed: {err}"
            raise ValueError(message)
        return "id", corner_map, src_pt_to_dst_pt
    if match == "topology":
        err = _topology_mismatch_reason(geometry, uv_source)
        if err is not None:
            message = f"apply_uv (match='topology') failed: {err}"
            raise ValueError(message)
        return "topology", None, None

    corner_map, src_pt_to_dst_pt, id_err = _match_corners_by_id(geometry, uv_source)
    if corner_map is not None:
        return "id", corner_map, src_pt_to_dst_pt
    topo_err = _topology_mismatch_reason(geometry, uv_source)
    if topo_err is not None:
        message = (
            f"apply_uv could not match uv_source to geometry: ID match failed ({id_err}) "
            f"and topology match failed ({topo_err})"
        )
        raise ValueError(message)
    return "topology", None, None


@register(id="apply_uv", point_sources=points_from("geometry"))
def apply_uv(
    geometry: Geometry,
    uv_source: Geometry,
    *,
    match: str = "auto",
    copy_seams: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Transfer corner UV sets (and optional edge seams) from `uv_source` onto `geometry` non-destructively.

    Matches polygons by stable `(face["id"], point["id"])` when preserved (for example across USD round-trips),
    or by exact polygon topology/winding when an external tool stripped custom IDs. Preserves all upstream
    positions, IDs, skin weights, morphs, regions, normals, and metadata bit-for-bit.

    >>> from kata.core.value import Geometry
    >>> base = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4, point_ids=[10, 11, 12, 13], face_ids=[5]
    ... )
    >>> unwrapped = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
    ...     corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    ... )
    >>> out, report = apply_uv(base, unwrapped)
    >>> report["matched_by"], report["uv_sets"], out.point["id"].tolist()
    ('topology', ['uv'], [10, 11, 12, 13])
    """
    if match not in _UV_MATCH_MODES:
        message = f"unknown match mode {match!r}; expected 'auto', 'id', or 'topology'"
        raise ValueError(message)
    uv_cols = _validate_uv_source_columns(uv_source)
    matched_by, corner_map, src_pt_to_dst_pt = _resolve_uv_match(geometry, uv_source, match)

    corner_updates = {
        col: (
            np.asarray(uv_source.corner[col], dtype=np.float32)[corner_map]
            if corner_map is not None
            else np.asarray(uv_source.corner[col], dtype=np.float32)
        )
        for col in uv_cols
    }
    edge_updates, copied_seams = _merge_seams(geometry, uv_source, src_pt_to_dst_pt) if copy_seams else ({}, 0)
    out = _replace_uv(geometry, corner_updates, edge_updates or None)
    return out, {"matched_by": matched_by, "uv_sets": uv_cols, "copied_seams": copied_seams}


_UNWRAP_METHODS = frozenset({"slim", "bff", "lscm", "cylindrical"})
_PACK_ROTATIONS = frozenset({"none", "cardinal", "free"})
_PACK_ALIGNS = frozenset({"upright_y", "min_bbox", "keep"})
_RECTIFY_AXES = frozenset({"longest", "3d_y", "edge_loop"})
_RECTIFY_SPACINGS = frozenset({"arc_length", "uniform"})
_PROJECT_MODES = frozenset({"frontal_ortho", "cylindrical", "surface_root"})
_MAX_UNWRAP_MARGIN = 0.25
_MIN_PACK_GRID = 64
_MAX_PACK_GRID = 2048


def _geometry_regions(geometry: Geometry) -> dict[str, NDArray[np.bool_]]:
    return {
        col.removeprefix(selection.REGION_PREFIX): np.asarray(arr, dtype=bool)
        for col, arr in sorted(geometry.face.items())
        if col.startswith(selection.REGION_PREFIX)
    }


def _check_margin(margin: float) -> float:
    if (
        isinstance(margin, bool | np.bool_)
        or not isinstance(margin, int | float | np.integer | np.floating)
        or not math.isfinite(float(margin))
        or not 0.0 <= float(margin) < _MAX_UNWRAP_MARGIN
    ):
        message = f"margin must be finite and in [0.0, {_MAX_UNWRAP_MARGIN}), got {margin!r}"
        raise ValueError(message)
    return float(margin)


def _check_grid_size(grid_size: int) -> int:
    if not _is_strict_int(grid_size) or not _MIN_PACK_GRID <= int(grid_size) <= _MAX_PACK_GRID:
        message = f"grid_size must be an integer in [{_MIN_PACK_GRID}, {_MAX_PACK_GRID}], got {grid_size!r}"
        raise ValueError(message)
    return int(grid_size)


def _check_uv_set_name(uv_set: str) -> None:
    if not uv_set or uv_set == "point":
        message = f"uv_set must be a non-empty corner column name other than 'point', got {uv_set!r}"
        raise ValueError(message)


def _normalize_region_weights(
    region_weights: Mapping[str, float] | None,
    regions: Mapping[str, NDArray[np.bool_]],
) -> dict[str, float] | None:
    if region_weights is None:
        return None
    normalized: dict[str, float] = {}
    for raw_name, raw_weight in region_weights.items():
        name = str(raw_name).removeprefix(selection.REGION_PREFIX)
        if name not in regions:
            message = f"unknown region {raw_name!r} in region_weights; available: {sorted(regions)}"
            raise ValueError(message)
        if isinstance(raw_weight, bool | np.bool_) or not isinstance(
            raw_weight, int | float | np.integer | np.floating
        ):
            message = f"region weight for {raw_name!r} must be a positive number, got {raw_weight!r}"
            raise TypeError(message)
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight <= 0.0:
            message = f"region weight for {raw_name!r} must be finite and > 0, got {raw_weight!r}"
            raise ValueError(message)
        normalized[name] = weight
    return normalized


def _existing_seam_pairs(geometry: Geometry) -> set[tuple[int, int]]:
    if "seam" not in geometry.edge or "point" not in geometry.edge:
        return set()
    pts = np.asarray(geometry.edge["point"], dtype=np.int64)
    flags = np.asarray(geometry.edge["seam"], dtype=bool)
    pairs: set[tuple[int, int]] = set()
    for (u_raw, v_raw), is_seam in zip(pts, flags, strict=True):
        if bool(is_seam) and int(u_raw) != int(v_raw):
            u, v = int(u_raw), int(v_raw)
            pairs.add((u, v) if u < v else (v, u))
    return pairs


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_)


def _resolve_explicit_seams(geometry: Geometry, seams: str | Sequence[str | Sequence[int]]) -> set[tuple[int, int]]:
    if "id" not in geometry.point:
        message = "explicit seams require point['id'] on geometry"
        raise ValueError(message)
    row_lookup = packing.rows_by_id(geometry.point["id"])
    resolved: set[tuple[int, int]] = set()
    for idx, pair in enumerate(selection.edge_ids(geometry, seams, label="seams")):
        if len(pair) != _UV_COMPONENTS:
            message = f"seams[{idx}] must be a [point_id_a, point_id_b] pair, got length {len(pair)}"
            raise ValueError(message)
        pid_a, pid_b = pair[0], pair[1]
        if not _is_strict_int(pid_a) or not _is_strict_int(pid_b):
            message = f"seams[{idx}] point IDs must be integers"
            raise TypeError(message)
        rows_a = row_lookup.get(int(pid_a))
        rows_b = row_lookup.get(int(pid_b))
        if rows_a is None or rows_b is None:
            message = f"seams[{idx}] references unknown point ID ({pid_a}, {pid_b})"
            raise ValueError(message)
        if len(rows_a) > 1 or len(rows_b) > 1:
            dup_id = int(pid_a) if len(rows_a) > 1 else int(pid_b)
            message = f"seams[{idx}] references ambiguous duplicate point ID {dup_id}"
            raise ValueError(message)
        u, v = rows_a[0], rows_b[0]
        if u == v:
            message = f"seams[{idx}] endpoints must be distinct points, got {pid_a}"
            raise ValueError(message)
        resolved.add((u, v) if u < v else (v, u))
    return resolved


def _parse_uv_bounds(uv_bounds: Sequence[float] | None) -> tuple[float, float, float, float] | None:
    if uv_bounds is None:
        return None
    if isinstance(uv_bounds, str | bytes | bytearray) or len(uv_bounds) != _RGBA_CHANNELS:
        message = f"uv_bounds must be a 4-element [u0, v0, u1, v1] sequence, got {uv_bounds!r}"
        raise ValueError(message)
    u0, v0, u1, v1 = (float(x) for x in uv_bounds)
    if not all(math.isfinite(x) for x in (u0, v0, u1, v1)):
        message = f"uv_bounds values must be finite, got {uv_bounds!r}"
        raise ValueError(message)
    if not (u0 < u1 and v0 < v1):
        message = f"uv_bounds must satisfy u0 < u1 and v0 < v1, got {uv_bounds!r}"
        raise ValueError(message)
    return (u0, v0, u1, v1)


def _resolve_fill_holes(
    geometry: Geometry,
    *,
    fill_holes: bool | str | Sequence[str],
) -> tuple[bool, set[tuple[int, int]] | None]:
    if isinstance(fill_holes, bool | np.bool_):
        return bool(fill_holes), None
    if isinstance(fill_holes, str | Sequence):
        if not fill_holes:
            return False, None
        return True, _resolve_explicit_seams(geometry, fill_holes)
    message = f"fill_holes must be bool or sequence of edge region names, got {type(fill_holes).__name__}"
    raise TypeError(message)


def _resolve_straighten_seams(
    geometry: Geometry,
    *,
    straighten_seams: bool | str | Sequence[str | Sequence[int]],
) -> tuple[bool, set[tuple[int, int]] | None]:
    if isinstance(straighten_seams, bool | np.bool_):
        return bool(straighten_seams), None
    if isinstance(straighten_seams, str | Sequence):
        if not straighten_seams:
            return False, None
        return False, _resolve_explicit_seams(geometry, straighten_seams)
    message = f"straighten_seams must be bool or edge names/pairs, got {type(straighten_seams).__name__}"
    raise TypeError(message)


def _check_stack_offset_u(stack_offset_u: float) -> float:
    if isinstance(stack_offset_u, bool | np.bool_) or not isinstance(
        stack_offset_u, int | float | np.integer | np.floating
    ):
        message = f"stack_offset_u must be an integer tile offset (e.g. 0.0, 1.0, -1.0), got {stack_offset_u!r}"
        raise TypeError(message)
    val = float(stack_offset_u)
    if not math.isfinite(val) or not val.is_integer():
        message = f"stack_offset_u must be an exact integer tile offset (e.g. 0.0, 1.0, -1.0), got {stack_offset_u!r}"
        raise ValueError(message)
    return val


def _normalize_stack_spec(
    stack: Literal["mirror"] | Sequence[Sequence[str]] | None,
) -> tuple[bool, list[list[str]] | None]:
    if stack is None:
        return False, None
    if isinstance(stack, str):
        if stack != "mirror":
            message = f"unknown stack mode {stack!r}; expected 'mirror' or a sequence of name groups"
            raise ValueError(message)
        return True, None
    if isinstance(stack, bytes | bytearray) or not isinstance(stack, Sequence):
        message = f"stack must be 'mirror', a sequence of name groups, or None; got {type(stack).__name__}"
        raise TypeError(message)
    prefix = selection.REGION_PREFIX
    groups: list[list[str]] = []
    for idx, raw_group in enumerate(stack):
        if isinstance(raw_group, str | bytes | bytearray) or not isinstance(raw_group, Sequence):
            message = f"stack[{idx}] must be a sequence of part or region names, got {raw_group!r}"
            raise TypeError(message)
        names = [str(name).removeprefix(prefix) for name in raw_group]
        if len(names) < _UV_COMPONENTS:
            message = f"stack[{idx}] must contain at least 2 names (leader + follower), got {raw_group!r}"
            raise ValueError(message)
        groups.append(names)
    return False, groups


@register(id="uv_unwrap")
def uv_unwrap(  # noqa: PLR0913
    geometry: Geometry,
    *,
    method: Literal["slim", "bff", "lscm", "cylindrical"] = "slim",
    seams: str | Sequence[str | Sequence[int]] | None = None,
    margin: float = 0.004,
    rotation: Literal["none", "cardinal", "free"] | None = None,
    align: Literal["upright_y", "min_bbox", "keep"] = "min_bbox",
    equalize_scale: bool = True,
    iterations: int = 20,
    grid_size: int = 512,
    uv_set: str = "uv",
    fill_holes: bool | str | Sequence[str] = False,
    straighten_seams: bool | str | Sequence[str | Sequence[int]] = False,
    align_axis: Sequence[float] | str | None = None,
    symmetric: bool = False,
    uv_bounds: Sequence[float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Unwrap (unfold) polygon islands into flip-free, non-overlapping `[0, 1]^2` corner UVs.

    Cuts along existing `edge["seam"]` flags merged with any optional explicit `seams` (names of lines, or pairs of
    stable point IDs), parameterizes each topological-disk island via SLIM (Symmetric Dirichlet with analytic flip-free
    line search), BFF, LSCM, or `"cylindrical"` (harmonic constant-U meridians with tangent-orthogonal least-squares V
    for tapered tubular shells without splitting at 3-/5-poles) with automatic Tutte convex-disk fallback, orients
    islands via `align` or arbitrary 3D `align_axis` (`"+y"`, `"+z"`, `"principal"`, or a 3D vector mapped to `-V`),
    equalizes texel density across islands when `equalize_scale=True`, and packs exact concave island footprints into
    `[0, 1]^2` or `uv_bounds` `[u0, v0, u1, v1]` on a `grid_size` bitmap grid. Optional `fill_holes` temporarily caps
    interior holes during unwrap and strips the cap faces afterward; `straighten_seams` pins selected seam or midline
    polylines straight with flip-free Symmetric Dirichlet relaxation (compatible with interior extraordinary poles);
    `symmetric=True` enforces bilateral mirror symmetry about `u = 0.5` (`.L` on `u > 0.5`, `.R` mirrored on
    `u < 0.5`). Preserves polygons (quads and ngons) and all upstream columns bit-for-bit, modifying only
    `corner[uv_set]` (dropping stale `corner["tangent"]` when replacing primary `uv`, and updating `edge["seam"]` when
    explicit `seams` are supplied).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> unwrapped, report = uv_unwrap(g)
    >>> report["islands"], report["flipped_triangles"], report["uv_set"]
    (1, 0, 'uv')
    """
    if method not in _UNWRAP_METHODS:
        message = f"unknown unwrap method {method!r}; expected one of {sorted(_UNWRAP_METHODS)}"
        raise ValueError(message)
    if rotation is not None and rotation not in _PACK_ROTATIONS:
        message = f"unknown pack rotation {rotation!r}; expected one of {sorted(_PACK_ROTATIONS)}"
        raise ValueError(message)
    if align not in _PACK_ALIGNS:
        message = f"unknown align {align!r}; expected one of {sorted(_PACK_ALIGNS)}"
        raise ValueError(message)
    margin_f = _check_margin(margin)
    if not _is_strict_int(iterations) or int(iterations) < 0:
        message = f"iterations must be a nonnegative integer, got {iterations!r}"
        raise ValueError(message)
    grid_i = _check_grid_size(grid_size)
    _check_uv_set_name(uv_set)

    fill_flag, allowed_hole_edges = _resolve_fill_holes(geometry, fill_holes=fill_holes)
    straighten_all, straighten_edges = _resolve_straighten_seams(geometry, straighten_seams=straighten_seams)
    parsed_bounds = _parse_uv_bounds(uv_bounds)
    if align_axis is not None:
        uv_kernels.resolve_align_axis(np.asarray(geometry.point["position"], dtype=np.float64), align_axis)

    seam_pairs = _existing_seam_pairs(geometry)
    edge_updates: dict[str, Any] = {}
    if seams is not None:
        seam_pairs |= _resolve_explicit_seams(geometry, seams)
        edge_updates = _write_seam_edges(geometry, seam_pairs)

    orientation_constrained = (
        method == "cylindrical"
        or straighten_all
        or straighten_edges is not None
        or align_axis is not None
        or bool(symmetric)
    )
    eff_rotation = ("none" if orientation_constrained else "cardinal") if rotation is None else rotation

    use_advanced = orientation_constrained or fill_flag or parsed_bounds is not None
    if not use_advanced:
        seam_array = np.asarray(sorted(seam_pairs), dtype=np.uint32) if seam_pairs else None
        uvs, report = native.uv_unwrap(
            geometry.point["position"],
            geometry.face["size"],
            geometry.corner["point"],
            seam_edges=seam_array,
            method=method,
            margin=margin_f,
            rotation=eff_rotation,
            align=align,
            equalize_scale=bool(equalize_scale),
            iterations=int(iterations),
            grid_size=grid_i,
        )
        report["uv_set"] = uv_set
        out = _replace_uv(geometry, {uv_set: uvs}, edge_updates or None)
        return out, report

    point_ids = (
        np.asarray(geometry.point["id"], dtype=np.uint64)
        if "id" in geometry.point
        else np.arange(len(geometry.point["position"]), dtype=np.uint64)
    )
    options = uv_kernels.UnwrapOptions(
        method=method,
        margin=margin_f,
        rotation=eff_rotation,
        align=align,
        equalize_scale=bool(equalize_scale),
        iterations=int(iterations),
        grid_size=grid_i,
        fill_holes=fill_flag,
        allowed_hole_edges=allowed_hole_edges,
        straighten_edges=straighten_edges,
        straighten_all=straighten_all,
        align_axis=align_axis,
        symmetric=bool(symmetric),
        uv_bounds=parsed_bounds,
    )
    uvs, report = uv_kernels.unwrap_advanced(
        geometry.point["position"],
        point_ids,
        geometry.face["size"],
        geometry.corner["point"],
        seam_edges=seam_pairs,
        options=options,
    )
    report["uv_set"] = uv_set
    out = _replace_uv(geometry, {uv_set: uvs}, edge_updates or None)
    return out, report


@register(id="uv_pack_atlas", point_sources=points_by_output("parts"))
def uv_pack_atlas(  # noqa: PLR0913
    parts: Mapping[str, Geometry] | None = None,
    *,
    docks: Mapping[str, Sequence[float]] | None = None,
    weights: Mapping[str, float] | None = None,
    margin: float = 0.008,
    rotation: Literal["none", "cardinal", "free"] = "none",
    pinned: Sequence[str] = (),
    symmetric: bool = False,
    stack: Literal["mirror"] | Sequence[Sequence[str]] | None = None,
    stack_offset_u: float = 0.0,
    udim: Mapping[str, int] | None = None,
    uv_set: str = "uv",
    grid_size: int = 512,
    **more_parts: Geometry,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Pack multiple parts or named face regions into a shared collision-free `[0, 1]^2` or UDIM atlas.

    Each tile uses a common texel-density scale multiplied by per-part or per-region `weights`.
    Dock boxes `[u0, v0, u1, v1]` are tile-local. Split continuous UV islands before assigning them to
    different docks, tiles or density weights. Pinned islands keep their corner coordinates unless
    `udim` assigns a different tile, in which case only the integer offset changes. Unintended overlaps
    within or between islands, insufficient clearance and zero-area UV islands raise `ValueError`.

    With `symmetric=True`, movable `.L`/`.R` or `_L`/`_R` pairs share a vertical origin and mirrored inner
    edges across tile-local U = 0.5, even when their dimensions differ. Both must be in the same tile.
    Unpaired parts without side suffixes are centered unless pinned or docked.
    With `stack="mirror"` or explicit `stack=[["leader", "follower", ...], ...]`, grouped islands share
    the leader's exact UV footprint (flipping U on `.L`/`.R` mirrors when windings match), with an optional
    `stack_offset_u` shift (for example `1.0` to move stacked followers into the adjacent tile for clean
    high-to-low baking). Returns `(updated_parts, report)` with `utilization`, `min_gap`,
    `texel_density_by_part`, `overlaps`, `stacked_groups`, `stacked_islands`, `stack_offset_u`,
    `udim_tiles`, `islands`, and `flipped_triangles`.

    >>> from kata.core.value import Geometry
    >>> q = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4).replace(
    ...     corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]}
    ... )
    >>> packed, report = uv_pack_atlas({"a": q, "b": q}, margin=0.01)
    >>> report["overlaps"], report["min_gap"] >= 0.01, sorted(packed)
    (0, True, ['a', 'b'])
    """
    _check_uv_set_name(uv_set)
    if rotation not in _PACK_ROTATIONS:
        message = f"unknown pack rotation {rotation!r}; expected one of {sorted(_PACK_ROTATIONS)}"
        raise ValueError(message)
    margin_f = _check_margin(margin)
    grid_i = _check_grid_size(grid_size)
    offset_u_f = _check_stack_offset_u(stack_offset_u)
    stack_mirrors, stack_groups = _normalize_stack_spec(stack)
    norm_stack: str | Sequence[Sequence[str]] | None = "mirror" if stack_mirrors else stack_groups

    if parts is not None and not isinstance(parts, Mapping):
        message = f"parts must be a mapping of name to Geometry, got {type(parts).__name__}"
        raise TypeError(message)
    combined = {str(name): geom for name, geom in (parts or {}).items()}
    if duplicate := combined.keys() & more_parts.keys():
        message = f"duplicate part name {min(duplicate)!r} in parts and keyword arguments"
        raise ValueError(message)
    combined.update(more_parts)
    if not combined:
        message = "uv_pack_atlas requires at least one part"
        raise ValueError(message)

    part_meshes: dict[
        str,
        tuple[
            NDArray[np.float64],
            NDArray[np.int64],
            NDArray[np.intp],
            NDArray[np.float64],
            dict[str, NDArray[np.bool_]],
        ],
    ] = {}
    for name, geom in combined.items():
        if not isinstance(geom, Geometry):
            message = f"parts[{name!r}] must be a Geometry, got {type(geom).__name__}"
            raise TypeError(message)
        uvs = _uv_array(geom, uv_set)
        part_meshes[name] = (
            np.asarray(geom.point["position"], dtype=np.float64),
            np.asarray(geom.face["size"], dtype=np.int64),
            np.asarray(geom.corner["point"], dtype=np.intp),
            uvs.astype(np.float64),
            _geometry_regions(geom),
        )

    prefix = selection.REGION_PREFIX
    norm_docks = None if docks is None else {str(k).removeprefix(prefix): v for k, v in docks.items()}
    norm_weights = None if weights is None else {str(k).removeprefix(prefix): v for k, v in weights.items()}
    norm_pinned = [str(name).removeprefix(prefix) for name in pinned]
    norm_udim = None if udim is None else {str(k).removeprefix(prefix): v for k, v in udim.items()}

    out_uvs, report = uv_kernels.pack_atlas_parts(
        part_meshes,
        docks=norm_docks,
        weights=norm_weights,
        margin=margin_f,
        rotation=rotation,
        pinned=norm_pinned,
        symmetric=bool(symmetric),
        stack=norm_stack,
        stack_offset_u=offset_u_f,
        udim=norm_udim,
        grid_size=grid_i,
    )
    report["uv_set"] = uv_set
    updated = {name: _replace_uv(geom, {uv_set: out_uvs[name]}) for name, geom in combined.items()}
    return updated, report


@register(id="uv_pack")
def uv_pack(  # noqa: PLR0913
    geometry: Geometry,
    *,
    uv_set: str = "uv",
    region_weights: Mapping[str, float] | None = None,
    margin: float = 0.004,
    rotation: Literal["none", "cardinal", "free"] = "cardinal",
    align: Literal["upright_y", "min_bbox", "keep"] = "keep",
    target_texel_density: float | None = None,
    grid_size: int = 512,
    udim: bool = False,
    stack: Literal["mirror"] | Sequence[Sequence[str]] | None = None,
    stack_offset_u: float = 0.0,
) -> tuple[Geometry, dict[str, Any]]:
    """Pack existing UV islands using the 64-bit concave `BitCanvas` packer with region weights, UDIM, and stacking.

    Extracts UV-connected islands from `corner[uv_set]`, optionally applies pre-pack alignment (`align`), scales
    islands by per-region texel density weights (`region_weights`) and/or `target_texel_density`, and packs exact
    concave footprints into `[0, 1]^2` (or multi-tile UDIM `[0, 1]x[0, 1], [1, 2]x[0, 1], ...` when `udim=True`).
    Pass `stack="mirror"` to pair `.L`/`.R` regions or X=0 mirror islands onto shared UV footprints, or explicit
    `stack=[["leader_region", "follower_region", ...]]`, with optional `stack_offset_u` (e.g. `1.0` for baking).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4
    ... ).replace(corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]})
    >>> packed, report = uv_pack(g)
    >>> report["islands"], report["flipped_triangles"], report["udim_tiles"]
    (1, 0, 1)
    """
    _check_uv_set_name(uv_set)
    if rotation not in _PACK_ROTATIONS:
        message = f"unknown pack rotation {rotation!r}; expected one of {sorted(_PACK_ROTATIONS)}"
        raise ValueError(message)
    if align not in _PACK_ALIGNS:
        message = f"unknown align {align!r}; expected one of {sorted(_PACK_ALIGNS)}"
        raise ValueError(message)
    margin_f = _check_margin(margin)
    grid_i = _check_grid_size(grid_size)
    offset_u_f = _check_stack_offset_u(stack_offset_u)
    stack_mirrors, stack_groups = _normalize_stack_spec(stack)
    td: float | None = None
    if target_texel_density is not None:
        if isinstance(target_texel_density, bool | np.bool_) or not isinstance(
            target_texel_density, int | float | np.integer | np.floating
        ):
            message = f"target_texel_density must be a positive number, got {target_texel_density!r}"
            raise TypeError(message)
        td = float(target_texel_density)
        if not math.isfinite(td) or td <= 0.0:
            message = f"target_texel_density must be finite and > 0, got {target_texel_density!r}"
            raise ValueError(message)

    uvs_in = _uv_array(geometry, uv_set)
    regions = _geometry_regions(geometry)
    norm_weights = _normalize_region_weights(region_weights, regions)
    uvs_out, report = native.uv_pack(
        geometry.point["position"],
        geometry.face["size"],
        geometry.corner["point"],
        uvs_in,
        regions=regions or None,
        region_weights=norm_weights,
        margin=margin_f,
        rotation=rotation,
        align=align,
        target_texel_density=td,
        grid_size=grid_i,
        udim=bool(udim),
        stack_mirrors=stack_mirrors,
        stack_groups=stack_groups,
        stack_offset_u=offset_u_f,
    )
    report["uv_set"] = uv_set
    return _replace_uv(geometry, {uv_set: uvs_out}), report


@register(id="uv_rectify")
def uv_rectify(  # noqa: PLR0913
    geometry: Geometry,
    *,
    region: str | None = None,
    uv_set: str = "uv",
    axis: Literal["longest", "3d_y", "edge_loop"] = "longest",
    spacing: Literal["arc_length", "uniform"] = "arc_length",
    preserve_aspect: bool = True,
    handle_tri_tips: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Straighten curved quad strips or grids into axis-aligned UV rectangles using deterministic BFS arc length.

    Optional `region` restricts rectification to one named face region while preserving existing `corner[uv_set]`
    values on unselected faces. Explicitly handles tapered triangle tips attached to quad strips when
    `handle_tri_tips=True`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1.2, 1, 0], [0.2, 1, 0], [1.6, 2, 0], [0.6, 2, 0]],
    ...     [[0, 1, 2, 3], [3, 2, 4, 5]],
    ...     4,
    ... )
    >>> rect, report = uv_rectify(g)
    >>> report["rectified_quads"], report["flipped_triangles"]
    (2, 0)
    """
    _check_uv_set_name(uv_set)
    if axis not in _RECTIFY_AXES:
        message = f"unknown axis {axis!r}; expected one of {sorted(_RECTIFY_AXES)}"
        raise ValueError(message)
    if spacing not in _RECTIFY_SPACINGS:
        message = f"unknown spacing {spacing!r}; expected one of {sorted(_RECTIFY_SPACINGS)}"
        raise ValueError(message)

    face_mask = _region_face_mask(geometry, region)
    existing_uvs = _uv_array(geometry, uv_set) if uv_set in geometry.corner else None
    seam_pairs = _existing_seam_pairs(geometry)
    seam_array = np.asarray(sorted(seam_pairs), dtype=np.uint32) if seam_pairs else None
    uvs_out, report = native.uv_rectify(
        geometry.point["position"],
        geometry.face["size"],
        geometry.corner["point"],
        existing_uvs=existing_uvs,
        selected_faces=face_mask,
        seam_edges=seam_array,
        axis=axis,
        spacing=spacing,
        preserve_aspect=bool(preserve_aspect),
        handle_tri_tips=bool(handle_tri_tips),
    )
    report["uv_set"] = uv_set
    return _replace_uv(geometry, {uv_set: uvs_out}), report


def _project_bounds(
    geometry: Geometry,
    bounds_from: Geometry | Sequence[Geometry] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    sources = (
        [geometry]
        if bounds_from is None
        else ([bounds_from] if isinstance(bounds_from, Geometry) else list(bounds_from))
    )
    if not sources:
        message = "bounds_from must contain at least one Geometry"
        raise ValueError(message)
    arrays = []
    for item in sources:
        if not isinstance(item, Geometry):
            message = f"bounds_from entries must be Geometry, got {type(item).__name__}"
            raise TypeError(message)
        pos = np.asarray(item.point["position"], dtype=np.float64)
        if len(pos) > 0:
            arrays.append(pos)
    if not arrays:
        message = "cannot compute projection bounds from empty geometry"
        raise ValueError(message)
    stacked = np.vstack(arrays)
    return stacked.min(axis=0), stacked.max(axis=0)


def _build_curve_graphs(
    n_points: int,
    edge_points: NDArray[np.int64],
) -> tuple[list[list[int]], list[list[int]], NDArray[np.int64]]:
    adj: list[list[int]] = [[] for _ in range(n_points)]
    undir: list[list[int]] = [[] for _ in range(n_points)]
    in_deg = np.zeros(n_points, dtype=np.int64)
    for u_raw, v_raw in edge_points:
        u, v = int(u_raw), int(v_raw)
        if not (0 <= u < n_points and 0 <= v < n_points):
            message = f"edge ({u}, {v}) references out-of-range point for {n_points} points"
            raise ValueError(message)
        adj[u].append(v)
        undir[u].append(v)
        undir[v].append(u)
        in_deg[v] += 1
    return adj, undir, in_deg


def _propagate_root_owner(start: int, root_slot: int, graph: list[list[int]], owner: NDArray[np.intp]) -> None:
    stack = [start]
    owner[start] = root_slot
    while stack:
        cur = stack.pop()
        for nb in graph[cur]:
            if owner[nb] == -1:
                owner[nb] = root_slot
                stack.append(nb)


def _curve_root_assignments(n_points: int, edge_points: NDArray[np.int64] | None) -> tuple[list[int], NDArray[np.intp]]:
    if edge_points is None or len(edge_points) == 0:
        return list(range(n_points)), np.arange(n_points, dtype=np.intp)
    adj, undir, in_deg = _build_curve_graphs(n_points, edge_points)
    owner = np.full(n_points, -1, dtype=np.intp)
    roots: list[int] = []
    for pt in range(n_points):
        if in_deg[pt] == 0 and owner[pt] == -1:
            roots.append(pt)
            _propagate_root_owner(pt, len(roots) - 1, adj, owner)
    for pt in range(n_points):
        if owner[pt] == -1:
            roots.append(pt)
            _propagate_root_owner(pt, len(roots) - 1, undir, owner)
    return roots, owner


def _project_surface_root(geometry: Geometry, source_surface: Geometry | None) -> tuple[Geometry, dict[str, Any]]:
    if source_surface is None:
        message = "uv_project(mode='surface_root') requires source_surface"
        raise ValueError(message)
    if not isinstance(source_surface, Geometry):
        message = f"source_surface must be a Geometry, got {type(source_surface).__name__}"
        raise TypeError(message)
    if len(source_surface.face.get("size", ())) == 0:
        message = "source_surface has no faces"
        raise ValueError(message)
    surf_uv = _uv_array(source_surface, "uv")
    positions = np.asarray(geometry.point["position"], dtype=np.float32)
    edge_pts = (
        np.asarray(geometry.edge["point"], dtype=np.int64).reshape(-1, _UV_COMPONENTS)
        if "point" in geometry.edge and len(geometry.edge["point"]) > 0
        else None
    )
    roots, owner = _curve_root_assignments(len(positions), edge_pts)
    if not roots:
        empty = np.empty((0, _UV_COMPONENTS), dtype=np.float32)
        return geometry.replace(point={"curve_root_uv": empty}), {
            "mode": "surface_root",
            "attribute": "curve_root_uv",
            "curves": 0,
            "points": 0,
            "max_root_distance_m": 0.0,
            "mean_root_distance_m": 0.0,
        }

    tri_corners = uv_kernels.fan_triangles(source_surface.face["size"])
    root_pos = positions[np.asarray(roots, dtype=np.intp)]
    hits = native.closest_points(
        packing.from_geometry(source_surface),
        root_pos,
        np.arange(len(tri_corners), dtype=np.uint32),
    )
    tri_idx = np.asarray(hits["triangle"], dtype=np.intp)
    bary = np.asarray(hits["barycentric"], dtype=np.float64)
    c0, c1, c2 = tri_corners[tri_idx, 0], tri_corners[tri_idx, 1], tri_corners[tri_idx, 2]
    root_uvs = (
        bary[:, 0:1] * surf_uv[c0].astype(np.float64)
        + bary[:, 1:2] * surf_uv[c1].astype(np.float64)
        + bary[:, 2:3] * surf_uv[c2].astype(np.float64)
    ).astype(np.float32)
    point_uvs = root_uvs[owner]
    dists = np.asarray(hits["distance"], dtype=np.float64)
    return geometry.replace(point={"curve_root_uv": point_uvs}), {
        "mode": "surface_root",
        "attribute": "curve_root_uv",
        "curves": len(roots),
        "points": len(positions),
        "max_root_distance_m": float(dists.max()),
        "mean_root_distance_m": float(dists.mean()),
    }


def _unwrap_cylindrical_seam(corner_uv: NDArray[np.float32], sizes: NDArray[Any]) -> NDArray[np.float32]:
    out = corner_uv.copy()
    cursor = 0
    for sz_raw in sizes:
        sz = int(sz_raw)
        u_slice = out[cursor : cursor + sz, 0]
        if sz > 0 and float(u_slice.max() - u_slice.min()) > _OVERLAY_MID:
            u_slice[u_slice < _OVERLAY_MID] += np.float32(1.0)
        cursor += sz
    return out


@register(id="uv_project", point_sources=points_from("geometry"))
def uv_project(
    geometry: Geometry,
    *,
    mode: Literal["frontal_ortho", "cylindrical", "surface_root"] = "frontal_ortho",
    uv_set: str = "uv2",
    bounds_from: Geometry | Sequence[Geometry] | None = None,
    source_surface: Geometry | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Project deterministic coordinates onto `corner[uv_set]` or sample `point["curve_root_uv"]` from a surface.

    Modes:
    - `"frontal_ortho"`: seam-free orthographic front projection (`corr(X, U) = +1`, `corr(Y, V) = -1`), optionally
      sharing global bounding box from `bounds_from`.
    - `"cylindrical"`: cylindrical projection around `+Y` (`+Y -> -V`, canonical top-left V-down) with seam-aware
      polygon wrap correction.
    - `"surface_root"`: for edge-curve or point geometry + `source_surface`, sample the nearest surface triangle's
      `corner["uv"]` at each curve root and write `point["curve_root_uv"]`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 2, 0]], [0, 1, 2, 3], 4)
    >>> proj, report = uv_project(g, mode="frontal_ortho", uv_set="uv2")
    >>> report["mode"], report["uv_set"], proj.corner["uv2"].shape
    ('frontal_ortho', 'uv2', (4, 2))
    """
    if mode not in _PROJECT_MODES:
        message = f"unknown projection mode {mode!r}; expected one of {sorted(_PROJECT_MODES)}"
        raise ValueError(message)
    if mode == "surface_root":
        return _project_surface_root(geometry, source_surface)

    _check_uv_set_name(uv_set)
    if len(geometry.face.get("size", ())) == 0 or len(geometry.corner.get("point", ())) == 0:
        message = f"uv_project(mode={mode!r}) requires polygon geometry with faces and corners"
        raise ValueError(message)

    lo, hi = _project_bounds(geometry, bounds_from)
    pos = np.asarray(geometry.point["position"], dtype=np.float64)
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    if mode == "frontal_ortho":
        span = float(max(hi[0] - lo[0], hi[1] - lo[1], 1e-8))
        cx = 0.5 * float(lo[0] + hi[0])
        u = 0.5 + (pos[:, 0] - cx) / span
        v = (float(hi[1]) - pos[:, 1]) / span
        corner_uv = np.column_stack([u, v])[corner_pts].astype(np.float32)
        report: dict[str, Any] = {
            "mode": "frontal_ortho",
            "uv_set": uv_set,
            "bounds_min": lo.tolist(),
            "bounds_max": hi.tolist(),
            "span_m": span,
        }
        return _replace_uv(geometry, {uv_set: corner_uv}), report

    cx = 0.5 * float(lo[0] + hi[0])
    cz = 0.5 * float(lo[2] + hi[2])
    span_y = float(max(hi[1] - lo[1], 1e-8))
    u = 0.5 + np.arctan2(pos[:, 0] - cx, pos[:, 2] - cz) / (2.0 * math.pi)
    v = (float(hi[1]) - pos[:, 1]) / span_y
    corner_uv = _unwrap_cylindrical_seam(
        np.column_stack([u, v])[corner_pts].astype(np.float32),
        geometry.face["size"],
    )
    report = {
        "mode": "cylindrical",
        "uv_set": uv_set,
        "bounds_min": lo.tolist(),
        "bounds_max": hi.tolist(),
    }
    return _replace_uv(geometry, {uv_set: corner_uv}), report


@query(id="uv_inspect")
def uv_inspect(
    geometry: Geometry,
    *,
    uv_set: str = "uv",
    region: str | None = None,
    resolution: int = 2048,
    check_symmetry: bool = False,
) -> dict[str, Any]:
    """Inspect a UV channel on any polygon geometry and return quantitative atlas quality metrics.

    Returns `islands`, `utilization`, `overlap_fraction`, `stacked_overlap_fraction`, `unintended_overlap_fraction`,
    `exact_overlap_pairs`, `exact_overlap_px`, `mean_stack_depth`, `flipped_triangles`, `stretch_l2`,
    `stretch_linf`, `anisotropy_p50`, `anisotropy_p95`, `anisotropy_p95_by_region`, `hv_aligned_fraction`,
    `meridian_v_angle_mean_deg`, `meridian_v_angle_p95_deg`, `upright_fraction`, `texel_density_by_region`,
    `out_of_unit_fraction`, `min_border_px`, `min_island_gap`, `min_island_gap_px`, and `seam_exposure`.
    When `check_symmetry=True`, also includes `symmetry` with bilateral `u = 0.5` mirror error, stacked parity,
    and `.L`/`.R` handedness consistency measurements.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4
    ... ).replace(corner={"uv": [[0.1, 0.9], [0.9, 0.9], [0.9, 0.1], [0.1, 0.1]]})
    >>> stats = uv_inspect(g)
    >>> stats["islands"], stats["flipped_triangles"], round(stats["overlap_fraction"], 3)
    (1, 0, 0.0)
    """
    if not _is_strict_int(resolution) or int(resolution) <= 0:
        message = f"resolution must be a positive integer, got {resolution!r}"
        raise ValueError(message)
    uvs = _uv_array(geometry, uv_set)
    face_mask = _region_face_mask(geometry, region)
    regions = _geometry_regions(geometry)
    res_i = int(resolution)
    report = uv_kernels.inspect_polygons(
        geometry.point["position"],
        geometry.face["size"],
        geometry.corner["point"],
        uvs,
        regions=regions,
        face_mask=face_mask,
        resolution=res_i,
    )
    gap = uv_kernels.compute_min_island_gap(
        geometry.point["position"],
        geometry.face["size"],
        geometry.corner["point"],
        uvs,
        face_mask=face_mask,
    )
    report["min_island_gap"] = gap
    report["min_island_gap_px"] = None if gap is None else float(gap * res_i)
    report["seam_exposure"] = uv_kernels.compute_seam_exposure(
        geometry.point["position"],
        geometry.face["size"],
        geometry.corner["point"],
        uvs,
        seam_edges=_existing_seam_pairs(geometry),
        face_mask=face_mask,
    )
    if check_symmetry:
        point_ids = (
            np.asarray(geometry.point["id"], dtype=np.uint64)
            if "id" in geometry.point
            else np.arange(len(geometry.point["position"]), dtype=np.uint64)
        )
        report["symmetry"] = uv_inspect_kernel.compute_uv_symmetry(
            geometry.point["position"],
            point_ids,
            geometry.face["size"],
            geometry.corner["point"],
            uvs,
            face_mask=face_mask,
        )
    return report


_BAKE_LEVELS = ("auto", "point", "corner", "face")
_BAKE_DTYPES: dict[str, np.dtype[Any]] = {
    "uint8": np.dtype(np.uint8),
    "uint16": np.dtype(np.uint16),
    "float32": np.dtype(np.float32),
}


def _face_column_on_corners(geometry: Geometry, attribute: str) -> NDArray[np.float32]:
    return np.repeat(np.asarray(geometry.face[attribute], dtype=np.float32), geometry.face["size"], axis=0)


def _lookup_attribute_column(geometry: Geometry, attribute: str, level: str) -> NDArray[np.float32]:
    if level == "face":
        if attribute not in geometry.face:
            message = f"no face attribute {attribute!r} in geometry; available: {sorted(geometry.face)}"
            raise ValueError(message)
        return _face_column_on_corners(geometry, attribute)
    if level == "corner" or (level == "auto" and attribute != "point" and attribute in geometry.corner):
        if attribute == "point" or attribute not in geometry.corner:
            available = sorted(k for k in geometry.corner if k != "point")
            message = f"no corner attribute {attribute!r} in geometry; available: {available}"
            raise ValueError(message)
        return np.asarray(geometry.corner[attribute], dtype=np.float32)
    if attribute in geometry.point:
        corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
        point_vals = np.asarray(geometry.point[attribute], dtype=np.float32)
        return np.asarray(point_vals[corner_pts], dtype=np.float32)
    if level == "auto" and attribute in geometry.face:
        return _face_column_on_corners(geometry, attribute)
    available = (
        sorted(geometry.point)
        if level == "point"
        else sorted(set(geometry.point) | set(geometry.face) | (set(geometry.corner) - {"point"}))
    )
    prefix = "point" if level == "point" else "point, corner or face"
    message = f"no {prefix} attribute {attribute!r} in geometry; available: {available}"
    raise ValueError(message)


def _resolve_bake_attribute_values(
    geometry: Geometry,
    attribute: str,
    level: str,
) -> NDArray[np.float32]:
    if level not in _BAKE_LEVELS:
        message = f"unknown level {level!r}; expected one of {list(_BAKE_LEVELS)}"
        raise ValueError(message)
    raw = _lookup_attribute_column(geometry, attribute, level)
    if raw.ndim == _NDIM_2D and raw.shape[1] == 1:
        raw = raw[:, 0]
    if raw.ndim != 1 and not (raw.ndim == _NDIM_2D and 1 <= raw.shape[1] <= _RGBA_CHANNELS):
        message = f"attribute {attribute!r} must be scalar or 2..4 channels; got shape {raw.shape}"
        raise ValueError(message)
    if not bool(np.all(np.isfinite(raw))):
        message = f"attribute {attribute!r} contains non-finite values"
        raise ValueError(message)
    return raw.astype(np.float32)


def _parse_bake_background(background: float | Sequence[float], channels: int) -> list[float]:
    if isinstance(background, bool | np.bool_):
        message = "background must be a real number or sequence of real numbers"
        raise TypeError(message)
    if isinstance(background, int | float | np.integer | np.floating):
        val = float(background)
        if not math.isfinite(val):
            message = f"background must be finite, got {background!r}"
            raise ValueError(message)
        return [val] * channels
    items: list[float] = []
    for v in background:
        if isinstance(v, bool | np.bool_) or not isinstance(v, int | float | np.integer | np.floating):
            message = f"background entries must be real numbers, got {type(v).__name__}"
            raise TypeError(message)
        items.append(float(v))
    if any(not math.isfinite(v) for v in items):
        message = "background values must be finite"
        raise ValueError(message)
    if len(items) == 1:
        return items * channels
    if len(items) != channels:
        message = f"background length ({len(items)}) must be 1 or match attribute channels ({channels})"
        raise ValueError(message)
    return items


@register(id="bake_attribute")
def bake_attribute(  # noqa: PLR0913
    geometry: Geometry,
    attribute: str,
    *,
    width: int,
    height: int,
    uv: str = "uv",
    level: Literal["auto", "point", "corner", "face"] = "auto",
    region: str | None = None,
    bleed_radius: int = 8,
    background: float | Sequence[float] = 0.0,
    value_range: Sequence[float] | None = None,
    colorspace: str = "linear",
    dtype: Literal["float32", "uint8", "uint16"] = "uint8",
) -> Image:
    """Rasterize a scalar or multi-channel point, corner or face attribute onto a UV-space `Image`.

    Interpolates `attribute` barycentrically across UV triangles (with optional Voronoi seam dilation via
    `bleed_radius`). A face attribute such as `face["group"]` or `face["region/<name>"]` fills each face with its own
    value. `level="auto"` takes the first of corner, point and face that has the name. Integer `dtype`s store
    `[0, 1]`, so bake IDs as `"float32"` or with `value_range`. Useful for baking `point["ao"]` maps, VRM 1.0
    `outlineWidthMultiplyTexture` from `point["outline_width"]`, or vertex/corner color attributes on CPU.
    See also: `shading.bake_ao`, `texture.uv_mask`, `texture.uv_bleed`.

    >>> import numpy as np
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4
    ... ).replace(point={"outline_width": np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32)},
    ...           corner={"uv": [[0, 0], [1, 0], [1, 1], [0, 1]]})
    >>> img = bake_attribute(g, "outline_width", width=4, height=4, dtype="float32")
    >>> img.pixels.shape, img.colorspace, round(float(img.pixels[0, 3]), 3)
    ((4, 4), 'linear', 0.875)
    """
    _check_positive_size(width, height)
    _check_colorspace(colorspace)
    if dtype not in _BAKE_DTYPES:
        message = f"unknown dtype {dtype!r}; expected one of {sorted(_BAKE_DTYPES)}"
        raise ValueError(message)
    if isinstance(bleed_radius, bool) or bleed_radius < 0:
        message = f"bleed_radius must be a nonnegative integer, got {bleed_radius!r}"
        raise ValueError(message)

    uvs = _uv_array(geometry, uv)
    values = _resolve_bake_attribute_values(geometry, attribute, level)
    channels = 1 if values.ndim == 1 else int(values.shape[1])
    bg = _parse_bake_background(background, channels)

    if value_range is not None:
        lo, hi = _check_pair(value_range, "value_range")
        if hi <= lo:
            message = f"value_range must satisfy lo < hi, got ({lo}, {hi})"
            raise ValueError(message)
        values = ((values.astype(np.float64) - lo) / (hi - lo)).astype(np.float32)

    face_mask = _region_face_mask(geometry, region)
    tris = uv_kernels.uv_corner_triangles(uvs, geometry.face["size"], face_mask)

    baked = native.uv_bake_attribute(
        uvs,
        values,
        tris,
        width,
        height,
        bleed_radius=int(bleed_radius),
        background=bg,
    )
    if colorspace == "srgb":
        if baked.ndim == _NDIM_3D and baked.shape[2] == _RGBA_CHANNELS:
            baked = np.concatenate(
                [_linear_to_srgb(baked[..., :_RGB_CHANNELS]), baked[..., _RGB_CHANNELS:_RGBA_CHANNELS]],
                axis=-1,
            ).astype(np.float32)
        else:
            baked = _linear_to_srgb(baked)
    return Image(_from_unit_float(baked, _BAKE_DTYPES[dtype]), colorspace)


_MIN_THRESHOLD_MASKS = 2
_MAX_SWEEP_ANGLE_DEG = 180.0
_LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)


def _mask_scalar(image: Image, name: str) -> NDArray[np.float32]:
    _check_colorspace(image.colorspace)
    arr = _as_unit_float(image.pixels, name)
    if arr.ndim == _NDIM_2D:
        scalar = arr
    elif arr.ndim == _NDIM_3D and arr.shape[2] == 1:
        scalar = arr[..., 0]
    elif arr.ndim == _NDIM_3D and arr.shape[2] in {_RGB_CHANNELS, _RGBA_CHANNELS}:
        rgb = _srgb_to_linear(arr[..., :_RGB_CHANNELS]) if image.colorspace == "srgb" else arr[..., :_RGB_CHANNELS]
        w_r, w_g, w_b = _LUMA_WEIGHTS
        return np.asarray(w_r * rgb[..., 0] + w_g * rgb[..., 1] + w_b * rgb[..., 2], dtype=np.float32)
    else:
        message = f"{name} must have shape (H, W), (H, W, 1), (H, W, 3), or (H, W, 4); got {arr.shape}"
        raise ValueError(message)
    return _srgb_to_linear(scalar).astype(np.float32) if image.colorspace == "srgb" else scalar.astype(np.float32)


def _resolve_sweep_thresholds(
    count: int,
    thresholds: Sequence[float] | None,
    angles: Sequence[float] | None,
) -> list[float]:
    if thresholds is not None and angles is not None:
        message = "choose either thresholds or angles, not both"
        raise ValueError(message)
    if angles is not None:
        raw = [float(a) for a in angles]
        if len(raw) != count:
            message = f"angles length ({len(raw)}) must match masks length ({count})"
            raise ValueError(message)
        if any(not math.isfinite(a) or a < 0.0 or a > _MAX_SWEEP_ANGLE_DEG for a in raw):
            message = "angles must be finite degrees within [0, 180]"
            raise ValueError(message)
        resolved = [a / _MAX_SWEEP_ANGLE_DEG for a in raw]
    elif thresholds is not None:
        resolved = [float(t) for t in thresholds]
        if len(resolved) != count:
            message = f"thresholds length ({len(resolved)}) must match masks length ({count})"
            raise ValueError(message)
        if any(not math.isfinite(t) or t < 0.0 or t > 1.0 for t in resolved):
            message = "thresholds must be finite values within [0, 1]"
            raise ValueError(message)
    else:
        resolved = [i / (count - 1) for i in range(count)]
    for idx in range(1, count):
        if resolved[idx] <= resolved[idx - 1]:
            message = "sweep thresholds/angles must be strictly increasing"
            raise ValueError(message)
    return resolved


@register(id="bake_threshold_map")
def bake_threshold_map(  # noqa: PLR0913
    masks: Sequence[Image],
    *,
    thresholds: Sequence[float] | None = None,
    angles: Sequence[float] | None = None,
    cutoff: float = 0.5,
    monotonic: Literal["first_shadow", "last_lit"] = "first_shadow",
    mask: Image | None = None,
    bleed_radius: int = 0,
    dtype: Literal["float32", "uint8", "uint16"] = "float32",
) -> tuple[Image, dict[str, Any]]:
    """Bake a linear `[0, 1]` exact-EDT monotonic threshold map from ordered binary sweep masks.

    Computes the exact Felzenszwalb-Huttenlocher $O(HW)$ signed Euclidean distance transform across
    an ordered lit-to-shadow sweep (`masks` with strictly increasing `thresholds` in `[0, 1]` or
    `angles` in `[0, 180]` degrees), interpolates exact zero crossings between consecutive frames,
    and returns `(Image, report)` with monotonicity diagnostics (`non_monotonic_pixels`,
    `flip_count`, `max_flips_per_pixel`). When `mask` is provided, exterior gutter pixels are
    excluded from distance seeds and statistics before optional Voronoi seam dilation via
    `bleed_radius`. Compatible with `kata_toon.shadow_threshold`, which expects the light to
    sweep from the reference frame's front through its right to its back, on a UV chart mirror-symmetric about
    `u = 0.5`.
    See also: `texture.bake_attribute`, `texture.uv_mask`, `texture.uv_bleed`.

    >>> import numpy as np
    >>> from kata.core.value import Image
    >>> m0 = Image(np.ones((4, 4), dtype=np.float32), "linear")
    >>> m1 = Image(np.array([[1, 1, 0, 0]] * 4, dtype=np.float32), "linear")
    >>> m2 = Image(np.zeros((4, 4), dtype=np.float32), "linear")
    >>> img, report = bake_threshold_map([m0, m1, m2], angles=[0, 90, 180])
    >>> img.pixels.shape, img.colorspace, report["non_monotonic_pixels"]
    ((4, 4), 'linear', 0)
    """
    frames = list(masks)
    if len(frames) < _MIN_THRESHOLD_MASKS:
        message = f"bake_threshold_map requires at least 2 masks, got {len(frames)}"
        raise ValueError(message)
    cutoff_f = (
        float(cutoff)
        if not isinstance(cutoff, bool | np.bool_) and isinstance(cutoff, int | float | np.integer | np.floating)
        else float("nan")
    )
    if not math.isfinite(cutoff_f) or not (0.0 <= cutoff_f <= 1.0):
        message = f"cutoff must be a finite float in [0, 1], got {cutoff!r}"
        raise ValueError(message)
    if dtype not in _BAKE_DTYPES:
        message = f"unknown dtype {dtype!r}; expected one of {sorted(_BAKE_DTYPES)}"
        raise ValueError(message)
    if not _is_strict_int(bleed_radius) or int(bleed_radius) < 0:
        message = f"bleed_radius must be a nonnegative integer, got {bleed_radius!r}"
        raise ValueError(message)

    if frames[0].pixels.ndim not in {_NDIM_2D, _NDIM_3D}:
        message = f"masks[0] must be 2D or 3D image pixels; got shape {frames[0].pixels.shape}"
        raise ValueError(message)
    expected_size = frames[0].pixels.shape[:2]
    height, width = int(expected_size[0]), int(expected_size[1])
    _check_positive_size(width, height)

    binary_stack = np.empty((len(frames), height, width), dtype=np.uint8)
    for idx, frame in enumerate(frames):
        if frame.pixels.ndim not in {_NDIM_2D, _NDIM_3D}:
            message = f"masks[{idx}] must be 2D or 3D image pixels; got shape {frame.pixels.shape}"
            raise ValueError(message)
        if frame.pixels.shape[:2] != expected_size:
            message = f"masks[{idx}] shape {frame.pixels.shape[:2]} does not match masks[0] shape {expected_size}"
            raise ValueError(message)
        scalar = _mask_scalar(frame, f"masks[{idx}]")
        binary_stack[idx] = (scalar >= cutoff_f).astype(np.uint8)

    resolved_thresholds = _resolve_sweep_thresholds(len(frames), thresholds, angles)
    island = _mask_2d(mask, (height, width)) if mask is not None else None

    baked, report = native.bake_threshold_map(
        binary_stack,
        resolved_thresholds,
        monotonic=monotonic,
        uv_mask=island,
        bleed_radius=int(bleed_radius),
    )
    return Image(_from_unit_float(baked, _BAKE_DTYPES[dtype]), "linear"), report


_BAKE_MAP_NAMES = frozenset({"normal", "ao", "thickness", "curvature", "bent_normal", "height"})
_TANGENT_SPACE_MAPS = frozenset({"normal", "bent_normal"})
_SUPERSAMPLE_LEVELS = frozenset({1, 2, 4})
_RAMP_INTERPOLATIONS = frozenset({"linear", "smooth", "step"})
_RAMP_STOP_KEYS = frozenset({"at", "color"})
_RAMP_ROW_KEYS = frozenset({"stops", "interpolation"})


def _parse_strict_real(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {value!r}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _check_positive_strict_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or int(value) <= 0:
        message = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(message)
    return int(value)


def _validate_bake_maps_list(maps: Sequence[str]) -> list[str]:
    if isinstance(maps, str | bytes | bytearray) or not isinstance(maps, Sequence):
        message = f"maps must be a non-empty sequence of map names, got {maps!r}"
        raise TypeError(message)
    unique: list[str] = []
    for raw in maps:
        if not isinstance(raw, str) or raw not in _BAKE_MAP_NAMES:
            message = f"unknown bake map {raw!r}; expected one of {sorted(_BAKE_MAP_NAMES)}"
            raise ValueError(message)
        if raw not in unique:
            unique.append(raw)
    if not unique:
        message = "maps must contain at least one map name"
        raise ValueError(message)
    return unique


def _optional_low_normals(geometry: Geometry) -> NDArray[np.float32] | None:
    if "shading_normal" in geometry.corner:
        return np.asarray(geometry.corner["shading_normal"], dtype=np.float32)
    if "normal" in geometry.corner:
        return np.asarray(geometry.corner["normal"], dtype=np.float32)
    if "normal" in geometry.point:
        pts = np.asarray(geometry.corner["point"], dtype=np.intp)
        point_normals = np.asarray(geometry.point["normal"], dtype=np.float32)
        return np.asarray(point_normals[pts], dtype=np.float32)
    return None


def _optional_low_tangents(geometry: Geometry) -> NDArray[np.float32] | None:
    if "tangent" not in geometry.corner:
        return None
    tan = np.asarray(geometry.corner["tangent"], dtype=np.float32)
    if tan.ndim == _NDIM_2D and tan.shape[1] == _RGBA_CHANNELS:
        return tan
    if tan.ndim == _NDIM_2D and tan.shape[1] == _RGB_CHANNELS:
        ones = np.ones((len(tan), 1), dtype=np.float32)
        return np.concatenate([tan, ones], axis=1)
    return None


def _extract_high_mesh(
    high: Geometry | None,
) -> tuple[NDArray[np.float32] | None, NDArray[np.uint32] | None, NDArray[np.float32] | None]:
    if high is None:
        return None, None, None
    if not isinstance(high, Geometry):
        message = f"high must be a Geometry or None, got {type(high).__name__}"
        raise TypeError(message)
    if "position" not in high.point or "point" not in high.corner or len(high.face.get("size", ())) == 0:
        message = "high must be a polygonal geometry with at least one face"
        raise ValueError(message)
    pos = np.asarray(high.point["position"], dtype=np.float32)
    tri_corners = uv_kernels.fan_triangles(high.face["size"])
    corner_pts = np.asarray(high.corner["point"], dtype=np.uint32)
    tris = corner_pts[tri_corners]
    cnorms: NDArray[np.float32] | None = None
    if "shading_normal" in high.corner:
        cnorms = np.asarray(high.corner["shading_normal"], dtype=np.float32)[tri_corners].reshape(-1, _RGB_CHANNELS)
    elif "normal" in high.corner:
        cnorms = np.asarray(high.corner["normal"], dtype=np.float32)[tri_corners].reshape(-1, _RGB_CHANNELS)
    elif "normal" in high.point:
        cnorms = np.asarray(high.point["normal"], dtype=np.float32)[tris].reshape(-1, _RGB_CHANNELS)
    return pos, tris, cnorms


def _merge_bake_occluders(
    occluders: Geometry | Sequence[Geometry],
) -> tuple[NDArray[np.float32] | None, NDArray[np.uint32] | None]:
    items = [occluders] if isinstance(occluders, Geometry) else list(occluders)
    pos_parts: list[NDArray[np.float32]] = []
    tri_parts: list[NDArray[np.uint32]] = []
    offset = 0
    for idx, item in enumerate(items):
        if not isinstance(item, Geometry):
            message = f"occluders[{idx}] must be a Geometry, got {type(item).__name__}"
            raise TypeError(message)
        if "position" not in item.point or len(item.face.get("size", ())) == 0:
            continue
        pos = np.asarray(item.point["position"], dtype=np.float32)
        tris = np.asarray(packing.triangles(item), dtype=np.uint32)
        if len(tris) == 0:
            continue
        pos_parts.append(pos)
        tri_parts.append(tris + np.uint32(offset))
        offset += len(pos)
    if not tri_parts:
        return None, None
    return np.vstack(pos_parts), np.vstack(tri_parts)


def _parse_optional_positive_real(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    parsed = _parse_strict_real(value, name)
    if parsed <= 0.0:
        message = f"{name} must be > 0, got {value!r}"
        raise ValueError(message)
    return parsed


def _parse_optional_nonneg_real(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    parsed = _parse_strict_real(value, name)
    if parsed < 0.0:
        message = f"{name} must be >= 0, got {value!r}"
        raise ValueError(message)
    return parsed


def _check_nonneg_strict_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or int(value) < 0:
        message = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(message)
    return int(value)


def _validate_bake_maps_options(  # noqa: PLR0913
    *,
    width: int,
    height: int,
    uv: str,
    samples: int,
    max_distance_m: float,
    ray_distance_m: float,
    cage_distance_m: float | None,
    bias_m: float | None,
    supersample: int,
    bleed_px: int,
    stitch_seams: bool,
    seed: int,
    dtype: str,
) -> dict[str, Any]:
    width_i = _check_positive_strict_int(width, "width")
    height_i = _check_positive_strict_int(height, "height")
    _check_uv_set_name(uv)
    samples_i = _check_positive_strict_int(samples, "samples")
    max_dist_f = _parse_optional_positive_real(max_distance_m, "max_distance_m")
    ray_dist_f = _parse_optional_positive_real(ray_distance_m, "ray_distance_m")
    cage_dist_f = _parse_optional_positive_real(cage_distance_m, "cage_distance_m")
    bias_f = _parse_optional_nonneg_real(bias_m, "bias_m")
    if not _is_strict_int(supersample) or int(supersample) not in _SUPERSAMPLE_LEVELS:
        message = f"supersample must be 1, 2, or 4, got {supersample!r}"
        raise ValueError(message)
    bleed_i = _check_nonneg_strict_int(bleed_px, "bleed_px")
    if not isinstance(stitch_seams, bool | np.bool_):
        message = f"stitch_seams must be a bool, got {stitch_seams!r}"
        raise TypeError(message)
    seed_i = _check_nonneg_strict_int(seed, "seed")
    if dtype not in _BAKE_DTYPES:
        message = f"unknown dtype {dtype!r}; expected one of {sorted(_BAKE_DTYPES)}"
        raise ValueError(message)
    return {
        "width": width_i,
        "height": height_i,
        "samples": samples_i,
        "max_distance_m": max_dist_f,
        "ray_distance_m": ray_dist_f,
        "cage_distance_m": cage_dist_f,
        "bias_m": bias_f,
        "supersample": int(supersample),
        "bleed_px": bleed_i,
        "stitch_seams": bool(stitch_seams),
        "seed": seed_i,
        "dtype": _BAKE_DTYPES[dtype],
    }


@register(id="bake_maps", parallel=True)
def bake_maps(  # noqa: PLR0913
    geometry: Geometry,
    *,
    maps: Sequence[str] = ("ao",),
    high: Geometry | None = None,
    occluders: Geometry | Sequence[Geometry] = (),
    width: int = 1024,
    height: int = 1024,
    uv: str = "uv",
    samples: int = 32,
    max_distance_m: float = 0.25,
    ray_distance_m: float = 0.05,
    cage_distance_m: float | None = None,
    bias_m: float | None = None,
    supersample: Literal[1, 2, 4] = 1,
    bleed_px: int = 8,
    stitch_seams: bool = True,
    seed: int = 0,
    dtype: Literal["uint8", "uint16", "float32"] = "uint8",
) -> tuple[dict[str, Image], dict[str, Any]]:
    """Bake texel-space high-to-low and geometric texture maps onto a low-poly mesh's primary `[0, 1]^2` UV tile.

    Supported `maps`:
    - `"normal"`: MikkTSpace / OpenGL tangent-space normal map (`0.5 * n + 0.5`, neutral `[0.5, 0.5, 1.0]`).
    - `"ao"`: cosine-weighted stratified hemisphere ambient occlusion (`[0, 1]`, neutral `1.0`).
    - `"thickness"`: inverted-hemisphere ray thickness / subsurface map normalized by `max_distance_m`.
    - `"curvature"`: dihedral mean curvature / cavity map (`0.5` flat, `< 0.5` concave, `> 0.5` convex).
    - `"bent_normal"`: average unoccluded hemisphere direction encoded in tangent space (`0.5 * n + 0.5`).
    - `"height"`: signed displacement from `geometry` to `high` normalized around `0.5` by `ray_distance_m`.

    Ignores `+1.0` U shifted stacked islands so mirrored copies never overwrite the primary tile. Applies optional
    `supersample` (`1`, `2`, or `4`) with vector renormalization and gutter dilation (`bleed_px`, using cross-seam
    stitching for scalar maps when `stitch_seams=True`). Returns `(images_by_map, report)`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4
    ... ).replace(corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]})
    >>> baked, report = bake_maps(g, maps=("ao", "curvature"), width=4, height=4, samples=8, bleed_px=0)
    >>> sorted(baked), baked["ao"].pixels.shape, report["baked_texels"]
    (['ao', 'curvature'], (4, 4), 16)
    """
    map_list = _validate_bake_maps_list(maps)
    opts = _validate_bake_maps_options(
        width=width,
        height=height,
        uv=uv,
        samples=samples,
        max_distance_m=max_distance_m,
        ray_distance_m=ray_distance_m,
        cage_distance_m=cage_distance_m,
        bias_m=bias_m,
        supersample=supersample,
        bleed_px=bleed_px,
        stitch_seams=stitch_seams,
        seed=seed,
        dtype=dtype,
    )
    if "position" not in geometry.point or "point" not in geometry.corner or len(geometry.face.get("size", ())) == 0:
        message = "bake_maps requires a polygonal geometry with at least one face"
        raise ValueError(message)

    uvs = _uv_array(geometry, uv)
    if not bool(np.all(np.isfinite(uvs))):
        message = f"corner[{uv!r}] must contain only finite values"
        raise ValueError(message)
    tris = uv_kernels.uv_corner_triangles(uvs, geometry.face["size"], None)
    high_pos, high_tris, high_cnorms = _extract_high_mesh(high)
    occ_pos, occ_tris = _merge_bake_occluders(occluders)

    raw_maps, mask, report = native.uv_bake_maps(
        geometry.point["position"],
        geometry.corner["point"],
        uvs,
        tris,
        map_list,
        opts["width"],
        opts["height"],
        corner_normals=_optional_low_normals(geometry),
        corner_tangents=_optional_low_tangents(geometry),
        high_positions=high_pos,
        high_triangles=high_tris,
        high_corner_normals=high_cnorms,
        occluder_positions=occ_pos,
        occluder_triangles=occ_tris,
        samples=opts["samples"],
        max_distance_m=opts["max_distance_m"],
        ray_distance_m=opts["ray_distance_m"],
        cage_distance_m=opts["cage_distance_m"],
        bias_m=opts["bias_m"],
        supersample=opts["supersample"],
        bleed_px=0,
        seed=opts["seed"],
    )

    bleed_i = opts["bleed_px"]
    out_images: dict[str, Image] = {}
    for name in map_list:
        arr = raw_maps[name]
        if bleed_i > 0:
            if opts["stitch_seams"] and name not in _TANGENT_SPACE_MAPS:
                arr, _ = uv_kernels.uv_bleed_seams(
                    arr,
                    tris,
                    geometry.face["size"],
                    geometry.corner["point"],
                    uvs,
                    radius=bleed_i,
                    stitch_seams=True,
                    coverage_mask=mask,
                )
            else:
                arr = native.uv_bleed(arr, mask, radius=bleed_i)
        out_images[name] = Image(_from_unit_float(arr, opts["dtype"]), "linear")

    report["uv"] = uv
    report["maps"] = map_list
    return out_images, report


def _parse_ramp_stop(raw: Any, row_idx: int, stop_idx: int) -> tuple[float, NDArray[np.float64]]:
    if not isinstance(raw, Mapping):
        message = f"rows[{row_idx}][{stop_idx}] must be a mapping with 'at' and 'color'"
        raise TypeError(message)
    if set(raw) != _RAMP_STOP_KEYS:
        message = f"rows[{row_idx}][{stop_idx}] must have keys {{'at', 'color'}}, got {sorted(raw)}"
        raise ValueError(message)
    at = _parse_strict_real(raw["at"], f"rows[{row_idx}][{stop_idx}]['at']")
    if not (0.0 <= at <= 1.0):
        message = f"rows[{row_idx}][{stop_idx}]['at'] must be in [0.0, 1.0], got {at!r}"
        raise ValueError(message)
    raw_color = raw["color"]
    if isinstance(raw_color, str | bytes | bytearray) or not isinstance(raw_color, Sequence):
        message = f"rows[{row_idx}][{stop_idx}]['color'] must be a 3-element RGB sequence"
        raise TypeError(message)
    if len(raw_color) != _RGB_CHANNELS:
        message = f"rows[{row_idx}][{stop_idx}]['color'] must have 3 RGB components, got {len(raw_color)}"
        raise ValueError(message)
    rgb = np.array(
        [_parse_strict_real(c, f"rows[{row_idx}][{stop_idx}]['color'][{k}]") for k, c in enumerate(raw_color)],
        dtype=np.float64,
    )
    return at, rgb


def _parse_ramp_stops(raw_stops: Any, row_idx: int) -> list[tuple[float, NDArray[np.float64]]]:
    if isinstance(raw_stops, str | bytes | bytearray) or not isinstance(raw_stops, Sequence) or len(raw_stops) == 0:
        message = f"rows[{row_idx}] must be a non-empty sequence of stops"
        raise ValueError(message)
    stops: list[tuple[float, NDArray[np.float64]]] = []
    prev_at = -1.0
    for stop_idx, item in enumerate(raw_stops):
        at, rgb = _parse_ramp_stop(item, row_idx, stop_idx)
        if at < prev_at:
            message = f"rows[{row_idx}] stops must be sorted in non-decreasing 'at' order ({at} < {prev_at})"
            raise ValueError(message)
        prev_at = at
        stops.append((at, rgb))
    return stops


def _parse_ramp_rows(
    rows: Sequence[Sequence[Mapping[str, Any]] | Mapping[str, Any]],
    default_interp: str,
) -> list[tuple[list[tuple[float, NDArray[np.float64]]], str]]:
    if isinstance(rows, str | bytes | bytearray) or not isinstance(rows, Sequence) or len(rows) == 0:
        message = "rows must be a non-empty sequence of ramp rows or stop mappings"
        raise ValueError(message)
    if all(isinstance(item, Mapping) and "stops" not in item for item in rows):
        return [(_parse_ramp_stops(rows, 0), default_interp)]

    parsed: list[tuple[list[tuple[float, NDArray[np.float64]]], str]] = []
    for row_idx, entry in enumerate(rows):
        if isinstance(entry, Mapping):
            extra = set(entry) - _RAMP_ROW_KEYS
            if extra or "stops" not in entry:
                message = f"rows[{row_idx}] mapping must contain 'stops' (and optional 'interpolation')"
                raise ValueError(message)
            row_interp = entry.get("interpolation", default_interp)
            if not isinstance(row_interp, str) or row_interp not in _RAMP_INTERPOLATIONS:
                message = (
                    f"rows[{row_idx}]['interpolation'] invalid: {row_interp!r}; "
                    f"expected one of {sorted(_RAMP_INTERPOLATIONS)}"
                )
                raise ValueError(message)
            parsed.append((_parse_ramp_stops(entry["stops"], row_idx), row_interp))
        else:
            parsed.append((_parse_ramp_stops(entry, row_idx), default_interp))
    return parsed


def _evaluate_ramp_row(
    stops: list[tuple[float, NDArray[np.float64]]],
    x: NDArray[np.float64],
    mode: str,
) -> NDArray[np.float32]:
    out = np.broadcast_to(stops[0][1], (len(x), _RGB_CHANNELS)).copy()
    for idx in range(len(stops) - 1):
        a = stops[idx][0]
        b, c_next = stops[idx + 1]
        if b > a and mode != "step":
            t = np.clip((x - a) / (b - a), 0.0, 1.0)
            if mode == "smooth":
                t = t * t * (3.0 - 2.0 * t)
        else:
            t = (x >= b).astype(np.float64)
        out = out + (c_next[None, :] - out) * t[:, None]
    return out.astype(np.float32)


@register(id="image_ramp")
def image_ramp(  # noqa: PLR0913
    rows: Sequence[Sequence[Mapping[str, Any]] | Mapping[str, Any]],
    *,
    width: int = 256,
    row_height: int = 16,
    interpolation: Literal["linear", "smooth", "step"] = "smooth",
    colorspace: Literal["srgb", "linear"] = "srgb",
    dtype: Literal["uint8", "uint16", "float32"] | None = None,
) -> Image:
    """Generate a deterministic 1D or multi-row 2D shadow ramp LUT `Image` from declarative `{at, color}` stops.

    Accepts either a single row of `{at: float, color: [r, g, b]}` stops or a sequence of rows (each a sequence of
    stops or a `{"stops": [...], "interpolation": ...}` mapping). Supports `"linear"`, `"smooth"` (Hermite
    smoothstep), and `"step"` interpolation matching `kata_toon.ramp` conventions, outputting a 1D or 2D
    multi-row ramp LUT `Image` of shape `(len(rows) * row_height, width, 3)` with row 0 at the top (`v = 0`)
    suitable for toon ramp textures and `kata_toon` materials.

    >>> stops = [{"at": 0.0, "color": [0.0, 0.0, 0.0]}, {"at": 1.0, "color": [1.0, 1.0, 1.0]}]
    >>> lut = image_ramp([stops], width=3, row_height=2, interpolation="linear")
    >>> lut.pixels.shape, lut.pixels[0, :, 0].tolist(), lut.colorspace
    ((2, 3, 3), [0, 128, 255], 'srgb')
    """
    width_i = _check_positive_strict_int(width, "width")
    row_height_i = _check_positive_strict_int(row_height, "row_height")
    if not isinstance(interpolation, str) or interpolation not in _RAMP_INTERPOLATIONS:
        message = f"unknown interpolation {interpolation!r}; expected one of {sorted(_RAMP_INTERPOLATIONS)}"
        raise ValueError(message)
    _check_colorspace(colorspace)
    if dtype is not None and (not isinstance(dtype, str) or dtype not in _BAKE_DTYPES):
        message = f"unknown dtype {dtype!r}; expected one of {sorted(_BAKE_DTYPES)}"
        raise ValueError(message)

    parsed_rows = _parse_ramp_rows(rows, interpolation)
    x = np.array([0.5], dtype=np.float64) if width_i == 1 else np.linspace(0.0, 1.0, width_i, dtype=np.float64)
    bands = [
        np.repeat(_evaluate_ramp_row(stops, x, mode)[None, :, :], row_height_i, axis=0) for stops, mode in parsed_rows
    ]
    stacked = np.concatenate(bands, axis=0).astype(np.float32)
    default_dtype = np.dtype(np.uint8 if colorspace == "srgb" else np.float32)
    resolved_dtype = _BAKE_DTYPES[dtype] if dtype is not None else default_dtype
    return Image(_from_unit_float(stacked, resolved_dtype), colorspace)


_SDF_NORMAL_SOURCES = frozenset({"shading_normal", "normal", "geometric"})
_SDF_KEYFRAME_MODES = frozenset({"replace", "blend"})
_SDF_MONOTONIC_MODES = frozenset({"first_shadow", "last_lit"})
_SDF_FRAME_KEYS = frozenset({"right", "up", "forward"})
_SDF_FRAME_AXIS_COUNT = 3
_SDF_MAX_ELEVATION_DEG = 90.0


def _parse_frame_axis(raw: Any, name: str) -> tuple[float, float, float]:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.shape[0] != _SDF_FRAME_AXIS_COUNT:
            message = f"{name} must be a 3-element numeric vector, got shape {raw.shape}"
            raise ValueError(message)
        seq: Sequence[Any] = raw.tolist()
    elif isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence) or len(raw) != _SDF_FRAME_AXIS_COUNT:
        message = f"{name} must be a 3-element numeric vector, got {raw!r}"
        raise ValueError(message)
    else:
        seq = raw
    vals = tuple(_parse_strict_real(c, f"{name}[{idx}]") for idx, c in enumerate(seq))
    return vals[0], vals[1], vals[2]


def _parse_sdf_reference_frame(
    reference_frame: (
        Mapping[str, Sequence[float] | NDArray[Any]] | Sequence[Sequence[float] | NDArray[Any]] | NDArray[Any] | None
    ),
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    if reference_frame is None:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    if isinstance(reference_frame, Mapping):
        if set(reference_frame) != _SDF_FRAME_KEYS:
            message = f"reference_frame mapping must have keys {sorted(_SDF_FRAME_KEYS)}, got {sorted(reference_frame)}"
            raise ValueError(message)
        return (
            _parse_frame_axis(reference_frame["right"], "reference_frame['right']"),
            _parse_frame_axis(reference_frame["up"], "reference_frame['up']"),
            _parse_frame_axis(reference_frame["forward"], "reference_frame['forward']"),
        )
    if isinstance(reference_frame, np.ndarray):
        if reference_frame.ndim != _NDIM_2D or reference_frame.shape != (_SDF_FRAME_AXIS_COUNT, _SDF_FRAME_AXIS_COUNT):
            message = "reference_frame array must have shape (3, 3) for [right, up, forward]"
            raise ValueError(message)
        return (
            _parse_frame_axis(reference_frame[0], "reference_frame[0]"),
            _parse_frame_axis(reference_frame[1], "reference_frame[1]"),
            _parse_frame_axis(reference_frame[2], "reference_frame[2]"),
        )
    if (
        isinstance(reference_frame, str | bytes | bytearray)
        or not isinstance(reference_frame, Sequence)
        or len(reference_frame) != _SDF_FRAME_AXIS_COUNT
    ):
        message = "reference_frame must be [right, up, forward] or {'right', 'up', 'forward'}"
        raise ValueError(message)
    return (
        _parse_frame_axis(reference_frame[0], "reference_frame[0]"),
        _parse_frame_axis(reference_frame[1], "reference_frame[1]"),
        _parse_frame_axis(reference_frame[2], "reference_frame[2]"),
    )


def _as_1d_sequence(raw: Any, name: str) -> Sequence[Any]:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            message = f"{name} must be a 1D sequence of numbers, got shape {raw.shape}"
            raise ValueError(message)
        return list(raw.tolist())
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence):
        message = f"{name} must be a sequence of degrees in [0, 180], got {raw!r}"
        raise TypeError(message)
    return raw


def _resolve_sdf_angles(angle_steps: int, angles: Sequence[float] | NDArray[Any] | None) -> list[float]:
    steps_i = _check_positive_strict_int(angle_steps, "angle_steps")
    if steps_i < _MIN_THRESHOLD_MASKS:
        message = f"angle_steps must be >= 2, got {angle_steps!r}"
        raise ValueError(message)
    if angles is None:
        return [(_MAX_SWEEP_ANGLE_DEG * idx) / (steps_i - 1) for idx in range(steps_i)]
    angle_seq = _as_1d_sequence(angles, "angles")
    resolved = [_parse_strict_real(a, f"angles[{idx}]") for idx, a in enumerate(angle_seq)]
    if len(resolved) < _MIN_THRESHOLD_MASKS:
        message = f"angles must contain at least 2 values, got {len(resolved)}"
        raise ValueError(message)
    if any(not (0.0 <= a <= _MAX_SWEEP_ANGLE_DEG) for a in resolved):
        message = "angles must be finite degrees within [0, 180]"
        raise ValueError(message)
    for idx in range(1, len(resolved)):
        if resolved[idx] <= resolved[idx - 1]:
            message = "angles must be strictly increasing"
            raise ValueError(message)
    return resolved


def _resolve_sdf_normals(
    geometry: Geometry,
    normal_source: str,
) -> tuple[NDArray[np.float32] | None, bool]:
    if not isinstance(normal_source, str) or normal_source not in _SDF_NORMAL_SOURCES:
        message = f"unknown normal_source {normal_source!r}; expected one of {sorted(_SDF_NORMAL_SOURCES)}"
        raise ValueError(message)
    if normal_source == "geometric":
        return None, True
    if normal_source == "shading_normal":
        return _optional_low_normals(geometry), False
    if "normal" in geometry.corner:
        return np.asarray(geometry.corner["normal"], dtype=np.float32), False
    if "normal" in geometry.point:
        pts = np.asarray(geometry.corner["point"], dtype=np.intp)
        point_normals = np.asarray(geometry.point["normal"], dtype=np.float32)
        return np.asarray(point_normals[pts], dtype=np.float32), False
    return None, False


def _resolve_sdf_corner_bias(
    geometry: Geometry,
    bias: float,
    bias_attr: str | None,
    region_bias: Mapping[str, float] | None,
) -> NDArray[np.float32] | None:
    corner_count = len(geometry.corner["point"])
    if bias == 0.0 and bias_attr is None and not region_bias:
        return None
    acc = np.full(corner_count, bias, dtype=np.float64)
    if bias_attr is not None:
        if not isinstance(bias_attr, str) or not bias_attr:
            message = f"bias_attr must be a non-empty string, got {bias_attr!r}"
            raise ValueError(message)
        vals = _resolve_bake_attribute_values(geometry, bias_attr, "auto")
        if vals.ndim != 1:
            message = f"bias_attr {bias_attr!r} must be a scalar attribute; got shape {vals.shape}"
            raise ValueError(message)
        acc += vals.astype(np.float64)
    if region_bias is not None:
        if not isinstance(region_bias, Mapping):
            message = f"region_bias must be a mapping of region name to bias float, got {type(region_bias).__name__}"
            raise TypeError(message)
        sizes = np.asarray(geometry.face["size"], dtype=np.int64)
        for region_name, raw_val in region_bias.items():
            if not isinstance(region_name, str) or not region_name:
                message = f"region_bias keys must be non-empty strings, got {region_name!r}"
                raise ValueError(message)
            delta = _parse_strict_real(raw_val, f"region_bias[{region_name!r}]")
            face_mask = selection.region_face_mask(geometry, region_name, strip_prefix=True)
            corner_mask = np.repeat(face_mask, sizes)
            acc[corner_mask] += delta
    return acc.astype(np.float32)


def _check_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool | np.bool_):
        message = f"{name} must be a bool, got {value!r}"
        raise TypeError(message)
    return bool(value)


def _check_unit_real(value: Any, name: str) -> float:
    parsed = _parse_strict_real(value, name)
    if not (0.0 <= parsed <= 1.0):
        message = f"{name} must be in [0, 1], got {value!r}"
        raise ValueError(message)
    return parsed


def _check_nonneg_real(value: Any, name: str) -> float:
    parsed = _parse_strict_real(value, name)
    if parsed < 0.0:
        message = f"{name} must be >= 0, got {value!r}"
        raise ValueError(message)
    return parsed


def _check_choice(value: Any, allowed: frozenset[str], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        message = f"unknown {name} {value!r}; expected one of {sorted(allowed)}"
        raise ValueError(message)
    return value


def _parse_keyframe_angles(
    keyframe_angles: Sequence[float] | NDArray[Any] | None,
    count: int,
) -> list[float]:
    if keyframe_angles is None:
        message = "keyframe_angles is required when keyframe_masks is non-empty"
        raise ValueError(message)
    angle_seq = _as_1d_sequence(keyframe_angles, "keyframe_angles")
    if len(angle_seq) != count:
        message = f"keyframe_angles length ({len(angle_seq)}) must match keyframe_masks length ({count})"
        raise ValueError(message)
    kf_angles: list[float] = []
    for idx, raw_angle in enumerate(angle_seq):
        angle = _parse_strict_real(raw_angle, f"keyframe_angles[{idx}]")
        if not (0.0 <= angle <= _MAX_SWEEP_ANGLE_DEG):
            message = f"keyframe_angles[{idx}]={angle!r} must be within [0, 180]"
            raise ValueError(message)
        kf_angles.append(angle)
    return kf_angles


def _resolve_sdf_keyframes(
    keyframe_masks: Sequence[Image],
    keyframe_angles: Sequence[float] | NDArray[Any] | None,
    width: int,
    height: int,
    cutoff: float,
) -> tuple[list[float] | None, NDArray[np.uint8] | None]:
    if isinstance(keyframe_masks, str | bytes | bytearray) or not isinstance(keyframe_masks, Sequence):
        message = f"keyframe_masks must be a sequence of Image values, got {type(keyframe_masks).__name__}"
        raise TypeError(message)
    masks_list = list(keyframe_masks)
    if not masks_list:
        if keyframe_angles is not None and len(_as_1d_sequence(keyframe_angles, "keyframe_angles")) > 0:
            message = "keyframe_angles cannot be non-empty when keyframe_masks is empty"
            raise ValueError(message)
        return None, None
    kf_angles = _parse_keyframe_angles(keyframe_angles, len(masks_list))
    stack = np.empty((len(masks_list), height, width), dtype=np.uint8)
    for idx, img in enumerate(masks_list):
        if not isinstance(img, Image):
            message = f"keyframe_masks[{idx}] must be an Image, got {type(img).__name__}"
            raise TypeError(message)
        if img.pixels.ndim not in {_NDIM_2D, _NDIM_3D} or img.pixels.shape[:2] != (height, width):
            message = f"keyframe_masks[{idx}] shape {img.pixels.shape} does not match target size ({height}, {width})"
            raise ValueError(message)
        stack[idx] = (_mask_scalar(img, f"keyframe_masks[{idx}]") >= cutoff).astype(np.uint8)
    return kf_angles, stack


def _validate_shadow_sdf_scalars(  # noqa: PLR0913
    *,
    width: int,
    height: int,
    uv: str,
    elevation_deg: float,
    self_shadow: bool,
    shadow_bias_m: float,
    bias: float,
    keyframe_mode: str,
    keyframe_blend: float,
    keyframe_cutoff: float,
    smooth_sigma_px: float,
    monotonic: str,
    mirror_u: bool,
    bleed_px: int,
    stitch_seams: bool,
    dtype: str,
) -> dict[str, Any]:
    width_i = _check_positive_strict_int(width, "width")
    height_i = _check_positive_strict_int(height, "height")
    _check_uv_set_name(uv)
    elev_f = _parse_strict_real(elevation_deg, "elevation_deg")
    if not (-_SDF_MAX_ELEVATION_DEG < elev_f < _SDF_MAX_ELEVATION_DEG):
        message = f"elevation_deg must be strictly within (-90, 90), got {elevation_deg!r}"
        raise ValueError(message)
    dtype_name = _check_choice(dtype, frozenset(_BAKE_DTYPES), "dtype")
    return {
        "width": width_i,
        "height": height_i,
        "elevation_deg": elev_f,
        "self_shadow": _check_strict_bool(self_shadow, "self_shadow"),
        "shadow_bias_m": _check_nonneg_real(shadow_bias_m, "shadow_bias_m"),
        "bias": _parse_strict_real(bias, "bias"),
        "keyframe_mode": _check_choice(keyframe_mode, _SDF_KEYFRAME_MODES, "keyframe_mode"),
        "keyframe_blend": _check_unit_real(keyframe_blend, "keyframe_blend"),
        "keyframe_cutoff": _check_unit_real(keyframe_cutoff, "keyframe_cutoff"),
        "smooth_sigma_px": _check_nonneg_real(smooth_sigma_px, "smooth_sigma_px"),
        "monotonic": _check_choice(monotonic, _SDF_MONOTONIC_MODES, "monotonic mode"),
        "mirror_u": _check_strict_bool(mirror_u, "mirror_u"),
        "bleed_px": _check_nonneg_strict_int(bleed_px, "bleed_px"),
        "stitch_seams": _check_strict_bool(stitch_seams, "stitch_seams"),
        "dtype": _BAKE_DTYPES[dtype_name],
    }


@register(id="bake_shadow_sdf", parallel=True)
def bake_shadow_sdf(  # noqa: PLR0913
    geometry: Geometry,
    *,
    width: int = 512,
    height: int = 512,
    uv: str = "uv",
    angle_steps: int = 19,
    angles: Sequence[float] | NDArray[Any] | None = None,
    elevation_deg: float = 0.0,
    reference_frame: (
        Mapping[str, Sequence[float] | NDArray[Any]] | Sequence[Sequence[float] | NDArray[Any]] | NDArray[Any] | None
    ) = None,
    normal_source: Literal["shading_normal", "normal", "geometric"] = "shading_normal",
    self_shadow: bool = False,
    occluders: Geometry | Sequence[Geometry] = (),
    shadow_bias_m: float = 1e-3,
    bias: float = 0.0,
    bias_attr: str | None = None,
    region_bias: Mapping[str, float] | None = None,
    keyframe_masks: Sequence[Image] = (),
    keyframe_angles: Sequence[float] | NDArray[Any] | None = None,
    keyframe_mode: Literal["replace", "blend"] = "replace",
    keyframe_blend: float = 1.0,
    keyframe_cutoff: float = 0.5,
    smooth_sigma_px: float = 1.5,
    monotonic: Literal["first_shadow", "last_lit"] = "first_shadow",
    mirror_u: bool = True,
    bleed_px: int = 16,
    stitch_seams: bool = False,
    dtype: Literal["float32", "uint8", "uint16"] = "float32",
) -> tuple[Image, dict[str, Any]]:
    """Bake a linear `[0, 1]` directional shadow threshold SDF map from 3D geometry and optional 2D keyframes.

    Rasterizes primary `[0, 1]^2` UV texels (ignoring `+1.0` U shifted stacked islands), sweeps directional
    lighting from `0` to `180` degrees in a right-handed `reference_frame` (`+forward` through `+right` to
    `-forward`, matching `kata_toon.shadow_threshold` in `hybrid.wgsl` where `1.0` stays lit, `0.0` stays
    shadowed, and `0.5` crosses at `90` degrees), evaluates `dot(N, L) + bias > 0` with optional BVH raycast
    `self_shadow` / `occluders` and per-region or attribute shadow bias, optionally fuses authored 2D
    `keyframe_masks` paired with `keyframe_angles` (`keyframe_mode="replace"` replaces matching sweep angles
    without 3D raycasts; `keyframe_mode="blend"` blends 3D and keyframe 2D SDFs by `keyframe_blend` in `[0, 1]`),
    computes exact 2D Felzenszwalb-Huttenlocher signed Euclidean distance fields with optional masked Gaussian
    smoothing (`smooth_sigma_px`), enforces optional bilateral UV sweep symmetry across `u = 0.5` (`mirror_u`),
    and dilates exterior gutters (`bleed_px`). Returns `(Image, report)`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [0, 1, 2, 3], 4
    ... ).replace(corner={"uv": [[0, 1], [1, 1], [1, 0], [0, 0]]})
    >>> img, report = bake_shadow_sdf(g, width=8, height=8, angle_steps=5, bleed_px=0)
    >>> img.pixels.shape, img.colorspace, report["baked_texels"]
    ((8, 8), 'linear', 64)
    """
    if not isinstance(geometry, Geometry):
        message = f"bake_shadow_sdf geometry must be a Geometry, got {type(geometry).__name__}"
        raise TypeError(message)
    opts = _validate_shadow_sdf_scalars(
        width=width,
        height=height,
        uv=uv,
        elevation_deg=elevation_deg,
        self_shadow=self_shadow,
        shadow_bias_m=shadow_bias_m,
        bias=bias,
        keyframe_mode=keyframe_mode,
        keyframe_blend=keyframe_blend,
        keyframe_cutoff=keyframe_cutoff,
        smooth_sigma_px=smooth_sigma_px,
        monotonic=monotonic,
        mirror_u=mirror_u,
        bleed_px=bleed_px,
        stitch_seams=stitch_seams,
        dtype=dtype,
    )
    if "position" not in geometry.point or "point" not in geometry.corner or len(geometry.face.get("size", ())) == 0:
        message = "bake_shadow_sdf requires a polygonal geometry with at least one face"
        raise ValueError(message)

    resolved_angles = _resolve_sdf_angles(angle_steps, angles)
    frame_right, frame_up, frame_forward = _parse_sdf_reference_frame(reference_frame)
    uvs = _uv_array(geometry, uv)
    if not bool(np.all(np.isfinite(uvs))):
        message = f"corner[{uv!r}] must contain only finite values"
        raise ValueError(message)
    tris = uv_kernels.uv_corner_triangles(uvs, geometry.face["size"], None)
    cnorms, use_geom = _resolve_sdf_normals(geometry, normal_source)
    cbias = _resolve_sdf_corner_bias(geometry, opts["bias"], bias_attr, region_bias)
    occ_pos, occ_tris = _merge_bake_occluders(occluders)
    kf_angles, kf_stack = _resolve_sdf_keyframes(
        keyframe_masks, keyframe_angles, opts["width"], opts["height"], opts["keyframe_cutoff"]
    )

    bleed_in_rust = 0 if opts["stitch_seams"] else opts["bleed_px"]
    thresholds, mask, report = native.bake_shadow_sdf(
        geometry.point["position"],
        geometry.corner["point"],
        uvs,
        tris,
        opts["width"],
        opts["height"],
        resolved_angles,
        corner_normals=cnorms,
        use_geometric_normals=use_geom,
        corner_bias=cbias,
        occluder_positions=occ_pos,
        occluder_triangles=occ_tris,
        keyframe_angles=kf_angles,
        keyframe_masks=kf_stack,
        keyframe_mode=opts["keyframe_mode"],
        keyframe_blend=opts["keyframe_blend"],
        elevation_deg=opts["elevation_deg"],
        frame_right=frame_right,
        frame_up=frame_up,
        frame_forward=frame_forward,
        self_shadow=opts["self_shadow"],
        shadow_bias_m=opts["shadow_bias_m"],
        smooth_sigma_px=opts["smooth_sigma_px"],
        monotonic=opts["monotonic"],
        mirror_u=opts["mirror_u"],
        bleed_px=bleed_in_rust,
    )

    if opts["stitch_seams"] and opts["bleed_px"] > 0:
        thresholds, _ = uv_kernels.uv_bleed_seams(
            thresholds,
            tris,
            geometry.face["size"],
            geometry.corner["point"],
            uvs,
            radius=opts["bleed_px"],
            stitch_seams=True,
            coverage_mask=mask,
        )

    report["uv"] = uv
    return Image(_from_unit_float(thresholds, opts["dtype"]), "linear"), report
