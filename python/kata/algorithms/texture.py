"""Procedural texture authoring: solid fills, SVG rasterization, 2D noise, compositing, packing and UV tools."""

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.value import Geometry, Image
from kata.kernels import native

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
_TRIANGLE_SIZE = 3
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


def _corner_triangles(sizes: NDArray[Any]) -> NDArray[np.uint32]:
    if len(sizes) == 0:
        return np.empty((0, _TRIANGLE_SIZE), dtype=np.uint32)
    sizes_i64 = sizes.astype(np.int64)
    if bool(np.all(sizes_i64 == _TRIANGLE_SIZE)):
        return np.arange(int(sizes_i64.sum()), dtype=np.uint32).reshape(-1, _TRIANGLE_SIZE)
    counts = sizes_i64 - 2
    starts = np.cumsum(sizes_i64) - sizes_i64
    first = np.repeat(starts, counts)
    step = np.arange(len(first), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.stack([first, first + step + 1, first + step + 2], axis=1).astype(np.uint32)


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
    pixels = np.broadcast_to(fill[0] if len(color) == 1 else fill, shape).copy()
    return Image(pixels, colorspace)


@register(id="image_from_svg")
def image_from_svg(
    *,
    svg: str,
    width: int,
    height: int,
    colorspace: str = "srgb",
    background: Sequence[float] | None = None,
) -> Image:
    """Rasterize an SVG document deterministically (no system fonts) into a straight-alpha RGBA Image.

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
    return Image(_from_unit_float(out_values, target_dtype), base.colorspace)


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
    tris = _corner_triangles(geometry.face["size"])
    if face_mask is not None:
        tris = tris[face_mask[packing.triangle_faces(geometry)]]
    mask = native.uv_mask(uvs, tris, width, height)
    return Image(mask, "linear")


@register(id="uv_bleed")
def uv_bleed(image: Image, mask: Image, *, radius: int = 16) -> Image:
    """Dilate masked UV-island pixels outward up to `radius` pixels via exact Voronoi nearest-pixel copy.

    Preserves `image.colorspace`, dtype (`uint8`, `uint16` or `float32`) and channel count with zero color mixing.

    >>> import numpy as np
    >>> from kata.core.value import Image
    >>> px = np.zeros((3, 3, 3), dtype=np.uint8)
    >>> px[1, 1] = [255, 10, 20]
    >>> mask = np.zeros((3, 3), dtype=np.uint8)
    >>> mask[1, 1] = 255
    >>> out = uv_bleed(Image(px, "srgb"), Image(mask, "linear"), radius=2)
    >>> out.pixels[0, 0].tolist(), out.pixels.dtype.name, out.colorspace
    ([255, 10, 20], 'uint8', 'srgb')
    """
    _check_colorspace(image.colorspace)
    if isinstance(radius, bool) or radius < 0:
        message = f"radius must be a nonnegative integer, got {radius!r}"
        raise ValueError(message)
    pixels = image.pixels
    if pixels.ndim not in (_NDIM_2D, _NDIM_3D):
        message = f"image needs shape (H, W) or (H, W, C); got {pixels.shape}"
        raise ValueError(message)
    if pixels.dtype not in _BLEED_DTYPES:
        message = f"image has unsupported dtype {pixels.dtype}; expected uint8, uint16 or float32"
        raise ValueError(message)
    if np.issubdtype(pixels.dtype, np.floating) and not bool(np.all(np.isfinite(pixels))):
        message = "image contains non-finite values"
        raise ValueError(message)
    mask_2d = _mask_2d(mask, (pixels.shape[0], pixels.shape[1]))
    bled = native.uv_bleed(pixels.astype(np.float32), mask_2d, radius=radius)
    return Image(_restore_bleed_dtype(bled, pixels.dtype), image.colorspace)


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
    tris = _corner_triangles(sizes)
    if face_mask is not None:
        tris = tris[face_mask[packing.triangle_faces(geometry)]]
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


@register(id="apply_uv")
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
    out = (
        geometry.replace(corner=corner_updates, edge=edge_updates)
        if edge_updates
        else geometry.replace(corner=corner_updates)
    )
    return out, {"matched_by": matched_by, "uv_sets": uv_cols, "copied_seams": copied_seams}


_UNWRAP_METHODS = frozenset({"slim", "bff", "lscm"})
_PACK_ROTATIONS = frozenset({"none", "cardinal", "free"})
_MAX_UNWRAP_MARGIN = 0.25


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


def _resolve_explicit_seams(geometry: Geometry, seams: Sequence[Sequence[int]]) -> set[tuple[int, int]]:
    if "id" not in geometry.point:
        message = "explicit seams require point['id'] on geometry"
        raise ValueError(message)
    row_lookup = packing.rows_by_id(geometry.point["id"])
    resolved: set[tuple[int, int]] = set()
    for idx, pair in enumerate(seams):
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


@register(id="uv_unwrap")
def uv_unwrap(  # noqa: PLR0913
    geometry: Geometry,
    *,
    method: str = "slim",
    seams: Sequence[Sequence[int]] | None = None,
    margin: float = 0.004,
    rotation: str = "cardinal",
    equalize_scale: bool = True,
    iterations: int = 20,
    uv_set: str = "uv",
) -> tuple[Geometry, dict[str, Any]]:
    """Unwrap polygon islands into flip-free, non-overlapping `[0, 1]^2` corner UVs.

    Cuts along existing `edge["seam"]` flags merged with any optional explicit `seams` (`[point_id_a, point_id_b]`
    pairs), parameterizes each topological-disk island via SLIM (Symmetric Dirichlet with analytic flip-free line
    search), BFF, or LSCM with automatic Tutte convex-disk fallback, equalizes texel density across islands when
    `equalize_scale=True`, and packs exact concave island footprints into `[0, 1]^2`. Preserves polygons (quads and
    ngons) and all upstream columns bit-for-bit, modifying only `corner[uv_set]` (and `edge["seam"]` when explicit
    `seams` are supplied).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> unwrapped, report = uv_unwrap(g)
    >>> report["islands"], report["flipped_triangles"], report["uv_set"]
    (1, 0, 'uv')
    """
    if method not in _UNWRAP_METHODS:
        message = f"unknown unwrap method {method!r}; expected one of {sorted(_UNWRAP_METHODS)}"
        raise ValueError(message)
    if rotation not in _PACK_ROTATIONS:
        message = f"unknown pack rotation {rotation!r}; expected one of {sorted(_PACK_ROTATIONS)}"
        raise ValueError(message)
    if (
        isinstance(margin, bool | np.bool_)
        or not isinstance(margin, int | float | np.integer | np.floating)
        or not math.isfinite(float(margin))
        or not 0.0 <= float(margin) < _MAX_UNWRAP_MARGIN
    ):
        message = f"margin must be finite and in [0.0, {_MAX_UNWRAP_MARGIN}), got {margin!r}"
        raise ValueError(message)
    if not _is_strict_int(iterations) or int(iterations) < 0:
        message = f"iterations must be a nonnegative integer, got {iterations!r}"
        raise ValueError(message)
    if not uv_set or uv_set == "point":
        message = f"uv_set must be a non-empty corner column name other than 'point', got {uv_set!r}"
        raise ValueError(message)

    seam_pairs = _existing_seam_pairs(geometry)
    edge_updates: dict[str, Any] = {}
    if seams is not None:
        seam_pairs |= _resolve_explicit_seams(geometry, seams)
        edge_updates = _write_seam_edges(geometry, seam_pairs)

    seam_array = np.asarray(sorted(seam_pairs), dtype=np.uint32) if seam_pairs else None
    uvs, report = native.uv_unwrap(
        geometry.point["position"],
        geometry.face["size"],
        geometry.corner["point"],
        seam_edges=seam_array,
        method=method,
        margin=float(margin),
        rotation=rotation,
        equalize_scale=bool(equalize_scale),
        iterations=int(iterations),
    )
    report["uv_set"] = uv_set
    out = (
        geometry.replace(corner={uv_set: uvs}, edge=edge_updates)
        if edge_updates
        else geometry.replace(corner={uv_set: uvs})
    )
    return out, report


_BAKE_LEVELS = frozenset({"auto", "point", "corner"})
_BAKE_DTYPES: dict[str, np.dtype[Any]] = {
    "uint8": np.dtype(np.uint8),
    "uint16": np.dtype(np.uint16),
    "float32": np.dtype(np.float32),
}


def _lookup_attribute_column(geometry: Geometry, attribute: str, level: str) -> NDArray[np.float32]:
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
    available = (
        sorted(geometry.point) if level == "point" else sorted(set(geometry.point) | (set(geometry.corner) - {"point"}))
    )
    prefix = "point" if level == "point" else "point or corner"
    message = f"no {prefix} attribute {attribute!r} in geometry; available: {available}"
    raise ValueError(message)


def _resolve_bake_attribute_values(
    geometry: Geometry,
    attribute: str,
    level: str,
) -> NDArray[np.float32]:
    if level not in _BAKE_LEVELS:
        message = f"unknown level {level!r}; expected 'auto', 'point', or 'corner'"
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
    level: Literal["auto", "point", "corner"] = "auto",
    region: str | None = None,
    bleed_radius: int = 8,
    background: float | Sequence[float] = 0.0,
    value_range: Sequence[float] | None = None,
    colorspace: str = "linear",
    dtype: Literal["float32", "uint8", "uint16"] = "uint8",
) -> Image:
    """Rasterize a scalar or multi-channel point/corner attribute onto a UV-space `Image`.

    Interpolates `attribute` barycentrically across UV triangles (with optional Voronoi seam dilation via
    `bleed_radius`). Useful for baking `point["ao"]` maps, VRM 1.0 `outlineWidthMultiplyTexture` from
    `point["outline_width"]`, or vertex/corner color attributes on CPU.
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
    tris = _corner_triangles(geometry.face["size"])
    if face_mask is not None:
        tris = tris[face_mask[packing.triangle_faces(geometry)]]

    baked = native.uv_bake_attribute(
        uvs,
        values,
        tris,
        width,
        height,
        bleed_radius=int(bleed_radius),
        background=bg,
    )
    return Image(_from_unit_float(baked, _BAKE_DTYPES[dtype]), colorspace)
