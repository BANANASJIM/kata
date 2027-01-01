"""Standalone image file I/O (`read_image` and `write_image`) for Kata `Image` values."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core.value import Image
from kata.kernels import native

if TYPE_CHECKING:
    from numpy.typing import NDArray

type ImageColorspace = Literal["srgb", "linear"]

_COLORSPACES = frozenset({"srgb", "linear"})
_PNG_EXTS = frozenset({".png"})
_JPEG_EXTS = frozenset({".jpg", ".jpeg"})
_NDIM_2D = 2
_NDIM_3D = 3
_VALID_CHANNELS = frozenset({1, 2, 3, 4})
_JPEG_CHANNELS = frozenset({1, 3})
_MAX_U8 = 255.0
_MAX_U16 = 65535.0


def decode_image_bytes(data: bytes, *, colorspace: ImageColorspace = "srgb") -> Image:
    """Decode PNG, JPEG, BMP or TGA bytes into an `Image`, preserving 8-bit/16-bit depth."""
    if colorspace not in _COLORSPACES:
        message = f"unknown colorspace {colorspace!r}; expected 'srgb' or 'linear'"
        raise ValueError(message)
    return Image(native.decode_image(data), colorspace)


def read_image(path: str | Path, *, colorspace: ImageColorspace = "srgb") -> Image:
    """Load an image file (PNG, JPEG, BMP or TGA), such as a texture or a reference, as an `Image`.

    Preserves decoded integer depth as `uint8` or `uint16` with shape `(H, W)` for grayscale or `(H, W, C)` for
    multi-channel images. `colorspace` must be `"srgb"` (default) or `"linear"`.
    """
    if colorspace not in _COLORSPACES:
        message = f"unknown colorspace {colorspace!r}; expected 'srgb' or 'linear'"
        raise ValueError(message)
    return decode_image_bytes(Path(path).read_bytes(), colorspace=colorspace)


def _resolve_output_format(file: Path) -> str:
    ext = file.suffix.lower()
    if ext in _PNG_EXTS:
        return "png"
    if ext in _JPEG_EXTS:
        return "jpeg"
    message = f"unsupported image extension {file.suffix!r}; expected '.png', '.jpg', or '.jpeg'"
    raise ValueError(message)


def _validate_image_shape(arr: NDArray[Any], fmt: str) -> None:
    if arr.ndim == _NDIM_2D:
        channels = 1
    elif arr.ndim == _NDIM_3D and arr.shape[2] in _VALID_CHANNELS:
        channels = int(arr.shape[2])
    else:
        message = f"image pixels must have shape (H, W) or (H, W, 1|2|3|4); got {arr.shape}"
        raise ValueError(message)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        message = f"image dimensions must be positive; got {arr.shape}"
        raise ValueError(message)
    if fmt == "jpeg" and channels not in _JPEG_CHANNELS:
        message = f"JPEG supports 1 or 3 channels without alpha; got {channels} channels (write '.png' instead)"
        raise ValueError(message)


def _prepare_pixels(arr: NDArray[Any], fmt: str) -> NDArray[Any]:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        if fmt == "jpeg":
            message = "JPEG only supports 8-bit images; write '.png' to preserve 16-bit precision"
            raise ValueError(message)
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        if not bool(np.isfinite(arr).all()):
            message = "image contains non-finite pixel values"
            raise ValueError(message)
        clipped = np.clip(arr.astype(np.float64), 0.0, 1.0)
        if fmt == "png":
            return np.rint(clipped * _MAX_U16).astype(np.uint16)
        return np.rint(clipped * _MAX_U8).astype(np.uint8)
    message = f"unsupported image dtype {arr.dtype}; expected uint8, uint16, or float"
    raise ValueError(message)


def write_image(image: Image, path: str | Path) -> None:
    """Save an `Image` to a PNG (8-bit or 16-bit, 1-4 channels) or JPEG (8-bit, 1 or 3 channels) file.

    Finite floating-point pixels are clamped to `[0, 1]` and quantized to 16-bit `uint16` for PNG or 8-bit `uint8`
    for JPEG. Raises `ValueError` for non-finite values, unsupported extensions, or 16-bit/alpha JPEG output.
    """
    if not isinstance(image, Image):
        message = f"write_image expects an Image, got {type(image).__name__}"
        raise TypeError(message)
    file = Path(path)
    fmt = _resolve_output_format(file)
    arr = np.asarray(image.pixels)
    _validate_image_shape(arr, fmt)
    payload = native.encode_image(_prepare_pixels(arr, fmt), fmt)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(payload)
