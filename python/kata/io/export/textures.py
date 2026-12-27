from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core.value import Image
from kata.io._anisotropy import follows_tangent
from kata.io.export.common import (
    _ADDRESS_MODE,
    _COMPONENT_INDEX,
    _IMAGE_2D_NDIM,
    _IMAGE_3D_NDIM,
    _IMAGE_PREFIX,
    _LINEAR_THRESHOLD,
    _MAX_U8,
    _MAX_U16,
    _RGB_CHANNELS,
    _RGBA_CHANNELS,
    _SRGB_THRESHOLD,
    _manifest_entry,
    _missing_look,
    _sanitize_segment,
    _warn_srgb_data_binding,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Value


def _srgb_to_linear(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(arr, 0.0, 1.0)
    return np.asarray(
        np.where(clipped <= _SRGB_THRESHOLD, clipped / 12.92, ((clipped + 0.055) / 1.055) ** 2.4),
        dtype=np.float32,
    )


def _linear_to_srgb(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(arr, 0.0, 1.0)
    return np.asarray(
        np.where(clipped <= _LINEAR_THRESHOLD, 12.92 * clipped, 1.055 * (clipped ** (1.0 / 2.4)) - 0.055),
        dtype=np.float32,
    )


def _expand_rgba(pixels: NDArray[Any], slot: str) -> NDArray[Any]:
    arr = np.asarray(pixels)
    if arr.ndim == _IMAGE_2D_NDIM:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != _IMAGE_3D_NDIM or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] not in (1, 3, 4):
        message = f"image {slot!r} must have shape (H, W) or (H, W, 1|3|4); got {pixels.shape}"
        raise ValueError(message)
    alpha_val: Any = 255 if arr.dtype == np.uint8 else (65535 if arr.dtype == np.uint16 else 1.0)
    channels = arr.shape[2]
    if channels == _RGBA_CHANNELS:
        return arr
    alpha = np.full((*arr.shape[:2], 1), alpha_val, dtype=arr.dtype)
    if channels == 1:
        return np.concatenate([arr, arr, arr, alpha], axis=2)
    return np.concatenate([arr, alpha], axis=2)


def _image_to_float(image: Image, slot: str) -> NDArray[np.float32]:
    rgba = _expand_rgba(image.pixels, slot)
    if rgba.dtype == np.uint8:
        return rgba.astype(np.float32) / np.float32(_MAX_U8)
    if rgba.dtype == np.uint16:
        return rgba.astype(np.float32) / np.float32(_MAX_U16)
    if np.issubdtype(rgba.dtype, np.floating):
        floats = rgba.astype(np.float32)
        if not bool(np.isfinite(floats).all()):
            message = f"image {slot!r} contains non-finite pixel values"
            raise ValueError(message)
        return floats
    message = f"image {slot!r} has unsupported dtype {rgba.dtype}; expected uint8, uint16, or float"
    raise ValueError(message)


def _lookup_image(values: Mapping[str, Value], slot: str) -> Image:
    held = values.get(slot)
    if held is None:
        known = sorted(k for k, v in values.items() if isinstance(v, Image))
        message = f"material references missing {_missing_look('image', slot, known)}"
        raise ValueError(message)
    if not isinstance(held, Image):
        message = f"image slot {slot!r} must hold an Image, got {type(held).__name__}"
        raise TypeError(message)
    return held


class _ImageRegistry:
    """Tracks quantized RGBA8 images and synthetic packed textures for one export."""

    def __init__(self, values: Mapping[str, Value], manifest: list[dict[str, Any]]) -> None:
        self.values = values
        self.manifest = manifest
        self.rgba8: dict[str, NDArray[np.uint8]] = {}
        self.spaces: dict[str, Literal["srgb", "linear"]] = {}
        self._slot_keys: dict[tuple[str, str, bool], str] = {}

    def register(self, slot: str, target_space: Literal["srgb", "linear"], *, raw_data: bool = False) -> str:
        cache_key = (slot, target_space, raw_data)
        if cache_key in self._slot_keys:
            return self._slot_keys[cache_key]
        image = _lookup_image(self.values, slot)
        base_name = slot.removeprefix(_IMAGE_PREFIX)
        key = base_name if base_name not in self.rgba8 else f"{base_name}_{target_space}"
        while key in self.rgba8:
            key = f"{key}_1"
        pixels = self.convert_rgba8(image, slot, target_space, raw_data=raw_data)
        self.rgba8[key] = pixels
        self.spaces[key] = target_space
        self._slot_keys[cache_key] = key
        return key

    def add_packed(self, base_name: str, pixels: NDArray[np.uint8], space: Literal["srgb", "linear"]) -> str:
        key = base_name
        suffix = 2
        while key in self.rgba8:
            key = f"{base_name}_{suffix}"
            suffix += 1
        self.rgba8[key] = pixels
        self.spaces[key] = space
        return key

    def register_value(self, base_name: str, image: Image, target_space: Literal["srgb", "linear"]) -> str:
        pixels = self.convert_rgba8(image, base_name, target_space)
        return self.add_packed(base_name, pixels, target_space)

    def convert_rgba8(
        self,
        image: Image,
        slot: str,
        target_space: Literal["srgb", "linear"],
        *,
        raw_data: bool = False,
    ) -> NDArray[np.uint8]:
        rgba = _expand_rgba(image.pixels, slot)
        if raw_data and image.colorspace == "srgb":
            _warn_srgb_data_binding(self.manifest, f"image {slot}", "normal texture", slot)
        if rgba.dtype == np.uint8 and (raw_data or image.colorspace == target_space):
            return np.ascontiguousarray(rgba, dtype=np.uint8)
        floats = _image_to_float(image, slot)
        notes: list[str] = []
        if rgba.dtype != np.uint8:
            clamped = bool((floats < 0.0).any() or (floats > 1.0).any())
            suffix = " (clamped to [0, 1])" if clamped else ""
            notes.append(f"quantized {rgba.dtype} to uint8 RGBA{suffix}")
        if not raw_data:
            if image.colorspace == "srgb" and target_space == "linear":
                floats = floats.copy()
                floats[:, :, :_RGB_CHANNELS] = _srgb_to_linear(floats[:, :, :_RGB_CHANNELS])
                notes.append("decoded sRGB to linear")
                _warn_srgb_data_binding(self.manifest, f"image {slot}", "linear texture slot", slot)
            elif image.colorspace == "linear" and target_space == "srgb":
                floats = floats.copy()
                floats[:, :, :_RGB_CHANNELS] = _linear_to_srgb(floats[:, :, :_RGB_CHANNELS])
                notes.append("encoded linear to sRGB")
        if notes:
            _manifest_entry(self.manifest, "converted", f"image {slot}", "; ".join(notes))
        quantized = np.rint(np.clip(floats, 0.0, 1.0) * _MAX_U8).astype(np.uint8)
        return np.ascontiguousarray(quantized, dtype=np.uint8)


def _map_sampler(
    sampler: Mapping[str, Any] | None,
    subject: str,
    manifest: list[dict[str, Any]],
) -> dict[str, str] | None:
    if not sampler:
        return None
    out: dict[str, str] = {}
    for mtlx_key, gltf_key in (("uaddressmode", "wrapS"), ("vaddressmode", "wrapT")):
        if mtlx_key in sampler:
            val = str(sampler[mtlx_key])
            if val in _ADDRESS_MODE:
                out[gltf_key] = _ADDRESS_MODE[val]
            else:
                out[gltf_key] = "clamp_to_edge"
                _manifest_entry(manifest, "converted", subject, f"sampler.{mtlx_key}={val!r} mapped to clamp_to_edge")
        elif gltf_key in sampler:
            out[gltf_key] = str(sampler[gltf_key])
    if "filtertype" in sampler:
        flt = str(sampler["filtertype"])
        mode = "nearest" if flt == "closest" else "linear"
        out["magFilter"] = mode
        out["minFilter"] = mode
        if flt not in ("closest", "linear"):
            _manifest_entry(manifest, "converted", subject, f"sampler.filtertype={flt!r} mapped to linear")
    for gltf_key in ("magFilter", "minFilter"):
        if gltf_key in sampler and gltf_key not in out:
            out[gltf_key] = str(sampler[gltf_key])
    return out or None


def _tex_coord(binding: Mapping[str, Any], subject: str) -> int:
    raw = binding.get("texcoord", 0)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        message = f"{subject}: texcoord must be a non-negative integer, got {raw!r}"
        raise ValueError(message)
    return raw


_TRANSFORM_KEYS = frozenset({"offset", "scale", "rotation"})
_TRANSFORM_EPS = 1e-6


def _valid_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _parse_transform_vec2(raw: Any, label: str, default: tuple[float, float]) -> list[float] | None:
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != _IMAGE_2D_NDIM
        or not all(_valid_finite_number(v) for v in raw)
    ):
        message = f"{label} must be two finite numbers, got {raw!r}"
        raise ValueError(message)
    vals = [float(raw[0]), float(raw[1])]
    if abs(vals[0] - default[0]) > _TRANSFORM_EPS or abs(vals[1] - default[1]) > _TRANSFORM_EPS:
        return vals
    return None


def _map_texture_transform(transform: Any, subject: str) -> dict[str, Any] | None:
    if transform is None:
        return None
    if not isinstance(transform, Mapping):
        message = f"{subject}: texture transform must be a mapping, got {type(transform).__name__}"
        raise TypeError(message)
    unknown = sorted(set(transform) - _TRANSFORM_KEYS)
    if unknown:
        message = f"{subject}: unknown texture transform keys {unknown}; allowed: {sorted(_TRANSFORM_KEYS)}"
        raise ValueError(message)
    out: dict[str, Any] = {}
    for vec_key, default in (("offset", (0.0, 0.0)), ("scale", (1.0, 1.0))):
        if vec_key in transform:
            parsed = _parse_transform_vec2(transform[vec_key], f"{subject}: transform.{vec_key}", default)
            if parsed is not None:
                out[vec_key] = parsed
    if "rotation" in transform:
        rot = transform["rotation"]
        if not _valid_finite_number(rot):
            message = f"{subject}: transform.rotation must be a finite number (radians), got {rot!r}"
            raise ValueError(message)
        if abs(float(rot)) > _TRANSFORM_EPS:
            out["rotation"] = float(rot)
    return out or None


def _attach_transform(ref: dict[str, Any], binding: Mapping[str, Any], subject: str) -> dict[str, Any]:
    khr_tf = _map_texture_transform(binding.get("transform"), subject)
    if khr_tf is not None:
        ref["extensions"] = {**ref.get("extensions", {}), "KHR_texture_transform": khr_tf}
    return ref


def _make_tex_ref(  # noqa: PLR0913
    binding: Mapping[str, Any],
    images: _ImageRegistry,
    target_space: Literal["srgb", "linear"],
    subject: str,
    manifest: list[dict[str, Any]],
    *,
    raw_data: bool = False,
) -> dict[str, Any]:
    ref: dict[str, Any] = {"image": images.register(str(binding["image"]), target_space, raw_data=raw_data)}
    tc = _tex_coord(binding, subject)
    if tc != 0:
        ref["texCoord"] = tc
    sampler = _map_sampler(binding.get("sampler"), subject, manifest)
    if sampler is not None:
        ref["sampler"] = sampler
    return _attach_transform(ref, binding, subject)


def _extract_linear_channel(
    values: Mapping[str, Value],
    binding: Mapping[str, Any],
    *,
    manifest: list[dict[str, Any]] | None = None,
    subject: str = "",
    channel_name: str = "data channel",
) -> NDArray[np.float32]:
    slot = str(binding["image"])
    image = _lookup_image(values, slot)
    floats = _image_to_float(image, slot)
    comp = str(binding.get("component") or "r").lower()
    idx = _COMPONENT_INDEX.get(comp, 0)
    channel = floats[:, :, idx]
    if image.colorspace == "srgb" and idx < _RGB_CHANNELS:
        channel = _srgb_to_linear(channel)
        if manifest is not None:
            _warn_srgb_data_binding(manifest, subject or f"image {slot}", channel_name, slot, component=comp)
            _manifest_entry(manifest, "converted", f"image {slot}", f"decoded sRGB to linear for {channel_name}")
    return np.clip(channel, 0.0, 1.0)


def _can_reuse_packed_mr(
    rough: Mapping[str, Any],
    metal: Mapping[str, Any],
    values: Mapping[str, Value],
    subject: str,
) -> bool:
    if (
        rough["image"] != metal["image"]
        or _tex_coord(rough, subject) != _tex_coord(metal, subject)
        or rough.get("sampler") != metal.get("sampler")
    ):
        return False
    if rough.get("component") not in ("g", "y") or metal.get("component") not in ("b", "z"):
        return False
    img = _lookup_image(values, str(rough["image"]))
    return img.pixels.dtype == np.uint8 and img.colorspace == "linear" and img.pixels.ndim == _IMAGE_3D_NDIM


def _pack_metallic_roughness(
    mat_name: str,
    rough: Mapping[str, Any] | None,
    metal: Mapping[str, Any] | None,
    images: _ImageRegistry,
    manifest: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, tuple[float | None, float | None]]:
    primary = rough if rough is not None else metal
    if primary is None:
        return None, (None, None)
    subject = f"material {mat_name}"
    if rough is not None and metal is not None and _can_reuse_packed_mr(rough, metal, images.values, subject):
        return _make_tex_ref(rough, images, "linear", subject, manifest), (None, None)
    r_arr = (
        _extract_linear_channel(images.values, rough, manifest=manifest, subject=subject, channel_name="roughness")
        if rough is not None
        else None
    )
    m_arr = (
        _extract_linear_channel(images.values, metal, manifest=manifest, subject=subject, channel_name="metallic")
        if metal is not None
        else None
    )
    if r_arr is not None and m_arr is not None:
        r_tc = _tex_coord(rough, subject) if rough is not None else 0
        m_tc = _tex_coord(metal, subject) if metal is not None else 0
        if r_arr.shape != m_arr.shape or r_tc != m_tc:
            _manifest_entry(
                manifest,
                "dropped",
                subject,
                "incompatible roughness and metallic texture sizes or texcoords; "
                "omitted metallicRoughnessTexture and fell back to mean scalar factors",
            )
            return None, (float(np.mean(r_arr)), float(np.mean(m_arr)))
    shape = r_arr.shape if r_arr is not None else (m_arr.shape if m_arr is not None else (1, 1))
    packed = np.full((shape[0], shape[1], _RGBA_CHANNELS), 255, dtype=np.uint8)
    if r_arr is not None:
        packed[:, :, 1] = np.rint(r_arr * _MAX_U8).astype(np.uint8)
    if m_arr is not None:
        packed[:, :, 2] = np.rint(m_arr * _MAX_U8).astype(np.uint8)
    key = images.add_packed(f"packed_mr_{_sanitize_segment(mat_name)}", packed, "linear")
    _manifest_entry(
        manifest,
        "converted",
        subject,
        "packed roughness/metallic textures into linear RGBA8 metallicRoughnessTexture (G=roughness, B=metallic)",
    )
    ref: dict[str, Any] = {"image": key}
    tc = _tex_coord(primary, subject)
    if tc != 0:
        ref["texCoord"] = tc
    sampler = _map_sampler(primary.get("sampler"), subject, manifest)
    if sampler is not None:
        ref["sampler"] = sampler
    return _attach_transform(ref, primary, subject), (None, None)


def _pack_base_with_alpha(
    mat_name: str,
    base_binding: Mapping[str, Any] | None,
    alpha_binding: Mapping[str, Any],
    images: _ImageRegistry,
) -> dict[str, Any]:
    subject = f"material {mat_name}"
    manifest = images.manifest
    alpha_tc = _tex_coord(alpha_binding, subject)
    if (
        base_binding is not None
        and base_binding["image"] == alpha_binding["image"]
        and alpha_binding.get("component") in ("a", "w")
        and _tex_coord(base_binding, subject) == alpha_tc
    ):
        return _make_tex_ref(base_binding, images, "srgb", subject, manifest)
    alpha_ch = _extract_linear_channel(
        images.values, alpha_binding, manifest=manifest, subject=subject, channel_name="opacity"
    )
    if base_binding is not None:
        base_slot = str(base_binding["image"])
        base_rgba = images.convert_rgba8(_lookup_image(images.values, base_slot), base_slot, "srgb")
        if base_rgba.shape[:2] != alpha_ch.shape or _tex_coord(base_binding, subject) != alpha_tc:
            _manifest_entry(
                manifest,
                "dropped",
                subject,
                "incompatible base_color and opacity texture sizes or texcoords; dropped opacity texture",
            )
            return _make_tex_ref(base_binding, images, "srgb", subject, manifest)
        packed = base_rgba.copy()
    else:
        # base_rgb is already carried by baseColorFactor; white RGB prevents squaring it.
        packed = np.full((*alpha_ch.shape, _RGBA_CHANNELS), 255, dtype=np.uint8)
    packed[:, :, 3] = np.rint(alpha_ch * _MAX_U8).astype(np.uint8)
    key = images.add_packed(f"packed_albedo_{_sanitize_segment(mat_name)}", packed, "srgb")
    _manifest_entry(manifest, "converted", subject, "packed opacity texture into baseColorTexture alpha channel")
    primary = base_binding if base_binding is not None else alpha_binding
    ref: dict[str, Any] = {"image": key}
    tc = _tex_coord(primary, subject)
    if tc != 0:
        ref["texCoord"] = tc
    sampler = _map_sampler(primary.get("sampler"), subject, manifest)
    if sampler is not None:
        ref["sampler"] = sampler
    return _attach_transform(ref, primary, subject)


def _is_gltf_anisotropy_map(binding: Mapping[str, Any], values: Mapping[str, Value]) -> bool:
    """Whether `binding` reads strength from an image already encoded as a `KHR_materials_anisotropy` texture."""
    if "image" not in binding or binding.get("component") not in ("b", "z"):
        return False
    img = _lookup_image(values, str(binding["image"]))
    return (
        img.pixels.dtype == np.uint8
        and img.colorspace == "linear"
        and img.pixels.ndim == _IMAGE_3D_NDIM
        and img.pixels.shape[2] >= _RGB_CHANNELS
        and follows_tangent(img.pixels)
    )


def _pack_anisotropy_texture(
    mat_name: str,
    binding: Mapping[str, Any],
    images: _ImageRegistry,
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    subject = f"material {mat_name}"
    if _is_gltf_anisotropy_map(binding, images.values):
        return _make_tex_ref(binding, images, "linear", subject, manifest)
    strength_ch = _extract_linear_channel(
        images.values,
        binding,
        manifest=manifest,
        subject=subject,
        channel_name="anisotropy_strength",
    )
    # KHR_materials_anisotropy encodes tangent direction in RG (1, 0 -> 255, 128) and strength in B.
    packed = np.empty((*strength_ch.shape, _RGBA_CHANNELS), dtype=np.uint8)
    packed[:, :, 0] = 255
    packed[:, :, 1] = 128
    packed[:, :, 2] = np.rint(strength_ch * _MAX_U8).astype(np.uint8)
    packed[:, :, 3] = 255
    key = images.add_packed(f"packed_aniso_{_sanitize_segment(mat_name)}", packed, "linear")
    _manifest_entry(
        manifest,
        "converted",
        subject,
        "packed anisotropy_strength texture into linear RGBA8 KHR_materials_anisotropy anisotropyTexture (B=strength)",
    )
    ref: dict[str, Any] = {"image": key}
    tc = _tex_coord(binding, subject)
    if tc != 0:
        ref["texCoord"] = tc
    sampler = _map_sampler(binding.get("sampler"), subject, manifest)
    if sampler is not None:
        ref["sampler"] = sampler
    return _attach_transform(ref, binding, subject)
