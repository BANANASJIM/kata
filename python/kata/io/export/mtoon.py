from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from kata.core import material_schema
from kata.io.export.common import _EPS, _MAX_SPAN_NL, _MM_PER_M, _TWO_STOPS, _is_number, _manifest_entry
from kata.io.export.pbr import _color3
from kata.io.export.textures import _ImageRegistry, _make_tex_ref
from kata.kernels import native

_MTOON_DRAW = ("depth_write", "render_queue")


def _fit_ramp(ramp: Mapping[str, Any], subject: str, manifest: list[dict[str, Any]]) -> tuple[float, float] | None:
    if ramp.get("rows"):
        _manifest_entry(manifest, "dropped", subject, "kata_toon.ramp.rows unsupported in VRM 1.0 MToon")
    stops = ramp.get("stops")
    if not isinstance(stops, (list, tuple)) or len(stops) < _TWO_STOPS:
        _manifest_entry(manifest, "dropped", subject, "kata_toon.ramp needs at least two stops")
        return None
    if any(isinstance(stop, Mapping) and stop.get("cool") is not None for stop in stops):
        _manifest_entry(manifest, "dropped", subject, "kata_toon.ramp.cool unsupported in VRM 1.0 MToon")
    first, last = stops[0], stops[-1]
    first_at, last_at = float(first["at"]), float(last["at"])
    interp = str(ramp.get("interpolation", "linear"))
    exact = (
        len(stops) == _TWO_STOPS
        and last_at > first_at
        and (last_at - first_at) <= _MAX_SPAN_NL
        and interp == "linear"
        and first.get("color", "shade") == "shade"
        and last.get("color", "base") == "base"
    )
    if not exact:
        _manifest_entry(
            manifest,
            "suspect",
            subject,
            "MToon has one linear shade-to-base transition; the ramp is fitted to its first and last stops",
        )
    toony = min(max(1.0 - (last_at - first_at) / 2.0, 0.0), 1.0 - _EPS)
    return (-(first_at + last_at) / 2.0, toony)


def _set_color_or_texture(
    val: Any,
    mtoon: dict[str, Any],
    keys: tuple[str, str],
    images: _ImageRegistry,
    subject: str,
) -> None:
    factor_key, tex_key = keys
    if isinstance(val, Mapping) and "image" in val:
        mtoon[tex_key] = _make_tex_ref(val, images, "srgb", subject, images.manifest)
        if "factor" in val:
            mtoon[factor_key] = _color3(val["factor"], [1.0, 1.0, 1.0])
    else:
        mtoon[factor_key] = _color3(val, [1.0, 1.0, 1.0])


def _map_mtoon_rim(
    rim: Mapping[str, Any],
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
) -> None:
    scalar_map = {
        "lighting_mix": "rimLightingMixFactor",
        "fresnel_power": "parametricRimFresnelPowerFactor",
        "lift": "parametricRimLiftFactor",
    }
    for key, val in rim.items():
        if key == "color":
            _set_color_or_texture(val, mtoon, ("parametricRimColorFactor", "rimMultiplyTexture"), images, subject)
        elif key in scalar_map:
            mtoon[scalar_map[key]] = float(val)
        else:
            _manifest_entry(images.manifest, "dropped", subject, f"kata_toon.rim.{key} unsupported in VRM 1.0 MToon")
    if "rimMultiplyTexture" in mtoon and "parametricRimColorFactor" not in mtoon:
        # VRM 1.0 defaults parametricRimColorFactor to [0, 0, 0], which would silence a textured rim.
        mtoon["parametricRimColorFactor"] = [1.0, 1.0, 1.0]
    rim_color = mtoon.get("parametricRimColorFactor")
    if (
        isinstance(rim_color, list)
        and any(c > _EPS for c in rim_color)
        and "parametricRimFresnelPowerFactor" not in mtoon
    ):
        # Emit VRM 1.0 default 5.0 explicitly; Blender's VRM addon defaults omitted values to 1.0, washing out surfaces.
        mtoon["parametricRimFresnelPowerFactor"] = material_schema.RIM_FRESNEL_POWER_DEFAULT


def _set_outline_width_tex(val: Mapping[str, Any], mtoon: dict[str, Any], images: _ImageRegistry, subject: str) -> None:
    if val.get("component") not in (None, "g", "y"):
        _manifest_entry(images.manifest, "suspect", subject, "outline width texture reads green channel in MToon")
    mtoon["outlineWidthMultiplyTexture"] = _make_tex_ref(val, images, "linear", subject, images.manifest)


def _map_mtoon_outline(
    outline: Mapping[str, Any],
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    world = outline.get("unit", "screen_ratio") == "world_mm"
    hull = outline.get("mode", "none") == "hull"
    mtoon["outlineWidthMode"] = ("worldCoordinates" if world else "screenCoordinates") if hull else "none"
    if hull or "width" in outline:
        width = outline["width"] if "width" in outline else native.protocol()["outline_width"]
        if "width_texture" in outline:
            binding = outline["width_texture"]
            width *= binding.get("factor", 1.0) * binding.get("scale", 1.0)
        mtoon["outlineWidthFactor"] = width / _MM_PER_M if world else width
    if "width_texture" in outline:
        _set_outline_width_tex(outline["width_texture"], mtoon, images, subject)
    if "color" in outline:
        color = outline["color"]
        if isinstance(color, Mapping):
            _manifest_entry(
                manifest,
                "dropped",
                subject,
                "kata_toon.outline.color texture unsupported in VRM 1.0 MToon; using scalar factor approximation",
            )
            color = color.get("factor", [1.0, 1.0, 1.0])
        mtoon["outlineColorFactor"] = list(color)
    if "lighting_mix" in outline:
        mtoon["outlineLightingMixFactor"] = outline["lighting_mix"]
    if "recess" in outline:
        _manifest_entry(manifest, "dropped", subject, "kata_toon.outline.recess unsupported in VRM 1.0 MToon")


def _map_mtoon_uv_animation(
    uv_anim: Mapping[str, Any],
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    scalar_map = {
        "scroll_x": "uvAnimationScrollXSpeedFactor",
        "scroll_y": "uvAnimationScrollYSpeedFactor",
        "rotation": "uvAnimationRotationSpeedFactor",
    }
    for key, val in uv_anim.items():
        if key in ("mask", "mask_texture") and isinstance(val, Mapping) and "image" in val:
            if val.get("component") not in (None, "b", "z"):
                _manifest_entry(manifest, "suspect", subject, "uv_animation mask texture reads blue channel in MToon")
            mtoon["uvAnimationMaskTexture"] = _make_tex_ref(val, images, "linear", subject, manifest)
        elif key in scalar_map:
            mtoon[scalar_map[key]] = float(val)
        else:
            _manifest_entry(manifest, "dropped", subject, f"kata_toon.uv_animation.{key} unsupported in VRM 1.0 MToon")


def _map_mtoon_shading_shift(
    val: Any,
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    if isinstance(val, Mapping) and "image" in val:
        if val.get("component") not in (None, "r", "x"):
            _manifest_entry(manifest, "suspect", subject, "shading_shift texture reads red channel in MToon")
        ref = _make_tex_ref(val, images, "linear", subject, manifest)
        if "scale" in val and _is_number(val["scale"]):
            ref["scale"] = float(val["scale"])
        mtoon["shadingShiftTexture"] = ref
        if "factor" in val and _is_number(val["factor"]):
            mtoon["shadingShiftFactor"] = float(mtoon.get("shadingShiftFactor", 0.0)) + float(val["factor"])
    else:
        mtoon["shadingShiftFactor"] = float(mtoon.get("shadingShiftFactor", 0.0)) + float(val)


def _apply_mtoon_ramp(
    val: Mapping[str, Any],
    mtoon: dict[str, Any],
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    fitted = _fit_ramp(val, subject, manifest)
    if fitted is not None:
        shift, toony = fitted
        mtoon["shadingShiftFactor"] = float(mtoon.get("shadingShiftFactor", 0.0)) + shift
        mtoon.setdefault("shadingToonyFactor", toony)


def _apply_kata_toon_field(
    key: str,
    val: Any,
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
) -> None:
    color_tex_keys = {
        "shade_color": ("shadeColorFactor", "shadeMultiplyTexture"),
        "matcap": ("matcapFactor", "matcapTexture"),
    }
    scalar_keys = {"shading_toony": "shadingToonyFactor", "gi_equalization": "giEqualizationFactor"}
    nested_handlers = {"outline": _map_mtoon_outline, "uv_animation": _map_mtoon_uv_animation}
    if key in color_tex_keys:
        _set_color_or_texture(val, mtoon, color_tex_keys[key], images, subject)
    elif key in scalar_keys:
        mtoon[scalar_keys[key]] = float(val)
    elif key == "rim":
        _map_mtoon_rim(val, mtoon, images, subject)
    elif key == "shading_shift":
        _map_mtoon_shading_shift(val, mtoon, images, subject, images.manifest)
    elif key in nested_handlers and isinstance(val, Mapping):
        nested_handlers[key](val, mtoon, images, subject, images.manifest)
    elif key == "ramp" and isinstance(val, Mapping):
        _apply_mtoon_ramp(val, mtoon, subject, images.manifest)
    else:
        _manifest_entry(images.manifest, "dropped", subject, f"kata_toon.{key} unsupported in VRM 1.0 MToon")


def _map_kata_toon_to_mtoon(
    mat_name: str,
    kata_toon: Mapping[str, Any],
    draw: Mapping[str, Any],
    images: _ImageRegistry,
) -> dict[str, Any] | None:
    subject = f"material {mat_name}"
    if kata_toon.keys() <= {"parallax"}:
        # It says nothing about how the surface is lit.
        if kata_toon:
            _manifest_entry(images.manifest, "dropped", subject, "kata_toon.parallax unsupported in VRM 1.0")
        # Writing the extension for draw state alone would switch viewers from PBR to MToon shading.
        for key in _MTOON_DRAW:
            if key in draw:
                _manifest_entry(
                    images.manifest, "dropped", subject, f"draw.{key} unsupported in VRM 1.0 without kata_toon"
                )
        return None
    mtoon: dict[str, Any] = {}
    if "depth_write" in draw:
        mtoon["transparentWithZWrite"] = bool(draw["depth_write"])
    if "render_queue" in draw:
        mtoon["renderQueueOffsetNumber"] = int(draw["render_queue"])
    for key, val in kata_toon.items():
        _apply_kata_toon_field(key, val, mtoon, images, subject)
    return mtoon or None
