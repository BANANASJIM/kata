"""Shared pure MToon 1.0 (`VRMC_materials_mtoon`) -> structured `kata_toon` + `draw` mapping."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_EPS = 1e-6
_MM_PER_M = 1000.0
_IMAGE_PREFIX = "image/"


def _parse_khr_transform(raw_tf: Mapping[str, Any]) -> tuple[dict[str, Any] | None, int | None]:
    tf: dict[str, Any] = {}
    for key in ("offset", "scale"):
        vec = raw_tf.get(key)
        if isinstance(vec, (list, tuple)) and len(vec) >= 2:  # noqa: PLR2004
            tf[key] = [float(vec[0]), float(vec[1])]
    if raw_tf.get("rotation") is not None:
        tf["rotation"] = float(raw_tf["rotation"])
    tc = int(raw_tf["texCoord"]) if raw_tf.get("texCoord") is not None else None
    return (tf or None), tc


def extract_texture_transform(
    ref: Mapping[str, Any],
    *,
    subject: str = "",
    losses: list[str] | None = None,
) -> tuple[dict[str, Any] | None, int | None]:
    """Extract `KHR_texture_transform` from a glTF texture ref's `extensions`, reporting only unknown extensions."""
    exts = ref.get("extensions")
    if not isinstance(exts, Mapping):
        return None, None
    raw_tf = exts.get("KHR_texture_transform")
    transform, texcoord = _parse_khr_transform(raw_tf) if isinstance(raw_tf, Mapping) else (None, None)
    if losses is not None:
        for ext_name, ext_val in exts.items():
            if ext_name != "KHR_texture_transform" and ext_val is not None:
                losses.append(f"{subject}: texture.extensions.{ext_name}")
    return transform, texcoord


def _tex_binding(
    ref: Mapping[str, Any],
    *,
    component: str | None = None,
    scale: bool = False,
    subject: str = "",
    losses: list[str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"image": f"{_IMAGE_PREFIX}{ref['image']}"}
    if ref.get("texCoord") is not None:
        out["texcoord"] = int(ref["texCoord"])
    if scale and ref.get("scale") is not None:
        out["scale"] = float(ref["scale"])
    if ref.get("sampler") is not None:
        out["sampler"] = dict(ref["sampler"])
    transform, tf_tc = extract_texture_transform(ref, subject=subject, losses=losses)
    if tf_tc is not None:
        out["texcoord"] = tf_tc
    if transform is not None:
        out["transform"] = transform
    if component is not None:
        out["component"] = component
    if losses is not None:
        allowed = {"image", "texCoord", "sampler", "extensions", *({"scale"} if scale else ())}
        for field, val in ref.items():
            if field not in allowed and val is not None:
                losses.append(f"{subject}: texture.{field}")
    return out


def _color_or_tex(
    mtoon: Mapping[str, Any],
    tex_key: str,
    factor_key: str,
    *,
    subject: str,
    losses: list[str] | None,
) -> Any:
    tex = mtoon.get(tex_key)
    factor = mtoon.get(factor_key)
    if tex is not None:
        binding = _tex_binding(tex, subject=f"{subject}.{tex_key}", losses=losses)
        if factor is not None and any(abs(float(c) - 1.0) > _EPS for c in factor[:3]):
            binding["factor"] = [float(c) for c in factor[:3]]
        return binding
    if factor is not None:
        return [float(c) for c in factor[:3]]
    return None


def _map_rim(mtoon: Mapping[str, Any], *, subject: str, losses: list[str] | None) -> dict[str, Any] | None:
    rim: dict[str, Any] = {}
    color = _color_or_tex(
        mtoon,
        "rimMultiplyTexture",
        "parametricRimColorFactor",
        subject=subject,
        losses=losses,
    )
    if color is not None:
        rim["color"] = color
    for mtoon_key, kata_key in (
        ("rimLightingMixFactor", "lighting_mix"),
        ("parametricRimFresnelPowerFactor", "fresnel_power"),
        ("parametricRimLiftFactor", "lift"),
    ):
        if mtoon.get(mtoon_key) is not None:
            rim[kata_key] = float(mtoon[mtoon_key])
    return rim or None


def _map_outline(mtoon: Mapping[str, Any], *, subject: str, losses: list[str] | None) -> dict[str, Any] | None:
    tex = mtoon.get("outlineWidthMultiplyTexture")
    has_mode = mtoon.get("outlineWidthMode") is not None
    has_width = mtoon.get("outlineWidthFactor") is not None
    has_color = mtoon.get("outlineColorFactor") is not None
    has_mix = mtoon.get("outlineLightingMixFactor") is not None
    if not (tex is not None or has_mode or has_width or has_color or has_mix):
        return None
    mode = mtoon.get("outlineWidthMode")
    outline: dict[str, Any] = {}
    if mode in ("worldCoordinates", "screenCoordinates"):
        world = mode == "worldCoordinates"
        outline["mode"] = "hull"
        outline["unit"] = "world_mm" if world else "screen_ratio"
        if has_width:
            outline["width"] = float(mtoon["outlineWidthFactor"]) * (_MM_PER_M if world else 1.0)
    elif has_mode or has_width:
        outline["mode"] = "none"
    if tex is not None:
        outline["width_texture"] = _tex_binding(
            tex,
            component="g",
            subject=f"{subject}.outlineWidthMultiplyTexture",
            losses=losses,
        )
    if has_color:
        outline["color"] = [float(c) for c in mtoon["outlineColorFactor"][:3]]
    if has_mix:
        outline["lighting_mix"] = float(mtoon["outlineLightingMixFactor"])
    return outline or None


def _map_uv_animation(mtoon: Mapping[str, Any], *, subject: str, losses: list[str] | None) -> dict[str, Any] | None:
    uv_anim: dict[str, Any] = {}
    if mtoon.get("uvAnimationMaskTexture") is not None:
        uv_anim["mask"] = _tex_binding(
            mtoon["uvAnimationMaskTexture"],
            component="b",
            subject=f"{subject}.uvAnimationMaskTexture",
            losses=losses,
        )
    for mtoon_key, kata_key in (
        ("uvAnimationScrollXSpeedFactor", "scroll_x"),
        ("uvAnimationScrollYSpeedFactor", "scroll_y"),
        ("uvAnimationRotationSpeedFactor", "rotation"),
    ):
        if mtoon.get(mtoon_key) is not None:
            uv_anim[kata_key] = float(mtoon[mtoon_key])
    return uv_anim or None


def mtoon_to_structured(
    mtoon: Mapping[str, Any],
    *,
    subject: str = "",
    losses: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map a `VRMC_materials_mtoon` 1.0 dict directly into `(kata_toon, draw)` dicts."""
    draw: dict[str, Any] = {}
    if mtoon.get("transparentWithZWrite") is not None:
        draw["depth_write"] = bool(mtoon["transparentWithZWrite"])
    if mtoon.get("renderQueueOffsetNumber") is not None:
        draw["render_queue"] = int(mtoon["renderQueueOffsetNumber"])

    scalar_pairs = (
        ("shadingShiftFactor", "shading_shift"),
        ("shadingToonyFactor", "shading_toony"),
        ("giEqualizationFactor", "gi_equalization"),
    )
    toon: dict[str, Any] = {
        kata_key: float(mtoon[mtoon_key]) for mtoon_key, kata_key in scalar_pairs if mtoon.get(mtoon_key) is not None
    }
    if mtoon.get("shadingShiftTexture") is not None:
        shift = _tex_binding(
            mtoon["shadingShiftTexture"],
            scale=True,
            subject=f"{subject}.shadingShiftTexture",
            losses=losses,
        )
        if "shading_shift" in toon:
            shift["factor"] = toon["shading_shift"]
        toon["shading_shift"] = shift

    optional_fields = (
        (
            "shade_color",
            _color_or_tex(mtoon, "shadeMultiplyTexture", "shadeColorFactor", subject=subject, losses=losses),
        ),
        (
            "matcap",
            _color_or_tex(mtoon, "matcapTexture", "matcapFactor", subject=subject, losses=losses),
        ),
        ("rim", _map_rim(mtoon, subject=subject, losses=losses)),
        ("outline", _map_outline(mtoon, subject=subject, losses=losses)),
        ("uv_animation", _map_uv_animation(mtoon, subject=subject, losses=losses)),
    )
    toon |= {key: val for key, val in optional_fields if val is not None}
    return toon, draw
