from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from kata.core.value import Data, Image
from kata.io.export.common import (
    _EPS,
    _IMAGE_PREFIX,
    _MATERIAL_PREFIX,
    _MM_PER_M,
    _VRM1_MTOON_RANGES,
    _build_report,
    _manifest_entry,
    _material_name,
)
from kata.io.export.geometry import _select_material_slots
from kata.io.export.mtoon import _map_kata_toon_to_mtoon
from kata.io.export.pbr import _translate_pbr_material, _validate_material_data
from kata.io.export.textures import _ImageRegistry

if TYPE_CHECKING:
    from collections.abc import Mapping

    from kata.core.value import Value


def _clamp_scalar(value: float, low: float | None, high: float | None) -> float:
    out = max(value, low) if low is not None else value
    return min(out, high) if high is not None else out


def _clamp_mtoon_preview(
    name: str,
    mtoon: dict[str, Any],
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    out = dict(mtoon)
    subject = f"material {name}"
    for field, (low, high) in _VRM1_MTOON_RANGES.items():
        if field not in out:
            continue
        asked = out[field]
        clamped: Any
        if isinstance(asked, list):
            clamped = [_clamp_scalar(float(v), low, high) for v in asked]
        elif isinstance(asked, int) and not isinstance(asked, bool):
            clamped = int(_clamp_scalar(float(asked), low, high))
        else:
            clamped = _clamp_scalar(float(asked), low, high)
        if clamped != asked:
            out[field] = clamped
            _manifest_entry(
                manifest, "converted", subject, f"mtoon.{field} {asked} is outside what vrm1 allows; wrote {clamped}"
            )
    return out


def _tex_ref_to_binding(
    ref: Mapping[str, Any],
    *,
    component: str | None = None,
    scale: float | None = None,
) -> dict[str, Any]:
    binding: dict[str, Any] = {"image": f"{_IMAGE_PREFIX}{ref['image']}"}
    if "sampler" in ref:
        binding["sampler"] = ref["sampler"]
    if "texCoord" in ref:
        binding["texcoord"] = int(ref["texCoord"])
    if component is not None:
        binding["component"] = component
    if scale is not None:
        binding["scale"] = float(scale)
    return binding


def _pbr_emissive_preview(mat: Mapping[str, Any], open_pbr: dict[str, Any]) -> None:
    if "emissiveTexture" in mat:
        open_pbr["emission_color"] = _tex_ref_to_binding(mat["emissiveTexture"])
        open_pbr["emission_luminance"] = 1.0
    elif "emissiveFactor" in mat:
        em = [float(c) for c in mat["emissiveFactor"]]
        peak = max(em)
        if peak > _EPS:
            open_pbr["emission_color"] = [c / peak for c in em]
            open_pbr["emission_luminance"] = peak


def _pbr_mr_preview(
    pbr: Mapping[str, Any],
    open_pbr: dict[str, Any],
    *,
    has_rough_tex: bool,
    has_metal_tex: bool,
) -> None:
    mr = pbr.get("metallicRoughnessTexture")
    if mr is not None and has_rough_tex:
        open_pbr["specular_roughness"] = _tex_ref_to_binding(mr, component="g")
    elif "roughnessFactor" in pbr:
        open_pbr["specular_roughness"] = float(pbr["roughnessFactor"])
    if mr is not None and has_metal_tex:
        open_pbr["base_metalness"] = _tex_ref_to_binding(mr, component="b")
    elif "metallicFactor" in pbr:
        open_pbr["base_metalness"] = float(pbr["metallicFactor"])


def _pbr_to_open_pbr_preview(
    mat: Mapping[str, Any],
    *,
    has_rough_tex: bool,
    has_metal_tex: bool,
) -> dict[str, Any]:
    pbr = mat.get("pbrMetallicRoughness") or {}
    base_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
    open_pbr: dict[str, Any] = {
        "base_color": (
            _tex_ref_to_binding(pbr["baseColorTexture"])
            if "baseColorTexture" in pbr
            else [float(base_factor[0]), float(base_factor[1]), float(base_factor[2])]
        )
    }
    if float(base_factor[3]) < 1.0 - _EPS:
        open_pbr["geometry_opacity"] = float(base_factor[3])
    _pbr_mr_preview(pbr, open_pbr, has_rough_tex=has_rough_tex, has_metal_tex=has_metal_tex)
    if "normalTexture" in mat:
        nrm = mat["normalTexture"]
        open_pbr["geometry_normal"] = _tex_ref_to_binding(nrm, scale=nrm.get("scale"))
    _pbr_emissive_preview(mat, open_pbr)
    return open_pbr


def _outline_preview(mtoon: Mapping[str, Any]) -> dict[str, Any] | None:
    texture = mtoon.get("outlineWidthMultiplyTexture")
    if texture is None and "outlineWidthMode" not in mtoon and "outlineWidthFactor" not in mtoon:
        return None
    mode = mtoon.get("outlineWidthMode")
    outline: dict[str, Any] = {"mode": "none"}
    if mode in ("worldCoordinates", "screenCoordinates"):
        world = mode == "worldCoordinates"
        outline = {"mode": "hull", "unit": "world_mm" if world else "screen_ratio"}
        if "outlineWidthFactor" in mtoon:
            outline["width"] = float(mtoon["outlineWidthFactor"]) * (_MM_PER_M if world else 1.0)
    if texture is not None:
        outline["width_texture"] = _tex_ref_to_binding(texture, component="g")
    return outline


def _rim_preview(mtoon: Mapping[str, Any]) -> dict[str, Any] | None:
    rim: dict[str, Any] = {}
    if "rimMultiplyTexture" in mtoon:
        rim["color"] = _tex_ref_to_binding(mtoon["rimMultiplyTexture"])
    elif "parametricRimColorFactor" in mtoon:
        rim["color"] = [float(c) for c in mtoon["parametricRimColorFactor"]]
    for mtoon_key, kata_key in (
        ("rimLightingMixFactor", "lighting_mix"),
        ("parametricRimFresnelPowerFactor", "fresnel_power"),
        ("parametricRimLiftFactor", "lift"),
    ):
        if mtoon_key in mtoon:
            rim[kata_key] = float(mtoon[mtoon_key])
    return rim or None


def _uv_anim_preview(mtoon: Mapping[str, Any]) -> dict[str, Any] | None:
    uv_anim: dict[str, Any] = {}
    if "uvAnimationMaskTexture" in mtoon:
        uv_anim["mask"] = _tex_ref_to_binding(mtoon["uvAnimationMaskTexture"])
    for mtoon_key, kata_key in (
        ("uvAnimationScrollXSpeedFactor", "scroll_x"),
        ("uvAnimationScrollYSpeedFactor", "scroll_y"),
        ("uvAnimationRotationSpeedFactor", "rotation"),
    ):
        if mtoon_key in mtoon:
            uv_anim[kata_key] = float(mtoon[mtoon_key])
    return uv_anim or None


def _preview_color_or_tex(mtoon: Mapping[str, Any], tex_key: str, factor_key: str) -> Any:
    if tex_key in mtoon:
        return _tex_ref_to_binding(mtoon[tex_key])
    if factor_key in mtoon:
        return [float(c) for c in mtoon[factor_key]]
    return None


def _mtoon_to_kata_toon_preview(mtoon: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    draw_extra: dict[str, Any] = {}
    if "transparentWithZWrite" in mtoon:
        draw_extra["depth_write"] = bool(mtoon["transparentWithZWrite"])
    if "renderQueueOffsetNumber" in mtoon:
        draw_extra["render_queue"] = int(mtoon["renderQueueOffsetNumber"])
    scalar_pairs = (
        ("shadingShiftFactor", "shading_shift"),
        ("shadingToonyFactor", "shading_toony"),
        ("giEqualizationFactor", "gi_equalization"),
    )
    toon: dict[str, Any] = {kata_k: float(mtoon[mtoon_k]) for mtoon_k, kata_k in scalar_pairs if mtoon_k in mtoon}
    if "shadingShiftTexture" in mtoon:
        texture = mtoon["shadingShiftTexture"]
        shift = _tex_ref_to_binding(texture, scale=texture.get("scale"))
        if "shading_shift" in toon:
            shift["factor"] = toon["shading_shift"]
        toon["shading_shift"] = shift
    optional_fields = (
        ("shade_color", _preview_color_or_tex(mtoon, "shadeMultiplyTexture", "shadeColorFactor")),
        ("matcap", _preview_color_or_tex(mtoon, "matcapTexture", "matcapFactor")),
        ("outline", _outline_preview(mtoon)),
        ("rim", _rim_preview(mtoon)),
        ("uv_animation", _uv_anim_preview(mtoon)),
    )
    toon |= {key: val for key, val in optional_fields if val is not None}
    return toon, draw_extra


def _draw_from_gltf_mat(mat: Mapping[str, Any]) -> dict[str, Any]:
    draw: dict[str, Any] = {}
    if "alphaMode" in mat:
        draw["alpha_mode"] = str(mat["alphaMode"]).lower()
    if "alphaCutoff" in mat:
        draw["alpha_cutoff"] = float(mat["alphaCutoff"])
    if "doubleSided" in mat:
        draw["double_sided"] = bool(mat["doubleSided"])
    return draw


def map_for_export(
    values: Mapping[str, Value],
    format: Literal["gltf", "vrm1"],  # noqa: A002
) -> tuple[dict[str, Value], dict[str, Any]]:
    """Pure value transform translating `material/*` and `image/*` to target format approximations for preview.

    The returned dict can be passed directly to `kata.render(mapped, camera)` without `view` importing `io`.
    """
    if format not in ("gltf", "vrm1"):
        message = f"map_for_export format must be 'gltf' or 'vrm1', got {format!r}"
        raise ValueError(message)
    for_vrm = format == "vrm1"
    manifest: list[dict[str, Any]] = []
    selected_mats, skipped = _select_material_slots(values)
    skipped_set = set(skipped)
    mapped: dict[str, Value] = {
        slot: val
        for slot, val in values.items()
        if slot not in skipped_set and not (isinstance(val, Data) and slot.startswith(_MATERIAL_PREFIX))
    }
    images = _ImageRegistry(values, manifest)
    for mat_slot in selected_mats:
        structured = _validate_material_data(mat_slot, values[mat_slot])
        name = _material_name(mat_slot)
        gltf_mat, has_rough_tex, has_metal_tex = _translate_pbr_material(
            name, structured, images, manifest, for_vrm=for_vrm
        )
        open_pbr = _pbr_to_open_pbr_preview(gltf_mat, has_rough_tex=has_rough_tex, has_metal_tex=has_metal_tex)
        draw = _draw_from_gltf_mat(gltf_mat)
        kata_toon: dict[str, Any] = {}
        if for_vrm:
            raw_mtoon = _map_kata_toon_to_mtoon(name, structured["kata_toon"], structured["draw"], images)
            if raw_mtoon is not None:
                clamped = _clamp_mtoon_preview(name, raw_mtoon, manifest)
                kata_toon, draw_extra = _mtoon_to_kata_toon_preview(clamped)
                draw |= draw_extra
        mapped[mat_slot] = Data({"open_pbr": open_pbr, "kata_toon": kata_toon, "draw": draw})
    for key, pixels in images.rgba8.items():
        mapped[f"{_IMAGE_PREFIX}{key}"] = Image(pixels, images.spaces[key])
    return mapped, _build_report(manifest, skipped)
