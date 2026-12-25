from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from kata.core.value import Data, Geometry, Image
from kata.io._mtoon import mtoon_to_structured
from kata.io.export.common import (
    _EPS,
    _IMAGE_PREFIX,
    _MATERIAL_PREFIX,
    _build_report,
    _manifest_entry,
    _material_name,
    _normalize_path,
)
from kata.io.export.deliver import NO_ORIGIN, Origin, material_slots, pick, with_faces
from kata.io.export.mtoon import _map_kata_toon_to_mtoon
from kata.io.export.pbr import _translate_pbr_material, _validate_material_data
from kata.io.export.textures import _ImageRegistry
from kata.kernels import native

if TYPE_CHECKING:
    from kata.core.value import Value


def _clamp_scalar(value: float, low: float | None, high: float | None) -> float:
    out = max(value, low) if low is not None else value
    return min(out, high) if high is not None else out


@functools.lru_cache(maxsize=1)
def _vrm1_mtoon_ranges() -> dict[str, tuple[float | None, float | None]]:
    return native.profile_mtoon_ranges("vrm1")


def _clamp_mtoon_preview(
    name: str,
    mtoon: dict[str, Any],
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    out = dict(mtoon)
    subject = f"material {name}"
    for field, (low, high) in _vrm1_mtoon_ranges().items():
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
    factor: Any = None,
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
    if factor is not None:
        binding["factor"] = factor
    return binding


def _pbr_emissive_preview(mat: Mapping[str, Any], open_pbr: dict[str, Any]) -> None:
    em_factor = mat.get("emissiveFactor")
    strength_ext = mat.get("emissiveStrength")
    strength = float(strength_ext["emissiveStrength"]) if isinstance(strength_ext, Mapping) else 1.0
    if "emissiveTexture" in mat:
        em = [float(c) for c in em_factor] if em_factor is not None else [1.0, 1.0, 1.0]
        peak = max(em)
        tint = [c / peak for c in em] if peak > _EPS else None
        factor = tint if tint is not None and any(abs(c - 1.0) > _EPS for c in tint) else None
        open_pbr["emission_color"] = _tex_ref_to_binding(mat["emissiveTexture"], factor=factor)
        open_pbr["emission_luminance"] = peak * strength
    elif em_factor is not None:
        em = [float(c) for c in em_factor]
        peak = max(em)
        if peak > _EPS:
            open_pbr["emission_color"] = [c / peak for c in em]
            open_pbr["emission_luminance"] = peak * strength


def _pbr_mr_preview(
    pbr: Mapping[str, Any],
    open_pbr: dict[str, Any],
    *,
    has_rough_tex: bool,
    has_metal_tex: bool,
) -> None:
    mr = pbr.get("metallicRoughnessTexture")
    if mr is not None and has_rough_tex:
        rf = pbr.get("roughnessFactor")
        factor = float(rf) if rf is not None and abs(float(rf) - 1.0) > _EPS else None
        open_pbr["specular_roughness"] = _tex_ref_to_binding(mr, component="g", factor=factor)
    elif "roughnessFactor" in pbr:
        open_pbr["specular_roughness"] = float(pbr["roughnessFactor"])
    if mr is not None and has_metal_tex:
        mf = pbr.get("metallicFactor")
        factor = float(mf) if mf is not None and abs(float(mf) - 1.0) > _EPS else None
        open_pbr["base_metalness"] = _tex_ref_to_binding(mr, component="b", factor=factor)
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
    base_rgb = [float(base_factor[0]), float(base_factor[1]), float(base_factor[2])]
    if "baseColorTexture" in pbr:
        tint = base_rgb if any(abs(c - 1.0) > _EPS for c in base_rgb) else None
        base_color: Any = _tex_ref_to_binding(pbr["baseColorTexture"], factor=tint)
    else:
        base_color = base_rgb
    open_pbr: dict[str, Any] = {"base_color": base_color}
    if float(base_factor[3]) < 1.0 - _EPS:
        open_pbr["geometry_opacity"] = float(base_factor[3])
    _pbr_mr_preview(pbr, open_pbr, has_rough_tex=has_rough_tex, has_metal_tex=has_metal_tex)
    if "normalTexture" in mat:
        nrm = mat["normalTexture"]
        open_pbr["geometry_normal"] = _tex_ref_to_binding(nrm, scale=nrm.get("scale"))
    aniso = mat.get("anisotropy")
    if isinstance(aniso, Mapping) and "anisotropyStrength" in aniso:
        open_pbr["specular_roughness_anisotropy"] = float(aniso["anisotropyStrength"])
    _pbr_emissive_preview(mat, open_pbr)
    return open_pbr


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
    *,
    origin: Origin = NO_ORIGIN,
) -> tuple[dict[str, Value], dict[str, Any]]:
    """Pure value transform translating `material/*` and `image/*` to target format approximations for preview.

    The returned dict can be passed directly to `kata.render(mapped, camera)` without `view` importing `io`.
    """
    if format not in ("gltf", "vrm1"):
        message = f"map_for_export format must be 'gltf' or 'vrm1', got {format!r}"
        raise ValueError(message)
    for_vrm = format == "vrm1"
    manifest: list[dict[str, Any]] = []
    delivery = pick(values, origin, manifest)
    selected_mats = material_slots(values, delivery)
    parts = with_faces(delivery.parts, manifest)
    mapped: dict[str, Value] = {
        slot: val
        for slot, val in delivery.values.items()
        if (slot in parts or not isinstance(val, Geometry))
        and not (isinstance(val, Data) and slot.startswith(_MATERIAL_PREFIX))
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
                kata_toon, draw_extra = mtoon_to_structured(clamped)
                draw |= draw_extra
        mapped[mat_slot] = Data({"open_pbr": open_pbr, "kata_toon": kata_toon, "draw": draw})
    for key, pixels in images.rgba8.items():
        mapped[f"{_IMAGE_PREFIX}{key}"] = Image(pixels, images.spaces[key])
    exported = delivery.exported({_normalize_path(slot): slot for slot in parts})
    return mapped, _build_report(manifest, exported=exported, skipped=delivery.skipped)
