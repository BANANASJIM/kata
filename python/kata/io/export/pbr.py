from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from kata.core.material_schema import check_outline_and_rim
from kata.core.value import Data
from kata.io.export.common import (
    _ALPHA_MODE_FROM_INT,
    _ALPHA_MODE_GLTF,
    _EPS,
    _GLTF_EXTENSION_DEFAULTS,
    _MATERIAL_SECTIONS,
    _RGB_CHANNELS,
    _TWO_STOPS,
    GLTF_UNSUPPORTED_DRAW,
    VRM_UNSUPPORTED_DRAW,
    _is_number,
    _manifest_entry,
)
from kata.io.export.textures import (
    _ImageRegistry,
    _is_gltf_anisotropy_map,
    _make_tex_ref,
    _pack_anisotropy_texture,
    _pack_base_with_alpha,
    _pack_metallic_roughness,
)
from kata.io.external import _open_pbr_roughness
from kata.kernels import materialx

if TYPE_CHECKING:
    from kata.core.value import Value


_ANISOTROPY = "specular_roughness_anisotropy"


def _validate_material_data(slot: str, held: Value | None) -> dict[str, Any]:
    if not isinstance(held, Data) or not isinstance(held.value, Mapping):
        message = f"material slot {slot!r} must be a Data mapping, got {type(held).__name__}"
        raise TypeError(message)
    unknown = sorted(set(held.value) - _MATERIAL_SECTIONS)
    if unknown:
        message = f"material {slot!r} has unknown top-level keys {unknown}; expected {sorted(_MATERIAL_SECTIONS)}"
        raise ValueError(message)
    toon = dict(held.value.get("kata_toon") or {})
    check_outline_and_rim(toon)
    return {
        "open_pbr": dict(held.value.get("open_pbr") or {}),
        "kata_toon": toon,
        "draw": dict(held.value.get("draw") or {}),
    }


def _color3(value: Any, default: list[float]) -> list[float]:
    if isinstance(value, (list, tuple)) and len(value) >= _RGB_CHANNELS:
        return [float(value[0]), float(value[1]), float(value[2])]
    if _is_number(value):
        s = float(value)
        return [s, s, s]
    return list(default)


def _equal_default(given: Any, default: Any) -> bool:
    if isinstance(default, list):
        if not isinstance(given, (list, tuple)) or len(given) != len(default):
            return False
        return all(abs(float(a) - float(b)) <= _EPS for a, b in zip(given, default, strict=True))
    return _is_number(given) and abs(float(given) - float(default)) <= _EPS


_GLTF_EXTENSION_GATES: dict[str, str] = {
    "iridescence_ior": "iridescence",
    "iridescence_thickness": "iridescence",
    "thickness": "transmission",
    "attenuation_color": "transmission",
    "dispersion": "transmission",
    "clearcoat_roughness": "clearcoat",
    "clearcoat_normal": "clearcoat",
}


def _extension_inactive(gltf_pbr: Mapping[str, Any], gate_key: str) -> bool:
    gate = gltf_pbr.get(gate_key, _GLTF_EXTENSION_DEFAULTS.get(gate_key, 0.0))
    return not isinstance(gate, Mapping) and _equal_default(gate, 0.0)


def _record_non_core_gltf_losses(
    gltf_pbr: Mapping[str, Any],
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    for key, default in _GLTF_EXTENSION_DEFAULTS.items():
        if key not in gltf_pbr:
            continue
        gate_key = _GLTF_EXTENSION_GATES.get(key)
        if gate_key is not None and _extension_inactive(gltf_pbr, gate_key):
            continue
        val = gltf_pbr[key]
        if isinstance(val, Mapping) or not _equal_default(val, default):
            _manifest_entry(manifest, "dropped", subject, f"gltf_pbr.{key} unsupported in core glTF 2.0 material")
    for geom_key in ("clearcoat_normal", "tangent"):
        if geom_key not in gltf_pbr:
            continue
        gate_key = _GLTF_EXTENSION_GATES.get(geom_key)
        if gate_key is not None and _extension_inactive(gltf_pbr, gate_key):
            continue
        _manifest_entry(manifest, "dropped", subject, f"gltf_pbr.{geom_key} unsupported in core glTF 2.0 material")


def _apply_emissive(
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    emissive = gltf_pbr.get("emissive")
    raw_strength = gltf_pbr.get("emissive_strength", 1.0)
    if isinstance(raw_strength, Mapping):
        _manifest_entry(manifest, "dropped", subject, "textured emissive_strength unsupported in core glTF 2.0")
        strength = 1.0
    else:
        strength = float(raw_strength)
    if isinstance(emissive, Mapping):
        mat["emissiveTexture"] = _make_tex_ref(emissive, images, "srgb", subject, manifest)
        base = _color3(emissive.get("factor"), [1.0, 1.0, 1.0])
    elif emissive is not None:
        base = _color3(emissive, [0.0, 0.0, 0.0])
    else:
        return
    scaled = [c * strength for c in base]
    if any(c < -_EPS for c in scaled):
        _manifest_entry(manifest, "converted", subject, f"emissiveFactor {scaled} clamped negative channels to 0.0")
    non_neg = [max(c, 0.0) for c in scaled]
    peak = max(non_neg)
    if peak > 1.0 + _EPS:
        mat["emissiveFactor"] = [c / peak for c in non_neg]
        mat["emissiveStrength"] = {"emissiveStrength": peak}
    else:
        clamped = [min(c, 1.0) for c in non_neg]
        if "emissiveTexture" in mat or any(c > _EPS for c in clamped):
            mat["emissiveFactor"] = clamped


def _apply_anisotropy(
    mat_name: str,
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    images: _ImageRegistry,
    manifest: list[dict[str, Any]],
) -> None:
    subject = f"material {mat_name}"
    raw_strength = gltf_pbr.get("anisotropy_strength")
    if raw_strength is None:
        return
    raw_rot = gltf_pbr.get("anisotropy_rotation")
    aniso: dict[str, Any] = {}
    if isinstance(raw_strength, Mapping) and "image" in raw_strength:
        raw_factor = float(raw_strength.get("factor", 1.0)) if _is_number(raw_strength.get("factor")) else 1.0
        strength = _clamp_unit(raw_factor, "anisotropyStrength", subject, manifest)
        aniso["anisotropyStrength"] = strength
        aniso["anisotropyTexture"] = _pack_anisotropy_texture(mat_name, raw_strength, images, manifest)
    elif _is_number(raw_strength):
        strength = _clamp_unit(float(raw_strength), "anisotropyStrength", subject, manifest)
        if strength <= _EPS and not raw_rot:
            return
        aniso["anisotropyStrength"] = strength
    else:
        return
    if isinstance(raw_rot, Mapping):
        _manifest_entry(
            manifest, "dropped", subject, "textured anisotropy_rotation unsupported in KHR_materials_anisotropy"
        )
    elif _is_number(raw_rot) and abs(float(raw_rot)) > _EPS:
        aniso["anisotropyRotation"] = float(raw_rot)
    mat["anisotropy"] = aniso


def _clamp_unit(value: float, field: str, subject: str, manifest: list[dict[str, Any]]) -> float:
    clamped = min(max(value, 0.0), 1.0)
    if abs(clamped - value) > _EPS:
        _manifest_entry(manifest, "converted", subject, f"{field} {value} clamped to [0, 1] -> {clamped}")
    return clamped


def _clamp_unit_vec(values: list[float], field: str, subject: str, manifest: list[dict[str, Any]]) -> list[float]:
    clamped = [min(max(v, 0.0), 1.0) for v in values]
    if any(abs(c - v) > _EPS for c, v in zip(clamped, values, strict=True)):
        _manifest_entry(manifest, "converted", subject, f"{field} {values} clamped to [0, 1] -> {clamped}")
    return clamped


def _apply_normal_and_occlusion(
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    normal = gltf_pbr.get("normal")
    if isinstance(normal, Mapping) and "image" in normal:
        ref = _make_tex_ref(normal, images, "linear", subject, manifest, raw_data=True)
        scale = normal.get("scale")
        if _is_number(scale):
            ref["scale"] = float(scale)
        elif isinstance(scale, (list, tuple)) and len(scale) == _TWO_STOPS:
            sx, sy = float(scale[0]), float(scale[1])
            avg = (sx + sy) * 0.5
            ref["scale"] = avg
            if abs(sx - sy) > _EPS:
                _manifest_entry(manifest, "converted", subject, f"anisotropic normal scale [{sx}, {sy}] -> {avg}")
        mat["normalTexture"] = ref
    occlusion = gltf_pbr.get("occlusion")
    if isinstance(occlusion, Mapping) and "image" in occlusion:
        comp = occlusion.get("component")
        if comp not in (None, "r", "x"):
            _manifest_entry(
                manifest, "suspect", subject, f"occlusion texture reads component {comp!r}; glTF reads red channel"
            )
        ref = _make_tex_ref(occlusion, images, "linear", subject, manifest)
        if "factor" in occlusion and _is_number(occlusion["factor"]):
            ref["strength"] = _clamp_unit(float(occlusion["factor"]), "occlusionTexture.strength", subject, manifest)
        mat["occlusionTexture"] = ref
    elif occlusion is not None and _is_number(occlusion) and abs(float(occlusion) - 1.0) > _EPS:
        _manifest_entry(manifest, "dropped", subject, "scalar occlusion unsupported without occlusionTexture")


def _apply_alpha_draw(
    draw: Mapping[str, Any],
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    mode = draw.get("alpha_mode")
    if mode is None and "alpha_mode" in gltf_pbr:
        raw_mode = gltf_pbr["alpha_mode"]
        mode = _ALPHA_MODE_FROM_INT.get(int(raw_mode), "opaque") if _is_number(raw_mode) else str(raw_mode)
    if mode is not None:
        if mode not in _ALPHA_MODE_GLTF:
            message = f"{subject}: invalid draw.alpha_mode {mode!r}"
            raise ValueError(message)
        mat["alphaMode"] = _ALPHA_MODE_GLTF[mode]
    cutoff = draw.get("alpha_cutoff", gltf_pbr.get("alpha_cutoff") if mode == "mask" else None)
    if cutoff is None:
        return
    if mat.get("alphaMode") == "MASK":
        val_c = float(cutoff)
        if val_c < 0.0:
            _manifest_entry(manifest, "converted", subject, f"alphaCutoff {val_c} clamped to >= 0.0 -> 0.0")
            val_c = 0.0
        mat["alphaCutoff"] = val_c
    elif "alpha_cutoff" in draw:
        _manifest_entry(manifest, "dropped", subject, "draw.alpha_cutoff ignored unless draw.alpha_mode is 'mask'")


def _apply_draw_core(  # noqa: PLR0913
    draw: Mapping[str, Any],
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    subject: str,
    *,
    for_vrm: bool,
    manifest: list[dict[str, Any]],
) -> None:
    _apply_alpha_draw(draw, gltf_pbr, mat, subject, manifest)
    if "double_sided" in draw:
        mat["doubleSided"] = bool(draw["double_sided"])
    unsupported = VRM_UNSUPPORTED_DRAW if for_vrm else GLTF_UNSUPPORTED_DRAW
    for key in unsupported:
        if key in draw:
            target = "VRM 1.0" if for_vrm else "plain glTF"
            _manifest_entry(manifest, "dropped", subject, f"draw.{key} unsupported in {target}")


def _translate_to_gltf_pbr(
    mat_name: str, material: Mapping[str, Any], images: _ImageRegistry
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Translate through MaterialX, carrying an anisotropy map that is already in glTF's encoding past its graph.

    The graph can only approximate a textured anisotropy, and replaces it with the roughness map when both are textured.
    """
    open_pbr = material["open_pbr"]
    aniso = open_pbr.get(_ANISOTROPY)
    encoded = (
        isinstance(aniso, Mapping)
        and not materialx.validate_open_pbr({_ANISOTROPY: aniso})
        and _is_gltf_anisotropy_map(aniso, images.values)
    )
    if encoded:
        rest = {key: val for key, val in open_pbr.items() if key != _ANISOTROPY}
        material = {**material, "open_pbr": rest}
    gltf_pbr, losses = materialx.translate_to_gltf_pbr(material, name=mat_name)
    if encoded or (isinstance(open_pbr.get("specular_roughness"), Mapping) and aniso is not None):
        gltf_pbr["anisotropy_strength"] = aniso
    tangent = gltf_pbr.get("tangent")
    if aniso is not None and isinstance(tangent, (list, tuple)) and tangent[2] == 0 and math.hypot(*tangent[:2]):
        gltf_pbr["anisotropy_rotation"] = math.atan2(tangent[1], tangent[0])
        del gltf_pbr["tangent"]
    return gltf_pbr, losses


def _preserve_roughness(mat: dict[str, Any], open_pbr: Mapping[str, Any]) -> None:
    # Clipping by the MaterialX graph makes distinct pairs indistinguishable, notably at strength 1.
    pbr = mat["pbrMetallicRoughness"]
    aniso = mat.get("anisotropy", {})
    if "metallicRoughnessTexture" in pbr or "anisotropyTexture" in aniso or open_pbr.get("coat_weight"):
        return
    roughness = open_pbr.get("specular_roughness")
    anisotropy = open_pbr.get(_ANISOTROPY, 0.0)
    if not _is_number(anisotropy) or not 0 <= anisotropy <= 1:
        return
    if roughness is None and anisotropy:
        roughness = materialx.open_pbr_schema()["specular_roughness"]["default"]
    if not _is_number(roughness) or not 0 <= roughness <= 1:
        return
    r, a = _open_pbr_roughness(pbr["roughnessFactor"], aniso.get("anisotropyStrength", 0.0))
    if abs(r - roughness) > _EPS or abs(a - anisotropy) > _EPS:
        mat["extras"] = {"kataRoughness": [roughness, anisotropy]}


def _translate_pbr_material(
    mat_name: str,
    material: Mapping[str, Any],
    images: _ImageRegistry,
    manifest: list[dict[str, Any]],
    *,
    for_vrm: bool,
) -> tuple[dict[str, Any], bool, bool]:
    subject = f"material {mat_name}"
    tx_input = {**material, "kata_toon": {}} if for_vrm else material
    gltf_pbr, mx_losses = _translate_to_gltf_pbr(mat_name, tx_input, images)
    for loss in mx_losses:
        kind = "suspect" if loss.get("input") == "translation" else "dropped"
        _manifest_entry(manifest, kind, subject, str(loss["reason"]))

    pbr: dict[str, Any] = {}
    base = gltf_pbr.get("base_color")
    alpha = gltf_pbr.get("alpha", 1.0)
    base_binding = base if isinstance(base, Mapping) and "image" in base else None
    alpha_binding = alpha if isinstance(alpha, Mapping) and "image" in alpha else None
    base_rgb = (
        _color3(base_binding.get("factor"), [1.0, 1.0, 1.0])
        if base_binding is not None
        else _color3(base, [1.0, 1.0, 1.0])
    )
    alpha_val = (
        float(alpha_binding["factor"])
        if alpha_binding is not None and _is_number(alpha_binding.get("factor"))
        else (1.0 if alpha_binding is not None else float(alpha))
    )
    pbr["baseColorFactor"] = _clamp_unit_vec([*base_rgb, alpha_val], "baseColorFactor", subject, manifest)
    if alpha_binding is not None:
        pbr["baseColorTexture"] = _pack_base_with_alpha(mat_name, base_binding, alpha_binding, images)
    elif base_binding is not None:
        pbr["baseColorTexture"] = _make_tex_ref(base_binding, images, "srgb", subject, manifest)

    rough = gltf_pbr.get("roughness")
    metal = gltf_pbr.get("metallic")
    rough_binding = rough if isinstance(rough, Mapping) and "image" in rough else None
    metal_binding = metal if isinstance(metal, Mapping) and "image" in metal else None
    raw_rough = (
        float(rough_binding.get("factor", 1.0))
        if rough_binding is not None
        else (1.0 if rough is None else float(rough))
    )
    raw_metal = (
        float(metal_binding.get("factor", 1.0))
        if metal_binding is not None
        else (0.0 if metal is None else float(metal))
    )
    mr_tex, (fallback_r, fallback_m) = _pack_metallic_roughness(
        mat_name, rough_binding, metal_binding, images, manifest
    )
    if mr_tex is not None:
        pbr["metallicRoughnessTexture"] = mr_tex
    else:
        if fallback_r is not None:
            raw_rough *= fallback_r
        if fallback_m is not None:
            raw_metal *= fallback_m
    pbr["roughnessFactor"] = _clamp_unit(raw_rough, "roughnessFactor", subject, manifest)
    pbr["metallicFactor"] = _clamp_unit(raw_metal, "metallicFactor", subject, manifest)

    mat: dict[str, Any] = {"pbrMetallicRoughness": pbr}
    _apply_normal_and_occlusion(gltf_pbr, mat, images, subject, manifest)
    _apply_emissive(gltf_pbr, mat, images, subject, manifest)
    _apply_anisotropy(mat_name, gltf_pbr, mat, images, manifest)
    _preserve_roughness(mat, material["open_pbr"])
    _record_non_core_gltf_losses(gltf_pbr, subject, manifest)
    _apply_draw_core(material.get("draw") or {}, gltf_pbr, mat, subject, for_vrm=for_vrm, manifest=manifest)
    return mat, rough_binding is not None, metal_binding is not None
