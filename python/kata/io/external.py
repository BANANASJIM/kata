"""Reading external 3D formats (glTF/GLB, VRM, FBX, PMX) as Kata values and a loss report.

External files produce plain values, not a Character. To bring them into a character, add them to a Library and
load them with a `load` step.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry, Image
from kata.kernels import native

if TYPE_CHECKING:
    from pathlib import Path

    from kata.core.value import Value

_EPS = 1e-6
_RGBA_LEN = 4
_DRAW_TOON_KEYS = {
    "order.queue_offset": ("render_queue", int),
    "order.z_write": ("depth_write", bool),
    "shadow.cast": ("cast_shadow", bool),
    "shadow.receive": ("receive_shadow", bool),
}


def _geometry(mesh: Mapping[str, Any], material: str | None, joints: list[str] | None) -> Geometry:
    whole: dict[str, Any] = {}
    if joints is not None and mesh.get("joints") is not None:
        whole["joints"] = joints
    if material is not None:
        whole["materials"] = [f"material/{material}"]
    geometry = packing.to_geometry(mesh, whole)
    if material is not None:
        geometry = geometry.replace(face={"material": np.zeros(len(geometry.face["size"]), dtype=np.uint16)})
    return geometry


def _binding(tex: Mapping[str, Any], *, scale: bool = False, subject: str, losses: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"image": f"image/{tex['image']}"}
    if tex.get("texCoord") is not None:
        out["texcoord"] = int(tex["texCoord"])
    if scale and tex.get("scale") is not None:
        out["scale"] = float(tex["scale"])
    if tex.get("sampler") is not None:
        out["sampler"] = dict(tex["sampler"])
    allowed = {"image", "texCoord", "sampler", *({"scale"} if scale else ())}
    for field, val in tex.items():
        if field not in allowed and val is not None:
            losses.append(f"{subject}: texture.{field}")
    return out


def _translate_pbr(pbr: Mapping[str, Any], open_pbr: dict[str, Any], subject: str, losses: list[str]) -> None:
    factor = pbr.get("baseColorFactor")
    base_tex = pbr.get("baseColorTexture")
    if base_tex is not None:
        open_pbr["base_color"] = _binding(base_tex, subject=subject, losses=losses)
        if factor is not None and any(abs(float(c) - 1.0) > _EPS for c in factor[:3]):
            losses.append(f"{subject}: baseColorFactor tint ignored when baseColorTexture is set")
    elif factor is not None:
        open_pbr["base_color"] = [float(c) for c in factor[:3]]
    if factor is not None and len(factor) >= _RGBA_LEN and float(factor[3]) < 1.0 - _EPS:
        open_pbr["geometry_opacity"] = float(factor[3])

    mr_tex = pbr.get("metallicRoughnessTexture")
    if mr_tex is not None:
        base_bind = _binding(mr_tex, subject=subject, losses=losses)
        open_pbr["specular_roughness"] = {**base_bind, "component": "g"}
        open_pbr["base_metalness"] = {**base_bind, "component": "b"}
        if pbr.get("roughnessFactor") is not None and abs(float(pbr["roughnessFactor"]) - 1.0) > _EPS:
            losses.append(f"{subject}: roughnessFactor ignored when metallicRoughnessTexture is set")
        if pbr.get("metallicFactor") is not None and abs(float(pbr["metallicFactor"]) - 1.0) > _EPS:
            losses.append(f"{subject}: metallicFactor ignored when metallicRoughnessTexture is set")
    else:
        if pbr.get("roughnessFactor") is not None:
            open_pbr["specular_roughness"] = float(pbr["roughnessFactor"])
        if pbr.get("metallicFactor") is not None:
            open_pbr["base_metalness"] = float(pbr["metallicFactor"])


def _translate_emission(raw_mat: Mapping[str, Any], open_pbr: dict[str, Any], subject: str, losses: list[str]) -> None:
    emissive_tex = raw_mat.get("emissiveTexture")
    factor = raw_mat.get("emissiveFactor")
    if emissive_tex is not None:
        open_pbr["emission_color"] = _binding(emissive_tex, subject=subject, losses=losses)
        lum = float(max(factor)) if factor else 1.0
        open_pbr["emission_luminance"] = lum
        if factor and lum > 0.0 and any(abs(float(c) - lum) > _EPS for c in factor):
            losses.append(f"{subject}: emissiveFactor tint ignored when emissiveTexture is set")
    elif factor is not None and max(factor) > 0.0:
        lum = float(max(factor))
        open_pbr["emission_luminance"] = lum
        open_pbr["emission_color"] = [float(c) / lum for c in factor]


def _channel_value(chan: Mapping[str, Any], subject: str, losses: list[str]) -> Any:
    tex = chan.get("texture")
    if tex is not None:
        bound = _binding(tex, subject=subject, losses=losses)
        if chan.get("component") is not None:
            bound["component"] = str(chan["component"])
        if chan.get("scale") is not None:
            bound["scale"] = float(chan["scale"])
        return bound
    if chan.get("baseTint") is not None:
        losses.append(f"{subject}: baseTint")
    return chan.get("value")


_DIRECT_TOON_KEYS = frozenset({"matcap", "shading_shift", "shading_toony", "gi_equalization"})
_GROUP_TOON_PREFIXES = ("rim.", "outline.", "uv_animation.")


def _assign_toon_channel(key: str, val: Any, kata_toon: dict[str, Any], draw: dict[str, Any]) -> bool:
    if key in _DRAW_TOON_KEYS:
        draw_key, cast = _DRAW_TOON_KEYS[key]
        draw[draw_key] = cast(val)
    elif key == "shade":
        kata_toon["shade_color"] = val
    elif key == "shadow_bias":
        kata_toon["shading_shift"] = val
    elif key == "outline.width" and isinstance(val, Mapping):
        kata_toon.setdefault("outline", {})["width_texture"] = val
    elif key in _DIRECT_TOON_KEYS:
        kata_toon[key] = val
    elif key.startswith(_GROUP_TOON_PREFIXES):
        group, sub = key.split(".", 1)
        kata_toon.setdefault(group, {})[sub] = val
    else:
        return False
    return True


def _translate_toon(
    toon: Mapping[str, Any], kata_toon: dict[str, Any], draw: dict[str, Any], subject: str, losses: list[str]
) -> None:
    if toon.get("class") is not None:
        losses.append(f"{subject}: toon.class")
    outline = toon.get("outline")
    if isinstance(outline, Mapping):
        kata_toon["outline"] = {k: v for k, v in outline.items() if v is not None}
    ramp = toon.get("ramp")
    if isinstance(ramp, Mapping):
        kata_toon["ramp"] = dict(ramp)
    for key, chan in (toon.get("channels") or {}).items():
        if isinstance(chan, Mapping):
            val = _channel_value(chan, f"{subject}.toon.{key}", losses)
            if val is not None and not _assign_toon_channel(key, val, kata_toon, draw):
                losses.append(f"{subject}: toon.channels.{key}")


def _translate_draw(raw_mat: Mapping[str, Any], draw: dict[str, Any]) -> None:
    if raw_mat.get("alphaMode") is not None:
        draw["alpha_mode"] = str(raw_mat["alphaMode"]).lower()
    if raw_mat.get("alphaCutoff") is not None:
        draw["alpha_cutoff"] = float(raw_mat["alphaCutoff"])
    if raw_mat.get("doubleSided") is not None:
        draw["double_sided"] = bool(raw_mat["doubleSided"])


def _translate_material(name: str, raw_mat: Mapping[str, Any], losses: list[str]) -> dict[str, Any]:
    subject = f"material/{name}"
    open_pbr: dict[str, Any] = {}
    kata_toon: dict[str, Any] = {}
    draw: dict[str, Any] = {}

    pbr = raw_mat.get("pbrMetallicRoughness")
    if isinstance(pbr, Mapping):
        _translate_pbr(pbr, open_pbr, subject, losses)
    if raw_mat.get("normalTexture") is not None:
        open_pbr["geometry_normal"] = _binding(raw_mat["normalTexture"], scale=True, subject=subject, losses=losses)
    if raw_mat.get("occlusionTexture") is not None:
        losses.append(f"{subject}: occlusionTexture")
    _translate_emission(raw_mat, open_pbr, subject, losses)
    _translate_draw(raw_mat, draw)

    toon = raw_mat.get("toon")
    if isinstance(toon, Mapping):
        _translate_toon(toon, kata_toon, draw, subject, losses)

    return {k: v for k, v in (("open_pbr", open_pbr), ("kata_toon", kata_toon), ("draw", draw)) if v}


def read(file: str | Path, *, mmd_unit_meters: float | None = None) -> tuple[dict[str, Value], dict[str, list[str]]]:
    """Read an external file into `{name: Value}` and `{"losses", "defaults", "warnings"}`.

    Keys are prefixed by kind: `part/<path>` (Geometry), `skeleton` (Skeleton), `material/<name>` (Data),
    `image/<name>` (Image), plus `mapping` and `drivers` (Data) when present.
    """
    raw = native.import_file(file, mmd_unit_meters=mmd_unit_meters)
    report: dict[str, list[str]] = {k: list(v) for k, v in raw["report"].items()}
    values: dict[str, Value] = {}
    joints: list[str] | None = None
    if raw["skeleton"] is not None:
        skeleton = packing.to_skeleton(raw["skeleton"])
        values["skeleton"] = skeleton
        joints = list(skeleton.names)
    values |= {f"part/{name}": _geometry(mesh, mat, joints) for name, (mesh, mat) in raw["parts"].items()}
    values |= {
        f"material/{name}": Data(_translate_material(name, material, report["losses"]))
        for name, material in raw["materials"].items()
    }
    values |= {f"image/{name}": Image(pixels, space) for name, (pixels, space) in raw["images"].items()}
    for key in ("mapping", "drivers"):
        if raw[key] is not None:
            values[key] = Data(raw[key])
    return values, report
