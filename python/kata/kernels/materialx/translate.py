from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from MaterialX import PyMaterialXGenShader

from kata.kernels.materialx.document import (
    _build_open_pbr_doc,
    _flatten_translation,
    _image_name,
)
from kata.kernels.materialx.graph import _GraphEvaluator, _TexVal
from kata.kernels.materialx.schema import (
    _cached_open_pbr_schema,
)

_GLTF_UNSUPPORTED_OPEN_PBR: dict[str, str] = {
    "base_diffuse_roughness": "glTF PBR uses Lambertian diffuse without Oren-Nayar roughness",
    "subsurface_weight": "glTF PBR has no subsurface scattering lobe",
    "subsurface_color": "glTF PBR has no subsurface scattering lobe",
    "subsurface_radius": "glTF PBR has no subsurface scattering lobe",
    "subsurface_radius_scale": "glTF PBR has no subsurface scattering lobe",
    "subsurface_scatter_anisotropy": "glTF PBR has no subsurface scattering lobe",
    "transmission_scatter": "glTF PBR has no volumetric scattering term",
    "transmission_scatter_anisotropy": "glTF PBR has no volumetric scattering term",
    "transmission_dispersion_abbe_number": "open_pbr_to_standard_surface drops transmission_dispersion_abbe_number",
    "coat_roughness_anisotropy": "glTF clearcoat is isotropic",
    "coat_ior": "glTF clearcoat fixes coat IOR at 1.5",
    "coat_darkening": "glTF clearcoat has no configurable darkening factor",
    "geometry_coat_tangent": "glTF clearcoat has no tangent input",
}

_GLTF_PASSTHROUGH_GEOM = {
    "geometry_normal": "normal",
    "geometry_tangent": "tangent",
    "geometry_coat_normal": "clearcoat_normal",
}


def _non_default_losses(material: Mapping[str, Any]) -> list[dict[str, Any]]:
    schema = _cached_open_pbr_schema()
    open_pbr = material.get("open_pbr") or {}
    losses: list[dict[str, Any]] = []
    for key, reason in _GLTF_UNSUPPORTED_OPEN_PBR.items():
        if key in open_pbr:
            default = schema[key][1]
            expected = list(default) if isinstance(default, tuple) else default
            given = list(open_pbr[key]) if isinstance(open_pbr[key], tuple) else open_pbr[key]
            if given != expected:
                losses.append({"input": f"open_pbr.{key}", "reason": reason})
    kata_toon = material.get("kata_toon") or {}
    if kata_toon:
        losses.append(
            {
                "input": "kata_toon",
                "reason": f"plain glTF PBR drops kata_toon fields: {sorted(kata_toon)}",
            }
        )
    return losses


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def translate_to_gltf_pbr(
    material: Mapping[str, Any],
    *,
    name: str = "material",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Translate a structured material to `gltf_pbr` via MaterialX's official two-hop translation graphs.

    Executes `open_pbr_surface -> standard_surface -> gltf_pbr`, flattens the translation subgraphs,
    and evaluates them on CPU, returning `(gltf_pbr_inputs, losses)`.
    """
    doc = _build_open_pbr_doc(name, material)
    translator = PyMaterialXGenShader.ShaderTranslator.create()
    # MaterialX 1.39's ShaderTranslator drops multioutput port names across chained hops;
    # flattening after each hop eliminates multioutput nodes before the next hop runs.
    translator.translateAllMaterials(doc, "standard_surface")
    _flatten_translation(doc)
    translator.translateAllMaterials(doc, "gltf_pbr")
    _flatten_translation(doc)
    shader = next(node for node in doc.getMaterialNodes() if not node.hasSourceUri()).getConnectedNode("surfaceshader")
    # MaterialX image inputs cannot express separate glTF minification and magnification filters.
    open_pbr = material.get("open_pbr") or {}
    samplers = {
        _image_name(key): val["sampler"]
        for key, val in open_pbr.items()
        if isinstance(val, Mapping) and "sampler" in val
    }
    evaluator = _GraphEvaluator(samplers=samplers)
    gltf_pbr: dict[str, Any] = {}
    losses = _non_default_losses(material)
    approx_notes: list[str] = []
    for inp in shader.getInputs():
        evaluated = evaluator.eval_input(inp)
        if evaluated is None:
            continue
        if isinstance(evaluated, _TexVal):
            entry: dict[str, Any] = dict(evaluated.binding)
            if evaluated.factor is not None:
                entry["factor"] = evaluated.factor
            gltf_pbr[inp.getName()] = entry
            approx_notes.extend(evaluated.notes)
        else:
            gltf_pbr[inp.getName()] = evaluated
    # MaterialX 1.39's open_pbr_to_standard_surface nodedef omits geometric vector inputs.
    for src, dst in _GLTF_PASSTHROUGH_GEOM.items():
        if src in open_pbr and dst not in gltf_pbr:
            gltf_pbr[dst] = _plain(open_pbr[src])
    for note in dict.fromkeys([*approx_notes, *evaluator.scalar_notes]):
        losses.append({"input": "translation", "reason": f"approximated {note} without texture baking"})
    return gltf_pbr, losses
