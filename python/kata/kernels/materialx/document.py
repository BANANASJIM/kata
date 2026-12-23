from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import MaterialX
from MaterialX import PyMaterialXGenShader

from kata.kernels.materialx.graph import _GraphEvaluator, _TexVal
from kata.kernels.materialx.schema import (
    _COMPONENTS,
    _EPS,
    _NORMAL_INPUTS,
    _VECTOR_WIDTHS,
    SAMPLER_INPUTS,
    _cached_open_pbr_schema,
    _encode,
    _is_number,
    _stdlib,
    validate_open_pbr,
)

_STANDARD_TO_OPEN_PBR_GEOM = {
    "normal": "geometry_normal",
    "tangent": "geometry_tangent",
    "coat_normal": "geometry_coat_normal",
}


def _flatten_translation(doc: Any) -> None:
    for ng in doc.getNodeGraphs():
        if not ng.hasSourceUri():
            ng.flattenSubgraphs("translation")


def _find_surface_shader(doc: Any, material: str | None) -> tuple[str, Any]:
    materials = [node for node in doc.getMaterialNodes() if not node.hasSourceUri()]
    if material is not None:
        chosen = next((node for node in materials if node.getName() == material), None)
        if chosen is None:
            known = [node.getName() for node in materials]
            message = f"material {material!r} not found in .mtlx document; available: {known}"
            raise ValueError(message)
        shader = chosen.getConnectedNode("surfaceshader")
        if shader is None:
            message = f"material {material!r} has no connected surfaceshader"
            raise ValueError(message)
        return chosen.getName(), shader
    if materials and (shader := materials[0].getConnectedNode("surfaceshader")) is not None:
        return materials[0].getName(), shader
    shaders = [
        node
        for node in doc.getNodes()
        if not node.hasSourceUri() and node.getCategory() in ("open_pbr_surface", "standard_surface")
    ]
    if shaders:
        return shaders[0].getName(), shaders[0]
    message = "no open_pbr_surface or standard_surface material found in .mtlx document"
    raise ValueError(message)


def _is_identity_factor(inp_type: str, factor: Any) -> bool:
    if inp_type == "float":
        return _is_number(factor) and abs(float(factor) - 1.0) <= _EPS
    if inp_type in _VECTOR_WIDTHS and isinstance(factor, (list, tuple)):
        return all(abs(float(c) - 1.0) <= _EPS for c in factor)
    return False


def _normalize_factor(inp_type: str, factor: Any) -> Any:
    if inp_type in _VECTOR_WIDTHS and _is_number(factor):
        return [float(factor)] * _VECTOR_WIDTHS[inp_type]
    return factor


def _read_shader_inputs(shader: Any, image_prefix: str) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    evaluator = _GraphEvaluator(image_prefix=image_prefix)
    values: dict[str, Any] = {}
    ignored: list[str] = []
    for inp in shader.getInputs():
        try:
            evaluated = evaluator.eval_input(inp)
        except ValueError:
            ignored.append(inp.getName())
            continue
        if isinstance(evaluated, _TexVal):
            entry = dict(evaluated.binding)
            if evaluated.factor is not None:
                inp_type = inp.getType()
                factor = _normalize_factor(inp_type, evaluated.factor)
                if not _is_identity_factor(inp_type, factor):
                    entry["factor"] = factor
            values[inp.getName()] = entry
        elif evaluated is not None:
            values[inp.getName()] = evaluated
    return values, evaluator.images_seen, ignored


def _capture_standard_geom(shader: Any, image_prefix: str) -> tuple[dict[str, Any], dict[str, str]]:
    evaluator = _GraphEvaluator(image_prefix=image_prefix)
    captured: dict[str, Any] = {}
    for src, dst in _STANDARD_TO_OPEN_PBR_GEOM.items():
        inp = shader.getInput(src)
        if inp is None:
            continue
        evaluated = evaluator.eval_input(inp)
        if isinstance(evaluated, _TexVal):
            captured[dst] = evaluated.binding
        elif evaluated is not None:
            captured[dst] = evaluated
    return captured, evaluator.images_seen


_COLORSPACE_MTLX = {"srgb": "srgb_texture", "linear": "lin_rec709", "raw": "raw"}


def _image_name(key: str) -> str:
    return f"img_{key}"


def _resolve_mtlx_colorspace(
    binding: Mapping[str, Any],
    *,
    img_type: str,
    is_normal: bool,
    slot_space: str | None,
) -> str | None:
    if is_normal:
        return None
    explicit = binding.get("colorspace")
    if explicit:
        return _COLORSPACE_MTLX.get(str(explicit), str(explicit))
    if slot_space is not None:
        if slot_space == "srgb":
            return "srgb_texture"
        if binding.get("component") is not None or img_type not in ("color3", "color4"):
            return None
        return _COLORSPACE_MTLX.get(slot_space)
    return "srgb_texture" if img_type == "color3" else None


def _add_image_node(  # noqa: PLR0913
    nodegraph: Any,
    key: str,
    img_type: str,
    binding: Mapping[str, Any],
    filename: str,
    *,
    is_normal: bool = False,
    slot_space: str | None = None,
) -> Any:
    image_node = nodegraph.addNode("image", _image_name(key), img_type)
    file_input = image_node.setInputValue("file", filename, "filename")
    colorspace = _resolve_mtlx_colorspace(binding, img_type=img_type, is_normal=is_normal, slot_space=slot_space)
    if colorspace:
        file_input.setColorSpace(str(colorspace))
    sampler = binding.get("sampler")
    if isinstance(sampler, Mapping):
        for prop in SAMPLER_INPUTS:
            if prop in sampler:
                image_node.setInputValue(prop, str(sampler[prop]), "string")
    texcoord = int(binding.get("texcoord", 0))
    if texcoord != 0:
        uv_node = nodegraph.addNode("texcoord", f"uv_{key}", "vector2")
        uv_node.setInputValue("index", texcoord, "integer")
        image_node.addInput("texcoord", "vector2").setConnectedNode(uv_node)
    return image_node


def _wire_texture(  # noqa: PLR0913
    nodegraph: Any,
    shader: Any,
    key: str,
    binding: Mapping[str, Any],
    *,
    image_files: Mapping[str, str],
    image_spaces: Mapping[str, str],
) -> None:
    inp_type = _cached_open_pbr_schema()[key][0]
    slot = str(binding["image"])
    is_normal = key in _NORMAL_INPUTS
    component = binding.get("component")
    img_type = "vector3" if is_normal else ("color4" if component else inp_type)
    leaf = _add_image_node(
        nodegraph,
        key,
        img_type,
        binding,
        image_files.get(slot, slot),
        is_normal=is_normal,
        slot_space=image_spaces.get(slot),
    )
    if component is not None:
        extract_node = nodegraph.addNode("extract", f"ext_{key}", "float")
        extract_node.addInput("in", img_type).setConnectedNode(leaf)
        extract_node.setInputValue("index", _COMPONENTS[str(component)], "integer")
        leaf = extract_node
    if is_normal:
        normal_node = nodegraph.addNode("normalmap", f"nm_{key}", "vector3")
        normal_node.addInput("in", "vector3").setConnectedNode(leaf)
        if "scale" in binding:
            scale = binding["scale"]
            if _is_number(scale):
                normal_node.setInputValue("scale", float(scale), "float")
            else:
                normal_node.setInputValue("scale", MaterialX.Vector2(float(scale[0]), float(scale[1])), "vector2")
        leaf = normal_node
    factor = binding.get("factor")
    if factor is not None and not is_normal and not _is_identity_factor(inp_type, factor):
        mul_node = nodegraph.addNode("multiply", f"mul_{key}", inp_type)
        mul_node.addInput("in1", inp_type).setConnectedNode(leaf)
        mul_node.setInputValue("in2", _encode(inp_type, factor), inp_type)
        leaf = mul_node
    output = nodegraph.addOutput(f"out_{key}", inp_type)
    output.setConnectedNode(leaf)
    shader.addInput(key, inp_type).setConnectedOutput(output)


def _build_open_pbr_doc(
    name: str,
    material: Mapping[str, Any],
    image_files: Mapping[str, str] | None = None,
    image_spaces: Mapping[str, str] | None = None,
) -> Any:
    open_pbr = material.get("open_pbr") or {}
    errors = validate_open_pbr(open_pbr)
    if errors:
        message = "; ".join(errors)
        raise ValueError(message)
    schema = _cached_open_pbr_schema()
    files = image_files or {}
    spaces = image_spaces or {}
    doc = MaterialX.createDocument()
    doc.importLibrary(_stdlib())
    safe = MaterialX.createValidName(name or "material")
    shader = doc.addNode("open_pbr_surface", f"SH_{safe}", "surfaceshader")
    nodegraph: Any = None
    for key, value in open_pbr.items():
        if isinstance(value, Mapping):
            if nodegraph is None:
                nodegraph = doc.addNodeGraph(f"NG_{safe}")
            _wire_texture(nodegraph, shader, key, value, image_files=files, image_spaces=spaces)
        else:
            inp_type = schema[key][0]
            shader.setInputValue(key, _encode(inp_type, value), inp_type)
    doc.addMaterialNode(f"M_{safe}", shader)
    valid, details = doc.validate()
    if not valid:
        message = f"built invalid MaterialX document for {name!r}: {details}"
        raise ValueError(message)
    return doc


def to_mtlx(
    name: str,
    material: Mapping[str, Any],
    *,
    image_files: Mapping[str, str] | None = None,
    image_spaces: Mapping[str, str] | None = None,
) -> str:
    """Serialize a structured material dict to standard zero-config `open_pbr_surface` `.mtlx` XML."""
    doc = _build_open_pbr_doc(name, material, image_files, image_spaces)
    options = MaterialX.XmlWriteOptions()
    options.writeXIncludeEnable = False
    options.elementPredicate = lambda elem: not elem.hasSourceUri()
    return str(MaterialX.writeToXmlString(doc, options))


def from_mtlx(
    xml: str,
    *,
    material: str | None = None,
    image_prefix: str = "image/",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse an `.mtlx` XML string into a structured material dict (`open_pbr`, `kata_toon`, `draw`) and report.

    Accepts `open_pbr_surface` directly, or translates `standard_surface` through MaterialX's official
    `standard_surface_to_open_pbr_surface` translation graph.
    """
    doc = MaterialX.createDocument()
    try:
        MaterialX.readFromXmlString(doc, xml)
    except Exception as error:
        message = f"invalid MaterialX XML: {error}"
        raise ValueError(message) from error
    doc.importLibrary(_stdlib())
    valid, details = doc.validate()
    if not valid:
        message = f"invalid MaterialX XML: {details}"
        raise ValueError(message)
    mat_name, shader = _find_surface_shader(doc, material)
    translated_from = "standard_surface" if shader.getCategory() == "standard_surface" else None
    pre_geom: dict[str, Any] = {}
    pre_images: dict[str, str] = {}
    if translated_from:
        pre_geom, pre_images = _capture_standard_geom(shader, image_prefix)
        PyMaterialXGenShader.ShaderTranslator.create().translateShader(shader, "open_pbr_surface")
        _flatten_translation(doc)
    if shader.getCategory() != "open_pbr_surface":
        message = f"unsupported MaterialX shader category {shader.getCategory()!r}; expected open_pbr_surface"
        raise ValueError(message)
    open_pbr, images, ignored = _read_shader_inputs(shader, image_prefix)
    for dst, val in pre_geom.items():
        open_pbr.setdefault(dst, val)
    images = pre_images | images
    report: dict[str, Any] = {"material": mat_name, "images": images, "ignored": ignored}
    if translated_from:
        report["translated_from"] = translated_from
    return {"open_pbr": open_pbr, "kata_toon": {}, "draw": {}}, report
