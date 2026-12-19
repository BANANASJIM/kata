"""Official MaterialX adapter: the sole place `MaterialX` is imported.

Converts structured material dictionaries to and from standard `open_pbr_surface` `.mtlx` documents,
exposes the official OpenPBR Surface input schema, and runs MaterialX's built-in translation graphs.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import MaterialX
from MaterialX import PyMaterialXGenShader

_NORMAL_INPUTS = frozenset({"geometry_normal", "geometry_coat_normal"})
_BINDING_KEYS = frozenset({"image", "texcoord", "colorspace", "sampler", "scale", "component"})
_COMPONENTS = {"r": 0, "g": 1, "b": 2, "a": 3, "x": 0, "y": 1, "z": 2, "w": 3}
_INDEX_COMPONENT = ("r", "g", "b", "a")
_VECTOR_WIDTHS = {"vector2": 2, "color3": 3, "vector3": 3, "color4": 4, "vector4": 4}
_SAMPLER_INPUTS = ("uaddressmode", "vaddressmode", "filtertype")
_EPS = 1e-6

_ENCODERS: dict[str, Callable[[Any], Any]] = {
    "float": float,
    "boolean": bool,
    "color3": lambda v: MaterialX.Color3(*[float(c) for c in v]),
    "vector3": lambda v: MaterialX.Vector3(*[float(c) for c in v]),
}
_BINARY_OPS: dict[str, Callable[[float, float], float]] = {
    "add": lambda x, y: x + y,
    "subtract": lambda x, y: x - y,
    "multiply": lambda x, y: x * y,
    "divide": lambda x, y: x / y if abs(y) > _EPS else 0.0,
    "power": lambda x, y: (max(x, 0.0) ** y) if x >= 0.0 else 0.0,
}

# OpenPBR inputs dropped when translating to plain glTF PBR.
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
_STANDARD_TO_OPEN_PBR_GEOM = {
    "normal": "geometry_normal",
    "tangent": "geometry_tangent",
    "coat_normal": "geometry_coat_normal",
}
_GLTF_PASSTHROUGH_GEOM = {
    "geometry_normal": "normal",
    "geometry_tangent": "tangent",
    "geometry_coat_normal": "clearcoat_normal",
}


@functools.lru_cache(maxsize=1)
def _stdlib() -> Any:
    doc = MaterialX.createDocument()
    MaterialX.loadLibraries(MaterialX.getDefaultDataLibraryFolders(), MaterialX.getDefaultDataSearchPath(), doc)
    return doc


def _decode(type_name: str, text: str) -> Any:
    if not text:
        return None
    if type_name == "float":
        return float(text)
    if type_name == "integer":
        return int(text)
    if type_name == "boolean":
        return text.strip().lower() == "true"
    if type_name in _VECTOR_WIDTHS:
        return [float(part) for part in text.split(",")]
    return text


def _encode(type_name: str, value: Any) -> Any:
    encoder = _ENCODERS.get(type_name)
    return encoder(value) if encoder is not None else str(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _zero_for_type(type_name: str) -> Any:
    width = _VECTOR_WIDTHS.get(type_name)
    return [0.0] * width if width is not None else 0.0


@functools.lru_cache(maxsize=1)
def _cached_open_pbr_schema() -> dict[str, tuple[str, Any, str]]:
    nodedef = _stdlib().getMatchingNodeDefs("open_pbr_surface")[0]
    schema: dict[str, tuple[str, Any, str]] = {}
    for inp in nodedef.getInputs():
        inp_type = inp.getType()
        decoded = _decode(inp_type, inp.getValueString())
        frozen_default = tuple(decoded) if isinstance(decoded, list) else decoded
        schema[inp.getName()] = (inp_type, frozen_default, inp.getAttribute("uifolder") or "")
    return schema


def open_pbr_schema() -> dict[str, dict[str, Any]]:
    """Official OpenPBR Surface input schema read from MaterialX's `open_pbr_surface` nodedef."""
    return {
        name: {
            "type": inp_type,
            "default": list(default) if isinstance(default, tuple) else default,
            "folder": folder,
        }
        for name, (inp_type, default, folder) in _cached_open_pbr_schema().items()
    }


def _valid_scale(value: Any) -> bool:
    if _is_number(value):
        return True
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_number(item) for item in value)  # noqa: PLR2004


def _validate_binding_options(key: str, inp_type: str, binding: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if "texcoord" in binding:
        tc = binding["texcoord"]
        if not isinstance(tc, int) or isinstance(tc, bool) or tc < 0:
            errors.append(f"open_pbr.{key}.texcoord: must be a non-negative integer")
    if "colorspace" in binding and not isinstance(binding["colorspace"], str):
        errors.append(f"open_pbr.{key}.colorspace: must be a string")
    if "sampler" in binding and not isinstance(binding["sampler"], Mapping):
        errors.append(f"open_pbr.{key}.sampler: must be a mapping")
    if "component" in binding:
        if inp_type != "float":
            errors.append(f"open_pbr.{key}.component: only float inputs support channel extraction")
        elif binding["component"] not in _COMPONENTS:
            errors.append(f"open_pbr.{key}.component: must be one of {sorted(_COMPONENTS)}")
    if "scale" in binding and not _valid_scale(binding["scale"]):
        errors.append(f"open_pbr.{key}.scale: must be a number or 2-number sequence")
    return errors


def _validate_binding(key: str, inp_type: str, binding: Mapping[str, Any]) -> list[str]:
    if inp_type == "boolean":
        return [f"open_pbr.{key}: boolean input cannot bind a texture"]
    errors: list[str] = []
    unknown = sorted(set(binding) - _BINDING_KEYS)
    if unknown:
        errors.append(f"open_pbr.{key}: unknown texture binding keys {unknown}")
    image = binding.get("image")
    if not isinstance(image, str) or not image:
        errors.append(f"open_pbr.{key}.image: must be a non-empty slot path string")
    errors.extend(_validate_binding_options(key, inp_type, binding))
    return errors


def _validate_scalar(key: str, type_name: str, value: Any) -> list[str]:
    if type_name == "float" and not _is_number(value):
        return [f"open_pbr.{key}: expected float, got {type(value).__name__}"]
    if type_name == "boolean" and not isinstance(value, bool):
        return [f"open_pbr.{key}: expected boolean, got {type(value).__name__}"]
    if type_name in _VECTOR_WIDTHS:
        width = _VECTOR_WIDTHS[type_name]
        ok = isinstance(value, (list, tuple)) and len(value) == width and all(_is_number(item) for item in value)
        if not ok:
            return [f"open_pbr.{key}: expected {type_name} ({width} numbers), got {value!r}"]
    return []


def validate_open_pbr(params: Mapping[str, Any]) -> list[str]:
    """Check `open_pbr` input names and values against MaterialX's official OpenPBR nodedef."""
    schema = _cached_open_pbr_schema()
    errors: list[str] = []
    for key, value in params.items():
        if key not in schema:
            errors.append(f"open_pbr.{key}: unknown OpenPBR Surface input")
            continue
        inp_type = schema[key][0]
        if isinstance(value, Mapping):
            errors.extend(_validate_binding(key, inp_type, value))
        else:
            errors.extend(_validate_scalar(key, inp_type, value))
    return errors


def _add_image_node(
    nodegraph: Any,
    key: str,
    img_type: str,
    binding: Mapping[str, Any],
    filename: str,
) -> Any:
    image_node = nodegraph.addNode("image", f"img_{key}", img_type)
    file_input = image_node.setInputValue("file", filename, "filename")
    colorspace = binding.get("colorspace") or ("srgb_texture" if img_type == "color3" else None)
    if colorspace:
        file_input.setColorSpace(str(colorspace))
    sampler = binding.get("sampler")
    if isinstance(sampler, Mapping):
        for prop in _SAMPLER_INPUTS:
            if prop in sampler:
                image_node.setInputValue(prop, str(sampler[prop]), "string")
    texcoord = int(binding.get("texcoord", 0))
    if texcoord != 0:
        uv_node = nodegraph.addNode("texcoord", f"uv_{key}", "vector2")
        uv_node.setInputValue("index", texcoord, "integer")
        image_node.addInput("texcoord", "vector2").setConnectedNode(uv_node)
    return image_node


def _wire_texture(
    nodegraph: Any,
    shader: Any,
    key: str,
    binding: Mapping[str, Any],
    image_files: Mapping[str, str],
) -> None:
    inp_type = _cached_open_pbr_schema()[key][0]
    slot = str(binding["image"])
    is_normal = key in _NORMAL_INPUTS
    component = binding.get("component")
    img_type = "vector3" if is_normal else ("color4" if component else inp_type)
    leaf = _add_image_node(nodegraph, key, img_type, binding, image_files.get(slot, slot))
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
    output = nodegraph.addOutput(f"out_{key}", inp_type)
    output.setConnectedNode(leaf)
    shader.addInput(key, inp_type).setConnectedOutput(output)


def _build_open_pbr_doc(
    name: str,
    material: Mapping[str, Any],
    image_files: Mapping[str, str] | None = None,
) -> Any:
    open_pbr = material.get("open_pbr") or {}
    errors = validate_open_pbr(open_pbr)
    if errors:
        message = "; ".join(errors)
        raise ValueError(message)
    schema = _cached_open_pbr_schema()
    files = image_files or {}
    doc = MaterialX.createDocument()
    doc.importLibrary(_stdlib())
    safe = MaterialX.createValidName(name or "material")
    shader = doc.addNode("open_pbr_surface", f"SH_{safe}", "surfaceshader")
    nodegraph: Any = None
    for key, value in open_pbr.items():
        if isinstance(value, Mapping):
            if nodegraph is None:
                nodegraph = doc.addNodeGraph(f"NG_{safe}")
            _wire_texture(nodegraph, shader, key, value, files)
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
) -> str:
    """Serialize a structured material dict to standard zero-config `open_pbr_surface` `.mtlx` XML."""
    doc = _build_open_pbr_doc(name, material, image_files)
    options = MaterialX.XmlWriteOptions()
    options.writeXIncludeEnable = False
    options.elementPredicate = lambda elem: not elem.hasSourceUri()
    return str(MaterialX.writeToXmlString(doc, options))


# --- Pure-CPU evaluator for MaterialX's flattened official translation nodegraphs ---


class _TexVal:
    """A texture binding carried through a flattened translation graph, with an optional scalar/color multiplier."""

    __slots__ = ("binding", "factor", "notes")

    def __init__(self, binding: dict[str, Any], factor: Any = None, notes: tuple[str, ...] = ()) -> None:
        self.binding = binding
        self.factor = factor
        self.notes = notes


def _as_vec(value: Any, width: int) -> list[float]:
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value[:width]]
    scalar = float(value)
    return [scalar] * width


def _broadcast_op(left: Any, right: Any, op: Callable[[float, float], float]) -> Any:
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        width = len(left) if isinstance(left, (list, tuple)) else len(right)
        lv, rv = _as_vec(left, width), _as_vec(right, width)
        return [op(a, b) for a, b in zip(lv, rv, strict=True)]
    return op(float(left), float(right))


def _eval_roughness_anisotropy(roughness: float, anisotropy: float) -> list[float]:
    roughness_sqr = min(max(roughness * roughness, _EPS), 1.0)
    if anisotropy > 0.0:
        aspect = math.sqrt(1.0 - min(max(anisotropy, 0.0), 0.98))
        return [min(roughness_sqr / aspect, 1.0), roughness_sqr * aspect]
    return [roughness_sqr, roughness_sqr]


def _extract_image_binding(node: Any, image_prefix: str, images_seen: dict[str, str]) -> dict[str, Any]:
    file_inp = node.getInput("file")
    raw_file = file_inp.getValueString() if file_inp else ""
    slot = (
        f"{image_prefix}{Path(raw_file).stem}" if image_prefix and not raw_file.startswith(image_prefix) else raw_file
    )
    if raw_file:
        images_seen[slot] = raw_file
    binding: dict[str, Any] = {"image": slot}
    colorspace = file_inp.getColorSpace() if file_inp else ""
    if colorspace:
        binding["colorspace"] = colorspace
    sampler = {prop: inp.getValueString() for prop in _SAMPLER_INPUTS if (inp := node.getInput(prop)) is not None}
    if sampler:
        binding["sampler"] = sampler
    uv_inp = node.getInput("texcoord")
    uv_node = uv_inp.getConnectedNode() if uv_inp else None
    if uv_node is not None and uv_node.getCategory() == "texcoord":
        idx_inp = uv_node.getInput("index")
        if idx_inp is not None and idx_inp.getValueString():
            binding["texcoord"] = int(idx_inp.getValueString())
    return binding


class _GraphEvaluator:
    """Evaluate a flattened MaterialX translation NodeGraph on CPU without baking textures."""

    def __init__(self, image_prefix: str = "") -> None:
        self.image_prefix = image_prefix
        self.images_seen: dict[str, str] = {}
        self.scalar_notes: list[str] = []
        self._memo: dict[tuple[str, str], Any] = {}
        self._handlers: dict[str, Callable[[Any, str], Any]] = {
            "image": self._op_image,
            "tiledimage": self._op_image,
            "normalmap": self._op_normalmap,
            "normal": lambda _n, _o: None,
            "tangent": lambda _n, _o: None,
            "constant": lambda n, _o: self._in(n, "value"),
            "dot": lambda n, _o: self._in(n, "in"),
            "mix": self._op_mix,
            "sqrt": self._op_sqrt,
            "convert": self._op_convert,
            "dotproduct": self._op_dotproduct,
            "luminance": self._op_luminance,
            "extract": self._op_extract,
            "combine3": self._op_combine3,
            "roughness_anisotropy": self._op_roughness_anisotropy,
        }

    def eval_input(self, inp: Any) -> Any:
        out = inp.getConnectedOutput()
        if out is not None:
            return self.eval_port(out)
        node = inp.getConnectedNode()
        if node is not None:
            return self.eval_node(node, inp.getOutputString())
        val = _decode(inp.getType(), inp.getValueString())
        if val is not None:
            return val
        nodedef = inp.getParent().getNodeDef()
        default_inp = nodedef.getInput(inp.getName()) if nodedef is not None else None
        return _decode(default_inp.getType(), default_inp.getValueString()) if default_inp is not None else None

    def eval_port(self, port: Any) -> Any:
        node = port.getConnectedNode()
        if node is not None:
            return self.eval_node(node, port.getOutputString())
        return _decode(port.getType(), port.getValueString())

    def eval_node(self, node: Any, output_name: str = "") -> Any:
        key = (node.getNamePath(), output_name)
        if key not in self._memo:
            self._memo[key] = self._dispatch(node, output_name)
        return self._memo[key]

    def _in(self, node: Any, name: str, fallback: Any = None) -> Any:
        inp = node.getInput(name)
        if inp is None:
            nodedef = node.getNodeDef()
            default_inp = nodedef.getInput(name) if nodedef else None
            return _decode(default_inp.getType(), default_inp.getValueString()) if default_inp else fallback
        val = self.eval_input(inp)
        return fallback if val is None else val

    def _dispatch(self, node: Any, output_name: str) -> Any:
        cat = node.getCategory()
        if cat in _BINARY_OPS:
            return self._op_binary(cat, node)
        if cat in ("ifequal", "ifgreater", "ifgreatereq"):
            return self._op_cond(cat, node)
        handler = self._handlers.get(cat)
        if handler is not None:
            return handler(node, output_name)
        message = f"unsupported MaterialX translation node category: {cat!r}"
        raise ValueError(message)

    def _op_image(self, node: Any, _output: str) -> _TexVal:
        return _TexVal(_extract_image_binding(node, self.image_prefix, self.images_seen))

    def _op_normalmap(self, node: Any, _output: str) -> Any:
        src = self._in(node, "in")
        if not isinstance(src, _TexVal):
            return src
        binding = dict(src.binding)
        scale = self._in(node, "scale")
        if scale is not None and scale != 1.0:
            binding["scale"] = scale
        return _TexVal(binding, src.factor, src.notes)

    def _op_binary(self, cat: str, node: Any) -> Any:
        zero = _zero_for_type(node.getType())
        a = self._in(node, "in1")
        if cat in ("divide", "multiply") and not isinstance(a, _TexVal) and a == 0.0:
            return zero
        b = self._in(node, "in2")
        if (cat == "subtract" and isinstance(a, _TexVal) and a is b) or (
            cat == "multiply" and not isinstance(b, _TexVal) and b == 0.0
        ):
            return zero
        if isinstance(a, _TexVal) or isinstance(b, _TexVal):
            return self._combine_tex(cat, a, b)
        return _broadcast_op(a, b, _BINARY_OPS[cat])

    def _combine_tex(self, cat: str, a: Any, b: Any) -> _TexVal:
        tex, other = (a, b) if isinstance(a, _TexVal) else (b, a)
        if cat == "multiply" and not isinstance(other, _TexVal):
            if other in (1.0, [1.0, 1.0, 1.0]):
                return tex
            factor = other if tex.factor is None else _broadcast_op(tex.factor, other, _BINARY_OPS["multiply"])
            return _TexVal(tex.binding, factor, tex.notes)
        note = f"{cat} over textured input {tex.binding['image']}"
        return _TexVal(tex.binding, tex.factor, (*tex.notes, note))

    def _op_mix(self, node: Any, _output: str) -> Any:
        weight = self._in(node, "mix", 0.0)
        if not isinstance(weight, _TexVal):
            w = float(weight)
            if w <= _EPS:
                return self._in(node, "bg")
            if w >= 1.0 - _EPS:
                return self._in(node, "fg")
        fg, bg = self._in(node, "fg"), self._in(node, "bg")
        if isinstance(fg, _TexVal) or isinstance(bg, _TexVal):
            primary = fg if isinstance(fg, _TexVal) else bg
            note = f"mix over textured input {primary.binding['image']}"
            return _TexVal(primary.binding, primary.factor, (*primary.notes, note))
        if isinstance(weight, _TexVal):
            # Never substitute a scalar weight texture (e.g. coat_weight) for a color or roughness output.
            if fg != bg:
                self.scalar_notes.append(f"mix with textured weight {weight.binding['image']}")
            return bg
        return _broadcast_op(fg, bg, lambda x, y: x * float(weight) + y * (1.0 - float(weight)))

    def _op_cond(self, cat: str, node: Any) -> Any:
        v1, v2 = self._in(node, "value1", 0.0), self._in(node, "value2", 0.0)
        if isinstance(v1, _TexVal) or isinstance(v2, _TexVal):
            if (
                cat in ("ifgreater", "ifgreatereq")
                and isinstance(v1, _TexVal)
                and not isinstance(v2, _TexVal)
                and float(v2) <= 0.0
            ):
                return self._in(node, "in1")
            in1, in2 = self._in(node, "in1"), self._in(node, "in2")
            return in1 if in1 == in2 else in2
        if cat == "ifequal":
            taken = abs(float(v1) - float(v2)) <= _EPS
        elif cat == "ifgreater":
            taken = float(v1) > float(v2)
        else:
            taken = float(v1) >= float(v2)
        return self._in(node, "in1" if taken else "in2")

    def _op_sqrt(self, node: Any, _output: str) -> Any:
        val = self._in(node, "in", 0.0)
        return val if isinstance(val, _TexVal) else _broadcast_op(val, 0.0, lambda x, _: math.sqrt(max(x, 0.0)))

    def _op_convert(self, node: Any, _output: str) -> Any:
        val = self._in(node, "in")
        out_type = node.getType()
        if isinstance(val, _TexVal):
            return val
        if out_type == "float":
            return float(val) if not isinstance(val, (list, tuple)) else float(val[0])
        return _as_vec(val, _VECTOR_WIDTHS[out_type]) if out_type in _VECTOR_WIDTHS else val

    def _op_dotproduct(self, node: Any, _output: str) -> Any:
        a, b = self._in(node, "in1"), self._in(node, "in2")
        if isinstance(a, _TexVal) or isinstance(b, _TexVal):
            tex, other = (a, b) if isinstance(a, _TexVal) else (b, a)
            if isinstance(other, _TexVal):
                return _TexVal(tex.binding, tex.factor, (*tex.notes, f"dotproduct over {tex.binding['image']}"))
            weights = _as_vec(other, 3)
            if isinstance(tex.factor, (list, tuple)):
                scale = sum(f * w for f, w in zip(_as_vec(tex.factor, 3), weights, strict=True))
            else:
                base = float(tex.factor) if _is_number(tex.factor) else 1.0
                scale = base * sum(weights)
            factor = None if abs(scale - 1.0) <= _EPS else scale
            return _TexVal(tex.binding, factor, tex.notes)
        return sum(x * y for x, y in zip(_as_vec(a, 3), _as_vec(b, 3), strict=True))

    def _op_luminance(self, node: Any, _output: str) -> Any:
        val = self._in(node, "in")
        if isinstance(val, _TexVal):
            return val
        coeffs = self._in(node, "lumacoeffs", [0.2722287, 0.6740818, 0.0536895])
        lum = sum(c * w for c, w in zip(_as_vec(val, 3), _as_vec(coeffs, 3), strict=True))
        return [lum, lum, lum]

    def _op_extract(self, node: Any, _output: str) -> Any:
        val = self._in(node, "in")
        index = int(self._in(node, "index", 0))
        if isinstance(val, _TexVal):
            if "component" in val.binding:
                return val
            binding = dict(val.binding)
            binding["component"] = _INDEX_COMPONENT[index]
            return _TexVal(binding, val.factor, val.notes)
        return val[index] if isinstance(val, (list, tuple)) else float(val)

    def _op_combine3(self, node: Any, _output: str) -> Any:
        parts = [self._in(node, f"in{i}", 0.0) for i in (1, 2, 3)]
        if not any(isinstance(part, _TexVal) for part in parts):
            return [float(part) for part in parts]
        if all(isinstance(part, _TexVal) for part in parts):
            if parts[0] is parts[1] and parts[1] is parts[2]:
                return parts[0]
            images = {part.binding["image"] for part in parts}
            comps = tuple(part.binding.get("component") for part in parts)
            if len(images) == 1 and comps == ("r", "g", "b"):
                binding = {k: v for k, v in parts[0].binding.items() if k != "component"}
                return _TexVal(binding, parts[0].factor, parts[0].notes)
        first = next(part for part in parts if isinstance(part, _TexVal))
        note = f"combine3 over textured input {first.binding['image']}"
        return _TexVal(first.binding, first.factor, (*first.notes, note))

    def _op_roughness_anisotropy(self, node: Any, _output: str) -> Any:
        rough = self._in(node, "roughness", 0.0)
        aniso = self._in(node, "anisotropy", 0.0)
        if isinstance(rough, _TexVal):
            if isinstance(aniso, _TexVal):
                note = f"textured anisotropy {aniso.binding['image']} over textured roughness {rough.binding['image']}"
                return [rough, _TexVal(rough.binding, rough.factor, (*rough.notes, note))]
            return [rough, rough]
        if isinstance(aniso, _TexVal):
            roughness_sqr = min(max(float(rough) * float(rough), _EPS), 1.0)
            note = f"textured anisotropy {aniso.binding['image']}"
            return [_TexVal(aniso.binding, aniso.factor, (*aniso.notes, note)), roughness_sqr]
        return _eval_roughness_anisotropy(float(rough), float(aniso))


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
            values[inp.getName()] = evaluated.binding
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
    evaluator = _GraphEvaluator()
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
    open_pbr = material.get("open_pbr") or {}
    # MaterialX 1.39's open_pbr_to_standard_surface nodedef omits geometric vector inputs.
    for src, dst in _GLTF_PASSTHROUGH_GEOM.items():
        if src in open_pbr and dst not in gltf_pbr:
            gltf_pbr[dst] = _plain(open_pbr[src])
    for note in dict.fromkeys([*approx_notes, *evaluator.scalar_notes]):
        losses.append({"input": "translation", "reason": f"approximated {note} without texture baking"})
    return gltf_pbr, losses
