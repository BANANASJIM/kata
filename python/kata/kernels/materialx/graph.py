from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kata.kernels.materialx.schema import (
    _EPS,
    _VECTOR_WIDTHS,
    SAMPLER_INPUTS,
    _decode,
    _is_number,
    _zero_for_type,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


_INDEX_COMPONENT = ("r", "g", "b", "a")

_BINARY_OPS: dict[str, Callable[[float, float], float]] = {
    "add": lambda x, y: x + y,
    "subtract": lambda x, y: x - y,
    "multiply": lambda x, y: x * y,
    "divide": lambda x, y: x / y if abs(y) > _EPS else 0.0,
    "power": lambda x, y: (max(x, 0.0) ** y) if x >= 0.0 else 0.0,
}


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
    sampler = {prop: inp.getValueString() for prop in SAMPLER_INPUTS if (inp := node.getInput(prop)) is not None}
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

    def __init__(self, image_prefix: str = "", *, samplers: Mapping[str, Any] | None = None) -> None:
        self.samplers = samplers or {}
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
        binding = _extract_image_binding(node, self.image_prefix, self.images_seen)
        if node.getName() in self.samplers:
            binding["sampler"] = self.samplers[node.getName()]
        return _TexVal(binding)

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
            if abs(float(aniso)) > _EPS:
                self.scalar_notes.append(
                    f"scalar anisotropy {float(aniso):.4g} over textured roughness {rough.binding['image']}"
                )
            return [rough, rough]
        if isinstance(aniso, _TexVal):
            roughness_sqr = min(max(float(rough) * float(rough), _EPS), 1.0)
            note = f"textured anisotropy {aniso.binding['image']}"
            return [_TexVal(aniso.binding, aniso.factor, (*aniso.notes, note)), roughness_sqr]
        return _eval_roughness_anisotropy(float(rough), float(aniso))
