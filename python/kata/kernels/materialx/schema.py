from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from typing import Any

import MaterialX

_NORMAL_INPUTS = frozenset({"geometry_normal", "geometry_coat_normal"})
_BINDING_KEYS = frozenset({"image", "texcoord", "colorspace", "sampler", "scale", "component", "factor"})
_COMPONENTS = {"r": 0, "g": 1, "b": 2, "a": 3, "x": 0, "y": 1, "z": 2, "w": 3}

_VECTOR_WIDTHS = {"vector2": 2, "color3": 3, "vector3": 3, "color4": 4, "vector4": 4}
SAMPLER_INPUTS = ("uaddressmode", "vaddressmode", "filtertype")
_EPS = 1e-6

_ENCODERS: dict[str, Callable[[Any], Any]] = {
    "float": float,
    "boolean": bool,
    "color3": lambda v: MaterialX.Color3(*[float(c) for c in v]),
    "vector3": lambda v: MaterialX.Vector3(*[float(c) for c in v]),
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
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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


def _validate_binding_factor(key: str, inp_type: str, factor: Any) -> list[str]:
    if key in _NORMAL_INPUTS:
        return [f"open_pbr.{key}.factor: normal inputs use 'scale', not 'factor'"]
    return _validate_scalar(f"{key}.factor", inp_type, factor)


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
    if "factor" in binding:
        errors.extend(_validate_binding_factor(key, inp_type, binding["factor"]))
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
