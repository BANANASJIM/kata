"""Shared material schema constants used by shading validation, exporters, and cross-language sync tests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import resources
from numbers import Real
from typing import Any, NoReturn

import numpy as np

MATERIAL_PREFIX = "material/"
IMAGE_PREFIX = "image/"
MATERIAL_SECTIONS = frozenset({"open_pbr", "kata_toon", "draw"})

# `shadow_threshold` needs a UV chart mirror-symmetric about u = 0.5, UV1 by convention: `shadow_threshold_uv` in
# `assets/protocol.json`.
KATA_TOON_KEYS = frozenset(
    {
        "shade_color",
        "shading_shift",
        "shading_toony",
        "gi_equalization",
        "matcap",
        "rim",
        "outline",
        "uv_animation",
        "parallax",
        "ramp",
        "shadow_threshold",
        "shadow_threshold_mask",
        "shadow_transition",
        "reference_frame",
        "specular_band",
    }
)
# The keys of `kata_toon.shadow_transition` and the defaults `assets/shading/hybrid.json` gives them.
SHADOW_TRANSITION_DEFAULTS = {
    "width": 0.015,
    "grazing_width": 0.055,
    "horizontal_start": 0.15,
    "horizontal_end": 0.85,
}
# VRM 1.0 / `assets/shading/hybrid.json` default for `kata_toon.rim.fresnel_power`.
RIM_FRESNEL_POWER_DEFAULT = 5.0
DRAW_KEYS = frozenset(
    {
        "alpha_mode",
        "alpha_cutoff",
        "blend_mode",
        "double_sided",
        "render_queue",
        "depth_write",
        "stencil",
        "cast_shadow",
        "receive_shadow",
    }
)
ALPHA_MODES = frozenset({"opaque", "mask", "blend"})
ALPHA_MODE_GLTF = {"opaque": "OPAQUE", "mask": "MASK", "blend": "BLEND"}
BLEND_MODES = frozenset({"alpha", "multiply", "add", "premultiplied"})
COMPARE_OPS = frozenset({"never", "less", "equal", "less_equal", "greater", "not_equal", "greater_equal", "always"})
STENCIL_OPS = frozenset(
    {"keep", "zero", "replace", "invert", "increment_clamp", "decrement_clamp", "increment_wrap", "decrement_wrap"}
)
STENCIL_STATE_KEYS = frozenset({"ref", "read_mask", "write_mask", "compare", "pass_op", "fail_op", "depth_fail_op"})
STENCIL_PASS_KEYS = STENCIL_STATE_KEYS | {"enabled", "opacity"}
SHADOW_RECEIVE_KEYS = frozenset({"layer", "weight", "radius", "bias"})
MAX_SHADOW_LAYERS = 4

OUTLINE_MODES = frozenset({"none", "hull"})
OUTLINE_UNITS = frozenset({"world_mm", "screen_ratio"})
_TOON_FIELDS: dict[str, dict[str, str]] = json.loads(
    resources.files(__package__).joinpath("toon_fields.json").read_text(encoding="utf-8")
)
OUTLINE_KEYS = frozenset(_TOON_FIELDS["outline"])
RIM_KEYS = frozenset(_TOON_FIELDS["rim"])
COMPONENT_INDEX = {"r": 0, "g": 1, "b": 2, "a": 3, "x": 0, "y": 1, "z": 2, "w": 3}
_RGB_CHANNELS = 3
_F32_MAX = float(np.finfo(np.float32).max)


def check_keys(section: str, values: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(values) - allowed, key=str)
    if unknown:
        message = f"{section} has unknown keys {unknown}; allowed: {sorted(allowed)}"
        raise ValueError(message)


def _invalid(label: str, value: Any, allowed: str) -> NoReturn:
    message = f"{label} got {value!r}; allowed: {allowed}"
    raise ValueError(message)


def check_image_slot_path(label: str, image: Any) -> None:
    if not isinstance(image, str) or not image.startswith(IMAGE_PREFIX) or len(image) == len(IMAGE_PREFIX):
        _invalid(f"{label}.image", image, "an 'image/<name>' slot path")


def _number(label: str, value: Any, *, low: float, high: float) -> None:
    numeric = isinstance(value, Real) and not isinstance(value, bool)
    if not numeric or not low <= value <= high:
        _invalid(label, value, f"a finite number in [{low:g}, {high:g}]")


def _color(label: str, value: Any) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != _RGB_CHANNELS:
        _invalid(label, value, "an RGB triple in [0, 1]")
    for i, channel in enumerate(value):
        _number(f"{label}[{i}]", channel, low=0, high=1)


def _check_option(path: str, kind: str, value: Any) -> None:
    if kind == "texcoord" and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
        _invalid(path, value, "a non-negative integer")
    if kind == "object" and not isinstance(value, Mapping):
        _invalid(path, value, "a sampler mapping")
    if kind == "string" and not isinstance(value, str):
        _invalid(path, value, "a color space name")
    if kind == "component" and value not in tuple(COMPONENT_INDEX):
        _invalid(path, value, ", ".join(COMPONENT_INDEX))


def _check_field(path: str, kind: str, value: Any) -> None:
    if kind in ("mode", "unit"):
        allowed = OUTLINE_MODES if kind == "mode" else OUTLINE_UNITS
        if not isinstance(value, str) or value not in allowed:
            _invalid(path, value, str(sorted(allowed)))
    elif kind == "width_texture" or (kind == "color" and isinstance(value, Mapping)):
        _check_fields(path, "width_texture" if kind == "width_texture" else "color_texture", value)
    elif kind in ("color", "rgb"):
        _color(path, value)
    elif kind in ("number", "nonnegative", "ratio"):
        _number(path, value, low=-_F32_MAX if kind == "number" else 0, high=1 if kind == "ratio" else _F32_MAX)
    else:
        _check_option(path, kind, value)


def _check_fields(label: str, section: str, fields: Any) -> None:
    rules = _TOON_FIELDS[section]
    if not isinstance(fields, Mapping):
        _invalid(label, fields, f"a mapping with keys {sorted(rules)}")
    check_keys(label, fields, frozenset(rules))
    if "image" in rules:
        check_image_slot_path(label, fields.get("image"))
    for key, value in fields.items():
        _check_field(f"{label}.{key}", rules[key], value)


def check_outline_and_rim(toon: Mapping[str, Any]) -> None:
    for section in ("outline", "rim"):
        if section in toon:
            _check_fields(f"kata_toon.{section}", section, toon[section])
