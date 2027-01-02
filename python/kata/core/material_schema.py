"""Shared material schema constants used by shading validation, exporters, and cross-language sync tests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import resources
from numbers import Real
from typing import Any, NoReturn

import numpy as np

from kata.core.fields import no_key

MATERIAL_PREFIX = "material/"
IMAGE_PREFIX = "image/"
MATERIAL_SECTIONS = frozenset({"open_pbr", "kata_toon", "draw"})

# `shadow_threshold` needs a UV chart mirror-symmetric about u = 0.5, UV1 by convention: `shadow_threshold_uv` in
# `assets/protocol.json`.
KATA_TOON_KEYS = frozenset(
    {
        "shade_color",
        "mid_color",
        "shading_shift",
        "shading_toony",
        "gi_equalization",
        "matcap",
        "matcap_mask",
        "matcap_blend",
        "rim",
        "outline",
        "uv_animation",
        "parallax",
        "ramp",
        "ramp_id",
        "ramp_texture",
        "ramp_row_count",
        "occlusion",
        "occlusion_shadow_bias",
        "shadow_threshold",
        "shadow_threshold_mask",
        "shadow_transition",
        "reference_frame",
        "specular_band",
    }
)
MATCAP_BLEND_MODES = frozenset({"add", "multiply", "screen"})
TANGENT_AXES = frozenset({"u", "v"})
RAMP_INTERPOLATIONS = frozenset({"linear", "smooth", "step"})
RAMP_STOP_KEYWORDS = frozenset({"shade", "mid", "base"})
SPECULAR_BAND_KEYS = frozenset(
    {
        "strength",
        "width",
        "shift",
        "color",
        "sharpness",
        "secondary_strength",
        "secondary_width",
        "secondary_shift",
        "secondary_color",
        "secondary_sharpness",
        "tangent_axis",
        "shadow_gain",
        "view_pitch_clamp",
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
CULL_MODES = frozenset({"none", "front", "back"})
COMPARE_OPS = frozenset({"never", "less", "equal", "less_equal", "greater", "not_equal", "greater_equal", "always"})
STENCIL_OPS = frozenset(
    {"keep", "zero", "replace", "invert", "increment_clamp", "decrement_clamp", "increment_wrap", "decrement_wrap"}
)
STENCIL_STATE_KEYS = frozenset({"ref", "read_mask", "write_mask", "compare", "pass_op", "fail_op", "depth_fail_op"})
STENCIL_PASS_KEYS = STENCIL_STATE_KEYS | {"enabled", "opacity", "depth_compare", "cull", "blend_mode"}
SHADOW_RECEIVE_MODES = frozenset({"mix", "ramp"})
SHADOW_RECEIVE_KEYS = frozenset({"layer", "weight", "radius", "bias", "mode"})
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
_U32_MAX = 0xFFFF_FFFF


def check_keys(section: str, values: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(values) - allowed, key=str)
    if unknown:
        message = f"{section} {no_key(str(unknown[0]), sorted(allowed))}"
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
    outline = toon.get("outline")
    if (
        isinstance(outline, Mapping)
        and "min_width_px" in outline
        and "max_width_px" in outline
        and outline["min_width_px"] > outline["max_width_px"]
    ):
        message = (
            f"kata_toon.outline.min_width_px ({outline['min_width_px']:g}) "
            f"must be <= max_width_px ({outline['max_width_px']:g})"
        )
        raise ValueError(message)


_TEXTURE_BINDING_KEYS = frozenset(
    {"image", "texcoord", "colorspace", "sampler", "component", "scale", "offset", "factor", "transform", "extensions"}
)
_COLOR_TEXTURE_BINDING_KEYS = frozenset(
    {"image", "texcoord", "colorspace", "sampler", "factor", "transform", "extensions"}
)


def _int_range(label: str, value: Any, *, minimum: int, maximum: int = _U32_MAX) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
        _invalid(label, value, f"an integer in [{minimum}, {maximum}]")


def _check_scalar_texture_binding(label: str, value: Mapping[str, Any]) -> None:
    check_keys(label, value, _TEXTURE_BINDING_KEYS)
    check_image_slot_path(label, value.get("image"))
    for opt_key, kind in (
        ("texcoord", "texcoord"),
        ("colorspace", "string"),
        ("sampler", "object"),
        ("component", "component"),
        ("transform", "object"),
        ("extensions", "object"),
    ):
        if opt_key in value:
            _check_option(f"{label}.{opt_key}", kind, value[opt_key])
    for num_key in ("scale", "offset", "factor"):
        if num_key in value:
            _number(f"{label}.{num_key}", value[num_key], low=-_F32_MAX, high=_F32_MAX)


def _check_color_texture_binding(label: str, value: Any) -> None:
    if not isinstance(value, Mapping):
        _invalid(label, value, "a texture binding mapping with 'image'")
    check_keys(label, value, _COLOR_TEXTURE_BINDING_KEYS)
    check_image_slot_path(label, value.get("image"))
    for opt_key, kind in (
        ("texcoord", "texcoord"),
        ("colorspace", "string"),
        ("sampler", "object"),
        ("transform", "object"),
        ("extensions", "object"),
    ):
        if opt_key in value:
            _check_option(f"{label}.{opt_key}", kind, value[opt_key])
    if "factor" in value:
        _color(f"{label}.factor", value["factor"])


def _check_color_or_texture(label: str, value: Any) -> None:
    if isinstance(value, Mapping):
        _check_color_texture_binding(label, value)
        return
    _color(label, value)


def _check_scalar_or_texture(label: str, value: Any, *, low: float, high: float) -> None:
    if isinstance(value, Mapping):
        _check_scalar_texture_binding(label, value)
        return
    _number(label, value, low=low, high=high)


def _check_ramp_stop_color(label: str, value: Any) -> None:
    if isinstance(value, str):
        if value not in RAMP_STOP_KEYWORDS:
            _invalid(label, value, f"one of {sorted(RAMP_STOP_KEYWORDS)}, an RGB triple, or {{'multiply': [r, g, b]}}")
        return
    if isinstance(value, Mapping):
        check_keys(label, value, frozenset({"multiply"}))
        if "multiply" not in value:
            _invalid(label, value, "{'multiply': [r, g, b]}")
        _color(f"{label}.multiply", value["multiply"])
        return
    _color(label, value)


def _check_ramp_stops(label: str, stops: Any) -> None:
    if not isinstance(stops, (list, tuple)) or len(stops) < 2:  # noqa: PLR2004
        _invalid(label, stops, "a sequence of at least 2 ramp stops")
    for idx, stop in enumerate(stops):
        stop_label = f"{label}[{idx}]"
        if not isinstance(stop, Mapping):
            _invalid(stop_label, stop, "a stop mapping with 'at' and 'color'")
        check_keys(stop_label, stop, frozenset({"at", "color", "cool"}))
        if "at" not in stop:
            _invalid(f"{stop_label}.at", None, "a finite number")
        _number(f"{stop_label}.at", stop["at"], low=-_F32_MAX, high=_F32_MAX)
        if "color" in stop:
            _check_ramp_stop_color(f"{stop_label}.color", stop["color"])
        if "cool" in stop:
            _check_ramp_stop_color(f"{stop_label}.cool", stop["cool"])


def _check_ramp(ramp: Any) -> None:
    label = "kata_toon.ramp"
    if not isinstance(ramp, Mapping):
        _invalid(label, ramp, "a mapping with 'stops', 'interpolation', and/or 'rows'")
    check_keys(label, ramp, frozenset({"stops", "interpolation", "rows"}))
    if "interpolation" in ramp and (
        not isinstance(ramp["interpolation"], str) or ramp["interpolation"] not in RAMP_INTERPOLATIONS
    ):
        _invalid(f"{label}.interpolation", ramp["interpolation"], str(sorted(RAMP_INTERPOLATIONS)))
    if "stops" in ramp:
        _check_ramp_stops(f"{label}.stops", ramp["stops"])
    if "rows" in ramp:
        rows = ramp["rows"]
        if not isinstance(rows, Mapping):
            _invalid(f"{label}.rows", rows, "a mapping of integer row IDs to row specs")
        for row_key, row_val in rows.items():
            if (
                not isinstance(row_key, str)
                or not row_key.isascii()
                or not row_key.isdigit()
                or int(row_key) > _U32_MAX
            ):
                _invalid(f"{label}.rows[{row_key!r}]", row_key, "an ASCII u32 integer string key")
            row_label = f"{label}.rows.{row_key}"
            if not isinstance(row_val, Mapping):
                _invalid(row_label, row_val, "a mapping with 'stops' and optional 'interpolation'")
            check_keys(row_label, row_val, frozenset({"stops", "interpolation"}))
            if "interpolation" in row_val and (
                not isinstance(row_val["interpolation"], str) or row_val["interpolation"] not in RAMP_INTERPOLATIONS
            ):
                _invalid(f"{row_label}.interpolation", row_val["interpolation"], str(sorted(RAMP_INTERPOLATIONS)))
            _check_ramp_stops(f"{row_label}.stops", row_val.get("stops"))


_SPECULAR_BAND_BOUNDS: tuple[tuple[tuple[str, ...], float, float], ...] = (
    (("strength", "secondary_strength", "width", "secondary_width", "shadow_gain"), 0.0, _F32_MAX),
    (("shift", "secondary_shift"), -_F32_MAX, _F32_MAX),
    (("sharpness", "secondary_sharpness", "view_pitch_clamp"), 0.0, 1.0),
)


def _check_specular_band(band: Any) -> None:
    label = "kata_toon.specular_band"
    if not isinstance(band, Mapping):
        _invalid(label, band, f"a mapping with keys {sorted(SPECULAR_BAND_KEYS)}")
    check_keys(label, band, SPECULAR_BAND_KEYS)
    if "tangent_axis" in band and (
        not isinstance(band["tangent_axis"], str) or band["tangent_axis"] not in TANGENT_AXES
    ):
        _invalid(f"{label}.tangent_axis", band["tangent_axis"], str(sorted(TANGENT_AXES)))
    for keys, low, high in _SPECULAR_BAND_BOUNDS:
        for key in keys:
            if key in band:
                _check_scalar_or_texture(f"{label}.{key}", band[key], low=low, high=high)
    for key in ("color", "secondary_color"):
        if key in band:
            _check_color_or_texture(f"{label}.{key}", band[key])


def _check_ramp_id(value: Any) -> None:
    if isinstance(value, Mapping):
        _check_scalar_texture_binding("kata_toon.ramp_id", value)
        return
    _int_range("kata_toon.ramp_id", value, minimum=0)


def _check_matcap_blend(value: Any) -> None:
    if not isinstance(value, str) or value not in MATCAP_BLEND_MODES:
        _invalid("kata_toon.matcap_blend", value, str(sorted(MATCAP_BLEND_MODES)))


def _check_unit_scalar_or_texture(label: str, value: Any) -> None:
    _check_scalar_or_texture(label, value, low=0, high=1)


def _check_nonneg_scalar_or_texture(label: str, value: Any) -> None:
    _check_scalar_or_texture(label, value, low=0, high=_F32_MAX)


def check_npr_fields(toon: Mapping[str, Any]) -> None:
    """Validate stylized NPR fields of `kata_toon` against the shared schema."""
    validators = {
        "mid_color": lambda v: _check_color_or_texture("kata_toon.mid_color", v),
        "ramp_id": _check_ramp_id,
        "ramp_texture": lambda v: _check_color_texture_binding("kata_toon.ramp_texture", v),
        "ramp_row_count": lambda v: _int_range("kata_toon.ramp_row_count", v, minimum=1),
        "occlusion": lambda v: _check_unit_scalar_or_texture("kata_toon.occlusion", v),
        "occlusion_shadow_bias": lambda v: _check_nonneg_scalar_or_texture("kata_toon.occlusion_shadow_bias", v),
        "matcap_mask": lambda v: _check_unit_scalar_or_texture("kata_toon.matcap_mask", v),
        "matcap_blend": _check_matcap_blend,
        "ramp": _check_ramp,
        "specular_band": _check_specular_band,
    }
    for key, validator in validators.items():
        if key in toon:
            validator(toon[key])
