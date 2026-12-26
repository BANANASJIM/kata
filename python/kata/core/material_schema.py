"""Shared material schema constants used by shading validation, exporters, and cross-language sync tests."""

from __future__ import annotations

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
