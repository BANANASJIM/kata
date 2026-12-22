"""Cross-language schema sync tests keeping Python and Rust constants and standard attributes aligned."""

from __future__ import annotations

import json
import re
from pathlib import Path

from kata.core import material_schema, packing, standard
from kata.io.export import common as export_common

REPO_ROOT = Path(__file__).resolve().parents[2]
VIEW_MATERIAL_DIR = REPO_ROOT / "crates" / "kata-view" / "src" / "material"
VIEW_RECIPE_RS = REPO_ROOT / "crates" / "kata-view" / "src" / "recipe.rs"
HYBRID_SHADING_JSON = REPO_ROOT / "assets" / "shading" / "hybrid.json"
ASSETS_STANDARD_JSON = REPO_ROOT / "assets" / "standard.json"


def _camel_to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _rust_enum_variants(source: str, enum_name: str) -> set[str]:
    match = re.search(rf"pub enum {enum_name}\s*\{{([^}}]+)\}}", source, re.DOTALL)
    assert match is not None, f"enum {enum_name} not found"
    variants: set[str] = set()
    for raw_line in match.group(1).splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line or line.startswith("#["):
            continue
        variant = line.rstrip(",").split("=", 1)[0].strip()
        if variant:
            variants.add(_camel_to_snake(variant))
    return variants


def _rust_struct_serde_fields(source: str, struct_name: str) -> set[str]:
    match = re.search(rf"struct {struct_name}\s*\{{([^}}]+)\}}", source, re.DOTALL)
    assert match is not None, f"struct {struct_name} not found"
    fields: set[str] = set()
    pending_rename: str | None = None
    for raw_line in match.group(1).splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        rename = re.search(r'rename\s*=\s*"([^"]+)"', line)
        if rename is not None:
            pending_rename = rename.group(1)
        if line.startswith("#["):
            continue
        field_match = re.match(r"(?:pub(?:\([^)]*\))?\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*:", line)
        if field_match is not None:
            fields.add(pending_rename or field_match.group(1))
            pending_rename = None
    return fields


def test_material_schema_matches_rust_view_parser() -> None:
    parse_rs = (VIEW_MATERIAL_DIR / "parse.rs").read_text(encoding="utf-8")
    types_rs = (VIEW_MATERIAL_DIR / "types.rs").read_text(encoding="utf-8")
    recipe_rs = VIEW_RECIPE_RS.read_text(encoding="utf-8")

    # Top-level sections in Rust `struct Sections`.
    assert _rust_struct_serde_fields(parse_rs, "Sections") == material_schema.MATERIAL_SECTIONS

    # `draw.*` keys matched in `parse_draw_state`.
    draw_fn = re.search(r"fn parse_draw_state\b(.*?)^\}", parse_rs, re.DOTALL | re.MULTILINE)
    assert draw_fn is not None
    draw_keys = set(re.findall(r'^\s*"([a-z_]+)"\s*=>', draw_fn.group(1), re.MULTILINE))
    assert draw_keys == material_schema.DRAW_KEYS

    # `draw.alpha_mode` string values matched in `parse_draw_state`.
    alpha_modes = set(re.findall(r'Some\("([a-z_]+)"\)\s*=>\s*AlphaMode::', draw_fn.group(1)))
    assert alpha_modes == material_schema.ALPHA_MODES
    assert set(material_schema.ALPHA_MODE_GLTF) == material_schema.ALPHA_MODES

    # Enums in `kata-view/src/material/types.rs`.
    assert _rust_enum_variants(types_rs, "BlendMode") == material_schema.BLEND_MODES
    assert _rust_enum_variants(types_rs, "CompareOp") == material_schema.COMPARE_OPS
    assert _rust_enum_variants(types_rs, "StencilOp") == material_schema.STENCIL_OPS

    # Struct fields in `RawStencil`, `RawStencilPass`, and `RawShadowReceive`.
    stencil_fields = _rust_struct_serde_fields(parse_rs, "RawStencil")
    assert stencil_fields - {"passes"} == material_schema.STENCIL_STATE_KEYS
    stencil_pass_fields = _rust_struct_serde_fields(parse_rs, "RawStencilPass")
    assert stencil_pass_fields - {"enabled"} == material_schema.STENCIL_STATE_KEYS
    assert _rust_struct_serde_fields(parse_rs, "RawShadowReceive") == material_schema.SHADOW_RECEIVE_KEYS

    # Top-level `kata_toon` keys from `assets/shading/hybrid.json` inputs + `ramp.rs`.
    hybrid = json.loads(HYBRID_SHADING_JSON.read_text(encoding="utf-8"))
    hybrid_toon_keys = {
        entry["path"].split(".")[1] for entry in hybrid["inputs"].values() if entry["path"].startswith("kata_toon.")
    }
    ramp_rs = (VIEW_MATERIAL_DIR / "ramp.rs").read_text(encoding="utf-8")
    ramp_toon_keys = set(re.findall(r'kata_toon\.get\("([a-z_]+)"\)', ramp_rs))
    assert (hybrid_toon_keys | ramp_toon_keys) == material_schema.KATA_TOON_KEYS

    # Shadow layer count constant in `kata-view/src/recipe.rs`.
    layer_match = re.search(r"pub const MAX_SHADOW_LAYERS:\s*usize\s*=\s*(\d+);", recipe_rs)
    assert layer_match is not None
    assert int(layer_match.group(1)) == material_schema.MAX_SHADOW_LAYERS

    # Exporter unsupported draw-key lists stay valid subsets of `DRAW_KEYS`.
    assert set(export_common.GLTF_UNSUPPORTED_DRAW) <= material_schema.DRAW_KEYS
    assert set(export_common.VRM_UNSUPPORTED_DRAW) <= material_schema.DRAW_KEYS


MODEL_STANDARD_RS = REPO_ROOT / "crates" / "kata-model" / "src" / "standard.rs"
CARRY_RS = REPO_ROOT / "crates" / "kata-kernel" / "src" / "field" / "carry.rs"
BAKE_RS = REPO_ROOT / "crates" / "kata-kernel" / "src" / "bake.rs"


def test_single_canonical_attribute_standard_ssot() -> None:
    # `assets/standard.json` holds domain/character standards only — zero duplicate attribute table.
    assets_standard = json.loads(ASSETS_STANDARD_JSON.read_text(encoding="utf-8"))
    assert "attributes" not in assets_standard, (
        "assets/standard.json must not duplicate attribute specs; python/kata/core/standard.json is the single SSOT"
    )

    # Rust embeds `python/kata/core/standard.json` directly instead of maintaining a second table.
    model_standard_src = MODEL_STANDARD_RS.read_text(encoding="utf-8")
    assert 'include_str!("../../../python/kata/core/standard.json")' in model_standard_src

    # Vector transform loops in Rust read metadata from the single standard rather than hardcoded name lists.
    for path in (CARRY_RS, BAKE_RS):
        src = path.read_text(encoding="utf-8")
        assert "core_standard()" in src, f"{path} must query core_standard() for vector transforms"
        assert "vector_transform(" in src, f"{path} must query vector_transform() from the single standard"
        assert '"outline_normal"' not in src, f"{path} must not hardcode vector attribute name lists"
        assert '"shading_normal"' not in src, f"{path} must not hardcode vector attribute name lists"

    # Every native packing field must be registered in `python/kata/core/standard.json`.
    for element, col_name in packing.FIELDS:
        assert col_name in standard.GEOMETRY[element], (element, col_name)

    # All actively used discrete curve/AO/strand attributes are registered once with proper transfer rules.
    for col_name in ("curve_group", "curve_structure", "curve_braid_strand", "curve_bundle_role"):
        assert standard.GEOMETRY["point"][col_name] == {"type": "int32", "transfer": "majority"}
        assert standard.GEOMETRY["face"][col_name] == {"type": "int32", "transfer": "majority"}
        assert standard.GEOMETRY["edge"][col_name] == {"type": "int32", "transfer": "edge_split"}
    assert standard.GEOMETRY["point"]["curve_u"] == {"type": "float32", "transfer": "linear"}
    assert standard.GEOMETRY["face"]["strand_index"] == {"type": "int32", "transfer": "majority"}
    assert standard.GEOMETRY["point"]["ao"] == {"type": "float32", "transfer": "linear"}

    # Vector attributes declare explicit `transform` metadata in the single standard.
    assert standard.GEOMETRY["point"]["curve_normal"]["transform"] == "normal"
    assert standard.GEOMETRY["point"]["outline_normal"]["transform"] == "normal"
    assert standard.GEOMETRY["corner"]["normal"]["transform"] == "normal"
    assert standard.GEOMETRY["corner"]["shading_normal"]["transform"] == "normal"
    assert standard.GEOMETRY["corner"]["tangent"]["transform"] == "tangent"
