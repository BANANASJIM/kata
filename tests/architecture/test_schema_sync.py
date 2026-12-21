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


# Explicit correspondence between Rust `assets/standard.json["attributes"]` (used by `kata-kernel::resample`)
# and Python `python/kata/core/standard.json["geometry"]` (used by `kata.core.transfer` and `kata.core.packing`).
# Each tuple is `(python_element, python_column, expected_rust_level_override)`.
RUST_TO_PYTHON_STANDARD_COLUMNS: dict[str, tuple[str, str, str | None]] = {
    "positions": ("point", "position", None),
    "normals": ("corner", "normal", None),
    "uvs": ("corner", "uv", None),
    "joints": ("point", "skin_joint", None),
    "weights": ("point", "skin_weight", None),
    "morphs.positions": ("point", "morph/*", None),
    # Rust `Mesh::morphs` stores optional normal deltas at corner level when carried by resampling.
    "morphs.normals": ("point", "morph/*", "corner"),
    "point_ids": ("point", "id", None),
    "face_ids": ("face", "id", None),
    "regions": ("face", "region/*", None),
    # Python stores landmarks in `Geometry.whole["landmarks"]` while Rust resamples them per face.
    "landmarks": ("whole", "landmarks", "face"),
}


def test_standard_json_attributes_stay_in_sync_between_rust_and_python() -> None:
    rust_standard = json.loads(ASSETS_STANDARD_JSON.read_text(encoding="utf-8"))
    rust_attrs: dict[str, dict[str, object]] = rust_standard["attributes"]

    assert set(rust_attrs) == set(RUST_TO_PYTHON_STANDARD_COLUMNS), (
        "assets/standard.json['attributes'] changed; update RUST_TO_PYTHON_STANDARD_COLUMNS "
        "and verify python/kata/core/standard.json"
    )

    for rust_name, (py_element, py_column, rust_level_override) in RUST_TO_PYTHON_STANDARD_COLUMNS.items():
        rust_spec = rust_attrs[rust_name]
        py_spec = standard.GEOMETRY[py_element][py_column]
        expected_level = rust_level_override or py_element
        assert rust_spec["level"] == expected_level, (rust_name, rust_spec, py_spec)
        assert rust_spec["carry"] == py_spec["transfer"], (rust_name, rust_spec, py_spec)
        assert bool(rust_spec.get("unit", False)) == bool(py_spec.get("unit", False)), (rust_name, rust_spec, py_spec)

    # Every native packing field must be registered in `python/kata/core/standard.json`.
    for element, col_name in packing.FIELDS:
        assert col_name in standard.GEOMETRY[element], (element, col_name)
