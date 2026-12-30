"""Cross-language schema sync tests keeping Python and Rust constants and standard attributes aligned."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata import _kata
from kata.algorithms import expression, face
from kata.core import material_schema, packing, standard
from kata.io.export import common as export_common
from kata.kernels import native
from kata.kernels.native import conversion
from tests.algorithms.face_fixtures import face_mask
from tests.algorithms.test_face import EYES

REPO_ROOT = Path(__file__).resolve().parents[2]
VIEW_MATERIAL_DIR = REPO_ROOT / "crates" / "kata-view" / "src" / "material"
VIEW_RECIPE_RS = REPO_ROOT / "crates" / "kata-view" / "src" / "recipe.rs"
HYBRID_SHADING_JSON = REPO_ROOT / "assets" / "shading" / "hybrid.json"
ATTRIBUTES_JSON = REPO_ROOT / "python" / "kata" / "core" / "attributes.json"
PROTOCOL_JSON = REPO_ROOT / "assets" / "protocol.json"
HEURISTICS_JSON = REPO_ROOT / "assets" / "reference_heuristics.json"


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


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
    assert _rust_enum_variants(types_rs, "OutlineMode") == material_schema.OUTLINE_MODES
    assert _rust_enum_variants(recipe_rs, "OutlineUnit") == material_schema.OUTLINE_UNITS
    assert _rust_enum_variants(types_rs, "BlendMode") == material_schema.BLEND_MODES
    assert _rust_enum_variants(types_rs, "CullMode") == material_schema.CULL_MODES
    assert _rust_enum_variants(types_rs, "CompareOp") == material_schema.COMPARE_OPS
    assert _rust_enum_variants(types_rs, "StencilOp") == material_schema.STENCIL_OPS
    assert _rust_enum_variants(types_rs, "MatcapBlend") == material_schema.MATCAP_BLEND_MODES
    assert _rust_enum_variants(types_rs, "TangentAxis") == material_schema.TANGENT_AXES
    assert _rust_enum_variants(types_rs, "ShadowReceiveMode") == material_schema.SHADOW_RECEIVE_MODES
    assert _rust_enum_variants(types_rs, "Interpolation") == material_schema.RAMP_INTERPOLATIONS

    # Struct fields in `RawStencil`, `RawStencilPass`, and `RawShadowReceive`.
    stencil_fields = _rust_struct_serde_fields(parse_rs, "RawStencil")
    assert stencil_fields - {"passes"} == material_schema.STENCIL_STATE_KEYS
    stencil_pass_fields = _rust_struct_serde_fields(parse_rs, "RawStencilPass")
    assert stencil_pass_fields == material_schema.STENCIL_PASS_KEYS
    assert _rust_struct_serde_fields(parse_rs, "RawShadowReceive") == material_schema.SHADOW_RECEIVE_KEYS

    # Top-level `kata_toon` keys from `assets/shading/hybrid.json` inputs + `ramp.rs` + `parse.rs`.
    hybrid = json.loads(HYBRID_SHADING_JSON.read_text(encoding="utf-8"))
    hybrid_toon_keys = {
        entry["path"].split(".")[1] for entry in hybrid["inputs"].values() if entry["path"].startswith("kata_toon.")
    }
    prefix = "kata_toon.shadow_transition."
    transition = {
        entry["path"].removeprefix(prefix): entry["default"]
        for entry in hybrid["inputs"].values()
        if entry["path"].startswith(prefix)
    }
    assert transition == material_schema.SHADOW_TRANSITION_DEFAULTS
    assert hybrid["inputs"]["rim_fresnel_power"]["default"] == material_schema.RIM_FRESNEL_POWER_DEFAULT
    ramp_rs = (VIEW_MATERIAL_DIR / "ramp.rs").read_text(encoding="utf-8")
    ramp_toon_keys = set(re.findall(r'kata_toon\.get\("([a-z_]+)"\)', ramp_rs))
    parse_toon_keys = set(re.findall(r'kata_toon\s*\.get\("([a-z_]+)"\)', parse_rs))
    assert "reference_frame" in parse_toon_keys
    assert (hybrid_toon_keys | ramp_toon_keys | parse_toon_keys) == material_schema.KATA_TOON_KEYS

    # Shadow layer count constant in `kata-view/src/recipe.rs`.
    layer_match = re.search(r"pub const MAX_SHADOW_LAYERS:\s*usize\s*=\s*(\d+);", recipe_rs)
    assert layer_match is not None
    assert int(layer_match.group(1)) == material_schema.MAX_SHADOW_LAYERS

    # Exporter unsupported draw-key lists stay valid subsets of `DRAW_KEYS`.
    assert set(export_common.GLTF_UNSUPPORTED_DRAW) <= material_schema.DRAW_KEYS
    assert set(export_common.VRM_UNSUPPORTED_DRAW) <= material_schema.DRAW_KEYS


def test_nested_toon_schema_matches_hybrid_inputs() -> None:
    types_rs = (VIEW_MATERIAL_DIR / "types.rs").read_text(encoding="utf-8")
    inputs = _load(HYBRID_SHADING_JSON)["inputs"].values()

    def keys(prefix: str) -> set[str]:
        return {entry["path"].removeprefix(prefix) for entry in inputs if entry["path"].startswith(prefix)}

    assert keys("kata_toon.rim.") == material_schema.RIM_KEYS
    assert (
        keys("kata_toon.outline.") | _rust_struct_serde_fields(types_rs, "OutlineState") == material_schema.OUTLINE_KEYS
    )
    assert keys("kata_toon.specular_band.") | {"tangent_axis"} == material_schema.SPECULAR_BAND_KEYS


MODEL_STANDARD_RS = REPO_ROOT / "crates" / "kata-model" / "src" / "standard.rs"
CARRY_RS = REPO_ROOT / "crates" / "kata-kernel" / "src" / "field" / "carry.rs"
BAKE_RS = REPO_ROOT / "crates" / "kata-kernel" / "src" / "bake.rs"


def test_every_transfer_round_trips_through_native_attributes() -> None:
    schema = _load(ATTRIBUTES_JSON)["geometry"]
    assert schema == standard.GEOMETRY
    g = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    mesh = packing.from_geometry(g)
    for element, columns in schema.items():
        level = "part" if element == "whole" else element
        rows = 3 if level in {"point", "corner"} else 1
        for key, spec in columns.items():
            name = key.replace("*", "probe")
            rule = spec["transfer"]
            assert standard.attribute(standard.GEOMETRY[element], name)["transfer"] == rule
            attribute: dict[str, Any] = {"level": level, "values": np.zeros(rows, dtype=np.float32)}
            if element == "edge":
                attribute["edges"] = [[0, 1]]
            probe = {**mesh, "attributes": {name: attribute}}
            # Ask Rust for the default first, then exercise both directions of the Python adapter.
            assert _kata.Part(**probe).attribute_specs[name]["carry"] == rule, (element, name)
            attribute["carry"] = rule
            round_trip = conversion._mesh(conversion._part(probe))  # noqa: SLF001
            assert round_trip["attributes"][name]["carry"] == rule, (element, name)


def test_unknown_native_transfer_identifies_the_column() -> None:
    with pytest.raises(ValueError, match=r"custom.*Point.*carry.*unmapped"):
        _kata.Part(
            [[0, 0, 0]], np.empty((0, 3), np.uint32), attributes={"custom": {"values": [0.0], "carry": "unmapped"}}
        )


def test_single_canonical_attribute_standard_ssot() -> None:
    # Rust embeds `python/kata/core/attributes.json` directly instead of maintaining a second table.
    model_standard_src = MODEL_STANDARD_RS.read_text(encoding="utf-8")
    assert 'include_str!("../../../python/kata/core/attributes.json")' in model_standard_src

    # Vector transform loops in Rust read metadata from the single standard rather than hardcoded name lists.
    for path in (CARRY_RS, BAKE_RS):
        src = path.read_text(encoding="utf-8")
        assert "core_standard()" in src, f"{path} must query core_standard() for vector transforms"
        assert "vector_transform(" in src, f"{path} must query vector_transform() from the single standard"
        assert '"outline_normal"' not in src, f"{path} must not hardcode vector attribute name lists"
        assert '"shading_normal"' not in src, f"{path} must not hardcode vector attribute name lists"

    # Every native packing field must be registered in `python/kata/core/attributes.json`.
    for element, col_name in packing.FIELDS:
        assert col_name in standard.GEOMETRY[element], (element, col_name)

    # All actively used discrete curve/AO attributes are registered once with proper transfer rules.
    for col_name in ("curve_group", "curve_structure", "curve_member", "curve_bundle_role"):
        assert (
            standard.GEOMETRY["point"][col_name].items()
            >= {"type": "int32", "transfer": "majority", "default": -1}.items()
        )
        assert (
            standard.GEOMETRY["face"][col_name].items()
            >= {"type": "int32", "transfer": "majority", "default": -1}.items()
        )
        assert (
            standard.GEOMETRY["edge"][col_name].items()
            >= {"type": "int32", "transfer": "edge_split", "default": -1}.items()
        )
    assert standard.GEOMETRY["point"]["curve_u"] == {"type": "float32", "transfer": "linear"}
    assert standard.GEOMETRY["face"]["curve_index"]["transfer"] == "majority"
    assert standard.GEOMETRY["point"]["ao"]["transfer"] == "linear"
    assert standard.GEOMETRY["point"]["mean_curvature"]["transfer"] == "linear"
    assert standard.GEOMETRY["point"]["gaussian_curvature"] == {"type": "float32", "transfer": "linear"}

    for name, default in (("stiffness", 0.0), ("bending_scale", 1.0)):
        spec = standard.GEOMETRY["point"][name]
        assert spec["type"] == "float32"
        assert spec["transfer"] == "linear"
        assert spec["default"] == default
        assert spec["minimum"] == 0.0
        assert spec["seam"] == "max"
    assert standard.GEOMETRY["point"]["stiffness"]["maximum"] == 1.0

    # Vector attributes declare explicit `transform` metadata in the single standard.
    assert standard.GEOMETRY["point"]["curve_normal"]["transform"] == "normal"
    assert standard.GEOMETRY["point"]["outline_normal"]["transform"] == "normal"
    assert standard.GEOMETRY["corner"]["normal"]["transform"] == "normal"
    assert standard.GEOMETRY["corner"]["shading_normal"]["transform"] == "normal"
    assert standard.GEOMETRY["corner"]["tangent"]["transform"] == "tangent"


def test_schema_protocol_and_heuristics_are_separate_files(tmp_path: Path) -> None:
    files = [*(REPO_ROOT / "assets").rglob("*.json"), *(REPO_ROOT / "python" / "kata").rglob("*.json")]
    names = [path.name for path in files]
    assert sorted(names) == sorted(set(names))
    assert "standard.json" not in names

    attributes, protocol, heuristics = _load(ATTRIBUTES_JSON), _load(PROTOCOL_JSON), _load(HEURISTICS_JSON)
    assert attributes.keys() == {"version", "geometry", "skeleton", "slot_namespaces"}
    assert set(standard.SLOT_NAMESPACES) == {material_schema.MATERIAL_PREFIX, material_schema.IMAGE_PREFIX}
    assert heuristics.keys() == {"inference", "anatomy"}
    assert {"head", "body"} <= heuristics["anatomy"]["targets"].keys()
    body_target = heuristics["anatomy"]["targets"]["body"]
    protocol_joints = {entry["name"] for entry in protocol["skeleton"]["joints"]}
    assert set(body_target["body"]["joints"].values()) <= protocol_joints
    assert not {"inference", "anatomy"} & protocol.keys()

    recipe = kata.Character(kata.Library(tmp_path)).recipe
    assert (recipe.attributes, recipe.protocol) == (attributes["version"], protocol["version"])
    assert native.protocol()["version"] == standard.PROTOCOL_VERSION
    assert protocol["version"] == standard.PROTOCOL_VERSION


def test_native_extension_embeds_protocol_and_heuristics() -> None:
    # The disk cache stamp hashes the extension binary, so it covers these files only while they are embedded in it.
    binary = Path(_kata.__file__).read_bytes()
    for path in (PROTOCOL_JSON, HEURISTICS_JSON):
        assert path.read_bytes() in binary, f"{path.name} is not embedded in the native extension"


def test_built_in_morphs_are_registered() -> None:
    protocol = _load(PROTOCOL_JSON)
    internal = protocol["internal_morphs"]
    names = {name for group in protocol["expressions"]["controls"].values() for name in group} | set(internal["names"])
    # A control for a pair may come as a morph for each side.
    names |= {f"{name}.{side}" for name in names for side in protocol["skeleton"]["sides"]}
    prefixes = tuple(f"{prefix}." for prefix in internal["prefixes"])

    head = face_mask()
    # A white that turns with the globe also gets the retract and yaw morphs.
    moving_white = {**EYES, "anatomy": None}
    parts = []
    for design in (EYES, moving_white):
        rigged, _ = face.eye_rig(head, design=design)
        layers, _ = face.eye_layers(rigged["face"], rigged["skeleton"], design=design)
        parts += [rigged["face"], *layers.values()]
    mouth_rigged, _ = face.mouth_rig(head)
    mouth_parts, _ = face.mouth_layers(mouth_rigged["face"], mouth_rigged["skeleton"])
    parts += [mouth_rigged["face"], *mouth_parts.values()]
    lift = {"basis": {"eye.blink.L": 0.5}}
    parts.append(expression.expression_bind(rigged["face"], iterations=1, controls={"lift": lift})[0])

    emitted = {name.removeprefix(packing.MORPH) for g in parts for name in g.point if name.startswith(packing.MORPH)}
    assert {"eye.blink_arc.L", "eye.look_up.L", "eye.yaw_sin.L", "retract.L"} <= emitted
    assert "expression.lift" in emitted
    unregistered = {name for name in emitted if name not in names and not name.startswith(prefixes)}
    assert not unregistered, "register these in assets/protocol.json as controls or internal_morphs"
