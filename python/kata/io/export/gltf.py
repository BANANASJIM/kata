from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry
from kata.io.export.common import (
    _MATERIAL_PREFIX,
    _build_report,
    _manifest_entry,
    _material_name,
    _normalize_path,
    _thaw,
)
from kata.io.export.geometry import _collect_parts, _extract_skeleton, _remap_mapping, _resolve_optional_data
from kata.io.export.mtoon import _map_kata_toon_to_mtoon
from kata.io.export.pbr import _translate_pbr_material, _validate_material_data
from kata.io.export.textures import _ImageRegistry
from kata.kernels import native

if TYPE_CHECKING:
    from pathlib import Path

    from kata.core.value import Value


def _iter_tex_coords(node: Any) -> Iterator[int]:
    if isinstance(node, Mapping):
        if "image" in node and isinstance(node["image"], str):
            yield int(node.get("texCoord", 0))
            return
        for val in node.values():
            yield from _iter_tex_coords(val)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_tex_coords(item)


def _part_texcoords(part: Mapping[str, Any]) -> set[int]:
    sets: set[int] = set()
    if part.get("uvs") is not None:
        sets.add(0)
    for name in packing.vertex_floats(part):
        if name.startswith("uv") and len(name) > len("uv") and not name[2:].startswith("0") and name[2:].isdigit():
            sets.add(int(name[2:]))
        elif name.startswith("TEXCOORD_") and name[len("TEXCOORD_") :].isdigit():
            sets.add(int(name[len("TEXCOORD_") :]))
    return sets


def _validate_part_material_texcoords(
    parts: Mapping[str, Mapping[str, Any]],
    materials: Mapping[str, Mapping[str, Any]],
    mtoons: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    mtoon_map = mtoons or {}
    for path, part in parts.items():
        mat_name = part.get("material")
        if not isinstance(mat_name, str):
            continue
        available = _part_texcoords(part)
        required = set(_iter_tex_coords(materials.get(mat_name))) | set(_iter_tex_coords(mtoon_map.get(mat_name)))
        missing = sorted(required - available)
        if missing:
            message = (
                f"part {path!r} uses material {mat_name!r} referencing TEXCOORD_{missing[0]}, "
                f"but primitive provides TEXCOORD sets {sorted(available)}"
            )
            raise ValueError(message)


def _filter_faceless_geometries(
    values: Mapping[str, Value],
    manifest: list[dict[str, Any]],
) -> dict[str, Value]:
    filtered: dict[str, Value] = {}
    for slot, val in values.items():
        if isinstance(val, Geometry) and val.whole.get("deliver") is not False:
            has_positions = "position" in val.point and len(val.point["position"]) > 0
            has_faces = "size" in val.face and len(val.face["size"]) > 0
            if not has_positions or not has_faces:
                path = _normalize_path(slot)
                has_edges = "point" in val.edge and len(val.edge["point"]) > 0
                note = (
                    "faceless edge-curve geometry skipped: mesh-only glTF/VRM does not support "
                    "faceless curve primitives"
                    if has_edges
                    else "faceless geometry skipped: mesh-only glTF/VRM requires at least one triangle "
                    "and forbids count=0 accessors"
                )
                _manifest_entry(manifest, "dropped", f"part {path}", note)
                continue
        filtered[slot] = val
    return filtered


def _collect_materials(
    values: Mapping[str, Value],
    referenced: set[str],
    images: _ImageRegistry,
    manifest: list[dict[str, Any]],
    *,
    for_vrm: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    materials: dict[str, dict[str, Any]] = {}
    mtoons: dict[str, dict[str, Any]] = {}
    for mat_slot in sorted(referenced):
        if mat_slot not in values:
            known = sorted(k for k, v in values.items() if isinstance(v, Data) and k.startswith(_MATERIAL_PREFIX))
            message = f"geometry references missing material slot {mat_slot!r}; available: {known}"
            raise ValueError(message)
        structured = _validate_material_data(mat_slot, values[mat_slot])
        name = _material_name(mat_slot)
        materials[name], _, _ = _translate_pbr_material(name, structured, images, manifest, for_vrm=for_vrm)
        if for_vrm:
            mtoon = _map_kata_toon_to_mtoon(name, structured["kata_toon"], structured["draw"], images)
            if mtoon is not None:
                mtoons[name] = mtoon
    return materials, mtoons


def export_glb(
    values: Mapping[str, Value],
    *,
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    shading_normals: Literal["bake_to_normal", "keep"] = "bake_to_normal",
) -> tuple[bytes, dict[str, Any]]:
    """Export evaluated Kata values to standard metallic-roughness GLB bytes and a loss report.

    `mapping`, `drivers`, and `spring_bones` (`VRMC_springBone` 1.0) default to matching `Data` slots in `values`
    (such as those returned by `kata.io.external.read`) when not passed explicitly.
    - `mapping`: `{"bones": {kata_joint: skeleton_joint}, "expressions": {kata_expr: [{"part", "morph", "weight"}]}}`
      using **Kata canonical names** (`pelvis`, `upper_arm.L`, `thigh.L`, `eye.blink`), NOT VRM camelCase.
    - `drivers`: `{driven_joint: {"source": source_joint, "weight": float, "roll": "X"|"Y"|"Z"|None}}`.
    - `spring_bones`: `{"colliders": {name: {"joint": str, "shape": {"kind": "sphere", "offset": [x,y,z],
      "radius": float} | {"kind": "capsule", "offset": [x,y,z], "radius": float, "tail": [x,y,z]}}},
      "collider_groups": {group: [collider_name, ...]}, "springs": [{"name": str|None, "joints": [{"joint": str,
      "hit_radius": float, "stiffness": float, "gravity_power": float, "gravity_dir": [x,y,z], "drag_force": float}],
      "collider_groups": [group, ...], "center": joint|None}]}`.
    - `shading_normals`: `"bake_to_normal"` (default, writes `corner["shading_normal"]` into glTF `NORMAL`) or
      `"keep"` (keeps geometric `NORMAL` and exports `shading_normal` as custom `_SHADING_NORMAL`). Custom
      `_OUTLINE_NORMAL`, `_OUTLINE_WIDTH`, `_OUTLINE_Z`, and `_FLOW` (`VEC2`) attributes are exported when present.

    Returns `(glb_bytes, report)` where `report` has keys `losses`, `defaults`, `warnings`, `skipped`, and `manifest`.
    """
    if shading_normals not in ("bake_to_normal", "keep"):
        message = f"unknown shading_normals policy {shading_normals!r}; expected 'bake_to_normal' or 'keep'"
        raise ValueError(message)
    manifest: list[dict[str, Any]] = []
    skeleton = _extract_skeleton(values)
    export_values = _filter_faceless_geometries(values, manifest)
    collected = _collect_parts(export_values, skeleton, manifest)
    resolved_mapping = _remap_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        collected,
        manifest,
    )
    resolved_drivers = _resolve_optional_data(values, "drivers", drivers, manifest)
    resolved_spring_bones = _resolve_optional_data(values, "spring_bones", spring_bones, manifest)
    images = _ImageRegistry(values, manifest)
    materials, _ = _collect_materials(values, collected.referenced_materials, images, manifest, for_vrm=False)
    _validate_part_material_texcoords(collected.parts, materials)
    data, native_manifest = native.export_glb(
        collected.parts,
        materials,
        images.rgba8,
        skeleton=None if skeleton is None else packing.from_skeleton(skeleton),
        mapping=resolved_mapping,
        drivers=resolved_drivers,
        spring_bones=resolved_spring_bones,
        shading_normals=shading_normals,
    )
    manifest.extend(native_manifest)
    return data, _build_report(manifest, collected.skipped)


def export_vrm(  # noqa: PLR0913
    values: Mapping[str, Value],
    *,
    meta: Mapping[str, Any],
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
    normals: Literal["transform", "recompute"] = "transform",
    shading_normals: Literal["bake_to_normal", "keep"] = "bake_to_normal",
    look_at_output_scale: float | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export evaluated Kata values to VRM 1.0 bytes (direct MToon + humanoid validation) and a loss report.

    `meta` requires `name` (str) and `authors` (list[str]); `version` is optional and `licenseUrl` defaults to
    `https://vrm.dev/licenses/1.0/`. `mapping`, `drivers`, and `spring_bones` default to matching `Data` slots in
    `values` (such as from `kata.io.external.read`):
    - `mapping`: `{"bones": {kata_joint: skeleton_joint}, "expressions": {kata_expr: [{"part", "morph", "weight"}]}}`.
      Keys MUST use **Kata canonical bone names** (`pelvis`, `spine`, `chest`, `head`, `upper_arm.L`, `forearm.L`,
      `hand.L`, `thigh.L`, `shin.L`, `foot.L`) and canonical expression names (`eye.blink`, `mouth.aa`, `happy`),
      NOT VRM camelCase names (`hips`, `leftUpperArm`, `blink`).
    - `drivers`: `{driven_joint: {"source": source_joint, "weight": float, "roll": "X"|"Y"|"Z"|None}}`.
    - `spring_bones` (`VRMC_springBone` 1.0): `{"colliders": {name: {"joint": str, "shape": {"kind": "sphere",
      "offset": [x,y,z], "radius": float} | {"kind": "capsule", "offset": [x,y,z], "radius": float, "tail": [x,y,z]}}},
      "collider_groups": {group: [collider_name, ...]}, "springs": [{"name": str|None, "joints": [{"joint": str,
      "hit_radius": float, "stiffness": float, "gravity_power": float, "gravity_dir": [x,y,z], "drag_force": float}],
      "collider_groups": [group, ...], "center": joint|None}]}` (strict descendant chains, exclusive across springs).

    `normals` is `"transform"` (preserve authored normals) or `"recompute"` (regenerate smooth unit normals).
    `shading_normals` is `"bake_to_normal"` (default, writes rest-rotated `corner["shading_normal"]` into glTF `NORMAL`)
    or `"keep"` (keeps geometric `NORMAL` and exports rest-rotated `shading_normal` as custom `_SHADING_NORMAL`).
    `look_at_output_scale` is how far the eye joints turn, in degrees up to 90, at the largest VRM gaze angle; the
    profile sets it when omitted (10 in `vrm1`). Match it to the travel the eyes were fitted for. It needs both eye
    joints in `mapping`: gaze expressions have no turn range.
    Returns `(vrm_bytes, report)` with keys `losses`, `defaults`, `warnings`, `skipped`, and `manifest`.
    """
    if normals not in ("transform", "recompute"):
        message = f"unknown normals policy {normals!r}; expected 'transform' or 'recompute'"
        raise ValueError(message)
    if shading_normals not in ("bake_to_normal", "keep"):
        message = f"unknown shading_normals policy {shading_normals!r}; expected 'bake_to_normal' or 'keep'"
        raise ValueError(message)
    if isinstance(look_at_output_scale, bool | np.bool_):
        message = f"look_at_output_scale must be a number of degrees, got {look_at_output_scale!r}"
        raise TypeError(message)
    manifest: list[dict[str, Any]] = []
    skeleton = _extract_skeleton(values)
    export_values = _filter_faceless_geometries(values, manifest)
    collected = _collect_parts(export_values, skeleton, manifest)
    resolved_mapping = _remap_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        collected,
        manifest,
    )
    resolved_drivers = _resolve_optional_data(values, "drivers", drivers, manifest)
    resolved_spring_bones = _resolve_optional_data(values, "spring_bones", spring_bones, manifest)
    images = _ImageRegistry(values, manifest)
    materials, mtoons = _collect_materials(values, collected.referenced_materials, images, manifest, for_vrm=True)
    _validate_part_material_texcoords(collected.parts, materials, mtoons)
    data, native_manifest = native.export_vrm(
        collected.parts,
        materials,
        mtoons,
        images.rgba8,
        _thaw(meta),
        skeleton=None if skeleton is None else packing.from_skeleton(skeleton),
        mapping=resolved_mapping,
        drivers=resolved_drivers,
        spring_bones=resolved_spring_bones,
        profile=profile,
        normals=normals,
        shading_normals=shading_normals,
        look_at_output_scale=look_at_output_scale,
    )
    manifest.extend(native_manifest)
    return data, _build_report(manifest, collected.skipped)
