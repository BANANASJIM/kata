from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from kata.core import packing
from kata.core.value import Data, Image
from kata.io.export.common import (
    _IMAGE_PREFIX,
    _MATERIAL_PREFIX,
    _build_report,
    _manifest_entry,
    _material_name,
    _missing_look,
    _thaw,
)
from kata.io.export.deliver import NO_ORIGIN, Origin, pick, with_faces
from kata.io.export.geometry import (
    _collect_parts,
    _remap_mapping,
    _report_first_person_loss,
    _report_pose_drivers,
    _resolve_optional_data,
)
from kata.io.export.mtoon import _map_kata_toon_to_mtoon
from kata.io.export.names import standard_mapping
from kata.io.export.pbr import _translate_pbr_material, _validate_material_data
from kata.io.export.textures import _ImageRegistry, _map_texture_transform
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


_OPEN_PBR_TO_GLTF_TEX: dict[str, tuple[str, ...]] = {
    "base_color": ("pbrMetallicRoughness", "baseColorTexture"),
    "geometry_opacity": ("pbrMetallicRoughness", "baseColorTexture"),
    "specular_roughness": ("pbrMetallicRoughness", "metallicRoughnessTexture"),
    "base_metalness": ("pbrMetallicRoughness", "metallicRoughnessTexture"),
    "geometry_normal": ("normalTexture",),
    "emission_color": ("emissiveTexture",),
    "specular_roughness_anisotropy": ("anisotropy", "anisotropyTexture"),
}


def _strip_transforms_recursive(node: Any) -> Any:
    if isinstance(node, Mapping):
        if "image" in node and "transform" in node:
            return {k: v for k, v in node.items() if k != "transform"}
        return {k: _strip_transforms_recursive(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_strip_transforms_recursive(item) for item in node]
    return node


def _extract_open_pbr_transforms(
    open_pbr: Mapping[str, Any], subject: str
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    cleaned: dict[str, Any] = {}
    transforms: dict[str, dict[str, Any]] = {}
    for key, val in open_pbr.items():
        if isinstance(val, Mapping) and "image" in val and "transform" in val:
            khr_tf = _map_texture_transform(val["transform"], f"{subject}.open_pbr.{key}")
            if khr_tf is not None:
                transforms[key] = khr_tf
            cleaned[key] = {k: v for k, v in val.items() if k != "transform"}
        else:
            cleaned[key] = val
    return cleaned, transforms


def _attach_open_pbr_transforms(mat: dict[str, Any], transforms: Mapping[str, dict[str, Any]]) -> None:
    for key, khr_tf in transforms.items():
        path = _OPEN_PBR_TO_GLTF_TEX.get(key)
        if path is None:
            continue
        cursor: Any = mat
        for seg in path:
            if not isinstance(cursor, dict) or seg not in cursor:
                cursor = None
                break
            cursor = cursor[seg]
        if isinstance(cursor, dict):
            cursor["extensions"] = {**cursor.get("extensions", {}), "KHR_texture_transform": khr_tf}


def _filter_gltf_drivers(
    values: Mapping[str, Value],
    resolved_drivers: dict[str, Any] | None,
    manifest: list[dict[str, Any]],
    *,
    target: str,
) -> dict[str, Any] | None:
    note = (
        f"{target} has no place for a pose_driver, which needs a program that works it out in each pose; "
        "export_usd keeps one, given as drivers= or in the slot drivers"
    )
    _report_pose_drivers(values, manifest, note)
    resolved_drivers = _with_single_shares(values, resolved_drivers, manifest)
    if resolved_drivers is None:
        return None
    if resolved_drivers.get("kind") == "pose_driver":
        _manifest_entry(manifest, "dropped", "drivers", note)
        return None
    kept: dict[str, Any] = {}
    for key, val in resolved_drivers.items():
        item = val.to_plain() if isinstance(val, Data) else val
        if isinstance(item, Mapping) and item.get("kind") == "pose_driver":
            _manifest_entry(manifest, "dropped", f"driver {key}", note)
        else:
            kept[key] = item
    return kept or None


def _with_single_shares(
    values: Mapping[str, Value], drivers: dict[str, Any] | None, manifest: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The rules of joints that a pose driver turns, as the one share for all ways that a constraint can hold."""
    for slot, held in values.items():
        rules = (
            held.to_plain().get("constraints") if isinstance(held, Data) and isinstance(held.value, Mapping) else None
        )
        if rules:
            drivers = {**(drivers or {}), **rules}
            note = f"{', '.join(rules)} follow by one share of every turn; that it depends on the way is lost"
            _manifest_entry(manifest, "dropped", f"driver {slot}", note)
    return drivers


def _resolve_meta_thumbnail(
    meta: Mapping[str, Any],
    images: _ImageRegistry,
) -> dict[str, Any]:
    raw_thumb = meta.get("thumbnailImage")
    plain_meta: dict[str, Any] = _thaw({k: v for k, v in meta.items() if k != "thumbnailImage"})
    if "thumbnailImage" not in meta or raw_thumb is None:
        return plain_meta
    if isinstance(raw_thumb, Image):
        plain_meta["thumbnailImage"] = images.register_value("thumbnail", raw_thumb, "srgb")
        return plain_meta
    if isinstance(raw_thumb, str):
        if not raw_thumb.startswith(_IMAGE_PREFIX) or len(raw_thumb) == len(_IMAGE_PREFIX):
            message = f"meta.thumbnailImage must be an 'image/<slot>' path or Image value, got {raw_thumb!r}"
            raise ValueError(message)
        plain_meta["thumbnailImage"] = images.register(raw_thumb, "srgb")
        return plain_meta
    plain_meta["thumbnailImage"] = _thaw(raw_thumb)
    return plain_meta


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
            message = f"geometry references missing {_missing_look('material', mat_slot, known)}"
            raise ValueError(message)
        held = values[mat_slot]
        raw_val = _thaw(held.value) if isinstance(held, Data) and isinstance(held.value, Mapping) else None
        if raw_val is not None:
            stripped = Data(_strip_transforms_recursive(raw_val))
            structured = _validate_material_data(mat_slot, stripped)
            raw_toon = dict(raw_val.get("kata_toon") or {})
            raw_pbr = dict(raw_val.get("open_pbr") or {})
        else:
            structured = _validate_material_data(mat_slot, held)
            raw_toon = structured["kata_toon"]
            raw_pbr = structured["open_pbr"]
        name = _material_name(mat_slot)
        clean_pbr, pbr_transforms = _extract_open_pbr_transforms(raw_pbr, f"material {name}")
        structured_pbr = {**structured, "open_pbr": clean_pbr}
        materials[name], _, _ = _translate_pbr_material(name, structured_pbr, images, manifest, for_vrm=for_vrm)
        _attach_open_pbr_transforms(materials[name], pbr_transforms)
        if for_vrm:
            mtoon = _map_kata_toon_to_mtoon(name, raw_toon, structured["draw"], images)
            if mtoon is not None:
                mtoons[name] = mtoon
    return materials, mtoons


def export_glb(  # noqa: PLR0913
    values: Mapping[str, Value],
    *,
    origin: Origin = NO_ORIGIN,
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

    Returns `(glb_bytes, report)`; `report` has `losses`, `defaults`, `warnings`, `exported`, `skipped` and `manifest`.
    """
    if shading_normals not in ("bake_to_normal", "keep"):
        message = f"unknown shading_normals policy {shading_normals!r}; expected 'bake_to_normal' or 'keep'"
        raise ValueError(message)
    manifest: list[dict[str, Any]] = []
    _report_first_person_loss(values, manifest)
    delivery = pick(values, origin, manifest)
    skeleton = delivery.skeleton
    collected = _collect_parts(with_faces(delivery.parts, manifest), skeleton, manifest)
    resolved_mapping = _remap_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        collected,
        manifest,
    )
    resolved_drivers = _filter_gltf_drivers(
        values,
        _resolve_optional_data(values, "drivers", drivers, manifest),
        manifest,
        target="plain glTF",
    )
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
    return data, _build_report(manifest, exported=delivery.exported(collected.slots()), skipped=delivery.skipped)


FirstPersonType = Literal["auto", "both", "thirdPersonOnly", "firstPersonOnly"]


def _first_person_modes(
    first_person: Mapping[str, FirstPersonType] | None,
    targets: Mapping[str, list[str]],
) -> dict[str, str]:
    if first_person is None:
        return {}
    allowed = get_args(FirstPersonType)
    if not isinstance(first_person, Mapping):
        message = f"first_person must map exported part slots to one of {allowed}, got {first_person!r}"
        raise TypeError(message)
    modes: dict[str, str] = {}
    for slot, mode in first_person.items():
        if not isinstance(slot, str):
            message = f"first_person keys must be strings, got {slot!r}. Available parts: {sorted(targets)}"
            raise TypeError(message)
        if slot not in targets:
            message = f"first_person: {slot!r} is not an exported mesh slot. Available parts: {sorted(targets)}"
            raise ValueError(message)
        if not isinstance(mode, str):
            message = f"first_person[{slot!r}] must be a string in {allowed}, got {mode!r}"
            raise TypeError(message)
        if mode not in allowed:
            message = f"unknown first_person mode {mode!r} for {slot!r}, expected one of {allowed}"
            raise ValueError(message)
        for path in targets[slot]:
            modes[path] = mode
    return modes


_HALF_TURN_DEGREES = 180


def _look_at_ranges(ranges: float | Mapping[str, float] | None) -> dict[str, float] | None:
    if ranges is None:
        return None
    directions = ("horizontal_inner", "horizontal_outer", "vertical_up", "vertical_down")
    axes = ("horizontal", "vertical")
    supplied = ranges if isinstance(ranges, Mapping) else dict.fromkeys(axes, ranges)
    for key, degrees in supplied.items():
        if key not in (*directions, *axes):
            message = f"unknown look_at_ranges direction {key!r}, expected one of {(*directions, *axes)}"
            raise ValueError(message)
        if isinstance(degrees, bool) or not isinstance(degrees, int | float | np.integer | np.floating):
            message = f"look_at_ranges[{key!r}] must be a number of degrees, got {degrees!r}"
            raise TypeError(message)
        if not 0 < degrees <= _HALF_TURN_DEGREES:
            message = f"look_at_ranges[{key!r}] must be in (0, {_HALF_TURN_DEGREES}] degrees, got {degrees!r}"
            raise ValueError(message)
    result = {}
    for direction in directions:
        key = direction if direction in supplied else direction.split("_")[0]
        if key in supplied:
            result[direction] = float(supplied[key])
    return result or None


def export_vrm(  # noqa: PLR0913
    values: Mapping[str, Value],
    *,
    origin: Origin = NO_ORIGIN,
    meta: Mapping[str, Any],
    mapping: Data | Mapping[str, Any] | None = None,
    drivers: Data | Mapping[str, Any] | None = None,
    spring_bones: Data | Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
    normals: Literal["transform", "recompute"] = "transform",
    shading_normals: Literal["bake_to_normal", "keep"] = "bake_to_normal",
    look_at: Literal["auto", "expression", "bone"] = "auto",
    look_at_output_scale: float | None = None,
    look_at_ranges: float | Mapping[str, float] | None = None,
    first_person: Mapping[str, FirstPersonType] | None = None,
    _preview: bool = False,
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
    `first_person` maps exported mesh slot names to `"auto"`, `"both"`, `"thirdPersonOnly"` or `"firstPersonOnly"`.
    Each material of a split slot gets the same mode. Unlisted slots receive no annotation. By default this uses
    the `first_person` Data slot from a VRM import. Pass an empty mapping to omit all annotations.
    `look_at="auto"` bakes gaze into expressions when an `eye.look_*` turn has a matching exported morph bind.
    Otherwise it uses the mapped eye bones, or existing gaze morphs when the pair is missing. `"expression"`
    bakes each turn with its morphs so lids follow the gaze. The eye nodes remain in the skin, outside the humanoid
    mapping. A gaze entry in `mapping["expressions"]` can supply `{"joints": turns, "morphs": binds}` or just
    binds to use the turns of the same name from `expression`.
    `"bone"` needs both eye bones. An explicit `look_at_output_scale` selects bones in `"auto"` and conflicts
    with `"expression"`. It sets the eye turn in degrees at maximum input (above 0 through 90, default 10 in vrm1).
    `look_at_ranges` sets input angles in degrees (above 0 through 180). Pass one number or a mapping with
    `horizontal`, `vertical` or individual directions (`horizontal_inner`, `horizontal_outer`, `vertical_up`,
    `vertical_down`). Individual directions take precedence. Unspecified angles use expression turns or the profile.
    By default a VRM import supplies the gaze mode, origin and range maps from the `look_at` Data slot.
    Returns `(vrm_bytes, report)` with keys `losses`, `defaults`, `warnings`, `exported`, `skipped`, `manifest`.
    """
    if normals not in ("transform", "recompute"):
        message = f"unknown normals policy {normals!r}; expected 'transform' or 'recompute'"
        raise ValueError(message)
    if shading_normals not in ("bake_to_normal", "keep"):
        message = f"unknown shading_normals policy {shading_normals!r}; expected 'bake_to_normal' or 'keep'"
        raise ValueError(message)
    if not isinstance(look_at, str):
        message = f"look_at must be a string, got {look_at!r}"
        raise TypeError(message)
    if look_at not in ("auto", "expression", "bone"):
        message = f"unknown look_at mode {look_at!r}, expected 'auto', 'expression' or 'bone'"
        raise ValueError(message)
    ranges = _look_at_ranges(look_at_ranges)
    if look_at == "expression" and look_at_output_scale is not None:
        message = "look_at_output_scale sets a bone angle and cannot be used with look_at='expression'"
        raise ValueError(message)
    if isinstance(look_at_output_scale, bool | np.bool_):
        message = f"look_at_output_scale must be a number of degrees, got {look_at_output_scale!r}"
        raise TypeError(message)
    manifest: list[dict[str, Any]] = []
    delivery = pick(values, origin, manifest)
    skeleton = delivery.skeleton
    collected = _collect_parts(with_faces(delivery.parts, manifest), skeleton, manifest)
    if first_person is None:
        first_person = _resolve_optional_data(values, "first_person", None, manifest)
    modes = _first_person_modes(first_person, collected.slot_to_targets)
    resolved_mapping, gaze_turns = standard_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        values.get("expression"),
        skeleton,
        collected,
        manifest,
    )
    resolved_drivers = _filter_gltf_drivers(
        values,
        _resolve_optional_data(values, "drivers", drivers, manifest),
        manifest,
        target="VRM 1.0",
    )
    resolved_spring_bones = _resolve_optional_data(values, "spring_bones", spring_bones, manifest)
    images = _ImageRegistry(values, manifest)
    resolved_meta = _resolve_meta_thumbnail(meta, images)
    materials, mtoons = _collect_materials(values, collected.referenced_materials, images, manifest, for_vrm=True)
    _validate_part_material_texcoords(collected.parts, materials, mtoons)
    data, native_manifest = native.export_vrm(
        collected.parts,
        materials,
        mtoons,
        images.rgba8,
        resolved_meta,
        skeleton=None if skeleton is None else packing.from_skeleton(skeleton),
        mapping=resolved_mapping,
        drivers=resolved_drivers,
        spring_bones=resolved_spring_bones,
        profile=profile,
        normals=normals,
        shading_normals=shading_normals,
        gaze={
            "mode": look_at,
            "ranges": ranges,
            "imported": _resolve_optional_data(values, "look_at", None, manifest),
            "turns": gaze_turns,
            "lids": [path for path, slot in collected.slots().items() if delivery.parts[slot].whole.get("eyes")],
        },
        look_at_output_scale=look_at_output_scale,
        first_person=modes,
        preview=_preview,
    )
    manifest.extend(native_manifest)
    return data, _build_report(manifest, exported=delivery.exported(collected.slots()), skipped=delivery.skipped)
