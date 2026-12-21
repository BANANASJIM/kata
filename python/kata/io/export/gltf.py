from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from kata.core import packing
from kata.core.value import Data
from kata.io.export.common import _MATERIAL_PREFIX, _build_report, _material_name, _thaw
from kata.io.export.geometry import _collect_parts, _extract_skeleton, _remap_mapping, _resolve_optional_data
from kata.io.export.mtoon import _map_kata_toon_to_mtoon
from kata.io.export.pbr import _translate_pbr_material, _validate_material_data
from kata.io.export.textures import _ImageRegistry
from kata.kernels import native

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from kata.core.value import Value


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
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export evaluated Kata values to standard metallic-roughness GLB bytes and a loss report.

    `mapping`, `drivers`, and `spring_bones` (`VRMC_springBone`) default to matching `Data` slots in `values`
    (such as those returned by `kata.io.external.read`) when not passed explicitly.
    Returns `(glb_bytes, report)` where `report` has keys `losses`, `defaults`, `warnings`, `skipped`, and `manifest`.
    """
    manifest: list[dict[str, Any]] = []
    skeleton = _extract_skeleton(values)
    collected = _collect_parts(values, skeleton, manifest)
    resolved_mapping = _remap_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        collected,
    )
    resolved_drivers = _resolve_optional_data(values, "drivers", drivers, manifest)
    resolved_spring_bones = _resolve_optional_data(values, "spring_bones", spring_bones, manifest)
    images = _ImageRegistry(values, manifest)
    materials, _ = _collect_materials(values, collected.referenced_materials, images, manifest, for_vrm=False)
    data, native_manifest = native.export_glb(
        collected.parts,
        materials,
        images.rgba8,
        skeleton=None if skeleton is None else packing.from_skeleton(skeleton),
        mapping=resolved_mapping,
        drivers=resolved_drivers,
        spring_bones=resolved_spring_bones,
    )
    manifest.extend(native_manifest)
    return data, _build_report(manifest, collected.skipped)


def export_vrm(  # noqa: PLR0913
    values: Mapping[str, Value],
    *,
    meta: Mapping[str, Any],
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
    normals: Literal["transform", "recompute"] = "transform",
) -> tuple[bytes, dict[str, Any]]:
    """Export evaluated Kata values to VRM 1.0 bytes (direct MToon + humanoid validation) and a loss report.

    `meta` requires `name` (str) and `authors` (list[str]); `version` is optional and `licenseUrl` defaults to
    `https://vrm.dev/licenses/1.0/`. `mapping`, `drivers`, and `spring_bones` default to matching `Data` slots in
    `values` (such as from `kata.io.external.read`). `normals` is `"transform"` (preserve authored normals) or
    `"recompute"` (regenerate smooth unit normals). Returns `(vrm_bytes, report)` with keys `losses`, `defaults`,
    `warnings`, `skipped`, and `manifest`.
    """
    if normals not in ("transform", "recompute"):
        message = f"unknown normals policy {normals!r}; expected 'transform' or 'recompute'"
        raise ValueError(message)
    manifest: list[dict[str, Any]] = []
    skeleton = _extract_skeleton(values)
    collected = _collect_parts(values, skeleton, manifest)
    resolved_mapping = _remap_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        collected,
    )
    resolved_drivers = _resolve_optional_data(values, "drivers", drivers, manifest)
    resolved_spring_bones = _resolve_optional_data(values, "spring_bones", spring_bones, manifest)
    images = _ImageRegistry(values, manifest)
    materials, mtoons = _collect_materials(values, collected.referenced_materials, images, manifest, for_vrm=True)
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
    )
    manifest.extend(native_manifest)
    return data, _build_report(manifest, collected.skipped)
