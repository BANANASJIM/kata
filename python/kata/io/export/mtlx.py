from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from kata.core.value import Image, Skeleton
from kata.io.export.common import _build_report, _manifest_entry, _material_name, _warn_srgb_data_binding
from kata.io.export.deliver import NO_ORIGIN, Origin, material_slots, pick
from kata.io.export.pbr import _validate_material_data
from kata.kernels import materialx

if TYPE_CHECKING:
    from kata.core.value import Value


def export_mtlx(
    values: Mapping[str, Value],
    *,
    origin: Origin = NO_ORIGIN,
    image_files: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Export structured materials to standard zero-config `open_pbr_surface` `.mtlx` XML documents."""
    manifest: list[dict[str, Any]] = []
    delivery = pick({slot: held for slot, held in values.items() if not isinstance(held, Skeleton)}, origin, manifest)
    selected = material_slots(values, delivery)
    files = dict(image_files or {})
    image_spaces = {slot: val.colorspace for slot, val in values.items() if isinstance(val, Image)}
    schema = materialx.open_pbr_schema()
    documents: dict[str, str] = {}
    for mat_slot in selected:
        structured = _validate_material_data(mat_slot, values[mat_slot])
        name = _material_name(mat_slot)
        subject = f"material {name}"
        documents[name] = materialx.to_mtlx(name, structured, image_files=files, image_spaces=image_spaces)
        for section_name in ("kata_toon", "draw"):
            section = structured[section_name]
            for key in sorted(section):
                _manifest_entry(
                    manifest, "dropped", subject, f"{section_name}.{key} omitted from standard open_pbr_surface .mtlx"
                )
        for key, val in sorted(structured["open_pbr"].items()):
            if isinstance(val, Mapping) and "image" in val:
                for field in sorted(set(val.get("sampler", {})) - set(materialx.SAMPLER_INPUTS)):
                    _manifest_entry(manifest, "dropped", subject, f"open_pbr.{key}.sampler.{field} omitted from .mtlx")
                img_slot = str(val["image"])
                if schema[key]["type"] not in ("color3", "color4") and image_spaces.get(img_slot) == "srgb":
                    _warn_srgb_data_binding(
                        manifest,
                        subject,
                        f"open_pbr.{key}",
                        img_slot,
                        component=val.get("component"),
                    )
                if img_slot not in files:
                    _manifest_entry(
                        manifest,
                        "defaulted",
                        subject,
                        f"open_pbr.{key}.image {img_slot!r} not in image_files; wrote slot path verbatim",
                    )
    exported = {_material_name(slot): slot for slot in selected}
    return documents, _build_report(manifest, exported=exported, skipped=delivery.skipped)
