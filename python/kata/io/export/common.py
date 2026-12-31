from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, TypeGuard

from kata.core import material_schema

_PART_PREFIX = "part/"
_MATERIAL_PREFIX = material_schema.MATERIAL_PREFIX
_IMAGE_PREFIX = material_schema.IMAGE_PREFIX
_MATERIAL_SECTIONS = material_schema.MATERIAL_SECTIONS
_ALPHA_MODE_GLTF = material_schema.ALPHA_MODE_GLTF
GLTF_UNSUPPORTED_DRAW = ("blend_mode", "render_queue", "depth_write", "stencil", "cast_shadow", "receive_shadow")
VRM_UNSUPPORTED_DRAW = ("blend_mode", "stencil", "cast_shadow", "receive_shadow")
_COMPONENT_INDEX = material_schema.COMPONENT_INDEX
_ADDRESS_MODE = {"periodic": "repeat", "clamp": "clamp_to_edge", "mirror": "mirrored_repeat"}
_ALPHA_MODE_FROM_INT = {0: "opaque", 1: "mask", 2: "blend"}
_GLTF_EXTENSION_DEFAULTS: dict[str, Any] = {
    "transmission": 0.0,
    "ior": 1.5,
    "specular": 1.0,
    "specular_color": [1.0, 1.0, 1.0],
    "clearcoat": 0.0,
    "clearcoat_roughness": 0.0,
    "sheen_color": [0.0, 0.0, 0.0],
    "sheen_roughness": 0.0,
    "iridescence": 0.0,
    "iridescence_ior": 1.3,
    "iridescence_thickness": 100.0,
    "thickness": 0.0,
    "attenuation_color": [1.0, 1.0, 1.0],
    "dispersion": 0.0,
}
_TRI_CORNERS = 3
_RGB_CHANNELS = 3
_RGBA_CHANNELS = 4
_IMAGE_2D_NDIM = 2
_IMAGE_3D_NDIM = 3
_TWO_STOPS = 2
_MAX_SPAN_NL = 2.0
_MM_PER_M = 1000.0
_MAX_U8 = 255.0
_MAX_U16 = 65535.0
_SRGB_THRESHOLD = 0.04045
_LINEAR_THRESHOLD = 0.0031308
_EPS = 1e-6


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _thaw(item: Any) -> Any:
    if isinstance(item, Mapping):
        return {key: _thaw(val) for key, val in item.items()}
    if isinstance(item, (list, tuple)):
        return [_thaw(val) for val in item]
    return item


def _manifest_entry(
    manifest: list[dict[str, Any]],
    kind: str,
    subject: str,
    note: str,
    **extra: Any,
) -> None:
    manifest.append({"kind": kind, "subject": subject, "note": note, **extra})


def _warn_srgb_data_binding(
    manifest: list[dict[str, Any]],
    subject: str,
    channel: str,
    slot: str,
    *,
    component: str | None = None,
) -> None:
    if str(component or "r").lower() not in ("a", "w"):
        _manifest_entry(
            manifest,
            "suspect",
            subject,
            f"{channel} binds sRGB image {slot!r} on a non-color data channel; prefer colorspace='linear'",
        )


def _build_report(
    manifest: list[dict[str, Any]], *, exported: Mapping[str, str], skipped: Mapping[str, str]
) -> dict[str, Any]:
    losses: list[str] = []
    defaults: list[str] = []
    warnings: list[str] = []
    for item in manifest:
        line = f"{item['subject']}: {item['note']}"
        kind = item["kind"]
        if kind == "dropped":
            losses.append(line)
        elif kind == "converted":
            warnings.append(f"converted {line}")
        elif kind == "defaulted":
            defaults.append(line)
        elif kind == "suspect":
            warnings.append(line)
    return {
        "losses": losses,
        "defaults": defaults,
        "warnings": warnings,
        "exported": dict(exported),
        "skipped": dict(skipped),
        "manifest": manifest,
    }


def _valid_semantic_path(text: str) -> bool:
    segments = text.split(".")
    return bool(text) and all(seg and all(ch.isalnum() or ch == "_" for ch in seg) for seg in segments)


def _normalize_path(slot: str) -> str:
    raw = slot.removeprefix(_PART_PREFIX)
    normalized = raw.replace("/", ".")
    if not _valid_semantic_path(normalized):
        message = f"slot {slot!r} does not normalize to a valid SemanticPath ({normalized!r})"
        raise ValueError(message)
    return normalized


def _try_normalize_path(slot: str) -> str | None:
    normalized = slot.removeprefix(_PART_PREFIX).replace("/", ".")
    return normalized if _valid_semantic_path(normalized) else None


def _sanitize_segment(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    parts = [piece for piece in cleaned.split("_") if piece]
    return "_".join(parts) or "mat"


def _canonical_material_slot(ref: str) -> str:
    return ref if ref.startswith(_MATERIAL_PREFIX) else f"{_MATERIAL_PREFIX}{ref}"


def _material_name(slot: str) -> str:
    return slot.removeprefix(_MATERIAL_PREFIX)


def _missing_look(kind: str, slot: str, known: Iterable[str]) -> str:
    return (
        f"{kind} slot {slot!r}; available: {sorted(known)}. Under the prefix of a use these slots are "
        "<kind>/<prefix>/<name>: names in what its steps load and in the parameters an algorithm lists as "
        "`slot_parameters` follow, a name that only the code of a step holds does not"
    )
