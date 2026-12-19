"""Lossy export of Kata values to GLB, VRM 1.0, MaterialX `.mtlx`, and export preview transforms.

Export is never a recipe step and never mutates a Character. Non-delivered geometries (`whole["deliver"] is False`)
are skipped, and every dropped, converted, defaulted, or approximated item is recorded in the unified report.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

import numpy as np

from kata import packing
from kata.kernels import materialx, native
from kata.value import Data, Geometry, Image, Skeleton

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from kata.value import Value

_PART_PREFIX = "part/"
_MATERIAL_PREFIX = "material/"
_IMAGE_PREFIX = "image/"
_MATERIAL_SECTIONS = frozenset({"open_pbr", "kata_toon", "draw"})
_GLTF_UNSUPPORTED_DRAW = ("render_queue", "depth_write", "stencil", "cast_shadow", "receive_shadow")
_VRM_UNSUPPORTED_DRAW = ("stencil", "cast_shadow", "receive_shadow")
_COMPONENT_INDEX = {"r": 0, "g": 1, "b": 2, "a": 3, "x": 0, "y": 1, "z": 2, "w": 3}
_ADDRESS_MODE = {"periodic": "repeat", "clamp": "clamp_to_edge", "mirror": "mirrored_repeat"}
_ALPHA_MODE_GLTF = {"opaque": "OPAQUE", "mask": "MASK", "blend": "BLEND"}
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
    "anisotropy_strength": 0.0,
    "anisotropy_rotation": 0.0,
    "dispersion": 0.0,
}
_VRM1_MTOON_RANGES: dict[str, tuple[float | None, float | None]] = {
    "renderQueueOffsetNumber": (-9, 9),
    "shadeColorFactor": (0.0, 1.0),
    "shadingToonyFactor": (0.0, 1.0),
    "giEqualizationFactor": (0.0, 1.0),
    "matcapFactor": (0.0, 1.0),
    "parametricRimColorFactor": (0.0, 1.0),
    "rimLightingMixFactor": (0.0, 1.0),
    "parametricRimFresnelPowerFactor": (0.0, None),
    "outlineWidthFactor": (0.0, None),
    "outlineColorFactor": (0.0, 1.0),
    "outlineLightingMixFactor": (0.0, 1.0),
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


def _build_report(
    manifest: list[dict[str, Any]],
    skipped: list[str],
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
        "skipped": list(skipped),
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


def _extract_skeleton(values: Mapping[str, Value]) -> Skeleton | None:
    found = [(slot, val) for slot, val in values.items() if isinstance(val, Skeleton)]
    if not found:
        return None
    if len(found) == 1:
        return found[0][1]
    slots = [slot for slot, _ in found]
    message = f"expected at most one Skeleton slot, found {slots}"
    raise ValueError(message)


def _remap_skin_joints(geometry: Geometry, skeleton: Skeleton | None, slot: str) -> Geometry:
    if "skin_joint" not in geometry.point or skeleton is None:
        return geometry
    geo_joints = geometry.whole.get("joints")
    if geo_joints is None or tuple(geo_joints) == skeleton.names:
        return geometry
    skel_index = {name: i for i, name in enumerate(skeleton.names)}
    joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    weights = np.asarray(geometry.point.get("skin_weight", np.ones_like(joints, dtype=np.float32)))
    out_of_range = (joints >= len(geo_joints)) & (weights > 0.0)
    if bool(out_of_range.any()):
        bad = sorted({int(i) for i in joints[out_of_range]})
        message = (
            f"geometry {slot!r} has weighted skin_joint index(es) {bad} "
            f"out of range for whole['joints'] ({len(geo_joints)})"
        )
        raise ValueError(message)
    remapped = np.zeros_like(joints)
    for old_idx, name in enumerate(geo_joints):
        mask = joints == old_idx
        if not bool(mask.any()):
            continue
        if name not in skel_index:
            if bool((weights[mask] > 0.0).any()):
                message = f"geometry {slot!r} skins to joint {name!r}, which is absent from skeleton"
                raise ValueError(message)
            continue
        remapped[mask] = np.uint16(skel_index[name])
    return geometry.replace(point={"skin_joint": remapped})


def _slice_geometry(geometry: Geometry, face_mask: NDArray[np.bool_]) -> Geometry:
    sizes = np.asarray(geometry.face["size"])
    corner_mask = np.repeat(face_mask, sizes)
    sub_face = {name: arr[face_mask] for name, arr in geometry.face.items() if name != "material"}
    sub_corner_point = np.asarray(geometry.corner["point"])[corner_mask]
    used_pts, inverse_pts = np.unique(sub_corner_point, return_inverse=True)
    sub_point = {name: arr[used_pts] for name, arr in geometry.point.items()}
    sub_corner = {
        name: (inverse_pts.astype(np.uint32) if name == "point" else arr[corner_mask])
        for name, arr in geometry.corner.items()
    }
    sub_edge: dict[str, Any] = {}
    if "point" in geometry.edge and len(geometry.edge["point"]) > 0:
        edge_pts = np.asarray(geometry.edge["point"])
        keep = np.isin(edge_pts[:, 0], used_pts) & np.isin(edge_pts[:, 1], used_pts)
        if bool(keep.any()):
            kept = edge_pts[keep]
            remapped = np.searchsorted(used_pts, kept).astype(edge_pts.dtype)
            sub_edge = {name: (remapped if name == "point" else arr[keep]) for name, arr in geometry.edge.items()}
    sub_whole = {key: val for key, val in geometry.whole.items() if key != "materials"}
    return Geometry(point=sub_point, corner=sub_corner, face=sub_face, edge=sub_edge, whole=sub_whole)


def _pack_part(geometry: Geometry, mat_name: str | None) -> dict[str, Any]:
    clean = geometry.replace(face={"material": None}) if "material" in geometry.face else geometry
    mesh = packing.from_geometry(clean)
    sizes = mesh.get("polygon_sizes")
    if sizes is not None and bool(np.all(sizes == _TRI_CORNERS)):
        mesh.pop("polygon_sizes")
    if mat_name is not None:
        mesh["material"] = mat_name
    return mesh


def _unique_sub_path(base: str, segment: str, taken: set[str]) -> str:
    candidate = f"{base}.{segment}"
    suffix = 2
    while candidate in taken:
        candidate = f"{base}.{segment}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


class _CollectedParts:
    def __init__(self) -> None:
        self.parts: dict[str, dict[str, Any]] = {}
        self.skipped: list[str] = []
        self.referenced_materials: set[str] = set()
        self.taken_paths: set[str] = set()
        self.slot_to_targets: dict[str, list[str]] = {}
        self.path_to_targets: dict[str, list[str]] = {}


def _split_part_materials(
    path: str,
    geometry: Geometry,
    mat_slots: tuple[str, ...],
    collected: _CollectedParts,
    manifest: list[dict[str, Any]],
) -> list[str]:
    face_mat = np.asarray(geometry.face["material"])
    unique_ids = [int(idx) for idx in np.unique(face_mat)]
    for idx in unique_ids:
        if not 0 <= idx < len(mat_slots):
            message = f"part {path!r} face material index {idx} out of range for whole['materials'] ({len(mat_slots)})"
            raise ValueError(message)
    if len(unique_ids) <= 1:
        ref = mat_slots[unique_ids[0]] if unique_ids else ""
        mat_slot = _canonical_material_slot(ref) if ref else None
        if mat_slot is not None:
            collected.referenced_materials.add(mat_slot)
        collected.parts[path] = _pack_part(geometry, _material_name(mat_slot) if mat_slot else None)
        return [path]

    sub_paths: list[str] = []
    for idx in unique_ids:
        ref = mat_slots[idx]
        mat_slot = _canonical_material_slot(ref) if ref else None
        mat_name = _material_name(mat_slot) if mat_slot else None
        if mat_slot is not None:
            collected.referenced_materials.add(mat_slot)
        seg = _sanitize_segment(mat_name) if mat_name else "unassigned"
        sub_path = _unique_sub_path(path, seg, collected.taken_paths)
        sub_geo = _slice_geometry(geometry, face_mat == idx)
        collected.parts[sub_path] = _pack_part(sub_geo, mat_name)
        sub_paths.append(sub_path)
    _manifest_entry(
        manifest,
        "converted",
        f"part {path}",
        f"split multi-material geometry into {', '.join(sub_paths)}",
    )
    return sub_paths


def _geometry_material_slots(geometry: Geometry) -> set[str]:
    slots = tuple(geometry.whole.get("materials", ()))
    if "material" in geometry.face and len(geometry.face["material"]) > 0:
        used = {int(i) for i in np.unique(geometry.face["material"])}
        return {_canonical_material_slot(slots[i]) for i in used if 0 <= i < len(slots) and slots[i]}
    return {_canonical_material_slot(ref) for ref in slots if ref}


def _collect_deliverables(
    values: Mapping[str, Value],
    collected: _CollectedParts,
) -> list[tuple[str, str, Geometry]]:
    seen_paths: dict[str, str] = {}
    deliverables: list[tuple[str, str, Geometry]] = []
    for slot, val in values.items():
        if not isinstance(val, Geometry):
            continue
        if val.whole.get("deliver") is False:
            collected.skipped.append(slot)
            continue
        path = _normalize_path(slot)
        if path in seen_paths:
            message = f"geometry slots {seen_paths[path]!r} and {slot!r} collide at SemanticPath {path!r}"
            raise ValueError(message)
        seen_paths[path] = slot
        collected.taken_paths.add(path)
        deliverables.append((slot, path, val))
    return deliverables


def _collect_parts(
    values: Mapping[str, Value],
    skeleton: Skeleton | None,
    manifest: list[dict[str, Any]],
) -> _CollectedParts:
    collected = _CollectedParts()
    for slot, path, val in _collect_deliverables(values, collected):
        marks = val.whole.get("landmarks")
        if isinstance(marks, Mapping) and marks:
            _manifest_entry(
                manifest,
                "dropped",
                f"part {path}",
                f"landmarks: {', '.join(sorted(str(k) for k in marks))}",
            )
        geo = _remap_skin_joints(val, skeleton, slot)
        mat_slots = tuple(geo.whole.get("materials", ()))
        if "material" in geo.face and len(geo.face["material"]) > 0:
            targets = _split_part_materials(path, geo, mat_slots, collected, manifest)
        else:
            ref = mat_slots[0] if len(mat_slots) == 1 else ""
            mat_slot = _canonical_material_slot(ref) if ref else None
            if mat_slot is not None:
                collected.referenced_materials.add(mat_slot)
            collected.parts[path] = _pack_part(geo, _material_name(mat_slot) if mat_slot else None)
            targets = [path]
        collected.slot_to_targets[slot] = targets
        collected.path_to_targets[path] = targets
    return collected


def _resolve_optional_data(
    values: Mapping[str, Value],
    key: str,
    explicit: Mapping[str, Any] | None,
    manifest: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if explicit is not None:
        return dict(_thaw(explicit))
    held = values.get(key)
    if not isinstance(held, Data) or held.value is None:
        return None
    if not isinstance(held.value, Mapping):
        message = f"values[{key!r}] must hold a mapping, got {type(held.value).__name__}"
        raise TypeError(message)
    _manifest_entry(manifest, "defaulted", key, f"defaulted from values[{key!r}]")
    return dict(_thaw(held.value))


def _remap_bind(bind: Any, collected: _CollectedParts) -> list[Any]:
    if not isinstance(bind, Mapping) or not isinstance(bind.get("part"), str):
        return [bind]
    part_ref = bind["part"]
    targets = collected.slot_to_targets.get(part_ref)
    if targets is None:
        norm = _try_normalize_path(part_ref)
        targets = collected.path_to_targets.get(norm, [norm]) if norm is not None else [part_ref]
    if len(targets) > 1:
        morph = bind.get("morph")
        matching = [t for t in targets if morph in collected.parts[t].get("morphs", {})]
        chosen = matching or targets
        return [{**bind, "part": target} for target in chosen]
    return [{**bind, "part": targets[0]}]


def _remap_mapping(
    mapping: dict[str, Any] | None,
    collected: _CollectedParts,
) -> dict[str, Any] | None:
    if mapping is None:
        return None
    expressions = mapping.get("expressions")
    if not isinstance(expressions, Mapping):
        return mapping
    remapped_exprs: dict[str, Any] = {}
    for name, binds in expressions.items():
        if not isinstance(binds, (list, tuple)):
            remapped_exprs[name] = binds
            continue
        remapped_exprs[name] = [item for bind in binds for item in _remap_bind(bind, collected)]
    return {**mapping, "expressions": remapped_exprs}


def _srgb_to_linear(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(arr, 0.0, 1.0)
    return np.asarray(
        np.where(clipped <= _SRGB_THRESHOLD, clipped / 12.92, ((clipped + 0.055) / 1.055) ** 2.4),
        dtype=np.float32,
    )


def _linear_to_srgb(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(arr, 0.0, 1.0)
    return np.asarray(
        np.where(clipped <= _LINEAR_THRESHOLD, 12.92 * clipped, 1.055 * (clipped ** (1.0 / 2.4)) - 0.055),
        dtype=np.float32,
    )


def _expand_rgba(pixels: NDArray[Any], slot: str) -> NDArray[Any]:
    arr = np.asarray(pixels)
    if arr.ndim == _IMAGE_2D_NDIM:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != _IMAGE_3D_NDIM or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] not in (1, 3, 4):
        message = f"image {slot!r} must have shape (H, W) or (H, W, 1|3|4); got {pixels.shape}"
        raise ValueError(message)
    alpha_val: Any = 255 if arr.dtype == np.uint8 else (65535 if arr.dtype == np.uint16 else 1.0)
    channels = arr.shape[2]
    if channels == _RGBA_CHANNELS:
        return arr
    alpha = np.full((*arr.shape[:2], 1), alpha_val, dtype=arr.dtype)
    if channels == 1:
        return np.concatenate([arr, arr, arr, alpha], axis=2)
    return np.concatenate([arr, alpha], axis=2)


def _image_to_float(image: Image, slot: str) -> NDArray[np.float32]:
    rgba = _expand_rgba(image.pixels, slot)
    if rgba.dtype == np.uint8:
        return rgba.astype(np.float32) / np.float32(_MAX_U8)
    if rgba.dtype == np.uint16:
        return rgba.astype(np.float32) / np.float32(_MAX_U16)
    if np.issubdtype(rgba.dtype, np.floating):
        floats = rgba.astype(np.float32)
        if not bool(np.isfinite(floats).all()):
            message = f"image {slot!r} contains non-finite pixel values"
            raise ValueError(message)
        return floats
    message = f"image {slot!r} has unsupported dtype {rgba.dtype}; expected uint8, uint16, or float"
    raise ValueError(message)


def _lookup_image(values: Mapping[str, Value], slot: str) -> Image:
    held = values.get(slot)
    if held is None:
        known = sorted(k for k, v in values.items() if isinstance(v, Image))
        message = f"material references missing image slot {slot!r}; available: {known}"
        raise ValueError(message)
    if not isinstance(held, Image):
        message = f"image slot {slot!r} must hold an Image, got {type(held).__name__}"
        raise TypeError(message)
    return held


class _ImageRegistry:
    """Tracks quantized RGBA8 images and synthetic packed textures for one export."""

    def __init__(self, values: Mapping[str, Value], manifest: list[dict[str, Any]]) -> None:
        self.values = values
        self.manifest = manifest
        self.rgba8: dict[str, NDArray[np.uint8]] = {}
        self.spaces: dict[str, Literal["srgb", "linear"]] = {}
        self._slot_keys: dict[tuple[str, str], str] = {}

    def register(self, slot: str, target_space: Literal["srgb", "linear"]) -> str:
        cache_key = (slot, target_space)
        if cache_key in self._slot_keys:
            return self._slot_keys[cache_key]
        image = _lookup_image(self.values, slot)
        base_name = slot.removeprefix(_IMAGE_PREFIX)
        key = base_name if base_name not in self.rgba8 else f"{base_name}_{target_space}"
        while key in self.rgba8:
            key = f"{key}_1"
        pixels = self.convert_rgba8(image, slot, target_space)
        self.rgba8[key] = pixels
        self.spaces[key] = target_space
        self._slot_keys[cache_key] = key
        return key

    def add_packed(self, base_name: str, pixels: NDArray[np.uint8], space: Literal["srgb", "linear"]) -> str:
        key = base_name
        suffix = 2
        while key in self.rgba8:
            key = f"{base_name}_{suffix}"
            suffix += 1
        self.rgba8[key] = pixels
        self.spaces[key] = space
        return key

    def convert_rgba8(
        self,
        image: Image,
        slot: str,
        target_space: Literal["srgb", "linear"],
    ) -> NDArray[np.uint8]:
        rgba = _expand_rgba(image.pixels, slot)
        if rgba.dtype == np.uint8 and image.colorspace == target_space:
            return np.ascontiguousarray(rgba, dtype=np.uint8)
        floats = _image_to_float(image, slot)
        notes: list[str] = []
        if rgba.dtype != np.uint8:
            clamped = bool((floats < 0.0).any() or (floats > 1.0).any())
            suffix = " (clamped to [0, 1])" if clamped else ""
            notes.append(f"quantized {rgba.dtype} to uint8 RGBA{suffix}")
        if image.colorspace == "srgb" and target_space == "linear":
            floats = floats.copy()
            floats[:, :, :_RGB_CHANNELS] = _srgb_to_linear(floats[:, :, :_RGB_CHANNELS])
            notes.append("decoded sRGB to linear")
        elif image.colorspace == "linear" and target_space == "srgb":
            floats = floats.copy()
            floats[:, :, :_RGB_CHANNELS] = _linear_to_srgb(floats[:, :, :_RGB_CHANNELS])
            notes.append("encoded linear to sRGB")
        if notes:
            _manifest_entry(self.manifest, "converted", f"image {slot}", "; ".join(notes))
        quantized = np.rint(np.clip(floats, 0.0, 1.0) * _MAX_U8).astype(np.uint8)
        return np.ascontiguousarray(quantized, dtype=np.uint8)


def _map_sampler(
    sampler: Mapping[str, Any] | None,
    subject: str,
    manifest: list[dict[str, Any]],
) -> dict[str, str] | None:
    if not sampler:
        return None
    out: dict[str, str] = {}
    for mtlx_key, gltf_key in (("uaddressmode", "wrapS"), ("vaddressmode", "wrapT")):
        if mtlx_key in sampler:
            val = str(sampler[mtlx_key])
            if val in _ADDRESS_MODE:
                out[gltf_key] = _ADDRESS_MODE[val]
            else:
                out[gltf_key] = "clamp_to_edge"
                _manifest_entry(manifest, "converted", subject, f"sampler.{mtlx_key}={val!r} mapped to clamp_to_edge")
        elif gltf_key in sampler:
            out[gltf_key] = str(sampler[gltf_key])
    if "filtertype" in sampler:
        flt = str(sampler["filtertype"])
        mode = "nearest" if flt == "closest" else "linear"
        out["magFilter"] = mode
        out["minFilter"] = mode
        if flt not in ("closest", "linear"):
            _manifest_entry(manifest, "converted", subject, f"sampler.filtertype={flt!r} mapped to linear")
    for gltf_key in ("magFilter", "minFilter"):
        if gltf_key in sampler and gltf_key not in out:
            out[gltf_key] = str(sampler[gltf_key])
    return out or None


def _tex_coord(binding: Mapping[str, Any], subject: str) -> int:
    raw = binding.get("texcoord", 0)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        message = f"{subject}: texcoord must be a non-negative integer, got {raw!r}"
        raise ValueError(message)
    return raw


def _make_tex_ref(
    binding: Mapping[str, Any],
    images: _ImageRegistry,
    target_space: Literal["srgb", "linear"],
    subject: str,
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    ref: dict[str, Any] = {"image": images.register(str(binding["image"]), target_space)}
    tc = _tex_coord(binding, subject)
    if tc != 0:
        ref["texCoord"] = tc
    sampler = _map_sampler(binding.get("sampler"), subject, manifest)
    if sampler is not None:
        ref["sampler"] = sampler
    return ref


def _extract_linear_channel(values: Mapping[str, Value], binding: Mapping[str, Any]) -> NDArray[np.float32]:
    slot = str(binding["image"])
    image = _lookup_image(values, slot)
    floats = _image_to_float(image, slot)
    idx = _COMPONENT_INDEX.get(str(binding.get("component") or "r").lower(), 0)
    channel = floats[:, :, idx]
    if image.colorspace == "srgb" and idx < _RGB_CHANNELS:
        channel = _srgb_to_linear(channel)
    return np.clip(channel, 0.0, 1.0)


def _can_reuse_packed_mr(
    rough: Mapping[str, Any],
    metal: Mapping[str, Any],
    values: Mapping[str, Value],
    subject: str,
) -> bool:
    if (
        rough["image"] != metal["image"]
        or _tex_coord(rough, subject) != _tex_coord(metal, subject)
        or rough.get("sampler") != metal.get("sampler")
    ):
        return False
    if rough.get("component") not in ("g", "y") or metal.get("component") not in ("b", "z"):
        return False
    img = _lookup_image(values, str(rough["image"]))
    return img.pixels.dtype == np.uint8 and img.colorspace == "linear" and img.pixels.ndim == _IMAGE_3D_NDIM


def _pack_metallic_roughness(
    mat_name: str,
    rough: Mapping[str, Any] | None,
    metal: Mapping[str, Any] | None,
    images: _ImageRegistry,
    manifest: list[dict[str, Any]],
) -> dict[str, Any] | None:
    primary = rough if rough is not None else metal
    if primary is None:
        return None
    subject = f"material {mat_name}"
    if rough is not None and metal is not None and _can_reuse_packed_mr(rough, metal, images.values, subject):
        return _make_tex_ref(rough, images, "linear", subject, manifest)
    r_arr = _extract_linear_channel(images.values, rough) if rough is not None else None
    m_arr = _extract_linear_channel(images.values, metal) if metal is not None else None
    if r_arr is not None and m_arr is not None:
        r_tc = _tex_coord(rough, subject) if rough is not None else 0
        m_tc = _tex_coord(metal, subject) if metal is not None else 0
        if r_arr.shape != m_arr.shape or r_tc != m_tc:
            _manifest_entry(
                manifest,
                "dropped",
                subject,
                "incompatible roughness and metallic texture sizes or texcoords; omitted metallicRoughnessTexture",
            )
            return None
    shape = r_arr.shape if r_arr is not None else (m_arr.shape if m_arr is not None else (1, 1))
    packed = np.full((shape[0], shape[1], _RGBA_CHANNELS), 255, dtype=np.uint8)
    if r_arr is not None:
        packed[:, :, 1] = np.rint(r_arr * _MAX_U8).astype(np.uint8)
    if m_arr is not None:
        packed[:, :, 2] = np.rint(m_arr * _MAX_U8).astype(np.uint8)
    key = images.add_packed(f"packed_mr_{_sanitize_segment(mat_name)}", packed, "linear")
    _manifest_entry(
        manifest,
        "converted",
        subject,
        "packed roughness/metallic textures into linear RGBA8 metallicRoughnessTexture (G=roughness, B=metallic)",
    )
    ref: dict[str, Any] = {"image": key}
    tc = _tex_coord(primary, subject)
    if tc != 0:
        ref["texCoord"] = tc
    sampler = _map_sampler(primary.get("sampler"), subject, manifest)
    if sampler is not None:
        ref["sampler"] = sampler
    return ref


def _pack_base_with_alpha(
    mat_name: str,
    base_binding: Mapping[str, Any] | None,
    alpha_binding: Mapping[str, Any],
    images: _ImageRegistry,
) -> dict[str, Any]:
    subject = f"material {mat_name}"
    manifest = images.manifest
    alpha_tc = _tex_coord(alpha_binding, subject)
    if (
        base_binding is not None
        and base_binding["image"] == alpha_binding["image"]
        and alpha_binding.get("component") in ("a", "w")
        and _tex_coord(base_binding, subject) == alpha_tc
    ):
        return _make_tex_ref(base_binding, images, "srgb", subject, manifest)
    alpha_ch = _extract_linear_channel(images.values, alpha_binding)
    if base_binding is not None:
        base_slot = str(base_binding["image"])
        base_rgba = images.convert_rgba8(_lookup_image(images.values, base_slot), base_slot, "srgb")
        if base_rgba.shape[:2] != alpha_ch.shape or _tex_coord(base_binding, subject) != alpha_tc:
            _manifest_entry(
                manifest,
                "dropped",
                subject,
                "incompatible base_color and opacity texture sizes or texcoords; dropped opacity texture",
            )
            return _make_tex_ref(base_binding, images, "srgb", subject, manifest)
        packed = base_rgba.copy()
    else:
        # base_rgb is already carried by baseColorFactor; white RGB prevents squaring it.
        packed = np.full((*alpha_ch.shape, _RGBA_CHANNELS), 255, dtype=np.uint8)
    packed[:, :, 3] = np.rint(alpha_ch * _MAX_U8).astype(np.uint8)
    key = images.add_packed(f"packed_albedo_{_sanitize_segment(mat_name)}", packed, "srgb")
    _manifest_entry(manifest, "converted", subject, "packed opacity texture into baseColorTexture alpha channel")
    primary = base_binding if base_binding is not None else alpha_binding
    ref: dict[str, Any] = {"image": key}
    tc = _tex_coord(primary, subject)
    if tc != 0:
        ref["texCoord"] = tc
    sampler = _map_sampler(primary.get("sampler"), subject, manifest)
    if sampler is not None:
        ref["sampler"] = sampler
    return ref


def _validate_material_data(slot: str, held: Value | None) -> dict[str, Any]:
    if not isinstance(held, Data) or not isinstance(held.value, Mapping):
        message = f"material slot {slot!r} must be a Data mapping, got {type(held).__name__}"
        raise TypeError(message)
    unknown = sorted(set(held.value) - _MATERIAL_SECTIONS)
    if unknown:
        message = f"material {slot!r} has unknown top-level keys {unknown}; expected {sorted(_MATERIAL_SECTIONS)}"
        raise ValueError(message)
    return {
        "open_pbr": dict(held.value.get("open_pbr") or {}),
        "kata_toon": dict(held.value.get("kata_toon") or {}),
        "draw": dict(held.value.get("draw") or {}),
    }


def _color3(value: Any, default: list[float]) -> list[float]:
    if isinstance(value, (list, tuple)) and len(value) >= _RGB_CHANNELS:
        return [float(value[0]), float(value[1]), float(value[2])]
    if _is_number(value):
        s = float(value)
        return [s, s, s]
    return list(default)


def _equal_default(given: Any, default: Any) -> bool:
    if isinstance(default, list):
        if not isinstance(given, (list, tuple)) or len(given) != len(default):
            return False
        return all(abs(float(a) - float(b)) <= _EPS for a, b in zip(given, default, strict=True))
    return _is_number(given) and abs(float(given) - float(default)) <= _EPS


def _record_non_core_gltf_losses(
    gltf_pbr: Mapping[str, Any],
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    for key, default in _GLTF_EXTENSION_DEFAULTS.items():
        if key not in gltf_pbr:
            continue
        val = gltf_pbr[key]
        if isinstance(val, Mapping) or not _equal_default(val, default):
            _manifest_entry(manifest, "dropped", subject, f"gltf_pbr.{key} unsupported in core glTF 2.0 material")
    for geom_key in ("clearcoat_normal", "tangent"):
        if geom_key in gltf_pbr:
            _manifest_entry(manifest, "dropped", subject, f"gltf_pbr.{geom_key} unsupported in core glTF 2.0 material")


def _apply_emissive(
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    emissive = gltf_pbr.get("emissive")
    raw_strength = gltf_pbr.get("emissive_strength", 1.0)
    if isinstance(raw_strength, Mapping):
        _manifest_entry(manifest, "dropped", subject, "textured emissive_strength unsupported in core glTF 2.0")
        strength = 1.0
    else:
        strength = float(raw_strength)
    if isinstance(emissive, Mapping):
        mat["emissiveTexture"] = _make_tex_ref(emissive, images, "srgb", subject, manifest)
        base = _color3(emissive.get("factor"), [1.0, 1.0, 1.0])
    elif emissive is not None:
        base = _color3(emissive, [0.0, 0.0, 0.0])
    else:
        return
    scaled = [c * strength for c in base]
    if any(c > 1.0 + _EPS for c in scaled):
        _manifest_entry(
            manifest,
            "converted",
            subject,
            "emissiveFactor clamped to [0, 1] (KHR_materials_emissive_strength not written)",
        )
    clamped = [min(max(c, 0.0), 1.0) for c in scaled]
    if "emissiveTexture" in mat or any(c > _EPS for c in clamped):
        mat["emissiveFactor"] = clamped


def _clamp_unit(value: float, field: str, subject: str, manifest: list[dict[str, Any]]) -> float:
    clamped = min(max(value, 0.0), 1.0)
    if abs(clamped - value) > _EPS:
        _manifest_entry(manifest, "converted", subject, f"{field} {value} clamped to [0, 1] -> {clamped}")
    return clamped


def _clamp_unit_vec(values: list[float], field: str, subject: str, manifest: list[dict[str, Any]]) -> list[float]:
    clamped = [min(max(v, 0.0), 1.0) for v in values]
    if any(abs(c - v) > _EPS for c, v in zip(clamped, values, strict=True)):
        _manifest_entry(manifest, "converted", subject, f"{field} {values} clamped to [0, 1] -> {clamped}")
    return clamped


def _apply_normal_and_occlusion(
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    normal = gltf_pbr.get("normal")
    if isinstance(normal, Mapping) and "image" in normal:
        ref = _make_tex_ref(normal, images, "linear", subject, manifest)
        scale = normal.get("scale")
        if _is_number(scale):
            ref["scale"] = float(scale)
        elif isinstance(scale, (list, tuple)) and len(scale) == _TWO_STOPS:
            sx, sy = float(scale[0]), float(scale[1])
            avg = (sx + sy) * 0.5
            ref["scale"] = avg
            if abs(sx - sy) > _EPS:
                _manifest_entry(manifest, "converted", subject, f"anisotropic normal scale [{sx}, {sy}] -> {avg}")
        mat["normalTexture"] = ref
    occlusion = gltf_pbr.get("occlusion")
    if isinstance(occlusion, Mapping) and "image" in occlusion:
        comp = occlusion.get("component")
        if comp not in (None, "r", "x"):
            _manifest_entry(
                manifest, "suspect", subject, f"occlusion texture reads component {comp!r}; glTF reads red channel"
            )
        ref = _make_tex_ref(occlusion, images, "linear", subject, manifest)
        if "factor" in occlusion and _is_number(occlusion["factor"]):
            ref["strength"] = _clamp_unit(float(occlusion["factor"]), "occlusionTexture.strength", subject, manifest)
        mat["occlusionTexture"] = ref
    elif occlusion is not None and _is_number(occlusion) and abs(float(occlusion) - 1.0) > _EPS:
        _manifest_entry(manifest, "dropped", subject, "scalar occlusion unsupported without occlusionTexture")


def _apply_alpha_draw(
    draw: Mapping[str, Any],
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    mode = draw.get("alpha_mode")
    if mode is None and "alpha_mode" in gltf_pbr:
        raw_mode = gltf_pbr["alpha_mode"]
        mode = _ALPHA_MODE_FROM_INT.get(int(raw_mode), "opaque") if _is_number(raw_mode) else str(raw_mode)
    if mode is not None:
        if mode not in _ALPHA_MODE_GLTF:
            message = f"{subject}: invalid draw.alpha_mode {mode!r}"
            raise ValueError(message)
        mat["alphaMode"] = _ALPHA_MODE_GLTF[mode]
    cutoff = draw.get("alpha_cutoff", gltf_pbr.get("alpha_cutoff") if mode == "mask" else None)
    if cutoff is None:
        return
    if mat.get("alphaMode") == "MASK":
        val_c = float(cutoff)
        if val_c < 0.0:
            _manifest_entry(manifest, "converted", subject, f"alphaCutoff {val_c} clamped to >= 0.0 -> 0.0")
            val_c = 0.0
        mat["alphaCutoff"] = val_c
    elif "alpha_cutoff" in draw:
        _manifest_entry(manifest, "dropped", subject, "draw.alpha_cutoff ignored unless draw.alpha_mode is 'mask'")


def _apply_draw_core(  # noqa: PLR0913
    draw: Mapping[str, Any],
    gltf_pbr: Mapping[str, Any],
    mat: dict[str, Any],
    subject: str,
    *,
    for_vrm: bool,
    manifest: list[dict[str, Any]],
) -> None:
    _apply_alpha_draw(draw, gltf_pbr, mat, subject, manifest)
    if "double_sided" in draw:
        mat["doubleSided"] = bool(draw["double_sided"])
    unsupported = _VRM_UNSUPPORTED_DRAW if for_vrm else _GLTF_UNSUPPORTED_DRAW
    for key in unsupported:
        if key in draw:
            target = "VRM 1.0" if for_vrm else "plain glTF"
            _manifest_entry(manifest, "dropped", subject, f"draw.{key} unsupported in {target}")


def _translate_pbr_material(
    mat_name: str,
    material: Mapping[str, Any],
    images: _ImageRegistry,
    manifest: list[dict[str, Any]],
    *,
    for_vrm: bool,
) -> tuple[dict[str, Any], bool, bool]:
    subject = f"material {mat_name}"
    tx_input = {**material, "kata_toon": {}} if for_vrm else material
    gltf_pbr, mx_losses = materialx.translate_to_gltf_pbr(tx_input, name=mat_name)
    for loss in mx_losses:
        kind = "suspect" if loss.get("input") == "translation" else "dropped"
        _manifest_entry(manifest, kind, subject, str(loss["reason"]))

    pbr: dict[str, Any] = {}
    base = gltf_pbr.get("base_color")
    alpha = gltf_pbr.get("alpha", 1.0)
    base_binding = base if isinstance(base, Mapping) and "image" in base else None
    alpha_binding = alpha if isinstance(alpha, Mapping) and "image" in alpha else None
    base_rgb = (
        _color3(base_binding.get("factor"), [1.0, 1.0, 1.0])
        if base_binding is not None
        else _color3(base, [1.0, 1.0, 1.0])
    )
    alpha_val = (
        float(alpha_binding["factor"])
        if alpha_binding is not None and _is_number(alpha_binding.get("factor"))
        else (1.0 if alpha_binding is not None else float(alpha))
    )
    pbr["baseColorFactor"] = _clamp_unit_vec([*base_rgb, alpha_val], "baseColorFactor", subject, manifest)
    if alpha_binding is not None:
        pbr["baseColorTexture"] = _pack_base_with_alpha(mat_name, base_binding, alpha_binding, images)
    elif base_binding is not None:
        pbr["baseColorTexture"] = _make_tex_ref(base_binding, images, "srgb", subject, manifest)

    rough = gltf_pbr.get("roughness")
    metal = gltf_pbr.get("metallic")
    rough_binding = rough if isinstance(rough, Mapping) and "image" in rough else None
    metal_binding = metal if isinstance(metal, Mapping) and "image" in metal else None
    raw_rough = (
        float(rough_binding.get("factor", 1.0))
        if rough_binding is not None
        else (1.0 if rough is None else float(rough))
    )
    raw_metal = (
        float(metal_binding.get("factor", 1.0))
        if metal_binding is not None
        else (0.0 if metal is None else float(metal))
    )
    pbr["roughnessFactor"] = _clamp_unit(raw_rough, "roughnessFactor", subject, manifest)
    pbr["metallicFactor"] = _clamp_unit(raw_metal, "metallicFactor", subject, manifest)
    mr_tex = _pack_metallic_roughness(mat_name, rough_binding, metal_binding, images, manifest)
    if mr_tex is not None:
        pbr["metallicRoughnessTexture"] = mr_tex

    mat: dict[str, Any] = {"pbrMetallicRoughness": pbr}
    _apply_normal_and_occlusion(gltf_pbr, mat, images, subject, manifest)
    _apply_emissive(gltf_pbr, mat, images, subject, manifest)
    _record_non_core_gltf_losses(gltf_pbr, subject, manifest)
    _apply_draw_core(material.get("draw") or {}, gltf_pbr, mat, subject, for_vrm=for_vrm, manifest=manifest)
    return mat, rough_binding is not None, metal_binding is not None


def _fit_ramp(ramp: Mapping[str, Any], subject: str, manifest: list[dict[str, Any]]) -> tuple[float, float] | None:
    if ramp.get("rows"):
        _manifest_entry(manifest, "dropped", subject, "kata_toon.ramp.rows unsupported in VRM 1.0 MToon")
    stops = ramp.get("stops")
    if not isinstance(stops, (list, tuple)) or len(stops) < _TWO_STOPS:
        _manifest_entry(manifest, "dropped", subject, "kata_toon.ramp needs at least two stops")
        return None
    if any(isinstance(stop, Mapping) and stop.get("cool") is not None for stop in stops):
        _manifest_entry(manifest, "dropped", subject, "kata_toon.ramp.cool unsupported in VRM 1.0 MToon")
    first, last = stops[0], stops[-1]
    first_at, last_at = float(first["at"]), float(last["at"])
    interp = str(ramp.get("interpolation", "linear"))
    exact = (
        len(stops) == _TWO_STOPS
        and last_at > first_at
        and (last_at - first_at) <= _MAX_SPAN_NL
        and interp == "linear"
        and first.get("color", "shade") == "shade"
        and last.get("color", "base") == "base"
    )
    if not exact:
        _manifest_entry(
            manifest,
            "suspect",
            subject,
            "MToon has one linear shade-to-base transition; the ramp is fitted to its first and last stops",
        )
    toony = min(max(1.0 - (last_at - first_at) / 2.0, 0.0), 1.0 - _EPS)
    return (-(first_at + last_at) / 2.0, toony)


def _set_color_or_texture(
    val: Any,
    mtoon: dict[str, Any],
    keys: tuple[str, str],
    images: _ImageRegistry,
    subject: str,
) -> None:
    factor_key, tex_key = keys
    if isinstance(val, Mapping) and "image" in val:
        mtoon[tex_key] = _make_tex_ref(val, images, "srgb", subject, images.manifest)
        if "factor" in val:
            mtoon[factor_key] = _color3(val["factor"], [1.0, 1.0, 1.0])
    else:
        mtoon[factor_key] = _color3(val, [1.0, 1.0, 1.0])


def _map_mtoon_rim(
    rim: Mapping[str, Any],
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    scalar_map = {
        "lighting_mix": "rimLightingMixFactor",
        "fresnel_power": "parametricRimFresnelPowerFactor",
        "lift": "parametricRimLiftFactor",
    }
    for key, val in rim.items():
        if key == "color":
            _set_color_or_texture(val, mtoon, ("parametricRimColorFactor", "rimMultiplyTexture"), images, subject)
        elif key == "texture" and isinstance(val, Mapping) and "image" in val:
            mtoon["rimMultiplyTexture"] = _make_tex_ref(val, images, "srgb", subject, manifest)
        elif key in scalar_map:
            mtoon[scalar_map[key]] = float(val)
        else:
            _manifest_entry(manifest, "dropped", subject, f"kata_toon.rim.{key} unsupported in VRM 1.0 MToon")


def _outline_mode(mode: str, unit: str, subject: str, manifest: list[dict[str, Any]]) -> str | None:
    if mode == "none":
        return "none"
    if mode in ("world", "worldCoordinates") or (mode == "hull" and unit == "world_mm"):
        return "worldCoordinates"
    if mode in ("screen", "screenCoordinates", "hull"):
        return "screenCoordinates"
    _manifest_entry(manifest, "dropped", subject, f"kata_toon.outline.mode={mode!r} unsupported in MToon")
    return None


def _set_outline_width_tex(val: Mapping[str, Any], mtoon: dict[str, Any], images: _ImageRegistry, subject: str) -> None:
    if val.get("component") not in (None, "g", "y"):
        _manifest_entry(images.manifest, "suspect", subject, "outline width texture reads green channel in MToon")
    mtoon["outlineWidthMultiplyTexture"] = _make_tex_ref(val, images, "linear", subject, images.manifest)


def _map_outline_width(
    val: Any,
    width_scale: float,
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
) -> None:
    if isinstance(val, Mapping) and "image" in val:
        _set_outline_width_tex(val, mtoon, images, subject)
        if "factor" in val:
            mtoon["outlineWidthFactor"] = float(val["factor"]) * width_scale
    elif val is not None:
        mtoon["outlineWidthFactor"] = float(val) * width_scale


def _map_mtoon_outline(
    outline: Mapping[str, Any],
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    unit = str(outline.get("unit", "screen_ratio"))
    width_scale = 1.0 / _MM_PER_M if unit == "world_mm" else 1.0
    if "mode" in outline:
        mapped_mode = _outline_mode(str(outline["mode"]), unit, subject, manifest)
        if mapped_mode is not None:
            mtoon["outlineWidthMode"] = mapped_mode
    for key, val in outline.items():
        if key in ("mode", "unit"):
            continue
        if key == "width":
            _map_outline_width(val, width_scale, mtoon, images, subject)
        elif key in ("width_texture", "texture") and isinstance(val, Mapping) and "image" in val:
            _set_outline_width_tex(val, mtoon, images, subject)
        elif key == "color":
            mtoon["outlineColorFactor"] = _color3(val, [0.0, 0.0, 0.0])
        elif key == "lighting_mix":
            mtoon["outlineLightingMixFactor"] = float(val)
        else:
            _manifest_entry(manifest, "dropped", subject, f"kata_toon.outline.{key} unsupported in VRM 1.0 MToon")


def _map_mtoon_uv_animation(
    uv_anim: Mapping[str, Any],
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    scalar_map = {
        "scroll_x": "uvAnimationScrollXSpeedFactor",
        "scroll_y": "uvAnimationScrollYSpeedFactor",
        "rotation": "uvAnimationRotationSpeedFactor",
    }
    for key, val in uv_anim.items():
        if key in ("mask", "mask_texture") and isinstance(val, Mapping) and "image" in val:
            if val.get("component") not in (None, "b", "z"):
                _manifest_entry(manifest, "suspect", subject, "uv_animation mask texture reads blue channel in MToon")
            mtoon["uvAnimationMaskTexture"] = _make_tex_ref(val, images, "linear", subject, manifest)
        elif key in scalar_map:
            mtoon[scalar_map[key]] = float(val)
        else:
            _manifest_entry(manifest, "dropped", subject, f"kata_toon.uv_animation.{key} unsupported in VRM 1.0 MToon")


def _map_mtoon_shading_shift(
    val: Any,
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    if isinstance(val, Mapping) and "image" in val:
        if val.get("component") not in (None, "r", "x"):
            _manifest_entry(manifest, "suspect", subject, "shading_shift texture reads red channel in MToon")
        ref = _make_tex_ref(val, images, "linear", subject, manifest)
        if "scale" in val and _is_number(val["scale"]):
            ref["scale"] = float(val["scale"])
        mtoon["shadingShiftTexture"] = ref
        if "factor" in val and _is_number(val["factor"]):
            mtoon["shadingShiftFactor"] = float(mtoon.get("shadingShiftFactor", 0.0)) + float(val["factor"])
    else:
        mtoon["shadingShiftFactor"] = float(mtoon.get("shadingShiftFactor", 0.0)) + float(val)


def _apply_mtoon_ramp(
    val: Mapping[str, Any],
    mtoon: dict[str, Any],
    subject: str,
    manifest: list[dict[str, Any]],
) -> None:
    fitted = _fit_ramp(val, subject, manifest)
    if fitted is not None:
        shift, toony = fitted
        mtoon["shadingShiftFactor"] = float(mtoon.get("shadingShiftFactor", 0.0)) + shift
        mtoon.setdefault("shadingToonyFactor", toony)


def _apply_kata_toon_field(
    key: str,
    val: Any,
    mtoon: dict[str, Any],
    images: _ImageRegistry,
    subject: str,
) -> None:
    color_tex_keys = {
        "shade_color": ("shadeColorFactor", "shadeMultiplyTexture"),
        "matcap": ("matcapFactor", "matcapTexture"),
    }
    scalar_keys = {"shading_toony": "shadingToonyFactor", "gi_equalization": "giEqualizationFactor"}
    nested_handlers = {"rim": _map_mtoon_rim, "outline": _map_mtoon_outline, "uv_animation": _map_mtoon_uv_animation}
    if key in color_tex_keys:
        _set_color_or_texture(val, mtoon, color_tex_keys[key], images, subject)
    elif key in scalar_keys:
        mtoon[scalar_keys[key]] = float(val)
    elif key == "shading_shift":
        _map_mtoon_shading_shift(val, mtoon, images, subject, images.manifest)
    elif key in nested_handlers and isinstance(val, Mapping):
        nested_handlers[key](val, mtoon, images, subject, images.manifest)
    elif key == "ramp" and isinstance(val, Mapping):
        _apply_mtoon_ramp(val, mtoon, subject, images.manifest)
    else:
        _manifest_entry(images.manifest, "dropped", subject, f"kata_toon.{key} unsupported in VRM 1.0 MToon")


def _map_kata_toon_to_mtoon(
    mat_name: str,
    kata_toon: Mapping[str, Any],
    draw: Mapping[str, Any],
    images: _ImageRegistry,
) -> dict[str, Any] | None:
    subject = f"material {mat_name}"
    mtoon: dict[str, Any] = {}
    if "depth_write" in draw:
        mtoon["transparentWithZWrite"] = bool(draw["depth_write"])
    if "render_queue" in draw:
        mtoon["renderQueueOffsetNumber"] = int(draw["render_queue"])
    for key, val in kata_toon.items():
        _apply_kata_toon_field(key, val, mtoon, images, subject)
    return mtoon or None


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
) -> tuple[bytes, dict[str, Any]]:
    """Export evaluated Kata values to standard metallic-roughness GLB bytes and a unified loss report."""
    manifest: list[dict[str, Any]] = []
    skeleton = _extract_skeleton(values)
    collected = _collect_parts(values, skeleton, manifest)
    resolved_mapping = _remap_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        collected,
    )
    resolved_drivers = _resolve_optional_data(values, "drivers", drivers, manifest)
    images = _ImageRegistry(values, manifest)
    materials, _ = _collect_materials(values, collected.referenced_materials, images, manifest, for_vrm=False)
    data, native_manifest = native.export_glb(
        collected.parts,
        materials,
        images.rgba8,
        skeleton=None if skeleton is None else packing.from_skeleton(skeleton),
        mapping=resolved_mapping,
        drivers=resolved_drivers,
    )
    manifest.extend(native_manifest)
    return data, _build_report(manifest, collected.skipped)


def export_vrm(
    values: Mapping[str, Value],
    *,
    meta: Mapping[str, Any],
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    profile: str | Path = "vrm1",
) -> tuple[bytes, dict[str, Any]]:
    """Export evaluated Kata values to VRM 1.0 bytes (direct MToon + humanoid validation) and a unified report."""
    manifest: list[dict[str, Any]] = []
    skeleton = _extract_skeleton(values)
    collected = _collect_parts(values, skeleton, manifest)
    resolved_mapping = _remap_mapping(
        _resolve_optional_data(values, "mapping", mapping, manifest),
        collected,
    )
    resolved_drivers = _resolve_optional_data(values, "drivers", drivers, manifest)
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
        profile=profile,
    )
    manifest.extend(native_manifest)
    return data, _build_report(manifest, collected.skipped)


def _select_material_slots(values: Mapping[str, Value]) -> tuple[list[str], list[str]]:
    skipped: list[str] = []
    delivered_mats: set[str] = set()
    skipped_mats: set[str] = set()
    for slot, val in values.items():
        if not isinstance(val, Geometry):
            continue
        mats = _geometry_material_slots(val)
        if val.whole.get("deliver") is False:
            skipped.append(slot)
            skipped_mats |= mats
        else:
            delivered_mats |= mats
    excluded = skipped_mats - delivered_mats
    selected = [
        slot
        for slot, val in values.items()
        if isinstance(val, Data) and slot.startswith(_MATERIAL_PREFIX) and slot not in excluded
    ]
    return selected, skipped


def export_mtlx(
    values: Mapping[str, Value],
    *,
    image_files: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Export structured materials to standard zero-config `open_pbr_surface` `.mtlx` XML documents."""
    manifest: list[dict[str, Any]] = []
    selected, skipped = _select_material_slots(values)
    files = dict(image_files or {})
    documents: dict[str, str] = {}
    for mat_slot in selected:
        structured = _validate_material_data(mat_slot, values[mat_slot])
        name = _material_name(mat_slot)
        subject = f"material {name}"
        documents[name] = materialx.to_mtlx(name, structured, image_files=files)
        for section_name in ("kata_toon", "draw"):
            section = structured[section_name]
            for key in sorted(section):
                _manifest_entry(
                    manifest, "dropped", subject, f"{section_name}.{key} omitted from standard open_pbr_surface .mtlx"
                )
        for key, val in sorted(structured["open_pbr"].items()):
            if isinstance(val, Mapping) and "image" in val:
                img_slot = str(val["image"])
                if img_slot not in files:
                    _manifest_entry(
                        manifest,
                        "defaulted",
                        subject,
                        f"open_pbr.{key}.image {img_slot!r} not in image_files; wrote slot path verbatim",
                    )
    return documents, _build_report(manifest, skipped)


def _clamp_scalar(value: float, low: float | None, high: float | None) -> float:
    out = max(value, low) if low is not None else value
    return min(out, high) if high is not None else out


def _clamp_mtoon_preview(
    name: str,
    mtoon: dict[str, Any],
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    out = dict(mtoon)
    subject = f"material {name}"
    for field, (low, high) in _VRM1_MTOON_RANGES.items():
        if field not in out:
            continue
        asked = out[field]
        clamped: Any
        if isinstance(asked, list):
            clamped = [_clamp_scalar(float(v), low, high) for v in asked]
        elif isinstance(asked, int) and not isinstance(asked, bool):
            clamped = int(_clamp_scalar(float(asked), low, high))
        else:
            clamped = _clamp_scalar(float(asked), low, high)
        if clamped != asked:
            out[field] = clamped
            _manifest_entry(
                manifest, "converted", subject, f"mtoon.{field} {asked} is outside what vrm1 allows; wrote {clamped}"
            )
    return out


def _tex_ref_to_binding(
    ref: Mapping[str, Any],
    *,
    component: str | None = None,
    scale: float | None = None,
) -> dict[str, Any]:
    binding: dict[str, Any] = {"image": f"{_IMAGE_PREFIX}{ref['image']}"}
    if "texCoord" in ref:
        binding["texcoord"] = int(ref["texCoord"])
    if component is not None:
        binding["component"] = component
    if scale is not None:
        binding["scale"] = float(scale)
    return binding


def _pbr_emissive_preview(mat: Mapping[str, Any], open_pbr: dict[str, Any]) -> None:
    if "emissiveTexture" in mat:
        open_pbr["emission_color"] = _tex_ref_to_binding(mat["emissiveTexture"])
        open_pbr["emission_luminance"] = 1.0
    elif "emissiveFactor" in mat:
        em = [float(c) for c in mat["emissiveFactor"]]
        peak = max(em)
        if peak > _EPS:
            open_pbr["emission_color"] = [c / peak for c in em]
            open_pbr["emission_luminance"] = peak


def _pbr_mr_preview(
    pbr: Mapping[str, Any],
    open_pbr: dict[str, Any],
    *,
    has_rough_tex: bool,
    has_metal_tex: bool,
) -> None:
    mr = pbr.get("metallicRoughnessTexture")
    if mr is not None and has_rough_tex:
        open_pbr["specular_roughness"] = _tex_ref_to_binding(mr, component="g")
    elif "roughnessFactor" in pbr:
        open_pbr["specular_roughness"] = float(pbr["roughnessFactor"])
    if mr is not None and has_metal_tex:
        open_pbr["base_metalness"] = _tex_ref_to_binding(mr, component="b")
    elif "metallicFactor" in pbr:
        open_pbr["base_metalness"] = float(pbr["metallicFactor"])


def _pbr_to_open_pbr_preview(
    mat: Mapping[str, Any],
    *,
    has_rough_tex: bool,
    has_metal_tex: bool,
) -> dict[str, Any]:
    pbr = mat.get("pbrMetallicRoughness") or {}
    base_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
    open_pbr: dict[str, Any] = {
        "base_color": (
            _tex_ref_to_binding(pbr["baseColorTexture"])
            if "baseColorTexture" in pbr
            else [float(base_factor[0]), float(base_factor[1]), float(base_factor[2])]
        )
    }
    if float(base_factor[3]) < 1.0 - _EPS:
        open_pbr["geometry_opacity"] = float(base_factor[3])
    _pbr_mr_preview(pbr, open_pbr, has_rough_tex=has_rough_tex, has_metal_tex=has_metal_tex)
    if "normalTexture" in mat:
        nrm = mat["normalTexture"]
        open_pbr["geometry_normal"] = _tex_ref_to_binding(nrm, scale=nrm.get("scale"))
    _pbr_emissive_preview(mat, open_pbr)
    return open_pbr


def _outline_preview(mtoon: Mapping[str, Any]) -> dict[str, Any] | None:
    if "outlineWidthMode" not in mtoon and "outlineWidthFactor" not in mtoon:
        return None
    mode = mtoon.get("outlineWidthMode", "none")
    if mode == "worldCoordinates":
        outline: dict[str, Any] = {"mode": "hull", "unit": "world_mm"}
        if "outlineWidthFactor" in mtoon:
            outline["width"] = float(mtoon["outlineWidthFactor"]) * _MM_PER_M
        return outline
    if mode == "screenCoordinates":
        outline = {"mode": "hull", "unit": "screen_ratio"}
        if "outlineWidthFactor" in mtoon:
            outline["width"] = float(mtoon["outlineWidthFactor"])
        return outline
    return {"mode": "none"}


def _rim_preview(mtoon: Mapping[str, Any]) -> dict[str, Any] | None:
    rim: dict[str, Any] = {}
    if "rimMultiplyTexture" in mtoon:
        rim["color"] = _tex_ref_to_binding(mtoon["rimMultiplyTexture"])
    elif "parametricRimColorFactor" in mtoon:
        rim["color"] = [float(c) for c in mtoon["parametricRimColorFactor"]]
    for mtoon_key, kata_key in (
        ("rimLightingMixFactor", "lighting_mix"),
        ("parametricRimFresnelPowerFactor", "fresnel_power"),
        ("parametricRimLiftFactor", "lift"),
    ):
        if mtoon_key in mtoon:
            rim[kata_key] = float(mtoon[mtoon_key])
    return rim or None


def _uv_anim_preview(mtoon: Mapping[str, Any]) -> dict[str, Any] | None:
    uv_anim: dict[str, Any] = {}
    if "uvAnimationMaskTexture" in mtoon:
        uv_anim["mask"] = _tex_ref_to_binding(mtoon["uvAnimationMaskTexture"])
    for mtoon_key, kata_key in (
        ("uvAnimationScrollXSpeedFactor", "scroll_x"),
        ("uvAnimationScrollYSpeedFactor", "scroll_y"),
        ("uvAnimationRotationSpeedFactor", "rotation"),
    ):
        if mtoon_key in mtoon:
            uv_anim[kata_key] = float(mtoon[mtoon_key])
    return uv_anim or None


def _preview_color_or_tex(mtoon: Mapping[str, Any], tex_key: str, factor_key: str) -> Any:
    if tex_key in mtoon:
        return _tex_ref_to_binding(mtoon[tex_key])
    if factor_key in mtoon:
        return [float(c) for c in mtoon[factor_key]]
    return None


def _mtoon_to_kata_toon_preview(mtoon: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    draw_extra: dict[str, Any] = {}
    if "transparentWithZWrite" in mtoon:
        draw_extra["depth_write"] = bool(mtoon["transparentWithZWrite"])
    if "renderQueueOffsetNumber" in mtoon:
        draw_extra["render_queue"] = int(mtoon["renderQueueOffsetNumber"])
    scalar_pairs = (
        ("shadingShiftFactor", "shading_shift"),
        ("shadingToonyFactor", "shading_toony"),
        ("giEqualizationFactor", "gi_equalization"),
    )
    toon: dict[str, Any] = {kata_k: float(mtoon[mtoon_k]) for mtoon_k, kata_k in scalar_pairs if mtoon_k in mtoon}
    optional_fields = (
        ("shade_color", _preview_color_or_tex(mtoon, "shadeMultiplyTexture", "shadeColorFactor")),
        ("matcap", _preview_color_or_tex(mtoon, "matcapTexture", "matcapFactor")),
        ("outline", _outline_preview(mtoon)),
        ("rim", _rim_preview(mtoon)),
        ("uv_animation", _uv_anim_preview(mtoon)),
    )
    toon |= {key: val for key, val in optional_fields if val is not None}
    return toon, draw_extra


def _draw_from_gltf_mat(mat: Mapping[str, Any]) -> dict[str, Any]:
    draw: dict[str, Any] = {}
    if "alphaMode" in mat:
        draw["alpha_mode"] = str(mat["alphaMode"]).lower()
    if "alphaCutoff" in mat:
        draw["alpha_cutoff"] = float(mat["alphaCutoff"])
    if "doubleSided" in mat:
        draw["double_sided"] = bool(mat["doubleSided"])
    return draw


def map_for_export(
    values: Mapping[str, Value],
    format: Literal["gltf", "vrm1"],  # noqa: A002
) -> tuple[dict[str, Value], dict[str, Any]]:
    """Pure value transform translating `material/*` and `image/*` to target format approximations for preview.

    The returned dict can be passed directly to `kata.render(mapped, camera)` without `view` importing `io`.
    """
    if format not in ("gltf", "vrm1"):
        message = f"map_for_export format must be 'gltf' or 'vrm1', got {format!r}"
        raise ValueError(message)
    for_vrm = format == "vrm1"
    manifest: list[dict[str, Any]] = []
    selected_mats, skipped = _select_material_slots(values)
    skipped_set = set(skipped)
    mapped: dict[str, Value] = {
        slot: val
        for slot, val in values.items()
        if slot not in skipped_set and not (isinstance(val, Data) and slot.startswith(_MATERIAL_PREFIX))
    }
    images = _ImageRegistry(values, manifest)
    for mat_slot in selected_mats:
        structured = _validate_material_data(mat_slot, values[mat_slot])
        name = _material_name(mat_slot)
        gltf_mat, has_rough_tex, has_metal_tex = _translate_pbr_material(
            name, structured, images, manifest, for_vrm=for_vrm
        )
        open_pbr = _pbr_to_open_pbr_preview(gltf_mat, has_rough_tex=has_rough_tex, has_metal_tex=has_metal_tex)
        draw = _draw_from_gltf_mat(gltf_mat)
        kata_toon: dict[str, Any] = {}
        if for_vrm:
            raw_mtoon = _map_kata_toon_to_mtoon(name, structured["kata_toon"], structured["draw"], images)
            if raw_mtoon is not None:
                clamped = _clamp_mtoon_preview(name, raw_mtoon, manifest)
                kata_toon, draw_extra = _mtoon_to_kata_toon_preview(clamped)
                draw |= draw_extra
        mapped[mat_slot] = Data({"open_pbr": open_pbr, "kata_toon": kata_toon, "draw": draw})
    for key, pixels in images.rgba8.items():
        mapped[f"{_IMAGE_PREFIX}{key}"] = Image(pixels, images.spaces[key])
    return mapped, _build_report(manifest, skipped)
