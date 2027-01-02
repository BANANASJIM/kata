from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry
from kata.io.export.common import (
    _TRI_CORNERS,
    _canonical_material_slot,
    _manifest_entry,
    _material_name,
    _normalize_path,
    _sanitize_segment,
    _thaw,
    _try_normalize_path,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.core.value import Skeleton, Value


_SKIN_NDIM = 2
_NUMBER = re.compile(r"\.\d+$")


def _remap_skin_joints(geometry: Geometry, skeleton: Skeleton | None, slot: str) -> Geometry:
    if "skin_joint" not in geometry.point or skeleton is None:
        return geometry
    raw_joints = np.asarray(geometry.point["skin_joint"], dtype=np.uint16)
    raw_weights = np.asarray(geometry.point.get("skin_weight", np.ones_like(raw_joints, dtype=np.float32)))
    joints = raw_joints[:, np.newaxis] if raw_joints.ndim == 1 else raw_joints
    weights = raw_weights[:, np.newaxis] if raw_weights.ndim == 1 else raw_weights
    if joints.ndim != _SKIN_NDIM or joints.shape != weights.shape:
        message = (
            f"geometry {slot!r} skin_joint shape {raw_joints.shape} "
            f"does not match skin_weight shape {raw_weights.shape}"
        )
        raise ValueError(message)
    geo_joints = geometry.whole.get("joints")
    if geo_joints is None or tuple(geo_joints) == skeleton.names:
        cleaned = np.where(weights > 0, joints, np.uint16(0)).astype(np.uint16)
        if raw_joints.ndim == 1:
            cleaned = cleaned[:, 0]
        return geometry if np.array_equal(cleaned, raw_joints) else geometry.replace(point={"skin_joint": cleaned})
    remapped = packing.remap_skin_joints(joints, weights, tuple(geo_joints), skeleton.names, f"geometry {slot!r}")
    if raw_joints.ndim == 1:
        remapped = remapped[:, 0]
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
    for columns in (sub_face, sub_point, sub_edge):
        for name in list(columns):
            if name.startswith("region/") and not columns[name].any():
                del columns[name]
    sub_whole = {key: val for key, val in geometry.whole.items() if key != "materials"}
    return Geometry(point=sub_point, corner=sub_corner, face=sub_face, edge=sub_edge, whole=sub_whole)


def _pack_part(geometry: Geometry, mat_name: str | None) -> dict[str, Any]:
    clean = geometry.replace(face={"material": None}) if "material" in geometry.face else geometry
    mesh = packing.from_geometry(clean)
    mesh["morphs"] = {name: deltas for name, deltas in mesh["morphs"].items() if np.any(deltas)}
    if (
        len(mesh["indices"]) > 0
        and "point" in mesh["attributes"]
        and mesh["attributes"]["point"].get("level") == "edge"
    ):
        mesh["attributes"].pop("point")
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
        self.referenced_materials: set[str] = set()
        self.taken_paths: set[str] = set()
        self.slot_to_targets: dict[str, list[str]] = {}
        self.path_to_targets: dict[str, list[str]] = {}
        self.still_morphs: dict[str, set[str]] = {}

    def slots(self) -> dict[str, str]:
        """Each exported part name with the slot it comes from."""
        return {target: slot for slot, targets in self.slot_to_targets.items() for target in targets}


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


def _named_parts(parts: Mapping[str, Geometry], collected: _CollectedParts) -> list[tuple[str, str, Geometry]]:
    seen_paths: dict[str, str] = {}
    named: list[tuple[str, str, Geometry]] = []
    for slot, val in parts.items():
        path = _normalize_path(slot)
        if path in seen_paths:
            message = f"geometry slots {seen_paths[path]!r} and {slot!r} collide at SemanticPath {path!r}"
            raise ValueError(message)
        seen_paths[path] = slot
        collected.taken_paths.add(path)
        named.append((slot, path, val))
    return named


def _rows_as_one(names: Iterable[str]) -> list[str]:
    """Names with the points of a curve, `eye.L.upper.00` to `.96`, told as `eye.L.upper.* (97)`."""
    rows = Counter(_NUMBER.sub(".*", str(name)) for name in names)
    return sorted(f"{name} ({count})" if name.endswith(".*") else name for name, count in rows.items())


def _collect_parts(
    parts: Mapping[str, Geometry],
    skeleton: Skeleton | None,
    manifest: list[dict[str, Any]],
) -> _CollectedParts:
    collected = _CollectedParts()
    for slot, path, val in _named_parts(parts, collected):
        marks = val.whole.get("landmarks")
        if isinstance(marks, Mapping) and marks:
            _manifest_entry(
                manifest,
                "dropped",
                f"part {path}",
                f"landmarks: {', '.join(_rows_as_one(marks))}",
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
        morphs = {key.removeprefix(packing.MORPH) for key in geo.point if key.startswith(packing.MORPH)}
        for target in targets:
            collected.still_morphs[target] = morphs - collected.parts[target]["morphs"].keys()
        still = set.intersection(*(collected.still_morphs[target] for target in targets))
        if still:
            _manifest_entry(
                manifest, "dropped", f"part {path}", f"morphs that move no point: {', '.join(sorted(still))}"
            )
        collected.slot_to_targets[slot] = targets
        collected.path_to_targets[path] = targets
    return collected


def _report_pose_drivers(values: Mapping[str, Value], manifest: list[dict[str, Any]], why: str) -> None:
    """Name the pose drivers outside the slot `drivers`, which no file takes, and what no longer moves by itself."""
    for slot, held in values.items():
        if slot == "drivers" or not isinstance(held, Data) or not isinstance(held.value, Mapping):
            continue
        if held.value.get("kind") == "pose_driver" and not held.value.get("constraints"):
            still = ", ".join([*held.value.get("morphs", ()), *held.value.get("driven_joints", ())])
            _manifest_entry(manifest, "dropped", f"driver {slot}", f"{why}; {still} do not move by themselves")


def _resolve_optional_data(
    values: Mapping[str, Value],
    key: str,
    explicit: Data | Mapping[str, Any] | None,
    manifest: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if explicit is not None:
        if isinstance(explicit, Data):
            if not isinstance(explicit.value, Mapping):
                message = f"{key} Data must wrap a mapping, got {type(explicit.value).__name__}"
                raise TypeError(message)
            return dict(explicit.to_plain())
        return dict(_thaw(explicit))
    held = values.get(key)
    if not isinstance(held, Data) or held.value is None:
        return None
    if not isinstance(held.value, Mapping):
        message = f"values[{key!r}] must hold a mapping, got {type(held.value).__name__}"
        raise TypeError(message)
    _manifest_entry(manifest, "defaulted", key, f"defaulted from values[{key!r}]")
    return dict(_thaw(held.value))


def _report_first_person_loss(values: Mapping[str, Value], manifest: list[dict[str, Any]]) -> None:
    modes = values.get("first_person")
    if isinstance(modes, Data) and modes.value:
        _manifest_entry(manifest, "dropped", "first_person", "mesh visibility annotations require VRM 1.0")


def _remap_bind(bind: Any, collected: _CollectedParts) -> list[Any]:
    if not isinstance(bind, Mapping) or not isinstance(bind.get("part"), str):
        return [bind]
    part_ref = bind["part"]
    targets = collected.slot_to_targets.get(part_ref)
    if targets is None:
        norm = _try_normalize_path(part_ref)
        targets = collected.path_to_targets.get(norm, [norm]) if norm is not None else [part_ref]
    morph = bind.get("morph")
    return [{**bind, "part": t} for t in targets if morph not in collected.still_morphs.get(t, ())]


def _remap_material_binds(rows: Any) -> Any:
    if not isinstance(rows, (list, tuple)):
        return rows
    out = []
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("material"), str):
            out.append({**row, "material": _material_name(row["material"])})
        else:
            out.append(row)
    return out


def _remap_morph_list(
    name: str,
    binds: list[Any] | tuple[Any, ...],
    collected: _CollectedParts,
    manifest: list[dict[str, Any]],
) -> list[Any]:
    out: list[Any] = []
    for bind in binds:
        moving = _remap_bind(bind, collected)
        out += moving
        if not moving:
            note = f"morph {bind['morph']} moves no point of part {bind['part']}; omitted the bind"
            _manifest_entry(manifest, "dropped", f"expression {name}", note)
    return out


def _remap_mapping(
    mapping: dict[str, Any] | None,
    collected: _CollectedParts,
    manifest: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if mapping is None:
        return None
    expressions = mapping.get("expressions")
    if not isinstance(expressions, Mapping):
        return mapping
    remapped_exprs: dict[str, Any] = {}
    for name, binds in expressions.items():
        if isinstance(binds, (list, tuple)):
            remapped_exprs[name] = _remap_morph_list(name, binds, collected, manifest)
        elif isinstance(binds, Mapping):
            entry = dict(binds)
            for key in ("morphs", "morphTargetBinds"):
                if isinstance(entry.get(key), (list, tuple)):
                    entry[key] = _remap_morph_list(name, entry[key], collected, manifest)
            for key in ("material_colors", "materialColorBinds", "texture_transforms", "textureTransformBinds"):
                if key in entry:
                    entry[key] = _remap_material_binds(entry[key])
            remapped_exprs[name] = entry
        else:
            remapped_exprs[name] = binds
    return {**mapping, "expressions": remapped_exprs}
