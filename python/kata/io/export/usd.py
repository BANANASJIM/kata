from __future__ import annotations

import struct
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import packing
from kata.core.value import Data, Geometry, Image
from kata.io.export.common import (
    _IMAGE_2D_NDIM,
    _IMAGE_3D_NDIM,
    _IMAGE_PREFIX,
    _MATERIAL_PREFIX,
    _MAX_U16,
    _PART_PREFIX,
    _RGB_CHANNELS,
    _build_report,
    _canonical_material_slot,
    _is_number,
    _manifest_entry,
    _material_name,
    _thaw,
    _warn_srgb_data_binding,
)
from kata.io.export.geometry import _extract_skeleton, _geometry_material_slots, _remap_skin_joints
from kata.io.export.pbr import _validate_material_data
from kata.io.export.textures import _lookup_image, _tex_coord
from kata.kernels import materialx, usd

if TYPE_CHECKING:
    from collections.abc import Iterator

    from kata.core.value import Skeleton, Value
    from kata.kernels.usd import UsdFormat

_FORMAT_BY_EXT: dict[str, UsdFormat] = {"usd": "usd", "usda": "usda", "usdc": "usdc", "usdz": "usdz"}
_ALPHA_MODES = frozenset({"opaque", "mask", "blend"})
_BLEND_MODES = frozenset({"alpha", "multiply", "add", "premultiplied"})
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_COLOR_TYPE = {1: 0, 2: 4, 3: 2, 4: 6}
_PNG_BIT_DEPTH_8 = 8
_PNG_BIT_DEPTH_16 = 16
_PNG_CRC_MASK = 0xFFFFFFFF
_PNG_ZLIB_LEVEL = 6
_WEIGHT_NORM_TOL = 1e-4
_HANDLED_POINT_COLS = frozenset(
    {
        "id",
        "position",
        "rest",
        "skin_joint",
        "skin_weight",
        "outline_normal",
        "outline_width",
        "outline_z",
        "corner_sharpness",
        "color",
    }
)
_HANDLED_CORNER_COLS = frozenset({"point", "normal", "shading_normal", "uv", "tangent", "flow", "color"})
_HANDLED_FACE_COLS = frozenset({"id", "size", "material"})
_HANDLED_EDGE_COLS = frozenset({"point", "crease", "seam"})
_CURVE_EXTRA_POINT_COLS = frozenset({"guide_index", "guide_weight"})


@dataclass(frozen=True, slots=True)
class _UsdExportContext:
    skeleton: Skeleton | None
    materials: Mapping[str, Mapping[str, Any]]
    manifest: list[dict[str, Any]]


def _resolve_format(path: str | Path | None, fmt: UsdFormat | None) -> tuple[Path | None, UsdFormat]:
    out_path = Path(path) if path is not None else None
    ext = out_path.suffix.lower().lstrip(".") if out_path is not None else ""
    if fmt is not None:
        if fmt not in _FORMAT_BY_EXT:
            message = f"unsupported USD format {fmt!r}; expected one of {sorted(_FORMAT_BY_EXT)}"
            raise ValueError(message)
        if out_path is not None and ext != fmt:
            message = f"USD format {fmt!r} disagrees with path suffix {out_path.suffix!r}"
            raise ValueError(message)
        return out_path, fmt
    if out_path is not None:
        if ext not in _FORMAT_BY_EXT:
            message = (
                f"cannot infer USD format from path suffix {out_path.suffix!r}; "
                f"expected one of {sorted(_FORMAT_BY_EXT)}"
            )
            raise ValueError(message)
        return out_path, _FORMAT_BY_EXT[ext]
    return None, "usdz"


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    body = chunk_type + payload
    crc = zlib.crc32(body) & _PNG_CRC_MASK
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", crc)


def _encode_png(image: Image, slot: str, manifest: list[dict[str, Any]]) -> bytes:
    arr = np.asarray(image.pixels)
    if arr.ndim == _IMAGE_2D_NDIM:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != _IMAGE_3D_NDIM or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] not in _PNG_COLOR_TYPE:
        message = f"image {slot!r} must have shape (H, W) or (H, W, 1|2|3|4); got {image.pixels.shape}"
        raise ValueError(message)

    if arr.dtype == np.uint8:
        bit_depth = _PNG_BIT_DEPTH_8
        raw = np.ascontiguousarray(arr, dtype=np.uint8)
    elif arr.dtype == np.uint16:
        bit_depth = _PNG_BIT_DEPTH_16
        raw = np.ascontiguousarray(arr, dtype=">u2")
    elif np.issubdtype(arr.dtype, np.floating):
        if not bool(np.isfinite(arr).all()):
            message = f"image {slot!r} contains non-finite pixel values"
            raise ValueError(message)
        clamped = bool((arr < 0.0).any() or (arr > 1.0).any())
        suffix = " (clamped to [0, 1])" if clamped else ""
        _manifest_entry(manifest, "converted", f"image {slot}", f"quantized {arr.dtype} to 16-bit PNG{suffix}")
        bit_depth = _PNG_BIT_DEPTH_16
        raw = np.rint(np.clip(arr.astype(np.float64), 0.0, 1.0) * _MAX_U16).astype(">u2")
    else:
        message = f"image {slot!r} has unsupported dtype {arr.dtype}; expected uint8, uint16, or float"
        raise ValueError(message)

    height, width, channels = arr.shape
    row_bytes = np.ascontiguousarray(raw).reshape(height, -1).view(np.uint8)
    scanlines = np.concatenate([np.zeros((height, 1), dtype=np.uint8), row_bytes], axis=1)
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, _PNG_COLOR_TYPE[channels], 0, 0, 0)
    idat = zlib.compress(scanlines.tobytes(), level=_PNG_ZLIB_LEVEL)
    return _PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _iter_image_bindings(node: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(node, Mapping):
        if isinstance(node.get("image"), str) and node["image"]:
            yield node
            return
        for key in sorted(node):
            yield from _iter_image_bindings(node[key])
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_image_bindings(item)


def _validate_draw_section(draw: Mapping[str, Any], subject: str) -> None:
    alpha_mode = draw.get("alpha_mode")
    if alpha_mode is not None and alpha_mode not in _ALPHA_MODES:
        message = f"{subject}: invalid draw.alpha_mode {alpha_mode!r}; expected one of {sorted(_ALPHA_MODES)}"
        raise ValueError(message)
    blend_mode = draw.get("blend_mode")
    if blend_mode is not None and blend_mode not in _BLEND_MODES:
        message = f"{subject}: invalid draw.blend_mode {blend_mode!r}; expected one of {sorted(_BLEND_MODES)}"
        raise ValueError(message)


def _collect_materials(
    values: Mapping[str, Value],
    referenced: set[str],
    excluded: set[str],
    manifest: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    known_slots = {k for k, v in values.items() if isinstance(v, Data) and k.startswith(_MATERIAL_PREFIX)}
    missing = sorted(referenced - set(values))
    if missing:
        message = f"geometry references missing material slot {missing[0]!r}; available: {sorted(known_slots)}"
        raise ValueError(message)

    selected = sorted(referenced | (known_slots - excluded))
    schema = materialx.open_pbr_schema()
    materials: dict[str, dict[str, Any]] = {}
    image_slots: set[str] = set()
    for mat_slot in selected:
        structured = _thaw(_validate_material_data(mat_slot, values[mat_slot]))
        name = _material_name(mat_slot)
        subject = f"material {name}"
        errors = materialx.validate_open_pbr(structured["open_pbr"])
        if errors:
            message = f"{subject}: {'; '.join(errors)}"
            raise ValueError(message)
        _validate_draw_section(structured["draw"], subject)

        for key, val in sorted(structured["open_pbr"].items()):
            if isinstance(val, Mapping) and "image" in val:
                img_slot = str(val["image"])
                image_slots.add(img_slot)
                held_img = values.get(img_slot)
                if (
                    schema[key]["type"] not in ("color3", "color4")
                    and isinstance(held_img, Image)
                    and held_img.colorspace == "srgb"
                ):
                    _warn_srgb_data_binding(
                        manifest,
                        subject,
                        f"open_pbr.{key}",
                        img_slot,
                        component=val.get("component"),
                    )
                for field in sorted(set(val.get("sampler", {})) - set(materialx.SAMPLER_INPUTS)):
                    _manifest_entry(
                        manifest,
                        "dropped",
                        subject,
                        f"open_pbr.{key}.sampler.{field} omitted from USD MaterialX",
                    )
        for binding in _iter_image_bindings(structured["kata_toon"]):
            _tex_coord(binding, subject)
            image_slots.add(str(binding["image"]))
        if isinstance(structured["open_pbr"].get("emission_luminance"), Mapping):
            _manifest_entry(
                manifest,
                "suspect",
                subject,
                "open_pbr.emission_luminance texture approximated in UsdPreviewSurface fallback "
                "(preserved losslessly in mtlx:surface)",
            )
        materials[name] = structured
    return materials, image_slots


def _prepare_textures(
    values: Mapping[str, Value],
    image_slots: set[str],
    image_files: Mapping[str, str],
    manifest: list[dict[str, Any]],
    *,
    unwritten_fmt: UsdFormat | None,
) -> tuple[dict[str, bytes], dict[str, str], dict[str, str]]:
    to_encode = sorted(slot for slot in image_slots if slot not in image_files)
    encoded_names = usd.ScopeNamer(fallback="texture").assign_keyed(
        (slot, slot.removeprefix(_IMAGE_PREFIX)) for slot in to_encode
    )
    textures: dict[str, bytes] = {}
    texture_assets: dict[str, str] = {}
    texture_spaces: dict[str, str] = {}

    for slot in sorted(image_slots):
        if slot in image_files:
            texture_assets[slot] = image_files[slot]
            held = values.get(slot)
            texture_spaces[slot] = held.colorspace if isinstance(held, Image) else "srgb"
            continue
        image = _lookup_image(values, slot)
        rel_path = f"textures/{encoded_names[slot]}.png"
        textures[rel_path] = _encode_png(image, slot, manifest)
        texture_assets[slot] = f"./{rel_path}"
        texture_spaces[slot] = image.colorspace
        if unwritten_fmt is not None:
            _manifest_entry(
                manifest,
                "dropped",
                f"image {slot}",
                f"texture {rel_path!r} not written because path is None for {unwritten_fmt} export",
            )
    return textures, texture_assets, texture_spaces


def _collect_uv_sets(corner: Mapping[str, Any]) -> tuple[dict[str, Any], set[str]]:
    uvs: dict[str, Any] = {}
    handled: set[str] = set()
    if "uv" in corner:
        uvs["st"] = corner["uv"]
        handled.add("uv")
    for col in sorted(corner):
        if col.startswith("uv") and len(col) > len("uv") and col[2:].isdigit():
            uvs[f"st{col[2:]}"] = corner[col]
            handled.add(col)
    return uvs, handled


def _is_faceless_curve_geometry(geo: Geometry) -> bool:
    return len(geo.face.get("size", ())) == 0 and "point" in geo.edge and len(geo.edge["point"]) > 0


def _build_edge_adjacency(
    edges: Any,
    n_points: int,
) -> tuple[list[list[tuple[int, int]]], Any]:
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_points)]
    in_deg = np.zeros(n_points, dtype=np.int64)
    for e_idx, (u_raw, v_raw) in enumerate(edges):
        u, v = int(u_raw), int(v_raw)
        if not (0 <= u < n_points and 0 <= v < n_points):
            message = f"edge {e_idx} references out-of-range vertex ({u}, {v}) for {n_points} points"
            raise ValueError(message)
        adj[u].append((e_idx, v))
        in_deg[v] += 1
    return adj, in_deg


def _trace_polyline_component(
    start: tuple[int, int, int],
    adj: list[list[tuple[int, int]]],
    visited: Any,
    out: tuple[list[int], list[int], list[int]],
) -> None:
    counts, vert_order, edge_order = out
    pending: list[tuple[int, int, int]] = [start]
    while pending:
        u, e_idx, v = pending.pop(0)
        if visited[e_idx]:
            continue
        visited[e_idx] = True
        chain_verts = [u, v]
        edge_order.append(e_idx)
        cur = v
        while True:
            next_edges = [(ne, nv) for ne, nv in adj[cur] if not visited[ne]]
            if not next_edges:
                break
            primary_e, primary_v = next_edges[0]
            pending.extend((cur, be, bv) for be, bv in next_edges[1:])
            visited[primary_e] = True
            chain_verts.append(primary_v)
            edge_order.append(primary_e)
            cur = primary_v
        counts.append(len(chain_verts))
        vert_order.extend(chain_verts)


def _extract_polylines(edge_points: Any, n_points: int) -> tuple[Any, Any, Any]:
    """Decompose directed edges `(u, v)` into ordered polylines, visiting every edge exactly once."""
    edges = np.asarray(edge_points, dtype=np.int64).reshape(-1, 2)
    adj, in_deg = _build_edge_adjacency(edges, n_points)
    visited = np.zeros(len(edges), dtype=bool)
    counts: list[int] = []
    vert_order: list[int] = []
    edge_order: list[int] = []
    out = (counts, vert_order, edge_order)

    for u in range(n_points):
        if in_deg[u] == 0:
            for e_idx, v in adj[u]:
                if not visited[e_idx]:
                    _trace_polyline_component((u, e_idx, v), adj, visited, out)
    for e_idx in range(len(edges)):
        if not visited[e_idx]:
            _trace_polyline_component((int(edges[e_idx, 0]), e_idx, int(edges[e_idx, 1])), adj, visited, out)

    return (
        np.asarray(counts, dtype=np.int32),
        np.asarray(vert_order, dtype=np.intp),
        np.asarray(edge_order, dtype=np.intp),
    )


_CURVE_FLOAT_MAX_WIDTH = 4
_CURVE_ATTR_2D_NDIM = 2


def _is_supported_curve_attr(arr: np.ndarray[Any, Any]) -> bool:
    if arr.dtype.kind in ("U", "S", "O", "b") or np.issubdtype(arr.dtype, np.integer):
        return arr.ndim == 1
    if np.issubdtype(arr.dtype, np.floating):
        return arr.ndim == 1 or (arr.ndim == _CURVE_ATTR_2D_NDIM and 1 <= arr.shape[1] <= _CURVE_FLOAT_MAX_WIDTH)
    return False


def _record_dropped_geometry_data(
    geo: Geometry,
    raw_name: str,
    handled_uvs: set[str],
    manifest: list[dict[str, Any]],
    *,
    is_curves: bool = False,
) -> None:
    subject = f"part {raw_name}"
    marks = geo.whole.get("landmarks")
    if isinstance(marks, Mapping) and marks:
        _manifest_entry(manifest, "dropped", subject, f"landmarks: {', '.join(sorted(str(k) for k in marks))}")
    if geo.whole.get("soft"):
        _manifest_entry(manifest, "dropped", subject, "whole.soft simulation metadata omitted from USD")

    point_known = _HANDLED_POINT_COLS | _CURVE_EXTRA_POINT_COLS if is_curves else _HANDLED_POINT_COLS
    point_prefixes = ("morph/", "curve_") if is_curves else ("morph/",)
    edge_prefixes = ("region/", "curve_") if is_curves else ()
    tables = (
        ("point", geo.point, point_known, point_prefixes),
        ("corner", geo.corner, _HANDLED_CORNER_COLS | handled_uvs, ()),
        ("face", geo.face, _HANDLED_FACE_COLS, ("region/",)),
        ("edge", geo.edge, _HANDLED_EDGE_COLS, edge_prefixes),
    )
    for elem, columns, known, prefixes in tables:
        for col in sorted(columns):
            if col not in known and not any(col.startswith(p) for p in prefixes):
                _manifest_entry(manifest, "dropped", subject, f"{elem}.{col} omitted from USD")


def _material_fallbacks(
    mat_names: list[str],
    materials: Mapping[str, Mapping[str, Any]],
) -> tuple[bool | None, list[float] | None, float | None]:
    double_sided_vals = [
        bool(materials[name]["draw"]["double_sided"])
        for name in mat_names
        if name in materials and "double_sided" in materials[name]["draw"]
    ]
    double_sided: bool | None = any(double_sided_vals) if double_sided_vals else None

    fallback_color: list[float] | None = None
    fallback_opacity: float | None = None
    primary = next((materials[name] for name in mat_names if name in materials), None)
    if primary is not None:
        open_pbr = primary["open_pbr"]
        base_color = open_pbr.get("base_color")
        if isinstance(base_color, (list, tuple)) and len(base_color) >= _RGB_CHANNELS:
            fallback_color = [float(base_color[0]), float(base_color[1]), float(base_color[2])]
        opacity = open_pbr.get("geometry_opacity")
        if _is_number(opacity):
            fallback_opacity = float(opacity)
    return double_sided, fallback_color, fallback_opacity


def _validate_and_normalize_skin(
    ctx: _UsdExportContext,
    slot: str,
    subject: str,
    joints: Any,
    weights: Any,
) -> tuple[Any, Any]:
    if not bool(np.isfinite(weights).all()):
        message = f"geometry {slot!r} has non-finite skin_weight values"
        raise ValueError(message)
    if bool((weights < 0.0).any()):
        message = f"geometry {slot!r} has negative skin_weight values"
        raise ValueError(message)

    count = len(ctx.skeleton.names) if ctx.skeleton is not None else 0
    weighted = weights > 0.0
    invalid = ((joints < 0) | (joints >= count)) & weighted
    if bool(invalid.any()):
        bad = np.unique(joints[invalid]).tolist()
        message = f"geometry {slot!r} has weighted skin_joint indices {bad} out of range for {count} joints"
        raise ValueError(message)

    clean_joints = np.where(weighted, joints, 0).astype(np.int32)
    sums = weights.sum(axis=1, dtype=np.float64)
    nonzero = sums > 0.0
    if bool(nonzero.any()) and bool(np.any(np.abs(sums[nonzero] - 1.0) > _WEIGHT_NORM_TOL)):
        weights = weights.copy()
        weights[nonzero] = (weights[nonzero].astype(np.float64) / sums[nonzero, np.newaxis]).astype(np.float32)
        _manifest_entry(ctx.manifest, "converted", subject, "normalized skin_weight rows to sum to 1.0")
    if bool((~nonzero).any()):
        zero_count = int((~nonzero).sum())
        _manifest_entry(ctx.manifest, "suspect", subject, f"{zero_count} vertices have zero total skin_weight")
    return clean_joints, weights


def _prepare_skin(
    ctx: _UsdExportContext,
    slot: str,
    raw_name: str,
    geo: Geometry,
) -> tuple[Any | None, Any | None]:
    has_joints = "skin_joint" in geo.point
    has_weights = "skin_weight" in geo.point
    if not has_joints and not has_weights:
        return None, None
    subject = f"part {raw_name}"
    if has_joints != has_weights:
        present, missing = ("skin_joint", "skin_weight") if has_joints else ("skin_weight", "skin_joint")
        _manifest_entry(ctx.manifest, "dropped", subject, f"{present} omitted because matching {missing} is absent")
        return None, None
    if ctx.skeleton is None:
        _manifest_entry(
            ctx.manifest,
            "dropped",
            subject,
            "skin_joint/skin_weight omitted because no Skeleton slot is present",
        )
        return None, None

    remapped = _remap_skin_joints(geo, ctx.skeleton, slot)
    joints = np.asarray(remapped.point["skin_joint"], dtype=np.int64)
    weights = np.asarray(remapped.point["skin_weight"], dtype=np.float32)
    if joints.ndim == 1:
        joints = joints[:, np.newaxis]
    if weights.ndim == 1:
        weights = weights[:, np.newaxis]
    if joints.shape != weights.shape:
        message = f"geometry {slot!r} skin_joint shape {joints.shape} does not match skin_weight shape {weights.shape}"
        raise ValueError(message)
    if joints.shape[1] == 0:
        _manifest_entry(ctx.manifest, "dropped", subject, "skin_joint/skin_weight has zero width; omitted from USD")
        return None, None
    return _validate_and_normalize_skin(ctx, slot, subject, joints, weights)


def _pack_curves_for_usd(
    ctx: _UsdExportContext,
    slot: str,
    raw_name: str,
    geo: Geometry,
) -> dict[str, Any]:
    mat_slots = tuple(geo.whole.get("materials", ()))
    skin_joints, skin_weights = _prepare_skin(ctx, slot, raw_name, geo)
    _record_dropped_geometry_data(geo, raw_name, set(), ctx.manifest, is_curves=True)

    positions = geo.point["position"]
    curve_counts, vert_order, edge_order = _extract_polylines(geo.edge["point"], len(positions))
    mat_names = [_material_name(_canonical_material_slot(ref)) if ref else "" for ref in mat_slots]
    _, fallback_color, fallback_opacity = _material_fallbacks(mat_names, ctx.materials)

    subject = f"part {raw_name}"
    curve_attrs: dict[str, Any] = {}
    for col, raw in sorted(geo.point.items()):
        if not (col.startswith("curve_") or col in _CURVE_EXTRA_POINT_COLS) or col in ("curve_width", "curve_normal"):
            continue
        arr = np.asarray(raw)
        if _is_supported_curve_attr(arr):
            curve_attrs[col] = arr[vert_order]
        else:
            _manifest_entry(
                ctx.manifest,
                "dropped",
                subject,
                f"point.{col} omitted from USD (unsupported shape {arr.shape} / dtype {arr.dtype})",
            )
    edge_curve_attrs: dict[str, Any] = {}
    for col, raw in sorted(geo.edge.items()):
        if not col.startswith("curve_"):
            continue
        arr = np.asarray(raw)
        if _is_supported_curve_attr(arr):
            edge_curve_attrs[col] = arr[edge_order]
        else:
            _manifest_entry(
                ctx.manifest,
                "dropped",
                subject,
                f"edge.{col} omitted from USD (unsupported shape {arr.shape} / dtype {arr.dtype})",
            )
    edge_regions = {
        col.removeprefix("region/"): np.asarray(arr, dtype=bool)[edge_order]
        for col, arr in geo.edge.items()
        if col.startswith("region/")
    }
    return {
        "kind": "curves",
        "curve_counts": curve_counts,
        "points": np.asarray(positions)[vert_order],
        "widths": np.asarray(geo.point["curve_width"])[vert_order] if "curve_width" in geo.point else None,
        "curve_normal": np.asarray(geo.point["curve_normal"])[vert_order] if "curve_normal" in geo.point else None,
        "curve_attrs": curve_attrs,
        "edge_curve_attrs": edge_curve_attrs,
        "edge_regions": edge_regions,
        "point_ids": np.asarray(geo.point["id"])[vert_order] if "id" in geo.point else None,
        "point_color": np.asarray(geo.point["color"])[vert_order] if "color" in geo.point else None,
        "rest": np.asarray(geo.point["rest"])[vert_order] if "rest" in geo.point else None,
        "material_names": mat_names,
        "skin_joints": skin_joints[vert_order] if skin_joints is not None else None,
        "skin_weights": skin_weights[vert_order] if skin_weights is not None else None,
        "morphs": {
            k.removeprefix("morph/"): np.asarray(arr)[vert_order]
            for k, arr in geo.point.items()
            if k.startswith("morph/")
        },
        "fallback_color": fallback_color,
        "fallback_opacity": fallback_opacity,
        "deliver": bool(geo.whole["deliver"]) if "deliver" in geo.whole else None,
    }


def _pack_part_for_usd(
    ctx: _UsdExportContext,
    slot: str,
    raw_name: str,
    geo: Geometry,
) -> dict[str, Any]:
    if _is_faceless_curve_geometry(geo):
        return _pack_curves_for_usd(ctx, slot, raw_name, geo)
    mat_slots = tuple(geo.whole.get("materials", ()))
    if "material" in geo.face and len(geo.face["material"]) > 0:
        for idx in (int(i) for i in np.unique(geo.face["material"])):
            if not 0 <= idx < len(mat_slots):
                message = (
                    f"part {raw_name!r} face material index {idx} out of range "
                    f"for whole['materials'] ({len(mat_slots)})"
                )
                raise ValueError(message)

    skin_joints, skin_weights = _prepare_skin(ctx, slot, raw_name, geo)
    uvs, handled_uvs = _collect_uv_sets(geo.corner)
    _record_dropped_geometry_data(geo, raw_name, handled_uvs, ctx.manifest)

    mat_names = [_material_name(_canonical_material_slot(ref)) if ref else "" for ref in mat_slots]
    double_sided, fallback_color, fallback_opacity = _material_fallbacks(mat_names, ctx.materials)
    seam_edges: Any = None
    if "point" in geo.edge and "seam" in geo.edge:
        seam_mask = np.asarray(geo.edge["seam"], dtype=bool)
        if bool(seam_mask.any()):
            seam_edges = np.asarray(geo.edge["point"], dtype=np.int32)[seam_mask]
    return {
        "points": geo.point["position"],
        "face_counts": geo.face["size"],
        "face_indices": geo.corner["point"],
        "point_ids": geo.point.get("id"),
        "face_ids": geo.face.get("id"),
        "normals": geo.corner.get("normal"),
        "shading_normals": geo.corner.get("shading_normal"),
        "uvs": uvs,
        "corner_color": geo.corner.get("color"),
        "point_color": geo.point.get("color"),
        "tangents": geo.corner.get("tangent"),
        "flow": geo.corner.get("flow"),
        "rest": geo.point.get("rest"),
        "outline_normal": geo.point.get("outline_normal"),
        "outline_width": geo.point.get("outline_width"),
        "outline_z": geo.point.get("outline_z"),
        "crease_edges": geo.edge.get("point"),
        "crease_sharpness": geo.edge.get("crease"),
        "seam_edges": seam_edges,
        "corner_sharpness": geo.point.get("corner_sharpness"),
        "face_materials": geo.face.get("material"),
        "material_names": mat_names,
        "regions": {k.removeprefix("region/"): arr for k, arr in geo.face.items() if k.startswith("region/")},
        "skin_joints": skin_joints,
        "skin_weights": skin_weights,
        "morphs": {k.removeprefix("morph/"): arr for k, arr in geo.point.items() if k.startswith("morph/")},
        "double_sided": double_sided,
        "fallback_color": fallback_color,
        "fallback_opacity": fallback_opacity,
        "deliver": bool(geo.whole["deliver"]) if "deliver" in geo.whole else None,
    }


def _record_skeleton_and_top_level_losses(
    values: Mapping[str, Value],
    skeleton: Skeleton | None,
    manifest: list[dict[str, Any]],
    *,
    explicit_dropped: Mapping[str, Any] | None = None,
) -> None:
    if skeleton is not None:
        inherit = skeleton.joint.get("inherit_scale")
        if inherit is not None and not bool(np.asarray(inherit, dtype=bool).all()):
            _manifest_entry(manifest, "dropped", "skeleton", "joint.inherit_scale=False unsupported in UsdSkel")
        follow = skeleton.joint.get("follow")
        if follow is not None and bool((np.asarray(follow, dtype=np.int32) >= 0).any()):
            _manifest_entry(manifest, "dropped", "skeleton", "joint.follow constraints unsupported in UsdSkel")
    extras = explicit_dropped or {}
    for key in ("mapping", "drivers", "spring_bones"):
        held = values.get(key)
        has_slot = isinstance(held, Data) and held.value is not None
        if has_slot or extras.get(key) is not None:
            _manifest_entry(manifest, "dropped", key, f"{key} omitted from USD")


def _collect_delivered_geometries(
    values: Mapping[str, Value],
    manifest: list[dict[str, Any]],
    *,
    include_non_deliver: bool = False,
) -> tuple[list[tuple[str, str, Geometry]], list[str], set[str], set[str]]:
    skipped: list[str] = []
    delivered: list[tuple[str, str, Geometry]] = []
    seen_raw: dict[str, str] = {}
    referenced_mats: set[str] = set()
    skipped_mats: set[str] = set()
    for slot, val in values.items():
        if not isinstance(val, Geometry):
            continue
        mats = _geometry_material_slots(val)
        if "position" not in val.point:
            skipped.append(slot)
            skipped_mats |= mats
            continue
        if not include_non_deliver and val.whole.get("deliver") is False:
            skipped.append(slot)
            skipped_mats |= mats
            _manifest_entry(
                manifest,
                "suspect",
                f"part {slot}",
                "skipped because whole['deliver'] is False; pass include_non_deliver=True to export it",
            )
            continue
        raw_name = slot.removeprefix(_PART_PREFIX)
        if raw_name in seen_raw:
            message = f"geometry slots {seen_raw[raw_name]!r} and {slot!r} collide at part name {raw_name!r}"
            raise ValueError(message)
        seen_raw[raw_name] = slot
        delivered.append((slot, raw_name, val))
        referenced_mats |= mats
    if not delivered and skipped:
        _manifest_entry(
            manifest,
            "suspect",
            "export_usd",
            f"exported stage has no geometry; skipped {len(skipped)} part(s): {', '.join(skipped)} "
            "(pass include_non_deliver=True to include deliver=False parts)",
        )
    return delivered, skipped, referenced_mats, skipped_mats


def export_usd(  # noqa: PLR0913
    values: Mapping[str, Value],
    *,
    path: str | Path | None = None,
    format: UsdFormat | None = None,  # noqa: A002
    image_files: Mapping[str, str] | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    include_non_deliver: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Export evaluated Kata values to OpenUSD (`.usdz`, `.usda`, `.usdc`, or `.usd`) bytes and a report.

    `format` is inferred from `path`'s suffix or defaults to `"usdz"` when `path` is None; when `path` is given,
    writes the stage (plus companion textures for non-USDZ formats) to disk as well as returning the bytes.
    Preserves quads, edge/corner creases, `kata:*` primvars, `UsdSkel`, and MaterialX `open_pbr_surface`.
    Faceless edge-curve geometries (`len(face["size"]) == 0` with `edge["point"]`) export as linear
    `UsdGeom.BasisCurves` with `widths`, `curve_normal`, `point["curve_*"]` vertex primvars, `edge["curve_*"]`
    attributes, and `edge["region/*"]` masks. Parts marked `whole["deliver"] is False` are skipped by default
    (recorded in `report["skipped"]` and `report["warnings"]`); pass `include_non_deliver=True` to include them.
    Returns `(usd_bytes, report)` with keys `losses`, `defaults`, `warnings`, `skipped`, and `manifest`.
    """
    out_path, resolved_fmt = _resolve_format(path, format)
    manifest: list[dict[str, Any]] = []
    skeleton = _extract_skeleton(values)
    _record_skeleton_and_top_level_losses(
        values,
        skeleton,
        manifest,
        explicit_dropped={"mapping": mapping, "drivers": drivers, "spring_bones": spring_bones},
    )

    delivered, skipped, referenced_mats, skipped_mats = _collect_delivered_geometries(
        values, manifest, include_non_deliver=include_non_deliver
    )
    materials, image_slots = _collect_materials(values, referenced_mats, skipped_mats - referenced_mats, manifest)
    unwritten_fmt = resolved_fmt if resolved_fmt != "usdz" and out_path is None else None
    textures, texture_assets, texture_spaces = _prepare_textures(
        values,
        image_slots,
        dict(image_files or {}),
        manifest,
        unwritten_fmt=unwritten_fmt,
    )

    ctx = _UsdExportContext(skeleton=skeleton, materials=materials, manifest=manifest)
    parts = {raw_name: _pack_part_for_usd(ctx, slot, raw_name, geo) for slot, raw_name, geo in delivered}
    scene: dict[str, Any] = {
        "parts": parts,
        "materials": materials,
        "skeleton": None if skeleton is None else packing.from_skeleton(skeleton),
        "textures": textures,
        "texture_assets": texture_assets,
        "texture_spaces": texture_spaces,
        "open_pbr_schema": materialx.open_pbr_schema(),
    }
    data, reordered = usd.export_stage(scene, fmt=resolved_fmt, path=out_path)
    if reordered:
        _manifest_entry(manifest, "converted", "skeleton", "reordered skeleton joints into topological order")
    return data, _build_report(manifest, skipped)
