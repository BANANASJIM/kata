"""Materials, per-face assignment, corner normals and outline normals."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing
from kata.core.algorithm import register
from kata.core.value import Data, Geometry
from kata.kernels import materialx, native
from kata.kernels import normals as normals_kernel

KATA_TOON_KEYS = frozenset(
    {
        "shade_color",
        "shading_shift",
        "shading_toony",
        "gi_equalization",
        "matcap",
        "rim",
        "outline",
        "uv_animation",
        "ramp",
        "shadow_threshold",
        "specular_band",
    }
)
DRAW_KEYS = frozenset(
    {
        "alpha_mode",
        "alpha_cutoff",
        "blend_mode",
        "double_sided",
        "render_queue",
        "depth_write",
        "stencil",
        "cast_shadow",
        "receive_shadow",
    }
)
ALPHA_MODES = frozenset({"opaque", "mask", "blend"})
BLEND_MODES = frozenset({"alpha", "multiply", "add", "premultiplied"})
COMPARE_OPS = frozenset({"never", "less", "equal", "less_equal", "greater", "not_equal", "greater_equal", "always"})
STENCIL_OPS = frozenset(
    {"keep", "zero", "replace", "invert", "increment_clamp", "decrement_clamp", "increment_wrap", "decrement_wrap"}
)
STENCIL_STATE_KEYS = frozenset({"ref", "read_mask", "write_mask", "compare", "pass_op", "fail_op", "depth_fail_op"})
SHADOW_RECEIVE_KEYS = frozenset({"layer", "weight", "radius", "bias"})
MAX_SHADOW_LAYERS = 4
MATERIAL_PREFIX = "material/"
IMAGE_PREFIX = "image/"
REGION_PREFIX = "region/"
_MAX_CREASE_ANGLE_DEG = 180.0
_VEC3_DIM = 3
_MISSING_PREVIEW = 8


def _merge_section(base: Mapping[str, Any], updates: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = dict(base)
    if updates is None:
        return merged
    for key, value in updates.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def _check_keys(section: str, values: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        message = f"{section} has unknown keys {unknown}; allowed: {sorted(allowed)}"
        raise ValueError(message)


def _check_image_slot_path(label: str, image: Any) -> None:
    if not isinstance(image, str) or not image.startswith(IMAGE_PREFIX) or len(image) == len(IMAGE_PREFIX):
        message = f"{label}.image must be an 'image/<name>' slot path, got {image!r}"
        raise ValueError(message)


def _check_open_pbr_image_slots(open_pbr: Mapping[str, Any]) -> None:
    for key, value in open_pbr.items():
        if isinstance(value, Mapping):
            _check_image_slot_path(f"open_pbr.{key}", value.get("image", ""))


def _check_kata_toon_image_slots(node: Any, prefix: str = "kata_toon") -> None:
    if isinstance(node, Mapping):
        if "image" in node:
            _check_image_slot_path(prefix, node["image"])
            return
        for key, value in node.items():
            _check_kata_toon_image_slots(value, f"{prefix}.{key}")
    elif isinstance(node, (list, tuple)):
        for index, item in enumerate(node):
            _check_kata_toon_image_slots(item, f"{prefix}[{index}]")


def _check_stencil_state(label: str, state: Mapping[str, Any], *, extra_keys: frozenset[str] = frozenset()) -> None:
    _check_keys(label, state, STENCIL_STATE_KEYS | extra_keys)
    compare = state.get("compare")
    if compare is not None and compare not in COMPARE_OPS:
        message = f"{label}.compare must be one of {sorted(COMPARE_OPS)}, got {compare!r}"
        raise ValueError(message)
    for op_key in ("pass_op", "fail_op", "depth_fail_op"):
        op = state.get(op_key)
        if op is not None and op not in STENCIL_OPS:
            message = f"{label}.{op_key} must be one of {sorted(STENCIL_OPS)}, got {op!r}"
            raise ValueError(message)


def _check_stencil(stencil: Any) -> None:
    if not isinstance(stencil, Mapping):
        message = f"draw.stencil must be a mapping, got {type(stencil).__name__}"
        raise TypeError(message)
    _check_stencil_state("draw.stencil", stencil, extra_keys=frozenset({"passes"}))
    passes = stencil.get("passes")
    if passes is not None:
        if not isinstance(passes, Mapping):
            message = f"draw.stencil.passes must be a mapping, got {type(passes).__name__}"
            raise TypeError(message)
        for pass_id, cfg in passes.items():
            if not isinstance(cfg, Mapping):
                message = f"draw.stencil.passes.{pass_id} must be a mapping, got {type(cfg).__name__}"
                raise TypeError(message)
            _check_stencil_state(f"draw.stencil.passes.{pass_id}", cfg, extra_keys=frozenset({"enabled"}))


def _check_cast_shadow(cast_shadow: Any) -> None:
    if isinstance(cast_shadow, bool):
        return
    if isinstance(cast_shadow, int) and cast_shadow >= 0:
        return
    if isinstance(cast_shadow, (list, tuple)) and all(
        isinstance(i, int) and not isinstance(i, bool) and 0 <= i < MAX_SHADOW_LAYERS for i in cast_shadow
    ):
        return
    message = (
        f"draw.cast_shadow must be a bool, nonnegative int bitmask, or list of layer indices in 0..{MAX_SHADOW_LAYERS}"
    )
    raise ValueError(message)


def _check_receive_shadow(receive_shadow: Any) -> None:
    if isinstance(receive_shadow, (bool, int, float)):
        return
    if isinstance(receive_shadow, Mapping):
        _check_keys("draw.receive_shadow", receive_shadow, SHADOW_RECEIVE_KEYS)
        layer = receive_shadow.get("layer")
        if layer is not None and (
            not isinstance(layer, int) or isinstance(layer, bool) or not 0 <= layer < MAX_SHADOW_LAYERS
        ):
            message = f"draw.receive_shadow.layer must be an int in 0..{MAX_SHADOW_LAYERS}, got {layer!r}"
            raise ValueError(message)
        return
    message = f"draw.receive_shadow must be a bool, number, or mapping, got {type(receive_shadow).__name__}"
    raise ValueError(message)


def _check_draw(draw: Mapping[str, Any]) -> None:
    _check_keys("draw", draw, DRAW_KEYS)
    alpha_mode = draw.get("alpha_mode")
    if alpha_mode is not None and alpha_mode not in ALPHA_MODES:
        message = f"draw.alpha_mode must be one of {sorted(ALPHA_MODES)}, got {alpha_mode!r}"
        raise ValueError(message)
    blend_mode = draw.get("blend_mode")
    if blend_mode is not None and blend_mode not in BLEND_MODES:
        message = f"draw.blend_mode must be one of {sorted(BLEND_MODES)}, got {blend_mode!r}"
        raise ValueError(message)
    if "stencil" in draw:
        _check_stencil(draw["stencil"])
    if "cast_shadow" in draw:
        _check_cast_shadow(draw["cast_shadow"])
    if "receive_shadow" in draw:
        _check_receive_shadow(draw["receive_shadow"])


def _face_rows(geometry: Geometry, ids: Any) -> tuple[Any, list[int]]:
    raw, in_range, pos_ids = packing.split_uint64_ids(ids, name="faces", allow_scalar=True)
    face_ids = geometry.face["id"]
    if len(raw) == 0:
        return np.empty(0, dtype=np.int64), []
    if len(face_ids) == 0 or not bool(in_range.any()):
        return np.empty(0, dtype=np.int64), [int(item) for item in raw]
    order = np.argsort(face_ids)
    rows = order[np.searchsorted(face_ids, pos_ids, sorter=order).clip(max=len(order) - 1)]
    matched = face_ids[rows] == pos_ids
    found = np.zeros(len(raw), dtype=bool)
    found[in_range] = matched
    missing = [int(item) for item in raw[~found]]
    return rows[matched], missing


def _polygon_corner_data(geometry: Geometry) -> normals_kernel.CornerData:
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    sizes = np.asarray(geometry.face.get("size", ()), dtype=np.int64)
    positions = np.asarray(geometry.point["position"], dtype=np.float64)
    return normals_kernel.polygon_corner_data(positions, corner_pts, sizes)


def _validate_crease_angle(angle_deg: float | None) -> float | None:
    if angle_deg is None:
        return None
    if isinstance(angle_deg, bool | np.bool_) or not isinstance(angle_deg, int | float | np.integer | np.floating):
        message = f"angle_deg must be a real number, got {type(angle_deg).__name__}"
        raise TypeError(message)
    value = float(angle_deg)
    if not math.isfinite(value) or not (0.0 <= value <= _MAX_CREASE_ANGLE_DEG):
        message = f"angle_deg must be finite and in [0.0, 180.0], got {angle_deg!r}"
        raise ValueError(message)
    return value


def _smooth_outline_normals(geometry: Geometry, inverse: NDArray[np.intp]) -> NDArray[np.float32]:
    if len(inverse) == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float32)
    data = _polygon_corner_data(geometry)
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    unit, _ = normals_kernel.smooth_group_normals(data.weighted, inverse[corner_pts], int(inverse.max()) + 1)
    return np.asarray(unit[inverse], dtype=np.float32)


def _validate_unit_float(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    result = float(value)
    if not math.isfinite(result) or not (0.0 <= result <= 1.0):
        message = f"{name} must be finite and in [0.0, 1.0], got {value!r}"
        raise ValueError(message)
    return result


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        message = f"{name} must be a non-negative integer, got {type(value).__name__}"
        raise TypeError(message)
    result = int(value)
    if result < 0:
        message = f"{name} must be a non-negative integer, got {value!r}"
        raise ValueError(message)
    return result


def _lookup_point_rows(geometry: Geometry, wanted: NDArray[np.uint64], label: str) -> NDArray[np.intp]:
    if len(wanted) == 0:
        return np.empty(0, dtype=np.intp)
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(point_ids) == 0:
        missing = [int(pid) for pid in wanted[:_MISSING_PREVIEW]]
        message = f"unknown {label} point ID(s): {missing}"
        raise ValueError(message)
    order = np.argsort(point_ids)
    pos = np.searchsorted(point_ids, wanted, sorter=order).clip(max=len(order) - 1)
    rows = order[pos]
    matched = point_ids[rows] == wanted
    if not bool(matched.all()):
        missing = [int(pid) for pid in wanted[~matched][:_MISSING_PREVIEW]]
        message = f"unknown {label} point ID(s): {missing}"
        raise ValueError(message)
    return np.asarray(rows, dtype=np.intp)


def _require_unique_ids(ids_arr: NDArray[np.uint64], name: str) -> None:
    if len(np.unique(ids_arr)) != len(ids_arr):
        message = f"{name} contains duplicate point IDs"
        raise ValueError(message)


def _ndarray_unit_weights(raw: NDArray[Any], name: str, expected_len: int) -> NDArray[np.float64]:
    if raw.ndim != 1:
        message = f"{name} must be 1D with shape ({expected_len},), got {raw.shape}"
        raise ValueError(message)
    if raw.dtype == np.dtype(bool):
        message = f"{name} must be numeric, not bool"
        raise TypeError(message)
    if raw.dtype == np.dtype(object):
        return np.array([_validate_unit_float(item, name) for item in raw.tolist()], dtype=np.float64)
    if np.issubdtype(raw.dtype, np.number) and not np.issubdtype(raw.dtype, np.complexfloating):
        return np.asarray(raw, dtype=np.float64)
    message = f"{name} must be a 1D sequence of real numbers in [0, 1]"
    raise TypeError(message)


def _parse_unit_weights_1d(raw: Any, name: str, expected_len: int) -> NDArray[np.float64]:
    if isinstance(raw, str | bytes | bytearray):
        message = f"{name} must be a 1D sequence of real numbers in [0, 1]"
        raise TypeError(message)
    if isinstance(raw, np.ndarray):
        arr = _ndarray_unit_weights(raw, name, expected_len)
    elif isinstance(raw, Sequence):
        arr = np.array([_validate_unit_float(item, name) for item in raw], dtype=np.float64)
    else:
        message = f"{name} must be a 1D sequence of real numbers in [0, 1]"
        raise TypeError(message)
    if arr.shape != (expected_len,):
        message = f"{name} must have shape ({expected_len},), got {arr.shape}"
        raise ValueError(message)
    if not (np.isfinite(arr).all() and (arr >= 0.0).all() and (arr <= 1.0).all()):
        message = f"{name} must be finite and in [0, 1]"
        raise ValueError(message)
    return arr


def _region_point_weights(geometry: Geometry, region: str) -> NDArray[np.float64]:
    if not isinstance(region, str):
        message = f"region must be a str, got {type(region).__name__}"
        raise TypeError(message)
    key = f"{REGION_PREFIX}{region}"
    if key not in geometry.face:
        known = sorted(name.removeprefix(REGION_PREFIX) for name in geometry.face if name.startswith(REGION_PREFIX))
        message = f"no region {region!r} in geometry; available: {known}"
        raise ValueError(message)
    dense = np.zeros(len(geometry.point["id"]), dtype=np.float64)
    if "point" in geometry.corner and "size" in geometry.face and len(geometry.face["size"]) > 0:
        corner_mask = np.repeat(np.asarray(geometry.face[key], dtype=bool), geometry.face["size"])
        dense[geometry.corner["point"][corner_mask]] = 1.0
    return dense


def _resolve_proxy_weights(
    geometry: Geometry,
    ids: Sequence[int] | NDArray[np.uint64] | None,
    region: str | None,
    weights: Mapping[str, Any] | ArrayLike | None,
) -> NDArray[np.float64]:
    if sum(item is not None for item in (ids, region, weights)) > 1:
        message = "give at most one of ids, region, or weights"
        raise ValueError(message)
    count = len(geometry.point["id"])
    if ids is None and region is None and weights is None:
        return np.ones(count, dtype=np.float64)
    if ids is not None:
        ids_arr = packing.parse_uint64_ids(ids, name="ids")
        _require_unique_ids(ids_arr, "ids")
        rows = _lookup_point_rows(geometry, ids_arr, "ids")
        dense = np.zeros(count, dtype=np.float64)
        dense[rows] = 1.0
        return dense
    if region is not None:
        return _region_point_weights(geometry, region)
    if isinstance(weights, Mapping):
        if "ids" not in weights or "weights" not in weights:
            message = "weights mapping must contain 'ids' and 'weights'"
            raise ValueError(message)
        ids_arr = packing.parse_uint64_ids(weights["ids"], name="weights['ids']")
        _require_unique_ids(ids_arr, "weights['ids']")
        vals = _parse_unit_weights_1d(weights["weights"], "weights['weights']", len(ids_arr))
        rows = _lookup_point_rows(geometry, ids_arr, "weights['ids']")
        dense = np.zeros(count, dtype=np.float64)
        dense[rows] = vals
        return dense
    return _parse_unit_weights_1d(weights, "weights", count)


def _proxy_vertex_normals(
    geometry: Geometry,
    proxy: Geometry | None,
    *,
    smooth_iters: int,
    geom_inverse: NDArray[np.intp],
) -> NDArray[np.float64]:
    geom_pos = np.asarray(geometry.point["position"], dtype=np.float64)
    geom_corners = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    geom_sizes = np.asarray(geometry.face.get("size", ()), dtype=np.int64)
    if proxy is None:
        base_smooth = normals_kernel.welded_unit_vertex_normals(geom_pos, geom_corners, geom_sizes, geom_inverse)
        smoothed_pos = normals_kernel.laplacian_smooth_groups(
            geom_pos, geom_corners, geom_sizes, geom_inverse, smooth_iters
        )
        return normals_kernel.welded_unit_vertex_normals(
            smoothed_pos, geom_corners, geom_sizes, geom_inverse, fallback=base_smooth
        )

    proxy_pos_f32 = np.asarray(proxy.point["position"], dtype=np.float32)
    proxy_pos = proxy_pos_f32.astype(np.float64)
    proxy_corners = np.asarray(proxy.corner["point"], dtype=np.intp)
    proxy_sizes = np.asarray(proxy.face["size"], dtype=np.int64)
    proxy_inv = normals_kernel.position_groups(proxy_pos_f32)
    proxy_smooth = normals_kernel.welded_unit_vertex_normals(proxy_pos, proxy_corners, proxy_sizes, proxy_inv)

    geom_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    proxy_ids = np.asarray(proxy.point["id"], dtype=np.uint64)
    if len(proxy_ids) == len(geom_ids):
        if np.array_equal(proxy_ids, geom_ids):
            return proxy_smooth
        if len(np.unique(proxy_ids)) == len(proxy_ids) and np.array_equal(np.sort(proxy_ids), np.sort(geom_ids)):
            return np.asarray(proxy_smooth[packing.id_rows(proxy_ids, geom_ids)], dtype=np.float64)

    proxy_tris = np.ascontiguousarray(packing.triangles(proxy), dtype=np.uint32)
    proxy_mesh = {"positions": np.ascontiguousarray(proxy_pos_f32, dtype=np.float32), "indices": proxy_tris}
    query_pts = np.ascontiguousarray(geometry.point["position"], dtype=np.float32)
    hits = native.closest_points(proxy_mesh, query_pts, np.arange(len(proxy_tris), dtype=np.uint32))
    return normals_kernel.interpolate_proxy_normals(
        proxy_pos,
        proxy_tris,
        proxy_smooth,
        np.asarray(hits["triangle"], dtype=np.intp),
        np.asarray(hits["barycentric"], dtype=np.float64),
    )


@register(id="material_from_mtlx")
def material_from_mtlx(
    *,
    mtlx: str,
    name: str | None = None,
    image_prefix: str = "image/",
) -> tuple[Data, dict[str, Any]]:
    """Convert an `.mtlx` XML text (typically from a Library preset asset) into a structured material Data value.

    >>> xml = (
    ...     '<?xml version="1.0"?><materialx version="1.39">'
    ...     '<open_pbr_surface name="S" type="surfaceshader">'
    ...     '<input name="base_metalness" type="float" value="0.5" />'
    ...     "</open_pbr_surface>"
    ...     '<surfacematerial name="M" type="material">'
    ...     '<input name="surfaceshader" type="surfaceshader" nodename="S" />'
    ...     "</surfacematerial></materialx>"
    ... )
    >>> mat, report = material_from_mtlx(mtlx=xml)
    >>> mat.value["open_pbr"]["base_metalness"], report["material"]
    (0.5, 'M')
    """
    parsed, report = materialx.from_mtlx(mtlx, material=name, image_prefix=image_prefix)
    return Data(parsed), report


@register(id="material_set")
def material_set(
    material: Data | None = None,
    *,
    open_pbr: Mapping[str, Any] | None = None,
    kata_toon: Mapping[str, Any] | None = None,
    draw: Mapping[str, Any] | None = None,
) -> Data:
    """Create or override fields of a structured `material/<name>` Data value (`open_pbr`, `kata_toon`, `draw`).

    Setting a field to None removes it. `open_pbr` keys and values are validated against MaterialX's official
    OpenPBR Surface nodedef and must reference textures via `image/<name>` slot paths; `kata_toon` and `draw`
    accept only de-anatomized generic graphics keys.

    >>> m = material_set(open_pbr={"base_color": [0.9, 0.7, 0.6]}, draw={"double_sided": True})
    >>> m2 = material_set(m, open_pbr={"specular_roughness": 0.4}, kata_toon={"shading_toony": 0.85})
    >>> m2.value["open_pbr"]["specular_roughness"], m2.value["draw"]["double_sided"]
    (0.4, True)
    """
    if material is not None and not isinstance(material.value, Mapping):
        message = f"material Data.value must be a mapping, got {type(material.value).__name__}"
        raise ValueError(message)
    current = dict(material.value) if material is not None else {}
    merged_pbr = _merge_section(current.get("open_pbr") or {}, open_pbr)
    merged_toon = _merge_section(current.get("kata_toon") or {}, kata_toon)
    merged_draw = _merge_section(current.get("draw") or {}, draw)
    pbr_errors = materialx.validate_open_pbr(merged_pbr)
    if pbr_errors:
        message = "; ".join(pbr_errors)
        raise ValueError(message)
    _check_open_pbr_image_slots(merged_pbr)
    _check_keys("kata_toon", merged_toon, KATA_TOON_KEYS)
    _check_kata_toon_image_slots(merged_toon)
    _check_draw(merged_draw)
    return Data({"open_pbr": merged_pbr, "kata_toon": merged_toon, "draw": merged_draw})


@register(id="assign_material")
def assign_material(
    geometry: Geometry,
    *,
    material: str,
    faces: Any = None,
    region: str | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Assign a `material/<name>` slot path to all faces, chosen face stable IDs, or a named region.

    Stores the unique material slot list in `whole["materials"]` and per-face `uint16` indices in `face["material"]`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> g2, report = assign_material(g, material="material/cloth")
    >>> g2.whole["materials"], g2.face["material"].tolist(), report["assigned"]
    (('material/cloth',), [0], 1)
    """
    if not material.startswith(MATERIAL_PREFIX) or len(material) == len(MATERIAL_PREFIX):
        message = f"material must be a full slot path 'material/<name>', got {material!r}"
        raise ValueError(message)
    if faces is not None and region is not None:
        message = "give either faces or region, not both"
        raise ValueError(message)
    face_count = len(geometry.face["id"])
    missing: list[int] = []
    if faces is None and region is None:
        assigned = np.zeros(face_count, dtype=np.uint16)
        return geometry.replace(face={"material": assigned}, whole={"materials": (material,)}), {
            "assigned": face_count,
            "missing": missing,
        }
    if region is not None:
        key = f"{REGION_PREFIX}{region}"
        if key not in geometry.face:
            known = sorted(name.removeprefix(REGION_PREFIX) for name in geometry.face if name.startswith(REGION_PREFIX))
            message = f"no region {region!r} in geometry; available: {known}"
            raise ValueError(message)
        mask = np.asarray(geometry.face[key], dtype=bool)
    else:
        rows, missing = _face_rows(geometry, faces)
        mask = np.zeros(face_count, dtype=bool)
        mask[rows] = True
    if not bool(mask.any()):
        return geometry, {"assigned": 0, "missing": missing}
    materials = list(geometry.whole.get("materials", ()))
    if "material" in geometry.face:
        assigned = geometry.face["material"].astype(np.uint16).copy()
    else:
        assigned = np.zeros(face_count, dtype=np.uint16)
        if not materials and not bool(mask.all()):
            materials.append("")
    if material not in materials:
        materials.append(material)
    assigned[mask] = np.uint16(materials.index(material))
    return geometry.replace(face={"material": assigned}, whole={"materials": tuple(materials)}), {
        "assigned": int(mask.sum()),
        "missing": missing,
    }


@register(id="outline_normals")
def outline_normals(
    geometry: Geometry,
    *,
    widths: Mapping[str, float] | None = None,
) -> Geometry:
    """Bake angle-weighted normals welded across equal positions into `point["outline_normal"]`.

    When `widths` maps region names to width multipliers, writes `point["outline_width"]` with the smallest
    multiplier winning across shared points and equal welded 3D positions (and 1.0 elsewhere).
    See also: `shading.recompute_normals`, `shading.transfer_proxy_normals`, `mesh.vertex_normals`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> outline_normals(g).point["outline_normal"][0].tolist()
    [0.0, 0.0, 1.0]
    """
    positions = geometry.point["position"].astype(np.float32)
    inverse = normals_kernel.position_groups(positions) if len(positions) > 0 else np.empty(0, dtype=np.intp)
    updates: dict[str, Any] = {"outline_normal": _smooth_outline_normals(geometry, inverse)}
    if widths is not None:
        if len(positions) == 0:
            for name in widths:
                key = f"{REGION_PREFIX}{name}"
                if key not in geometry.face:
                    known = sorted(
                        col.removeprefix(REGION_PREFIX) for col in geometry.face if col.startswith(REGION_PREFIX)
                    )
                    message = f"no region {name!r} in geometry; available: {known}"
                    raise ValueError(message)
            updates["outline_width"] = np.empty(0, dtype=np.float32)
            return geometry.replace(point=updates)
        group_widths = np.full(int(inverse.max()) + 1, np.inf, dtype=np.float32)
        face_of_corner = np.repeat(np.arange(len(geometry.face["size"])), geometry.face["size"])
        corner_points = geometry.corner["point"]
        for name, width in widths.items():
            key = f"{REGION_PREFIX}{name}"
            if key not in geometry.face:
                known = sorted(
                    col.removeprefix(REGION_PREFIX) for col in geometry.face if col.startswith(REGION_PREFIX)
                )
                message = f"no region {name!r} in geometry; available: {known}"
                raise ValueError(message)
            region_mask = np.asarray(geometry.face[key], dtype=bool)
            pts = corner_points[region_mask[face_of_corner]]
            np.minimum.at(group_widths, inverse[pts], np.float32(width))
        group_widths[np.isinf(group_widths)] = np.float32(1.0)
        updates["outline_width"] = group_widths[inverse]
    return geometry.replace(point=updates)


@register(id="recompute_normals")
def recompute_normals(
    geometry: Geometry,
    *,
    angle_deg: float | None = None,
    weld: bool = True,
) -> Geometry:
    """Recompute unit `float32` `corner["normal"]` from polygon positions using corner-angle-weighted normals.

    When `angle_deg` is None (or 180.0), averages across all incident faces of each vertex (or welded equal-position
    group when `weld=True`). When `angle_deg` is in `[0.0, 180.0]`, splits creases by accumulating only incident faces
    whose face normal satisfies `dot(n_f, n_g) >= cos(radians(angle_deg))` (always including `f` itself).
    See also: `mesh.vertex_normals`, `shading.transfer_proxy_normals`, `shading.outline_normals`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> recompute_normals(g).corner["normal"][0].tolist()
    [0.0, 0.0, 1.0]
    """
    angle_val = _validate_crease_angle(angle_deg)
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    if len(corner_pts) == 0:
        return geometry.replace(corner={"normal": np.empty((0, _VEC3_DIM), dtype=np.float32)})
    data = _polygon_corner_data(geometry)
    if angle_val == 0.0:
        return geometry.replace(corner={"normal": normals_kernel.finalize_corner_normals(data.face_normal, data)})

    positions = np.asarray(geometry.point["position"], dtype=np.float32)
    if weld:
        inverse = normals_kernel.position_groups(positions)
        groups = inverse[corner_pts]
        n_groups = int(inverse.max()) + 1
    else:
        groups = corner_pts
        n_groups = len(positions)

    if angle_val is None or angle_val == _MAX_CREASE_ANGLE_DEG:
        unit, _ = normals_kernel.smooth_group_normals(data.weighted, groups, n_groups)
        return geometry.replace(corner={"normal": normals_kernel.finalize_corner_normals(unit[groups], data)})
    normals = normals_kernel.crease_corner_normals(data, groups, math.cos(math.radians(angle_val)))
    return geometry.replace(corner={"normal": normals})


def _base_corner_normals(geometry: Geometry, inverse: NDArray[np.intp]) -> NDArray[np.float32]:
    if "shading_normal" in geometry.corner:
        return np.asarray(geometry.corner["shading_normal"], dtype=np.float32)
    if "normal" in geometry.corner:
        return np.asarray(geometry.corner["normal"], dtype=np.float32)
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    data = _polygon_corner_data(geometry)
    unit, _ = normals_kernel.smooth_group_normals(data.weighted, inverse[corner_pts], int(inverse.max()) + 1)
    return normals_kernel.finalize_corner_normals(unit[inverse[corner_pts]], data)


@register(id="transfer_proxy_normals")
def transfer_proxy_normals(  # noqa: PLR0913
    geometry: Geometry,
    proxy: Geometry | None = None,
    *,
    blend: float = 1.0,
    smooth_iters: int = 8,
    ids: Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    write_outline: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Transfer smooth stylized shading normals from a proxy surface or internal Laplacian proxy.

    Writes blended unit `float32` normals to `corner["shading_normal"]` (and smooth welded
    `point["outline_normal"]` when `write_outline=True`) while leaving positions, IDs, UVs, skin weights,
    morphs, and `whole` untouched. When `proxy` is None, relaxes welded polygon 1-rings for `smooth_iters`
    passes to build an internal low-frequency proxy; otherwise transfers directly by matching vertex IDs or
    nearest-surface barycentric interpolation. Zero-weight vertices keep their base normal bit-for-bit
    (including existing `point["outline_normal"]` on partial masks when `write_outline=True`).
    See also: `shading.recompute_normals`, `shading.outline_normals`, `mesh.vertex_normals`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> out, report = transfer_proxy_normals(g, blend=1.0, smooth_iters=2)
    >>> out.corner["shading_normal"][0].tolist(), report["updated_corners"], report["wrote_outline"]
    ([0.0, 0.0, 1.0], 4, False)
    """
    blend_val = _validate_unit_float(blend, "blend")
    iters_val = _validate_nonneg_int(smooth_iters, "smooth_iters")
    if not isinstance(write_outline, bool | np.bool_):
        message = f"write_outline must be a bool, got {type(write_outline).__name__}"
        raise TypeError(message)
    write_out = bool(write_outline)
    if proxy is not None:
        if not isinstance(proxy, Geometry):
            message = f"proxy must be a Geometry or None, got {type(proxy).__name__}"
            raise TypeError(message)
        if "point" not in proxy.corner or "size" not in proxy.face or len(proxy.face["size"]) == 0:
            message = "proxy geometry must have at least one face"
            raise ValueError(message)

    vert_weights = _resolve_proxy_weights(geometry, ids, region, weights)
    eff_vert_w = blend_val * vert_weights
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    if len(corner_pts) == 0:
        corner_updates: dict[str, Any] = {"shading_normal": np.empty((0, _VEC3_DIM), dtype=np.float32)}
        point_updates: dict[str, Any] = {}
        if write_out:
            point_updates["outline_normal"] = (
                geometry.point["outline_normal"]
                if "outline_normal" in geometry.point
                else np.zeros((len(geometry.point["id"]), _VEC3_DIM), dtype=np.float32)
            )
        return geometry.replace(point=point_updates, corner=corner_updates), {
            "updated_corners": 0,
            "mean_angle_deg": 0.0,
            "max_angle_deg": 0.0,
            "wrote_outline": write_out,
        }

    positions_f32 = np.asarray(geometry.point["position"], dtype=np.float32)
    inverse = normals_kernel.position_groups(positions_f32)
    base_corners = _base_corner_normals(geometry, inverse)
    proxy_vert_n = _proxy_vertex_normals(geometry, proxy, smooth_iters=iters_val, geom_inverse=inverse)
    shading_out, updated_corners, mean_deg, max_deg = normals_kernel.blend_normals(
        base_corners, proxy_vert_n[corner_pts], eff_vert_w[corner_pts]
    )

    point_updates = {}
    if write_out:
        base_outline = (
            np.asarray(geometry.point["outline_normal"], dtype=np.float32)
            if "outline_normal" in geometry.point
            else _smooth_outline_normals(geometry, inverse)
        )
        outline_out, _, _, _ = normals_kernel.blend_normals(base_outline, proxy_vert_n, eff_vert_w)
        point_updates["outline_normal"] = outline_out

    return geometry.replace(point=point_updates, corner={"shading_normal": shading_out}), {
        "updated_corners": updated_corners,
        "mean_angle_deg": mean_deg,
        "max_angle_deg": max_deg,
        "wrote_outline": write_out,
    }
