"""Materials, per-face assignment and outline normals."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from kata.core import packing
from kata.core.algorithm import register
from kata.core.value import Data, Geometry
from kata.kernels import materialx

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


def _check_open_pbr_image_slots(open_pbr: Mapping[str, Any]) -> None:
    for key, value in open_pbr.items():
        if isinstance(value, Mapping):
            image = value.get("image", "")
            if not isinstance(image, str) or not image.startswith(IMAGE_PREFIX) or len(image) == len(IMAGE_PREFIX):
                message = f"open_pbr.{key}.image must be an 'image/<name>' slot path, got {image!r}"
                raise ValueError(message)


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
    raw = np.atleast_1d(np.asarray(ids))
    face_ids = geometry.face["id"]
    if len(raw) == 0:
        return np.empty(0, dtype=np.int64), []
    non_neg = raw >= 0
    if len(face_ids) == 0 or not bool(non_neg.any()):
        return np.empty(0, dtype=np.int64), [int(item) for item in raw]
    order = np.argsort(face_ids)
    pos_ids = raw[non_neg].astype(np.uint64)
    rows = order[np.searchsorted(face_ids, pos_ids, sorter=order).clip(max=len(order) - 1)]
    matched = face_ids[rows] == pos_ids
    found = np.zeros(len(raw), dtype=bool)
    found[non_neg] = matched
    missing = [int(item) for item in raw[~found]]
    return rows[matched], missing


def _position_groups(positions: Any) -> Any:
    canonical = np.ascontiguousarray(positions + np.float32(0.0))
    _, inverse = np.unique(canonical.view(np.uint32).reshape(-1, 3), axis=0, return_inverse=True)
    return inverse


def _smooth_outline_normals(geometry: Geometry, inverse: Any) -> Any:
    positions = geometry.point["position"].astype(np.float32)
    if len(positions) == 0:
        return np.empty((0, 3), dtype=np.float32)
    triangles = packing.triangles(geometry)
    sums = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    if len(triangles) > 0:
        pts = positions.astype(np.float64)[triangles]
        face_cross = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
        face_len = np.linalg.norm(face_cross, axis=1, keepdims=True)
        valid = face_len[:, 0] > 0.0
        face_normal = np.divide(face_cross, face_len, out=np.zeros_like(face_cross), where=valid[:, None])
        for corner in range(3):
            a = pts[:, (corner + 1) % 3] - pts[:, corner]
            b = pts[:, (corner + 2) % 3] - pts[:, corner]
            angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.einsum("ij,ij->i", a, b))
            np.add.at(sums, inverse[triangles[:, corner]], face_normal * (angle * valid)[:, None])
    lengths = np.linalg.norm(sums, axis=1, keepdims=True)
    unit = np.divide(sums, lengths, out=np.zeros_like(sums), where=lengths > 0.0)
    return unit[inverse].astype(np.float32)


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

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> outline_normals(g).point["outline_normal"][0].tolist()
    [0.0, 0.0, 1.0]
    """
    positions = geometry.point["position"].astype(np.float32)
    inverse = _position_groups(positions) if len(positions) > 0 else np.empty(0, dtype=np.int64)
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
