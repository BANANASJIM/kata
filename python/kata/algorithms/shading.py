"""Materials, normals, toon face shading, outlines, ambient occlusion."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Required, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import points_from, query, register
from kata.core.arguments import (
    AT_LEAST_ZERO,
    NonNegative,
    NonNegativeInt,
    Positive,
    PositiveInt,
    Range,
    UInt64,
    UnitInterval,
    Vec3,
    real,
)
from kata.core.material_schema import (
    ALPHA_MODES,
    BLEND_MODES,
    COMPARE_OPS,
    CULL_MODES,
    DRAW_KEYS,
    KATA_TOON_KEYS,
    MATERIAL_PREFIX,
    MAX_SHADOW_LAYERS,
    SHADOW_RECEIVE_KEYS,
    SHADOW_RECEIVE_MODES,
    SHADOW_TRANSITION_DEFAULTS,
    STENCIL_OPS,
    STENCIL_PASS_KEYS,
    STENCIL_STATE_KEYS,
    check_image_slot_path,
    check_keys,
    check_npr_fields,
    check_outline_and_rim,
)
from kata.core.value import Data, Geometry
from kata.kernels import materialx, native
from kata.kernels import normal_field as normal_field_kernel
from kata.kernels import normals as normals_kernel

_MAX_CREASE_ANGLE_DEG = 180.0
_CreaseAngle = Annotated[float, Range(ge=0, le=_MAX_CREASE_ANGLE_DEG)]
_Channels = float | Mapping[str, float] | Sequence[float]
_FadeWidth = Annotated[float | Mapping[str, float], AT_LEAST_ZERO]
_Spacing = Positive | tuple[Positive, Positive, Positive]
_HoldoutFraction = Annotated[float, Range(ge=0, lt=1)]
_FLOAT_MAX = float(np.finfo(np.float32).max)
_VEC2_DIM = 2
_VEC3_DIM = 3
_VEC4_DIM = 4
_NORM_EPS = 1e-12
_TANGENT_EPS = 1e-4
_ID_EXACT_POS_TOL = 1e-5
_ID_MATCH_BBOX_RATIO = 0.25
_ID_MATCH_MIN_NORMAL_DOT = 0.5
_MIN_HOLDOUT_SAMPLES = 5
_REGION_RESIDUAL_WARN_DEG = 15.0
_HOLDOUT_GAP_MULT = 2.0
_HOLDOUT_GAP_DEG = 5.0
_BACKFACING_WARN_RATIO = 0.05
_TRANSFER_BACKFACING_WARN_RATIO = 0.25
_DIST_SKIP_WARN_RATIO = 0.5
_MIN_FIELD_MAG_WARN = 0.35
_MIRROR_OFF_CENTER_FRAC = 0.05
_MIRROR_OFF_CENTER_MIN_M = 0.005
_FIELD_FAR_CELL_MULT = 0.85
_FIELD_FAR_RATIO_WARN = 0.1


class NormalFieldSpec(TypedDict, total=False):
    """Compact topology-independent spatial normal field produced by `shading.fit_normal_field`."""

    origin: Required[Sequence[float]]
    scale: Required[tuple[float, float, float]]
    centers: Required[Sequence[Sequence[float]]]
    coefficients: Required[Sequence[Sequence[float]]]
    bias: Sequence[float]
    linear: Sequence[Sequence[float]]
    mirror: bool


def _point_widths(raw: Sequence[float], n_points: int) -> NDArray[np.float32]:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (n_points,):
        message = f"widths array length ({len(arr)}) does not match point count ({n_points})"
        raise ValueError(message)
    return np.asarray(arr, dtype=np.float32)


def _resolve_outline_z_mapping(
    geometry: Geometry,
    z_offsets: Mapping[str, float],
    inverse: NDArray[np.intp],
) -> NDArray[np.float32]:
    if len(inverse) == 0:
        for name in z_offsets:
            selection.region_face_mask(geometry, name)
        return np.empty(0, dtype=np.float32)
    n_groups = int(inverse.max()) + 1
    sums = np.zeros(n_groups, dtype=np.float64)
    counts = np.zeros(n_groups, dtype=np.int64)
    face_of_corner = np.repeat(np.arange(len(geometry.face["size"])), geometry.face["size"])
    corner_points = geometry.corner["point"]
    for name, val in z_offsets.items():
        region_mask = selection.region_face_mask(geometry, name)
        pts = corner_points[region_mask[face_of_corner]]
        if len(pts) > 0:
            groups = np.unique(inverse[pts])
            sums[groups] += val
            counts[groups] += 1
    group_z = np.divide(sums, counts, out=np.zeros(n_groups, dtype=np.float64), where=counts > 0)
    return np.asarray(group_z[inverse], dtype=np.float32)


def _resolve_outline_z(
    geometry: Geometry,
    z_offsets: float | Mapping[str, float] | ArrayLike,
    inverse: NDArray[np.intp],
) -> NDArray[np.float32]:
    if isinstance(z_offsets, Mapping):
        return _resolve_outline_z_mapping(geometry, z_offsets, inverse)
    n_points = len(inverse)
    if isinstance(z_offsets, int | float | np.integer | np.floating):
        return np.full(n_points, np.float32(z_offsets), dtype=np.float32)
    arr = np.asarray(z_offsets, dtype=np.float64)
    if arr.shape != (n_points,):
        message = f"z_offsets array length ({len(arr)}) does not match point count ({n_points})"
        raise ValueError(message)
    if n_points == 0:
        return np.empty(0, dtype=np.float32)
    n_groups = int(inverse.max()) + 1
    sums = np.zeros(n_groups, dtype=np.float64)
    counts = np.zeros(n_groups, dtype=np.int64)
    np.add.at(sums, inverse, arr)
    np.add.at(counts, inverse, 1)
    group_z = sums / counts
    return np.asarray(group_z[inverse], dtype=np.float32)


def _resolve_blend_weight(blend_weight: float | ArrayLike | None, n_points: int) -> NDArray[np.float64] | float:
    if blend_weight is None:
        return 1.0
    if isinstance(blend_weight, float):
        return blend_weight
    arr = np.asarray(blend_weight, dtype=np.float64)
    if arr.shape != (n_points,):
        message = f"blend_weight array length ({len(arr)}) does not match point count ({n_points})"
        raise ValueError(message)
    return arr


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


def _check_open_pbr_image_slots(open_pbr: Mapping[str, Any]) -> None:
    for key, value in open_pbr.items():
        if isinstance(value, Mapping):
            check_image_slot_path(f"open_pbr.{key}", value.get("image", ""))


def _check_kata_toon_image_slots(node: Any, prefix: str = "kata_toon") -> None:
    if isinstance(node, Mapping):
        if "image" in node:
            check_image_slot_path(prefix, node["image"])
            return
        for key, value in node.items():
            _check_kata_toon_image_slots(value, f"{prefix}.{key}")
    elif isinstance(node, (list, tuple)):
        for index, item in enumerate(node):
            _check_kata_toon_image_slots(item, f"{prefix}[{index}]")


def _transition_number(fields: Mapping[str, Any], key: str) -> float | None:
    """Give the number as the shader holds it, in float32, or None where a texture gives it."""
    value = fields.get(key, SHADOW_TRANSITION_DEFAULTS[key])
    if isinstance(value, Mapping) and "image" in value:
        return None
    label = f"kata_toon.shadow_transition.{key}"
    with np.errstate(over="ignore"):
        number = float(np.float32(real(value, label)))
    if not math.isfinite(number):
        message = f"{label} must be finite in float32, got {value!r}"
        raise ValueError(message)
    return number


def _check_shadow_transition(fields: Any) -> None:
    label = "kata_toon.shadow_transition"
    if not isinstance(fields, Mapping):
        message = f"{label} must be a mapping, got {type(fields).__name__}"
        raise TypeError(message)
    check_keys(label, fields, frozenset(SHADOW_TRANSITION_DEFAULTS))
    for key in ("width", "grazing_width"):
        width = _transition_number(fields, key)
        if width is not None and width <= 0.0:
            message = f"{label}.{key} must be positive, got {width:g}"
            raise ValueError(message)
    # A textured end can hold anything in 0..1, so the other end only has to leave it room.
    start, end = _transition_number(fields, "horizontal_start"), _transition_number(fields, "horizontal_end")
    start, end = 0.0 if start is None else start, 1.0 if end is None else end
    if not 0.0 <= start < end <= 1.0:
        message = f"{label} needs 0 <= horizontal_start < horizontal_end <= 1, got {start:g} and {end:g}"
        raise ValueError(message)


def _check_parallax(fields: Any) -> None:
    label = "kata_toon.parallax"
    known = isinstance(fields, Mapping) and "depth" in fields and fields.keys() <= {"depth", "height"}
    if not known or not isinstance(fields.get("height", {}), Mapping):
        message = (
            f'{label} needs a depth, as {{"depth": 0.1}}, and may have a height map, as "height": '
            f'{{"image": "image/<name>"}}; got {fields!r}'
        )
        raise ValueError(message)
    depth = real(fields["depth"], f"{label}.depth")
    if not 0.0 <= depth <= 1.0:
        message = f"{label}.depth is a share of the width of the picture, 0 to 1, got {depth:g}"
        raise ValueError(message)


def _check_reference_frame(name: Any) -> None:
    if not isinstance(name, str) or not name.strip():
        message = f"kata_toon.reference_frame must name a frame, got {name!r}"
        raise ValueError(message)


def _check_stencil_state(label: str, state: Mapping[str, Any], allowed: frozenset[str]) -> None:
    check_keys(label, state, allowed)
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
    _check_stencil_state("draw.stencil", stencil, STENCIL_STATE_KEYS | {"passes"})
    passes = stencil.get("passes")
    if passes is not None:
        if not isinstance(passes, Mapping):
            message = f"draw.stencil.passes must be a mapping, got {type(passes).__name__}"
            raise TypeError(message)
        for pass_id, cfg in passes.items():
            if not isinstance(cfg, Mapping):
                message = f"draw.stencil.passes.{pass_id} must be a mapping, got {type(cfg).__name__}"
                raise TypeError(message)
            label = f"draw.stencil.passes.{pass_id}"
            _check_stencil_state(label, cfg, STENCIL_PASS_KEYS)
            opacity = real(cfg.get("opacity", 1.0), f"{label}.opacity")
            if not 0.0 <= opacity <= 1.0:
                message = f"{label}.opacity must be in [0, 1], got {opacity:g}"
                raise ValueError(message)
            depth_compare = cfg.get("depth_compare")
            if depth_compare is not None and depth_compare not in COMPARE_OPS:
                message = f"{label}.depth_compare must be one of {sorted(COMPARE_OPS)}, got {depth_compare!r}"
                raise ValueError(message)
            cull = cfg.get("cull")
            if cull is not None and cull not in CULL_MODES:
                message = f"{label}.cull must be one of {sorted(CULL_MODES)}, got {cull!r}"
                raise ValueError(message)
            blend_mode = cfg.get("blend_mode")
            if blend_mode is not None and blend_mode not in BLEND_MODES:
                message = f"{label}.blend_mode must be one of {sorted(BLEND_MODES)}, got {blend_mode!r}"
                raise ValueError(message)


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
        check_keys("draw.receive_shadow", receive_shadow, SHADOW_RECEIVE_KEYS)
        layer = receive_shadow.get("layer")
        if layer is not None and (
            not isinstance(layer, int) or isinstance(layer, bool) or not 0 <= layer < MAX_SHADOW_LAYERS
        ):
            message = f"draw.receive_shadow.layer must be an int in 0..{MAX_SHADOW_LAYERS}, got {layer!r}"
            raise ValueError(message)
        mode = receive_shadow.get("mode")
        if mode is not None and mode not in SHADOW_RECEIVE_MODES:
            message = f"draw.receive_shadow.mode must be one of {sorted(SHADOW_RECEIVE_MODES)}, got {mode!r}"
            raise ValueError(message)
        return
    message = f"draw.receive_shadow must be a bool, number, or mapping, got {type(receive_shadow).__name__}"
    raise ValueError(message)


def _check_draw(draw: Mapping[str, Any]) -> None:
    check_keys("draw", draw, DRAW_KEYS)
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


def _polygon_corner_data(geometry: Geometry) -> normals_kernel.CornerData:
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    sizes = np.asarray(geometry.face.get("size", ()), dtype=np.int64)
    positions = np.asarray(geometry.point["position"], dtype=np.float64)
    return normals_kernel.polygon_corner_data(positions, corner_pts, sizes)


def _smooth_outline_normals(geometry: Geometry, inverse: NDArray[np.intp]) -> NDArray[np.float32]:
    if len(inverse) == 0:
        return np.empty((0, _VEC3_DIM), dtype=np.float32)
    data = _polygon_corner_data(geometry)
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    unit, _ = normals_kernel.smooth_group_normals(data.weighted, inverse[corner_pts], int(inverse.max()) + 1)
    return np.asarray(unit[inverse], dtype=np.float32)


@dataclass(frozen=True, slots=True)
class _TransferOptions:
    blend: float
    field: normal_field_kernel.ParsedNormalField | None
    smooth_iters: int
    max_distance_m: float | None
    falloff_m: float
    radial_center: NDArray[np.float64] | None
    radial_axes: NDArray[np.float64] | None
    min_dot: float | None
    min_dot_softness: float
    crease_angle_deg: float | None
    transfer_flow: bool
    flow_up_axis: NDArray[np.float64]
    transfer_tangent: bool
    write_outline: bool


def _proxy_source_corner_tangents(
    proxy: Geometry,
    proxy_vert_normals: NDArray[np.float64],
    flow_up_axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Resolve proxy corner tangents: proxy tangent (+ flow) -> proxy UV flow derivative -> analytic meridian."""
    proxy_pos = np.asarray(proxy.point["position"], dtype=np.float64)
    proxy_corners = np.asarray(proxy.corner["point"], dtype=np.intp)
    proxy_sizes = np.asarray(proxy.face["size"], dtype=np.int64)
    proxy_corner_n = proxy_vert_normals[proxy_corners]
    if "tangent" in proxy.corner:
        tan = np.asarray(proxy.corner["tangent"], dtype=np.float64)
        t_unit = normals_kernel.orthogonalize_tangents(tan[:, :_VEC3_DIM], proxy_corner_n, flow_up_axis)
        if "flow" in proxy.corner:
            flow = np.asarray(proxy.corner["flow"], dtype=np.float64)
            has_flow = np.linalg.norm(flow, axis=1) > _NORM_EPS
            if bool(has_flow.any()):
                if tan.ndim == _VEC2_DIM and tan.shape[1] >= _VEC4_DIM:
                    hand = np.where(np.abs(tan[:, 3]) >= _TANGENT_EPS, np.sign(tan[:, 3]), 1.0)
                else:
                    hand = np.ones(len(tan), dtype=np.float64)
                b_unit = np.cross(proxy_corner_n, t_unit) * hand[:, None]
                flow_t = t_unit * flow[:, 0:1] + b_unit * flow[:, 1:2]
                raw_t = np.where(has_flow[:, None], flow_t, t_unit)
                return normals_kernel.orthogonalize_tangents(raw_t, proxy_corner_n, flow_up_axis)
        return t_unit
    if "uv" in proxy.corner:
        uv = np.asarray(proxy.corner["uv"], dtype=np.float64)
        e_u, e_v = normals_kernel.uv_corner_basis(proxy_pos, proxy_corners, proxy_sizes, uv)
        if "flow" in proxy.corner:
            flow = np.asarray(proxy.corner["flow"], dtype=np.float64)
            # Match hybrid.wgsl: basis() uses (+dP/du, -dP/dv) for top-left glTF UVs.
            raw_t = e_u * flow[:, 0:1] - e_v * flow[:, 1:2]
        else:
            ev_ok = np.linalg.norm(e_v, axis=1) > _NORM_EPS
            raw_t = np.where(ev_ok[:, None], e_v, e_u)
        return normals_kernel.orthogonalize_tangents(raw_t, proxy_corner_n, flow_up_axis)
    return normals_kernel.analytic_meridian_tangent(proxy_corner_n, flow_up_axis)


def _match_id_order(geom_ids: NDArray[np.uint64], proxy_ids: NDArray[np.uint64]) -> NDArray[np.intp] | None:
    if len(proxy_ids) != len(geom_ids):
        return None
    if np.array_equal(proxy_ids, geom_ids):
        return np.arange(len(geom_ids), dtype=np.intp)
    if len(np.unique(proxy_ids)) == len(proxy_ids) and np.array_equal(np.sort(proxy_ids), np.sort(geom_ids)):
        return np.asarray(packing.id_rows(proxy_ids, geom_ids), dtype=np.intp)
    return None


def _id_matched_proxy_fields(  # noqa: PLR0913
    order: NDArray[np.intp],
    distances: NDArray[np.float64],
    *,
    proxy_vert_normals: NDArray[np.float64],
    proxy_corner_t: NDArray[np.float64] | None,
    proxy_corners: NDArray[np.intp],
    n_proxy_verts: int,
    geom_corners: NDArray[np.intp],
    opts: _TransferOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    corner_t = None
    if proxy_corner_t is not None:
        fallback_t = normals_kernel.analytic_meridian_tangent(proxy_vert_normals, opts.flow_up_axis)
        proxy_vert_t = normals_kernel.authored_vertex_normals(proxy_corner_t, proxy_corners, n_proxy_verts, fallback_t)
        corner_t = np.asarray(proxy_vert_t[order][geom_corners], dtype=np.float64)
    return np.asarray(proxy_vert_normals[order], dtype=np.float64), distances, corner_t


def _external_proxy_fields(
    geometry: Geometry,
    proxy: Geometry,
    opts: _TransferOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    geom_pos = np.asarray(geometry.point["position"], dtype=np.float64)
    geom_corners = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    proxy_pos_f32 = np.asarray(proxy.point["position"], dtype=np.float32)
    proxy_pos = proxy_pos_f32.astype(np.float64)
    proxy_corners = np.asarray(proxy.corner["point"], dtype=np.intp)
    proxy_sizes = np.asarray(proxy.face["size"], dtype=np.int64)
    proxy_inv = normals_kernel.position_groups(proxy_pos_f32)
    proxy_smooth = normals_kernel.welded_unit_vertex_normals(proxy_pos, proxy_corners, proxy_sizes, proxy_inv)

    authored_col = (
        "shading_normal" if "shading_normal" in proxy.corner else ("normal" if "normal" in proxy.corner else None)
    )
    authored_corners = (
        normals_kernel.sanitize_corner_normals(
            np.asarray(proxy.corner[authored_col], dtype=np.float64), proxy_corners, proxy_smooth
        )
        if authored_col is not None
        else None
    )
    proxy_vert_normals = (
        normals_kernel.authored_vertex_normals(authored_corners, proxy_corners, len(proxy_pos), proxy_smooth)
        if authored_corners is not None
        else proxy_smooth
    )
    need_tangent = opts.transfer_flow or opts.transfer_tangent
    proxy_corner_t = (
        _proxy_source_corner_tangents(proxy, proxy_vert_normals, opts.flow_up_axis) if need_tangent else None
    )

    order = _match_id_order(
        np.asarray(geometry.point["id"], dtype=np.uint64),
        np.asarray(proxy.point["id"], dtype=np.uint64),
    )
    id_dists = (
        np.asarray(np.linalg.norm(geom_pos - proxy_pos[order], axis=1), dtype=np.float64) if order is not None else None
    )
    if (
        order is not None
        and id_dists is not None
        and (len(id_dists) == 0 or float(id_dists.max()) <= _ID_EXACT_POS_TOL)
    ):
        return _id_matched_proxy_fields(
            order,
            id_dists,
            proxy_vert_normals=proxy_vert_normals,
            proxy_corner_t=proxy_corner_t,
            proxy_corners=proxy_corners,
            n_proxy_verts=len(proxy_pos),
            geom_corners=geom_corners,
            opts=opts,
        )

    proxy_tris = np.ascontiguousarray(packing.triangles(proxy), dtype=np.uint32)
    proxy_mesh = {"positions": np.ascontiguousarray(proxy_pos_f32, dtype=np.float32), "indices": proxy_tris}
    query_pts = np.ascontiguousarray(geometry.point["position"], dtype=np.float32)
    hits = native.closest_points(proxy_mesh, query_pts, np.arange(len(proxy_tris), dtype=np.uint32))
    tri_idx = np.asarray(hits["triangle"], dtype=np.intp)
    bary = np.asarray(hits["barycentric"], dtype=np.float64)
    distances = np.asarray(hits["distance"], dtype=np.float64)
    interp_smooth = normals_kernel.interpolate_proxy_normals(proxy_pos, proxy_tris, proxy_smooth, tri_idx, bary)
    if authored_corners is not None:
        tri_corner_idx = packing.fan(np.arange(len(authored_corners), dtype=np.intp), proxy.face["size"])
        interp_n = normals_kernel.interpolate_proxy_corner_normals(
            proxy_pos, proxy_tris, authored_corners[tri_corner_idx], tri_idx, bary
        )
    else:
        interp_n = interp_smooth

    if order is not None and id_dists is not None:
        # Guard against unrelated or rotated meshes sharing default 0..N-1 IDs while keeping smooth morphs on ID match.
        closest_pos = np.einsum("ni,nij->nj", bary, proxy_pos[proxy_tris[tri_idx]])
        offset_from_closest = np.linalg.norm(proxy_pos[order] - closest_pos, axis=1)
        geom_diag = float(np.linalg.norm(geom_pos.max(axis=0) - geom_pos.min(axis=0)))
        proxy_diag = float(np.linalg.norm(proxy_pos.max(axis=0) - proxy_pos.min(axis=0)))
        scale = max(geom_diag, proxy_diag, _ID_EXACT_POS_TOL)
        mean_geo_dot = float(np.mean(np.einsum("ij,ij->i", proxy_smooth[order], interp_smooth)))
        mean_n_dot = float(np.mean(np.einsum("ij,ij->i", proxy_vert_normals[order], interp_n)))
        if (
            float(offset_from_closest.mean()) <= _ID_MATCH_BBOX_RATIO * scale
            and mean_geo_dot >= _ID_MATCH_MIN_NORMAL_DOT
            and mean_n_dot >= _ID_MATCH_MIN_NORMAL_DOT
        ):
            return _id_matched_proxy_fields(
                order,
                id_dists,
                proxy_vert_normals=proxy_vert_normals,
                proxy_corner_t=proxy_corner_t,
                proxy_corners=proxy_corners,
                n_proxy_verts=len(proxy_pos),
                geom_corners=geom_corners,
                opts=opts,
            )

    corner_t = None
    if proxy_corner_t is not None:
        tri_corner_idx = packing.fan(np.arange(len(proxy_corner_t), dtype=np.intp), proxy.face["size"])
        vert_t = normals_kernel.interpolate_proxy_corner_tangents(
            proxy_corner_t[tri_corner_idx], tri_idx, bary, interp_n, opts.flow_up_axis
        )
        corner_t = np.asarray(vert_t[geom_corners], dtype=np.float64)
    return interp_n, distances, corner_t


def _proxy_normals_and_tangents(
    geometry: Geometry,
    proxy: Geometry | None,
    geom_inverse: NDArray[np.intp],
    opts: _TransferOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    if proxy is not None:
        return _external_proxy_fields(geometry, proxy, opts)
    geom_pos = np.asarray(geometry.point["position"], dtype=np.float64)
    geom_corners = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    geom_sizes = np.asarray(geometry.face.get("size", ()), dtype=np.int64)
    base_smooth = normals_kernel.welded_unit_vertex_normals(geom_pos, geom_corners, geom_sizes, geom_inverse)
    need_tangent = opts.transfer_flow or opts.transfer_tangent

    if opts.field is not None:
        field_n, distances = normal_field_kernel.evaluate_normal_field(geom_pos, opts.field, base_smooth)
        corner_t = (
            normals_kernel.analytic_meridian_tangent(field_n[geom_corners], opts.flow_up_axis) if need_tangent else None
        )
        return field_n, distances, corner_t

    if opts.radial_center is not None:
        axes = np.ones(_VEC3_DIM, dtype=np.float64) if opts.radial_axes is None else opts.radial_axes
        radial_n, distances = normals_kernel.radial_vertex_normals(geom_pos, opts.radial_center, axes, base_smooth)
        corner_t = (
            normals_kernel.analytic_meridian_tangent(radial_n[geom_corners], opts.flow_up_axis)
            if need_tangent
            else None
        )
        return radial_n, distances, corner_t

    smoothed_pos = normals_kernel.laplacian_smooth_groups(
        geom_pos, geom_corners, geom_sizes, geom_inverse, opts.smooth_iters
    )
    distances = np.asarray(np.linalg.norm(geom_pos - smoothed_pos, axis=1), dtype=np.float64)
    proxy_n = normals_kernel.welded_unit_vertex_normals(
        smoothed_pos, geom_corners, geom_sizes, geom_inverse, fallback=base_smooth
    )
    corner_t = (
        normals_kernel.analytic_meridian_tangent(proxy_n[geom_corners], opts.flow_up_axis) if need_tangent else None
    )
    return proxy_n, distances, corner_t


@register(id="material_from_mtlx")
def material_from_mtlx(
    *,
    mtlx: str,
    name: str | None = None,
    image_prefix: str = "image/",
) -> tuple[Data, dict[str, Any]]:
    """Load a MaterialX material (`.mtlx` text), such as a leather preset from a Library.

    Convert an `.mtlx` XML text (typically from a Library preset asset) into a structured material Data value.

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


@register(id="material_set", slot_parameters={"open_pbr": "image", "kata_toon": "image"})
def material_set(
    material: Data | None = None,
    *,
    open_pbr: Mapping[str, Any] | None = None,
    kata_toon: Mapping[str, Any] | None = None,
    draw: Mapping[str, Any] | None = None,
) -> Data:
    """Make or change a material: color, roughness, textures, toon shading, outline (`open_pbr`, `kata_toon`, `draw`).

    Setting a field to None removes it. Texture bindings in `open_pbr` and `kata_toon` are dicts
    `{"image": "image/<name>", "texcoord": 0, "component": "r"|"g"|"b"|"a", "factor": ..., "scale": ...,
    "sampler": {...}}`.
    - `open_pbr`: MaterialX OpenPBR Surface inputs (e.g. `base_color`, `base_weight`, `base_metalness`,
      `specular_weight`, `specular_color`, `specular_roughness`, `specular_ior`, `coat_weight`, `coat_roughness`,
      `fuzz_weight`, `fuzz_color`, `fuzz_roughness`, `subsurface_weight`, `subsurface_color`, `emission_color`,
      `emission_luminance`, `geometry_opacity`, `geometry_normal`). For glTF anisotropy, a planar
      `geometry_tangent` of `[cos(angle), sin(angle), 0]` sets the rotation in the texture tangent frame.
    - `kata_toon`: `shade_color`, `mid_color`, `shading_shift`, `shading_toony`, `gi_equalization`, `matcap`,
      `matcap_mask`, `matcap_blend` (`"add"|"multiply"|"screen"`), `occlusion`, `occlusion_shadow_bias`,
      `rim: {"color": [r,g,b] | {"image": "image/<name>", "factor": [r,g,b]}, "lighting_mix", "fresnel_power",
      "lift", "depth_width_px", "depth_threshold"}`, `outline: {"mode": "none"|"hull", "width", "width_texture",
      "min_width_px", "max_width_px", "unit": "screen_ratio"|"world_mm", "color", "base_color_mix", "lighting_mix",
      "recess"}`,
      `uv_animation: {"mask", "scroll_x", "scroll_y", "rotation"}`, `parallax: {"depth", "height"?}`,
      `ramp: {"stops": [{"at": float, "color": "shade"|"mid"|"base"|[r,g,b]|{"multiply": [r,g,b]}, "cool": ...}],
      "interpolation": "linear"|"smooth"|"step", "rows": {"<id>": {"stops": [...], "interpolation": ...}}}`
      (selected by `ramp_id`, or overridden by a 2D `ramp_texture` LUT with `ramp_row_count` rows),
      `shadow_threshold`, `shadow_threshold_mask`, `shadow_transition: {"width", "grazing_width",
      "horizontal_start", "horizontal_end"}`, `reference_frame`, and
      `specular_band: {"strength", "width", "shift", "color", "sharpness", "secondary_strength",
      "secondary_width", "secondary_shift", "secondary_color", "secondary_sharpness", "tangent_axis",
      "shadow_gain", "view_pitch_clamp"}`.
      Set `outline.mode` to `"hull"` to draw an outline. Its non-negative `width` measures millimetres
      in `"world_mm"` or a fraction of the viewport height in `"screen_ratio"`. A `width_texture` multiplies
      this width using the green channel by default. Rim and outline RGB channels and `lighting_mix` are
      in [0, 1], and `rim.fresnel_power` is non-negative.
      `parallax` sinks the base colour picture below the surface, so that the pattern of an iris moves as the view
      turns: `{"depth": 0.1}` puts the middle of the picture a tenth of its width deep, with its edge on the surface.
      An iris looks right from about 0.05 to 0.15, and 0 turns it off. `height` is a map from 0, that deep, to 1, on the
      surface, in place of that bowl. It shows with the `hybrid` shader. Every export says that other programs show the
      picture flat; OpenUSD carries the values for Kata to read back.
      `reference_frame` names the entry of the render look's `frames` that `shadow_threshold` measures the light in;
      without it the map follows the camera. The map is painted for light from the frame's right, and light from its
      left samples it at `(1 - u, v)`, so its UV chart (`texcoord` 1 by convention) must be mirror-symmetric about
      `u = 0.5`. `shadow_transition` widens the shadow edge from `width` in side light to `grazing_width` near front,
      back and steep light, and fades the map in as the horizontal length of the unit light direction goes from
      `horizontal_start` to `horizontal_end`. Both widths must be positive, and
      `0 <= horizontal_start < horizontal_end <= 1`, counting the default of the one left out (0.15 and 0.85).
    - `draw`: `alpha_mode` (`"opaque"|"mask"|"blend"`), `alpha_cutoff`, `blend_mode`
      (`"alpha"|"multiply"|"add"|"premultiplied"`), `double_sided`, `render_queue`, `depth_write`,
      `stencil: {"ref", "read_mask", "write_mask", "compare", "pass_op", "fail_op", "depth_fail_op", "passes"}`
      (`passes: {"<pass id>": {...}}` overrides those fields for one extra shader pass, plus `enabled`, `opacity`
      in 0..1, and optional `depth_compare`, `cull` (`"none"|"front"|"back"`), and `blend_mode` overrides;
      where the pass can cover a pixel twice, a `pass_op` that changes the tested bits blends it once),
      `cast_shadow` (`bool | int | [layer_idx]`),
      `receive_shadow` (`bool | float | {"layer", "weight", "radius", "bias", "mode": "mix"|"ramp"}`).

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
    check_keys("kata_toon", merged_toon, KATA_TOON_KEYS)
    check_outline_and_rim(merged_toon)
    check_npr_fields(merged_toon)
    _check_kata_toon_image_slots(merged_toon)
    if "shadow_transition" in merged_toon:
        _check_shadow_transition(merged_toon["shadow_transition"])
    if "parallax" in merged_toon:
        _check_parallax(merged_toon["parallax"])
    if "reference_frame" in merged_toon:
        _check_reference_frame(merged_toon["reference_frame"])
    _check_draw(merged_draw)
    return Data({"open_pbr": merged_pbr, "kata_toon": merged_toon, "draw": merged_draw})


@register(id="assign_material", slot_parameters={"material": None})
def assign_material(
    geometry: Geometry,
    *,
    material: str,
    faces: Any = None,
    region: str | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Give a mesh, or chosen faces of it such as the sole of a shoe, a material of its own.

    Assign a `material/<name>` slot path to all faces, chosen faces (stable IDs or names), or a named region.

    Stores the unique material slot list in `whole["materials"]` and per-face `uint16` indices in `face["material"]`.
    Pair with `material_set` (structured `open_pbr`, `kata_toon`, `draw` slots) or `material_from_mtlx`.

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
        mask = selection.region_face_mask(geometry, region)
    else:
        rows, missing = selection.lookup_ids(
            geometry.face["id"],
            selection.face_ids(geometry, faces),
            name="faces",
            allow_missing=True,
            allow_out_of_range=True,
            allow_scalar=True,
        )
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
    widths: Annotated[_Channels, AT_LEAST_ZERO] | None = None,
    z_offsets: Annotated[_Channels, Range(ge=-_FLOAT_MAX, le=_FLOAT_MAX)] | None = None,
) -> Geometry:
    """Set the direction and width of the black outline of a toon shader, without gaps at hard edges.

    Bake angle-weighted normals welded across equal positions into `point["outline_normal"]`.

    They give an outline its direction, and with `widths` its thickness at each point.
    `widths` accepts:
    - a non-negative finite scalar float applied uniformly to all points,
    - a mapping `{region_name: multiplier}` where the smallest multiplier wins across shared points and equal
      welded 3D positions (defaulting to `1.0` elsewhere), or
    - a per-point 1D non-negative finite float array/sequence of length `len(geometry.point["id"])`, welded
      across coincident seam positions via `min` so tips smoothly taper `point["outline_width"] -> 0.0`.
    `z_offsets` writes signed depth bias in meters to `point["outline_z"]` from a scalar float, a
    `{region_name: offset}` mapping (averaged across overlapping assigned regions, `0.0` elsewhere), or a
    per-point 1D finite float array/sequence (welded across coincident seam positions via mean). Positive offsets
    recess the hull away from the camera. Omit `z_offsets` to keep the existing offsets.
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
        if isinstance(widths, Mapping):
            if len(positions) == 0:
                for name in widths:
                    selection.region_face_mask(geometry, name)
                updates["outline_width"] = np.empty(0, dtype=np.float32)
            else:
                group_widths = np.full(int(inverse.max()) + 1, np.inf, dtype=np.float32)
                face_of_corner = np.repeat(np.arange(len(geometry.face["size"])), geometry.face["size"])
                corner_points = geometry.corner["point"]
                for name, width in widths.items():
                    region_mask = selection.region_face_mask(geometry, name)
                    pts = corner_points[region_mask[face_of_corner]]
                    np.minimum.at(group_widths, inverse[pts], np.float32(width))
                group_widths[np.isinf(group_widths)] = np.float32(1.0)
                updates["outline_width"] = group_widths[inverse]
        elif isinstance(widths, float):
            updates["outline_width"] = np.full(len(positions), np.float32(widths), dtype=np.float32)
        else:
            per_point = _point_widths(widths, len(positions))
            if len(positions) == 0:
                updates["outline_width"] = np.empty(0, dtype=np.float32)
            else:
                group_widths = np.full(int(inverse.max()) + 1, np.inf, dtype=np.float32)
                np.minimum.at(group_widths, inverse, per_point)
                updates["outline_width"] = group_widths[inverse]
    if z_offsets is not None:
        updates["outline_z"] = _resolve_outline_z(geometry, z_offsets, inverse)
    return geometry.replace(point=updates)


@register(id="recompute_normals")
def recompute_normals(
    geometry: Geometry,
    *,
    angle_deg: _CreaseAngle | None = None,
    weld: bool = True,
) -> Geometry:
    """Fix shading that looks faceted or wrong: recompute the normals, smooth or with hard edges above an angle.

    Recompute unit `float32` `corner["normal"]` from polygon positions using corner-angle-weighted normals.

    When `angle_deg` is None (or 180.0), averages across all incident faces of each vertex (or welded equal-position
    group when `weld=True`). When `angle_deg` is in `[0.0, 180.0]`, splits creases by accumulating only incident faces
    whose face normal satisfies `dot(n_f, n_g) >= cos(radians(angle_deg))` (always including `f` itself).
    See also: `mesh.vertex_normals`, `shading.transfer_proxy_normals`, `shading.outline_normals`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> recompute_normals(g).corner["normal"][0].tolist()
    [0.0, 0.0, 1.0]
    """
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    if len(corner_pts) == 0:
        return geometry.replace(corner={"normal": np.empty((0, _VEC3_DIM), dtype=np.float32)})
    data = _polygon_corner_data(geometry)
    if angle_deg == 0.0:
        return geometry.replace(corner={"normal": normals_kernel.finalize_corner_normals(data.face_normal, data)})

    positions = np.asarray(geometry.point["position"], dtype=np.float32)
    if weld:
        inverse = normals_kernel.position_groups(positions)
        groups = inverse[corner_pts]
        n_groups = int(inverse.max()) + 1
    else:
        groups = corner_pts
        n_groups = len(positions)

    if angle_deg is None or angle_deg == _MAX_CREASE_ANGLE_DEG:
        unit, _ = normals_kernel.smooth_group_normals(data.weighted, groups, n_groups)
        return geometry.replace(corner={"normal": normals_kernel.finalize_corner_normals(unit[groups], data)})
    normals = normals_kernel.crease_corner_normals(data, groups, math.cos(math.radians(angle_deg)))
    return geometry.replace(corner={"normal": normals})


def _base_corner_normals(
    geometry: Geometry,
    inverse: NDArray[np.intp],
    *,
    crease_angle_deg: float | None = None,
) -> NDArray[np.float32]:
    if "shading_normal" in geometry.corner:
        return np.asarray(geometry.corner["shading_normal"], dtype=np.float32)
    if "normal" in geometry.corner:
        return np.asarray(geometry.corner["normal"], dtype=np.float32)
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    data = _polygon_corner_data(geometry)
    if crease_angle_deg is not None and crease_angle_deg < _MAX_CREASE_ANGLE_DEG:
        if crease_angle_deg == 0.0:
            return normals_kernel.finalize_corner_normals(data.face_normal, data)
        return normals_kernel.crease_corner_normals(data, inverse[corner_pts], math.cos(math.radians(crease_angle_deg)))
    unit, _ = normals_kernel.smooth_group_normals(data.weighted, inverse[corner_pts], int(inverse.max()) + 1)
    return normals_kernel.finalize_corner_normals(unit[inverse[corner_pts]], data)


def _geometric_corner_normals(geometry: Geometry, data: normals_kernel.CornerData) -> NDArray[np.float64]:
    if "normal" in geometry.corner:
        return np.asarray(geometry.corner["normal"], dtype=np.float64)
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    unit, _ = normals_kernel.smooth_group_normals(data.weighted, corner_pts, len(geometry.point["position"]))
    return normals_kernel.finalize_corner_normals(unit[corner_pts], data).astype(np.float64)


def _unwrap_normal_field(field: Data | NormalFieldSpec | None) -> normal_field_kernel.ParsedNormalField | None:
    if field is None:
        return None
    if isinstance(field, Data):
        raw = field.value
        if not isinstance(raw, Mapping):
            message = f"field Data.value must be a mapping, got {type(raw).__name__}"
            raise TypeError(message)
        return normal_field_kernel.parse_normal_field(raw)
    return normal_field_kernel.parse_normal_field(field)


def _validate_proxy_source(
    proxy: Geometry | None,
    field: Data | NormalFieldSpec | None,
    radial_center: Sequence[float] | None,
    radial_axes: Sequence[float] | None,
) -> normal_field_kernel.ParsedNormalField | None:
    given = [
        name for name, val in (("proxy", proxy), ("field", field), ("radial_center", radial_center)) if val is not None
    ]
    if len(given) > 1:
        message = f"give at most one of proxy, field, or radial_center, got {', '.join(given)}"
        raise ValueError(message)
    if radial_axes is not None and radial_center is None:
        message = "radial_axes requires radial_center"
        raise ValueError(message)
    if proxy is not None:
        if not isinstance(proxy, Geometry):
            message = f"proxy must be a Geometry or None, got {type(proxy).__name__}"
            raise TypeError(message)
        if not packing.has_faces(proxy):
            message = "proxy geometry must have at least one face"
            raise ValueError(message)
    return _unwrap_normal_field(field)


def _validate_transfer_options(  # noqa: PLR0913
    geometry: Geometry,
    proxy: Geometry | None,
    *,
    field: Data | NormalFieldSpec | None,
    blend: float,
    smooth_iters: int,
    max_distance_m: float | None,
    falloff_m: float,
    radial_center: Sequence[float] | None,
    radial_axes: Sequence[float] | None,
    min_dot: float | None,
    min_dot_softness: float,
    crease_angle_deg: float | None,
    transfer_flow: bool,
    flow_up_axis: Sequence[float],
    transfer_tangent: bool,
    write_outline: bool,
) -> _TransferOptions:
    axis = np.asarray(flow_up_axis, dtype=np.float64)
    if float(np.linalg.norm(axis)) <= _NORM_EPS:
        message = "flow_up_axis must be nonzero"
        raise ValueError(message)
    parsed_field = _validate_proxy_source(proxy, field, radial_center, radial_axes)
    if bool(transfer_flow) and "uv" not in geometry.corner and len(geometry.corner.get("point", ())) > 0:
        message = "transfer_flow requires corner['uv'] on geometry; pass transfer_tangent=True for 3D tangents"
        raise ValueError(message)
    return _TransferOptions(
        blend=blend,
        field=parsed_field,
        smooth_iters=smooth_iters,
        max_distance_m=max_distance_m,
        falloff_m=falloff_m,
        radial_center=None if radial_center is None else np.asarray(radial_center, dtype=np.float64),
        radial_axes=None if radial_axes is None else np.asarray(radial_axes, dtype=np.float64),
        min_dot=min_dot,
        min_dot_softness=min_dot_softness,
        crease_angle_deg=crease_angle_deg,
        transfer_flow=transfer_flow,
        flow_up_axis=axis,
        transfer_tangent=transfer_tangent,
        write_outline=write_outline,
    )


def _transfer_report(
    stats: tuple[int, float, float, float],
    opts: _TransferOptions,
    *,
    warnings: Sequence[str] = (),
) -> dict[str, Any]:
    updated_corners, mean_deg, max_deg, backfacing_ratio = stats
    report: dict[str, Any] = {
        "updated_corners": updated_corners,
        "mean_angle_deg": mean_deg,
        "max_angle_deg": max_deg,
        "backfacing_ratio": backfacing_ratio,
        "wrote_outline": opts.write_outline,
        "warnings": list(warnings),
    }
    if opts.transfer_flow:
        report["wrote_flow"] = True
    if opts.transfer_tangent:
        report["wrote_tangent"] = True
    return report


def _resolve_face_mask(
    geometry: Geometry,
    *,
    faces: Any,
    region: str | None,
) -> NDArray[np.bool_]:
    n_faces = len(geometry.face.get("size", ()))
    if region is not None:
        return selection.region_face_mask(geometry, region)
    rows, _ = selection.lookup_ids(
        geometry.face["id"],
        selection.face_ids(geometry, faces),
        name="faces",
        label="face",
        allow_empty=True,
    )
    mask = np.zeros(n_faces, dtype=bool)
    mask[rows] = True
    return mask


def _surface_fade_ramp(geometry: Geometry, seed_face_mask: NDArray[np.bool_], width_m: float) -> NDArray[np.float64]:
    """Smooth `[0, 1]` geodesic ramp from `0` on `seed_face_mask` to `1` at distance `width_m`."""
    tri_faces = packing.triangle_faces(geometry)
    tri_indices = np.flatnonzero(seed_face_mask[tri_faces]).tolist()
    if not tri_indices:
        return np.ones(len(geometry.point["id"]), dtype=np.float64)
    weights, _ = native.soft_select(
        packing.selection_mesh(geometry),
        {"faces": tri_indices, "extent": float(width_m), "falloff": [0.0, 1.0], "geodesic": True},
    )
    return np.asarray(1.0 - np.clip(weights.astype(np.float64), 0.0, 1.0), dtype=np.float64)


def _validate_empty_transfer_masks(  # noqa: PLR0913
    geometry: Geometry,
    *,
    ids: Any,
    region: str | None,
    faces: Any,
    weights: Any,
    fade_m: float | Mapping[str, float],
) -> None:
    if faces is not None:
        _resolve_face_mask(geometry, faces=faces, region=None)
    elif ids is not None or region is not None or weights is not None:
        selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
    if isinstance(fade_m, Mapping):
        for reg_name in fade_m:
            selection.region_face_mask(geometry, reg_name)


def _apply_region_fade_map(
    geometry: Geometry,
    fade_map: Mapping[str, float],
    corner_w: NDArray[np.float64],
    vert_w: NDArray[np.float64],
) -> None:
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    face_of = np.repeat(np.arange(len(sizes), dtype=np.intp), sizes)
    n_pts = len(geometry.point["id"])
    for reg_name, width_m in fade_map.items():
        reg_faces = selection.region_face_mask(geometry, reg_name)
        reg_corners = reg_faces[face_of]
        corner_w[reg_corners] = 0.0
        if width_m > 0.0 and bool(reg_faces.any()) and bool((~reg_faces).any()):
            ramp = _surface_fade_ramp(geometry, reg_faces, float(width_m))
            corner_w *= ramp[corner_pts]
            vert_w *= ramp
        elif bool(reg_faces.any()):
            has_outer = np.zeros(n_pts, dtype=bool)
            has_outer[corner_pts[~reg_corners]] = True
            vert_w[~has_outer] = 0.0


def _resolve_transfer_masks(  # noqa: PLR0913
    geometry: Geometry,
    *,
    ids: Any,
    region: str | None,
    faces: Any,
    weights: Any,
    fade_m: float | Mapping[str, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    if sum(item is not None for item in (ids, region, faces, weights)) > 1:
        message = "give at most one of ids, region, faces, or weights"
        raise ValueError(message)
    scalar_fade = 0.0 if isinstance(fade_m, Mapping) else float(fade_m)
    if scalar_fade > 0.0 and region is None and faces is None:
        message = (
            "scalar fade_m > 0 requires faces or region to fade from; "
            "pass weights= from sculpt.soft_select for point IDs, or fade_m={region_name: width_m}"
        )
        raise ValueError(message)

    n_pts = len(geometry.point["id"])
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    if len(corner_pts) == 0:
        _validate_empty_transfer_masks(geometry, ids=ids, region=region, faces=faces, weights=weights, fade_m=fade_m)
        return np.empty(0, dtype=np.float64), np.zeros(n_pts, dtype=np.float64), []

    warnings: list[str] = []
    if faces is not None:
        sizes = np.asarray(geometry.face["size"], dtype=np.int64)
        face_of = np.repeat(np.arange(len(sizes), dtype=np.intp), sizes)
        face_mask = _resolve_face_mask(geometry, faces=faces, region=None)
        if not bool(face_mask.any()):
            warnings.append("faces selection matched 0 faces; shading normals were left unchanged")
        corner_sel = face_mask[face_of]
        corner_w = corner_sel.astype(np.float64)
        vert_w = np.zeros(n_pts, dtype=np.float64)
        vert_w[corner_pts[corner_sel]] = 1.0
        if scalar_fade > 0.0 and bool(face_mask.any()) and bool((~face_mask).any()):
            ramp = _surface_fade_ramp(geometry, ~face_mask, scalar_fade)
            corner_w *= ramp[corner_pts]
            vert_w *= ramp
    else:
        # Keep region=, ids=, and weights= point-based so shared boundary vertices never gain split hard edges.
        vert_w, _ = selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
        if scalar_fade > 0.0 and region is not None:
            reg_faces = selection.region_face_mask(geometry, region)
            if bool(reg_faces.any()) and bool((~reg_faces).any()):
                vert_w = vert_w * _surface_fade_ramp(geometry, ~reg_faces, scalar_fade)
        corner_w = vert_w[corner_pts].copy()

    if isinstance(fade_m, Mapping):
        _apply_region_fade_map(geometry, fade_m, corner_w, vert_w)
    return corner_w, vert_w, warnings


def _empty_transfer_result(geometry: Geometry, opts: _TransferOptions) -> tuple[Geometry, dict[str, Any]]:
    corner_updates: dict[str, Any] = {"shading_normal": np.empty((0, _VEC3_DIM), dtype=np.float32)}
    if opts.transfer_flow:
        corner_updates["flow"] = np.empty((0, 2), dtype=np.float32)
    if opts.transfer_tangent:
        corner_updates["tangent"] = np.empty((0, 4), dtype=np.float32)
    point_updates: dict[str, Any] = {}
    if opts.write_outline:
        point_updates["outline_normal"] = (
            geometry.point["outline_normal"]
            if "outline_normal" in geometry.point
            else np.zeros((len(geometry.point["id"]), _VEC3_DIM), dtype=np.float32)
        )
    return geometry.replace(point=point_updates, corner=corner_updates), _transfer_report((0, 0.0, 0.0, 0.0), opts)


def _apply_corner_modifiers(
    geometry: Geometry,
    geo: tuple[normals_kernel.CornerData, NDArray[np.float64]],
    proxy_corner_n: NDArray[np.float64],
    eff_corner_w: NDArray[np.float64],
    opts_and_inv: tuple[_TransferOptions, NDArray[np.intp]],
) -> NDArray[np.float64]:
    data, geo_corner_n = geo
    opts, inverse = opts_and_inv
    if opts.min_dot is not None:
        eff_corner_w = eff_corner_w * normals_kernel.inner_wall_weights(
            geo_corner_n, proxy_corner_n, opts.min_dot, opts.min_dot_softness
        )
    if opts.crease_angle_deg is not None:
        corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
        sizes = np.asarray(geometry.face["size"], dtype=np.int64)
        cos_thresh = math.cos(math.radians(opts.crease_angle_deg))
        creased = normals_kernel.crease_edge_corner_mask(data, corner_pts, sizes, inverse, cos_thresh)
        eff_corner_w = np.where(creased, 0.0, eff_corner_w)
    return eff_corner_w


def _backfacing_ratio(
    shading_out: NDArray[np.float32],
    face_normals: NDArray[np.float64],
    valid: NDArray[np.bool_],
) -> float:
    if len(shading_out) == 0 or not bool(valid.any()):
        return 0.0
    dots = np.einsum("ij,ij->i", shading_out[valid].astype(np.float64), face_normals[valid])
    return float(np.mean(dots < 0.0))


def _final_tangent_frame(
    geometry: Geometry,
    shading_f64: NDArray[np.float64],
    final_tangent: NDArray[np.float32] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    positions_f64 = np.asarray(geometry.point["position"], dtype=np.float64)
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    uv = np.asarray(geometry.corner["uv"], dtype=np.float64)
    e_u, e_v = normals_kernel.uv_corner_basis(positions_f64, corner_pts, sizes, uv)
    # Match hybrid.wgsl: prefer valid corner["tangent"] TBN, falling back to (+dP/du, -dP/dv)
    # projected (unnormalized) onto shading_f64 so shader projection reconstructs orth_t without foreshortening.
    basis_t = e_u - shading_f64 * np.einsum("ij,ij->i", e_u, shading_f64)[:, None]
    neg_ev = -e_v
    basis_b = neg_ev - shading_f64 * np.einsum("ij,ij->i", neg_ev, shading_f64)[:, None]
    if final_tangent is None or len(final_tangent) == 0:
        return basis_t, basis_b
    tan = np.asarray(final_tangent, dtype=np.float64)
    t_xyz = tan[:, :_VEC3_DIM]
    t_len = np.linalg.norm(t_xyz, axis=1)
    proj = t_xyz - shading_f64 * np.einsum("ij,ij->i", t_xyz, shading_f64)[:, None]
    proj_len = np.linalg.norm(proj, axis=1)
    use_tan = (t_len >= _TANGENT_EPS) & (proj_len >= _TANGENT_EPS)
    if bool(use_tan.any()):
        t_unit = np.divide(proj, proj_len[:, None], out=np.zeros_like(proj), where=use_tan[:, None])
        if tan.ndim == _VEC2_DIM and tan.shape[1] >= _VEC4_DIM:
            hand = np.where(np.abs(tan[:, 3]) >= _TANGENT_EPS, np.sign(tan[:, 3]), 1.0)
        else:
            hand = np.ones(len(tan), dtype=np.float64)
        b_unit = np.cross(shading_f64, t_unit) * hand[:, None]
        basis_t = np.where(use_tan[:, None], t_unit, basis_t)
        basis_b = np.where(use_tan[:, None], b_unit, basis_b)
    return basis_t, basis_b


def _build_tangent_updates(
    geometry: Geometry,
    shading_out: NDArray[np.float32],
    proxy_corner_t: NDArray[np.float64] | None,
    eff_corner_w: NDArray[np.float64],
    opts: _TransferOptions,
) -> dict[str, Any]:
    if not (opts.transfer_flow or opts.transfer_tangent) or proxy_corner_t is None:
        return {}
    updates: dict[str, Any] = {}
    shading_f64 = shading_out.astype(np.float64)
    orth_t = normals_kernel.orthogonalize_tangents(proxy_corner_t, shading_f64, opts.flow_up_axis)
    if opts.transfer_tangent:
        existing_t = np.asarray(geometry.corner["tangent"], dtype=np.float32) if "tangent" in geometry.corner else None
        updates["tangent"] = normals_kernel.blend_tangents_4d(
            existing_t, orth_t, shading_f64, opts.flow_up_axis, eff_corner_w
        )
    if opts.transfer_flow:
        final_tangent = (
            updates["tangent"]
            if opts.transfer_tangent
            else (np.asarray(geometry.corner["tangent"], dtype=np.float32) if "tangent" in geometry.corner else None)
        )
        basis_t, basis_b = _final_tangent_frame(geometry, shading_f64, final_tangent)
        target_flow = normals_kernel.world_tangent_to_uv_flow(orth_t, basis_t, basis_b)
        existing_flow = np.asarray(geometry.corner["flow"], dtype=np.float32) if "flow" in geometry.corner else None
        updates["flow"] = normals_kernel.blend_flow_2d(existing_flow, target_flow, eff_corner_w)
    return updates


def _fit_target_corners(
    geometry: Geometry,
    proxy: Geometry | None,
    inverse: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    if proxy is not None:
        opts = _TransferOptions(
            blend=1.0,
            field=None,
            smooth_iters=0,
            max_distance_m=None,
            falloff_m=0.0,
            radial_center=None,
            radial_axes=None,
            min_dot=None,
            min_dot_softness=0.0,
            crease_angle_deg=None,
            transfer_flow=False,
            flow_up_axis=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            transfer_tangent=False,
            write_outline=False,
        )
        vert_n, vert_d, _ = _external_proxy_fields(geometry, proxy, opts)
        return vert_n[corner_pts], vert_d[corner_pts]

    col = (
        "shading_normal" if "shading_normal" in geometry.corner else ("normal" if "normal" in geometry.corner else None)
    )
    if col is None:
        message = (
            "fit_normal_field needs a proxy Geometry or stored corner['shading_normal'] / corner['normal'] on geometry"
        )
        raise ValueError(message)
    pos = np.asarray(geometry.point["position"], dtype=np.float64)
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    base_smooth = normals_kernel.welded_unit_vertex_normals(pos, corner_pts, sizes, inverse)
    target = normals_kernel.sanitize_corner_normals(
        np.asarray(geometry.corner[col], dtype=np.float64), corner_pts, base_smooth
    )
    return target, np.zeros(len(corner_pts), dtype=np.float64)


def _fit_field_warnings(  # noqa: PLR0913
    *,
    error_deg: Mapping[str, Any],
    holdout_error_deg: Mapping[str, Any] | None,
    region_errors_deg: Mapping[str, Mapping[str, Any]],
    backfacing_ratio: float,
    min_magnitude: float,
    skipped_distance: int,
    initial_active: int,
    mirror_offset_m: float | None,
) -> list[str]:
    warnings: list[str] = []
    if mirror_offset_m is not None:
        warnings.append(
            f"mirror=True mirrors across X = 0, but fitted samples center at X = {mirror_offset_m * 1000:+.1f} mm "
            "(off the midline); center the mesh on X = 0 or pass mirror=False"
        )
    worst_regions = sorted(
        ((name, stats["p95"]) for name, stats in region_errors_deg.items() if stats["p95"] > _REGION_RESIDUAL_WARN_DEG),
        key=lambda item: item[1],
        reverse=True,
    )
    if worst_regions:
        summary = ", ".join(f"{name} ({deg:.1f} deg)" for name, deg in worst_regions[:4])
        warnings.append(
            f"high angular residual (p95 > {_REGION_RESIDUAL_WARN_DEG:.0f} deg) in {summary}; "
            "decrease spacing_m, exclude opposing thin walls via faces, or pass min_dot"
        )
    elif error_deg["p95"] > _REGION_RESIDUAL_WARN_DEG:
        warnings.append(
            f"high angular residual (p95 = {error_deg['p95']:.1f} deg); "
            "decrease spacing_m, exclude opposing thin walls via faces, or pass min_dot"
        )
    if min_magnitude < _MIN_FIELD_MAG_WARN:
        warnings.append(
            f"field vector magnitude collapsed to {min_magnitude:.2f} (opposing normals closer than spacing_m); "
            "exclude opposite thin walls via faces, set min_dot, or reduce spacing_m"
        )
    if holdout_error_deg is not None and holdout_error_deg["p95"] > max(
        _HOLDOUT_GAP_MULT * error_deg["p95"], error_deg["p95"] + _HOLDOUT_GAP_DEG
    ):
        warnings.append(
            f"held-out residual (p95 = {holdout_error_deg['p95']:.1f} deg) exceeds fit residual "
            f"(p95 = {error_deg['p95']:.1f} deg); raise regularization or spacing_m"
        )
    if backfacing_ratio > _BACKFACING_WARN_RATIO:
        warnings.append(
            f"{backfacing_ratio:.1%} of fitted corners face opposite geometric normals; "
            "use min_dot or fade_m in transfer_proxy_normals to protect inner walls"
        )
    if skipped_distance > 0 and skipped_distance >= _DIST_SKIP_WARN_RATIO * max(initial_active, 1):
        warnings.append(
            f"{skipped_distance} of {initial_active} corners exceeded max_distance_m; "
            "check alignment or raise max_distance_m"
        )
    return warnings


def _validate_fit_inputs(
    geometry: Geometry,
    proxy: Geometry | None,
    *,
    faces: Any,
    region: str | None,
    max_distance_m: float | None,
) -> None:
    if not isinstance(geometry, Geometry) or not packing.has_faces(geometry):
        message = "fit_normal_field requires a Geometry with at least one face"
        raise ValueError(message)
    if faces is not None and region is not None:
        message = "give either faces or region, not both"
        raise ValueError(message)
    if max_distance_m is not None and proxy is None:
        message = "max_distance_m requires proxy"
        raise ValueError(message)
    if proxy is not None:
        if not isinstance(proxy, Geometry):
            message = f"proxy must be a Geometry or None, got {type(proxy).__name__}"
            raise TypeError(message)
        if not packing.has_faces(proxy):
            message = "proxy geometry must have at least one face"
            raise ValueError(message)


def _deduplicate_fit_samples(
    positions_f64: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    inverse: NDArray[np.intp],
    act_idx: NDArray[np.intp],
    target_corners: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Deduplicate coincident UV-seam positions into unique spatial samples for fitting and leakage-free holdout.
    uniq_groups, inv_act = np.unique(inverse[corner_pts[act_idx]], return_inverse=True)
    n_samples = len(uniq_groups)
    sample_p = np.zeros((n_samples, _VEC3_DIM), dtype=np.float64)
    sample_p[inv_act] = positions_f64[corner_pts[act_idx]]
    sample_n_sum = np.zeros((n_samples, _VEC3_DIM), dtype=np.float64)
    np.add.at(sample_n_sum, inv_act, target_corners[act_idx])
    sample_n, sample_ok = normals_kernel.safe_normalize(sample_n_sum)
    return sample_p[sample_ok], sample_n[sample_ok]


def _region_fit_errors(
    geometry: Geometry,
    face_of: NDArray[np.intp],
    act_idx: NDArray[np.intp],
    pred_act: NDArray[np.float64],
    target_corners: NDArray[np.float64],
) -> dict[str, dict[str, Any]]:
    region_errors_deg: dict[str, dict[str, Any]] = {}
    for reg_name in selection.region_names(geometry.face):
        reg_faces = selection.region_face_mask(geometry, reg_name)
        in_reg = reg_faces[face_of[act_idx]]
        if bool(in_reg.any()):
            region_errors_deg[reg_name] = normal_field_kernel.angular_error_stats(
                pred_act[in_reg], target_corners[act_idx[in_reg]]
            )
    return region_errors_deg


def _holdout_fit_error(  # noqa: PLR0913
    sample_p: NDArray[np.float64],
    sample_n: NDArray[np.float64],
    *,
    scale: NDArray[np.float64],
    origin: NDArray[np.float64],
    regularization: float,
    mirror: bool,
    holdout_fraction: float,
    seed: int,
) -> dict[str, Any] | None:
    if holdout_fraction <= 0.0 or len(sample_p) < _MIN_HOLDOUT_SAMPLES:
        return None
    n_hold = max(1, min(len(sample_p) - 2, round(len(sample_p) * holdout_fraction)))
    perm = np.random.default_rng(seed).permutation(len(sample_p))
    hold_idx, train_idx = perm[:n_hold], perm[n_hold:]
    hold_dict = normal_field_kernel.fit_normal_field(
        sample_p[train_idx],
        sample_n[train_idx],
        spacing_m=scale.tolist(),
        regularization=regularization,
        mirror=mirror,
        origin=origin,
    )
    hold_parsed = normal_field_kernel.parse_normal_field(hold_dict)
    hold_pred, _ = normal_field_kernel.evaluate_normal_field(sample_p[hold_idx], hold_parsed, sample_n[hold_idx])
    return normal_field_kernel.angular_error_stats(hold_pred, sample_n[hold_idx])


def _mirror_midline_offset(sample_p: NDArray[np.float64], *, mirror: bool) -> float | None:
    if not mirror or len(sample_p) == 0:
        return None
    mean_x = float(sample_p[:, 0].mean())
    span_x = float(sample_p[:, 0].max() - sample_p[:, 0].min())
    if abs(mean_x) > max(_MIRROR_OFF_CENTER_FRAC * span_x, _MIRROR_OFF_CENTER_MIN_M):
        return mean_x
    return None


def _field_position_warning(
    field: normal_field_kernel.ParsedNormalField,
    distances: NDArray[np.float64],
    corner_pts: NDArray[np.intp],
    eff_corner_w: NDArray[np.float64],
) -> str | None:
    if len(field.centers) == 0:
        return None
    active_dists = distances[corner_pts[eff_corner_w > 0.0]]
    if len(active_dists) == 0:
        return None
    far_thresh = _FIELD_FAR_CELL_MULT * float(np.linalg.norm(field.scale))
    far_ratio = float(np.mean(active_dists > far_thresh))
    if far_ratio <= _FIELD_FAR_RATIO_WARN:
        return None
    med_mm = float(np.median(active_dists)) * 1000.0
    max_mm = float(active_dists.max()) * 1000.0
    return (
        f"{far_ratio:.1%} of updated corners lie farther than {far_thresh * 1000.0:.0f} mm from the fitted field "
        f"(median {med_mm:.0f} mm, max {max_mm:.0f} mm); this mesh is not in the position or rest pose where the "
        "field was fitted"
    )


@query(id="fit_normal_field")
def fit_normal_field(  # noqa: PLR0913
    geometry: Geometry,
    proxy: Geometry | None = None,
    *,
    faces: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None,
    region: str | None = None,
    spacing_m: _Spacing | None = None,
    regularization: NonNegative = 1e-3,
    mirror: bool = False,
    max_distance_m: NonNegative | None = None,
    min_dot: Annotated[float, Range(ge=-1, le=1)] | None = None,
    holdout_fraction: _HoldoutFraction = 0.1,
    seed: UInt64 = 0,
) -> dict[str, Any]:
    """Fit a compact spatial normal field to a reference or shaded mesh, without keeping the source mesh or vertex IDs.

    Approximates shading directions on `geometry` (from `proxy`, or from `geometry.corner["shading_normal"]` /
    `geometry.corner["normal"]` when `proxy` is omitted) as a smooth affine + Gaussian-lattice field in 3D space.
    Pass `fit["field"]` to `shading.transfer_proxy_normals(..., field=...)` in a recipe; it replays across
    subdivision levels and changed topology without storing any source mesh, vertex IDs, per-vertex directions,
    textures, or skin weights. Because the field is indexed by 3D position, apply it while the mesh is still in
    the same position and rest pose where it was fitted (before moving, placing, or posing).

    - `faces` / `region`: restrict fitting to chosen faces (region name, list of names, `Selector`, or face IDs).
    - `spacing_m`: lattice cell size in metres (scalar or `(sx, sy, sz)`), defaulting to ~1/16 of the fitted extent.
    - `mirror=True`: fit a bilaterally symmetric field across `X = 0` using exact odd/even Gaussian basis functions,
      halving the stored centers and storing `mirror: True` inside `field` (warns if samples are off the `X = 0`
      midline).
    - `max_distance_m` (requires `proxy`) and `min_dot`: filter distant or opposite-facing thin-wall matches.
    - `holdout_fraction`: fraction of unique spatial positions held out for unbiased residual evaluation
      (`holdout_error_deg`), deduplicated across split UV seams so train and holdout never overlap in space.

    Returns `{field, samples, centers, error_deg, holdout_error_deg, region_errors_deg, backfacing_ratio,
    skipped_distance, skipped_min_dot, warnings}`.
    See also: `shading.transfer_proxy_normals`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> g = g.replace(corner={"shading_normal": [[0, 0, 1]] * 4})
    >>> fit = fit_normal_field(g, holdout_fraction=0.0)
    >>> round(fit["error_deg"]["max"], 4), fit["field"]["mirror"]
    (0.0, False)
    """
    _validate_fit_inputs(geometry, proxy, faces=faces, region=region, max_distance_m=max_distance_m)
    positions_f32 = np.asarray(geometry.point["position"], dtype=np.float32)
    positions_f64 = positions_f32.astype(np.float64)
    corner_pts = np.asarray(geometry.corner["point"], dtype=np.intp)
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    face_of = np.repeat(np.arange(len(sizes), dtype=np.intp), sizes)
    inverse = normals_kernel.position_groups(positions_f32)

    face_mask = (
        np.ones(len(sizes), dtype=bool)
        if faces is None and region is None
        else _resolve_face_mask(geometry, faces=faces, region=region)
    )
    active = face_mask[face_of].copy()
    initial_active = int(active.sum())
    if initial_active == 0:
        message = "selected faces matched 0 faces; nothing to fit"
        raise ValueError(message)

    target_corners, corner_dists = _fit_target_corners(geometry, proxy, inverse)
    data = _polygon_corner_data(geometry)
    geo_unit = normals_kernel.finalize_corner_normals(data.face_normal, data).astype(np.float64)

    skipped_distance = 0
    if max_distance_m is not None:
        near = corner_dists <= max_distance_m
        skipped_distance = int((active & ~near).sum())
        active &= near
    skipped_min_dot = 0
    if min_dot is not None:
        aligned = np.einsum("ij,ij->i", geo_unit, target_corners) >= min_dot
        skipped_min_dot = int((active & ~aligned).sum())
        active &= aligned
    if not bool(active.any()):
        message = (
            f"no corners left to fit after filtering ({skipped_distance} exceeded max_distance_m, "
            f"{skipped_min_dot} failed min_dot); widen those bounds or inspect alignment"
        )
        raise ValueError(message)

    act_idx = np.flatnonzero(active)
    sample_p, sample_n = _deduplicate_fit_samples(positions_f64, corner_pts, inverse, act_idx, target_corners)
    scale = normal_field_kernel.resolve_field_scale(sample_p, spacing_m)
    origin = sample_p.mean(axis=0)
    if mirror:
        origin[0] = 0.0

    holdout_error_deg = _holdout_fit_error(
        sample_p,
        sample_n,
        scale=scale,
        origin=origin,
        regularization=regularization,
        mirror=mirror,
        holdout_fraction=holdout_fraction,
        seed=seed,
    )
    field_dict = normal_field_kernel.fit_normal_field(
        sample_p, sample_n, spacing_m=scale.tolist(), regularization=regularization, mirror=mirror, origin=origin
    )
    parsed = normal_field_kernel.parse_normal_field(field_dict)
    pred_vert, _, mag_vert = normal_field_kernel.evaluate_normal_field(
        positions_f64, parsed, np.zeros_like(positions_f64), return_magnitudes=True
    )
    pred_act = pred_vert[corner_pts[act_idx]]
    error_deg = normal_field_kernel.angular_error_stats(pred_act, target_corners[act_idx])
    region_errors_deg = _region_fit_errors(geometry, face_of, act_idx, pred_act, target_corners)
    backfacing = _backfacing_ratio(pred_act.astype(np.float32), data.face_normal[act_idx], data.valid[act_idx])
    warnings = _fit_field_warnings(
        error_deg=error_deg,
        holdout_error_deg=holdout_error_deg,
        region_errors_deg=region_errors_deg,
        backfacing_ratio=backfacing,
        min_magnitude=float(mag_vert[corner_pts[act_idx]].min()),
        skipped_distance=skipped_distance,
        initial_active=initial_active,
        mirror_offset_m=_mirror_midline_offset(sample_p, mirror=mirror),
    )
    return {
        "field": field_dict,
        "samples": len(sample_p),
        "centers": len(field_dict["centers"]),
        "error_deg": error_deg,
        "holdout_error_deg": holdout_error_deg,
        "region_errors_deg": region_errors_deg,
        "backfacing_ratio": backfacing,
        "skipped_distance": skipped_distance,
        "skipped_min_dot": skipped_min_dot,
        "warnings": warnings,
    }


@register(id="transfer_proxy_normals", point_sources=points_from("geometry"))
def transfer_proxy_normals(  # noqa: PLR0913
    geometry: Geometry,
    proxy: Geometry | None = None,
    *,
    field: Data | NormalFieldSpec | None = None,
    blend: UnitInterval = 1.0,
    blend_weight: UnitInterval | Sequence[float] | None = None,
    smooth_iters: NonNegativeInt = 8,
    max_distance_m: NonNegative | None = None,
    falloff_m: NonNegative = 0.0,
    radial_center: Vec3 | None = None,
    radial_axes: tuple[Positive, Positive, Positive] | None = None,
    min_dot: Annotated[float, Range(ge=-1, le=1)] | None = None,
    min_dot_softness: NonNegative = 0.2,
    crease_angle_deg: _CreaseAngle | None = None,
    transfer_flow: bool = False,
    flow_up_axis: Vec3 = (0.0, 1.0, 0.0),
    transfer_tangent: bool = False,
    ids: str | Sequence[int] | NDArray[np.uint64] | selection.Selector | None = None,
    region: str | None = None,
    faces: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None,
    fade_m: _FadeWidth = 0.0,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    write_outline: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Clean anime face or hair shading with no ugly nose shadow: copy normals from a proxy or fitted field.

    Transfer smooth stylized shading normals from a fitted spatial field, proxy surface, analytic dome, or
    internal Laplacian proxy.

    Writes blended unit `float32` normals to `corner["shading_normal"]` (and smooth welded
    `point["outline_normal"]` when `write_outline=True`) while leaving geometric `corner["normal"]`, positions,
    IDs, UVs, skin weights, morphs, and `whole` untouched. Proxy sources (at most one):
    - `field`: compact spatial normal field (`fit["field"]` dict or `Data` slot from `shading.fit_normal_field`)
      that replays across subdivision levels and changed topology without keeping a source mesh. Must be applied
      while `geometry` is in the same position and rest pose where the field was fitted (before moving or posing).
    - `proxy`: external `Geometry`, sampled by matching point IDs or nearest-surface barycentric interpolation
      from authored `proxy.corner["shading_normal"]` / `proxy.corner["normal"]` (or smooth geometric normals).
    - `radial_center` (with optional positive `radial_axes`): exact analytic ellipsoid outward normals
      `normalize((p - radial_center) / radial_axes**2)`.
    - None given: internal welded 1-ring Laplacian relaxation for `smooth_iters` passes.

    Masking and surface-distance fade (topology-independent across subdivision levels):
    - `faces` / `region` / `ids` / `weights` (at most one): select where shading normals apply. `faces` takes a
      region name, list of names, `Selector` (e.g. `{"exclude": ["neck", "cranium", "mouth_inside"]}`), or face
      IDs; `region` stays point-based so shared boundary vertices stay smooth.
    - `fade_m`: either a non-negative surface distance in metres fading inward from the boundary of `faces` or
      `region`, or a mapping `{region_name: width_m}` where each listed region keeps its base shading normal
      (existing `corner["shading_normal"]` if already present, otherwise geometric `corner["normal"]`) and fades
      smoothly over `width_m` metres outside it (`0.0` for a crisp zero-bleed cutoff such as `mouth_inside`).

    Optional attenuation and tangent controls:
    - `blend_weight`: optional scalar or per-point 1D float sequence in `[0.0, 1.0]` multiplying `blend` so
      base surface normals transition smoothly into proxy normals along a per-vertex gradient without hard seams.
    - `max_distance_m` & `falloff_m`: smooth distance attenuation
      `1 - smoothstep(max(0, max_distance_m - falloff_m), max_distance_m, dist)` so far-away regions revert smoothly.
    - `min_dot` & `min_dot_softness`: smooth inner-wall protection
      `smoothstep(min_dot, min_dot + min_dot_softness, dot(geo_n, proxy_n))` without hard discontinuities.
    - `crease_angle_deg`: preserve crisp split ridge normals along edges whose dihedral exceeds `crease_angle_deg`.
    - `transfer_flow` (requires `corner["uv"]`): project proxy tangent (priority: proxy `corner["tangent"]` ->
      proxy UV flow derivative -> analytic meridian from `flow_up_axis` with pole handling when `|dot(n, up)| > 0.999`)
      orthogonally onto the `shading_normal` tangent plane and encode into 2D `corner["flow"]`, leaving
      MikkTSpace `corner["tangent"]` intact for normal-map TBN.
    - `transfer_tangent`: write the orthogonalized 3D tangent directly to `corner["tangent"]` (`(C, 4)` float32).
      Note: overwriting `corner["tangent"]` replaces MikkTSpace tangents and affects normal-map TBN.

    Zero-weight corners keep their base normal bit-for-bit (including existing `point["outline_normal"]` on
    partial masks when `write_outline=True`). The report includes `backfacing_ratio` (fraction of corners where
    `dot(shading_normal, geometric_face_normal) < 0`).
    See also: `shading.fit_normal_field`, `shading.recompute_normals`, `shading.outline_normals`, `mesh.vertex_normals`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> out, report = transfer_proxy_normals(g, blend=1.0, smooth_iters=2)
    >>> out.corner["shading_normal"][0].tolist(), report["updated_corners"], report["wrote_outline"]
    ([0.0, 0.0, 1.0], 4, False)
    """
    opts = _validate_transfer_options(
        geometry,
        proxy,
        field=field,
        blend=blend,
        smooth_iters=smooth_iters,
        max_distance_m=max_distance_m,
        falloff_m=falloff_m,
        radial_center=radial_center,
        radial_axes=radial_axes,
        min_dot=min_dot,
        min_dot_softness=min_dot_softness,
        crease_angle_deg=crease_angle_deg,
        transfer_flow=transfer_flow,
        flow_up_axis=flow_up_axis,
        transfer_tangent=transfer_tangent,
        write_outline=write_outline,
    )
    blend_w = _resolve_blend_weight(blend_weight, len(geometry.point["id"]))
    corner_pts = np.asarray(geometry.corner.get("point", ()), dtype=np.intp)
    corner_mask_w, vert_mask_w, mask_warnings = _resolve_transfer_masks(
        geometry, ids=ids, region=region, faces=faces, weights=weights, fade_m=fade_m
    )
    if len(corner_pts) == 0:
        return _empty_transfer_result(geometry, opts)

    positions_f32 = np.asarray(geometry.point["position"], dtype=np.float32)
    inverse = normals_kernel.position_groups(positions_f32)
    base_corners = _base_corner_normals(geometry, inverse, crease_angle_deg=opts.crease_angle_deg)
    proxy_vert_n, distances, proxy_corner_t = _proxy_normals_and_tangents(geometry, proxy, inverse, opts)

    scale_vert = opts.blend * blend_w
    if opts.max_distance_m is not None:
        scale_vert = scale_vert * normals_kernel.distance_attenuation(distances, opts.max_distance_m, opts.falloff_m)
    scale_corner = scale_vert if isinstance(scale_vert, float) else scale_vert[corner_pts]

    data = _polygon_corner_data(geometry)
    geo_corner_n = _geometric_corner_normals(geometry, data)
    proxy_corner_n = proxy_vert_n[corner_pts]
    eff_corner_w = _apply_corner_modifiers(
        geometry, (data, geo_corner_n), proxy_corner_n, (corner_mask_w * scale_corner).copy(), (opts, inverse)
    )
    shading_out, updated_corners, mean_deg, max_deg = normals_kernel.blend_normals(
        base_corners, proxy_corner_n, eff_corner_w
    )
    backfacing = _backfacing_ratio(shading_out, data.face_normal, data.valid)
    warnings = list(mask_warnings)
    far_warn = (
        _field_position_warning(opts.field, distances, corner_pts, eff_corner_w)
        if opts.field is not None and updated_corners > 0
        else None
    )
    if far_warn is not None:
        warnings.append(far_warn)
    elif updated_corners > 0 and backfacing > _TRANSFER_BACKFACING_WARN_RATIO:
        warnings.append(
            f"{backfacing:.1%} of corners face opposite geometric normals; "
            "pass min_dot=0.0 or fade_m to keep inner or opposite walls outward-facing"
        )
    corner_updates: dict[str, Any] = {"shading_normal": shading_out} | _build_tangent_updates(
        geometry, shading_out, proxy_corner_t, eff_corner_w, opts
    )

    point_updates: dict[str, Any] = {}
    if opts.write_outline:
        outline_w = vert_mask_w * scale_vert
        if opts.min_dot is not None:
            sizes = np.asarray(geometry.face.get("size", ()), dtype=np.int64)
            geo_vert_n = normals_kernel.welded_unit_vertex_normals(
                positions_f32.astype(np.float64), corner_pts, sizes, inverse
            )
            outline_w = outline_w * normals_kernel.inner_wall_weights(
                geo_vert_n, proxy_vert_n, opts.min_dot, opts.min_dot_softness
            )
        base_outline = (
            np.asarray(geometry.point["outline_normal"], dtype=np.float32)
            if "outline_normal" in geometry.point
            else _smooth_outline_normals(geometry, inverse)
        )
        outline_out, _, _, _ = normals_kernel.blend_normals(base_outline, proxy_vert_n, outline_w)
        point_updates["outline_normal"] = outline_out

    return geometry.replace(point=point_updates, corner=corner_updates), _transfer_report(
        (updated_corners, mean_deg, max_deg, backfacing), opts, warnings=warnings
    )


def _merge_occluder_triangles(
    occluders: Geometry | Sequence[Geometry],
) -> tuple[NDArray[np.float32] | None, NDArray[np.uint32] | None]:
    items = (occluders,) if isinstance(occluders, Geometry) else tuple(occluders)
    pos_parts: list[NDArray[np.float32]] = []
    tri_parts: list[NDArray[np.uint32]] = []
    offset = 0
    for idx, occ in enumerate(items):
        if not isinstance(occ, Geometry):
            message = f"occluders[{idx}] must be a Geometry, got {type(occ).__name__}"
            raise TypeError(message)
        if "position" not in occ.point or "point" not in occ.corner or len(occ.face.get("size", ())) == 0:
            continue
        tris = np.asarray(packing.triangles(occ), dtype=np.uint32)
        if len(tris) == 0:
            continue
        pos = np.asarray(occ.point["position"], dtype=np.float32)
        pos_parts.append(pos)
        tri_parts.append(tris + np.uint32(offset))
        offset += len(pos)
    if not tri_parts:
        return None, None
    return np.vstack(pos_parts), np.vstack(tri_parts)


@register(id="bake_ao", point_sources=points_from("geometry"))
def bake_ao(
    geometry: Geometry,
    *,
    occluders: Geometry | Sequence[Geometry] = (),
    rays: PositiveInt = 32,
    max_distance_m: Positive = 0.25,
    seed: UInt64 = 0,
) -> tuple[Geometry, dict[str, Any]]:
    """Bake ambient occlusion into the points: how much creases and covered places are darkened.

    Bake deterministic hemisphere raycast ambient occlusion into `point["ao"]` in `[0.0, 1.0]`.

    Casts `rays` cosine-weighted stratified hemisphere rays per vertex up to `max_distance_m` against
    `geometry` merged with optional external `occluders`. Writes `1.0` for completely unoccluded vertices
    and `0.0` for completely occluded vertices while preserving all existing topology and attributes.
    See also: `texture.bake_attribute`, `surface.coverage_raycast`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> out, report = bake_ao(g, rays=16, max_distance_m=0.25, seed=0)
    >>> round(float(out.point["ao"].mean()), 4), report["rays"]
    (1.0, 16)
    """
    if "position" not in geometry.point or "point" not in geometry.corner or len(geometry.face.get("size", ())) == 0:
        message = (
            "bake_ao requires a polygonal geometry with at least one face "
            "(faceless or edge-only geometries have no surface triangles for hemisphere raycasting)"
        )
        raise ValueError(message)

    positions = np.asarray(geometry.point["position"], dtype=np.float32)
    triangles = np.asarray(packing.triangles(geometry), dtype=np.uint32)
    occ_pos, occ_tris = _merge_occluder_triangles(occluders)
    ao = native.bake_ao(
        positions,
        triangles,
        occluder_positions=occ_pos,
        occluder_triangles=occ_tris,
        rays=rays,
        max_distance_m=max_distance_m,
        seed=seed,
    )
    report: dict[str, Any] = {
        "rays": rays,
        "max_distance_m": max_distance_m,
        "seed": seed,
        "occluder_triangles": 0 if occ_tris is None else len(occ_tris),
        "mean_ao": float(ao.mean()) if len(ao) else 1.0,
        "min_ao": float(ao.min()) if len(ao) else 1.0,
        "max_ao": float(ao.max()) if len(ao) else 1.0,
    }
    return geometry.replace(point={"ao": ao}), report
