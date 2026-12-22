"""Pure-array centroid triangle-fan hole capping for open polygon meshes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.topology import (
    EPS,
    TRIANGLE,
    edge_uv_endpoints,
    polygon_boundary_edge_corners,
    polygon_boundary_loops,
    polygon_faces,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables

_CAP_ZERO_POINT_ATTRS = frozenset({"corner_sharpness"})
_UNIT_POINT_VECTORS = frozenset({"normal", "outline_normal", "curve_normal"})


def _loop_mean_skin(
    joints: NDArray[Any],
    weights: NDArray[Any],
    loop: Sequence[int],
    width: int,
) -> tuple[list[int], list[float]]:
    totals: dict[int, float] = {}
    for row in loop:
        for j_idx, weight in zip(joints[row], weights[row], strict=True):
            w = float(weight)
            if w > 0.0:
                ji = int(j_idx)
                totals[ji] = totals.get(ji, 0.0) + w
    top = sorted(totals.items(), key=lambda item: (-item[1], item[0]))[:width]
    total = sum(w for _, w in top)
    if total <= 0.0:
        return [], []
    return [ji for ji, _ in top], [w / total for _, w in top]


def _average_skin_for_loops(
    joints: NDArray[Any],
    weights: NDArray[Any],
    loops: Sequence[Sequence[int]],
) -> tuple[NDArray[Any], NDArray[Any]]:
    width = joints.shape[1]
    out_j = np.zeros((len(loops), width), dtype=joints.dtype)
    out_w = np.zeros((len(loops), width), dtype=weights.dtype)
    for idx, loop in enumerate(loops):
        j_list, w_list = _loop_mean_skin(joints, weights, loop, width)
        out_j[idx, : len(j_list)] = j_list
        out_w[idx, : len(w_list)] = w_list
    return out_j, out_w


def _cap_float_column(array: NDArray[Any], loops: Sequence[Sequence[int]], *, unit: bool) -> NDArray[Any]:
    added = np.stack([array[list(loop)].astype(np.float64).mean(axis=0) for loop in loops], axis=0)
    if unit:
        norms = np.asarray(np.linalg.norm(added, axis=1, keepdims=True), dtype=np.float64)
        valid = norms[:, 0] > EPS
        added[valid] /= norms[valid]
    return np.concatenate([array, added.astype(array.dtype)], axis=0)


def _cap_point_columns(tables: MeshTables, loops: Sequence[Sequence[int]]) -> dict[str, Any]:
    n_loops = len(loops)
    old_ids = tables.point["id"]
    next_id = int(old_ids.max()) + 1 if len(old_ids) > 0 else 0
    point: dict[str, Any] = {
        "id": np.concatenate([old_ids, np.arange(next_id, next_id + n_loops, dtype=np.uint64)]),
    }
    has_skin = "skin_joint" in tables.point and "skin_weight" in tables.point
    if has_skin:
        new_j, new_w = _average_skin_for_loops(tables.point["skin_joint"], tables.point["skin_weight"], loops)
        point["skin_joint"] = np.concatenate([tables.point["skin_joint"], new_j], axis=0)
        point["skin_weight"] = np.concatenate([tables.point["skin_weight"], new_w], axis=0)
    skip = {"id", "skin_joint", "skin_weight"} if has_skin else {"id"}
    for name, array in tables.point.items():
        if name in skip:
            continue
        if np.issubdtype(array.dtype, np.floating) and name not in _CAP_ZERO_POINT_ATTRS:
            point[name] = _cap_float_column(array, loops, unit=name in _UNIT_POINT_VECTORS)
        else:
            point[name] = np.concatenate([array, np.zeros((n_loops, *array.shape[1:]), dtype=array.dtype)], axis=0)
    return point


def _cap_corner_normals(positions: NDArray[Any], cap_tris: Sequence[tuple[int, int, int]]) -> NDArray[np.float32]:
    tri_arr = np.asarray(cap_tris, dtype=np.intp)
    p0, p1, p2 = positions[tri_arr[:, 0]], positions[tri_arr[:, 1]], positions[tri_arr[:, 2]]
    raw = np.asarray(np.cross((p1 - p0).astype(np.float64), (p2 - p0).astype(np.float64)), dtype=np.float64)
    lengths = np.asarray(np.linalg.norm(raw, axis=1, keepdims=True), dtype=np.float64)
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(tri_arr), 1))
    valid = lengths[:, 0] > EPS
    normals[valid] = raw[valid] / lengths[valid]
    return np.asarray(np.repeat(normals, TRIANGLE, axis=0), dtype=np.float32)


def _cap_corner_uvs(tables: MeshTables, loops: Sequence[Sequence[int]], n_added: int) -> NDArray[Any]:
    ec = polygon_boundary_edge_corners(tables.corner, tables.face)
    old_uv = tables.corner["uv"]
    uv = np.asarray(old_uv, dtype=np.float64)
    corner_pts = tables.corner["point"]
    added_uv = np.zeros((n_added, old_uv.shape[1]), dtype=old_uv.dtype)
    cursor = 0
    for loop in loops:
        count = len(loop)
        edge_uvs = [edge_uv_endpoints(corner_pts, uv, ec, loop[i], loop[(i + 1) % count]) for i in range(count)]
        center_uv = np.mean([uv_u for uv_u, _ in edge_uvs], axis=0)
        for uv_u, uv_v in edge_uvs:
            added_uv[cursor] = uv_v
            added_uv[cursor + 1] = uv_u
            added_uv[cursor + 2] = center_uv
            cursor += TRIANGLE
    return added_uv


def _cap_corner_columns(
    tables: MeshTables,
    loops: Sequence[Sequence[int]],
    positions: NDArray[Any],
    cap_tris: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    cap_corners = np.asarray(cap_tris, dtype=np.uint32).reshape(-1)
    n_added = len(cap_corners)
    corner: dict[str, Any] = {"point": np.concatenate([tables.corner["point"], cap_corners])}
    if "normal" in tables.corner:
        added_normals = _cap_corner_normals(positions, cap_tris)
        corner["normal"] = np.concatenate([tables.corner["normal"], added_normals], axis=0)
    if "uv" in tables.corner:
        corner["uv"] = np.concatenate([tables.corner["uv"], _cap_corner_uvs(tables, loops, n_added)], axis=0)
    for name, array in tables.corner.items():
        if name not in {"point", "normal", "uv"}:
            corner[name] = np.concatenate([array, np.zeros((n_added, *array.shape[1:]), dtype=array.dtype)], axis=0)
    return corner


def _cap_face_columns(tables: MeshTables, n_added: int, region: str) -> tuple[dict[str, Any], list[int]]:
    old_ids = tables.face["id"]
    old_count = len(old_ids)
    next_id = int(old_ids.max()) + 1 if old_count > 0 else 0
    new_ids = np.arange(next_id, next_id + n_added, dtype=np.uint64)
    region_key = f"region/{region}"
    region_mask = np.zeros(old_count + n_added, dtype=bool)
    if region_key in tables.face:
        region_mask[:old_count] = tables.face[region_key]
    region_mask[old_count:] = True
    face: dict[str, Any] = {
        "id": np.concatenate([old_ids, new_ids]),
        "size": np.concatenate([tables.face["size"], np.full(n_added, TRIANGLE, dtype=np.uint32)]),
        region_key: region_mask,
    }
    for name, array in tables.face.items():
        if name not in {"id", "size", region_key}:
            face[name] = np.concatenate([array, np.zeros((n_added, *array.shape[1:]), dtype=array.dtype)], axis=0)
    return face, [int(fid) for fid in new_ids]


def cap_holes_tables(
    tables: MeshTables,
    *,
    region: str = "cap",
) -> tuple[dict[str, dict[str, Any]] | None, dict[str, Any]]:
    """Build updated point, corner, and face columns closing every open boundary loop."""
    if not region:
        message = "region must not be empty"
        raise ValueError(message)
    loops = polygon_boundary_loops(polygon_faces(tables.corner, tables.face))
    if not loops:
        return None, {"loops": 0, "added_points": 0, "added_faces": 0, "cap_face_ids": []}
    base_point = len(tables.point["position"])
    cap_tris = [
        (loop[(idx + 1) % len(loop)], loop[idx], base_point + offset)
        for offset, loop in enumerate(loops)
        for idx in range(len(loop))
    ]
    point = _cap_point_columns(tables, loops)
    corner = _cap_corner_columns(tables, loops, point["position"], cap_tris)
    face, cap_face_ids = _cap_face_columns(tables, len(cap_tris), region)
    report = {
        "loops": len(loops),
        "added_points": len(loops),
        "added_faces": len(cap_tris),
        "cap_face_ids": cap_face_ids,
    }
    return {"point": point, "corner": corner, "face": face}, report
