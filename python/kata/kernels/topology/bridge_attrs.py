"""Pure-array attribute concatenation and interpolation for bridged polygon meshes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals as normals_kernel
from kata.kernels.mesh import assemble as mesh_assemble
from kata.kernels.mesh import seam_sync as mesh_seam_sync
from kata.kernels.mesh import topology as mesh_topology
from kata.kernels.mesh import weld as mesh_weld
from kata.kernels.mesh.topology import MeshTables

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.combine import SkinRemapFn, WholePolicy

_TRI = mesh_topology.TRIANGLE
_TANGENT4_DIM = 4
_UNIT_POINT_VECTORS = frozenset({"normal", "outline_normal", "curve_normal"})
_ZERO_POINT_ATTRS = frozenset({"corner_sharpness"})
_DEFAULT_UP = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_DEFAULT_TAN = np.array([1.0, 0.0, 0.0], dtype=np.float64)


def combine_unwelded(
    tables_a: MeshTables,
    tables_b: MeshTables,
    remap_skin_joints: SkinRemapFn,
    whole_policies: Mapping[str, WholePolicy],
) -> tuple[MeshTables, int, list[str]]:
    """Concatenate two geometries without welding, keeping `a` IDs intact and preserving regions/lines."""
    n_a = len(tables_a.point["position"])
    n_total = n_a + len(tables_b.point["position"])
    ident = np.arange(n_total, dtype=np.uint32)
    weld_res = mesh_weld.WeldResult(ident, np.ones(n_total, dtype=bool), ident, 0.0, {}, [set(), set()])
    combined, warnings = mesh_assemble.combine_pair(
        ("a", "b"), [tables_a, tables_b], weld_res, remap_skin_joints, whole_policies
    )
    return MeshTables(**combined, point_rules=tables_a.point_rules), n_a, warnings


def _interp_skin_columns(
    j_old: NDArray[Any],
    w_old: NDArray[Any],
    new_sources: Sequence[Sequence[tuple[int, float]]],
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    j_arr = np.asarray(j_old, dtype=np.uint16)
    w_arr = np.asarray(w_old, dtype=np.float32)
    was_1d = j_arr.ndim == 1
    j2 = j_arr[:, None] if was_1d else j_arr
    w2 = w_arr[:, None] if was_1d else w_arr
    n_new, width = len(new_sources), int(j2.shape[1])
    new_j = np.zeros((n_new, width), dtype=np.uint16)
    new_w = np.zeros((n_new, width), dtype=np.float32)
    for k, srcs in enumerate(new_sources):
        merged: dict[int, float] = {}
        for orig_i, sw in srcs:
            for ji, jw in mesh_seam_sync.row_skin_dict(j2, w2, orig_i).items():
                merged[ji] = merged.get(ji, 0.0) + sw * jw
        jl, wl = mesh_seam_sync.pack_skin_dict(merged, width)
        new_j[k] = np.asarray(jl, dtype=np.uint16)
        new_w[k] = np.asarray(wl, dtype=np.float32)
    return (
        np.concatenate([j_arr, new_j[:, 0] if was_1d else new_j], axis=0),
        np.concatenate([w_arr, new_w[:, 0] if was_1d else new_w], axis=0),
    )


def _interp_single_point_column(
    name: str,
    arr: NDArray[Any],
    new_sources: Sequence[Sequence[tuple[int, float]]],
    relax_deltas: NDArray[np.float64],
) -> NDArray[Any]:
    n_new = len(new_sources)
    if name in _ZERO_POINT_ATTRS:
        return np.concatenate([arr, np.zeros((n_new, *arr.shape[1:]), dtype=arr.dtype)], axis=0)
    if np.issubdtype(arr.dtype, np.floating):
        arr_f64 = np.asarray(arr, dtype=np.float64)
        added = np.zeros((n_new, *arr.shape[1:]), dtype=np.float64)
        for k, srcs in enumerate(new_sources):
            for orig_i, sw in srcs:
                added[k] += sw * arr_f64[orig_i]
        if name == "rest":
            added += relax_deltas
        elif name in _UNIT_POINT_VECTORS:
            added, _ = normals_kernel.safe_normalize(added)
        return np.concatenate([arr, added.astype(arr.dtype)], axis=0)
    added_int = np.zeros((n_new, *arr.shape[1:]), dtype=arr.dtype)
    for k, srcs in enumerate(new_sources):
        if srcs:
            added_int[k] = arr[max(srcs, key=lambda item: item[1])[0]]
    return np.concatenate([arr, added_int], axis=0)


def _new_ids(used: NDArray[np.uint64], count: int) -> NDArray[np.uint64]:
    if not count:
        return np.empty(0, dtype=np.uint64)
    start = int(used.max()) + 1
    if start + count - 1 <= np.iinfo(np.uint64).max:
        return np.arange(count, dtype=np.uint64) + np.uint64(start)
    # At most len(used) of these candidates can be taken, even if the largest ID is in use.
    candidates = np.arange(len(used) + count, dtype=np.uint64)
    return np.setdiff1d(candidates, used)[:count]


def interp_point_columns(
    tables: MeshTables,
    new_pos_f64: NDArray[np.float64],
    new_sources: Sequence[Sequence[tuple[int, float]]],
    relax_deltas: NDArray[np.float64],
) -> tuple[dict[str, Any], list[int]]:
    """Append newly created bridge points with fresh `uint64` IDs and interpolated point attributes."""
    n_new = len(new_pos_f64)
    old_ids = np.asarray(tables.point["id"], dtype=np.uint64)
    new_ids = _new_ids(old_ids, n_new)
    point: dict[str, Any] = {
        "id": np.concatenate([old_ids, new_ids]),
        "position": np.concatenate([tables.point["position"], new_pos_f64.astype(np.float32)], axis=0),
    }
    if n_new == 0:
        return {**tables.point, **point}, []
    has_skin = "skin_joint" in tables.point and "skin_weight" in tables.point
    if has_skin:
        point["skin_joint"], point["skin_weight"] = _interp_skin_columns(
            tables.point["skin_joint"], tables.point["skin_weight"], new_sources
        )
    skip = {"id", "position", "skin_joint", "skin_weight"} if has_skin else {"id", "position"}
    for name, arr in tables.point.items():
        if name not in skip:
            point[name] = _interp_single_point_column(name, arr, new_sources, relax_deltas)
    return point, [int(pid) for pid in new_ids.tolist()]


def bridge_corner_columns(
    tables: MeshTables,
    point: Mapping[str, Any],
    bridge_faces: Sequence[Sequence[int]],
    uv: NDArray[Any] | None,
) -> dict[str, Any]:
    """Append bridge face corners with synthesized normals, interpolated UVs, and orthogonal tangents."""
    new_corners = np.asarray([v for f in bridge_faces for v in f], dtype=np.uint32)
    n_added = len(new_corners)
    all_corners = np.concatenate([tables.corner["point"], new_corners])
    all_sizes = np.concatenate([tables.face["size"], np.asarray([len(f) for f in bridge_faces], dtype=np.uint32)])
    corner: dict[str, Any] = {"point": all_corners}

    vnorm = normals_kernel.unit_vertex_normals(point["position"], all_corners, all_sizes)
    added_normals = vnorm[new_corners].astype(np.float32)

    if "normal" in tables.corner:
        corner["normal"] = np.concatenate([tables.corner["normal"], added_normals], axis=0)
    if "shading_normal" in tables.corner:
        corner["shading_normal"] = np.concatenate([tables.corner["shading_normal"], added_normals], axis=0)
    if uv is not None:
        corner["uv"] = uv
    if "tangent" in tables.corner:
        tail = tables.corner["tangent"].shape[1:]
        tan3 = normals_kernel.orthogonalize_tangents(
            np.broadcast_to(_DEFAULT_TAN, (n_added, _TRI)), added_normals.astype(np.float64), _DEFAULT_UP
        )
        added_tan = (
            np.column_stack([tan3, np.ones(n_added, dtype=np.float64)]).astype(np.float32)
            if tail == (_TANGENT4_DIM,)
            else tan3.astype(np.float32)
        )
        corner["tangent"] = np.concatenate([tables.corner["tangent"], added_tan], axis=0)

    for name, arr in tables.corner.items():
        if name not in {"point", "normal", "shading_normal", "uv", "tangent"}:
            corner[name] = np.concatenate([arr, np.zeros((n_added, *arr.shape[1:]), dtype=arr.dtype)], axis=0)
    return corner


def bridge_face_columns(
    tables: MeshTables,
    bridge_faces: Sequence[Sequence[int]],
    loop_a_set: set[int],
) -> tuple[dict[str, Any], list[int]]:
    """Append bridge faces with fresh `uint64` IDs while preserving existing regions and inheriting material."""
    n_added = len(bridge_faces)
    old_ids = np.asarray(tables.face["id"], dtype=np.uint64)
    new_ids = _new_ids(old_ids, n_added)
    face: dict[str, Any] = {
        "id": np.concatenate([old_ids, new_ids]),
        "size": np.concatenate([tables.face["size"], np.asarray([len(f) for f in bridge_faces], dtype=np.uint32)]),
    }
    mat_val = 0
    if "material" in tables.face and len(tables.face["material"]) > 0:
        faces_old = mesh_topology.polygon_faces(tables.corner, tables.face)
        for f_idx, verts in enumerate(faces_old):
            if any(v in loop_a_set for v in verts):
                mat_val = int(tables.face["material"][f_idx])
                break
        face["material"] = np.concatenate(
            [tables.face["material"], np.full(n_added, mat_val, dtype=tables.face["material"].dtype)]
        )
    for name, arr in tables.face.items():
        if name in {"id", "size", "material"}:
            continue
        if name.startswith("region/"):
            face[name] = np.concatenate([arr, np.zeros(n_added, dtype=bool)])
        else:
            face[name] = np.concatenate([arr, np.zeros((n_added, *arr.shape[1:]), dtype=arr.dtype)], axis=0)
    return face, [int(fid) for fid in new_ids.tolist()]
