"""Pure-array attribute concatenation and interpolation for bridged polygon meshes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals as normals_kernel
from kata.kernels.mesh import assemble as mesh_assemble
from kata.kernels.mesh import carry
from kata.kernels.mesh import topology as mesh_topology
from kata.kernels.mesh import weld as mesh_weld
from kata.kernels.mesh.topology import MeshTables
from kata.kernels.topology.bridge_uv import fill_corners

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.combine import SkinRemapFn

type _Weights = Sequence[Sequence[tuple[int, float]]]


def combine_unwelded(
    tables_a: MeshTables,
    tables_b: MeshTables,
    remap_skin_joints: SkinRemapFn,
) -> tuple[MeshTables, int, list[str]]:
    """Concatenate two geometries without welding, keeping `a` IDs intact and preserving regions/lines."""
    n_a = len(tables_a.point["position"])
    n_total = n_a + len(tables_b.point["position"])
    ident = np.arange(n_total, dtype=np.uint32)
    weld_res = mesh_weld.WeldResult(ident, np.ones(n_total, dtype=bool), ident, 0.0, {}, [set(), set()])
    combined, warnings = mesh_assemble.combine_pair(("a", "b"), [tables_a, tables_b], weld_res, remap_skin_joints)
    return MeshTables(**combined, rule=tables_a.rule), n_a, warnings


def bridge_point_columns(
    tables: MeshTables, positions: NDArray[np.float64], sources: _Weights
) -> tuple[dict[str, Any], list[int]]:
    """Append the new points of the bridge, with new IDs and the other columns from the rims."""
    ids = mesh_topology.fresh_ids(np.asarray(tables.point["id"], dtype=np.uint64), len(positions))
    made = {"id": ids, "position": positions}
    return carry.appended(tables, "point", made, carry.sources(sources)), ids.tolist()


def _corner_sources(tables: MeshTables, corners: NDArray[np.uint32], sources: _Weights) -> carry.Sources:
    """Where the corners of the bridge come from: those that the rims have at the points each one comes from."""
    held: dict[int, list[int]] = {}
    for edge, pair in mesh_topology.polygon_boundary_edge_corners(tables.corner, tables.face).items():
        for row, corner in zip(edge, pair, strict=True):
            held.setdefault(row, []).append(corner)
    old = len(tables.point["id"])
    rows = [[(row, 1.0)] if row < old else sources[row - old] for row in corners.tolist()]
    return carry.sources([[(at, weight / len(held[p])) for p, weight in row for at in held[p]] for row in rows])


def bridge_corner_columns(
    tables: MeshTables,
    point: Mapping[str, Any],
    bridge_faces: Sequence[Sequence[int]],
    uv: NDArray[Any] | None,
    sources: _Weights,
) -> dict[str, Any]:
    """Append the corners of the bridge: `uv` as given, normals and tangents of its surface, others from the rims."""
    corners = np.asarray([v for face in bridge_faces for v in face], dtype=np.uint32)
    sizes = np.asarray([len(face) for face in bridge_faces], dtype=np.int64)
    positions = np.asarray(point["position"], dtype=np.float64)
    made = {
        name: fill_corners(tables, name, positions, bridge_faces)
        for name in tables.corner
        if carry.is_uv(name) and name != "uv"
    }
    basis = None
    if uv is not None:
        made["uv"] = uv
        basis = normals_kernel.uv_corner_basis(positions, corners.astype(np.intp), sizes, uv.astype(np.float64))
    all_corners, all_sizes = (
        np.concatenate([old, new]) for old, new in ((tables.corner["point"], corners), (tables.face["size"], sizes))
    )
    normals = normals_kernel.unit_vertex_normals(positions, all_corners, all_sizes)[corners]
    made |= {"point": corners, **carry.on_surface(tables, "corner", normals, basis)}
    return carry.appended(tables, "corner", made, _corner_sources(tables, corners, sources))


def bridge_face_columns(
    tables: MeshTables,
    bridge_faces: Sequence[Sequence[int]],
    loop_a_set: set[int],
) -> tuple[dict[str, Any], list[int]]:
    """Append the faces of the bridge, in no region, with new IDs and the other columns of a face on the first rim."""
    count = len(bridge_faces)
    ids = mesh_topology.fresh_ids(np.asarray(tables.face["id"], dtype=np.uint64), count)
    made = {name: np.zeros(count, dtype=bool) for name in tables.face if name.startswith("region/")}
    made |= {"id": ids, "size": np.array([len(face) for face in bridge_faces])}
    old = mesh_topology.polygon_faces(tables.corner, tables.face)
    beside = next(row for row, face in enumerate(old) if not loop_a_set.isdisjoint(face))
    return carry.appended(tables, "face", made, carry.copies(np.full(count, beside))), ids.tolist()
