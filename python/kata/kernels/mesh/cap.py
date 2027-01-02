"""Pure-array centroid triangle-fan hole capping for open polygon meshes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals as normals_kernel
from kata.kernels.mesh import carry
from kata.kernels.mesh.seam_topology import SeamTopology, build_seam_topology
from kata.kernels.mesh.topology import (
    TRIANGLE,
    fresh_ids,
    polygon_boundary_loops,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables

_FALLBACK_NORMAL = (0.0, 0.0, 1.0)


def _unit(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    unit, valid = normals_kernel.safe_normalize(vectors)
    unit[~valid] = _FALLBACK_NORMAL
    return unit


def _rim_corners(topo: SeamTopology, loops: Sequence[Sequence[int]]) -> list[NDArray[np.intp]]:
    """For each loop, the two corners `(E, 2)` at the ends of each edge along it, in the face there."""
    return [
        np.array([topo.edge_corner_pair(u, v) for u, v in zip(loop, [*loop[1:], loop[0]], strict=True)])
        for loop in loops
    ]


def _each(rows: NDArray[np.intp]) -> list[tuple[int, float]]:
    """Rows that count the same."""
    return [(row, 1.0) for row in rows.tolist()]


def _cap_corners(
    tables: MeshTables,
    rims: Sequence[NDArray[np.intp]],
    triangles: NDArray[np.intp],
    positions: NDArray[np.float64],
    normals: NDArray[np.float64],
) -> dict[str, Any]:
    # Each triangle takes the corners of the face across its own edge, so that a UV seam on the rim stays one.
    ends = np.concatenate(rims)
    given = carry.sources([*map(_each, ends.reshape(-1, 1)), *(_each(rim[:, 0]) for rim in rims)])
    start = 2 * np.arange(len(ends))
    center = 2 * len(ends) + triangles[:, 2] - triangles[0, 2]
    take = np.column_stack([start + 1, start, center]).ravel()
    basis = None
    if "uv" in tables.corner:
        uv = carry.sample(tables.corner["uv"], given, tables.rule("corner", "uv"))[take].astype(np.float64)
        sizes = np.full(len(ends), TRIANGLE)
        basis = normals_kernel.uv_corner_basis(positions, triangles.ravel(), sizes, uv)
    surface = carry.on_surface(tables, "corner", np.repeat(normals, TRIANGLE, axis=0), basis)
    return carry.appended(tables, "corner", {"point": triangles.ravel(), **surface}, given, take)


def _cap_faces(tables: MeshTables, rims: Sequence[NDArray[np.intp]], region: str) -> dict[str, Any]:
    counts = [len(rim) for rim in rims]
    added = sum(counts)
    face_of = np.repeat(np.arange(len(tables.face["size"])), tables.face["size"])
    made = {name: np.zeros(added, dtype=bool) for name in tables.face if name.startswith("region/")}
    made |= {"id": fresh_ids(tables.face["id"], added), "size": np.full(added, TRIANGLE)}
    beside = carry.sources([_each(face_of[rim[:, 0]]) for rim in rims])
    face = carry.appended(tables, "face", made, beside, np.repeat(np.arange(len(rims)), counts))
    old = tables.face.get(region, np.zeros(len(tables.face["id"]), dtype=bool))
    return face | {region: np.concatenate([old, np.ones(added, dtype=bool)])}


def cap_holes_tables(
    tables: MeshTables,
    *,
    region: str = "cap",
) -> tuple[dict[str, dict[str, Any]] | None, dict[str, Any]]:
    """Build updated point, corner, and face columns closing every open boundary loop."""
    if not region:
        message = "region must not be empty"
        raise ValueError(message)
    topo = build_seam_topology(tables)
    loops = polygon_boundary_loops(topo.faces)
    if not loops:
        return None, {"loops": 0, "added_points": 0, "added_faces": 0, "cap_face_ids": []}
    old_positions = tables.point["position"]
    rims = _rim_corners(topo, loops)
    rim_corners = np.concatenate(rims)
    corner_pts = np.asarray(tables.corner["point"], dtype=np.intp)
    raw_u = corner_pts[rim_corners[:, 0]]
    raw_v = corner_pts[rim_corners[:, 1]]
    loop_of = np.repeat(np.arange(len(loops)), [len(loop) for loop in loops])
    triangles = np.column_stack([raw_v, raw_u, len(old_positions) + loop_of])
    around = carry.sources([_each(np.asarray(loop)) for loop in loops])
    centers = carry.sample(old_positions, around, tables.rule("point", "position"))
    positions = np.concatenate([old_positions, centers]).astype(np.float64)
    a, b, c = positions[triangles].transpose(1, 0, 2)
    areas = np.cross(b - a, c - a)
    center_areas = np.zeros((len(loops), TRIANGLE))
    np.add.at(center_areas, loop_of, areas)

    made = {"id": fresh_ids(tables.point["id"], len(loops)), "position": centers}
    point = carry.appended(tables, "point", made | carry.on_surface(tables, "point", _unit(center_areas)), around)
    corner = _cap_corners(tables, rims, triangles, positions, _unit(areas))
    face = _cap_faces(tables, rims, f"region/{region}")
    report = {
        "loops": len(loops),
        "added_points": len(loops),
        "added_faces": len(triangles),
        "cap_face_ids": face["id"][-len(triangles) :].tolist(),
    }
    return {"point": point, "corner": corner, "face": face}, report
