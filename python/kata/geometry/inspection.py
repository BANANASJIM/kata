"""Subdivision and polygon intersections for inspecting a Geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kata.core import packing
from kata.core.value import Geometry
from kata.kernels import native
from kata.kernels.mesh import queries

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def limit(geometry: Geometry, level: int, *, regions: bool = True) -> Geometry:
    """Evaluate the shape without resampling unrelated point, corner and edge attributes."""
    edge = (
        {"point": geometry.edge["point"], "crease": geometry.edge["crease"]}
        if "point" in geometry.edge and "crease" in geometry.edge
        else {}
    )
    point = {k: geometry.point[k] for k in ("id", "position", "corner_sharpness") if k in geometry.point}
    face = {k: geometry.face[k] for k in ("id", "size")}
    if regions:
        face.update({k: geometry.face[k] for k in geometry.face if k.startswith("region/")})
    cage = Geometry(point=point, corner={"point": geometry.corner["point"]}, face=face, edge=edge)
    raw, _ = native.subd_evaluate(packing.from_geometry(cage), level, derivatives=False)
    return packing.to_geometry(raw)


def triangle_face_ids(geometry: Geometry) -> NDArray[np.uint64]:
    ids: NDArray[np.uint64] = geometry.face["id"][packing.triangle_faces(geometry)]
    return ids


def intersections(
    a: Geometry, b: Geometry | None = None, *, touch: float | None = None
) -> dict[str, NDArray[np.uint64]]:
    """Pairs of stable polygon IDs, split into crossing and touching pairs."""
    second = () if b is None else (b.point["position"], packing.triangles(b))
    raw = native.intersecting_faces(a.point["position"], packing.triangles(a), *second, touch=touch)
    ids = triangle_face_ids(a)
    return queries.face_pairs(raw, ids, ids if b is None else triangle_face_ids(b), self_mode=b is None)
