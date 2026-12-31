"""Move the points of a Geometry together with the directions, morphs and rest shape they carry."""

from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata.core import packing
from kata.core.value import Geometry
from kata.geometry import transfer
from kata.kernels import native, turn

_TRANSPORTS = ("surface", "vertex")


def by_matrix(geometry: Geometry, linear: NDArray[Any], offset: NDArray[Any], *, update_rest: bool = False) -> Geometry:
    """Take every point to `linear @ point + offset`. A reflection also reverses winding, tangent signs and twist."""
    point: dict[str, Any] = {"position": geometry.point["position"] @ linear.T + offset}
    if update_rest and "rest" in geometry.point:
        point["rest"] = geometry.point["rest"] @ linear.T + offset
    point |= turn.columns_by_matrix(geometry.point, partial(transfer.rule, "point"), linear)
    corner: dict[str, Any] = {**turn.columns_by_matrix(geometry.corner, partial(transfer.rule, "corner"), linear)}
    whole: dict[str, Any] = {}
    if np.linalg.det(linear) < 0.0:
        if "curve_twist" in geometry.point:
            point["curve_twist"] = -geometry.point["curve_twist"]
        corner, whole = packing.flip_winding(geometry, corner)
    return geometry.replace(point=point, corner=corner, whole=whole)


def _turns(element: str, name: str) -> bool:
    rule = transfer.rule(element, name)
    return "transform" in rule or rule.get("space") == "vector"


def _directions(geometry: Geometry) -> tuple[list[str], list[str]]:
    """Names of the point and corner columns that turn with the surface."""
    return [n for n in geometry.point if _turns("point", n)], [n for n in geometry.corner if _turns("corner", n)]


def turned(geometry: Geometry, after: NDArray[np.float32]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Point and corner directions for points moved to `after`, turned with the surface or line around each point."""
    point, corner = _directions(geometry)
    if not point and not corner:
        return {}, {}
    if packing.has_faces(geometry):
        rotations = native.ring_rotations(geometry.point["position"], after, packing.triangles(geometry))
    elif len(geometry.edge.get("point", ())) > 0:
        rotations = turn.on_lines(geometry.point["position"], after, geometry.edge["point"])
    else:
        return {}, {}
    return by_rotations(geometry, rotations)


def by_rotations(geometry: Geometry, rotations: NDArray[np.float64]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Point and corner directions, each turned by the rotation of its point."""
    turned_points = (rotations != np.eye(3)).any(axis=(1, 2))
    point, corner = _directions(geometry)

    def turn_column(name: str, values: NDArray[Any], at: Any) -> NDArray[np.float32]:
        change = turn.tangents if name == "tangent" else turn.rows
        return change(values, rotations[at], turned_points[at])

    return (
        {name: turn_column(name, geometry.point[name], slice(None)) for name in point},
        {name: turn_column(name, geometry.corner[name], geometry.corner["point"]) for name in corner},
    )


def hinges_after(geometry: Geometry, deltas: NDArray[Any]) -> dict[str, Any]:
    """The hinge column, if there is one, after a local edit, which leaves the centre the skin turns about in place."""
    if packing.HINGE not in geometry.point:
        return {}
    hinge = geometry.point[packing.HINGE]
    # A point with a zero hinge has no centre.
    return {packing.HINGE: hinge - np.where(hinge.any(axis=1, keepdims=True), deltas, 0.0)}


def _move_faces(geometry: Geometry, deltas: NDArray[Any], transport: str) -> tuple[Geometry, dict[str, Any]]:
    # Packing merges corner splits by ID. Use row IDs so it only undoes splits it created.
    row_ids = np.arange(len(deltas), dtype=np.uint64)
    mesh = packing.from_geometry(geometry.replace(point={"id": row_ids}))
    shifts = deltas[mesh["point_ids"]].astype(np.float32)
    out_mesh, notes = native.displace_mesh(mesh, shifts, transport=transport)
    out = packing.to_geometry(out_mesh, whole=geometry.whole)
    return out.replace(point={"id": geometry.point["id"]}), notes


def by_deltas(geometry: Geometry, deltas: NDArray[Any], transport: str) -> tuple[Geometry, dict[str, Any]]:
    """Add a delta to every point row. `transport` picks how morphs follow: with the `surface` or with their `vertex`.

    Directions turn with the surface or line. A hinge keeps its centre. Returns notes for the step's report.
    """
    if transport not in _TRANSPORTS:
        message = f"unknown transport {transport!r}; use 'surface' or 'vertex'"
        raise ValueError(message)
    if not np.isfinite(deltas).all():
        message = "deltas must be finite"
        raise ValueError(message)
    if "rest" not in geometry.point and not any(_directions(geometry)):
        return geometry.replace(point={"position": geometry.point["position"].astype(np.float64) + deltas}), {}

    faces = packing.has_faces(geometry)
    out, notes = _move_faces(geometry, deltas, transport) if faces else (geometry, {})

    # The kernel leaves points of no face where they are.
    isolated = deltas.any(axis=1)
    if "point" in geometry.corner:
        isolated[geometry.corner["point"]] = False
    if isolated.any():
        moved = {name: out.point[name].astype(np.float64) for name in ("position", "rest") if name in out.point}
        for values in moved.values():
            values[isolated] += deltas[isolated]
        directions = {} if faces else turned(geometry, moved["position"].astype(np.float32))[0]
        hinges = hinges_after(out, np.where(isolated[:, None], deltas, 0.0))
        out = out.replace(point=moved | directions | hinges)
    return out, notes
