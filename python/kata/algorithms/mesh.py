"""Mesh geometry steps (weld, flip_caps, sheets) and read-only mesh queries."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Geometry
from kata.kernels import native

TRIANGLE = 3


def _same_rows(values: NDArray[Any], targets: NDArray[Any]) -> NDArray[np.bool_]:
    cols = math.prod(values.shape[1:])
    a = values.reshape(len(values), cols)
    b = targets.reshape(len(targets), cols)
    if np.issubdtype(a.dtype, np.floating):
        bits = np.dtype(f"u{a.dtype.itemsize}")
        a, b = np.ascontiguousarray(a).view(bits), np.ascontiguousarray(b).view(bits)
    return np.asarray((a == b).all(axis=1))


def _remap_flipped_corners(geometry: Geometry, triangles: NDArray[np.uint32], touched: list[int]) -> dict[str, Any]:
    corner: dict[str, Any] = {"point": triangles.reshape(-1)}
    extra = [name for name in geometry.corner if name != "point"]
    if not extra or not touched:
        return corner
    old_corners = geometry.corner["point"].reshape(-1, TRIANGLE)
    order = np.arange(len(geometry.corner["point"]), dtype=np.intp)
    pool: dict[int, int] = {}
    for face in touched:
        for slot in range(TRIANGLE):
            pool[int(old_corners[face, slot])] = face * TRIANGLE + slot
    for face in touched:
        local = {int(old_corners[face, slot]): face * TRIANGLE + slot for slot in range(TRIANGLE)}
        for slot in range(TRIANGLE):
            point = int(triangles[face, slot])
            order[face * TRIANGLE + slot] = local.get(point, pool[point])
    for name in extra:
        corner[name] = geometry.corner[name][order]
    return corner


@register(id="weld")
def weld(geometry: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Merge points with equal positions into the first of them.

    Returns the welded geometry and a report with `vertices` `[before, after]`, `differing` (point attributes
    whose merged rows differed from the kept row) and `degenerate_faces`. Corner attributes stay on corners;
    `edge["point"]`, when present, is remapped to the welded point rows.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]],
    ...     [0, 1, 2, 4, 5, 3],
    ... )
    >>> welded, report = weld(g)
    >>> report["vertices"]
    [6, 4]
    """
    first = native.position_remap(geometry.point["position"])
    kept = first == np.arange(len(first), dtype=np.uint32)
    slot = np.empty(len(first), dtype=np.uint32)
    slot[kept] = np.arange(int(kept.sum()), dtype=np.uint32)
    remap = slot[first]
    differing: dict[str, int] = {}
    for name, array in geometry.point.items():
        if name == "position":
            continue
        count = int((~_same_rows(array, array[first])).sum())
        if count:
            differing[name] = count
    point = {name: array[kept] for name, array in geometry.point.items()}
    changes: dict[str, Mapping[str, Any]] = {"point": point, "corner": {"point": remap[geometry.corner["point"]]}}
    if "point" in geometry.edge:
        changes["edge"] = {"point": remap[geometry.edge["point"]]}
    out = geometry.replace(**changes)
    tri = packing.triangles(out)
    degenerate = int(((tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])).sum())
    report = {
        "vertices": [len(first), int(kept.sum())],
        "differing": differing,
        "degenerate_faces": degenerate,
    }
    return out, report


@register(id="flip_caps")
def flip_caps(geometry: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Flip outer edges of interior three-face caps using geometry-central until none remain or caps repeat.

    Judges face quality on `rest` when present, else `position`. Keeps point rows, point IDs and face IDs;
    rewires only flipped faces and carries their corner attributes with each corner's point. Returns the updated
    geometry and a report with `caps` (initial cap point IDs), `flips` (`[{cap, removed, added, faces}]`),
    `kept` (remaining cap point IDs), `finished`, `faces` (changed face indices) and `hinge_faults`.

    >>> from kata.core.value import Geometry
    >>> pts = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2 / 3, 1 / 3, 0]]
    >>> g = Geometry.polygons(pts, [0, 1, 4, 1, 2, 4, 2, 0, 4, 0, 2, 3])
    >>> opened, report = flip_caps(g)
    >>> report["finished"], report["hinge_faults"]
    (True, 0)
    """
    if (geometry.face["size"] != TRIANGLE).any():
        message = "flip_caps needs a triangle geometry"
        raise ValueError(message)
    judged = geometry.point.get("rest", geometry.point["position"])
    triangles, raw = native.flip_caps(judged, packing.triangles(geometry))
    ids = geometry.point["id"]
    report = {
        "caps": [int(ids[row]) for row in raw["caps"]],
        "flips": [
            {
                "cap": int(ids[flip["cap"]]),
                "removed": [int(ids[row]) for row in flip["removed"]],
                "added": [int(ids[row]) for row in flip["added"]],
                "faces": flip["faces"],
            }
            for flip in raw["flips"]
        ],
        "kept": [int(ids[row]) for row in raw["kept"]],
        "finished": raw["finished"],
        "faces": raw["faces"],
        "hinge_faults": raw["hinge_faults"],
    }
    corner = _remap_flipped_corners(geometry, triangles, raw["faces"])
    return geometry.replace(corner=corner), report


@register(id="sheets")
def sheets(grids: Mapping[str, Any]) -> tuple[Geometry, dict[str, Any]]:
    """Connect named sample grids into one triangulated Geometry with station-based stable IDs.

    Down cross across faces out (unless reversed by `flip`; `mirror` reflects X in every state and corrects
    winding). `grids` maps each name to `{rows: [R, C, 3], states?: {name: [R, C, 3]}, uvs?: [R, C, 2], closed?,
    flip?, mirror?}`. `closed=True` repeats the first column at the end for a seam, so custom `uvs` must supply
    `C + 1` pairs per row. Writes `corner["uv"]`, `corner["normal"]`, `point["morph/<state>"]` and
    `face["region/<name>"]`, and returns `(geometry, {"charts": ...})`.

    >>> g, report = sheets({"tile": {"rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]}})
    >>> len(g.face["size"]), sorted(report["charts"])
    (2, ['tile'])
    """
    built = native.sheets(grids)
    faces = len(built["indices"])
    attributes: dict[str, Any] = {}
    for name, indices in built["regions"].items():
        mask = np.zeros(faces, dtype=bool)
        mask[indices] = True
        attributes[f"region/{name}"] = {"values": mask, "level": "face"}
    geometry = packing.to_geometry(
        {
            "positions": built["positions"],
            "indices": built["indices"],
            "point_ids": built["point_ids"],
            "face_ids": built["face_ids"],
            "uvs": built["uvs"],
            "normals": built["normals"],
            "morphs": {name: morph["positions"] for name, morph in built["morphs"].items()},
            "attributes": attributes,
        }
    )
    return geometry, {"charts": built["charts"]}


@query(id="vertex_normals")
def vertex_normals(geometry: Geometry) -> NDArray[np.float32]:
    """Smooth unit vertex normals (meshoptimizer), averaged across equal-position seams."""
    return native.vertex_normals(geometry.point["position"], packing.triangles(geometry))


@query(id="boundary_loops")
def boundary_loops(geometry: Geometry) -> list[NDArray[np.uint32]]:
    """Closed loops of single-face edges after merging equal positions, so UV seams are not boundaries."""
    return native.boundary_loops(geometry.point["position"], packing.triangles(geometry))


@query(id="intersecting_faces")
def intersecting_faces(
    a: Geometry, b: Geometry | None = None, *, touch: float | None = None
) -> dict[str, NDArray[np.uint32]]:
    """Pairs `[face_a, face_b]` of crossing triangles split into `crossing` and `touching` by `touch`.

    Returned indices refer to rows of `packing.triangles(a)` (and `packing.triangles(b)` when given), not polygon
    `face` rows.
    """
    if b is None:
        return native.intersecting_faces(a.point["position"], packing.triangles(a), touch=touch)
    return native.intersecting_faces(
        a.point["position"], packing.triangles(a), b.point["position"], packing.triangles(b), touch=touch
    )


@query(id="ray_hits")
def ray_hits(
    geometry: Geometry,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    region: str | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]:
    """Intersections of rays `(origins, directions)` with a geometry's triangles (or one `face["region/<name>"]`).

    Returned `face` indices refer to rows of `packing.triangles(geometry)`, not polygon `face` rows.
    """
    subset = None
    if region is not None:
        key = f"region/{region}"
        if key not in geometry.face:
            known = sorted(name.removeprefix("region/") for name in geometry.face if name.startswith("region/"))
            message = f"no region {region}; regions: {known}"
            raise ValueError(message)
        subset = np.flatnonzero(geometry.face[key][packing.triangle_faces(geometry)]).astype(np.uint32)
    return native.ray_hits(
        geometry.point["position"],
        packing.triangles(geometry),
        origins,
        directions,
        subset=subset,
        all_hits=all_hits,
    )
