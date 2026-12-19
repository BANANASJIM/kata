"""Mesh geometry steps (weld, flip_caps, sheets) and read-only mesh queries."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.algorithm import register
from kata.kernels import native
from kata.value import Geometry

TRIANGLE = 3


def _same_rows(values: NDArray[Any], targets: NDArray[Any]) -> NDArray[np.bool_]:
    a = values.reshape(len(values), -1)
    b = targets.reshape(len(targets), -1)
    if np.issubdtype(a.dtype, np.floating):
        bits = np.dtype(f"u{a.dtype.itemsize}")
        a, b = np.ascontiguousarray(a).view(bits), np.ascontiguousarray(b).view(bits)
    return np.asarray((a == b).all(axis=1))


@register(id="weld")
def weld(geometry: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Merge points with equal positions into the first of them.

    Returns the welded geometry and a report with `vertices` `[before, after]`, `differing` (point attributes
    whose merged rows differed from the kept row) and `degenerate_faces`. Corner attributes stay on corners.

    >>> from kata.value import Geometry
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
    out = geometry.replace(point=point, corner={"point": remap[geometry.corner["point"]]})
    tri = out.triangles()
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
    updates only corner point indices of flipped faces.

    >>> from kata.value import Geometry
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
    triangles, raw = native.flip_caps(judged, geometry.triangles())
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
    return geometry.replace(corner={"point": triangles.reshape(-1)}), report


@register(id="sheets")
def sheets(grids: Mapping[str, Any]) -> tuple[Geometry, dict[str, Any]]:
    """Connect named sample grids into one triangulated Geometry with station-based stable IDs.

    `grids` maps each name to `{rows: [R, C, 3], states?: {name: [R, C, 3]}, uvs?: [R, C, 2], closed?, flip?,
    mirror?}`. Writes `corner["uv"]`, `corner["normal"]`, `point["morph/<state>"]` and `face["region/<name>"]`,
    and returns `(geometry, {"charts": ...})`.

    >>> g, report = sheets({"tile": {"rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]}})
    >>> len(g.face["size"]), sorted(report["charts"])
    (2, ['tile'])
    """
    built = native.sheets(grids)
    corners = built["indices"].reshape(-1)
    faces = len(built["indices"])
    point: dict[str, Any] = {"id": built["point_ids"], "position": built["positions"]} | {
        f"morph/{name}": morph["positions"] for name, morph in built["morphs"].items()
    }
    corner: dict[str, Any] = {
        "point": corners,
        "uv": built["uvs"][corners],
        "normal": built["normals"][corners],
    }
    face: dict[str, Any] = {
        "id": built["face_ids"],
        "size": np.full(faces, 3, dtype=np.uint32),
    }
    for name, indices in built["regions"].items():
        mask = np.zeros(faces, dtype=bool)
        mask[indices] = True
        face[f"region/{name}"] = mask
    return Geometry(point=point, corner=corner, face=face), {"charts": built["charts"]}


def vertex_normals(geometry: Geometry) -> NDArray[np.float32]:
    """Smooth unit vertex normals (meshoptimizer), averaged across equal-position seams."""
    return native.vertex_normals(geometry.point["position"], geometry.triangles())


def boundary_loops(geometry: Geometry) -> list[NDArray[np.uint32]]:
    """Closed loops of single-face edges after merging equal positions, so UV seams are not boundaries."""
    return native.boundary_loops(geometry.point["position"], geometry.triangles())


def intersecting_faces(
    a: Geometry, b: Geometry | None = None, *, touch: float | None = None
) -> dict[str, NDArray[np.uint32]]:
    """Pairs `[face_a, face_b]` whose triangles cross, split into `crossing` and `touching` by `touch`."""
    if b is None:
        return native.intersecting_faces(a.point["position"], a.triangles(), touch=touch)
    return native.intersecting_faces(
        a.point["position"], a.triangles(), b.point["position"], b.triangles(), touch=touch
    )


def ray_hits(
    geometry: Geometry,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    region: str | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]:
    """Intersections of rays `(origins, directions)` with a geometry (or one `face["region/<name>"]`)."""
    subset = None
    if region is not None:
        key = f"region/{region}"
        if key not in geometry.face:
            known = sorted(name.removeprefix("region/") for name in geometry.face if name.startswith("region/"))
            message = f"no region {region}; regions: {known}"
            raise ValueError(message)
        subset = np.flatnonzero(np.repeat(geometry.face[key], geometry.face["size"] - 2)).astype(np.uint32)
    return native.ray_hits(
        geometry.point["position"],
        geometry.triangles(),
        origins,
        directions,
        subset=subset,
        all_hits=all_hits,
    )
