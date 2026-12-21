"""Mesh geometry steps (weld, flip_caps, sheets, cap_holes, mirror, combine, extract_faces, tag_region) and queries."""

import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Geometry
from kata.kernels import native
from kata.kernels import symmetry as symmetry_kernel

TRIANGLE = 3
_AXES = {"x": 0, "y": 1, "z": 2}
_DEGREES_HALF_TURN = 180.0
_EPS = 1e-12
_EXPECTED_WELD_LOOP_DROP = 2
_MANIFOLD_EDGE_FACES = 2
_PAIR_ARITY = 2
_MAX_NORMAL_ANGLE_DEG = 45.0
_SKIN_WEIGHT_TOL = 1e-3
_SUBD_LEVEL = 1
_U64_MASK = (1 << 64) - 1
_SPLITMIX_SEED = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_ID_KIND_POINT = 0x00706F696E74
_ID_KIND_FACE = 0x66616365
_MIN_COMBINE_PARTS = 2
_MIN_CELL_M = 1e-6
_CELL_PAD = 1.0 + 1e-6
_CLOSED_LOOP_DEGREE = 2
_UV_DIM = 2
_NEIGHBOR_OFFSETS = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))
_CAP_ZERO_POINT_ATTRS = frozenset({"corner_sharpness"})
_MIRROR_CORNER_VECTORS = frozenset({"normal", "tangent"})
_MIRROR_POINT_VECTORS = frozenset({"position", "rest", "normal", "outline_normal"})
_UNIT_POINT_VECTORS = frozenset({"normal", "outline_normal"})
_SIDE_SWAP = {
    "L": "R",
    "R": "L",
    "l": "r",
    "r": "l",
    "left": "right",
    "right": "left",
    "Left": "Right",
    "Right": "Left",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}
_SIDE_TOKEN = re.compile(
    r"(?<![A-Za-z])(?:left|right|Left|Right|LEFT|RIGHT)(?![A-Za-z])"
    r"|(?<=[._-])[LlRr](?=[._-]|$)"
    r"|^[LlRr](?=[._-])"
    r"|(?<![A-Za-z])(?:Left|Right|left|right)(?=[A-Z])"
    r"|(?<=[a-z0-9])(?:Left|Right)(?![a-z])"
)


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


def _explicit_pair_indices(
    names: Sequence[str],
    index_by_name: Mapping[str, int],
    pairs: Sequence[tuple[str, str]],
) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
    resolved: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for entry in pairs:
        if isinstance(entry, str | bytes) or len(entry) != _PAIR_ARITY:
            message = f"each pair must be a 2-tuple of geometry names; got {entry!r}"
            raise ValueError(message)
        a_name, b_name = entry
        for name in (a_name, b_name):
            if name not in index_by_name:
                message = f"unknown geometry {name!r}; available: {list(names)}"
                raise ValueError(message)
        key = (index_by_name[a_name], index_by_name[b_name])
        if key not in seen:
            seen.add(key)
            resolved.append(key)
    return resolved, seen


def _resolve_intersecting_pair_indices(
    names: Sequence[str],
    index_by_name: Mapping[str, int],
    pairs: Sequence[tuple[str, str]] | None,
    *,
    self_check: bool,
) -> list[tuple[int, int]]:
    if pairs is None:
        resolved: list[tuple[int, int]] = []
        for i in range(len(names)):
            if self_check:
                resolved.append((i, i))
            resolved.extend((i, j) for j in range(i + 1, len(names)))
        return resolved
    resolved, seen = _explicit_pair_indices(names, index_by_name, pairs)
    if self_check:
        resolved.extend((i, i) for i in range(len(names)) if (i, i) not in seen)
    return resolved


@query(id="intersecting_pairs")
def intersecting_pairs(
    geometries: Mapping[str, Geometry],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    self_check: bool = False,
    touch: float | None = None,
) -> dict[str, Any]:
    """Batched triangle intersection checks across named geometries, building each BVH once in parallel.

    When `pairs` is None, checks every unique unordered pair `(a, b)` in sorted key order (plus `(a, a)` for each
    geometry when `self_check=True`). Explicit `pairs` may also include self-pairs `(a, a)`. Returns only pairs
    with at least one crossing or touching hit, with the same `crossing` / `touching` triangle index semantics as
    `intersecting_faces`.

    >>> from kata.core.value import Geometry
    >>> a = Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2])
    >>> b = Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2])
    >>> c = Geometry.polygons([[5, 0, 0], [6, 0, 0], [5, 1, 0]], [0, 1, 2])
    >>> res = intersecting_pairs({"a": a, "b": b, "c": c}, touch=0.01)
    >>> list(res["pairs"]), res["pairs"][("a", "b")]["crossing"].tolist()
    ([('a', 'b')], [[0, 0]])
    """
    names = sorted(geometries)
    for name in names:
        geom = geometries[name]
        if not isinstance(geom, Geometry):
            message = f"geometries[{name!r}] must be a Geometry, got {type(geom).__name__}"
            raise TypeError(message)
    index_by_name = {name: idx for idx, name in enumerate(names)}
    pair_indices = _resolve_intersecting_pair_indices(names, index_by_name, pairs, self_check=self_check)
    if not pair_indices:
        return {"pairs": {}, "checked": 0, "crossing": 0, "touching": 0}
    mesh_inputs = [(geometries[name].point["position"], packing.triangles(geometries[name])) for name in names]
    raw_hits = native.intersecting_pairs(mesh_inputs, pair_indices, touch=touch)
    hits_by_pair: dict[tuple[str, str], dict[str, NDArray[np.uint32]]] = {}
    total_crossing = 0
    total_touching = 0
    for i, j, hits in raw_hits:
        hits_by_pair[(names[i], names[j])] = hits
        total_crossing += len(hits["crossing"])
        total_touching += len(hits["touching"])
    return {
        "pairs": hits_by_pair,
        "checked": len(pair_indices),
        "crossing": total_crossing,
        "touching": total_touching,
    }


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


def _polygon_faces(geometry: Geometry) -> list[list[int]]:
    if "point" not in geometry.corner or "size" not in geometry.face:
        return []
    corners = geometry.corner["point"]
    sizes = geometry.face["size"]
    faces: list[list[int]] = []
    offset = 0
    for size in sizes:
        count = int(size)
        faces.append([int(corners[offset + idx]) for idx in range(count)])
        offset += count
    return faces


def _count_directed_edges(
    faces: Sequence[Sequence[int]],
) -> tuple[dict[tuple[int, int], int], list[tuple[int, int]]]:
    edge_counts: dict[tuple[int, int], int] = {}
    directed: list[tuple[int, int]] = []
    for face in faces:
        count = len(face)
        if count < TRIANGLE:
            message = f"degenerate face with {count} vertices"
            raise ValueError(message)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            if u == v:
                message = f"degenerate face edge with repeated vertex {u}"
                raise ValueError(message)
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            directed.append((u, v))
    return edge_counts, directed


def _directed_boundary_edges(faces: Sequence[Sequence[int]]) -> dict[int, int]:
    edge_counts, directed = _count_directed_edges(faces)
    if any(n > _MANIFOLD_EDGE_FACES for n in edge_counts.values()):
        message = "non-manifold edge with more than two incident faces"
        raise ValueError(message)
    outgoing: dict[int, int] = {}
    for u, v in directed:
        key = (u, v) if u < v else (v, u)
        if edge_counts[key] == 1:
            if u in outgoing:
                message = "non-manifold boundary vertex with multiple outgoing boundary edges"
                raise ValueError(message)
            outgoing[u] = v
    return outgoing


def _trace_boundary_loops(outgoing: Mapping[int, int]) -> list[list[int]]:
    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(outgoing):
        if start in visited:
            continue
        loop: list[int] = []
        cur = start
        while cur not in visited:
            visited.add(cur)
            loop.append(cur)
            if cur not in outgoing:
                message = "open or non-manifold boundary chain"
                raise ValueError(message)
            cur = outgoing[cur]
        if cur != start:
            message = "open or non-manifold boundary chain"
            raise ValueError(message)
        loops.append(loop)
    return loops


def _polygon_boundary_loops(faces: Sequence[Sequence[int]]) -> list[list[int]]:
    return _trace_boundary_loops(_directed_boundary_edges(faces))


def _polygon_boundary_edge_corners(geometry: Geometry) -> dict[tuple[int, int], tuple[int, int]]:
    if "point" not in geometry.corner or "size" not in geometry.face:
        return {}
    corners = geometry.corner["point"]
    sizes = geometry.face["size"]
    edge_counts: dict[tuple[int, int], int] = {}
    edge_corners: dict[tuple[int, int], tuple[int, int]] = {}
    offset = 0
    for size in sizes:
        count = int(size)
        for idx in range(count):
            c0 = offset + idx
            c1 = offset + (idx + 1) % count
            u, v = int(corners[c0]), int(corners[c1])
            key, pair = ((u, v), (c0, c1)) if u < v else ((v, u), (c1, c0))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            edge_corners[key] = pair
        offset += count
    return {key: pair for key, pair in edge_corners.items() if edge_counts[key] == 1}


def _resolve_point_loop(geometry: Geometry, ids: Sequence[int], label: str) -> list[int]:
    if len(ids) < TRIANGLE:
        message = f"{label} must have at least {TRIANGLE} vertices"
        raise ValueError(message)
    lookup = {int(pid): row for row, pid in enumerate(geometry.point["id"])}
    rows: list[int] = []
    for pid in ids:
        key = int(pid)
        if key not in lookup:
            message = f"unknown point ID {key} in {label}"
            raise ValueError(message)
        rows.append(lookup[key])
    if len(set(rows)) != len(rows):
        message = f"{label} contains duplicate point IDs"
        raise ValueError(message)
    return rows


def _pairwise_distances(
    pos_a: NDArray[Any],
    loop_a: Sequence[int],
    pos_b: NDArray[Any],
    loop_b: Sequence[int],
) -> NDArray[np.float64]:
    pa = np.asarray(pos_a[list(loop_a)], dtype=np.float64)
    pb = np.asarray(pos_b[list(loop_b)], dtype=np.float64)
    return np.asarray(np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2), dtype=np.float64)


def _loop_proximity(pos_a: NDArray[Any], loop_a: Sequence[int], pos_b: NDArray[Any], loop_b: Sequence[int]) -> float:
    dist = _pairwise_distances(pos_a, loop_a, pos_b, loop_b)
    return float(0.5 * (dist.min(axis=1).mean() + dist.min(axis=0).mean()))


def _loop_hausdorff(pos_a: NDArray[Any], loop_a: Sequence[int], pos_b: NDArray[Any], loop_b: Sequence[int]) -> float:
    dist = _pairwise_distances(pos_a, loop_a, pos_b, loop_b)
    return float(max(dist.min(axis=1).max(), dist.min(axis=0).max()))


def _closest_loop_pair(
    pos_a: NDArray[Any],
    loops_a: Sequence[list[int]],
    pos_b: NDArray[Any],
    loops_b: Sequence[list[int]],
) -> tuple[list[int], list[int]]:
    best_dist = math.inf
    best_pair = (loops_a[0], loops_b[0])
    for la in loops_a:
        for lb in loops_b:
            dist = _loop_proximity(pos_a, la, pos_b, lb)
            if dist < best_dist:
                best_dist = dist
                best_pair = (la, lb)
    return best_pair


def _match_loop_order(
    pos_a: NDArray[Any],
    loop_a: Sequence[int],
    pos_b: NDArray[Any],
    loop_b: Sequence[int],
) -> tuple[list[int], bool, float]:
    pa = np.asarray(pos_a[list(loop_a)], dtype=np.float64)
    count = len(loop_a)
    best_key = (math.inf, math.inf)
    best_rows = list(loop_b)
    best_reversed = False
    for rev in (False, True):
        cand = list(reversed(loop_b)) if rev else list(loop_b)
        pb = np.asarray(pos_b[cand], dtype=np.float64)
        for shift in range(count):
            rolled = np.roll(pb, -shift, axis=0)
            gaps = np.asarray(np.linalg.norm(pa - rolled, axis=1), dtype=np.float64)
            key = (float(gaps.max()), float(gaps.mean()))
            if key < best_key:
                best_key = key
                best_rows = cand[shift:] + cand[:shift]
                best_reversed = rev
    return best_rows, best_reversed, best_key[0]


def _boundary_vertex_normals(geometry: Geometry, rows: Sequence[int]) -> NDArray[np.float64]:
    n_pts = len(geometry.point["position"])
    accum = np.zeros((n_pts, TRIANGLE), dtype=np.float64)
    if "normal" in geometry.corner:
        np.add.at(accum, geometry.corner["point"], np.asarray(geometry.corner["normal"], dtype=np.float64))
    else:
        pos = np.asarray(geometry.point["position"], dtype=np.float64)
        tris = packing.triangles(geometry)
        if len(tris) > 0:
            tri_normals = np.asarray(
                np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]),
                dtype=np.float64,
            )
            sizes = geometry.face["size"]
            face_normals = np.zeros((len(sizes), TRIANGLE), dtype=np.float64)
            np.add.at(face_normals, packing.triangle_faces(geometry), tri_normals)
            corner_faces = np.repeat(np.arange(len(sizes), dtype=np.intp), sizes.astype(np.intp))
            np.add.at(accum, geometry.corner["point"], face_normals[corner_faces])
    selected = accum[list(rows)]
    lengths = np.asarray(np.linalg.norm(selected, axis=1, keepdims=True), dtype=np.float64)
    valid = lengths[:, 0] > _EPS
    out = np.zeros_like(selected)
    out[valid] = selected[valid] / lengths[valid]
    return out


def _seam_normal_angle(
    a: Geometry,
    rows_a: Sequence[int],
    b: Geometry,
    rows_b: Sequence[int],
) -> tuple[float, str | None]:
    na = _boundary_vertex_normals(a, rows_a)
    nb = _boundary_vertex_normals(b, rows_b)
    norm_a = np.asarray(np.linalg.norm(na, axis=1), dtype=np.float64)
    norm_b = np.asarray(np.linalg.norm(nb, axis=1), dtype=np.float64)
    if bool((norm_a <= _EPS).any()) or bool((norm_b <= _EPS).any()):
        return _DEGREES_HALF_TURN, "degenerate zero-length normal along seam"
    dots = np.clip(np.asarray(np.einsum("ij,ij->i", na, nb), dtype=np.float64), -1.0, 1.0)
    max_angle = float(np.max(np.degrees(np.arccos(dots))))
    if max_angle > _MAX_NORMAL_ANGLE_DEG:
        return max_angle, f"normal angle {max_angle:.2f} deg exceeds {_MAX_NORMAL_ANGLE_DEG:.1f} deg"
    return max_angle, None


def _edge_uv_endpoints(
    geometry: Geometry,
    uv: NDArray[np.float64],
    edge_corners: Mapping[tuple[int, int], tuple[int, int]],
    u: int,
    v: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    key = (u, v) if u < v else (v, u)
    if key in edge_corners:
        c_lo, c_hi = edge_corners[key]
        return (uv[c_lo], uv[c_hi]) if u < v else (uv[c_hi], uv[c_lo])
    pts = geometry.corner["point"]
    hits_u = np.flatnonzero(pts == u)
    hits_v = np.flatnonzero(pts == v)
    if len(hits_u) == 0 or len(hits_v) == 0:
        missing = u if len(hits_u) == 0 else v
        message = f"vertex row {missing} has no incident corners"
        raise ValueError(message)
    return uv[int(hits_u[0])], uv[int(hits_v[0])]


def _seam_edge_uv_check(
    a: Geometry,
    b: Geometry,
    edge_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
) -> tuple[float | None, bool | None, str | None]:
    if "uv" not in a.corner or "uv" not in b.corner:
        return None, None, None
    if not edge_pairs:
        return 0.0, True, None
    uv_a = np.asarray(a.corner["uv"], dtype=np.float64)
    uv_b = np.asarray(b.corner["uv"], dtype=np.float64)
    ec_a = _polygon_boundary_edge_corners(a)
    ec_b = _polygon_boundary_edge_corners(b)
    max_gap = 0.0
    oriented = True
    for (ua, va), (ub, vb) in edge_pairs:
        ua0, ua1 = _edge_uv_endpoints(a, uv_a, ec_a, ua, va)
        ub0, ub1 = _edge_uv_endpoints(b, uv_b, ec_b, ub, vb)
        max_gap = max(max_gap, float(np.linalg.norm(ua0 - ub0)), float(np.linalg.norm(ua1 - ub1)))
        da, db = ua1 - ua0, ub1 - ub0
        len_a, len_b = float(np.linalg.norm(da)), float(np.linalg.norm(db))
        if len_a > _EPS and len_b > _EPS and float(np.dot(da, db)) <= _EPS * len_a * len_b:
            oriented = False
    issue = None if oriented else "UV orientation disagrees along seam"
    return max_gap, oriented, issue


def _seam_uv_check(
    a: Geometry,
    rows_a: Sequence[int],
    b: Geometry,
    rows_b: Sequence[int],
) -> tuple[float | None, bool | None, str | None]:
    count = len(rows_a)
    edge_pairs = [
        ((rows_a[idx], rows_a[(idx + 1) % count]), (rows_b[idx], rows_b[(idx + 1) % count])) for idx in range(count)
    ]
    return _seam_edge_uv_check(a, b, edge_pairs)


def _vertex_skin_map(geometry: Geometry, row: int, joint_names: tuple[str, ...]) -> dict[str, float]:
    joints = geometry.point["skin_joint"][row]
    weights = geometry.point["skin_weight"][row]
    weights_map: dict[str, float] = {}
    for j_idx, weight in zip(joints, weights, strict=True):
        w = float(weight)
        if w <= 0.0:
            continue
        idx = int(j_idx)
        if idx >= len(joint_names):
            message = f"skin_joint index {idx} out of range for {len(joint_names)} joints"
            raise ValueError(message)
        name = joint_names[idx]
        weights_map[name] = weights_map.get(name, 0.0) + w
    return weights_map


def _has_skin(geometry: Geometry) -> bool:
    return "skin_joint" in geometry.point and "skin_weight" in geometry.point and "joints" in geometry.whole


def _seam_skin_diff(
    maps_a: Sequence[Mapping[str, float]],
    names_a: tuple[str, ...],
    maps_b: Sequence[Mapping[str, float]],
    names_b: tuple[str, ...],
) -> tuple[float, list[str]]:
    active_a = {name for m in maps_a for name, w in m.items() if w > _SKIN_WEIGHT_TOL}
    active_b = {name for m in maps_b for name, w in m.items() if w > _SKIN_WEIGHT_TOL}
    missing = sorted((active_a - set(names_b)) | (active_b - set(names_a)))
    max_diff = 0.0
    for ma, mb in zip(maps_a, maps_b, strict=True):
        for name in ma.keys() | mb.keys():
            max_diff = max(max_diff, abs(ma.get(name, 0.0) - mb.get(name, 0.0)))
    return max_diff, missing


def _seam_skin_check(
    a: Geometry,
    rows_a: Sequence[int],
    b: Geometry,
    rows_b: Sequence[int],
) -> tuple[dict[str, Any] | None, str | None]:
    if not (_has_skin(a) and _has_skin(b)):
        return None, None
    names_a = tuple(str(name) for name in a.whole["joints"])
    names_b = tuple(str(name) for name in b.whole["joints"])
    maps_a = [_vertex_skin_map(a, row, names_a) for row in rows_a]
    maps_b = [_vertex_skin_map(b, row, names_b) for row in rows_b]
    max_diff, missing = _seam_skin_diff(maps_a, names_a, maps_b, names_b)
    matched = max_diff <= _SKIN_WEIGHT_TOL and not missing
    issue: str | None = None
    if not matched:
        issue = (
            f"skin mismatch: missing joints {missing}, max weight diff {max_diff:.4g}"
            if missing
            else f"skin weight diff {max_diff:.4g} exceeds tolerance {_SKIN_WEIGHT_TOL:.4g}"
        )
    return {"max_weight_diff": max_diff, "missing_joints": missing, "matched": matched}, issue


def _combined_edge_dirs(faces: Sequence[Sequence[int]]) -> dict[tuple[int, int], list[tuple[int, int]]]:
    edge_dirs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face in faces:
        count = len(face)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            key = (u, v) if u < v else (v, u)
            edge_dirs.setdefault(key, []).append((u, v))
    return edge_dirs


def _seam_valences(edge_dirs: Mapping[tuple[int, int], Any], rows_a: Sequence[int]) -> list[int]:
    neighbors: dict[int, set[int]] = {u: set() for u in rows_a}
    for u, v in edge_dirs:
        if u in neighbors:
            neighbors[u].add(v)
        if v in neighbors:
            neighbors[v].add(u)
    return [len(neighbors[u]) for u in rows_a]


def _seam_weld_check(
    faces_a: Sequence[Sequence[int]],
    faces_b: Sequence[Sequence[int]],
    n_pts_a: int,
    matched_rows: tuple[Sequence[int], Sequence[int]],
    expected_loops: int,
) -> tuple[int | None, list[int], list[str]]:
    rows_a, rows_b = matched_rows
    seam_map = dict(zip(rows_b, rows_a, strict=True))
    mapped_b = [[seam_map.get(v, n_pts_a + v) for v in face] for face in faces_b]
    combined = [*faces_a, *mapped_b]
    edge_dirs = _combined_edge_dirs(combined)
    issues: list[str] = []
    non_manifold = any(len(dirs) > _MANIFOLD_EDGE_FACES for dirs in edge_dirs.values())
    if non_manifold:
        issues.append("welded seam creates non-manifold edges")
    if any(len(dirs) == _MANIFOLD_EDGE_FACES and dirs[0] == dirs[1] for dirs in edge_dirs.values()):
        issues.append("welded seam has reversed face winding")
    valences = _seam_valences(edge_dirs, rows_a)
    welded_loops: int | None = None
    if not non_manifold:
        try:
            welded_loops = len(_polygon_boundary_loops(combined))
        except ValueError as exc:
            issues.append(f"welded seam boundary invalid: {exc}")
    if welded_loops is not None and welded_loops != expected_loops:
        issues.append(f"welded boundary loop count {welded_loops} != expected {expected_loops}")
    return welded_loops, valences, issues


def _subd_cage_strip(geometry: Geometry) -> Geometry:
    edge: dict[str, Any] = {}
    if "point" in geometry.edge and "crease" in geometry.edge:
        edge = {"point": geometry.edge["point"], "crease": geometry.edge["crease"]}
    point = {k: geometry.point[k] for k in ("id", "position", "corner_sharpness") if k in geometry.point}
    return Geometry(
        point=point,
        corner={"point": geometry.corner["point"]},
        face={"id": geometry.face["id"], "size": geometry.face["size"]},
        edge=edge,
    )


def _closest_loop_to_points(positions: NDArray[Any], loops: Sequence[list[int]], reference: NDArray[Any]) -> list[int]:
    ref_indices = list(range(len(reference)))
    return min(loops, key=lambda loop: _loop_proximity(positions, loop, reference, ref_indices))


def _seam_subd_check(
    a: Geometry,
    rows_a: Sequence[int],
    b: Geometry,
    rows_b: Sequence[int],
    tolerance_m: float,
) -> tuple[float | None, str | None]:
    try:
        raw_a, _ = native.subd_evaluate(packing.from_geometry(_subd_cage_strip(a)), _SUBD_LEVEL, derivatives=False)
        raw_b, _ = native.subd_evaluate(packing.from_geometry(_subd_cage_strip(b)), _SUBD_LEVEL, derivatives=False)
    except ValueError as exc:
        return None, f"subd evaluation failed: {exc}"
    subd_a = packing.to_geometry(raw_a)
    subd_b = packing.to_geometry(raw_b)
    loops_a = _polygon_boundary_loops(_polygon_faces(subd_a))
    loops_b = _polygon_boundary_loops(_polygon_faces(subd_b))
    if not loops_a or not loops_b:
        return None, "subd evaluated mesh has no open boundary loop"
    sla = _closest_loop_to_points(subd_a.point["position"], loops_a, a.point["position"][list(rows_a)])
    slb = _closest_loop_to_points(subd_b.point["position"], loops_b, b.point["position"][list(rows_b)])
    if len(sla) != len(slb):
        return None, f"subd boundary loop count mismatch: {len(sla)} vs {len(slb)}"
    _, _, gap = _match_loop_order(subd_a.point["position"], sla, subd_b.point["position"], slb)
    if gap > tolerance_m:
        return gap, f"subd boundary gap {gap:.6g} m exceeds tolerance {tolerance_m:.6g} m"
    return gap, None


def _select_seam_loops(
    a: Geometry,
    b: Geometry,
    loop_a: Sequence[int] | None,
    loop_b: Sequence[int] | None,
) -> tuple[list[list[int]], list[list[int]], int, list[int], list[int]]:
    faces_a, faces_b = _polygon_faces(a), _polygon_faces(b)
    open_a = _polygon_boundary_loops(faces_a)
    open_b = _polygon_boundary_loops(faces_b)
    if loop_a is None and not open_a:
        message = "mesh a has no open boundary loop"
        raise ValueError(message)
    if loop_b is None and not open_b:
        message = "mesh b has no open boundary loop"
        raise ValueError(message)
    cands_a = [_resolve_point_loop(a, loop_a, "loop_a")] if loop_a is not None else open_a
    cands_b = [_resolve_point_loop(b, loop_b, "loop_b")] if loop_b is not None else open_b
    rows_a, raw_b = _closest_loop_pair(a.point["position"], cands_a, b.point["position"], cands_b)
    expected_loops = len(open_a) + len(open_b) - _EXPECTED_WELD_LOOP_DROP
    return faces_a, faces_b, expected_loops, rows_a, raw_b


def _seam_count_mismatch_report(counts: list[int], gap: float) -> dict[str, Any]:
    return {
        "compatible": False,
        "counts": counts,
        "matched_order": [[], []],
        "reversed_b": False,
        "position_gap_m": gap,
        "normal_angle_deg": None,
        "uv_gap": None,
        "uv_oriented": None,
        "skin": None,
        "welded_boundary_loops": None,
        "seam_valences": None,
        "subd_gap_m": None,
        "issues": [f"vertex count mismatch: {counts[0]} vs {counts[1]}"],
    }


@query(id="seam_check")
def seam_check(  # noqa: PLR0913
    a: Geometry,
    b: Geometry,
    *,
    loop_a: Sequence[int] | None = None,
    loop_b: Sequence[int] | None = None,
    tolerance_m: float = 1e-5,
    check_subd: bool = False,
) -> dict[str, Any]:
    """Validate two open polygon geometries across an open boundary interface before welding.

    Extracts open polygon boundary loops when `loop_a` or `loop_b` is omitted, pairs the closest loops,
    finds the optimal cyclic phase and orientation, and checks positions, normals, UVs, joint-name skin
    weights, simulated weld topology, and optional Catmull-Clark boundary agreement.

    >>> from kata.core.value import Geometry
    >>> a = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> b = Geometry.polygons(
    ...     [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1], [0, 2, 0], [1, 2, 0], [1, 2, 1], [0, 2, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> report = seam_check(a, b)
    >>> report["compatible"], report["counts"]
    (True, [4, 4])
    """
    faces_a, faces_b, expected_loops, rows_a, raw_b = _select_seam_loops(a, b, loop_a, loop_b)
    counts = [len(rows_a), len(raw_b)]
    if counts[0] != counts[1]:
        gap = _loop_hausdorff(a.point["position"], rows_a, b.point["position"], raw_b)
        return _seam_count_mismatch_report(counts, gap)
    rows_b, reversed_b, position_gap = _match_loop_order(a.point["position"], rows_a, b.point["position"], raw_b)
    normal_angle, normal_issue = _seam_normal_angle(a, rows_a, b, rows_b)
    uv_gap, uv_oriented, uv_issue = _seam_uv_check(a, rows_a, b, rows_b)
    skin, skin_issue = _seam_skin_check(a, rows_a, b, rows_b)
    welded_loops, seam_valences, weld_issues = _seam_weld_check(
        faces_a, faces_b, len(a.point["position"]), (rows_a, rows_b), expected_loops
    )
    subd_gap, subd_issue = _seam_subd_check(a, rows_a, b, rows_b, tolerance_m) if check_subd else (None, None)
    pos_issue = (
        f"position gap {position_gap:.6g} m exceeds tolerance {tolerance_m:.6g} m"
        if position_gap > tolerance_m
        else None
    )
    issues = [*(msg for msg in (pos_issue, normal_issue, uv_issue, skin_issue, subd_issue) if msg), *weld_issues]
    id_a, id_b = a.point["id"], b.point["id"]
    return {
        "compatible": not issues,
        "counts": counts,
        "matched_order": [[int(id_a[r]) for r in rows_a], [int(id_b[r]) for r in rows_b]],
        "reversed_b": reversed_b,
        "position_gap_m": position_gap,
        "normal_angle_deg": normal_angle,
        "uv_gap": uv_gap,
        "uv_oriented": uv_oriented,
        "skin": skin,
        "welded_boundary_loops": welded_loops,
        "seam_valences": seam_valences,
        "subd_gap_m": subd_gap,
        "issues": issues,
    }


def _face_pair_sets(
    a: Geometry,
    b: Geometry | None,
    *,
    touch: float | None,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    raw = intersecting_faces(a, b, touch=touch)
    ids_a = a.face["id"][packing.triangle_faces(a)]
    ids_b = ids_a if b is None else b.face["id"][packing.triangle_faces(b)]
    self_mode = b is None

    def to_set(rows: NDArray[np.uint32]) -> set[tuple[int, int]]:
        pairs: set[tuple[int, int]] = set()
        for t0, t1 in rows:
            f0, f1 = int(ids_a[int(t0)]), int(ids_b[int(t1)])
            pairs.add((min(f0, f1), max(f0, f1)) if self_mode else (f0, f1))
        return pairs

    crossing = to_set(raw["crossing"])
    touching = to_set(raw["touching"]) - crossing
    return crossing, touching


def _diff_pairs(before: set[tuple[int, int]], after: set[tuple[int, int]]) -> dict[str, list[list[int]]]:
    return {
        "introduced": [[a, b] for a, b in sorted(after - before)],
        "resolved": [[a, b] for a, b in sorted(before - after)],
        "inherited": [[a, b] for a, b in sorted(before & after)],
    }


@query(id="intersecting_faces_diff")
def intersecting_faces_diff(
    before_a: Geometry,
    after_a: Geometry,
    before_b: Geometry | None = None,
    after_b: Geometry | None = None,
    *,
    touch: float | None = None,
) -> dict[str, Any]:
    """Compare crossing and touching polygon face pairs before and after an edit by stable face ID.

    Maps triangle intersection indices back to polygon `face["id"]`, canonicalizes and deduplicates pairs,
    and partitions both `crossing` and `touching` into `introduced`, `resolved`, and `inherited`.

    >>> from kata.core.value import Geometry
    >>> base = Geometry.polygons(
    ...     [[-1, 0, -1], [1, 0, -1], [0, 0, 1], [-1, 1, -1], [1, 1, -1], [0, 1, 1]],
    ...     [0, 1, 2, 3, 4, 5],
    ...     face_ids=[10, 20],
    ... )
    >>> moved = Geometry.polygons(
    ...     [[-1, 0, -1], [1, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [0, 0, 0.5]],
    ...     [0, 1, 2, 3, 4, 5],
    ...     face_ids=[10, 20],
    ... )
    >>> diff = intersecting_faces_diff(base, moved)
    >>> diff["crossing"]["introduced"], diff["introduced_face_ids"]
    ([[10, 20]], {'a': [10, 20]})
    """
    if (before_b is None) != (after_b is None):
        message = "before_b and after_b must both be provided or both be None"
        raise ValueError(message)
    before_crossing, before_touching = _face_pair_sets(before_a, before_b, touch=touch)
    after_crossing, after_touching = _face_pair_sets(after_a, after_b, touch=touch)
    crossing = _diff_pairs(before_crossing, after_crossing)
    touching = _diff_pairs(before_touching, after_touching)
    introduced_pairs = crossing["introduced"] + touching["introduced"]
    if before_b is None:
        introduced_ids: dict[str, list[int]] = {"a": sorted({fid for pair in introduced_pairs for fid in pair})}
    else:
        introduced_ids = {
            "a": sorted({pair[0] for pair in introduced_pairs}),
            "b": sorted({pair[1] for pair in introduced_pairs}),
        }
    return {
        "crossing": crossing,
        "touching": touching,
        "introduced_face_ids": introduced_ids,
    }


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
        valid = norms[:, 0] > _EPS
        added[valid] /= norms[valid]
    return np.concatenate([array, added.astype(array.dtype)], axis=0)


def _cap_point_columns(geometry: Geometry, loops: Sequence[Sequence[int]]) -> dict[str, Any]:
    n_loops = len(loops)
    old_ids = geometry.point["id"]
    next_id = int(old_ids.max()) + 1 if len(old_ids) > 0 else 0
    point: dict[str, Any] = {
        "id": np.concatenate([old_ids, np.arange(next_id, next_id + n_loops, dtype=np.uint64)]),
    }
    has_skin = "skin_joint" in geometry.point and "skin_weight" in geometry.point
    if has_skin:
        new_j, new_w = _average_skin_for_loops(geometry.point["skin_joint"], geometry.point["skin_weight"], loops)
        point["skin_joint"] = np.concatenate([geometry.point["skin_joint"], new_j], axis=0)
        point["skin_weight"] = np.concatenate([geometry.point["skin_weight"], new_w], axis=0)
    skip = {"id", "skin_joint", "skin_weight"} if has_skin else {"id"}
    for name, array in geometry.point.items():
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
    valid = lengths[:, 0] > _EPS
    normals[valid] = raw[valid] / lengths[valid]
    return np.asarray(np.repeat(normals, TRIANGLE, axis=0), dtype=np.float32)


def _cap_corner_uvs(geometry: Geometry, loops: Sequence[Sequence[int]], n_added: int) -> NDArray[Any]:
    ec = _polygon_boundary_edge_corners(geometry)
    old_uv = geometry.corner["uv"]
    uv = np.asarray(old_uv, dtype=np.float64)
    added_uv = np.zeros((n_added, old_uv.shape[1]), dtype=old_uv.dtype)
    cursor = 0
    for loop in loops:
        count = len(loop)
        edge_uvs = [_edge_uv_endpoints(geometry, uv, ec, loop[i], loop[(i + 1) % count]) for i in range(count)]
        center_uv = np.mean([uv_u for uv_u, _ in edge_uvs], axis=0)
        for uv_u, uv_v in edge_uvs:
            added_uv[cursor] = uv_v
            added_uv[cursor + 1] = uv_u
            added_uv[cursor + 2] = center_uv
            cursor += TRIANGLE
    return added_uv


def _cap_corner_columns(
    geometry: Geometry,
    loops: Sequence[Sequence[int]],
    positions: NDArray[Any],
    cap_tris: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    cap_corners = np.asarray(cap_tris, dtype=np.uint32).reshape(-1)
    n_added = len(cap_corners)
    corner: dict[str, Any] = {"point": np.concatenate([geometry.corner["point"], cap_corners])}
    if "normal" in geometry.corner:
        added_normals = _cap_corner_normals(positions, cap_tris)
        corner["normal"] = np.concatenate([geometry.corner["normal"], added_normals], axis=0)
    if "uv" in geometry.corner:
        corner["uv"] = np.concatenate([geometry.corner["uv"], _cap_corner_uvs(geometry, loops, n_added)], axis=0)
    for name, array in geometry.corner.items():
        if name not in {"point", "normal", "uv"}:
            corner[name] = np.concatenate([array, np.zeros((n_added, *array.shape[1:]), dtype=array.dtype)], axis=0)
    return corner


def _cap_face_columns(geometry: Geometry, n_added: int, region: str) -> tuple[dict[str, Any], list[int]]:
    old_ids = geometry.face["id"]
    old_count = len(old_ids)
    next_id = int(old_ids.max()) + 1 if old_count > 0 else 0
    new_ids = np.arange(next_id, next_id + n_added, dtype=np.uint64)
    region_key = f"region/{region}"
    region_mask = np.zeros(old_count + n_added, dtype=bool)
    if region_key in geometry.face:
        region_mask[:old_count] = geometry.face[region_key]
    region_mask[old_count:] = True
    face: dict[str, Any] = {
        "id": np.concatenate([old_ids, new_ids]),
        "size": np.concatenate([geometry.face["size"], np.full(n_added, TRIANGLE, dtype=np.uint32)]),
        region_key: region_mask,
    }
    for name, array in geometry.face.items():
        if name not in {"id", "size", region_key}:
            face[name] = np.concatenate([array, np.zeros((n_added, *array.shape[1:]), dtype=array.dtype)], axis=0)
    return face, [int(fid) for fid in new_ids]


@register(id="cap_holes")
def cap_holes(geometry: Geometry, *, region: str = "cap") -> tuple[Geometry, dict[str, Any]]:
    """Fill every open polygon boundary loop with a centroid triangle fan of coherent outward winding.

    Preserves all existing point, corner, face, edge and whole attributes, assigns fresh stable IDs to the
    added cap vertices and faces, and tags cap faces under `face["region/<region>"]`.

    >>> from kata.core.value import Geometry
    >>> tube = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> closed, report = cap_holes(tube)
    >>> report["loops"], report["added_faces"]
    (2, 8)
    """
    if not region:
        message = "region must not be empty"
        raise ValueError(message)
    loops = _polygon_boundary_loops(_polygon_faces(geometry))
    if not loops:
        return geometry, {"loops": 0, "added_points": 0, "added_faces": 0, "cap_face_ids": []}
    base_point = len(geometry.point["position"])
    cap_tris = [
        (loop[(idx + 1) % len(loop)], loop[idx], base_point + offset)
        for offset, loop in enumerate(loops)
        for idx in range(len(loop))
    ]
    point = _cap_point_columns(geometry, loops)
    corner = _cap_corner_columns(geometry, loops, point["position"], cap_tris)
    face, cap_face_ids = _cap_face_columns(geometry, len(cap_tris), region)
    out = geometry.replace(point=point, corner=corner, face=face)
    report = {
        "loops": len(loops),
        "added_points": len(loops),
        "added_faces": len(cap_tris),
        "cap_face_ids": cap_face_ids,
    }
    return out, report


def _reverse_face_corner_order(sizes: NDArray[Any]) -> NDArray[np.intp]:
    counts = sizes.astype(np.intp)
    ends = np.cumsum(counts, dtype=np.intp)
    starts = ends - counts
    face_of_corner = np.repeat(np.arange(len(counts), dtype=np.intp), counts)
    idx = np.arange(int(ends[-1]), dtype=np.intp)
    local = idx - starts[face_of_corner]
    return np.asarray(np.where(local == 0, idx, starts[face_of_corner] + ends[face_of_corner] - idx), dtype=np.intp)


def _swap_side_name(name: str) -> str:
    return _SIDE_TOKEN.sub(lambda match: _SIDE_SWAP[match.group(0)], name)


def _mirror_points(geometry: Geometry, col: int) -> dict[str, Any]:
    point: dict[str, Any] = {}
    for name, array in geometry.point.items():
        if name in _MIRROR_POINT_VECTORS or name.startswith("morph/"):
            reflected = array.copy()
            reflected[:, col] = -reflected[:, col]
            point[name] = reflected
    return point


def _mirror_corners(geometry: Geometry, col: int, *, flip_u: bool) -> dict[str, Any]:
    if "point" not in geometry.corner or "size" not in geometry.face or len(geometry.face["size"]) == 0:
        return {}
    order = _reverse_face_corner_order(geometry.face["size"])
    corner: dict[str, Any] = {}
    for name, array in geometry.corner.items():
        reordered = array[order].copy()
        if name in _MIRROR_CORNER_VECTORS:
            reordered[:, col] = -reordered[:, col]
        elif name == "uv" and flip_u:
            reordered[:, 0] = 1.0 - reordered[:, 0]
        elif name == "flow" and flip_u:
            reordered[:, 0] = -reordered[:, 0]
        corner[name] = reordered
    return corner


def _mirror_landmarks(geometry: Geometry, *, swap_sides: bool) -> dict[str, dict[str, Any]]:
    marks: Mapping[str, Mapping[str, Any]] = geometry.whole["landmarks"]
    size_by_id = {int(fid): int(size) for fid, size in zip(geometry.face["id"], geometry.face["size"], strict=True)}
    remapped: dict[str, dict[str, Any]] = {}
    for name, anchor in marks.items():
        face_id = int(anchor["face"])
        if face_id not in size_by_id:
            message = f"landmark {name!r} references unknown face ID {face_id}"
            raise ValueError(message)
        face_size = size_by_id[face_id]
        tri = int(anchor["triangle"])
        max_tri = face_size - TRIANGLE
        if not 0 <= tri <= max_tri:
            message = f"landmark {name!r} triangle index {tri} out of range for face {face_id} of size {face_size}"
            raise ValueError(message)
        w0, w1, w2 = anchor["barycentric"]
        key = _swap_side_name(str(name)) if swap_sides else str(name)
        remapped[key] = {
            **anchor,
            "face": face_id,
            "triangle": max_tri - tri,
            "barycentric": [float(w0), float(w2), float(w1)],
        }
    return remapped


def _mirror_whole(geometry: Geometry, *, swap_sides: bool) -> dict[str, Any]:
    whole: dict[str, Any] = {}
    if swap_sides and "joints" in geometry.whole:
        whole["joints"] = [_swap_side_name(str(name)) for name in geometry.whole["joints"]]
    if geometry.whole.get("landmarks"):
        whole["landmarks"] = _mirror_landmarks(geometry, swap_sides=swap_sides)
    return whole


@register(id="mirror")
def mirror(
    geometry: Geometry,
    *,
    axis: str = "x",
    flip_u: bool = True,
    swap_sides: bool = True,
) -> Geometry:
    """Reflect a polygon geometry across a coordinate plane and reverse per-face corner winding.

    Reflects `point["position"]`, `point["rest"]`, `point["morph/*"]`, `point["normal"]`,
    `point["outline_normal"]`, `corner["normal"]`, and `corner["tangent"]` along `axis`. Reverses each
    polygon keeping corner 0 fixed (`[v0, v_{m-1}, ..., v1]`) so winding stays outward and quad fan diagonals
    stay unchanged, remaps `whole["landmarks"]` accordingly (`triangle = (m - 3) - k`,
    `barycentric = [w0, w2, w1]`), optionally flips `corner["uv"]` u-coordinates to `1 - u` and negates
    `corner["flow"][:, 0]` when `flip_u=True`, and optionally swaps left/right tokens in `whole["joints"]`
    and `whole["landmarks"]` keys when `swap_sides=True`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[1, 0, 0], [2, 0, 0], [1, 1, 0]], [0, 1, 2])
    >>> m = mirror(g)
    >>> m.point["position"][:, 0].tolist(), m.corner["point"].tolist()
    ([-1.0, -2.0, -1.0], [0, 2, 1])
    """
    if axis not in _AXES:
        message = f"axis must be one of {sorted(_AXES)}, got {axis!r}"
        raise ValueError(message)
    col = _AXES[axis]
    changes: dict[str, Mapping[str, Any]] = {}
    point = _mirror_points(geometry, col)
    if point:
        changes["point"] = point
    corner = _mirror_corners(geometry, col, flip_u=flip_u)
    if corner:
        changes["corner"] = corner
    whole = _mirror_whole(geometry, swap_sides=swap_sides)
    if whole:
        changes["whole"] = whole
    return geometry.replace(**changes) if changes else geometry


def _mix64(z: int) -> int:
    z &= _U64_MASK
    z = ((z ^ (z >> 30)) * _SPLITMIX_M1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _SPLITMIX_M2) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _mix64_array(z: NDArray[np.uint64]) -> NDArray[np.uint64]:
    with np.errstate(over="ignore"):
        x = (z ^ (z >> np.uint64(30))) * np.uint64(_SPLITMIX_M1)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(_SPLITMIX_M2)
        return np.asarray(x ^ (x >> np.uint64(31)), dtype=np.uint64)


def _part_id_seed(kind: int, part_name: str) -> int:
    encoded = part_name.encode("utf-8")
    state = _mix64(_SPLITMIX_SEED ^ _mix64(kind))
    state = _mix64(state ^ _mix64(len(encoded)))
    for start in range(0, len(encoded), 8):
        word = int.from_bytes(encoded[start : start + 8].ljust(8, b"\x00"), "little")
        state = _mix64(state ^ _mix64(word))
    return state


def _derive_part_ids(kind: int, part_name: str, orig_ids: NDArray[Any]) -> NDArray[np.uint64]:
    ids = np.asarray(orig_ids, dtype=np.uint64)
    if len(ids) == 0:
        return np.empty(0, dtype=np.uint64)
    seed = np.uint64(_part_id_seed(kind, part_name))
    with np.errstate(over="ignore"):
        return _mix64_array(seed ^ _mix64_array(ids))


def _ensure_unique_u64(ids: NDArray[np.uint64]) -> NDArray[np.uint64]:
    if len(ids) <= 1 or len(np.unique(ids)) == len(ids):
        return ids
    out = ids.copy()
    seen: set[int] = set()
    for idx, raw in enumerate(out.tolist()):
        val = int(raw)
        if val in seen:
            probe = 1
            candidate = _mix64(val ^ _mix64(probe))
            while candidate in seen:
                probe += 1
                candidate = _mix64(val ^ _mix64(probe))
            val = candidate
            out[idx] = np.uint64(val)
        seen.add(val)
    return out


def _validate_combine_inputs(
    parts: Mapping[str, Geometry],
    weld_tolerance_m: float | None,
    order: Sequence[str] | None,
) -> tuple[list[str], float | None]:
    if len(parts) < _MIN_COMBINE_PARTS:
        message = f"combine requires at least {_MIN_COMBINE_PARTS} parts, got {len(parts)}"
        raise ValueError(message)
    for name, geom in parts.items():
        if not isinstance(geom, Geometry):
            message = f"part {name!r} must be a Geometry, got {type(geom).__name__}"
            raise TypeError(message)
    tol: float | None = None
    if weld_tolerance_m is not None:
        tol = float(weld_tolerance_m)
        if not math.isfinite(tol) or tol < 0.0:
            message = f"weld_tolerance_m must be finite and >= 0.0, got {weld_tolerance_m}"
            raise ValueError(message)
    if order is None:
        return sorted(parts.keys()), tol
    order_list = list(order)
    if len(order_list) != len(parts) or set(order_list) != set(parts):
        message = f"order {order_list!r} must contain every part name exactly once: {sorted(parts)}"
        raise ValueError(message)
    return order_list, tol


def _part_boundary(faces: Sequence[Sequence[int]]) -> tuple[set[tuple[int, int]], set[int]]:
    edge_counts: dict[tuple[int, int], int] = {}
    for face in faces:
        count = len(face)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    edges = {key for key, n in edge_counts.items() if n == 1}
    verts = {v for edge in edges for v in edge}
    return edges, verts


@dataclass(frozen=True, slots=True)
class _PartSlice:
    name: str
    geometry: Geometry
    positions_f64: NDArray[np.float64]
    boundary_edges: set[tuple[int, int]]
    boundary_verts: set[int]
    pt_offset: int


@dataclass(frozen=True, slots=True)
class _WeldResult:
    first: NDArray[np.uint32]
    kept: NDArray[np.bool_]
    remap: NDArray[np.uint32]
    max_gap: float
    accepted_pairs: dict[tuple[int, int], list[tuple[int, int, float]]]
    matched_verts: list[set[int]]


def _cell_key(pos: NDArray[np.float64], inv_cell: float) -> tuple[int, int, int]:
    return (
        math.floor(float(pos[0]) * inv_cell),
        math.floor(float(pos[1]) * inv_cell),
        math.floor(float(pos[2]) * inv_cell),
    )


def _build_boundary_hash(
    slices: Sequence[_PartSlice],
    inv_cell: float,
) -> dict[tuple[int, int, int], list[tuple[int, int]]]:
    grid: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for p_idx, part in enumerate(slices):
        for v in sorted(part.boundary_verts):
            grid.setdefault(_cell_key(part.positions_f64[v], inv_cell), []).append((p_idx, v))
    return grid


def _closest_in_cells(
    pu: NDArray[np.float64],
    pos_dst: NDArray[np.float64],
    grid: Mapping[tuple[int, int, int], list[tuple[int, int]]],
    dst_part: int,
    params: tuple[float, float],
) -> tuple[int, float]:
    inv_cell, tol_sq = params
    cx, cy, cz = _cell_key(pu, inv_cell)
    best_v = -1
    best_d2 = tol_sq
    for dx, dy, dz in _NEIGHBOR_OFFSETS:
        for p_idx, v in grid.get((cx + dx, cy + dy, cz + dz), ()):
            if p_idx != dst_part:
                continue
            diff = pos_dst[v] - pu
            d2 = float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
            if d2 <= best_d2 and (best_v < 0 or d2 < best_d2 or v < best_v):
                best_v = v
                best_d2 = d2
    return best_v, best_d2


def _nearest_in_part(
    src: _PartSlice,
    dst: _PartSlice,
    grid: Mapping[tuple[int, int, int], list[tuple[int, int]]],
    dst_part: int,
    params: tuple[float, float],
) -> dict[int, tuple[int, float]]:
    nearest: dict[int, tuple[int, float]] = {}
    for u in sorted(src.boundary_verts):
        best_v, best_d2 = _closest_in_cells(src.positions_f64[u], dst.positions_f64, grid, dst_part, params)
        if best_v >= 0:
            nearest[u] = (best_v, math.sqrt(best_d2))
    return nearest


def _mutual_pair_matches(
    slices: Sequence[_PartSlice],
    grid: Mapping[tuple[int, int, int], list[tuple[int, int]]],
    pair: tuple[int, int],
    params: tuple[float, float],
) -> tuple[list[tuple[int, int, float]], int]:
    pa, pb = pair
    nn_fwd = _nearest_in_part(slices[pa], slices[pb], grid, pb, params)
    nn_rev = _nearest_in_part(slices[pb], slices[pa], grid, pa, params)
    matches: list[tuple[int, int, float]] = []
    ambiguous = 0
    for u, (v, dist) in nn_fwd.items():
        rev = nn_rev.get(v)
        if rev is not None and rev[0] == u:
            matches.append((u, v, dist))
        else:
            ambiguous += 1
    ambiguous += sum(1 for v, (u, _) in nn_rev.items() if nn_fwd.get(u, (-1, 0.0))[0] != v)
    return matches, ambiguous


class _UnionFind:
    def __init__(self, slices: Sequence[_PartSlice]) -> None:
        n_total = sum(len(part.positions_f64) for part in slices)
        self.parent = list(range(n_total))
        self.comp_parts = [{p_idx} for p_idx, part in enumerate(slices) for _ in range(len(part.positions_f64))]

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, gu: int, gv: int) -> bool:
        ru, rv = self.find(gu), self.find(gv)
        if ru == rv:
            return True
        if self.comp_parts[ru] & self.comp_parts[rv]:
            return False
        lo, hi = (ru, rv) if ru < rv else (rv, ru)
        self.parent[hi] = lo
        self.comp_parts[lo] |= self.comp_parts[hi]
        return True


def _apply_pair_matches(
    uf: _UnionFind,
    slices: Sequence[_PartSlice],
    pair: tuple[int, int],
    matches: Sequence[tuple[int, int, float]],
    matched_verts: Sequence[set[int]],
) -> tuple[list[tuple[int, int, float]], float, int]:
    pa, pb = pair
    kept_matches: list[tuple[int, int, float]] = []
    max_gap = 0.0
    skipped = 0
    for ua, ub, dist in matches:
        if not uf.union(slices[pa].pt_offset + ua, slices[pb].pt_offset + ub):
            skipped += 1
            continue
        max_gap = max(max_gap, dist)
        matched_verts[pa].add(ua)
        matched_verts[pb].add(ub)
        kept_matches.append((ua, ub, dist))
    return kept_matches, max_gap, skipped


def _weld_parts(
    slices: Sequence[_PartSlice],
    tol: float | None,
    warnings: list[str],
) -> _WeldResult:
    n_total = sum(len(part.positions_f64) for part in slices)
    matched_verts: list[set[int]] = [set() for _ in slices]
    accepted_pairs: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    if tol is None or n_total == 0:
        ident = np.arange(n_total, dtype=np.uint32)
        return _WeldResult(ident, np.ones(n_total, dtype=bool), ident, 0.0, accepted_pairs, matched_verts)

    inv_cell = 1.0 / (max(tol, _MIN_CELL_M) * _CELL_PAD)
    params = (inv_cell, tol * tol)
    grid = _build_boundary_hash(slices, inv_cell)
    uf = _UnionFind(slices)
    max_gap = 0.0
    for pa in range(len(slices)):
        for pb in range(pa + 1, len(slices)):
            if not slices[pa].boundary_verts or not slices[pb].boundary_verts:
                continue
            matches, ambiguous = _mutual_pair_matches(slices, grid, (pa, pb), params)
            if ambiguous:
                warnings.append(
                    f"seam {slices[pa].name}<->{slices[pb].name}: "
                    f"skipped {ambiguous} non-mutual boundary weld candidate(s)"
                )
            kept_matches, pair_gap, skipped = _apply_pair_matches(uf, slices, (pa, pb), matches, matched_verts)
            if skipped:
                warnings.append(
                    f"seam {slices[pa].name}<->{slices[pb].name}: "
                    f"skipped {skipped} transitive weld(s) merging vertices within one part"
                )
            max_gap = max(max_gap, pair_gap)
            if kept_matches:
                accepted_pairs[pa, pb] = kept_matches

    first = np.array([uf.find(i) for i in range(n_total)], dtype=np.uint32)
    kept = first == np.arange(n_total, dtype=np.uint32)
    slot = np.empty(n_total, dtype=np.uint32)
    slot[kept] = np.arange(int(kept.sum()), dtype=np.uint32)
    return _WeldResult(first, kept, slot[first], max_gap, accepted_pairs, matched_verts)


def _trace_one_loop(
    adj: Mapping[int, list[int]],
    comp: Sequence[int],
    match_ab: Mapping[int, int],
) -> tuple[list[int], list[int]]:
    seed = min(comp)
    prev = seed
    cur = min(adj[seed])
    loop_a = [seed]
    while cur != seed:
        loop_a.append(cur)
        nxt_list = adj[cur]
        nxt = nxt_list[0] if nxt_list[1] == prev else nxt_list[1]
        prev, cur = cur, nxt
    return loop_a, [match_ab[v] for v in loop_a]


def _trace_closed_seam_loops(
    edge_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[list[int], list[int]]]:
    adj: dict[int, list[int]] = {}
    match_ab: dict[int, int] = {}
    for (ua, va), (ub, vb) in edge_pairs:
        adj.setdefault(ua, []).append(va)
        adj.setdefault(va, []).append(ua)
        match_ab[ua] = ub
        match_ab[va] = vb
    visited: set[int] = set()
    loops: list[tuple[list[int], list[int]]] = []
    for start in sorted(adj):
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                comp.append(node)
                stack.extend(adj[node])
        if len(comp) >= TRIANGLE and all(len(adj[v]) == _CLOSED_LOOP_DEGREE for v in comp):
            loops.append(_trace_one_loop(adj, comp, match_ab))
    return loops


def _validate_combine_pair(
    part_a: _PartSlice,
    part_b: _PartSlice,
    matches: Sequence[tuple[int, int, float]],
    tol: float,
    *,
    check_subd: bool,
) -> tuple[dict[str, Any], list[str]]:
    rows_a = [ua for ua, _, _ in matches]
    rows_b = [ub for _, ub, _ in matches]
    match_ab = {ua: ub for ua, ub, _ in matches}
    edge_pairs = [
        ((ua, va), (match_ab[ua], match_ab[va]))
        for ua, va in sorted(part_a.boundary_edges)
        if ua in match_ab
        and va in match_ab
        and (min(match_ab[ua], match_ab[va]), max(match_ab[ua], match_ab[va])) in part_b.boundary_edges
    ]
    normal_angle, normal_issue = _seam_normal_angle(part_a.geometry, rows_a, part_b.geometry, rows_b)
    uv_gap, uv_oriented, uv_issue = _seam_edge_uv_check(part_a.geometry, part_b.geometry, edge_pairs)
    skin, skin_issue = _seam_skin_check(part_a.geometry, rows_a, part_b.geometry, rows_b)
    subd_gap: float | None = None
    subd_issues: list[str] = []
    if check_subd:
        for loop_a, loop_b in _trace_closed_seam_loops(edge_pairs):
            gap, issue = _seam_subd_check(part_a.geometry, loop_a, part_b.geometry, loop_b, tol)
            if gap is not None:
                subd_gap = gap if subd_gap is None else max(subd_gap, gap)
            if issue is not None:
                subd_issues.append(issue)
    issues = [*(msg for msg in (normal_issue, uv_issue, skin_issue) if msg), *subd_issues]
    seam_report = {
        "parts": [part_a.name, part_b.name],
        "matched_points": len(matches),
        "matched_edges": len(edge_pairs),
        "position_gap_m": max(dist for _, _, dist in matches),
        "normal_angle_deg": normal_angle,
        "uv_gap": uv_gap,
        "uv_oriented": uv_oriented,
        "skin": skin,
        "subd_gap_m": subd_gap,
        "issues": issues,
    }
    pair_warnings = [f"seam {part_a.name}<->{part_b.name}: {issue}" for issue in issues]
    return seam_report, pair_warnings


def _audit_combined_topology(combined_faces: Sequence[Sequence[int]], *, validate: bool) -> tuple[int, list[str]]:
    degenerate = sum(1 for face in combined_faces if len(set(face)) < TRIANGLE)
    if not validate:
        return degenerate, []
    valid_faces = [face for face in combined_faces if len(set(face)) >= TRIANGLE]
    edge_dirs = _combined_edge_dirs(valid_faces)
    non_manifold = sum(1 for dirs in edge_dirs.values() if len(dirs) > _MANIFOLD_EDGE_FACES)
    reversed_edges = sum(1 for dirs in edge_dirs.values() if len(dirs) == _MANIFOLD_EDGE_FACES and dirs[0] == dirs[1])
    warnings: list[str] = []
    if degenerate:
        warnings.append(f"combined mesh has {degenerate} degenerate face(s)")
    if non_manifold:
        warnings.append(f"combined mesh has {non_manifold} non-manifold edge(s)")
    if reversed_edges:
        warnings.append(f"combined mesh has {reversed_edges} edge(s) with reversed face winding")
    return degenerate, warnings


def _validate_skin_parts(names: Sequence[str], geoms: Sequence[Geometry]) -> tuple[list[bool], bool]:
    has_named = any("joints" in g.whole for g in geoms)
    skinned_flags: list[bool] = []
    for name, g in zip(names, geoms, strict=True):
        has_j, has_w = "skin_joint" in g.point, "skin_weight" in g.point
        if has_j != has_w:
            message = f"part {name!r} must have both skin_joint and skin_weight or neither"
            raise ValueError(message)
        if has_j and has_named and "joints" not in g.whole:
            message = f"part {name!r} has unnamed skin_joint while another part defines whole['joints']"
            raise ValueError(message)
        skinned_flags.append(has_j)
    return skinned_flags, has_named


def _unify_joint_names(
    names: Sequence[str],
    geoms: Sequence[Geometry],
) -> tuple[list[str], dict[str, list[int]]]:
    unified: list[str] = []
    joint_index: dict[str, int] = {}
    joint_remap: dict[str, list[int]] = {}
    for name, g in zip(names, geoms, strict=True):
        if "joints" not in g.whole:
            continue
        part_joints = [str(j) for j in g.whole["joints"]]
        for j in part_joints:
            if j not in joint_index:
                joint_index[j] = len(unified)
                unified.append(j)
        joint_remap[name] = [joint_index[j] for j in part_joints]
    return unified, joint_remap


def _pad_skin_part(
    name: str,
    geom: Geometry,
    unified_tuple: tuple[str, ...] | None,
    max_width: int,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]:
    raw_j = np.asarray(geom.point["skin_joint"], dtype=np.uint16)
    raw_w = np.asarray(geom.point["skin_weight"], dtype=np.float32)
    if unified_tuple is not None:
        local_names = tuple(str(j) for j in geom.whole["joints"])
        raw_j = packing.remap_skin_joints(raw_j, raw_w, local_names, unified_tuple, f"part {name!r}")
    pad = max_width - raw_j.shape[1]
    if pad > 0:
        raw_j = np.pad(raw_j, ((0, 0), (0, pad)), constant_values=0)
        raw_w = np.pad(raw_w, ((0, 0), (0, pad)), constant_values=0.0)
    return raw_j, raw_w


def _combine_skin(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    warnings: list[str],
) -> tuple[dict[str, NDArray[Any]], list[str] | None, dict[str, list[int]]]:
    skinned_flags, has_named = _validate_skin_parts(names, geoms)
    unified_joints, joint_remap = _unify_joint_names(names, geoms) if has_named else (None, {})
    if not any(skinned_flags):
        return {}, unified_joints, joint_remap

    max_width = max(int(g.point["skin_joint"].shape[1]) for g, flag in zip(geoms, skinned_flags, strict=True) if flag)
    unified_tuple = tuple(unified_joints) if unified_joints is not None else None
    j_chunks: list[NDArray[np.uint16]] = []
    w_chunks: list[NDArray[np.float32]] = []
    for name, g, skinned in zip(names, geoms, skinned_flags, strict=True):
        if skinned:
            rj, rw = _pad_skin_part(name, g, unified_tuple, max_width)
        else:
            n_pts = len(g.point["position"])
            warnings.append(f"part {name!r} has no skin weights; zero-filled")
            rj = np.zeros((n_pts, max_width), dtype=np.uint16)
            rw = np.zeros((n_pts, max_width), dtype=np.float32)
        j_chunks.append(rj)
        w_chunks.append(rw)
    return (
        {"skin_joint": np.concatenate(j_chunks, axis=0), "skin_weight": np.concatenate(w_chunks, axis=0)},
        unified_joints,
        joint_remap,
    )


def _concat_union_column(
    geoms: Sequence[Geometry],
    element: str,
    col_name: str,
    counts: Sequence[int],
) -> NDArray[Any]:
    sample = next(getattr(g, element)[col_name] for g in geoms if col_name in getattr(g, element))
    tail = sample.shape[1:]
    dtype = sample.dtype
    chunks: list[NDArray[Any]] = []
    for g, count in zip(geoms, counts, strict=True):
        table = getattr(g, element)
        if col_name in table:
            arr = table[col_name]
            if arr.shape[1:] != tail:
                message = f"{element} attribute {col_name!r} has mismatched shape {arr.shape[1:]} vs {tail}"
                raise ValueError(message)
            chunks.append(arr.astype(dtype, copy=False))
        else:
            chunks.append(np.zeros((count, *tail), dtype=dtype))
    return np.concatenate(chunks, axis=0)


def _combine_rest_column(names: Sequence[str], geoms: Sequence[Geometry], warnings: list[str]) -> NDArray[Any]:
    rest_chunks: list[NDArray[Any]] = []
    for name, g in zip(names, geoms, strict=True):
        if "rest" in g.point:
            rest_chunks.append(g.point["rest"])
        else:
            warnings.append(f"part {name!r} has no point['rest']; filled from position")
            rest_chunks.append(g.point["position"])
    return np.concatenate(rest_chunks, axis=0)


def _combine_points(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    derived_ids: NDArray[np.uint64],
    weld_res: _WeldResult,
    warnings: list[str],
) -> tuple[dict[str, Any], dict[str, int], list[str] | None, dict[str, list[int]]]:
    pt_counts = [len(g.point["position"]) for g in geoms]
    positions_all = np.concatenate([g.point["position"] for g in geoms], axis=0)
    full_cols: dict[str, NDArray[Any]] = {}
    if any("rest" in g.point for g in geoms):
        full_cols["rest"] = _combine_rest_column(names, geoms, warnings)

    morph_names = sorted({k for g in geoms for k in g.point if k.startswith("morph/")})
    for m_name in morph_names:
        full_cols[m_name] = _concat_union_column(geoms, "point", m_name, pt_counts)

    skin_cols, unified_joints, joint_remap = _combine_skin(names, geoms, warnings)
    full_cols.update(skin_cols)

    handled = {"id", "position", "rest", "skin_joint", "skin_weight", *morph_names}
    for key in sorted({k for g in geoms for k in g.point if k not in handled}):
        full_cols[key] = _concat_union_column(geoms, "point", key, pt_counts)

    differing: dict[str, int] = {}
    point: dict[str, Any] = {
        "id": _ensure_unique_u64(derived_ids[weld_res.kept]),
        "position": positions_all[weld_res.kept],
    }
    for col_name, full in full_cols.items():
        diff_count = int((~_same_rows(full, full[weld_res.first])).sum()) if len(full) > 0 else 0
        if diff_count:
            differing[col_name] = diff_count
            warnings.append(f"welded vertices had {diff_count} differing value(s) in point[{col_name!r}]")
        point[col_name] = full[weld_res.kept]
    return point, differing, unified_joints, joint_remap


def _combine_corner_normals(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    corner_counts: Sequence[int],
    warnings: list[str],
) -> NDArray[np.float32]:
    chunks: list[NDArray[np.float32]] = []
    for name, g, c_count in zip(names, geoms, corner_counts, strict=True):
        if "normal" in g.corner:
            chunks.append(np.asarray(g.corner["normal"], dtype=np.float32))
        elif c_count == 0:
            chunks.append(np.empty((0, TRIANGLE), dtype=np.float32))
        else:
            warnings.append(f"part {name!r} has no corner['normal']; synthesized vertex normals")
            v_norms = native.vertex_normals(g.point["position"], packing.triangles(g))
            chunks.append(np.asarray(v_norms[g.corner["point"]], dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def _combine_corner_uvs(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    corner_counts: Sequence[int],
    warnings: list[str],
) -> NDArray[np.float32]:
    chunks: list[NDArray[np.float32]] = []
    for name, g, c_count in zip(names, geoms, corner_counts, strict=True):
        if "uv" in g.corner:
            chunks.append(np.asarray(g.corner["uv"], dtype=np.float32))
        else:
            warnings.append(f"part {name!r} has no corner['uv']; zero-filled")
            chunks.append(np.zeros((c_count, _UV_DIM), dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def _combine_corners(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    pt_offsets: Sequence[int],
    remap: NDArray[np.uint32],
    warnings: list[str],
) -> dict[str, Any]:
    corner_counts = [len(g.corner.get("point", ())) for g in geoms]
    remapped_pts = [
        remap[g.corner["point"].astype(np.intp) + offset]
        if len(g.corner.get("point", ())) > 0
        else np.empty(0, dtype=np.uint32)
        for g, offset in zip(geoms, pt_offsets, strict=True)
    ]
    corner: dict[str, Any] = {"point": np.concatenate(remapped_pts, axis=0)}
    if any("normal" in g.corner for g in geoms):
        corner["normal"] = _combine_corner_normals(names, geoms, corner_counts, warnings)
    if any("uv" in g.corner for g in geoms):
        corner["uv"] = _combine_corner_uvs(names, geoms, corner_counts, warnings)
    for key in sorted({k for g in geoms for k in g.corner if k not in {"point", "normal", "uv"}}):
        corner[key] = _concat_union_column(geoms, "corner", key, corner_counts)
    return corner


def _validate_part_materials(name: str, geom: Geometry, part_mats: Sequence[str], *, has_named: bool) -> None:
    if "material" in geom.face:
        if has_named and not part_mats:
            message = f"part {name!r} has unnamed face['material'] while another part defines whole['materials']"
            raise ValueError(message)
        if part_mats and len(geom.face["material"]) > 0 and int(np.max(geom.face["material"])) >= len(part_mats):
            message = f"part {name!r} has face['material'] index out of range for {len(part_mats)} materials"
            raise ValueError(message)
    elif len(part_mats) > 1:
        message = f"part {name!r} defines {len(part_mats)} whole['materials'] without face['material']"
        raise ValueError(message)


def _collect_materials(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    *,
    has_named: bool,
) -> tuple[list[str], dict[str, int], dict[str, list[int]]]:
    unified: list[str] = []
    mat_index: dict[str, int] = {}
    mat_remap: dict[str, list[int]] = {}
    for name, g in zip(names, geoms, strict=True):
        part_mats = [str(m) for m in g.whole.get("materials", ())]
        _validate_part_materials(name, g, part_mats, has_named=has_named)
        if part_mats:
            for m in part_mats:
                if m not in mat_index:
                    mat_index[m] = len(unified)
                    unified.append(m)
            mat_remap[name] = [mat_index[m] for m in part_mats]
    return unified, mat_index, mat_remap


def _combine_materials(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    face_counts: Sequence[int],
    warnings: list[str],
) -> tuple[NDArray[np.uint16] | None, list[str] | None, dict[str, list[int]]]:
    has_named = any("materials" in g.whole and len(g.whole["materials"]) > 0 for g in geoms)
    has_col = any("material" in g.face for g in geoms)
    if not has_named and not has_col:
        return None, None, {}
    unified, mat_index, mat_remap = _collect_materials(names, geoms, has_named=has_named)
    if not has_named:
        return _concat_union_column(geoms, "face", "material", face_counts).astype(np.uint16), None, {}

    chunks: list[NDArray[np.uint16]] = []
    for name, g, f_count in zip(names, geoms, face_counts, strict=True):
        part_mats = [str(m) for m in g.whole.get("materials", ())]
        if "material" in g.face:
            lut = np.asarray(mat_remap[name], dtype=np.uint16)
            chunks.append(lut[g.face["material"].astype(np.intp)])
        elif len(part_mats) == 1:
            chunks.append(np.full(f_count, mat_index[part_mats[0]], dtype=np.uint16))
        else:
            if "" not in mat_index:
                mat_index[""] = len(unified)
                unified.append("")
            warnings.append(f"part {name!r} has no material; assigned empty material ''")
            chunks.append(np.full(f_count, mat_index[""], dtype=np.uint16))
    return np.concatenate(chunks, axis=0), unified, mat_remap


def _build_face_id_remaps(
    geoms: Sequence[Geometry],
    face_counts: Sequence[int],
    final_ids: NDArray[np.uint64],
) -> list[dict[int, int]]:
    remaps: list[dict[int, int]] = []
    offset = 0
    for g, count in zip(geoms, face_counts, strict=True):
        orig = g.face["id"].tolist() if count > 0 else []
        mapped = final_ids[offset : offset + count].tolist()
        remaps.append({int(o): int(m) for o, m in zip(orig, mapped, strict=True)})
        offset += count
    return remaps


def _combine_face_regions(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    face_counts: Sequence[int],
    *,
    tag_parts: bool,
) -> tuple[dict[str, Any], list[str]]:
    region_keys = sorted({k for g in geoms for k in g.face if k.startswith("region/")})
    if tag_parts:
        for name in names:
            tag = f"region/{name}"
            if tag in region_keys:
                message = f"face[{tag!r}] already exists on an input part; set tag_parts=False or rename it"
                raise ValueError(message)
    regions: dict[str, Any] = {
        key: _concat_union_column(geoms, "face", key, face_counts).astype(bool) for key in region_keys
    }
    if tag_parts:
        total_faces = sum(face_counts)
        offset = 0
        for name, count in zip(names, face_counts, strict=True):
            mask = np.zeros(total_faces, dtype=bool)
            mask[offset : offset + count] = True
            regions[f"region/{name}"] = mask
            offset += count
    return regions, region_keys


def _combine_faces(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    derived_face_ids: Sequence[NDArray[np.uint64]],
    *,
    tag_parts: bool,
    warnings: list[str],
) -> tuple[dict[str, Any], list[str] | None, dict[str, list[int]], list[dict[int, int]]]:
    face_counts = [len(g.face.get("size", ())) for g in geoms]
    raw_ids = np.concatenate(list(derived_face_ids), axis=0) if derived_face_ids else np.empty(0, dtype=np.uint64)
    final_ids = _ensure_unique_u64(raw_ids)
    face_id_remaps = _build_face_id_remaps(geoms, face_counts, final_ids)

    face: dict[str, Any] = {
        "id": final_ids,
        "size": np.concatenate([g.face["size"] for g in geoms], axis=0),
    }
    regions, region_keys = _combine_face_regions(names, geoms, face_counts, tag_parts=tag_parts)
    face.update(regions)

    mat_col, unified_mats, mat_remap = _combine_materials(names, geoms, face_counts, warnings)
    if mat_col is not None:
        face["material"] = mat_col

    handled = {"id", "size", "material", *region_keys}
    for key in sorted({k for g in geoms for k in g.face if k not in handled}):
        face[key] = _concat_union_column(geoms, "face", key, face_counts)
    return face, unified_mats, mat_remap, face_id_remaps


def _merge_duplicate_edge(
    attr_rows: Mapping[str, list[Any]],
    slot: int,
    vals: Mapping[str, Any],
    edge_diffs: dict[str, int],
) -> None:
    for key, nxt in vals.items():
        cur = attr_rows[key][slot]
        if key == "seam":
            attr_rows[key][slot] = bool(cur) or bool(nxt)
        elif key == "crease":
            attr_rows[key][slot] = max(float(cur), float(nxt))
        elif not np.array_equal(cur, nxt):
            edge_diffs[key] = edge_diffs.get(key, 0) + 1


@dataclass(slots=True)
class _EdgeTable:
    attr_meta: dict[str, tuple[tuple[int, ...], np.dtype[Any]]]
    edge_index: dict[tuple[int, int], int]
    edge_pairs: list[tuple[int, int]]
    attr_rows: dict[str, list[Any]]
    edge_diffs: dict[str, int]


def _append_part_edges(
    table: _EdgeTable,
    geom: Geometry,
    offset: int,
    remap: NDArray[np.uint32],
) -> None:
    raw_pts = geom.edge.get("point")
    if raw_pts is None or len(raw_pts) == 0:
        return
    for row_idx in range(len(raw_pts)):
        u = int(remap[int(raw_pts[row_idx, 0]) + offset])
        v = int(remap[int(raw_pts[row_idx, 1]) + offset])
        if u == v:
            continue
        ekey = (u, v) if u < v else (v, u)
        vals = {
            key: geom.edge[key][row_idx] if key in geom.edge else np.zeros(meta[0], dtype=meta[1])
            for key, meta in table.attr_meta.items()
        }
        if ekey not in table.edge_index:
            table.edge_index[ekey] = len(table.edge_pairs)
            table.edge_pairs.append(ekey)
            for key, val in vals.items():
                table.attr_rows[key].append(val)
        else:
            _merge_duplicate_edge(table.attr_rows, table.edge_index[ekey], vals, table.edge_diffs)


def _combine_edges(
    geoms: Sequence[Geometry],
    pt_offsets: Sequence[int],
    remap: NDArray[np.uint32],
    differing: dict[str, int],
    warnings: list[str],
) -> dict[str, Any]:
    if not any("point" in g.edge and len(g.edge["point"]) > 0 for g in geoms):
        return {}
    attr_keys = sorted({k for g in geoms for k in g.edge if k != "point"})
    attr_meta = {
        key: (sample.shape[1:], sample.dtype)
        for key in attr_keys
        for sample in (next(g.edge[key] for g in geoms if key in g.edge),)
    }
    table = _EdgeTable(attr_meta, {}, [], {key: [] for key in attr_keys}, {})
    for g, offset in zip(geoms, pt_offsets, strict=True):
        _append_part_edges(table, g, offset, remap)
    for key, count in table.edge_diffs.items():
        differing[f"edge/{key}"] = count
        warnings.append(f"deduplicated edges had {count} differing value(s) in edge[{key!r}]")
    if not table.edge_pairs:
        return {}
    out: dict[str, Any] = {"point": np.asarray(table.edge_pairs, dtype=np.uint32)}
    for key in attr_keys:
        out[key] = np.asarray(table.attr_rows[key], dtype=attr_meta[key][1])
    return out


def _combine_landmarks(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    face_id_remaps: Sequence[Mapping[int, int]],
    warnings: list[str],
) -> dict[str, dict[str, Any]]:
    counts: dict[str, int] = {}
    for g in geoms:
        for key in g.whole.get("landmarks", {}):
            counts[str(key)] = counts.get(str(key), 0) + 1
    colliding = {key for key, n in counts.items() if n > 1}
    if colliding:
        warnings.append(f"prefixed colliding landmark key(s): {sorted(colliding)}")
    merged: dict[str, dict[str, Any]] = {}
    for name, g, f_remap in zip(names, geoms, face_id_remaps, strict=True):
        marks: Mapping[str, Mapping[str, Any]] = g.whole.get("landmarks", {})
        for raw_key, anchor in marks.items():
            key = str(raw_key)
            orig_face = int(anchor["face"])
            if orig_face not in f_remap:
                message = f"landmark {key!r} on part {name!r} references unknown face ID {orig_face}"
                raise ValueError(message)
            target_key = f"{name}.{key}" if key in colliding else key
            if target_key in merged:
                target_key = f"{name}.{target_key}"
            merged[target_key] = {**anchor, "face": f_remap[orig_face]}
    return merged


def _combine_whole(
    names: Sequence[str],
    geoms: Sequence[Geometry],
    face_id_remaps: Sequence[Mapping[int, int]],
    unified_tables: tuple[list[str] | None, list[str] | None],
    warnings: list[str],
) -> dict[str, Any]:
    unified_joints, unified_materials = unified_tables
    whole: dict[str, Any] = {}
    if unified_joints is not None:
        whole["joints"] = unified_joints
    if unified_materials is not None:
        whole["materials"] = unified_materials
    landmarks = _combine_landmarks(names, geoms, face_id_remaps, warnings)
    if landmarks:
        whole["landmarks"] = landmarks
    if any("deliver" in g.whole for g in geoms):
        vals = [bool(g.whole.get("deliver", True)) for g in geoms]
        whole["deliver"] = all(vals)
        if len(set(vals)) > 1:
            warnings.append("input parts have mixed whole['deliver']; combined deliver set to False")
    if any("soft" in g.whole for g in geoms):
        all_have = all("soft" in g.whole for g in geoms)
        first_soft = geoms[0].whole.get("soft")
        if all_have and all(g.whole["soft"] == first_soft for g in geoms[1:]):
            whole["soft"] = first_soft
        else:
            warnings.append("input parts have differing or partial whole['soft']; dropped")
    return whole


@register(id="combine")
def combine(
    *,
    weld_tolerance_m: float | None = None,
    validate_seams: bool = True,
    check_subd: bool = False,
    tag_parts: bool = True,
    order: Sequence[str] | None = None,
    **parts: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Combine two or more polygon geometries into one mesh with deterministic stable IDs and optional seam welding.

    Preserves polygon sizes (quads stay quads), per-corner UVs and normals across welded seams, `point["rest"]`,
    `point["morph/*"]`, unified `whole["joints"]`/`skin_joint`/`skin_weight`, `face["region/*"]`, unified
    `whole["materials"]`/`face["material"]`, deduplicated `edge/*`, and remapped `whole["landmarks"]`.

    >>> from kata.core.value import Geometry
    >>> left = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> right = Geometry.polygons([[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]], [0, 1, 2, 3], 4)
    >>> merged, report = combine(weld_tolerance_m=1e-5, left=left, right=right)
    >>> report["vertices"], report["faces"], report["welded_points"]
    ([8, 6], 2, 2)
    """
    names, tol = _validate_combine_inputs(parts, weld_tolerance_m, order)
    geoms = [parts[name] for name in names]
    warnings: list[str] = []

    slices: list[_PartSlice] = []
    running = 0
    for name, g in zip(names, geoms, strict=True):
        edges, verts = _part_boundary(_polygon_faces(g))
        slices.append(_PartSlice(name, g, np.asarray(g.point["position"], dtype=np.float64), edges, verts, running))
        running += len(g.point["position"])

    weld_res = _weld_parts(slices, tol, warnings)
    derived_pt_ids = np.concatenate(
        [_derive_part_ids(_ID_KIND_POINT, s.name, s.geometry.point["id"]) for s in slices],
        axis=0,
    )
    derived_face_ids = [_derive_part_ids(_ID_KIND_FACE, s.name, s.geometry.face["id"]) for s in slices]
    pt_offsets = [s.pt_offset for s in slices]

    point, differing, unified_joints, joint_remap = _combine_points(names, geoms, derived_pt_ids, weld_res, warnings)
    corner = _combine_corners(names, geoms, pt_offsets, weld_res.remap, warnings)
    face, unified_mats, mat_remap, face_id_remaps = _combine_faces(
        names, geoms, derived_face_ids, tag_parts=tag_parts, warnings=warnings
    )
    edge = _combine_edges(geoms, pt_offsets, weld_res.remap, differing, warnings)
    whole = _combine_whole(names, geoms, face_id_remaps, (unified_joints, unified_mats), warnings)
    combined = Geometry(point=point, corner=corner, face=face, edge=edge, whole=whole)

    seams: list[dict[str, Any]] = []
    if validate_seams and tol is not None:
        for (pa, pb), matches in weld_res.accepted_pairs.items():
            seam_rep, seam_warns = _validate_combine_pair(slices[pa], slices[pb], matches, tol, check_subd=check_subd)
            seams.append(seam_rep)
            warnings.extend(seam_warns)

    degenerate_faces, topo_warnings = _audit_combined_topology(_polygon_faces(combined), validate=validate_seams)
    warnings.extend(topo_warnings)

    unmatched_boundary = {
        s.name: len(s.boundary_verts - mverts) for s, mverts in zip(slices, weld_res.matched_verts, strict=True)
    }
    n_total_pts = len(weld_res.first)
    n_kept_pts = int(weld_res.kept.sum())
    report = {
        "parts": names,
        "vertices": [n_total_pts, n_kept_pts],
        "faces": len(face["size"]),
        "welded_points": n_total_pts - n_kept_pts,
        "max_weld_gap_m": weld_res.max_gap,
        "unmatched_boundary": unmatched_boundary,
        "seams": seams,
        "differing": differing,
        "degenerate_faces": degenerate_faces,
        "material_remap": mat_remap,
        "joint_remap": joint_remap,
        "warnings": warnings,
    }
    return combined, report


def _lookup_uint64_rows(
    ids: NDArray[np.uint64],
    wanted: NDArray[np.uint64],
    label: str,
) -> NDArray[np.intp]:
    if len(ids) == 0:
        missing = [int(item) for item in wanted]
        message = f"unknown {label} IDs: {missing}"
        raise ValueError(message)
    order = np.argsort(ids)
    pos = np.searchsorted(ids, wanted, sorter=order).clip(max=len(order) - 1)
    rows = order[pos]
    matched = ids[rows] == wanted
    if not bool(matched.all()):
        missing = [int(item) for item in wanted[~matched]]
        message = f"unknown {label} IDs: {missing}"
        raise ValueError(message)
    return np.asarray(rows, dtype=np.intp)


def _extract_mask_by_faces(
    geometry: Geometry,
    faces: Sequence[int] | NDArray[np.uint64],
) -> NDArray[np.bool_]:
    wanted = packing.parse_uint64_ids(faces, name="faces", allow_empty=False)
    face_ids = np.asarray(geometry.face["id"], dtype=np.uint64)
    rows = _lookup_uint64_rows(face_ids, wanted, "face")
    mask = np.zeros(len(face_ids), dtype=bool)
    mask[rows] = True
    return mask


def _extract_mask_by_region(geometry: Geometry, region: str) -> NDArray[np.bool_]:
    key = f"region/{region}"
    if key not in geometry.face:
        known = sorted(name.removeprefix("region/") for name in geometry.face if name.startswith("region/"))
        message = f"no region {region!r} in geometry; available: {known}"
        raise ValueError(message)
    mask = np.asarray(geometry.face[key], dtype=bool)
    if not bool(mask.any()):
        message = f"region {region!r} selects no faces"
        raise ValueError(message)
    return mask


def _parse_seam_inputs(
    geometry: Geometry,
    seam: Sequence[int] | NDArray[np.uint64],
    keep_point: int,
) -> tuple[list[int], int, int]:
    seam_ids = packing.parse_uint64_ids(seam, name="seam", allow_empty=False)
    if len(seam_ids) < TRIANGLE:
        message = f"seam must have at least {TRIANGLE} unique point IDs"
        raise ValueError(message)
    if len(np.unique(seam_ids)) != len(seam_ids):
        message = "seam contains duplicate point IDs"
        raise ValueError(message)
    if isinstance(keep_point, bool | np.bool_) or not isinstance(keep_point, int | np.integer):
        message = f"keep_point must be a single non-negative integer point ID, got {keep_point!r}"
        raise TypeError(message)
    keep_arr = packing.parse_uint64_ids(int(keep_point), name="keep_point", allow_empty=False, allow_scalar=True)
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    seam_rows = [int(row) for row in _lookup_uint64_rows(point_ids, seam_ids, "seam point")]
    keep_row = int(_lookup_uint64_rows(point_ids, keep_arr, "keep_point")[0])
    keep_id = int(keep_arr[0])
    if keep_row in set(seam_rows):
        message = f"keep_point {keep_id} lies on the seam; choose a point strictly on the kept side"
        raise ValueError(message)
    return seam_rows, keep_row, keep_id


def _resolve_seam_edges(
    seam_rows: Sequence[int],
    edge_to_faces: Mapping[tuple[int, int], Sequence[int]],
    point_ids: NDArray[np.uint64],
) -> list[tuple[int, int]]:
    seam_edge_keys: list[tuple[int, int]] = []
    count = len(seam_rows)
    for idx, u in enumerate(seam_rows):
        v = seam_rows[(idx + 1) % count]
        ekey = (u, v) if u < v else (v, u)
        inc = edge_to_faces.get(ekey)
        if inc is None:
            message = f"seam edge ({int(point_ids[u])}, {int(point_ids[v])}) does not exist in mesh"
            raise ValueError(message)
        if len(inc) > _MANIFOLD_EDGE_FACES:
            message = f"seam edge ({int(point_ids[u])}, {int(point_ids[v])}) is non-manifold ({len(inc)} faces)"
            raise ValueError(message)
        seam_edge_keys.append(ekey)
    return seam_edge_keys


def _face_edge_adjacency(
    poly_faces: Sequence[Sequence[int]],
) -> tuple[list[list[tuple[int, int]]], dict[tuple[int, int], list[int]]]:
    face_edges: list[list[tuple[int, int]]] = []
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for f_idx, verts in enumerate(poly_faces):
        count = len(verts)
        edges: list[tuple[int, int]] = []
        for idx in range(count):
            u, v = verts[idx], verts[(idx + 1) % count]
            ekey = (u, v) if u < v else (v, u)
            edges.append(ekey)
            edge_to_faces.setdefault(ekey, []).append(f_idx)
        face_edges.append(edges)
    return face_edges, edge_to_faces


def _flood_fill_faces(
    n_faces: int,
    seed_faces: Sequence[int],
    face_edges: Sequence[Sequence[tuple[int, int]]],
    edge_to_faces: Mapping[tuple[int, int], Sequence[int]],
    blocked_edges: set[tuple[int, int]],
) -> NDArray[np.bool_]:
    kept = np.zeros(n_faces, dtype=bool)
    visited = set(blocked_edges)
    queue: deque[int] = deque(seed_faces)
    kept[list(seed_faces)] = True
    while queue:
        f_idx = queue.popleft()
        for ekey in face_edges[f_idx]:
            if ekey in visited:
                continue
            visited.add(ekey)
            for nbr in edge_to_faces[ekey]:
                if not kept[nbr]:
                    kept[nbr] = True
                    queue.append(nbr)
    return kept


def _extract_mask_by_seam(
    geometry: Geometry,
    seam: Sequence[int] | NDArray[np.uint64],
    keep_point: int,
) -> NDArray[np.bool_]:
    seam_rows, keep_row, keep_id = _parse_seam_inputs(geometry, seam, keep_point)
    poly_faces = _polygon_faces(geometry)
    face_edges, edge_to_faces = _face_edge_adjacency(poly_faces)
    seed_faces = [f_idx for f_idx, verts in enumerate(poly_faces) if keep_row in verts]
    if not seed_faces:
        message = f"keep_point {keep_id} does not belong to any face"
        raise ValueError(message)

    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    seam_edge_keys = _resolve_seam_edges(seam_rows, edge_to_faces, point_ids)
    kept = _flood_fill_faces(len(poly_faces), seed_faces, face_edges, edge_to_faces, set(seam_edge_keys))
    for ekey in seam_edge_keys:
        inc = edge_to_faces[ekey]
        has_kept = any(kept[f] for f in inc)
        has_discarded = any(not kept[f] for f in inc)
        if not (has_kept and has_discarded):
            u, v = ekey
            message = f"seam does not partition the mesh at edge ({int(point_ids[u])}, {int(point_ids[v])})"
            raise ValueError(message)
    return kept


def _surviving_edge_counts(poly_faces: Sequence[Sequence[int]]) -> dict[tuple[int, int], int]:
    edge_counts: dict[tuple[int, int], int] = {}
    for verts in poly_faces:
        count = len(verts)
        for idx in range(count):
            u, v = verts[idx], verts[(idx + 1) % count]
            if u == v:
                continue
            ekey = (u, v) if u < v else (v, u)
            edge_counts[ekey] = edge_counts.get(ekey, 0) + 1
    return edge_counts


def _extract_edges(
    edge: Mapping[str, Any],
    surviving_edges: Mapping[tuple[int, int], int],
    remap: NDArray[np.int64],
) -> dict[str, Any]:
    if "point" not in edge:
        return {}
    edge_pts = np.asarray(edge["point"], dtype=np.intp)
    keep_edge = np.array(
        [((int(u), int(v)) if u < v else (int(v), int(u))) in surviving_edges for u, v in edge_pts],
        dtype=bool,
    )
    out_edge: dict[str, Any] = {"point": remap[edge_pts[keep_edge]].astype(np.uint32)}
    for name, arr in edge.items():
        if name != "point":
            out_edge[name] = arr[keep_edge]
    return out_edge


def _extract_whole(whole: Mapping[str, Any], surviving_face_ids: NDArray[np.uint64]) -> dict[str, Any]:
    out_whole: dict[str, Any] = dict(whole)
    if "landmarks" in out_whole and isinstance(out_whole["landmarks"], Mapping):
        surviving = {int(fid) for fid in surviving_face_ids}
        filtered = {k: v for k, v in out_whole["landmarks"].items() if int(v["face"]) in surviving}
        if filtered:
            out_whole["landmarks"] = filtered
        else:
            out_whole.pop("landmarks")
    return out_whole


def _compact_extracted_geometry(geometry: Geometry, keep_face: NDArray[np.bool_]) -> tuple[Geometry, int]:
    keep_corner = np.repeat(keep_face, geometry.face["size"])
    kept_corner_pts = np.asarray(geometry.corner["point"][keep_corner], dtype=np.intp)
    n_points = len(geometry.point["position"])
    keep_point = np.zeros(n_points, dtype=bool)
    keep_point[kept_corner_pts] = True
    remap = np.full(n_points, -1, dtype=np.int64)
    remap[keep_point] = np.arange(int(keep_point.sum()), dtype=np.int64)

    kept_faces = [verts for verts, keep in zip(_polygon_faces(geometry), keep_face, strict=True) if keep]
    edge_counts = _surviving_edge_counts(kept_faces)
    boundary_edges = sum(1 for n in edge_counts.values() if n == 1)

    out_point = {name: arr[keep_point] for name, arr in geometry.point.items()}
    out_corner = {
        name: remap[kept_corner_pts].astype(np.uint32) if name == "point" else arr[keep_corner]
        for name, arr in geometry.corner.items()
    }
    out_face = {name: arr[keep_face] for name, arr in geometry.face.items()}
    out_edge = _extract_edges(geometry.edge, edge_counts, remap)
    out_whole = _extract_whole(geometry.whole, np.asarray(out_face["id"], dtype=np.uint64))
    return Geometry(point=out_point, corner=out_corner, face=out_face, edge=out_edge, whole=out_whole), boundary_edges


@register(id="extract_faces")
def extract_faces(
    geometry: Geometry,
    *,
    faces: Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    seam: Sequence[int] | NDArray[np.uint64] | None = None,
    keep_point: int | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Extract a face subset by stable face IDs, a named face region, or a closed seam loop and kept point.

    Compacts surviving points, remaps `corner["point"]` and surviving `edge` rows, and preserves all remaining
    point, corner, face, edge and whole attributes (filtering `whole["landmarks"]` to surviving faces).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]],
    ...     [[0, 1, 2, 3], [1, 4, 5, 2]],
    ...     4,
    ...     face_ids=[10, 20],
    ... )
    >>> sub, report = extract_faces(g, faces=[10])
    >>> report["points"], report["faces"], report["removed_faces"], report["boundary_edges"]
    ([6, 4], [2, 1], 1, 4)
    """
    has_faces = faces is not None
    has_region = region is not None
    has_seam = seam is not None
    has_keep = keep_point is not None
    if has_seam != has_keep:
        message = "seam and keep_point must be given together"
        raise ValueError(message)
    if int(has_faces) + int(has_region) + int(has_seam) != 1:
        message = "give exactly one of faces, region, or seam+keep_point"
        raise ValueError(message)

    if faces is not None:
        keep_face = _extract_mask_by_faces(geometry, faces)
    elif region is not None:
        keep_face = _extract_mask_by_region(geometry, region)
    elif seam is not None and keep_point is not None:
        keep_face = _extract_mask_by_seam(geometry, seam, keep_point)
    else:
        message = "give exactly one of faces, region, or seam+keep_point"
        raise ValueError(message)

    out, boundary_edges = _compact_extracted_geometry(geometry, keep_face)
    n_points_before = len(geometry.point["position"])
    n_faces_before = len(geometry.face["size"])
    n_points_after = len(out.point["position"])
    n_faces_after = len(out.face["size"])
    report = {
        "points": [n_points_before, n_points_after],
        "faces": [n_faces_before, n_faces_after],
        "removed_faces": n_faces_before - n_faces_after,
        "boundary_edges": boundary_edges,
    }
    return out, report


def _validate_region_name(name: str) -> str:
    if not isinstance(name, str):
        message = f"region name must be a str, got {type(name).__name__}"
        raise TypeError(message)
    if not name or not name.strip():
        message = "region name must be a non-empty string"
        raise ValueError(message)
    if name != name.strip():
        message = f"region name {name!r} must not have leading or trailing whitespace"
        raise ValueError(message)
    if name.startswith("region/"):
        message = f"region name {name!r} must not include the 'region/' prefix"
        raise ValueError(message)
    return name


def _tag_mask_by_points(
    geometry: Geometry,
    points: Sequence[int] | NDArray[np.uint64],
    *,
    all_points: bool,
) -> NDArray[np.bool_]:
    wanted = packing.parse_uint64_ids(points, name="points", allow_empty=True)
    n_faces = len(geometry.face["size"])
    if len(wanted) == 0:
        return np.zeros(n_faces, dtype=bool)
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    rows = _lookup_uint64_rows(point_ids, wanted, "point")
    if n_faces == 0:
        return np.zeros(0, dtype=bool)
    point_mask = np.zeros(len(point_ids), dtype=bool)
    point_mask[rows] = True
    sizes = np.asarray(geometry.face["size"], dtype=np.int64)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    corner_hit = point_mask[geometry.corner["point"]]
    if all_points:
        return np.asarray(np.logical_and.reduceat(corner_hit, starts), dtype=bool)
    return np.asarray(np.logical_or.reduceat(corner_hit, starts), dtype=bool)


@register(id="tag_region")
def tag_region(  # noqa: PLR0913
    geometry: Geometry,
    name: str,
    *,
    faces: Sequence[int] | NDArray[np.uint64] | None = None,
    points: Sequence[int] | NDArray[np.uint64] | None = None,
    all_points: bool = False,
    replace: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Write boolean `face["region/<name>"]` from stable `face["id"]` or faces touching stable `point["id"]`.

    Give exactly one of `faces` or `points`. When tagging by `points`, `all_points=False` (default) tags any face
    touching at least one selected point, while `all_points=True` requires every vertex of the face to be selected.
    Set `replace=False` to union into an existing `face["region/<name>"]` mask instead of overwriting it.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]],
    ...     [[0, 1, 2, 3], [1, 4, 5, 2]],
    ...     4,
    ...     face_ids=[10, 20],
    ... )
    >>> tagged, report = tag_region(g, "left", faces=[10])
    >>> tagged.face["region/left"].tolist(), report
    ([True, False], {'region': 'left', 'faces': 1})
    """
    region_name = _validate_region_name(name)
    if (faces is None) == (points is None):
        message = "give exactly one of faces or points"
        raise ValueError(message)
    if all_points and points is None:
        message = "all_points is only valid when tagging by points"
        raise ValueError(message)

    if faces is not None:
        wanted = packing.parse_uint64_ids(faces, name="faces", allow_empty=True)
        face_ids = np.asarray(geometry.face["id"], dtype=np.uint64)
        selected = np.zeros(len(face_ids), dtype=bool)
        if len(wanted) > 0:
            selected[_lookup_uint64_rows(face_ids, wanted, "face")] = True
    elif points is not None:
        selected = _tag_mask_by_points(geometry, points, all_points=all_points)
    else:
        message = "give exactly one of faces or points"
        raise ValueError(message)

    key = f"region/{region_name}"
    mask = np.asarray(geometry.face[key], dtype=bool) | selected if not replace and key in geometry.face else selected
    out = geometry.replace(face={key: mask})
    return out, {"region": region_name, "faces": int(mask.sum())}


@query(id="symmetry_map")
def symmetry_map(
    geometry: Geometry,
    *,
    axis: str = "x",
    center: float = 0.0,
    tolerance_m: float = 1e-4,
) -> dict[str, Any]:
    """Compute deterministic bilateral mirror pairing by stable `uint64` point ID across `coord[axis] == center`.

    Returns `{axis, center, tolerance_m, pairs, midline, unmatched, max_error_m, coverage}`, where `pairs` is a
    `(K, 2)` `uint64` array of `(positive_id, negative_id)` sorted by `positive_id`, and `midline` and `unmatched`
    are sorted 1D `uint64` arrays. Matching enforces a strict 1-to-1 mutual nearest-neighbor bijection within
    `tolerance_m`, breaking numerical ties by polygon-edge topological consistency and then stable `uint64` ID.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 1, 0], [0, 1, 0], [1, 1, 0]],
    ...     [[0, 1, 4, 3], [1, 2, 5, 4]],
    ...     4,
    ...     point_ids=[10, 20, 30, 40, 50, 60],
    ... )
    >>> sym = symmetry_map(g)
    >>> sym["pairs"].tolist(), sym["midline"].tolist(), sym["coverage"]
    ([[30, 10], [60, 40]], [20, 50], 1.0)
    """
    edges = (
        symmetry_kernel.polygon_edges(geometry.corner["point"], geometry.face["size"])
        if "point" in geometry.corner and "size" in geometry.face and len(geometry.face["size"]) > 0
        else None
    )
    return symmetry_kernel.bilateral_map(
        geometry.point["position"],
        geometry.point["id"],
        axis=axis,
        center=center,
        tolerance_m=tolerance_m,
        edges=edges,
    )
