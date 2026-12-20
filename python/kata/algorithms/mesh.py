"""Mesh geometry steps (weld, flip_caps, sheets, cap_holes, mirror) and read-only mesh queries."""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Geometry
from kata.kernels import native

TRIANGLE = 3
_AXES = {"x": 0, "y": 1, "z": 2}
_DEGREES_HALF_TURN = 180.0
_EPS = 1e-12
_EXPECTED_WELD_LOOP_DROP = 2
_MANIFOLD_EDGE_FACES = 2
_MAX_NORMAL_ANGLE_DEG = 45.0
_SKIN_WEIGHT_TOL = 1e-3
_SUBD_LEVEL = 1
_CAP_ZERO_POINT_ATTRS = frozenset({"corner_sharpness"})
_MIRROR_CORNER_VECTORS = frozenset({"normal", "hair_highlight"})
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


def _seam_uv_check(
    a: Geometry,
    rows_a: Sequence[int],
    b: Geometry,
    rows_b: Sequence[int],
) -> tuple[float | None, bool | None, str | None]:
    if "uv" not in a.corner or "uv" not in b.corner:
        return None, None, None
    uv_a = np.asarray(a.corner["uv"], dtype=np.float64)
    uv_b = np.asarray(b.corner["uv"], dtype=np.float64)
    ec_a = _polygon_boundary_edge_corners(a)
    ec_b = _polygon_boundary_edge_corners(b)
    max_gap = 0.0
    oriented = True
    count = len(rows_a)
    for idx in range(count):
        nxt = (idx + 1) % count
        ua0, ua1 = _edge_uv_endpoints(a, uv_a, ec_a, rows_a[idx], rows_a[nxt])
        ub0, ub1 = _edge_uv_endpoints(b, uv_b, ec_b, rows_b[idx], rows_b[nxt])
        max_gap = max(max_gap, float(np.linalg.norm(ua0 - ub0)), float(np.linalg.norm(ua1 - ub1)))
        da, db = ua1 - ua0, ub1 - ub0
        len_a, len_b = float(np.linalg.norm(da)), float(np.linalg.norm(db))
        if len_a > _EPS and len_b > _EPS and float(np.dot(da, db)) <= _EPS * len_a * len_b:
            oriented = False
    issue = None if oriented else "UV orientation disagrees along seam"
    return max_gap, oriented, issue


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
        elif name == "hair_flow" and flip_u:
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
    `point["outline_normal"]`, `corner["normal"]`, and `corner["hair_highlight"]` along `axis`. Reverses each
    polygon keeping corner 0 fixed (`[v0, v_{m-1}, ..., v1]`) so winding stays outward and quad fan diagonals
    stay unchanged, remaps `whole["landmarks"]` accordingly (`triangle = (m - 3) - k`,
    `barycentric = [w0, w2, w1]`), optionally flips `corner["uv"]` u-coordinates to `1 - u` and negates
    `corner["hair_flow"][:, 0]` when `flip_u=True`, and optionally swaps left/right tokens in `whole["joints"]`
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
