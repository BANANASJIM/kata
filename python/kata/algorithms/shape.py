"""Changing where points are."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry
from kata.kernels import geometry as geom_kernel
from kata.kernels import native
from kata.kernels import symmetry as symmetry_kernel

SAME_FRAME = 1e-9
MORPH_PREFIX = "morph/"
_PAIR_COLS = 2
_PAIR_NDIM = 2
_MISSING_PREVIEW = 8
_CENTER_MATCH_TOL = 1e-9


def _rows(geometry: Geometry, ids: Any) -> tuple[Any, Any]:
    """The rows of the points with these stable IDs, and which of the IDs the geometry has."""
    ids = np.asarray(ids, dtype=np.uint64)
    point_ids = geometry.point["id"]
    if len(point_ids) == 0 or len(ids) == 0:
        return np.empty(0, dtype=np.intp), np.zeros(len(ids), dtype=bool)
    order = np.argsort(point_ids)
    rows = order[np.searchsorted(point_ids, ids, sorter=order).clip(max=len(order) - 1)]
    found = point_ids[rows] == ids
    return rows[found], found


def _has_faces(geometry: Geometry) -> bool:
    return "point" in geometry.corner and "size" in geometry.face and len(geometry.face["size"]) > 0


def _triangles(geometry: Geometry) -> NDArray[Any]:
    return packing.triangles(geometry) if _has_faces(geometry) else np.empty((0, 3), dtype=np.uint32)


def _missing(ids: Any, found: Any) -> list[int]:
    return [int(point) for point in np.asarray(ids, dtype=np.uint64)[~found]]


def _fold_mesh(geometry: Geometry) -> dict[str, Any]:
    return {
        "positions": geometry.point["position"],
        "indices": _triangles(geometry),
        "morphs": {
            name.removeprefix(MORPH_PREFIX): array
            for name, array in geometry.point.items()
            if name.startswith(MORPH_PREFIX)
        },
    }


def _check_folds(
    before: Geometry, after: Geometry, policy: Mapping[str, float] | None
) -> tuple[dict[str, Any], list[str]]:
    opts = policy or {}
    folds = native.folds(
        _fold_mesh(before),
        _fold_mesh(after),
        min_area_ratio=opts.get("min_area_ratio"),
        squashed=opts.get("squashed"),
    )
    warnings: list[str] = []
    if folds["inverted"] + folds["collapsed"] > 0:
        layers = ", ".join(sorted(folds["faces"]))
        warnings.append(
            f"{folds['inverted']} inverted, {folds['collapsed']} collapsed triangles on {layers}; "
            "see folds.faces and folds.kinds"
        )
    return folds, warnings


def _apply_deltas(geometry: Geometry, deltas: NDArray[np.float64], transport: str) -> tuple[Geometry, dict[str, Any]]:
    if not np.isfinite(deltas).all():
        message = "deltas must be finite"
        raise ValueError(message)
    has_extra = (
        "rest" in geometry.point
        or "normal" in geometry.corner
        or any(name.startswith(MORPH_PREFIX) for name in geometry.point)
    )
    if not has_extra:
        position = geometry.point["position"].astype(np.float64) + deltas
        return geometry.replace(point={"position": position.astype(np.float32)}), {}

    if _has_faces(geometry):
        mesh = packing.from_geometry(geometry)
        point_ids = geometry.point["id"]
        order = np.argsort(point_ids)
        point_rows = order[np.searchsorted(point_ids, mesh["point_ids"], sorter=order)]
        out_mesh, notes = native.displace_mesh(mesh, deltas[point_rows].astype(np.float32), transport=transport)
        out = packing.to_geometry(out_mesh, whole=geometry.whole)
    else:
        out, notes = geometry, {}

    # Native `displace_mesh` leaves unreferenced vertices untouched; carry isolated points here so both paths match.
    unused = np.ones(len(deltas), dtype=bool)
    if "point" in geometry.corner and len(geometry.corner["point"]) > 0:
        unused[geometry.corner["point"]] = False
    isolated = unused & deltas.any(axis=1)
    if isolated.any():
        position = out.point["position"].astype(np.float64)
        position[isolated] += deltas[isolated]
        changes: dict[str, Any] = {"position": position.astype(np.float32)}
        if "rest" in out.point:
            rest = out.point["rest"].astype(np.float64)
            rest[isolated] += deltas[isolated]
            changes["rest"] = rest.astype(np.float32)
        out = out.replace(point=changes)
    return out, notes


@register(id="transform")
def transform(geometry: Geometry, *, matrix: Any, update_rest: bool = False) -> Geometry:
    """Move every point by a 4 by 4 matrix (row-major, applied to column vectors).

    Transforms `point["morph/*"]` by the linear part and renormalizes `corner["normal"]`,
    `corner["shading_normal"]` and `point["outline_normal"]` by the inverse transpose. Set
    `update_rest=True` to also transform `point["rest"]` (default False preserves pose semantics).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> transform(g, matrix=[[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 5], [0, 0, 0, 1]]).point["position"][1].tolist()
    [2.0, 0.0, 5.0]
    """
    mat = np.asarray(matrix, dtype=np.float64)
    linear = mat[:3, :3]
    offset = mat[:3, 3]
    point_updates: dict[str, Any] = {
        "position": (geometry.point["position"].astype(np.float64) @ linear.T + offset).astype(np.float32)
    }
    if update_rest and "rest" in geometry.point:
        point_updates["rest"] = (geometry.point["rest"].astype(np.float64) @ linear.T + offset).astype(np.float32)
    for key, delta in geometry.point.items():
        if key.startswith(MORPH_PREFIX):
            point_updates[key] = (delta.astype(np.float64) @ linear.T).astype(np.float32)
    corner_updates: dict[str, Any] = {}
    normal_targets = (
        (geometry.corner, corner_updates, "normal"),
        (geometry.corner, corner_updates, "shading_normal"),
        (geometry.point, point_updates, "outline_normal"),
    )
    if any(key in columns for columns, _, key in normal_targets):
        normal_matrix = np.linalg.inv(linear).T
        for columns, updates, key in normal_targets:
            if key in columns:
                rows = columns[key].astype(np.float64) @ normal_matrix.T
                lengths = np.linalg.norm(rows, axis=1, keepdims=True)
                updates[key] = np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 0).astype(np.float32)
    whole_updates: dict[str, Any] = {}
    if float(np.linalg.det(linear)) < 0.0:
        corner_updates, whole_updates = packing.flip_winding(geometry, corner_updates)
    return geometry.replace(point=point_updates, corner=corner_updates, whole=whole_updates)


_MATCH_MODES = frozenset({"auto", "id", "topology"})


def _topology_mismatch(before: Geometry, after: Geometry) -> str | None:
    if len(before.point["position"]) != len(after.point["position"]):
        return f"point count differs ({len(before.point['position'])} vs {len(after.point['position'])})"
    has_before = _has_faces(before)
    has_after = _has_faces(after)
    if has_before != has_after:
        return "one geometry has faces and the other does not"
    if has_before:
        if len(before.face["size"]) != len(after.face["size"]):
            return f"face count differs ({len(before.face['size'])} vs {len(after.face['size'])})"
        if not np.array_equal(before.face["size"], after.face["size"]):
            return "polygon face sizes differ"
        if not np.array_equal(before.corner["point"], after.corner["point"]):
            return "corner vertex indices or polygon winding differ"
    return None


def _capture_pairs(before: Geometry, after: Geometry, match: str) -> list[tuple[int, int, int]]:
    if match not in _MATCH_MODES:
        message = f"unknown match mode {match!r}; expected 'auto', 'id', or 'topology'"
        raise ValueError(message)

    before_ids = before.point["id"]
    before_rows = packing.rows_by_id(before_ids)

    def _topology_pairs() -> list[tuple[int, int, int]]:
        mismatch = _topology_mismatch(before, after)
        if mismatch is not None:
            message = f"capture_offset (match={match!r}) requires identical topology: {mismatch}"
            raise ValueError(message)
        seen: set[int] = set()
        pairs: list[tuple[int, int, int]] = []
        for row, pid_val in enumerate(before_ids):
            pid = int(pid_val)
            if pid not in seen:
                seen.add(pid)
                pairs.append((pid, row, row))
        pairs.sort(key=lambda item: item[0])
        return pairs

    if match == "topology":
        return _topology_pairs()

    has_after_ids = "id" in after.point
    after_rows = packing.rows_by_id(after.point["id"]) if has_after_ids else {}
    common = sorted(before_rows.keys() & after_rows.keys())

    if match == "id":
        return [(pid, before_rows[pid][0], after_rows[pid][0]) for pid in common]

    # match == "auto": prefer stable ID match unless IDs do not overlap or look like stripped sequential 0..N-1 IDs
    # on an identical-topology external mesh whose upstream `before` carries custom stable IDs.
    if has_after_ids:
        after_ids = after.point["id"]
        stripped_sequential = (
            len(after_ids) == len(before_ids)
            and bool(np.array_equal(after_ids, np.arange(len(after_ids), dtype=np.uint64)))
            and not bool(np.array_equal(before_ids, after_ids))
            and _topology_mismatch(before, after) is None
        )
        if common and not stripped_sequential:
            return [(pid, before_rows[pid][0], after_rows[pid][0]) for pid in common]
    return _topology_pairs()


@query(id="capture_offset")
def capture_offset(before: Geometry, after: Geometry, *, match: str = "auto") -> dict[str, Any]:
    """Record point displacements from `before` to `after` in surface frames, with polygon fallback anchors.

    Matches points by stable `point["id"]` when preserved (`match="id"` or `"auto"`), or falls back to
    row-for-row matching on identical topology (`match="topology"` or `"auto"` when an external tool stripped
    custom point IDs), rejecting mismatched topology cleanly.

    >>> from kata.core.value import Geometry
    >>> base = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 11, 12])
    >>> hand = base.replace(point={"position": [[0, 0, 0.5], [1, 0, 0], [0, 1, 0]]})
    >>> capture_offset(base, hand)["ids"].tolist()
    [10]
    >>> stripped = Geometry.polygons([[0, 0, 0.5], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> capture_offset(base, stripped)["ids"].tolist()
    [10]
    """
    pairs = _capture_pairs(before, after, match)
    before_pos = before.point["position"].astype(np.float64)
    after_pos = after.point["position"].astype(np.float64)
    has_faces = _has_faces(before)
    triangles = _triangles(before)
    sizes = before.face["size"] if has_faces else np.empty(0, dtype=np.uint32)
    face_ids = before.face["id"] if has_faces and "id" in before.face else np.empty(0, dtype=np.uint64)
    frames = geom_kernel.surface_frames(before_pos, triangles, before.point["id"])
    anchor_faces, anchor_tris, anchor_bary = geom_kernel.point_anchors(triangles, sizes, face_ids, len(before_pos))
    face_map = {int(fid): poly for poly, fid in enumerate(face_ids)}
    tri_counts = sizes.astype(np.int64) - 2
    poly_offset = np.cumsum(tri_counts) - tri_counts

    ids: list[int] = []
    local: list[NDArray[np.float64]] = []
    world: list[NDArray[np.float64]] = []
    at: list[NDArray[np.float32]] = []
    faces: list[int] = []
    tris: list[int] = []
    bary: list[NDArray[np.float32]] = []
    tri_local: list[NDArray[np.float64]] = []
    for pid, b_row, a_row in pairs:
        shift = after_pos[a_row] - before_pos[b_row]
        if not shift.any():
            continue
        ids.append(pid)
        local.append(frames[b_row] @ shift)
        world.append(shift)
        at.append(before.point["position"][b_row])
        fid = int(anchor_faces[b_row])
        tk = int(anchor_tris[b_row])
        faces.append(fid)
        tris.append(tk)
        bary.append(anchor_bary[b_row])
        if anchor_bary[b_row].any() and fid in face_map:
            corners = triangles[int(poly_offset[face_map[fid]]) + tk]
            tri_local.append(geom_kernel.triangle_frame(before_pos[corners]) @ shift)
        else:
            tri_local.append(np.zeros(3, dtype=np.float64))

    return {
        "ids": np.asarray(ids, dtype=np.uint64),
        "delta": np.asarray(local, dtype=np.float64).reshape(-1, 3),
        "world": np.asarray(world, dtype=np.float64).reshape(-1, 3),
        "anchors": {
            "face_ids": np.asarray(faces, dtype=np.uint64),
            "triangles": np.asarray(tris, dtype=np.uint32),
            "barycentric": np.asarray(bary, dtype=np.float32).reshape(-1, 3),
            "delta": np.asarray(tri_local, dtype=np.float64).reshape(-1, 3),
            "at": np.asarray(at, dtype=np.float32).reshape(-1, 3),
        },
        "frame": "surface",
    }


def _direct_shift(
    delta: NDArray[np.float64],
    frames: NDArray[np.float64] | None,
    row: int,
    world: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    if frames is None:
        return delta
    turned: NDArray[np.float64] = delta @ frames[row]
    if world is not None and float(np.linalg.norm(turned - world)) <= SAME_FRAME * float(np.linalg.norm(world)):
        return world
    return turned


@dataclass(frozen=True)
class _ParsedAnchors:
    face_ids: NDArray[np.uint64]
    triangles: NDArray[np.uint32]
    barycentric: NDArray[np.float64]
    delta: NDArray[np.float64] | None
    at: NDArray[np.float64] | None


@dataclass(frozen=True)
class _Fallback:
    geometry: Geometry
    triangles: NDArray[Any]
    positions: NDArray[np.float64]
    rows_by_id: Mapping[int, list[int]]
    edited_ids: set[int]
    face_map: Mapping[int, int]
    poly_offset: NDArray[np.int64]
    tri_counts: NDArray[np.int64]
    frame: str

    def carry(
        self,
        index: int,
        parsed: _ParsedAnchors,
        delta: NDArray[np.float64],
        deltas: NDArray[np.float64],
    ) -> list[int] | None:
        face_id = int(parsed.face_ids[index])
        tri_k = int(parsed.triangles[index])
        bary = parsed.barycentric[index]
        poly = self.face_map.get(face_id)
        if not bary.any() or poly is None or not (0 <= tri_k < int(self.tri_counts[poly])):
            return None
        corners = self.triangles[int(self.poly_offset[poly]) + tri_k]
        if self.frame == "world":
            shift = delta
        else:
            local = delta if parsed.delta is None else parsed.delta[index]
            shift = local @ geom_kernel.triangle_frame(self.positions[corners])
        point_ids = self.geometry.point["id"]
        targets: list[int] = []
        for corner_row, weight in zip(corners, bary, strict=True):
            target_id = int(point_ids[int(corner_row)])
            if weight == 0.0 or target_id in self.edited_ids:
                continue
            for row in self.rows_by_id[target_id]:
                deltas[row] += shift * float(weight)
            targets.append(target_id)
        return targets


def _orphan_entry(
    pid: int,
    delta: NDArray[np.float64],
    *,
    has_anchors: bool,
    world: NDArray[np.float64] | None,
    at: NDArray[np.float64] | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": pid,
        "delta": delta.tolist(),
        "reason": "point and polygon gone" if has_anchors else "point gone",
    }
    if world is not None:
        entry["world"] = world.tolist()
    if at is not None:
        entry["at"] = at.tolist()
    return entry


def _checked_rows(raw: Any, name: str, count: int, width: int, dtype: Any) -> NDArray[Any]:
    arr = np.asarray(raw, dtype=dtype)
    expected = (count,) if width == 1 else (count, width)
    if arr.shape != expected:
        message = f"anchors[{name!r}] must have shape {expected}, got {arr.shape}"
        raise ValueError(message)
    return arr


def _parse_anchors(anchors: Mapping[str, Any] | None, count: int) -> _ParsedAnchors | None:
    if anchors is None:
        return None
    return _ParsedAnchors(
        face_ids=_checked_rows(anchors["face_ids"], "face_ids", count, 1, np.uint64),
        triangles=_checked_rows(anchors["triangles"], "triangles", count, 1, np.uint32),
        barycentric=_checked_rows(anchors["barycentric"], "barycentric", count, 3, np.float64),
        delta=_checked_rows(anchors["delta"], "delta", count, 3, np.float64) if "delta" in anchors else None,
        at=_checked_rows(anchors["at"], "at", count, 3, np.float64) if "at" in anchors else None,
    )


def _parse_offset_inputs(
    ids: Any, delta: Any, world: Any, frame: str
) -> tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64] | None]:
    if frame not in ("surface", "world"):
        message = f"unknown frame {frame!r}; expected 'surface' or 'world'"
        raise ValueError(message)
    ids_arr = np.asarray(ids, dtype=np.uint64).reshape(-1)
    raw_delta = np.asarray(delta, dtype=np.float64)
    delta_arr = np.broadcast_to(raw_delta.reshape(-1, 3), (len(ids_arr), 3)) if len(ids_arr) else np.empty((0, 3))
    if not np.isfinite(delta_arr).all():
        message = "deltas must be finite"
        raise ValueError(message)
    world_arr = None if world is None else np.asarray(world, dtype=np.float64).reshape(len(ids_arr), 3)
    if world_arr is not None and not np.isfinite(world_arr).all():
        message = "world deltas must be finite"
        raise ValueError(message)
    return ids_arr, delta_arr, world_arr


def _face_layout(geometry: Geometry) -> tuple[dict[int, int], NDArray[np.int64], NDArray[np.int64]]:
    if not _has_faces(geometry):
        empty = np.empty(0, dtype=np.int64)
        return {}, empty, empty
    tri_counts = geometry.face["size"].astype(np.int64) - 2
    face_ids = geometry.face["id"] if "id" in geometry.face else np.empty(0, dtype=np.uint64)
    return {int(fid): poly for poly, fid in enumerate(face_ids)}, np.cumsum(tri_counts) - tri_counts, tri_counts


@register(id="offset")
def offset(  # noqa: PLR0913
    geometry: Geometry,
    *,
    ids: Any,
    delta: Any,
    frame: str = "surface",
    anchors: Mapping[str, Any] | None = None,
    world: Any = None,
    transport: str = "vertex",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Move chosen points, named by stable ID, each by its own delta in meters.

    In the `surface` frame a delta is `[tangent, bitangent, normal]` of the point's neighbor-oriented surface
    frame, so the edit turns with the surface under it; in the `world` frame it is XYZ. When `anchors`
    (`{face_ids, triangles, barycentric, delta?, at?}`) are given, a lost point falls back to its polygon's
    triangle and is listed in `transported`. Unmatched edits stay out of the mesh and are reported in `orphans`
    and `missing` with a warning.
    See also: `surface.surface_offset`, `surface.surface_shell`, `garment.garment_shell`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 11, 12])
    >>> out, report = offset(g, ids=[10], delta=[0, 0, 0.5])
    >>> out.point["position"][0].tolist(), report["moved"]
    ([0.0, 0.0, 0.5], 1)
    """
    ids_arr, delta_arr, world_arr = _parse_offset_inputs(ids, delta, world, frame)
    positions = geometry.point["position"].astype(np.float64)
    triangles = _triangles(geometry)
    rows_by_id = packing.rows_by_id(geometry.point["id"])
    frames = geom_kernel.surface_frames(positions, triangles, geometry.point["id"]) if frame == "surface" else None
    zero_mask = geom_kernel.zero_normals(positions, triangles, geometry.point["id"]) if frame == "surface" else None
    parsed = _parse_anchors(anchors, len(ids_arr))
    face_map, poly_offset, tri_counts = _face_layout(geometry)
    fallback = _Fallback(
        geometry,
        triangles,
        positions,
        rows_by_id,
        {int(pid) for pid in ids_arr},
        face_map,
        poly_offset,
        tri_counts,
        frame,
    )

    deltas = np.zeros_like(positions)
    moved = 0
    zero_fallback = 0
    missing: list[int] = []
    transported: list[dict[str, Any]] = []
    orphans: list[dict[str, Any]] = []

    for i, pid_val in enumerate(ids_arr):
        pid = int(pid_val)
        rows = rows_by_id.get(pid)
        if rows is not None:
            zero_fallback += int(zero_mask is not None and bool(zero_mask[rows[0]]))
            shift = _direct_shift(delta_arr[i], frames, rows[0], None if world_arr is None else world_arr[i])
            for row in rows:
                deltas[row] += shift
            moved += 1
            continue

        targets = fallback.carry(i, parsed, delta_arr[i], deltas) if parsed is not None else None
        if targets is not None:
            transported.append({"id": pid, "to": targets})
        else:
            missing.append(pid)
            orphans.append(
                _orphan_entry(
                    pid,
                    delta_arr[i],
                    has_anchors=parsed is not None,
                    world=None if world_arr is None else world_arr[i],
                    at=None if parsed is None or parsed.at is None else parsed.at[i],
                )
            )

    warnings: list[str] = []
    if zero_fallback:
        warnings.append(f"{zero_fallback} point(s) had zero surface normal and fell back to world frame")
    if orphans:
        warnings.append(f"{len(orphans)} edited point(s) are orphans; see report['orphans']")
    report: dict[str, Any] = {"moved": moved, "missing": missing, "transported": transported, "orphans": orphans}
    if not deltas.any():
        return geometry, report | ({"warnings": warnings} if warnings else {})

    out, notes = _apply_deltas(geometry, deltas, transport)
    fold_report, fold_warnings = _check_folds(geometry, out, folds)
    warnings.extend(fold_warnings)
    report |= {"folds": fold_report} | notes | ({"warnings": warnings} if warnings else {})
    return out, report


def _area_normals(positions: NDArray[np.float64], tris: NDArray[np.uint32]) -> NDArray[np.float64]:
    face_n = np.cross(positions[tris[:, 1]] - positions[tris[:, 0]], positions[tris[:, 2]] - positions[tris[:, 0]])
    sums = np.zeros_like(positions)
    for col in range(3):
        np.add.at(sums, tris[:, col], face_n)
    return sums


def _edge_covariance(
    before: NDArray[np.float64],
    after: NDArray[np.float64],
    tris: NDArray[np.uint32],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    n = len(before)
    cov = np.zeros((n, 3, 3), dtype=np.float64)
    edge_scale = np.zeros(n, dtype=np.float64)
    touched = np.zeros(n, dtype=bool)
    for col_a, col_b in ((0, 1), (1, 2), (2, 0)):
        u = tris[:, col_a]
        v = tris[:, col_b]
        e_old = before[v] - before[u]
        e_new = after[v] - after[u]
        diff = np.any(e_new != e_old, axis=1)
        touched[u[diff]] = True
        touched[v[diff]] = True
        outer = e_new[:, :, None] * e_old[:, None, :]
        scale = np.linalg.norm(e_old, axis=1) * np.linalg.norm(e_new, axis=1)
        np.add.at(cov, u, outer)
        np.add.at(cov, v, outer)
        np.add.at(edge_scale, u, scale)
        np.add.at(edge_scale, v, scale)
    return cov, edge_scale, touched


def _polar_batch(cov: NDArray[np.float64]) -> NDArray[np.float64]:
    u_mat, _, vt = np.linalg.svd(cov)
    rot: NDArray[np.float64] = u_mat @ vt
    neg = np.linalg.det(rot) < 0.0
    if np.any(neg):
        u_fix = u_mat[neg].copy()
        u_fix[:, :, 2] *= -1.0
        rot[neg] = u_fix @ vt[neg]
    return rot


def _local_rotations(
    before: NDArray[np.float64],
    after: NDArray[np.float64],
    tris: NDArray[np.uint32],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Per-vertex proper SO(3) polar rotation from incident edges and area normals."""
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (len(before), 3, 3)).copy()
    if len(tris) == 0:
        return rot, np.zeros(len(before), dtype=bool)
    cov, edge_scale, touched = _edge_covariance(before, after, tris)
    old_n = _area_normals(before, tris)
    new_n = _area_normals(after, tris)
    old_len = np.linalg.norm(old_n, axis=1, keepdims=True)
    new_len = np.linalg.norm(new_n, axis=1, keepdims=True)
    idx = np.flatnonzero((old_len[:, 0] > 0.0) & (new_len[:, 0] > 0.0))
    if len(idx) > 0:
        unit_old = old_n[idx] / old_len[idx]
        unit_new = new_n[idx] / new_len[idx]
        weight = np.where(edge_scale[idx] > 0.0, edge_scale[idx], 1.0)
        cov[idx] += (unit_new[:, :, None] * unit_old[:, None, :]) * weight[:, None, None]
    active = np.flatnonzero(touched & np.any(cov != 0.0, axis=(1, 2)))
    if len(active) > 0:
        rot[active] = _polar_batch(cov[active])
    return rot, touched


def _rotate_masked(
    values: NDArray[Any],
    rot: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> NDArray[np.float32]:
    out: NDArray[np.float32] = values.copy()
    out[mask] = np.asarray(
        np.einsum("nij,nj->ni", rot, values[mask].astype(np.float64)),
        dtype=np.float32,
    )
    return out


def _transport_placed(
    geometry: Geometry,
    after: NDArray[np.float32],
    point_updates: dict[str, Any],
    corner_updates: dict[str, Any],
) -> None:
    normal_corners = [key for key in ("normal", "shading_normal") if key in geometry.corner]
    point_keys = [key for key in geometry.point if key == "outline_normal" or key.startswith(MORPH_PREFIX)]
    if not normal_corners and not point_keys:
        return
    rot, touched = _local_rotations(
        geometry.point["position"].astype(np.float64),
        after.astype(np.float64),
        _triangles(geometry),
    )
    if not np.any(touched):
        return
    if normal_corners:
        corner_pts = geometry.corner["point"]
        c_mask = touched[corner_pts]
        if np.any(c_mask):
            c_rot = rot[corner_pts[c_mask]]
            for key in normal_corners:
                corner_updates[key] = _rotate_masked(geometry.corner[key], c_rot, c_mask)
    if point_keys:
        p_rot = rot[touched]
        for key in point_keys:
            point_updates[key] = _rotate_masked(geometry.point[key], p_rot, touched)


@register(id="place")
def place(geometry: Geometry, result: Data, *, update_normals: bool = True) -> tuple[Geometry, dict[str, Any]]:
    """Put points where a result says: `result` holds the stable `id` and the `position` of each point it places.

    IDs the geometry no longer has are left out and listed in the report as `missing`. When `update_normals=True`,
    local SO(3) polar rotations carry `corner["normal"]`, `corner["shading_normal"]`, `point["outline_normal"]`
    and `point["morph/*"]` with the deformed pose while leaving `point["rest"]` untouched.
    """
    rows, found = _rows(geometry, result.arrays["id"])
    position = geometry.point["position"].copy()
    position[rows] = result.arrays["position"][found]
    point_updates: dict[str, Any] = {"position": position}
    corner_updates: dict[str, Any] = {}
    if update_normals and len(rows) > 0 and _has_faces(geometry):
        _transport_placed(geometry, position, point_updates, corner_updates)
    return geometry.replace(point=point_updates, corner=corner_updates), {
        "moved": len(rows),
        "missing": _missing(result.arrays["id"], found),
    }


def _polygon_edges(geometry: Geometry) -> NDArray[np.uint32]:
    if not _has_faces(geometry):
        return np.empty((0, _PAIR_COLS), dtype=np.uint32)
    return symmetry_kernel.polygon_edges(geometry.corner["point"], geometry.face["size"])


def _parse_fair_operator(mode: str, radius_m: float | None, relax: float | None) -> tuple[str, float, float]:
    if mode not in ("cotangent", "uniform"):
        message = f"unknown mode {mode!r}; expected 'cotangent' or 'uniform'"
        raise ValueError(message)
    if mode == "cotangent":
        if radius_m is None:
            message = "radius_m is required when mode='cotangent'"
            raise ValueError(message)
        if relax is not None:
            message = "relax is only valid when mode='uniform'; omit relax for mode='cotangent'"
            raise ValueError(message)
        if isinstance(radius_m, bool) or not np.isfinite(radius_m) or radius_m < 0.0:
            message = "radius_m must be finite and non-negative"
            raise ValueError(message)
        return mode, float(radius_m), 0.5
    if radius_m is not None:
        message = "radius_m is only valid when mode='cotangent'; omit radius_m for mode='uniform'"
        raise ValueError(message)
    relax_val = 0.5 if relax is None else relax
    if isinstance(relax_val, bool) or not np.isfinite(relax_val) or not (0.0 <= relax_val <= 1.0):
        message = "relax must be finite and in [0, 1]"
        raise ValueError(message)
    return mode, 0.0, float(relax_val)


def _parse_fair_params(
    preserve_volume: float,
    iterations: int,
    boundary: str,
    transport: str,
) -> tuple[float, int, bool]:
    if isinstance(preserve_volume, bool) or not np.isfinite(preserve_volume) or not (0.0 <= preserve_volume <= 1.0):
        message = "preserve_volume must be finite and in [0, 1]"
        raise ValueError(message)
    if isinstance(iterations, bool) or not isinstance(iterations, int | np.integer) or iterations < 0:
        message = "iterations must be a non-negative integer"
        raise ValueError(message)
    if boundary not in ("fixed", "free"):
        message = f"unknown boundary {boundary!r}; expected 'fixed' or 'free'"
        raise ValueError(message)
    if transport not in ("surface", "vertex"):
        message = f"unknown transport {transport!r}; expected 'surface' or 'vertex'"
        raise ValueError(message)
    return float(preserve_volume), int(iterations), boundary == "fixed"


def _check_unit_weights(values: NDArray[np.float64]) -> None:
    if not (np.isfinite(values).all() and (values >= 0.0).all() and (values <= 1.0).all()):
        message = "weights must be finite and in [0, 1]"
        raise ValueError(message)


def _scatter_id_weights(
    geometry: Geometry, ids_arr: NDArray[np.uint64], vals: NDArray[np.float64]
) -> tuple[NDArray[np.float32], list[int]]:
    dense = np.zeros(len(geometry.point["id"]), dtype=np.float32)
    rows_by_id = packing.rows_by_id(geometry.point["id"])
    missing: list[int] = []
    for pid_val, w_val in zip(ids_arr, vals, strict=True):
        pid = int(pid_val)
        rows = rows_by_id.get(pid)
        if rows is None:
            missing.append(pid)
            continue
        for row in rows:
            dense[row] = float(w_val)
    return dense, missing


def _resolve_fair_weights(
    geometry: Geometry,
    ids: Sequence[int] | None,
    weights: Mapping[str, Any] | ArrayLike | None,
) -> tuple[NDArray[np.float32], list[int]]:
    if ids is not None and weights is not None:
        message = "give ids or weights, not both"
        raise ValueError(message)
    count = len(geometry.point["id"])
    if ids is None and weights is None:
        return np.ones(count, dtype=np.float32), []
    if ids is not None:
        ids_arr = packing.parse_uint64_ids(ids, name="ids")
        return _scatter_id_weights(geometry, ids_arr, np.ones(len(ids_arr), dtype=np.float64))
    if isinstance(weights, Mapping):
        if "ids" not in weights or "weights" not in weights:
            message = "weights mapping must contain 'ids' and 'weights'"
            raise ValueError(message)
        ids_arr = packing.parse_uint64_ids(weights["ids"], name="weights['ids']")
        vals = np.asarray(weights["weights"], dtype=np.float64).reshape(-1)
        if len(ids_arr) != len(vals):
            message = f"weights['ids'] length ({len(ids_arr)}) does not match weights['weights'] ({len(vals)})"
            raise ValueError(message)
        _check_unit_weights(vals)
        return _scatter_id_weights(geometry, ids_arr, vals)
    arr = np.asarray(weights, dtype=np.float64)
    if arr.shape != (count,):
        message = f"weights must have shape ({count},), got {arr.shape}"
        raise ValueError(message)
    _check_unit_weights(arr)
    return arr.astype(np.float32), []


@register(id="fair")
def fair(  # noqa: PLR0913
    geometry: Geometry,
    *,
    radius_m: float | None = None,
    mode: str = "cotangent",
    relax: float | None = None,
    ids: Sequence[int] | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    preserve_volume: float = 0.6,
    iterations: int = 1,
    boundary: str = "fixed",
    transport: str = "surface",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Smooth surface noise via implicit cotangent fairing or uniform 1-ring relaxation.

    In `mode="cotangent"` (default), `radius_m` sets the implicit smoothing length scale in meters. In
    `mode="uniform"`, each iteration applies a simultaneous Jacobi step of factor `relax` (default `0.5`, in
    `[0, 1]`) toward the average of original polygon 1-ring neighbors (without triangulation diagonals).
    Passing `radius_m` with `mode="uniform"` or `relax` with `mode="cotangent"` raises `ValueError`. When
    `preserve_volume > 0`, a second pass restores low-frequency volume in both modes. In `mode="uniform"`,
    `solver_iters` records the explicit iteration count and `solver_residual` is `0.0`.

    Give at most one of `ids` (stable point IDs weighted at 1) or `weights` (`{ids, weights}` as returned by
    `soft_select`, or a dense 1D array of length N in `[0, 1]`); omit both to fair the whole geometry. Welds UV
    seams before solving so split seams never tear, preserves `morph/*`, `corner["normal"]`, and soft-body
    `point["rest"]`, and reports moved/active counts, volume delta, solver stats, missing IDs, and folds.
    See also: `surface.subd_fair`, `sculpt.sculpt`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 0.2]],
    ...     [[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]],
    ...     3,
    ...     point_ids=[10, 11, 12, 13, 14],
    ... )
    >>> out, report = fair(g, radius_m=0.5, ids=[14], preserve_volume=0.0)
    >>> bool(0.0 <= out.point["position"][4, 2] < 0.2), report["moved"]
    (True, 1)
    """
    fair_mode, radius, relax_f = _parse_fair_operator(mode, radius_m, relax)
    preserve, iters, fix_boundary = _parse_fair_params(preserve_volume, iterations, boundary, transport)
    dense_w, missing = _resolve_fair_weights(geometry, ids, weights)
    warnings: list[str] = []
    if missing:
        warnings.append(f"{len(missing)} selected point(s) no longer exist; see report['missing']")

    edges = _polygon_edges(geometry) if fair_mode == "uniform" else None
    deltas_f32, stats = native.fair(
        geometry.point["position"],
        _triangles(geometry),
        dense_w,
        radius_m=radius,
        mode=fair_mode,
        relax=relax_f,
        edges=edges,
        preserve_volume=preserve,
        iterations=iters,
        fix_boundary=fix_boundary,
    )
    report: dict[str, Any] = {**stats, "missing": missing}
    active_param = radius if fair_mode == "cotangent" else relax_f
    if stats["active"] == 0 and active_param > 0.0 and iters > 0:
        warnings.append("fair selected no free vertices")
    if stats["moved"] == 0 or not deltas_f32.any():
        return geometry, report | ({"warnings": warnings} if warnings else {})

    out, notes = _apply_deltas(geometry, deltas_f32.astype(np.float64), transport)
    fold_report, fold_warnings = _check_folds(geometry, out, folds)
    warnings.extend(fold_warnings)
    report |= {"folds": fold_report} | notes | ({"warnings": warnings} if warnings else {})
    return out, report


def _lookup_point_rows(geometry: Geometry, wanted: NDArray[np.uint64], label: str) -> NDArray[np.intp]:
    if len(wanted) == 0:
        return np.empty(0, dtype=np.intp)
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(point_ids) == 0:
        missing = [int(pid) for pid in wanted[:_MISSING_PREVIEW]]
        message = f"unknown {label} point ID(s): {missing}"
        raise ValueError(message)
    order = np.argsort(point_ids)
    pos = np.searchsorted(point_ids, wanted, sorter=order).clip(max=len(order) - 1)
    rows = order[pos]
    matched = point_ids[rows] == wanted
    if not bool(matched.all()):
        missing = [int(pid) for pid in wanted[~matched][:_MISSING_PREVIEW]]
        message = f"unknown {label} point ID(s): {missing}"
        raise ValueError(message)
    return np.asarray(rows, dtype=np.intp)


def _checked_real_scalar(item: Any, name: str) -> float:
    if isinstance(item, bool | np.bool_) or not isinstance(item, int | float | np.integer | np.floating):
        message = f"{name} must be a 1D sequence of real numbers in [0, 1]"
        raise TypeError(message)
    return float(item)


def _weights_from_ndarray(raw: NDArray[Any], name: str, expected_len: int) -> NDArray[np.float64]:
    if raw.ndim != 1:
        message = f"{name} must be 1D with shape ({expected_len},), got {raw.shape}"
        raise ValueError(message)
    if raw.dtype == np.dtype(bool):
        message = f"{name} must be numeric, not bool"
        raise TypeError(message)
    if raw.dtype == np.dtype(object):
        return np.array([_checked_real_scalar(item, name) for item in raw.tolist()], dtype=np.float64)
    if np.issubdtype(raw.dtype, np.number) and not np.issubdtype(raw.dtype, np.complexfloating):
        return np.asarray(raw, dtype=np.float64)
    message = f"{name} must be a 1D sequence of real numbers in [0, 1]"
    raise TypeError(message)


def _parse_unit_weights_1d(raw: Any, name: str, expected_len: int) -> NDArray[np.float64]:
    if isinstance(raw, str | bytes | bytearray):
        message = f"{name} must be a 1D sequence of real numbers in [0, 1]"
        raise TypeError(message)
    if isinstance(raw, np.ndarray):
        arr = _weights_from_ndarray(raw, name, expected_len)
    elif isinstance(raw, Sequence):
        arr = np.array([_checked_real_scalar(item, name) for item in raw], dtype=np.float64)
    else:
        message = f"{name} must be a 1D sequence of real numbers in [0, 1]"
        raise TypeError(message)
    if arr.shape != (expected_len,):
        message = f"{name} must have shape ({expected_len},), got {arr.shape}"
        raise ValueError(message)
    _check_unit_weights(arr)
    return arr


def _region_point_weights(geometry: Geometry, region: str) -> NDArray[np.float64]:
    if not isinstance(region, str):
        message = f"region must be a str, got {type(region).__name__}"
        raise TypeError(message)
    key = f"region/{region}"
    if key not in geometry.face:
        known = sorted(name.removeprefix("region/") for name in geometry.face if name.startswith("region/"))
        message = f"no region {region!r} in geometry; available: {known}"
        raise ValueError(message)
    dense = np.zeros(len(geometry.point["id"]), dtype=np.float64)
    if _has_faces(geometry):
        face_mask = np.asarray(geometry.face[key], dtype=bool)
        corner_mask = np.repeat(face_mask, geometry.face["size"])
        dense[geometry.corner["point"][corner_mask]] = 1.0
    return dense


def _require_unique_ids(ids_arr: NDArray[np.uint64], name: str) -> None:
    if len(np.unique(ids_arr)) != len(ids_arr):
        message = f"{name} contains duplicate point IDs"
        raise ValueError(message)


def _resolve_symmetrize_weights(
    geometry: Geometry,
    ids: Sequence[int] | None,
    region: str | None,
    weights: Mapping[str, Any] | ArrayLike | None,
) -> NDArray[np.float64]:
    if sum(item is not None for item in (ids, region, weights)) > 1:
        message = "give at most one of ids, region, or weights"
        raise ValueError(message)
    count = len(geometry.point["id"])
    if ids is None and region is None and weights is None:
        return np.ones(count, dtype=np.float64)
    if ids is not None:
        ids_arr = packing.parse_uint64_ids(ids, name="ids")
        _require_unique_ids(ids_arr, "ids")
        rows = _lookup_point_rows(geometry, ids_arr, "ids")
        dense = np.zeros(count, dtype=np.float64)
        dense[rows] = 1.0
        return dense
    if region is not None:
        return _region_point_weights(geometry, region)
    if isinstance(weights, Mapping):
        if "ids" not in weights or "weights" not in weights:
            message = "weights mapping must contain 'ids' and 'weights'"
            raise ValueError(message)
        ids_arr = packing.parse_uint64_ids(weights["ids"], name="weights['ids']")
        _require_unique_ids(ids_arr, "weights['ids']")
        vals = _parse_unit_weights_1d(weights["weights"], "weights['weights']", len(ids_arr))
        rows = _lookup_point_rows(geometry, ids_arr, "weights['ids']")
        dense = np.zeros(count, dtype=np.float64)
        dense[rows] = vals
        return dense
    return _parse_unit_weights_1d(weights, "weights", count)


def _parse_pair_ndarray(raw: NDArray[Any]) -> NDArray[np.uint64]:
    if raw.ndim != _PAIR_NDIM or raw.shape[1] != _PAIR_COLS:
        message = f"pairs must have shape (K, 2), got {raw.shape}"
        raise ValueError(message)
    is_int_or_obj = np.issubdtype(raw.dtype, np.integer) or raw.dtype == np.dtype(object)
    if raw.dtype == np.dtype(bool) or not is_int_or_obj:
        message = "pairs must contain non-negative integer IDs"
        raise TypeError(message)
    return packing.parse_uint64_ids(raw.reshape(-1), name="pairs").reshape(-1, _PAIR_COLS)


def _extract_pair_row(item: Any) -> Sequence[Any]:
    if isinstance(item, np.ndarray):
        if item.shape != (_PAIR_COLS,):
            message = "each entry in pairs must be a 2-element sequence of (positive_id, negative_id)"
            raise ValueError(message)
        is_int_or_obj = np.issubdtype(item.dtype, np.integer) or item.dtype == np.dtype(object)
        if item.dtype == np.dtype(bool) or not is_int_or_obj:
            message = "pairs must contain non-negative integer IDs"
            raise TypeError(message)
        return list(item.tolist())
    if isinstance(item, str | bytes | bytearray) or not isinstance(item, Sequence) or len(item) != _PAIR_COLS:
        message = "each entry in pairs must be a 2-element sequence of (positive_id, negative_id)"
        raise ValueError(message)
    return item


def _parse_pair_ids(raw: Any) -> NDArray[np.uint64]:
    if isinstance(raw, np.ndarray):
        return _parse_pair_ndarray(raw)
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence):
        message = "pairs must be a symmetry map dict or a sequence of (positive_id, negative_id) pairs"
        raise TypeError(message)
    if len(raw) == 0:
        return np.empty((0, _PAIR_COLS), dtype=np.uint64)
    flat: list[Any] = []
    for item in raw:
        flat.extend(_extract_pair_row(item))
    return packing.parse_uint64_ids(flat, name="pairs").reshape(-1, _PAIR_COLS)


def _check_pairs_plane(pairs: Mapping[str, Any], axis: str, center_val: float) -> None:
    if "axis" in pairs and pairs["axis"] != axis:
        message = f"pairs axis {pairs['axis']!r} does not match axis {axis!r}"
        raise ValueError(message)
    if "center" in pairs:
        pair_center = symmetry_kernel.validate_finite_float(pairs["center"], "pairs['center']")
        if not math.isclose(pair_center, center_val, rel_tol=0.0, abs_tol=_CENTER_MATCH_TOL):
            message = f"pairs center {pair_center!r} does not match center {center_val!r}"
            raise ValueError(message)


def _extract_pair_and_mid_ids(
    pairs: Mapping[str, Any] | ArrayLike,
    axis: str,
    center_val: float,
) -> tuple[NDArray[np.uint64], NDArray[np.uint64] | None]:
    if isinstance(pairs, Mapping):
        if "pairs" not in pairs:
            message = "pairs mapping must contain 'pairs'"
            raise ValueError(message)
        _check_pairs_plane(pairs, axis, center_val)
        pair_ids = _parse_pair_ids(pairs["pairs"])
        raw_mid = pairs.get("midline")
        mid_ids = None if raw_mid is None else packing.parse_uint64_ids(raw_mid, name="pairs['midline']")
        return pair_ids, mid_ids
    return _parse_pair_ids(pairs), None


def _resolve_symmetry_rows(
    geometry: Geometry,
    pairs: Mapping[str, Any] | ArrayLike | None,
    plane: tuple[str, int, float, float],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    axis, col, center_val, tol_val = plane
    if pairs is None:
        sym = symmetry_kernel.bilateral_map(
            geometry.point["position"],
            geometry.point["id"],
            axis=axis,
            center=center_val,
            tolerance_m=tol_val,
            edges=_polygon_edges(geometry) if _has_faces(geometry) else None,
        )
        pair_rows = _lookup_point_rows(geometry, sym["pairs"].reshape(-1), "pairs").reshape(-1, _PAIR_COLS)
        mid_rows = _lookup_point_rows(geometry, sym["midline"], "midline")
        return pair_rows, mid_rows

    pair_ids, mid_ids = _extract_pair_and_mid_ids(pairs, axis, center_val)
    flat_pairs = pair_ids.reshape(-1)
    if len(np.unique(flat_pairs)) != len(flat_pairs):
        message = "pairs contains duplicate or self-paired point IDs"
        raise ValueError(message)
    pair_rows = _lookup_point_rows(geometry, flat_pairs, "pairs").reshape(-1, _PAIR_COLS)
    paired_mask = np.zeros(len(geometry.point["id"]), dtype=bool)
    paired_mask[pair_rows.reshape(-1)] = True
    if mid_ids is not None:
        _require_unique_ids(mid_ids, "pairs['midline']")
        mid_rows = _lookup_point_rows(geometry, mid_ids, "pairs['midline']")
        if bool(paired_mask[mid_rows].any()):
            message = "pairs and midline point IDs must be disjoint"
            raise ValueError(message)
        return pair_rows, mid_rows
    remaining = np.flatnonzero(~paired_mask)
    pos = np.asarray(geometry.point["position"], dtype=np.float64)
    return pair_rows, np.asarray(remaining[np.abs(pos[remaining, col] - center_val) <= tol_val], dtype=np.intp)


def _symmetrize_attributes(
    geometry: Geometry,
    spec: symmetry_kernel.SymmetrySpec,
    *,
    update_rest: bool,
) -> tuple[Geometry, NDArray[np.float32]]:
    old_pos = geometry.point["position"]
    new_pos = symmetry_kernel.symmetrize_points(old_pos, spec)
    point_updates: dict[str, Any] = {"position": new_pos}
    if update_rest and "rest" in geometry.point:
        point_updates["rest"] = symmetry_kernel.symmetrize_points(geometry.point["rest"], spec)
    for key, arr in geometry.point.items():
        if key.startswith(MORPH_PREFIX):
            point_updates[key] = symmetry_kernel.symmetrize_vectors(arr, spec, unit=False)
        elif key in ("normal", "outline_normal"):
            point_updates[key] = symmetry_kernel.symmetrize_vectors(arr, spec, unit=True)

    corner_updates: dict[str, Any] = {}
    if "point" in geometry.corner:
        face_sizes = geometry.face.get("size", ())
        for key in ("normal", "shading_normal"):
            if key in geometry.corner:
                corner_updates[key] = symmetry_kernel.symmetrize_corner_normals(
                    geometry.corner[key], geometry.corner["point"], face_sizes, old_pos, spec
                )
    return geometry.replace(point=point_updates, corner=corner_updates), new_pos


@register(id="symmetrize")
def symmetrize(  # noqa: PLR0913
    geometry: Geometry,
    *,
    axis: str = "x",
    center: float = 0.0,
    source: str = "average",
    blend: float = 1.0,
    tolerance_m: float = 1e-4,
    pairs: Mapping[str, Any] | ArrayLike | None = None,
    ids: Sequence[int] | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    update_rest: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Symmetrize vertex positions, normals, `morph/*` deltas, and optional `rest` across `coord[axis] == center`.

    `source` chooses `'average'` (blend both sides toward their mirrored midpoint), `'positive'` (copy `+axis` onto
    `-axis`), or `'negative'` (copy `-axis` onto `+axis`); midline points snap toward `center` along `axis`.
    Pass `pairs` from `mesh.symmetry_map` (dict with `pairs` and optional `midline`) or an explicit `(K, 2)`
    array/sequence of `(positive_id, negative_id)` IDs to symmetrize an already-asymmetric geometry by stable ID.
    Mask with at most one of `ids`, `region`, or `weights` (dense 1D array in `[0, 1]` or `{ids, weights}`):
    vertices with weight `0` stay bit-for-bit identical across `position`, normals, `morph/*`, and `rest`.
    See also: `mesh.symmetry_map`, `mesh.mirror`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.25]],
    ...     [0, 1, 2],
    ...     point_ids=[10, 20, 30],
    ... )
    >>> out, report = symmetrize(g, source="positive", pairs=[[30, 10]])
    >>> out.point["position"][0].tolist(), report["moved"], report["residual_error_m"]
    ([-1.0, 0.0, 0.25], 1, 0.0)
    """
    col = symmetry_kernel.validate_axis(axis)
    center_val = symmetry_kernel.validate_finite_float(center, "center")
    tol_val = symmetry_kernel.validate_finite_float(tolerance_m, "tolerance_m", positive=True)
    src_val = symmetry_kernel.validate_source(source)
    blend_val = symmetry_kernel.validate_blend(blend)
    if not isinstance(update_rest, bool | np.bool_):
        message = f"update_rest must be a bool, got {type(update_rest).__name__}"
        raise TypeError(message)

    dense_w = _resolve_symmetrize_weights(geometry, ids, region, weights)
    pair_rows, midline_rows = _resolve_symmetry_rows(geometry, pairs, (axis, col, center_val, tol_val))
    n_pts = len(geometry.point["id"])
    unmatched_count = n_pts - _PAIR_COLS * len(pair_rows) - len(midline_rows)
    eff_weights = blend_val * dense_w
    old_pos = geometry.point["position"]
    has_targets = len(pair_rows) > 0 or len(midline_rows) > 0

    if n_pts == 0 or blend_val == 0.0 or not has_targets or not bool((eff_weights > 0.0).any()):
        residual = symmetry_kernel.symmetry_residual(old_pos, pair_rows, midline_rows, col=col, center=center_val)
        return geometry, {
            "paired": len(pair_rows),
            "midline": len(midline_rows),
            "unmatched": unmatched_count,
            "moved": 0,
            "max_delta_m": 0.0,
            "residual_error_m": residual,
        }

    spec = symmetry_kernel.SymmetrySpec(pair_rows, midline_rows, eff_weights, col, center_val, src_val)
    out, new_pos = _symmetrize_attributes(geometry, spec, update_rest=bool(update_rest))
    deltas = np.linalg.norm(new_pos.astype(np.float64) - old_pos.astype(np.float64), axis=1)
    moved = int(np.any(new_pos != old_pos, axis=1).sum())
    residual = symmetry_kernel.symmetry_residual(new_pos, pair_rows, midline_rows, col=col, center=center_val)
    return out, {
        "paired": len(pair_rows),
        "midline": len(midline_rows),
        "unmatched": unmatched_count,
        "moved": moved,
        "max_delta_m": float(deltas.max()),
        "residual_error_m": residual,
    }
