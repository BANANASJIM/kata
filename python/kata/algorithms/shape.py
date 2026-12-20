"""Changing where points are."""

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

SAME_FRAME = 1e-9
MORPH_PREFIX = "morph/"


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
    return [int(point) for point in np.asarray(ids)[~found]]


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
def transform(geometry: Geometry, *, matrix: Any) -> Geometry:
    """Move every point by a 4 by 4 matrix (row-major, applied to column vectors).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> transform(g, matrix=[[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 5], [0, 0, 0, 1]]).point["position"][1].tolist()
    [2.0, 0.0, 5.0]
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    position = geometry.point["position"] @ matrix[:3, :3].T + matrix[:3, 3]
    return geometry.replace(point={"position": position})


@query(id="capture_offset")
def capture_offset(before: Geometry, after: Geometry) -> dict[str, Any]:
    """Record point displacements from `before` to `after` in surface frames, with polygon fallback anchors.

    >>> from kata.core.value import Geometry
    >>> base = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 11, 12])
    >>> hand = base.replace(point={"position": [[0, 0, 0.5], [1, 0, 0], [0, 1, 0]]})
    >>> capture_offset(base, hand)["ids"].tolist()
    [10]
    """
    before_rows = packing.rows_by_id(before.point["id"])
    after_rows = packing.rows_by_id(after.point["id"])
    common = sorted(before_rows.keys() & after_rows.keys())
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
    for pid in common:
        b_row = before_rows[pid][0]
        shift = after_pos[after_rows[pid][0]] - before_pos[b_row]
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


@register(id="place")
def place(geometry: Geometry, result: Data) -> tuple[Geometry, dict[str, Any]]:
    """Put points where a result says: `result` holds the stable `id` and the `position` of each point it places.

    IDs the geometry no longer has are left out and listed in the report as `missing`.
    """
    rows, found = _rows(geometry, result.arrays["id"])
    position = geometry.point["position"].copy()
    position[rows] = result.arrays["position"][found]
    return geometry.replace(point={"position": position}), {
        "moved": len(rows),
        "missing": _missing(result.arrays["id"], found),
    }


def _parse_fair_params(
    radius_m: float,
    preserve_volume: float,
    iterations: int,
    boundary: str,
    transport: str,
) -> tuple[float, float, int, bool]:
    if isinstance(radius_m, bool) or not np.isfinite(radius_m) or radius_m < 0.0:
        message = "radius_m must be finite and non-negative"
        raise ValueError(message)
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
    return float(radius_m), float(preserve_volume), int(iterations), boundary == "fixed"


def _check_unit_weights(values: NDArray[np.float64]) -> None:
    if not (np.isfinite(values).all() and (values >= 0.0).all() and (values <= 1.0).all()):
        message = "weights must be finite and in [0, 1]"
        raise ValueError(message)


def _parse_uint64_ids(raw: Any, name: str) -> NDArray[np.uint64]:
    arr = np.asarray(raw).reshape(-1)
    if len(arr) == 0:
        return np.empty(0, dtype=np.uint64)
    if arr.dtype.kind not in ("i", "u") or bool((arr < 0).any()):
        message = f"{name} must be non-negative integers"
        raise ValueError(message)
    return arr.astype(np.uint64)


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
        ids_arr = _parse_uint64_ids(ids, "ids")
        return _scatter_id_weights(geometry, ids_arr, np.ones(len(ids_arr), dtype=np.float64))
    if isinstance(weights, Mapping):
        if "ids" not in weights or "weights" not in weights:
            message = "weights mapping must contain 'ids' and 'weights'"
            raise ValueError(message)
        ids_arr = _parse_uint64_ids(weights["ids"], "weights['ids']")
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
    radius_m: float,
    ids: Sequence[int] | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    preserve_volume: float = 0.6,
    iterations: int = 1,
    boundary: str = "fixed",
    transport: str = "surface",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Smooth high-frequency surface noise over a weighted region while preserving local volume.

    Give at most one of `ids` (stable point IDs weighted at 1) or `weights` (`{ids, weights}` as returned by
    `soft_select`, or a dense 1D array of length N in `[0, 1]`); omit both to fair the whole geometry. Welds UV
    seams before solving so split seams never tear, preserves `morph/*`, `corner["normal"]`, and soft-body
    `point["rest"]`, and reports moved/active counts, volume delta, solver stats, missing IDs, and folds.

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
    radius, preserve, iters, fix_boundary = _parse_fair_params(
        radius_m, preserve_volume, iterations, boundary, transport
    )
    dense_w, missing = _resolve_fair_weights(geometry, ids, weights)
    warnings: list[str] = []
    if missing:
        warnings.append(f"{len(missing)} selected point(s) no longer exist; see report['missing']")

    deltas_f32, stats = native.fair(
        geometry.point["position"],
        _triangles(geometry),
        dense_w,
        radius_m=radius,
        preserve_volume=preserve,
        iterations=iters,
        fix_boundary=fix_boundary,
    )
    report: dict[str, Any] = {**stats, "missing": missing}
    if stats["active"] == 0 and radius > 0.0 and iters > 0:
        warnings.append("fair selected no free vertices")
    if stats["moved"] == 0 or not deltas_f32.any():
        return geometry, report | ({"warnings": warnings} if warnings else {})

    out, notes = _apply_deltas(geometry, deltas_f32.astype(np.float64), transport)
    fold_report, fold_warnings = _check_folds(geometry, out, folds)
    warnings.extend(fold_warnings)
    report |= {"folds": fold_report} | notes | ({"warnings": warnings} if warnings else {})
    return out, report
