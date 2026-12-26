"""Changing where points are."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry
from kata.kernels import geometry as geom_kernel
from kata.kernels import native
from kata.kernels import symmetry as symmetry_kernel

SAME_FRAME = 1e-9
MORPH_PREFIX = "morph/"
_PAIR_COLS = 2
_PAIR_NDIM = 2
_CENTER_MATCH_TOL = 1e-9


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


_POINT_VECTOR_KEYS = ("normal", "outline_normal", "curve_normal", "tangent")
_CORNER_VECTOR_KEYS = ("normal", "shading_normal", "tangent")


def _apply_deltas(geometry: Geometry, deltas: NDArray[np.float64], transport: str) -> tuple[Geometry, dict[str, Any]]:
    if not np.isfinite(deltas).all():
        message = "deltas must be finite"
        raise ValueError(message)
    has_extra = (
        "rest" in geometry.point
        or any(key in geometry.corner for key in _CORNER_VECTOR_KEYS)
        or any(key in geometry.point for key in _POINT_VECTOR_KEYS)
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
        if "tangent" in geometry.point or packing.HINGE in geometry.point:
            rot, touched = _local_rotations(
                geometry.point["position"].astype(np.float64),
                out.point["position"].astype(np.float64),
                _triangles(geometry),
            )
            source = {key: geometry.point[key] for key in ("tangent", packing.HINGE) if key in geometry.point}
            turned: dict[str, Any] = {}
            if np.any(touched):
                _apply_local_rotations(
                    source, turned, [key for key in source if key != "tangent"], rot[touched], touched
                )
            out = out.replace(point=source | turned)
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
        new_pos = position.astype(np.float32)
        changes: dict[str, Any] = {"position": new_pos}
        corner_changes: dict[str, Any] = {}
        if "rest" in out.point:
            rest = out.point["rest"].astype(np.float64)
            rest[isolated] += deltas[isolated]
            changes["rest"] = rest.astype(np.float32)
        if not _has_faces(geometry) and _has_edges(geometry):
            _transport_placed(geometry, new_pos, changes, corner_changes)
        out = out.replace(point=changes, corner=corner_changes)
    return out, notes


_MAT4_SHAPE = (4, 4)
_TANGENT_VEC3 = 3
_TANGENT_VEC4 = 4


def _contains_bool(value: Any) -> bool:
    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == np.dtype(bool) or (
            value.dtype == np.dtype(object) and any(_contains_bool(v) for v in value.ravel())
        )
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(_contains_bool(v) for v in value)
    return False


def _parse_transform_matrix(matrix: Any) -> NDArray[np.float64]:
    if isinstance(matrix, str | bytes | bytearray) or _contains_bool(matrix):
        message = "matrix must be numeric, not bool"
        raise TypeError(message)
    raw = np.asarray(matrix)
    mat = np.asarray(raw, dtype=np.float64)
    if mat.shape != _MAT4_SHAPE:
        message = f"matrix must have shape (4, 4), got {mat.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(mat).all()):
        message = "matrix must be finite"
        raise ValueError(message)
    return mat


def _transform_tangents(raw: NDArray[Any], linear: NDArray[np.float64], *, det_neg: bool) -> NDArray[np.float32]:
    arr = np.asarray(raw, dtype=np.float64)
    xyz = arr[:, :_TANGENT_VEC3] @ linear.T
    lengths = np.linalg.norm(xyz, axis=1, keepdims=True)
    unit_xyz = np.divide(xyz, lengths, out=np.zeros_like(xyz), where=lengths > 0.0)
    if arr.ndim == _PAIR_NDIM and arr.shape[1] == _TANGENT_VEC4:
        sign = -arr[:, 3:4] if det_neg else arr[:, 3:4]
        return np.concatenate([unit_xyz, sign], axis=1).astype(np.float32)
    return unit_xyz.astype(np.float32)


_TWIST_PSEUDOSCALARS = ("curve_twist",)
_ROTATION_EPS = 1e-12
_PARALLEL_AXIS_CUTOFF = 0.9


def _transform_normals(
    geometry: Geometry, linear: NDArray[np.float64], point_updates: dict[str, Any]
) -> dict[str, Any]:
    corner_updates: dict[str, Any] = {}
    normal_targets = (
        (geometry.corner, corner_updates, "normal"),
        (geometry.corner, corner_updates, "shading_normal"),
        (geometry.point, point_updates, "normal"),
        (geometry.point, point_updates, "outline_normal"),
        (geometry.point, point_updates, "curve_normal"),
    )
    if any(key in columns for columns, _, key in normal_targets):
        normal_matrix = np.linalg.inv(linear).T
        for columns, updates, key in normal_targets:
            if key in columns:
                rows = columns[key].astype(np.float64) @ normal_matrix.T
                lengths = np.linalg.norm(rows, axis=1, keepdims=True)
                updates[key] = np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 0).astype(np.float32)
    return corner_updates


@register(id="transform", parallel=True)
def transform(geometry: Geometry, *, matrix: Any, update_rest: bool = False) -> Geometry:
    """Move every point by a 4 by 4 matrix (row-major, applied to column vectors).

    Transforms `point["morph/*"]`, `point["hinge"]`, `corner["tangent"]`, and `point["tangent"]` (flipping handedness
    `w` on reflections) by the linear part and renormalizes `point["normal"]`, `corner["normal"]`,
    `corner["shading_normal"]`, `point["outline_normal"]`, and `point["curve_normal"]` by the inverse transpose.
    Negates axial twist pseudoscalars on reflections. Set `update_rest=True` to also transform `point["rest"]`
    (default False preserves pose semantics).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> transform(g, matrix=[[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 5], [0, 0, 0, 1]]).point["position"][1].tolist()
    [2.0, 0.0, 5.0]
    """
    mat = _parse_transform_matrix(matrix)
    linear = mat[:3, :3]
    offset = mat[:3, 3]
    det_neg = float(np.linalg.det(linear)) < 0.0
    point_updates: dict[str, Any] = {
        "position": (geometry.point["position"].astype(np.float64) @ linear.T + offset).astype(np.float32)
    }
    if update_rest and "rest" in geometry.point:
        point_updates["rest"] = (geometry.point["rest"].astype(np.float64) @ linear.T + offset).astype(np.float32)
    for key, delta in geometry.point.items():
        if packing.is_step(key):
            point_updates[key] = (delta.astype(np.float64) @ linear.T).astype(np.float32)
    corner_updates = _transform_normals(geometry, linear, point_updates)
    for columns, updates in ((geometry.corner, corner_updates), (geometry.point, point_updates)):
        if "tangent" in columns:
            updates["tangent"] = _transform_tangents(columns["tangent"], linear, det_neg=det_neg)
    whole_updates: dict[str, Any] = {}
    if det_neg:
        for twist_key in _TWIST_PSEUDOSCALARS:
            if twist_key in geometry.point:
                point_updates[twist_key] = -geometry.point[twist_key]
        corner_updates, whole_updates = packing.flip_winding(geometry, corner_updates)
    return geometry.replace(point=point_updates, corner=corner_updates, whole=whole_updates)


_MATCH_MODES = frozenset({"auto", "id", "topology"})


_MISSING_PREVIEW = 8


def _some(ids: NDArray[np.uint64]) -> str:
    more = f" and {len(ids) - _MISSING_PREVIEW} more" if len(ids) > _MISSING_PREVIEW else ""
    return f"{ids[:_MISSING_PREVIEW].tolist()}{more}"


@register(id="morph")
def morph(geometry: Geometry, **shapes: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Keep other shapes of a geometry as its morphs: visemes, a blink, a clenched fist, any blendshape.

    Each keyword is the name of a morph and gives the whole shape at weight 1. Make that shape with any tool from the
    same geometry, in a slot of its own: a pull, a transform, a sculpt, another loft of the same sections. The morph is
    how far each point goes, paired by stable ID. Names have dots, so they go in with `**`:

        c = c.apply(surface.subd_fit, "shape/aa", id="aa", cage=At("face/cage", "lips"), settings=open_mouth)
        c = c.apply(shape.morph, "face/cage", geometry=At("face/cage", "lips"), **{"mouth.aa": At("shape/aa", "aa")})
        kata.render(c, camera, look={"morphs": {"mouth.aa": 1.0}})

    Give morphs to a cage before `subd_evaluate`, which carries them to the smooth surface. Parts that move together,
    as skin, teeth and tongue, take the same name. Other morphs stay, one of the same name is replaced. The report has
    `moved` with the number of points and `max_m` for each name.
    A step that gives the geometry another shape, as a pull into another face does, leaves its morphs as they are: fit
    them to it with `deform.transfer_morphs`. A corrective is not one of these: it is what a posed shape lacks after
    skinning, and the whole posed shape kept here would bend twice once the bones move. `skin.skin_correctives` makes it
    from the shape in its pose.
    See also: `expression_mix`, to combine them into expressions, `skin.pose_skin`, to apply them for good.

    >>> from kata.core.value import Geometry
    >>> rest = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> lifted = rest.replace(point={"position": [[0, 0, 0], [1, 0, 0], [0, 1, 0.5]]})
    >>> g, report = morph(rest, **{"brow.up": lifted})
    >>> g.point["morph/brow.up"].tolist()[2], report["moved"]
    ([0.0, 0.0, 0.5], {'brow.up': {'points': 1, 'max_m': 0.5}})
    """
    if not shapes:
        message = 'give the shapes to keep, as morph(geometry, **{"mouth.aa": shape})'
        raise ValueError(message)
    ids, start = geometry.point["id"], geometry.point["position"].astype(np.float64)
    columns, moved, warnings = {}, {}, []
    for name, shape in shapes.items():
        selection.check_name(name, "morph", MORPH_PREFIX)
        rows, found = selection.match_ids(shape.point["id"], ids)
        if not found.all():
            message = (
                f"{name!r} is not a shape of this geometry: it lacks {int((~found).sum())} of its {len(ids)} points, "
                f"with IDs {_some(ids[~found])}; make both from one cage, with no edit of its points or edges between"
            )
            raise ValueError(message)
        if len(extra := np.setdiff1d(shape.point["id"], ids)):
            warnings.append(f"{name}: the shape has {len(extra)} points that the geometry has not, {_some(extra)}")
        delta = shape.point["position"].astype(np.float64)[rows] - start
        length = np.linalg.norm(delta, axis=1)
        columns[MORPH_PREFIX + name] = delta.astype(np.float32)
        moved[name] = {"points": int((length > 0).sum()), "max_m": float(length.max(initial=0))}
        if len(broken := ids[~np.isfinite(length)]):
            warnings.append(
                f"{name}: {len(broken)} points of the shape or the geometry are not finite, {_some(broken)}"
            )
        elif not length.any():
            warnings.append(f"{name}: the shape is the geometry as it is, so this morph moves nothing")
    return geometry.replace(point=columns), {"moved": moved} | ({"warnings": warnings} if warnings else {})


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
def capture_offset(
    before: Geometry, after: Geometry, *, match: Literal["auto", "id", "topology"] = "auto"
) -> dict[str, Any]:
    """Record point displacements from `before` to `after` in surface frames, with polygon fallback anchors.

    Matches points by stable `point["id"]` when preserved (`match="id"` or `"auto"`), or falls back to
    row-for-row matching on identical topology (`match="topology"` or `"auto"` when an external tool stripped
    custom point IDs), rejecting mismatched topology cleanly. Returns a dict with keys `ids`, `delta`, `world`,
    `anchors`, and `frame` that replays directly via `shape.offset(geometry, **captured)`.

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
    geometry: Geometry, ids: Any, delta: Any, world: Any, frame: str
) -> tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64] | None]:
    if frame not in ("surface", "world"):
        message = f"unknown frame {frame!r}; expected 'surface' or 'world'"
        raise ValueError(message)
    raw_delta = np.asarray(delta, dtype=np.float64).reshape(-1, 3)
    if world is not None:
        _, world = selection.point_ids_of(
            geometry, ids, np.asarray(world, dtype=np.float64).reshape(-1, 3), label="ids"
        )
    ids, raw_delta = selection.point_ids_of(geometry, ids, raw_delta, label="ids")
    ids_arr = packing.parse_uint64_ids(ids, name="ids")
    delta_arr = np.broadcast_to(raw_delta, (len(ids_arr), 3)) if len(ids_arr) else np.empty((0, 3))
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
    frame: Literal["surface", "world"] = "surface",
    anchors: Mapping[str, Any] | None = None,
    world: Any = None,
    transport: Literal["surface", "vertex"] = "vertex",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Move chosen points, named by stable ID, each by its own delta in meters.

    `ids` may be names of lines and landmarks, with one delta for all of their points.
    In the `surface` frame a delta is `[tangent, bitangent, normal]` of the point's neighbor-oriented surface
    frame, so the edit turns with the surface under it; in the `world` frame it is XYZ. When `anchors`
    (`{face_ids, triangles, barycentric, delta?, at?}`) are given, a lost point falls back to its polygon's
    triangle and is listed in `transported`. Unmatched edits stay out of the mesh and are reported in `orphans`
    and `missing` with a warning.
    See also: `shape.capture_offset`, `surface.surface_offset`, `surface.surface_shell`, `garment.garment_shell`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 11, 12])
    >>> out, report = offset(g, ids=[10], delta=[0, 0, 0.5])
    >>> out.point["position"][0].tolist(), report["moved"]
    ([0.0, 0.0, 0.5], 1)
    """
    ids_arr, delta_arr, world_arr = _parse_offset_inputs(geometry, ids, delta, world, frame)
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


def _has_edges(geometry: Geometry) -> bool:
    return "point" in geometry.edge and len(geometry.edge["point"]) > 0


def _rotation_arcs(old_dirs: NDArray[np.float64], new_dirs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Minimal-angle SO(3) matrices rotating each unit row of `old_dirs` to `new_dirs`."""
    n = len(old_dirs)
    mats = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    for i in range(n):
        a = old_dirs[i]
        b = new_dirs[i]
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        if dot > 1.0 - _ROTATION_EPS:
            continue
        if dot < -1.0 + _ROTATION_EPS:
            ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < _PARALLEL_AXIS_CUTOFF else np.array([0.0, 1.0, 0.0])
            axis = np.cross(a, ref)
            axis = axis / float(np.linalg.norm(axis))
            mats[i] = 2.0 * np.outer(axis, axis) - np.eye(3)
            continue
        v = np.cross(a, b)
        skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        mats[i] = np.eye(3) + skew + (skew @ skew) / (1.0 + dot)
    return mats


def _curve_local_rotations(
    before: NDArray[np.float64],
    after: NDArray[np.float64],
    edges: NDArray[np.uint32],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    n = len(before)
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    if len(edges) == 0:
        return rot, np.zeros(n, dtype=bool)
    old_sum = np.zeros((n, 3), dtype=np.float64)
    new_sum = np.zeros((n, 3), dtype=np.float64)
    u = edges[:, 0]
    v = edges[:, 1]
    e_old = before[v] - before[u]
    e_new = after[v] - after[u]
    len_old = np.linalg.norm(e_old, axis=1, keepdims=True)
    len_new = np.linalg.norm(e_new, axis=1, keepdims=True)
    unit_old = np.divide(e_old, len_old, out=np.zeros_like(e_old), where=len_old > 0.0)
    unit_new = np.divide(e_new, len_new, out=np.zeros_like(e_new), where=len_new > 0.0)
    np.add.at(old_sum, u, unit_old)
    np.add.at(old_sum, v, unit_old)
    np.add.at(new_sum, u, unit_new)
    np.add.at(new_sum, v, unit_new)
    norm_old = np.linalg.norm(old_sum, axis=1)
    norm_new = np.linalg.norm(new_sum, axis=1)
    active = np.flatnonzero(
        (norm_old > _ROTATION_EPS) & (norm_new > _ROTATION_EPS) & np.any(old_sum != new_sum, axis=1)
    )
    touched = np.zeros(n, dtype=bool)
    if len(active) > 0:
        rot[active] = _rotation_arcs(
            old_sum[active] / norm_old[active, None],
            new_sum[active] / norm_new[active, None],
        )
        touched[active] = True
    return rot, touched


def _rotate_tangents_masked(
    values: NDArray[Any],
    rot: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> NDArray[np.float32]:
    out: NDArray[np.float32] = values.copy()
    arr = np.asarray(values[mask], dtype=np.float64)
    xyz = np.einsum("nij,nj->ni", rot, arr[:, :_TANGENT_VEC3])
    lengths = np.linalg.norm(xyz, axis=1, keepdims=True)
    unit_xyz = np.divide(xyz, lengths, out=np.zeros_like(xyz), where=lengths > 0.0)
    if arr.ndim == _PAIR_NDIM and arr.shape[1] == _TANGENT_VEC4:
        out[mask] = np.concatenate([unit_xyz, arr[:, 3:4]], axis=1).astype(np.float32)
    else:
        out[mask] = unit_xyz.astype(np.float32)
    return out


def _apply_local_rotations(
    source: Mapping[str, NDArray[Any]],
    updates: dict[str, Any],
    keys: Sequence[str],
    rot: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> None:
    for key in keys:
        updates[key] = _rotate_masked(source[key], rot, mask)
    if "tangent" in source:
        updates["tangent"] = _rotate_tangents_masked(source["tangent"], rot, mask)


def _transport_placed(
    geometry: Geometry,
    after: NDArray[np.float32],
    point_updates: dict[str, Any],
    corner_updates: dict[str, Any],
) -> None:
    normal_corners = [key for key in ("normal", "shading_normal") if key in geometry.corner]
    point_keys = [
        key for key in geometry.point if key in ("normal", "outline_normal", "curve_normal") or packing.is_step(key)
    ]
    has_corner_vectors = bool(normal_corners) or "tangent" in geometry.corner
    has_point_vectors = bool(point_keys) or "tangent" in geometry.point
    if not has_corner_vectors and not has_point_vectors:
        return
    before_f64 = geometry.point["position"].astype(np.float64)
    after_f64 = after.astype(np.float64)
    rot, touched = (
        _local_rotations(before_f64, after_f64, _triangles(geometry))
        if _has_faces(geometry)
        else _curve_local_rotations(before_f64, after_f64, np.asarray(geometry.edge["point"], dtype=np.uint32))
    )
    if not np.any(touched):
        return
    if has_corner_vectors:
        corner_pts = geometry.corner["point"]
        c_mask = touched[corner_pts]
        if np.any(c_mask):
            _apply_local_rotations(geometry.corner, corner_updates, normal_corners, rot[corner_pts[c_mask]], c_mask)
    if has_point_vectors:
        _apply_local_rotations(geometry.point, point_updates, point_keys, rot[touched], touched)


@register(id="place")
def place(geometry: Geometry, result: Data, *, update_normals: bool = True) -> tuple[Geometry, dict[str, Any]]:
    """Put points where a result says: `result` holds the stable `id` and the `position` of each point it places.

    IDs the geometry no longer has are left out and listed in the report as `missing`. When `update_normals=True`,
    local SO(3) rotations carry `point["normal"]`, `corner["normal"]`, `corner["shading_normal"]`,
    `point["outline_normal"]`, `point["curve_normal"]`, `corner["tangent"]`, `point["tangent"]`, and
    `point["morph/*"]` with the deformed pose while leaving `point["rest"]` untouched.
    """
    rows, found = selection.match_ids(geometry.point["id"], result.arrays["id"])
    position = geometry.point["position"].copy()
    position[rows] = result.arrays["position"][found]
    point_updates: dict[str, Any] = {"position": position}
    corner_updates: dict[str, Any] = {}
    if update_normals and len(rows) > 0 and (_has_faces(geometry) or _has_edges(geometry)):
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


def _resolve_fair_weights(
    geometry: Geometry,
    ids: str | Sequence[int] | None,
    weights: Mapping[str, Any] | ArrayLike | None,
) -> tuple[NDArray[np.float32], list[int]]:
    if ids is not None and weights is not None:
        message = "give ids or weights, not both"
        raise ValueError(message)
    dense, missing = selection.resolve_point_weights(
        geometry,
        ids=ids,
        weights=weights,
        default_all=True,
        allow_missing_ids=True,
        allow_missing_mapping=True,
        require_unique=False,
    )
    return dense.astype(np.float32), missing


@register(id="fair")
def fair(  # noqa: PLR0913
    geometry: Geometry,
    *,
    radius_m: float | None = None,
    mode: Literal["cotangent", "uniform"] = "cotangent",
    relax: float | None = None,
    ids: str | Sequence[int] | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    preserve_volume: float = 0.6,
    iterations: int = 1,
    boundary: Literal["fixed", "free"] = "fixed",
    transport: Literal["surface", "vertex"] = "surface",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Smooth surface noise via implicit cotangent fairing or uniform 1-ring relaxation.

    In `mode="cotangent"` (default), `radius_m` sets the implicit smoothing length scale in meters. In
    `mode="uniform"`, each iteration applies a simultaneous Jacobi step of factor `relax` (default `0.5`, in
    `[0, 1]`) toward the average of original polygon 1-ring neighbors (without triangulation diagonals).
    Passing `radius_m` with `mode="uniform"` or `relax` with `mode="cotangent"` raises `ValueError`. When
    `preserve_volume > 0`, a second pass restores low-frequency volume in both modes. In `mode="uniform"`,
    `solver_iters` records the explicit iteration count and `solver_residual` is `0.0`.

    Give at most one of `ids` (stable point IDs or names of lines and landmarks, weighted at 1) or `weights` (`{ids,
    weights}` as returned by `soft_select`, or a dense 1D array of length N in `[0, 1]`); omit both to fair the whole
    geometry. Welds UV seams before solving so split seams never tear, preserves `morph/*`, `corner["normal"]`, and
    soft-body `point["rest"]`, and reports moved/active counts, volume delta, solver stats, missing IDs, and folds.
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

    polygon_sizes = geometry.face["size"] if _has_faces(geometry) else None
    deltas_f32, stats = native.fair(
        geometry.point["position"],
        _triangles(geometry),
        dense_w,
        radius_m=radius,
        mode=fair_mode,
        relax=relax_f,
        polygon_sizes=polygon_sizes,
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
        pair_rows, _ = selection.lookup_ids(
            geometry.point["id"], sym["pairs"].reshape(-1), name="pairs", label="pairs point"
        )
        mid_rows, _ = selection.lookup_ids(geometry.point["id"], sym["midline"], name="midline", label="midline point")
        return pair_rows.reshape(-1, _PAIR_COLS), mid_rows

    pair_ids, mid_ids = _extract_pair_and_mid_ids(pairs, axis, center_val)
    flat_pairs = pair_ids.reshape(-1)
    if len(np.unique(flat_pairs)) != len(flat_pairs):
        message = "pairs contains duplicate or self-paired point IDs"
        raise ValueError(message)
    pair_rows_flat, _ = selection.lookup_ids(geometry.point["id"], flat_pairs, name="pairs", label="pairs point")
    pair_rows = pair_rows_flat.reshape(-1, _PAIR_COLS)
    paired_mask = np.zeros(len(geometry.point["id"]), dtype=bool)
    paired_mask[pair_rows.reshape(-1)] = True
    if mid_ids is not None:
        mid_rows, _ = selection.lookup_ids(
            geometry.point["id"], mid_ids, name="pairs['midline']", label="pairs['midline'] point", require_unique=True
        )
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
        if packing.is_step(key):
            point_updates[key] = symmetry_kernel.symmetrize_vectors(arr, spec, unit=False)
        elif key in ("normal", "outline_normal", "curve_normal"):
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
    axis: Literal["x", "y", "z"] = "x",
    center: float = 0.0,
    source: Literal["average", "positive", "negative"] = "average",
    blend: float = 1.0,
    tolerance_m: float = 1e-4,
    pairs: Mapping[str, Any] | ArrayLike | None = None,
    ids: str | Sequence[int] | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    update_rest: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Symmetrize vertex positions, normals, `morph/*` deltas, and optional `rest` across `coord[axis] == center`.

    `source` chooses `'average'` (blend both sides toward their mirrored midpoint), `'positive'` (copy `+axis` onto
    `-axis`), or `'negative'` (copy `-axis` onto `+axis`); midline points snap toward `center` along `axis`.
    Pass `pairs` from `mesh.symmetry_map` (dict with `pairs` and optional `midline`) or an explicit `(K, 2)`
    array/sequence of `(positive_id, negative_id)` IDs to symmetrize an already-asymmetric geometry by stable ID.
    Mask with at most one of `ids` (stable point IDs or names of lines and landmarks), `region`, or `weights` (dense 1D
    array in `[0, 1]` or `{ids, weights}`): vertices with weight `0` stay bit-for-bit identical across `position`,
    normals, `morph/*`, and `rest`.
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

    dense_w, _ = selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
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
