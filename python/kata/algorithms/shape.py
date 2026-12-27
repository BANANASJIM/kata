"""Changing where points are."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection, transfer
from kata.core.algorithm import PointRows, points_from, query, register
from kata.core.value import Data, Geometry, point_maximum
from kata.kernels import geometry as geom_kernel
from kata.kernels import native
from kata.kernels import symmetry as symmetry_kernel
from kata.kernels.shape import relief as relief_kernel
from kata.kernels.shape import surface as relief_surface
from kata.kernels.shape import transport as relief_transport
from kata.kernels.shape.logmap import SurfaceAnchor

SAME_FRAME = 1e-9
MORPH_PREFIX = "morph/"
_PAIR_COLS = 2
_PAIR_NDIM = 2
_CENTER_MATCH_TOL = 1e-9


@register(id="set_stiffness", point_sources=points_from("geometry"))
def set_stiffness(  # noqa: PLR0913
    geometry: Geometry,
    value: float = 1.0,
    *,
    region: str | None = None,
    ids: Any = None,
    near: Geometry | Sequence[Geometry] | None = None,
    near_m: float = 0.005,
    far_m: float = 0.025,
    mode: Literal["replace", "max", "min", "add"] = "max",
) -> tuple[Geometry, dict[str, Any]]:
    """Set point stiffness from 0 (fully compliant, the default field) to 1 (rigid).

    Choose a face `region`, stable point `ids`, or proximity to one or more surfaces with `near`.
    Omit all three for a uniform edit. `replace`, `max`, `min` and saturating `add` act on the
    selected points. Proximity blends the edit into the previous field with smoothstep falloff
    from full influence at `near_m` to none at `far_m`. Equal positive limits give a hard cutoff.
    Seam copies sharing a stable ID receive the same edit. When deforming or welding,
    coincident rows use the strongest stiffness, even across different IDs.
    Sculpt and local surface edits pin rigid points. Proportion and soft follow preserve rigid motion.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> held, report = set_stiffness(g, ids=[1])
    >>> held.point["stiffness"].tolist(), report["rigid_points"]
    ([0.0, 1.0, 0.0], 1)
    """
    if not {"id", "position"} <= geometry.point.keys():
        message = "geometry must have point IDs and positions"
        raise ValueError(message)
    value = selection.validate_unit_float(value, "value")
    near_m = selection.finite_real(near_m, "near_m")
    far_m = selection.finite_real(far_m, "far_m")
    if not 0 <= near_m <= far_m or far_m == 0:
        message = "require 0 <= near_m <= far_m and far_m > 0"
        raise ValueError(message)
    if sum(arg is not None for arg in (ids, region, near)) > 1:
        message = "give at most one of region, ids or near"
        raise ValueError(message)
    if near is None:
        amount, _ = selection.resolve_point_weights(geometry, ids=ids, region=region)
    else:
        proximity, _ = native.proximity_weights(
            packing.selection_mesh(geometry),
            near_m,
            far_m,
            targets=packing.proximity_targets(near, label="near"),
            exclude_hops=0,
            facing="any",
            falloff="smoothstep",
            invert=False,
        )
        amount = proximity.astype(np.float64)
    amount = point_maximum(geometry.point["id"], amount)
    old = geometry.point.get("stiffness")
    previous = (
        np.full_like(amount, transfer.POINT_RULES["stiffness"]["default"]) if old is None else old.astype(np.float64)
    )
    match mode:
        case "replace":
            target = np.full_like(previous, value)
        case "max":
            target = np.maximum(previous, value)
        case "min":
            target = np.minimum(previous, value)
        case "add":
            target = previous + value
        case _:
            message = f"unknown mode {mode!r}, expected replace, max, min or add"
            raise ValueError(message)
    result = np.clip((1 - amount) * previous + amount * target, 0, 1).astype(np.float32)
    return geometry.replace(point={"stiffness": result}), {
        "min": float(result.min()) if result.size else 0.0,
        "max": float(result.max()) if result.size else 0.0,
        "mean": float(result.mean(dtype=np.float64)) if result.size else 0.0,
        "rigid_points": int(np.count_nonzero(result == 1.0)),
        "modified_points": int(np.count_nonzero(result != previous)),
        "warnings": [],
    }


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
        # Packing merges corner splits by ID. Use row IDs so it only undoes splits it created.
        row_ids = np.arange(len(deltas), dtype=np.uint64)
        mesh = packing.from_geometry(geometry.replace(point={"id": row_ids}))
        shifts = deltas[mesh["point_ids"]].astype(np.float32)
        out_mesh, notes = native.displace_mesh(mesh, shifts, transport=transport)
        out = packing.to_geometry(out_mesh, whole=geometry.whole).replace(point={"id": geometry.point["id"]})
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


def _morph_sources(
    arguments: Mapping[str, Any], _report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    base = arguments["geometry"]
    wanted = set(output_rows.values())
    sources: dict[str, set[int]] = {"geometry": set(wanted)}
    base_ids = base.point["id"]
    base_pos = base.point["position"]
    base_lookup = packing.rows_by_id(base_ids)
    for name, shape_geom in arguments.items():
        if name == "geometry" or not isinstance(shape_geom, Geometry):
            continue
        shape_lookup = packing.rows_by_id(shape_geom.point["id"])
        shape_pos = shape_geom.point["position"]
        moved_ids: set[int] = set()
        for pid in wanted:
            b_rows = base_lookup.get(pid)
            s_rows = shape_lookup.get(pid)
            if b_rows and s_rows and not np.array_equal(shape_pos[s_rows[0]], base_pos[b_rows[0]]):
                moved_ids.add(pid)
        if moved_ids:
            sources[name] = moved_ids
    return sources


@register(id="morph", point_sources=_morph_sources)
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


def _topology_mismatch(before: Geometry, after: Geometry, *, by_id: bool = False) -> str | None:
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
        left, right = before.corner["point"], after.corner["point"]
        if by_id:
            left, right = before.point["id"][left], after.point["id"][right]
        if not np.array_equal(left, right):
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

    Every row of a split ID moves to that position. `moved` counts rows. IDs the geometry no longer has are
    left out and listed in the report as `missing`. When `update_normals=True`,
    local SO(3) rotations carry `point["normal"]`, `corner["normal"]`, `corner["shading_normal"]`,
    `point["outline_normal"]`, `point["curve_normal"]`, `corner["tangent"]`, `point["tangent"]`, and
    `point["morph/*"]` with the deformed pose while leaving `point["rest"]` untouched.
    """
    ids = packing.parse_uint64_ids(result.arrays["id"], name="wanted")
    targets = geometry.point["id"]
    rows, matched = selection.match_ids(ids, targets)
    position = geometry.point["position"].copy()
    position[matched] = result.arrays["position"][rows]
    point_updates: dict[str, Any] = {"position": position}
    corner_updates: dict[str, Any] = {}
    if update_normals and len(rows) > 0 and (_has_faces(geometry) or _has_edges(geometry)):
        _transport_placed(geometry, position, point_updates, corner_updates)
    return geometry.replace(point=point_updates, corner=corner_updates), {
        "moved": len(rows),
        "missing": _missing(ids, np.isin(ids, targets)),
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
        if isinstance(radius_m, bool | np.bool_) or not np.isfinite(radius_m) or radius_m < 0.0:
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
    *,
    iterations_name: str = "iterations",
) -> tuple[float, int, bool]:
    if (
        isinstance(preserve_volume, bool | np.bool_)
        or not np.isfinite(preserve_volume)
        or not (0.0 <= preserve_volume <= 1.0)
    ):
        message = "preserve_volume must be finite and in [0, 1]"
        raise ValueError(message)
    if isinstance(iterations, bool) or not isinstance(iterations, int | np.integer) or iterations < 0:
        message = f"{iterations_name} must be a non-negative integer"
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
    ids: str | Sequence[int] | selection.Selector | None,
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
    ids: str | Sequence[int] | selection.Selector | None = None,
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

    In `ids`, use `{"exclude": ["rim"]}` for all except a line, landmark or face region. Start from a
    subset with `{"union": ["a", "b"], "exclude": [12]}` or `{"intersect": ["a", "b"]}`. Each list takes
    names, IDs, groups of IDs or nested selectors, resolved on the current geometry.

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


def _symmetrize_sources(
    arguments: Mapping[str, Any], _report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    geometry = arguments["geometry"]
    found = set(output_rows.values())
    blend_val = float(arguments.get("blend", 1.0))
    if blend_val == 0.0 or len(geometry.point["id"]) == 0:
        return {"geometry": found}
    axis = arguments.get("axis", "x")
    col = symmetry_kernel.validate_axis(axis)
    center_val = float(arguments.get("center", 0.0))
    tol_val = float(arguments.get("tolerance_m", 1e-4))
    src_val = arguments.get("source", "average")
    dense_w, _ = selection.resolve_point_weights(
        geometry,
        ids=arguments.get("ids"),
        region=arguments.get("region"),
        weights=arguments.get("weights"),
    )
    pair_rows, _ = _resolve_symmetry_rows(geometry, arguments.get("pairs"), (axis, col, center_val, tol_val))
    eff_w = blend_val * dense_w
    ids = geometry.point["id"]
    for p_row, n_row in pair_rows.tolist():
        p_id, n_id = int(ids[p_row]), int(ids[n_row])
        if p_id in found and eff_w[p_row] > 0.0 and src_val in ("average", "negative"):
            found.add(n_id)
        if n_id in found and eff_w[n_row] > 0.0 and src_val in ("average", "positive"):
            found.add(p_id)
    return {"geometry": found}


@register(id="symmetrize", point_sources=_symmetrize_sources)
def symmetrize(  # noqa: PLR0913
    geometry: Geometry,
    *,
    axis: Literal["x", "y", "z"] = "x",
    center: float = 0.0,
    source: Literal["average", "positive", "negative"] = "average",
    blend: float = 1.0,
    tolerance_m: float = 1e-4,
    pairs: Mapping[str, Any] | ArrayLike | None = None,
    ids: str | Sequence[int] | selection.Selector | None = None,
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


_RELIEF_KIND = "relief"
_RELIEF_VERSION = 1
_RELIEF_FRAMES = frozenset({"tangent", "normal", "world"})
_RELIEF_SCALE_MODES = frozenset({"preserve", "proportional"})
_RELIEF_DEFAULT_RADIUS_MULT = 1.5
_RELIEF_DEFAULT_SMOOTH_ITERS = 2
_RELIEF_MM_PER_M = 1000.0
_VEC3_SHAPE = (3,)


def _finite_positions(geometry: Geometry, label: str) -> NDArray[np.float64]:
    if "position" not in geometry.point or "id" not in geometry.point:
        message = f"{label} requires point['position'] and stable point['id']"
        raise ValueError(message)
    pos = np.asarray(geometry.point["position"], dtype=np.float64)
    if pos.ndim != _PAIR_NDIM or pos.shape[1] != _TANGENT_VEC3:
        message = f"{label} point['position'] must have shape (N, 3), got {pos.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(pos).all()):
        message = f"{label} positions must be finite"
        raise ValueError(message)
    return pos


def _relief_mesh(geometry: Geometry, base: NDArray[np.float64] | None = None) -> relief_kernel.ReliefMesh:
    positions = _finite_positions(geometry, "geometry")
    triangles = _triangles(geometry).astype(np.int64)
    order = None
    if _has_faces(geometry):
        corners, sizes = geometry.corner["point"], geometry.face["size"]
        order = relief_surface.fan_order(positions if base is None else base, corners, sizes, triangles)
        if order is not None:
            triangles = packing.fan(corners[order], sizes).astype(np.int64)
    return relief_kernel.ReliefMesh(positions, triangles, geometry.point["id"], _polygon_edges(geometry), order)


def _ordered_corners(geometry: Geometry, order: NDArray[np.intp] | None) -> Geometry:
    if order is None:
        return geometry
    return geometry.replace(corner={key: values[order] for key, values in geometry.corner.items()})


def _matched_base(geometry: Geometry, base: Geometry) -> NDArray[np.float64]:
    base_pos = _finite_positions(base, "base")
    ids = geometry.point["id"]
    rows, found = selection.match_ids(base.point["id"], ids)
    if not found.all():
        missing = ids[~found]
        message = f"base is missing {len(missing)} of {len(ids)} point ID(s), including {_some(missing)}"
        raise ValueError(message)
    mismatch = _topology_mismatch(geometry, base, by_id=True)
    if mismatch:
        message = f"base topology does not match geometry: {mismatch}"
        raise ValueError(message)
    return base_pos if np.array_equal(ids, base.point["id"]) else base_pos[rows]


def _relief_stats(vectors: NDArray[np.float64]) -> tuple[NDArray[np.bool_], dict[str, float]]:
    lengths = np.linalg.norm(vectors, axis=1)
    active = lengths > relief_kernel.RELIEF_ACTIVE_EPS
    lengths *= _RELIEF_MM_PER_M
    return active, {
        "rms_mm": float(np.sqrt(np.mean(lengths[active] ** 2))) if active.any() else 0.0,
        "max_mm": float(lengths.max(initial=0.0)),
    }


def _capture_settings(
    base: Geometry | None,
    radius_m: float | None,
    smooth_iters: int | None,
    preserve_volume: float,
    boundary: str,
) -> tuple[float, int, bool]:
    if base is not None and not isinstance(base, Geometry):
        message = f"base must be a Geometry or None, got {type(base).__name__}"
        raise TypeError(message)
    if base is not None and (radius_m is not None or smooth_iters is not None):
        message = "pass either base or smoothing parameters (radius_m / smooth_iters), not both"
        raise ValueError(message)
    return _parse_fair_params(
        preserve_volume,
        _RELIEF_DEFAULT_SMOOTH_ITERS if smooth_iters is None else smooth_iters,
        boundary,
        "surface",
        iterations_name="smooth_iters",
    )


@register(id="capture_relief", parallel=True)
def capture_relief(  # noqa: PLR0913
    geometry: Geometry,
    base: Geometry | None = None,
    *,
    radius_m: float | None = None,
    smooth_iters: int | None = None,
    preserve_volume: float = 1.0,
    boundary: Literal["fixed", "free"] = "fixed",
    ids: str | Sequence[int] | selection.Selector | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    frame: Literal["tangent", "normal", "world"] = "tangent",
) -> tuple[Data, dict[str, Any]]:
    """Capture surface detail for replay on a reshaped mesh with the same stable point IDs.

    The default `frame="tangent"` records all three components in a local frame defined by the surface
    normal and a reference edge. Use `"normal"` for height alone or `"world"` to keep XYZ directions fixed.
    Without a usable normal, height uses the world Z axis. Triangulate concave polygons that cannot
    be covered by a consistently oriented fan from one of their corners.

    Supply a smooth `base` with matching topology or let cotangent fairing separate the detail. The default
    radius is 1.5 times the mean edge length with two smoothing iterations. Pass one of `ids`, `region` or
    `weights` to mask the explicit difference or to control the fairing. Replay with `shape.apply_relief`.

    >>> from kata.core.value import Geometry
    >>> base = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
    ...     [[0, 1, 3], [0, 3, 2]],
    ...     3,
    ...     point_ids=[10, 11, 12, 13],
    ... )
    >>> bumped = base.replace(point={"position": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.05]]})
    >>> relief, report = capture_relief(bumped, base=base)
    >>> report["vertices"], round(report["max_mm"], 1)
    (4, 50.0)
    """
    if frame not in _RELIEF_FRAMES:
        message = f"unknown frame {frame!r}; expected 'tangent', 'normal', or 'world'"
        raise ValueError(message)
    preserve, iters, fixed = _capture_settings(base, radius_m, smooth_iters, preserve_volume, boundary)
    explicit = _matched_base(geometry, base) if base is not None else None
    mesh = _relief_mesh(geometry, explicit)
    dense, _ = selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
    settings: dict[str, Any] = {"vertices": len(mesh.positions), "frame": frame, "source": "base"}
    if explicit is not None:
        base_pos = explicit
    else:
        if len(mesh.positions) and not _has_faces(geometry):
            message = "capture_relief without base requires a mesh with faces"
            raise ValueError(message)
        if radius_m is None:
            edges = relief_kernel.edge_pairs(mesh.triangles, mesh.polygon_edges)
            radius_m = _RELIEF_DEFAULT_RADIUS_MULT * relief_kernel.mean_edge_length(mesh.positions, edges)
        _, radius, _ = _parse_fair_operator("cotangent", radius_m, None)
        settings.update(source="fair", radius_m=radius, smooth_iters=iters, preserve_volume=preserve)
        base_pos = mesh.positions
        if len(base_pos):
            deltas, _ = native.fair(
                geometry.point["position"],
                mesh.triangles.astype(np.uint32),
                dense.astype(np.float32),
                radius_m=radius,
                polygon_sizes=geometry.face["size"],
                preserve_volume=preserve,
                iterations=iters,
                fix_boundary=fixed,
            )
            base_pos = base_pos + deltas

    arrays, valid = relief_kernel.capture_arrays(mesh, base_pos, frame, dense if base is not None else None)
    active, stats = _relief_stats(arrays["local"])
    active_input = np.any(mesh.positions != base_pos, axis=1) & (dense > 0) if frame == "normal" else active
    warnings = relief_kernel.normal_warnings(frame, int((active_input & ~valid).sum()))
    if len(active) and not active.any():
        warnings.append("captured relief is zero everywhere")
    meta = {"kind": _RELIEF_KIND, "version": _RELIEF_VERSION, **settings}
    return Data(meta, arrays), {**settings, **stats, "active": int(active.sum()), "warnings": warnings}


def _parse_relief_data(relief: Any) -> relief_kernel.ParsedRelief:
    if not isinstance(relief, Data):
        message = f"relief must be a Data value from shape.capture_relief, got {type(relief).__name__}"
        raise TypeError(message)
    meta = relief.value
    if not isinstance(meta, Mapping) or meta.get("kind") != _RELIEF_KIND:
        message = "relief Data must have kind='relief' (produced by shape.capture_relief)"
        raise ValueError(message)
    if meta.get("version") != _RELIEF_VERSION:
        message = f"unsupported relief version {meta.get('version')!r}, recapture with shape.capture_relief"
        raise ValueError(message)
    frame = meta.get("frame")
    if not isinstance(frame, str) or frame not in _RELIEF_FRAMES:
        message = f"relief Data has invalid frame {frame!r}; expected 'tangent', 'normal', or 'world'"
        raise ValueError(message)
    return relief_kernel.parse_relief_arrays(relief.arrays, frame)


def _parse_vec3(raw: Any, label: str) -> NDArray[np.float64]:
    if isinstance(raw, str | bytes | bytearray) or _contains_bool(raw):
        message = f"{label} must be a finite 3D numeric vector, not bool or str"
        raise TypeError(message)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != _VEC3_SHAPE:
        message = f"{label} must have shape (3,), got {arr.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(arr).all()):
        message = f"{label} must be finite"
        raise ValueError(message)
    return arr


def _resolve_anchor_point(geometry: Geometry, anchor: Any, label: str) -> SurfaceAnchor:
    if isinstance(anchor, bool | np.bool_):
        message = f"{label} must be a point ID, landmark name, or 3D point, not bool"
        raise TypeError(message)
    if isinstance(anchor, int | np.integer):
        rows, _ = selection.lookup_ids(
            geometry.point["id"], int(anchor), name=label, label=f"{label} point", allow_scalar=True
        )
        row = int(rows[0])
        return SurfaceAnchor(geometry.point["position"][row].astype(np.float64), vertex=row)
    if isinstance(anchor, str):
        marks = geometry.whole.get("landmarks", {})
        if anchor not in marks:
            message = (
                f"{label}: unknown landmark {anchor!r}{selection.did_you_mean(anchor, marks)}; "
                f"available landmarks: {sorted(marks)}"
            )
            raise ValueError(message)
        mark = marks[anchor]
        anchored = packing.anchor_rows(geometry, [mark])[0]
        row = int(anchored["face"])
        bary = np.asarray(anchored["barycentric"], dtype=np.float64)
        corners = geometry.point["position"][_triangles(geometry)[row]].astype(np.float64)
        if not np.cross(corners[1] - corners[0], corners[2] - corners[0]).any():
            message = f"{label} landmark is on a degenerate triangle"
            raise ValueError(message)
        face = packing.triangle_faces(geometry)[row]
        start = row - int(mark["triangle"])
        stop = start + int(geometry.face["size"][face]) - 2
        return SurfaceAnchor(bary @ corners, face=slice(start, stop))
    return SurfaceAnchor(_parse_vec3(anchor, label))


def _resolve_shift_query(
    geometry: Geometry,
    anchors: tuple[Any, Any, Any],
    transport: str | None,
) -> relief_transport.ShiftQuery | None:
    anchor_from, anchor_to, displacement = anchors
    if transport is not None and transport != "geodesic":
        message = f"unknown transport {transport!r}; expected None or 'geodesic'"
        raise ValueError(message)
    if anchor_to is not None and displacement is not None:
        message = "give anchor_to or displacement, not both"
        raise ValueError(message)
    if anchor_to is not None and anchor_from is None:
        message = "anchor_to requires anchor_from"
        raise ValueError(message)
    if anchor_from is not None and anchor_to is None and displacement is None:
        message = "anchor_from requires anchor_to or displacement"
        raise ValueError(message)
    shifted = anchor_to is not None or displacement is not None
    if transport is not None and not shifted:
        message = "transport='geodesic' requires anchor_from/anchor_to or displacement"
        raise ValueError(message)
    if not shifted:
        return None
    return relief_transport.ShiftQuery(
        anchor_from=None if anchor_from is None else _resolve_anchor_point(geometry, anchor_from, "anchor_from"),
        anchor_to=None if anchor_to is None else _resolve_anchor_point(geometry, anchor_to, "anchor_to"),
        displacement=None if displacement is None else _parse_vec3(displacement, "displacement"),
    )


@register(id="apply_relief", parallel=True)
def apply_relief(  # noqa: PLR0913
    geometry: Geometry,
    relief: Data,
    *,
    weight: float = 1.0,
    ids: str | Sequence[int] | selection.Selector | None = None,
    region: str | None = None,
    weights: Mapping[str, Any] | ArrayLike | None = None,
    scale_mode: Literal["preserve", "proportional"] = "preserve",
    anchor_from: int | str | ArrayLike | None = None,
    anchor_to: int | str | ArrayLike | None = None,
    displacement: ArrayLike | None = None,
    transport: Literal["geodesic"] | None = None,
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Replay detail from `shape.capture_relief` on a deformed surface by stable point ID.

    Use `scale_mode="preserve"` to keep physical heights or `"proportional"` to follow changes in local edge
    length. Multiply by `weight` and optionally mask the result with one of `ids`, `region` or `weights`.

    To slide the detail along the surface, give `anchor_from` and `anchor_to` as point IDs, landmark names
    or XYZ positions on the target. Alternatively give a tangent `displacement` in meters, starting at
    `anchor_from` or the amplitude-weighted center of the relief. If several components have detail,
    automatic placement selects the greatest total amplitude and warns. Use `anchor_from` to choose.
    Other components and detail outside the transport charts keep their direct replay.

    Point IDs and landmarks must lie on usable faces. Distant XYZ projections produce warnings.
    The report measures stored movement in millimeters and includes missing IDs, frame diagnostics,
    folds for moved geometry and warnings. Beyond the source chart, `shift_m` is estimated from
    the surface distance field.

    >>> from kata.core.value import Geometry
    >>> from kata.algorithms.shape import capture_relief
    >>> base = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
    ...     [[0, 1, 3], [0, 3, 2]],
    ...     3,
    ...     point_ids=[10, 11, 12, 13],
    ... )
    >>> bumped = base.replace(point={"position": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.05]]})
    >>> relief, _ = capture_relief(bumped, base=base)
    >>> rebuilt, report = apply_relief(base, relief)
    >>> round(float(rebuilt.point["position"][3, 2]), 4), report["applied"]
    (0.05, 1)
    """
    parsed = _parse_relief_data(relief)
    weight = symmetry_kernel.validate_finite_float(weight, "weight")
    if scale_mode not in _RELIEF_SCALE_MODES:
        message = f"unknown scale_mode {scale_mode!r}, expected 'preserve' or 'proportional'"
        raise ValueError(message)
    mesh = _relief_mesh(geometry)
    shift = _resolve_shift_query(geometry, (anchor_from, anchor_to, displacement), transport)
    dense, _ = selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
    deltas, report = relief_transport.evaluate_relief(
        mesh, parsed, scale_mode=scale_mode, shift=shift, geodesic_distance=native.heat_distance
    )
    deltas *= (weight * dense)[:, None]
    requested = np.linalg.norm(deltas, axis=1) > relief_kernel.RELIEF_ACTIVE_EPS
    surface = _ordered_corners(geometry, mesh.corner_order)
    out, notes = _apply_deltas(surface, deltas, "surface") if requested.any() else (surface, {})
    active, stats = _relief_stats(out.point["position"] - mesh.positions)
    report.update(stats, weight=weight, applied=int(active.sum()))
    if not active.any():
        if requested.any():
            report["warnings"].append("all requested offsets were below position storage precision")
        return geometry, report

    report["folds"], fold_warnings = _check_folds(surface, out, folds)
    report["warnings"].extend(fold_warnings)
    if mesh.corner_order is not None:
        out = _ordered_corners(out, np.argsort(mesh.corner_order))
    return out, notes | report
