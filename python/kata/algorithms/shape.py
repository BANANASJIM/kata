"""Move points, smooth, symmetrize, keep morphs, save and replay detail."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import PointRows, points_from, query, register
from kata.core.arguments import (
    EulerTurn,
    Finite,
    Length,
    NonNegative,
    NonNegativeInt,
    Positive,
    Turn,
    UnitInterval,
    Vec3,
    real,
)
from kata.core.value import Data, Geometry, contains_bool, point_maximum
from kata.geometry import move, reach, transfer
from kata.geometry.folds import check_folds
from kata.kernels import geometry as geom_kernel
from kata.kernels import native
from kata.kernels import symmetry as symmetry_kernel
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.shape import relief as relief_kernel
from kata.kernels.shape import surface as relief_surface
from kata.kernels.shape import transport as relief_transport
from kata.kernels.shape.logmap import SurfaceAnchor

SAME_FRAME = 1e-9
# The share of its reach within which a surface is smoothed in full.
_FULL_REACH = 0.3
_PAIR_COLS = 2
_PAIR_NDIM = 2
_CENTER_MATCH_TOL = 1e-9


@register(id="set_stiffness", point_sources=points_from("geometry"))
def set_stiffness(  # noqa: PLR0913
    geometry: Geometry,
    value: UnitInterval = 1.0,
    *,
    region: str | None = None,
    ids: Any = None,
    near: Geometry | Sequence[Geometry] | None = None,
    near_m: NonNegative = 0.005,
    far_m: Positive = 0.025,
    mode: Literal["replace", "max", "min", "add"] = "max",
) -> tuple[Geometry, dict[str, Any]]:
    """Keep areas rigid, such as buttons or a collar, while the rest deforms: from 0 (free) to 1 (rigid).

    Set point stiffness from 0 (fully compliant, the default field) to 1 (rigid).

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
    if near_m > far_m:
        message = "require near_m <= far_m"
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
        np.full_like(amount, transfer.rule("point", "stiffness")["default"]) if old is None else old.astype(np.float64)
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


def _missing(ids: Any, found: Any) -> list[int]:
    return [int(point) for point in np.asarray(ids, dtype=np.uint64)[~found]]


_MAT4_SHAPE = (4, 4)
_XYZ = 3
# The pivot that means the center of the whole mesh.
_WHOLE = "*"


def _parse_transform_matrix(matrix: Any) -> NDArray[np.float64]:
    if isinstance(matrix, str | bytes | bytearray) or contains_bool(matrix):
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
    singular = np.linalg.svd(mat[:_XYZ, :_XYZ], compute_uv=False)
    if singular[0] == 0.0 or singular[-1] <= singular[0] * np.finfo(np.float64).eps * _XYZ:
        message = "matrix has a singular 3x3 linear part (zero scale or collapsed axis); pass an invertible transform"
        raise ValueError(message)
    return mat


def _move_matrix(
    geometry: Geometry, move_m: Any, turn: Any, scale: float | Sequence[float] | None, pivot: Any
) -> NDArray[np.float64]:
    """The matrix that scales along the axes and then turns, both about the pivot, and then moves."""
    linear = np.eye(_XYZ) if turn is None else geom_kernel.rotation_matrix("turn", turn)
    factors = np.broadcast_to(1.0 if scale is None else np.asarray(scale, dtype=np.float64), _XYZ)
    if not (factors > 0).all():
        message = f"scale must be above 0, got {scale}. Use mesh.mirror for the other side"
        raise ValueError(message)
    linear = linear * factors
    at = np.zeros(_XYZ)
    if isinstance(pivot, str) and pivot == _WHOLE:
        places = geometry.point["position"].astype(np.float64)
        if not len(places):
            message = "pivot '*' is the center of the mesh, and this one has no points"
            raise ValueError(message)
        at = (places.min(axis=0) + places.max(axis=0)) / 2
    elif pivot is not None:
        at = selection.place_of(geometry, pivot, label="pivot")
    mat = np.eye(_MAT4_SHAPE[0])
    mat[:3, :3] = linear
    mat[:3, 3] = at - linear @ at + np.asarray((0.0, 0.0, 0.0) if move_m is None else move_m)
    return mat


@register(id="transform", parallel=True)
def transform(  # noqa: PLR0913
    geometry: Geometry,
    *,
    move_m: Vec3 | None = None,
    turn: Turn | EulerTurn | None = None,
    scale: Finite | Annotated[Sequence[Finite], Length(3)] | None = None,
    pivot: str | Sequence[float] | selection.Row | selection.Selector | None = None,
    matrix: Any = None,
    update_rest: bool = False,
) -> Geometry:
    """Move up, turn or scale a whole mesh, as a head, hat or prop, about the model's origin, its center or a `pivot`.

    Give one or more of these. The mesh is scaled first, then turned, then moved:

    - `move_m`: how far along x, y and z, in metres. +X is the left of the character, +Y up and +Z the front.
    - `turn`: in degrees about axes of the model, as in `rig.pose_skeleton`: `{"y": 90}`, several such angles, which
      turn about x, then y, then z, or `{"axis": [0, 1, 1], "degrees": 30}`.
    - `scale`: one number above 0, or three for x, y and z. `0.5` is half as big, `2` twice.

    `pivot` is the place that a turn and a scale leave where it is: `[x, y, z]`, `"*"` for the center of the whole mesh,
    or the name of a landmark, a line or a face region on it, such as the line round a neck, for the middle of that. A
    selector or a row works as well, and `{"union": [12, 15, 20]}` for points by ID. Without it that place is the
    origin of the model, which lies between the feet of a character, so a head that is scaled also goes up or down.

    Only the mesh changes. A skeleton that it is bound to stays where it is: move the mesh before it is bound, or pose
    it with `rig.pose_skeleton`.

    For anything else, such as a shear, `matrix` takes a 4 by 4 matrix in place of all of these, row by row, for column
    vectors. Use `mesh.mirror` for the other side.

    Transforms `point["morph/*"]`, `point["hinge"]`, `corner["tangent"]`, and `point["tangent"]` (flipping handedness
    `w` on reflections) by the linear part and renormalizes `point["normal"]`, `corner["normal"]`,
    `corner["shading_normal"]`, `point["outline_normal"]`, and `point["curve_normal"]` by the inverse transpose.
    Negates axial twist pseudoscalars on reflections. Set `update_rest=True` to also transform `point["rest"]`
    (default False preserves pose semantics).

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> transform(g, move_m=[0, 0.1, 0]).point["position"][1].round(3).tolist()
    [1.0, 0.10000000149011612, 0.0]
    >>> transform(g, turn={"z": 90}, scale=2, pivot=[1, 0, 0]).point["position"][0].round(3).tolist()
    [1.0, -2.0, 0.0]
    >>> transform(g, matrix=[[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 5], [0, 0, 0, 1]]).point["position"][1].tolist()
    [2.0, 0.0, 5.0]
    """
    if (move_m is None and turn is None and scale is None) == (matrix is None):
        message = "give a matrix, or one or more of move_m, turn and scale"
        raise ValueError(message)
    if pivot is not None and turn is None and scale is None:
        message = "pivot goes with turn or scale: a move is the same about any place, and a matrix holds its own"
        raise ValueError(message)
    mat = _move_matrix(geometry, move_m, turn, scale, pivot) if matrix is None else _parse_transform_matrix(matrix)
    return move.by_matrix(geometry, mat[:3, :3], mat[:3, 3], update_rest=update_rest)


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
    """Save another shape of a mesh as a shape key (blendshape, morph), such as a viseme, a blink or a fist.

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
        selection.check_name(name, "morph", packing.MORPH)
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
        columns[packing.MORPH + name] = delta.astype(np.float32)
        moved[name] = {"points": int((length > 0).sum()), "max_m": float(length.max(initial=0))}
        if len(broken := ids[~np.isfinite(length)]):
            warnings.append(
                f"{name}: {len(broken)} points of the shape or the geometry are not finite, {_some(broken)}"
            )
        elif not length.any():
            warnings.append(f"{name}: the shape is the geometry as it is, so this morph moves nothing")
    return geometry.replace(point=columns), {"moved": moved} | ({"warnings": warnings} if warnings else {})


def _has_edges(geometry: Geometry) -> bool:
    return "point" in geometry.edge and len(geometry.edge["point"]) > 0


def _face_mismatch(before: Geometry, after: Geometry, *, by_id: bool) -> str | None:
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


def _edge_mismatch(before: Geometry, after: Geometry, *, by_id: bool) -> str | None:
    left, right = before.edge["point"], after.edge["point"]
    if len(left) != len(right):
        return f"edge count differs ({len(left)} vs {len(right)})"
    if by_id:
        left, right = before.point["id"][left], after.point["id"][right]
    if not np.array_equal(left, right):
        return "edge vertex indices differ"
    return None


def _topology_mismatch(before: Geometry, after: Geometry, *, by_id: bool = False) -> str | None:
    if len(before.point["position"]) != len(after.point["position"]):
        return f"point count differs ({len(before.point['position'])} vs {len(after.point['position'])})"
    has_before, has_after = packing.has_faces(before), packing.has_faces(after)
    if has_before != has_after:
        return "one geometry has faces and the other does not"
    if has_before:
        return _face_mismatch(before, after, by_id=by_id)
    before_edges, after_edges = _has_edges(before), _has_edges(after)
    if before_edges != after_edges:
        return "one geometry has edges and the other does not"
    return _edge_mismatch(before, after, by_id=by_id) if before_edges else None


def _capture_pairs(before: Geometry, after: Geometry, match: str) -> list[tuple[int, int, int]]:
    before_ids = before.point["id"]
    before_rows = packing.rows_by_id(before_ids)

    def _topology_pairs(hint: str = "") -> list[tuple[int, int, int]]:
        mismatch = _topology_mismatch(before, after)
        if mismatch is not None:
            message = f"capture_offset (match={match!r}) requires identical topology: {mismatch}{hint}"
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

    # match == "auto": match by stable ID when all IDs and topology agree (allowing reordered rows),
    # otherwise fall back to row-for-row matching on identical topology (e.g. stripped external IDs).
    has_topo = packing.has_faces(before) or _has_edges(before)
    if (
        has_after_ids
        and before_rows.keys() == after_rows.keys()
        and _topology_mismatch(before, after, by_id=True) is None
    ):
        if not has_topo and not np.array_equal(before_ids, after.point["id"]):
            message = (
                "capture_offset (match='auto') cannot tell whether point clouds without faces or edges "
                "reordered rows with stable IDs or stripped IDs; pass match='id' only if after preserved "
                "before's point IDs, or match='topology' to match row-for-row"
            )
            raise ValueError(message)
        return [(pid, before_rows[pid][0], after_rows[pid][0]) for pid in common]
    hint = "; pass match='id' only if after preserved before's point IDs" if common else ""
    return _topology_pairs(hint)


@query(id="capture_offset")
def capture_offset(
    before: Geometry, after: Geometry, *, match: Literal["auto", "id", "topology"] = "auto"
) -> dict[str, Any]:
    """Save the difference between two shapes of a mesh, such as an edit made in Blender, to replay it with `offset`.

    Record point displacements from `before` to `after` in surface frames, with polygon fallback anchors.

    In `match="auto"` (default), requires identical face or edge topology: pairs by stable `point["id"]` when all IDs
    and topology match (including rows in a different order), or falls back to row-for-row matching when an external
    tool stripped custom point IDs (point clouds without faces or edges require explicit `match` if their ID order
    changes). Use `match="topology"` to force row-for-row matching, or `match="id"` when `after` preserved `before`'s
    point IDs across differing topologies. Returns a dict with keys `ids`, `delta`, `world`,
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
    has_faces = packing.has_faces(before)
    triangles = packing.triangles_if_any(before)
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
        "world": _offset_vectors(world, "world"),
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


class OffsetAnchors(TypedDict):
    """Where each point of an `offset` lies on a face, for when the point is gone, as `capture_offset` records it."""

    face_ids: Sequence[int] | NDArray[np.uint64]
    triangles: Sequence[int] | NDArray[np.uint32]
    barycentric: Sequence[Sequence[float]] | NDArray[np.floating[Any]]
    delta: NotRequired[Sequence[Sequence[float]] | NDArray[np.floating[Any]]]
    at: NotRequired[Sequence[Sequence[float]] | NDArray[np.floating[Any]]]


class SymmetryMap(TypedDict):
    """The twins of the points of a mesh, as `mesh.symmetry_map` returns them."""

    pairs: Sequence[tuple[int, int]] | NDArray[np.uint64]
    midline: NotRequired[Sequence[int] | NDArray[np.uint64] | None]
    axis: NotRequired[str]
    center: NotRequired[float]
    tolerance_m: NotRequired[float]
    unmatched: NotRequired[Sequence[int] | NDArray[np.uint64]]
    max_error_m: NotRequired[float]
    coverage: NotRequired[float]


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


def _offset_vectors(values: Any, name: str) -> NDArray[np.float64]:
    try:
        return np.asarray(values, dtype=np.float64).reshape(-1, 3)
    except ValueError as error:
        message = f"{name} needs one or more 3-component vectors, got {error}"
        raise ValueError(message) from error


def _parse_offset_inputs(
    geometry: Geometry, ids: Any, delta: Any, world: Any
) -> tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64] | None]:
    raw_delta = _offset_vectors(delta, "delta")
    if world is not None:
        _, world = selection.point_ids_of(geometry, ids, _offset_vectors(world, "world"), label="ids")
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
    if not packing.has_faces(geometry):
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
    anchors: OffsetAnchors | Mapping[str, Any] | None = None,
    world: Any = None,
    transport: Literal["surface", "vertex"] = "vertex",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Nudge chosen points by hand: each stable ID by its own distance in meters.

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
    ids_arr, delta_arr, world_arr = _parse_offset_inputs(geometry, ids, delta, world)
    positions = geometry.point["position"].astype(np.float64)
    triangles = packing.triangles_if_any(geometry)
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

    out, notes = move.by_deltas(geometry, deltas, transport)
    fold_report, fold_warnings = check_folds(geometry, out, folds)
    warnings.extend(fold_warnings)
    report |= {"folds": fold_report} | notes | ({"warnings": warnings} if warnings else {})
    return out, report


@register(id="place")
def place(geometry: Geometry, result: Data, *, update_normals: bool = True) -> tuple[Geometry, dict[str, Any]]:
    """Apply point positions from a solver or a measurement: `result` holds the stable `id` and `position` of each.

    Pass `result` as `Data(arrays={"id": ids, "position": positions})` where `"id"` is a 1D array of stable
    uint64 point IDs and `"position"` is a `(K, 3)` float array of world positions in metres.
    Every row of a split ID moves to that position. `moved` counts rows. IDs the geometry no longer has are
    left out and listed in the report as `missing`. When `update_normals=True`,
    local SO(3) rotations carry `point["normal"]`, `corner["normal"]`, `corner["shading_normal"]`,
    `point["outline_normal"]`, `point["curve_normal"]`, `corner["tangent"]`, `point["tangent"]`, and
    `point["morph/*"]` with the deformed pose while leaving `point["rest"]` untouched.

    >>> from kata.core.value import Data, Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[10, 20, 30])
    >>> solved = Data(arrays={"id": [10, 20], "position": [[0, 0, 0.5], [1, 0, 0.5]]})
    >>> out, report = place(g, solved)
    >>> out.point["position"][0].tolist(), report["moved"]
    ([0.0, 0.0, 0.5], 2)
    """
    missing_keys = [key for key in ("id", "position") if key not in result.arrays]
    if missing_keys:
        found = sorted(result.arrays)
        in_value = isinstance(result.value, Mapping) and any(key in result.value for key in missing_keys)
        hint = " (pass them in Data(arrays={'id': ..., 'position': ...}), not in Data.value)" if in_value else ""
        message = f"result.arrays is missing {', '.join(repr(k) for k in missing_keys)}{hint}; arrays: {found}"
        raise ValueError(message)
    ids = packing.parse_uint64_ids(result.arrays["id"], name="result.arrays['id']")
    raw_positions = result.arrays["position"]
    if raw_positions.dtype.kind not in ("i", "u", "f"):
        message = f"result.arrays['position'] must have a real numeric dtype, got {raw_positions.dtype}"
        raise TypeError(message)
    positions = np.asarray(raw_positions, dtype=np.float32)
    if positions.shape != (len(ids), _XYZ):
        message = f"result.arrays['position'] must have shape ({len(ids)}, {_XYZ}), got {positions.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(positions).all()):
        message = "result.arrays['position'] must be finite"
        raise ValueError(message)
    targets = geometry.point["id"]
    rows, matched = selection.match_ids(ids, targets)
    position = geometry.point["position"].copy()
    position[matched] = positions[rows]
    point, corner = move.turned(geometry, position) if update_normals else ({}, {})
    return geometry.replace(point={"position": position} | point, corner=corner), {
        "moved": len(rows),
        "missing": _missing(ids, np.isin(ids, targets)),
    }


def _polygon_edges(geometry: Geometry) -> NDArray[np.uint32]:
    if not packing.has_faces(geometry):
        return np.empty((0, _PAIR_COLS), dtype=np.uint32)
    return symmetry_kernel.polygon_edges(geometry.corner["point"], geometry.face["size"])


def _default_fair_radius_m(geometry: Geometry, triangles: NDArray[Any]) -> float:
    edges = relief_kernel.edge_pairs(triangles, _polygon_edges(geometry))
    return _DEFAULT_RADIUS_MULT * relief_kernel.mean_edge_length(geometry.point["position"].astype(np.float64), edges)


def _parse_fair_operator(
    geometry: Geometry, triangles: NDArray[Any], mode: str, radius_m: float | None, relax: float | None
) -> tuple[str, float, float]:
    if mode == "cotangent":
        if relax is not None:
            message = "relax is only valid when mode='uniform'; omit relax for mode='cotangent'"
            raise ValueError(message)
        radius = _default_fair_radius_m(geometry, triangles) if radius_m is None else float(radius_m)
        return mode, radius, 0.5
    if radius_m is not None:
        message = "radius_m is only valid when mode='cotangent'; omit radius_m for mode='uniform'"
        raise ValueError(message)
    relax_val = 0.5 if relax is None else relax
    return mode, 0.0, relax_val


def _around(geometry: Geometry, near: Any, widths: float) -> NDArray[np.float64]:
    """Weights of one near some points, falling to nothing at a distance along the surface in widths of these points."""
    wanted = selection.point_ids(geometry, near, allow_face_regions=isinstance(near, Mapping))
    rows, _ = selection.lookup_ids(geometry.point["id"], wanted, allow_empty=False)
    far = widths * reach.width(geometry.point["position"][rows])
    if not far > 0:
        message = "reach_widths goes by how wide the points of ids are, and these have no width; name a line around it"
        raise ValueError(message)
    fade = np.clip((far - reach.distance_along(geometry, rows)) / (far * (1 - _FULL_REACH)), 0, 1)
    return np.asarray(fade * fade * (3 - 2 * fade))


def _resolve_fair_weights(  # noqa: PLR0913
    geometry: Geometry,
    ids: str | Sequence[int] | selection.Row | selection.Selector | None,
    region: str | None,
    weights: selection.PointWeights | Mapping[str, Any] | ArrayLike | None,
    reach_widths: float | None,
    *,
    mirror: bool,
) -> tuple[NDArray[np.float32], list[int]]:
    if sum(item is not None for item in (ids, region, weights)) > 1:
        message = "give at most one of ids, region, or weights"
        raise ValueError(message)
    if region is not None:
        selection.region_face_mask(geometry, region)
        ids = {"union": [region]}
    if (reach_widths is not None or mirror) and ids is None:
        message = "reach_widths and mirror go with ids or region, such as the name of a line or face region"
        raise ValueError(message)
    sides = [ids, mesh_mirror.swap_sides(ids)] if mirror else [ids]
    if reach_widths is not None:
        return np.max([_around(geometry, side, reach_widths) for side in sides], axis=0).astype(np.float32), []
    found = [
        selection.resolve_point_weights(
            geometry,
            ids=side,
            weights=weights,
            default_all=True,
            allow_missing_ids=True,
            allow_missing_mapping=True,
            require_unique=False,
        )
        for side in sides
    ]
    dense = np.max([side for side, _ in found], axis=0).astype(np.float32)
    return dense, [point for _, missing in found for point in missing]


@register(id="fair")
def fair(  # noqa: PLR0913
    geometry: Geometry,
    *,
    radius_m: NonNegative | None = None,
    mode: Literal["cotangent", "uniform"] = "cotangent",
    relax: UnitInterval | None = None,
    ids: str | Sequence[int] | selection.Row | selection.Selector | None = None,
    region: str | None = None,
    reach_widths: Positive | None = None,
    mirror: bool = False,
    weights: selection.PointWeights | Mapping[str, Any] | ArrayLike | None = None,
    preserve_volume: UnitInterval = 0.6,
    iterations: NonNegativeInt = 1,
    boundary: Literal["fixed", "free"] = "fixed",
    transport: Literal["surface", "vertex"] = "surface",
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Smooth a mesh or surface: take out bumps, dents, ripples and noise.

    Smooth surface noise via implicit cotangent fairing or uniform 1-ring relaxation.

    In `mode="cotangent"` (default), `radius_m` sets the implicit smoothing length scale in meters (defaulting to
    `1.5` times the mean polygon edge length, as in `shape.capture_relief`). In `mode="uniform"`, each iteration
    applies a simultaneous Jacobi step of factor `relax` (default `0.5`, in `[0, 1]`) toward the average of
    original polygon 1-ring neighbors (without triangulation diagonals).
    Passing `radius_m` with `mode="uniform"` or `relax` with `mode="cotangent"` raises `ValueError`. When
    `preserve_volume > 0`, a second pass restores low-frequency volume in both modes. In `mode="uniform"`,
    `solver_iters` records the explicit iteration count and `solver_residual` is `0.0`.

    In `ids`, use `{"exclude": ["rim"]}` for all except a line, landmark or face region. Start from a
    subset with `{"union": ["a", "b"], "exclude": [12]}` or `{"intersect": ["a", "b"]}`. Each list takes
    names, IDs, groups of IDs or nested selectors, resolved on the current geometry. `mirror=True` takes those of
    the other side too, by the `.L` and `.R` in names.

    With `reach_widths`, the surface around `ids` or `region` is smoothed as well, in full near them and less
    farther off, up to that many times the width of the selected region. So a shoulder or a hip is made round in a
    pose, for `skin.skin_correctives`: `fair(posed, mode="uniform", iterations=30, ids="arm_top.L", reach_widths=1.6)`.

    Give at most one of `ids` (stable point IDs or names of lines and landmarks, weighted at 1), `region` (a face
    region name, weighted at 1), or `weights` (`{ids, weights}` as returned by `soft_select`, or a dense 1D array of
    length N in `[0, 1]`); omit all three to fair the whole geometry. Welds UV seams before solving so split seams
    never tear, preserves `morph/*`, `corner["normal"]`, and soft-body `point["rest"]`, and reports moved/active
    counts, volume delta, solver stats, missing IDs, and folds.
    For a subdivision cage whose smooth surface has to lose its dents while named lines stay, use `surface.subd_fair`.
    See also: `sculpt.sculpt`.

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
    triangles = packing.triangles_if_any(geometry)
    fair_mode, radius, relax_f = _parse_fair_operator(geometry, triangles, mode, radius_m, relax)
    dense_w, missing = _resolve_fair_weights(geometry, ids, region, weights, reach_widths, mirror=mirror)
    warnings: list[str] = []
    if missing:
        warnings.append(f"{len(missing)} selected point(s) no longer exist; see report['missing']")

    polygon_sizes = geometry.face["size"] if packing.has_faces(geometry) else None
    deltas_f32, stats = native.fair(
        geometry.point["position"],
        triangles,
        dense_w,
        radius_m=radius,
        mode=fair_mode,
        relax=relax_f,
        polygon_sizes=polygon_sizes,
        preserve_volume=preserve_volume,
        iterations=iterations,
        fix_boundary=boundary == "fixed",
    )
    report: dict[str, Any] = {**stats, "missing": missing}
    explicit_zero = (fair_mode == "cotangent" and radius_m == 0.0) or (fair_mode == "uniform" and relax_f == 0.0)
    if stats["active"] == 0 and not explicit_zero and iterations > 0:
        if not packing.has_faces(geometry):
            warnings.append("geometry has no faces, so fair moved nothing (fair smooths polygon meshes)")
        elif fair_mode == "cotangent" and radius == 0.0:
            warnings.append(
                "default radius_m is 0 because the mesh has no positive-length polygon edges, so fair moved nothing"
            )
        else:
            warnings.append("fair selected no free vertices")
    if stats["moved"] == 0 or not deltas_f32.any():
        return geometry, report | ({"warnings": warnings} if warnings else {})

    out, notes = move.by_deltas(geometry, deltas_f32.astype(np.float64), transport)
    fold_report, fold_warnings = check_folds(geometry, out, folds)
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
        pair_center = real(pairs["center"], "pairs['center']")
        if not math.isclose(pair_center, center_val, rel_tol=0.0, abs_tol=_CENTER_MATCH_TOL):
            message = f"pairs center {pair_center!r} does not match center {center_val!r}"
            raise ValueError(message)


def _extract_pair_and_mid_ids(
    pairs: Mapping[str, Any] | ArrayLike,
    axis: str,
    center_val: float,
) -> tuple[NDArray[np.uint64], NDArray[np.uint64] | None]:
    if isinstance(pairs, Mapping):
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
            edges=_polygon_edges(geometry) if packing.has_faces(geometry) else None,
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
        rule = transfer.rule("point", key)
        if rule.get("space") == "vector":
            point_updates[key] = symmetry_kernel.symmetrize_vectors(arr, spec, unit=False)
        elif rule.get("transform") == "normal":
            point_updates[key] = symmetry_kernel.symmetrize_vectors(arr, spec, unit=True)

    corner_updates: dict[str, Any] = {}
    if "point" in geometry.corner:
        face_sizes = geometry.face.get("size", ())
        for key, arr in geometry.corner.items():
            if transfer.rule("corner", key).get("transform") == "normal":
                corner_updates[key] = symmetry_kernel.symmetrize_corner_normals(
                    arr, geometry.corner["point"], face_sizes, old_pos, spec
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


def _symmetrize_warning(
    counts: tuple[int, int, int],
    *,
    has_targets: bool,
    pairs: Mapping[str, Any] | ArrayLike | None,
    plane: tuple[str, float, float],
) -> str:
    unmatched, active, total = counts
    axis, center, tolerance_m = plane
    noun = "selected point(s)" if active < total else "point(s)"
    if pairs is None:
        return (
            f"{unmatched} of {active} {noun} were unmatched within tolerance_m={tolerance_m:g} "
            f"about {axis}={center:g}; raise tolerance_m, set center, or pass pairs from mesh.symmetry_map"
        )
    if isinstance(pairs, Mapping) and pairs.get("midline") is not None:
        if not has_targets:
            return (
                f"{unmatched} of {active} {noun} were left unmatched (pairs and pairs['midline'] are empty); "
                "set center or tolerance_m in mesh.symmetry_map"
            )
        return f"{unmatched} of {active} {noun} were left unmatched (not in pairs or pairs['midline'])"
    if not has_targets:
        return (
            f"{unmatched} of {active} {noun} were left unmatched (pairs is empty and no midline points were within "
            f"tolerance_m={tolerance_m:g} about {axis}={center:g}); set center or tolerance_m in mesh.symmetry_map"
        )
    return (
        f"{unmatched} of {active} {noun} were left unmatched (not in pairs or midline within "
        f"tolerance_m={tolerance_m:g}); pass pairs from mesh.symmetry_map or raise tolerance_m"
    )


@register(id="symmetrize", point_sources=_symmetrize_sources)
def symmetrize(  # noqa: PLR0913
    geometry: Geometry,
    *,
    axis: Literal["x", "y", "z"] = "x",
    center: Finite = 0.0,
    source: Literal["average", "positive", "negative"] = "average",
    blend: UnitInterval = 1.0,
    tolerance_m: Positive = 1e-4,
    pairs: SymmetryMap | Mapping[str, Any] | ArrayLike | None = None,
    ids: str | Sequence[int] | selection.Selector | None = None,
    region: str | None = None,
    weights: selection.PointWeights | Mapping[str, Any] | ArrayLike | None = None,
    update_rest: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Make a mesh symmetric: both sides become the same, for positions, normals, morphs and the rest shape.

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
    dense_w, _ = selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
    pair_rows, midline_rows = _resolve_symmetry_rows(geometry, pairs, (axis, col, center, tolerance_m))
    n_pts = len(geometry.point["id"])
    unmatched_count = n_pts - _PAIR_COLS * len(pair_rows) - len(midline_rows)
    eff_weights = blend * dense_w
    has_targets = len(pair_rows) > 0 or len(midline_rows) > 0
    matched_mask = np.zeros(n_pts, dtype=bool)
    if len(pair_rows) > 0:
        matched_mask[pair_rows.reshape(-1)] = True
    if len(midline_rows) > 0:
        matched_mask[midline_rows] = True
    active_mask = eff_weights > 0.0
    active_unmatched = int((active_mask & ~matched_mask).sum())
    warnings: list[str] = []
    if active_unmatched > 0:
        warnings.append(
            _symmetrize_warning(
                (active_unmatched, int(active_mask.sum()), n_pts),
                has_targets=has_targets,
                pairs=pairs,
                plane=(axis, center, tolerance_m),
            )
        )
    old_pos = geometry.point["position"]
    warn_entry: dict[str, Any] = {"warnings": warnings} if warnings else {}

    if n_pts == 0 or blend == 0.0 or not has_targets or not bool((eff_weights > 0.0).any()):
        residual = symmetry_kernel.symmetry_residual(old_pos, pair_rows, midline_rows, col=col, center=center)
        return geometry, {
            "paired": len(pair_rows),
            "midline": len(midline_rows),
            "unmatched": unmatched_count,
            "moved": 0,
            "max_delta_m": 0.0,
            "residual_error_m": residual,
        } | warn_entry

    spec = symmetry_kernel.SymmetrySpec(pair_rows, midline_rows, eff_weights, col, center, source)
    out, new_pos = _symmetrize_attributes(geometry, spec, update_rest=bool(update_rest))
    deltas = np.linalg.norm(new_pos.astype(np.float64) - old_pos.astype(np.float64), axis=1)
    moved = int(np.any(new_pos != old_pos, axis=1).sum())
    residual = symmetry_kernel.symmetry_residual(new_pos, pair_rows, midline_rows, col=col, center=center)
    return out, {
        "paired": len(pair_rows),
        "midline": len(midline_rows),
        "unmatched": unmatched_count,
        "moved": moved,
        "max_delta_m": float(deltas.max()),
        "residual_error_m": residual,
    } | warn_entry


_RELIEF_KIND = "relief"
_RELIEF_VERSION = 1
_RELIEF_FRAMES = frozenset({"tangent", "normal", "world"})
_DEFAULT_RADIUS_MULT = 1.5
_RELIEF_DEFAULT_SMOOTH_ITERS = 2
_RELIEF_MM_PER_M = 1000.0
_VEC3_SHAPE = (3,)


def _finite_positions(geometry: Geometry, label: str) -> NDArray[np.float64]:
    if "position" not in geometry.point or "id" not in geometry.point:
        message = f"{label} requires point['position'] and stable point['id']"
        raise ValueError(message)
    pos = np.asarray(geometry.point["position"], dtype=np.float64)
    if pos.ndim != _PAIR_NDIM or pos.shape[1] != _XYZ:
        message = f"{label} point['position'] must have shape (N, 3), got {pos.shape}"
        raise ValueError(message)
    if not bool(np.isfinite(pos).all()):
        message = f"{label} positions must be finite"
        raise ValueError(message)
    return pos


def _relief_mesh(geometry: Geometry, base: NDArray[np.float64] | None = None) -> relief_kernel.ReliefMesh:
    positions = _finite_positions(geometry, "geometry")
    triangles = packing.triangles_if_any(geometry).astype(np.int64)
    order = None
    if packing.has_faces(geometry):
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


@register(id="capture_relief", parallel=True)
def capture_relief(  # noqa: PLR0913
    geometry: Geometry,
    base: Geometry | None = None,
    *,
    radius_m: NonNegative | None = None,
    smooth_iters: NonNegativeInt | None = None,
    preserve_volume: UnitInterval = 1.0,
    boundary: Literal["fixed", "free"] = "fixed",
    ids: str | Sequence[int] | selection.Selector | None = None,
    region: str | None = None,
    weights: selection.PointWeights | Mapping[str, Any] | ArrayLike | None = None,
    frame: Literal["tangent", "normal", "world"] = "tangent",
) -> tuple[Data, dict[str, Any]]:
    """Save the fine detail of a surface, such as wrinkles or carving, to put it back once the shape has changed.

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
    if base is not None and not isinstance(base, Geometry):
        message = f"base must be a Geometry or None, got {type(base).__name__}"
        raise TypeError(message)
    if base is not None and (radius_m is not None or smooth_iters is not None):
        message = "pass either base or smoothing parameters (radius_m / smooth_iters), not both"
        raise ValueError(message)
    explicit = _matched_base(geometry, base) if base is not None else None
    mesh = _relief_mesh(geometry, explicit)
    dense, _ = selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
    settings: dict[str, Any] = {"vertices": len(mesh.positions), "frame": frame, "source": "base"}
    if explicit is not None:
        base_pos = explicit
    else:
        if len(mesh.positions) and not packing.has_faces(geometry):
            message = "capture_relief without base requires a mesh with faces"
            raise ValueError(message)
        if radius_m is None:
            edges = relief_kernel.edge_pairs(mesh.triangles, mesh.polygon_edges)
            radius_m = _DEFAULT_RADIUS_MULT * relief_kernel.mean_edge_length(mesh.positions, edges)
        iters = _RELIEF_DEFAULT_SMOOTH_ITERS if smooth_iters is None else smooth_iters
        settings.update(source="fair", radius_m=radius_m, smooth_iters=iters, preserve_volume=preserve_volume)
        base_pos = mesh.positions
        if len(base_pos):
            deltas, _ = native.fair(
                geometry.point["position"],
                mesh.triangles.astype(np.uint32),
                dense.astype(np.float32),
                radius_m=radius_m,
                polygon_sizes=geometry.face["size"],
                preserve_volume=preserve_volume,
                iterations=iters,
                fix_boundary=boundary == "fixed",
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
    if isinstance(raw, str | bytes | bytearray) or contains_bool(raw):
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
        corners = geometry.point["position"][packing.triangles_if_any(geometry)[row]].astype(np.float64)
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
    weight: Finite = 1.0,
    ids: str | Sequence[int] | selection.Selector | None = None,
    region: str | None = None,
    weights: selection.PointWeights | Mapping[str, Any] | ArrayLike | None = None,
    scale_mode: Literal["preserve", "proportional"] = "preserve",
    anchor_from: int | str | ArrayLike | None = None,
    anchor_to: int | str | ArrayLike | None = None,
    displacement: ArrayLike | None = None,
    transport: Literal["geodesic"] | None = None,
    folds: Mapping[str, float] | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Put the fine detail saved by `capture_relief` back on the mesh after its shape has changed.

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
    mesh = _relief_mesh(geometry)
    shift = _resolve_shift_query(geometry, (anchor_from, anchor_to, displacement), transport)
    dense, _ = selection.resolve_point_weights(geometry, ids=ids, region=region, weights=weights)
    deltas, report = relief_transport.evaluate_relief(
        mesh, parsed, scale_mode=scale_mode, shift=shift, geodesic_distance=native.heat_distance
    )
    deltas *= (weight * dense)[:, None]
    requested = np.linalg.norm(deltas, axis=1) > relief_kernel.RELIEF_ACTIVE_EPS
    surface = _ordered_corners(geometry, mesh.corner_order)
    out, notes = move.by_deltas(surface, deltas, "surface") if requested.any() else (surface, {})
    active, stats = _relief_stats(out.point["position"] - mesh.positions)
    report.update(stats, weight=weight, applied=int(active.sum()))
    if not active.any():
        if requested.any():
            report["warnings"].append("all requested offsets were below position storage precision")
        return geometry, report

    report["folds"], fold_warnings = check_folds(surface, out, folds)
    report["warnings"].extend(fold_warnings)
    if mesh.corner_order is not None:
        out = _ordered_corners(out, np.argsort(mesh.corner_order))
    return out, notes | report
