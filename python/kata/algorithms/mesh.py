"""Mesh geometry steps (weld, mirror, combine, extract_faces, tag_region, set_deliver and others) and queries."""

import functools
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection, transfer
from kata.core.algorithm import query, register
from kata.core.value import Data, Geometry, Skeleton
from kata.kernels import native
from kata.kernels import symmetry as symmetry_kernel
from kata.kernels.mesh import assemble as mesh_assemble
from kata.kernels.mesh import cap as mesh_cap
from kata.kernels.mesh import combine as mesh_combine
from kata.kernels.mesh import cull as mesh_cull
from kata.kernels.mesh import extract as mesh_extract
from kata.kernels.mesh import locate as mesh_locate
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.mesh import queries as mesh_queries
from kata.kernels.mesh import seam as mesh_seam
from kata.kernels.mesh import seam_sync as mesh_seam_sync
from kata.kernels.mesh import topology as mesh_topology

TRIANGLE = mesh_topology.TRIANGLE
_XYZ = 3
_FEW = 8
# How much `locate` shows of what is round a patch, in sizes of it.
_SEEN = 3.0
# Length of a sum of unit normals from which it says a way.
_EVEN = 1e-3
_CULL_MODES = frozenset({"visibility", "rays", "inside"})
_DEFAULT_VISIBILITY_CONE_DEG = 70.0
_MAX_CONE_DEG = 90.0


def _tables(geometry: Geometry) -> mesh_topology.MeshTables:
    return mesh_topology.MeshTables(geometry.point, geometry.corner, geometry.face, geometry.edge, geometry.whole)


def _triangles_and_faces(geometry: Geometry) -> tuple[NDArray[Any], NDArray[np.intp]]:
    return packing.triangles(geometry), packing.triangle_faces(geometry)


def _triangle_face_ids(geometry: Geometry) -> NDArray[np.uint64]:
    ids: NDArray[np.uint64] = geometry.face["id"][packing.triangle_faces(geometry)]
    return ids


def _seam_mesh(geometry: Geometry) -> mesh_seam.SeamMesh:
    return mesh_seam.SeamMesh(
        geometry.point,
        geometry.corner,
        geometry.face,
        geometry.edge,
        geometry.whole,
        functools.partial(_triangles_and_faces, geometry),
    )


def _eval_subd_boundary(geometry: Geometry, level: int) -> tuple[NDArray[Any], list[list[int]]]:
    edge = (
        {"point": geometry.edge["point"], "crease": geometry.edge["crease"]}
        if "point" in geometry.edge and "crease" in geometry.edge
        else {}
    )
    point = {k: geometry.point[k] for k in ("id", "position", "corner_sharpness") if k in geometry.point}
    cage = Geometry(
        point=point,
        corner={"point": geometry.corner["point"]},
        face={"id": geometry.face["id"], "size": geometry.face["size"]},
        edge=edge,
    )
    raw, _ = native.subd_evaluate(packing.from_geometry(cage), level, derivatives=False)
    subd = packing.to_geometry(raw)
    return subd.point["position"], mesh_topology.polygon_boundary_loops(
        mesh_topology.polygon_faces(subd.corner, subd.face)
    )


def _resolve_loop(geometry: Geometry, given: str | ArrayLike, label: str) -> list[int]:
    ids, _ = selection.chain_ids(geometry, given, label=label)
    wanted = packing.parse_uint64_ids(ids, name=label).tolist()
    return mesh_seam.resolve_point_loop(packing.rows_by_id(geometry.point["id"]), wanted, label)


@register(id="weld")
def weld(geometry: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Merge points with equal positions into the first of them, to close seams that only look closed.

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
    changes, differing, n_kept = mesh_topology.weld_tables(_tables(geometry), first)
    out = geometry.replace(**changes)
    tri = packing.triangles(out)
    degenerate = int(((tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])).sum())
    return out, {"vertices": [len(first), n_kept], "differing": differing, "degenerate_faces": degenerate}


@register(id="flip_caps")
def flip_caps(geometry: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Flip outer edges of interior three-face caps until none remain or caps repeat.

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
    report = mesh_topology.flip_caps_report(geometry.point["id"], raw)
    corner = mesh_topology.remap_flipped_corners(geometry.corner, triangles, raw["faces"])
    return geometry.replace(corner=corner), report


@register(id="flip_faces")
def flip_faces(
    geometry: Geometry, *, faces: str | Sequence[int] | NDArray[np.uint64] | None = None
) -> tuple[Geometry, dict[str, Any]]:
    """Turn faces over, so that they look the other way: reverse their winding and flip their normals.

    For a part that `kata.render` says turns inward, or a piece that was made with its rows or sections the other way
    round. `faces` are stable IDs or names of regions; without it every face turns. Shape, IDs, names, UVs and morphs
    stay. A tangent keeps its direction and changes its handedness. The report has `faces`, how many turned.
    See also: `mirror`, which turns faces as it reflects them, and `flip_caps`, which moves edges.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> over, report = flip_faces(g)
    >>> over.corner["point"].tolist(), report
    ([0, 3, 2, 1], {'faces': 1})
    """
    if "size" not in geometry.face or not len(geometry.face["size"]):
        message = "flip_faces needs a geometry with faces"
        raise ValueError(message)
    turned = np.ones(len(geometry.face["id"]), dtype=bool)
    if faces is not None:
        turned[:] = False
        rows, _ = selection.lookup_ids(
            geometry.face["id"], selection.face_ids(geometry, faces), name="faces", label="face", allow_empty=False
        )
        turned[rows] = True
    changes = mesh_mirror.flip_tables(_tables(geometry), turned)
    return geometry.replace(**changes), {"faces": int(turned.sum())}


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
    return packing.to_geometry(mesh_topology.sheets_pack_dict(built)), {"charts": built["charts"]}


@query(id="vertex_normals")
def vertex_normals(geometry: Geometry) -> NDArray[np.float32]:
    """Smooth unit vertex normals (meshoptimizer), averaged across equal-position seams.

    See also: `shading.recompute_normals`, `shading.transfer_proxy_normals`, `shading.outline_normals`.
    """
    return native.vertex_normals(geometry.point["position"], packing.triangles(geometry))


@query(id="boundary_loops")
def boundary_loops(geometry: Geometry) -> list[NDArray[np.uint64]]:
    """Ordered stable point IDs of each closed open-boundary loop. UV seams are not boundaries.

    Merges equal positions first and names each merged point by its first row. Loops pass directly to `seam_check`
    and `seam_sync`; use `packing.id_rows(geometry.point["id"], loop)` to index point columns.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[70, 80, 90])
    >>> [loop.tolist() for loop in boundary_loops(g)]
    [[70, 80, 90]]
    """
    loops = native.boundary_loops(geometry.point["position"], packing.triangles(geometry))
    return [geometry.point["id"][rows] for rows in loops]


@query(id="locate")
def locate(geometry: Geometry, faces: str | Sequence[int | str] | ArrayLike) -> list[dict[str, Any]]:
    """Tell which place of the model faces are, and how to look at it: for the IDs a report or a query gives.

    `faces` are stable IDs, as in `folded_face_ids` of `surface.subd_fit` or from `intersecting_faces`, or names of
    face regions. The result has one entry for each patch of faces that touch, the largest first:

    - `faces`, their IDs, and `size_m`, how far the patch reaches across;
    - `regions`, the names of the face regions it is in, and `lines`, the nearest named lines and how far they are in
      metres, 0 where they pass through it;
    - `position`, its middle, which the front view of `kata.render` with a `grid` shows at `(x, y)` in millimetres;
    - `camera`, for `kata.render(values, place["camera"])`, which looks at the patch with some of its surroundings from
      where it shows best, and `shown`, how much of it that shows, from 0 to 1;
    - `cut_away`, None, or for a place that shows from nowhere outside, such as one inside a closed mouth, the `regions`
      and `lines` that are in the way. The camera then has a `near` that cuts the surface open just before the
      patch, or through the middle of one that closes round on itself, such as a whole mouth. At most half of
      such a patch shows: give its faces in parts to see all of it.

    Only `geometry` itself is looked past. Leave out other parts that cover the place with `look={"only": [slot]}`.
    See also: `Picture.pick`, the way back from a picture.

    >>> from kata.core.value import Geometry
    >>> corners = [[x, y, 0] for y in (0, 1) for x in range(4)]
    >>> strip = Geometry.polygons(corners, [[x, x + 1, x + 5, x + 4] for x in range(3)], 4)
    >>> strip = strip.replace(face={"region/end": [False, False, True]})
    >>> [(place["faces"], place["regions"], place["position"]) for place in locate(strip, strip.face["id"][[0, 2]])]
    [([0], [], [0.5, 0.5, 0.0]), ([2], ['end'], [2.5, 0.5, 0.0])]
    """
    ids = np.unique(np.asarray(selection.face_ids(geometry, faces), dtype=np.uint64))
    rows, found = selection.match_ids(geometry.face["id"], ids)
    if not found.all():
        message = f"no face has the ID {ids[~found].tolist()}; give IDs of this geometry, not rows"
        raise ValueError(message)
    corners = selection.corner_points(geometry, rows)
    normals = vertex_normals(geometry)
    surface = mesh_locate.Surface(
        geometry.point["position"], geometry.face, geometry.edge, *_triangles_and_faces(geometry)
    )
    patches = [rows[patch] for patch in mesh_locate.patches(corners)]
    straight = []
    for patch in patches:
        points = np.unique(np.concatenate(selection.corner_points(geometry, patch)))
        toward = normals[points].sum(axis=0, dtype=np.float64)
        # The two sides of a flat fold face opposite ways and leave none.
        straight.append(toward / length if (length := np.linalg.norm(toward)) > _EVEN else np.array([0.0, 0.0, 1.0]))
    places = []
    for patch, look in zip(patches, mesh_locate.looks(surface, patches, straight), strict=True):
        at = geometry.point["position"][np.concatenate(selection.corner_points(geometry, patch))].astype(np.float64)
        middle, size = (at.min(axis=0) + at.max(axis=0)) / 2, float(np.linalg.norm(np.ptp(at, axis=0)))
        camera = {
            "look_at": middle.tolist(),
            "position": (middle + look.toward * _SEEN * size).tolist(),
            "height": _SEEN * size,
        }
        if look.cut_m is not None:
            camera["near"] = _SEEN * size - look.cut_m
        places.append(
            {
                "faces": geometry.face["id"][patch].tolist(),
                **mesh_locate.names(surface, patch),
                "position": middle.tolist(),
                "size_m": size,
                "camera": camera,
                "shown": look.shown,
                "cut_away": None if look.cut_m is None else mesh_locate.names(surface, look.cut_away),
            }
        )
    return places


@query(id="intersecting_faces")
def intersecting_faces(
    a: Geometry, b: Geometry | None = None, *, touch: float | None = None
) -> dict[str, NDArray[np.uint64]]:
    """Where a surface passes through itself, or through `b`: pairs of stable face IDs, each pair once.

    `crossing` has the pairs that reach more than `touch` metres into each other, and `touching` the others. Give the
    IDs to `locate` to learn which place of the model they are and to see it.

    >>> from kata.core.value import Geometry
    >>> a = Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2], face_ids=[7])
    >>> b = Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2], face_ids=[9])
    >>> intersecting_faces(a, b)["crossing"].tolist()
    [[7, 9]]
    """
    second = () if b is None else (b.point["position"], packing.triangles(b))
    raw = native.intersecting_faces(a.point["position"], packing.triangles(a), *second, touch=touch)
    return mesh_queries.face_pairs(
        raw, _triangle_face_ids(a), _triangle_face_ids(a if b is None else b), self_mode=b is None
    )


@query(id="intersecting_pairs")
def intersecting_pairs(  # noqa: PLR0913
    geometries: Mapping[str, Geometry],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    self_check: bool = False,
    touch: float | None = None,
    detail: bool = False,
    max_pairs: int = 32,
) -> dict[str, Any]:
    """Batched triangle intersection checks across named geometries, building each BVH once in parallel.

    When `pairs` is None, checks every unique unordered pair `(a, b)` in sorted key order (plus `(a, a)` for each
    geometry when `self_check=True`). Explicit `pairs` may also include self-pairs `(a, a)`. Returns only pairs
    with at least one crossing or touching hit, with `crossing` and `touching` pairs of stable face IDs as from
    `intersecting_faces`. Set `detail=True` to include `units` (`"m"`), `tolerance_m`, and per-pair
    `classification` (`"crossing"` or `"touching"`), `min_distance_m`, `max_penetration_m`, and sample
    deepest-first `face_pairs` / `triangle_pairs` capped at `max_pairs`.

    >>> from kata.core.value import Geometry
    >>> a = Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2])
    >>> b = Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2])
    >>> c = Geometry.polygons([[5, 0, 0], [6, 0, 0], [5, 1, 0]], [0, 1, 2])
    >>> res = intersecting_pairs({"a": a, "b": b, "c": c}, touch=0.01)
    >>> list(res["pairs"]), res["pairs"][("a", "b")]["crossing"].tolist()
    ([('a', 'b')], [[0, 0]])
    """
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or max_pairs < 0:
        message = f"max_pairs must be a non-negative integer, got {max_pairs!r}"
        raise ValueError(message)
    names = sorted(geometries)
    for name in names:
        geom = geometries[name]
        if not isinstance(geom, Geometry):
            message = f"geometries[{name!r}] must be a Geometry, got {type(geom).__name__}"
            raise TypeError(message)
    pair_indices = mesh_queries.resolve_intersecting_pair_indices(names, pairs, self_check=self_check)
    if not pair_indices:
        if detail:
            _, tolerance_m = native.intersecting_pairs_detailed([], [], touch=touch)
            return {
                "pairs": {},
                "checked": 0,
                "crossing": 0,
                "touching": 0,
                "units": "m",
                "tolerance_m": tolerance_m,
            }
        return {"pairs": {}, "checked": 0, "crossing": 0, "touching": 0}
    mesh_inputs = [(geometries[name].point["position"], packing.triangles(geometries[name])) for name in names]
    tri_face_ids = {row: _triangle_face_ids(geometries[name]) for row, name in enumerate(names)}
    if not detail:
        raw_hits = native.intersecting_pairs(mesh_inputs, pair_indices, touch=touch)
        return mesh_queries.aggregate_pair_hits(names, raw_hits, tri_face_ids, len(pair_indices))
    detailed_hits, tolerance_m = native.intersecting_pairs_detailed(mesh_inputs, pair_indices, touch=touch)
    return mesh_queries.aggregate_detailed_pair_hits(
        names,
        detailed_hits,
        tri_face_ids,
        len(pair_indices),
        tolerance_m=tolerance_m,
        max_pairs=max_pairs,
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
    """Shoot rays `(origins, directions)` at a surface, or at one `face["region/<name>"]`, and say where they hit.

    The result has a row per hit, the nearest of each ray or with `all_hits` every one: `ray`, the row of the ray,
    `point`, the XYZ, `distance`, `normal`, and the place as `triangle`, a row of `packing.triangles(geometry)`, with
    its `barycentric` weights. `packing.triangle_faces(geometry)[triangle]` is the polygon. A ray that misses has none.
    See also: `skin.closest_points`, which names them alike, and `Picture.points_at`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> hit = ray_hits(g, [[0.2, 0.2, 1], [2, 2, 1]], [[0, 0, -1], [0, 0, -1]])
    >>> hit["ray"].tolist(), hit["distance"].tolist(), hit["triangle"].tolist()
    ([0], [1.0], [0])
    """
    subset = None if region is None else selection.region_triangles(geometry, region)
    return native.ray_hits(
        geometry.point["position"],
        packing.triangles(geometry),
        origins,
        directions,
        subset=subset,
        all_hits=all_hits,
    )


@query(id="seam_check")
def seam_check(  # noqa: PLR0913
    a: Geometry,
    b: Geometry,
    *,
    loop_a: str | ArrayLike | None = None,
    loop_b: str | ArrayLike | None = None,
    tolerance_m: float = 1e-5,
    check_subd: bool = False,
    partial: bool = False,
    expected_open_loops: int | None = None,
) -> dict[str, Any]:
    """Validate two open polygon geometries across an open boundary interface before welding.

    Extracts open polygon boundary loops when `loop_a` or `loop_b` is omitted, aligns full closed loops by
    default (`partial=False`), or inspects shared partial boundary chains when `partial=True` (for example a
    mirrored half-mesh with an open rim). Explicit loops are names of lines, or ordered stable point IDs as
    `boundary_loops` returns.
    Checks positions, normals, UVs, joint-name skin weights, simulated weld topology (including `expected_open_loops`
    when provided), and optional Catmull-Clark boundary agreement.

    Loops whose counts differ by an integer factor (such as `30v` and `120v`) are compared at subdivision parity, as
    `seam_sync` aligns them: the fine loop's vertices against the coarse loop's Catmull-Clark limit curve, with
    `corner_sharpness` and creases applied. `check_subd=True` then measures the subdivided coarse surface against the
    fine cage, not against a further subdivided fine part. `uv_gap`, `uv_oriented` and `seam_valences` are `None` there.
    Any other count mismatch is incompatible.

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
    explicit_loops = (
        None if loop_a is None else functools.partial(_resolve_loop, a, loop_a, "loop_a"),
        None if loop_b is None else functools.partial(_resolve_loop, b, loop_b, "loop_b"),
    )
    subd_evaluators = (
        (functools.partial(_eval_subd_boundary, a), functools.partial(_eval_subd_boundary, b)) if check_subd else None
    )
    options = mesh_seam.SeamOptions(
        explicit_loops=explicit_loops,
        tolerance_m=tolerance_m,
        subd_evaluators=subd_evaluators,
        partial=partial,
        expected_open_loops=expected_open_loops,
    )
    return mesh_seam.check_seam(_seam_mesh(a), _seam_mesh(b), options)


@register(id="seam_sync")
def seam_sync(  # noqa: PLR0913
    source: Geometry,
    target: Geometry,
    *,
    source_loop: str | ArrayLike | None = None,
    target_loop: str | ArrayLike | None = None,
    sync_position: bool = True,
    position_blend: float = 1.0,
    sync_normal: bool = True,
    sync_outline_normal: bool = True,
    sync_skin: bool = True,
    pin_morphs: bool = True,
    transition_rings: int = 1,
    max_distance_m: float = 0.02,
) -> tuple[Geometry, dict[str, Any]]:
    """Fit the open border of `target` to that of `source`, closing the gap at a neck or wrist; no point or ID changes.

    Performs one-sided synchronization (leaving `source` untouched): automatically pairs the closest open boundary
    loops (or uses `source_loop` / `target_loop`, each a named line or ordered stable point IDs), supporting exact 1:1
    vertex-count parity and integer subdivision parity (such as `30v <-> 120v`) evaluated along the smooth closed
    Catmull-Clark limit curve of `source`, including its `corner_sharpness` and creases. Optionally blends boundary
    positions (`position_blend`, updating `point["rest"]` consistently when present) and gives the seam the
    `point["corner_sharpness"]` that pins `source`'s boundary, including creases that end on it. That sharpness drops by
    one per subdivision level at a finer target and is cleared where `source` has none. A target whose vertex count is
    not `source`'s times a power of two (such as `30v -> 90v`) has no matching level and keeps its own sharpness. A
    coarser target takes matching `source` vertices as its control points, so its limit curve runs slightly inside
    `source`'s loop. Sharpness above the subdivision maximum is a hard corner that the curve passes through and that
    never decays, but `subd_evaluate` and `check_subd` refuse it. Pins seam `point["morph/*"]` deltas
    (`pin_morphs=True`) with smooth transition-ring ramp-in, adopts `source`'s boundary normals into
    `corner["normal"]` (and `corner["shading_normal"]` when present on either mesh) and `point["outline_normal"]`
    with smooth `transition_rings` interior falloff, and synchronizes normalized `(skin_joint, skin_weight)` rows.

    >>> from kata.core.value import Geometry
    >>> a = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> b = Geometry.polygons(
    ...     [[0, 1.005, 0], [1, 1.005, 0], [1, 1.005, 1], [0, 1.005, 1], [0, 2, 0], [1, 2, 0], [1, 2, 1], [0, 2, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> synced, report = seam_sync(a, b)
    >>> report["matched_vertices"], round(report["max_gap_after_m"], 6)
    (4, 0.0)
    """
    explicit_loops = (
        None if source_loop is None else functools.partial(_resolve_loop, source, source_loop, "source_loop"),
        None if target_loop is None else functools.partial(_resolve_loop, target, target_loop, "target_loop"),
    )
    options = mesh_seam_sync.SeamSyncOptions(
        explicit_loops=explicit_loops,
        sync_position=sync_position,
        position_blend=position_blend,
        sync_normal=sync_normal,
        sync_outline_normal=sync_outline_normal,
        sync_skin=sync_skin,
        pin_morphs=pin_morphs,
        transition_rings=transition_rings,
        max_distance_m=max_distance_m,
    )
    changes, report = mesh_seam_sync.sync_seam(_seam_mesh(source), _seam_mesh(target), options)
    return (target.replace(**changes) if changes else target), report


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

    Takes the pairs of `intersecting_faces` on both and partitions `crossing` and `touching` into `introduced`,
    `resolved`, and `inherited`.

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
    return mesh_queries.diff_face_pairs(
        intersecting_faces(before_a, before_b, touch=touch),
        intersecting_faces(after_a, after_b, touch=touch),
        self_mode=before_b is None,
    )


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
    changes, report = mesh_cap.cap_holes_tables(_tables(geometry), region=region)
    return (geometry, report) if changes is None else (geometry.replace(**changes), report)


def _mirror_drivers(drivers: Data) -> Data:
    given = drivers.value
    if not isinstance(given, Mapping) or not all(isinstance(d, Mapping) and "source" in d for d in given.values()):
        message = (
            "of plain data, mirror takes the drivers of rig.twist_chain, {joint: {source, weight, roll}}; for a pose, "
            "pose one side and mirror that skeleton"
        )
        raise ValueError(message)
    # A roll is a share of the source's own, about the same local axis, so only the names change.
    swap = mesh_mirror.swap_side_name
    return Data({swap(name): {**driver, "source": swap(driver["source"])} for name, driver in given.items()})


def _names(value: Geometry | Skeleton | Data) -> list[str]:
    """The names in a value that can say a side."""
    if isinstance(value, Skeleton):
        return list(value.names)
    if isinstance(value, Data):
        return list(value.value) if isinstance(value.value, Mapping) else []
    columns = [*value.point, *value.face, *value.edge]
    named = [column.partition("/")[2] for column in columns if column.startswith(("morph/", "region/"))]
    return [*value.whole.get("joints", ()), *value.whole.get("landmarks", ()), *named]


@register(id="mirror")
def mirror(
    geometry: Geometry | Skeleton | Data,
    *,
    axis: Literal["x", "y", "z"] = "x",
    uv_mode: Literal["flip", "offset_u", "keep"] = "flip",
    swap_sides: bool = True,
) -> tuple[Geometry | Skeleton | Data, dict[str, Any]]:
    """Make the other side: a right hand, foot, eye, ear or sleeve from the left one, with its skeleton and its names.

    Mirror each value of the part and the results belong together as the originals did, without binding again:

        c = c.apply(mesh.mirror, "hand/skin.R", geometry="hand/skin.L")
        c = c.apply(mesh.mirror, "hand/rig.R", geometry="hand/rig.L")
        c = c.apply(mesh.mirror, "hand/drivers.R", geometry="hand/drivers.L")

    Of a Geometry it reflects points, `rest`, morphs, normals and tangents, and turns the winding so that faces still
    look outward. Of a Skeleton it reflects the joints and their bind, so a posed skeleton gives the same pose on the
    other side. Of the drivers from `rig.twist_chain` it changes the names.

    Left and right change places in the names of joints, morphs, landmarks, lines and regions. A side is an `L` or `R`
    set off by a dot, underscore, hyphen, slash or space, as in `finger.L.index.01`, `J_Bip_L_Hand` or `Bip001 L Hand`,
    or the word, as in `eye.left`, `LeftHand` or `blinkLeft`. The report has `renamed`, how many names changed, and
    warns of names such as `handL` that look like a side and were not read as one. `swap_sides=False` leaves them.
    The names of slots and materials are yours to give.

    One file has one skeleton: to export both sides, hang both under a joint of no side with `rig.attach_joints`, such
    as the chest of a body that has `forearm.L` and `forearm.R`, in the slot `skeleton`.

    `uv_mode` `"flip"` turns the UVs over (`1 - u`), `"offset_u"` puts them on the next tile (`u + 1`), for baking
    without overlap, and `"keep"` leaves them, so that both sides share one texture.
    See also: `combine`, to join both sides, `rig.attach_joints`, `shape.symmetrize`, for a part that has both sides
    already, `symmetry_map`.

    >>> from kata.algorithms.rig import append_chains
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[1, 0, 0], [2, 0, 0], [1, 1, 0]], [0, 1, 2])
    >>> m, _ = mirror(g)
    >>> m.point["position"][:, 0].tolist(), m.corner["point"].tolist()
    ([-1.0, -2.0, -1.0], [0, 2, 1])
    >>> right, report = mirror(append_chains(chains=[[("hand.L", [1, 0, 0])]]))
    >>> right.names, right.joint["translation"].tolist(), report
    (('hand.R',), [[-1.0, 0.0, 0.0]], {'renamed': 1})
    """
    names = _names(geometry) if swap_sides else []
    report: dict[str, Any] = {"renamed": sum(mesh_mirror.swap_side_name(name) != name for name in names)}
    if unread := mesh_mirror.unread_sides(names):
        told = (
            f"these names look like they say a side and did not change: {unread[:_FEW]}; write a side like hand.L, "
            "hand_L, Bip L Hand or LeftHand, for instance with rig.rename_joints"
        )
        report["warnings"] = [told]
    if isinstance(geometry, Skeleton):
        swapped = map(mesh_mirror.swap_side_name, geometry.names) if swap_sides else geometry.names
        joint = dict(geometry.joint) | mesh_mirror.mirror_joints(geometry.joint, axis=axis)
        return Skeleton(tuple(swapped), joint), report
    if isinstance(geometry, Data):
        return _mirror_drivers(geometry) if swap_sides else geometry, report
    changes = mesh_mirror.mirror_tables(_tables(geometry), axis=axis, uv_mode=uv_mode, swap_sides=swap_sides)
    return geometry.replace(**changes) if changes else geometry, report


def _part_vertex_normals(geoms: Sequence[Geometry], index: int) -> NDArray[np.float32]:
    geom = geoms[index]
    return native.vertex_normals(geom.point["position"], packing.triangles(geom))


def _eval_named_subd_boundary(
    parts: Mapping[str, Geometry], name: str, level: int
) -> tuple[NDArray[Any], list[list[int]]]:
    return _eval_subd_boundary(parts[name], level)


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
    """Join geometries into one mesh, optionally welding them where they meet, such as a head to a body at the neck.

    Preserves polygon sizes (quads stay quads), per-corner UVs and normals across welded seams, `point["rest"]`,
    `point["morph/*"]`, unified `whole["joints"]`/`skin_joint`/`skin_weight`, `face["region/*"]`, unified
    `whole["materials"]`/`face["material"]`, deduplicated `edge/*`, and remapped `whole["landmarks"]`.
    `report["seams"]` has one record per welded seam, with its normal angle and UV and skin gaps, and what looks wrong
    is in `report["warnings"]`; it is None when the seams were not checked (`validate_seams=False`, or no welding).

    >>> from kata.core.value import Geometry
    >>> left = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> right = Geometry.polygons([[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]], [0, 1, 2, 3], 4)
    >>> merged, report = combine(weld_tolerance_m=1e-5, left=left, right=right)
    >>> report["vertices"], report["faces"], report["welded_points"]
    ([8, 6], 2, 2)
    """
    if len(parts) < mesh_combine.MIN_COMBINE_PARTS:
        message = f"combine requires at least {mesh_combine.MIN_COMBINE_PARTS} parts, got {len(parts)}"
        raise ValueError(message)
    for name, geom in parts.items():
        if not isinstance(geom, Geometry):
            message = f"part {name!r} must be a Geometry, got {type(geom).__name__}"
            raise TypeError(message)
    names, tol = mesh_combine.validate_combine_params(list(parts), weld_tolerance_m, order)
    geoms = [parts[name] for name in names]
    ctx = mesh_combine.CombineContext(
        names,
        [_tables(g) for g in geoms],
        [],
        packing.remap_skin_joints,
        functools.partial(_part_vertex_normals, geoms),
    )
    subd_eval = functools.partial(_eval_named_subd_boundary, parts) if check_subd else None
    options = mesh_assemble.AssembleOptions(tol, validate_seams, tag_parts, subd_eval)
    tables, report = mesh_assemble.assemble_combined(ctx, [_seam_mesh(g) for g in geoms], options)
    return Geometry(**tables), report


def _parse_seam_mask(
    geometry: Geometry, seam: str | Sequence[int] | NDArray[np.uint64], keep_point: int | str
) -> NDArray[np.bool_]:
    ids, _ = selection.chain_ids(geometry, seam, label="seam")
    seam_ids = packing.parse_uint64_ids(ids, name="seam", allow_empty=False)
    mesh_extract.validate_seam_ids(seam_ids)
    if isinstance(keep_point, str):
        keep_point = selection.point_ids(geometry, keep_point, label="keep_point")[0]
    if isinstance(keep_point, bool | np.bool_) or not isinstance(keep_point, int | np.integer):
        message = f"keep_point must be a single non-negative integer point ID, got {keep_point!r}"
        raise TypeError(message)
    keep_arr = packing.parse_uint64_ids(int(keep_point), name="keep_point", allow_empty=False, allow_scalar=True)
    return mesh_extract.extract_mask_by_seam(_tables(geometry), seam_ids, keep_arr)


@register(id="extract_faces")
def extract_faces(
    geometry: Geometry,
    *,
    faces: str | Sequence[int] | NDArray[np.uint64] | None = None,
    region: str | None = None,
    seam: str | Sequence[int] | NDArray[np.uint64] | None = None,
    keep_point: int | str | None = None,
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
    if (seam is not None) != (keep_point is not None):
        message = "seam and keep_point must be given together"
        raise ValueError(message)
    if int(faces is not None) + int(region is not None) + int(seam is not None) != 1:
        message = "give exactly one of faces, region, or seam+keep_point"
        raise ValueError(message)
    if faces is not None:
        wanted = packing.parse_uint64_ids(selection.face_ids(geometry, faces), name="faces", allow_empty=False)
        keep_face = mesh_extract.extract_mask_by_faces(np.asarray(geometry.face["id"], dtype=np.uint64), wanted)
    elif region is not None:
        keep_face = selection.region_face_mask(geometry, region)
        if not keep_face.any():
            message = f"region {region!r} selects no faces"
            raise ValueError(message)
    elif seam is not None and keep_point is not None:
        keep_face = _parse_seam_mask(geometry, seam, keep_point)
    else:
        message = "give exactly one of faces, region, or seam+keep_point"
        raise ValueError(message)
    out_tables, report = mesh_extract.compact_extracted(_tables(geometry), keep_face)
    return Geometry(**out_tables), report


def _require_cull_geometry(val: Any, label: str) -> Geometry:
    if not isinstance(val, Geometry):
        message = f"{label} must be a Geometry, got {type(val).__name__}"
        raise TypeError(message)
    return val


def _collect_covers(
    cover: Geometry | Sequence[Geometry] | None,
    more_covers: Mapping[str, Geometry],
) -> list[Geometry]:
    collected: list[Geometry] = []
    if cover is None:
        pass
    elif isinstance(cover, Geometry):
        collected.append(cover)
    elif isinstance(cover, Sequence) and not isinstance(cover, str | bytes | bytearray):
        collected.extend(_require_cull_geometry(item, f"cover[{idx}]") for idx, item in enumerate(cover))
    else:
        message = f"cover must be a Geometry or sequence of Geometry; got {type(cover).__name__}"
        raise TypeError(message)
    collected.extend(_require_cull_geometry(more_covers[name], f"cover {name!r}") for name in sorted(more_covers))
    if not collected:
        message = "cull_faces requires at least one cover geometry"
        raise ValueError(message)
    return collected


def _parse_cull_float(name: str, value: Any) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(message)
    out = float(value)
    if not math.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def _validate_cull_ray_params(  # noqa: PLR0913
    *,
    mode: str,
    clear_val: float,
    max_distance_m: float | None,
    cone_deg: float | None,
    coverage: float,
    two_sided: bool,
) -> mesh_cull.RayOptions:
    max_dist: float | None = None
    if max_distance_m is not None:
        max_dist = _parse_cull_float("max_distance_m", max_distance_m)
        if max_dist < 0.0:
            message = f"max_distance_m must be >= 0.0, got {max_distance_m!r}"
            raise ValueError(message)
    default_cone = _DEFAULT_VISIBILITY_CONE_DEG if mode == "visibility" else 0.0
    cone_val = default_cone if cone_deg is None else _parse_cull_float("cone_deg", cone_deg)
    if not (0.0 <= cone_val < _MAX_CONE_DEG):
        message = f"cone_deg must be in [0, 90), got {cone_deg!r}"
        raise ValueError(message)
    cov_val = selection.validate_unit_float(coverage, "coverage")
    if cov_val <= 0.0:
        message = f"coverage must be in (0, 1], got {coverage!r}"
        raise ValueError(message)
    if not isinstance(two_sided, bool | np.bool_):
        message = f"two_sided must be a bool, got {type(two_sided).__name__}"
        raise TypeError(message)
    if max_dist is not None and clear_val > max_dist:
        message = f"clearance_m ({clear_val:g}) must be <= max_distance_m ({max_dist:g}) in mode={mode!r}"
        raise ValueError(message)
    return mesh_cull.RayOptions(
        clearance_m=clear_val,
        max_distance_m=max_dist,
        cone_deg=cone_val,
        two_sided=bool(two_sided),
        coverage=cov_val,
        self_occlude=(mode == "visibility"),
        multi_ring=(mode == "visibility"),
    )


def _validate_inside_only_params(
    *,
    max_distance_m: float | None,
    cone_deg: float | None,
    coverage: float,
    two_sided: bool,
) -> None:
    if max_distance_m is not None:
        message = "max_distance_m is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)
    if cone_deg is not None and _parse_cull_float("cone_deg", cone_deg) != 0.0:
        message = "cone_deg is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)
    if selection.validate_unit_float(coverage, "coverage") != 1.0:
        message = "coverage is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)
    if not isinstance(two_sided, bool | np.bool_):
        message = f"two_sided must be a bool, got {type(two_sided).__name__}"
        raise TypeError(message)
    if bool(two_sided):
        message = "two_sided is only valid for mode='visibility' or mode='rays'"
        raise ValueError(message)


def _validate_cull_params(  # noqa: PLR0913
    *,
    mode: str,
    clearance_m: float,
    max_distance_m: float | None,
    cone_deg: float | None,
    coverage: float,
    two_sided: bool,
    margin_rings: int,
    tag_only: str | None,
) -> tuple[mesh_cull.RayOptions, int, str | None]:
    if mode not in _CULL_MODES:
        message = f"unknown mode {mode!r}; expected 'visibility', 'rays' or 'inside'"
        raise ValueError(message)
    clear_val = _parse_cull_float("clearance_m", clearance_m)
    if isinstance(margin_rings, bool | np.bool_) or not isinstance(margin_rings, int | np.integer) or margin_rings < 0:
        message = f"margin_rings must be a non-negative integer, got {margin_rings!r}"
        raise ValueError(message)
    tag_name = None if tag_only is None else selection.check_name(tag_only, "region")
    if mode != "inside":
        ray_opts = _validate_cull_ray_params(
            mode=mode,
            clear_val=clear_val,
            max_distance_m=max_distance_m,
            cone_deg=cone_deg,
            coverage=coverage,
            two_sided=two_sided,
        )
        return ray_opts, int(margin_rings), tag_name
    _validate_inside_only_params(
        max_distance_m=max_distance_m,
        cone_deg=cone_deg,
        coverage=coverage,
        two_sided=two_sided,
    )
    return mesh_cull.RayOptions(clear_val, None, 0.0, two_sided=False), int(margin_rings), tag_name


def _normalize_cover_regions(cover_region: str | Sequence[str] | None) -> list[str] | None:
    if cover_region is None:
        return None
    raw = [cover_region] if isinstance(cover_region, str) else list(cover_region)
    if not raw or isinstance(cover_region, bytes | bytearray):
        message = "cover_region must be a non-empty region name or sequence of region names"
        raise ValueError(message)
    names: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            message = f"cover_region[{idx}] must be a str, got {type(item).__name__}"
            raise TypeError(message)
        stripped = item.removeprefix(selection.REGION_PREFIX)
        if not stripped:
            message = f"cover_region[{idx}] must be non-empty, got {item!r}"
            raise ValueError(message)
        if stripped not in names:
            names.append(stripped)
    return names


def _cover_surface_for(g: Geometry, region_list: Sequence[str] | None) -> mesh_cull.CoverSurface | None:
    if "size" not in g.face or len(g.face["size"]) == 0:
        return None
    tris = np.asarray(packing.triangles(g), dtype=np.uint32)
    if len(tris) == 0:
        return None
    if region_list is None:
        selected = np.arange(len(tris), dtype=np.uint32)
    else:
        mask = np.zeros(len(g.face["size"]), dtype=bool)
        for name in region_list:
            key = f"{selection.REGION_PREFIX}{name}"
            if key in g.face:
                mask |= np.asarray(g.face[key], dtype=bool)
        selected = np.flatnonzero(mask[packing.triangle_faces(g)]).astype(np.uint32)
    if len(selected) == 0:
        return None
    return mesh_cull.CoverSurface(
        positions=np.asarray(g.point["position"], dtype=np.float32),
        triangles=tris,
        polygon_sizes=np.asarray(g.face["size"], dtype=np.uint32),
        selected=selected,
    )


def _build_cover_surfaces(
    covers: Sequence[Geometry],
    cover_region: str | Sequence[str] | None,
) -> list[mesh_cull.CoverSurface]:
    region_list = _normalize_cover_regions(cover_region)
    available_faces = sorted({name for g in covers for name in selection.region_names(g.face)})
    if region_list is not None:
        available_edges = {name for g in covers for name in selection.region_names(g.edge)}
        for name in region_list:
            if name not in available_faces:
                edge_hint = " (names an edge line, not a face region)" if name in available_edges else ""
                hint = selection.did_you_mean(name, available_faces)
                message = (
                    f"cover_region: no face region {name!r} on cover{edge_hint}{hint}; available: {available_faces}"
                )
                raise ValueError(message)
    surfaces = [cov for g in covers if (cov := _cover_surface_for(g, region_list)) is not None]
    if region_list is not None and not surfaces:
        message = f"cover_region {cover_region!r} matched 0 cover faces; available regions: {available_faces}"
        raise ValueError(message)
    return surfaces


def _protect_named_mask(geometry: Geometry, name: str) -> NDArray[np.bool_]:
    stripped = name.removeprefix(selection.REGION_PREFIX)
    key = f"{selection.REGION_PREFIX}{stripped}"
    n_faces = len(geometry.face["size"])
    mask = np.zeros(n_faces, dtype=bool)
    found = False
    if key in geometry.face:
        mask |= np.asarray(geometry.face[key], dtype=bool)
        found = True
    if "point" in geometry.edge and key in geometry.edge:
        edge_pts = np.asarray(geometry.edge["point"], dtype=np.intp)[np.asarray(geometry.edge[key], dtype=bool)]
        if len(edge_pts) > 0:
            first = native.position_remap(geometry.point["position"])
            welded_corners = first[geometry.corner["point"]]
            pt_mask = np.zeros(len(geometry.point["id"]), dtype=bool)
            pt_mask[first[edge_pts.ravel()]] = True
            sizes = np.asarray(geometry.face["size"], dtype=np.intp)
            starts = np.cumsum(sizes, dtype=np.intp) - sizes
            mask |= np.logical_or.reduceat(pt_mask[welded_corners], starts)
        found = True
    if not found:
        face_known = selection.region_names(geometry.face)
        edge_known = selection.region_names(geometry.edge)
        hint = selection.did_you_mean(stripped, [*face_known, *edge_known])
        message = (
            f"protect: no face region or line {name!r} in geometry{hint}; "
            f"face regions: {face_known}, lines: {edge_known}"
        )
        raise ValueError(message)
    return mask


def _resolve_protect_mask(
    geometry: Geometry,
    protect: str | Sequence[int | str] | NDArray[np.uint64] | None,
) -> NDArray[np.bool_]:
    n_faces = len(geometry.face["size"])
    mask = np.zeros(n_faces, dtype=bool)
    if protect is None:
        return mask
    if isinstance(protect, str):
        return _protect_named_mask(geometry, protect)
    if isinstance(protect, np.ndarray):
        rows, _ = selection.lookup_ids(geometry.face["id"], protect, name="protect", label="face", allow_empty=True)
        mask[rows] = True
        return mask
    if isinstance(protect, bytes | bytearray | Mapping) or not isinstance(protect, Sequence):
        message = (
            "protect must be a region/line name, face ID sequence, or mixed sequence of names and face IDs; "
            f"got {type(protect).__name__}"
        )
        raise TypeError(message)
    raw_ids: list[Any] = []
    for item in protect:
        if isinstance(item, str):
            mask |= _protect_named_mask(geometry, item)
        else:
            raw_ids.append(item)
    if raw_ids:
        rows, _ = selection.lookup_ids(geometry.face["id"], raw_ids, name="protect", label="face", allow_empty=True)
        mask[rows] = True
    return mask


def _cull_zero_warning(
    *,
    mode: str,
    raw_occluded: int,
    ray_opts: mesh_cull.RayOptions,
    margin_rings: int,
    ray_result: mesh_cull.RayOcclusion | None,
) -> str:
    if raw_occluded > 0:
        return (
            f"0 faces culled; all {raw_occluded} occluded face(s) were kept by protect or margin_rings={margin_rings}"
        )
    if mode != "inside" and ray_result is not None:
        if not ray_opts.two_sided and ray_result.valid_hits == 0 and ray_result.front_only_hits > 0:
            return (
                "0 faces culled; outward rays hit cover faces from the front side (0 back-face hits) — "
                "check cover winding with mesh.flip_faces or pass two_sided=True for double-walled covers"
            )
        if ray_result.valid_hits == 0 and ray_result.beyond_range_hits > 0 and ray_opts.max_distance_m is not None:
            return (
                f"0 faces culled; cover was only hit beyond max_distance_m={ray_opts.max_distance_m:g} m — "
                "increase max_distance_m or pass max_distance_m=None"
            )
        return (
            f"0 faces culled; cover did not occlude any faces at clearance_m={ray_opts.clearance_m:g} m "
            "(check cover placement, normals, cone_deg, or max_distance_m)"
        )
    return (
        f"0 faces culled; no faces lay at signed_distance <= {-ray_opts.clearance_m:g} m inside cover "
        "(check cover placement, outward winding, or clearance_m)"
    )


def _cull_surface_data(geometry: Geometry) -> mesh_cull.SurfaceData:
    tris, tri_faces = _triangles_and_faces(geometry)
    return mesh_cull.SurfaceData(
        positions=np.asarray(geometry.point["position"], dtype=np.float32),
        triangles=np.asarray(tris, dtype=np.uint32),
        triangle_faces=np.asarray(tri_faces, dtype=np.intp),
        corner_points=np.asarray(geometry.corner["point"], dtype=np.intp),
        face_sizes=np.asarray(geometry.face["size"], dtype=np.intp),
    )


def _evaluate_cull_occlusion(
    surface: mesh_cull.SurfaceData,
    cover_surfaces: Sequence[mesh_cull.CoverSurface],
    *,
    mode: str,
    ray_opts: mesh_cull.RayOptions,
) -> tuple[NDArray[np.bool_], mesh_cull.RayOcclusion | None, list[str]]:
    if not cover_surfaces:
        return (
            np.zeros(len(surface.face_sizes), dtype=bool),
            None,
            ["cover geometry has no faces; 0 faces culled"],
        )
    if mode != "inside":
        ray_result = mesh_cull.occluded_by_rays(surface, cover_surfaces, ray_opts)
        return ray_result.occluded, ray_result, []
    occluded, all_closed = mesh_cull.occluded_by_inside(surface, cover_surfaces, clearance_m=ray_opts.clearance_m)
    warnings = (
        []
        if all_closed
        else [
            (
                "cover geometry is not watertight closed with outward winding; mode='inside' signed distance can be "
                "unreliable on open, inconsistently wound, or inward-facing shells (prefer mode='visibility' or "
                "mode='rays', close with mesh.cap_holes, or fix winding with mesh.flip_faces)"
            )
        ]
    )
    return occluded, None, warnings


def _apply_cull_mask(
    geometry: Geometry,
    keep_face: NDArray[np.bool_],
    *,
    tag_name: str | None,
    warnings: list[str],
) -> tuple[Geometry, list[int], int]:
    total_faces = len(keep_face)
    kept_faces = int(keep_face.sum())
    if tag_name is not None or kept_faces == total_faces:
        edge_counts = mesh_topology.surviving_edge_counts(mesh_topology.polygon_faces(geometry.corner, geometry.face))
        boundary_edges = sum(1 for count in edge_counts.values() if count == 1)
        n_pts = len(geometry.point["position"])
        if tag_name is None:
            return geometry, [n_pts, n_pts], boundary_edges
        if kept_faces == 0:
            warnings.append(
                f"all {total_faces} face(s) were tagged in region {tag_name!r}; "
                "pass protect=... or adjust clearance_m/max_distance_m if part of the surface should remain"
            )
        return (
            geometry.replace(face={f"{selection.REGION_PREFIX}{tag_name}": ~keep_face}),
            [n_pts, n_pts],
            boundary_edges,
        )
    out_tables, ext_report = mesh_extract.compact_extracted(_tables(geometry), keep_face)
    if kept_faces == 0:
        warnings.append(
            f"all {total_faces} face(s) were culled, leaving an empty geometry; "
            "pass protect=... or adjust clearance_m/max_distance_m if part of the surface should remain"
        )
    return Geometry(**out_tables), ext_report["points"], ext_report["boundary_edges"]


@register(id="cull_faces", parallel=True)
def cull_faces(  # noqa: PLR0913
    geometry: Geometry,
    cover: Geometry | Sequence[Geometry] | None = None,
    *,
    mode: Literal["visibility", "rays", "inside"] = "visibility",
    clearance_m: float = 0.0,
    max_distance_m: float | None = None,
    cone_deg: float | None = None,
    coverage: float = 1.0,
    two_sided: bool = False,
    cover_region: str | Sequence[str] | None = None,
    protect: str | Sequence[int | str] | NDArray[np.uint64] | None = None,
    margin_rings: int = 0,
    tag_only: str | None = None,
    **more_covers: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Remove faces occluded behind one or more cover geometries, such as skin hidden under layered clothes.

    Accepts a single `Geometry` or a sequence of `Geometry` objects via `cover`, and/or named cover slots via
    keyword arguments (for multi-cover `Character` recipes). Preserves polygon sizes, stable point/face IDs,
    `face["region/*"]`, `edge["region/*"]` (named lines), UVs, normals, skin weights, `morph/*`, materials, and
    surviving `whole["landmarks"]` identically to `extract_faces`.

    - `mode="visibility"` (default): casts a deterministic 13-ray local hemisphere (central normal + 4 rays at
      `0.5 * cone_deg` + 8 rays at `cone_deg`, default `cone_deg=70.0`) from every vertex and fan-triangle centroid
      against both `cover` and `geometry` self-occlusion. A sample is occluded when at least `coverage` (default
      `1.0`) of its hemisphere rays are blocked and at least one ray hits `cover` before `geometry`. This culls
      bridged concavities (such as cleavage behind a bodice) while automatically keeping faces visible through open
      garment hems (such as an open-bottom skirt) and protecting internal cavities from unrelated covers.
    - `mode="rays"`: casts direct outward rays against `cover` without self-occlusion (default `cone_deg=0.0`,
      single outward normal ray; set `cone_deg` in `(0, 90)` for 9 rays: 1 central normal + 8-ray ring).
    - `mode="inside"`: tests watertight outward-wound closed `cover` volumes by signed distance
      (`signed_distance <= -clearance_m`, warning if any cover is open, inconsistently wound, or inward-facing).
    - `clearance_m`: signed depth margin in metres behind/inside `cover` required to cull. `0.0` (default) culls at
      or behind the cover surface; positive values keep a safety buffer behind/inside the cover; negative values
      tolerate slight poke-through up to `|clearance_m|` outside the cover (in ray modes, shifting ray origins
      backward along each ray; on parts thinner than `|clearance_m|`, rays may start past the opposite wall).
    - `max_distance_m`: optional ray reach cap in metres (`None` for unbounded; `"visibility"` / `"rays"` only).
    - `two_sided`: in `"visibility"` / `"rays"` modes, `False` (default) counts only back-face hits on outward-facing
      covers so adjacent limbs outside a garment are not culled; pass `True` for double-walled/solidified covers.
    - `cover_region`: optional cover face region name(s) restricting which cover faces act as occluders.
    - `protect`: face region names, named lines (`edge["region/*"]`, matched across unwelded UV seams), and/or
      stable face IDs on `geometry` that must never be culled.
    - `margin_rings`: keep `N` topological face rings adjacent to visible or protected faces (seeded strictly from
      kept-to-occluded borders, never from hidden open mesh edges) so cut borders stay tucked behind garment rims.
    - `tag_only`: optional face region name; writes the cull mask to `face["region/<tag_only>"]` without deleting
      faces so the mask can be inspected visually (e.g. `look={"shader": "polygroup", "group_by": "regions"}`).

    See also: `mesh.extract_faces`, `mesh.locate`, `surface.coverage_raycast`, `deform.resolve_clearance`.

    >>> from kata.core.value import Geometry
    >>> body = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
    ...     [[0, 1, 4, 3], [1, 2, 5, 4]],
    ...     4,
    ...     face_ids=[10, 20],
    ... )
    >>> cloth = Geometry.polygons(
    ...     [[-0.1, -0.1, 0.01], [1.1, -0.1, 0.01], [1.1, 1.1, 0.01], [-0.1, 1.1, 0.01]],
    ...     [[0, 1, 2, 3]],
    ...     4,
    ... )
    >>> culled, report = cull_faces(body, cloth)
    >>> culled.face["id"].tolist(), report["removed_faces"], report["removed_face_ids"]
    ([20], 1, [10])
    """
    _require_cull_geometry(geometry, "geometry")
    if "size" not in geometry.face or len(geometry.face["size"]) == 0:
        message = "cull_faces needs a geometry with faces"
        raise ValueError(message)

    ray_opts, rings, tag_name = _validate_cull_params(
        mode=mode,
        clearance_m=clearance_m,
        max_distance_m=max_distance_m,
        cone_deg=cone_deg,
        coverage=coverage,
        two_sided=two_sided,
        margin_rings=margin_rings,
        tag_only=tag_only,
    )
    cover_surfaces = _build_cover_surfaces(_collect_covers(cover, more_covers), cover_region)
    protected = _resolve_protect_mask(geometry, protect)
    surface = _cull_surface_data(geometry)
    occluded, ray_result, warnings = _evaluate_cull_occlusion(surface, cover_surfaces, mode=mode, ray_opts=ray_opts)

    kept_initial = (~occluded) | protected
    keep_face = (
        mesh_cull.dilate_kept_faces(surface, kept_initial, rings) if rings > 0 and cover_surfaces else kept_initial
    )
    removed_mask = ~keep_face
    removed_faces = int(removed_mask.sum())
    total_faces = len(geometry.face["size"])
    kept_faces = total_faces - removed_faces
    if removed_faces == 0 and cover_surfaces:
        warnings.append(
            _cull_zero_warning(
                mode=mode,
                raw_occluded=int(occluded.sum()),
                ray_opts=ray_opts,
                margin_rings=rings,
                ray_result=ray_result,
            )
        )
    out_geom, points_pair, boundary_edges = _apply_cull_mask(geometry, keep_face, tag_name=tag_name, warnings=warnings)
    report: dict[str, Any] = {
        "points": points_pair,
        "faces": [total_faces, total_faces if tag_name is not None else kept_faces],
        "total_faces": total_faces,
        "kept_faces": kept_faces,
        "removed_faces": removed_faces,
        "occluded_faces": int(occluded.sum()),
        "removed_fraction": removed_faces / total_faces,
        "removed_face_ids": [int(fid) for fid in geometry.face["id"][removed_mask].tolist()],
        "protected_faces": int(protected.sum()),
        "margin_kept_faces": int((keep_face & ~kept_initial).sum()),
        "boundary_edges": boundary_edges,
        "mode": mode,
        "warnings": warnings,
    }
    if tag_name is not None:
        report["tagged_region"] = tag_name
    return out_geom, report


def _line_pairs(geometry: Geometry, line: str | Sequence[int], *, closed: bool) -> NDArray[np.intp]:
    ids, closed = selection.chain_ids(geometry, line, closed=closed, label="line")
    rows, _ = selection.lookup_ids(geometry.point["id"], ids, name="line", label="point", allow_empty=False)
    if len(rows) < 2:  # noqa: PLR2004
        message = "line needs two points or more, joined by edges"
        raise ValueError(message)
    return transfer.pairs_along(rows, closed=closed)


def _chosen_faces(geometry: Geometry, faces: Any, points: Any, *, all_points: bool) -> NDArray[np.bool_]:
    if faces is not None:
        wanted = packing.parse_uint64_ids(selection.face_ids(geometry, faces), name="faces", allow_empty=True)
        return mesh_extract.tag_mask_by_faces(np.asarray(geometry.face["id"], dtype=np.uint64), wanted)
    given = selection.point_ids(geometry, points, label="points")
    wanted = packing.parse_uint64_ids(given, name="points", allow_empty=True)
    return mesh_extract.tag_mask_by_points(_tables(geometry), wanted, all_points=all_points)


def _inside(geometry: Geometry, border: str | Sequence[str], seeds: NDArray[np.bool_] | None) -> NDArray[np.bool_]:
    pairs = selection.edge_ids(geometry, border, label="border")
    rows, _ = selection.lookup_ids(geometry.point["id"], np.asarray(pairs, dtype=np.uint64).ravel(), name="border")
    return mesh_extract.mask_inside_border(_tables(geometry), rows.reshape(-1, 2), seeds)


@register(id="tag_region")
def tag_region(  # noqa: PLR0913
    geometry: Geometry,
    name: str,
    *,
    line: str | Sequence[int] | None = None,
    closed: bool = False,
    border: str | Sequence[str] | None = None,
    faces: str | Sequence[int] | NDArray[np.uint64] | None = None,
    points: str | Sequence[int] | NDArray[np.uint64] | None = None,
    all_points: bool = False,
    replace: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Name a line of edges or a group of faces, so that later steps can take the name for point, edge or face IDs.

    What others call a vertex group, a selection set or an edge set.

    - `line`: stable point IDs in order, such as `point_ids` from `topology.trace_loop`, or of one from
      `mesh.boundary_loops`, each joined to the next by an edge, and the last to the first when `closed`. It is written
      to `edge["region/<name>"]`.
    - `border`: lines, by name, that together close off some faces, such as the rims of an ear or of a panel. The faces
      on the smaller side are written to `face["region/<name>"]`, or those on the side of `points` or `faces`.
    - `faces`, or the faces that touch `points` (with `all_points`, that have only such points), written there too.

    Names stay through edits, pulls, subdivision and mirroring: an edge that is cut leaves the name on both halves. A
    name takes any text, and `.L` and `.R` at its end mark the sides. `replace=False` adds to what the name has.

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
    >>> named, report = tag_region(g, "fold", line=[1, 2])
    >>> report
    {'region': 'fold', 'edges': 1}
    """
    region_name = selection.check_name(name, "region")
    given = [key for key, value in (("line", line), ("faces", faces), ("points", points)) if value is not None]
    if len(given) > 1 or (border is not None and line is not None) or (border is None and not given):
        message = (
            "give exactly one of line, faces, points or border; a border also takes faces or points to say its side"
        )
        raise ValueError(message)
    if all_points and points is None:
        message = "all_points is only valid when tagging by points"
        raise ValueError(message)
    if line is not None:
        pairs = _line_pairs(geometry, line, closed=closed)
        named = transfer.name_line(geometry, region_name, pairs, add=not replace)
        return named, {"region": region_name, "edges": int(named.edge[f"region/{region_name}"].sum())}
    if border is None:
        selected = _chosen_faces(geometry, faces, points, all_points=all_points)
    else:
        seeds = _chosen_faces(geometry, faces, points, all_points=all_points) if given else None
        selected = _inside(geometry, border, seeds)
    key = f"region/{region_name}"
    mask = np.asarray(geometry.face[key], dtype=bool) | selected if not replace and key in geometry.face else selected
    return geometry.replace(face={key: mask}), {"region": region_name, "faces": int(mask.sum())}


@register(id="set_deliver")
def set_deliver(geometry: Geometry, *, deliver: bool) -> Geometry:
    """Say whether a part is finished: `True` exports it, `False` keeps it out of every exported file.

    Without this, export leaves a part out only when the file would miss nothing (see `kata.export_glb`), and warns of
    one that may be a step on the way. It holds for the slot it is applied to, not for a part made from it later. It
    writes `whole["deliver"]`. See also: `Character.made_into`, `kata.map_for_export`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> set_deliver(g, deliver=False).whole["deliver"]
    False
    """
    return geometry.replace(whole={"deliver": bool(deliver)})


@register(id="set_landmarks")
def set_landmarks(
    geometry: Geometry, *, points: Mapping[str, int | Sequence[float]]
) -> tuple[Geometry, dict[str, Any]]:
    """Name places on the surface: each landmark at a stable point ID, or at the surface point closest to an XYZ.

    Adds to `whole["landmarks"]` and replaces those of the same name. `distance_m` in the report is how far each XYZ was
    from the surface; one farther off than the face it landed on is wide is warned of. `kata.spec("standard")` lists the
    standard names; `face.eye_rig` reads `eye.L.inner`, `eye.L.outer`, `eye.R.inner` and `eye.R.outer`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[70, 80, 90])
    >>> named, report = set_landmarks(g, points={"tip": 80, "middle": [0.25, 0.25, 0.125]})
    >>> [named.whole["landmarks"][name]["barycentric"] for name in ("tip", "middle")], report["distance_m"]
    ([(0.0, 1.0, 0.0), (0.5, 0.25, 0.25)], {'middle': 0.125})
    """
    triangles = packing.triangles(geometry)
    ids = {int(point): row for row, point in enumerate(geometry.point["id"])}
    by_id = {name: int(at) for name, at in points.items() if isinstance(at, (int, np.integer))}
    by_place = {name: _landmark_place(name, at) for name, at in points.items() if name not in by_id}
    anchors: dict[str, dict[str, Any]] = {}
    for name, point in by_id.items():
        corners = triangles == ids.get(point, -1)
        if not corners.any():
            message = f"landmark {name!r}: point {point} is {'on no face' if point in ids else 'not in this geometry'}"
            raise ValueError(message)
        face = int(corners.any(axis=1).argmax())
        anchors[name] = {"face": face, "barycentric": corners[face].astype(float).tolist()}
    report: dict[str, Any] = {"distance_m": {}, "warnings": []}
    if by_place:
        surface = {"positions": geometry.point["position"], "indices": triangles}
        places = np.array(list(by_place.values()), dtype=np.float32)
        found = native.closest_points(surface, places, np.arange(len(triangles)))
        for name, face, weights, off in zip(
            by_place, found["triangle"], found["barycentric"], found["distance"], strict=True
        ):
            anchors[name] = {"face": int(face), "barycentric": weights.tolist()}
            report["distance_m"][name] = float(off)
            if off > np.ptp(geometry.point["position"][triangles[face]], axis=0).max():
                line = f"landmark {name} is {off * 1000:.1f} mm from the place given, the closest on the surface"
                report["warnings"].append(line)
    packing.polygon_anchors(geometry, anchors.values())
    return geometry.replace(whole={"landmarks": {**geometry.whole.get("landmarks", {}), **anchors}}), report


def _landmark_place(name: str, given: ArrayLike) -> NDArray[np.float64]:
    place = np.asarray(given, dtype=float)
    if place.shape != (_XYZ,) or not np.isfinite(place).all():
        message = f"landmark {name!r} needs a stable point ID or three finite coordinates, got {given!r}"
        raise ValueError(message)
    return place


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
    See also: `shape.symmetrize`, `mesh.mirror`.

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
