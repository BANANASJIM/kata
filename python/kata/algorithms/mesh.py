"""Combine, cut, mirror, weld, name and check meshes; find crossings, holes and loose pieces."""

import fnmatch
import functools
import itertools
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection
from kata.core.algorithm import PointRows, points_from, query, register
from kata.core.arguments import (
    Finite,
    NonNegative,
    NonNegativeInt,
    Positive,
    PositiveInt,
    Range,
    UnitInterval,
    Vec3,
)
from kata.core.value import Data, Geometry, Skeleton, require_geometry
from kata.geometry import inspection, transfer
from kata.kernels import native
from kata.kernels import symmetry as symmetry_kernel
from kata.kernels.mesh import assemble as mesh_assemble
from kata.kernels.mesh import cap as mesh_cap
from kata.kernels.mesh import clip as mesh_clip
from kata.kernels.mesh import combine as mesh_combine
from kata.kernels.mesh import cull as mesh_cull
from kata.kernels.mesh import extract as mesh_extract
from kata.kernels.mesh import locate as mesh_locate
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.mesh import ordered_grid, part_ids
from kata.kernels.mesh import queries as mesh_queries
from kata.kernels.mesh import seam as mesh_seam
from kata.kernels.mesh import seam_stitch as mesh_seam_stitch
from kata.kernels.mesh import seam_sync as mesh_seam_sync
from kata.kernels.mesh import seam_topology as mesh_seam_topology
from kata.kernels.mesh import topology as mesh_topology

TRIANGLE = mesh_topology.TRIANGLE
_XYZ = 3
_MIN_SAMPLES = 2
_FEW = 8
# How much `locate` shows of what is round a patch, in sizes of it.
_SEEN = 3.0
# Length of a sum of unit normals from which it says a way.
_EVEN = 1e-3


def _triangles_and_faces(geometry: Geometry) -> tuple[NDArray[Any], NDArray[np.intp]]:
    return packing.triangles(geometry), packing.triangle_faces(geometry)


def _require_face_mesh(geometry: Geometry, tool: str, *, allow_empty: bool = False) -> None:
    if "size" not in geometry.face or "point" not in geometry.corner:
        message = f"{tool} needs a geometry with faces (got a faceless curve or point cloud)"
        raise ValueError(message)
    if not allow_empty and len(geometry.face["size"]) == 0:
        message = f"{tool} needs a geometry with at least one face"
        raise ValueError(message)


def _seam_mesh(geometry: Geometry) -> mesh_seam.SeamMesh:
    return mesh_seam.SeamMesh(
        geometry.point,
        geometry.corner,
        geometry.face,
        geometry.edge,
        geometry.whole,
        functools.partial(_triangles_and_faces, geometry),
        rule=transfer.rule,
    )


def _eval_subd_boundary(geometry: Geometry, level: int) -> tuple[NDArray[Any], list[list[int]]]:
    tables = transfer.tables(geometry)
    topo = mesh_seam_topology.build_seam_topology(tables)
    cage = geometry
    if topo.has_seams:
        changes, _, _ = mesh_topology.weld_tables(tables, topo.first)
        cage = geometry.replace(**changes)
    subd = inspection.limit(cage, level, regions=False)
    subd_topo = mesh_seam_topology.build_seam_topology(transfer.tables(subd))
    return subd.point["position"], mesh_topology.polygon_boundary_loops(subd_topo.faces)


@register(id="weld")
def weld(geometry: Geometry, *, grid_m: Positive | None = None) -> tuple[Geometry, dict[str, Any]]:
    """Merge duplicate vertices: points at the same place become one, which also closes split seams.

    If a file left tiny gaps, give `grid_m` to compare positions rounded to the nearest multiple of that
    spacing on each axis. Points across a cell boundary stay separate, however close. Each group keeps
    its first original position. Weld before taking `pieces` to count across these gaps.

    Returns the welded geometry and a report with `vertices` `[before, after]`, `differing` (point attributes
    whose merged rows differed from the kept row), `degenerate_faces` and their stable `degenerate_face_ids`.
    These polygons have a triangle with a repeated point. They stay in the mesh for the caller to inspect or
    remove with `extract_faces`. Corner attributes stay on corners. When present, `edge["point"]` is remapped
    to the welded point rows. Welded points keep the maximum of each material field, `stiffness` and
    `bending_scale`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]],
    ...     [0, 1, 2, 4, 5, 3],
    ... )
    >>> welded, report = weld(g)
    >>> report["vertices"]
    [6, 4]
    """
    points = geometry.point["position"]
    first = native.position_remap(points) if grid_m is None else mesh_topology.grid_remap(points, grid_m)
    changes, differing, n_kept = mesh_topology.weld_tables(transfer.tables(geometry), first)
    out = geometry.replace(**changes)
    if packing.has_faces(out):
        tri = packing.triangles(out)
        collapsed = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])
        ids = np.unique(inspection.triangle_face_ids(out)[collapsed]).tolist() if collapsed.any() else []
    else:
        ids = []
    return out, {
        "vertices": [len(first), n_kept],
        "differing": differing,
        "degenerate_faces": len(ids),
        "degenerate_face_ids": ids,
    }


@register(id="flip_caps")
def flip_caps(geometry: Geometry) -> tuple[Geometry, dict[str, Any]]:
    """Fix bad thin triangles: flip the edges of slivers (caps). The report names those that it has to leave.

    Flip outer edges of interior three-face caps until none remain or caps repeat.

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
    _require_face_mesh(geometry, "flip_caps", allow_empty=True)
    if (geometry.face["size"] != TRIANGLE).any():
        message = "flip_caps needs a triangle geometry"
        raise ValueError(message)
    judged = geometry.point.get("rest", geometry.point["position"])
    triangles, raw = native.flip_caps(
        judged,
        packing.triangles(geometry),
        point_ids=geometry.point["id"],
        face_ids=geometry.face["id"],
    )
    report = mesh_topology.flip_caps_report(geometry.point["id"], raw)
    corner = mesh_topology.remap_flipped_corners(geometry.corner, triangles, raw["faces"])
    return geometry.replace(corner=corner), report


@register(id="flip_faces")
def flip_faces(
    geometry: Geometry, *, faces: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None
) -> tuple[Geometry, dict[str, Any]]:
    """Turn inside-out faces the right way round: reverse their winding and flip their normals.

    For a part that `kata.render` says turns inward, or a piece that was made with its rows or sections the other way
    round. `faces` are stable IDs, names of regions, or a `Selector` expression; without it every face turns. Shape,
    IDs, names, UVs and morphs stay. A tangent keeps its direction and changes its handedness. The report has `faces`,
    how many turned.
    See also: `mirror`, which turns faces as it reflects them, and `flip_caps`, which moves edges.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 3], 4)
    >>> over, report = flip_faces(g)
    >>> over.corner["point"].tolist(), report
    ([0, 3, 2, 1], {'faces': 1, 'warnings': []})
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
    changes = mesh_mirror.flip_tables(transfer.tables(geometry), turned)
    return geometry.replace(**changes), {"faces": int(turned.sum())}


class SheetGrid(TypedDict, total=False):
    """One sheet patch with explicit rows or an ordered set of shape curves."""

    rows: ArrayLike
    rails: Sequence[Mapping[str, Any]]
    sections: Sequence[Mapping[str, Any]]
    count: Annotated[int, Range(ge=2)]
    closed: bool
    cap_ends: bool
    flip: bool
    mirror: bool
    states: Mapping[str, ArrayLike]
    normals: ArrayLike
    state_normals: Mapping[str, ArrayLike]
    uvs: ArrayLike


def _sheet_line(item: Mapping[str, Any], count: int, label: str, *, rail: bool) -> tuple[list[Any], bool]:
    curve = item.get("curve", item) if isinstance(item, Mapping) else None
    if not isinstance(curve, Mapping):
        msg = f"{label} needs a curve or a curve_fit result"
        raise TypeError(msg)
    closed = bool(curve.get("closed", False))
    if rail and closed:
        msg = f"{label} is closed. Use sections for closed curves, or open rails with closed=True around the strip"
        raise ValueError(msg)
    try:
        result = native.curve_sample(curve, None, count, None, None)
    except (ValueError, TypeError, OverflowError) as error:
        msg = f"{label}: {error}"
        raise type(error)(msg) from error
    return [sample["point"] for sample in result["samples"]], closed


def _sample_grid(name: str, grid: SheetGrid, warnings: list[str]) -> Mapping[str, Any]:
    label = f"grids[{name!r}]"
    if sum(key in grid for key in ("rows", "rails", "sections")) != 1:
        msg = f"{label}: choose just one of rows, rails or sections"
        raise ValueError(msg)
    if "rows" in grid:
        if "count" in grid:
            msg = f"{label}: count only applies to curves"
            raise ValueError(msg)
        return grid
    spec: dict[str, Any] = dict(grid)
    key = "rails" if "rails" in spec else "sections"
    curves = spec.pop(key)
    if not isinstance(curves, Sequence) or isinstance(curves, str | bytes) or len(curves) < _MIN_SAMPLES:
        msg = f"{label}.{key} needs an ordered list of at least two curves"
        raise ValueError(msg)
    if "count" not in spec:
        msg = f"{label}: give a sample count for {key}"
        raise ValueError(msg)
    count = int(spec.pop("count"))
    rows = []
    for index, item in enumerate(curves):
        line = f"{label}.{key}[{index}]"
        samples, closed = _sheet_line(item, count, line, rail=key == "rails")
        if key == "sections" and spec.setdefault("closed", closed) != closed:
            msg = f"{line}: sections must be all open or all closed and agree with the grid's closed flag"
            raise ValueError(msg)
        rows.append(samples)
    samples_grid = np.asarray(rows)
    if key == "rails":
        directions = samples_grid[:, -1] - samples_grid[:, 0]
        opposed = np.flatnonzero(np.sum(directions[1:] * directions[:-1], axis=1) < 0)
        warnings.extend(
            f"{label}.rails[{i + 1}] runs opposite to rails[{i}]. Check the ends and reverse one if needed"
            for i in opposed
        )
        samples_grid = samples_grid.transpose(1, 0, 2)
    spec["rows"] = samples_grid
    return spec


@register(id="sheets")
def sheets(grids: Mapping[str, SheetGrid]) -> tuple[Geometry, dict[str, Any]]:
    """Build a sheet or ribbon mesh from named curves, rails, sections or point grids.

    Connect named sample grids into one triangulated Geometry with station-based stable IDs.

    Down cross across faces out (unless reversed by `flip`; `mirror` reflects X in every state and corrects
    winding). `grids` maps each name to `{rows: [R, C, 3], states?: {name: [R, C, 3]}, uvs?: [R, C, 2], closed?,
    cap_ends?, flip?, mirror?}`. `closed=True` repeats the first column at the end for a seam, so custom `uvs` must
    supply `C + 1` pairs per row. `cap_ends=True` (with `closed=True`) closes non-degenerate end rings with outward
    cap triangles and pairs opposing front/back diagonals on even-column strips. Writes `corner["uv"]`,
    `corner["normal"]`, `point["morph/<state>"]` and `face["region/<name>"]`, and returns `(geometry, {"charts": ...})`.

    For a strip, give only the curves that define the shape, such as the two edges, a ridge and turns.
    Use ordered open `rails` running along it, or `sections` across it. Each line can be a curve or an entire
    `curve_fit` result. `count` samples each curve at equal arc lengths. The spans between lines are straight.
    Use `surface_loft` for smooth interpolation across them. Do not fit curves to every row or column of
    an existing mesh.

    Sections must agree on closure. Closed sections automatically close the seam and need at least three
    samples. With open rails use `closed=True` to join the last rail back to the first. The report warns
    about neighbouring rails with opposing end-to-end directions. Unequal lengths can put matching features
    at different stations. Increasing `count` cannot fix that skew. Use `surface_loft` with alignment marks.
    `states` and other per-sample arrays have fixed dimensions. Rebuild them when changing `count`.

    >>> g, report = sheets({"tile": {"rows": [[[0, 1, 0], [1, 1, 0]], [[0, 0, 0], [1, 0, 0]]]}})
    >>> len(g.face["size"]), sorted(report["charts"])
    (2, ['tile'])
    """
    warnings: list[str] = []
    built = native.sheets({name: _sample_grid(name, grid, warnings) for name, grid in grids.items()})
    report = {"charts": built["charts"]}
    if warnings:
        report["warnings"] = warnings
    return packing.to_geometry(mesh_topology.sheets_pack_dict(built)), report


@query(id="vertex_normals")
def vertex_normals(geometry: Geometry) -> NDArray[np.float32]:
    """Get one smooth normal per vertex as an array, the same on both sides of a seam.

    Angle-weighted polygon smooth unit vertex normals, averaged across equal-position seams.

    See also: `shading.recompute_normals`, `shading.transfer_proxy_normals`, `shading.outline_normals`.
    """
    _require_face_mesh(geometry, "vertex_normals", allow_empty=True)
    return _vertex_normals(geometry)


def _vertex_normals(geometry: Geometry) -> NDArray[np.float32]:
    return mesh_seam_topology.smooth_vertex_normals(
        geometry.point["position"], geometry.corner["point"], geometry.face["size"]
    )


@query(id="boundary_loops")
def boundary_loops(geometry: Geometry) -> list[NDArray[np.uint64]]:
    """Find the holes and open edges of a mesh: point IDs of each loop, in order. UV seams are not counted.

    Merges equal positions first and names each merged point by its first row. Loops pass directly to `seam_check`
    and `seam_sync`; use `packing.id_rows(geometry.point["id"], loop)` to index point columns.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[70, 80, 90])
    >>> [loop.tolist() for loop in boundary_loops(g)]
    [[70, 80, 90]]
    """
    _require_face_mesh(geometry, "boundary_loops", allow_empty=True)
    loops = native.boundary_loops(geometry.point["position"], packing.triangles(geometry))
    return [geometry.point["id"][rows] for rows in loops]


@query(id="locate")
def locate(
    geometry: Geometry, faces: str | Sequence[int | str] | selection.Selector | ArrayLike
) -> list[dict[str, Any]]:
    """Find where report face IDs lie on a mesh and return a camera to view or look at that place on the model.

    `faces` are stable IDs, as in `folded_face_ids` of `surface.subd_fit` or from `intersecting_faces`, names of
    face regions, or a `Selector` expression. The result has one entry for each patch of faces that touch, the largest
    first:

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
    _require_face_mesh(geometry, "locate", allow_empty=False)
    ids = np.unique(packing.parse_uint64_ids(selection.face_ids(geometry, faces), name="faces"))
    rows, found = selection.match_ids(geometry.face["id"], ids)
    if not found.all():
        message = f"no face has the ID {ids[~found].tolist()}; give IDs of this geometry, not rows"
        raise ValueError(message)
    corners = selection.corner_points(geometry, rows)
    normals = _vertex_normals(geometry)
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
    a: Geometry, b: Geometry | None = None, *, touch: Finite | None = None
) -> dict[str, NDArray[np.uint64]]:
    """Check a mesh for self-intersections, or whether it passes through another: pairs of face IDs, each pair once.

    `crossing` has the pairs that reach more than `touch` metres into each other, and `touching` the others. Give the
    IDs to `locate` to learn which place of the model they are and to see it. For many parts at once there is
    `intersecting_pairs`.

    To learn which self-intersections an edit introduced, `topology.cage_topology(after, start=before)` has them under
    `changes`. For two meshes compare the pairs of before and after: faces keep their IDs.

    >>> from kata.core.value import Geometry
    >>> a = Geometry.polygons([[0, 0, 0], [2, 0, -1], [2, 0, 1]], [0, 1, 2], face_ids=[7])
    >>> b = Geometry.polygons([[0, 0, 0], [1, -1, 0], [1, 1, 0]], [0, 1, 2], face_ids=[9])
    >>> intersecting_faces(a, b)["crossing"].tolist()
    [[7, 9]]
    """
    _require_face_mesh(a, "intersecting_faces", allow_empty=True)
    if b is not None:
        _require_face_mesh(b, "intersecting_faces", allow_empty=True)
    return inspection.intersections(a, b, touch=touch)


def _face_places(g: Geometry, ids: Sequence[int]) -> list[dict[str, Any]]:
    rows = packing.id_rows(g.face["id"], np.asarray(ids, dtype=np.uint64))
    places = []
    for row, corners in zip(rows, selection.corner_points(g, rows), strict=True):
        xyz = g.point["position"][corners]
        places.append(
            {
                "regions": mesh_locate.region_names(g.face, np.array([row])),
                "min_m": xyz.min(axis=0).tolist(),
                "max_m": xyz.max(axis=0).tolist(),
            }
        )
    return places


@query(id="intersecting_pairs")
def intersecting_pairs(  # noqa: PLR0913
    geometries: Mapping[str, Geometry],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    self_check: bool = False,
    touch: NonNegative | None = None,
    detail: bool = False,
    max_pairs: NonNegativeInt = 32,
) -> dict[str, Any]:
    """Find which parts intersect each other and where panels cross, in one call.

    Batched triangle intersection checks across named geometries, building each BVH once in parallel.

    When `pairs` is None, checks every unique unordered pair `(a, b)` in sorted key order (plus `(a, a)` for each
    geometry when `self_check=True`). Explicit `pairs` may also include self-pairs `(a, a)`. Returns only pairs
    with at least one crossing or touching hit, with `crossing` and `touching` pairs of stable face IDs as from
    `intersecting_faces`. Set `detail=True` to include `units` (`"m"`), `tolerance_m`, and per-pair
    `classification` (`"crossing"` or `"touching"`), `min_distance_m`, `max_penetration_m`, and sample
    deepest-first `face_pairs` / `triangle_pairs` capped at `max_pairs`. Each entry in `locations` corresponds
    to a sampled face pair. The two records give the regions (including panel and shell side) and bounds
    (`min_m`, `max_m`) of each face, in the same order as its IDs.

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
        _require_face_mesh(geom, f"intersecting_pairs[{name!r}]", allow_empty=True)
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
    tri_face_ids = {row: inspection.triangle_face_ids(geometries[name]) for row, name in enumerate(names)}
    if not detail:
        raw_hits = native.intersecting_pairs(mesh_inputs, pair_indices, touch=touch)
        return mesh_queries.aggregate_pair_hits(names, raw_hits, tri_face_ids, len(pair_indices))
    detailed_hits, tolerance_m = native.intersecting_pairs_detailed(mesh_inputs, pair_indices, touch=touch)
    report = mesh_queries.aggregate_detailed_pair_hits(
        names,
        detailed_hits,
        tri_face_ids,
        len(pair_indices),
        tolerance_m=tolerance_m,
        max_pairs=max_pairs,
    )
    for (a, b), hit in report["pairs"].items():
        faces = hit["face_pairs"]
        left = _face_places(geometries[a], [pair[0] for pair in faces])
        right = _face_places(geometries[b], [pair[1] for pair in faces])
        hit["locations"] = list(zip(left, right, strict=True))
    return report


@query(id="ray_hits")
def ray_hits(
    geometry: Geometry,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    region: str | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]:
    """Shoot rays at a mesh (raycast) and get where they hit, as to find the surface in front of a point.

    Each hit gives the input `ray` row, the XYZ `point`, `distance`, `normal` and stable polygon `face_id`
    (uint64) for `mesh.locate`. The `barycentric` weights refer to `triangle_row` (uint32) in the full
    `packing.triangles(geometry)` table, even within a region. A miss has no row. By default only the nearest
    hit per ray is returned. Set `all_hits` to include every hit in distance order.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], face_ids=[17])
    >>> hit = ray_hits(g, [[0.2, 0.2, 1], [2, 2, 1]], [[0, 0, -1], [0, 0, -1]])
    >>> hit["ray"].tolist(), hit["distance"].tolist(), hit["face_id"].tolist(), hit["triangle_row"].tolist()
    ([0], [1.0], [17], [0])
    """
    for element, name in (("point", "position"), ("corner", "point"), ("face", "size"), ("face", "id")):
        if name not in getattr(geometry, element):
            message = f"ray_hits requires a polygon mesh with {element}.{name}"
            raise ValueError(message)
    subset = None if region is None else selection.region_triangles(geometry, region)
    hits = native.ray_hits(
        geometry.point["position"],
        packing.triangles(geometry),
        origins,
        directions,
        subset=subset,
        all_hits=all_hits,
    )
    hits["face_id"] = inspection.triangle_face_ids(geometry)[hits["triangle_row"]]
    return hits


def _seam_check(  # noqa: PLR0913
    a: Geometry,
    b: Geometry,
    *,
    loop_a: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    loop_b: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    tolerance_m: float = 1e-5,
    check_subd: bool = False,
    partial: bool = False,
    expected_open_loops: int | None = None,
) -> dict[str, Any]:
    explicit_loops = (
        None if loop_a is None else functools.partial(selection.loop_rows, a, loop_a, "loop_a"),
        None if loop_b is None else functools.partial(selection.loop_rows, b, loop_b, "loop_b"),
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


@query(id="seam_check")
def seam_check(  # noqa: PLR0913
    a: Geometry,
    b: Geometry,
    *,
    loop_a: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    loop_b: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    tolerance_m: Finite = 1e-5,
    check_subd: bool = False,
    partial: bool = False,
    expected_open_loops: NonNegativeInt | None = None,
) -> dict[str, Any]:
    """Check whether two open borders will weld cleanly: gaps, normals, UVs, weights.

    Extracts open polygon boundary loops when `loop_a` or `loop_b` is omitted, aligns full closed loops by
    default (`partial=False`), or inspects shared partial boundary chains when `partial=True` (for example a
    mirrored half-mesh with an open rim). Duplicate-vertex UV seams are matched across coincident edges without
    welding them first. Explicit loops are names of lines, edge `Selector` expressions, or
    ordered stable point IDs as `boundary_loops` returns.
    Returns `compatible`, `counts`, `position_gap_m`, `normal_angle_deg`, `uv_gap`, `uv_classification`,
    `uv_oriented`, `skin`, `subd_gap_m`, and `issues`, checking positions, normals, UVs, joint-name skin weights,
    simulated weld topology (including `expected_open_loops` when provided), and optional Catmull-Clark boundary
    agreement.

    `uv_classification` distinguishes shared, disjoint and mixed UV islands. Marked seams are cuts. Unmarked
    UV edges are shared when their endpoints match in either order within the weld tolerance. `uv_oriented`
    requires positive triangle winding on both sides and matching directions on shared edges.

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
    _require_face_mesh(a, "seam_check", allow_empty=False)
    _require_face_mesh(b, "seam_check", allow_empty=False)
    return _seam_check(
        a,
        b,
        loop_a=loop_a,
        loop_b=loop_b,
        tolerance_m=tolerance_m,
        check_subd=check_subd,
        partial=partial,
        expected_open_loops=expected_open_loops,
    )


@register(id="seam_sync", point_sources=points_from("target"))
def seam_sync(  # noqa: PLR0913
    source: Geometry,
    target: Geometry,
    *,
    source_loop: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    target_loop: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    sync_position: bool = True,
    position_blend: UnitInterval = 1.0,
    sync_normal: bool = True,
    sync_outline_normal: bool = True,
    sync_skin: bool = True,
    pin_morphs: bool = True,
    transition_rings: NonNegativeInt = 1,
    max_distance_m: NonNegative = 0.02,
) -> tuple[Geometry, dict[str, Any]]:
    """Align and synchronize the boundary vertices of two meshes that meet, moving one to close a neck or wrist gap.

    Performs one-sided synchronization (leaving `source` untouched): automatically pairs the closest open boundary
    loops (or uses `source_loop` / `target_loop`, each a named line, edge `Selector` expression, or ordered stable
    point IDs), moving duplicate-vertex UV-seam copies together without welding the UV seam. Supports exact 1:1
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
    _require_face_mesh(source, "seam_sync", allow_empty=False)
    _require_face_mesh(target, "seam_sync", allow_empty=False)
    explicit_loops = (
        None if source_loop is None else functools.partial(selection.loop_rows, source, source_loop, "source_loop"),
        None if target_loop is None else functools.partial(selection.loop_rows, target, target_loop, "target_loop"),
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


def _part_sources(
    arguments: Mapping[str, Any], report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    if report.get("mode") == "keep_split":
        return {output_rows.output: set(output_rows.values())}
    # Kept rows preserve concatenation order. Only the seam needs an explicit map.
    rows = list(output_rows)
    selected = np.zeros(report["vertices"][0], dtype=bool)
    if "welded_rows" in report:
        removed, targets = np.asarray(report["welded_rows"]).T
        kept = np.ones_like(selected)
        kept[removed] = False
        selected[np.flatnonzero(kept)[rows]] = True
        selected[removed] = np.isin(targets, rows)
    else:
        selected[rows] = True
    result: dict[str, set[int]] = {}
    offset = 0
    for part in report["parts"]:
        name = report.get("mirrored", {}).get(part, part)
        ids = arguments[name].point["id"]
        result.setdefault(name, set()).update(ids[selected[offset : offset + len(ids)]].tolist())
        offset += len(ids)
    return result


@register(id="stitch_seam", point_sources=_part_sources)
def stitch_seam(  # noqa: PLR0913
    host: Geometry,
    part: Geometry,
    *,
    host_loop: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    part_loop: str | Sequence[str] | selection.Selector | ArrayLike | None = None,
    align: Literal["similarity", "rigid", "none"] = "similarity",
    mode: Literal["weld", "keep_split"] = "weld",
    balance: UnitInterval = 0.0,
    normal_mode: Literal["average", "host", "part"] = "average",
    skin_mode: Literal["blend", "host", "part"] = "blend",
    transition_rings: NonNegativeInt = 2,
    sync_uv_orientation: bool = True,
    check_subd: bool = False,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Weld a part onto another along their open edges, as a hand to an arm, with matching normals, weights, UVs.

    Align, blend, unify normals, skin weights and UV orientation, and weld or keep-split `part` onto `host`.

    Pairs open boundary loops automatically (or resolves explicit `host_loop` / `part_loop` named lines, edge
    `Selector` expressions, or stable point IDs) with manifold winding alignment, preserving longitudinal
    duplicate-vertex UV seams while welding across the joined rim (so `welded_points` counts all welded raw rows,
    including UV-seam copies at shared rim positions). Supports 1:1 parity and `2^k` Catmull-Clark parity in
    `mode="keep_split"` with `check_subd=True`. Fits a proper `"rigid"` or `"similarity"` 4x4 transform mapping
    `part_loop` onto `host_loop` (returned in `report["transform"]` for `rig.attach_joints` and rigid accessories),
    blends boundary positions by `balance` (`0.0` keeps `host` fixed, `0.5` meets at the midpoint) over
    `transition_rings`, unifies `corner["normal"]`, optional `corner["shading_normal"]`, and optional
    `point["outline_normal"]` strictly inside `transition_rings` (leaving interior custom/proxy normals outside the
    band bit-for-bit untouched), synchronizes normalized `(skin_joint, skin_weight)` across the seam, and checks/aligns
    UV strip direction. Returns `{"geometry": welded}` for `mode="weld"` or `{"host": synced_host, "part": synced_part}`
    for `mode="keep_split"`.

    UV alignment checks every face in the UV islands touching the seam. A reflection requires all affected
    part triangles to be flipped and all host triangles to be valid. `uv_flipped_triangles_before` and
    `uv_flipped_triangles_after` count flipped triangles in these islands across both meshes.

    Rigid and similarity fits follow successive rings to each reversal in axial travel to establish the
    surface winding beyond a shallow lip. For an ambiguous rim, prealign the pieces and use `align="none"`.
    Blending rejects new self-crossings in each connected surface being joined. Equal-count joins also
    reject crossings between the two fitted surfaces.

    With unequal counts the coarse rim is fitted by least squares against the fine samples. The protected rim
    stays fixed after alignment. Check `max_gap_after_m` and `warnings` for residuals the coarse rim cannot match.
    Normal and skin choices apply at shared samples, with interpolation onto the fine rim unless it is the donor.

    >>> from kata.core.value import Geometry
    >>> host = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> part = Geometry.polygons(
    ...     [[0, 1.5, 0], [1, 1.5, 0], [1, 1.5, 1], [0, 1.5, 1], [0, 2.5, 0], [1, 2.5, 0], [1, 2.5, 1], [0, 2.5, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> out, rep = stitch_seam(host, part, align="rigid", mode="weld")
    >>> rep["welded_points"], round(rep["max_gap_after_m"], 6), len(out["geometry"].face["size"])
    (4, 0.0, 8)
    """
    _require_face_mesh(host, "stitch_seam", allow_empty=False)
    _require_face_mesh(part, "stitch_seam", allow_empty=False)
    explicit_loops = (
        None if host_loop is None else functools.partial(selection.loop_rows, host, host_loop, "host_loop"),
        None if part_loop is None else functools.partial(selection.loop_rows, part, part_loop, "part_loop"),
    )
    options = mesh_seam_stitch.SeamStitchOptions(
        explicit_loops=explicit_loops,
        align=align,
        mode=mode,
        balance=balance,
        normal_mode=normal_mode,
        skin_mode=skin_mode,
        transition_rings=transition_rings,
        sync_uv_orientation=sync_uv_orientation,
        check_subd=check_subd,
        remap_skin_joints=packing.remap_skin_joints,
    )
    raw, report = mesh_seam_stitch.stitch_seam_tables(_seam_mesh(host), _seam_mesh(part), options)
    rows_h, rows_p = report.pop("_seam_rows")
    report.pop("_seam_pairs", None)
    synced_host = host.replace(**raw["changes_host"]) if raw["changes_host"] else host
    synced_part = part.replace(**raw["changes_part"]) if raw["changes_part"] else part
    if check_subd:
        check = _seam_check(
            synced_host,
            synced_part,
            loop_a=synced_host.point["id"][rows_h],
            loop_b=synced_part.point["id"][rows_p],
            check_subd=True,
        )
        report["subd_gap_m"] = check["subd_gap_m"]
        report["warnings"].extend(
            issue for issue in check["issues"] if "subd" in issue or issue.startswith("position gap")
        )
    if mode == "keep_split":
        return {"host": synced_host, "part": synced_part}, report
    count = len(host.point["id"])
    report["parts"] = ["host", "part"]
    report["vertices"] = [count + len(part.point["id"]), len(raw["welded_tables"]["point"]["id"])]
    report["welded_rows"] = raw["welded_rows"]
    return {"geometry": Geometry(**raw["welded_tables"])}, report


def _cap_holes_sources(
    _arguments: Mapping[str, Any], report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    origins = report.get("cap_point_origins") or {}
    found: set[int] = set()
    for pid in output_rows.values():
        if parents := origins.get(str(pid)):
            found.update(parents)
        else:
            found.add(pid)
    return {"geometry": found}


@register(id="cap_holes", point_sources=_cap_holes_sources)
def cap_holes(geometry: Geometry, *, region: str = "cap") -> tuple[Geometry, dict[str, Any]]:
    """Fill the holes of a mesh: close every open boundary loop with triangles.

    Fill every open polygon boundary loop with a centroid triangle fan of coherent outward winding.
    Duplicate-vertex UV seams are kept split and are not treated as open holes.

    Preserves all existing point, corner, face, edge and whole attributes, assigns fresh stable IDs to the
    added cap vertices and faces, and tags cap faces under `face["region/<region>"]`. A cap has its own normals and
    tangents, and takes UVs, colors, weights, material and other attributes from the points and faces round the hole.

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
    _require_face_mesh(geometry, "cap_holes", allow_empty=True)
    changes, report = mesh_cap.cap_holes_tables(transfer.tables(geometry), region=region)
    if changes is None:
        return geometry, report
    result = geometry.replace(**changes)
    n_orig = len(geometry.point["id"])
    added_faces = int(report["added_faces"])
    if added_faces > 0 and len(result.point["id"]) > n_orig:
        cap_corners = np.asarray(result.corner["point"][-added_faces * TRIANGLE :], dtype=np.intp).reshape(-1, TRIANGLE)
        orig_ids = geometry.point["id"]
        out_ids = result.point["id"]
        origins: dict[str, list[int]] = {}
        for tri in cap_corners.tolist():
            cap_row = tri[2]
            if cap_row >= n_orig:
                key = str(int(out_ids[cap_row]))
                bucket = origins.setdefault(key, [])
                for row in (tri[0], tri[1]):
                    pid = int(orig_ids[row])
                    if pid not in bucket:
                        bucket.append(pid)
        if origins:
            report["cap_point_origins"] = origins
    return result, report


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


@register(id="mirror", point_sources=points_from("geometry"))
def mirror(
    geometry: Geometry | Skeleton | Data,
    *,
    axis: Literal["x", "y", "z"] = "x",
    uv_mode: Literal["flip", "offset_u", "keep"] = "flip",
    swap_sides: bool = True,
) -> tuple[Geometry | Skeleton | Data, dict[str, Any]]:
    """Mirror or reflect a mesh or skeleton across an axis plane: make the other side (right hand, foot, eye from left).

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
    (('hand.R',), [[-1.0, 0.0, 0.0]], {'renamed': 1, 'warnings': []})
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
    changes = mesh_mirror.mirror_tables(transfer.tables(geometry), axis=axis, uv_mode=uv_mode, swap_sides=swap_sides)
    return geometry.replace(**changes) if changes else geometry, report


def _part_vertex_normals(geoms: Sequence[Geometry], index: int) -> NDArray[np.float32]:
    return _vertex_normals(geoms[index])


def _eval_named_subd_boundary(
    parts: Mapping[str, Geometry], name: str, level: int
) -> tuple[NDArray[Any], list[list[int]]]:
    return _eval_subd_boundary(parts[name], level)


def _separate_lines(host: Geometry, part: Geometry, name: str) -> tuple[Geometry, dict[str, str]]:
    """Do not turn a host line and a distinct line on an attached part into a disconnected selection."""
    collisions = set(host.edge) & (part.edge.keys() | part.face.keys()) | (host.face.keys() & part.edge.keys())
    renamed = {
        f"region/{name}/{key.removeprefix('region/')}": key for key in sorted(collisions) if key.startswith("region/")
    }
    if not renamed:
        return part, {}
    if taken := renamed.keys() & (host.edge.keys() | host.face.keys() | part.edge.keys() | part.face.keys()):
        message = (
            f"cannot separate lines: {sorted(taken)} already in use. "
            f"If the host held an earlier {name!r}, take it with extract_faces(part=...)"
        )
        raise ValueError(message)

    def changes(table: Mapping[str, Any]) -> dict[str, Any]:
        return {new: table[key] for new, key in renamed.items() if key in table} | dict.fromkeys(renamed.values())

    return part.replace(edge=changes(part.edge), face=changes(part.face)), renamed


def _fit_parts(
    names: list[str], parts: dict[str, Geometry], *, stitch: str, mirror: bool
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if stitch not in parts:
        message = f"stitch must name the host among {names}, got {stitch!r}"
        raise ValueError(message)
    names.remove(stitch)
    if mirror:
        mesh_mirror.need_sides(names)
    given = names.copy()
    names[:] = [stitch]
    mirrored: dict[str, str] = {}
    for name in given:
        names.append(name)
        other = mesh_mirror.swap_side_name(name)
        if mirror and other != name and other not in parts:
            parts[other] = parts[name].replace(**mesh_mirror.mirror_tables(transfer.tables(parts[name])))
            mirrored[other] = name
            names.append(other)

    options = mesh_seam_stitch.SeamStitchOptions(packing.remap_skin_joints, align="none", mode="combine", balance=0.5)
    fits = []
    generated = None
    for name in names[1:]:
        host, part = parts[stitch], parts[name]
        try:
            raw, fit = mesh_seam_stitch.stitch_seam_tables(_seam_mesh(host), _seam_mesh(part), options)
        except ValueError as error:
            message = f"seam {stitch!r} to {name!r}: {error}"
            raise ValueError(message) from error
        # Normals computed for the first join cannot serve as authored normals for the next one.
        if "normal" not in host.corner:
            current = raw["changes_host"]["corner"].pop("normal")
            if generated is None:
                generated = current
            else:
                changed = np.isin(host.corner["point"], fit["_host_band"])
                generated[changed] = current[changed]
        parts[stitch] = host.replace(**raw["changes_host"])
        parts[name], fit["renamed"] = _separate_lines(host, part.replace(**raw["changes_part"]), name)
        fits.append(fit)
    if generated is not None:
        parts[stitch] = parts[stitch].replace(corner={"normal": generated})
    return fits, mirrored


@register(id="combine", point_sources=_part_sources)
def combine(  # noqa: PLR0913
    *,
    stitch: str | None = None,
    mirror: bool = False,
    weld_tolerance_m: NonNegative | None = None,
    validate_seams: bool = True,
    check_subd: bool = False,
    tag_parts: bool = True,
    order: Sequence[str] | None = None,
    **parts: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Join meshes into one: attach a head, hands or other parts to a body and weld their open rims.

    For a head and a body of Kata, the shared recipe `rig.character` puts the head in place, does this, and rigs both.

    To fit several parts already in place, name the host with `stitch`. Each part's closest pair of open rims
    must have equal counts. Opposite winding and the best cyclic shift determine the weld. Only those points
    are joined. The host comes first and keeps its IDs. The rims meet halfway. The change fades over up to six
    rows on each side, stopping halfway to other host openings. Smoothing moves each point by at most the gap. The next
    row stays fixed. Rims further apart than the opening is wide are refused, and a quarter of that gives a warning.
    With `mirror=True`, supply one side (such as `hand.L`) and its missing partner follows across X=0. A part
    without a side such as `head` joins once. For a rigid or similarity fit or explicit loops see `stitch_seam`.
    When a line name is used on both sides, the part's name gains its prefix (like `hand.L/wrist.L`).
    Use `weld_tolerance_m` for proximity welding without fitting.

    Preserves polygon sizes (quads stay quads), per-corner UVs and normals across welded seams, `point["rest"]`,
    `point["morph/*"]`, unified `whole["joints"]`/`skin_joint`/`skin_weight`, `face["region/*"]`, unified
    `whole["materials"]`/`face["material"]`, deduplicated `edge/*`, and remapped `whole["landmarks"]`.
    Edges of faceless curves keep their direction. `tag_parts` adds a region per input and records its name
    in `whole["part_tags"]` so strand selection can exclude these regions even after another combine.
    A part tag and an authored region cannot share a name, including tags inherited from earlier joins.
    Missing UV sets are filled with zeros on parts without them.
    Other metadata is kept when the parts that supply it agree. Every part must supply identical `soft` settings.
    The report names conflicting or incomplete fields that were dropped. For a weld, `welded_rows` pairs each
    removed row in the concatenated inputs (in `parts` order) with its surviving output row.
    `report["seams"]` has one record per welded seam, with its normal angle and UV and skin gaps, and what looks wrong
    is in `report["warnings"]`. Seams are None when unchecked (`validate_seams=False`, or no welding). With `stitch`,
    each seam also gives `gap_before_m`, the furthest a point of each part moved (`moved_m`), the largest change of
    direction before and after smoothing (`max_turn_before`, `max_turn`) and all remaining
    `sharp_turns` over the seam normal angle limit.
    Each turn has `turn_deg`, the output `point_id` and the `ring` (zero at the seam, negative on the host
    and positive on the part). Only unbranched paths contribute. Without one, the maxima are None.
    With tagged welds, `extract_faces(part=...)` recovers the input's IDs at the assembled positions.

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
    names = mesh_combine.part_order(list(parts), order)
    fits = None
    mirrored: dict[str, str] = {}
    if stitch is not None:
        if weld_tolerance_m is not None:
            message = "give stitch or weld_tolerance_m, not both"
            raise ValueError(message)
        fits, mirrored = _fit_parts(names, parts, stitch=stitch, mirror=mirror)
        weld_tolerance_m = 0.0
    elif mirror:
        message = "mirror requires stitch to name the host"
        raise ValueError(message)
    geoms = [parts[name] for name in names]
    ctx = mesh_combine.CombineContext(
        names,
        [transfer.tables(g) for g in geoms],
        [],
        packing.remap_skin_joints,
        functools.partial(_part_vertex_normals, geoms),
    )
    subd_eval = functools.partial(_eval_named_subd_boundary, parts) if check_subd else None
    options = mesh_assemble.AssembleOptions(weld_tolerance_m, validate_seams, tag_parts, subd_eval, fits)
    tables, report = mesh_assemble.assemble_combined(ctx, [_seam_mesh(g) for g in geoms], options)
    if mirrored:
        report["mirrored"] = mirrored
    return Geometry(**tables), report


def _parse_seam_mask(
    geometry: Geometry,
    seam: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector,
    keep_point: int | str | selection.Selector,
) -> NDArray[np.bool_]:
    ids, closed = selection.chain_ids(geometry, seam, label="seam")
    seam_ids = packing.parse_uint64_ids(ids, name="seam", allow_empty=False)
    mesh_extract.validate_seam_ids(seam_ids)
    if isinstance(keep_point, str | Mapping):
        resolved = selection.point_ids(geometry, keep_point, label="keep_point", allow_face_regions=True)
        if not resolved:
            message = f"keep_point: {keep_point!r} selected no points"
            raise ValueError(message)
        seam_set = {int(pid) for pid in seam_ids.tolist()}
        keep_point = next((pid for pid in resolved if int(pid) not in seam_set), resolved[0])
    if isinstance(keep_point, bool | np.bool_) or not isinstance(keep_point, int | np.integer):
        message = f"keep_point must be a single non-negative integer point ID, got {keep_point!r}"
        raise TypeError(message)
    keep_arr = packing.parse_uint64_ids(int(keep_point), name="keep_point", allow_empty=False, allow_scalar=True)
    named = isinstance(seam, Mapping) or selection.has_names(seam)
    return mesh_extract.extract_mask_by_seam(
        transfer.tables(geometry), seam_ids, keep_arr, closed=closed if named else None
    )


def _piece_rows(geometry: Geometry, *, split_seams: bool) -> tuple[list[list[int]], list[list[int]]]:
    faces = mesh_topology.polygon_faces(geometry.corner, geometry.face)
    if not faces:
        return [], []
    points = geometry.point["position"]
    joined = None if split_seams else native.position_remap(points)
    groups = mesh_topology.connected_rows(len(points), faces, joined)
    order = sorted(groups, key=lambda root: (-len(groups[root]), root))
    return faces, [groups[root] for root in order]


@query(id="pieces")
def pieces(geometry: Geometry, *, split_seams: bool = False, toward: Vec3 | None = None) -> list[dict[str, Any]]:
    """List loose mesh pieces (connected components) and compare projected areas on a double wall.

    Each entry gives its zero-based `piece` number, counts of `faces` and point rows (`points`), and the
    bounding box `min_m` and `max_m` in metres. Order is by descending face count, then first point row. Faces meet at
    a shared point or equal position. Use `split_seams=True` to count only shared point rows, keeping splits
    such as those at UV seams. A seam flag alone does not cut a mesh. Loose points and edges are ignored.

    Give `toward` as the direction from the mesh to the viewer to compare sheets by size and winding.
    This adds `area_m2` (surface area) and `front_m2` and `back_m2` (orthographic projected area facing
    toward and away from the viewer). Each fan triangle counts separately, including hidden surfaces.
    Stored shading normals have no effect. Open wraps and closed shells can have equal front and back areas.

    Pass the numbers to `mesh.extract_faces(pieces=...)` on the same mesh with the same `split_seams` setting.
    They can change when the mesh changes.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0],[2,0,0],[3,0,0],[2,1,0]], [[3,4,5],[0,1,2]])
    >>> [(part["piece"], part["min_m"]) for part in pieces(g)]
    [(0, [0.0, 0.0, 0.0]), (1, [2.0, 0.0, 0.0])]
    """
    faces, groups = _piece_rows(geometry, split_seams=split_seams)
    if toward is not None:
        axis = _unit_direction(toward, "toward")
        if not groups:
            return []
        a, b, c = geometry.point["position"][packing.triangles(geometry)].astype(np.float64).transpose(1, 0, 2)
        area = np.cross(b - a, c - a) * 0.5
        projection = area @ axis
        measures = np.column_stack([np.linalg.norm(area, axis=1), projection.clip(min=0), (-projection).clip(min=0)])
        by_face = np.add.reduceat(measures, packing.triangle_starts(geometry), axis=0)
    result = []
    for index, rows in enumerate(groups):
        points = np.unique([point for row in rows for point in faces[row]])
        positions = geometry.point["position"][points]
        result.append(
            {
                "piece": index,
                "faces": len(rows),
                "points": len(points),
                "min_m": positions.min(axis=0).tolist(),
                "max_m": positions.max(axis=0).tolist(),
            }
        )
        if toward is not None:
            total, front, back = by_face[rows].sum(axis=0).tolist()
            result[-1].update(area_m2=total, front_m2=front, back_m2=back)
    return result


def _piece_mask(geometry: Geometry, wanted: int | Sequence[int], *, split_seams: bool) -> NDArray[np.bool_]:
    faces, groups = _piece_rows(geometry, split_seams=split_seams)
    numbers = [wanted] if isinstance(wanted, int) else wanted
    if not numbers:
        message = "pieces needs at least one number from mesh.pieces"
        raise ValueError(message)
    kept = np.zeros(len(faces), dtype=bool)
    for number in numbers:
        if number >= len(groups):
            message = f"no piece {number}, mesh.pieces found {len(groups)} with split_seams={split_seams}"
            raise ValueError(message)
        kept[groups[number]] = True
    return kept


class CutPlane(TypedDict):
    origin: Vec3
    normal: Vec3


def _extract_sources(_arguments: Mapping[str, Any], report: Mapping[str, Any], rows: PointRows) -> dict[str, set[int]]:
    if "source_point_ids" in report:
        return {"geometry": {report["source_point_ids"][i] for i in rows}}
    if origins := report.get("point_origins"):
        found: set[int] = set()
        for pid in rows.values():
            if parents := origins.get(str(pid)):
                found.update(parents)
            else:
                found.add(pid)
        return {"geometry": found}
    return {"geometry": set(rows.values())}


def _filter_plane_landmarks(
    geometry: Geometry,
    origin: NDArray[np.float64],
    normal: NDArray[np.float64],
) -> tuple[Geometry, bool]:
    marks = geometry.whole.get("landmarks")
    if not marks or not isinstance(marks, Mapping):
        return geometry, False
    names = list(marks)
    anchors = packing.anchor_rows(geometry, [marks[name] for name in names])
    tris = packing.triangles(geometry)
    positions = np.asarray(geometry.point["position"], dtype=np.float64)
    pts = np.asarray(
        [np.asarray(anchor["barycentric"], dtype=np.float64) @ positions[tris[anchor["face"]]] for anchor in anchors],
        dtype=np.float64,
    )
    scale_floor = float(np.linalg.norm(np.ptp(positions, axis=0))) if len(positions) else 0.0
    _, _, sides = mesh_clip.plane_distances(pts, origin, normal, scale_floor=scale_floor)
    kept = {name: marks[name] for name, side in zip(names, sides.tolist(), strict=True) if side >= 0}
    if len(kept) == len(marks):
        return geometry, False
    return geometry.replace(whole={"landmarks": kept}), not kept


def _extract_by_plane(
    geometry: Geometry,
    plane: Mapping[str, Any],
    cut_line: str | None,
) -> tuple[Geometry, dict[str, Any]]:
    line_name = None if cut_line is None else selection.check_name(cut_line, "region")
    origin, normal = mesh_clip.parse_cut_plane(plane)
    clipped = mesh_clip.clip_mesh_by_plane(transfer.tables(geometry), origin, normal)
    source_geom, drop_empty_marks = _filter_plane_landmarks(geometry, origin, normal)
    result, dropped = transfer.apply(source_geom, clipped.stencil)
    if drop_empty_marks and "landmarks" in result.whole and not result.whole["landmarks"]:
        result = result.replace(whole={"landmarks": None})
    if line_name is not None:
        result = transfer.name_line(result, line_name, clipped.cut_edges)
    report = dict(clipped.report)
    if clipped.point_origins:
        report["point_origins"] = clipped.point_origins
    if dropped:
        report["dropped_attributes"] = dropped
        report["warnings"] = [*report["warnings"], f"dropped attributes: {', '.join(dropped)}"]
    return result, report


def _part_numbering(tables: dict[str, Any], part: str) -> Mapping[str, Any]:
    record = tables["whole"].get("part_ids", {}).get(part)
    if record is None:
        message = f"no original numbering for {part!r}. Use a tagged weld from mesh.combine"
        raise ValueError(message)
    if not (levels := record.get("levels")):
        return cast("Mapping[str, Any]", record)
    # Each refinement starts the children of a corner at the old point. Recover just this
    # part's cage and let the same subdivision kernel assign the stand-alone sample IDs.
    corners = tables["corner"]["point"][:: 4 ** sum(levels)]
    rows = part_ids.ordered_points(corners, np.asarray(record["first"], dtype=np.intp))
    local = np.empty(len(tables["point"]["id"]), dtype=np.uint32)
    local[rows] = np.arange(len(rows))
    cage = Geometry.polygons(
        tables["point"]["position"][rows],
        local[corners],
        record["sizes"],
        point_ids=record["points"],
        face_ids=record["faces"],
    )
    for level in levels:
        view, _ = native.subd_evaluate(packing.from_geometry(cage), level, derivatives=False)
        cage = packing.to_geometry(view)
    return {**record, **part_ids.numbering(transfer.tables(cage))}


_EXTRACT_CHOICE = "give exactly one of faces, region, pieces, part, seam+keep_point, or plane"


def _check_extract_flags(  # noqa: PLR0913
    *,
    part: Any,
    faces: Any,
    region: Any,
    seam: Any,
    keep_point: Any,
    pieces: Any,
    split_seams: bool,
    plane: Any,
    cut_line: Any,
) -> None:
    if (seam is not None) != (keep_point is not None):
        message = "seam and keep_point must be given together"
        raise ValueError(message)
    if split_seams and pieces is None:
        message = "split_seams applies only to pieces"
        raise ValueError(message)
    if cut_line is not None and plane is None:
        message = "cut_line applies only to plane"
        raise ValueError(message)
    if sum(item is not None for item in (faces, region, seam, pieces, part, plane)) > 1:
        raise ValueError(_EXTRACT_CHOICE)


@register(id="extract_faces", point_sources=_extract_sources)
def extract_faces(  # noqa: PLR0913
    geometry: Geometry,
    *,
    part: str | None = None,
    faces: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None,
    region: str | None = None,
    seam: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None,
    keep_point: int | str | selection.Selector | None = None,
    pieces: NonNegativeInt | Sequence[int] | None = None,
    split_seams: bool = False,
    plane: CutPlane | None = None,
    cut_line: str | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Take a part off or cut a mesh in two with a plane: chosen faces, loose pieces, a seam side, or a welded part.

    Give `plane` as `{"origin": [x, y, z], "normal": [nx, ny, nz]}` to slice any polygon mesh (triangles, quads, or
    convex/concave n-gons) and keep the half-space `(p - origin) · normal >= 0`. Faces crossing the plane are split
    cleanly without triangulating uncut polygons, and every attribute in the attribute table (UVs, skin weights,
    morphs, normals, tangents, materials, face regions, creases, named lines, and surviving landmarks) is carried onto
    the kept half. Give `cut_line` to name the cut rim edges in `edge["region/<cut_line>"]`.

    Give `part` the name of an input to a tagged weld by `combine` to get its original point order and
    point and face IDs at the current positions, including the welded ring. Keep the face order and connectivity
    of the weld. Regions brought by the other parts are left out, so a host taken this way accepts new parts under
    the old names. On a `subd_evaluate` result the IDs match the part subdivided by itself. The report gives
    `source_point_ids` and `source_face_ids` in output order to locate them on the assembled mesh.
    Use `faces` to keep the assembled IDs.

    Give `pieces` one or more numbers from `mesh.pieces` with the same `split_seams`. Grouping leaves the original
    point rows and their attributes separate. Use `mesh.weld` on the result to merge equal positions.

    `faces` accepts stable face IDs, face region names, or a face `Selector`. `seam` accepts ordered point IDs,
    named line(s), or an edge `Selector`, paired with `keep_point` (a point ID, landmark/line/face-region name,
    or point `Selector`). The seam must divide the mesh. Give a closed loop or an open line with both ends on
    the open rim. Named lines and selectors use their own edges. A list of three or more IDs closes if its last
    and first points share an interior edge. Give each ID once and choose a `keep_point` off the seam.

    Compacts surviving points, remaps `corner["point"]` and surviving `edge` rows, and
    preserves all remaining point, corner, face, edge and whole attributes (filtering `whole["landmarks"]` to
    surviving faces).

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
    >>> half, cut_report = extract_faces(g, plane={"origin": [0.5, 0, 0], "normal": [1, 0, 0]}, cut_line="slice")
    >>> cut_report["split_faces"], cut_report["cut_edges"], int(half.edge["region/slice"].sum())
    (1, 1, 1)
    """
    _require_face_mesh(geometry, "extract_faces", allow_empty=False)
    _check_extract_flags(
        part=part,
        faces=faces,
        region=region,
        seam=seam,
        keep_point=keep_point,
        pieces=pieces,
        split_seams=split_seams,
        plane=plane,
        cut_line=cut_line,
    )
    if plane is not None:
        return _extract_by_plane(geometry, plane, cut_line)
    if faces is not None:
        wanted = packing.parse_uint64_ids(selection.face_ids(geometry, faces), name="faces", allow_empty=False)
        keep_face = mesh_extract.extract_mask_by_faces(np.asarray(geometry.face["id"], dtype=np.uint64), wanted)
    elif (name := part if part is not None else region) is not None:
        keep_face = selection.region_face_mask(geometry, name)
        if not keep_face.any():
            message = f"region {name!r} selects no faces"
            raise ValueError(message)
    elif pieces is not None:
        keep_face = _piece_mask(geometry, pieces, split_seams=split_seams)
    elif seam is not None and keep_point is not None:
        keep_face = _parse_seam_mask(geometry, seam, keep_point)
    else:
        raise ValueError(_EXTRACT_CHOICE)
    out_tables, report = mesh_extract.compact_extracted(transfer.tables(geometry), keep_face)
    if part is not None:
        part_ids.restore(out_tables, _part_numbering(out_tables, part), report)
    return Geometry(**out_tables), report


def _collect_covers(
    cover: Geometry | Sequence[Geometry] | None,
    more_covers: Mapping[str, Geometry],
) -> list[Geometry]:
    collected: list[Geometry] = []
    if isinstance(cover, Geometry):
        collected.append(cover)
    elif isinstance(cover, Sequence) and not isinstance(cover, str | bytes | bytearray):
        collected.extend(require_geometry(item, f"cover[{idx}]") for idx, item in enumerate(cover))
    elif cover is not None:
        message = f"cover must be a Geometry or sequence of Geometry; got {type(cover).__name__}"
        raise TypeError(message)
    collected.extend(require_geometry(more_covers[name], f"cover {name!r}") for name in sorted(more_covers))
    if not collected:
        message = "cull_faces requires at least one cover geometry"
        raise ValueError(message)
    return collected


def _cover_region_list(cover_region: str | Sequence[str] | None) -> list[str] | None:
    if cover_region is None:
        return None
    if isinstance(cover_region, bytes | bytearray):
        message = f"cover_region must be a str or sequence of str, got {type(cover_region).__name__}"
        raise TypeError(message)
    raw = [cover_region] if isinstance(cover_region, str) else list(cover_region)
    if not raw:
        message = "cover_region must be a non-empty region name or sequence of region names"
        raise ValueError(message)
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            message = f"cover_region[{idx}] must be a str, got {type(item).__name__}"
            raise TypeError(message)
    return list(dict.fromkeys(raw))


def _cover_surface_for(
    g: Geometry,
    regions: Sequence[str] | None,
    matched: set[str],
) -> mesh_cull.CoverSurface | None:
    if "size" not in g.face or len(g.face["size"]) == 0:
        return None
    tris = np.asarray(packing.triangles(g), dtype=np.uint32)
    if len(tris) == 0:
        return None
    if regions is None:
        selected = np.arange(len(tris), dtype=np.uint32)
    else:
        mask = np.zeros(len(g.face["size"]), dtype=bool)
        for item in regions:
            try:
                mask |= selection.region_face_mask(g, item, strip_prefix=True)
            except ValueError:
                continue
            matched.add(item)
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
    regions = _cover_region_list(cover_region)
    matched: set[str] = set()
    surfaces = [cov for g in covers if (cov := _cover_surface_for(g, regions, matched)) is not None]
    if regions is not None:
        available_faces = sorted({name for g in covers for name in selection.region_names(g.face)})
        for item in regions:
            if item not in matched:
                if len(covers) == 1:
                    selection.region_face_mask(covers[0], item, strip_prefix=True)
                hint = selection.did_you_mean(item, available_faces)
                message = f"cover_region: no face region {item!r} on cover{hint}; available: {available_faces}"
                raise ValueError(message)
        if not surfaces:
            message = f"cover_region {cover_region!r} matched 0 cover faces; available regions: {available_faces}"
            raise ValueError(message)
    return surfaces


def _protect_named_mask(geometry: Geometry, name: str) -> NDArray[np.bool_]:
    mask = np.zeros(len(geometry.face["size"]), dtype=bool)
    found = False
    try:
        mask |= selection.region_face_mask(geometry, name, strip_prefix=True)
        found = True
    except ValueError:
        pass
    try:
        pairs = selection.edge_ids(geometry, name, label="protect")
    except ValueError as err:
        if "has no selected edges" in str(err):
            found = True
    else:
        rows, _ = selection.lookup_ids(
            geometry.point["id"], np.asarray(pairs, dtype=np.uint64).ravel(), name="protect", label="point"
        )
        mask |= mesh_cull.faces_touching_points(
            np.asarray(geometry.point["position"], dtype=np.float32),
            np.asarray(geometry.corner["point"], dtype=np.intp),
            np.asarray(geometry.face["size"], dtype=np.intp),
            rows,
        )
        found = True
    if not found:
        face_known = selection.region_names(geometry.face)
        edge_known = selection.region_names(geometry.edge)
        hint = selection.did_you_mean(name, [*face_known, *edge_known])
        message = (
            f"protect: no face region or line {name!r} in geometry{hint}; "
            f"face regions: {face_known}, lines: {edge_known}"
        )
        raise ValueError(message)
    return mask


def _protect_selector_mask(geometry: Geometry, protect: Mapping[str, Any]) -> NDArray[np.bool_]:
    n_faces = len(geometry.face["size"])
    mask = np.zeros(n_faces, dtype=bool)

    def resolve(item: Any) -> set[int]:
        if isinstance(item, str):
            return set(np.flatnonzero(_protect_named_mask(geometry, item)).tolist())
        rows, _ = selection.lookup_ids(
            geometry.face["id"], item, name="protect", label="face", allow_empty=False, allow_scalar=True
        )
        return set(rows.tolist())

    selected = selection.select(protect, set(range(n_faces)), resolve, "protect")
    if selected:
        mask[list(selected)] = True
    return mask


def _resolve_protect_mask(
    geometry: Geometry,
    protect: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None,
) -> NDArray[np.bool_]:
    mask = np.zeros(len(geometry.face["size"]), dtype=bool)
    if protect is None:
        return mask
    if isinstance(protect, str):
        return _protect_named_mask(geometry, protect)
    if isinstance(protect, Mapping):
        return _protect_selector_mask(geometry, protect)
    if isinstance(protect, np.ndarray):
        rows, _ = selection.lookup_ids(geometry.face["id"], protect, name="protect", label="face", allow_empty=True)
        mask[rows] = True
        return mask
    if isinstance(protect, bytes | bytearray) or not isinstance(protect, Sequence):
        message = (
            "protect must be a region/line name, face ID sequence, mixed sequence of names and face IDs, or selector; "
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


@register(id="cull_faces", parallel=True, point_sources=points_from("geometry"))
def cull_faces(  # noqa: PLR0913
    geometry: Geometry,
    cover: Geometry | Sequence[Geometry] | None = None,
    *,
    mode: Literal["visibility", "rays", "inside"] = "visibility",
    clearance_m: Finite = 0.0,
    max_distance_m: NonNegative | None = None,
    cone_deg: Annotated[float, Range(ge=0, lt=90)] | None = None,
    coverage: Annotated[float, Range(gt=0, le=1)] = 1.0,
    two_sided: bool = False,
    cover_region: str | Sequence[str] | None = None,
    protect: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None,
    margin_rings: NonNegativeInt = 0,
    tag_only: str | None = None,
    **more_covers: Geometry,
) -> tuple[Geometry, dict[str, Any]]:
    """Delete the faces that nobody sees, such as skin hidden under clothes.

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
    - `protect`: face region names, named lines (`edge["region/*"]`, matched across unwelded UV seams), stable
      face IDs, or a `Selector` expression (`union`/`intersect`/`exclude`) on `geometry` that must never be culled.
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
    require_geometry(geometry, "geometry")
    if "size" not in geometry.face or len(geometry.face["size"]) == 0:
        message = "cull_faces needs a geometry with faces"
        raise ValueError(message)

    tag_name = None if tag_only is None else selection.check_name(tag_only, "region")
    options = mesh_cull.parse_cull_options(
        mesh_cull.RawCullParams(
            mode=mode,
            clearance_m=clearance_m,
            max_distance_m=max_distance_m,
            cone_deg=cone_deg,
            coverage=coverage,
            two_sided=two_sided,
            margin_rings=margin_rings,
            tag_name=tag_name,
        )
    )
    cover_surfaces = _build_cover_surfaces(_collect_covers(cover, more_covers), cover_region)
    protected = _resolve_protect_mask(geometry, protect)
    tris, tri_faces = _triangles_and_faces(geometry)
    surface = mesh_cull.SurfaceData(
        positions=np.asarray(geometry.point["position"], dtype=np.float32),
        triangles=np.asarray(tris, dtype=np.uint32),
        triangle_faces=np.asarray(tri_faces, dtype=np.intp),
        corner_points=np.asarray(geometry.corner["point"], dtype=np.intp),
        face_sizes=np.asarray(geometry.face["size"], dtype=np.intp),
    )
    out_tables, removed_mask, report = mesh_cull.cull_tables(
        transfer.tables(geometry), surface, cover_surfaces, protected, options
    )
    if tag_name is not None:
        return geometry.replace(face={f"region/{tag_name}": removed_mask}), report
    return (geometry if out_tables is None else Geometry(**out_tables)), report


def _line_pairs(
    geometry: Geometry, line: str | Sequence[int | str] | selection.Selector | selection.Row, *, closed: bool
) -> NDArray[np.intp]:
    if "id" not in geometry.point:
        message = "tag_region(..., line=...) requires point['id'] on the geometry"
        raise ValueError(message)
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
    given = selection.point_ids(geometry, points, label="points", allow_face_regions=isinstance(points, Mapping))
    wanted = packing.parse_uint64_ids(given, name="points", allow_empty=True)
    return mesh_extract.tag_mask_by_points(transfer.tables(geometry), wanted, all_points=all_points)


def _inside(
    geometry: Geometry, border: str | Sequence[str] | selection.Selector, seeds: NDArray[np.bool_] | None
) -> NDArray[np.bool_]:
    pairs = selection.edge_ids(geometry, border, label="border")
    if isinstance(pairs, (str, bytes, bytearray, Mapping)) or not isinstance(pairs, Sequence | np.ndarray):
        message = f"border must be line names, pairs of point IDs, or an edge Selector, got {type(pairs).__name__}"
        raise TypeError(message)
    if len(pairs) == 0:
        message = "border: selector matched no edges" if isinstance(border, Mapping) else "border must not be empty"
        raise ValueError(message)
    flat: list[int] = []
    for pair in pairs:
        ids = packing.parse_uint64_ids(pair, name="border", allow_empty=False)
        if len(ids) != 2:  # noqa: PLR2004
            message = f"border entries must be pairs of point IDs, got length {len(ids)}"
            raise ValueError(message)
        flat.extend((int(ids[0]), int(ids[1])))
    rows, _ = selection.lookup_ids(geometry.point["id"], flat, name="border", label="point", allow_empty=False)
    tables = transfer.tables(geometry)
    return mesh_extract.mask_inside_border(tables, mesh_extract.face_links(tables), rows.reshape(-1, 2), seeds)


@query(id="find_lines")
def find_lines(
    geometry: Geometry,
    *,
    near: str | Sequence[float] | selection.Row | selection.Selector | None = None,
    closed: bool | None = None,
    names: str | Sequence[str] = "*",
    limit: PositiveInt = 20,
) -> list[dict[str, Any]]:
    """List the named lines of a mesh, such as those at an elbow: where each is, and whether it goes all the way round.

    A body has hundreds of them. `near` is a place, `[x, y, z]`, or the name of a line, a landmark or a face region,
    and the lines come nearest first. `closed=True` leaves those that go all the way round a limb, as
    `skin.bind_lines` and an anchor of `rig.append_chains` want them. `names` takes patterns, such as `"*.L"`.

    Each has its `name`, whether it is `closed`, its `middle` and how wide it is, `width_m`, and with `near` how far
    from there it or its middle is, `distance_m`. To see them, draw them by name:

        found = [line["name"] for line in find_lines(cage, near="elbow.L", closed=True, limit=6)]
        kata.render({"body": cage}, look={"names": [f"body:{name}" for name in found]})

    See also: `topology.trace_loop`, for the points of a line in order, and `tag_region`, to name one.

    >>> from kata.algorithms.mesh import tag_region
    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 4)
    >>> g, _ = tag_region(g, "low", line=[0, 1])
    >>> g, _ = tag_region(g, "rim", line=[0, 1, 2, 3], closed=True)
    >>> [(line["name"], line["closed"], line["distance_m"]) for line in find_lines(g, near=[1, 1, 0])]
    [('rim', True, 0.0), ('low', False, 1.0)]
    """
    places = geometry.point["position"].astype(np.float64)
    target = None if near is None else selection.place_of(geometry, near, label="near")
    wanted = [names] if isinstance(names, str) else list(names)
    found = []
    for name in selection.region_names(geometry.edge):
        edges = geometry.edge["point"][geometry.edge[f"{selection.REGION_PREFIX}{name}"]]
        if not len(edges) or not any(fnmatch.fnmatchcase(name, pattern) for pattern in wanted):
            continue
        rows, uses = np.unique(edges, return_counts=True)
        # Each point of a closed line has two of its edges.
        round_it = bool((uses == 2).all())  # noqa: PLR2004
        if closed is not None and round_it != closed:
            continue
        line = places[rows]
        middle = line.mean(axis=0)
        about = {"name": name, "closed": round_it, "middle": middle.round(4).tolist()}
        about["width_m"] = round(2 * float(np.linalg.norm(line - middle, axis=1).mean()), 4)
        if target is not None:
            about["distance_m"] = round(float(np.linalg.norm(np.vstack([line, middle]) - target, axis=1).min()), 4)
        found.append(about)
    if target is not None:
        found.sort(key=lambda line: (line["distance_m"], line["name"]))
    return found[:limit]


@register(id="tag_region")
def tag_region(  # noqa: PLR0913
    geometry: Geometry,
    name: str,
    *,
    line: str | Sequence[int | str] | selection.Selector | selection.Row | None = None,
    closed: bool = False,
    border: str | Sequence[str] | selection.Selector | None = None,
    faces: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None,
    points: str | Sequence[int | str] | NDArray[np.uint64] | selection.Selector | None = None,
    all_points: bool = False,
    replace: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Name a group of faces or a line of edges (a region, like a vertex group), for later steps to take by name.

    What others call a vertex group, a selection set or an edge set.

    - `line`: stable point IDs in order, such as `point_ids` from `topology.trace_loop`, one from `mesh.boundary_loops`,
      named line(s), a row beside one such as `{"beside": "elbow", "rows": 2, "toward": "wrist"}`, or an edge
      `Selector`, each joined to the next by an edge, and the last to the first when `closed`. Works on both polygon
      meshes and faceless curves carrying `point["id"]` and `edge["point"]`.
      It is written to `edge["region/<name>"]`.
    - `border`: lines, by name or edge `Selector`, that together close off some faces, such as the rims of an ear or of
      a panel. The faces on the smaller side are written to `face["region/<name>"]`, or those on the side of `points`
      or `faces`.
    - `faces`, or the faces that touch `points` (with `all_points`, that have only such points), each accepting IDs,
      names, or a `Selector`, written there too.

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
    ([True, False], {'region': 'left', 'faces': 1, 'warnings': []})
    >>> named, report = tag_region(g, "fold", line=[1, 2])
    >>> report
    {'region': 'fold', 'edges': 1, 'warnings': []}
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
    _require_face_mesh(geometry, "tag_region", allow_empty=True)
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
    """Leave a part out of exported files, such as a helper mesh (`False`), or mark it as finished (`True`).

    Without this, export leaves a part out only when the file would miss nothing (see `kata.export_glb`), and warns of
    one that may be a step on the way. It holds for the slot it is applied to, not for a part made from it later. It
    writes `whole["deliver"]`. See also: `Character.made_into`, `kata.map_for_export`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    >>> set_deliver(g, deliver=False).whole["deliver"]
    False
    """
    return geometry.replace(whole={"deliver": bool(deliver)})


def _classify_landmarks(
    geometry: Geometry,
    points: Mapping[str, int | str | selection.Selector | Sequence[float]],
) -> tuple[dict[str, int], dict[str, NDArray[np.float64]], dict[str, dict[str, Any]]]:
    existing_marks = geometry.whole.get("landmarks", {})
    edge_regions = set(selection.region_names(geometry.edge))
    face_regions = set(selection.region_names(geometry.face))
    by_id: dict[str, int] = {}
    by_place: dict[str, NDArray[np.float64]] = {}
    anchors: dict[str, dict[str, Any]] = {}
    for name, at in points.items():
        if isinstance(at, (int, np.integer)) and not isinstance(at, (bool, np.bool_)):
            by_id[name] = int(packing.parse_uint64_ids(at, name=f"landmark {name!r}", allow_scalar=True)[0])
        elif (
            isinstance(at, str)
            and not at.startswith(selection.REGION_PREFIX)
            and at in existing_marks
            and at not in edge_regions
            and at not in face_regions
        ):
            copied = packing.anchor_rows(geometry, [existing_marks[at]])[0]
            anchors[name] = {"face": copied["face"], "barycentric": list(copied["barycentric"])}
        elif isinstance(at, str | Mapping):
            by_id[name] = selection.single_point_id(geometry, at, label=f"landmark {name!r}", allow_face_regions=True)
        else:
            by_place[name] = _landmark_place(name, at)
    return by_id, by_place, anchors


@register(id="set_landmarks")
def set_landmarks(
    geometry: Geometry, *, points: Mapping[str, int | str | selection.Selector | Sequence[float]]
) -> tuple[Geometry, dict[str, Any]]:
    """Name places on a mesh, such as the chin or the tip of the nose, by point ID, name or nearest position.

    Adds to `whole["landmarks"]` and replaces those of the same name. An unambiguous existing landmark name copies
    its exact face anchor (including face-interior landmarks); any other name or `Selector` expression must resolve to
    a single point. `distance_m` in the report is how far each XYZ was from the surface; one farther off than the face
    it landed on is wide is warned of. `kata.spec("standard")` lists the standard names; `face.eye_rig` reads
    `eye.L.inner`, `eye.L.outer`, `eye.R.inner` and `eye.R.outer`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], point_ids=[70, 80, 90])
    >>> named, report = set_landmarks(g, points={"tip": 80, "middle": [0.25, 0.25, 0.125]})
    >>> [named.whole["landmarks"][name]["barycentric"] for name in ("tip", "middle")], report["distance_m"]
    ([(0.0, 1.0, 0.0), (0.5, 0.25, 0.25)], {'middle': 0.125})
    """
    _require_face_mesh(geometry, "set_landmarks", allow_empty=False)
    triangles = packing.triangles(geometry)
    ids = {int(point): row for row, point in enumerate(geometry.point["id"])}
    by_id, by_place, anchors = _classify_landmarks(geometry, points)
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
    axis: Literal["x", "y", "z"] = "x",
    center: Finite = 0.0,
    tolerance_m: Positive = 1e-4,
) -> dict[str, Any]:
    """Find the twin of each point on the other side of a mesh, and check whether the mesh is symmetric.

    Compute deterministic bilateral mirror pairing by stable `uint64` point ID across `coord[axis] == center`.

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
        if packing.has_faces(geometry)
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


_BoundarySample = tuple[float, float, tuple[int, ...]]
_Track = str | Sequence[int | str] | Sequence[Sequence[int]] | selection.Selector
_MIN_TRACK_SAMPLES = 2


def _unit_direction(vector: Sequence[float], label: str) -> NDArray[np.float64]:
    xyz = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(xyz))
    if xyz.shape != (_XYZ,) or not np.isfinite(norm) or norm == 0:
        msg = f"{label} needs a finite nonzero XYZ direction"
        raise ValueError(msg)
    return xyz / norm


def _clip_boundary_edge(
    a: NDArray[np.float64], b: NDArray[np.float64], ids: tuple[int, int], band: tuple[float, float] | None
) -> tuple[_BoundarySample, _BoundarySample] | None:
    near, far = 0.0, 1.0
    if band is not None:
        along = float(b[0] - a[0])
        if along == 0:
            if not band[0] <= a[0] <= band[1]:
                return None
        else:
            lo, hi = sorted((limit - float(a[0])) / along for limit in band)
            near, far = max(near, lo), min(far, hi)
            if near > far:
                return None

    def sample(t: float) -> _BoundarySample:
        if t == 0:
            return float(a[0]), float(a[1]), (ids[0],)
        if t == 1:
            return float(b[0]), float(b[1]), (ids[1],)
        xyz = a + t * (b - a)
        return float(xyz[0]), float(xyz[1]), ids

    return sample(near), sample(far)


def _boundary_chains(
    loop: list[int], projected: NDArray[np.float64], ids: NDArray[Any], band: tuple[float, float] | None
) -> list[list[_BoundarySample]]:
    chains: list[list[_BoundarySample]] = []
    chain: list[_BoundarySample] = []
    for a, b in zip(loop, [*loop[1:], loop[0]], strict=True):
        edge = _clip_boundary_edge(projected[a], projected[b], (int(ids[a]), int(ids[b])), band)
        if edge is None:
            continue
        start, end = edge
        if not chain or chain[-1] != start:
            chain = [start]
            chains.append(chain)
        if end != start:
            chain.append(end)
    if len(chains) > 1 and chains[-1][-1] == chains[0][0]:
        chains[0] = chains.pop()[:-1] + chains[0]
    return chains


def _monotone_runs(chain: list[_BoundarySample]) -> list[list[_BoundarySample]]:
    closed = chain[0] == chain[-1]
    directions = np.sign(np.diff([sample[1] for sample in chain]))
    nonzero = np.flatnonzero(directions).tolist()
    if closed and nonzero:
        # Start after a reversal so the source loop's first point cannot split an otherwise continuous run.
        for a, b in zip([nonzero[-1], *nonzero[:-1]], nonzero, strict=True):
            if directions[a] != directions[b]:
                chain = chain[b:-1] + chain[: b + 1]
                directions = np.sign(np.diff([sample[1] for sample in chain]))
                nonzero = np.flatnonzero(directions).tolist()
                break
    breaks = {0, len(chain) - 1}
    for a, b in itertools.pairwise(nonzero):
        if directions[a] != directions[b]:
            breaks.update((a + 1, b))
    if closed and nonzero and directions[nonzero[-1]] != directions[nonzero[0]]:
        breaks.add(nonzero[-1] + 1)
    if len(breaks) == 1:
        return [chain]
    return [chain[a : b + 1] for a, b in itertools.pairwise(sorted(breaks))]


def _plateaus(run: list[_BoundarySample], eps: float) -> list[list[_BoundarySample]]:
    groups: list[list[_BoundarySample]] = []
    low, high = float("inf"), float("-inf")
    for sample in run:
        along = sample[0]
        if max(high, along) - min(low, along) > eps or not groups:
            groups.append([])
            low = high = along
        groups[-1].append(sample)
        low, high = min(low, along), max(high, along)
    return groups


def _run_extrema(
    run: list[_BoundarySample], eps: float, band: tuple[float, float] | None
) -> dict[str, list[dict[str, Any]]]:
    groups = _plateaus(run, eps)
    found: dict[str, list[dict[str, Any]]] = {"tips": [], "notches": []}
    for before, level, after in zip(groups[:-2], groups[1:-1], groups[2:], strict=True):
        along = [sample[0] for sample in level]
        low, high = min(along), max(along)
        if band is not None and any(len(s[2]) > 1 for s in level):
            continue
        neighbors = [before[-1][0], after[0][0]]
        if low > max(neighbors):
            kind = "tips"
        elif high < min(neighbors):
            kind = "notches"
        else:
            continue
        across = sorted((level[0][1], level[-1][1]))
        ids = list(dict.fromkeys(i for sample in level for i in sample[2]))
        found[kind].append(
            {"point_ids": ids, "along": (low + high) / 2, "across": sum(across) / 2, "across_interval": across}
        )
    return found


def _boundary_distribution(values: list[dict[str, Any]], pitches: list[float]) -> dict[str, Any]:
    if not values:
        return {"along_range": None, "spread": None, "pitches": [], "median_along": None}
    along = [entry["along"] for entry in values]
    low, high = min(along), max(along)
    median = float(np.median(along))
    for entry, value in zip(values, along, strict=True):
        entry["median_deviation"] = value - median
    return {
        "along_range": [low, high],
        "spread": high - low,
        "pitches": pitches,
        "median_along": median,
    }


def _boundary_rhythm(
    geometry: Geometry, axes: tuple[Sequence[float], Sequence[float]], band: tuple[float, float] | None, eps: float
) -> dict[str, Any]:
    along, across = (_unit_direction(axis, f"axes[{i}]") for i, axis in enumerate(axes))
    if not np.isclose(along @ across, 0, atol=1e-8):
        msg = "along and across axes must be orthogonal"
        raise ValueError(msg)
    if band is not None and (not np.isfinite(band).all() or band[0] > band[1]):
        msg = "band needs an ordered finite along interval"
        raise ValueError(msg)
    limits = None if band is None else (float(band[0]), float(band[1]))
    eps = float(eps)
    projected = geometry.point["position"] @ np.stack([along, across], axis=1)
    polygons = mesh_topology.polygon_faces(geometry.corner, geometry.face)
    loops = mesh_topology.polygon_boundary_loops(polygons)
    runs = []
    extrema: dict[str, list[dict[str, Any]]] = {"tips": [], "notches": []}
    pitches: dict[str, list[float]] = {"tips": [], "notches": []}
    for loop_no, loop in enumerate(loops):
        for chain in _boundary_chains(loop, projected, geometry.point["id"], limits):
            for segment in _monotone_runs(chain):
                run = segment if segment[0][1] <= segment[-1][1] else segment[::-1]
                found = _run_extrema(run, eps, limits)
                runs.append(
                    {
                        "boundary": loop_no,
                        "samples": [{"along": a, "across": b, "point_ids": list(ids)} for a, b, ids in run],
                        **found,
                    }
                )
                for kind, entries in found.items():
                    extrema[kind].extend(entries)
                    pitches[kind].extend(np.diff([entry["across"] for entry in entries]).tolist())
    for values in extrema.values():
        values.sort(key=lambda entry: entry["across"])
    return {
        "units": "m",
        "axes": [along.tolist(), across.tolist()],
        "band": None if limits is None else list(limits),
        "flat_eps": eps,
        "runs": runs,
        **{
            kind: _boundary_distribution(values, pitches[kind]) | {"extrema": values}
            for kind, values in extrema.items()
        },
    }


def _arc(points: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))


def _patch_profiles(
    xyz: NDArray[np.float64], *, forward: bool
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    centers = (xyz[:, 0] + xyz[:, -1]) / 2
    tangent = np.gradient(centers, axis=0)
    normal = np.cross(xyz[:, -1] - xyz[:, 0], tangent)
    if not forward:
        normal = -normal
    norm = np.linalg.norm(normal, axis=1)
    bow = np.full(len(xyz), np.nan)
    width = np.empty(len(xyz))
    for i, row in enumerate(xyz):
        arc = _arc(row)
        width[i] = arc[-1]
        if norm[i] > 0:
            midpoint = np.array([np.interp(width[i] / 2, arc, axis) for axis in row.T])
            bow[i] = (midpoint - centers[i]) @ normal[i] / norm[i]
    return centers, {"width": width, "bow": bow}


def _is_edge_line(geometry: Geometry, name: str) -> bool:
    try:
        selection.region_edge_chain(geometry, name, label="tracks")
    except ValueError:
        return False
    return True


def _track_source(
    geometry: Geometry, source: _Track
) -> tuple[NDArray[np.uint64], NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    point_ids = geometry.point["id"]
    xyz = geometry.point["position"].astype(np.float64)
    path_ids: Sequence[int]
    if isinstance(source, Mapping):
        chain, _ = selection.chain_ids(geometry, source, label="tracks")
        path_ids = chain
    elif isinstance(source, str):
        bare = selection.region_name(source, label="tracks")
        tag = f"{selection.REGION_PREFIX}{bare}"
        has_grid = tag in geometry.face and f"{tag}/root" in geometry.edge
        has_edge = tag in geometry.edge
        if has_grid and has_edge and _is_edge_line(geometry, bare):
            msg = (
                f"tracks: {source!r} matches both a quad-grid patch and an edge line; "
                f"use {{'union': [{bare!r}]}} for the edge line"
            )
            raise ValueError(msg)
        if has_grid or not has_edge:
            patch = ordered_grid.resolve(point_ids, geometry.corner, geometry.face, geometry.edge, bare)
            centers, profiles = _patch_profiles(xyz[patch.points], forward=patch.forward)
            return point_ids[patch.points], centers, profiles
        chain, _ = selection.chain_ids(geometry, source, label="tracks")
        path_ids = chain
    elif len(source) and isinstance(source[0], str):
        chain, _ = selection.chain_ids(geometry, source, label="tracks")
        path_ids = chain
    elif (
        len(source) and isinstance(source[0], (Sequence, np.ndarray)) and not isinstance(source[0], (bytes, bytearray))
    ):
        patch = ordered_grid.resolve(
            point_ids,
            geometry.corner,
            geometry.face,
            geometry.edge,
            cast("Sequence[Sequence[int]]", source),
        )
        centers, profiles = _patch_profiles(xyz[patch.points], forward=patch.forward)
        return point_ids[patch.points], centers, profiles
    else:
        path_ids = cast("Sequence[int]", source)
    rows = ordered_grid.point_rows(point_ids, path_ids)
    if len(rows) < _MIN_TRACK_SAMPLES or len(np.unique(rows)) != len(rows):
        msg = "track needs at least two distinct, ordered point IDs"
        raise ValueError(msg)
    widths = geometry.point.get("curve_width")
    width = np.full(len(rows), np.nan) if widths is None else widths[rows].astype(np.float64)
    return point_ids[rows], xyz[rows], {"width": width, "bow": np.full(len(rows), np.nan)}


def _track_samples(
    geometry: Geometry, source: _Track, stations: NDArray[np.float64], support: Mapping[str, Any] | None
) -> tuple[NDArray[np.uint64], NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    ids, centers, profiles = _track_source(geometry, source)
    arc = _arc(centers)
    if not np.isfinite(arc).all() or np.any(np.diff(arc) <= 0):
        msg = "track centerline needs distinct finite consecutive positions"
        raise ValueError(msg)
    arc /= arc[-1]
    sampled = np.stack([np.interp(stations, arc, xyz) for xyz in centers.T], axis=1)
    profiles = {name: np.interp(stations, arc, values) for name, values in profiles.items()}
    steps = np.diff(sampled, axis=0)
    a, b = steps[:-1], steps[1:]
    turns = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))
    turns[(np.linalg.norm(a, axis=1) == 0) | (np.linalg.norm(b, axis=1) == 0)] = np.nan
    profiles["turn_deg"] = np.r_[np.nan, turns, np.nan]
    profiles["support_gap"] = (
        np.full(len(stations), np.nan)
        if support is None or not len(support["indices"])
        else native.closest_points(support, sampled, np.arange(len(support["indices"])))["distance"].astype(np.float64)
    )
    return ids, sampled, profiles


def _profile_rms(a: NDArray[np.float64], b: NDArray[np.float64]) -> dict[str, float | None]:
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return {"raw_rms": None, "scale": None, "normalized_rms": None}
    a, b = a[mask], b[mask]
    raw = float(np.sqrt(np.mean((a - b) ** 2)))
    scale = float(max(np.abs(a).max(), np.abs(b).max()))
    return {"raw_rms": raw, "scale": scale, "normalized_rms": raw / scale if scale else 0.0}


def _profile_record(values: NDArray[np.float64], stations: NDArray[np.float64]) -> dict[str, Any]:
    finite = np.isfinite(values)
    peak = float(values[finite].max()) if finite.any() else None
    return {
        "values": [float(value) if valid else None for value, valid in zip(values, finite, strict=True)],
        "peak": {"value": peak, "stations": stations[finite & (values == peak)].tolist()},
    }


def _track_rhythm(
    geometry: Geometry,
    tracks: Mapping[str, _Track],
    samples: int,
    support: Geometry | None,
    mirror_plane: tuple[Sequence[float], float] | None,
) -> dict[str, Any]:
    stations = np.linspace(0.0, 1.0, samples)
    surface = None if support is None or "size" not in support.face else packing.from_geometry(support)
    prepared = {name: _track_samples(geometry, source, stations, surface) for name, source in tracks.items()}
    normal = None
    offset = 0.0
    if mirror_plane is not None:
        normal, offset = _unit_direction(mirror_plane[0], "mirror_plane[0]"), float(mirror_plane[1])
        if not np.isfinite(offset):
            msg = "mirror plane offset must be finite"
            raise ValueError(msg)
    pairs = []
    for (left, (_, a, profiles_a)), (right, (_, b, profiles_b)) in itertools.combinations(prepared.items(), 2):
        pair: dict[str, Any] = {
            "tracks": [left, right],
            "profiles": {key: _profile_rms(values, profiles_b[key]) for key, values in profiles_a.items()},
        }
        if normal is not None:
            reflected = a - 2 * (a @ normal - offset)[:, None] * normal
            pair["mirror_rms_m"] = float(np.sqrt(np.mean(np.sum((reflected - b) ** 2, axis=1))))
        pairs.append(pair)
    return {
        "stations": stations.tolist(),
        "units": {"centers": "m", "width": "m", "bow": "m", "turn_deg": "deg", "support_gap": "m"},
        "tracks": {
            name: {
                "point_ids": ids.tolist(),
                "centers": centers.tolist(),
                "profiles": {key: _profile_record(values, stations) for key, values in profiles.items()},
            }
            for name, (ids, centers, profiles) in prepared.items()
        },
        "pairs": pairs,
        **({} if normal is None else {"mirror_plane": [normal.tolist(), offset]}),
    }


@query(id="repetition_report")
def repetition_report(  # noqa: PLR0913
    geometry: Geometry,
    *,
    axes: tuple[Sequence[float], Sequence[float]] | None = None,
    band: tuple[float, float] | None = None,
    flat_eps: NonNegative = 0.0,
    tracks: Mapping[str, _Track] | None = None,
    samples: Annotated[int, Range(ge=_MIN_TRACK_SAMPLES)] = 64,
    support: Geometry | None = None,
    mirror_plane: tuple[Sequence[float], float] | None = None,
) -> dict[str, Any]:
    """Measure whether repeated parts, such as pleats, locks or teeth, are even: spacing, width and turn of each.

    Measure boundary extrema and compare ordered tracks at common arc-length stations.

    Supply orthogonal `axes=(along, across)` for boundary runs, tips, notches, within-run pitches and median deviations.
    `band` clips in along metres and `flat_eps` groups along plateaus. Supply named `tracks` with root-to-end
    point ID paths, named edge lines, edge `Selector` expressions, or ordered quad patches (a grid of IDs or a
    region with its root edge line).
    Track profiles record width, signed bow, turn angle and unsigned gap to an optional support.
    Missing samples are null. Pairwise RMS is reported raw and relative to the pair's maximum absolute
    value on matching samples. A mirror plane gives RMS centerline distance after reflection about
    `normal · x = offset_m`.

    >>> from kata.core.value import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 3, 2]], 4)
    >>> result = repetition_report(g, tracks={"strip": [[0, 1], [2, 3]]}, samples=3)
    >>> result["tracks"]["tracks"]["strip"]["profiles"]["width"]["values"]
    [1.0, 1.0, 1.0]
    """
    result = {}
    if axes is not None:
        result["boundary"] = _boundary_rhythm(geometry, axes, band, flat_eps)
    if tracks is not None:
        result["tracks"] = _track_rhythm(geometry, tracks, samples, support, mirror_plane)
    return result
