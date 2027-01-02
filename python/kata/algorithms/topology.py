"""Edit a quad cage: edge loops, bevels, extrusions, patches, bridges, edge flow; check its quality."""

import functools
from collections.abc import Iterable, Mapping, Sequence
from itertools import batched
from typing import Annotated, Any, Literal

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
    UInt64,
    UnitInterval,
    Vec3,
)
from kata.core.value import Geometry, checked_int_array
from kata.geometry import inspection, transfer
from kata.kernels import native
from kata.kernels import normals as normals_kernel
from kata.kernels import symmetry as symmetry_kernel
from kata.kernels.mesh import mirror as mesh_mirror
from kata.kernels.mesh import patch_stitch as mesh_patch_stitch
from kata.kernels.mesh import queries as mesh_queries
from kata.kernels.mesh import seam_topology as mesh_seam_topology
from kata.kernels.mesh.patch_stitch_tables import PatchStitchOptions
from kata.kernels.native import topology as native_topology
from kata.kernels.topology import bridge as topo_bridge

type Edge = Annotated[tuple[int, int], "A pair of stable point IDs `(a, b)` for one cage edge."]
type Edges = Annotated[
    str | Sequence[Edge | str],
    'A named line in `edge["region/*"]`, or a sequence of `(a, b)` stable point-ID pairs and line names.',
]
type Chain = Annotated[
    str | Sequence[int | str],
    'A named line in `edge["region/*"]`, or an ordered sequence of stable point IDs, line names, or landmarks.',
]
type Faces = Annotated[
    str | Sequence[int | str],
    'A named face region in `face["region/*"]`, or a sequence of stable face IDs and face-region names.',
]
type Point = Annotated[
    int | str,
    'One stable point ID, or a landmark or region name (`whole["landmarks"]` or `edge["region/*"]`) naming one point.',
]
type Ring = Annotated[
    tuple[str, Mapping[str, Any]],
    'A `(name, curve)` pair for `roll_in`: the new `edge["region/<name>"]` line name and a closed curve '
    '`{"order": [...], "controls": {...}, "closed": True}`.',
]
_EDGE_ARITY = 2
_MIN_OPENING_POINTS = 3
_QUAD_SIZE = 4
_MAX_SUBDIVIDE_LEVELS = 3
# Point IDs that a warning lists.
_FEW = 4
# Least number of places on a ring tried for its start.
_RING_STARTS = 256
# Area of a ring over the square of its length below which it runs around nothing.
_NO_AREA = 1e-6
# What the way from ring to ring counts against the side they run around in space: it decides from a bend of 90 degrees.
_BEND_WEIGHT = 4.0
# Cosine between the way to the next ring and the axes of both below which that ring lies beside, not ahead.
_BESIDE = 0.48
# Cosine of two directions without a smallest rotation between them.
_OPPOSITE = -0.9999
_ANGLED_NORMAL_EDITS = frozenset({"bevel", "inset", "roll_in", "subdivide_region", "edge_slide"})
_SYMMETRY_TOL_M = 1e-4


def _arrays(cage: Geometry) -> dict[str, Any]:
    points = cage.corner["point"]
    groups = np.unique(cage.corner["uv"], axis=0, return_inverse=True)[1] if "uv" in cage.corner else points
    regions = {
        key.removeprefix("region/"): np.asarray(values, dtype=bool)
        for key, values in sorted(cage.face.items())
        if key.startswith("region/")
    }
    return {
        "positions": cage.point["position"],
        "point_ids": cage.point["id"],
        "corner_points": points,
        "corner_groups": groups,
        "face_sizes": cage.face["size"],
        "face_ids": cage.face["id"],
        "face_regions": regions,
    }


def _rows(cage: Geometry, given: str | Iterable[Any], level: str = "point") -> list[int]:
    ids = selection.face_ids(cage, given) if level == "face" else selection.point_ids(cage, given, label="point")
    lookup = packing.rows_by_id(getattr(cage, level)["id"])
    try:
        return [lookup[v][-1] for v in packing.parse_uint64_ids(ids, name=level).tolist()]
    except KeyError as error:
        msg = f"unknown {level} ID {error.args[0]}"
        raise ValueError(msg) from error


def _edge_rows(cage: Geometry, edge: str | Sequence[Point]) -> list[int]:
    """The two point rows of one edge."""
    if isinstance(edge, str):
        pairs = selection.edge_ids(cage, edge, label="edge")
        if len(pairs) != 1:
            msg = f"edge: the line {edge!r} has {len(pairs)} edges, and one is needed; give its two points: {pairs[0]}"
            raise ValueError(msg)
        edge = pairs[0]
    if len(edge) != _EDGE_ARITY:
        msg = f"edge must contain exactly {_EDGE_ARITY} point IDs, got {len(edge)}"
        raise ValueError(msg)
    return [_point_row(cage, point) for point in edge]


def _chain_rows(cage: Geometry, vertices: Chain, *, closed: bool) -> tuple[list[int], bool]:
    ids, closed = selection.chain_ids(cage, vertices, closed=closed)
    return _rows(cage, ids), closed


def _point_row(cage: Geometry, point: Point) -> int:
    rows = _rows(cage, [point])
    if len(rows) != 1:
        msg = f"point: {point!r} names {len(rows)} points, and one is needed"
        raise ValueError(msg)
    return rows[0]


def _stops(geometry: Geometry, key: str) -> tuple[set[int], set[int]]:
    """IDs of the points on the lines of an edge column, and of those where one stops."""
    if key not in geometry.edge:
        return set(), set()
    points, counts = np.unique(geometry.edge["point"][geometry.edge[key] > 0], return_counts=True)
    ids = geometry.point["id"]
    return set(ids[points].tolist()), set(ids[points[counts == 1]].tolist())


def _cut(before: Geometry, after: Geometry, key: str) -> set[int]:
    """IDs of points at which a line of an edge column now stops, or that it no longer reaches."""
    (was, ends), (now, stops) = _stops(before, key), _stops(after, key)
    kept = set(after.point["id"].tolist())
    # Where an edit takes the end of a line, the line stops at the point before it.
    short = (stops & was) - ends
    return ((ends & kept) - now) | (short if len(short) > len(ends - kept) else set())


def _tell_lines(before: Geometry, after: Geometry, report: dict[str, Any], meant: Sequence[int] = ()) -> None:
    """Warn of named lines and creases that an edit cut or left without an edge, but for one it was `meant` to take."""
    broken, gone = [], []
    for name in selection.region_names(before.edge):
        key = f"region/{name}"
        if not before.edge[key].any():
            continue
        if not after.edge[key].any():
            if not set(before.edge["point"][before.edge[key].astype(bool)].ravel().tolist()) <= set(meant):
                gone.append(name)
        elif _cut(before, after, key) or len(_stops(after, key)[1]) > len(_stops(before, key)[1]):
            broken.append(name)
    told = []
    if broken:
        told.append(f"broke or shortened these named lines: {', '.join(broken)}; name them again with mesh.tag_region")
    if gone:
        told.append(f"left no edge of these named lines: {', '.join(gone)}")
    if cut := sorted(_cut(before, after, "crease")):
        told.append(f"broke or shortened creases at points {cut[:_FEW]}; set them again with topology.crease")
    if told:
        report["warnings"] = [*report.get("warnings", ()), *(f"the edit {text}" for text in told)]


def _stencil_point_origins(cage: Geometry, stencil: Mapping[str, Any]) -> dict[str, list[int]]:
    """Compact map of output point ID -> input cage point IDs for newly minted or blended points."""
    in_ids = cage.point["id"].tolist()
    out_ids = stencil["point_ids"]
    csr = stencil["point_sources"]
    offsets = csr["offsets"]
    indices = csr["indices"]
    weights = csr["weights"]
    origins: dict[str, list[int]] = {}
    for row, out_id_raw in enumerate(out_ids):
        out_id = int(out_id_raw)
        start, end = int(offsets[row]), int(offsets[row + 1])
        seen: list[int] = []
        for idx in range(start, end):
            if weights[idx] != 0.0:
                src_id = int(in_ids[int(indices[idx])])
                if src_id not in seen:
                    seen.append(src_id)
        if seen and seen != [out_id]:
            origins[str(out_id)] = seen
    return origins


def _topology_sources(
    _arguments: Mapping[str, Any], report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    origins = report.get("point_origins") or {}
    found: set[int] = set()
    for pid in output_rows.values():
        if parents := origins.get(str(pid)):
            found.update(parents)
        else:
            found.add(pid)
    return {"cage": found}


def _no_point_sources(
    _arguments: Mapping[str, Any], _report: Mapping[str, Any], _output_rows: PointRows
) -> dict[str, set[int]]:
    return {}


def _non_creased_edge_corners(
    corner_pts: NDArray[np.intp], sizes: NDArray[np.int64], creased: set[tuple[int, int]]
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    edge_corners: dict[tuple[int, int], list[tuple[int, int]]] = {}
    offset = 0
    for sz in sizes.tolist():
        for k in range(sz):
            c0 = offset + k
            c1 = offset + (k + 1) % sz
            v0, v1 = int(corner_pts[c0]), int(corner_pts[c1])
            key = (v0, v1) if v0 < v1 else (v1, v0)
            if key not in creased:
                pair = (c0, c1) if v0 < v1 else (c1, c0)
                edge_corners.setdefault(key, []).append(pair)
        offset += sz
    return edge_corners


def _creased_corner_groups(
    result: Geometry, corner_pts: NDArray[np.intp], sizes: NDArray[np.int64]
) -> NDArray[np.intp]:
    """Group corners per vertex across non-creased shared edges so sharp creases keep split normals."""
    n_corners = len(corner_pts)
    if n_corners == 0 or "crease" not in result.edge or "point" not in result.edge:
        return corner_pts
    crease_vals = np.asarray(result.edge["crease"], dtype=np.float32)
    if not bool((crease_vals > 0.0).any()):
        return corner_pts
    edge_pts = np.asarray(result.edge["point"], dtype=np.int64)
    creased = {
        (int(min(a, b)), int(max(a, b)))
        for (a, b), val in zip(edge_pts.tolist(), crease_vals.tolist(), strict=True)
        if val > 0.0
    }
    parent = list(range(n_corners))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pairs in _non_creased_edge_corners(corner_pts, sizes, creased).values():
        if len(pairs) == _EDGE_ARITY:
            (a0, a1), (b0, b1) = pairs
            ra, rb = find(a0), find(b0)
            if ra != rb:
                parent[rb] = ra
            ra, rb = find(a1), find(b1)
            if ra != rb:
                parent[rb] = ra
    roots = [find(i) for i in range(n_corners)]
    _, groups = np.unique(roots, return_inverse=True)
    return np.asarray(groups, dtype=np.intp)


def _recompute_angled_normals(cage: Geometry, result: Geometry) -> Geometry:
    """Recompute polygon-aware normals when an angled cage edit changes face orientation."""
    want_corner = "normal" in cage.corner and "normal" in result.corner
    want_point = "normal" in cage.point and "normal" in result.point
    if not want_corner and not want_point:
        return result
    positions = np.asarray(result.point["position"], dtype=np.float64)
    corner_pts = np.asarray(result.corner["point"], dtype=np.intp)
    sizes = np.asarray(result.face["size"], dtype=np.int64)
    data = normals_kernel.polygon_corner_data(positions, corner_pts, sizes)
    corner_updates: dict[str, Any] = {}
    point_updates: dict[str, Any] = {}
    if want_corner:
        groups = _creased_corner_groups(result, corner_pts, sizes)
        n_groups = int(groups.max()) + 1 if len(groups) > 0 else 0
        unit, _ = normals_kernel.smooth_group_normals(data.weighted, groups, n_groups)
        corner_updates["normal"] = normals_kernel.finalize_corner_normals(unit[groups], data)
    if want_point:
        unit_v, valid_v = normals_kernel.smooth_group_normals(data.weighted, corner_pts, len(positions))
        point_n = unit_v.astype(np.float32)
        if not bool(valid_v.all()):
            point_n[~valid_v] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        point_updates["normal"] = point_n
    return result.replace(corner=corner_updates, point=point_updates)


def _edit(cage: Geometry, name: str, **params: Any) -> tuple[Geometry, dict[str, Any]]:
    stencil, report = native.topology_edit(_arrays(cage), name, params)
    result, report["dropped_attributes"] = transfer.apply(cage, stencil)
    if name in _ANGLED_NORMAL_EDITS:
        result = _recompute_angled_normals(cage, result)
    if origins := _stencil_point_origins(cage, stencil):
        report["point_origins"] = origins
    if name != "resample":
        _tell_lines(cage, result, report, params.get("vertices", ()))
    if report["after"]["pole_sites"] and any(key.startswith("region/") for key in result.face):
        report["after"] = native.cage_topology(_arrays(result))
    report["operation"] = name
    return result, report


def _audit_layer(geometry: Geometry, start: Geometry | None) -> dict[str, Any]:
    report = native.cage_topology(_arrays(geometry))
    pairs = inspection.intersections(geometry)
    report.update({key: hits.tolist() for key, hits in pairs.items()})
    if start is not None:
        diff = mesh_queries.diff_face_pairs(inspection.intersections(start), pairs)
        before = set(native.cage_topology(_arrays(start))["nonconvex_face_ids"])
        after = set(report["nonconvex_face_ids"])
        report["changes"] = {
            **diff,
            "nonconvex_face_ids": {
                "introduced": sorted(after - before),
                "inherited": sorted(after & before),
                "resolved": sorted(before - after),
            },
        }
    return report


def _view_level(cage: Geometry, view: Geometry) -> int:
    # The first refinement makes one quad per corner. Subsequent ones split each quad in four.
    level, count = 1, len(cage.corner["point"])
    sizes = view.face["size"]
    while 0 < count < len(sizes):
        count *= _QUAD_SIZE
        level += 1
    if not count or count != len(sizes) or not np.all(sizes == _QUAD_SIZE):
        message = "surface must have the quads from subd_evaluate on this cage"
        raise ValueError(message)
    expected = inspection.limit(cage, level, regions=False)
    if not (
        np.array_equal(view.point["position"], expected.point["position"])
        and np.array_equal(view.corner["point"], expected.corner["point"])
        and np.array_equal(view.point["id"], expected.point["id"])
        and np.array_equal(view.face["id"], expected.face["id"])
    ):
        message = "surface does not match this cage. Run subd_evaluate again or give level instead"
        raise ValueError(message)
    return level


def _cage_face_ids(cage: Geometry, view: Geometry, report: Mapping[str, Any]) -> dict[int, int]:
    faces = set(report["nonconvex_face_ids"])
    for kind in ("crossing", "touching"):
        for pair in report[kind]:
            faces.update(pair)
    if not faces:
        return {}
    ids = view.face["id"]
    hit = np.isin(ids, np.asarray(list(faces), dtype=np.uint64))
    per_corner = len(ids) // len(cage.corner["point"])
    parents = np.repeat(cage.face["id"], cage.face["size"] * per_corner)
    return dict(zip(ids[hit].tolist(), parents[hit].tolist(), strict=True))


@query(id="cage_topology")
def cage_topology(
    cage: Geometry, surface: Geometry | None = None, *, level: PositiveInt | None = None, start: Geometry | None = None
) -> dict[str, Any]:
    """Check a mesh: count triangles, quads and poles, find inside-out, bad or folded faces and self-intersections.

    Report cage topology and quad quality. Give a level to check both cage and limit surface for intersections.

    Reports boundary loops, interior valences, irregular poles (with touching `regions` when `face["region/*"]`
    columns exist), explicit triangle/quad/ngon counts, quad aspect/skew stats, and `valid` with
    `non_manifold_edges` and `flipped_faces`. The cage alone can be checked even when its topology is invalid.

    `nonconvex_face_ids` lists each quad with a concave or flat corner in face order. At such a corner the turn
    has a nonpositive dot product with the sum of the four corner normals. `nonconvex_sites` gives each `face_id`,
    the mean of its four positions in metres (`at_m`) and the `point_ids` of the offending corners. This is
    independent of winding and does not change `valid`. Pass the face IDs to `mesh.locate` for a view.

    Give `level` to sample the limit, or pass the `surface` already returned by `subd_evaluate` on this cage
    in its original order. The inferred level is sampled again to check positions, connectivity and IDs.

    The cage report then also lists `crossing` and `touching` pairs of face IDs as in
    `mesh.intersecting_faces`. The same checks on the subdivided geometry are under `surface`, where
    `cage_face_ids` maps each affected surface face ID to its parent on the cage. Contact alone can be intentional,
    as at closed lips. Neither check changes `valid`.

    Give `start` to compare with an earlier cage. Both shapes are checked for self-intersections at the same
    levels. Each layer's `changes` partitions `crossing`, `touching` and `nonconvex_face_ids` by exact stable IDs
    into `introduced`, `inherited` and `resolved`.

    >>> from kata import Geometry
    >>> quad = Geometry.polygons([[0,0,0], [2,0,0], [0.5,0.5,0], [0,2,0]], [0,1,2,3], 4, face_ids=[42])
    >>> cage_topology(quad)["nonconvex_face_ids"]
    [42]
    >>> cage_topology(quad, level=1)["surface"]["quad_count"]
    4
    """
    if surface is not None:
        if level is not None:
            message = "give an evaluated surface or a level, not both"
            raise ValueError(message)
        level = _view_level(cage, surface)
    if level is None and start is None:
        return native.cage_topology(_arrays(cage))
    report = _audit_layer(cage, start)
    if level is not None:
        view = inspection.limit(cage, level) if surface is None else surface
        fine = _audit_layer(view, None if start is None else inspection.limit(start, level))
        fine["level"] = level
        fine["cage_face_ids"] = _cage_face_ids(cage, view, fine)
        report["surface"] = fine
    return report


@query(id="trace_loop")
def trace_loop(cage: Geometry, edge: Chain | None = None, mode: Literal["loop", "ring"] = "loop") -> dict[str, Any]:
    """Read the points of all named lines at once, or of an edge loop or edge ring from one edge, in order.

    Read all named lines in order, one named line, or a quad loop or ring from a seed edge.

    Omit `edge` to get `lines` keyed by name in alphabetical order. Each has `point_ids`, the corresponding
    point `rows` in this geometry, and `closed`. A closed line lists its first point once. Regions that do
    not form a single line are left out and named in `warnings`.

    With `mode="loop"` the name of a line in `edge["region/<name>"]` gives that line as it is: it may be a part of an
    edge loop, or turn at a pole. An edge, two stable point IDs, is followed forward and backward across regular
    vertices until it returns to its start (`closed=True`) or stops at a pole or boundary (`closed=False`). Both return
    `{"mode", "point_ids", "closed"}`. `mode="ring"` crosses opposite edges of adjacent quads, returning
    `{"mode", "edges", "face_ids", "closed"}`.

    The order follows the edge: the points run from its first to its second, and a closed loop starts with the first.
    The edges of a ring all point like it, and follow one another from its right to its left, seen from outside. A name
    has no direction, so its points come in an order that depends on their IDs only: from the end with the smaller one,
    and round a closed line from the smallest towards the smaller of the two beside it. Where the way matters, as to cut
    a line in parts, compare the positions of the ends.

    To find an edge, draw the cage with `kata.render(..., look={"cage": slot})`: `[116, 117]` is the edge between the
    points marked 116 and 117.

    >>> from kata import Geometry
    >>> g = Geometry.polygons(
    ...     [[i % 3, i // 3, 0] for i in range(9)],
    ...     [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]],
    ...     4,
    ... )
    >>> trace_loop(g, (3, 4))["point_ids"]
    [3, 4, 5]
    >>> from kata.algorithms.mesh import tag_region
    >>> tagged, _ = tag_region(g, "bend", line=[1, 4, 5])
    >>> trace_loop(tagged)["lines"]["bend"]["rows"]
    [1, 4, 5]
    """
    if edge is None:
        if mode == "ring":
            message = "a face ring needs a seed edge"
            raise ValueError(message)
        lines, warnings = {}, []
        for name in selection.region_names(cage.edge):
            try:
                # The whole column name, because a name may itself begin with the prefix.
                rows, closed = selection.region_edge_chain(cage, selection.REGION_PREFIX + name, label="edge")
            except ValueError as exc:
                warnings.append(str(exc))
                continue
            lines[name] = {"point_ids": cage.point["id"][rows].tolist(), "rows": rows, "closed": closed}
        return {"lines": lines, "warnings": warnings}
    if isinstance(edge, str) and mode == "loop":
        rows, closed = selection.region_edge_chain(cage, edge, label="edge")
        return {"mode": mode, "point_ids": cage.point["id"][rows].tolist(), "closed": closed}
    a, b = _edge_rows(cage, edge)
    return native.trace_loop(_arrays(cage), (a, b), mode)


@register(id="ring_insert", point_sources=_topology_sources)
def ring_insert(
    cage: Geometry,
    *,
    edge: str | Sequence[Point],
    fraction: Annotated[float, Range(gt=0, lt=1)] = 0.5,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Insert an edge loop: cut the whole strip of quads that a seed edge crosses, at a fraction along that edge.

    To put a row beside a ridge or a rim, or between two lines, seed with an edge that runs from one to the other. The
    cut goes on through quads to a border or around to its start. Points and lines that were there keep IDs, names and
    places. Set `mirror=True` on an X=0 symmetric cage to insert the paired loop bilaterally and keep bit-exact X=0
    symmetry. See also: `densify` for part of a strip, `bevel` for support loops on both sides, `ring_remove`.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> ring_insert(g,edge=(0,1))[1]["after"]["points"]
    6
    """
    return _edit(cage, "ring_insert", edge=_edge_rows(cage, edge), fraction=fraction, mirror=bool(mirror))


@register(id="ring_remove", point_sources=_topology_sources)
def ring_remove(
    cage: Geometry, *, vertices: Chain, closed: bool = False, mirror: bool = False
) -> tuple[Geometry, dict[str, Any]]:
    """Remove an edge loop: dissolve a line of points between two strips of quads.

    `vertices` is the name of the line, or stable point IDs in order, such as `point_ids` from `trace_loop`.
    Set `mirror=True` on an X=0 symmetric cage to dissolve the mirrored loop symmetrically.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[x,y,0] for y in range(2) for x in range(3)],[[0,1,4,3],[1,2,5,4]],4)
    >>> ring_remove(g,vertices=[1,4])[1]["after"]["polygons"]
    1
    """
    rows, closed = _chain_rows(cage, vertices, closed=closed)
    return _edit(cage, "ring_remove", vertices=rows, closed=closed, mirror=bool(mirror))


@register(id="quad_patch", point_sources=_no_point_sources)
def quad_patch(sides: Sequence[ArrayLike], *, region: str | None = None) -> tuple[Geometry, dict[str, Any]]:
    """Fill a hole or outline with quads: a closed loop of 2 to 6 lines of points becomes a mesh of its own.

    To close a hole of a mesh you have, use `roll_in` with `close=True`: it keeps the IDs and names there.

    Each entry in `sides` is an ordered `(k + 1, 3)` polyline (`k >= 1`) whose last point meets
    the first point of the next side around the closed boundary loop. The total perimeter edge
    count must be even and at least 4. Interior positions are solved harmonically from the
    boundary using valence 3..5 patterns (never emitting triangles, ngons or valence >= 6 poles).
    The faces turn to the side from which the loop runs counterclockwise, and take the name `region`.

    >>> sides = [
    ...     [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
    ...     [[3, 0, 0], [3, 1, 0]],
    ...     [[3, 1, 0], [0, 1, 0]],
    ...     [[0, 1, 0], [0, 0, 0]],
    ... ]
    >>> mesh, report = quad_patch(sides)
    >>> report["quad_ratio"], all(s == 4 for s in mesh.face["size"])
    (1.0, True)
    """
    if region is not None:
        selection.check_name(region, "region")
    mesh, report = native.quad_patch(sides)
    patch = packing.to_geometry(mesh)
    normals = mesh_seam_topology.smooth_vertex_normals(
        patch.point["position"], patch.corner["point"], patch.face["size"]
    )[patch.corner["point"]]
    named = {} if region is None else {f"{selection.REGION_PREFIX}{region}": np.ones(len(patch.face["id"]), dtype=bool)}
    return patch.replace(corner={"normal": normals}, face=named), report


@register(id="resample", point_sources=_topology_sources)
def resample(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    count: Annotated[int, Range(ge=2)],
    closed: bool = False,
    transition: NonNegativeInt | None = None,
    all_quad: bool = False,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Change how many points an edge line has, evenly spaced, with quads to the rows beside it.

    Space the points of a line anew by arc length, with `count` of them, and bridge to the rows beside it.

    Names and creases along the line stay where they were along its length, to the nearest new edge.

    A closed loop can place a two-edge transition at an offset on the shorter ring. Set
    `all_quad=True` to emit pure-quad `3:1` step-down transitions for any even edge-count delta
    on open chains or closed loops (rejecting odd-parity mismatches). Set `mirror=True` on an
    X=0 symmetric cage to resample both sides symmetrically.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> len(resample(g,vertices=[0,1],count=3)[1]["row"])
    3
    """
    rows, closed = _chain_rows(cage, vertices, closed=closed)
    result, report = _edit(
        cage,
        "resample",
        vertices=rows,
        count=count,
        closed=closed,
        transition=transition,
        all_quad=all_quad,
        mirror=bool(mirror),
    )
    result = transfer.respace(cage, result, rows, _rows(result, report["row"]), closed=closed)
    if (mirror_row := report.get("mirror_row")) and (mirror_src := report.get("mirror_source_row")):
        result = transfer.respace(cage, result, _rows(cage, mirror_src), _rows(result, mirror_row), closed=closed)
    _tell_lines(cage, result, report)
    return result, report


@register(id="densify", point_sources=_topology_sources)
def densify(
    cage: Geometry, *, edges: Edges, stops: Faces = (), mirror: bool = False
) -> tuple[Geometry, dict[str, Any]]:
    """Add edge loops to one part of a cage for more resolution: cut strips of quads in half.

    Add columns of edges: cut strips of quads in half, each from a seed edge, optionally ending at given faces.

    Set `mirror=True` on an X=0 symmetric cage to mirror seed edges and stop faces bilaterally.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> densify(g,edges=[(0,1)])[1]["after"]["polygons"]
    2
    """
    points = _rows(cage, [v for a, b in selection.edge_ids(cage, edges) for v in (a, b)])
    return _edit(cage, "densify", edges=list(batched(points, 2)), stops=_rows(cage, stops, "face"), mirror=bool(mirror))


@register(id="reroute", point_sources=_topology_sources)
def reroute(
    cage: Geometry, *, edge: str | Sequence[Point], to: Point, mirror: bool = False
) -> tuple[Geometry, dict[str, Any]]:
    """Spin an edge between two faces to another pair of corners, to fix the edge flow of a mesh.

    Set `mirror=True` on an X=0 symmetric cage to rotate the mirrored edge identically across X=0.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[0,2,3]])
    >>> reroute(g,edge=(0,2),to=1)[1]["new_edge"]
    [1, 3]
    """
    return _edit(cage, "reroute", edge=_edge_rows(cage, edge), to=_point_row(cage, to), mirror=bool(mirror))


@register(id="pole_move", point_sources=_topology_sources)
def pole_move(cage: Geometry, *, pole: Point, toward: Point, mirror: bool = False) -> tuple[Geometry, dict[str, Any]]:
    """Move a pole, a point where three or five edges meet, to the next point, for a better edge flow.

    Set `mirror=True` on an X=0 symmetric cage to move both mirrored poles with matching quad rotations.

    >>> from kata import Geometry
    >>> from kata.algorithms.topology import reroute
    >>> faces=[[i,i+1,i+8,i+7] for i in range(42) if i%7!=6]
    >>> g=Geometry.polygons([[i%7,i//7,0] for i in range(49)],faces,4)
    >>> rotated,_=reroute(g,edge=(23,24),to=16)
    >>> moved,_=pole_move(rotated,pole=16,toward=9)
    """
    return _edit(cage, "pole_move", pole=_point_row(cage, pole), toward=_point_row(cage, toward), mirror=bool(mirror))


def _facing(cage: Geometry, rows: list[int]) -> NDArray[np.float64]:
    """The points of an opening, each drawn towards the faces behind it: that tells the lips of a shut one apart."""
    at = np.asarray(cage.point["position"], dtype=np.float64)
    corners = np.asarray(cage.corner["point"])
    owner = np.repeat(np.arange(len(cage.face["size"])), cage.face["size"])
    drawn = at[rows].copy()
    for k, row in enumerate(rows):
        around = np.unique(corners[np.isin(owner, owner[corners == row])])
        behind = np.setdiff1d(around, rows)
        if len(behind):
            drawn[k] += (at[behind].mean(axis=0) - at[row]) / 2
    return drawn


def _facing_of(ring: NDArray[np.float64]) -> NDArray[np.float64]:
    """The area vector of a closed ring of points, over the square of its length: which side it runs around."""
    spokes = ring - ring.mean(axis=0)
    after = np.roll(spokes, -1, axis=0)
    area = np.cross(spokes, after).sum(axis=0) / 2
    return np.asarray(area / max(float(np.linalg.norm(after - spokes, axis=1).sum()) ** 2, 1e-30))


def _turn(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """The smallest rotation, as a matrix, from one direction to another."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    cosine, cross = float(a @ b), np.cross(a, b)
    if cosine < _OPPOSITE:
        return np.eye(3)
    skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
    return np.asarray(np.eye(3) + skew + skew @ skew / (1 + cosine))


def _along_ring(
    curve: Mapping[str, Any], shares: NDArray[np.float64], before: NDArray[np.float64]
) -> tuple[NDArray[np.float64], bool]:
    """Points at these shares of a closed curve's length, matched to the ring before it, and if it lies beside that.

    The direction comes from which side the two rings run around: a tube that bends keeps the same side to the way it
    goes, and rings one in the other keep the same side in space. The start is the one with the least twist.
    """

    def sample(count: int | None = None, s_m: list[float] | None = None) -> tuple[NDArray[np.float64], float]:
        found = native.curve_sample(curve, None, count, None, s_m)
        return np.array([one["point"] for one in found["samples"]], dtype=np.float64), found["length_m"]

    count = max(_RING_STARTS, 8 * len(shares))
    table, length = sample(count=count)
    side, facing, way = _facing_of(before), _facing_of(table), 1
    goal, beside = before - before.mean(axis=0), False
    if min(np.linalg.norm(side), np.linalg.norm(facing)) > _NO_AREA:
        side, facing = side / np.linalg.norm(side), facing / np.linalg.norm(facing)
        ahead = table.mean(axis=0) - before.mean(axis=0)
        far = float(np.linalg.norm(ahead))
        ahead /= max(far, 1e-30)
        way = 1 if side @ facing + _BEND_WEIGHT * (side @ ahead) * (facing @ ahead) >= 0 else -1
        seen = max(abs(float(side @ ahead)), abs(float(facing @ ahead)))
        beside = seen < _BESIDE and far > float(np.linalg.norm(goal, axis=1).mean())
        goal = goal @ _turn(side, way * facing).T

    def miss(at: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(np.square(at - at.mean(axis=-2, keepdims=True) - goal).sum(axis=(-2, -1)))

    starts = np.arange(count)[:, None]
    near = miss(table[(starts + np.rint(way * shares * count).astype(int)) % count])
    start, step = float(near.argmin()) / count, 1.0 / count

    def at(where: float) -> NDArray[np.float64]:
        return sample(s_m=(((where + way * shares) % 1.0) * length).tolist())[0]

    for _ in range(3):
        back, here, on = (float(miss(at(start + k * step))) for k in (-1, 0, 1))
        bend = back - 2 * here + on
        start += step * float(np.clip((back - on) / (2 * bend), -1, 1)) if bend > 0 else 0.0
        step /= 8
    return at(start), beside


def _ring_offsets(cage: Geometry, rows: list[int], rings: Sequence[Ring]) -> tuple[list[list[list[float]]], list[str]]:
    """How far each point of the opening is from its place on every ring, and what looks wrong."""
    opening = np.asarray(cage.point["position"], dtype=np.float64)[rows]
    lengths = np.linalg.norm(np.roll(opening, -1, axis=0) - opening, axis=1)
    if not lengths.all():
        msg = "two neighbouring points of the opening lie on one another"
        raise ValueError(msg)
    given = np.r_[0, np.cumsum(lengths)[:-1]] / lengths.sum()
    even = np.arange(len(rows)) / len(rows)
    offsets, warnings, goal = [], [], _facing(cage, rows)
    for k, (name, curve) in enumerate(rings, 1):
        if not curve.get("closed"):
            msg = f"the ring {name!r} is an open curve; it needs 'closed': True"
            raise ValueError(msg)
        goal, beside = _along_ring(curve, given + (even - given) * (k / len(rings)), goal)
        offsets.append((goal - opening).tolist())
        if beside:
            warnings.append(
                f"the ring {name!r} lies beside the one before and not ahead of it, so which way it joins is a guess; "
                "put a ring between them where the surface bends"
            )
    return offsets, warnings


def _check_rings(cage: Geometry, rings: Sequence[Ring]) -> None:
    if isinstance(rings, Mapping) or not all(
        isinstance(ring, Sequence) and len(ring) == 2 and isinstance(ring[1], Mapping)  # noqa: PLR2004
        for ring in rings
    ):
        msg = (
            "rings is a list of pairs, a name and a closed curve: [('hem', {'order': ..., 'controls': ..., ...}), ...]"
        )
        raise ValueError(msg)
    names = [selection.check_name(name, "ring") for name, _ in rings]
    for k, name in enumerate(names):
        if f"region/{name}" in cage.edge or name in names[:k]:
            msg = f"choose a new name for the ring {name!r}; {'another ring' if name in names[:k] else 'a line'} has it"
            raise ValueError(msg)


@register(id="roll_in", point_sources=_topology_sources)
def roll_in(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    rings: Sequence[Ring] = (),
    offsets: Sequence[Sequence[Vec3]] = (),
    close: bool = False,
    region: str | None = None,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Extrude inward from an opening with new rows of quads, as for a mouth, eye socket or hem, or fill the hole.

    For a mouth cavity behind the lips, an eye socket, a nostril, an ear hole, the hem of a sleeve or a sock, or to
    fill a hole. `vertices` is the whole opening: the name of its line, or stable point IDs in order. Give the shape as

    - `rings`: pairs of a name and a closed curve, in the order in which the surface runs through them. A curve is
      `{"order": [...], "controls": {...}, "closed": True}`, as for `curve_sample` and `surface_loft`. It needs no match
      with the points: each ring starts and turns where it fits the one before best, and points lie on it as on the
      opening, more evenly towards the last. A ring becomes a line of its name, `edge["region/<name>"]`.
    - or `offsets`: rows of XYZ moves away from the opening, one for the whole row, or one for each point if `vertices`
      lists the points.

    `close` lays quads across the last ring, or across the opening itself if there are neither rings nor offsets. The
    opening then needs an even number of points. Set `mirror=True` on an X=0 symmetric cage to roll both mirrored
    openings simultaneously.

    New faces turn the same way as the ones around the opening, and take the name `region`. What was there keeps its
    IDs, names and shape. Morphs and skin run on from the opening. A new line has no crease; `crease` the opening where
    the edge should stay sharp. Texture coordinates run on without a chart of their own, so unwrap again after.
    See also: `quad_patch`, `mesh.cap_holes` (triangles), `inset`.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> roll_in(g,vertices=[0,1,2,3],offsets=[[[0,0,1]]])[1]["after"]["points"]
    8
    >>> corners = {"a": [0.2, 0.2, -1], "b": [0.8, 0.2, -1], "c": [0.8, 0.8, -1], "d": [0.2, 0.8, -1]}
    >>> floor = {"order": list(corners), "controls": corners, "closed": True, "linear": True}
    >>> pit, report = roll_in(g, vertices=[0, 1, 2, 3], rings=[("floor", floor)], close=True, region="pit")
    >>> report["after"]["loops"], int(pit.face["region/pit"].sum()), int(pit.edge["region/floor"].sum())
    ([], 5, 4)
    """
    rows, closed = _chain_rows(cage, vertices, closed=True)
    if not closed:
        msg = f"the line {vertices!r} is open; give the whole opening, as mesh.boundary_loops returns it"
        raise ValueError(msg)
    if len(rows) < _MIN_OPENING_POINTS:
        msg = f"roll_in needs a closed opening of at least {_MIN_OPENING_POINTS} points, got {len(rows)}"
        raise ValueError(msg)
    if len(rings) and len(offsets):
        msg = "give rings or offsets, not both"
        raise ValueError(msg)
    explicit_ids = (
        not isinstance(vertices, str | bytes | bytearray | Mapping)
        and isinstance(vertices, Sequence | np.ndarray)
        and all(isinstance(v, int | np.integer) and not isinstance(v, bool | np.bool_) for v in vertices)
    )
    if not explicit_ids and any(len(row) > 1 for row in offsets):
        msg = (
            f"offsets for each point need to know the order of the points, which the name {vertices!r} does not say; "
            "give vertices=trace_loop(cage, name)['point_ids'] and offsets in that order, or a single vector per row"
        )
        raise ValueError(msg)
    _check_rings(cage, rings)
    warnings: list[str] = []
    if len(rings):
        offsets, warnings = _ring_offsets(cage, rows, rings)
    result, report = _edit(
        cage, "roll_in", vertices=rows, offsets=offsets, region=region, close=close, mirror=bool(mirror)
    )
    if folded := report.get("folded_face_ids"):
        warnings.append(
            f"the floor folds over in {len(folded)} of its faces, see folded_face_ids: the ring it closes bends too "
            "far in, or is shut; end on a rounder ring"
        )
    if warnings:
        report["warnings"] = [*report.get("warnings", ()), *warnings]
    mirror_rows = report.get("mirror_rows")
    for idx, ((name, _), ids) in enumerate(zip(rings, report["rows"][1:], strict=False), start=1):
        pairs = transfer.pairs_along(_rows(result, ids), closed=True)
        if mirror_rows and idx < len(mirror_rows):
            pairs = np.vstack([pairs, transfer.pairs_along(_rows(result, mirror_rows[idx]), closed=True)])
        result = transfer.name_line(result, name, pairs)
    return result, report


def _parse_raw_boundary_pairs(
    boundary: Mapping[Point, Point] | Sequence[Sequence[Point]],
) -> list[tuple[Point, Point]]:
    if isinstance(boundary, Mapping):
        raw_pairs: list[tuple[Point, Point]] = list(boundary.items())
    elif isinstance(boundary, str | bytes | bytearray) or not isinstance(boundary, Sequence):
        message = "boundary must be a mapping {cage_point: patch_point} or sequence of (cage_point, patch_point) pairs"
        raise TypeError(message)
    else:
        raw_pairs = []
        for idx, item in enumerate(boundary):
            if isinstance(item, str | bytes | bytearray | Mapping) or not isinstance(item, Sequence):
                message = f"boundary[{idx}] must be a (cage_point, patch_point) pair"
                raise TypeError(message)
            if len(item) != _EDGE_ARITY:
                message = f"boundary[{idx}] must have length {_EDGE_ARITY}, got {len(item)}"
                raise ValueError(message)
            raw_pairs.append((item[0], item[1]))
    if not raw_pairs:
        message = "boundary pairing must not be empty; omit boundary to match automatically"
        raise ValueError(message)
    return raw_pairs


def _check_swapped_pair(
    c_pt: Point,
    p_pt: Point,
    cage_id_set: set[int],
    patch_id_set: set[int],
) -> None:
    is_c_int = isinstance(c_pt, int | np.integer) and not isinstance(c_pt, bool | np.bool_)
    is_p_int = isinstance(p_pt, int | np.integer) and not isinstance(p_pt, bool | np.bool_)
    if (
        is_c_int
        and is_p_int
        and int(c_pt) not in cage_id_set
        and int(c_pt) in patch_id_set
        and int(p_pt) in cage_id_set
    ):
        message = (
            f"boundary expects (cage_point, patch_point) pairs: {int(c_pt)} is not on cage "
            f"(it is on patch, while {int(p_pt)} is on cage — swap cage and patch)"
        )
        raise ValueError(message)


def _validate_boundary_endpoint(point: Any, side: str) -> None:
    if isinstance(point, str):
        return
    if isinstance(point, bool | np.bool_) or not isinstance(point, int | np.integer):
        message = f"boundary {side} endpoint must be an integer point ID or landmark name, got {point!r}"
        raise TypeError(message)


def _resolve_boundary_pairs(
    cage: Geometry,
    patch: Geometry,
    boundary: Mapping[Point, Point] | Sequence[Sequence[Point]],
) -> tuple[tuple[int, int], ...]:
    raw_pairs = _parse_raw_boundary_pairs(boundary)
    cage_id_set = set(cage.point["id"].tolist())
    patch_id_set = set(patch.point["id"].tolist())
    resolved: list[tuple[int, int]] = []
    for c_pt, p_pt in raw_pairs:
        _validate_boundary_endpoint(c_pt, "cage")
        _validate_boundary_endpoint(p_pt, "patch")
        _check_swapped_pair(c_pt, p_pt, cage_id_set, patch_id_set)
        resolved.append((_point_row(cage, c_pt), _point_row(patch, p_pt)))
    return tuple(resolved)


def _should_stitch(
    cage: Geometry,
    patch: Geometry,
    removed_mask: NDArray[np.bool_],
    mode: str,
    stitch_flags: tuple[bool, bool],
) -> bool:
    has_boundary, has_stitch_opts = stitch_flags
    if mode == "bridge":
        if has_stitch_opts:
            message = (
                "boundary, uv, point_id_start, and face_id_start are only supported in stitch mode, not mode='bridge'"
            )
            raise ValueError(message)
        return False
    if mode == "stitch" or has_boundary:
        return True
    can_stitch, reason = mesh_patch_stitch.probe_auto_stitch(
        transfer.tables(cage), transfer.tables(patch), removed_mask
    )
    if not can_stitch and has_stitch_opts:
        message = (
            f"cannot auto-stitch patch ({reason}); "
            "pass mode='stitch' or explicit boundary=[(cage_point, patch_point), ...]"
        )
        raise ValueError(message)
    return can_stitch


def _x_symmetry_maps(cage: Geometry) -> tuple[dict[int, int], dict[int, int]]:
    """Build exact X=0 vertex and face mirror row maps or raise ValueError if cage is asymmetric."""
    pos = np.asarray(cage.point["position"], dtype=np.float64)
    ids = np.asarray(cage.point["id"], dtype=np.uint64)
    span = float(np.ptp(pos, axis=0).max()) if len(pos) else 0.0
    tol = min(_SYMMETRY_TOL_M, span * 1e-5) if span > 0.0 else _SYMMETRY_TOL_M
    edges = (
        symmetry_kernel.polygon_edges(cage.corner["point"], cage.face["size"]) if len(cage.face["size"]) > 0 else None
    )
    sym = symmetry_kernel.bilateral_map(pos, ids, axis="x", center=0.0, tolerance_m=tol, edges=edges)
    if len(sym["unmatched"]) > 0:
        message = "mirror=true requires an X=0 symmetric cage; unmatched asymmetric vertices found"
        raise ValueError(message)
    id_to_row = {int(pid): idx for idx, pid in enumerate(ids.tolist())}
    vert_map: dict[int, int] = {}
    for p_id, n_id in sym["pairs"].tolist():
        p_row, n_row = id_to_row[int(p_id)], id_to_row[int(n_id)]
        vert_map[p_row] = n_row
        vert_map[n_row] = p_row
    for m_id in sym["midline"].tolist():
        m_row = id_to_row[int(m_id)]
        vert_map[m_row] = m_row
    faces = np.split(cage.corner["point"], np.cumsum(cage.face["size"])[:-1]) if len(cage.face["size"]) else []
    face_by_verts: dict[tuple[int, ...], int] = {}
    for fi, poly in enumerate(faces):
        face_by_verts[tuple(sorted(int(v) for v in poly.tolist()))] = fi
    face_map: dict[int, int] = {}
    for fi, poly in enumerate(faces):
        key = tuple(sorted(vert_map[int(v)] for v in poly.tolist()))
        if key not in face_by_verts:
            message = f"mirror=true requires an X=0 symmetric cage; face {int(cage.face['id'][fi])} has no mirror"
            raise ValueError(message)
        face_map[fi] = face_by_verts[key]
    return vert_map, face_map


def _patch_replace_sources(
    _arguments: Mapping[str, Any], report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    cage_origins = report.get("point_origins") or {}
    patch_origins = report.get("patch_point_origins") or {}
    cage_ids: set[int] = set()
    patch_ids: set[int] = set()
    for pid in output_rows.values():
        key = str(pid)
        if p_srcs := patch_origins.get(key):
            patch_ids.update(p_srcs)
            if c_srcs := cage_origins.get(key):
                cage_ids.update(c_srcs)
        elif c_srcs := cage_origins.get(key):
            cage_ids.update(c_srcs)
        else:
            cage_ids.add(pid)
    result: dict[str, set[int]] = {}
    if cage_ids:
        result["cage"] = cage_ids
    if patch_ids:
        result["patch"] = patch_ids
    return result


def _stitch_origin_maps(
    patch: Geometry, report: Mapping[str, Any]
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    boundary_pairs = report.get("boundary_pairs") or []
    bnd_cage_ids = [int(c_id) for c_id, _ in boundary_pairs]
    bnd_patch_set = {int(p_id) for _, p_id in boundary_pairs}
    patch_interior_ids = [int(pid) for pid in patch.point["id"].tolist() if int(pid) not in bnd_patch_set]
    cage_origins: dict[str, list[int]] = {}
    patch_origins: dict[str, list[int]] = {}
    for c_id, p_id in boundary_pairs:
        cage_origins[str(int(c_id))] = [int(c_id)]
        patch_origins[str(int(c_id))] = [int(p_id)]
    for out_id, orig_p_id in zip(report.get("new_vertices") or (), patch_interior_ids, strict=False):
        key = str(int(out_id))
        patch_origins[key] = [orig_p_id]
        if bnd_cage_ids:
            cage_origins[key] = list(bnd_cage_ids)
    return cage_origins, patch_origins


def _stitch_mirror_second_side(  # noqa: PLR0913
    cage: Geometry,
    result: Geometry,
    patch: Geometry,
    report: dict[str, Any],
    *,
    mirror_replaced_ids: list[int],
    vert_map: Mapping[int, int],
    resolved_bnd: tuple[tuple[int, int], ...] | None,
    uv: Literal["auto", "fit", "patch"],
    cage_origins: dict[str, list[int]],
    patch_origins: dict[str, list[int]],
) -> Geometry:
    m_changes = mesh_mirror.mirror_tables(transfer.tables(patch), axis="x", uv_mode="flip", swap_sides=True)
    m_patch = patch.replace(**m_changes) if m_changes else patch
    m_replaced = _rows(result, mirror_replaced_ids, "face")
    m_mask = np.zeros(len(result.face["size"]), dtype=bool)
    m_mask[m_replaced] = True
    m_bnd = (
        None
        if resolved_bnd is None
        else tuple((_point_row(result, int(cage.point["id"][vert_map[c_row]])), p_row) for c_row, p_row in resolved_bnd)
    )
    m_opts = PatchStitchOptions(
        boundary_pairs=m_bnd,
        uv_mode=uv,
        point_id_start=None,
        face_id_start=None,
        remap_skin_joints=packing.remap_skin_joints,
    )
    m_tables, m_report = mesh_patch_stitch.stitch_patch_tables(
        transfer.tables(result), transfer.tables(m_patch), m_mask, m_opts
    )
    m_cage_orig, m_patch_orig = _stitch_origin_maps(patch, m_report)
    cage_origins |= m_cage_orig
    patch_origins |= m_patch_orig
    for key in ("new_vertices", "removed_vertices", "new_faces", "boundary_pairs"):
        report[key] = [*report[key], *m_report[key]]
    report["max_boundary_gap_m"] = max(report["max_boundary_gap_m"], m_report["max_boundary_gap_m"])
    return Geometry(**m_tables)


def _prepare_mirror_stitch(
    cage: Geometry, patch: Geometry, replaced: list[int]
) -> tuple[dict[int, int], list[int] | None]:
    vert_map, face_map = _x_symmetry_maps(cage)
    orig_set = set(replaced)
    mir_set = {face_map[r] for r in replaced}
    if orig_set != mir_set and not orig_set.isdisjoint(mir_set):
        message = "mirror=true: patch_replace selection partially overlaps its mirror across X=0"
        raise ValueError(message)
    if orig_set == mir_set:
        _x_symmetry_maps(patch)
        return vert_map, None
    return vert_map, [int(cage.face["id"][face_map[r]]) for r in replaced]


@register(id="patch_replace", point_sources=_patch_replace_sources)
def patch_replace(  # noqa: PLR0913
    cage: Geometry,
    *,
    faces: Faces,
    patch: Geometry,
    mode: Literal["auto", "stitch", "bridge"] = "auto",
    boundary: Mapping[Point, Point] | Sequence[Sequence[Point]] | None = None,
    uv: Literal["auto", "fit", "patch"] = "auto",
    point_id_start: UInt64 | None = None,
    face_id_start: UInt64 | None = None,
    all_quad: bool = True,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Swap an area of faces for other geometry, such as a new eye socket or ear, and stitch it in.

    Replace a patch of faces with prepared geometry by exact-boundary stitching or bridging.

    Removes `faces` (stable face IDs or `face["region/*"]` names) and inserts `patch`:

    - `mode="stitch"` (or `mode="auto"` when `boundary` is given or `patch`'s open boundary already
      coincides with the opening ring) stitches `patch` directly onto the opening with zero extra
      bridge faces. Every untouched outside point ID, face ID, named line, region, crease, sharpness,
      UV, morph, skin weight, material and `whole` entry stays bit-for-bit identical.
    - `boundary` optionally pairs each opening vertex with its matching patch boundary vertex as
      `[(cage_point, patch_point), ...]` or `{cage_point: patch_point}`. Omit to match boundary loops
      by nearest position.
    - `uv="fit"` fits interior patch UVs harmonically into the replaced faces' boundary UV frame;
      `uv="patch"` keeps `patch.corner["uv"]`; `uv="auto"` keeps `patch` UVs when present, else fits.
    - `point_id_start` and `face_id_start` optionally pin collision-free sequential ID ranges for new
      interior vertices and patch faces. For bilateral parts, set `mirror=True` on an X=0 symmetric
      cage or mirror `patch` with `mesh.mirror` and call `patch_replace` on each side with paired starts.
    - `mode="bridge"` (or `mode="auto"` when boundaries do not coincide) bridges around `patch`. With
      `all_quad=True` (default), even-parity counts bridge with all-quad `3:1` transitions; pass
      `all_quad=False` to allow triangle transitions.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[3,0,0],[3,3,0],[0,3,0]],range(4),4)
    >>> p=Geometry.polygons([[1,1,0],[2,1,0],[2,2,0],[1,2,0]],range(4),4)
    >>> patch_replace(g,faces=[0],patch=p)[1]["after"]["polygons"]
    5
    >>> grid=Geometry.polygons([[x,y,0] for y in range(4) for x in range(4)],
    ...     [[y*4+x,y*4+x+1,y*4+x+5,y*4+x+4] for y in range(3) for x in range(3)],4)
    >>> inner=Geometry.polygons([[1,1,0],[2,1,0],[2,2,0],[1,2,0],[1.5,1.5,0]],
    ...     [[0,1,4],[1,2,4],[2,3,4],[3,0,4]],3)
    >>> _, rep = patch_replace(grid, faces=[4], patch=inner)
    >>> rep["mode"], rep["after"]["polygons"]
    ('stitch', 12)
    """
    replaced = _rows(cage, faces, "face")
    if len(set(replaced)) != len(replaced):
        message = "faces contains duplicate face IDs"
        raise ValueError(message)
    removed_mask = np.zeros(len(cage.face["size"]), dtype=bool)
    removed_mask[replaced] = True
    has_stitch_opts = boundary is not None or uv != "auto" or point_id_start is not None or face_id_start is not None

    if not _should_stitch(cage, patch, removed_mask, mode, (boundary is not None, has_stitch_opts)):
        polygons = np.split(patch.corner["point"], np.cumsum(patch.face["size"])[:-1])
        result, report = _edit(
            cage,
            "patch_replace",
            polygons=replaced,
            positions=patch.point["position"],
            faces=polygons,
            all_quad=all_quad,
            mirror=bool(mirror),
        )
        all_patch_ids = [int(pid) for pid in patch.point["id"].tolist()]
        report["patch_point_origins"] = {str(int(pid)): all_patch_ids for pid in report.get("new_vertices") or ()}
        report["mode"] = "bridge"
        report["replaced_faces"] = cage.face["id"][replaced].tolist()
        return result, report

    before = native.cage_topology(_arrays(cage))
    resolved_bnd = None if boundary is None else _resolve_boundary_pairs(cage, patch, boundary)
    vert_map, mirror_replaced_ids = _prepare_mirror_stitch(cage, patch, replaced) if mirror else ({}, None)
    options = PatchStitchOptions(
        boundary_pairs=resolved_bnd,
        uv_mode=uv,
        point_id_start=point_id_start,
        face_id_start=face_id_start,
        remap_skin_joints=packing.remap_skin_joints,
    )
    tables, report = mesh_patch_stitch.stitch_patch_tables(
        transfer.tables(cage), transfer.tables(patch), removed_mask, options
    )
    result = Geometry(**tables)
    cage_origins, patch_origins = _stitch_origin_maps(patch, report)
    if mirror_replaced_ids is not None:
        result = _stitch_mirror_second_side(
            cage,
            result,
            patch,
            report,
            mirror_replaced_ids=mirror_replaced_ids,
            vert_map=vert_map,
            resolved_bnd=resolved_bnd,
            uv=uv,
            cage_origins=cage_origins,
            patch_origins=patch_origins,
        )
    _tell_lines(cage, result, report)
    report |= {
        "before": before,
        "after": native.cage_topology(_arrays(result)),
        "operation": "patch_replace",
        "replaced_faces": cage.face["id"][replaced].tolist() + (mirror_replaced_ids or []),
        "point_origins": cage_origins,
        "patch_point_origins": patch_origins,
    }
    return result, report


@register(id="surface_layer", point_sources=_topology_sources)
def surface_layer(
    cage: Geometry, *, faces: Faces, offset: Vec3, region: str, mirror: bool = False
) -> tuple[Geometry, dict[str, Any]]:
    """Copy chosen faces as a second layer, moved by an offset, as for a pocket or a flap.

    Copy selected faces into a new region translated by offset.

    Set `mirror=True` on an X=0 symmetric cage to copy both sides symmetrically.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],range(3))
    >>> surface_layer(g,faces=[0],offset=[0,0,1],region="cap")[1]["after"]["points"]
    6
    """
    return _edit(
        cage,
        "surface_layer",
        polygons=_rows(cage, faces, "face"),
        offset=offset,
        region=region,
        mirror=bool(mirror),
    )


def _resolve_face_rows(
    cage: Geometry,
    *,
    ids: Faces | None,
    region: str | None,
    mask: ArrayLike | None,
) -> list[int]:
    count = sum(item is not None for item in (ids, region, mask))
    if count != 1:
        msg = "specify exactly one of ids, region, or mask"
        raise ValueError(msg)
    if ids is not None:
        rows, _ = selection.lookup_ids(
            cage.face["id"],
            selection.face_ids(cage, ids),
            name="ids",
            label="face",
            allow_empty=False,
            require_unique=True,
        )
        return [int(r) for r in rows.tolist()]
    if region is not None:
        face_mask = selection.region_face_mask(cage, region, strip_prefix=True)
        rows_arr = np.flatnonzero(face_mask)
        if len(rows_arr) == 0:
            msg = f"region {region!r} has no faces to subdivide"
            raise ValueError(msg)
        return [int(r) for r in rows_arr.tolist()]
    if isinstance(mask, str | bytes | bytearray):
        msg = "mask must be a 1D boolean sequence matching face count"
        raise TypeError(msg)
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 1 or len(mask_arr) != len(cage.face["size"]):
        msg = f"mask must have shape ({len(cage.face['size'])},), got {mask_arr.shape}"
        raise ValueError(msg)
    if mask_arr.dtype != np.dtype(bool):
        msg = f"mask must have bool dtype, got {mask_arr.dtype}"
        raise TypeError(msg)
    rows_arr = np.flatnonzero(mask_arr)
    if len(rows_arr) == 0:
        msg = "select at least one face to subdivide"
        raise ValueError(msg)
    return [int(r) for r in rows_arr.tolist()]


def _creased_edges(cage: Geometry) -> list[list[int]]:
    if "crease" not in cage.edge or "point" not in cage.edge:
        return []
    creases = np.asarray(cage.edge["crease"], dtype=np.float32)
    edges = np.asarray(cage.edge["point"], dtype=np.int64)
    return [[int(a), int(b)] for (a, b), sharpness in zip(edges, creases, strict=True) if sharpness > 0.0]


@register(id="subdivide_region", point_sources=_topology_sources)
def subdivide_region(  # noqa: PLR0913
    cage: Geometry,
    *,
    ids: Faces | None = None,
    region: str | None = None,
    mask: ArrayLike | None = None,
    levels: Annotated[int, Range(ge=1, le=_MAX_SUBDIVIDE_LEVELS)] = 1,
    mode: Literal["3x", "2x"] = "3x",
    smooth: bool = True,
    preserve_boundary: bool = True,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Add detail to an area: subdivide chosen quads only, with clean quads around them.

    Refine selected quads without T-junctions. Use `3x` to limit transitions to edge neighbors.

    On an all-quad cage give one of `ids` (stable face IDs or names), `region` (`face["region/<name>"]`), or `mask`.
    Each level refines the selected faces or their children, including any open rim edges they own.
    In `mode="3x"` (default), only faces sharing an edge with them need transition quads. Other rim edges stay intact.

    In `mode="2x"`, each transition face needs an even number of split edges. The search pairs faces that
    have an odd count by splitting edges along paths that can cross the entire unselected region. Only when
    no partner is reachable, for example along a mirror plane, does it split an extra rim edge. It prefers
    a rim edge touching the selection and warns in the report.

    With X=0 symmetry in both the cage and selection, paired faces share a template orientation and child
    diagonals. Set `mirror=True` on an X=0 symmetric cage to mirror the face selection automatically and
    refuse asymmetric cages or symmetry-breaking parity expansions.
    `smooth=True` applies Catmull-Clark interior stencils. `preserve_boundary=True` pins existing open and
    selection boundary points and keeps their edges linear even when split.

    >>> from kata import Geometry
    >>> g = Geometry.polygons(
    ...     [[i % 4, i // 4, 0] for i in range(16)],
    ...     [[i, i + 1, i + 5, i + 4] for i in range(12) if i % 4 != 3],
    ...     4,
    ... )
    >>> _, r = subdivide_region(g, ids=[4], levels=1, mode="3x")
    >>> (r["after"]["tri_count"], r["after"]["ngon_count"], r["after"]["valid"])
    (0, 0, True)
    """
    polygons = _resolve_face_rows(cage, ids=ids, region=region, mask=mask)
    spec = {
        "polygons": polygons,
        "levels": levels,
        "mode": mode,
        "smooth": bool(smooth),
        "preserve_boundary": bool(preserve_boundary),
        "creased_edges": _creased_edges(cage),
        "mirror": bool(mirror),
    }
    stencil, report = native.subdivide_region(_arrays(cage), spec)
    result, dropped = transfer.apply(cage, stencil)
    result = _recompute_angled_normals(cage, result)
    if origins := _stencil_point_origins(cage, stencil):
        report["point_origins"] = origins
    report["dropped_attributes"] = dropped
    if dropped:
        report["warnings"].append(f"dropped attributes: {', '.join(dropped)}")
    if report["after"]["pole_sites"] and any(key.startswith("region/") for key in result.face):
        report["after"] = native.cage_topology(_arrays(result))
        report["max_valence"] = report["after"]["max_valence"]
        report["quad_aspect_max"] = report["after"]["quad_aspect_max"]
    return result, report


@register(id="inset", point_sources=_topology_sources)
def inset(  # noqa: PLR0913
    cage: Geometry,
    faces: Faces,
    *,
    thickness_m: NonNegative,
    depth_m: Finite = 0.0,
    boundary: bool = True,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Inset or extrude faces, with a border of quads around them.

    Set `thickness_m > 0` to offset the rim inward along an even-thickness miter bisector, `depth_m != 0` to
    displace the inset region along its smoothed normal (supporting pure extrude when `thickness_m=0.0`),
    `boundary=False` to slide along un-inset open mesh boundaries without adding border walls there, and
    `mirror=True` on an X=0 symmetric cage to mirror the face selection symmetrically across X=0.
    The report includes `clamped_vertices` and `max_thickness_m` (`None` for pure extrude) and appends a
    warning when `thickness_m` exceeds local face span and is clamped.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], range(4), 4)
    >>> _, r = inset(g, faces=[0], thickness_m=0.2)
    >>> (r["after"]["quad_count"], r["after"]["tri_count"], r["after"]["valid"])
    (5, 0, True)
    """
    return _edit(
        cage,
        "inset",
        polygons=_rows(cage, faces, "face"),
        thickness_m=thickness_m,
        depth_m=depth_m,
        boundary=bool(boundary),
        mirror=bool(mirror),
    )


@register(id="bevel", point_sources=_topology_sources)
def bevel(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    width_m: Positive,
    closed: bool = False,
    segments: Literal[1, 2] = 1,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Bevel, chamfer or round off a hard edge: a strip of quads (`segments=1`), or support loops beside it (`2`).

    `vertices` is the name of the line, or point IDs such as `trace_loop(cage, seed_edge)["point_ids"]`. Use
    `segments=1` on closed loops or open lines from border to border; `segments=2` keeps the line in the middle and ends
    it with quads inside the mesh. Set `mirror=True` on an X=0 symmetric cage to bevel both sides symmetrically.
    The report includes `clamped_offsets` and `max_width_m` and appends a warning when `width_m` exceeds local
    face span and is clamped.

    >>> from kata import Geometry
    >>> g = Geometry.polygons(
    ...     [[i % 3, i // 3, 0] for i in range(9)],
    ...     [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]],
    ...     4,
    ... )
    >>> _, r = bevel(g, vertices=[1, 4, 7], width_m=0.2, segments=1)
    >>> (r["after"]["quad_count"], r["after"]["tri_count"], r["after"]["valid"])
    (6, 0, True)
    """
    rows, closed = _chain_rows(cage, vertices, closed=closed)
    return _edit(
        cage,
        "bevel",
        vertices=rows,
        width_m=width_m,
        closed=bool(closed),
        segments=segments,
        mirror=bool(mirror),
    )


@register(id="edge_slide", point_sources=_topology_sources)
def edge_slide(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    factor: Finite | None = None,
    distance_m: Finite | None = None,
    side: Literal["auto", "left", "right"] = "auto",
    even: bool = False,
    clamp: bool = True,
    closed: bool = False,
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Slide an edge loop along the surface between its neighbors, without changing topology or IDs.

    Slide a chain or loop of vertices along adjacent transverse edges without changing topology or IDs.

    Pass either `factor` (signed fraction along transverse spokes) or `distance_m` (signed world-space distance in
    meters). Set `even=True` with `factor` to slide all vertices by a uniform world distance scaled by the mean spoke
    length, `clamp=True` (default) to prevent zero-area or flipped quads, and `mirror=True` on an X=0 symmetric cage
    to slide the mirrored chain symmetrically. Corner UVs interpolate linearly inside their own UV island without
    crossing UV seams, and all point/face IDs, creases, and regions stay intact.

    >>> from kata import Geometry
    >>> g = Geometry.polygons(
    ...     [[0, 0, 0], [0.1, 0, 0], [1, 0, 0], [0, 1, 0], [0.1, 1, 0], [1, 1, 0]],
    ...     [[0, 1, 4, 3], [1, 2, 5, 4]],
    ...     4,
    ... )
    >>> out, r = edge_slide(g, vertices=[1, 4], factor=-0.5)
    >>> round(float(out.point["position"][1, 0]), 2), r["after"]["points"], r["after"]["polygons"]
    (0.55, 6, 2)
    """
    if (factor is None) == (distance_m is None):
        msg = "specify exactly one of factor or distance_m"
        raise ValueError(msg)
    rows, closed = _chain_rows(cage, vertices, closed=closed)
    spec = {
        "vertices": rows,
        "factor": factor,
        "distance_m": distance_m,
        "side": side,
        "even": bool(even),
        "clamp": bool(clamp),
        "closed": bool(closed),
        "mirror": bool(mirror),
    }
    stencil, report = native_topology.edge_slide(_arrays(cage), spec)
    result, dropped = transfer.apply(cage, stencil)
    result = _recompute_angled_normals(cage, result)
    if origins := _stencil_point_origins(cage, stencil):
        report["point_origins"] = origins
    report["dropped_attributes"] = dropped
    if report["after"]["pole_sites"] and any(key.startswith("region/") for key in result.face):
        report["after"] = native.cage_topology(_arrays(result))
    return result, report


def _controls(cage: Geometry) -> dict[str, Any]:
    # Keep one native row per point with only the sharpness columns Guide reads.
    point = {k: cage.point[k] for k in ("id", "position", "corner_sharpness") if k in cage.point}
    edge = {"point": cage.edge["point"], "crease": cage.edge["crease"]} if "crease" in cage.edge else {}
    stripped = Geometry(
        point=point,
        corner={"point": cage.corner["point"]},
        face={"id": cage.face["id"], "size": cage.face["size"]},
        edge=edge,
    )
    return packing.from_geometry(stripped)


def _crease_targets(
    cage: Geometry, groups: Iterable[tuple[Edges, float]], corners: list[int], *, mirror: bool
) -> tuple[dict[frozenset[int], float], list[int]]:
    strengths: dict[frozenset[int], float] = {}
    for line, value in groups:
        pairs = checked_int_array(selection.edge_ids(cage, line), np.dtype(np.uint64), name="edges")
        for a, b in pairs.tolist():
            key = frozenset((a, b))
            strengths[key] = max(strengths.get(key, 0.0), value)
    if mirror:
        vert_map, _ = _x_symmetry_maps(cage)
        ids = cage.point["id"].tolist()
        reflected = {pid: ids[vert_map[i]] for i, pid in enumerate(ids)}
        for key, value in list(strengths.items()):
            other = frozenset(reflected[i] for i in key)
            strengths[other] = max(strengths.get(other, 0.0), value)
        corners = sorted(set(corners).union(vert_map[i] for i in corners))
    return strengths, corners


@register(id="crease", point_sources=points_from("cage"))
def crease(
    cage: Geometry,
    *,
    sharpness: Annotated[int | float | Mapping[str, int | float], Range(ge=0, le=3)],
    edges: Edges = (),
    vertices: str | Sequence[Point] = (),
    mirror: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Keep edges, named lines or corners sharp after subdivision, each as much as you say, or make them soft again.

    Pass `sharpness={"hem": 1, "collar": 3}` alone to set several named lines in one edit.
    Where lines overlap the sharpest value wins, independent of their order.

    Keep edges or corners sharp under subdivision, or make them smooth again with a sharpness of 0.

    `edges` is a named line, several, or pairs of stable point IDs; `vertices` are landmarks, lines or point IDs. A
    sharpness goes from 0 to 3: 1 leaves a tight round edge, and 3, the most, a hard one. Set `mirror=True` on an
    X=0 symmetric cage to mirror the selected edges and corners across X=0.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],range(3))
    >>> crease(g,sharpness=1,vertices=[0])[0].point["corner_sharpness"].tolist()
    [1.0, 0.0, 0.0]
    """
    groups: Iterable[tuple[Edges, float]]
    if isinstance(sharpness, Mapping):
        if len(edges) or len(vertices):
            msg = "give either a sharpness mapping or edges and vertices with one sharpness"
            raise ValueError(msg)
        groups = sharpness.items()
        corner_value = 0.0
    else:
        groups = [(edges, sharpness)]
        corner_value = sharpness
    strengths, corner_rows = _crease_targets(cage, groups, _rows(cage, vertices), mirror=mirror)
    if not strengths and not corner_rows:
        msg = 'select crease edges or corners, e.g. sharpness={"hem": 1} for a named line'
        raise ValueError(msg)
    result, report = _edit(cage, "crease", sharpness=corner_value, mirror=mirror)
    if strengths:
        cage_edges = result.point["id"][result.edge["point"]]
        lookup = {frozenset(map(int, pair)): i for i, pair in enumerate(cage_edges)}
        values = result.edge.get("crease", np.zeros(len(cage_edges))).copy()
        for key, value in strengths.items():
            if key not in lookup:
                msg = f"missing cage edge {sorted(key)}"
                raise ValueError(msg)
            values[lookup[key]] = value
        result = result.replace(edge={"crease": values})
    if corner_rows:
        corners = result.point.get("corner_sharpness", np.zeros(len(result.point["id"]))).copy()
        corners[corner_rows] = corner_value
        result = result.replace(point={"corner_sharpness": corners})
    report.update(edges=len(strengths), vertices=len(corner_rows), sharpness=sharpness)
    return result, report


def _along(cage: Geometry, line: Chain, curve: Mapping[str, Any]) -> list[int]:
    """Point IDs of a named line in the direction of a curve, a closed one from the point nearest the curve's start."""
    ids, closed = selection.chain_ids(cage, line)
    goals = native.curve_sample(curve, None, len(ids), None, None)["samples"]
    at, goal = cage.point["position"][_rows(cage, ids)], np.array([sample["point"] for sample in goals])
    turns = [np.roll(np.arange(len(ids)), -k) for k in range(len(ids) if closed else 1)]
    ways = [*turns, *(turn[::-1] for turn in turns)]
    best = min(ways, key=lambda way: float(np.square(at[way] - goal).sum()))
    return [ids[k] for k in best]


@register(id="curve_bind", point_sources=_topology_sources)
def curve_bind(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    curve: Mapping[str, Any],
    t: Sequence[UnitInterval] | None = None,
    marks: Mapping[str, Point] | None = None,
    pins: str | Sequence[Point] = (),
    plane: Mapping[str, Any] | None = None,
    divisions: PositiveInt = 1,
    level: PositiveInt = 1,
    tolerance_m: Positive | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Make a line of edges follow a curve: pull its points onto it, with more points along it where asked.

    Bind a directed curve to an ordered point chain and refit its limit samples.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> line={"order":["a","b"],"controls":{"a":[0,0,0.1],"b":[1,0,0.1]},"linear":True}
    >>> bound,report=curve_bind(g,vertices=[0,1],curve=line,divisions=2)
    >>> len(report["stations"])
    3
    """
    if isinstance(vertices, str) or any(isinstance(name, str) for name in vertices):
        vertices = _along(cage, vertices, curve)
    spec: dict[str, Any] = {
        "vertices": list(map(int, vertices)),
        "t": t,
        "marks": {}
        if marks is None
        else {str(k): int(cage.point["id"][_point_row(cage, v)]) for k, v in marks.items()},
        "pins": list(map(int, selection.point_ids(cage, pins, label="pins"))),
        "divisions": divisions,
    }
    stencil, refined = native.curve_bind_refine(_arrays(cage), curve, spec)
    dropped: list[str]
    work, dropped = (cage, []) if stencil is None else transfer.apply(cage, stencil)
    mesh, fit_report = native.curve_bind_fit(
        _controls(work),
        {
            "curve": curve,
            "chain": [(station["point_id"], station["t"]) for station in refined["stations"]],
            "pins": refined["pins"],
            "plane": plane,
            "level": level,
            "tolerance_m": tolerance_m,
        },
    )
    result = work.replace(
        point={"position": mesh["positions"]}, corner={"normal": mesh["normals"][work.corner["point"]]}
    )
    report: dict[str, Any] = {
        "stations": refined["stations"],
        "marks": refined["marks"],
        "fit": fit_report["fit"],
        "constraints": fit_report["constraints"],
        "dropped_attributes": dropped,
        "before": refined["before"],
        "after": native.cage_topology(_arrays(result)),
    }
    if stencil is not None and (origins := _stencil_point_origins(cage, stencil)):
        report["point_origins"] = origins
    return result, report


def _bridge_loops_sources(
    arguments: Mapping[str, Any], report: Mapping[str, Any], output_rows: PointRows
) -> dict[str, set[int]]:
    a = arguments["a"]
    b = arguments.get("b")
    n_a = len(a.point["id"])
    n_b = 0 if b is None else len(b.point["id"])
    a_ids = a.point["id"]
    b_ids = None if b is None else b.point["id"]
    rim_a = report.get("bridge_rim_a_ids") or []
    rim_b = report.get("bridge_rim_b_ids") or []
    sources_a: set[int] = set()
    sources_b: set[int] = set()
    for row in output_rows:
        if row < n_a:
            sources_a.add(int(a_ids[row]))
        elif b_ids is not None and row < n_a + n_b:
            sources_b.add(int(b_ids[row - n_a]))
        else:
            sources_a.update(rim_a)
            if b_ids is not None:
                sources_b.update(rim_b)
            else:
                sources_a.update(rim_b)
    result: dict[str, set[int]] = {}
    if sources_a:
        result["a"] = sources_a
    if b_ids is not None and sources_b:
        result["b"] = sources_b
    return result


@register(id="bridge_loops", point_sources=_bridge_loops_sources)
def bridge_loops(  # noqa: PLR0913
    a: Geometry,
    b: Geometry | None = None,
    *,
    loop_a: str | ArrayLike | None = None,
    loop_b: str | ArrayLike | None = None,
    rows: PositiveInt = 2,
    all_quad: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Connect two open edge loops with a strip of quads, as an arm to the opening of a torso.

    Connect two open boundary loops on two geometries (or one when `b is None`) with a quad transition strip.

    Auto-detects the closest pair of open boundary loops when `loop_a` or `loop_b` is omitted (or resolves named
    lines / ordered stable point IDs). With `all_quad=True` (default), bridges any even-sum pair of edge counts
    (`(|loop_a| + |loop_b|) % 2 == 0`) with 100% quads using clean 3-to-1 quad reductions buffered away from the
    boundary rims (keeping rim valences clean and max valence <= 5), and refuses odd-sum loop counts with the exact
    edge-count difference. Preserves outside point/face IDs, face regions, named lines, and coherent outward winding.
    Coincident rims need welding. The bridge rejects incompatible winding, collapsed triangles, and non-manifold
    edges. It extends UV cuts from the boundary corners and rejects collapsed UV triangles, overlap inside
    the strip, and folds across shared rim UV edges. If staggered cuts cannot connect, add a row or unwrap
    the bridge as a separate UV island.
    The report lists new IDs in `bridge_point_ids` and `bridge_face_ids`.

    >>> from kata import Geometry
    >>> low = Geometry.polygons(
    ...     [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> high = Geometry.polygons(
    ...     [[0, 2, 0], [1, 2, 0], [1, 2, 1], [0, 2, 1], [0, 3, 0], [1, 3, 0], [1, 3, 1], [0, 3, 1]],
    ...     [[0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]],
    ...     4,
    ... )
    >>> bridged, rep = bridge_loops(low, high, rows=2)
    >>> rep["quad_count"], rep["tri_count"], rep["after"]["valid"]
    (8, 0, True)
    """
    target_b = a if b is None else b
    explicit_loops = (
        None if loop_a is None else functools.partial(selection.loop_rows, a, loop_a, "loop_a"),
        None if loop_b is None else functools.partial(selection.loop_rows, target_b, loop_b, "loop_b"),
    )
    options = topo_bridge.BridgeOptions(
        explicit_loops=explicit_loops,
        rows=rows,
        all_quad=all_quad,
        remap_skin_joints=packing.remap_skin_joints,
    )
    out_tables, report = topo_bridge.bridge_loops_tables(
        transfer.tables(a), None if b is None else transfer.tables(b), options
    )
    result = Geometry(**out_tables)
    n_a = len(a.point["id"])
    n_b = 0 if b is None else len(b.point["id"])
    orig_faces = len(a.face["size"]) + (0 if b is None else len(b.face["size"]))
    bridge_corner_start = int(np.sum(result.face["size"][:orig_faces]))
    bridge_corners = np.asarray(result.corner["point"][bridge_corner_start:], dtype=np.intp)
    rim_a_rows = sorted({int(r) for r in bridge_corners.tolist() if r < n_a})
    report["bridge_rim_a_ids"] = [int(a.point["id"][r]) for r in rim_a_rows]
    if b is not None:
        rim_b_rows = sorted({int(r - n_a) for r in bridge_corners.tolist() if n_a <= r < n_a + n_b})
        report["bridge_rim_b_ids"] = [int(b.point["id"][r]) for r in rim_b_rows]
    else:
        report["bridge_rim_b_ids"] = []
    report["after"] = native.cage_topology(_arrays(result))
    return result, report
