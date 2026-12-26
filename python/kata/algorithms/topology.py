"""Polygon cage queries and edits addressed by stable point and face IDs, or by the names of lines and regions."""

import functools
import math
from collections.abc import Iterable, Mapping, Sequence
from itertools import batched
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kata.core import packing, selection, transfer
from kata.core.algorithm import query, register
from kata.core.value import Geometry, checked_int_array
from kata.kernels import native
from kata.kernels.mesh import patch_stitch as mesh_patch_stitch
from kata.kernels.mesh.patch_stitch_tables import PatchStitchOptions
from kata.kernels.mesh.topology import MeshTables
from kata.kernels.topology import bridge as topo_bridge

type Edge = tuple[int, int]
# Stable IDs, or a name: a line of `edge["region/*"]`, a `face["region/*"]`, or a landmark for one point.
type Edges = str | Sequence[Edge | str]
type Chain = str | Sequence[int | str]
type Faces = str | Sequence[int | str]
type Point = int | str
type Ring = tuple[str, Mapping[str, Any]]
type Vector = Sequence[float]
_EDGE_ARITY = 2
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
_SUBDIVIDE_MODES = frozenset({"3x", "2x"})
_PATCH_MODES = frozenset({"auto", "stitch", "bridge"})
_PATCH_UV_MODES = frozenset({"auto", "fit", "patch"})


def _mesh_tables(geometry: Geometry) -> MeshTables:
    return MeshTables(
        geometry.point,
        geometry.corner,
        geometry.face,
        geometry.edge,
        geometry.whole,
        point_rules=transfer.POINT_RULES,
    )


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


def _edit(cage: Geometry, name: str, **params: Any) -> tuple[Geometry, dict[str, Any]]:
    stencil, report = native.topology_edit(_arrays(cage), name, params)
    result, report["dropped_attributes"] = transfer.apply(cage, stencil)
    if name != "resample":
        _tell_lines(cage, result, report, params.get("vertices", ()))
    if report["after"]["pole_sites"] and any(key.startswith("region/") for key in result.face):
        report["after"] = native.cage_topology(_arrays(result))
    report["operation"] = name
    return result, report


@query(id="cage_topology")
def cage_topology(cage: Geometry) -> dict[str, Any]:
    """Audit polygon cage topology, quality, and defects by stable ID without throwing on topology faults.

    Reports boundary loops, interior valences, irregular poles (with touching `regions` when `face["region/*"]`
    columns exist), explicit triangle/quad/ngon counts, quad aspect/skew stats, and `valid` with
    `non_manifold_edges` and `flipped_faces`.

    >>> from kata import Geometry
    >>> cage_topology(Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]], [0,1,2]))["points"]
    3
    """
    return native.cage_topology(_arrays(cage))


@query(id="trace_loop")
def trace_loop(cage: Geometry, edge: Chain, mode: Literal["loop", "ring"] = "loop") -> dict[str, Any]:
    """Trace a quad edge loop or parallel face ring from a seed edge of two stable point IDs.

    `mode="loop"` traces forward and backward across regular vertices until returning to the start
    (`closed=True`) or stopping at a pole or boundary (`closed=False`), returning
    `{"mode", "point_ids", "closed"}`. `mode="ring"` crosses opposite edges of adjacent quads, returning
    `{"mode", "edges", "face_ids", "closed"}`. To find the edge, draw the cage with `kata.render(..., look={"cage":
    slot})`: `[116, 117]` is the edge between the points marked 116 and 117.

    >>> from kata import Geometry
    >>> g = Geometry.polygons(
    ...     [[i % 3, i // 3, 0] for i in range(9)],
    ...     [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]],
    ...     4,
    ... )
    >>> trace_loop(g, (3, 4))["point_ids"]
    [3, 4, 5]
    """
    if not isinstance(edge, str) or mode != "loop":
        a, b = _edge_rows(cage, edge)
        return native.trace_loop(_arrays(cage), (a, b), mode)
    line = _rows(cage, [point for pair in selection.edge_ids(cage, edge, label="edge") for point in pair])
    traced = native.trace_loop(_arrays(cage), (line[0], line[1]), mode)
    if len(off := set(cage.point["id"][line].tolist()) - set(traced["point_ids"])):
        msg = f"the line {edge!r} turns off the edge loop it starts on, at point {min(off)}; give one of its edges"
        raise ValueError(msg)
    return traced


@register(id="ring_insert")
def ring_insert(
    cage: Geometry, *, edge: str | Sequence[Point], fraction: float = 0.5
) -> tuple[Geometry, dict[str, Any]]:
    """Insert an edge loop: cut the whole strip of quads that a seed edge crosses, at a fraction along that edge.

    To put a row beside a ridge or a rim, or between two lines, seed with an edge that runs from one to the other. The
    cut goes on through quads to a border or around to its start. Points and lines that were there keep IDs, names and
    places. See also: `densify` for part of a strip, `bevel` for support loops on both sides, `ring_remove`.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> ring_insert(g,edge=(0,1))[1]["after"]["points"]
    6
    """
    return _edit(cage, "ring_insert", edge=_edge_rows(cage, edge), fraction=fraction)


@register(id="ring_remove")
def ring_remove(cage: Geometry, *, vertices: Chain, closed: bool = False) -> tuple[Geometry, dict[str, Any]]:
    """Remove an edge loop: dissolve a line of points between two strips of quads.

    `vertices` is the name of the line, or stable point IDs in order, such as `point_ids` from `trace_loop`.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[x,y,0] for y in range(2) for x in range(3)],[[0,1,4,3],[1,2,5,4]],4)
    >>> ring_remove(g,vertices=[1,4])[1]["after"]["polygons"]
    1
    """
    rows, closed = _chain_rows(cage, vertices, closed=closed)
    return _edit(cage, "ring_remove", vertices=rows, closed=closed)


@register(id="quad_patch")
def quad_patch(sides: Sequence[ArrayLike], *, region: str | None = None) -> tuple[Geometry, dict[str, Any]]:
    """Fill a closed loop of 2..6 ordered XYZ point chains with quads, as a mesh of its own.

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
    normals = native.vertex_normals(patch.point["position"], packing.triangles(patch))[patch.corner["point"]]
    named = {} if region is None else {f"{selection.REGION_PREFIX}{region}": np.ones(len(patch.face["id"]), dtype=bool)}
    return patch.replace(corner={"normal": normals}, face=named), report


@register(id="resample")
def resample(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    count: int,
    closed: bool = False,
    transition: int | None = None,
    all_quad: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Space the points of a line anew by arc length, with `count` of them, and bridge to the rows beside it.

    Names and creases along the line stay where they were along its length, to the nearest new edge.

    A closed loop can place a two-edge transition at an offset on the shorter ring. Set
    `all_quad=True` to emit pure-quad `3:1` step-down transitions for any even edge-count delta
    on open chains or closed loops (rejecting odd-parity mismatches).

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
    )
    result = transfer.respace(cage, result, rows, _rows(result, report["row"]), closed=closed)
    _tell_lines(cage, result, report)
    return result, report


@register(id="densify")
def densify(cage: Geometry, *, edges: Edges, stops: Faces = ()) -> tuple[Geometry, dict[str, Any]]:
    """Add columns of edges: cut strips of quads in half, each from a seed edge, optionally ending at given faces.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> densify(g,edges=[(0,1)])[1]["after"]["polygons"]
    2
    """
    points = _rows(cage, [v for a, b in selection.edge_ids(cage, edges) for v in (a, b)])
    return _edit(cage, "densify", edges=list(batched(points, 2)), stops=_rows(cage, stops, "face"))


@register(id="reroute")
def reroute(cage: Geometry, *, edge: str | Sequence[Point], to: Point) -> tuple[Geometry, dict[str, Any]]:
    """Turn an edge between two faces to another pair of corners, to change where the flow of edges leads.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[0,2,3]])
    >>> reroute(g,edge=(0,2),to=1)[1]["new_edge"]
    [1, 3]
    """
    return _edit(cage, "reroute", edge=_edge_rows(cage, edge), to=_point_row(cage, to))


@register(id="pole_move")
def pole_move(cage: Geometry, *, pole: Point, toward: Point) -> tuple[Geometry, dict[str, Any]]:
    """Move a three- or five-pole to an adjacent regular interior point.

    >>> from kata import Geometry
    >>> from kata.algorithms.topology import reroute
    >>> faces=[[i,i+1,i+8,i+7] for i in range(42) if i%7!=6]
    >>> g=Geometry.polygons([[i%7,i//7,0] for i in range(49)],faces,4)
    >>> rotated,_=reroute(g,edge=(23,24),to=16)
    >>> moved,_=pole_move(rotated,pole=16,toward=9)
    """
    return _edit(cage, "pole_move", pole=_point_row(cage, pole), toward=_point_row(cage, toward))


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


@register(id="roll_in")
def roll_in(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    rings: Sequence[Ring] = (),
    offsets: Sequence[Sequence[Vector]] = (),
    close: bool = False,
    region: str | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Grow new rows of quads from an opening, through rings you draw, and close them off at the end.

    For a mouth cavity behind the lips, an eye socket, a nostril, an ear hole, the hem of a sleeve or a sock, or to
    fill a hole. `vertices` is the whole opening: the name of its line, or stable point IDs in order. Give the shape as

    - `rings`: pairs of a name and a closed curve, in the order in which the surface runs through them. A curve is
      `{"order": [...], "controls": {...}, "closed": True}`, as for `curve_sample` and `surface_loft`. It needs no match
      with the points: each ring starts and turns where it fits the one before best, and points lie on it as on the
      opening, more evenly towards the last. A ring becomes a line of its name, `edge["region/<name>"]`.
    - or `offsets`: rows of XYZ moves away from the opening, one for the whole row, or one for each point if `vertices`
      lists the points.

    `close` lays quads across the last ring, or across the opening itself if there are neither rings nor offsets. The
    opening then needs an even number of points.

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
    if len(rings) and len(offsets):
        msg = "give rings or offsets, not both"
        raise ValueError(msg)
    if not isinstance(vertices[0], int | np.integer) and any(len(row) > 1 for row in offsets):
        msg = (
            f"offsets for each point need to know the order of the points, which the name {vertices!r} does not say; "
            "give vertices=trace_loop(cage, name)['point_ids'] and offsets in that order, or a single vector per row"
        )
        raise ValueError(msg)
    _check_rings(cage, rings)
    warnings: list[str] = []
    if len(rings):
        offsets, warnings = _ring_offsets(cage, rows, rings)
    result, report = _edit(cage, "roll_in", vertices=rows, offsets=offsets, region=region, close=close)
    if folded := report.get("folded_face_ids"):
        warnings.append(
            f"the floor folds over in {len(folded)} of its faces, see folded_face_ids: the ring it closes bends too "
            "far in, or is shut; end on a rounder ring"
        )
    if warnings:
        report["warnings"] = [*report.get("warnings", ()), *warnings]
    for (name, _), ids in zip(rings, report["rows"][1:], strict=False):
        result = transfer.name_line(result, name, transfer.pairs_along(_rows(result, ids), closed=True))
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
    can_stitch, reason = mesh_patch_stitch.probe_auto_stitch(_mesh_tables(cage), _mesh_tables(patch), removed_mask)
    if not can_stitch and has_stitch_opts:
        message = (
            f"cannot auto-stitch patch ({reason}); "
            "pass mode='stitch' or explicit boundary=[(cage_point, patch_point), ...]"
        )
        raise ValueError(message)
    return can_stitch


@register(id="patch_replace")
def patch_replace(  # noqa: PLR0913
    cage: Geometry,
    *,
    faces: Faces,
    patch: Geometry,
    mode: Literal["auto", "stitch", "bridge"] = "auto",
    boundary: Mapping[Point, Point] | Sequence[Sequence[Point]] | None = None,
    uv: Literal["auto", "fit", "patch"] = "auto",
    point_id_start: int | None = None,
    face_id_start: int | None = None,
    all_quad: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Replace a patch of faces with prepared geometry by exact-boundary stitching or bridging.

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
      interior vertices and patch faces. For bilateral parts, mirror `patch` with `mesh.mirror` and
      call `patch_replace` on each side with paired starts (e.g. `3001` / `103001`) so left/right IDs
      stay paired.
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
    if mode not in _PATCH_MODES:
        message = f"mode must be one of {sorted(_PATCH_MODES)}, got {mode!r}"
        raise ValueError(message)
    if uv not in _PATCH_UV_MODES:
        message = f"uv must be one of {sorted(_PATCH_UV_MODES)}, got {uv!r}"
        raise ValueError(message)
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
        )
        report["mode"] = "bridge"
        report["replaced_faces"] = cage.face["id"][replaced].tolist()
        return result, report

    before = native.cage_topology(_arrays(cage))
    options = PatchStitchOptions(
        boundary_pairs=None if boundary is None else _resolve_boundary_pairs(cage, patch, boundary),
        uv_mode=uv,
        point_id_start=point_id_start,
        face_id_start=face_id_start,
        remap_skin_joints=packing.remap_skin_joints,
        synthesize_normals=native.vertex_normals,
    )
    tables, report = mesh_patch_stitch.stitch_patch_tables(
        _mesh_tables(cage), _mesh_tables(patch), removed_mask, options
    )
    result = Geometry(**tables)
    _tell_lines(cage, result, report)
    report |= {
        "before": before,
        "after": native.cage_topology(_arrays(result)),
        "operation": "patch_replace",
        "replaced_faces": cage.face["id"][replaced].tolist(),
    }
    return result, report


@register(id="surface_layer")
def surface_layer(cage: Geometry, *, faces: Faces, offset: Vector, region: str) -> tuple[Geometry, dict[str, Any]]:
    """Copy selected faces into a new region translated by offset.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],range(3))
    >>> surface_layer(g,faces=[0],offset=[0,0,1],region="cap")[1]["after"]["points"]
    6
    """
    return _edit(cage, "surface_layer", polygons=_rows(cage, faces, "face"), offset=offset, region=region)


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


@register(id="subdivide_region")
def subdivide_region(  # noqa: PLR0913
    cage: Geometry,
    *,
    ids: Faces | None = None,
    region: str | None = None,
    mask: ArrayLike | None = None,
    levels: int = 1,
    mode: Literal["3x", "2x"] = "3x",
    smooth: bool = True,
    preserve_boundary: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Locally subdivide selected pure-quad faces with all-quad transition templates and zero T-junctions.

    Select faces via exactly one of `ids` (stable face IDs or names), `region` (`face["region/<name>"]`), or `mask`.
    `mode="3x"` (default) uses parity-free 1-to-3 all-quad templates without expanding the selection.
    With X=0 symmetry in both the cage and selection, paired faces share a template orientation and child
    diagonals. The result removes float32 rounding differences between mirrored points. The tolerance
    for pairing a midline point with itself scales with the cage extent.
    `mode="2x"` uses 1-to-2 templates with minimal dual parity closure so every transition quad remains all-quad.
    `smooth=True` applies Catmull-Clark interior stencils; `preserve_boundary=True` keeps open and selection boundaries
    pinned and linear.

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
    if isinstance(levels, bool) or not isinstance(levels, int) or not (1 <= levels <= _MAX_SUBDIVIDE_LEVELS):
        msg = f"levels must be an integer in 1..={_MAX_SUBDIVIDE_LEVELS}, got {levels!r}"
        raise ValueError(msg)
    if mode not in _SUBDIVIDE_MODES:
        msg = f"mode must be one of {sorted(_SUBDIVIDE_MODES)}, got {mode!r}"
        raise ValueError(msg)
    polygons = _resolve_face_rows(cage, ids=ids, region=region, mask=mask)
    spec = {
        "polygons": polygons,
        "levels": levels,
        "mode": mode,
        "smooth": bool(smooth),
        "preserve_boundary": bool(preserve_boundary),
        "creased_edges": _creased_edges(cage),
    }
    stencil, report = native.subdivide_region(_arrays(cage), spec)
    result, dropped = transfer.apply(cage, stencil)
    report["dropped_attributes"] = dropped
    if dropped:
        report["warnings"].append(f"dropped attributes: {', '.join(dropped)}")
    if report["after"]["pole_sites"] and any(key.startswith("region/") for key in result.face):
        report["after"] = native.cage_topology(_arrays(result))
        report["max_valence"] = report["after"]["max_valence"]
        report["quad_aspect_max"] = report["after"]["quad_aspect_max"]
    return result, report


@register(id="inset")
def inset(
    cage: Geometry,
    faces: Faces,
    *,
    thickness_m: float,
    depth_m: float = 0.0,
    boundary: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Inset or extrude faces, by name or stable ID, with a border of quads around them.

    Set `thickness_m > 0` to offset the rim inward along an even-thickness miter bisector, `depth_m != 0` to
    displace the inset region along its smoothed normal (supporting pure extrude when `thickness_m=0.0`), and
    `boundary=False` to slide along un-inset open mesh boundaries without adding border walls there.

    >>> from kata import Geometry
    >>> g = Geometry.polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], range(4), 4)
    >>> _, r = inset(g, faces=[0], thickness_m=0.2)
    >>> (r["after"]["quad_count"], r["after"]["tri_count"], r["after"]["valid"])
    (5, 0, True)
    """
    thickness = float(thickness_m)
    depth = float(depth_m)
    if not math.isfinite(thickness) or thickness < 0.0:
        msg = "inset thickness_m must be finite and non-negative"
        raise ValueError(msg)
    if not math.isfinite(depth):
        msg = "inset depth_m must be finite"
        raise ValueError(msg)
    return _edit(
        cage,
        "inset",
        polygons=_rows(cage, faces, "face"),
        thickness_m=thickness,
        depth_m=depth,
        boundary=bool(boundary),
    )


@register(id="bevel")
def bevel(
    cage: Geometry,
    *,
    vertices: Chain,
    width_m: float,
    closed: bool = False,
    segments: int = 1,
) -> tuple[Geometry, dict[str, Any]]:
    """Bevel a line of edges into a strip of quads (`segments=1`), or lay a support loop on each side (`segments=2`).

    `vertices` is the name of the line, or point IDs such as `trace_loop(cage, seed_edge)["point_ids"]`. Use
    `segments=1` on closed loops or open lines from border to border; `segments=2` keeps the line in the middle and ends
    it with quads inside the mesh.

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
    width = float(width_m)
    if not math.isfinite(width) or width <= 0.0:
        msg = "bevel width_m must be finite and strictly positive"
        raise ValueError(msg)
    if segments not in (1, 2):
        msg = f"bevel segments must be 1 or 2, got {segments}"
        raise ValueError(msg)
    rows, closed = _chain_rows(cage, vertices, closed=closed)
    return _edit(
        cage,
        "bevel",
        vertices=rows,
        width_m=width,
        closed=bool(closed),
        segments=int(segments),
    )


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


@register(id="crease")
def crease(
    cage: Geometry, *, sharpness: float, edges: Edges = (), vertices: str | Sequence[Point] = ()
) -> tuple[Geometry, dict[str, Any]]:
    """Keep edges or corners sharp under subdivision, or make them smooth again with a sharpness of 0.

    `edges` is a named line, several, or pairs of stable point IDs; `vertices` are landmarks, lines or point IDs. A
    sharpness goes from 0 to 3: 1 leaves a tight round edge, and 3, the most, a hard one.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],range(3))
    >>> crease(g,sharpness=1,vertices=[0])[0].point["corner_sharpness"].tolist()
    [1.0, 0.0, 0.0]
    """
    pairs = checked_int_array(selection.edge_ids(cage, edges), np.dtype(np.uint64), name="edges")
    corner_rows = _rows(cage, vertices)
    if not len(pairs) and not len(vertices):
        msg = "select crease edges or corners"
        raise ValueError(msg)
    result, report = _edit(cage, "crease", sharpness=sharpness)
    if len(pairs):
        cage_edges = result.point["id"][result.edge["point"]]
        lookup = {frozenset(map(int, pair)): i for i, pair in enumerate(cage_edges)}
        values = result.edge.get("crease", np.zeros(len(cage_edges))).copy()
        for edge in pairs.tolist():
            key = frozenset(edge)
            if key not in lookup:
                msg = f"missing cage edge {edge}"
                raise ValueError(msg)
            values[lookup[key]] = sharpness
        result = result.replace(edge={"crease": values})
    if len(vertices):
        corners = result.point.get("corner_sharpness", np.zeros(len(result.point["id"]))).copy()
        corners[corner_rows] = sharpness
        result = result.replace(point={"corner_sharpness": corners})
    report.update(edges=len(pairs), vertices=len(corner_rows), sharpness=sharpness)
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


@register(id="curve_bind")
def curve_bind(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Chain,
    curve: Mapping[str, Any],
    t: Sequence[float] | None = None,
    marks: Mapping[str, Point] | None = None,
    pins: str | Sequence[Point] = (),
    plane: Mapping[str, Any] | None = None,
    divisions: int = 1,
    level: int = 1,
    tolerance_m: float | None = None,
) -> tuple[Geometry, dict[str, Any]]:
    """Bind a directed curve to an ordered point chain and refit its limit samples.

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
        "t": None if t is None else list(map(float, t)),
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
    report = {
        "stations": refined["stations"],
        "marks": refined["marks"],
        "fit": fit_report["fit"],
        "constraints": fit_report["constraints"],
        "dropped_attributes": dropped,
        "before": refined["before"],
        "after": native.cage_topology(_arrays(result)),
    }
    return result, report


@register(id="bridge_loops")
def bridge_loops(  # noqa: PLR0913
    a: Geometry,
    b: Geometry | None = None,
    *,
    loop_a: str | ArrayLike | None = None,
    loop_b: str | ArrayLike | None = None,
    rows: int = 2,
    all_quad: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Connect two open boundary loops on two geometries (or one when `b is None`) with a quad transition strip.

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
        whole_policies=transfer.WHOLE_POLICIES,
    )
    out_tables, report = topo_bridge.bridge_loops_tables(
        _mesh_tables(a), None if b is None else _mesh_tables(b), options
    )
    result = Geometry(**out_tables)
    report["after"] = native.cage_topology(_arrays(result))
    return result, report
