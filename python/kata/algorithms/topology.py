"""Polygon cage queries and edits addressed by stable point and face IDs."""

import math
from collections.abc import Iterable, Mapping, Sequence
from itertools import batched
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from kata.core import packing, selection, transfer
from kata.core.algorithm import query, register
from kata.core.value import Geometry
from kata.kernels import native

type Edge = tuple[int, int]
type Vector = Sequence[float]
_EDGE_ARITY = 2
_MAX_SUBDIVIDE_LEVELS = 3
_SUBDIVIDE_MODES = frozenset({"3x", "2x"})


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


def _rows(cage: Geometry, ids: Iterable[int], level: str = "point") -> list[int]:
    lookup = packing.rows_by_id(getattr(cage, level)["id"])
    try:
        return [lookup[int(v)][-1] for v in ids]
    except KeyError as error:
        msg = f"unknown {level} ID {error.args[0]}"
        raise ValueError(msg) from error


def _edit(cage: Geometry, name: str, **params: Any) -> tuple[Geometry, dict[str, Any]]:
    stencil, report = native.topology_edit(_arrays(cage), name, params)
    result, report["dropped_attributes"] = transfer.apply(cage, stencil)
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
def trace_loop(cage: Geometry, edge: Sequence[int], mode: Literal["loop", "ring"] = "loop") -> dict[str, Any]:
    """Trace a quad edge loop or parallel face ring from a seed edge of two stable point IDs.

    `mode="loop"` traces forward and backward across regular vertices until returning to the start
    (`closed=True`) or stopping at a pole or boundary (`closed=False`), returning
    `{"mode", "point_ids", "closed"}`. `mode="ring"` crosses opposite edges of adjacent quads, returning
    `{"mode", "edges", "face_ids", "closed"}`. To find the edge, draw the cage with `kata.render(..., look={"cage":
    slot})`: the edge between the numbers 116 and 117 is `cage.point["id"][[116, 117]]`.

    >>> from kata import Geometry
    >>> g = Geometry.polygons(
    ...     [[i % 3, i // 3, 0] for i in range(9)],
    ...     [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]],
    ...     4,
    ... )
    >>> trace_loop(g, (3, 4))["point_ids"]
    [3, 4, 5]
    """
    if isinstance(edge, str | bytes):
        msg = f"edge must be a 2-element sequence of point IDs, got {edge!r}"
        raise TypeError(msg)
    pair = list(edge)
    if len(pair) != _EDGE_ARITY:
        msg = f"edge must contain exactly {_EDGE_ARITY} point IDs, got {len(pair)}"
        raise ValueError(msg)
    rows = _rows(cage, pair)
    return native.trace_loop(_arrays(cage), (rows[0], rows[1]), mode)


@register(id="ring_insert")
def ring_insert(cage: Geometry, *, edge: Edge, fraction: float = 0.5) -> tuple[Geometry, dict[str, Any]]:
    """Split a quad strip at a fraction along the directed seed edge.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> ring_insert(g,edge=(0,1))[1]["after"]["points"]
    6
    """
    return _edit(cage, "ring_insert", edge=_rows(cage, edge), fraction=fraction)


@register(id="ring_remove")
def ring_remove(cage: Geometry, *, vertices: Sequence[int], closed: bool = False) -> tuple[Geometry, dict[str, Any]]:
    """Dissolve an ordered point chain between two quad strips.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[x,y,0] for y in range(2) for x in range(3)],[[0,1,4,3],[1,2,5,4]],4)
    >>> ring_remove(g,vertices=[1,4])[1]["after"]["polygons"]
    1
    """
    return _edit(cage, "ring_remove", vertices=_rows(cage, vertices), closed=closed)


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
    mesh, report = native.quad_patch(sides)
    patch = packing.to_geometry(mesh)
    normals = native.vertex_normals(patch.point["position"], packing.triangles(patch))[patch.corner["point"]]
    named = {} if region is None else {f"region/{region}": np.ones(len(patch.face["id"]), dtype=bool)}
    return patch.replace(corner={"normal": normals}, face=named), report


@register(id="resample")
def resample(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Sequence[int],
    count: int,
    closed: bool = False,
    transition: int | None = None,
    all_quad: bool = False,
) -> tuple[Geometry, dict[str, Any]]:
    """Space samples by arc length, with optional closed transitions or all-quad step-down strips.

    A closed loop can place a two-edge transition at an offset on the shorter ring. Set
    `all_quad=True` to emit pure-quad `3:1` step-down transitions for any even edge-count delta
    on open chains or closed loops (rejecting odd-parity mismatches).

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> len(resample(g,vertices=[0,1],count=3)[1]["row"])
    3
    """
    return _edit(
        cage,
        "resample",
        vertices=_rows(cage, vertices),
        count=count,
        closed=closed,
        transition=transition,
        all_quad=all_quad,
    )


@register(id="densify")
def densify(cage: Geometry, *, edges: Sequence[Edge], stops: Sequence[int] = ()) -> tuple[Geometry, dict[str, Any]]:
    """Cut nonoverlapping strips, optionally terminating at specified face IDs.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> densify(g,edges=[(0,1)])[1]["after"]["polygons"]
    2
    """
    points = _rows(cage, (v for a, b in edges for v in (a, b)))
    return _edit(cage, "densify", edges=list(batched(points, 2)), stops=_rows(cage, stops, "face"))


@register(id="reroute")
def reroute(cage: Geometry, *, edge: Edge, to: int) -> tuple[Geometry, dict[str, Any]]:
    """Rotate a shared edge to a new endpoint on a triangle or quad pair.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[0,2,3]])
    >>> reroute(g,edge=(0,2),to=1)[1]["new_edge"]
    [1, 3]
    """
    return _edit(cage, "reroute", edge=_rows(cage, edge), to=_rows(cage, [to])[0])


@register(id="pole_move")
def pole_move(cage: Geometry, *, pole: int, toward: int) -> tuple[Geometry, dict[str, Any]]:
    """Move a three- or five-pole to an adjacent regular interior point.

    >>> from kata import Geometry
    >>> from kata.algorithms.topology import reroute
    >>> faces=[[i,i+1,i+8,i+7] for i in range(42) if i%7!=6]
    >>> g=Geometry.polygons([[i%7,i//7,0] for i in range(49)],faces,4)
    >>> rotated,_=reroute(g,edge=(23,24),to=16)
    >>> moved,_=pole_move(rotated,pole=16,toward=9)
    """
    a, b = _rows(cage, [pole, toward])
    return _edit(cage, "pole_move", pole=a, toward=b)


@register(id="roll_in")
def roll_in(
    cage: Geometry, *, vertices: Sequence[int], offsets: Sequence[Sequence[Vector]], region: str | None = None
) -> tuple[Geometry, dict[str, Any]]:
    """Extend a boundary loop by rows of offsets from the original points, one vector per row or point.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],range(4),4)
    >>> roll_in(g,vertices=[0,1,2,3],offsets=[[[0,0,1]]])[1]["after"]["points"]
    8
    """
    return _edit(cage, "roll_in", vertices=_rows(cage, vertices), offsets=offsets, region=region)


@register(id="patch_replace")
def patch_replace(
    cage: Geometry, *, faces: Sequence[int], patch: Geometry, all_quad: bool = True
) -> tuple[Geometry, dict[str, Any]]:
    """Replace selected face IDs with the patch polygons and bridge the two boundaries.

    With `all_quad=True` (default), even-parity unequal boundary counts bridge with pure-quad
    `3:1` step-down transitions and odd-parity mismatches raise `ValueError`. Pass
    `all_quad=False` to allow triangle transitions in the bridge.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[3,0,0],[3,3,0],[0,3,0]],range(4),4)
    >>> p=Geometry.polygons([[1,1,0],[2,1,0],[2,2,0],[1,2,0]],range(4),4)
    >>> patch_replace(g,faces=[0],patch=p)[1]["after"]["polygons"]
    5
    """
    polygons = np.split(patch.corner["point"], np.cumsum(patch.face["size"])[:-1])
    result, report = _edit(
        cage,
        "patch_replace",
        polygons=_rows(cage, faces, "face"),
        positions=patch.point["position"],
        faces=polygons,
        all_quad=all_quad,
    )
    report["replaced_faces"] = list(map(int, faces))
    return result, report


@register(id="surface_layer")
def surface_layer(
    cage: Geometry, *, faces: Sequence[int], offset: Vector, region: str
) -> tuple[Geometry, dict[str, Any]]:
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
    ids: Sequence[int] | None,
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
            ids,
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
    ids: Sequence[int] | None = None,
    region: str | None = None,
    mask: ArrayLike | None = None,
    levels: int = 1,
    mode: Literal["3x", "2x"] = "3x",
    smooth: bool = True,
    preserve_boundary: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Locally subdivide selected pure-quad faces with all-quad transition templates and zero T-junctions.

    Select faces via exactly one of `ids` (stable face IDs), `region` (`face["region/<name>"]`), or boolean `mask`.
    `mode="3x"` (default) uses parity-free 1-to-3 all-quad templates with zero selection expansion on any selection;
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
    faces: Sequence[int],
    *,
    thickness_m: float,
    depth_m: float = 0.0,
    boundary: bool = True,
) -> tuple[Geometry, dict[str, Any]]:
    """Inset or extrude a selected face region with all-quad border walls and per-sector manifold splitting.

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
    vertices: Sequence[int],
    width_m: float,
    closed: bool = False,
    segments: int = 1,
) -> tuple[Geometry, dict[str, Any]]:
    """Bevel an ordered interior edge chain into an all-quad strip (`segments=1`) or dual support loops (`segments=2`).

    Compatible with `trace_loop(cage, seed_edge)["point_ids"]`. Use `segments=1` on closed loops or
    boundary-to-boundary open chains; use `segments=2` to preserve the center chain and add all-quad kite
    terminations at interior endpoints.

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
    return _edit(
        cage,
        "bevel",
        vertices=_rows(cage, vertices),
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
    cage: Geometry, *, sharpness: float, edges: Sequence[Edge] = (), vertices: Sequence[int] = ()
) -> tuple[Geometry, dict[str, Any]]:
    """Set subdivision sharpness on edges and point corners, using zero to clear it.

    >>> from kata import Geometry
    >>> g=Geometry.polygons([[0,0,0],[1,0,0],[0,1,0]],range(3))
    >>> crease(g,sharpness=1,vertices=[0])[0].point["corner_sharpness"].tolist()
    [1.0, 0.0, 0.0]
    """
    if not len(edges) and not len(vertices):
        msg = "select crease edges or corners"
        raise ValueError(msg)
    result, report = _edit(cage, "crease", sharpness=sharpness)
    if len(edges):
        pairs = result.point["id"][result.edge["point"]]
        lookup = {frozenset(map(int, pair)): i for i, pair in enumerate(pairs)}
        values = result.edge.get("crease", np.zeros(len(pairs))).copy()
        for edge in edges:
            key = frozenset(map(int, edge))
            if key not in lookup:
                msg = f"missing cage edge {edge}"
                raise ValueError(msg)
            values[lookup[key]] = sharpness
        result = result.replace(edge={"crease": values})
    if len(vertices):
        corners = result.point.get("corner_sharpness", np.zeros(len(result.point["id"]))).copy()
        corners[_rows(cage, vertices)] = sharpness
        result = result.replace(point={"corner_sharpness": corners})
    report.update(edges=len(edges), vertices=len(vertices), sharpness=sharpness)
    return result, report


@register(id="curve_bind")
def curve_bind(  # noqa: PLR0913
    cage: Geometry,
    *,
    vertices: Sequence[int],
    curve: Mapping[str, Any],
    t: Sequence[float] | None = None,
    marks: Mapping[str, int] | None = None,
    pins: Sequence[int] = (),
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
    spec: dict[str, Any] = {
        "vertices": list(map(int, vertices)),
        "t": None if t is None else list(map(float, t)),
        "marks": {} if marks is None else {str(name): int(pid) for name, pid in marks.items()},
        "pins": list(map(int, pins)),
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
