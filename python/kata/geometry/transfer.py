"""Carry geometry attributes through polygon edits using the standard table."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from kata.core import standard
from kata.core.value import Geometry
from kata.kernels.mesh import carry
from kata.kernels.mesh.topology import MeshTables

if TYPE_CHECKING:
    from collections.abc import Mapping

type Array = NDArray[Any]
_EDGE_ARITY = 2
_NO_EDGES = np.empty((0, 2), dtype=np.uint32)
# A value that blends means the same on points and on their corners, such as a tangent, so either can hold it.
_TWIN = {"point": "corner", "corner": "point"}


def rule(element: str, name: str) -> Mapping[str, Any]:
    """What the attribute table says of a column, empty when it does not list it."""
    entry = standard.attribute(standard.GEOMETRY[element], name)
    if entry or element not in _TWIN:
        return entry
    twin = standard.attribute(standard.GEOMETRY[_TWIN[element]], name)
    return twin if twin.get("transfer") in carry.BLENDS and twin.get("space") != "position" else {}


def tables(geometry: Geometry) -> MeshTables:
    """The columns of a geometry with their rules, as the mesh kernels take them."""
    return MeshTables(geometry.point, geometry.corner, geometry.face, geometry.edge, geometry.whole, rule=rule)


def _csr(csr: Mapping[str, Any]) -> carry.Sources:
    return np.asarray(csr["offsets"]), np.asarray(csr["indices"]), np.asarray(csr["weights"])


def _edges(g: Geometry) -> Array:
    if "point" not in g.corner or "size" not in g.face:
        return np.asarray(g.edge.get("point", _NO_EDGES))
    corners, sizes = g.corner["point"], g.face["size"]
    if len(sizes) == 0:
        return _NO_EDGES
    following = np.roll(corners, -1)
    ends = np.cumsum(sizes, dtype=int)
    following[ends - 1] = corners[ends - sizes]
    pairs = np.column_stack((corners, following))
    order = np.argsort(g.point["id"][pairs], axis=1)
    return np.unique(np.take_along_axis(pairs, order, axis=1), axis=0)


def _edge_rows(old: Geometry, g: Geometry, edges: Array, stencil: Mapping[str, Any]) -> list[list[int]]:
    """Rows of the old edges that each edge comes from."""
    lookup = {frozenset(pair): i for i, pair in enumerate(old.point["id"][old.edge.get("point", _NO_EDGES)].tolist())}
    origins = stencil["point_origins"]
    told = {frozenset(pair): [frozenset(of) for of in olds] for pair, olds in stencil.get("edge_origins", ())}
    ids = g.point["id"][edges].tolist()
    given = [
        told.get(frozenset(pair), [frozenset(origins[a] + origins[b])])
        for pair, (a, b) in zip(ids, edges.tolist(), strict=True)
    ]
    return [[lookup[of] for of in olds if of in lookup] for olds in given]


def _ended(values: Array, none: Any) -> Array:
    """A column with one more row at its end, for edges that were not there."""
    return np.append(values, np.full((1, *values.shape[1:]), none, dtype=values.dtype), axis=0)


def _from_edges(values: Array, rows: list[list[int]], none: Any) -> Array:
    """A column of the old edges on the new ones.

    A new edge that comes from several leads from the point where they meet to where that point was before. Two of them
    are one line that turns there and needs no more; a single one goes on along the new edge.
    """
    out = _ended(values, none)[[of[0] if of else -1 for of in rows]]
    for i, of in enumerate(rows):
        if len(of) > 1:
            held = values[of][values[of] != none]
            out[i] = held.max() if len(held) % 2 else none
    return out


def _lines(old: Geometry, g: Geometry, edges: Array, stencil: Mapping[str, Any]) -> dict[str, Array]:
    """Creases, seams, names and the like on the edges, so that a line stays one line.

    Beside the halves of a cut edge, a line runs on where points in it are gone; and where an edge is still there, its
    copies beside it take no name.
    """
    split_cols = [
        (name, values, carry.nothing(rule("edge", name)))
        for name, values in old.edge.items()
        if rule("edge", name).get("transfer") == "edge_split"
    ]
    if not split_cols:
        return {}
    origins, rows = stencil["point_origins"], _edge_rows(old, g, edges, stencil)
    kept, ids = set(g.point["id"].tolist()), g.point["id"][edges]
    before = old.point["id"][old.edge.get("point", _NO_EDGES)].tolist()
    there = {frozenset(pair) for pair in ids.tolist()}
    alone = [
        [row for row in of if frozenset(before[row]) not in there or frozenset(before[row]) == frozenset(pair)]
        for of, pair in zip(rows, ids.tolist(), strict=True)
    ]
    ends: defaultdict[int, list[int]] = defaultdict(list)
    for i, (a, b) in enumerate(edges.tolist()):
        for point in {*origins[a], *origins[b]}:
            ends[point].append(i)
    columns = {}
    for name, values, none in split_cols:
        column = _from_edges(values, alone if name.startswith("region/") else rows, none)
        for value in np.unique(values[values != none]):
            line = [pair for pair, on in zip(before, (values == value).tolist(), strict=True) if on]
            for x, y in _joined_ends(line, kept):
                for i in set(ends[x]) & set(ends[y]):
                    a, b = (set(origins[end]) for end in edges[i])
                    if (x in a and y in b) or (y in a and x in b):
                        column[i] = value
        columns[name] = column
    return columns


def _joined_ends(line: list[list[int]], kept: set[int]) -> list[tuple[int, int]]:
    """Pairs of points that are still there and had only points between them, along the line, that are gone."""
    beside: defaultdict[int, list[int]] = defaultdict(list)
    for a, b in line:
        beside[a].append(b)
        beside[b].append(a)
    pairs = []
    for start in beside.keys() & kept:
        for step in beside[start]:
            last, here = start, step
            while here not in kept and len(beside[here]) == _EDGE_ARITY:
                last, here = here, next(point for point in beside[here] if point != last)
            if here in kept and here > start and last != start:
                pairs.append((start, here))
    return pairs


def _face_corners(g: Geometry) -> list[Array]:
    if not len(g.face["size"]):
        return []
    return list(np.split(g.corner["point"], np.cumsum(g.face["size"])[:-1]))


def _face_triangles(g: Geometry, corners: list[Array]) -> list[Array]:
    pos = g.point["position"]
    return [pos[np.column_stack((np.full(len(f) - 2, f[0]), f[1:-1], f[2:]))].astype(float) for f in corners]


def _project(point: Array, tri: Array) -> tuple[float, Array]:
    # The closest point is either the plane projection or on one of the three edges.
    uv = np.linalg.lstsq((tri[1:] - tri[0]).T, point - tri[0], rcond=None)[0]
    bary = np.r_[1 - uv.sum(), uv]
    if np.any(bary < 0):
        delta = np.roll(tri, -1, axis=0) - tri
        denom = np.sum(delta * delta, axis=1)
        t = np.divide(np.sum((point - tri) * delta, axis=1), denom, out=np.zeros_like(denom), where=denom > 0)
        np.clip(t, 0, 1, out=t)
        candidates = np.diag(1 - t) + np.roll(np.diag(t), 1, axis=1)
        bary = candidates[np.argmin(np.linalg.norm(candidates @ tri - point, axis=1))]
    return float(np.linalg.norm(bary @ tri - point)), bary


def _landmarks(old: Geometry, new: Geometry, parents: list[list[int]]) -> tuple[dict[str, Any], list[str]]:
    old_corners, new_corners = _face_corners(old), _face_corners(new)
    before, after = _face_triangles(old, old_corners), _face_triangles(new, new_corners)
    old_rows = {int(v): i for i, v in enumerate(old.face["id"])}
    new_rows = {int(v): i for i, v in enumerate(new.face["id"])}
    old_point_ids, new_point_ids = old.point["id"], new.point["id"]
    children: defaultdict[int, list[int]] = defaultdict(list)
    for new_i, source in enumerate(parents):
        for old_i in source:
            children[old_i].append(new_i)
    out: dict[str, Any] = {}
    dropped: list[str] = []
    for name, anchor in old.whole["landmarks"].items():
        face = int(anchor["face"])
        if face not in old_rows:
            message = f"landmark {name!r} references face ID {face} not present in source geometry"
            raise ValueError(message)
        row = old_rows[face]
        tri_idx = int(anchor["triangle"])
        if not (0 <= tri_idx < len(before[row])):
            message = f"landmark {name!r} references triangle {tri_idx} out of range for face ID {face}"
            raise ValueError(message)
        if face in new_rows:
            new_row = new_rows[face]
            if np.array_equal(old_point_ids[old_corners[row]], new_point_ids[new_corners[new_row]]):
                out[name] = anchor
                continue
            candidates = list(dict.fromkeys([new_row, *children.get(row, ())]))
        else:
            candidates = list(dict.fromkeys(children.get(row, ())))
        point = np.asarray(anchor["barycentric"], dtype=float) @ before[row][tri_idx]
        hits = [(i, k, _project(point, tri)) for i in candidates for k, tri in enumerate(after[i])]
        if not hits:
            dropped.append(f"whole.landmarks/{name}")
            continue
        i, k, (_, weights) = min(hits, key=lambda hit: hit[2][0])
        out[name] = {"face": int(new.face["id"][i]), "triangle": k, "barycentric": weights.tolist()}
    return out, dropped


def _keep_id(name: str, values: Array, old: Array, new: Array) -> Array:
    rows: dict[int, int] = {}
    for row, (key, item) in enumerate(zip(old.tolist(), values, strict=True)):
        first = rows.setdefault(key, row)
        if first != row and values[first].tobytes() != item.tobytes():
            message = f"point.{name}: split copies of point ID {key} must agree"
            raise ValueError(message)
    result = carry.blank(values, len(new), rule("point", name))
    for row, key in enumerate(new.tolist()):
        if key in rows:
            result[row] = values[rows[key]]
    return result


def apply(old: Geometry, stencil: Mapping[str, Any]) -> tuple[Geometry, list[str]]:
    """Build immutable geometry and identify unsupported columns by element and name."""
    # Offsets and patch placement can move points away from the interpolation of their sources.
    g = Geometry.polygons(
        stencil["positions"],
        stencil["corner_points"],
        stencil["face_sizes"],
        point_ids=stencil["point_ids"],
        face_ids=stencil["face_ids"],
    )
    parents = stencil["face_parents"]
    sources = {
        "point": _csr(stencil["point_sources"]),
        "corner": _csr(stencil["corner_sources"]),
        "face": carry.sources([[(p, 1.0) for p in row] for row in parents]),
    }
    edges = _edges(g)
    changes: dict[str, dict[str, Any]] = {key: {} for key in standard.GEOMETRY}
    changes["edge"]["point"] = edges
    dropped = []
    for level, dest in changes.items():
        for name, values in getattr(old, level).items():
            spec = rule(level, name)
            transfer = spec.get("transfer", "drop")
            if transfer == "drop":
                dropped.append(f"{level}.{name}")
            elif transfer in ("keep", "slot"):
                dest[name] = values
            elif name == "landmarks":
                kept_marks, dropped_marks = _landmarks(old, g, parents)
                if kept_marks or not old.whole["landmarks"]:
                    dest[name] = kept_marks
                dropped.extend(dropped_marks)
            elif transfer == "weights":
                dest.update(carry.skin(getattr(old, level), sources[level]) if name not in dest else {})
            elif transfer == "keep_id":
                dest[name] = _keep_id(name, values, old.point["id"], g.point["id"])
            elif transfer not in ("derive", "topology", "edge_split") and name != "position":
                dest[name] = carry.sample(values, sources[level], spec)
    changes["edge"] |= _lines(old, g, edges, stencil)
    _region(changes["face"], stencil["new_region"], len(parents))
    return g.replace(**changes), sorted(dropped)


def pairs_along(rows: Any, *, closed: bool) -> Array:
    """The edges `(E, 2)` that join point rows in order, and the last to the first when closed."""
    return np.column_stack([rows, np.roll(rows, -1)])[: len(rows) if closed else -1]


def respace(old: Geometry, new: Geometry, rows: list[int], spaced: list[int], *, closed: bool) -> Geometry:
    """`new` with the edge columns along a line that got new points, each edge as the old one at its middle was."""
    if "point" not in old.edge:
        return new
    before, after = pairs_along(rows, closed=closed), pairs_along(spaced, closed=closed)
    at = old.point["position"].astype(np.float64)
    ends = np.cumsum(np.linalg.norm(at[before[:, 1]] - at[before[:, 0]], axis=1))
    middles = (np.arange(len(after)) + 0.5) / len(after) * ends[-1]
    source = before[np.searchsorted(ends, middles).clip(max=len(before) - 1)]
    known = {frozenset(pair): i for i, pair in enumerate(old.edge["point"].tolist())}
    here = {frozenset(pair): i for i, pair in enumerate(new.edge["point"].tolist())}
    to = [here[frozenset(pair)] for pair in after.tolist()]
    edge = {}
    for name in old.edge.keys() & new.edge.keys() - {"point"}:
        column = new.edge[name].copy()
        column[to] = _ended(old.edge[name], carry.nothing(rule("edge", name)))[
            [known.get(frozenset(pair), -1) for pair in source.tolist()]
        ]
        edge[name] = column
    return new.replace(edge=edge)


def list_edges(g: Geometry, pairs: list[list[int]]) -> dict[str, Array]:
    """The edge columns with these pairs of point rows in the list too. An edge that was not there has no values."""
    table = g.edge.get("point", _NO_EDGES)
    listed = {frozenset(pair) for pair in table.tolist()}
    fresh = []
    for pair in pairs:
        if frozenset(pair) not in listed:
            listed.add(frozenset(pair))
            fresh.append(pair)
    columns = {
        name: np.concatenate([values, carry.blank(values, len(fresh), rule("edge", name))])
        for name, values in g.edge.items()
    }
    return {**columns, "point": np.concatenate([table, np.array(fresh, dtype=np.uint32).reshape(-1, 2)])}


def name_line(g: Geometry, name: str, pairs: Array, *, add: bool = False) -> Geometry:
    """Write `edge["region/<name>"]` on these edges, given as pairs of point rows. `add` keeps what the name had."""
    ids = g.point["id"]
    there = {frozenset(pair) for pair in _edges(g).tolist()}
    for pair in pairs.tolist():
        if frozenset(pair) not in there:
            message = f"no edge between points {int(ids[pair[0]])} and {int(ids[pair[1]])}; a line follows the edges"
            raise ValueError(message)
    columns = list_edges(g, pairs.tolist())
    line = {frozenset(pair) for pair in pairs.tolist()}
    key = f"region/{name}"
    mask = np.array([frozenset(pair) in line for pair in columns["point"].tolist()], dtype=bool)
    if add and key in columns:
        mask |= columns[key].astype(bool)
    return g.replace(edge={**columns, key: mask})


def _region(faces: dict[str, Any], region_spec: tuple[str, int] | None, count: int) -> None:
    if region_spec:
        region, first = region_spec
        key = f"region/{region}"
        if key in faces:
            msg = f"choose a new region instead of {region}"
            raise ValueError(msg)
        for name, mask in faces.items():
            if name.startswith("region/"):
                mask[first:] = False
        faces[key] = np.arange(count) >= first
