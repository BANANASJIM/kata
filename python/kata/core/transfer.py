"""Carry geometry attributes through polygon edits using the standard table."""

import itertools
from collections import defaultdict
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kata.core import standard
from kata.core.value import Geometry

POINT_RULES = MappingProxyType(standard.GEOMETRY["point"])
WHOLE_POLICIES = MappingProxyType(
    {key: spec["merge"] for key, spec in standard.GEOMETRY["whole"].items() if "merge" in spec}
)

type Array = NDArray[Any]
type Sources = tuple[Array, Array, Array]
_NDIM_2D = 2
_EDGE_ARITY = 2
_TANGENT4_WIDTH = 4
_NO_EDGES = np.empty((0, 2), dtype=np.uint32)


def _sources(csr: Mapping[str, Any]) -> Sources:
    return _arrays(csr["offsets"], csr["indices"], csr["weights"])


def _arrays(offsets: Any, indices: Any, weights: Any) -> Sources:
    return np.asarray(offsets), np.asarray(indices), np.asarray(weights)


def _linear(values: Array, sources: Sources) -> Array:
    offsets, indices, weights = sources
    starts = offsets[:-1]
    weights = weights.astype(np.float64, copy=False)
    samples = values[indices]
    shape = (-1,) + (1,) * (values.ndim - 1)
    out = np.add.reduceat(samples * weights.reshape(shape), starts, axis=0)
    # Only convex stencils interpolate. Signed stencils can deliberately extrapolate.
    total = np.add.reduceat(weights, starts)
    convex = ((total > 0) & (np.minimum.reduceat(weights, starts) >= 0)).reshape(shape)
    np.divide(out, total.reshape(shape), out=out, where=convex)
    low = np.minimum.reduceat(samples, starts, axis=0)
    high = np.maximum.reduceat(samples, starts, axis=0)
    np.clip(out, low, high, out=out, where=convex)
    return out


def _sample(values: Array, sources: Sources, spec: Mapping[str, Any]) -> Array:
    offsets, indices, weights = sources
    rule = spec["transfer"]
    if rule in ("linear", "linear_in_island"):
        out = _linear(values, sources)
        unit = spec.get("unit")
        if unit == "xyz" and out.ndim == _NDIM_2D and out.shape[1] >= _TANGENT4_WIDTH:
            xyz = out[:, :3]
            lengths = np.linalg.norm(xyz, axis=1, keepdims=True)
            np.divide(xyz, lengths, out=xyz, where=lengths != 0)
            out[:, 3] = np.where(out[:, 3] < 0.0, -1.0, 1.0)
        elif unit:
            lengths = np.linalg.norm(out, axis=1, keepdims=True)
            np.divide(out, lengths, out=out, where=lengths != 0)
        return out
    result = []
    for a, b in itertools.pairwise(offsets):
        if rule == "nearest":
            result.append(values[indices[a + np.argmax(weights[a:b])]])
        else:
            votes: defaultdict[Any, float] = defaultdict(float)
            for i, w in zip(indices[a:b], weights[a:b], strict=True):
                votes[values[i]] += w
            result.append(max(votes, key=votes.__getitem__))
    return np.asarray(result, dtype=values.dtype)


def _skin(point: Mapping[str, Any], sources: Sources) -> dict[str, Array]:
    offsets, indices, weights = sources
    width = point["skin_joint"].shape[1]
    joints = np.zeros((len(offsets) - 1, width), dtype=np.uint16)
    amounts = np.zeros(joints.shape, dtype=np.float32)
    for row, (a, b) in enumerate(itertools.pairwise(offsets)):
        totals: defaultdict[int, float] = defaultdict(float)
        for i, w in zip(indices[a:b], weights[a:b], strict=True):
            for j, t in zip(point["skin_joint"][i], point["skin_weight"][i], strict=True):
                contrib = float(w) * float(t)
                if contrib > 0.0:
                    totals[int(j)] += contrib
        for k, (joint, weight) in enumerate(sorted(totals.items(), key=lambda pair: -pair[1])[:width]):
            joints[row, k] = joint
            amounts[row, k] = weight
    sums = amounts.sum(axis=1, keepdims=True)
    np.divide(amounts, sums, out=amounts, where=sums != 0)
    return {"skin_joint": joints, "skin_weight": amounts}


def _edges(g: Geometry) -> Array:
    corners, sizes = g.corner["point"], g.face["size"]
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


def _from_edges(values: Array, rows: list[list[int]]) -> Array:
    """A column of the old edges on the new ones.

    A new edge that comes from several leads from the point where they meet to where that point was before. Two of them
    are one line that turns there and needs no more; a single one goes on along the new edge.
    """
    out = np.append(values, 0)[[of[0] if of else -1 for of in rows]]
    for i, of in enumerate(rows):
        if len(of) > 1:
            held = values[of][values[of] != 0]
            out[i] = held.max() if len(held) % 2 else 0
    return out


def _lines(old: Geometry, g: Geometry, edges: Array, stencil: Mapping[str, Any]) -> dict[str, Array]:
    """Creases, seams, names and the like on the edges, so that a line stays one line.

    Beside the halves of a cut edge, a line runs on where points in it are gone; and where an edge is still there, its
    copies beside it take no name.
    """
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
    for name, values in old.edge.items():
        if standard.attribute(standard.GEOMETRY["edge"], name).get("transfer") != "edge_split":
            continue
        column = _from_edges(values, alone if name.startswith("region/") else rows)
        for value in np.unique(values[values != 0]):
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


def _triangles(g: Geometry) -> list[Array]:
    faces = np.split(g.corner["point"], np.cumsum(g.face["size"])[:-1])
    return [
        g.point["position"][np.column_stack((np.full(len(f) - 2, f[0]), f[1:-1], f[2:]))].astype(float) for f in faces
    ]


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


def _landmarks(old: Geometry, new: Geometry, parents: list[list[int]]) -> dict[str, Any]:
    before, after = _triangles(old), _triangles(new)
    rows = {int(v): i for i, v in enumerate(old.face["id"])}
    kept = set(map(int, new.face["id"]))
    out = {}
    for name, anchor in old.whole["landmarks"].items():
        face = anchor["face"]
        if face in kept:
            out[name] = anchor
            continue
        row = rows[face]
        point = anchor["barycentric"] @ before[row][anchor["triangle"]]
        hits = (
            (i, k, _project(point, tri))
            for i, source in enumerate(parents)
            if row in source
            for k, tri in enumerate(after[i])
        )
        i, k, (_, weights) = min(hits, key=lambda hit: hit[2][0])
        out[name] = {"face": int(new.face["id"][i]), "triangle": k, "barycentric": weights.tolist()}
    return out


def _keep_id(name: str, values: Array, old: Array, new: Array) -> Array:
    rows: dict[int, int] = {}
    for row, (key, item) in enumerate(zip(old.tolist(), values, strict=True)):
        first = rows.setdefault(key, row)
        if first != row and values[first].tobytes() != item.tobytes():
            message = f"point.{name}: split copies of point ID {key} must agree"
            raise ValueError(message)
    result = np.zeros((len(new), *values.shape[1:]), dtype=values.dtype)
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
    flat = [p for row in parents for p in row]
    sources = {
        "point": _sources(stencil["point_sources"]),
        "corner": _sources(stencil["corner_sources"]),
        "face": _arrays(np.cumsum([0, *map(len, parents)]), flat, np.ones(len(flat))),
    }
    edges = _edges(g)
    changes: dict[str, dict[str, Any]] = {key: {} for key in standard.GEOMETRY}
    changes["edge"]["point"] = edges
    dropped = []
    for level, table in standard.GEOMETRY.items():
        dest = changes[level]
        for name, values in getattr(old, level).items():
            spec = standard.attribute(table, name)
            rule = spec.get("transfer", "drop")
            if rule == "drop":
                dropped.append(f"{level}.{name}")
            elif rule in ("keep", "slot"):
                dest[name] = values
            elif rule == "derive" and name == "landmarks":
                dest[name] = _landmarks(old, g, parents)
            elif rule == "weights" and name not in dest:
                dest.update(_skin(old.point, sources[level]))
            elif rule == "keep_id":
                dest[name] = _keep_id(name, values, old.point["id"], g.point["id"])
            elif rule in ("linear", "linear_in_island", "nearest", "majority") and name != "position":
                dest[name] = _sample(values, sources[level], spec)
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
        column[to] = np.append(old.edge[name], 0)[[known.get(frozenset(pair), -1) for pair in source.tolist()]]
        edge[name] = column
    return new.replace(edge=edge)


def name_line(g: Geometry, name: str, pairs: Array, *, add: bool = False) -> Geometry:
    """Write `edge["region/<name>"]` on these edges, given as pairs of point rows. `add` keeps what the name had."""
    ids = g.point["id"]
    there = {frozenset(pair) for pair in _edges(g).tolist()}
    table = g.edge.get("point", np.empty((0, 2), dtype=np.uint32))
    rows = {frozenset(pair): i for i, pair in enumerate(table.tolist())}
    fresh = []
    for pair in pairs.tolist():
        if frozenset(pair) not in there:
            message = f"no edge between points {int(ids[pair[0]])} and {int(ids[pair[1]])}; a line follows the edges"
            raise ValueError(message)
        if frozenset(pair) not in rows:
            rows[frozenset(pair)] = len(rows)
            fresh.append(pair)
    edge = {
        key: np.concatenate([column, np.zeros((len(fresh), *column.shape[1:]), dtype=column.dtype)])
        for key, column in g.edge.items()
    }
    edge["point"] = np.concatenate([table, np.array(fresh, dtype=np.uint32).reshape(-1, 2)])
    key = f"region/{name}"
    mask = edge[key].astype(bool) if add and key in edge else np.zeros(len(rows), dtype=bool)
    mask[[rows[frozenset(pair)] for pair in pairs.tolist()]] = True
    return g.replace(edge={**edge, key: mask})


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
