"""Carry geometry attributes through polygon edits using the standard table."""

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
    n_rows = len(offsets) - 1
    if n_rows <= 0:
        return np.empty((0, *values.shape[1:]), dtype=np.float64)
    counts = np.diff(offsets)
    nonempty = counts > 0
    if not np.any(nonempty):
        return np.zeros((n_rows, *values.shape[1:]), dtype=np.float64)
    base, end = int(offsets[0]), int(offsets[-1])
    active_weights = weights[base:end].astype(np.float64, copy=False)
    samples = values[indices[base:end]]
    shape = (-1,) + (1,) * (values.ndim - 1)
    active_starts = offsets[:-1][nonempty] - base
    reduced = np.add.reduceat(samples * active_weights.reshape(shape), active_starts, axis=0)
    # Only convex stencils interpolate. Signed stencils can deliberately extrapolate.
    total = np.add.reduceat(active_weights, active_starts)
    convex = ((total > 0) & (np.minimum.reduceat(active_weights, active_starts) >= 0)).reshape(shape)
    np.divide(reduced, total.reshape(shape), out=reduced, where=convex)
    low = np.minimum.reduceat(samples, active_starts, axis=0)
    high = np.maximum.reduceat(samples, active_starts, axis=0)
    np.clip(reduced, low, high, out=reduced, where=convex)
    if np.all(nonempty):
        return reduced
    out = np.zeros((n_rows, *values.shape[1:]), dtype=np.float64)
    out[nonempty] = reduced
    return out


def _sample_nearest(values: Array, offsets: Array, indices: Array, weights: Array) -> Array:
    n_rows = len(offsets) - 1
    if n_rows <= 0:
        return np.empty((0, *values.shape[1:]), dtype=values.dtype)
    counts = np.diff(offsets)
    if np.all(counts == 1):
        return np.asarray(values[indices[offsets[:-1]]], dtype=values.dtype)
    nonempty = counts > 0
    if not np.any(nonempty):
        return np.zeros((n_rows, *values.shape[1:]), dtype=values.dtype)
    base, end = int(offsets[0]), int(offsets[-1])
    w_active = weights[base:end]
    active_starts = offsets[:-1][nonempty] - base
    active_counts = counts[nonempty]
    row_max = np.maximum.reduceat(w_active, active_starts)
    is_max = (w_active == np.repeat(row_max, active_counts)) | np.isnan(w_active)
    pos = np.arange(len(w_active), dtype=np.intp)
    first_max = np.minimum.reduceat(np.where(is_max, pos, len(w_active)), active_starts)
    chosen = values[indices[base + first_max]]
    if np.all(nonempty):
        return np.asarray(chosen, dtype=values.dtype)
    out = np.zeros((n_rows, *values.shape[1:]), dtype=values.dtype)
    out[nonempty] = chosen
    return out


def _sample_majority(values: Array, offsets: Array, indices: Array, weights: Array) -> Array:
    n_rows = len(offsets) - 1
    if n_rows <= 0:
        return np.empty((0, *values.shape[1:]), dtype=values.dtype)
    counts = np.diff(offsets)
    if np.all(counts == 1):
        return np.asarray(values[indices[offsets[:-1]]], dtype=values.dtype)
    nonempty = counts > 0
    if not np.any(nonempty):
        return np.zeros((n_rows, *values.shape[1:]), dtype=values.dtype)
    base, end = int(offsets[0]), int(offsets[-1])
    active_starts = offsets[:-1][nonempty] - base
    v_active = values[indices[base:end]]
    if values.dtype == np.bool_ and values.ndim == 1:
        w_active = weights[base:end].astype(np.float64, copy=False)
        true_w = np.add.reduceat(np.where(v_active, w_active, 0.0), active_starts)
        false_w = np.add.reduceat(np.where(v_active, 0.0, w_active), active_starts)
        has_true = np.logical_or.reduceat(v_active, active_starts)
        has_false = np.logical_or.reduceat(~v_active, active_starts)
        first_v = v_active[active_starts]
        both = has_true & has_false
        chosen = np.where(
            both,
            np.where(first_v, ~(false_w > true_w), true_w > false_w),
            first_v,
        )
        if np.all(nonempty):
            return chosen
        out = np.zeros(n_rows, dtype=np.bool_)
        out[nonempty] = chosen
        return out
    out = np.zeros((n_rows, *values.shape[1:]), dtype=values.dtype)
    active_rows = np.flatnonzero(nonempty)
    if values.ndim == 1 and values.dtype.kind in "biuf":
        low = np.minimum.reduceat(v_active, active_starts)
        high = np.maximum.reduceat(v_active, active_starts)
        uniform = low == high
        out[active_rows[uniform]] = low[uniform]
        mixed_rows = active_rows[~uniform]
    else:
        mixed_rows = active_rows
    for row in mixed_rows.tolist():
        a, b = int(offsets[row]), int(offsets[row + 1])
        votes: defaultdict[Any, float] = defaultdict(float)
        for i, w in zip(indices[a:b].tolist(), weights[a:b].tolist(), strict=True):
            votes[values[i]] += w
        out[row] = max(votes, key=votes.__getitem__)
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
    if rule == "nearest":
        return _sample_nearest(values, offsets, indices, weights)
    return _sample_majority(values, offsets, indices, weights)


def _skin(point: Mapping[str, Any], sources: Sources) -> dict[str, Array]:
    offsets, indices, weights = sources
    n_rows = len(offsets) - 1
    skin_joint = point["skin_joint"]
    skin_weight = point["skin_weight"]
    width = skin_joint.shape[1]
    joints = np.zeros((max(n_rows, 0), width), dtype=np.uint16)
    amounts = np.zeros(joints.shape, dtype=np.float32)
    if n_rows <= 0 or width == 0:
        return {"skin_joint": joints, "skin_weight": amounts}
    counts = np.diff(offsets)
    base, end = int(offsets[0]), int(offsets[-1])
    if end <= base:
        return {"skin_joint": joints, "skin_weight": amounts}
    src_idx = indices[base:end]
    src_w = weights[base:end].astype(np.float64, copy=False)
    row_ids = np.repeat(np.arange(n_rows, dtype=np.intp), counts)
    cand_joints = skin_joint[src_idx].ravel()
    cand_contrib = (skin_weight[src_idx].astype(np.float64) * src_w[:, None]).ravel()
    pos = cand_contrib > 0.0
    if not np.any(pos):
        return {"skin_joint": joints, "skin_weight": amounts}
    r = np.repeat(row_ids, width)[pos]
    j = cand_joints[pos].astype(np.uint64)
    c = cand_contrib[pos]
    # Pack (row, uint16 joint) into uint64 so one sort + reduceat merges duplicate influences.
    keys = (r.astype(np.uint64) << np.uint64(16)) | j
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    sc = c[order]
    change = np.empty(len(sk), dtype=np.bool_)
    change[0] = True
    change[1:] = sk[1:] != sk[:-1]
    group_starts = np.flatnonzero(change)
    uniq_keys = sk[group_starts]
    uniq_totals = np.add.reduceat(sc, group_starts)
    uniq_r = (uniq_keys >> np.uint64(16)).astype(np.intp)
    uniq_j = (uniq_keys & np.uint64(0xFFFF)).astype(np.uint16)

    top_order = np.lexsort((-uniq_totals, uniq_r))
    sr = uniq_r[top_order]
    sj = uniq_j[top_order]
    st = uniq_totals[top_order]
    row_change = np.empty(len(sr), dtype=np.bool_)
    row_change[0] = True
    row_change[1:] = sr[1:] != sr[:-1]
    row_starts = np.flatnonzero(row_change)
    row_lens = np.diff(np.append(row_starts, len(sr)))
    rank = np.arange(len(sr), dtype=np.intp) - np.repeat(row_starts, row_lens)
    keep = rank < width
    joints[sr[keep], rank[keep]] = sj[keep]
    amounts[sr[keep], rank[keep]] = st[keep].astype(np.float32)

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
    split_cols = [
        (name, values)
        for name, values in old.edge.items()
        if standard.attribute(standard.GEOMETRY["edge"], name).get("transfer") == "edge_split"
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
    for name, values in split_cols:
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
                kept_marks, dropped_marks = _landmarks(old, g, parents)
                if kept_marks or not old.whole["landmarks"]:
                    dest[name] = kept_marks
                dropped.extend(dropped_marks)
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
