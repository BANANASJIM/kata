"""Rows for new elements of a mesh, made from old ones by the rule of each column.

A rule is an entry of the attribute table, given as plain data. A column without one goes by its type.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import normals as normals_kernel

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables

    type Array = NDArray[Any]
    type Rule = Mapping[str, Any]
    # For each new row, a run of old rows and their weights: offsets, indices, weights.
    type Sources = tuple[Array, Array, Array]

_TANGENT4_WIDTH = 4


def sources(rows: Sequence[Sequence[tuple[int, float]]]) -> Sources:
    """New rows given as the old rows each comes from, with their weights."""
    flat = np.array([pair for row in rows for pair in row], dtype=np.float64).reshape(-1, 2)
    return np.cumsum([0, *map(len, rows)]), flat[:, 0].astype(np.intp), flat[:, 1]


def copies(rows: Array) -> Sources:
    """New rows that are each a copy of one old row."""
    return np.arange(len(rows) + 1), rows, np.ones(len(rows))


def weighted(weights: Array, rows: Array) -> Sources:
    """New rows given as a matrix of weights with a column for each of these old rows."""
    new, column = np.nonzero(weights)
    return np.searchsorted(new, np.arange(len(weights) + 1)), rows[column], weights[new, column]


def is_uv(name: str) -> bool:
    """Whether a column holds texture coordinates: `uv`, `uv1` and so on."""
    return name == "uv" or (name.startswith("uv") and name[2:].isascii() and name[2:].isdigit())


def nothing(rule: Rule) -> Any:
    """The value of an element that has none in this column."""
    return rule.get("default", rule.get("fill", 0))


def blank(like: Array, count: int, rule: Rule) -> Array:
    """Rows of a column for elements that have no value in it."""
    return np.full((count, *like.shape[1:]), nothing(rule), dtype=like.dtype)


def _linear(samples: Array, weights: Array, starts: Array) -> Array:
    shape = (-1,) + (1,) * (samples.ndim - 1)
    out = np.add.reduceat(samples * weights.reshape(shape), starts, axis=0)
    # Only convex stencils interpolate. Signed stencils can deliberately extrapolate.
    total = np.add.reduceat(weights, starts)
    convex = ((total > 0) & (np.minimum.reduceat(weights, starts) >= 0)).reshape(shape)
    np.divide(out, total.reshape(shape), out=out, where=convex)
    low = np.minimum.reduceat(samples, starts, axis=0)
    high = np.maximum.reduceat(samples, starts, axis=0)
    np.clip(out, low, high, out=out, where=convex)
    return np.asarray(out)


def _majority(samples: Array, weights: Array, starts: Array) -> Array:
    """The value with the most weight in each run, and the first of those that tie."""
    if len(starts) == len(samples):
        return samples
    row = np.repeat(np.arange(len(starts)), np.diff(starts, append=len(samples)))
    value = np.unique(samples, axis=0 if samples.ndim > 1 else None, return_inverse=True)[1].reshape(-1)
    order = np.lexsort((value, row))
    groups = np.flatnonzero((np.diff(row[order], prepend=-1) != 0) | (np.diff(value[order], prepend=-1) != 0))
    votes = np.add.reduceat(weights[order], groups)
    first = order[groups]
    ranked = first[np.lexsort((first, -votes, row[first]))]
    winners: Array = samples[ranked[np.diff(row[ranked], prepend=-1) != 0]]
    return winners


_BLENDS = {"linear": _linear, "linear_in_island": _linear, "majority": _majority}


def sample(values: Array, given: Sources, rule: Rule) -> Array:
    """New rows of one column. A row without sources, or one that only its own ID could give, has no value."""
    offsets, indices, weights = given
    transfer = rule.get("transfer", "linear" if values.dtype.kind == "f" else "majority")
    filled = np.diff(offsets) > 0
    out = blank(values, len(filled), rule)
    if transfer == "keep_id" or not filled.any():
        return out
    base, end = int(offsets[0]), int(offsets[-1])
    rows = _BLENDS[transfer](
        values[indices[base:end]], weights[base:end].astype(np.float64, copy=False), offsets[:-1][filled] - base
    )
    if unit := rule.get("unit"):
        handed = unit == "xyz" and rows.shape[1] >= _TANGENT4_WIDTH
        vectors = rows[:, :3] if handed else rows
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        np.divide(vectors, lengths, out=vectors, where=lengths != 0)
        if handed:
            rows[:, 3] = np.where(rows[:, 3] < 0.0, -1.0, 1.0)
    out[filled] = rows
    return out


def skin(point: Mapping[str, Any], sources: Sources) -> dict[str, Array]:
    """The strongest joints of each new point, with the weights they add up to."""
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


def carried(
    tables: MeshTables, element: str, names: Iterable[str], given: Sources, positions: Array | None = None
) -> dict[str, Array]:
    """New rows of these columns of an element, for which `positions` says where new points are."""
    table: Mapping[str, Array] = getattr(tables, element)
    out: dict[str, Array] = {}
    for name in names:
        rule = tables.rule(element, name)
        if rule.get("transfer") == "weights":
            out |= skin(table, given) if name not in out else {}
        elif rule.get("space") == "position":
            # Another place of the point keeps its distance to where the new point really is.
            apart = table[name].astype(np.float64) - table["position"]
            out[name] = positions + sample(apart, given, rule)
        else:
            out[name] = sample(table[name], given, rule)
    return out


def appended(
    tables: MeshTables, element: str, made: Mapping[str, Array], given: Sources, take: Array | None = None
) -> dict[str, Array]:
    """The columns of an element with new rows after the old: `made` ones as they are, and the others carried.

    `take` lists the carried row that each new element takes, where several share one.
    """
    table: Mapping[str, Array] = getattr(tables, element)
    rows = carried(tables, element, table.keys() - made.keys(), given, made.get("position"))
    if take is not None:
        rows = {name: values[take] for name, values in rows.items()}
    rows |= made
    return {name: np.concatenate([old, np.asarray(rows[name], dtype=old.dtype)]) for name, old in table.items()}


def on_surface(
    tables: MeshTables, element: str, normals: Array, basis: tuple[Array, Array] | None = None
) -> dict[str, Array]:
    """New rows of the columns that follow from the shape of a surface, for elements of it with these `normals`."""
    out: dict[str, Array] = {}
    for name, values in getattr(tables, element).items():
        rule = tables.rule(element, name)
        if rule.get("transform") == "normal" and rule.get("sided"):
            out[name] = normals
        elif rule.get("transform") == "tangent":
            out[name] = normals_kernel.unit_tangents(normals, values.shape[1], basis)
    return out


def joined(value: Any, other: Any, rule: Rule) -> tuple[Any, bool]:
    """What an element has that two become one in, and whether a value was lost."""
    if rule.get("seam") == "max":
        return np.maximum(value, other), False
    if np.all(value == nothing(rule)):
        return other, False
    return value, not (np.all(other == nothing(rule)) or np.array_equal(value, other))
