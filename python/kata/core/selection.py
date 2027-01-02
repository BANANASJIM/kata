"""Stable-ID and name lookup, region mask/triangle queries, and unit point-weight resolution on Geometry values."""

from __future__ import annotations

import difflib
import fnmatch
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, TypeGuard, overload

import numpy as np
from numpy.typing import NDArray  # noqa: TC002 - read to check arguments

from kata.core import packing
from kata.core.packing.topology import TRIANGLE_SIZE
from kata.core.value import is_int_element

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

    from kata.core.value import Geometry


REGION_PREFIX = "region/"
_MISSING_PREVIEW = 8
_POLYLINE_EPS = 1e-12
_EDGE_COLS = 2
_POS_NDIM = 2
_POS_COLS = 3
_MAX_CHAIN_DEGREE = 2
_OPEN_CHAIN_ENDPOINTS = 2
# Weight of one corner in a landmark from which the landmark means that point.
_ON_POINT = 0.99


def match_ids(table_ids: NDArray[Any], wanted: Any) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """Return `(matched_rows, found_mask)` locating `wanted` uint64 IDs inside `table_ids`."""
    wanted_arr = packing.parse_uint64_ids(wanted, name="wanted")
    ids = packing.parse_uint64_ids(table_ids, name="table_ids")
    if len(ids) == 0 or len(wanted_arr) == 0:
        return np.empty(0, dtype=np.intp), np.zeros(len(wanted_arr), dtype=bool)
    order = np.argsort(ids)
    rows = order[np.searchsorted(ids, wanted_arr, sorter=order).clip(max=len(order) - 1)]
    found = ids[rows] == wanted_arr
    return np.asarray(rows[found], dtype=np.intp), np.asarray(found, dtype=bool)


def _require_unique(ids: NDArray[np.uint64], name: str, *, require_unique: bool) -> None:
    if require_unique and len(np.unique(ids)) != len(ids):
        message = f"{name} contains duplicate point IDs"
        raise ValueError(message)


def _lookup_split_ids(
    ids: NDArray[np.uint64],
    raw: Any,
    in_range: NDArray[np.bool_],
    pos_ids: NDArray[np.uint64],
) -> tuple[NDArray[np.intp], list[int]]:
    if len(raw) == 0:
        return np.empty(0, dtype=np.intp), []
    if len(ids) == 0 or not bool(in_range.any()):
        return np.empty(0, dtype=np.intp), [int(item) for item in raw]
    rows, matched = match_ids(ids, pos_ids)
    found = np.zeros(len(raw), dtype=bool)
    found[in_range] = matched
    return rows, [int(item) for item in raw[~found]]


def _missing_ids_message(ids: NDArray[np.uint64], missing: Sequence[int], error_label: str) -> str:
    context = (
        f"geometry has {len(ids)} IDs, range [{int(ids.min())}..{int(ids.max())}]"
        if len(ids) > 0
        else "geometry has 0 IDs"
    )
    return f"unknown {error_label} ID(s): {list(missing[:_MISSING_PREVIEW])} ({context})"


def lookup_ids(  # noqa: PLR0913
    table_ids: NDArray[Any],
    wanted: Any,
    *,
    name: str = "ids",
    label: str | None = None,
    allow_missing: bool = False,
    allow_out_of_range: bool = False,
    allow_empty: bool = True,
    allow_scalar: bool = False,
    require_unique: bool = False,
) -> tuple[NDArray[np.intp], list[int]]:
    """Look up stable uint64 IDs in `table_ids`, returning `(matched_rows, missing_ids)` or raising `ValueError`."""
    ids = packing.parse_uint64_ids(table_ids, name="table_ids")
    if allow_missing and allow_out_of_range:
        raw, in_range, pos_ids = packing.split_uint64_ids(
            wanted, name=name, allow_empty=allow_empty, allow_scalar=allow_scalar
        )
        _require_unique(pos_ids, name, require_unique=require_unique)
        return _lookup_split_ids(ids, raw, in_range, pos_ids)
    pos_ids = packing.parse_uint64_ids(wanted, name=name, allow_empty=allow_empty, allow_scalar=allow_scalar)
    _require_unique(pos_ids, name, require_unique=require_unique)
    if len(pos_ids) == 0:
        return np.empty(0, dtype=np.intp), []
    rows, matched = match_ids(ids, pos_ids)
    if bool(matched.all()):
        return rows, []
    missing = [int(pid) for pid in pos_ids[~matched]]
    if allow_missing:
        return rows, missing
    error_label = name if label is None else label
    raise ValueError(_missing_ids_message(ids, missing, error_label))


def region_names(columns: Iterable[str]) -> list[str]:
    """The names of the `region/*` columns, sorted."""
    return sorted(name.removeprefix(REGION_PREFIX) for name in columns if name.startswith(REGION_PREFIX))


def authored_regions(geometry: Geometry, columns: Iterable[str]) -> list[str]:
    """Region names other than the part tags added by mesh.combine."""
    tags = geometry.whole.get("part_tags", ())
    return [name for name in region_names(columns) if name not in tags]


def did_you_mean(name: str, known: Iterable[str]) -> str:
    """The end of a message about an unknown name: names close to it, or nothing."""
    close = difflib.get_close_matches(name, list(known), n=3)
    return f"; did you mean {' or '.join(map(repr, close))}?" if close else ""


def names_like(patterns: str | Iterable[str], known: Iterable[str]) -> tuple[list[str], list[str]]:
    """The names that any of `patterns` stands for (`tail*.L`), and the patterns that stand for none."""
    given = [patterns] if isinstance(patterns, str) else list(patterns)
    names = list(known)
    found = {pattern: fnmatch.filter(names, pattern) for pattern in given}
    return [name for name in names if any(name in row for row in found.values())], [p for p in given if not found[p]]


def _unknown_region(geometry: Geometry, name: str) -> str:
    known = region_names(geometry.face)
    if f"{REGION_PREFIX}{name}" in geometry.edge:
        return f"{name!r} names a line (an edge region), and faces are needed; available: {known}"
    return f"no region {name!r} in geometry{did_you_mean(name, known)}; available: {known}"


def region_name(name: str, *, label: str = "region") -> str:
    """Normalize a bare or `'region/'`-prefixed region name, rejecting non-strings and empty names."""
    if not isinstance(name, str):
        message = f"{label} must be a str, got {type(name).__name__}"
        raise TypeError(message)
    normalized = name.removeprefix(REGION_PREFIX)
    if not normalized.strip():
        message = f"{label} must be a non-empty region name, got {name!r}"
        raise ValueError(message)
    return normalized


def region_face_mask(geometry: Geometry, region: str, *, strip_prefix: bool = True) -> NDArray[np.bool_]:
    """Return the boolean polygon mask for `face['region/<region>']`, raising on unknown region."""
    if strip_prefix:
        normalized = region_name(region, label="region")
    else:
        if not isinstance(region, str):
            message = f"region must be a str, got {type(region).__name__}"
            raise TypeError(message)
        if not region:
            message = f"region must be a non-empty region name, got {region!r}"
            raise ValueError(message)
        normalized = region
    key = f"{REGION_PREFIX}{normalized}"
    if key not in geometry.face:
        raise ValueError(_unknown_region(geometry, normalized))
    return np.asarray(geometry.face[key], dtype=bool)


def region_triangles(geometry: Geometry, region: str) -> NDArray[np.uint32]:
    """Return fanned triangle indices belonging to `face['region/<region>']`."""
    mask = region_face_mask(geometry, region)
    return np.flatnonzero(mask[packing.triangle_faces(geometry)]).astype(np.uint32)


def region_point_mask(geometry: Geometry, region: str) -> NDArray[np.bool_]:
    """Return a boolean point mask selecting every point incident to a face in `face['region/<region>']`."""
    face_mask = region_face_mask(geometry, region)
    point_mask = np.zeros(len(geometry.point["id"]), dtype=bool)
    if packing.has_faces(geometry):
        corner_mask = np.repeat(face_mask, geometry.face["size"])
        point_mask[geometry.corner["point"][corner_mask]] = True
    return point_mask


def _edge_region_adjacency(
    selected: NDArray[np.intp],
    point_ids: NDArray[np.uint64],
    *,
    region: str,
    label: str,
) -> dict[int, list[int]]:
    n_pts = len(point_ids)
    unique_edges: set[tuple[int, int]] = set()
    for u_raw, v_raw in selected.tolist():
        if not (0 <= u_raw < n_pts and 0 <= v_raw < n_pts):
            message = f"{label}: edge region {region!r} references out-of-range point index ({u_raw}, {v_raw})"
            raise ValueError(message)
        if u_raw == v_raw:
            message = (
                f"{label}: edge region {region!r} contains degenerate self-loop edge on point ID "
                f"{int(point_ids[u_raw])}"
            )
            raise ValueError(message)
        unique_edges.add((u_raw, v_raw) if u_raw < v_raw else (v_raw, u_raw))
    adj: dict[int, list[int]] = {}
    for u, v in unique_edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    for nbrs in adj.values():
        nbrs.sort(key=lambda idx: (int(point_ids[idx]), idx))
    return adj


def _walk_edge_chain(
    adj: dict[int, list[int]],
    point_ids: NDArray[np.uint64],
    *,
    region: str,
    label: str,
) -> tuple[list[int], bool]:
    branched = sorted(
        (v for v, nbrs in adj.items() if len(nbrs) > _MAX_CHAIN_DEGREE),
        key=lambda v: (int(point_ids[v]), v),
    )
    if branched:
        first = branched[0]
        message = (
            f"{label}: edge region {region!r} is branched (point ID {int(point_ids[first])} has degree "
            f"{len(adj[first])}); expected a single unbranched open chain or closed loop"
        )
        raise ValueError(message)

    endpoints = [v for v, nbrs in adj.items() if len(nbrs) == 1]
    if len(endpoints) == _OPEN_CHAIN_ENDPOINTS:
        closed = False
        start = min(endpoints, key=lambda v: (int(point_ids[v]), v))
    elif len(endpoints) == 0:
        closed = True
        start = min(adj, key=lambda v: (int(point_ids[v]), v))
    else:
        message = (
            f"{label}: edge region {region!r} is disconnected ({len(endpoints) // 2} open chains); "
            "expected a single connected open chain or closed loop"
        )
        raise ValueError(message)

    order = [start]
    if closed:
        prev = start
        cur = adj[start][0]
        while cur != start:
            order.append(cur)
            a, b = adj[cur]
            nxt = b if a == prev else a
            prev, cur = cur, nxt
    else:
        prev = -1
        cur = start
        while True:
            nxt_candidates = [v for v in adj[cur] if v != prev]
            if not nxt_candidates:
                break
            prev, cur = cur, nxt_candidates[0]
            order.append(cur)

    if len(order) != len(adj):
        message = (
            f"{label}: edge region {region!r} is disconnected (visited {len(order)} of {len(adj)} vertices); "
            "expected a single connected open chain or closed loop"
        )
        raise ValueError(message)
    return order, closed


def _point_positions_and_ids(geometry: Geometry, *, label: str) -> tuple[NDArray[Any], NDArray[np.uint64]]:
    if "position" not in geometry.point:
        message = f"{label}: target geometry is missing point['position']"
        raise ValueError(message)
    positions = np.asarray(geometry.point["position"])
    if positions.ndim != _POS_NDIM or positions.shape[1] != _POS_COLS:
        message = f"{label}: target geometry point['position'] must have shape (N, 3), got {positions.shape}"
        raise ValueError(message)
    if "id" not in geometry.point:
        return positions, np.arange(len(positions), dtype=np.uint64)
    point_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if point_ids.ndim != 1 or len(point_ids) != len(positions):
        message = (
            f"{label}: target geometry point['id'] shape {point_ids.shape} does not match "
            f"point['position'] length {len(positions)}"
        )
        raise ValueError(message)
    return positions, point_ids


def region_edge_chain(
    geometry: Geometry,
    region: str,
    *,
    label: str = "target_region",
) -> tuple[list[int], bool]:
    """Point rows along `edge['region/<name>']` in order, and whether they close. See `region_edge_polyline`."""
    selected = _region_edges(geometry, region, label=label)
    region = region.removeprefix(REGION_PREFIX)
    _, point_ids = _point_positions_and_ids(geometry, label=label)
    adj = _edge_region_adjacency(selected, point_ids, region=region, label=label)
    return _walk_edge_chain(adj, point_ids, region=region, label=label)


def region_line_or_faces(geometry: Geometry, name: str, *, label: str) -> dict[str, list[int]]:
    """Return a named chain of point rows (repeating the first to close) or selected polygon rows."""
    key = REGION_PREFIX + region_name(name, label=label)
    if key in geometry.face and key not in geometry.edge:
        return {"faces": np.flatnonzero(region_face_mask(geometry, name)).tolist()}
    chain, closed = region_edge_chain(geometry, name, label=label)
    return {"chain": [*chain, chain[0]] if closed else chain}


def _region_edges(geometry: Geometry, region: str, *, label: str) -> NDArray[np.intp]:
    """Point rows `(E, 2)` of the edges in `edge['region/<name>']`."""
    name = region_name(region, label=label)
    key = f"{REGION_PREFIX}{name}"
    if "point" not in geometry.edge or key not in geometry.edge:
        known = region_names(geometry.edge)
        face_hint = f" (note: {name!r} exists as a face region, not an edge region)" if key in geometry.face else ""
        message = (
            f"{label}: no edge region {region!r} in target geometry{face_hint}{did_you_mean(name, known)}; "
            f"available edge regions: {known}. Choose a listed line or name one with mesh.tag_region(..., line=...)"
        )
        raise ValueError(message)

    mask = np.asarray(geometry.edge[key], dtype=bool)
    edge_pts = np.asarray(geometry.edge["point"])
    if mask.ndim != 1 or edge_pts.ndim != _EDGE_COLS or edge_pts.shape != (len(mask), _EDGE_COLS):
        message = f"{label}: edge region {name!r} shape {mask.shape} does not match edge['point'] {edge_pts.shape}"
        raise ValueError(message)

    selected = np.asarray(edge_pts[np.flatnonzero(mask)], dtype=np.intp)
    if len(selected) == 0:
        message = f"{label}: edge region {name!r} has no selected edges"
        raise ValueError(message)
    return selected


def corner_points(geometry: Geometry, faces: NDArray[np.intp]) -> list[NDArray[np.intp]]:
    """The point rows at the corners of each of these rows of faces."""
    sizes = np.asarray(geometry.face["size"], dtype=np.intp)
    first = np.cumsum(sizes) - sizes
    points = np.asarray(geometry.corner["point"], dtype=np.intp)
    return [points[first[face] : first[face] + sizes[face]] for face in faces]


def region_edge_polyline(
    geometry: Geometry,
    region: str,
    *,
    label: str = "target_region",
) -> tuple[NDArray[np.float64], bool]:
    """Extract an ordered `(M, 3)` float64 polyline and `closed` flag from `edge['region/<name>']`.

    Accepts bare `<name>` or `'region/<name>'`. Rejects missing, empty, branched, disconnected,
    non-finite, or zero-length edge regions. Ordering is deterministic by stable `point['id']`.
    """
    order, closed = region_edge_chain(geometry, region, label=label)
    positions, _ = _point_positions_and_ids(geometry, label=label)
    coords = np.asarray(positions[order], dtype=np.float64)
    if not bool(np.isfinite(coords).all()):
        message = f"{label}: edge region {region!r} contains non-finite vertex positions"
        raise ValueError(message)
    diffs = np.diff(coords, axis=0)
    total_len = float(np.linalg.norm(diffs, axis=1).sum())
    if closed:
        total_len += float(np.linalg.norm(coords[0] - coords[-1]))
    if total_len <= _POLYLINE_EPS:
        message = f"{label}: edge region {region!r} has zero total length"
        raise ValueError(message)
    return coords, closed


def has_names(given: Any) -> bool:
    """Whether a selection is a name or a sequence with a name in it."""
    return isinstance(given, str) or (isinstance(given, Sequence) and any(isinstance(item, str) for item in given))


def _by_name(given: Any) -> list[Any] | None:
    """What a caller gave, as a list, if a name is in it."""
    if not has_names(given):
        return None
    return [given] if isinstance(given, str) else list(given)


class Row(TypedDict):
    """The closed row of edges `rows` rows beside the closed line `beside`, on the side where the line `toward` is."""

    beside: str
    rows: int
    toward: str


def is_row(value: Any) -> TypeGuard[Row]:
    """Whether `value` is a mapping that gives a `Row`."""
    return isinstance(value, Mapping) and "beside" in value


def _polygon_edges(geometry: Geometry) -> NDArray[np.intp]:
    """Point rows `(E, 2)` of all edges of the faces, each once."""
    corners = np.asarray(geometry.corner["point"], dtype=np.intp)
    ends = np.cumsum(geometry.face["size"], dtype=np.intp)
    following = np.arange(1, len(corners) + 1)
    following[ends - 1] = ends - geometry.face["size"]
    return np.unique(np.sort(np.stack([corners, corners[following]], axis=1), axis=1), axis=0)


def _row_edges(geometry: Geometry, row: Mapping[str, Any], *, label: str) -> NDArray[np.intp]:
    """Point rows `(E, 2)` of the edges of a `Row`."""
    if row.keys() != Row.__annotations__.keys():
        message = f"{label}: a row takes {list(Row.__annotations__)}, got {sorted(row)}"
        raise ValueError(message)
    beside, toward, count = row["beside"], row["toward"], row["rows"]
    if not is_int_element(count) or count < 1:
        message = f"{label}: rows must be a whole number from 1, got {count!r}"
        raise ValueError(message)
    edges = _polygon_edges(geometry)

    def grown(points: NDArray[np.bool_]) -> NDArray[np.bool_]:
        out = points.copy()
        out[edges[points[edges].any(axis=1)]] = True
        return out

    wall, goal, side = (np.zeros(len(geometry.point["id"]), dtype=bool) for _ in range(3))
    wall[_region_edges(geometry, beside, label=label)] = True
    goal[_region_edges(geometry, toward, label=label)] = True
    side |= goal & ~wall
    while (more := grown(side) & ~wall).sum() > side.sum():
        side = more
    around = grown(wall) & ~wall
    if not (around & side).any() or not (around & ~side).any():
        message = f"{label}: {beside!r} does not go all the way round between {toward!r} and the rest of the mesh"
        raise ValueError(message)
    taken, row_points = wall, wall
    for number in range(1, count + 1):
        row_points = grown(row_points) & side & ~taken
        taken = taken | row_points
        chosen = np.asarray(edges[row_points[edges].all(axis=1)], dtype=np.intp)
        if not row_points.any() or not (np.bincount(chosen.ravel(), minlength=len(taken))[row_points] == 2).all():  # noqa: PLR2004
            message = (
                f"{label}: row {number} from {beside!r} toward {toward!r} is no longer one closed row of edges, as the "
                f"mesh divides there; take {number - 1} or fewer, or count from another line"
            )
            raise ValueError(message)
    return chosen


def _walked(geometry: Geometry, edges: NDArray[np.intp], *, region: str, label: str) -> tuple[list[int], bool]:
    _, ids = _point_positions_and_ids(geometry, label=label)
    rows, closed = _walk_edge_chain(
        _edge_region_adjacency(edges, ids, region=region, label=label), ids, region=region, label=label
    )
    return [int(pid) for pid in geometry.point["id"][rows]], closed


def chain_ids(geometry: Geometry, vertices: Any, *, closed: bool = False, label: str = "vertices") -> tuple[Any, bool]:
    """Stable point IDs along a chain of edges, and whether it closes.

    A line named in `edge['region/*']` knows both, and so do several that run on from one another, a `Row` beside a
    line, or an edge `Selector` expression (`union`, `intersect`, `exclude`).
    """
    if is_row(vertices):
        edges = _row_edges(geometry, vertices, label=label)
        return _walked(geometry, edges, region=f"the row beside {vertices['beside']}", label=label)
    if isinstance(vertices, Mapping):
        pairs = _selected_edges(geometry, vertices, label)
        if not pairs:
            message = f"{label}: selector matched no edges"
            raise ValueError(message)
        by_id = packing.rows_by_id(geometry.point["id"])
        edges = np.array([[by_id[a][-1], by_id[b][-1]] for a, b in pairs], dtype=np.intp)
        ids = np.asarray(geometry.point["id"], dtype=np.uint64)
        rows, closed = _walk_edge_chain(
            _edge_region_adjacency(edges, ids, region=label, label=label), ids, region=label, label=label
        )
        return [int(pid) for pid in ids[rows]], closed
    names = _by_name(vertices)
    if names is None:
        return vertices, closed
    if not all(isinstance(name, str) for name in names):
        message = f"{label}: give names of lines or point IDs, not both, got {names}"
        raise ValueError(message)
    edges = np.concatenate([_region_edges(geometry, name, label=label) for name in names])
    return _walked(geometry, edges, region=" + ".join(names), label=label)


def loop_rows(geometry: Geometry, given: str | Sequence[str] | Selector | ArrayLike, label: str) -> list[int]:
    """Resolve a named line or ordered stable IDs to the point rows of a loop."""
    chain, _ = chain_ids(geometry, given, label=label)
    ids = packing.parse_uint64_ids(chain, name=label)
    rows_by_id = packing.rows_by_id(geometry.point["id"])
    if len(ids) < TRIANGLE_SIZE:
        message = f"{label} must have at least {TRIANGLE_SIZE} vertices"
        raise ValueError(message)
    rows: list[int] = []
    for pid in ids:
        key = int(pid)
        matched = rows_by_id.get(key)
        if not matched:
            message = f"unknown point ID {key} in {label}"
            raise ValueError(message)
        rows.append(matched[-1])
    if len(set(rows)) != len(rows):
        message = f"{label} contains duplicate point IDs"
        raise ValueError(message)
    return rows


class Selector(TypedDict, total=False):
    """Union or intersection of nonempty operands, minus exclusions. Exclusions alone start with everything."""

    union: Sequence[str | int | Sequence[int] | Row | Selector]
    intersect: Sequence[str | int | Sequence[int] | Row | Selector]
    exclude: Sequence[str | int | Sequence[int] | Row | Selector]


class PointWeights(TypedDict):
    """A weight for each of the points `ids`, as `soft_select` and `proximity_weights` return them."""

    ids: str | Sequence[int | str] | NDArray[np.uint64] | Selector
    weights: Sequence[float] | NDArray[np.float32]
    mirror_share: NotRequired[Sequence[float] | NDArray[np.float32]]
    distances_m: NotRequired[Sequence[float] | NDArray[np.float32]]


def is_selector(value: Any) -> bool:
    """Whether `value` is a non-empty mapping sharing at least one `Selector` operator key."""
    return isinstance(value, Mapping) and bool(value) and bool(value.keys() & Selector.__annotations__.keys())


def _operands(items: Any, key: str, label: str) -> Sequence[Any]:
    if not isinstance(items, Sequence) or isinstance(items, str | bytes | bytearray) or not items:
        message = f"{label}: {key!r} needs a non-empty sequence of selector operands"
        raise ValueError(message)
    return items


def _check_selector_operand(item: Any, *, label: str, edge_pairs: bool, visit: Callable[[Any], None]) -> None:
    if isinstance(item, Mapping) and not is_row(item):
        visit(item)
    elif is_row(item):
        for name in (item["beside"], item.get("toward")):
            check_name(name, label)
    elif isinstance(item, str):
        check_name(item.removeprefix(REGION_PREFIX), label)
    elif edge_pairs:
        edge = packing.parse_uint64_ids(item, name=label)
        if len(edge) != _EDGE_COLS:
            message = f"{label}: expected a pair of point IDs"
            raise ValueError(message)
    else:
        packing.parse_uint64_ids(item, name=label, allow_scalar=True, allow_empty=False)


def check_selector(expression: Mapping[str, Any], *, label: str, edge_pairs: bool = False) -> None:
    """Validate selector structure, keys, cycles, and operand types without requiring a Geometry."""
    active: set[int] = set()

    def visit(node: Any) -> None:
        if not isinstance(node, Mapping):
            message = f"{label}: selector must be a mapping, got {type(node).__name__}"
            raise TypeError(message)
        if id(node) in active:
            message = f"{label}: cyclic selector"
            raise ValueError(message)
        if not node or node.keys() - Selector.__annotations__.keys() or {"union", "intersect"} <= node.keys():
            message = f"{label}: selector takes union or intersect and optional exclude, got {list(node)}"
            raise ValueError(message)
        active.add(id(node))
        try:
            for key in ("union", "intersect", "exclude"):
                if key not in node:
                    continue
                for item in _operands(node[key], key, label):
                    _check_selector_operand(item, label=label, edge_pairs=edge_pairs, visit=visit)
        finally:
            active.remove(id(node))

    visit(expression)


def select[T](expression: Mapping[str, Any], universe: set[T], resolve: Callable[[Any], set[T]], label: str) -> set[T]:
    """Evaluate a `Selector` set expression against `universe` using `resolve` for leaf operands."""
    active: set[int] = set()

    def operand(item: Any) -> set[T]:
        if isinstance(item, Mapping) and not is_row(item):
            return evaluate(item)
        values = resolve(item)
        if missing := values - universe:
            message = f"{label}: unknown ID or edge {next(iter(missing))!r} in selector"
            raise ValueError(message)
        return values

    def evaluate(node: Mapping[str, Any]) -> set[T]:
        if id(node) in active:
            message = f"{label}: cyclic selector"
            raise ValueError(message)
        active.add(id(node))
        try:
            return _apply_selector(node, universe, operand, label)
        finally:
            active.remove(id(node))

    return evaluate(expression)


def _apply_selector[T](
    node: Mapping[str, Any], universe: set[T], operand: Callable[[Any], set[T]], label: str
) -> set[T]:
    if not node or node.keys() - Selector.__annotations__.keys() or {"union", "intersect"} <= node.keys():
        message = f"{label}: selector takes union or intersect and optional exclude, got {list(node)}"
        raise ValueError(message)
    if "union" in node:
        result = set.union(*map(operand, _operands(node["union"], "union", label)))
    elif "intersect" in node:
        result = set.intersection(*map(operand, _operands(node["intersect"], "intersect", label)))
    else:
        result = universe
    if "exclude" in node:
        result = result.difference(*map(operand, _operands(node["exclude"], "exclude", label)))
    return result


def _selected_ids(
    expression: Mapping[str, Any], ids: NDArray[Any], named: Callable[[str | Row], list[int]], label: str
) -> list[int]:
    def resolve(item: Any) -> set[int]:
        if isinstance(item, str) or is_row(item):
            return set(named(item))
        return set(packing.parse_uint64_ids(item, name=label, allow_scalar=True, allow_empty=False).tolist())

    ordered = dict.fromkeys(ids.tolist())
    selected = select(expression, set(ordered), resolve, label)
    return [pid for pid in ordered if pid in selected]


def _selected_edges(geometry: Geometry, expression: Mapping[str, Any], label: str) -> list[list[int]]:
    ids = geometry.point["id"]

    def pair(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def resolve(item: Any) -> set[tuple[int, int]]:
        if isinstance(item, str):
            return {pair(a, b) for a, b in ids[_region_edges(geometry, item, label=label)].tolist()}
        edge = packing.parse_uint64_ids(item, name=label)
        if len(edge) != _EDGE_COLS:
            message = f"{label}: expected a pair of point IDs"
            raise ValueError(message)
        return {pair(*edge.tolist())}

    edges = {pair(a, b) for a, b in ids[geometry.edge["point"]].tolist()} if "point" in geometry.edge else set()
    if "size" in geometry.face:
        for rows in corner_points(geometry, np.arange(len(geometry.face["size"]))):
            ring = ids[rows].tolist()
            edges.update(pair(a, b) for a, b in zip(ring, ring[1:] + ring[:1], strict=True))
    return [list(edge) for edge in sorted(select(expression, edges, resolve, label))]


def edge_ids(geometry: Geometry, edges: Any, *, label: str = "edges") -> Any:
    """Pairs of stable point IDs, with each name replaced by the edges of that line in `edge['region/*']`."""
    if isinstance(edges, Mapping):
        return _selected_edges(geometry, edges, label)
    items = _by_name(edges)
    if items is None:
        if isinstance(edges, Sequence) and any(isinstance(item, int | np.integer) for item in edges):
            message = f"{label} takes names of lines or pairs of point IDs, such as [[a, b], [b, c]], got {edges}"
            raise ValueError(message)
        return edges
    pairs: list[Any] = []
    for item in items:
        if isinstance(item, str):
            pairs += geometry.point["id"][_region_edges(geometry, item, label=label)].tolist()
        else:
            pairs.append(item)
    return pairs


def face_ids(geometry: Geometry, faces: Any) -> Any:
    """Stable face IDs, with each name replaced by the faces of that `face['region/*']`."""
    if isinstance(faces, Mapping):
        return _selected_ids(faces, geometry.face["id"], lambda name: face_ids(geometry, name), "faces")
    items = _by_name(faces)
    if items is None:
        return faces
    found: list[int] = []
    for item in items:
        if isinstance(item, str):
            mask = region_face_mask(geometry, item, strip_prefix=True)
            if not mask.any():
                message = f"region {item!r} has no faces"
                raise ValueError(message)
            found += geometry.face["id"][mask].tolist()
        elif not is_int_element(item):
            message = f"faces must contain integer IDs or region names, got {type(item).__name__}"
            raise TypeError(message)
        else:
            found.append(int(item))
    return list(dict.fromkeys(found))


def _landmark_ids(geometry: Geometry, name: str, *, label: str, support: bool) -> list[int]:
    anchor = packing.anchor_rows(geometry, [geometry.whole["landmarks"][name]])[0]
    weights = anchor["barycentric"]
    vertices = packing.triangles(geometry)[anchor["face"]]
    if support:
        return [int(geometry.point["id"][row]) for row, weight in zip(vertices, weights, strict=True) if weight > 0]
    if max(weights) < _ON_POINT:
        message = f"{label}: landmark {name!r} lies inside a face, not on a point"
        raise ValueError(message)
    return [int(geometry.point["id"][vertices[int(np.argmax(weights))]])]


def _resolve_point_name_with_faces(
    geometry: Geometry,
    item: str,
    namespaces: tuple[Mapping[str, Any], list[str], list[str]],
    *,
    label: str,
    landmark_support: bool,
) -> list[int]:
    marks, lines, faces = namespaces
    prefixed = item.startswith(REGION_PREFIX)
    bare = item.removeprefix(REGION_PREFIX)
    in_mark = (not prefixed) and (item in marks)
    in_line = bool(bare) and (bare in lines)
    in_face = bool(bare) and (bare in faces)

    if in_mark and in_line and in_face:
        message = f"{label}: {item!r} matches a landmark, a line, and a face region; pass explicit point IDs"
        raise ValueError(message)
    if in_mark and in_line:
        message = f"{label}: {item!r} is both a landmark and a line; 'region/{item}' is the line"
        raise ValueError(message)
    if in_mark and in_face:
        message = f"{label}: {item!r} is both a landmark and a face region; 'region/{item}' is the face region"
        raise ValueError(message)
    if in_line and in_face:
        message = (
            f"{label}: {item!r} is both a line (edge region) and a face region; give its points by ID. "
            f'Those of the line: {{"union": topology.trace_loop(part, {item!r})["point_ids"]}}. Those of the faces: '
            f'{{"union": mesh.extract_faces(part, faces={item!r})[0].point["id"].tolist()}}'
        )
        raise ValueError(message)
    if in_mark:
        return _landmark_ids(geometry, item, label=label, support=landmark_support)
    if in_line:
        return [int(pid) for pid in geometry.point["id"][np.unique(_region_edges(geometry, item, label=label))]]
    if in_face:
        mask = region_point_mask(geometry, bare)
        if not bool(mask.any()):
            message = f"{label}: face region {item!r} has no vertices"
            raise ValueError(message)
        return [int(pid) for pid in geometry.point["id"][mask]]
    known = sorted({*lines, *marks, *faces})
    message = (
        f"{label}: no line, landmark, or face region {item!r}{did_you_mean(bare or item, known)}; "
        f"lines: {lines}, landmarks: {sorted(marks)}, regions: {faces}"
    )
    raise ValueError(message)


def _resolve_point_name(
    geometry: Geometry,
    item: str,
    namespaces: tuple[Mapping[str, Any], list[str], list[str]],
    *,
    label: str,
    landmark_support: bool,
) -> list[int]:
    marks, lines, faces = namespaces
    prefixed = item.startswith(REGION_PREFIX)
    bare = item.removeprefix(REGION_PREFIX)
    in_mark = (not prefixed) and (item in marks)
    in_line = bool(bare) and (bare in lines)
    in_face = bool(bare) and (bare in faces)
    if in_mark and in_line:
        message = f"{label}: {item!r} is both a landmark and a line; 'region/{item}' is the line"
        raise ValueError(message)
    if in_mark:
        return _landmark_ids(geometry, item, label=label, support=landmark_support)
    if in_line:
        return [int(pid) for pid in geometry.point["id"][np.unique(_region_edges(geometry, item, label=label))]]
    if in_face:
        message = f"{label}: {item!r} names faces, and points are needed; a step that takes region= takes it there"
        raise ValueError(message)
    message = (
        f"{label}: no line or landmark {item!r}{did_you_mean(bare or item, [*lines, *marks])}; "
        f"lines: {lines}, landmarks: {sorted(marks)}"
    )
    raise ValueError(message)


def point_ids(
    geometry: Geometry,
    points: Any,
    *,
    label: str = "ids",
    allow_face_regions: bool = False,
    landmark_support: bool = False,
) -> Any:
    """Stable point IDs, replacing names with their landmark, line, or (when allowed) face-region points.

    A selector mapping takes `union` or `intersect` and optional `exclude`, or `exclude` alone for a complement.
    Operands follow the same name rules as single selections, including `allow_face_regions`. They can also be IDs,
    groups of IDs or nested selectors. Results follow point table order. A `Row` gives the points of that row.
    With `landmark_support`, take every vertex contributing to a landmark by positive barycentric weight.
    """
    items = _by_name(points)
    if items is None and not isinstance(points, Mapping):
        return points
    if is_row(points):
        return chain_ids(geometry, points, label=label)[0]
    namespaces = (geometry.whole.get("landmarks", {}), region_names(geometry.edge), region_names(geometry.face))
    resolver = _resolve_point_name_with_faces if allow_face_regions else _resolve_point_name

    def named(name: str | Row) -> list[int]:
        if not isinstance(name, str):
            return [int(point) for point in chain_ids(geometry, name, label=label)[0]]
        return resolver(geometry, name, namespaces, label=label, landmark_support=landmark_support)

    if isinstance(points, Mapping):
        return _selected_ids(points, geometry.point["id"], named, label)
    found: list[int] = []
    for item in items or ():
        if isinstance(item, str):
            found.extend(named(item))
        elif not is_int_element(item):
            message = f"{label} must contain integer IDs or names, got {type(item).__name__}"
            raise TypeError(message)
        else:
            found.append(int(item))
    return list(dict.fromkeys(found))


def single_point_id(
    geometry: Geometry,
    point: Any,
    *,
    label: str = "point",
    allow_face_regions: bool = False,
) -> int:
    """Resolve one stable uint64 point ID from an integer ID, landmark/region/line name, or selector."""
    if isinstance(point, int | np.integer) and not isinstance(point, bool | np.bool_):
        return int(packing.parse_uint64_ids(point, name=label, allow_scalar=True)[0])
    if isinstance(point, str | Mapping):
        resolved = point_ids(geometry, point, label=label, allow_face_regions=allow_face_regions)
        if len(resolved) != 1:
            preview = f" (first IDs: {resolved[:_MISSING_PREVIEW]})" if resolved else ""
            message = f"{label}: {point!r} resolved to {len(resolved)} points, expected 1{preview}"
            raise ValueError(message)
        return int(resolved[0])
    message = f"{label} requires integer IDs (a single ID), a name, or a selector, got {type(point).__name__}"
    raise TypeError(message)


def place_of(geometry: Geometry, where: Any, *, label: str) -> NDArray[np.float64]:
    """A place in the model: `[x, y, z]`, a landmark, or the middle of the points of a name, selector or row."""
    if not isinstance(where, str | Mapping):
        place = np.asarray(where)
        if place.shape == (_POS_COLS,) and place.dtype.kind in "iu" and len(set(place.tolist())) == _POS_COLS:
            _, found = match_ids(geometry.point["id"], np.abs(place))
            if found.all() and (place >= 0).all():
                ids = place.tolist()
                message = (
                    f"{label}: {ids} can be a place or three point IDs of this mesh. Give {[float(v) for v in ids]} "
                    f'for the place, or {{"union": {ids}}} for the middle of the points'
                )
                raise ValueError(message)
        if place.shape != (_POS_COLS,) or place.dtype.kind not in "iuf" or not np.isfinite(place).all():
            message = (
                f'{label} takes a place [x, y, z], a name, a selector such as {{"union": [12, 15]}} for point IDs, '
                f"or a row, got {where!r}"
            )
            raise ValueError(message)
        return place.astype(np.float64)
    places = geometry.point["position"].astype(np.float64)
    marks = geometry.whole.get("landmarks", {})
    if isinstance(where, str) and where in marks and not {REGION_PREFIX + where} & {*geometry.edge, *geometry.face}:
        (anchor,) = packing.anchor_rows(geometry, [marks[where]])
        corners = packing.triangles(geometry)[anchor["face"]]
        return np.asarray(np.asarray(anchor["barycentric"], dtype=np.float64) @ places[corners])
    ids = point_ids(geometry, where, label=label, allow_face_regions=True)
    return np.asarray(places[lookup_ids(geometry.point["id"], ids)[0]].mean(axis=0))


def point_ids_of(
    geometry: Geometry,
    points: Any,
    values: Any,
    *,
    label: str,
    allow_face_regions: bool = False,
) -> tuple[Any, Any]:
    """Point IDs and a value for each. A name takes one value for all its points, as it does not say their order."""
    if not isinstance(points, Mapping) and _by_name(points) is None:
        return points, values
    ids = point_ids(geometry, points, label=label, allow_face_regions=allow_face_regions)
    rows = np.atleast_1d(np.asarray(values))
    if len(rows) == 0:
        message = f"{label}: expected 1 value or {len(ids)} values for {points!r}, got 0"
        raise ValueError(message)
    if len(rows) != 1 and not (rows == rows[0]).all():
        message = (
            f"{label}: a name does not say in which order its points come, so give one value for all of {points!r}, "
            "or list the point IDs in the order of the values"
        )
        raise ValueError(message)
    if len(rows) not in (1, len(ids)):
        message = f"{label}: expected 1 value or {len(ids)} values for {points!r}, got {len(rows)}"
        raise ValueError(message)
    return ids, np.broadcast_to(rows[0], (len(ids), *rows.shape[1:]))


def check_name(name: str, what: str, prefix: str = REGION_PREFIX) -> str:
    """A name for a new `<prefix>*` column, refused if it could not be told or typed again."""
    if not isinstance(name, str):
        message = f"{what} name must be a str, got {type(name).__name__}"
        raise TypeError(message)
    if not name.strip():
        message = f"{what} name must be a non-empty string"
        raise ValueError(message)
    if name != name.strip() or not name.isprintable():
        message = f"{what} name {name!r} must not have line breaks or leading or trailing whitespace"
        raise ValueError(message)
    if name.startswith(prefix):
        message = f"{what} name {name!r} must not include the {prefix!r} prefix"
        raise ValueError(message)
    return name


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        message = f"{name} must be a real numeric value, got {type(value).__name__}"
        raise TypeError(message)
    return float(value)


def finite_real(value: Any, name: str) -> float:
    out = _real(value, name)
    if not np.isfinite(out):
        message = f"{name} must be finite, got {value!r}"
        raise ValueError(message)
    return out


def validate_unit_float(value: Any, name: str) -> float:
    """Validate a finite real scalar in `[0, 1]`, rejecting booleans."""
    result = _real(value, name)
    if not (0.0 <= result <= 1.0):
        message = f"{name} must be finite and in [0, 1], got {value!r}"
        raise ValueError(message)
    return result


def _ndarray_unit_weights(raw: NDArray[Any], name: str, expected_len: int | None) -> NDArray[np.float64]:
    if raw.ndim != 1:
        shape_hint = f" with shape ({expected_len},)" if expected_len is not None else ""
        message = f"{name} must be 1D{shape_hint}, got {raw.shape}"
        raise ValueError(message)
    if raw.dtype == np.dtype(bool):
        message = f"{name} must be numeric, not bool"
        raise TypeError(message)
    if raw.dtype == np.dtype(object):
        return np.array([validate_unit_float(item, name) for item in raw.tolist()], dtype=np.float64)
    if np.issubdtype(raw.dtype, np.number) and not np.issubdtype(raw.dtype, np.complexfloating):
        return np.asarray(raw, dtype=np.float64)
    message = f"{name} must be a 1D real numeric sequence in [0, 1]"
    raise TypeError(message)


def parse_unit_weights(raw: Any, expected_len: int | None = None, *, name: str = "weights") -> NDArray[np.float64]:
    """Validate a 1D sequence or ndarray of finite real numbers in `[0, 1]`, rejecting bool and complex."""
    if isinstance(raw, str | bytes | bytearray):
        message = f"{name} must be a 1D real numeric sequence in [0, 1]"
        raise TypeError(message)
    if isinstance(raw, np.ndarray):
        arr = _ndarray_unit_weights(raw, name, expected_len)
    elif isinstance(raw, Sequence):
        if any(
            isinstance(item, Sequence | np.ndarray) and not isinstance(item, str | bytes | bytearray) for item in raw
        ):
            message = f"{name} must be a 1D real numeric sequence in [0, 1]"
            raise ValueError(message)
        arr = np.array([validate_unit_float(item, name) for item in raw], dtype=np.float64)
    else:
        message = f"{name} must be a 1D real numeric sequence in [0, 1]"
        raise TypeError(message)
    if expected_len is not None and arr.shape != (expected_len,):
        message = f"{name} must have shape ({expected_len},), got {arr.shape}"
        raise ValueError(message)
    if not (np.isfinite(arr).all() and (arr >= 0.0).all() and (arr <= 1.0).all()):
        message = f"{name} must be finite and in [0, 1]"
        raise ValueError(message)
    return arr


def _scatter_mapping_weights(
    geometry: Geometry,
    weights: Mapping[str, Any],
    *,
    allow_missing: bool,
    require_unique: bool,
) -> tuple[NDArray[np.float64], list[int]]:
    ids, values = point_ids_of(
        geometry,
        weights["ids"],
        weights["weights"],
        label="weights['ids']",
        allow_face_regions=isinstance(weights["ids"], Mapping),
    )
    ids_arr = packing.parse_uint64_ids(ids, name="weights['ids']")
    if require_unique and len(np.unique(ids_arr)) != len(ids_arr):
        message = "weights['ids'] contains duplicate point IDs"
        raise ValueError(message)
    vals = parse_unit_weights(values, name="weights['weights']")
    if len(ids_arr) != len(vals):
        message = f"weights['ids'] length ({len(ids_arr)}) does not match weights['weights'] ({len(vals)})"
        raise ValueError(message)
    dense = np.zeros(len(geometry.point["id"]), dtype=np.float64)
    rows_by_id = packing.rows_by_id(geometry.point["id"])
    missing: list[int] = []
    for pid_val, w_val in zip(ids_arr.tolist(), vals.tolist(), strict=True):
        found_rows = rows_by_id.get(int(pid_val))
        if found_rows is None:
            missing.append(int(pid_val))
            continue
        for row in found_rows:
            dense[row] = float(w_val)
    if missing and not allow_missing:
        ids = np.asarray(geometry.point["id"], dtype=np.uint64)
        raise ValueError(_missing_ids_message(ids, missing, "weights['ids'] point"))
    return dense, missing


@overload
def resolve_point_weights(
    geometry: Geometry,
    *,
    ids: str | Sequence[int] | NDArray[np.uint64] | Row | Selector | None = None,
    region: str | None = None,
    weights: PointWeights | Mapping[str, Any] | ArrayLike | None = None,
    default_all: Literal[True] = True,
    allow_missing_ids: bool = False,
    allow_missing_mapping: bool = False,
    require_unique: bool = True,
    require_nonempty_ids: bool = False,
    require_nonempty_region: bool = False,
    ids_label: str = "ids point",
) -> tuple[NDArray[np.float64], list[int]]: ...


@overload
def resolve_point_weights(
    geometry: Geometry,
    *,
    ids: str | Sequence[int] | NDArray[np.uint64] | Row | Selector | None = None,
    region: str | None = None,
    weights: PointWeights | Mapping[str, Any] | ArrayLike | None = None,
    default_all: Literal[False],
    allow_missing_ids: bool = False,
    allow_missing_mapping: bool = False,
    require_unique: bool = True,
    require_nonempty_ids: bool = False,
    require_nonempty_region: bool = False,
    ids_label: str = "ids point",
) -> tuple[NDArray[np.float64] | None, list[int]]: ...


def resolve_point_weights(  # noqa: PLR0913
    geometry: Geometry,
    *,
    ids: str | Sequence[int] | NDArray[np.uint64] | Row | Selector | None = None,
    region: str | None = None,
    weights: PointWeights | Mapping[str, Any] | ArrayLike | None = None,
    default_all: bool = True,
    allow_missing_ids: bool = False,
    allow_missing_mapping: bool = False,
    require_unique: bool = True,
    require_nonempty_ids: bool = False,
    require_nonempty_region: bool = False,
    ids_label: str = "ids point",
) -> tuple[NDArray[np.float64] | None, list[int]]:
    """Resolve mutually exclusive `ids`, `region`, or `weights` into a dense float64 `(N,)` weight array in `[0, 1]`.

    `ids` takes stable point IDs, line or landmark names, or set expressions. A set expression can also
    include face regions. Use `region` for a single face region.
    """
    if sum(item is not None for item in (ids, region, weights)) > 1:
        message = "give at most one of ids, region, or weights"
        raise ValueError(message)
    count = len(geometry.point["id"])
    if ids is None and region is None and weights is None:
        return (np.ones(count, dtype=np.float64) if default_all else None), []
    if ids is not None:
        rows, missing = lookup_ids(
            geometry.point["id"],
            point_ids(geometry, ids, allow_face_regions=isinstance(ids, Mapping)),
            name="ids",
            label=ids_label,
            allow_missing=allow_missing_ids,
            allow_empty=not require_nonempty_ids,
            require_unique=require_unique,
        )
        dense = np.zeros(count, dtype=np.float64)
        dense[np.isin(geometry.point["id"], geometry.point["id"][rows])] = 1.0
        return dense, missing
    if region is not None:
        mask = region_point_mask(geometry, region)
        if require_nonempty_region and not bool(mask.any()):
            message = f"region {region!r} has no vertices"
            raise ValueError(message)
        return mask.astype(np.float64), []
    if isinstance(weights, Mapping):
        return _scatter_mapping_weights(
            geometry,
            weights,
            allow_missing=allow_missing_mapping,
            require_unique=require_unique,
        )
    return parse_unit_weights(weights, count, name="weights"), []
