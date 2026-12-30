"""Geometry <-> native mesh array packing, seam splitting, and annotated surface packing."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import standard
from kata.core.buffer import _Slot, snapshot
from kata.core.packing.ids import edge_keys, first_unique, id_rows, merge_points
from kata.core.packing.topology import (
    TRIANGLE_SIZE,
    anchor_rows,
    fan,
    has_faces,
    polygon_anchors,
    triangle_faces,
    triangles,
    triangles_if_any,
    unfan,
)
from kata.core.value import Geometry, point_scalar

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

FIELDS = {
    ("point", "id"): "point_ids",
    ("point", "position"): "positions",
    ("point", "skin_joint"): "joints",
    ("point", "skin_weight"): "weights",
    ("corner", "normal"): "normals",
    ("corner", "uv"): "uvs",
    ("face", "id"): "face_ids",
    ("face", "size"): "polygon_sizes",
}
MORPH = "morph/"
HINGE = "hinge"


def in_state(geometry: Geometry, state: str | Mapping[str, float]) -> NDArray[np.float64]:
    """How far some morphs move each point: one by name or several by weight, a pair by the name both sides share."""
    points = np.zeros((len(geometry.point["position"]), 3))
    for name, weight in ({state: 1.0} if isinstance(state, str) else state).items():
        columns = [key for end in ("", ".L", ".R") if (key := f"{MORPH}{name}{end}") in geometry.point]
        if not columns:
            known = sorted({k.removeprefix(MORPH) for k in geometry.point if k.startswith(MORPH)})
            pairs = {k[:-2] for k in known if k.endswith(".L")} & {k[:-2] for k in known if k.endswith(".R")}
            shown = sorted({k[:-2] if k[:-2] in pairs else k for k in known})
            message = f"the surface has no state {name!r}; it has {shown}"
            raise ValueError(message)
        for key in columns:
            points += float(weight) * np.asarray(geometry.point[key], dtype=np.float64)
    return points


def is_step(name: str) -> bool:
    """Whether a point column is a way to go from each point, which turns and scales with the points themselves."""
    return name == HINGE or name.startswith(MORPH)


_WORD_DTYPES: dict[int, np.dtype[Any]] = {
    1: np.dtype(np.uint8),
    2: np.dtype(np.uint16),
    4: np.dtype(np.uint32),
    8: np.dtype(np.uint64),
}


@dataclass(frozen=True, slots=True)
class _PackPlan:
    point_rows: slice | NDArray[np.intp]
    corner_rows: NDArray[np.intp] | None
    has_unused: bool
    indices: _Slot


_PACK_CACHE: weakref.WeakKeyDictionary[Geometry, _PackPlan] = weakref.WeakKeyDictionary()
_PACK_LOCK = threading.Lock()


def _word_columns(array: NDArray[Any]) -> NDArray[Any]:
    """View a corner attribute array as 2D unsigned integer words for bitwise equality and sorting."""
    raw = np.ascontiguousarray(array)
    if not raw.flags.aligned:
        raw = raw.copy()
    word_dtype = _WORD_DTYPES.get(raw.dtype.itemsize, np.dtype(np.uint8))
    width = int(np.prod(raw.shape[1:], dtype=int)) * (raw.dtype.itemsize // word_dtype.itemsize)
    return raw.view(word_dtype).reshape(len(raw), width)


def _readonly_indices(corners: NDArray[np.uint32], sizes: NDArray[Any]) -> _Slot:
    indices: NDArray[np.uint32] = np.asarray(fan(corners, sizes), dtype=np.uint32)
    return snapshot(indices)


def _deduplicate_split_corners(
    used: NDArray[np.intp],
    sub_corners: NDArray[np.intp],
    word_arrays: list[NDArray[Any]],
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    """Sort split corners by (point, word columns) and return (ordered_corners, unique_corners, group)."""
    sub_pts = used[sub_corners]
    sub_words = [words[sub_corners] for words in word_arrays if words.shape[1]]
    sort_keys: list[NDArray[Any]] = [
        words[:, col] for words in reversed(sub_words) for col in range(words.shape[1] - 1, -1, -1)
    ]
    sort_keys.append(sub_pts)
    order: NDArray[np.intp] = np.lexsort(tuple(sort_keys))
    sorted_pts = sub_pts[order]
    is_new = np.empty(len(order), dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_pts[1:] != sorted_pts[:-1]
    for words in sub_words:
        sorted_w = words[order]
        is_new[1:] |= np.any(sorted_w[1:] != sorted_w[:-1], axis=1)
    ordered: NDArray[np.intp] = sub_corners[order]
    unique_corners: NDArray[np.intp] = ordered[is_new]
    split_group: NDArray[np.intp] = np.asarray(np.cumsum(is_new, dtype=np.intp) - 1, dtype=np.intp)
    return ordered, unique_corners, split_group


def _build_seamed_plan(
    used: NDArray[np.intp],
    sizes: NDArray[Any],
    rep: NDArray[np.intp],
    word_arrays: list[NDArray[Any]],
    diff: NDArray[np.bool_],
) -> _PackPlan:
    is_split = np.zeros(len(rep), dtype=bool)
    is_split[used[diff]] = True
    ordered, unique_corners, split_group = _deduplicate_split_corners(
        used,
        np.flatnonzero(is_split[used]),
        word_arrays,
    )
    counts = np.ones(len(rep), dtype=np.intp)
    counts[is_split] = np.bincount(used[unique_corners], minlength=len(rep))[is_split]
    point_rows: NDArray[np.intp] = np.repeat(np.arange(len(rep), dtype=np.intp), counts)
    split_verts = np.flatnonzero(is_split[point_rows])
    corner_rows: NDArray[np.intp] = rep[point_rows]
    corner_rows[split_verts] = unique_corners
    new_used = (np.cumsum(counts) - counts)[used].astype(np.uint32)
    new_used[ordered] = split_verts[split_group].astype(np.uint32)
    point_rows.flags.writeable = False
    corner_rows.flags.writeable = False
    return _PackPlan(
        point_rows=point_rows,
        corner_rows=corner_rows,
        has_unused=bool(np.any(rep < 0)),
        indices=_readonly_indices(new_used, sizes),
    )


def _build_pack_plan(geometry: Geometry) -> _PackPlan:
    used_u32: NDArray[np.uint32] = np.asarray(geometry.corner.get("point", ()), dtype=np.uint32)
    sizes = geometry.face.get("size", np.empty(0, dtype=np.uint32))
    extra_corners = [array for name, array in geometry.corner.items() if name != "point"]
    if not extra_corners:
        return _PackPlan(
            point_rows=slice(None),
            corner_rows=None,
            has_unused=False,
            indices=_readonly_indices(used_u32, sizes),
        )

    n_pts = len(geometry.point["id"])
    used = np.asarray(used_u32, dtype=np.intp)
    n_corners = len(used)
    if n_corners == 0:
        corner_rows = np.full(n_pts, -1, dtype=np.intp)
        corner_rows.flags.writeable = False
        return _PackPlan(
            point_rows=slice(None),
            corner_rows=corner_rows,
            has_unused=n_pts > 0,
            indices=_readonly_indices(used_u32, sizes),
        )

    rep = np.full(n_pts, -1, dtype=np.intp)
    rep[used] = np.arange(n_corners, dtype=np.intp)
    word_arrays = [_word_columns(array) for array in extra_corners]
    ref = rep[used]
    diff = np.zeros(n_corners, dtype=bool)
    for words in word_arrays:
        if words.shape[1]:
            diff |= np.any(words != words[ref], axis=1)
    if diff.any():
        return _build_seamed_plan(used, sizes, rep, word_arrays, diff)

    rep.flags.writeable = False
    return _PackPlan(
        point_rows=slice(None),
        corner_rows=rep,
        has_unused=bool(np.any(rep < 0)),
        indices=_readonly_indices(used_u32, sizes),
    )


def _pack_plan(geometry: Geometry) -> _PackPlan:
    with _PACK_LOCK:
        cached = _PACK_CACHE.get(geometry)
    if cached is not None:
        return cached
    plan = _build_pack_plan(geometry)
    with _PACK_LOCK:
        return _PACK_CACHE.setdefault(geometry, plan)


def _corner_values(
    array: NDArray[Any],
    corner_rows: NDArray[np.intp],
    *,
    has_unused: bool,
) -> NDArray[Any]:
    if not has_unused:
        return np.asarray(array[corner_rows])
    out: NDArray[Any] = np.zeros((len(corner_rows), *array.shape[1:]), dtype=array.dtype)
    valid = corner_rows >= 0
    out[valid] = array[corner_rows[valid]]
    return out


def _element_values(element: str, array: NDArray[Any], plan: _PackPlan) -> NDArray[Any]:
    if element == "point":
        return array if isinstance(plan.point_rows, slice) else np.asarray(array[plan.point_rows])
    if element == "corner" and plan.corner_rows is not None:
        return _corner_values(array, plan.corner_rows, has_unused=plan.has_unused)
    return array


def _pack_attribute(
    geometry: Geometry,
    element: str,
    name: str,
    values: NDArray[Any],
    pairs: NDArray[np.uint64] | None,
) -> dict[str, Any] | None:
    if (element, name) == ("edge", "point"):
        if len(values) == 0:
            return None
        return {
            "values": values.astype(np.int32),
            "level": element,
            "carry": standard.GEOMETRY[element][name]["transfer"],
            "edges": geometry.point["id"][values],
        }
    spec: dict[str, Any] = {"values": values, "level": element}
    carry = standard.attribute(standard.GEOMETRY[element], name).get("transfer")
    if carry:
        spec["carry"] = carry
    if element == "edge":
        spec["edges"] = pairs
    return spec


def _add_column(columns: dict[str, dict[str, Any]], name: str, spec: dict[str, Any]) -> None:
    """Add a column under its name, or `name@element` when a column of another element holds the name."""
    level = spec["level"]
    columns[name if columns.get(name, spec)["level"] == level else f"{name}@{level}"] = spec


def _bare_name(key: str, level: str) -> str:
    return key.removesuffix(f"@{level}")


def column(mesh: Mapping[str, Any], element: str, name: str) -> dict[str, Any]:
    """The attribute column of one element in a kernel mesh, whose key differs when elements share the name."""
    columns: dict[str, dict[str, Any]] = mesh["attributes"]
    held = columns.get(name)
    return held if held is not None and held["level"] == element else columns[f"{name}@{element}"]


def vertex_floats(mesh: Mapping[str, Any]) -> dict[str, NDArray[Any]]:
    """Float columns with one row per vertex: a corner one, whose seam copies may differ, before a point one."""
    return {
        _bare_name(key, element): spec["values"]
        for element in ("point", "corner")
        for key, spec in mesh["attributes"].items()
        if spec["level"] == element and spec["values"].dtype.kind == "f" and spec["values"].ndim in (1, 2)
    }


def from_geometry(geometry: Geometry) -> dict[str, Any]:
    """The kernel mesh of a geometry: the fields `kata._kata.Part` takes, as arrays and plain data."""
    plan = _pack_plan(geometry)
    mesh: dict[str, Any] = {
        "indices": plan.indices.view(),
        "morphs": {},
        "attributes": {},
    }
    # All columns of edges share one list of them.
    pairs = None
    if any(name != "point" for name in geometry.edge):
        pairs = np.sort(geometry.point["id"][geometry.edge["point"]], axis=1)
    for element in standard.ELEMENTS:
        for name, array in getattr(geometry, element).items():
            if element == "corner" and name == "point":
                continue
            values = _element_values(element, array, plan)
            if (element, name) in FIELDS:
                mesh[FIELDS[element, name]] = values
            elif element == "point" and name.startswith(MORPH):
                mesh["morphs"][name.removeprefix(MORPH)] = values
            else:
                spec = _pack_attribute(geometry, element, name, values, pairs)
                if spec is not None:
                    _add_column(mesh["attributes"], name, spec)
    return mesh


def _edge_lists(edges: Mapping[str, Mapping[str, Any]]) -> tuple[list[NDArray[Any]], dict[str, int]]:
    """The different lists of edges under these columns, each pair sorted, and which of them each column has."""
    given: list[NDArray[Any]] = []
    held: dict[str, int] = {}
    for name, spec in edges.items():
        pairs = spec["edges"]
        known = (k for k, other in enumerate(given) if other is pairs or np.array_equal(other, pairs))
        held[name] = next(known, len(given))
        if held[name] == len(given):
            given.append(pairs)
    return [np.sort(pairs, axis=1) for pairs in given], held


def _unpack_edges(edges: Mapping[str, Mapping[str, Any]], point_ids: NDArray[Any]) -> dict[str, Any]:
    # A part can have hundreds of named lines over one list of edges, which is looked up once.
    lists, held = _edge_lists({name: spec for name, spec in edges.items() if name != "point"})
    if "point" in edges:
        pairs = edges["point"]["edges"]
    else:
        all_edges = np.concatenate(lists)
        pairs = all_edges[first_unique(edge_keys(all_edges))]
    columns: dict[str, Any] = {"point": id_rows(point_ids, pairs)}
    if not held:
        return columns
    keys = edge_keys(np.sort(pairs, axis=1))
    order = np.argsort(keys)
    rows = [id_rows(keys, edge_keys(pairs), order=order) for pairs in lists]
    for name, k in held.items():
        values = edges[name]["values"]
        values = values[:, 0] if values.shape[1:] == (1,) else values
        out = np.zeros((len(keys), *values.shape[1:]), dtype=values.dtype)
        out[rows[k]] = values
        columns[name] = out
    return columns


def _unpack_column(
    name: str, spec: Mapping[str, Any], rows: slice | NDArray[np.intp], mesh: Mapping[str, Any]
) -> NDArray[Any]:
    values = spec["values"]
    if values.shape[1:] == (1,):
        values = values[:, 0]
    if spec["level"] == "point" and not isinstance(rows, slice) and "seam" in standard.GEOMETRY["point"].get(name, {}):
        values = point_scalar(name, values, mesh["positions"], mesh["point_ids"])
    return np.asarray(values[rows])


def to_geometry(mesh: Mapping[str, Any], whole: Mapping[str, Any] | None = None) -> Geometry:
    """The geometry of a kernel mesh, its rows merged back into points by stable ID, with `whole` as given."""
    ids = mesh["point_ids"]
    sizes = mesh.get("polygon_sizes")
    if sizes is None:
        sizes = np.full(len(mesh["indices"]), TRIANGLE_SIZE, dtype=np.uint32)
    corner = unfan(mesh["indices"], sizes)
    first, corner_point = merge_points(ids, corner)
    rows: dict[str, Any] = {"point": first, "corner": corner, "face": slice(None), "edge": slice(None)}
    columns: dict[str, dict[str, Any]] = {element: {} for element in standard.ELEMENTS}
    columns["corner"]["point"] = corner_point
    columns["face"]["size"] = sizes
    for (element, name), field in FIELDS.items():
        if field != "polygon_sizes" and mesh.get(field) is not None:
            columns[element][name] = mesh[field][rows[element]]
    for name, delta in mesh.get("morphs", {}).items():
        columns["point"][MORPH + name] = delta[first]
    edges: dict[str, Mapping[str, Any]] = {}
    for key, spec in mesh.get("attributes", {}).items():
        level = spec["level"]
        name = _bare_name(key, level)
        if level == "part":
            continue
        if level == "edge":
            edges[name] = spec
            continue
        columns[level][name] = _unpack_column(name, spec, rows[level], mesh)
    if edges:
        columns["edge"] = _unpack_edges(edges, ids[first])
    return Geometry(**columns, whole=whole or {})


def _annotations(geometry: Geometry) -> dict[str, Any]:
    faces = triangle_faces(geometry)
    marks = geometry.whole.get("landmarks", {})
    anchors = anchor_rows(geometry, marks.values()) if marks else []
    return {
        "regions": {
            name.removeprefix("region/"): np.flatnonzero(values[faces]).astype(np.uint32)
            for name, values in geometry.face.items()
            if name.startswith("region/")
        },
        "landmarks": {name: (a["face"], tuple(a["barycentric"])) for name, a in zip(marks, anchors, strict=True)},
    }


def selection_mesh(geometry: Geometry) -> dict[str, Any]:
    mesh: dict[str, Any] = {
        "positions": geometry.point["position"],
        "indices": triangles_if_any(geometry),
        "point_ids": geometry.point["id"],
    }
    if has_faces(geometry):
        mesh["polygon_sizes"] = geometry.face["size"]
    return mesh


def proximity_targets(against: Geometry | Sequence[Geometry] | None, *, label: str) -> list[dict[str, Any]] | None:
    if against is None:
        return None
    if isinstance(against, Geometry):
        against = [against]
    if isinstance(against, str | bytes | bytearray) or not isinstance(against, Sequence):
        message = f"{label} must be a Geometry or sequence of Geometry, got {type(against).__name__}"
        raise TypeError(message)
    packed: list[dict[str, Any]] = []
    for idx, part in enumerate(against):
        if not isinstance(part, Geometry):
            message = f"{label}[{idx}] must be a Geometry, got {type(part).__name__}"
            raise TypeError(message)
        if not {"id", "position"} <= part.point.keys():
            message = f"{label}[{idx}] must have point IDs and positions"
            raise ValueError(message)
        packed.append(selection_mesh(part))
    return packed


def lines(curves: Geometry) -> dict[str, Any]:
    """Pack curves for line kernels, which also take a geometry without face columns."""
    if "point" not in curves.corner or "size" not in curves.face:
        curves = curves.replace(
            corner={"point": np.empty(0, dtype=np.uint32)},
            face={"id": np.empty(0, dtype=np.uint64), "size": np.empty(0, dtype=np.uint32)},
        )
    return from_geometry(curves)


def surface(geometry: Geometry) -> dict[str, Any]:
    """Unsplit point rows for surface kernels with regions and landmark curves."""
    return {
        **_annotations(geometry),
        "positions": geometry.point["position"],
        "indices": triangles(geometry),
        "morphs": {name.removeprefix(MORPH): v for name, v in geometry.point.items() if name.startswith(MORPH)},
        "joints": geometry.point.get("skin_joint"),
        "weights": geometry.point.get("skin_weight"),
    }


def marked_mesh(geometry: Geometry) -> dict[str, Any]:
    """Pack a polygon mesh with explicit triangle regions and landmark anchors."""
    mesh = from_geometry(geometry)
    # Regions of faces go as triangles. Named lines are regions of edges and stay.
    mesh["attributes"] = {
        k: v for k, v in mesh["attributes"].items() if not (v["level"] == "face" and k.startswith("region/"))
    }
    return mesh | _annotations(geometry)


def marked_geometry(mesh: Mapping[str, Any], whole: Mapping[str, Any] | None = None) -> Geometry:
    """Restore native triangle regions and landmarks on polygons."""
    geometry = to_geometry(mesh, whole)
    faces = triangle_faces(geometry)
    regions = {}
    for name, rows in mesh["regions"].items():
        mask = np.zeros(len(geometry.face["id"]), dtype=bool)
        mask[faces[rows]] = True
        regions[f"region/{name}"] = mask
    marks = {name: {"face": row, "barycentric": list(bary)} for name, (row, bary) in mesh["landmarks"].items()}
    polygon_anchors(geometry, marks.values())
    return geometry.replace(face=regions, whole={"landmarks": marks})
