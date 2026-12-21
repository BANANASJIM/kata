"""Geometry and Skeleton as the plain arrays numeric kernels take, and back.

`from_geometry()` splits points at differing corner values such as UV seams and hard normals.
Split rows share the original stable ID. Native fields carry standard columns, `morphs` carries
`morph/<name>`, and `attributes` carries other columns with their element level and transfer rule.
The caller retains whole attributes.

`surface()` keeps unsplit point rows and packs regions, landmarks, morphs and skin for topology
and deformation kernels.
"""

from __future__ import annotations

import hashlib
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import standard
from kata.core.value import Data, Geometry, Skeleton

if TYPE_CHECKING:
    from collections.abc import Iterable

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
JOINT_FIELDS = {
    "parent": "parents",
    "translation": "translations",
    "rotation": "rotations",
    "scale": "scales",
    "inverse_bind": "inverse_binds",
}
OPTIONAL_JOINT_FIELDS = {
    "inherit_scale": "inherit_scales",
    "follow": "follows",
}
MORPH = "morph/"
EDGE_PAIR = np.dtype([("a", np.uint64), ("b", np.uint64)])
_TRIANGLE_SIZE = 3
_QUAT_DIAG = 0.25
_SCALE_EPS = 1e-12
_MAT_DIM = 4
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
    indices: NDArray[np.uint32]


_PACK_CACHE: weakref.WeakKeyDictionary[Geometry, _PackPlan] = weakref.WeakKeyDictionary()
_PACK_LOCK = threading.Lock()


def _fan(corners: NDArray[Any], sizes: NDArray[Any]) -> NDArray[Any]:
    """Each polygon of `sizes` consecutive corners as triangles fanned from its first corner."""
    if len(sizes) == 0:
        return np.empty((0, _TRIANGLE_SIZE), dtype=corners.dtype)
    if bool(np.all(sizes == _TRIANGLE_SIZE)):
        return corners.reshape(-1, _TRIANGLE_SIZE)
    count = sizes.astype(np.int64) - 2
    first = np.repeat(np.cumsum(sizes, dtype=np.int64) - sizes, count)
    step = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count)
    return np.stack([corners[first], corners[first + step + 1], corners[first + step + 2]], axis=1)


def _unfan(triangles: NDArray[Any], sizes: NDArray[Any]) -> NDArray[Any]:
    """The corners `_fan` made the triangles from."""
    if len(sizes) == 0:
        return np.empty(0, dtype=triangles.dtype)
    if bool(np.all(sizes == _TRIANGLE_SIZE)):
        return triangles.ravel()
    count = sizes.astype(np.int64) - 2
    keep = np.ones(triangles.shape, dtype=bool)
    keep[:, :2] = False
    keep[np.cumsum(count) - count, :2] = True
    return triangles[keep]


def triangles(geometry: Geometry) -> NDArray[Any]:
    """Point rows of each triangle, polygons fanned from their first corner, in the order kernels number them."""
    return _fan(geometry.corner["point"], geometry.face["size"])


def triangle_faces(geometry: Geometry) -> NDArray[np.intp]:
    """Polygon face row of each triangle in `triangles(geometry)`."""
    sizes = geometry.face["size"]
    return np.repeat(np.arange(len(sizes), dtype=np.intp), sizes.astype(np.int64) - 2)


def _word_columns(array: NDArray[Any]) -> NDArray[Any]:
    """View a corner attribute array as 2D unsigned integer words for bitwise equality and sorting."""
    raw = np.ascontiguousarray(array)
    if not raw.flags.aligned:
        raw = raw.copy()
    word_dtype = _WORD_DTYPES.get(raw.dtype.itemsize, np.dtype(np.uint8))
    width = int(np.prod(raw.shape[1:], dtype=int)) * (raw.dtype.itemsize // word_dtype.itemsize)
    return raw.view(word_dtype).reshape(len(raw), width)


def _readonly_indices(corners: NDArray[np.uint32], sizes: NDArray[Any]) -> NDArray[np.uint32]:
    indices: NDArray[np.uint32] = np.asarray(_fan(corners, sizes), dtype=np.uint32)
    indices.flags.writeable = False
    return indices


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
    used_u32: NDArray[np.uint32] = np.asarray(geometry.corner["point"], dtype=np.uint32)
    sizes = geometry.face["size"]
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
) -> dict[str, Any] | None:
    if (element, name) == ("edge", "point"):
        # Without faces or edge attributes the native mesh would lose the curves.
        if len(geometry.corner["point"]):
            return None
        return {
            "values": values.astype(np.int32),
            "level": element,
            "carry": "derive",
            "edges": geometry.point["id"][values],
        }
    spec: dict[str, Any] = {"values": values, "level": element}
    carry = standard.attribute(standard.GEOMETRY[element], name).get("transfer")
    if carry:
        spec["carry"] = carry
    if element == "edge":
        spec["edges"] = np.sort(geometry.point["id"][geometry.edge["point"]], axis=1)
    return spec


_UINT64_MAX = (1 << 64) - 1


def _checked_int_id(item: Any, name: str) -> int:
    if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
        message = f"{name} must be a 1D sequence of integer IDs"
        raise TypeError(message)
    return int(item)


def _check_id_ndim(arr: NDArray[Any], name: str, *, allow_scalar: bool) -> None:
    if arr.ndim > 1 or (arr.ndim == 0 and not allow_scalar):
        message = f"{name} must be a 1D sequence of integer IDs"
        raise ValueError(message)


def _extract_id_sequence(values: Any, name: str, *, allow_scalar: bool) -> list[int]:
    if isinstance(values, str | bytes | bytearray):
        message = f"{name} must be a 1D sequence of integer IDs"
        raise TypeError(message)
    if not isinstance(values, Sequence):
        if allow_scalar:
            return [_checked_int_id(values, name)]
        message = f"{name} must be a 1D sequence of integer IDs"
        raise TypeError(message)
    return [_checked_int_id(item, name) for item in values]


def _pack_int_items(items: list[int]) -> tuple[NDArray[Any], NDArray[np.bool_], NDArray[np.uint64]]:
    in_range: NDArray[np.bool_] = np.array([0 <= item <= _UINT64_MAX for item in items], dtype=bool)
    raw: NDArray[Any] = np.array(items, dtype=object)
    pos_ids: NDArray[np.uint64] = np.array(
        [item for item, ok in zip(items, in_range, strict=True) if ok],
        dtype=np.uint64,
    )
    return raw, in_range, pos_ids


def split_uint64_ids(
    values: Any,
    *,
    name: str = "ids",
    allow_empty: bool = True,
    allow_scalar: bool = False,
) -> tuple[Any, NDArray[np.bool_], NDArray[np.uint64]]:
    """Validate integer IDs and return `(raw, in_range, uint64_ids)` without float64 rounding."""
    if isinstance(values, np.ndarray):
        _check_id_ndim(values, name, allow_scalar=allow_scalar)
        if np.issubdtype(values.dtype, np.integer):
            flat = values.reshape(-1)
            in_range: NDArray[np.bool_] = np.asarray(flat >= 0, dtype=bool)
            raw: Any = flat
            pos_ids: NDArray[np.uint64] = np.asarray(
                flat if bool(in_range.all()) else flat[in_range],
                dtype=np.uint64,
            )
        elif values.dtype == np.dtype(object):
            raw, in_range, pos_ids = _pack_int_items([_checked_int_id(item, name) for item in values.reshape(-1)])
        else:
            message = f"{name} must be a 1D sequence of integer IDs"
            raise TypeError(message)
    else:
        raw, in_range, pos_ids = _pack_int_items(_extract_id_sequence(values, name, allow_scalar=allow_scalar))
    if not allow_empty and len(raw) == 0:
        message = f"{name} must not be empty"
        raise ValueError(message)
    return raw, in_range, pos_ids


def parse_uint64_ids(
    values: Any,
    *,
    name: str = "ids",
    allow_empty: bool = True,
    allow_scalar: bool = False,
) -> NDArray[np.uint64]:
    """Validate non-negative uint64 IDs and return a 1D `uint64` array without float64 rounding."""
    _, in_range, pos_ids = split_uint64_ids(values, name=name, allow_empty=allow_empty, allow_scalar=allow_scalar)
    if not bool(in_range.all()):
        message = f"{name} must contain non-negative integers fitting in uint64"
        raise ValueError(message)
    return pos_ids


def _first(ids: NDArray[Any]) -> NDArray[Any]:
    """Row index of the first occurrence of each unique stable ID, in first-seen order."""
    return np.sort(np.unique(ids, return_index=True)[1])


def id_rows(ids: NDArray[Any], wanted: NDArray[Any]) -> NDArray[np.intp]:
    """The row index in `ids` of each ID in `wanted` (every wanted ID must exist in `ids`)."""
    if wanted.size == 0:
        return np.empty(wanted.shape, dtype=np.intp)
    order = np.argsort(ids)
    return np.asarray(order[np.searchsorted(ids, wanted, sorter=order)], dtype=np.intp)


def _merge_points(ids: NDArray[Any], corner: NDArray[Any]) -> tuple[slice | NDArray[np.intp], NDArray[Any]]:
    """First vertex row per unique point ID (in first-seen order) and merged corner point indices."""
    if len(ids) <= 1 or bool(np.all(ids[:-1] < ids[1:])):
        return slice(None), corner
    if bool(np.all(ids[:-1] <= ids[1:])):
        is_first = np.empty(len(ids), dtype=bool)
        is_first[0] = True
        is_first[1:] = ids[1:] != ids[:-1]
        first: NDArray[np.intp] = np.flatnonzero(is_first)
        return first, (np.cumsum(is_first, dtype=np.intp) - 1)[corner]
    _, first_idx, inv = np.unique(ids, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    first_ordered: NDArray[np.intp] = np.asarray(first_idx[order], dtype=np.intp)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order), dtype=order.dtype)
    return first_ordered, rank[inv][corner]


def _edge_keys(edges: NDArray[Any]) -> NDArray[Any]:
    return np.ascontiguousarray(edges, dtype=np.uint64).view(EDGE_PAIR).ravel()


def from_geometry(geometry: Geometry) -> dict[str, Any]:
    """The kernel mesh of a geometry: the fields `kata._kata.Part` takes, as arrays and plain data."""
    plan = _pack_plan(geometry)
    mesh: dict[str, Any] = {
        "indices": plan.indices,
        "morphs": {},
        "attributes": {},
    }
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
                spec = _pack_attribute(geometry, element, name, values)
                if spec is not None:
                    mesh["attributes"][name] = spec
    return mesh


def _unpack_edges(edges: Mapping[str, Mapping[str, Any]], point_ids: NDArray[Any]) -> dict[str, Any]:
    canonical = {name: np.sort(spec["edges"], axis=1) for name, spec in edges.items()}
    if "point" in edges:
        pairs = edges["point"]["edges"]
    else:
        all_edges = np.concatenate(list(canonical.values()))
        pairs = all_edges[_first(_edge_keys(all_edges))]
    columns: dict[str, Any] = {"point": id_rows(point_ids, pairs)}
    keys = _edge_keys(np.sort(pairs, axis=1))
    for name, spec in edges.items():
        if name == "point":
            continue
        values = spec["values"]
        values = values[:, 0] if values.shape[1:] == (1,) else values
        out = np.zeros((len(pairs), *values.shape[1:]), dtype=values.dtype)
        out[id_rows(keys, _edge_keys(canonical[name]))] = values
        columns[name] = out
    return columns


def to_geometry(mesh: Mapping[str, Any], whole: Mapping[str, Any] | None = None) -> Geometry:
    """The geometry of a kernel mesh, its rows merged back into points by stable ID, with `whole` as given."""
    ids = mesh["point_ids"]
    sizes = mesh.get("polygon_sizes")
    if sizes is None:
        sizes = np.full(len(mesh["indices"]), _TRIANGLE_SIZE, dtype=np.uint32)
    corner = _unfan(mesh["indices"], sizes)
    first, corner_point = _merge_points(ids, corner)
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
    for name, spec in mesh.get("attributes", {}).items():
        level = spec["level"]
        if level == "part":
            continue
        if level == "edge":
            edges[name] = spec
            continue
        values = spec["values"][rows[level]]
        columns[level][name] = values[:, 0] if values.shape[1:] == (1,) else values
    if edges:
        columns["edge"] = _unpack_edges(edges, ids[first])
    return Geometry(**columns, whole=whole or {})


def from_skeleton(skeleton: Skeleton) -> dict[str, Any]:
    """The kernel skeleton: the fields `kata._kata.Skeleton` takes, including `inherit_scale` and `follow`."""
    rig: dict[str, Any] = {"names": list(skeleton.names)} | {
        field: skeleton.joint[name] for name, field in JOINT_FIELDS.items()
    }
    for name, field in OPTIONAL_JOINT_FIELDS.items():
        if name in skeleton.joint:
            rig[field] = skeleton.joint[name]
    return rig


def to_skeleton(rig: Mapping[str, Any]) -> Skeleton:
    """The skeleton of a kernel skeleton; defaults `inherit_scale` to True and `follow` to -1 when absent."""
    count = len(rig["names"])
    joint = {name: rig[field] for name, field in JOINT_FIELDS.items()}
    inherit = rig.get("inherit_scales")
    follow = rig.get("follows")
    joint["inherit_scale"] = np.ones(count, bool) if inherit is None else np.asarray(inherit, dtype=bool)
    joint["follow"] = np.full(count, -1, dtype=np.int32) if follow is None else np.asarray(follow, dtype=np.int32)
    return Skeleton(rig["names"], joint)


def _rot_to_quat(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = 2.0 * float(np.sqrt(trace + 1.0))
        q = np.array(
            [(rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s, _QUAT_DIAG * s]
        )
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]))
        q = np.array(
            [_QUAT_DIAG * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[2, 1] - rot[1, 2]) / s]
        )
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]))
        q = np.array(
            [(rot[0, 1] + rot[1, 0]) / s, _QUAT_DIAG * s, (rot[1, 2] + rot[2, 1]) / s, (rot[0, 2] - rot[2, 0]) / s]
        )
    else:
        s = 2.0 * float(np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]))
        q = np.array(
            [(rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, _QUAT_DIAG * s, (rot[1, 0] - rot[0, 1]) / s]
        )
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 0.0 else np.array([0.0, 0.0, 0.0, 1.0])


def local_rigid_trs(skeleton: Skeleton, matrices: NDArray[Any]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Reconstruct local rigid (translation, rotation) from relative skinning matrices, preserving rest scale."""
    count = len(skeleton.names)
    if count == 0:
        return np.empty((0, _TRIANGLE_SIZE), dtype=np.float32), np.empty((0, _MAT_DIM), dtype=np.float32)
    rel = np.asarray(matrices, dtype=np.float64)
    if rel.shape != (count, _MAT_DIM, _MAT_DIM) or not np.isfinite(rel).all():
        message = f"Expected finite ({count}, 4, 4) skinning matrices; got shape {rel.shape}"
        raise ValueError(message)
    binds = np.linalg.inv(np.asarray(skeleton.joint["inverse_bind"], dtype=np.float64))
    world = rel @ binds
    parents = np.asarray(skeleton.joint["parent"], dtype=np.int64)
    rest_rot = np.asarray(skeleton.joint["rotation"], dtype=np.float64)
    rest_scale = np.asarray(skeleton.joint["scale"], dtype=np.float64)
    translations = np.empty((count, _TRIANGLE_SIZE), dtype=np.float32)
    rotations = np.empty((count, _MAT_DIM), dtype=np.float32)
    for j in range(count):
        parent = int(parents[j])
        local = world[j] if parent < 0 else np.linalg.solve(world[parent], world[j])
        translations[j] = local[:3, 3].astype(np.float32)
        linear = local[:3, :3]
        scale = rest_scale[j]
        if bool(np.all(np.abs(scale) > _SCALE_EPS)):
            linear = linear / scale[None, :]
        u, _, vt = np.linalg.svd(linear)
        rot = u @ vt
        if float(np.linalg.det(rot)) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vt
        quat = _rot_to_quat(rot)
        if float(np.dot(quat, rest_rot[j])) < 0.0:
            quat = -quat
        rotations[j] = quat.astype(np.float32)
    return translations, rotations


def rows_by_id(ids: NDArray[Any]) -> dict[int, list[int]]:
    table: dict[int, list[int]] = {}
    for row, pid in enumerate(ids):
        table.setdefault(int(pid), []).append(row)
    return table


def remap_skin_joints(
    joints: NDArray[np.uint16],
    weights: NDArray[np.float32],
    local_names: tuple[str, ...],
    names: tuple[str, ...],
    subject: str,
) -> NDArray[np.uint16]:
    weighted = weights > 0
    invalid = (joints >= len(local_names)) & weighted
    if invalid.any():
        bad = np.unique(joints[invalid]).tolist()
        message = f"{subject} has weighted skin_joint indices {bad} out of range for {len(local_names)} joints"
        raise ValueError(message)
    if local_names == names:
        return joints
    index = {name: i for i, name in enumerate(names)}
    remapped = np.zeros_like(joints)
    for local_i, name in enumerate(local_names):
        mask = joints == local_i
        if name in index:
            remapped[mask] = index[name]
        elif weighted[mask].any():
            message = (
                f"{subject} skin joint {name!r} is not in skeleton; "
                "call skin.extend_joints(geometry, skeleton) or rig.retarget(...) first"
            )
            raise ValueError(message)
    return remapped


def appended_skeleton(skeleton: Skeleton | None, rig: Mapping[str, Any]) -> Skeleton:
    """Keep existing joint settings when a kernel appends chains."""
    out = to_skeleton(rig)
    joint = dict(out.joint)
    for key in ("inherit_scale", "follow"):
        if skeleton and key in skeleton.joint:
            joint[key] = np.concatenate((skeleton.joint[key], joint[key][len(skeleton.names) :]))
    return Skeleton(out.names, joint)


def flip_winding(
    geometry: Geometry,
    corner_updates: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reverse polygon winding across all corner columns while keeping corner 0 fixed to preserve fan diagonals.

    Returns updated corner and whole dicts (remapping `whole["landmarks"]` triangle indices and swapping
    barycentric coordinates 1 and 2 so landmarks remain at the same physical point).
    """
    flipped = dict(corner_updates)
    if "size" not in geometry.face or len(geometry.face["size"]) == 0:
        return flipped, {}
    sizes = geometry.face["size"].astype(np.int64)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    perm = np.arange(int(sizes.sum()), dtype=np.int64)
    face_of = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    local = perm - starts[face_of]
    tail = local > 0
    perm[tail] = starts[face_of[tail]] + sizes[face_of[tail]] - local[tail]
    for key, values in geometry.corner.items():
        existing = flipped.get(key)
        current = values if existing is None else existing
        flipped[key] = current[perm]
    landmarks = geometry.whole.get("landmarks")
    if not landmarks or "id" not in geometry.face:
        return flipped, {}
    size_by_face = {int(fid): int(sz) for fid, sz in zip(geometry.face["id"], sizes, strict=True)}
    remapped: dict[str, Any] = {}
    for name, anchor in landmarks.items():
        sz = size_by_face.get(int(anchor["face"]))
        if sz is None or sz < _TRIANGLE_SIZE:
            remapped[name] = anchor
            continue
        bary = anchor["barycentric"]
        remapped[name] = {
            **anchor,
            "triangle": sz - _TRIANGLE_SIZE - int(anchor["triangle"]),
            "barycentric": [bary[0], bary[2], bary[1]],
        }
    return flipped, {"landmarks": remapped}


def triangle_starts(geometry: Geometry) -> NDArray[np.int64]:
    """First fan triangle row of each polygon."""
    counts = geometry.face["size"].astype(np.int64) - 2
    return np.asarray(np.cumsum(counts) - counts, dtype=np.int64)


def anchor_rows(geometry: Geometry, anchors: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert stable polygon anchors to native fan triangle rows."""
    starts = triangle_starts(geometry)
    rows = rows_by_id(geometry.face["id"])
    result = []
    for anchor in anchors:
        face, k = anchor["face"], anchor["triangle"]
        found = rows.get(face)
        if found is None or not 0 <= k < int(geometry.face["size"][found[-1]]) - 2:
            message = f"unknown face {face} or triangle {k}"
            raise ValueError(message)
        result.append({"face": int(starts[found[-1]] + k), "barycentric": anchor["barycentric"]})
    return result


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
    mesh["attributes"] = {k: v for k, v in mesh["attributes"].items() if not k.startswith("region/")}
    return mesh | _annotations(geometry)


def polygon_anchors(geometry: Geometry, anchors: Iterable[dict[str, Any]]) -> None:
    """Replace triangle rows in native results with stable polygon IDs and local fan indices."""
    starts = triangle_starts(geometry)
    faces = triangle_faces(geometry)
    for anchor in anchors:
        row = anchor["face"]
        index = faces[row]
        anchor.update(face=int(geometry.face["id"][index]), triangle=int(row - starts[index]))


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


def morph_bindings(poses: Mapping[str, Any]) -> dict[str, Any]:
    """Convert slot-based expression poses to per-part native morph bindings."""
    return {
        name: [
            {"part": bind["slot"].removeprefix("part/"), "morph": bind["morph"], "weight": bind["weight"]}
            for bind in pose["morphs"]
        ]
        for name, pose in poses.items()
    }


def expression_poses(bindings: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """Convert per-part native morph bindings to slot-based expression poses."""
    return {
        name: {
            "morphs": [
                {"slot": prefix + bind["part"], "morph": bind["morph"], "weight": bind["weight"]} for bind in binds
            ],
            "joints": {},
        }
        for name, binds in bindings.items()
    }


_VOLUME_REQUIRED_ARRAYS = frozenset({"surface_point_id", "cells", "interior_rest", "interior_position", "fiber"})


def surface_topology_digest(point_ids: NDArray[Any], tris: NDArray[Any]) -> str:
    """Canonical 16-hex SHA-256 digest of oriented surface triangles keyed by stable point IDs."""
    ids = np.asarray(point_ids, dtype=np.uint64)
    tri_arr = np.asarray(tris, dtype=np.intp).reshape(-1, _TRIANGLE_SIZE)
    if len(tri_arr) == 0:
        return hashlib.sha256(b"").hexdigest()[:16]
    tri_ids = ids[tri_arr]
    min_col = np.argmin(tri_ids, axis=1)
    rows = np.arange(len(tri_ids))
    canonical = np.stack(
        [tri_ids[rows, min_col], tri_ids[rows, (min_col + 1) % 3], tri_ids[rows, (min_col + 2) % 3]],
        axis=1,
    )
    order = np.lexsort((canonical[:, 2], canonical[:, 1], canonical[:, 0]))
    return hashlib.sha256(np.ascontiguousarray(canonical[order], dtype=np.uint64).tobytes()).hexdigest()[:16]


def surface_positions_digest(point_ids: NDArray[Any], positions: NDArray[Any]) -> str:
    """16-hex SHA-256 digest of float32 surface coordinates ordered by stable point ID."""
    ids = np.asarray(point_ids, dtype=np.uint64)
    pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    order = np.argsort(ids)
    # Adding +0.0 canonicalizes IEEE-754 -0.0 to +0.0 without altering nonzero values.
    ordered_pos = np.ascontiguousarray(pos[order], dtype=np.float32) + np.float32(0.0)
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(ids[order], dtype=np.uint64).tobytes())
    hasher.update(ordered_pos.tobytes())
    return hasher.hexdigest()[:16]


def _align_volume_arrays(
    vol_ids: NDArray[np.uint64],
    geom_ids: NDArray[np.uint64],
    cells: NDArray[np.uint32],
    surface_rest: NDArray[np.float64] | None,
    surface_position: NDArray[np.float64] | None,
) -> tuple[NDArray[np.uint32], NDArray[np.float64] | None, NDArray[np.float64] | None]:
    if np.array_equal(vol_ids, geom_ids):
        return cells, surface_rest, surface_position
    if len(vol_ids) != len(geom_ids) or not np.array_equal(np.sort(vol_ids), np.sort(geom_ids)):
        msg = "volume surface_point_id does not match geometry point IDs"
        raise ValueError(msg)
    n_surf = len(vol_ids)
    perm = id_rows(geom_ids, vol_ids).astype(np.uint32)
    aligned_cells = cells.copy()
    surf_mask = aligned_cells < n_surf
    aligned_cells[surf_mask] = perm[aligned_cells[surf_mask]]
    inv_perm = id_rows(vol_ids, geom_ids)
    aligned_rest = None if surface_rest is None else np.ascontiguousarray(surface_rest[inv_perm], dtype=np.float64)
    aligned_pos = (
        None if surface_position is None else np.ascontiguousarray(surface_position[inv_perm], dtype=np.float64)
    )
    return aligned_cells, aligned_rest, aligned_pos


def from_volume(volume: Data, geometry: Geometry) -> dict[str, Any]:
    """Validate a `Volume` `Data` against `geometry` and return typed arrays aligned to `geometry.point`."""
    if not isinstance(volume, Data):
        msg = f"expected a volume Data, got {type(volume).__name__}"
        raise TypeError(msg)
    meta = volume.value
    if not isinstance(meta, Mapping) or meta.get("kind") != "volume":
        msg = "expected a volume Data (kind='volume') from tet_mesh, tet_volume or tet_update"
        raise ValueError(msg)
    missing = _VOLUME_REQUIRED_ARRAYS - set(volume.arrays)
    if missing:
        msg = f"volume Data is missing required array(s): {sorted(missing)}"
        raise ValueError(msg)

    geom_ids = np.asarray(geometry.point["id"], dtype=np.uint64)
    if len(np.unique(geom_ids)) != len(geom_ids):
        msg = "geometry has duplicate point IDs; solid volumes require unique surface point IDs"
        raise ValueError(msg)
    actual_topo = surface_topology_digest(geom_ids, triangles(geometry))
    if actual_topo != meta.get("surface_topology_digest"):
        msg = "volume surface topology does not match geometry; rebuild with tet_mesh or tet_volume"
        raise ValueError(msg)

    vol_ids = np.asarray(volume.arrays["surface_point_id"], dtype=np.uint64)
    raw_cells = np.asarray(volume.arrays["cells"], dtype=np.uint32).reshape(-1, 4)
    raw_rest = (
        np.asarray(volume.arrays["surface_rest"], dtype=np.float64).reshape(-1, 3)
        if "surface_rest" in volume.arrays
        else None
    )
    raw_pos = (
        np.asarray(volume.arrays["surface_position"], dtype=np.float64).reshape(-1, 3)
        if "surface_position" in volume.arrays
        else None
    )
    cells, surface_rest, surface_position = _align_volume_arrays(vol_ids, geom_ids, raw_cells, raw_rest, raw_pos)
    geom_rest = geometry.point.get("rest", geometry.point["position"])
    rest_matches = surface_positions_digest(geom_ids, geom_rest) == meta.get("rest_surface_digest")
    return {
        "cells": np.ascontiguousarray(cells, dtype=np.uint32),
        "interior_rest": np.ascontiguousarray(volume.arrays["interior_rest"], dtype=np.float64).reshape(-1, 3),
        "interior_position": np.ascontiguousarray(volume.arrays["interior_position"], dtype=np.float64).reshape(-1, 3),
        "fiber": np.ascontiguousarray(volume.arrays["fiber"], dtype=np.float64),
        "stretch": float(meta.get("stretch", 1.0)),
        "cell_moduli_pa": (
            np.ascontiguousarray(volume.arrays["cell_moduli_pa"], dtype=np.float64).reshape(-1, 2)
            if "cell_moduli_pa" in volume.arrays
            else None
        ),
        "surface_rest": surface_rest,
        "surface_position": surface_position,
        "rest_surface_matches": rest_matches,
    }
