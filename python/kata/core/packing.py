"""Geometry and Skeleton as the plain arrays numeric kernels take, and back.

`from_geometry()` splits points at differing corner values such as UV seams and hard normals.
Split rows share the original stable ID. Native fields carry standard columns, `morphs` carries
`morph/<name>`, and `attributes` carries other columns with their element level and transfer rule.
The caller retains whole attributes.

`surface()` keeps unsplit point rows and packs regions, landmarks, morphs and skin for topology
and deformation kernels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core import standard
from kata.core.value import Geometry, Skeleton

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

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
MORPH = "morph/"
EDGE_PAIR = np.dtype([("a", np.uint64), ("b", np.uint64)])


def _fan(corners: NDArray[Any], sizes: NDArray[Any]) -> NDArray[Any]:
    """Each polygon of `sizes` consecutive corners as triangles fanned from its first corner."""
    count = sizes.astype(np.int64) - 2
    first = np.repeat(np.cumsum(sizes, dtype=np.int64) - sizes, count)
    step = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count)
    return np.stack([corners[first], corners[first + step + 1], corners[first + step + 2]], axis=1)


def _unfan(triangles: NDArray[Any], sizes: NDArray[Any]) -> NDArray[Any]:
    """The corners `_fan` made the triangles from."""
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


def _bytes(array: NDArray[Any]) -> NDArray[np.uint8]:
    width = int(np.prod(array.shape[1:], dtype=int)) * array.dtype.itemsize
    return np.ascontiguousarray(array).view(np.uint8).reshape(len(array), width)


def _first(ids: NDArray[Any]) -> NDArray[Any]:
    """Row index of the first occurrence of each unique stable ID, in first-seen order."""
    return np.sort(np.unique(ids, return_index=True)[1])


def _rows(ids: NDArray[Any], wanted: NDArray[Any]) -> NDArray[Any]:
    """The row in `ids` of each wanted ID."""
    order = np.argsort(ids)
    return order[np.searchsorted(ids, wanted, sorter=order)]


def _edge_keys(edges: NDArray[Any]) -> NDArray[Any]:
    return np.ascontiguousarray(edges, dtype=np.uint64).view(EDGE_PAIR).ravel()


def from_geometry(geometry: Geometry) -> dict[str, Any]:
    """The kernel mesh of a geometry: the fields `kata._kata.Part` takes, as arrays and plain data."""
    used = geometry.corner["point"]
    unused = np.setdiff1d(np.arange(len(geometry.point["id"])), used)
    point = np.concatenate([used, unused])
    corner = {
        name: np.concatenate([array, np.zeros((len(unused), *array.shape[1:]), array.dtype)])
        for name, array in geometry.corner.items()
        if name != "point"
    }
    key = np.concatenate([_bytes(point.astype(">u4")), *map(_bytes, corner.values())], axis=1)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    rows: dict[str, Any] = {"point": point[first], "corner": first, "face": slice(None), "edge": slice(None)}
    mesh: dict[str, Any] = {
        "indices": _fan(inverse[: len(used)].astype(np.uint32), geometry.face["size"]),
        "morphs": {},
        "attributes": {},
    }
    for element in standard.ELEMENTS:
        source = corner if element == "corner" else getattr(geometry, element)
        for name, array in source.items():
            values = array[rows[element]]
            if (element, name) in FIELDS:
                mesh[FIELDS[element, name]] = values
            elif element == "point" and name.startswith(MORPH):
                mesh["morphs"][name.removeprefix(MORPH)] = values
            elif (element, name) == ("edge", "point"):
                # Without faces or edge attributes the native mesh would lose the curves.
                if not len(used):
                    mesh["attributes"][name] = {
                        "values": values.astype(np.int32),
                        "level": element,
                        "carry": "derive",
                        "edges": geometry.point["id"][values],
                    }
            else:
                spec = {"values": values, "level": element}
                carry = standard.attribute(standard.GEOMETRY[element], name).get("transfer")
                spec |= {"carry": carry} if carry else {}
                if element == "edge":
                    spec["edges"] = np.sort(geometry.point["id"][geometry.edge["point"]], axis=1)
                mesh["attributes"][name] = spec
    return mesh


def _unpack_edges(edges: Mapping[str, Mapping[str, Any]], point_ids: NDArray[Any]) -> dict[str, Any]:
    canonical = {name: np.sort(spec["edges"], axis=1) for name, spec in edges.items()}
    if "point" in edges:
        pairs = edges["point"]["edges"]
    else:
        all_edges = np.concatenate(list(canonical.values()))
        pairs = all_edges[_first(_edge_keys(all_edges))]
    columns: dict[str, Any] = {"point": _rows(point_ids, pairs)}
    keys = _edge_keys(np.sort(pairs, axis=1))
    for name, spec in edges.items():
        if name == "point":
            continue
        values = spec["values"]
        values = values[:, 0] if values.shape[1:] == (1,) else values
        out = np.zeros((len(pairs), *values.shape[1:]), dtype=values.dtype)
        out[_rows(keys, _edge_keys(canonical[name]))] = values
        columns[name] = out
    return columns


def to_geometry(mesh: Mapping[str, Any], whole: Mapping[str, Any] | None = None) -> Geometry:
    """The geometry of a kernel mesh, its rows merged back into points by stable ID, with `whole` as given."""
    ids = mesh["point_ids"]
    first = _first(ids)
    sizes = mesh.get("polygon_sizes")
    if sizes is None:
        sizes = np.full(len(mesh["indices"]), 3, dtype=np.uint32)
    corner = _unfan(mesh["indices"], sizes)
    rows: dict[str, Any] = {"point": first, "corner": corner, "face": slice(None), "edge": slice(None)}
    columns: dict[str, dict[str, Any]] = {element: {} for element in standard.ELEMENTS}
    columns["corner"]["point"] = _rows(ids[first], ids[corner])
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
    """The kernel skeleton: the fields `kata._kata.Skeleton` takes. It does not carry `inherit_scale` or `follow`."""
    return {"names": list(skeleton.names)} | {field: skeleton.joint[name] for name, field in JOINT_FIELDS.items()}


def to_skeleton(rig: Mapping[str, Any]) -> Skeleton:
    """The skeleton of a kernel skeleton: every joint inherits scale and follows no other joint."""
    count = len(rig["names"])
    joint = {name: rig[field] for name, field in JOINT_FIELDS.items()}
    return Skeleton(rig["names"], joint | {"inherit_scale": np.ones(count, bool), "follow": np.full(count, -1)})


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
            message = f"{subject} skin joint {name!r} is not in skeleton"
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


def triangle_starts(geometry: Geometry) -> NDArray[np.int64]:
    """First fan triangle row of each polygon."""
    counts = geometry.face["size"].astype(np.int64) - 2
    return np.asarray(np.cumsum(counts) - counts, dtype=np.int64)


def anchor_rows(geometry: Geometry, anchors: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert stable polygon anchors to native fan triangle rows."""
    starts = triangle_starts(geometry)
    rows = {int(face): i for i, face in enumerate(geometry.face["id"])}
    result = []
    for anchor in anchors:
        face, k = anchor["face"], anchor["triangle"]
        if face not in rows or not 0 <= k < int(geometry.face["size"][rows[face]]) - 2:
            message = f"unknown face {face} or triangle {k}"
            raise ValueError(message)
        result.append({"face": int(starts[rows[face]] + k), "barycentric": anchor["barycentric"]})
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
