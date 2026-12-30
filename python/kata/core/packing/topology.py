"""Polygon fan triangulation, winding reversal, and polygon/triangle anchor conversion."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.core.packing.ids import rows_by_id
from kata.core.value import is_int_element

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from numpy.typing import NDArray

    from kata.core.value import Geometry

TRIANGLE_SIZE = 3


def fan(corners: NDArray[Any], sizes: NDArray[Any]) -> NDArray[Any]:
    """Each polygon of `sizes` consecutive corners as triangles fanned from its first corner."""
    if len(sizes) == 0:
        return np.empty((0, TRIANGLE_SIZE), dtype=corners.dtype)
    if bool(np.all(sizes == TRIANGLE_SIZE)):
        return corners.reshape(-1, TRIANGLE_SIZE)
    count = sizes.astype(np.int64) - 2
    first = np.repeat(np.cumsum(sizes, dtype=np.int64) - sizes, count)
    step = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count)
    return np.stack([corners[first], corners[first + step + 1], corners[first + step + 2]], axis=1)


def unfan(triangles_arr: NDArray[Any], sizes: NDArray[Any]) -> NDArray[Any]:
    """The corners `fan` made the triangles from."""
    if len(sizes) == 0:
        return np.empty(0, dtype=triangles_arr.dtype)
    if bool(np.all(sizes == TRIANGLE_SIZE)):
        return triangles_arr.ravel()
    count = sizes.astype(np.int64) - 2
    keep = np.ones(triangles_arr.shape, dtype=bool)
    keep[:, :2] = False
    keep[np.cumsum(count) - count, :2] = True
    return triangles_arr[keep]


def has_faces(geometry: Geometry) -> bool:
    return "point" in geometry.corner and "size" in geometry.face and len(geometry.face["size"]) > 0


def triangles(geometry: Geometry) -> NDArray[Any]:
    """Point rows of each triangle, polygons fanned from their first corner, in the order kernels number them."""
    return fan(geometry.corner["point"], geometry.face["size"])


def triangles_if_any(geometry: Geometry) -> NDArray[Any]:
    """`triangles`, or no rows for a geometry of points or lines alone."""
    return triangles(geometry) if has_faces(geometry) else np.empty((0, TRIANGLE_SIZE), dtype=np.uint32)


def polygon_topology_digest(geometry: Geometry) -> str:
    """Fingerprint polygon IDs, sizes and winding by stable point ID, independent of point row order."""
    ids = geometry.point["id"]
    corners = geometry.corner["point"]
    sizes = geometry.face["size"]
    faces = geometry.face["id"]
    if (
        len(faces) != len(sizes)
        or sizes.sum() != len(corners)
        or np.any(sizes < TRIANGLE_SIZE)
        or np.any(corners >= len(ids))
    ):
        msg = "invalid polygon topology"
        raise ValueError(msg)
    digest = hashlib.sha256()
    for column in (np.sort(ids), faces, sizes, ids[corners]):
        digest.update(len(column).to_bytes(8, "little"))
        digest.update(np.ascontiguousarray(column).tobytes())
    return digest.hexdigest()


def triangle_faces(geometry: Geometry) -> NDArray[np.intp]:
    """Polygon face row of each triangle in `triangles(geometry)`."""
    sizes = geometry.face["size"]
    return np.repeat(np.arange(len(sizes), dtype=np.intp), sizes.astype(np.int64) - 2)


def triangle_starts(geometry: Geometry) -> NDArray[np.int64]:
    """First fan triangle row of each polygon."""
    counts = geometry.face["size"].astype(np.int64) - 2
    return np.asarray(np.cumsum(counts) - counts, dtype=np.int64)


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
        if sz is None or sz < TRIANGLE_SIZE:
            remapped[name] = anchor
            continue
        bary = anchor["barycentric"]
        remapped[name] = {
            **anchor,
            "triangle": sz - TRIANGLE_SIZE - int(anchor["triangle"]),
            "barycentric": [bary[0], bary[2], bary[1]],
        }
    return flipped, {"landmarks": remapped}


def anchor_rows(geometry: Geometry, anchors: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert stable polygon anchors to native fan triangle rows."""
    starts = triangle_starts(geometry)
    rows = rows_by_id(geometry.face["id"])
    result = []
    for anchor in anchors:
        face, k = anchor["face"], anchor["triangle"]
        if not is_int_element(face) or not is_int_element(k):
            message = "anchor face and triangle must be integers"
            raise ValueError(message)
        found = rows.get(face)
        if found is None or not 0 <= k < int(geometry.face["size"][found[-1]]) - 2:
            message = f"unknown face {face} or triangle {k}"
            raise ValueError(message)
        result.append({"face": int(starts[found[-1]] + k), "barycentric": anchor["barycentric"]})
    return result


def polygon_anchors(geometry: Geometry, anchors: Iterable[dict[str, Any]]) -> None:
    """Replace triangle rows in native results with stable polygon IDs and local fan indices."""
    starts = triangle_starts(geometry)
    faces = triangle_faces(geometry)
    for anchor in anchors:
        row = anchor["face"]
        if not is_int_element(row) or not 0 <= row < len(faces):
            message = f"anchor face must be a triangle row in [0, {len(faces)}), got {row!r}"
            raise ValueError(message)
        index = faces[row]
        anchor.update(face=int(geometry.face["id"][index]), triangle=int(row - starts[index]))
