"""Pure-array polygon mesh topology, boundary loops, row lookup, and deterministic ID derivation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

TRIANGLE = 3
MANIFOLD_EDGE_FACES = 2
EPS = 1e-12
ID_KIND_POINT = 0x00706F696E74
ID_KIND_FACE = 0x66616365
_U64_MASK = (1 << 64) - 1
_SPLITMIX_SEED = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB


@dataclass(frozen=True, slots=True)
class MeshTables:
    """Plain attribute mappings of a polygon mesh, independent of Kata value classes."""

    point: Mapping[str, Any]
    corner: Mapping[str, Any]
    face: Mapping[str, Any]
    edge: Mapping[str, Any]
    whole: Mapping[str, Any]


def same_rows(values: NDArray[Any], targets: NDArray[Any]) -> NDArray[np.bool_]:
    """Row-wise bitwise equality (treating floating-point values by raw bit pattern)."""
    cols = math.prod(values.shape[1:])
    a = values.reshape(len(values), cols)
    b = targets.reshape(len(targets), cols)
    if np.issubdtype(a.dtype, np.floating):
        bits = np.dtype(f"u{a.dtype.itemsize}")
        a, b = np.ascontiguousarray(a).view(bits), np.ascontiguousarray(b).view(bits)
    return np.asarray((a == b).all(axis=1))


def weld_tables(
    tables: MeshTables,
    first: NDArray[np.uint32],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, int], int]:
    """Build welded point/corner/edge replacement tables, differing attribute counts, and kept vertex count."""
    kept = first == np.arange(len(first), dtype=np.uint32)
    n_kept = int(kept.sum())
    slot = np.empty(len(first), dtype=np.uint32)
    slot[kept] = np.arange(n_kept, dtype=np.uint32)
    remap = slot[first]
    differing: dict[str, int] = {}
    for name, array in tables.point.items():
        if name == "position":
            continue
        count = int((~same_rows(array, array[first])).sum())
        if count:
            differing[name] = count
    point = {name: array[kept] for name, array in tables.point.items()}
    changes: dict[str, Mapping[str, Any]] = {"point": point, "corner": {"point": remap[tables.corner["point"]]}}
    if "point" in tables.edge:
        changes["edge"] = {"point": remap[tables.edge["point"]]}
    return changes, differing, n_kept


def sheets_pack_dict(built: Mapping[str, Any]) -> dict[str, Any]:
    """Convert raw native `sheets` output into the dict expected by `packing.to_geometry`."""
    faces = len(built["indices"])
    attributes: dict[str, Any] = {}
    for name, indices in built["regions"].items():
        mask = np.zeros(faces, dtype=bool)
        mask[indices] = True
        attributes[f"region/{name}"] = {"values": mask, "level": "face"}
    return {
        "positions": built["positions"],
        "indices": built["indices"],
        "point_ids": built["point_ids"],
        "face_ids": built["face_ids"],
        "uvs": built["uvs"],
        "normals": built["normals"],
        "morphs": {name: morph["positions"] for name, morph in built["morphs"].items()},
        "attributes": attributes,
    }


def flip_caps_report(point_ids: NDArray[Any], raw: Mapping[str, Any]) -> dict[str, Any]:
    """Translate row indices in native `flip_caps` output to stable point IDs."""
    return {
        "caps": [int(point_ids[row]) for row in raw["caps"]],
        "flips": [
            {
                "cap": int(point_ids[flip["cap"]]),
                "removed": [int(point_ids[row]) for row in flip["removed"]],
                "added": [int(point_ids[row]) for row in flip["added"]],
                "faces": flip["faces"],
            }
            for flip in raw["flips"]
        ],
        "kept": [int(point_ids[row]) for row in raw["kept"]],
        "finished": raw["finished"],
        "faces": raw["faces"],
        "hinge_faults": raw["hinge_faults"],
    }


def remap_flipped_corners(
    corner_table: Mapping[str, Any],
    triangles: NDArray[np.uint32],
    touched: list[int],
) -> dict[str, Any]:
    """Carry per-corner attributes onto rewired flipped faces by matching corner point rows."""
    corner: dict[str, Any] = {"point": triangles.reshape(-1)}
    extra = [name for name in corner_table if name != "point"]
    if not extra or not touched:
        return corner
    old_corners = corner_table["point"].reshape(-1, TRIANGLE)
    order = np.arange(len(corner_table["point"]), dtype=np.intp)
    pool: dict[int, int] = {}
    for face in touched:
        for slot in range(TRIANGLE):
            pool[int(old_corners[face, slot])] = face * TRIANGLE + slot
    for face in touched:
        local = {int(old_corners[face, slot]): face * TRIANGLE + slot for slot in range(TRIANGLE)}
        for slot in range(TRIANGLE):
            point = int(triangles[face, slot])
            order[face * TRIANGLE + slot] = local.get(point, pool[point])
    for name in extra:
        corner[name] = corner_table[name][order]
    return corner


def polygon_faces(corner: Mapping[str, Any], face: Mapping[str, Any]) -> list[list[int]]:
    """Unpack polygon corner point rows as a list of vertex index loops."""
    if "point" not in corner or "size" not in face:
        return []
    corners = corner["point"]
    sizes = face["size"]
    faces: list[list[int]] = []
    offset = 0
    for size in sizes:
        count = int(size)
        faces.append([int(corners[offset + idx]) for idx in range(count)])
        offset += count
    return faces


def count_directed_edges(
    faces: Sequence[Sequence[int]],
) -> tuple[dict[tuple[int, int], int], list[tuple[int, int]]]:
    """Count undirected edge incidences and list all directed face half-edges."""
    edge_counts: dict[tuple[int, int], int] = {}
    directed: list[tuple[int, int]] = []
    for face in faces:
        count = len(face)
        if count < TRIANGLE:
            message = f"degenerate face with {count} vertices"
            raise ValueError(message)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            if u == v:
                message = f"degenerate face edge with repeated vertex {u}"
                raise ValueError(message)
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            directed.append((u, v))
    return edge_counts, directed


def directed_boundary_edges(faces: Sequence[Sequence[int]]) -> dict[int, int]:
    """Map each manifold boundary vertex to its unique outgoing boundary neighbor."""
    edge_counts, directed = count_directed_edges(faces)
    if any(n > MANIFOLD_EDGE_FACES for n in edge_counts.values()):
        message = "non-manifold edge with more than two incident faces"
        raise ValueError(message)
    outgoing: dict[int, int] = {}
    for u, v in directed:
        key = (u, v) if u < v else (v, u)
        if edge_counts[key] == 1:
            if u in outgoing:
                message = "non-manifold boundary vertex with multiple outgoing boundary edges"
                raise ValueError(message)
            outgoing[u] = v
    return outgoing


def trace_boundary_loops(outgoing: Mapping[int, int]) -> list[list[int]]:
    """Trace closed directed boundary loops from an outgoing boundary map."""
    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(outgoing):
        if start in visited:
            continue
        loop: list[int] = []
        cur = start
        while cur not in visited:
            visited.add(cur)
            loop.append(cur)
            if cur not in outgoing:
                message = "open or non-manifold boundary chain"
                raise ValueError(message)
            cur = outgoing[cur]
        if cur != start:
            message = "open or non-manifold boundary chain"
            raise ValueError(message)
        loops.append(loop)
    return loops


def polygon_boundary_loops(faces: Sequence[Sequence[int]]) -> list[list[int]]:
    """Extract ordered closed open-boundary vertex loops from polygon faces."""
    return trace_boundary_loops(directed_boundary_edges(faces))


def polygon_boundary_edge_corners(
    corner: Mapping[str, Any],
    face: Mapping[str, Any],
) -> dict[tuple[int, int], tuple[int, int]]:
    """Map each single-face boundary edge `(min_u, max_v)` to its corner row pair."""
    if "point" not in corner or "size" not in face:
        return {}
    corners = corner["point"]
    sizes = face["size"]
    edge_counts: dict[tuple[int, int], int] = {}
    edge_corners: dict[tuple[int, int], tuple[int, int]] = {}
    offset = 0
    for size in sizes:
        count = int(size)
        for idx in range(count):
            c0 = offset + idx
            c1 = offset + (idx + 1) % count
            u, v = int(corners[c0]), int(corners[c1])
            key, pair = ((u, v), (c0, c1)) if u < v else ((v, u), (c1, c0))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            edge_corners[key] = pair
        offset += count
    return {key: pair for key, pair in edge_corners.items() if edge_counts[key] == 1}


def edge_uv_endpoints(
    corner_points: NDArray[Any],
    uv: NDArray[np.float64],
    edge_corners: Mapping[tuple[int, int], tuple[int, int]],
    u: int,
    v: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """UV coordinates at the endpoints `(u, v)` of a boundary or interior edge."""
    key = (u, v) if u < v else (v, u)
    if key in edge_corners:
        c_lo, c_hi = edge_corners[key]
        return (uv[c_lo], uv[c_hi]) if u < v else (uv[c_hi], uv[c_lo])
    hits_u = np.flatnonzero(corner_points == u)
    hits_v = np.flatnonzero(corner_points == v)
    if len(hits_u) == 0 or len(hits_v) == 0:
        missing = u if len(hits_u) == 0 else v
        message = f"vertex row {missing} has no incident corners"
        raise ValueError(message)
    return uv[int(hits_u[0])], uv[int(hits_v[0])]


def part_boundary(faces: Sequence[Sequence[int]]) -> tuple[set[tuple[int, int]], set[int]]:
    """Undirected single-face boundary edges and their incident vertex rows."""
    edge_counts = surviving_edge_counts(faces)
    edges = {key for key, n in edge_counts.items() if n == 1}
    verts = {v for edge in edges for v in edge}
    return edges, verts


def combined_edge_dirs(faces: Sequence[Sequence[int]]) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Map each undirected edge to every directed half-edge occurrence across faces."""
    edge_dirs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face in faces:
        count = len(face)
        for idx in range(count):
            u, v = face[idx], face[(idx + 1) % count]
            key = (u, v) if u < v else (v, u)
            edge_dirs.setdefault(key, []).append((u, v))
    return edge_dirs


def surviving_edge_counts(poly_faces: Sequence[Sequence[int]]) -> dict[tuple[int, int], int]:
    """Count non-degenerate undirected edges across polygon faces."""
    edge_counts: dict[tuple[int, int], int] = {}
    for verts in poly_faces:
        count = len(verts)
        for idx in range(count):
            u, v = verts[idx], verts[(idx + 1) % count]
            if u == v:
                continue
            ekey = (u, v) if u < v else (v, u)
            edge_counts[ekey] = edge_counts.get(ekey, 0) + 1
    return edge_counts


def face_edge_adjacency(
    poly_faces: Sequence[Sequence[int]],
) -> tuple[list[list[tuple[int, int]]], dict[tuple[int, int], list[int]]]:
    """Per-face undirected edge lists and edge-to-incident-faces lookup."""
    face_edges: list[list[tuple[int, int]]] = []
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for f_idx, verts in enumerate(poly_faces):
        count = len(verts)
        edges: list[tuple[int, int]] = []
        for idx in range(count):
            u, v = verts[idx], verts[(idx + 1) % count]
            ekey = (u, v) if u < v else (v, u)
            edges.append(ekey)
            edge_to_faces.setdefault(ekey, []).append(f_idx)
        face_edges.append(edges)
    return face_edges, edge_to_faces


def flood_fill_faces(
    n_faces: int,
    seed_faces: Sequence[int],
    face_edges: Sequence[Sequence[tuple[int, int]]],
    edge_to_faces: Mapping[tuple[int, int], Sequence[int]],
    blocked_edges: set[tuple[int, int]],
) -> NDArray[np.bool_]:
    """Flood-fill faces across unblocked shared edges starting from `seed_faces`."""
    kept = np.zeros(n_faces, dtype=bool)
    visited = set(blocked_edges)
    queue: deque[int] = deque(seed_faces)
    kept[list(seed_faces)] = True
    while queue:
        f_idx = queue.popleft()
        for ekey in face_edges[f_idx]:
            if ekey in visited:
                continue
            visited.add(ekey)
            for nbr in edge_to_faces[ekey]:
                if not kept[nbr]:
                    kept[nbr] = True
                    queue.append(nbr)
    return kept


def lookup_uint64_rows(
    ids: NDArray[np.uint64],
    wanted: NDArray[np.uint64],
    label: str,
) -> NDArray[np.intp]:
    """Resolve `wanted` uint64 IDs to row indices in `ids`, raising `ValueError` on missing IDs."""
    if len(ids) == 0:
        missing = [int(item) for item in wanted]
        message = f"unknown {label} IDs: {missing}"
        raise ValueError(message)
    order = np.argsort(ids)
    pos = np.searchsorted(ids, wanted, sorter=order).clip(max=len(order) - 1)
    rows = order[pos]
    matched = ids[rows] == wanted
    if not bool(matched.all()):
        missing = [int(item) for item in wanted[~matched]]
        message = f"unknown {label} IDs: {missing}"
        raise ValueError(message)
    return np.asarray(rows, dtype=np.intp)


def mix64(z: int) -> int:
    """SplitMix64 finalizer on one unsigned 64-bit integer."""
    z &= _U64_MASK
    z = ((z ^ (z >> 30)) * _SPLITMIX_M1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _SPLITMIX_M2) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def mix64_array(z: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Vectorized SplitMix64 finalizer over a `uint64` array."""
    with np.errstate(over="ignore"):
        x = (z ^ (z >> np.uint64(30))) * np.uint64(_SPLITMIX_M1)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(_SPLITMIX_M2)
        return np.asarray(x ^ (x >> np.uint64(31)), dtype=np.uint64)


def part_id_seed(kind: int, part_name: str) -> int:
    """Deterministic 64-bit seed derived from element kind tag and UTF-8 part name."""
    encoded = part_name.encode("utf-8")
    state = mix64(_SPLITMIX_SEED ^ mix64(kind))
    state = mix64(state ^ mix64(len(encoded)))
    for start in range(0, len(encoded), 8):
        word = int.from_bytes(encoded[start : start + 8].ljust(8, b"\x00"), "little")
        state = mix64(state ^ mix64(word))
    return state


def derive_part_ids(kind: int, part_name: str, orig_ids: NDArray[Any]) -> NDArray[np.uint64]:
    """Derive deterministic part-namespaced `uint64` IDs from original element IDs."""
    ids = np.asarray(orig_ids, dtype=np.uint64)
    if len(ids) == 0:
        return np.empty(0, dtype=np.uint64)
    seed = np.uint64(part_id_seed(kind, part_name))
    with np.errstate(over="ignore"):
        return mix64_array(seed ^ mix64_array(ids))


def ensure_unique_u64(ids: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Resolve any accidental `uint64` collisions deterministically via probed SplitMix64."""
    if len(ids) <= 1 or len(np.unique(ids)) == len(ids):
        return ids
    out = ids.copy()
    seen: set[int] = set()
    for idx, raw in enumerate(out.tolist()):
        val = int(raw)
        if val in seen:
            probe = 1
            candidate = mix64(val ^ mix64(probe))
            while candidate in seen:
                probe += 1
                candidate = mix64(val ^ mix64(probe))
            val = candidate
            out[idx] = np.uint64(val)
        seen.add(val)
    return out
