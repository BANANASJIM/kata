"""Pure-array face subset extraction and region mask tagging."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.topology import (
    MANIFOLD_EDGE_FACES,
    TRIANGLE,
    face_edge_adjacency,
    flood_fill_faces,
    lookup_uint64_rows,
    polygon_faces,
    surviving_edge_counts,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.topology import MeshTables


def extract_mask_by_faces(face_ids: NDArray[np.uint64], wanted: NDArray[np.uint64]) -> NDArray[np.bool_]:
    """Boolean face selection mask from validated stable `uint64` face IDs."""
    rows = lookup_uint64_rows(face_ids, wanted, "face")
    mask = np.zeros(len(face_ids), dtype=bool)
    mask[rows] = True
    return mask


def validate_seam_ids(seam_ids: NDArray[np.uint64]) -> None:
    """Validate seam point ID array length and uniqueness."""
    if len(seam_ids) < TRIANGLE:
        message = f"seam must have at least {TRIANGLE} unique point IDs"
        raise ValueError(message)
    if len(np.unique(seam_ids)) != len(seam_ids):
        message = "seam contains duplicate point IDs"
        raise ValueError(message)


def _resolve_seam_edges(
    seam_rows: Sequence[int],
    edge_to_faces: Mapping[tuple[int, int], Sequence[int]],
    point_ids: NDArray[np.uint64],
) -> list[tuple[int, int]]:
    seam_edge_keys: list[tuple[int, int]] = []
    count = len(seam_rows)
    for idx, u in enumerate(seam_rows):
        v = seam_rows[(idx + 1) % count]
        ekey = (u, v) if u < v else (v, u)
        inc = edge_to_faces.get(ekey)
        if inc is None:
            message = f"seam edge ({int(point_ids[u])}, {int(point_ids[v])}) does not exist in mesh"
            raise ValueError(message)
        if len(inc) > MANIFOLD_EDGE_FACES:
            message = f"seam edge ({int(point_ids[u])}, {int(point_ids[v])}) is non-manifold ({len(inc)} faces)"
            raise ValueError(message)
        seam_edge_keys.append(ekey)
    return seam_edge_keys


def extract_mask_by_seam(
    tables: MeshTables,
    seam_ids: NDArray[np.uint64],
    keep_arr: NDArray[np.uint64],
) -> NDArray[np.bool_]:
    """Partition faces along a closed seam loop and keep the side containing `keep_arr[0]`."""
    point_ids = np.asarray(tables.point["id"], dtype=np.uint64)
    seam_rows = [int(row) for row in lookup_uint64_rows(point_ids, seam_ids, "seam point")]
    keep_row = int(lookup_uint64_rows(point_ids, keep_arr, "keep_point")[0])
    keep_id = int(keep_arr[0])
    if keep_row in set(seam_rows):
        message = f"keep_point {keep_id} lies on the seam; choose a point strictly on the kept side"
        raise ValueError(message)

    poly_faces = polygon_faces(tables.corner, tables.face)
    face_edges, edge_to_faces = face_edge_adjacency(poly_faces)
    seed_faces = [f_idx for f_idx, verts in enumerate(poly_faces) if keep_row in verts]
    if not seed_faces:
        message = f"keep_point {keep_id} does not belong to any face"
        raise ValueError(message)

    seam_edge_keys = _resolve_seam_edges(seam_rows, edge_to_faces, point_ids)
    kept = flood_fill_faces(len(poly_faces), seed_faces, face_edges, edge_to_faces, set(seam_edge_keys))
    for ekey in seam_edge_keys:
        inc = edge_to_faces[ekey]
        has_kept = any(kept[f] for f in inc)
        has_discarded = any(not kept[f] for f in inc)
        if not (has_kept and has_discarded):
            u, v = ekey
            message = f"seam does not partition the mesh at edge ({int(point_ids[u])}, {int(point_ids[v])})"
            raise ValueError(message)
    return kept


def mask_inside_border(
    tables: MeshTables, border: NDArray[np.intp], seeds: NDArray[np.bool_] | None
) -> NDArray[np.bool_]:
    """Faces on one side of closed lines of point row pairs: the side of the seed faces, else the smaller one."""
    poly_faces = polygon_faces(tables.corner, tables.face)
    face_edges, edge_to_faces = face_edge_adjacency(poly_faces)
    point_ids = np.asarray(tables.point["id"], dtype=np.uint64)
    walls = {(int(min(u, v)), int(max(u, v))) for u, v in border}
    for u, v in walls:
        if (u, v) not in edge_to_faces:
            message = f"border: no polygon edge between points {int(point_ids[u])} and {int(point_ids[v])}"
            raise ValueError(message)

    def side(start: list[int]) -> NDArray[np.bool_]:
        kept: NDArray[np.bool_] = flood_fill_faces(len(poly_faces), start, face_edges, edge_to_faces, walls)
        return kept

    if seeds is not None:
        found = side(np.flatnonzero(seeds).tolist())
    else:
        sides: list[NDArray[np.bool_]] = []
        for face in sorted({f for wall in walls for f in edge_to_faces[wall]}):
            if not any(known[face] for known in sides):
                sides.append(side([face]))
        if len(sides) > MANIFOLD_EDGE_FACES:
            message = f"border: these lines leave {len(sides)} sides; give a point or face of the one you mean"
            raise ValueError(message)
        points = np.asarray(tables.point["position"], dtype=np.float64)
        areas = np.array([np.linalg.norm(_area_vector(points[verts])) for verts in poly_faces])
        found = min(sides, key=lambda one: float(areas[one].sum()))
    if any(all(found[f] for f in edge_to_faces[wall]) and len(edge_to_faces[wall]) > 1 for wall in walls):
        message = "border: these lines do not close, so there is no inside; check that they meet end to end"
        raise ValueError(message)
    return found


def _area_vector(ring: NDArray[np.float64]) -> NDArray[np.float64]:
    spokes = ring[1:] - ring[0]
    return np.asarray(np.cross(spokes[:-1], spokes[1:]).sum(axis=0) / 2)


def _extract_edges(
    edge: Mapping[str, Any],
    surviving_edges: Mapping[tuple[int, int], int],
    remap: NDArray[np.int64],
) -> dict[str, Any]:
    if "point" not in edge:
        return {}
    edge_pts = np.asarray(edge["point"], dtype=np.intp)
    keep_edge = np.array(
        [((int(u), int(v)) if u < v else (int(v), int(u))) in surviving_edges for u, v in edge_pts],
        dtype=bool,
    )
    out_edge: dict[str, Any] = {"point": remap[edge_pts[keep_edge]].astype(np.uint32)}
    for name, arr in edge.items():
        if name != "point":
            out_edge[name] = arr[keep_edge]
    return out_edge


def _extract_whole(whole: Mapping[str, Any], surviving_face_ids: NDArray[np.uint64]) -> dict[str, Any]:
    out_whole: dict[str, Any] = dict(whole)
    if "landmarks" in out_whole and isinstance(out_whole["landmarks"], Mapping):
        surviving = {int(fid) for fid in surviving_face_ids}
        filtered = {k: v for k, v in out_whole["landmarks"].items() if int(v["face"]) in surviving}
        if filtered:
            out_whole["landmarks"] = filtered
        else:
            out_whole.pop("landmarks")
    return out_whole


def compact_extracted(tables: MeshTables, keep_face: NDArray[np.bool_]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compact surviving points, corners, faces, edges, and landmarks and build the extraction report."""
    keep_corner = np.repeat(keep_face, tables.face["size"])
    kept_corner_pts = np.asarray(tables.corner["point"][keep_corner], dtype=np.intp)
    n_points = len(tables.point["position"])
    keep_point = np.zeros(n_points, dtype=bool)
    keep_point[kept_corner_pts] = True
    remap = np.full(n_points, -1, dtype=np.int64)
    remap[keep_point] = np.arange(int(keep_point.sum()), dtype=np.int64)

    poly_faces = polygon_faces(tables.corner, tables.face)
    kept_faces = [verts for verts, keep in zip(poly_faces, keep_face, strict=True) if keep]
    edge_counts = surviving_edge_counts(kept_faces)
    boundary_edges = sum(1 for n in edge_counts.values() if n == 1)

    out_point = {name: arr[keep_point] for name, arr in tables.point.items()}
    out_corner = {
        name: remap[kept_corner_pts].astype(np.uint32) if name == "point" else arr[keep_corner]
        for name, arr in tables.corner.items()
    }
    out_face = {name: arr[keep_face] for name, arr in tables.face.items()}
    out_edge = _extract_edges(tables.edge, edge_counts, remap)
    out_whole = _extract_whole(tables.whole, np.asarray(out_face["id"], dtype=np.uint64))
    out_tables = {
        "point": out_point,
        "corner": out_corner,
        "face": out_face,
        "edge": out_edge,
        "whole": out_whole,
    }
    n_faces_before, n_faces_after = len(tables.face["size"]), len(out_face["size"])
    report = {
        "points": [n_points, len(out_point["position"])],
        "faces": [n_faces_before, n_faces_after],
        "removed_faces": n_faces_before - n_faces_after,
        "boundary_edges": boundary_edges,
    }
    return out_tables, report


def validate_region_name(name: str) -> str:
    """Validate a region tag name (non-empty, stripped, without `'region/'` prefix)."""
    if not isinstance(name, str):
        message = f"region name must be a str, got {type(name).__name__}"
        raise TypeError(message)
    if not name or not name.strip():
        message = "region name must be a non-empty string"
        raise ValueError(message)
    if name != name.strip():
        message = f"region name {name!r} must not have leading or trailing whitespace"
        raise ValueError(message)
    if name.startswith("region/"):
        message = f"region name {name!r} must not include the 'region/' prefix"
        raise ValueError(message)
    return name


def tag_mask_by_faces(face_ids: NDArray[np.uint64], wanted: NDArray[np.uint64]) -> NDArray[np.bool_]:
    """Boolean face mask selecting `wanted` face IDs (allowing empty selection)."""
    selected = np.zeros(len(face_ids), dtype=bool)
    if len(wanted) > 0:
        selected[lookup_uint64_rows(face_ids, wanted, "face")] = True
    return selected


def tag_mask_by_points(
    tables: MeshTables,
    wanted: NDArray[np.uint64],
    *,
    all_points: bool,
) -> NDArray[np.bool_]:
    """Boolean face mask selecting faces touching any (or all) of `wanted` stable point IDs."""
    n_faces = len(tables.face["size"])
    if len(wanted) == 0:
        return np.zeros(n_faces, dtype=bool)
    point_ids = np.asarray(tables.point["id"], dtype=np.uint64)
    rows = lookup_uint64_rows(point_ids, wanted, "point")
    if n_faces == 0:
        return np.zeros(0, dtype=bool)
    point_mask = np.zeros(len(point_ids), dtype=bool)
    point_mask[rows] = True
    sizes = np.asarray(tables.face["size"], dtype=np.int64)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    corner_hit = point_mask[tables.corner["point"]]
    if all_points:
        return np.asarray(np.logical_and.reduceat(corner_hit, starts), dtype=bool)
    return np.asarray(np.logical_or.reduceat(corner_hit, starts), dtype=bool)
