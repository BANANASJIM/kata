"""Gmsh 3D Delaunay tetrahedralization adapter: the sole place `gmsh` is imported.

Pure numeric kernel (zero Kata imports): takes closed manifold oriented surface triangles
(supporting multiple outer shells and enclosed inward cavities) and returns positively oriented
tetrahedra with exact zero boundary modification.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import TYPE_CHECKING, Any

import gmsh
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_GMSH_LOCK = threading.Lock()
_DIM_SURFACE = 2
_DIM_VOLUME = 3
_TRI_NODES = 3
_TET_NODES = 4
_MIN_CLOSED_TRIS = 4
_GMSH_TRI_TYPE = 2
_GMSH_TET_TYPE = 4
_WINDING_INSIDE = 0.5
_COORD_TOL = 1e-11
_DEFAULT_MAX_EDGE = 1e22


def backend_info() -> dict[str, Any]:
    """Return metadata describing the active Gmsh tetrahedralization backend."""
    version = getattr(gmsh, "GMSH_API_VERSION", None) or getattr(gmsh, "__version__", "unknown")
    return {"name": "gmsh", "version": str(version), "algorithm_3d": "hxt"}


def _canonical_tri(a: int, b: int, c: int) -> tuple[int, int, int]:
    if a <= b and a <= c:
        return (a, b, c)
    if b <= a and b <= c:
        return (b, c, a)
    return (c, a, b)


def _build_half_edge_map(n_pts: int, triangles: NDArray[np.uint32]) -> dict[tuple[int, int], int]:
    if triangles.ndim != 2 or triangles.shape[1] != _TRI_NODES or len(triangles) < _MIN_CLOSED_TRIS:  # noqa: PLR2004
        msg = f"triangles must have shape (F, 3) with F >= 4; got {triangles.shape}"
        raise ValueError(msg)
    if int(triangles.max()) >= n_pts:
        msg = f"triangle vertex index out of range for {n_pts} surface points"
        raise ValueError(msg)
    if len(np.unique(triangles)) != n_pts:
        msg = "surface has isolated vertices not referenced by any triangle"
        raise ValueError(msg)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    if bool(np.any((a == b) | (b == c) | (c == a))):
        msg = "surface contains degenerate triangles with repeated vertices"
        raise ValueError(msg)

    edge_to_face: dict[tuple[int, int], int] = {}
    for fi, (v0, v1, v2) in enumerate(triangles.tolist()):
        for edge in ((v0, v1), (v1, v2), (v2, v0)):
            if edge in edge_to_face:
                msg = f"surface is non-manifold or inconsistently oriented along edge {edge}"
                raise ValueError(msg)
            edge_to_face[edge] = fi

    for u, v in edge_to_face:
        if (v, u) not in edge_to_face:
            msg = f"surface is open along boundary edge ({u}, {v})"
            raise ValueError(msg)
    return edge_to_face


def _split_shells(triangles: NDArray[np.uint32], edge_to_face: dict[tuple[int, int], int]) -> list[NDArray[np.uint32]]:
    visited = np.zeros(len(triangles), dtype=bool)
    shells: list[NDArray[np.uint32]] = []
    seen_verts: set[int] = set()
    for start in range(len(triangles)):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            fi = queue.popleft()
            comp.append(fi)
            v0, v1, v2 = triangles[fi].tolist()
            for twin in ((v1, v0), (v2, v1), (v0, v2)):
                nbr = edge_to_face[twin]
                if not visited[nbr]:
                    visited[nbr] = True
                    queue.append(nbr)
        shell_tris = triangles[comp]
        shell_verts = set(np.unique(shell_tris).tolist())
        if seen_verts & shell_verts:
            msg = "distinct surface shells share a pinch vertex"
            raise ValueError(msg)
        seen_verts |= shell_verts
        shells.append(shell_tris)
    return shells


def _shell_signed_volume(positions: NDArray[np.float64], shell_tris: NDArray[np.uint32]) -> float:
    origin = positions[shell_tris[0, 0]]
    pa = positions[shell_tris[:, 0]] - origin
    pb = positions[shell_tris[:, 1]] - origin
    pc = positions[shell_tris[:, 2]] - origin
    return float(np.einsum("ij,ij->i", pa, np.cross(pb, pc)).sum() / 6.0)


def _winding_number(
    point: NDArray[np.float64], positions: NDArray[np.float64], shell_tris: NDArray[np.uint32]
) -> float:
    pa = positions[shell_tris[:, 0]] - point
    pb = positions[shell_tris[:, 1]] - point
    pc = positions[shell_tris[:, 2]] - point
    la = np.linalg.norm(pa, axis=1)
    lb = np.linalg.norm(pb, axis=1)
    lc = np.linalg.norm(pc, axis=1)
    num = np.einsum("ij,ij->i", pa, np.cross(pb, pc))
    den = (
        la * lb * lc
        + np.einsum("ij,ij->i", pa, pb) * lc
        + np.einsum("ij,ij->i", pb, pc) * la
        + np.einsum("ij,ij->i", pc, pa) * lb
    )
    return float(np.arctan2(num, den).sum() / (2.0 * math.pi))


def _group_volumes(positions: NDArray[np.float64], shells: list[NDArray[np.uint32]]) -> list[tuple[int, list[int]]]:
    outers: list[tuple[int, float]] = []
    cavities: list[int] = []
    for idx, shell in enumerate(shells):
        vol = _shell_signed_volume(positions, shell)
        if vol > 0.0:
            outers.append((idx, vol))
        elif vol < 0.0:
            cavities.append(idx)
        else:
            msg = f"surface shell {idx} encloses zero signed volume"
            raise ValueError(msg)
    if not outers:
        msg = "surface encloses no positive volume; orient outer shells outward"
        raise ValueError(msg)

    grouped: dict[int, list[int]] = {outer_idx: [] for outer_idx, _ in outers}
    for cav_idx in cavities:
        probe = positions[shells[cav_idx][0]].mean(axis=0)
        enclosing = [
            (outer_idx, outer_vol)
            for outer_idx, outer_vol in outers
            if _winding_number(probe, positions, shells[outer_idx]) > _WINDING_INSIDE
        ]
        if not enclosing:
            msg = f"inward-facing cavity shell {cav_idx} is not enclosed by any outward shell"
            raise ValueError(msg)
        owner = min(enclosing, key=lambda item: item[1])[0]
        grouped[owner].append(cav_idx)
    return [(outer_idx, grouped[outer_idx]) for outer_idx, _ in outers]


def _configure_gmsh(
    *,
    max_edge_m: float | None,
    min_edge_m: float | None,
    size_factor: float,
    optimize: bool,
) -> None:
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.option.setNumber("Mesh.MaxNumThreads1D", 1)
    gmsh.option.setNumber("Mesh.MaxNumThreads2D", 1)
    gmsh.option.setNumber("Mesh.MaxNumThreads3D", 1)
    gmsh.option.setNumber("Mesh.RandomSeed", 1)
    gmsh.option.setNumber("Mesh.RandomFactor", 1e-9)
    gmsh.option.setNumber("Mesh.RandomFactor3D", 1e-12)
    gmsh.option.setNumber("Mesh.Reproducible", 1)
    extend = 0 if max_edge_m is not None else 1
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", extend)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", extend)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFactor", float(size_factor))
    gmsh.option.setNumber("Mesh.MeshSizeMax", _DEFAULT_MAX_EDGE if max_edge_m is None else float(max_edge_m))
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0 if min_edge_m is None else float(min_edge_m))
    gmsh.option.setNumber("Mesh.Optimize", 1 if optimize else 0)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)


def _run_gmsh(  # noqa: PLR0913
    positions: NDArray[np.float64],
    shells: list[NDArray[np.uint32]],
    volume_groups: list[tuple[int, list[int]]],
    *,
    max_edge_m: float | None,
    min_edge_m: float | None,
    size_factor: float,
    optimize: bool,
) -> tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.uint64]]:
    with _GMSH_LOCK:
        if not gmsh.isInitialized():
            gmsh.initialize(argv=[], readConfigFiles=False, run=False, interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.clear()
        gmsh.model.add("kata_tet")
        try:
            _configure_gmsh(
                max_edge_m=max_edge_m,
                min_edge_m=min_edge_m,
                size_factor=size_factor,
                optimize=optimize,
            )
            elem_offset = 1
            for idx, shell_tris in enumerate(shells):
                surf_tag = idx + 1
                gmsh.model.addDiscreteEntity(_DIM_SURFACE, surf_tag)
                verts = np.unique(shell_tris)
                node_tags = (verts.astype(np.int64) + 1).tolist()
                node_coords = positions[verts].ravel().tolist()
                gmsh.model.mesh.addNodes(_DIM_SURFACE, surf_tag, node_tags, node_coords)
                elem_tags = list(range(elem_offset, elem_offset + len(shell_tris)))
                elem_offset += len(shell_tris)
                elem_nodes = (shell_tris.astype(np.int64) + 1).ravel().tolist()
                gmsh.model.mesh.addElementsByType(surf_tag, _GMSH_TRI_TYPE, elem_tags, elem_nodes)

            for outer_idx, cavity_idxs in volume_groups:
                loops = [gmsh.model.geo.addSurfaceLoop([outer_idx + 1])]
                loops.extend(gmsh.model.geo.addSurfaceLoop([cav + 1]) for cav in cavity_idxs)
                gmsh.model.geo.addVolume(loops)

            gmsh.model.geo.synchronize()
            if max_edge_m is not None:
                field_tag = gmsh.model.mesh.field.add("MathEval")
                gmsh.model.mesh.field.setString(field_tag, "F", repr(float(max_edge_m)))
                gmsh.model.mesh.field.setAsBackgroundMesh(field_tag)
            gmsh.model.mesh.generate(_DIM_VOLUME)

            raw_tags, raw_coords, _ = gmsh.model.mesh.getNodes()
            elem_types, _elem_tags, elem_node_tags = gmsh.model.mesh.getElements(_DIM_VOLUME)
            tet_chunks = [
                np.asarray(nodes, dtype=np.uint64).reshape(-1, _TET_NODES)
                for etype, nodes in zip(elem_types, elem_node_tags, strict=True)
                if int(etype) == _GMSH_TET_TYPE
            ]
            if not tet_chunks:
                msg = "gmsh generated zero tetrahedra"
                raise RuntimeError(msg)
            return (
                np.asarray(raw_tags, dtype=np.uint64),
                np.asarray(raw_coords, dtype=np.float64).reshape(-1, 3),
                np.vstack(tet_chunks),
            )
        finally:
            gmsh.clear()


def _verify_boundary_conformance(cells: NDArray[np.uint32], input_triangles: NDArray[np.uint32]) -> None:
    sides: dict[tuple[int, int, int], int] = {}
    for a, b, c, d in cells.tolist():
        for u, v, w in ((a, c, b), (a, b, d), (a, d, c), (b, c, d)):
            k0, k1, k2 = sorted((u, v, w))
            key_t = (k0, k1, k2)
            sign = 1 if ((u < v) ^ (v < w) ^ (w < u)) else -1
            prev = sides.get(key_t, 0)
            if prev == 0:
                sides[key_t] = sign
            elif prev == -sign:
                del sides[key_t]
            else:
                msg = f"gmsh produced overlapping cells on face {key_t}"
                raise RuntimeError(msg)

    got_boundary = {
        _canonical_tri(k0, k2, k1) if sign > 0 else _canonical_tri(k0, k1, k2) for (k0, k1, k2), sign in sides.items()
    }
    expected = {_canonical_tri(a, b, c) for a, b, c in input_triangles.tolist()}
    if got_boundary != expected:
        msg = (
            f"gmsh modified the surface boundary: expected {len(expected)} oriented boundary triangles, "
            f"got {len(got_boundary)}"
        )
        raise RuntimeError(msg)


def _extract_mesh(
    positions: NDArray[np.float64],
    triangles: NDArray[np.uint32],
    node_tags: NDArray[np.uint64],
    node_coords: NDArray[np.float64],
    tet_tags: NDArray[np.uint64],
) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
    n_surface = len(positions)
    tag_to_row = {int(tag): row for row, tag in enumerate(node_tags.tolist())}
    used_tags = np.unique(tet_tags)
    interior_tags = [int(t) for t in used_tags.tolist() if int(t) > n_surface]
    interior_tags.sort()

    for surf_i in range(n_surface):
        tag = surf_i + 1
        row = tag_to_row.get(tag)
        if row is None or float(np.linalg.norm(node_coords[row] - positions[surf_i])) > _COORD_TOL:
            msg = f"gmsh altered surface vertex {surf_i} (tag {tag})"
            raise RuntimeError(msg)

    tag_to_idx: dict[int, int] = {i + 1: i for i in range(n_surface)}
    interior_rows = [tag_to_row[tag] for tag in interior_tags]
    for offset, tag in enumerate(interior_tags):
        tag_to_idx[tag] = n_surface + offset
    interior = (
        np.ascontiguousarray(node_coords[interior_rows], dtype=np.float64)
        if interior_rows
        else np.empty((0, 3), dtype=np.float64)
    )

    max_tag = int(used_tags.max())
    lut = np.full(max_tag + 1, -1, dtype=np.int64)
    for tag, idx in tag_to_idx.items():
        lut[tag] = idx
    mapped = lut[tet_tags]
    if bool(np.any(mapped < 0)):
        msg = "gmsh referenced an unknown node tag in generated tetrahedra"
        raise RuntimeError(msg)
    cells = np.ascontiguousarray(mapped, dtype=np.uint32)

    all_pts = np.vstack([positions, interior]) if len(interior) else positions
    d1 = all_pts[cells[:, 1]] - all_pts[cells[:, 0]]
    d2 = all_pts[cells[:, 2]] - all_pts[cells[:, 0]]
    d3 = all_pts[cells[:, 3]] - all_pts[cells[:, 0]]
    det6 = np.einsum("ij,ij->i", d1, np.cross(d2, d3))
    if bool(np.any(det6 == 0.0)):
        msg = "gmsh produced a degenerate zero-volume tetrahedron"
        raise RuntimeError(msg)
    neg = det6 < 0.0
    if bool(np.any(neg)):
        c2 = cells[neg, 2].copy()
        cells[neg, 2] = cells[neg, 3]
        cells[neg, 3] = c2

    _verify_boundary_conformance(cells, triangles)
    return cells, interior


def _check_finite_bound(name: str, value: Any, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        msg = f"{name} must be a real number, got {type(value).__name__}"
        raise TypeError(msg)
    out = float(value)
    ok = math.isfinite(out) and (out >= 0.0 if allow_zero else out > 0.0)
    if not ok:
        bound = ">= 0" if allow_zero else "> 0"
        msg = f"{name} must be finite and {bound}, got {value!r}"
        raise ValueError(msg)
    return out


def _validate_sizing_params(
    *,
    max_edge_m: float | None,
    min_edge_m: float | None,
    size_factor: float,
) -> tuple[float | None, float | None, float]:
    max_e = None if max_edge_m is None else _check_finite_bound("max_edge_m", max_edge_m)
    min_e = None if min_edge_m is None else _check_finite_bound("min_edge_m", min_edge_m, allow_zero=True)
    if max_e is not None and min_e is not None and min_e > max_e:
        msg = f"min_edge_m ({min_e}) must be <= max_edge_m ({max_e})"
        raise ValueError(msg)
    factor = _check_finite_bound("size_factor", size_factor)
    return max_e, min_e, factor


def tetrahedralize(  # noqa: PLR0913
    positions: ArrayLike,
    triangles: ArrayLike,
    *,
    max_edge_m: float | None = None,
    min_edge_m: float | None = None,
    size_factor: float = 1.0,
    optimize: bool = True,
) -> dict[str, Any]:
    """Generate a boundary-conforming 3D Delaunay tetrahedral mesh inside closed surface triangle shells."""
    max_e, min_e, factor = _validate_sizing_params(
        max_edge_m=max_edge_m,
        min_edge_m=min_edge_m,
        size_factor=size_factor,
    )
    pts = np.ascontiguousarray(positions, dtype=np.float64)
    tris = np.ascontiguousarray(triangles, dtype=np.uint32)
    if pts.ndim != 2 or pts.shape[1] != _TRI_NODES:  # noqa: PLR2004
        msg = f"positions must have shape (N, 3); got {pts.shape}"
        raise ValueError(msg)
    if not bool(np.isfinite(pts).all()):
        msg = "positions must be finite"
        raise ValueError(msg)

    edge_to_face = _build_half_edge_map(len(pts), tris)
    shells = _split_shells(tris, edge_to_face)
    volume_groups = _group_volumes(pts, shells)
    node_tags, node_coords, tet_tags = _run_gmsh(
        pts,
        shells,
        volume_groups,
        max_edge_m=max_e,
        min_edge_m=min_e,
        size_factor=factor,
        optimize=optimize,
    )
    cells, interior = _extract_mesh(pts, tris, node_tags, node_coords, tet_tags)
    return {
        "cells": cells,
        "interior": interior,
        "backend": backend_info(),
    }
