"""Shared synthetic surfaces for fairing and relief tests."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import kata

if TYPE_CHECKING:
    from numpy.typing import NDArray


def tri_grid(side: int = 7, spacing: float = 0.1, *, id_start: int = 10) -> kata.Geometry:
    pts = np.array(
        [[spacing * (i % side), spacing * (i // side), 0.0] for i in range(side * side)],
        dtype=np.float32,
    )
    tris: list[list[int]] = []
    for y in range(side - 1):
        for x in range(side - 1):
            a = y * side + x
            tris.extend([[a, a + 1, a + side + 1], [a, a + side + 1, a + side]])
    return kata.Geometry.polygons(
        pts,
        tris,
        3,
        point_ids=np.arange(id_start, id_start + side * side, dtype=np.uint64),
        face_ids=np.arange(100, 100 + len(tris), dtype=np.uint64),
    )


def _split_edge(
    u: int,
    v: int,
    verts: list[NDArray[np.float64]],
    midpoints: dict[tuple[int, int], int],
) -> int:
    key = (min(u, v), max(u, v))
    if key in midpoints:
        return midpoints[key]
    mid = verts[u] + verts[v]
    mid /= np.linalg.norm(mid)
    idx = len(verts)
    verts.append(mid)
    midpoints[key] = idx
    return idx


def icosphere(subdivisions: int = 2, radius: float = 1.0) -> kata.Geometry:
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    verts: list[NDArray[np.float64]] = [
        v / np.linalg.norm(v)
        for v in (
            np.array(p, dtype=np.float64)
            for p in [
                [-1.0, phi, 0.0],
                [1.0, phi, 0.0],
                [-1.0, -phi, 0.0],
                [1.0, -phi, 0.0],
                [0.0, -1.0, phi],
                [0.0, 1.0, phi],
                [0.0, -1.0, -phi],
                [0.0, 1.0, -phi],
                [phi, 0.0, -1.0],
                [phi, 0.0, 1.0],
                [-phi, 0.0, -1.0],
                [-phi, 0.0, 1.0],
            ]
        )
    ]
    tris = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    for face in tris:
        a, b, c = verts[face[0]], verts[face[1]], verts[face[2]]
        if float(np.dot(a + b + c, np.cross(b - a, c - a))) < 0.0:
            face[1], face[2] = face[2], face[1]
    for _ in range(subdivisions):
        midpoints: dict[tuple[int, int], int] = {}
        next_tris: list[list[int]] = []
        for a_i, b_i, c_i in tris:
            ab = _split_edge(a_i, b_i, verts, midpoints)
            bc = _split_edge(b_i, c_i, verts, midpoints)
            ca = _split_edge(c_i, a_i, verts, midpoints)
            next_tris.extend([[a_i, ab, ca], [b_i, bc, ab], [c_i, ca, bc], [ab, bc, ca]])
        tris = next_tris
    pts = (np.asarray(verts) * radius).astype(np.float32)
    return kata.Geometry.polygons(
        pts,
        tris,
        3,
        point_ids=np.arange(1, 1 + len(pts), dtype=np.uint64),
        face_ids=np.arange(1, 1 + len(tris), dtype=np.uint64),
    )


def seamed_grid() -> tuple[kata.Geometry, int, int]:
    side = 5
    base = tri_grid(side=side, spacing=0.1)
    pts = base.point["position"].tolist()
    base_tris = base.corner["point"].reshape(-1, 3).tolist()
    seam_dup: list[int] = []
    for y in range(side):
        orig = y * side + 2
        seam_dup.append(len(pts))
        pts.append(list(pts[orig]))
    tris: list[list[int]] = []
    for face in base_tris:
        if any(v % side > 2 for v in face):
            tris.append([seam_dup[v // side] if v % side == 2 else v for v in face])
        else:
            tris.append(face)
    arr = np.asarray(pts, dtype=np.float32)
    seam_orig = 2 * side + 2
    seam_copy = seam_dup[2]
    arr[seam_orig, 2] = 0.05
    arr[seam_copy, 2] = 0.05
    morph = np.tile(np.array([0.0, 0.0, 0.02], dtype=np.float32), (len(arr), 1))
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(tris) * 3, 1))
    geom = kata.Geometry.polygons(
        arr,
        tris,
        3,
        point_ids=np.arange(100, 100 + len(arr), dtype=np.uint64),
        face_ids=np.arange(200, 200 + len(tris), dtype=np.uint64),
    ).replace(point={"morph/lift": morph}, corner={"normal": normals})
    return geom, seam_orig, seam_copy


def quad_grid(side: int = 5, spacing: float = 0.1, *, id_start: int = 10) -> kata.Geometry:
    pts = np.array(
        [[spacing * (i % side), spacing * (i // side), 0.0] for i in range(side * side)],
        dtype=np.float32,
    )
    quads = [
        [y * side + x, y * side + x + 1, (y + 1) * side + x + 1, (y + 1) * side + x]
        for y in range(side - 1)
        for x in range(side - 1)
    ]
    return kata.Geometry.polygons(
        pts,
        quads,
        4,
        point_ids=np.arange(id_start, id_start + side * side, dtype=np.uint64),
        face_ids=np.arange(100, 100 + len(quads), dtype=np.uint64),
    )


def rigid_matrix() -> np.ndarray:
    axis = np.array([0.3, -0.7, 0.648], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    angle = math.radians(117.0)
    kx, ky, kz = axis
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    rot = np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = [0.25, -0.4, 0.85]
    return mat
