"""What about a drawn stroke would go unseen or fold over itself."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import intersecting_faces, ray_hits
from kata.kernels.stroke.cut import Cut
from kata.kernels.stroke.line import REST, XYZ, Surface, dot

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from kata.kernels.stroke.draw import Drawn

type Array = NDArray[np.float64]

# How far under the skin still counts as on it, in metres.
_ON = 1e-5
# Minimum triangle area norm, opposing-normal threshold, and dihedral fold-back cosine (~18 deg).
_AREA_EPS = 1e-14
_FOLD_DOT = -0.5
_CREASES_COS = 0.95
_EDGE_EPS = 1e-9
_MIN_GRID = 2
_MIN_CLOSED_COLS = 4


def hidden(surface: Surface, drawn: Drawn) -> float:
    """How deep under the skin a stroke that lies there whole is at its deepest, or 0."""
    points = drawn.states[REST].reshape(-1, XYZ)
    skin = surface.nearest(points)
    normal = skin.read(surface.normals(REST))
    deep = dot(skin.read(surface.positions) - points, normal)[:, 0]
    if deep.min() <= _ON:
        return 0.0
    # Beside an open edge the skin next to a point says nothing. It is covered only where there is skin over it.
    hits = ray_hits(surface.positions.astype(np.float32), surface.triangles, points, normal)
    over = np.full(len(points), np.inf)
    np.minimum.at(over, hits["ray"], hits["distance"])
    return float(deep.max()) if bool(np.all(over <= 2 * deep + _ON)) else 0.0


def grid_triangles(states: Mapping[str, Array], *, closed: bool) -> NDArray[np.uint32]:
    """Non-degenerate triangle indices matching `sheets` triangulation over a `(rows, cols, 3)` grid."""
    rest = states[REST]
    rows, cols = rest.shape[:2]
    col_count = cols if closed else cols - 1
    if rows < _MIN_GRID or col_count < 1:
        return np.empty((0, 3), dtype=np.uint32)
    r = np.arange(rows - 1, dtype=np.uint32)[:, None]
    c = np.arange(col_count, dtype=np.uint32)[None, :]
    c_next = (c + 1) % cols
    a = r * cols + c
    b = (r + 1) * cols + c
    a1 = r * cols + c_next
    b1 = (r + 1) * cols + c_next
    tris = np.stack([np.stack([a, b, a1], axis=-1), np.stack([a1, b, b1], axis=-1)], axis=-2).reshape(-1, 3)
    # Match `sheets.rs`: drop triangles whose corners collapse across rest and every state.
    stacked = np.stack([pts.reshape(-1, XYZ).astype(np.float32) for pts in states.values()], axis=0)
    p0, p1, p2 = stacked[:, tris[:, 0]], stacked[:, tris[:, 1]], stacked[:, tris[:, 2]]
    keep = ~(np.all(p0 == p1, axis=(0, 2)) | np.all(p1 == p2, axis=(0, 2)) | np.all(p2 == p0, axis=(0, 2)))
    return np.asarray(tris[keep], dtype=np.uint32)


def stroke_triangles(line: Drawn | Cut) -> NDArray[np.uint32]:
    """Triangle indices over the flat vertex array of a `Drawn` or `Cut` stroke."""
    if isinstance(line, Cut):
        return np.asarray(line.triangles, dtype=np.uint32)
    return grid_triangles(line.states, closed=line.front is None)


def _creased(edge: Array, prev_arm: Array, next_arm: Array) -> NDArray[np.bool_]:
    """True where two adjacent quads fold back onto the same side of their shared edge."""
    elen = np.linalg.norm(edge, axis=-1, keepdims=True)
    e = np.divide(edge, elen, out=np.zeros_like(edge), where=elen > _EDGE_EPS)
    w_prev = prev_arm - (prev_arm * e).sum(axis=-1, keepdims=True) * e
    w_next = next_arm - (next_arm * e).sum(axis=-1, keepdims=True) * e
    lp = np.linalg.norm(w_prev, axis=-1)
    ln = np.linalg.norm(w_next, axis=-1)
    ok = (elen[..., 0] > _EDGE_EPS) & (lp > _EDGE_EPS) & (ln > _EDGE_EPS)
    cos = np.divide((w_prev * w_next).sum(axis=-1), lp * ln, out=np.zeros(lp.shape), where=ok)
    return np.asarray(ok & (cos > _CREASES_COS), dtype=bool)


def _sheet_part_folds(sheet: Array) -> int:
    """Count triangles in one open sheet that invert within a quad or fold back across a shared edge."""
    rows, cols = sheet.shape[:2]
    if rows < _MIN_GRID or cols < _MIN_GRID:
        return 0
    a = sheet[:-1, :-1]
    b = sheet[1:, :-1]
    a1 = sheet[:-1, 1:]
    b1 = sheet[1:, 1:]
    n0 = np.cross(b - a, a1 - a)
    n1 = np.cross(b - a1, b1 - a1)
    normals = np.stack([n0, n1], axis=2)
    lengths = np.linalg.norm(normals, axis=-1)
    valid = lengths > _AREA_EPS
    unit_n = np.divide(normals, lengths[..., None], out=np.zeros_like(normals), where=valid[..., None])
    folded = np.zeros(valid.shape, dtype=bool)
    within = valid[:, :, 0] & valid[:, :, 1] & ((unit_n[:, :, 0] * unit_n[:, :, 1]).sum(axis=-1) < _FOLD_DOT)
    folded[:, :, 0] |= within
    folded[:, :, 1] |= within
    if rows > _MIN_GRID:
        shared = sheet[1:-1, 1:] - sheet[1:-1, :-1]
        prev_mid = 0.5 * (sheet[:-2, :-1] + sheet[:-2, 1:]) - sheet[1:-1, :-1]
        next_mid = 0.5 * (sheet[2:, :-1] + sheet[2:, 1:]) - sheet[1:-1, :-1]
        row_flip = valid[1:] & valid[:-1] & _creased(shared, prev_mid, next_mid)[:, :, None]
        folded[1:] |= row_flip
        folded[:-1] |= row_flip
    if cols > _MIN_GRID:
        shared = sheet[1:, 1:-1] - sheet[:-1, 1:-1]
        prev_mid = 0.5 * (sheet[:-1, :-2] + sheet[1:, :-2]) - sheet[:-1, 1:-1]
        next_mid = 0.5 * (sheet[:-1, 2:] + sheet[1:, 2:]) - sheet[:-1, 1:-1]
        col_flip = valid[:, 1:] & valid[:, :-1] & _creased(shared, prev_mid, next_mid)[:, :, None]
        folded[:, 1:] |= col_flip
        folded[:, :-1] |= col_flip
    return int(folded.sum())


def sheet_folded_triangles(grid: Array, *, closed: bool) -> int:
    """Count folded triangles within each sheet face (front and back checked separately when closed)."""
    if closed and grid.shape[1] >= _MIN_CLOSED_COLS and grid.shape[1] % 2 == 0:
        half = grid.shape[1] // 2
        return _sheet_part_folds(grid[:, :half]) + _sheet_part_folds(grid[:, half:])
    return _sheet_part_folds(grid)


def self_folds(line: Drawn | Cut) -> dict[str, dict[str, int]]:
    """Audit rest and every posed state of a stroke for self-crossing pairs and internal sheet folds."""
    tris = stroke_triangles(line)
    if not len(tris):
        return {}
    issues: dict[str, dict[str, int]] = {}
    for state, points in line.states.items():
        flat = points.reshape(-1, XYZ).astype(np.float32)
        crossings = len(intersecting_faces(flat, tris, touch=0.0)["crossing"])
        folded = 0 if isinstance(line, Cut) else sheet_folded_triangles(points, closed=line.front is None)
        if crossings or folded:
            label = "rest" if state == REST else state
            issues[label] = {"crossings": crossings, "folded_triangles": folded}
    return issues
