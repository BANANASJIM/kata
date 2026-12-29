"""What about a drawn stroke would go unseen or fold over itself."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.native.mesh import intersecting_faces, ray_hits
from kata.kernels.stroke.cut import Cut
from kata.kernels.stroke.guard import grid_triangles, sheet_folded_triangles
from kata.kernels.stroke.line import REST, XYZ, Surface, dot

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from kata.kernels.stroke.draw import Drawn

type Array = NDArray[np.float64]

# How far under the skin still counts as on it, in metres.
_ON = 1e-5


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


def stroke_triangles(line: Drawn | Cut) -> NDArray[np.uint32]:
    """Triangle indices over the flat vertex array of a `Drawn` or `Cut` stroke."""
    if isinstance(line, Cut):
        return np.asarray(line.triangles, dtype=np.uint32)
    return grid_triangles(line.states, closed=line.front is None)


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
