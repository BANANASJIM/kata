"""Exact Catmull-Clark limit stencils of a closed boundary loop, including semi-sharp corners."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels.mesh.topology import EPS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    type Stencil = list[tuple[int, float]]
    type _Row = dict[int, float]

CORNER_SHARPNESS = "corner_sharpness"
_VEC3_DIM = 3


def loop_corner_sharpness(point: Mapping[str, Any], loop: Sequence[int]) -> NDArray[np.float64]:
    """`point["corner_sharpness"]` along `loop`, zero when the column is absent."""
    if CORNER_SHARPNESS not in point:
        return np.zeros(len(loop), dtype=np.float64)
    return np.asarray(point[CORNER_SHARPNESS], dtype=np.float64)[list(loop)]


def boundary_sharpness(point: Mapping[str, Any], edge: Mapping[str, Any], loop: Sequence[int]) -> NDArray[np.float64]:
    """Corner sharpness that shapes the boundary curve at each `loop` vertex.

    An interior crease that ends on the boundary pins its vertex exactly like `corner_sharpness`. A crease along the
    boundary changes nothing, because boundary edges already follow the crease rule.
    """
    sharp = loop_corner_sharpness(point, loop)
    if "point" not in edge or "crease" not in edge:
        return sharp
    count = len(loop)
    index = {row: k for k, row in enumerate(loop)}
    rim = {frozenset((loop[k], loop[(k + 1) % count])) for k in range(count)}
    for (u, v), crease in zip(np.asarray(edge["point"]).tolist(), np.asarray(edge["crease"]).tolist(), strict=True):
        if frozenset((u, v)) in rim:
            continue
        for row in (u, v):
            if row in index:
                sharp[index[row]] = max(sharp[index[row]], crease)
    return sharp


def _blend(terms: Sequence[tuple[float, _Row]]) -> _Row:
    out: _Row = {}
    for scale, row in terms:
        if scale > 0.0:
            for col, weight in row.items():
                out[col] = out.get(col, 0.0) + scale * weight
    return out


def _refine(rows: list[_Row], sharp: list[float]) -> tuple[list[_Row], list[float]]:
    """One Catmull-Clark boundary refinement: vertex and midpoint rows with sharpness reduced by one."""
    count = len(rows)
    out_rows: list[_Row] = []
    out_sharp: list[float] = []
    for k, row in enumerate(rows):
        prev_row, next_row = rows[k - 1], rows[(k + 1) % count]
        smooth = 1.0 - min(sharp[k], 1.0)
        out_rows.extend(
            (
                _blend([(1.0 - 0.25 * smooth, row), (0.125 * smooth, prev_row), (0.125 * smooth, next_row)]),
                _blend([(0.5, row), (0.5, next_row)]),
            )
        )
        out_sharp.extend((max(sharp[k] - 1.0, 0.0), 0.0))
    return out_rows, out_sharp


def limit_stencils(loop: Sequence[int], sharpness: NDArray[np.float64], params: NDArray[np.float64]) -> list[Stencil]:
    """Stencils over `loop` rows for limit-curve points at `params`, with loop vertex `k` at parameter `k`.

    Sharp corners are refined until their sharpness has decayed. The remaining smooth curve is a uniform cubic B-spline.
    """
    rows: list[_Row] = [{row: 1.0} for row in loop]
    sharp: list[float] = sharpness.tolist()
    scale = 1
    while max(sharp) > 0.0:
        rows, sharp = _refine(rows, sharp)
        scale *= 2
    count = len(rows)
    out: list[Stencil] = []
    for param in params.tolist():
        base = math.floor(param * scale)
        t = param * scale - base
        weights = (
            (1.0 - t) ** 3 / 6.0,
            (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0,
            (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0,
            t**3 / 6.0,
        )
        merged = _blend([(w, rows[(base - 1 + j) % count]) for j, w in enumerate(weights)])
        out.append([(row, w) for row, w in merged.items() if w > EPS])
    return out


def eval_stencils(vectors: NDArray[np.float64], stencils: Sequence[Stencil]) -> NDArray[np.float64]:
    """Weighted sums of 3-vector rows, one per stencil."""
    out = np.zeros((len(stencils), _VEC3_DIM), dtype=np.float64)
    for k, stencil in enumerate(stencils):
        for row, weight in stencil:
            out[k] += weight * vectors[row]
    return out


def eval_unit_stencils(vectors: NDArray[np.float64], stencils: Sequence[Stencil]) -> NDArray[np.float64]:
    """Normalized `eval_stencils`, using the first nonzero source row where a weighted sum cancels out."""
    out = eval_stencils(vectors, stencils)
    for k, stencil in enumerate(stencils):
        candidates = (out[k], *(vectors[row] for row, _ in stencil))
        lengths = [float(np.linalg.norm(vec)) for vec in candidates]
        best = next((i for i, length in enumerate(lengths) if length > EPS), None)
        out[k] = 0.0 if best is None else candidates[best] / lengths[best]
    return out
