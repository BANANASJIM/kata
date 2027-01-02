"""Exact Catmull-Clark limit stencils of a closed boundary loop, including semi-sharp corners."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from kata.kernels import native
from kata.kernels.mesh.topology import EPS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from kata.kernels.mesh.seam_topology import SeamTopology

    type Stencil = list[tuple[int, float]]
    type _Row = dict[int, float]

CORNER_SHARPNESS = "corner_sharpness"
_CREASE = "crease"
_VEC3_DIM = 3
_MAX_SHARPNESS = native.subd_max_sharpness()


def _checked_sharpness(name: str, values: Any) -> NDArray[np.float64]:
    out = np.asarray(values, dtype=np.float64)
    invalid = out[~(out >= 0.0)]
    if len(invalid):
        message = f"{name} must be 0 or greater, got {invalid[0]}"
        raise ValueError(message)
    return out


def residual_sharpness(sharpness: NDArray[np.float64], level: int) -> NDArray[np.float64]:
    """Sharpness left after `level` subdivisions. Above the subdivision maximum a corner is hard and never decays."""
    return np.where(sharpness > _MAX_SHARPNESS, sharpness, np.maximum(sharpness - level, 0.0))


def loop_corner_sharpness(
    point: Mapping[str, Any], loop: Sequence[int], topo: SeamTopology | None = None
) -> NDArray[np.float64]:
    """`point["corner_sharpness"]` along `loop`, zero when the column is absent."""
    if CORNER_SHARPNESS not in point:
        return np.zeros(len(loop), dtype=np.float64)
    checked = _checked_sharpness(CORNER_SHARPNESS, point[CORNER_SHARPNESS])
    if topo is None or not topo.has_seams:
        return checked[list(loop)]
    return np.array([float(checked[list(topo.group(r))].max()) for r in loop], dtype=np.float64)


def boundary_sharpness(
    point: Mapping[str, Any], edge: Mapping[str, Any], loop: Sequence[int], topo: SeamTopology | None = None
) -> NDArray[np.float64]:
    """Corner sharpness that shapes the boundary curve at each `loop` vertex.

    An interior crease that ends on the boundary pins its vertex exactly like `corner_sharpness`. A crease along the
    boundary changes nothing, because boundary edges already follow the crease rule.
    """
    sharp = loop_corner_sharpness(point, loop, topo=topo)
    if "point" not in edge or _CREASE not in edge:
        return sharp
    count = len(loop)
    index = {row: k for k, row in enumerate(loop)}
    rim = {frozenset((loop[k], loop[(k + 1) % count])) for k in range(count)}
    creases = _checked_sharpness(_CREASE, edge[_CREASE])
    for (u, v), crease in zip(np.asarray(edge["point"]).tolist(), creases.tolist(), strict=True):
        cu, cv = (int(topo.first[u]), int(topo.first[v])) if topo is not None else (u, v)
        if frozenset((cu, cv)) in rim:
            continue
        for row in (cu, cv):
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


def _refine(rows: list[_Row], sharp: NDArray[np.float64]) -> tuple[list[_Row], NDArray[np.float64]]:
    """One Catmull-Clark boundary refinement: vertex and midpoint rows with their residual sharpness."""
    count = len(rows)
    out_rows: list[_Row] = []
    out_sharp = np.zeros(2 * count, dtype=np.float64)
    out_sharp[::2] = residual_sharpness(sharp, 1)
    for k, (row, smooth) in enumerate(zip(rows, (1.0 - np.minimum(sharp, 1.0)).tolist(), strict=True)):
        prev_row, next_row = rows[k - 1], rows[(k + 1) % count]
        out_rows.extend(
            (
                _blend([(1.0 - 0.25 * smooth, row), (0.125 * smooth, prev_row), (0.125 * smooth, next_row)]),
                _blend([(0.5, row), (0.5, next_row)]),
            )
        )
    return out_rows, out_sharp


def _segment_weights(t: float, *, hard_start: bool, hard_end: bool) -> tuple[float, float, float, float]:
    """Cubic B-spline weights at `t` of a segment, over its two ends and one vertex beyond each.

    A hard end is interpolated by reflecting the segment's other end across it in place of the vertex beyond, which is
    the limit of refining that corner forever.
    """
    before = (1.0 - t) ** 3 / 6.0
    start = (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0
    end = (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0
    after = t**3 / 6.0
    if hard_start:
        before, start, end = 0.0, start + 2.0 * before, end - before
    if hard_end:
        start, end, after = start - after, end + 2.0 * after, 0.0
    return before, start, end, after


def limit_stencils(loop: Sequence[int], sharpness: NDArray[np.float64], params: NDArray[np.float64]) -> list[Stencil]:
    """Stencils over `loop` rows for limit-curve points at `params`, with loop vertex `k` at parameter `k`.

    Semi-sharp corners are refined until their sharpness has decayed, which the subdivision maximum bounds. The curve
    left is a uniform cubic B-spline that passes through each hard corner.
    """
    rows: list[_Row] = [{row: 1.0} for row in loop]
    sharp = _checked_sharpness("sharpness", sharpness)
    scale = 1
    while bool(((sharp > 0.0) & (sharp <= _MAX_SHARPNESS)).any()):
        rows, sharp = _refine(rows, sharp)
        scale *= 2
    count = len(rows)
    hard: list[bool] = (sharp > _MAX_SHARPNESS).tolist()
    out: list[Stencil] = []
    for param in params.tolist():
        base = math.floor(param * scale)
        weights = _segment_weights(
            param * scale - base, hard_start=hard[base % count], hard_end=hard[(base + 1) % count]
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
