"""A narrow roll on the outside of a hem and raised seams along named lines."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kata.kernels.normals import unit_vertex_normals

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import NDArray

# Profile dimensions in metres. Curvature is measured in inverse metres.
_PEAK = 0.00155
_SPREAD = 0.00245
_SHOULDER = 0.0038
_WELT = 0.0034
_GROOVE = 0.004
_GROOVE_WIDTH = 0.002
_END_FADE = 0.005
# Beyond four widths the largest Gaussian tail is below float32 precision.
_REACH = 4 * _SHOULDER
_MAX_CURVATURE = 570
_BEND_FADE = 460


def _fade(
    length: NDArray[np.float64], normals: NDArray[np.float64], a: NDArray[Any], b: NDArray[Any]
) -> NDArray[np.float64]:
    bend = np.linalg.norm(normals[a] - normals[b], axis=1) / np.maximum(length, 1e-5)
    worst = np.zeros(len(normals))
    np.maximum.at(worst, a, bend)
    for _ in range(2):
        np.maximum.at(worst, a, worst[b] * 0.67)
    factor = np.clip((_MAX_CURVATURE - worst) / _BEND_FADE, 0, 1)
    count = np.maximum(1, np.bincount(a, minlength=len(normals)))
    for _ in range(3):
        avg = np.bincount(a, weights=factor[b], minlength=len(normals)) / count
        factor = np.minimum(factor, 0.32 * factor + 0.68 * avg)
    return factor


def roll(  # noqa: PLR0913
    positions: NDArray[Any],
    corners: NDArray[Any],
    sizes: NDArray[Any],
    normals: NDArray[Any] | None,
    *,
    rim: NDArray[Any] | None,
    height: float,
    seams: Sequence[tuple[NDArray[Any], float]],
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    p = positions.astype(np.float64)
    a = corners
    b = np.roll(a, 1)
    starts = np.cumsum(sizes) - sizes
    b[starts] = a[starts + sizes - 1]
    length = np.linalg.norm(p[a] - p[b], axis=1)
    if normals is None:
        n = unit_vertex_normals(p, a, sizes)
    else:
        n = np.zeros_like(p)
        np.add.at(n, a, normals)
        n /= np.maximum(1e-8, np.linalg.norm(n, axis=1)[:, None])

    def distance(rows: NDArray[Any]) -> NDArray[np.float64]:
        # Stay on the fabric, even where two pleats almost touch.
        x = np.full(len(p), _REACH)
        x[rows] = 0
        while True:
            previous = x.copy()
            np.minimum.at(x, a, x[b] + length)
            np.minimum.at(x, b, x[a] + length)
            if np.array_equal(x, previous):
                x[x == _REACH] = np.inf
                return x

    if rim is None:
        edges, count = np.unique(np.sort(np.stack([a, b], 1), axis=1), axis=0, return_counts=True)
        rim = edges[count == 1]
    border = distance(rim)
    fade = _fade(length, n, a, b)
    raised = height * (
        0.82 * np.exp(-(((border - _PEAK) / _SPREAD) ** 2)) + 0.17 * np.exp(-((border / _SHOULDER) ** 2))
    )
    extra = 0.48 * raised * fade
    # Each point gets one crest and one groove, even at a junction.
    crest = np.zeros_like(raised)
    groove = np.zeros_like(raised)
    for rows, lift in seams:
        x = distance(rows)
        profile = np.exp(-((x / _WELT) ** 2)) - 0.14 * np.exp(-(((x - _GROOVE) / _GROOVE_WIDTH) ** 2))
        relief = lift * profile * np.minimum(1, border / _END_FADE)
        np.maximum(crest, relief, out=crest)
        np.minimum(groove, relief, out=groove)
    raised += crest + groove
    return (p + n * (raised * fade)[:, None]).astype(np.float32), extra
