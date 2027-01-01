"""Keep the gap between the thighs narrow at the top, where clothes hide it. Millimetres."""

import numpy as np

from take_ref import Array, ease


def widths(p: Array, quads: Array, levels: Array) -> Array:
    """From the middle to the inner wall of the left thigh at each height, seen from the front."""
    a, b = p[quads.reshape(-1), :2], p[np.roll(quads, -1, axis=1).reshape(-1), :2]
    use = (a[:, 1] > min(levels)) & (b[:, 1] <= max(levels)) & (a[:, 1] > b[:, 1])
    use &= np.maximum(a[:, 0], b[:, 0]) >= 0
    a, b = a[use], b[use]
    result = []
    for y in levels:
        crosses = (a[:, 1] > y) & (b[:, 1] <= y)
        high, low = a[crosses], b[crosses]
        t = (high[:, 1] - y) / (high[:, 1] - low[:, 1])
        x = high[:, 0] + (low[:, 0] - high[:, 0]) * t
        result.append(x[x >= -1e-5].min(initial=np.inf))
    return np.array(result)


def _swollen(gap: Array, length: float) -> bool:
    """Whether the gap is wider, or flat and wide, near its top. One that opens with a wide stance is fine."""
    peak, throat = max(gap[:3]), min(gap[3:])
    plateau = peak > 0.043 * length and max(gap[3:]) < 1.10 * peak and gap[0] > 0.75 * peak
    bulb = peak - throat >= 0.006 * length and peak >= 0.033 * length
    return bool((plateau or bulb) and gap[-1] <= 1.4 * peak)


def neutral_arch(  # noqa: PLR0913, PLR0917
    p: Array, limit: Array, quads: Array, top: float, knee: float, height: float, *, measured: Array | None = None
) -> Array:
    """Draw in the inner walls of a gap that widens under its crest, after the width it has further down.

    `limit` and `quads` are the smooth surface of the cage `p`; `top` and `knee` are heights. Measured skin stays.
    """
    length = top - knee
    if length <= 0 or height <= 0:
        message = "Expected a positive height and the arch above the knee"
        raise ValueError(message)
    gap = widths(limit, quads, top - length * np.array([0.035, 0.065, 0.095, 0.145, 0.19, 0.235]))
    if not np.isfinite(gap).all() or gap.min() <= 0 or not _swollen(gap, length):
        return p.copy()
    target = min(0.63 * min(gap[3:]), 0.021 * length)
    x = np.abs(p[:, 0])
    d = top - p[:, 1]
    along = ease((d + 0.11 * length) / (0.10 * length)) * ease((0.235 * length - d) / (0.17 * length))
    across = ease((0.039 * height - x) / (0.023 * height))
    if measured is not None:
        bound = ease((0.046 * height - np.abs(d)) / (0.014 * height)) * ease((0.035 * height - x) / (0.012 * height))
        across *= np.where(measured, bound, 1.0)
    out = p.copy()
    out[:, 0] -= np.sign(p[:, 0]) * np.minimum(0.65 * x, (max(gap[:3]) - target) * 1.07) * across * along
    return out
