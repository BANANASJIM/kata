"""Deform a strip from the motion of its two rims and the height of its crest."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from kata.kernels.normals import smoothstep
from kata.kernels.stroke.line import SMOOTH, Array, dot, profile, share_along, spline, turned


def motion(marks: Array, u: Array, *, fork: bool) -> Array:
    """Hold beyond the marks. A constant adjoining span gives the spline zero slope at a hold or fork."""
    if len(marks) == 1:
        return np.broadcast_to(marks[0, 1:], (len(u), 3))
    if marks[0, 0] > 0:
        marks = np.vstack(([0, *marks[0, 1:]], marks))
    if marks[-1, 0] < 1 or fork:
        marks = np.vstack((marks, [marks[-1, 0] + 1, *marks[-1, 1:]]))
    return spline(marks[:, 1:], marks[:, 0], u)


def release(u: Array, count: int, length: float, radius: float, distance: float) -> Array:
    """Bring a local edit up to full strength a short distance past the fork."""
    start = u[count - 1]
    # A smoothstep of span L and rise d has peak second derivative 6d/L².
    # Leave at least the half-width as turning radius so the inside rim does not fold back.
    span = max(SMOOTH, np.sqrt(6 * radius * distance) / length)
    return smoothstep(start, min(1.0, start + span), u)


def _section(points: Array, shifts: Array, edit: tuple[Array, Array, Array] | None) -> Array:
    a, b, crest = points
    da, db, dt = shifts
    chord = b - a
    rise = crest - (a + b) / 2
    square = dot(chord, chord)
    bias = np.divide(dot(rise, chord), square, out=np.zeros_like(square), where=square > 0)
    up = rise - bias * chord
    if edit is not None:
        shift, width, height = edit
        along = np.gradient((a + b) / 2, axis=0)
        after = along + np.gradient(shift, axis=0)
        # A centred difference at the fork sees the first free section. Leave the pinned section exact.
        moving = shift.any(axis=1)
        across = chord * (1 + width)
        raised = up * (1 + height)
        across[moving] = turned(across[moving], along[moving], after[moving])
        raised[moving] = turned(raised[moving], along[moving], after[moving])
        spread = (across - chord) / 2
        da, db = da + shift - spread, db + shift + spread
    else:
        across, raised = chord, up
    # Carry the old crest's fraction of the new chord, turning its height with the chord.
    tilt = (shifts[0] != shifts[1]).any(axis=1)
    raised = raised.copy()
    raised[tilt] = turned(raised[tilt], across[tilt], (chord + db - da)[tilt])
    lift = (da + db) / 2 + bias * (db - da) + (raised - up)
    return np.stack([da, db, dt + lift])


def reshape(
    points: Array,
    shifts: Array,
    shared: NDArray[np.bool_],
    edit: tuple[Array, Array, Array] | None,
    uncut: Array | None,
) -> tuple[Array, Array | None]:
    for rim, delta, common in zip(points[:2], shifts[:2], shared[:2], strict=True):
        count = int(common.sum())
        if count and count < len(rim) and delta[count - 1].any():
            u = share_along(rim)
            weight = smoothstep(u[count - 1], 1, u)
            delta[count:] += (1 - weight[count:, None]) * delta[count - 1]
    result = _section(points, shifts, edit)
    if uncut is None:
        return result, None
    return result, _section(points + uncut, shifts, edit) - result


def scale(key: str, values: float | Sequence[float], u: Array) -> Array:
    factors = np.atleast_1d(np.asarray(values, dtype=float))
    if not len(factors):
        message = f"give one {key} factor or a nonempty list from root to tip"
        raise ValueError(message)
    return np.asarray(profile(factors, u) - 1)
