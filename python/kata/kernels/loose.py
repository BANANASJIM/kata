"""Which strands hang free of what they grow on, and which of them swing together."""

from __future__ import annotations

import itertools
import re
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

# All in sizes of what the strands hang on, as of a head 0.1 m from its middle to its skin.
_HELD = 0.35  # a strand this close to the surface lies on it
_SHORT = 0.9  # a free end shorter than this stays still
_TOGETHER = 0.45  # strands that run closer than this to each other swing as one
_ONWARD = 0.8  # a strand that begins this close to the end of another goes on with it
_BONE = 1.1  # the length of one bone
_BONES = (2, 9)
_SAMPLES = 12
# A strand mirrors another if it comes this much nearer to its mirror image than to the other itself.
_MIRRORED = 0.25


class Bunch(NamedTuple):
    """Strands that one chain moves, one that grows on the surface first, its line and the number of its joints."""

    strands: list[int]
    line: NDArray[np.float64]
    joints: int


def _length(line: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _sampled(line: NDArray[np.float64]) -> NDArray[np.float64]:
    along = np.concatenate([[0], np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()])
    at = np.linspace(0, along[-1], _SAMPLES)
    return np.stack([np.interp(at, along, line[:, k]) for k in range(3)], axis=1)


def _away(line: NDArray[np.float64], other: NDArray[np.float64]) -> float:
    """How far one line runs from another on average, over the length of the shorter."""
    gaps = np.linalg.norm(line[:, None] - other[None], axis=2)
    return float(min(gaps.min(axis=1).mean(), gaps.min(axis=0).mean()))


def _onward(line: NDArray[np.float64], others: Sequence[NDArray[np.float64]], near: float) -> NDArray[np.float64]:
    """A line that goes on with the strands that begin near its end, as the tuft of a braid does."""
    left = list(others)
    while left:
        ahead = [k for k, other in enumerate(left) if np.linalg.norm(other[0] - line[-1]) < near]
        if not ahead:
            break
        line = np.concatenate([line, left.pop(max(ahead, key=lambda k: _length(left[k])))])
    return line


def _sides(
    names: Sequence[str], runs: Mapping[int, NDArray[np.float64]], axis: int, middle: float
) -> dict[int, str | None]:
    """The side of a strand that has one: by its name, as `bang.L`, or because another is its mirror image."""
    sides: dict[int, str | None] = {}
    for k in runs:
        named = re.search(r"\.([LR])(?=$|[./])", names[k])
        sides[k] = named[1] if named else None
    flip = np.ones(3)
    flip[axis] = -1
    shift = np.zeros(3)
    shift[axis] = 2 * middle
    for a, b in itertools.combinations([k for k in runs if sides[k] is None], 2):
        if _away(runs[a] * flip + shift, runs[b]) < _MIRRORED * _away(runs[a], runs[b]):
            for k in (a, b):
                sides[k] = "L" if runs[k][:, axis].mean() > middle else "R"
    return sides


def bunches(  # noqa: PLR0913
    names: Sequence[str],
    lines: Sequence[NDArray[np.float64]],
    gaps: Sequence[NDArray[np.float64]],
    *,
    size: float,
    most: int,
    mirror: tuple[int, float] | None,
) -> tuple[list[Bunch], list[int]]:
    """The bunches that swing, longest first, and the strands that stay. `gaps` has how far each point is from the
    surface. A strand that begins in the air grows on another, and goes with the one it begins at. `mirror`, an axis
    and the place of the middle on it, keeps left and right apart."""
    free: dict[int, NDArray[np.float64]] = {}
    for k, (line, gap) in enumerate(zip(lines, gaps, strict=True)):
        on = np.flatnonzero(gap <= _HELD * size)
        first = int(on[-1]) if len(on) else 0
        if _length(line[first:]) >= _SHORT * size or not len(on):
            free[k] = line[first:]
    rooted = [k for k in free if gaps[k][0] <= _HELD * size]
    if not rooted:
        rooted = list(free)
    runs = {k: _sampled(free[k]) for k in free}
    sides = dict.fromkeys(free) if mirror is None else _sides(names, runs, *mirror)

    def across(a: int, b: int) -> bool:
        return {sides[a], sides[b]} == {"L", "R"}

    groups = [[k] for k in rooted]
    near = np.full((len(groups),) * 2, np.inf)
    for a, b in itertools.combinations(range(len(groups)), 2):
        if not across(rooted[a], rooted[b]):
            near[a, b] = near[b, a] = _away(runs[rooted[a]], runs[rooted[b]])
    # The mean distance between two bunches decides, so that a curtain of hair does not end up as one.
    while len(groups) > 1 and np.isfinite(near.min()) and (near.min() < _TOGETHER * size or len(groups) > most):
        a, b = sorted(int(k) for k in np.unravel_index(int(near.argmin()), near.shape))
        mixed = (near[a] * len(groups[a]) + near[b] * len(groups[b])) / (len(groups[a]) + len(groups[b]))
        mixed[a] = np.inf
        near[a], near[:, a] = mixed, mixed
        near = np.delete(np.delete(near, b, axis=0), b, axis=1)
        groups[a] += groups.pop(b)
    for k in sorted(free.keys() - set(rooted)):
        begins = [
            np.inf
            if any(across(k, j) for j in group)
            else min(np.linalg.norm(runs[j] - free[k][0], axis=1).min() for j in group)
            for group in groups
        ]
        groups[int(np.argmin(begins))].append(k)
    found = []
    for group in groups:
        group.sort(key=lambda k: -_length(free[k]))
        grown = next(k for k in group if k in rooted)
        line = _onward(free[grown], [free[k] for k in group if k not in rooted], _ONWARD * size)
        group.insert(0, group.pop(group.index(grown)))
        found.append(Bunch(group, line, int(np.clip(round(_length(line) / (_BONE * size)), *_BONES)) + 1))
    found.sort(key=lambda bunch: -_length(bunch.line))
    return found, [k for k in range(len(lines)) if k not in free]
