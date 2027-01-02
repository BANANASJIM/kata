"""Directions of limbs, and the turns that bring rest directions to new ones."""

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float64]
_ALONG = 1e-6


def unit(v: Array) -> Array:
    """The same direction with length one."""
    return np.asarray(v / np.linalg.norm(v))


def across(v: Array, axis: Array) -> Array | None:
    """The direction of `v` seen along `axis`, or None where it points along it."""
    along = unit(axis)
    flat = v - along * (v @ along)
    size = float(np.linalg.norm(flat))
    return None if size <= _ALONG * float(np.linalg.norm(v)) else flat / size


def turn_between(a: tuple[Array, Array], b: tuple[Array, Array]) -> Array:
    """The rotation that brings the first direction of `a` to that of `b`, and the second as near as it goes."""

    def frame(along: Array, side: Array) -> Array:
        x = unit(along)
        y = across(side, x)
        if y is None:
            y = across(np.eye(3)[np.argmin(abs(x))], x)
            assert y is not None  # an axis that is not the nearest one lies across  # noqa: S101
        return np.stack([x, y, np.cross(x, y)], axis=1)

    return np.asarray(frame(*b) @ frame(*a).T)
