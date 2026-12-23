"""Shared reading of `KHR_materials_anisotropy` texture directions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Where 8 bits hold a tangent-space direction component of zero, and the slope off +U that rounding there can give.
_DIRECTION_ZERO = 127.5
_DIRECTION_SLOPE = 0.01


def follows_tangent(pixels: NDArray[np.uint8]) -> bool:
    """Whether an anisotropy map stretches along the U tangent, OpenPBR's own direction, wherever it has strength."""
    direction = pixels[pixels[:, :, 2] > 0][:, :2] - _DIRECTION_ZERO
    along, across = np.abs(direction).T
    return bool((across <= along * _DIRECTION_SLOPE).all())
