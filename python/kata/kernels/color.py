"""The sRGB transfer function of IEC 61966-2-1, on arrays of floats. Values outside `[0, 1]` are clamped to it.

The renderer has the same pair in `crates/kata-view/src/image.rs`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

_CODE_CUTOFF = 0.04045
_LIGHT_CUTOFF = 0.0031308
_SLOPE = 12.92
_OFFSET = 0.055
_GAMMA = 2.4


def srgb_to_linear[T: np.floating[Any]](code: NDArray[T]) -> NDArray[T]:
    """Linear light of sRGB code values, in the precision given."""
    code = np.clip(code, 0.0, 1.0)
    return np.where(code <= _CODE_CUTOFF, code / _SLOPE, ((code + _OFFSET) / (1.0 + _OFFSET)) ** _GAMMA)


def linear_to_srgb[T: np.floating[Any]](light: NDArray[T]) -> NDArray[T]:
    """The sRGB code values of linear light, in the precision given."""
    light = np.clip(light, 0.0, 1.0)
    return np.where(light <= _LIGHT_CUTOFF, light * _SLOPE, (1.0 + _OFFSET) * light ** (1.0 / _GAMMA) - _OFFSET)
