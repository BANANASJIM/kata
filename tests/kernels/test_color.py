"""The sRGB transfer function on arrays. `tests/view/test_view.py` compares it with the one of the renderer."""

import numpy as np
import pytest

from kata.kernels.color import linear_to_srgb, srgb_to_linear

# 8-bit code values and their linear light to six places. The straight part ends between 10 and 11.
KNOWN = {0: 0.0, 1: 0.000304, 10: 0.003035, 11: 0.003347, 55: 0.038204, 128: 0.215861, 188: 0.502886, 255: 1.0}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_known_values_both_ways_in_the_precision_given(dtype: type[np.floating]) -> None:
    codes, light = np.array(list(KNOWN), dtype), np.array(list(KNOWN.values()), dtype)
    decoded, encoded = srgb_to_linear(codes / 255), linear_to_srgb(light)
    assert decoded.dtype == encoded.dtype == dtype
    np.testing.assert_allclose(decoded, light, atol=6e-7)
    np.testing.assert_allclose(encoded * 255, codes, atol=2e-3)


def test_values_outside_the_range_are_clamped() -> None:
    outside = np.array([-0.5, 1.5])
    np.testing.assert_allclose(srgb_to_linear(outside), [0, 1], atol=1e-15)
    np.testing.assert_allclose(linear_to_srgb(outside), [0, 1], atol=1e-15)
