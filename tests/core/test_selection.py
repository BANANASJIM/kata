"""Tests for `kata.core.selection` weight scattering and stable-ID lookup symmetry."""

from __future__ import annotations

import numpy as np
import pytest

from kata.core import selection
from kata.core.value import Geometry


def test_resolve_point_weights_mapping_handles_duplicate_table_ids_symmetrically() -> None:
    # Seam copies share stable point ID 10 across rows 0 and 2.
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    geo = Geometry.polygons(points, [0, 1, 3, 2, 1, 3], [3, 3], point_ids=[10, 20, 10, 30])
    mapping = {"ids": [10, 30], "weights": [0.75, 0.25]}

    strict_dense, strict_missing = selection.resolve_point_weights(geo, weights=mapping, allow_missing_mapping=False)
    lenient_dense, lenient_missing = selection.resolve_point_weights(geo, weights=mapping, allow_missing_mapping=True)

    expected = np.array([0.75, 0.0, 0.75, 0.25], dtype=np.float64)
    np.testing.assert_array_equal(strict_dense, expected)
    np.testing.assert_array_equal(lenient_dense, expected)
    assert strict_missing == []
    assert lenient_missing == []

    mapping_with_missing = {"ids": [10, 999], "weights": [0.5, 1.0]}
    with pytest.raises(ValueError, match="unknown weights\\['ids'\\] point ID\\(s\\): \\[999\\]"):
        selection.resolve_point_weights(geo, weights=mapping_with_missing, allow_missing_mapping=False)

    partial_dense, missing = selection.resolve_point_weights(
        geo, weights=mapping_with_missing, allow_missing_mapping=True
    )
    np.testing.assert_array_equal(partial_dense, np.array([0.5, 0.0, 0.5, 0.0], dtype=np.float64))
    assert missing == [999]
