"""Connect algorithm tests over Kata values."""

import numpy as np
import pytest

from kata.algorithms import connect
from kata.value import Geometry


def test_follow_inherits_support_morphs_across_uv_seam() -> None:
    support = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]],
        [0, 1, 2, 3],
        4,
    ).replace(point={"morph/lift": np.array([[0.0, 0.0, 0.02]] * 4, dtype=np.float32)})
    driven = Geometry.polygons(
        [[0.0, 0.0, 0.01], [0.05, 0.0, 0.01], [0.1, 0.0, 0.01], [0.0, 0.1, 0.01], [0.05, 0.1, 0.01], [0.1, 0.1, 0.01]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[10, 11, 12, 13, 14, 15],
    ).replace(
        corner={"uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
        whole={"deliver": True},
    )
    binding = connect.bind(
        driven,
        connections=[{"id": "attach", "support": "base", "point_ids": [10, 11, 12, 13, 14, 15], "morphs": True}],
        base=support,
    )
    moved, _ = connect.follow(driven, binding, base=support)
    assert "morph/lift" in moved.point
    assert moved.point["morph/lift"].shape == (6, 3)
    assert moved.point["morph/lift"] == pytest.approx(np.tile([0.0, 0.0, 0.02], (6, 1)), abs=1e-4)
    assert np.array_equal(moved.corner["uv"], driven.corner["uv"])
    assert dict(moved.whole) == {"deliver": True}
