"""Simulate algorithm tests backed by the Stark C++ solver."""

import numpy as np
import pytest

from kata import packing
from kata.algorithms import shape, simulate
from kata.value import Geometry

pytestmark = pytest.mark.solver


def test_soft_solve_returns_unique_points_for_seam_split_geometry() -> None:
    sheet = Geometry.polygons(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0], [0.1, 0.05, 0.0]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[100, 101, 102, 103, 104, 105],
    ).replace(
        corner={"uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]},
    )
    assert len(packing.from_geometry(sheet)["positions"]) == 8
    soft = simulate.soften(sheet, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    results, _ = simulate.soft_solve(
        bodies={"sheet": {"fixed": [100, 102, 103, 105]}},
        iterations=50,
        tolerance_n=1e-6,
        sheet=soft,
    )
    result = results["sheet"]
    assert np.array_equal(result.arrays["id"], sheet.point["id"])
    assert result.arrays["position"].shape == (6, 3)
    assert result.arrays["position"].dtype == np.float32
    placed, report = shape.place(soft, result)
    assert report == {"moved": 6, "missing": []}
    assert np.array_equal(placed.corner["uv"], sheet.corner["uv"])
