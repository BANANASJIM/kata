"""Simulate algorithm tests backed by the Stark C++ solver."""

import numpy as np
import pytest

from kata.algorithms import shape, simulate
from kata.core import packing
from kata.core.value import Geometry


@pytest.mark.solver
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


SOLID = {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0}


def _pad() -> Geometry:
    return Geometry.polygons([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])


def test_measure_stored_rest_and_clear_on_rigid() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    scaled = pad.replace(point={"position": 2 * pad.point["position"]})
    assert simulate.measure_rest(scaled)["volume_m3"] == pytest.approx(0.001 / 6)
    rigid = simulate.soften(scaled, material={"kind": "rigid"})
    assert "rest" not in rigid.point
    assert simulate.measure_rest(rigid)["extent_m"] == pytest.approx([0.2] * 3)
    sheet = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    assert simulate.measure_rest(sheet)["unmeasured"]


@pytest.mark.parametrize("mu", [0, -1, np.inf, np.nan])
def test_invalid_modulus(mu: float) -> None:
    with pytest.raises(ValueError, match=r"mu_pa|Out of range float"):
        simulate.soften(_pad(), material=SOLID | {"mu_pa": mu})


@pytest.mark.solver
def test_solid_continuation() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    centre = [0.025] * 3
    volume = {
        "cells": [[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]],
        "interior": [[centre, centre]],
        "fiber": [0, 0, 1],
        "stretch": 0.9,
    }
    bodies = {"pad": {"fixed": [0, 1, 2], "volume": volume}}
    first, _ = simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, pad=pad)
    state = first["pad"]
    assert state.arrays["interior"].shape == (1, 3)
    assert state.value["rest_digest"]
    assert state.value["volume_ratio"] < 1
    assert state.value["peak_m"] > 0
    second, report = simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, pad=pad, start=state)
    np.testing.assert_allclose(second["pad"].arrays["position"], state.arrays["position"], atol=1e-6)
    assert report["progress"]["start"] == "given"
    reshaped = pad.replace(point={"rest": pad.point["rest"] * 2})
    _, changed = simulate.soft_solve(bodies=bodies, iterations=100, tolerance_n=1e-6, pad=reshaped, start=state)
    assert any("rest shape changed" in warning for warning in changed["warnings"])


def test_material_rejects_unknown_kind_and_fields() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        simulate.soften(_pad(), material={"kind": "foam"})
    with pytest.raises(ValueError, match="unknown field"):
        simulate.soften(_pad(), material=SOLID | {"extra": 1})


@pytest.mark.solver
def test_continue_pad_with_moving_rigid_collider() -> None:
    pad = simulate.soften(_pad(), material=SOLID)
    cap = Geometry.polygons([[-0.3, -0.3, 0.12], [0.6, -0.3, 0.12], [-0.3, 0.6, 0.12]], [0, 1, 2])
    bodies = {
        "pad": {
            "fixed": [0, 1, 2],
            "thickness_m": 0.001,
            "volume": {"cells": [[0, 1, 2, 3]], "fiber": [0, 0, 1], "stretch": 0.9},
        },
        "cap": {"thickness_m": 0.001},
    }
    contacts = [["pad", "cap"]]
    first, _ = simulate.soft_solve(bodies=bodies, contacts=contacts, iterations=100, tolerance_n=1e-6, pad=pad, cap=cap)
    assert first["pad"].value["body"] == "pad"
    moved = cap.replace(point={"position": cap.point["position"] + [0, 0, 0.01]})
    second, report = simulate.soft_solve(
        bodies=bodies, contacts=contacts, iterations=100, tolerance_n=1e-6, pad=pad, cap=moved, start=first["pad"]
    )
    assert report["progress"]["start"] == "given"
    np.testing.assert_allclose(second["cap"].arrays["position"], moved.point["position"])
    assert second["cap"].value["peak_m"] == 0
    np.testing.assert_allclose(second["pad"].arrays["position"], first["pad"].arrays["position"], atol=1e-6)


@pytest.mark.solver
@pytest.mark.parametrize("material", [{"kind": "rigid"}, SOLID])
@pytest.mark.parametrize(
    ("field", "element"),
    [
        ("tri_rest", {"dm_inv": [1, 0, 0, 1], "area": 0.5}),
        ("segments", {"a": 0, "b": 1, "rest_m": 1, "stiffness_n_m": 1, "tension_only": False}),
        ("hinges", {"verts": [0, 1, 2, 3], "rest_angle": 0, "edge_over_height": 1, "stiffness": 1}),
    ],
)
def test_cloth_fields_require_membrane(
    material: dict[str, str | float], field: str, element: dict[str, object]
) -> None:
    pad = simulate.soften(_pad(), material=material)
    with pytest.raises(ValueError, match="require a membrane"):
        simulate.soft_solve(bodies={"pad": {field: [element]}}, iterations=50, tolerance_n=1e-6, pad=pad)
