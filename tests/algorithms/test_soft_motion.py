"""Solver motion, pin accuracy and a frictional contact regression with two coupled folds."""

from typing import Any

import numpy as np
import pytest

from kata import Geometry
from kata.algorithms import connect, simulate, volume

MEMBRANE = {"kind": "membrane", "tension_n_m": 200.0, "area_n_m": 500.0}


def _pleated(z: float, shift: float) -> Geometry:
    width, rows = 5, 3
    xyz = [[x * 0.012 + shift, y * 0.015, z + 0.005 * (x % 2)] for y in range(rows) for x in range(width)]
    faces = [[i, i + 1, i + 1 + width, i + width] for i in range(width * (rows - 1)) if (i + 1) % width]
    result = simulate.soften(Geometry.polygons(xyz, faces, 4), material=MEMBRANE)
    assert isinstance(result, Geometry)
    return result


@pytest.mark.solver
@pytest.mark.parametrize(("travel", "steps"), [(0.0, 1), (0.072, 4)])
def test_frictional_pleats_follow_bound_edge_without_crossings(travel: float, steps: int) -> None:
    # The single 72 mm pull used to exhaust 30 invalid-state halvings, then stop at 121 N.
    lower = _pleated(0, 0)
    upper = _pleated(0.0015, 0.0007)
    edge = list(range(5))
    binding = connect.bind(upper, lower=lower, connections=[{"id": "edge", "support": "lower", "point_ids": edge}])
    bindings, _ = simulate.soft_bindings(upper=binding, stiffness_n_m=2e4, tolerance_m=None)
    target = lower.point["position"][edge] + [travel, 0, 0]
    pin = {"points": edge, "targets": target.tolist(), "stiffness_n_m": 1e6, "tolerance_m": 2e-4}
    layer = {"thickness_m": 0.0015, "bending_nm": 5e-4, "density_kg_m2": 0.2}
    states, report = simulate.soft_solve(
        bodies={"lower": {**layer, "pins": [pin]}, "upper": layer},
        lower=lower,
        upper=upper,
        bindings=bindings,
        contacts=[["lower", "upper"]],
        pair_friction=[0.35],
        gravity=[0, -9.81, 0],
        iterations=100,
        tolerance_n=1e-4,
        backend="stark",
    )
    assert report["solver"]["continuation_steps"] == steps
    assert report["progress"]["converged"]
    assert report["progress"]["residual_n"] <= 1e-4
    assert report["geometry"]["crossing_free"]
    distance = report["geometry"]["distances"][0]
    assert distance["active_pairs"] > 0
    assert 0 < distance["minimum_m"] < 2 * layer["thickness_m"]
    np.testing.assert_allclose(states["lower"].arrays["position"][edge], target, atol=2e-4)
    travel_x = states["upper"].arrays["position"][edge, 0] - upper.point["position"][edge, 0]
    np.testing.assert_allclose(travel_x, travel, atol=layer["thickness_m"])


@pytest.mark.solver
def test_automatic_rotation_of_small_rigid_collider() -> None:
    plate = Geometry.polygons([[0, 0, 0], [0.005, 0, 0], [0, 0.005, 0]], [0, 1, 2])
    rotated = plate.replace(point={"position": -plate.point["position"]})
    sheet = simulate.soften(
        plate.replace(point={"position": plate.point["position"] + [0, 0, 0.01]}), material=MEMBRANE
    )
    states, report = simulate.soft_solve(
        bodies={"sheet": {"fixed": [0, 1], "thickness_m": 0.001}, "plate": {"thickness_m": 0.001}},
        contacts=[["sheet", "plate"]],
        sheet=sheet,
        plate=rotated,
        start=simulate.soft_state(plate=plate),
        continuation_steps="auto",
        iterations=50,
        tolerance_n=1e-6,
        backend="stark",
    )
    assert report["solver"]["continuation_steps"] == 9
    assert report["progress"]["converged"]
    assert report["geometry"]["crossing_free"]
    np.testing.assert_allclose(states["plate"].arrays["position"], rotated.point["position"], atol=1e-7)


@pytest.mark.solver
def test_default_pin_precision_and_explicit_hardening() -> None:
    sheet = _pleated(0, 0)

    def solve(**options: float) -> dict[str, Any]:
        _, report = simulate.soft_solve(
            bodies={"sheet": {"fixed": list(range(5)), "loads_n": {"0": [10, 0, 0]}}},
            sheet=sheet,
            solver=options,
            iterations=100,
            tolerance_n=1e-6,
            backend="stark",
        )
        assert report["progress"]["converged"]
        assert report["solver"]["continuation_steps"] == 1
        result: dict[str, Any] = report["progress"]
        return result

    default = solve()
    strict = solve(pin_tolerance_m=1e-6)
    assert 1e-6 < default["reached"]["sheet"]["max_m"] < 2e-4
    assert strict["reached"]["sheet"]["max_m"] <= 1e-6
    assert default["retries"] == 0 < strict["retries"]


@pytest.mark.solver
def test_auto_splits_a_rejected_collider_sweep() -> None:
    plate = Geometry.polygons([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], [0, 1, 2])
    start = plate.replace(point={"position": plate.point["position"] + [0, 0, 0.005]})
    target = start.replace(point={"position": start.point["position"] + [0.032, 0, 0]})
    states, report = simulate.soft_solve(
        bodies={"sheet": {"fixed": [0, 1], "guide_n_m": 1.0, "thickness_m": 0.001}, "plate": {"thickness_m": 0.001}},
        contacts=[["sheet", "plate"]],
        sheet=simulate.soften(plate, material=MEMBRANE),
        plate=target,
        start=simulate.soft_state(plate=start),
        iterations=20,
        solver={"attempts": 1, "halvings": 1},
        tolerance_n=1e-4,
        backend="stark",
    )
    # Two 16 mm intervals must each split into four to fit the 6 mm trial limit.
    assert report["solver"]["continuation_steps"] == 2
    assert report["progress"]["bisections"] == 6
    assert report["progress"]["target_fraction"] == 1
    assert report["progress"]["converged"]
    assert report["geometry"]["crossing_free"]
    np.testing.assert_allclose(states["plate"].arrays["position"], target.point["position"], atol=1e-7)


@pytest.mark.solver
def test_auto_recovers_from_inverting_tet_trial() -> None:
    solid = Geometry.polygons(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]],
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    pad = simulate.soften(solid, material={"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0})
    vol, _ = volume.tet_volume(pad, cells=[[0, 1, 2, 3]])
    targets = pad.point["position"][:3] + np.array([0, 0, 0.015])
    pin = {"points": [0, 1, 2], "targets": targets.tolist(), "stiffness_n_m": 1e6, "tolerance_m": 1e-4}
    params = {
        "bodies": {"pad": {"pins": [pin], "guide_n_m": 15.0}},
        "pad": pad,
        "volumes": vol,
        "iterations": 60,
        "tolerance_n": 1e-5,
        "backend": "stark",
        "solver": {"halvings": 1},
    }
    _, failed = simulate.soft_solve(continuation_steps=1, **params)
    assert not failed["progress"]["converged"]
    assert failed["progress"]["bisections"] == 0
    solved, report = simulate.soft_solve(**params)
    assert report["progress"]["converged"]
    assert report["progress"]["bisections"] > 0
    assert report["progress"]["retries"] == 0
    assert report["geometry"]["inverted_cells"] == {"pad": []}
    np.testing.assert_allclose(solved["pad"].arrays["position"][:3], targets, atol=1e-6)


@pytest.mark.solver
def test_iteration_limit_does_not_trigger_bisection() -> None:
    sheet = _pleated(0, 0)
    _, report = simulate.soft_solve(
        bodies={"sheet": {"fixed": list(range(5))}},
        sheet=sheet,
        start=simulate.soft_state(sheet=sheet.replace(point={"position": sheet.point["position"] + [0.01, 0, 0]})),
        iterations=1,
        tolerance_n=1e-6,
        backend="stark",
    )
    assert not report["progress"]["converged"]
    assert report["progress"]["target_fraction"] == 1
    assert report["progress"]["bisections"] == 0
