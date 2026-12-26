"""Compare explicit and automatic CUDA dispatch to Stark through the public API."""  # noqa: INP001

import os
from typing import Any, Literal

import numpy as np
import pytest

from kata.algorithms import simulate
from kata.core.value import Data, Geometry

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(not os.environ.get("KATA_UIPC_PYTHON"), reason="requires a CUDA worker"),
]
BACKENDS: tuple[Literal["stark", "uipc", "auto"], ...] = ("stark", "uipc", "auto")


def membrane(points: np.ndarray) -> Geometry:
    result: Geometry = simulate.soften(
        Geometry.polygons(points, [0, 1, 2]),
        material={"kind": "membrane", "tension_n_m": 40.0, "area_n_m": 80.0},
    )
    return result


def solve(backend: Literal["stark", "uipc", "auto"], **kwargs: object) -> tuple[dict[str, Data], dict[str, Any]]:
    states, report = simulate.soft_solve(backend=backend, **kwargs)
    np.testing.assert_equal(report["solver"]["name"], "stark" if backend == "stark" else "uipc")
    np.testing.assert_equal(report["progress"]["converged"], desired=True)
    np.testing.assert_equal(report["progress"]["target_fraction"], 1.0)
    return states, report


def mixed_attachments(collider: str, weights: list[float], stiffness: float) -> list[dict[str, Any]]:
    return [
        {
            "body": "a",
            "support": support,
            "kind": "point_triangle",
            "points": [0],
            "targets": [[0, 1, 2]],
            "bary": [weights],
            "stiffness_n_m": stiffness,
        }
        for support in ("b", collider)
    ]


@pytest.mark.parametrize("stiffness", [1e6, 1e7])
def test_rigid_and_soft_attachments_balance_the_applied_load(stiffness: float) -> None:
    a = membrane(np.array([[0.04, 0.04, 0], [0.05, 0.04, 0], [0.04, 0.05, 0]]))
    plane = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]])
    weights = [0.6, 0.2, 0.2]
    load = 0.1
    tol = 1e-6
    reactions = []
    for backend in BACKENDS:
        states, report = solve(
            backend,
            a=a,
            b=membrane(plane),
            c=Geometry.polygons(plane, [0, 1, 2]),
            bodies={
                "a": {"guide_n_m": 5.0, "density_kg_m2": 0.1, "loads_n": {0: [0, 0, load]}},
                "b": {"guide_n_m": 10.0},
                "c": {},
            },
            attachments=mixed_attachments("c", weights, stiffness),
            continuation_steps=1,
            iterations=200,
            tolerance_n=tol,
        )
        z = [states[name].arrays["position"][:, 2].astype(np.float64) for name in ("a", "b", "c")]
        reaction = stiffness * (z[0][0] - weights @ z[2])
        reactions.append(reaction)
        # Internal membrane and soft attachment forces cancel across the six free points.
        imbalance = load - 5 * z[0].sum() - 10 * z[1].sum() - reaction
        np.testing.assert_array_less(abs(imbalance) / 6, tol)
        np.testing.assert_array_less(report["progress"]["residual_n"], tol)
    np.testing.assert_allclose(reactions[1:], reactions[0], atol=6 * tol, rtol=0)


@pytest.mark.parametrize("load", [0.1, 20.0])
def test_light_patch_hard_pin_can_harden(load: float) -> None:
    patch = membrane(np.array([[0.04, 0.04, 0], [0.045, 0.04, 0], [0.04, 0.045, 0]]))
    goal = [0.04, 0.04, 0.0005]
    tolerance = 1e-5
    stiffness = 1e6
    pin = {"points": [0], "targets": [goal], "stiffness_n_m": stiffness, "tolerance_m": tolerance}
    body = {"guide_n_m": 5.0, "density_kg_m2": 0.02, "loads_n": {0: [0, 0, load]}, "pins": [pin]}
    gaps = []
    for backend in BACKENDS:
        states, report = solve(
            backend,
            patch=patch,
            bodies={"patch": body},
            solver={"attempts": 4},
            continuation_steps=1,
            iterations=120,
            tolerance_n=1e-6,
        )
        gap = np.linalg.norm(states["patch"].arrays["position"][0] - goal)
        np.testing.assert_array_less(gap, tolerance)
        np.testing.assert_equal(report["progress"]["retries"] > 0, load > stiffness * tolerance)
        gaps.append(gap)
    if load < stiffness * tolerance:
        np.testing.assert_allclose(gaps[1:], gaps[0], atol=1e-9, rtol=0)


def contact_pair(press: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    top = np.array([[-0.03, 0.01, -0.03], [0, 0.01, 0.03], [0.03, 0.01, -0.03]])
    pull = {"points": [0, 1, 2], "targets": (top - [0, 0.05, 0]).tolist(), "stiffness_n_m": press, "tolerance_m": 0.0}
    bodies = {"floor": {"thickness_m": 0.001}, "tips": {"thickness_m": 0.001, "density_kg_m2": 0.1, "pins": [pull]}}
    return top * [1.01, 0, 1.01], top, bodies


@pytest.mark.parametrize("steps", ["auto", 4])
def test_full_contact_restarts_from_the_accepted_surface(steps: int | Literal["auto"]) -> None:
    base, top, bodies = contact_pair(20.0)
    floor = Geometry.polygons(base, [0, 1, 2])
    for backend in BACKENDS:
        states, report = solve(
            backend,
            floor=floor,
            tips=membrane(top),
            bodies=bodies,
            contacts=[["floor", "tips"]],
            pair_friction=[0.0],
            continuation_steps=steps,
            iterations=120,
            tolerance_n=1e-5,
        )
        np.testing.assert_array_less(1, report["solver"]["continuation_steps"])
        np.testing.assert_equal(report["geometry"]["crossing_free"], desired=True)
        y = states["tips"].arrays["position"][:, 1]
        np.testing.assert_array_less(0.0002, y.min())
        np.testing.assert_array_less(y.max(), 0.002)


@pytest.mark.parametrize(("stiffness", "steps"), [(1e6, 1), (1e7, 1), (1e6, 4), (1e6, "auto")])
def test_attached_point_follows_the_returned_collider(stiffness: float, steps: int | Literal["auto"]) -> None:
    base, top, bodies = contact_pair(20.0)
    start = simulate.soft_state(floor=Geometry.polygons(base - [0, 0.002, 0], [0, 1, 2]))
    load, tol = 0.1, 1e-5
    bodies["a"] = {"guide_n_m": 5.0, "density_kg_m2": 0.1, "loads_n": {0: [0, load, 0]}}
    bodies["b"] = {"guide_n_m": 10.0}
    weights = [0.25, 0.5, 0.25]
    reactions = []
    for backend in BACKENDS:
        states, report = solve(
            backend,
            a=membrane(np.array([[0, 0, 0], [0.01, 0, 0], [0, 0, 0.01]])),
            b=membrane(3 * base),
            floor=Geometry.polygons(base, [0, 1, 2]),
            tips=membrane(top),
            start=start,
            bodies=bodies,
            contacts=[["floor", "tips"]],
            attachments=mixed_attachments("floor", weights, stiffness),
            continuation_steps=steps,
            iterations=250,
            tolerance_n=tol,
        )
        np.testing.assert_equal(report["geometry"]["crossing_free"], desired=True)
        np.testing.assert_array_less(report["progress"]["residual_n"], tol)
        a, b, floor = (states[name].arrays["position"][:, 1].astype(np.float64) for name in ("a", "b", "floor"))
        anchor = weights @ floor
        np.testing.assert_array_less(anchor, 0.0)
        reaction = stiffness * (a[0] - anchor)
        reactions.append(reaction)
        imbalance = load - 5 * a.sum() - 10 * b.sum() - reaction
        np.testing.assert_array_less(abs(imbalance) / 6, tol)
    np.testing.assert_allclose(reactions[1:], reactions[0], atol=6 * tol, rtol=0)


@pytest.mark.parametrize(
    ("stiffness", "steps", "needs_retry"), [(1e6, 1, True), (1e6, 4, True), (1e6, "auto", True), (1e7, 1, False)]
)
def test_contact_honors_authored_pin_group(
    stiffness: float, steps: int | Literal["auto"], *, needs_retry: bool
) -> None:
    base, top, bodies = contact_pair(500.0)
    goal = base + np.array([0, 0.002, 0])
    tolerance = 1e-5
    bodies["floor"]["pins"] = [
        {
            "points": [0, 1, 2],
            "targets": goal.tolist(),
            "stiffness_n_m": stiffness,
            "tolerance_m": tolerance,
        }
    ]
    case = {
        "floor": membrane(base),
        "tips": membrane(top),
        "bodies": bodies,
        "contacts": [["floor", "tips"]],
        "continuation_steps": steps,
        "iterations": 200,
        "tolerance_n": 1e-5,
    }
    for backend in BACKENDS:
        states, report = solve(backend, **case)
        np.testing.assert_array_less(tolerance, report["solver"]["pin_tolerance_m"])
        drift = np.linalg.norm(states["floor"].arrays["position"] - goal, axis=1)
        np.testing.assert_array_less(drift.max(), tolerance)
        if backend != "stark":
            np.testing.assert_equal(report["progress"]["retries"] > 0, needs_retry)

    if needs_retry:
        _, report = simulate.soft_solve(backend="uipc", solver={"attempts": 1}, **case)
        np.testing.assert_equal(report["progress"]["converged"], desired=False)
        np.testing.assert_equal(report["progress"]["retries"], 0)
        np.testing.assert_array_less(tolerance, report["progress"]["reached"]["floor"]["max_m"])
