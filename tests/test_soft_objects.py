from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata

BULK = {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0}
SHEET = {"kind": "membrane", "tension_n_m": 2.0, "area_n_m": 5.0}
CORNERS = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32)


def specimen() -> kata.Character:
    mesh = kata.Part(CORNERS, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], point_ids=[21, 22, 23, 24])
    top = kata.Part([[-0.3, -0.3, 0.08], [0.6, -0.3, 0.08], [-0.3, 0.6, 0.08]], [[0, 1, 2]], point_ids=[5, 7, 9])
    return kata.Character().with_part("pad", mesh).with_part("film", top)


def solve_settings() -> dict[str, Any]:
    return {
        "bodies": {
            "pad": {"fixed": [21, 22, 23], "volume": {"cells": [[0, 1, 2, 3]], "fiber": [0, 0, 1], "stretch": 1.0}},
            "film": {},
        },
        "contacts": [{"points": "pad", "surface": "film", "inside": True, "gap_m": 0.002, "stiffness_n_m": 1200.0}],
        "history": 6,
        "iterations": 80,
        "tolerance_n": 1.0e-6,
        "armijo": 0.0001,
        "barrier": 0.25,
    }


def test_change_stiffness_across_native_save(tmp_path: Path) -> None:
    initial = specimen()
    body = kata.soft_body(initial, "pad", BULK).value
    p = body.part("pad")
    assert "soft_rest_m" not in initial.part("pad").attributes
    moved = body.with_part("pad", p.replace(positions=p.positions + np.array([0.1, 0, 0])))
    hard = kata.soft_body(moved, "pad", BULK | {"mu_pa": 1800.0}).value
    path = tmp_path / "body.kata"
    hard.save(path)
    loaded, _ = kata.load(path)
    part = loaded.part("pad")
    np.testing.assert_allclose(part.attributes["soft_rest_m"], CORNERS)
    np.testing.assert_allclose(part.attributes["soft_moduli_pa"], [[1800.0, 2400.0]])
    assert part.attribute_specs["soft_moduli_pa"]["level"] == "part"
    changed = kata.soft_body(loaded, "pad", SHEET, reset=True).value
    np.testing.assert_array_equal(changed.part("pad").attributes["soft_rest_m"], part.positions)
    assert "soft_moduli_pa" not in changed.part("pad").attributes
    assert not kata.soft_body(changed, "pad", {"kind": "rigid"}).value.part("pad").attributes


def test_revise_material() -> None:
    body = kata.soft_body(specimen(), "film", SHEET).value
    step = kata.recipe(body, "film")["steps"][-1]["step"]
    revised = kata.revise(body, "film", step, {"material": {"area_n_m": 7.0}})
    np.testing.assert_allclose(revised.value.part("film").attributes["soft_moduli_n_m"], [[2.0, 7.0]])


def test_pressure_is_shared_and_skin_slides() -> None:
    body = kata.soft_body(specimen(), "pad", BULK).value
    settings = solve_settings()
    rigid = kata.soft_solve(body, settings)
    assert rigid["geometry"]["crossing_free"]
    pressed = rigid["bodies"]["pad"]["positions_m"][3][2]
    assert 0.075 < pressed < 0.08
    np.testing.assert_allclose(rigid["bodies"]["film"]["positions_m"], body.part("film").positions)
    flexible = kata.soft_body(body, "film", SHEET).value
    settings["bodies"]["film"] = {"guide_n_m": 30.0}
    shared = kata.soft_solve(flexible, settings)
    assert shared["progress"]["energy_j"] < shared["progress"]["initial_j"]
    assert pressed < shared["bodies"]["pad"]["positions_m"][3][2] < 0.1
    assert min(p[2] for p in shared["bodies"]["film"]["positions_m"]) > 0.08
    settings["bodies"]["film"]["loads_n"] = {str(i): [0.3, 0.0, 0.0] for i in (5, 7, 9)}
    sliding = kata.soft_solve(flexible, settings)
    assert sliding["geometry"]["crossing_free"]
    assert sliding["bodies"]["film"]["positions_m"][0][0] > -0.295
    assert abs(sliding["bodies"]["pad"]["positions_m"][3][0]) < 0.002
    np.testing.assert_allclose(flexible.part("pad").positions, CORNERS)


def test_fibre_activation_and_load() -> None:
    c = kata.soft_body(specimen(), "pad", BULK).value
    request = solve_settings()
    request["contacts"] = []
    volume = request["bodies"]["pad"]
    volume["fixed"] = [21]
    volume["volume"]["stretch"] = 0.8
    active = kata.soft_solve(c, request)
    assert active["progress"]["converged"]
    np.testing.assert_allclose(active["bodies"]["pad"]["volume_ratio"], 1.0, atol=1.0e-5)
    np.testing.assert_allclose(active["bodies"]["pad"]["positions_m"][3][2], 0.08, atol=1.0e-5)
    volume["fixed"] = [21, 22, 23]
    volume["volume"]["stretch"] = 1.0
    volume["loads_n"] = {"24": [0.0, 0.0, -0.1]}
    soft = kata.soft_solve(c, request)
    hard = kata.soft_solve(kata.soft_body(c, "pad", BULK | {"mu_pa": 8000.0}).value, request)
    assert soft["bodies"]["pad"]["positions_m"][3][2] < hard["bodies"]["pad"]["positions_m"][3][2] < 0.1


def test_bad_inputs_and_unresolved_contact() -> None:
    with pytest.raises(kata.KataError, match="positive"):
        kata.soft_body(specimen(), "film", SHEET | {"tension_n_m": 0.0})
    body = kata.soft_body(specimen(), "pad", BULK).value
    request = solve_settings()
    request["bodies"]["pad"]["fixed"] = [99]
    with pytest.raises(kata.KataError, match="99"):
        kata.soft_solve(body, request)
    request["bodies"]["pad"]["fixed"] = [21, 22, 23]
    request["contacts"][0]["stiffness_n_m"] = 0.1
    result = kata.soft_solve(body, request)
    assert result["progress"]["contacts"][0]["shortfall_m"] > 0.01
    assert not result["geometry"]["crossing_free"]
    request["bodies"]["pad"]["volume"]["cells"] = [[1, 0, 2, 3]]
    with pytest.raises(kata.KataError, match="positive reference"):
        kata.soft_solve(body, request)
