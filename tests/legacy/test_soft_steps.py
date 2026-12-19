"""Stepping a solve from a previous result toward a newly posed target."""

import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from examples import soft_steps

from kata import legacy as kata

pytestmark = pytest.mark.solver

BULK = {"kind": "solid", "mu_pa": 800.0, "kappa_pa": 2400.0}
SHEET = {"kind": "membrane", "tension_n_m": 2.0, "area_n_m": 5.0}
CORNERS = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32)
TET = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]


def pad() -> kata.Character:
    part = kata.Part(CORNERS, TET, point_ids=[21, 22, 23, 24])
    return kata.soft_body(kata.Character().with_part("pad", part), "pad", BULK).value


def settings(fixed: list[int]) -> dict[str, Any]:
    return {
        "bodies": {"pad": {"fixed": fixed, "volume": {"cells": [[0, 1, 2, 3]], "fiber": [0, 0, 1], "stretch": 0.8}}},
        "iterations": 100,
        "tolerance_n": 1.0e-7,
    }


def posed(c: kata.Character, positions: np.ndarray) -> kata.Character:
    return c.with_part("pad", c.part("pad").replace(positions=positions.astype(np.float32)))


def turn(points: np.ndarray, degrees: float, shift: tuple[float, float, float]) -> np.ndarray:
    a = np.radians(degrees)
    rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return np.asarray(points @ rotation.T + np.array(shift), dtype=float)


def test_solving_again_from_a_result_holds_still() -> None:
    c = pad()
    first = kata.soft_solve(c, settings([21, 22, 23]))
    again = kata.soft_solve(c, settings([21, 22, 23]) | {"start": first["bodies"]})
    assert first["progress"]["start"] == "stored"
    assert again["progress"]["start"] == "given"
    assert again["progress"]["converged"]
    np.testing.assert_allclose(
        again["bodies"]["pad"]["positions_m"], first["bodies"]["pad"]["positions_m"], rtol=0, atol=1.0e-7
    )


def test_fixed_points_are_carried_from_the_start_to_their_targets() -> None:
    c = pad()
    first = kata.soft_solve(c, settings([21, 22, 23]))
    moved = posed(c, turn(CORNERS.astype(float), 20.0, (0.02, 0.01, 0.0)))
    step = kata.soft_solve(moved, settings([21, 22, 23]) | {"start": first["bodies"]})
    reached = step["progress"]["reached"]["pad"]
    assert step["progress"]["converged"]
    assert reached["max_m"] <= 1.0e-6
    assert reached["point_id"] in (21, 22, 23)
    assert step["geometry"]["inverted_cells"] == {"pad": []}
    assert not step["warnings"]
    expected = turn(np.asarray(first["bodies"]["pad"]["positions_m"]), 20.0, (0.02, 0.01, 0.0))
    np.testing.assert_allclose(step["bodies"]["pad"]["positions_m"], expected, rtol=0, atol=1.0e-5)


def test_a_rigid_part_moves_up_to_a_film_without_passing_it() -> None:
    plane = kata.Part([[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0]], [[0, 1, 2]])
    film = kata.Part([[-0.01, -0.01, 0.003], [0.012, -0.01, 0.003], [0.0, 0.01, 0.003]], [[0, 1, 2]])
    c = kata.soft_body(kata.Character().with_part("a", film).with_part("b", plane), "a", SHEET).value
    request = {
        "bodies": {"a": {"thickness_m": 0.001, "guide_n_m": 10.0}, "b": {"thickness_m": 0.001}},
        "contacts": [["a", "b"]],
        "iterations": 200,
        "tolerance_n": 1.0e-7,
    }
    first = kata.soft_solve(c, request)
    raised = c.with_part("b", plane.replace(positions=plane.positions + np.array([0, 0, 0.0025], np.float32)))
    step = kata.soft_solve(raised, request | {"start": first["bodies"]})
    assert step["progress"]["converged"]
    assert step["geometry"]["crossing_free"]
    assert step["progress"]["reached"]["b"]["max_m"] <= 1.0e-6
    assert min(p[2] for p in step["bodies"]["a"]["positions_m"]) > 0.0025


def test_a_start_that_does_not_fit_is_refused_by_part() -> None:
    c = pad()
    first = kata.soft_solve(c, settings([21, 22, 23]))
    short = first["bodies"]["pad"] | {"positions_m": first["bodies"]["pad"]["positions_m"][:3]}
    with pytest.raises(kata.KataError, match="pad: start has 3 surface"):
        kata.soft_solve(c, settings([21, 22, 23]) | {"start": {"pad": short}})
    omitted = kata.soft_solve(c, settings([21, 22, 23]) | {"start": {}})
    np.testing.assert_allclose(omitted["bodies"]["pad"]["positions_m"], first["bodies"]["pad"]["positions_m"])
    with pytest.raises(kata.KataError, match="start has part cap"):
        kata.soft_solve(c, settings([21, 22, 23]) | {"start": first["bodies"] | {"cap": short}})


def test_cells_pinned_inverted_at_their_targets_are_refused() -> None:
    c = pad()
    first = kata.soft_solve(c, settings([21, 22, 23]))
    flipped = posed(c, CORNERS * np.array([1, 1, -1]))
    with pytest.raises(kata.KataError, match="inverted at their targets") as refused:
        kata.soft_solve(flipped, settings([21, 22, 23, 24]) | {"start": first["bodies"]})
    assert refused.value.code == "invalid_input"


def test_a_step_too_large_returns_its_checks_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    c = pad()
    first = kata.soft_solve(c, settings([21, 22, 23]))
    far = posed(c, turn(CORNERS.astype(float), 60.0, (0.3, 0.0, 0.0)))
    step = kata.soft_solve(far, settings([21, 22, 23]) | {"start": first["bodies"], "iterations": 1})
    assert not step["progress"]["converged"]
    assert step["progress"]["reached"]["pad"]["max_m"] > 0.01
    assert any("from their targets" in w for w in step["warnings"])
    helper = tmp_path / "kata-stark"
    helper.write_text("#!/bin/sh\ncat > /dev/null\nexit 3\n")
    helper.chmod(helper.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("KATA_STARK", str(helper))
    with pytest.raises(kata.KataError, match="The start is unchanged") as failed:
        kata.soft_solve(far, settings([21, 22, 23]) | {"start": first["bodies"]})
    assert failed.value.code == "solver_failed"


def test_a_changed_rest_shape_between_steps_is_flagged() -> None:
    c = pad()
    first = kata.soft_solve(c, settings([21, 22, 23]))
    grown = posed(c, CORNERS * 1.2)
    reshaped = kata.soft_body(grown, "pad", BULK, reset=True).value
    step = kata.soft_solve(posed(reshaped, CORNERS), settings([21, 22, 23]) | {"start": first["bodies"]})
    assert first["bodies"]["pad"]["rest_digest"] != step["bodies"]["pad"]["rest_digest"]
    assert any("rest shape changed" in w for w in step["warnings"])


def test_the_example_walk_turns_the_pad_in_accepted_steps() -> None:
    c = pad()
    steps = soft_steps.walk(
        lambda t: posed(c, turn(CORNERS.astype(float), 40.0 * t, (0.0, 0.0, 0.0))), settings([21, 22, 23]), [0.5, 1.0]
    )
    assert steps[0][0] == 0.0
    assert steps[-1][0] == 1.0
    assert [r["progress"]["start"] for _, r in steps[1:]] == ["given"] * (len(steps) - 1)
    end = steps[-1][1]
    assert end["progress"]["converged"]
    assert end["progress"]["reached"]["pad"]["max_m"] <= 1.0e-6


def test_a_fixed_part_with_a_dropped_face_reaches_its_targets_when_stepped() -> None:
    plane = [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0]]
    b = kata.Part([*plane, [0.0, -0.1, 0.0], [0.1, -0.1, 0.0]], [[0, 1, 2], [0, 3, 4]])
    film = kata.Part([[-0.01, -0.01, 0.003], [0.012, -0.01, 0.003], [0.0, 0.01, 0.003]], [[0, 1, 2]])
    c = kata.soft_body(kata.Character().with_part("a", film).with_part("b", b), "a", SHEET).value
    request = {
        "bodies": {"a": {"thickness_m": 0.001, "guide_n_m": 10.0}, "b": {"thickness_m": 0.001}},
        "contacts": [["a", "b"]],
        "iterations": 200,
        "tolerance_n": 1.0e-7,
    }
    shift = np.array([0.01, 0.0, 0.0], np.float32)
    first = kata.soft_solve(c, request)
    moved = c.with_part("b", b.replace(positions=b.positions + shift))
    step = kata.soft_solve(moved, request | {"start": first["bodies"]})
    miss = np.linalg.norm(np.asarray(step["bodies"]["b"]["positions_m"]) - moved.part("b").positions, axis=1)
    assert miss.max() <= 1.0e-6
    assert step["progress"]["reached"]["b"]["max_m"] <= 1.0e-6
    assert not step["warnings"] or all("from their targets" not in w for w in step["warnings"])
    walked = soft_steps.walk(
        lambda t: c.with_part("b", b.replace(positions=b.positions + shift * t)), request, [0.5, 1.0]
    )
    assert walked[-1][0] == 1.0


def test_an_inverted_given_start_asks_for_an_earlier_result() -> None:
    c = pad()
    first = kata.soft_solve(c, settings([21, 22, 23]))
    bad = first["bodies"]["pad"] | {"positions_m": (CORNERS * np.array([1, 1, -1])).tolist()}
    with pytest.raises(kata.KataError, match="step from an earlier accepted result"):
        kata.soft_solve(c, settings([21, 22, 23]) | {"start": {"pad": bad}})


def test_one_thread_by_default_repeats_exactly() -> None:
    c = pad()
    moved = posed(c, turn(CORNERS.astype(float), 10.0, (0.01, 0.0, 0.0)))
    start = kata.soft_solve(c, settings([21, 22, 23]))["bodies"]
    runs = [kata.soft_solve(moved, settings([21, 22, 23]) | {"start": start}) for _ in range(2)]
    assert [r["solver"]["threads"] for r in runs] == [1, 1]
    assert runs[0]["bodies"]["pad"]["positions_m"] == runs[1]["bodies"]["pad"]["positions_m"]
    faster = kata.soft_solve(moved, settings([21, 22, 23]) | {"start": start, "threads": 2})
    assert faster["solver"]["threads"] == 2
    with pytest.raises(kata.KataError, match="threads"):
        kata.soft_solve(moved, settings([21, 22, 23]) | {"threads": 0})
