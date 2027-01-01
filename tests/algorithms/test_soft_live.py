"""Live geometry inputs to state, hinge and pin construction."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata import Data, Geometry, Live
from kata.algorithms import shape, simulate, source
from kata.core.algorithm import registered

if TYPE_CHECKING:
    from pathlib import Path

BASE = 2**63 + 42
IDS = [BASE + i for i in range(4)]
FILM = {"kind": "membrane", "tension_n_m": 40.0, "area_n_m": 80.0}


def _fold() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0, -0.02, 0.02]], [[0, 1, 2], [1, 0, 3]], point_ids=IDS
    ).replace(face={"region/base": [True, False]})


def test_live_signed_hinge_schema_and_material() -> None:
    spec = registered("oriented_hinges").spec
    assert spec["inputs"]["geometry"]["type"] == ["Geometry"]
    assert spec["returns"] == "Data"
    geometry = _fold().replace(point={"bending_scale": [1, 3, 9, 9]})
    cfg = simulate.oriented_hinges(geometry, bending_nm=0.01, body={"bending_regions": {"base": 3}})
    assert isinstance(cfg, Data)
    (hinge,) = cfg.value["hinges"]
    assert set(hinge) == set(spec["schemas"]["SoftHingeSpec"])
    assert list(hinge["verts"]) == IDS
    assert hinge["rest_angle"] == pytest.approx(-math.pi / 4)
    assert hinge["edge_over_height"] == pytest.approx(6 / (1 + math.sqrt(2)))
    assert hinge["stiffness"] == pytest.approx(0.06)
    disabled = geometry.replace(point={"bending_scale": [0, 0, 9, 9]})
    assert not simulate.oriented_hinges(disabled, bending_nm=1).value["hinges"]


@pytest.mark.parametrize("invalid", [True, -1, float("nan"), float("inf"), "1"])
def test_hinge_refuses_invalid_stiffness(invalid: object) -> None:
    with pytest.raises((TypeError, ValueError), match="bending_nm"):
        simulate.oriented_hinges(_fold(), bending_nm=invalid)


def test_hinge_refuses_invalid_topology_and_body() -> None:
    sheet = _fold()
    with pytest.raises(ValueError, match="winding"):
        simulate.oriented_hinges(sheet.replace(corner={"point": [0, 1, 2, 0, 1, 3]}), bending_nm=1)
    with pytest.raises(ValueError, match="degenerate"):
        simulate.oriented_hinges(sheet.replace(point={"position": np.zeros((4, 3))}), bending_nm=1)
    with pytest.raises(ValueError, match="unsupported"):
        simulate.oriented_hinges(sheet, bending_nm=1, body={"stiffness": 1})
    with pytest.raises(TypeError, match="bending_regions"):
        simulate.oriented_hinges(sheet, bending_nm=1, body={"bending_regions": {"base": False}})


@pytest.mark.solver
def test_direct_state_uses_current_positions_and_shared_rest_digest() -> None:
    sheet = simulate.soften(_fold(), material=FILM)
    posed = sheet.replace(point={"position": sheet.point["position"] + [0, 0, 0.001]})
    state = simulate.soft_state(sheet=posed, plate=_fold())
    assert state.value["bodies"]["plate"] == {"body": "plate", "rest_digest": None}
    np.testing.assert_array_equal(state.arrays["sheet/position"], posed.point["position"])
    assert state.arrays["sheet/interior"].shape == (0, 3)
    solved, report = simulate.soft_solve(
        sheet=sheet,
        bodies={"sheet": {"fixed": IDS[:3]}},
        start=simulate.soft_state(sheet=posed),
        iterations=50,
        tolerance_n=1e-6,
    )
    assert not report["warnings"]
    assert state.value["bodies"]["sheet"]["rest_digest"] == solved["sheet"].value["rest_digest"]


def test_state_refuses_bad_types_counts_ids_and_nonfinite_positions() -> None:
    for bad in [False, "bad", Data(value={}), None]:
        with pytest.raises(TypeError, match="Geometry"):
            simulate.soft_state(part=bad)
    with pytest.raises(ValueError, match="finite"):
        simulate.soft_state(part=_fold().replace(point={"position": np.full((4, 3), np.nan)}))
    with pytest.raises(ValueError, match="shape"):
        simulate.soft_state(part=_fold().replace(point={"position": np.zeros((3, 3))}))
    for geo in [Geometry.polygons(np.eye(3), [0, 1, 2]), _fold().replace(point={"id": np.arange(4)})]:
        with pytest.raises(ValueError, match=r"shape|point IDs"):
            simulate.soft_solve(
                sheet=_fold(),
                bodies={"sheet": {}},
                start=simulate.soft_state(sheet=geo),
                iterations=10,
                tolerance_n=1e-5,
            )


def _translate(z: float) -> list[list[float]]:
    return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1]]


@pytest.mark.solver
def test_revise_live_obstacle_hinges_and_named_targets(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    asset = lib.add("fold", _fold(), kind="geometry", author="test", source="test", license="MIT")
    pins = [
        {"points": "base", "targets": {"geometry": "goal", "points": "base"}, "stiffness_n_m": 1e6, "tolerance_m": 1e-6}
    ]
    c = (
        kata.Character(lib)
        .apply(source.load, "input", value=asset)
        .apply(shape.transform, "plate/rest", geometry="input", id="rest", matrix=_translate(0.01))
        .apply(simulate.soft_state, "initial", id="initial", plate=Live("plate/rest"))
        .apply(simulate.soften, "sheet", geometry="input", material=FILM)
        .apply(shape.transform, "goal", geometry="input", id="move", matrix=_translate(0.003))
        .apply(
            simulate.oriented_hinges, "folds", id="folds", geometry=Live("goal"), bending_nm=0.001, body={"pins": pins}
        )
        .apply(
            simulate.soft_solve,
            {"sheet": "final", "plate": "obstacle"},
            id="solve",
            bodies={"sheet": Live("folds"), "plate": {}},
            sheet="sheet",
            plate="input",
            goal=Live("goal"),
            start=Live("initial"),
            iterations=100,
            tolerance_n=1e-6,
            backend="stark",
        )
    )
    before = c["final"]
    assert isinstance(before, Data)
    np.testing.assert_allclose(before.arrays["position"][:3, 2], 0.003, atol=1e-6)
    change = _translate(0.008)
    change[2][2] = 2
    revised = c.revise("move", matrix=change)
    assert {"folds", "solve"} <= set(revised.receipt.recomputed)
    after, cfg = revised["final"], revised["folds"]
    assert isinstance(after, Data)
    assert isinstance(cfg, Data)
    assert cfg.value["hinges"][0]["rest_angle"] == pytest.approx(-math.atan(2))
    np.testing.assert_allclose(after.arrays["position"][:3, 2], 0.008, atol=1e-6)
    next_pose = revised.revise("rest", matrix=_translate(0.02))
    assert {"initial", "solve"} <= set(next_pose.receipt.recomputed)
    obstacle = next_pose["obstacle"]
    assert isinstance(obstacle, Data)
    assert obstacle.value["peak_m"] == pytest.approx(0.02)


@pytest.mark.solver
def test_ordered_live_targets_and_mismatched_regions() -> None:
    sheet = simulate.soften(_fold(), material=FILM)
    goal = Geometry.polygons([[0, 0.02, 0.005], [0, 0, 0.005], [0.02, 0, 0.005]], [0, 1, 2])
    goal = goal.replace(face={"region/base": [True]})

    def solve(points: str | list[int]) -> Data:
        pins = [
            {
                "points": IDS[:3],
                "targets": {"geometry": "goal", "points": points},
                "stiffness_n_m": 1e6,
                "tolerance_m": 1e-6,
            }
        ]
        result, _ = simulate.soft_solve(
            bodies={"sheet": {"pins": pins}}, sheet=sheet, goal=goal, iterations=80, tolerance_n=1e-6
        )
        state = result["sheet"]
        assert isinstance(state, Data)
        return state

    np.testing.assert_allclose(solve([1, 2, 0]).arrays["position"][:3], goal.point["position"][[1, 2, 0]], atol=1e-6)
    with pytest.raises(ValueError, match="targets for"):
        solve([1, 2])
    with pytest.raises(ValueError, match="region point"):
        solve("base")
