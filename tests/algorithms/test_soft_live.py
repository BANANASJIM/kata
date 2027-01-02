"""Live geometry inputs to state, hinge and pin construction."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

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
    assert set(hinge) == set(registered("soft_solve").spec["schemas"]["SoftHingeSpec"])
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
    with pytest.raises(ValueError, match="has no key 'stiffness'"):
        simulate.oriented_hinges(sheet, bending_nm=1, body={"stiffness": 1})
    with pytest.raises(TypeError, match="bending_regions"):
        simulate.oriented_hinges(sheet, bending_nm=1, body={"bending_regions": {"base": False}})


@pytest.mark.solver
def test_a_geometry_starts_a_solve_at_its_positions_with_the_same_rest() -> None:
    sheet = simulate.soften(_fold(), material=FILM)
    posed = sheet.replace(point={"position": sheet.point["position"] + [0, 0, 0.001]})
    solved, report = simulate.soft_solve(
        sheet=sheet,
        bodies={"sheet": {"fixed": IDS[:3]}},
        start={"sheet": posed},
        iterations=50,
        tolerance_n=1e-6,
    )
    assert not report["warnings"]
    assert report["progress"]["start"] == "given"
    np.testing.assert_allclose(solved["sheet"].arrays["position"][:3], sheet.point["position"][:3], atol=1e-6)


@pytest.mark.solver
def test_a_geometry_with_another_rest_warns_that_the_part_is_reshaped() -> None:
    sheet = simulate.soften(_fold(), material=FILM)
    smaller = sheet.replace(point={"rest": sheet.point["rest"] * 0.99})
    _, report = simulate.soft_solve(
        sheet=sheet, bodies={"sheet": {"fixed": IDS[:3]}}, start={"sheet": smaller}, iterations=50, tolerance_n=1e-6
    )
    assert any("sheet: the rest shape changed" in warning for warning in report["warnings"])


def test_start_and_volumes_say_what_they_take() -> None:
    sheet = _fold()
    solid = simulate.soften(_fold(), material={"kind": "solid", "mu_pa": 800, "kappa_pa": 2400})
    settings: dict[str, Any] = {"bodies": {"sheet": {}}, "iterations": 10, "tolerance_n": 1e-5}
    result: tuple[Any, Any] = ({"sheet": Data({"body": "sheet", "rest_digest": None})}, {})
    cases: list[tuple[dict[str, Any], str]] = [
        ({"start": sheet}, r"start must be .*start=\{'body': \.\.\.\}, got Geometry"),
        ({"start": "first/sheet"}, r"start must be .*got 'first/sheet'.*kata\.Live"),
        ({"start": [sheet]}, "start must be .*got list"),
        ({"start": result}, "'start' is a pair.*give its first item"),
        ({"start": {"sheet": (sheet, {})}}, r"start\['sheet'\] is a pair.*give its first item"),
        ({"volumes": sheet}, r"volumes must be .*tet_mesh.*volumes=\{'body': \.\.\.\}, got Geometry"),
        ({"volumes": "tets"}, r"volumes must be .*got 'tets'.*kata\.Live"),
        ({"volumes": [Data()]}, "volumes must be .*got list"),
        ({"volumes": {"sheet": (Data(), {})}}, r"volumes\['sheet'\] is a pair.*give its first item"),
    ]
    for given, match in cases:
        with pytest.raises(TypeError, match=match):
            simulate.soft_solve(sheet=solid if "volumes" in given else sheet, **settings, **given)


def test_a_recipe_refuses_a_value_inside_a_parameter(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path)
    fold = lib.add("fold", _fold(), kind="geometry", author="test", source="test", license="MIT")
    c = kata.Character(lib).apply(source.load, "sheet", value=fold)
    settings: dict[str, Any] = {"bodies": {"sheet": {}}, "iterations": 10, "tolerance_n": 1e-5, "sheet": "sheet"}
    reads = r"step 'solve': 'soft_solve' input {}\['sheet'\] takes At, Live or Asset, not {}.*kata\.Live"
    plain = r"step 'solve': 'soft_solve' input {} is kept in the recipe as plain data.* cannot be {}"
    cases: list[tuple[dict[str, Any], str]] = [
        ({"start": {"sheet": c["sheet"]}}, reads.format("start", "Geometry")),
        ({"volumes": {"sheet": Data()}}, reads.format("volumes", "Data")),
        ({"bodies": {"sheet": Data({})}}, reads.format("bodies", "Data")),
        (
            {"bodies": {"sheet": {"thickness_m": Live("sheet")}}},
            plain.format(r"bodies\['sheet'\]\['thickness_m'\]", "Live"),
        ),
        (
            {"bodies": {"sheet": {"loads_n": {"a": Data()}}}},
            plain.format(r"bodies\['sheet'\]\['loads_n'\]\['a'\]", "Data"),
        ),
    ]
    for given, match in cases:
        with pytest.raises(kata.Refused, match=match):
            c.apply(simulate.soft_solve, "solved", id="solve", **(settings | given))
    moved = c.apply(shape.offset, "sheet", id="nudge", ids=[IDS[0]], delta=[0, 0, 0.1])
    with pytest.raises(kata.Refused, match=r"step 'nudge': parameter ids\[0\] is kept .* cannot be Geometry"):
        moved.revise("nudge", ids=[c["sheet"]])


def test_start_refuses_bad_types_counts_ids_and_nonfinite_positions() -> None:
    nowhere = _fold().replace(point={"position": np.full((4, 3), np.nan)})
    short = _fold().replace(point={"position": np.zeros((3, 3))})
    fewer = Geometry.polygons(np.eye(3), [0, 1, 2])
    renamed = _fold().replace(point={"id": np.arange(4)})
    cases: list[tuple[Any, type[Exception], str]] = [
        *((bad, TypeError, "Geometry") for bad in (False, "bad", Data(value={}), None)),
        (nowhere, ValueError, "finite"),
        *((bad, ValueError, r"shape|point IDs") for bad in (short, fewer, renamed)),
    ]
    for given, error, match in cases:
        with pytest.raises(error, match=match):
            simulate.soft_solve(
                sheet=_fold(), bodies={"sheet": {}}, start={"sheet": given}, iterations=10, tolerance_n=1e-5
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
            start={"plate": Live("plate/rest")},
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
    assert {"rest", "solve"} <= set(next_pose.receipt.recomputed)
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
