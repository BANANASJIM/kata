"""Numeric inputs must keep booleans distinct from zero and one."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kata
from kata.algorithms import surface
from kata.core.algorithm import registered


@pytest.fixture
def grid() -> kata.Geometry:
    cage: kata.Geometry = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    return cage.replace(point={"id": np.arange(25, dtype=np.uint64)})


@pytest.fixture(params=[True, False, np.bool_(1), np.bool_(0)])
def flag(request: pytest.FixtureRequest) -> bool | np.bool_:
    value: bool | np.bool_ = request.param
    return value


@pytest.mark.parametrize("field", ["fixed", "slides", "start", "at"])
def test_boolean_cannot_select_a_control(grid: kata.Geometry, *, flag: bool | np.bool_, field: str) -> None:
    curve = {"points": [[0, 0, 0], [2, 0, 0]], "start": [0, 1, 2]}
    partial: dict[str, dict[str, Any]] = {
        "fixed": {"fixed": [flag]},
        "slides": {"slides": [{"vertices": [flag], "normal": [0, 1, 0]}]},
        "start": {"curves": {"c": {**curve, "start": [flag, 2, 3]}}},
        "at": {"curves": {"c": {**curve, "at": {"0": flag}}}},
    }
    with pytest.raises(TypeError, match="integer IDs"):
        surface.subd_fit(grid, settings={"points": {12: [2, 2, 0.1]}, **partial[field]})


def _rejects(field: str, function: Callable[..., object], *args: object, **kwargs: object) -> None:
    with pytest.raises(TypeError, match=field):
        function(*args, **kwargs)


def test_boolean_cannot_be_a_level(grid: kata.Geometry, *, flag: bool | np.bool_) -> None:
    _rejects("level", surface.subd_evaluate, grid, level=flag)
    _rejects("level", surface.subd_measure, grid, at=12, level=flag)
    _rejects(
        "level",
        surface.subd_fair,
        grid,
        level=flag,
        settings={"vertices": [12], "fair": 1, "hinge": 0, "max_move_m": 0.001},
    )


def test_boolean_cannot_be_a_coordinate(grid: kata.Geometry, *, flag: bool | np.bool_) -> None:
    _rejects("rows", surface.subd_cage, [[[0, 0, 0], [1, 0, flag]], [[0, 1, 0], [1, 1, 0]]])
    _rejects("points", surface.curve_trace, grid, [[0, 0, 0], [1, flag, 0]], "edge")


def test_boolean_cannot_be_a_surface_number(grid: kata.Geometry, *, flag: bool | np.bool_) -> None:
    _rejects("angle_deg", surface.round_facets, grid, angle_deg=flag)
    _rejects("seed", surface.scatter_points, grid, count=1, seed=flag)
    _rejects("distance_m", surface.surface_offset, grid, distance_m=flag)
    _rejects("thickness_m", surface.surface_shell, grid, thickness_m=flag)
    _rejects("clearance_m", surface.clearance, grid, grid, clearance_m=flag)
    _rejects("mobility", surface.surface_settle, grid, contacts=[], iterations=1, mobility={flag: 0.5})
    _rejects("parting_edges", surface.vector_heat_field, grid, [], parting_edges=[(flag, 2)])
    _rejects("samples", surface.extract_strands, grid, samples=flag)


def test_nested_numbers_distinguish_flags_from_numeric_fields(grid: kata.Geometry, *, flag: bool | np.bool_) -> None:
    _rejects("panels", surface.surface_panels, {"p": {"rows": [[[0, 0, flag]]]}})
    _rejects("sigma", surface.surface_relief, {"r": {"sigma": flag}}, [[0.5, 0.5]])
    _rejects(
        "phase",
        surface.surface_loft,
        {"a": [], "b": []},
        ["a", "b"],
        rows=1,
        columns=1,
        alignment={"a": {"phase": flag, "reverse": True}},
    )
    _rejects(
        "weight", surface.subd_fit, grid, grid, settings={"regions": {"unmarked": {"weight": flag, "feature": True}}}
    )
    _rejects("coverage", surface.subd_fit, grid, grid, settings={"coverage": {"samples": flag}})
    _rejects(
        "separate",
        surface.subd_fit,
        grid,
        grid,
        settings={"separate": {"region": "a", "clearance_m": 0.1, "passes": flag}},
    )
    _rejects(
        "at",
        surface.subd_fit,
        grid,
        settings={"curves": {"c": {"points": [[0, 0, 0], [1, 0, 0]], "start": [0, 1], "at": {flag: 0}}}},
    )


def test_boolean_loft_counts_and_stations_are_refused(*, flag: bool | np.bool_) -> None:
    curves = {"a": [[0, 0, 0], [1, 0, 0]], "b": [[0, 1, 0], [1, 1, 0]]}
    _rejects("columns", surface.surface_loft, curves, list(curves), columns=flag, rows=1)
    _rejects("columns", surface.surface_loft, curves, list(curves), columns=[0, flag], rows=1)


def test_surface_ranges_in_specs_and_recipes(tmp_path: Path, grid: kata.Geometry) -> None:
    assert kata.spec("curve_sample")["parameters"]["t"]["range"] == "[0, 1]"
    assert registered("curve_set").spec["schemas"]["GuideCurve"]["tolerance_m"]["range"] == "> 0"
    assert kata.spec("surface_trace_guides")["parameters"]["detach_u"]["range"] == "(0, 1]"
    assert registered("surface_settle").spec["schemas"]["SettleContactSpec"]["reach"]["range"] == ">= 0"
    assert registered("subd_fit").spec["schemas"]["SubdStageSpec"]["tangent"]["range"] == "[0, 1]"
    settings = {"stages": [{"tangent": 0}, {"tangent": 1.1}]}
    with pytest.raises(ValueError, match=r"settings.stages\[1\].tangent.*subd_fit") as direct:
        surface.subd_fit(grid, settings=settings)
    with pytest.raises(kata.Refused) as applied:
        kata.Character(kata.Library(tmp_path)).apply(surface.subd_fit, "fit", settings=settings)
    assert str(direct.value) == str(applied.value)


def test_counts_must_be_integers_before_conversion(grid: kata.Geometry) -> None:
    _rejects("samples", surface.extract_strands, grid, samples=2.5)
    _rejects("seed", surface.scatter_points, grid, count=1, seed=0.5)
    with pytest.raises(ValueError, match=r"seed.*18446744073709551615"):
        surface.scatter_points(grid, count=1, seed=2**64)


@pytest.mark.parametrize(
    ("clearance", "expected"),
    [(-1, [-1, -0.5, 1, -1]), ([-1, 0, 2, -4], [-1, 0, 2, -3])],
)
def test_signed_clearance_reopens_without_cache(
    tmp_path: Path, clearance: int | list[int], expected: list[float]
) -> None:
    lib = kata.Library(tmp_path / "lib")
    floor = [[[x, y, 0] for x in range(2)] for y in range(2)]
    patch = [[[0.1, 0.1, -0.003], [0.2, 0.1, -0.0005]], [[0.1, 0.2, 0.001], [0.2, 0.2, -0.003]]]
    c = kata.Character(lib).apply(surface.subd_cage, "floor", rows=floor)
    c = c.apply(surface.subd_cage, "patch", rows=patch)
    c = c.apply(surface.clearance, "patch", geometry="patch", surface="floor", clearance_m=np.asarray(clearance) / 1000)
    kata.save(c, tmp_path / "signed.kata", cache="none")
    reopened = kata.open(tmp_path / "signed.kata", lib, cache=False)
    result = reopened["patch"]
    assert isinstance(result, kata.Geometry)
    np.testing.assert_allclose(result.point["position"][:, 2] * 1000, expected, atol=1e-6)


@pytest.mark.parametrize("key", ["tolerance_m", "normal_tolerance_deg"])
def test_only_inline_curves_accept_null_tolerances(grid: kata.Geometry, key: str) -> None:
    ridge = {"points": [[1, 2, 0], [3, 2, 0]], "start": [11, 12, 13]}
    curves = {"ridge": {**ridge, key: None}}
    default, _ = surface.subd_fit(grid, settings={"curves": {"ridge": ridge}})
    explicit, _ = surface.subd_fit(grid, settings={"curves": curves})
    np.testing.assert_array_equal(explicit.point["position"], default.point["position"])
    with pytest.raises(TypeError, match=key):
        surface.curve_set(curves)
