"""Surface construction, sampling and subdivision on CPU."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import kata
from kata.algorithms import surface

if TYPE_CHECKING:
    from pathlib import Path

AXIS = [0, 0.25, 0.5, 0.75, 1]


def _line(a: list[float], b: list[float]) -> dict[str, Any]:
    return {"order": ("a", "b"), "controls": {"a": a, "b": b}, "linear": True}


def _grid() -> kata.Geometry:
    rows = [[[x, y, 0] for x in range(3)] for y in range(3)]
    cage: kata.Geometry = surface.subd_cage(rows)
    return cage.replace(
        face={"region/left": [True, False, True, False]},
        corner={"uv": np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (4, 1))},
    )


def test_registration_and_revision(tmp_path: Path) -> None:
    catalog = kata.spec()
    queries = {"curve_fit", "curve_sample", "surface_basis", "surface_relief", "surface_section", "subd_measure"}
    steps = {
        "subd_cage",
        "subd_evaluate",
        "subd_fit",
        "subd_fair",
        "surface_loft",
        "surface_loft_grid",
        "surface_sweep",
    }
    assert queries <= set(catalog["queries"])
    assert steps <= set(catalog["steps"])
    assert queries.isdisjoint(catalog["steps"])
    c = kata.Character(kata.Library(tmp_path)).apply(
        surface.subd_cage, "base", id="make", rows=[[[x, y, 0] for x in range(2)] for y in range(2)]
    )
    c = c.apply(surface.subd_evaluate, "sheet", id="limit", cage="base", level=1)
    changed = c.revise("limit", level=2)
    assert changed.receipt.recomputed == ("limit",)
    assert isinstance(changed["sheet"], kata.Geometry)
    assert len(changed["sheet"].face["id"]) == 16


@pytest.mark.parametrize("closed", [False, True])
def test_curve_fit_and_sampling(*, closed: bool) -> None:
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    fit = surface.curve_fit(points, list("abcd"), closed=closed)
    curve = MappingProxyType(fit["curve"])
    rows = surface.curve_sample(curve, t=fit["t"])["samples"]
    np.testing.assert_allclose([row["point"] for row in rows], points, atol=fit["max_m"] + 1e-12)
    result = surface.curve_sample(curve, count=8)
    distances = np.linspace(0, result["length_m"], 8, endpoint=not closed)
    by_distance = surface.curve_sample(curve, s_m=distances.tolist())
    np.testing.assert_allclose(
        [row["point"] for row in result["samples"]], [row["point"] for row in by_distance["samples"]], atol=1e-9
    )
    with pytest.raises(ValueError, match="only one"):
        surface.curve_sample(curve, count=3, t=[0])


def test_grid_matches_sparse_weights_and_station_ids() -> None:
    poles = np.array([[[x, y, x * y] for x in range(3)] for y in range(2)])
    u, v = [0, 0.4, 1], [0, 1]
    grid = surface.surface_loft_grid(u, v, poles, columns=AXIS, rows=AXIS)
    basis = surface.surface_basis(u, v, [[x, y] for y in AXIS for x in AXIS])
    expected = [sum(w * poles.reshape(-1, 3)[i] for i, w in row) for row in basis]
    np.testing.assert_allclose(grid.point["position"], expected, atol=1e-7)
    coarse = surface.surface_loft_grid(u, v, poles, columns=AXIS[::2], rows=AXIS[::2])
    np.testing.assert_array_equal(grid.point["id"].reshape(5, 5)[::2, ::2].flatten(), coarse.point["id"])
    with pytest.raises(ValueError, match="turn"):
        surface.surface_loft_grid(4, v, np.zeros((2, 4, 3)), columns=AXIS, rows=AXIS)


def test_relief_and_region_section() -> None:
    features = {
        "tip": {"point": [0, 0, 1, 1], "mirror": True},
        "line": {"curve": _line([0, 0, 0], [1, 0, 0]), "sigma": 0.1},
    }
    weights = surface.surface_relief(features, [[0, 0], [1, 0], [1, 1]])
    assert weights["tip"][0] == 1
    assert weights["line"] == pytest.approx([1, 1, 0])
    plane = {"origin": [0, 0.5, 0], "normal": [0, 1, 0]}
    assert len(surface.surface_section(_grid(), plane)["segments"]) == 4
    cut = surface.surface_section(_grid(), plane | {"region": "left"})
    assert {seg["face"] for seg in cut["segments"]} == {0, 1}
    with pytest.raises(ValueError, match="no region"):
        surface.surface_section(_grid(), plane | {"region": "missing"})


def test_seam_skin_morph_region_landmark_and_jacobian() -> None:
    g = _grid()
    mark = {"face": int(g.face["id"][0]), "triangle": 1, "barycentric": [1, 0, 0]}
    cage = g.replace(
        point={
            "morph/lift": g.point["position"] * 0.125,
            "skin_joint": np.zeros((9, 1)),
            "skin_weight": np.ones((9, 1)),
        },
        whole={"joints": ["root"], "landmarks": {"tip": mark}},
    )
    view, info = surface.subd_evaluate(cage, level=1, derivatives=True)
    assert len(view.point["id"]) == 25
    assert len(np.unique(view.corner["uv"][view.corner["point"] == 4], axis=0)) == 4
    assert info["controls"] == cage.point["id"].tolist()
    assert "samples" not in info
    assert "columns" not in info
    assert info["parents"] == np.repeat(cage.face["id"], 4).tolist()
    np.testing.assert_array_equal(view.face["region/left"], np.repeat(g.face["region/left"], 4))
    np.testing.assert_allclose(view.point["skin_weight"].sum(axis=1), 1)
    assert view.whole["joints"] == ("root",)
    assert view.whole["landmarks"]["tip"]["face"] in view.face["id"]
    jac = info["jacobian"]
    matrix = np.zeros((len(jac["offsets"]) - 1, len(info["controls"])))
    assert matrix.shape == (len(view.point["id"]), len(cage.point["id"]))
    matrix[np.repeat(np.arange(len(matrix)), np.diff(jac["offsets"])), jac["indices"]] = jac["weights"]
    np.testing.assert_allclose(matrix.sum(axis=1), 1)
    for name in ("position", "morph/lift"):
        np.testing.assert_allclose(matrix @ cage.point[name], view.point[name], atol=1e-7)


def test_sharpness_and_fairing_use_original_controls() -> None:
    g = _grid()
    xyz = g.point["position"].copy()
    xyz[4, 2] = 0.5
    cage = g.replace(point={"position": xyz})
    sharp = cage.replace(edge={"point": [[1, 4], [4, 7]], "crease": [2, 2]})
    smooth, _ = surface.subd_evaluate(cage)
    creased, _ = surface.subd_evaluate(sharp)
    assert creased.point["position"][4, 2] > smooth.point["position"][4, 2]
    assert "crease" not in creased.edge
    settings = {"vertices": [int(cage.point["id"][4])], "fair": 1, "hinge": 1, "max_move_m": 0.1}
    fair, report = surface.subd_fair(cage, settings=settings)
    assert 0 < report["max_move_m"] <= 0.100001
    assert fair.point["position"][4, 2] < xyz[4, 2]
    np.testing.assert_array_equal(fair.corner["uv"], cage.corner["uv"])
    np.testing.assert_array_equal(fair.point["position"][:4], xyz[:4])


def test_fit_constraints_and_measurement() -> None:
    cage = _grid()
    target = cage.replace(point={"position": cage.point["position"] + [0, 0, 0.001]})
    settings = {"backend": "cpu", "fixed": [int(cage.point["id"][4])], "stages": [{"level": 1, "iterations": 3}]}
    fitted, report = surface.subd_fit(cage, target, settings=settings)
    assert report["constraints"]["satisfied"]
    assert fitted.point["position"][4, 2] == 0
    assert fitted.point["position"][0, 2] > 0
    assert "subd_level" not in fitted.whole
    measured = surface.subd_measure(fitted, target, settings=settings, level=1)
    assert measured["regions"]["left"] == report["after"]["regions"]["left"]
    assert surface.subd_measure(fitted, target)["level"] == 2


def test_loft_guides_fairness_and_sweep() -> None:
    curves = {str(y): _line([0, y, 0], [1, y, 0]) for y in AXIS}
    curves["mid"] = _line([0.5, 0, 0], [0.5, 1, 0])
    loft, report = surface.surface_loft(
        curves,
        {str(y): y for y in AXIS},
        columns=AXIS,
        rows=AXIS,
        guides={"mid": 0.5},
        space="limit",
        fairness={"strength": 1, "max_error_m": 0.1, "keep": ["bottom"]},
    )
    assert report["fairness"]["locked_controls"] > 0
    assert report["limit"]["within_budget"]
    assert len(loft.face["id"]) == 16
    sweep = {"rail": _line([0, 0, 0], [0, 0, 1]), "profile": _line([-1, 0, 0], [1, 0, 0])}
    sheet, info = surface.surface_sweep(
        sweep, "rail", "profile", columns=AXIS, rows=AXIS, across=[1, 0, 0], law=[[0, 1, 1, 0], [1, 2, 1, 90]]
    )
    np.testing.assert_allclose(sheet.point["position"][-1], [0, 2, 1], atol=1e-6)
    assert info["shape"] == [5, 5]
    ring = surface.subd_cage([[[1, 0, z], [0, 1, z], [-1, 0, z], [0, -1, z]] for z in range(2)], closed=True)
    assert len(ring.face["size"]) == 4


def test_frozen_constraints_use_station_ids() -> None:
    cage = surface.surface_loft_grid(
        [0, 1], [0, 1], [[[x, y, 0] for x in range(2)] for y in range(2)], columns=AXIS, rows=AXIS
    )
    ids = cage.point["id"]
    assert int(ids.max()) > 2**53
    target = cage.replace(point={"position": cage.point["position"] + [0, 0, 0.001]})
    slide = MappingProxyType({"vertices": (int(ids[6]),), "normal": (0, 0, 1)})
    curve = MappingProxyType({"vertices": ids[10:15], "points": ((0, 0.5, 0), (1, 0.5, 0))})
    settings = MappingProxyType(
        {"backend": "cpu", "fixed": ids[:1], "slides": (slide,), "curves": MappingProxyType({"rail": curve})}
    )
    fitted, report = surface.subd_fit(cage, target, settings=settings)
    np.testing.assert_array_equal(fitted.point["position"][[0, 6], 2], [0, 0])
    assert report["constraints"]["satisfied"]
    audit = surface.subd_measure(fitted, target, settings=settings, level=report["level"])
    assert audit["curves"]["rail"] == report["after"]["curves"]["rail"]
    assert slide["vertices"] == (int(ids[6]),)
    np.testing.assert_array_equal(curve["vertices"], ids[10:15])
    options = MappingProxyType(
        {"vertices": ids, "keep": (tuple(ids[10:15]),), "fair": 0.2, "hinge": 1, "max_move_m": 0.01}
    )
    fair, notes = surface.subd_fair(fitted, settings=options)
    assert notes["structure_drift_m"] == 0
    np.testing.assert_array_equal(fair.point["position"][10:15], fitted.point["position"][10:15])
    with pytest.raises(ValueError, match="unknown cage point ID"):
        surface.subd_fit(cage, target, settings={"fixed": [-1]})
    with pytest.raises(ValueError, match="unknown cage point ID"):
        surface.subd_measure(cage, target, settings={"slides": [{"vertices": [-1]}]})
    with pytest.raises(ValueError, match="unknown cage point ID"):
        surface.subd_fair(cage, settings={**options, "keep": [[int(ids[0]), -1]]})


def test_target_region_selects_second_sheet() -> None:
    base = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    cage = kata.Geometry.polygons(base, [[0, 1, 2, 3]], sizes=4).replace(face={"region/base": [True]})
    target = kata.Geometry.polygons(
        base + [[x, y, 0.001] for x, y, _ in base], [[0, 1, 2, 3], [4, 5, 6, 7]], sizes=4
    ).replace(face={"region/outer": [False, True]})
    settings = {"backend": "cpu", "regions": {"base": {"target": "outer"}}}
    before = surface.subd_measure(cage, target, settings=settings)
    assert before["regions"]["base"]["max_m"] == pytest.approx(0.001)
    fitted, report = surface.subd_fit(cage, target, settings=settings)
    np.testing.assert_allclose(fitted.point["position"][:, 2], 0.001, atol=1e-7)
    assert report["after"]["regions"]["base"]["max_m"] < 1e-7


def test_tangents_and_finite_inputs() -> None:
    points = [[0, 0, 0], [1, 0, 0]]
    tangents = [[1, 1, 0], [1, -1, 0]]
    fit = surface.curve_fit(points, ["a", "b"], tangents=tangents)
    samples = surface.curve_sample(fit["curve"], t=[0, 1])["samples"]
    np.testing.assert_allclose([row["d1"] for row in samples], tangents)
    for invalid in (np.nan, np.inf):
        with pytest.raises(ValueError, match="tangents"):
            surface.curve_fit(points, ["a", "b"], tangents=np.array([[invalid, 0, 0], [1, 0, 0]]))


def test_support_periodicity_and_section_rays() -> None:
    rows = surface.surface_basis(
        [0, 1], [0, 1], [[0.5, 0.5], [0.75, 0.5], [1, 0.5]], support=[0.5, 1, 0, 0.25, 0.75, 1]
    )
    assert [sum(w for _, w in row) for row in rows] == pytest.approx([1, 0.5, 0])
    first, last = surface.surface_basis(4, [0, 1], [[0, 0.5], [1, 0.5]])
    assert dict(first) == pytest.approx(dict(last))
    assert sum(dict(first).values()) == pytest.approx(1)
    plane = {"origin": [0.25, 0.5, 1], "normal": [0, 1, 0], "rays": [[0, 0, -1], [0, 0, 1]]}
    assert surface.surface_section(_grid(), plane)["radii"] == [[1], []]
