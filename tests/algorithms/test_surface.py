"""Surface construction, sampling and subdivision on CPU."""

from __future__ import annotations

import itertools
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import garment, mesh, rig, surface, texture
from kata.core import packing
from kata.core.algorithm import registered

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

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
    queries = {
        "curve_fit",
        "curve_sample",
        "surface_basis",
        "surface_relief",
        "surface_section",
        "subd_measure",
    }
    steps = {
        "subd_cage",
        "sheet_build",
        "subd_evaluate",
        "subd_fit",
        "subd_fair",
        "surface_loft",
        "surface_loft_grid",
        "surface_sweep",
        "surface_panels",
        "surface_offset",
        "surface_shell",
        "clearance",
        "surface_settle",
    }
    assert {kata.spec(name)["kind"] for name in queries} == {"query"}
    assert {kata.spec(name)["kind"] for name in steps} == {"step"}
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
            "skin_joint": np.zeros((9, 1), dtype=np.uint16),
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


def test_a_landmark_on_a_point_stays_on_it_however_far_smoothing_moves_it() -> None:
    rows = [[[x, y, (x - 2) ** 2 + (y % 2)] for x in range(5)] for y in range(5)]
    cage = surface.subd_cage(rows)
    corners = packing.triangles(cage)
    marks: dict[str, Any] = {}
    for row in range(len(cage.point["id"])):
        face, corner = np.argwhere(corners == row)[0]
        marks[str(row)] = {"face": int(face), "barycentric": np.eye(3)[corner].tolist()}
    packing.polygon_anchors(cage, marks.values())
    for level in (1, 3):
        view, _ = surface.subd_evaluate(cage.replace(whole={"landmarks": marks}), level=level)
        ids = view.point["id"][packing.triangles(view)]
        moved = view.whole["landmarks"]
        for name, anchor in zip(moved, packing.anchor_rows(view, moved.values()), strict=True):
            assert max(anchor["barycentric"]) == 1
            assert ids[anchor["face"], np.argmax(anchor["barycentric"])] == cage.point["id"][int(name)]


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
    assert 0 < report["max_moved_m"] <= 0.100001
    assert fair.point["position"][4, 2] < xyz[4, 2]
    np.testing.assert_array_equal(fair.corner["uv"], cage.corner["uv"])
    np.testing.assert_array_equal(fair.point["position"][:4], xyz[:4])


def test_subd_evaluate_report_is_small_and_faces_follow_the_cage() -> None:
    corners, sizes = [0, 1, 2, 3, 1, 4, 2], [4, 3]
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]]
    cage = kata.Geometry.polygons(points, corners, sizes).replace(face={"region/tri": [False, True]})
    for level in (1, 2, 3):
        view, info = surface.subd_evaluate(cage, level=level)
        assert info == {"warnings": [], "level": level, "omitted_attributes": []}
        born = np.repeat(cage.face["region/tri"], cage.face["size"] * 4 ** (level - 1))
        np.testing.assert_array_equal(view.face["region/tri"], born)


def _spiked() -> tuple[kata.Geometry, list[int]]:
    """A 7x7 sheet of small bumps with one tall spike, and the IDs of the points inside its border."""
    rows = [[[x, y, 0.004 * (-1) ** (x + y)] for x in range(7)] for y in range(7)]
    rows[3][3][2] = 0.4
    cage = surface.subd_cage(rows)
    inside = np.array([y * 7 + x for y in range(1, 6) for x in range(1, 6)])
    return cage, cage.point["id"][inside].tolist()


def test_fair_holds_each_vertex_at_the_limit_and_lets_the_others_go() -> None:
    cage, inside = _spiked()
    settings = {"vertices": inside, "fair": 0.2, "hinge": 0.0}
    free, _ = surface.subd_fair(cage, settings={**settings, "max_move_m": 10.0})
    held, report = surface.subd_fair(cage, settings={**settings, "max_move_m": 0.02})
    whole = np.linalg.norm(free.point["position"] - cage.point["position"], axis=1)
    step = np.linalg.norm(held.point["position"] - cage.point["position"], axis=1)
    assert 0 < report["clamped_points"] < len(inside)
    assert report["step_fraction"] == 1
    assert report["warnings"] == []
    assert step.max() == pytest.approx(0.02, rel=0.02)
    # Shortening the whole step to the limit would leave the small bumps with this little.
    shortened = whole * 0.02 / whole.max()
    small = (whole > 0.002) & (whole < 0.01)
    assert small.any()
    assert np.median(step[small] / shortened[small]) > 3


@pytest.mark.parametrize("fair", [0.5, 5.0, 50.0])
@pytest.mark.parametrize("limit", [0.1, 0.02, 0.005])
def test_fair_never_roughens_a_surface_most_of_which_is_over_the_limit(fair: float, limit: float) -> None:
    y, x = np.mgrid[0:15, 0:15].astype(float)
    bump = 1.5 * np.exp(-((x - 7) ** 2 + (y - 7) ** 2) / 8)
    cage = surface.subd_cage(np.stack([x, y, bump], axis=-1).tolist())
    inside = [int(cage.point["id"][row * 15 + column]) for row in range(1, 14) for column in range(1, 14)]
    settings = {"vertices": inside, "fair": fair, "hinge": 0.2, "max_move_m": limit}
    whole = surface.subd_fair(cage, settings={**settings, "max_move_m": 100.0})[1]
    energy = whole["strip_energy_m2"]
    fraction = limit / whole["max_moved_m"]
    # Less energy than the whole step shortened to the limit, which a quadratic gives in closed form at best.
    shortened = energy[0] + (energy[1] - energy[0]) * fraction
    last, steepest = energy[0], whole["before"]["off_feature_max_deg"]
    for turn in range(4):
        cage, report = surface.subd_fair(cage, settings=settings)
        now = report["strip_energy_m2"][1]
        assert now < last
        assert turn > 0 or now < shortened
        assert report["after"]["off_feature_max_deg"] <= steepest * 1.01
        last = now


def test_fair_says_when_it_took_a_shorter_step() -> None:
    cage, inside = _spiked()
    crowded = cage.point["position"].copy()
    crowded[24] = crowded[25] - [0.02, 0, 0]
    cage = cage.replace(point={"position": crowded})
    settings = {"vertices": inside, "fair": 1e4, "hinge": 0.0, "max_move_m": 10.0}
    _, report = surface.subd_fair(cage, settings=settings)
    assert report["step_fraction"] < 1
    assert report["warnings"][0].startswith(f"moved only {report['step_fraction']} of the smoothing step")


def test_fit_constraints_and_measurement() -> None:
    cage = _grid()
    target = cage.replace(point={"position": cage.point["position"] + [0, 0, 0.001]})
    settings = {"backend": "cpu", "fixed": [int(cage.point["id"][4])], "stages": [{"level": 1, "iterations": 3}]}
    fitted, report = surface.subd_fit(cage, target, settings=settings)
    assert report["constraints"]["satisfied"]
    assert fitted.point["position"][4, 2] == 0
    assert fitted.point["position"][0, 2] > 0
    assert "subd_level" not in fitted.whole
    assert report["crossings"] == []
    measured = surface.subd_measure(fitted, target, settings=settings, level=1)
    assert measured["regions"]["left"] == report["regions"]["left"]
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
    curve = MappingProxyType({"start": ids[10:15], "points": ((0, 0.5, 0), (1, 0.5, 0))})
    settings = MappingProxyType(
        {"backend": "cpu", "fixed": ids[:1], "slides": (slide,), "curves": MappingProxyType({"rail": curve})}
    )
    fitted, report = surface.subd_fit(cage, target, settings=settings)
    np.testing.assert_array_equal(fitted.point["position"][[0, 6], 2], [0, 0])
    assert report["constraints"]["satisfied"]
    audit = surface.subd_measure(fitted, target, start=cage, settings=settings, level=report["level"])
    assert audit["curves"]["rail"] == report["curves"]["rail"]
    assert slide["vertices"] == (int(ids[6]),)
    np.testing.assert_array_equal(curve["start"], ids[10:15])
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
    assert report["regions"]["base"]["max_m"] < 1e-7


def test_tangents_and_finite_inputs() -> None:
    points = [[0, 0, 0], [1, 0, 0]]
    # Directions, whatever their length: the curve runs through at the pace of its own.
    for scale in (1e-3, 1, 50):
        tangents = np.array([[1, 1, 0], [1, -1, 0]]) * scale
        for names in (["a", "b"], "a"):
            fit = surface.curve_fit(points, names, tangents=tangents)
            samples = surface.curve_sample(fit["curve"], t=[0, 1])["samples"]
            np.testing.assert_allclose([row["tangent"] for row in samples], tangents / scale / np.sqrt(2), atol=1e-6)
            assert max(row["point"][1] for row in surface.curve_sample(fit["curve"], count=9)["samples"]) < 0.3
    small, large = (
        surface.curve_sample(surface.curve_fit(np.array(points) * k, "a", tangents=tangents)["curve"], count=9)
        for k in (1, 40)
    )
    np.testing.assert_allclose(
        [np.array(row["point"]) * 40 for row in small["samples"]], [row["point"] for row in large["samples"]], atol=1e-4
    )
    with pytest.raises(ValueError, match="a tangent needs a direction"):
        surface.curve_fit(points, "a", tangents=[[0, 0, 0], [1, 0, 0]])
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


def _closed_box(half: float = 0.5) -> kata.Geometry:
    h = half
    verts = [
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ]
    tris = [
        [0, 3, 2],
        [0, 2, 1],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ]
    return kata.Geometry.polygons(verts, tris)


def _skeleton(names: list[str]) -> kata.Skeleton:
    n = len(names)
    return kata.Skeleton(
        tuple(names),
        {
            "parent": np.array([-1, *range(n - 1)], dtype=np.int32),
            "translation": np.zeros((n, 3), dtype=np.float32),
            "rotation": np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
            "scale": np.ones((n, 3), dtype=np.float32),
            "inherit_scale": np.ones(n, dtype=bool),
            "follow": np.full(n, -1, dtype=np.int32),
            "inverse_bind": np.broadcast_to(np.eye(4, dtype=np.float32), (n, 4, 4)).copy(),
        },
    )


def test_surface_panels_seams_thickness_flow_and_ids() -> None:
    front = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]
    side = [[[1.02, 0.0, 0.0], [2.0, 0.0, 0.0]], [[1.02, 1.0, 0.0], [2.0, 1.0, 0.0]]]
    seams = (({"panel": "front", "edge": "right"}, {"panel": "side", "edge": "left"}),)
    panels = MappingProxyType({"front": {"rows": front}, "side": {"rows": side}})

    cloth, report = surface.surface_panels(panels, seams=seams, thickness=0.01, flow_attribute="_HAIR_FLOW")
    repeat, _ = surface.surface_panels(panels, seams=seams, thickness=0.01, flow_attribute="_HAIR_FLOW")

    assert set(report["charts"]) == {"front", "side"}
    np.testing.assert_array_equal(cloth.point["id"], repeat.point["id"])
    np.testing.assert_array_equal(cloth.face["id"], repeat.face["id"])
    assert len(np.unique(cloth.point["id"])) == len(cloth.point["id"])
    assert len(np.unique(cloth.face["id"])) == len(cloth.face["id"])
    for private in ("_ANCHOR", "_OFFSET", "_DROPPED_WEIGHT"):
        assert private not in cloth.point

    for region in ("region/front", "region/side", "region/lining", "region/rim"):
        assert region in cloth.face
        assert cloth.face[region].dtype == np.bool_
        assert int(cloth.face[region].sum()) > 0
    total = sum(int(cloth.face[f"region/{name}"].sum()) for name in ("front", "side", "lining", "rim"))
    assert total == len(cloth.face["id"])

    # Sewn edge positions averaged to x=1.01 while UV charts stay split.
    front_right = report["charts"]["front"]["start"] + 1
    side_left = report["charts"]["side"]["start"]
    np.testing.assert_allclose(cloth.point["position"][front_right, 0], 1.01, atol=1e-6)
    np.testing.assert_allclose(cloth.point["position"][side_left, 0], 1.01, atol=1e-6)
    assert cloth.point["_HAIR_FLOW"].shape == (len(cloth.point["id"]), 2)


def test_surface_panels_body_skin_remap_and_blend() -> None:
    body = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2], [0, 2, 3]],
    ).replace(
        point={
            "skin_joint": np.array([[0], [0], [1], [1]], dtype=np.uint16),
            "skin_weight": np.ones((4, 1), dtype=np.float32),
        },
        face={"region/torso": [True, True]},
        whole={"joints": ["spine", "chest"]},
    )
    skeleton = _skeleton(["pelvis", "chest", "spine", "head"])
    rows = [[[0.1, 0.1, 0.01], [0.9, 0.1, 0.01]], [[0.1, 0.9, 0.01], [0.9, 0.9, 0.01]]]
    blend = MappingProxyType({"target": "head", "amount": 0.5})

    cloth, _ = surface.surface_panels(
        {"front": {"rows": rows}}, body=body, region="torso", blend=blend, skeleton=skeleton
    )
    assert cloth.whole["joints"] == skeleton.names
    assert "_DROPPED_WEIGHT" not in cloth.point
    np.testing.assert_allclose(cloth.point["skin_weight"].sum(axis=1), 1.0, atol=1e-6)
    # Vertex 0 is near body vertex 0 ("spine" -> index 2) blended 50/50 with "head" (index 3).
    v0 = dict(zip(cloth.point["skin_joint"][0].tolist(), cloth.point["skin_weight"][0].tolist(), strict=True))
    assert v0[3] == pytest.approx(0.5, abs=1e-5)
    assert v0[2] > 0.3

    # Without skeleton, body's joint palette is preserved directly.
    no_skel, _ = surface.surface_panels({"front": {"rows": rows}}, body=body)
    assert no_skel.whole["joints"] == ("spine", "chest")

    # Band panel projects onto body region.
    band, _ = surface.surface_panels(
        {"strap": {"band": {"points": [[0.2, 0.2, 0.0], [0.8, 0.8, 0.0]], "width": 0.1, "offset": 0.02}}},
        body=body,
        region="torso",
    )
    np.testing.assert_allclose(band.point["position"][:, 2], 0.02, atol=1e-5)

    bad_skel = _skeleton(["pelvis", "head"])
    with pytest.raises(ValueError, match=r"\['spine', 'chest'\] that are not in the skeleton"):
        surface.surface_panels({"front": {"rows": rows}}, body=body, skeleton=bad_skel)


def test_surface_offset_scale_landmarks_and_diagnostics() -> None:
    base = _grid()
    mark = {"face": int(base.face["id"][0]), "triangle": 0, "barycentric": [0.5, 0.25, 0.25]}
    scale = np.linspace(1.0, 2.0, len(base.point["id"]), dtype=np.float32)
    cage = base.replace(point={"gain": scale}, whole={"landmarks": {"pin": mark}})

    moved, report = surface.surface_offset(cage, distance_m=0.05, scale="gain")
    np.testing.assert_array_equal(moved.point["id"], cage.point["id"])
    np.testing.assert_array_equal(moved.face["id"], cage.face["id"])
    np.testing.assert_array_equal(moved.face["region/left"], cage.face["region/left"])
    np.testing.assert_array_equal(moved.corner["uv"], cage.corner["uv"])
    assert moved.whole["landmarks"]["pin"] == cage.whole["landmarks"]["pin"]
    np.testing.assert_allclose(moved.point["position"][:, 2], 0.05 * scale, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(moved.corner["normal"], axis=1), 1.0, atol=1e-6)

    assert report["flipped"] == []
    assert report["collapsed"] == []
    assert report["crossings"]["count"] == 0
    for key in ("front_to_offset", "offset_to_front"):
        worst = report[key]["worst"]
        assert "vertex" not in worst
        assert worst["point_id"] in set(cage.point["id"].tolist())
        assert set(worst["opposite"]) == {"face_id", "triangle", "barycentric"}
        assert worst["opposite"]["face_id"] in set(cage.face["id"].tolist())

    # Flip a curved ring by offsetting past its radius of curvature.
    ring = surface.subd_cage(
        [[[0.1, 0.0, z], [0.0, 0.1, z], [-0.1, 0.0, z], [0.0, -0.1, z]] for z in (0.0, 0.2)], closed=True
    )
    _, flipped_report = surface.surface_offset(ring, distance_m=-0.2)
    assert len(flipped_report["flipped"]) > 0
    assert all(entry["face_id"] in set(ring.face["id"].tolist()) for entry in flipped_report["flipped"])
    assert all(entry["triangle"] in {0, 1} for entry in flipped_report["flipped"])


def test_surface_shell_rim_regions_ids_and_limit() -> None:
    cage = _grid()
    shell, report = surface.surface_shell(cage, thickness_m=0.05)

    assert int(shell.face["region/front"].sum()) == 4
    assert int(shell.face["region/lining"].sum()) == 4
    assert int(shell.face["region/rim"].sum()) == 8
    assert len(shell.face["id"]) == 16
    assert len(np.unique(shell.point["id"])) == 18
    assert len(np.unique(shell.face["id"])) == 16
    np.testing.assert_array_equal(shell.point["id"][:9], cage.point["id"])
    np.testing.assert_array_equal(shell.face["id"][:4], cage.face["id"])
    assert report["omitted_attributes"] == []
    assert report["limit"]["level"] == 1
    # Closed rim pulls boundary limit vertices inward, halving edge separation while the interior stays thicker.
    assert report["limit"]["front"]["min_mm"] == pytest.approx(25.0, rel=0.05)
    assert report["limit"]["front"]["median_mm"] > report["limit"]["front"]["min_mm"]

    # Open shell (no rim quads) preserves full 50mm limit separation across the flat sheet.
    open_shell, open_report = surface.surface_shell(cage, thickness_m=0.05, rim=[])
    assert int(open_shell.face["region/rim"].sum()) == 0
    assert open_report["limit"]["front"]["min_mm"] == pytest.approx(50.0, abs=1e-3)

    # Partial rim closure accepts undirected boundary edge pairs (reversed order).
    ids = cage.point["id"]
    rim = [(int(ids[1]), int(ids[0])), (int(ids[2]), int(ids[1]))]
    partial, _ = surface.surface_shell(cage, thickness_m=0.05, rim=rim)
    assert int(partial.face["region/rim"].sum()) == 2
    assert len(partial.face["id"]) == 10

    # Reject interior / unknown boundary edges.
    with pytest.raises(ValueError, match="missing boundary edge"):
        surface.surface_shell(cage, thickness_m=0.05, rim=[(int(ids[4]), int(ids[1]))])

    # Reject non-positive thickness or non-positive scale.
    with pytest.raises(ValueError, match=r"thickness_m.*finite real number > 0"):
        surface.surface_shell(cage, thickness_m=0.0)
    zero_scale = cage.replace(point={"t": np.zeros(9, dtype=np.float32)})
    with pytest.raises(ValueError, match="positive"):
        surface.surface_shell(zero_scale, thickness_m=0.05, scale="t")

    # Both names for the same region are already occupied.
    taken = cage.replace(face={"region/front": [True] * 4, "region/shell.front": [False] * 4})
    with pytest.raises(ValueError, match="free region"):
        surface.surface_shell(taken, thickness_m=0.01)


def test_clearance_untouched_ids_region_and_morph_transport() -> None:
    target = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
        [[0, 1, 2], [0, 2, 3]],
    ).replace(face={"region/lower": [True, False]})
    # Two triangles: first at z=0.015625 (too close), second at z=0.25 (already clear).
    pts = np.array(
        [
            [0.2, 0.2, 0.015625],
            [0.8, 0.2, 0.015625],
            [0.2, 0.8, 0.015625],
            [0.2, 0.2, 0.25],
            [0.8, 0.2, 0.25],
            [0.2, 0.8, 0.25],
        ],
        dtype=np.float32,
    )
    geom = kata.Geometry.polygons(pts, [[0, 1, 2], [3, 4, 5]], point_ids=[10, 20, 30, 40, 50, 60]).replace(
        corner={"normal": np.tile([0.0, 0.0, 1.0], (6, 1)).astype(np.float32)},
        point={"morph/lift": np.tile([0.0, 0.0, 0.1], (6, 1)).astype(np.float32)},
    )

    cleared, report = surface.clearance(geom, target, clearance_m=0.0625)
    assert report["moved"] == 3
    assert report["max_m"] == pytest.approx(0.046875, abs=1e-6)
    assert report["worst"]["point_id"] in {10, 20, 30}
    np.testing.assert_allclose(cleared.point["position"][:3, 2], 0.0625, atol=1e-6)
    # Already-clear vertices must stay bit-for-bit identical.
    np.testing.assert_array_equal(
        cleared.point["position"][3:].view(np.uint32), geom.point["position"][3:].view(np.uint32)
    )
    np.testing.assert_allclose(cleared.point["morph/lift"], geom.point["morph/lift"], atol=1e-6)

    # Second pass moves nothing.
    noop, noop_report = surface.clearance(cleared, target, clearance_m=0.0625)
    assert noop_report == {"warnings": [], "moved": 0, "max_m": 0.0, "worst": None}
    np.testing.assert_array_equal(noop.point["position"], cleared.point["position"])

    # Per-point clearance + ids subset moves only the requested point and transports normals.
    per_point = np.array([0.125, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625], dtype=np.float32)
    subset, sub_report = surface.clearance(geom, target, clearance_m=per_point, region="lower", ids=[10])
    assert sub_report["moved"] == 1
    assert sub_report["worst"]["point_id"] == 10
    assert subset.point["position"][0, 2] == pytest.approx(0.125, abs=1e-6)
    np.testing.assert_array_equal(
        subset.point["position"][1:].view(np.uint32), geom.point["position"][1:].view(np.uint32)
    )
    # Tilting vertex 0 rotates the transported corner normal away from pure +Z.
    assert abs(float(subset.corner["normal"][0, 0])) > 1e-3

    with pytest.raises(ValueError, match="unknown point ID"):
        surface.clearance(geom, target, clearance_m=0.0625, ids=[999])


def test_surface_settle_reports_what_garment_measure_finds(tmp_path: Path) -> None:
    body = _closed_box(half=0.5)
    # Sheet sitting inside the +Z face of the box (z=0.4375 < 0.5).
    cloth = kata.Geometry.polygons(
        [[-0.2, -0.2, 0.4375], [0.2, -0.2, 0.4375], [0.2, 0.2, 0.4375], [-0.2, 0.2, 0.4375]],
        [[0, 1, 2], [0, 2, 3]],
        point_ids=[101, 102, 103, 104],
        face_ids=[201, 202],
    )
    contacts = (MappingProxyType({"part": "body", "side": "closed", "clearance": 0.0625}),)

    before_query = garment.garment_measure(cloth, contacts=contacts, body=body)
    assert before_query["unresolved"] is True
    assert before_query["contacts"][0]["below"] > 0
    worst = before_query["contacts"][0]["worst"]
    assert worst["point_id"] in {101, 102, 103, 104}
    assert worst["other_face_id"] in set(body.face["id"].tolist())
    assert "vertex" not in worst

    settled, report = surface.surface_settle(cloth, contacts=contacts, iterations=8, body=body)
    assert report["before"].items() <= before_query.items()
    after_query = garment.garment_measure(settled, contacts=contacts, rest=cloth, body=body)
    assert report["after"].items() <= after_query.items()
    assert report["after"]["unresolved"] is False
    assert report["warnings"] == []
    assert report["max_move_m"] == pytest.approx(0.125, abs=1e-4)
    np.testing.assert_allclose(settled.point["position"][:, 2], 0.5625, atol=1e-4)
    assert "normal" in settled.corner

    # Zero iterations leaves unresolved=True and emits a warning without touching normals.
    stuck, stuck_report = surface.surface_settle(cloth, contacts=contacts, iterations=0, body=body)
    assert stuck_report["max_move_m"] == 0.0
    assert stuck_report["after"]["unresolved"] is True
    assert stuck_report["warnings"] == ["inspect after for residual crossings, gaps or unknown samples"]
    assert "normal" not in stuck.corner

    # Mapping mobility pins selected stable point_ids while leaving unspecified points free (1.0).
    pinned, _ = surface.surface_settle(
        cloth, contacts=contacts, iterations=4, mobility=MappingProxyType({101: 0.0}), stretch=0.0, body=body
    )
    np.testing.assert_array_equal(pinned.point["position"][0], cloth.point["position"][0])
    assert pinned.point["position"][1, 2] > 0.55

    # Array mobility also works.
    array_mob, _ = surface.surface_settle(
        cloth, contacts=contacts, iterations=4, mobility=[0.0, 1.0, 1.0, 1.0], stretch=0.0, body=body
    )
    np.testing.assert_array_equal(array_mob.point["position"][0], cloth.point["position"][0])

    with pytest.raises(ValueError, match="unknown point ID"):
        surface.surface_settle(cloth, contacts=contacts, iterations=1, mobility={999: 0.0}, body=body)
    with pytest.raises(ValueError, match="missing collider"):
        surface.surface_settle(cloth, contacts=contacts, iterations=1)

    # Works through Character recipe and revision.
    c = kata.Character(kata.Library(tmp_path))
    box_rows = [[[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5]], [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]]
    cloth_rows = [[[0.0, 0.0, 0.4375], [0.2, 0.0, 0.4375]], [[0.0, 0.2, 0.4375], [0.2, 0.2, 0.4375]]]
    c = c.apply(surface.subd_cage, "body", id="box", rows=box_rows)
    c = c.apply(surface.surface_panels, "cloth", id="make", panels={"p": {"rows": cloth_rows}})
    c = c.apply(
        surface.surface_settle,
        "cloth",
        id="fit",
        contacts=[{"part": "body", "side": "normal", "clearance": 0.03125}],
        iterations=6,
        body="body",
    )
    revised = c.revise("fit", contacts=[{"part": "body", "side": "normal", "clearance": 0.0625}])
    assert revised.receipt.recomputed == ("fit",)
    assert isinstance(revised["cloth"], kata.Geometry)
    assert revised["cloth"].point["position"][:, 2].min() > 0.55


def _closed_ellipse(rx: float, ry: float, z: float, count: int = 12) -> dict[str, Any]:
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    order = [f"p{i}" for i in range(count)]
    controls = {
        name: [float(rx * np.sin(theta)), float(ry * np.cos(theta)), float(z)]
        for name, theta in zip(order, angles, strict=True)
    }
    return {"order": order, "controls": controls, "closed": True}


def _periodic_network(
    guide_specs: list[tuple[str, float, list[float]]],
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    sections_curves = {
        "bottom": _closed_ellipse(0.08, 0.10, 0.0),
        "mid": _closed_ellipse(0.10, 0.12, 0.10),
        "top": _closed_ellipse(0.06, 0.08, 0.20),
    }
    sections = {"bottom": 0.0, "mid": 0.5, "top": 1.0}
    curves: dict[str, Any] = dict(sections_curves)
    guides: dict[str, float] = {}
    for name, u, bulge in guide_specs:
        b = np.asarray(bulge, dtype=np.float64)
        p0 = np.asarray(surface.curve_sample(sections_curves["bottom"], t=[u])["samples"][0]["point"])
        p1 = np.asarray(surface.curve_sample(sections_curves["mid"], t=[u])["samples"][0]["point"])
        p2 = np.asarray(surface.curve_sample(sections_curves["top"], t=[u])["samples"][0]["point"])
        pts = [p0, 0.5 * (p0 + p1) + b, p1, 0.5 * (p1 + p2) + 0.6 * b, p2]
        order = [f"g{i}" for i in range(len(pts))]
        curves[name] = {
            "order": order,
            "controls": {k: pt.tolist() for k, pt in zip(order, pts, strict=True)},
            "closed": False,
        }
        guides[name] = u
    return curves, sections, guides


@pytest.mark.parametrize(
    "guide_specs",
    [
        [("front", 0.0, [0.0, 0.015, 0.0])],
        [("back", 0.5, [0.0, -0.015, 0.0]), ("front", 0.0, [0.0, 0.02, 0.0])],
        [
            ("right", 2.0 / 3.0, [-0.012, -0.005, 0.0]),
            ("front", 0.0, [0.0, 0.02, 0.0]),
            ("left", 1.0 / 3.0, [0.012, -0.005, 0.0]),
        ],
        [
            ("right", 0.75, [-0.015, 0.0, 0.0]),
            ("front", 0.0, [0.0, 0.025, 0.0]),
            ("back", 0.5, [0.0, -0.018, 0.0]),
            ("left", 0.25, [0.015, 0.0, 0.0]),
        ],
        [
            ("diag_br", 0.625, [-0.010, -0.011, 0.0]),
            ("diag_fl", 0.125, [0.012, 0.014, 0.0]),
            ("diag_fr", 0.875, [-0.012, 0.014, 0.0]),
            ("diag_bl", 0.375, [0.010, -0.011, 0.0]),
        ],
        [
            ("off_a", 0.2, [0.011, 0.008, 0.0]),
            ("off_b", 0.7, [-0.009, -0.012, 0.0]),
        ],
    ],
)
@pytest.mark.parametrize("space", ["cage", "limit"])
def test_periodic_loft_guides_interpolation_and_seam_continuity(
    guide_specs: list[tuple[str, float, list[float]]],
    space: Literal["cage", "limit"],
) -> None:
    curves, sections, guides = _periodic_network(guide_specs)
    cols = [i / 24 for i in range(24)]
    rows = [i / 8 for i in range(9)]

    cage, report = surface.surface_loft(curves, sections, columns=cols, rows=rows, guides=guides, space=space)
    assert report["periodic"] == [True, False]
    assert report["intersection_max_mm"] < 1e-5
    assert report["cage_crossings"]["count"] == 0

    if space == "cage":
        grid = cage.point["position"].reshape(len(rows), len(cols), 3)
        # Verify exact interpolation of all closed sections at their v stations.
        for sec_name, v in sections.items():
            row_idx = round(v * 8)
            expected = [row["point"] for row in surface.curve_sample(curves[sec_name], t=cols)["samples"]]
            np.testing.assert_allclose(grid[row_idx], expected, atol=1e-6)
        # Verify exact interpolation of every guide sitting on a sampled column.
        for g_name, u in guides.items():
            col_matches = [idx for idx, c in enumerate(cols) if abs(c - u) < 1e-12]
            if col_matches:
                expected = [row["point"] for row in surface.curve_sample(curves[g_name], t=rows)["samples"]]
                np.testing.assert_allclose(grid[:, col_matches[0]], expected, atol=1e-6)
    else:
        assert report["inverse_max_mm"] < 1e-3
        assert report["limit"]["stations_mm"]["max"] < 1e-3
        # Evaluate the Catmull-Clark limit surface and verify original vertices match sections and guides.
        view, _ = surface.subd_evaluate(cage, level=1)
        limit_grid = view.point["position"][: len(rows) * len(cols)].reshape(len(rows), len(cols), 3)
        for sec_name, v in sections.items():
            row_idx = round(v * 8)
            expected = [row["point"] for row in surface.curve_sample(curves[sec_name], t=cols)["samples"]]
            np.testing.assert_allclose(limit_grid[row_idx], expected, atol=2e-6)
        for g_name, u in guides.items():
            col_matches = [idx for idx, c in enumerate(cols) if abs(c - u) < 1e-12]
            if col_matches:
                expected = [row["point"] for row in surface.curve_sample(curves[g_name], t=rows)["samples"]]
                np.testing.assert_allclose(limit_grid[:, col_matches[0]], expected, atol=2e-6)

        # Seam continuity across u=0/1 on an off-section row (v=0.25, peak guide residual) and section row.
        n_cols = len(cols)
        for row_idx in (2, len(rows) // 2):
            ring = limit_grid[row_idx].astype(np.float64)
            curv = np.empty(n_cols)
            for c in range(n_cols):
                a = ring[(c - 1) % n_cols] - ring[c]
                b = ring[(c + 1) % n_cols] - ring[c]
                denom = float(np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(b - a))
                curv[c] = float(2.0 * np.linalg.norm(np.cross(b, a)) / denom)
            seam_jump = max(abs(curv[0] - curv[1]), abs(curv[0] - curv[-1]))
            interior_jumps = [abs(curv[c] - curv[c + 1]) for c in range(1, n_cols - 2)]
            assert seam_jump <= max(interior_jumps) * 1.5 + 1e-4


def test_periodic_loft_guides_symmetry_fairness_ids_and_errors() -> None:
    specs_cardinal = [
        ("front", 0.0, [0.0, 0.025, 0.0]),
        ("left", 0.25, [0.015, 0.0, 0.0]),
        ("back", 0.5, [0.0, -0.018, 0.0]),
        ("right", 0.75, [-0.015, 0.0, 0.0]),
    ]
    specs_straddle = [
        ("fl", 0.125, [0.012, 0.014, 0.0]),
        ("bl", 0.375, [0.010, -0.011, 0.0]),
        ("br", 0.625, [-0.010, -0.011, 0.0]),
        ("fr", 0.875, [-0.012, 0.014, 0.0]),
    ]
    cols = [i / 16 for i in range(16)]
    rows = [i / 8 for i in range(9)]

    spaces: tuple[Literal["cage", "limit"], ...] = ("cage", "limit")
    for specs in (specs_cardinal, specs_straddle):
        curves, sections, guides = _periodic_network(specs)
        for space in spaces:
            cage, _ = surface.surface_loft(curves, sections, columns=cols, rows=rows, guides=guides, space=space)
            pos = cage.point["position"].reshape(len(rows), len(cols), 3)
            np.testing.assert_allclose(pos[:, 0, 0], 0.0, atol=1e-6)
            np.testing.assert_allclose(pos[:, len(cols) // 2, 0], 0.0, atol=1e-6)
            for c in range(1, len(cols) // 2):
                np.testing.assert_allclose(pos[:, c, 0], -pos[:, len(cols) - c, 0], atol=1e-6)
                np.testing.assert_allclose(pos[:, c, 1:], pos[:, len(cols) - c, 1:], atol=1e-6)

    # Stable IDs remain identical when editing guide or section control points.
    curves, sections, guides = _periodic_network(specs_cardinal)
    base, _ = surface.surface_loft(curves, sections, columns=cols, rows=rows, guides=guides, space="limit")
    edited_curves = {k: dict(v) for k, v in curves.items()}
    edited_controls = dict(edited_curves["front"]["controls"])
    edited_controls["g1"] = [edited_controls["g1"][0], edited_controls["g1"][1] + 0.01, edited_controls["g1"][2]]
    edited_curves["front"]["controls"] = edited_controls
    edited, _ = surface.surface_loft(edited_curves, sections, columns=cols, rows=rows, guides=guides, space="limit")
    np.testing.assert_array_equal(base.point["id"], edited.point["id"])
    np.testing.assert_array_equal(base.face["id"], edited.face["id"])
    assert not np.allclose(base.point["position"], edited.point["position"])

    # Fairness works on periodic curve networks with top/bottom borders locked, rejecting seam locks.
    _, fair_report = surface.surface_loft(
        curves,
        sections,
        columns=cols,
        rows=rows,
        guides=guides,
        space="limit",
        fairness={"strength": 0.5, "max_error_m": 0.005, "keep": ["bottom", "top"]},
    )
    assert fair_report["fairness"]["locked_controls"] > 0
    assert fair_report["limit"]["within_budget"]
    with pytest.raises(ValueError, match="periodic seam"):
        surface.surface_loft(
            curves,
            sections,
            columns=cols,
            rows=rows,
            guides=guides,
            fairness={"strength": 0.5, "max_error_m": 0.005, "keep": ["left"]},
        )

    # Alignment phase shift on closed sections works seamlessly with guides.
    phase_curves = {
        "bottom": _closed_ellipse(0.08, 0.10, 0.0),
        "top": _closed_ellipse(0.06, 0.08, 0.20),
    }
    p_bot = surface.curve_sample(phase_curves["bottom"], t=[0.25])["samples"][0]["point"]
    p_top = surface.curve_sample(phase_curves["top"], t=[0.0])["samples"][0]["point"]
    phase_curves["seam_guide"] = _line(p_bot, p_top)
    _, phase_report = surface.surface_loft(
        phase_curves,
        {"bottom": 0.0, "top": 1.0},
        columns=cols,
        rows=rows,
        guides={"seam_guide": 0.0},
        alignment={"bottom": {"phase": 0.25}},
        space="limit",
    )
    assert phase_report["intersection_max_mm"] < 1e-5

    # Invalid inputs produce clear errors.
    closed_guide_curves = curves | {"bad_ring": _closed_ellipse(0.05, 0.05, 0.0)}
    with pytest.raises(ValueError, match="open guides"):
        surface.surface_loft(closed_guide_curves, sections, columns=cols, rows=rows, guides=guides | {"bad_ring": 0.1})
    with pytest.raises(ValueError, match="omitting 1"):
        surface.surface_loft(curves, sections, columns=cols, rows=rows, guides={"front": 0.0, "right": 1.0})
    with pytest.raises(ValueError, match="distinct guide stations"):
        surface.surface_loft(curves, sections, columns=cols, rows=rows, guides={"front": 0.25, "left": 0.25})
    bad_miss = {k: dict(v) for k, v in curves.items()}
    bad_miss_controls = dict(bad_miss["front"]["controls"])
    bad_miss_controls["g0"] = [bad_miss_controls["g0"][0] + 0.005, *bad_miss_controls["g0"][1:]]
    bad_miss["front"]["controls"] = bad_miss_controls
    with pytest.raises(ValueError, match="misses section"):
        surface.surface_loft(bad_miss, sections, columns=cols, rows=rows, guides=guides)


def test_loft_and_sweep_edge_regions_survive_subd_evaluate() -> None:
    # 1. Open loft with sections and a guide -> subd_evaluate(level=2).
    open_curves = {
        "bot": _line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        "mid_sec": _line([0.0, 0.5, 0.1], [1.0, 0.5, 0.1]),
        "top": _line([0.0, 1.0, 0.0], [1.0, 1.0, 0.0]),
        "spine": {
            "order": ["a", "b", "c"],
            "controls": {"a": [0.5, 0.0, 0.0], "b": [0.5, 0.5, 0.1], "c": [0.5, 1.0, 0.0]},
            "linear": False,
        },
    }
    open_cage, _ = surface.surface_loft(
        open_curves,
        {"bot": 0.0, "mid_sec": 0.5, "top": 1.0},
        columns=AXIS,
        rows=AXIS,
        guides={"spine": 0.5},
        space="limit",
    )
    for name in ("bot", "mid_sec", "top", "spine"):
        assert f"region/{name}" in open_cage.edge
        assert open_cage.edge[f"region/{name}"].dtype == np.bool_
        assert int(open_cage.edge[f"region/{name}"].sum()) == 4

    open_view, open_info = surface.subd_evaluate(open_cage, level=2)
    assert open_info["omitted_attributes"] == []
    for name in ("bot", "mid_sec", "top", "spine"):
        assert f"region/{name}" in open_view.edge
        assert int(open_view.edge[f"region/{name}"].sum()) == 16
        poly, closed = kata.core.selection.region_edge_polyline(open_view, name)
        assert closed is False
        assert poly.shape == (17, 3)

    # 2. Periodic closed-section + guide network -> subd_evaluate(level=2).
    guide_specs = [
        ("front", 0.0, [0.0, 0.02, 0.0]),
        ("left", 0.25, [0.015, 0.0, 0.0]),
        ("back", 0.5, [0.0, -0.015, 0.0]),
        ("right", 0.75, [-0.015, 0.0, 0.0]),
        ("off_grid", 0.2, [0.005, 0.005, 0.0]),
    ]
    curves, sections, guides = _periodic_network(guide_specs)
    cols = [i / 8 for i in range(8)]
    rows = [i / 4 for i in range(5)]
    per_cage, _ = surface.surface_loft(curves, sections, columns=cols, rows=rows, guides=guides, space="limit")
    assert "region/off_grid" not in per_cage.edge
    per_view, per_info = surface.subd_evaluate(per_cage, level=2)
    assert per_info["omitted_attributes"] == []
    for sec in ("bottom", "mid", "top"):
        poly, closed = kata.core.selection.region_edge_polyline(per_view, sec)
        assert closed is True
        assert poly.shape == (8 * 4, 3)
    for guide in ("front", "left", "back", "right"):
        poly, closed = kata.core.selection.region_edge_polyline(per_view, guide)
        assert closed is False
        assert poly.shape == (4 * 4 + 1, 3)

    # 3. Sweep tags v=0 profile and preserves through subd_evaluate(level=2), and shells cleanly even when named "rim".
    sweep_curves = {"rail": _line([0, 0, 0], [0, 0, 1]), "rim": _line([-0.5, 0, 0], [0.5, 0, 0])}
    sweep_cage, _ = surface.surface_sweep(sweep_curves, "rail", "rim", across=[1, 0, 0], columns=AXIS, rows=AXIS)
    assert "region/rim" in sweep_cage.edge
    assert "region/rail" not in sweep_cage.edge
    sweep_view, sweep_info = surface.subd_evaluate(sweep_cage, level=2)
    assert sweep_info["omitted_attributes"] == []
    rim_poly, rim_closed = kata.core.selection.region_edge_polyline(sweep_view, "rim")
    assert rim_closed is False
    assert rim_poly.shape == (17, 3)

    # Shelling a sweep cage with edge["region/rim"] preserves edge regions beside face regions.
    shelled, shell_rep = surface.surface_shell(sweep_cage, thickness_m=0.05)
    assert shell_rep["omitted_attributes"] == []
    assert int(shelled.face["region/rim"].sum()) > 0
    assert "region/rim" in shelled.edge
    assert int(shelled.edge["region/rim"].sum()) > 0


def _straight(points: NDArray[np.float64]) -> dict[str, Any]:
    controls = {str(i): point for i, point in enumerate(points.tolist())}
    return {"order": list(controls), "controls": controls, "linear": True}


def test_subd_fit_and_measure_target_region_open_closed_symmetry_and_errors() -> None:
    # Open curved symmetric loft target across X=0.
    def arc(y: float, z_mid: float) -> dict[str, Any]:
        return {
            "order": ["l", "m", "r"],
            "controls": {"l": [-0.5, y, 0.0], "m": [0.0, y, z_mid], "r": [0.5, y, 0.0]},
            "linear": False,
        }

    open_curves = {"bot": arc(0.0, 0.04), "mid": arc(0.5, 0.08), "top": arc(1.0, 0.04)}
    loft_cage, _ = surface.surface_loft(
        open_curves, {"bot": 0.0, "mid": 0.5, "top": 1.0}, columns=AXIS, rows=AXIS, space="cage"
    )
    target, _ = surface.subd_evaluate(loft_cage, level=2)

    # Flat symmetric Layer-2 cage starting below the curved target.
    flat_rows = [[[x - 0.5, y, 0.0] for x in AXIS] for y in AXIS]
    cage = surface.subd_cage(flat_rows)
    ids = cage.point["id"].reshape(5, 5)

    settings_region = MappingProxyType(
        {
            "backend": "cpu",
            "stages": [
                {"level": 1, "iterations": 12, "step_m": 0.02, "huber_m": 0.01, "bend": 0.001, "stretch": 0.0001},
                {"level": 2, "iterations": 16, "step_m": 0.01, "huber_m": 0.005, "bend": 0.0, "stretch": 0.0},
            ],
            "curves": MappingProxyType(
                {
                    "mid_bar": MappingProxyType({"start": ids[2], "target_region": "mid", "tolerance_m": 1e-4}),
                    "top_bar": MappingProxyType({"start": ids[4], "target_region": "region/top", "tolerance_m": 1e-4}),
                }
            ),
        }
    )
    fitted, report = surface.subd_fit(cage, target, settings=settings_region)
    assert report["curves"]["mid_bar"]["max_m"] < 6e-4
    # The outline of the target turns a corner at each end, which five cage points cannot.
    assert report["curves"]["top_bar"]["mean_m"] < 6e-4
    assert report["curves"]["top_bar"]["max_m"] < 2.5e-3

    # Reversing edge order and endpoint orientation in target.edge yields identical results.
    rev_target = target.replace(
        edge={
            "point": target.edge["point"][::-1, ::-1],
            **{k: v[::-1] for k, v in target.edge.items() if k != "point"},
        }
    )
    fitted_rev, _ = surface.subd_fit(cage, rev_target, settings=settings_region)
    np.testing.assert_allclose(fitted_rev.point["position"], fitted.point["position"], atol=1e-6)

    # Bilateral symmetry across X=0 on a mirror-triangulated curved target (starting on the convex side
    # so the closest point at the X=0 apex is unique).
    us_sym = np.linspace(-0.5, 0.5, 17)
    vs_sym = np.linspace(0.0, 1.0, 17)
    sym_pts = np.array(
        [[u, v, (0.04 + 0.04 * np.sin(np.pi * v)) * np.cos(np.pi * u)] for v in vs_sym for u in us_sym],
        dtype=np.float32,
    )
    sym_tris: list[list[int]] = []
    for r in range(16):
        for c in range(16):
            a, b, d, e = r * 17 + c, r * 17 + c + 1, (r + 1) * 17 + c + 1, (r + 1) * 17 + c
            if c < 8:
                sym_tris.extend([[a, b, d], [a, d, e]])
            else:
                sym_tris.extend([[a, b, e], [b, d, e]])
    sym_edges = np.array(
        [[8 * 17 + c, 8 * 17 + c + 1] for c in range(16)] + [[16 * 17 + c, 16 * 17 + c + 1] for c in range(16)],
        dtype=np.uint32,
    )
    sym_target = kata.Geometry.polygons(sym_pts, sym_tris, 3).replace(
        edge={
            "point": sym_edges,
            "region/mid": np.array([True] * 16 + [False] * 16),
            "region/top": np.array([False] * 16 + [True] * 16),
        }
    )
    convex_cage = surface.subd_cage([[[x - 0.5, y, 0.10] for x in AXIS] for y in AXIS])
    convex_ids = convex_cage.point["id"].reshape(5, 5)
    sym_settings = {
        "backend": "cpu",
        "stages": [
            {
                "level": 1,
                "iterations": 12,
                "step_m": 0.02,
                "huber_m": 0.01,
                "bend": 0.001,
                "stretch": 0.0001,
                "tangent": 1.0,
            },
            {
                "level": 2,
                "iterations": 16,
                "step_m": 0.01,
                "huber_m": 0.005,
                "bend": 0.0,
                "stretch": 0.0,
                "tangent": 1.0,
            },
        ],
        "curves": {
            "mid_bar": {"start": convex_ids[2], "target_region": "mid", "tolerance_m": 1e-4},
            "top_bar": {"start": convex_ids[4], "target_region": "region/top", "tolerance_m": 1e-4},
        },
    }
    # Closest points on a target are single precision, and nothing in the last stage damps what grows from that.
    fitted_sym, _ = surface.subd_fit(convex_cage, sym_target, settings={**sym_settings, "mirror": True})
    pos = fitted_sym.point["position"].reshape(5, 5, 3)
    np.testing.assert_array_equal(pos, pos[:, ::-1] * [-1, 1, 1])
    alone, _ = surface.subd_fit(
        convex_cage,
        settings={
            "curves": {
                "mid_bar": {"start": convex_ids[2], "points": sym_pts.reshape(17, 17, 3)[8].tolist()},
                "top_bar": {"points": sym_pts.reshape(17, 17, 3)[16].tolist()},
            }
        },
    )
    pos = alone.point["position"].reshape(5, 5, 3)
    np.testing.assert_allclose(pos, pos[:, ::-1] * [-1, 1, 1], atol=1e-6)

    # subd_measure accepts identical settings with target_region.
    measured = surface.subd_measure(fitted, target, settings=settings_region, level=report["level"])
    assert measured["curves"]["mid_bar"] == report["curves"]["mid_bar"]

    # The same line written out gives the same.
    mid_poly, _ = kata.core.selection.region_edge_polyline(target, "mid")
    top_poly, _ = kata.core.selection.region_edge_polyline(target, "top")
    settings_literal = {
        "backend": "cpu",
        "stages": [
            {"level": 1, "iterations": 12, "step_m": 0.02, "huber_m": 0.01, "bend": 0.001, "stretch": 0.0001},
            {"level": 2, "iterations": 16, "step_m": 0.01, "huber_m": 0.005, "bend": 0.0, "stretch": 0.0},
        ],
        "curves": {
            "mid_bar": {"start": ids[2], "curve": _straight(mid_poly), "tolerance_m": 1e-4},
            "top_bar": {"start": ids[4], "curve": _straight(top_poly), "tolerance_m": 1e-4},
        },
    }
    fitted_lit, _ = surface.subd_fit(cage, target, settings=settings_literal)
    np.testing.assert_allclose(fitted.point["position"], fitted_lit.point["position"], atol=1e-6)


def test_subd_fit_target_region_closed_loop_and_errors() -> None:
    # Closed loop target_region on a periodic tube target.
    p_curves, p_sections, p_guides = _periodic_network(
        [("front", 0.0, [0.0, 0.02, 0.0]), ("back", 0.5, [0.0, -0.015, 0.0])]
    )
    cols = [i / 12 for i in range(12)]
    rows = [i / 4 for i in range(5)]
    p_loft, _ = surface.surface_loft(p_curves, p_sections, columns=cols, rows=rows, guides=p_guides, space="limit")
    p_target, _ = surface.subd_evaluate(p_loft, level=2)
    # Cylindrical Layer-2 cage with circular cross-sections fitted to elliptical/bulged target.
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    cyl_rows = [[[0.08 * np.sin(a), 0.08 * np.cos(a), z] for a in angles] for z in np.linspace(0.0, 0.20, 5)]
    cyl_cage = surface.subd_cage(cyl_rows, closed=True)
    cyl_ids = cyl_cage.point["id"].reshape(5, 12)
    mid_loop_ids = [*cyl_ids[2].tolist(), int(cyl_ids[2, 0])]
    _, p_report = surface.subd_fit(
        cyl_cage,
        p_target,
        settings={
            "backend": "cpu",
            "stages": [
                {"level": 1, "iterations": 12, "step_m": 0.015, "huber_m": 0.01, "bend": 0.001, "stretch": 0.0001},
                {"level": 2, "iterations": 12, "step_m": 0.01, "huber_m": 0.005, "bend": 0.0, "stretch": 0.0},
            ],
            "curves": {"mid_loop": {"start": mid_loop_ids, "target_region": "mid"}},
        },
    )
    assert p_report["curves"]["mid_loop"]["mean_m"] < 3e-4
    assert p_report["curves"]["mid_loop"]["max_m"] < 1e-3

    # Error cases: unknown region, branched region, conflicting/missing spec, invalid target.
    mid_poly, _ = kata.core.selection.region_edge_polyline(p_target, "mid")
    with pytest.raises(ValueError, match="no edge region 'nope'"):
        surface.subd_fit(
            cyl_cage, p_target, settings={"curves": {"c": {"start": mid_loop_ids, "target_region": "nope"}}}
        )
    branched_target = p_target.replace(
        edge={"point": np.array([[0, 1], [1, 2], [1, 3]], dtype=np.uint32), "region/fork": np.array([True, True, True])}
    )
    with pytest.raises(ValueError, match="branched"):
        surface.subd_fit(
            cyl_cage,
            branched_target,
            settings={"curves": {"c": {"start": mid_loop_ids, "target_region": "fork"}}},
        )

    def rejected(match: str, spec: dict[str, Any], target: kata.Geometry | None = p_target) -> None:
        with pytest.raises((TypeError, ValueError), match=match):
            surface.subd_fit(cyl_cage, target, settings={"curves": {"c": spec}})

    line = {"curve": _straight(mid_poly)}
    rejected("exactly one of .* got \\['curve', 'target_region'\\]", {**line, "target_region": "mid"})
    rejected("exactly one of .* got \\['start'\\]", {"start": mid_loop_ids})
    rejected("fold: invalid type", {**line, "fold": "yes"})
    rejected("curve c: a fold runs along cage edges", {**line, "fold": True})
    rejected("has no setting 'vertices'; it takes curve, .*start", {**line, "vertices": mid_loop_ids})
    rejected("no target is given", {"target_region": "mid"}, None)


def _sheet(cells: int, spacing: float = 0.01) -> kata.Geometry:
    axis = [(i - cells / 2) * spacing for i in range(cells + 1)]
    cage: kata.Geometry = surface.subd_cage([[[x, y, 0.0] for x in axis] for y in axis])
    return cage


def _named(*points: list[float]) -> dict[str, Any]:
    names = [f"p{i}" for i in range(len(points))]
    return {"order": names, "controls": dict(zip(names, points, strict=True))}


def _heights(cage: kata.Geometry, at: list[list[float]]) -> NDArray[np.float32]:
    """Height of the subdivision surface over XY points, from its nearest sample."""
    fine = surface.subd_evaluate(cage, level=4)[0].point["position"]
    return np.array([fine[np.argmin(np.hypot(*(fine[:, :2] - p).T)), 2] for p in at])


def _tilts(cage: kata.Geometry) -> NDArray[np.float32]:
    fine = surface.subd_evaluate(cage, level=3)[0]
    p = fine.point["position"][fine.corner["point"].reshape(-1, 4)]
    n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    return np.degrees(np.arccos(np.clip(np.abs(n[:, 2]) / np.linalg.norm(n, axis=1), 0, 1)))


def test_subd_fit_follows_curves_alone_and_smoothly() -> None:
    cage = _sheet(12)
    arch = _named([-0.055, 0, 0], [-0.03, 0, 0.014], [0, 0, 0.02], [0.03, 0, 0.014], [0.055, 0, 0])
    bent, report = surface.subd_fit(cage, settings={"curves": {"arch": {"curve": arch}}})
    # A tenth of the cage edges, which are 10 mm long here.
    assert report["curves"]["arch"]["tolerance_m"] == pytest.approx(1e-3, rel=1e-3)
    assert report["curves"]["arch"]["max_m"] < 1e-3
    assert report["curves"]["arch"]["start"] == "nearest"
    assert report["folded_face_ids"] == []
    near = _heights(bent, [[0, -0.003], [0, 0], [0, 0.003]])
    assert near[1] == pytest.approx(0.02, abs=1e-3)
    # A crease would drop to both sides at once. A smooth sheet is level across the curve.
    np.testing.assert_allclose(near[[0, 2]], near[1], atol=2e-4)

    # The same curve with half a millimeter of noise, denser than the cage: the sheet takes its course, not its jitter.
    x = np.linspace(-0.055, 0.055, 80)
    jitter = np.where(np.arange(80) % 2, 5e-4, -5e-4)
    flat, _ = surface.subd_fit(
        cage, settings={"curves": {"line": {"points": np.stack([x, 0 * x, jitter], 1).tolist()}}}
    )
    assert _tilts(flat).max() < 1.6  # the curve itself zigzags at 35 degrees
    with pytest.raises(ValueError, match="give a target surface, curves or limit point goals"):
        surface.subd_fit(cage)
    with pytest.raises(ValueError, match="compare with a target surface"):
        surface.subd_fit(cage, settings={"curves": {"arch": {"curve": arch}}, "feature_regions": ["left"]})


def test_subd_fit_is_sharp_only_along_a_crease() -> None:
    cage = _sheet(12)
    ids = cage.point["id"].reshape(13, 13)
    curves = {
        name: {"curve": _named([-0.06, y, 0.02 - abs(y)], [0.06, y, 0.02 - abs(y)])}
        for name, y in (("left", -0.04), ("left_near", -0.02), ("right_near", 0.02), ("right", 0.04))
    }
    curves["ridge"] = {"curve": _named([-0.06, 0, 0.02], [0.06, 0, 0.02]), "start": ids[6]}
    edges = [[int(a), int(b)] for a, b in zip(ids[6], ids[6][1:], strict=False)]
    smooth, _ = surface.subd_fit(cage, settings={"curves": curves})
    creased, _ = kata.algorithms.topology.crease(cage, sharpness=3, edges=edges)
    sharp, _ = surface.subd_fit(creased, settings={"curves": curves})
    drop = [top - side for top, side in (_heights(g, [[0, 0], [0, 0.0025]]) for g in (smooth, sharp))]
    assert drop[0] < 0.0012  # rounded over the width of a cage face
    assert drop[1] > 0.0020  # nearly the 45 degree slope of the roof
    with pytest.raises(ValueError, match="follows a fold or crease, where the surface has two normals"):
        surface.subd_fit(creased, settings={"curves": {"ridge": curves["ridge"] | {"normals": {"p0": [0, 0, 1]}}}})


def test_subd_fit_edit_stays_near_the_edited_curve(tmp_path: Path) -> None:
    lines = {
        f"{axis}{i}": {"curve": _named(*[[t, c, 0.004] if axis == "x" else [c, t, 0.004] for t in (-0.09, 0, 0.09)])}
        for axis in "xy"
        for i, c in enumerate((-0.06, -0.02, 0.02, 0.06))
    }
    axis = [i * 0.01 for i in range(-10, 11)]
    character = (
        kata.Character(kata.Library(tmp_path))
        .apply(surface.subd_cage, "sheet", id="start", rows=[[[x, y, 0.0] for x in axis] for y in axis])
        .apply(surface.subd_fit, "sheet", id="fit", settings={"curves": lines})
    )
    moved = lines | {"x3": {"curve": _named([-0.09, 0.06, 0.004], [0, 0.06, 0.010], [0.09, 0.06, 0.004])}}
    with pytest.warns(kata.StepWarning, match="x3 misses 4 curves that it crosses"):
        edited = character.revise("fit", settings={"curves": moved})

    def points(character: kata.Character) -> NDArray[np.float32]:
        sheet = character["sheet"]
        assert isinstance(sheet, kata.Geometry)
        positions: NDArray[np.float32] = sheet.point["position"]
        return positions

    before, after = points(character), points(edited)
    shift = np.linalg.norm(after - before, axis=1)
    distance = np.abs(before[:, 1] - 0.06)
    assert shift.max() > 0.003
    assert shift[distance > 0.07].max() < 0.01 * shift.max()

    # One more step on the finished sheet moves only what lies within reach of its curve.
    bump = {"curves": {"dent": {"curve": _named([-0.01, 0, 0.004], [0, 0, 0.008], [0.01, 0, 0.004])}}, "reach_m": 0.03}
    touched = points(character.apply(surface.subd_fit, "sheet", id="touch", settings=bump))
    still = np.hypot(np.maximum(np.abs(before[:, 0]) - 0.01, 0), before[:, 1]) > 0.031
    np.testing.assert_array_equal(touched[still], before[still])
    assert np.linalg.norm(touched - before, axis=1).max() > 0.003
    with pytest.raises(ValueError, match="no cage point is free to move within reach_m"):
        surface.subd_fit(
            character["sheet"],
            settings={"curves": {"dent": {"points": [[0.004, 0.004, 0], [0.005, 0.005, 0]]}}, "reach_m": 1e-5},
        )


def test_subd_fit_names_the_curves_that_disagree() -> None:
    curves = {
        "along": {"curve": _named([-0.05, 0, 0], [0, 0, 0.010], [0.05, 0, 0])},
        "across": {"curve": _named([0, -0.05, 0], [0, 0, 0.013], [0, 0.05, 0])},
        "aside": {"curve": _named([-0.05, 0.05, 0], [0.05, 0.05, 0])},
    }
    _, report = surface.subd_fit(_sheet(12), settings={"curves": curves})
    [clash] = report["conflicts"]
    assert set(clash["curves"]) == {"along", "across"}
    assert clash["controls"] == ["p1", "p1"]
    assert clash["gap_m"] == pytest.approx(0.003, rel=0.1)
    assert set(list(report["curves"])[:2]) == {"along", "across"}
    assert report["curves"]["along"]["control"] == "p1"
    said = " ".join(report["warnings"])
    assert "along and across cross on the surface but are about 3 mm apart, at p1 and p1" in said
    assert "aside" not in said


def test_subd_fit_normals_turn_the_surface_from_either_side() -> None:
    line = _named([-0.05, 0, 0], [0.05, 0, 0])
    tilted = {}
    for sign in (1, -1):
        normal = [0.0, sign * -0.5, sign * 0.866]
        spec = {"curve": line, "normals": {"p0": normal, "p1": normal}, "normal_tolerance_deg": 1}
        settings = {"curves": {"line": spec}}
        cage, report = surface.subd_fit(_sheet(12), settings=settings)
        assert report["curves"]["line"]["normals"]["max_deg"] < 2
        low, high = _heights(cage, [[0, -0.005], [0, 0.005]])
        assert np.degrees(np.arctan((high - low) / 0.01)) == pytest.approx(30, abs=2)
        tilted[sign] = cage.point["position"]
    np.testing.assert_allclose(tilted[1], tilted[-1], atol=1e-7)
    for match, normals in (("unknown control x", {"x": [0, 0, 1]}), ("runs along the curve", {"p0": [1, 0, 0]})):
        with pytest.raises(ValueError, match=match):
            surface.subd_fit(_sheet(12), settings={"curves": {"line": {"curve": line, "normals": normals}}})


def test_subd_fit_lays_a_chain_along_its_whole_curve_whichever_way_it_runs() -> None:
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    tube = surface.subd_cage([[[np.cos(a), np.sin(a), z] for a in angles] for z in range(4)], closed=True)
    rim = tube.point["id"].reshape(4, 12)[0].tolist()
    # Starts a third of the way around, runs backwards, and is far wider than the tube.
    ring = [[2.5 * np.cos(2 - a), 2.5 * np.sin(2 - a), -0.5] for a in np.linspace(0, 2 * np.pi, 48, endpoint=False)]
    settings = {"curves": {"rim": {"curve": surface.curve_fit(ring, list("abcdefgh"), closed=True)["curve"]}}}
    settings["curves"]["rim"]["start"] = [*rim, rim[0]]
    wide = surface.subd_fit(tube, settings=settings)[0].point["position"].reshape(4, 12, 3)[0]
    turn = np.unwrap(np.arctan2(wide[:, 1], wide[:, 0])) - angles
    np.testing.assert_allclose(turn, 0, atol=0.02)
    np.testing.assert_allclose(np.hypot(wide[:, 0], wide[:, 1]), 2.5, rtol=0.06)
    with pytest.raises(
        ValueError, match=r"curve rim: its start must follow cage edges, and none joins points \d+ and \d+"
    ):
        surface.subd_fit(tube, settings={"curves": {"rim": settings["curves"]["rim"] | {"start": [rim[0], rim[5]]}}})


def _ridged_tube() -> kata.Geometry:
    """A closed column, mirrored in X, with a thin ridge that runs down its front and stands out most halfway."""
    turn = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    turn += 0.6 * np.sin(-turn) / 1.6  # more columns at the front, where the ridge is
    rows = []
    for y in np.linspace(-0.06, 0.06, 13):
        reach = 0.05 + 0.03 * np.exp(-((turn - np.round(turn / (2 * np.pi)) * 2 * np.pi) ** 2) / 0.02) * np.exp(
            -((y / 0.03) ** 2)
        )
        rows.append(np.stack([reach * np.sin(turn), np.full(32, y), reach * np.cos(turn)], 1).tolist())
    cage: kata.Geometry = surface.subd_cage(rows, closed=True)
    return cage


def test_subd_fit_keeps_both_sides_alike() -> None:
    cage = _ridged_tube()
    points = cage.point["position"]
    ids = cage.point["id"].reshape(13, 32)
    twin = [int(np.argmin(np.linalg.norm(points - p * [-1, 1, 1], axis=1))) for p in points]
    profile = _named([0, -0.05, 0.047], [0, -0.02, 0.058], [0, 0, 0.070], [0, 0.02, 0.058], [0, 0.05, 0.047])
    rim = [[0.052 * np.cos(a), 0.063, 0.052 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)]
    opening = surface.curve_fit(rim, [f"o{i}" for i in range(8)], closed=True)["curve"]
    curves = {
        "profile": {"curve": profile, "start": ids[1:12, 0]},
        "opening": {"curve": opening, "start": [*ids[-1], ids[-1][0]]},
    }
    base = surface.subd_fit(cage, settings={"curves": curves})[0].point["position"]
    np.testing.assert_allclose(base[twin] * [-1, 1, 1], base, atol=2e-5)
    even = surface.subd_fit(cage, settings={"curves": curves, "mirror": True})[0].point["position"]
    np.testing.assert_array_equal(even[twin] * [-1, 1, 1], even)
    np.testing.assert_allclose(even, base, atol=1.5e-3)


def test_subd_fit_says_where_the_surface_folds_over() -> None:
    cage = _sheet(12)
    ids = cage.point["id"].reshape(13, 13)

    def rows(low: int, high: int) -> list[str]:
        curves = {
            name: {"curve": _named([-0.06, y, 0], [0.06, y, 0]), "start": ids[row]}
            for name, y, row in (("low", 0.0, low), ("high", 0.01, high))
        }
        _, report = surface.subd_fit(cage, settings={"curves": curves})
        warnings: list[str] = report.get("warnings", [])
        assert bool(report["folded_face_ids"]) == bool(warnings)
        return warnings

    assert rows(6, 7) == []
    [warning] = [warning for warning in rows(7, 6) if "folded_face_ids" in warning]
    assert "turns back onto itself" in warning
    assert "beside high, low" in warning


def test_subd_fit_curves_that_meet_do_not_disagree() -> None:
    # Six stiff arms leave one peak that the sheet cannot follow. The arms still agree with each other.
    tip = [0, 0, 0.03]
    ends = [[0.05 * np.cos(a), 0.05 * np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    curves = {f"arm{i}": {"curve": {**_named(tip, end), "linear": True}} for i, end in enumerate(ends)}
    _, report = surface.subd_fit(_sheet(12), settings={"curves": curves})
    assert report["curves"]["arm0"]["max_m"] > 3.3e-4
    assert report["conflicts"] == []
    curves["arm0"]["curve"] = {**_named([-0.01, 0, 0.04], ends[0]), "linear": True}
    _, report = surface.subd_fit(_sheet(12), settings={"curves": curves})
    assert report["conflicts"]
    assert all("arm0" in clash["curves"] for clash in report["conflicts"])


def test_subd_fit_curves_that_want_the_same_cage_points_disagree() -> None:
    cage = _sheet(12)
    chain = cage.point["id"].reshape(13, 13)[6]
    curves = {
        name: {"curve": _named([-0.06, y, 0], [0.06, y, 0]), "start": chain} for name, y in (("low", 0), ("high", 0.01))
    }
    _, report = surface.subd_fit(cage, settings={"curves": curves})
    [clash] = report["conflicts"]
    assert clash["gap_m"] == pytest.approx(0.01)
    assert report["warnings"][0].startswith("low and high cross on the surface but are about 10 mm apart")


def test_subd_fit_warnings_name_the_cause_and_stay_put() -> None:
    cage = _sheet(12)
    ids = cage.point["id"].reshape(13, 13)

    def said(curves: dict[str, Any], settings: dict[str, Any] | None = None) -> list[str]:
        _, report = surface.subd_fit(cage, settings={"curves": curves, **(settings or {})})
        warnings: list[str] = report.get("warnings", [])
        return warnings

    arch = _named([-0.04, 0, 0], [0, 0, 0.02], [0.04, 0, 0])
    long = {"long": {"curve": _named([-0.2, 0, 0], [0, 0, 0.01], [0.2, 0, 0])}}
    assert "the curve goes on past the border of the cage" in said(long)[0]
    held = said({"arch": {"curve": arch, "start": ids[6][2:11]}}, {"fixed": ids[4:9, 4:9].ravel().tolist()})
    assert held[0].startswith(
        "the surface does not reach arch at p1 near (-5, 0, 0) mm (about 20 mm): fixed, slides or"
    )

    # Distances have one digit, so an edit that leaves the trouble as it is does not announce it again.
    longer = {"long": {"curve": _named([-0.2, 0, 0], [0, 0, 0.0095], [0.2, 0, 0])}}
    # The places in them are round as well, which only a border between two steps can change.
    placeless = [[re.sub(r"near \(.*?\) mm", "", word) for word in said(curves)] for curves in (longer, long)]
    assert placeless[0] == placeless[1]


def test_subd_fit_says_when_the_surface_misses_the_normals() -> None:
    beside = {f"line{y}": {"curve": _named([-0.05, y, 0], [0.05, y, 0])} for y in (-0.01, 0.01)}
    steep = {"curve": _named([-0.05, 0, 0], [0.05, 0, 0]), "normals": {"p0": [0, 0.8, 0.6], "p1": [0, 0.8, 0.6]}}
    _, report = surface.subd_fit(_sheet(12), settings={"curves": {**beside, "tilted": steep}})
    assert report["curves"]["tilted"]["normals"]["mean_deg"] > 10
    assert any("does not turn to the normals of tilted" in warning for warning in report["warnings"])


def test_subd_fit_to_a_target_alone_gives_no_advice_about_curves() -> None:
    cage = _ridged_tube()
    squeezed = cage.replace(point={"position": cage.point["position"] * np.array([0.15, 1, 1], np.float32)})
    _, report = surface.subd_fit(cage, squeezed, settings={"backend": "cpu"})
    assert report["folded_face_ids"]
    assert any("start closer to the target" in warning for warning in report["warnings"])
    assert not any("curve" in warning for warning in report["warnings"])


def test_subd_fit_tolerance_loosens_wherever_it_is_given() -> None:
    arch = {"curve": _named([-0.055, 0, 0], [0, 0, 0.02], [0.055, 0, 0])}
    misses = [
        surface.subd_fit(_sheet(12), settings=settings)[1]["curves"]["arch"]["mean_m"]
        for settings in (
            {"curves": {"arch": arch}},
            {"curves": {"arch": arch}, "tolerance_m": 2e-3},
            {"curves": {"arch": {**arch, "tolerance_m": 2e-3}}},
        )
    ]
    assert misses[0] < 0.5 * misses[1]
    assert misses[1] == misses[2]


def test_subd_fit_takes_a_traced_loop_as_it_comes() -> None:
    cage = _ridged_tube()
    ids = cage.point["id"].reshape(13, 32)
    loop = kata.algorithms.topology.trace_loop(cage, [int(ids[2, 0]), int(ids[2, 1])])
    ring = [[0.07 * np.cos(a), -0.04, 0.07 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)]
    curve = surface.curve_fit(ring, list("abcdefgh"), closed=True)["curve"]
    traced, closed = (
        surface.subd_fit(cage, settings={"curves": {"ring": {"curve": curve, "start": chain}}})[0]
        for chain in (loop["point_ids"], [*loop["point_ids"], loop["point_ids"][0]])
    )
    np.testing.assert_array_equal(traced.point["position"], closed.point["position"])
    for match, spec in (
        ("curve ring: it is closed, but its start is not", {"curve": curve, "start": loop["point_ids"][:9]}),
        (
            "curve ring: its start closes into a loop, but it is open",
            {"points": ring[:9], "start": [*loop["point_ids"], loop["point_ids"][0]]},
        ),
    ):
        with pytest.raises(ValueError, match=match):
            surface.subd_fit(cage, settings={"curves": {"ring": spec}})


def test_subd_fit_report_is_short_unless_details_are_wanted() -> None:
    curves = {"arch": {"curve": _named([-0.05, 0, 0], [0, 0, 0.01], [0.05, 0, 0])}}
    _, short = surface.subd_fit(_sheet(12), settings={"curves": curves})
    _, full = surface.subd_fit(_sheet(12), settings={"curves": curves, "details": True})
    assert set(short["curves"]["arch"]) == {"max_m", "mean_m", "control", "at_m", "start", "tolerance_m"}
    assert "before" not in short
    assert full["before"]["curves"]["arch"]["mean_m"] > full["curves"]["arch"]["mean_m"]
    assert full["curves"]["arch"]["worst"]["controls"]


def test_subd_fit_takes_one_tolerance_for_target_and_curves() -> None:
    cage = _grid()
    _, report = surface.subd_fit(
        cage, cage, settings={"backend": "cpu", "tolerance_m": 1e-4, "feature_regions": ["left"]}
    )
    regions = report["regions"]
    assert regions["unmarked"]["tolerance_m"] == 1e-4
    assert regions["left"]["tolerance_m"] < 1e-4


def test_subd_fit_can_free_the_faces_without_a_region() -> None:
    cage = _grid()
    target = cage.replace(point={"position": cage.point["position"] + [0, 0, 0.001]})
    free = {"backend": "cpu", "regions": {"left": {"weight": 0}, "unmarked": {"weight": 0}}}
    still, _ = surface.subd_fit(cage, target, settings=free)
    np.testing.assert_allclose(still.point["position"], cage.point["position"], atol=1e-7)
    with pytest.raises(ValueError, match="and unmarked for the faces without one"):
        surface.subd_fit(cage, target, settings={"regions": {"right": {}}})


def test_two_layer_live_target_region_pipeline(tmp_path: Path) -> None:
    """End-to-end 2-layer recipe: editing a Layer-1 curve propagates to Layer-2 via Live(target) with zero literals."""
    from kata.algorithms import deform  # noqa: PLC0415

    def make_curves(mid_bulge: float) -> dict[str, Any]:
        return _periodic_network(
            [
                ("front", 0.0, [0.0, mid_bulge, 0.0]),
                ("left", 0.25, [0.015, 0.0, 0.0]),
                ("back", 0.5, [0.0, -0.015, 0.0]),
                ("right", 0.75, [-0.015, 0.0, 0.0]),
            ]
        )[0]

    _, sections, guides = _periodic_network(
        [
            ("front", 0.0, [0.0, 0.015, 0.0]),
            ("left", 0.25, [0.015, 0.0, 0.0]),
            ("back", 0.5, [0.0, -0.015, 0.0]),
            ("right", 0.75, [-0.015, 0.0, 0.0]),
        ]
    )
    cols = [i / 12 for i in range(12)]
    rows = [i / 4 for i in range(5)]

    # Layer-2 base cage: uniform circular cylinder, knowing only region names ("mid", "front"), zero target coords.
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    cyl_rows = [[[0.08 * np.sin(a), 0.08 * np.cos(a), z] for a in angles] for z in np.linspace(0.0, 0.20, 5)]
    base_cage = surface.subd_cage(cyl_rows, closed=True)
    cage_ids = base_cage.point["id"].reshape(5, 12)
    mid_ring_ids = cage_ids[2].tolist()
    mid_ring_closed = [*mid_ring_ids, int(cage_ids[2, 0])]
    front_col_ids = cage_ids[:, 0].tolist()

    lib = kata.Library(tmp_path)
    ch = (
        kata.Character(lib)
        .apply(
            surface.surface_loft,
            "shape/part/cage",
            id="loft",
            curves=make_curves(0.015),
            sections=sections,
            guides=guides,
            columns=cols,
            rows=rows,
            space="limit",
        )
        .apply(surface.subd_evaluate, "shape/part/surface", id="eval", cage="shape/part/cage", level=2)
        .apply(surface.subd_cage, "topology/part", id="topo_init", rows=cyl_rows, closed=True)
        .apply(
            deform.surface_relax,
            "topology/part",
            id="topo_relax",
            target=kata.Live("shape/part/surface"),
            iterations=10,
            step=0.4,
            mode="equalize",
            slides=[{"ids": mid_ring_ids, "target_region": "mid"}],
        )
        .apply(
            surface.subd_fit,
            "topology/part",
            id="topo_fit",
            target=kata.Live("shape/part/surface"),
            settings={
                "backend": "cpu",
                "stages": [
                    {
                        "level": 1,
                        "iterations": 12,
                        "step_m": 0.015,
                        "huber_m": 0.01,
                        "bend": 0.001,
                        "stretch": 0.0001,
                        "fair": 0,
                    },
                    {
                        "level": 2,
                        "iterations": 12,
                        "step_m": 0.01,
                        "huber_m": 0.005,
                        "bend": 0.0,
                        "stretch": 0.0,
                        "fair": 0,
                    },
                ],
                "curves": {
                    "mid_ring": {"start": mid_ring_closed, "target_region": "mid"},
                    "front_guide": {"start": front_col_ids, "target_region": "front"},
                },
            },
        )
    )

    before_topo = ch["topology/part"]
    before_surf = ch["shape/part/surface"]
    assert isinstance(before_topo, kata.Geometry)
    assert isinstance(before_surf, kata.Geometry)
    before_front_y = float(before_topo.point["position"].reshape(5, 12, 3)[1, 0, 1])

    # Edit the Layer-1 front guide bulge (+2.5 cm) and revise ONLY the Layer-1 loft step.
    edited = ch.revise("loft", curves=make_curves(0.040))
    assert "eval" in edited.receipt.recomputed
    assert "topo_relax" in edited.receipt.recomputed
    assert "topo_fit" in edited.receipt.recomputed

    after_topo = edited["topology/part"]
    after_surf = edited["shape/part/surface"]
    assert isinstance(after_topo, kata.Geometry)
    assert isinstance(after_surf, kata.Geometry)

    # Stable IDs remain 100% invariant across the Layer-1 edit.
    np.testing.assert_array_equal(after_topo.point["id"], before_topo.point["id"])
    np.testing.assert_array_equal(after_topo.face["id"], before_topo.face["id"])

    # Layer-2 automatically tracked the edited Layer-1 front guide and stayed on both named curves.
    after_front_y = float(after_topo.point["position"].reshape(5, 12, 3)[1, 0, 1])
    assert after_front_y - before_front_y > 0.015
    audit = surface.subd_measure(
        after_topo,
        after_surf,
        settings={
            "backend": "cpu",
            "curves": {
                "mid_ring": {"start": mid_ring_closed, "target_region": "mid"},
                "front_guide": {"start": front_col_ids, "target_region": "front"},
            },
        },
        level=2,
    )
    assert audit["curves"]["mid_ring"]["mean_m"] < 5e-4
    assert audit["curves"]["mid_ring"]["max_m"] < audit["curves"]["mid_ring"]["tolerance_m"]
    assert audit["curves"]["front_guide"]["mean_m"] < 5e-4
    assert audit["curves"]["front_guide"]["max_m"] < 1.5e-3


def test_fair_counts_a_single_clamp_even_inside_the_solver_tolerance() -> None:
    cage = surface.subd_cage([[[x, y, 0.1 if x == y == 2 else 0] for x in range(5)] for y in range(5)])
    settings = {"vertices": [int(cage.point["id"][12])], "fair": 1, "hinge": 0}
    _, free = surface.subd_fair(cage, settings={**settings, "max_move_m": 1.0})
    limit = free["max_moved_m"] * 0.995
    moved, report = surface.subd_fair(cage, settings={**settings, "max_move_m": limit})
    assert report["clamped_points"] == 1
    assert report["damped_points"] == 0
    actual = np.linalg.norm(moved.point["position"][12].astype(float) - cage.point["position"][12])
    assert report["mean_moved_m"] == report["max_moved_m"] == pytest.approx(actual)
    assert actual == pytest.approx(limit)


@pytest.mark.parametrize("columns", [2, [0.0, 0.5]])
def test_closed_loft_requires_three_column_stations(columns: int | list[float]) -> None:
    curves, sections, _ = _periodic_network([])
    with pytest.raises(ValueError, match="closed sections require columns >= 3"):
        surface.surface_loft(curves, sections, columns=columns, rows=1)


def _forked_sheet() -> dict[str, Any]:
    def row(xs: Sequence[float], y: float, z: float = 0.0) -> list[list[float]]:
        return [[x, y, z] for x in xs]

    return {
        "name": "main",
        "rows": [row(range(7), y) for y in (0, 1, 2)],
        "fork": {
            "cuts": [2, 4],
            "children": [
                {
                    "name": "left",
                    "rows": [row([-0.4, 0.6, 1.7], 3, 0.1), row([-0.6, 0.4, 1.6], 4, 0.2)],
                    "fork": {
                        "cuts": [1],
                        "children": [
                            {"name": "outer", "rows": [row([-0.8, 0.2], 5, 0.4)]},
                            {"name": "inner", "rows": [row([0.6, 1.5], 5.8, 0.5)]},
                        ],
                    },
                },
                {"name": "middle", "rows": [row([2.4, 3, 3.6], 3.7, -0.2)]},
                {
                    "name": "right",
                    "sections": [
                        {"center": [5.3, 3.4, 0], "tangent": [0, 1, 0], "spans": [0.9, 1], "bow": 0.15},
                        {"center": [5.6, 4.4, 0.2], "tangent": [0, 1, 0.3], "spans": [0.8, 1]},
                    ],
                },
            ],
        },
    }


def _assert_sheet_disk(geometry: kata.Geometry) -> None:
    faces = geometry.corner["point"].reshape(-1, 4)
    edges, counts = np.unique(
        np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
    )
    assert counts.max() == 2
    assert len(geometry.point["id"]) - len(edges) + len(faces) == 1
    np.testing.assert_array_equal(np.unique(edges[counts == 1], return_counts=True)[1], 2)
    for point in np.unique(faces):
        incident = faces[np.any(faces == point, axis=1)]
        links = {}
        for face in incident:
            k = int(np.flatnonzero(face == point)[0])
            links[int(face[k - 1])] = int(face[(k + 1) % 4])
        assert len(links) == len(incident)
        start = next((p for p in links if p not in links.values()), next(iter(links)))
        while start in links:
            start = links.pop(start)
        assert not links


def _assert_atlas(geometry: kata.Geometry, uv_set: str = "uv1") -> dict[str, Any]:
    stats = texture.uv_inspect(geometry, uv_set=uv_set, resolution=256)
    assert stats["flipped_triangles"] == 0
    assert stats["exact_overlap_pairs"] == 0
    assert stats["out_of_unit_fraction"] == 0
    uv = geometry.corner[uv_set]
    triangles = uv[packing.fan(np.arange(len(uv)), geometry.face["size"])]
    ab = triangles[:, 1] - triangles[:, 0]
    ac = triangles[:, 2] - triangles[:, 0]
    assert np.all(ab[:, 1] * ac[:, 0] - ab[:, 0] * ac[:, 1] > 0)
    return stats


def test_sheet_forks_compose_with_subdivision_rig_and_shell() -> None:
    cage, report = surface.sheet_build(_forked_sheet())
    branches = report["branches"]
    for parent, children in (("main", ["left", "middle", "right"]), ("left", ["outer", "inner"])):
        for cut, (a, b) in zip(branches[parent]["cut_point_ids"], itertools.pairwise(children), strict=True):
            assert branches[a]["entry_point_ids"][-1] == cut == branches[b]["entry_point_ids"][0]
        shared = [p for child in children for p in branches[child]["entry_point_ids"]]
        assert set(shared) == set(branches[parent]["exit_point_ids"])
    assert len(np.unique(cage.point["id"])) == len(cage.point["id"])
    limit, _ = surface.subd_evaluate(cage, level=1)
    for geometry in (cage, limit):
        _assert_sheet_disk(geometry)
        assert _assert_atlas(geometry, "uv")["islands"] == 1
        assert _assert_atlas(geometry)["islands"] == len(branches)
    root = rig.append_chains(chains=[[("base", [3.0, -0.1, 0.0])]])
    rigged, _ = rig.sheet_chains(
        limit, root, parent="base", chains=3, bones_per_chain=2, root_loop="main/root", mirror=False
    )
    chains = rigged["chains"]
    assert isinstance(chains, kata.Data)
    assert len(chains.value) == 3
    closed, _ = surface.surface_shell(limit, thickness_m=0.01)
    np.testing.assert_array_equal(closed.face["id"][closed.face["region/front"]], limit.face["id"])
    np.testing.assert_array_equal(closed.corner["uv"][: len(limit.corner["uv"])], limit.corner["uv"])
    _assert_atlas(closed)
    repacked, _ = texture.uv_pack_atlas({"closed": closed}, uv_set="uv1", grid_size=256)
    _assert_atlas(repacked["closed"])


def test_sheet_section_profile_and_stable_recipe_ids(tmp_path: Path) -> None:
    section = {"center": [0, 0, 0], "tangent": [0, 1, 0], "spans": [2, 1], "bow": 0.5, "offset": 0.25}
    tree = {
        "name": "arc",
        "columns": 3,
        "sections": [{**section, "side": [1, 1, 0]}, {**section, "center": [0, 1, 0]}],
    }
    cage, root_report = surface.sheet_build(tree)
    assert root_report["branches"]["arc"]["length_m"] == pytest.approx(1.0)
    np.testing.assert_allclose(cage.point["position"][:3], [[-2, 0, 0.25], [0, 0, 0.75], [1, 0, 0.25]])
    np.testing.assert_allclose(cage.point["position"][3:] - [0, 1, 0], cage.point["position"][:3])

    lib = kata.Library(tmp_path / "library")
    original = kata.Character(lib).apply(surface.sheet_build, "cage", id="build", sheet=_forked_sheet())
    original = original.apply(surface.subd_evaluate, "limit", id="limit", cage=kata.Live("cage"), level=1)
    folder = tmp_path / "sheet.kata"
    kata.save(original, folder, cache="none")
    reopened = kata.open(folder, lib)
    edited = _forked_sheet()
    edited["fork"]["children"][1]["rows"][0][1][2] = -0.25
    changed = reopened.revise("build", sheet=edited)
    assert changed.receipt.recomputed == ("build", "limit")
    for slot in ("cage", "limit"):
        old, new = reopened[slot], changed[slot]
        assert isinstance(old, kata.Geometry)
        assert isinstance(new, kata.Geometry)
        np.testing.assert_array_equal(old.point["id"], new.point["id"])
        np.testing.assert_array_equal(old.face["id"], new.face["id"])
        assert not np.array_equal(old.point["position"], new.point["position"])

    _, before = surface.sheet_build(edited)
    edited["fork"]["children"][1]["rows"].append([[2.5, 4.5, -0.2], [3, 4.5, -0.25], [3.5, 4.5, -0.2]])
    _, after = surface.sheet_build(edited)
    assert before["branches"]["right"] == after["branches"]["right"]


@pytest.mark.parametrize("cuts", [[0], [6], [2, 2], [4, 2], [False], [2.0]])
def test_sheet_rejects_invalid_frontier_cuts(cuts: list[Any]) -> None:
    tree = _forked_sheet()
    tree["fork"]["cuts"] = cuts
    with pytest.raises(TypeError if type(cuts[0]) is not int else ValueError, match="cuts"):
        surface.sheet_build(tree)


def test_sheet_rejects_degenerate_rows_and_frames() -> None:
    tree = _forked_sheet()
    tree["rows"][1] = tree["rows"][0]
    with pytest.raises(ValueError, match=r"main.*degenerate"):
        surface.sheet_build(tree)
    tree = _forked_sheet()
    tree["fork"]["children"][2]["sections"][0]["side"] = [0, 1, 0]
    with pytest.raises(ValueError, match=r"right section 0.*side"):
        surface.sheet_build(tree)
    tree = _forked_sheet()
    tree["fork"]["children"][2]["sections"][0]["spans"] = [0, 1]
    with pytest.raises(ValueError, match=r"children\[2\].sections\[0\].spans\[0\].*> 0"):
        surface.sheet_build(tree)


def test_shell_atlas_from_tiled_source_and_open_boundary_runs(tmp_path: Path) -> None:
    grid = _grid()
    grid = grid.replace(corner={"uv1": grid.corner["uv"]})
    ids = grid.point["id"]
    partial, _ = surface.surface_shell(grid, thickness_m=0.02, rim=[ids[[0, 1]], ids[[1, 2]], ids[[6, 7]]])
    np.testing.assert_array_equal(partial.corner["uv"][: len(grid.corner["uv"])], grid.corner["uv"])
    assert _assert_atlas(partial)["islands"] == 10
    lining = texture.uv_inspect(partial, region="lining", resolution=256)
    assert lining["exact_overlap_pairs"] == lining["flipped_triangles"] == 0

    vertices = grid.point["position"][grid.corner["point"]]
    continuous = np.column_stack((vertices[:, 0] / 2, 1 - vertices[:, 1] / 2))
    clean = grid.replace(corner={"uv": continuous, "uv1": None})
    closed, _ = surface.surface_shell(clean, thickness_m=0.02)
    assert _assert_atlas(closed)["islands"] == 3

    lined = garment.garment_shell(grid, thickness_m=0.02)
    np.testing.assert_array_equal(lined.corner["uv"][: len(grid.corner["uv"])], grid.corner["uv"])
    _assert_atlas(lined)
    packed, _ = texture.uv_pack_atlas({"lined": lined}, uv_set="uv1", grid_size=256)
    _assert_atlas(packed["lined"])
    file = tmp_path / "lined.glb"
    data, _ = kata.export_glb(packed)
    file.write_bytes(data)
    imported, _ = kata.io.external.read(file)
    delivered = next(value for value in imported.values() if isinstance(value, kata.Geometry))
    _assert_atlas(delivered)


def test_subd_fair_keep_selector_and_closed_loop() -> None:
    # Non-vacuous 11x11 grid with a 4x4 closed ring (rows 3..7, cols 3..7) and raised plateau + center spike.
    n = 11
    rows = [[[x * 0.01, y * 0.01, 0.0] for x in range(n)] for y in range(n)]
    cage = surface.subd_cage(rows)
    ids = cage.point["id"].reshape(n, n)
    ring_coords = [
        (3, 3),
        (3, 4),
        (3, 5),
        (3, 6),
        (3, 7),
        (4, 7),
        (5, 7),
        (6, 7),
        (7, 7),
        (7, 6),
        (7, 5),
        (7, 4),
        (7, 3),
        (6, 3),
        (5, 3),
        (4, 3),
    ]
    ring_ids = [int(ids[r, c]) for r, c in ring_coords]
    pos = cage.point["position"].copy()
    for r in range(3, 8):
        for c in range(3, 8):
            pos[r * n + c, 2] = 0.008
    pos[5 * n + 5, 2] = 0.014
    # Ripple along the left edge ending at closing edge (4, 3) -> (3, 3) so its 4-vertex strip has nonzero energy.
    pos[4 * n + 3, 2] = 0.011
    pos[5 * n + 3, 2] = 0.005
    bumped = cage.replace(point={"position": pos})
    bumped, _ = mesh.tag_region(bumped, "loop_a", line=ring_ids[:9])
    bumped, _ = mesh.tag_region(bumped, "loop_b", line=[*ring_ids[8:], ring_ids[0]])
    bumped, _ = mesh.tag_region(bumped, "closed_ring", line=ring_ids, closed=True)
    base_fair = {"vertices": ids[1:-1, 1:-1].ravel().tolist(), "fair": 1.0, "hinge": 0.5, "max_move_m": 0.005}
    fair_sel, rep_sel = surface.subd_fair(bumped, settings={**base_fair, "keep": [{"union": ["loop_a", "loop_b"]}]})
    fair_named, rep_named = surface.subd_fair(bumped, settings={**base_fair, "keep": ["closed_ring"]})
    fair_explicit, rep_explicit = surface.subd_fair(bumped, settings={**base_fair, "keep": [[*ring_ids, ring_ids[0]]]})
    _, rep_open = surface.subd_fair(bumped, settings={**base_fair, "keep": [ring_ids]})

    assert rep_sel["max_moved_m"] > 1e-4
    np.testing.assert_allclose(fair_sel.point["position"], fair_explicit.point["position"], atol=1e-6)
    np.testing.assert_allclose(fair_named.point["position"], fair_explicit.point["position"], atol=1e-6)
    assert rep_sel["strip_energy_m2"] == pytest.approx(rep_explicit["strip_energy_m2"])
    assert rep_named["strip_energy_m2"] == pytest.approx(rep_explicit["strip_energy_m2"])
    assert rep_sel["before"] == rep_explicit["before"]
    # Closing edge (4, 3) -> (3, 3) acts as a barrier edge, changing strip energy and hinge angles vs open chain.
    assert rep_sel["strip_energy_m2"][0] != pytest.approx(rep_open["strip_energy_m2"][0])
    assert rep_sel["before"] != rep_open["before"]


def test_surface_clearance_settle_parting_and_shell_selectors() -> None:
    # 1. clearance: face region and Selector in ids + 'region/' prefix in target region.
    target = kata.Geometry.polygons(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
        [[0, 1, 2], [0, 2, 3]],
    ).replace(face={"region/lower": [True, False]})
    sheet = kata.Geometry.polygons(
        [
            [0.2, 0.1, 0.01],
            [0.8, 0.1, 0.01],
            [0.8, 0.6, 0.01],
            [0.2, 0.1, 0.01],
            [0.8, 0.1, 0.01],
            [0.8, 0.6, 0.01],
        ],
        [[0, 1, 2], [3, 4, 5]],
        point_ids=[10, 20, 30, 40, 50, 60],
    ).replace(face={"region/first": [True, False], "region/second": [False, True]})
    clr_sel, rep_sel = surface.clearance(
        sheet, target, clearance_m=0.05, region="region/lower", ids={"exclude": ["second"]}
    )
    clr_face, rep_face = surface.clearance(sheet, target, clearance_m=0.05, region="lower", ids="first")
    assert rep_sel["moved"] == rep_face["moved"] == 3
    np.testing.assert_array_equal(clr_sel.point["position"], clr_face.point["position"])

    # UV-seam duplicate point["id"] (and split corner UVs) moves point 10 instead of dropping it; float IDs rejected.
    seam_sheet = kata.Geometry.polygons(
        [
            [0.2, 0.1, 0.01],
            [0.8, 0.1, 0.01],
            [0.8, 0.6, 0.01],
            [0.2, 0.1, 0.01],
            [0.8, 0.6, 0.01],
            [0.5, 0.4, 0.01],
        ],
        [[0, 1, 2], [3, 4, 5]],
        point_ids=[10, 20, 30, 10, 30, 40],
    )
    clr_seam, rep_seam = surface.clearance(seam_sheet, target, clearance_m=0.05, ids=10)
    assert rep_seam["moved"] == 1
    np.testing.assert_allclose(clr_seam.point["position"][clr_seam.point["id"] == 10, 2], 0.05, atol=1e-6)
    np.testing.assert_allclose(clr_seam.point["position"][clr_seam.point["id"] != 10, 2], 0.01, atol=1e-6)
    uv_seam = kata.Geometry.polygons(
        [[0.2, 0.1, 0.01], [0.8, 0.1, 0.01], [0.8, 0.6, 0.01], [0.5, 0.4, 0.01]],
        [[0, 1, 2], [0, 2, 3]],
        point_ids=[10, 20, 30, 40],
    ).replace(corner={"uv": [[0, 0], [1, 0], [1, 1], [0.5, 0], [0.5, 1], [0, 1]]})
    clr_uv, rep_uv = surface.clearance(uv_seam, target, clearance_m=0.05, ids=[10])
    assert rep_uv["moved"] == 1
    np.testing.assert_allclose(clr_uv.point["position"][0, 2], 0.05, atol=1e-6)
    np.testing.assert_allclose(clr_uv.point["position"][1:, 2], 0.01, atol=1e-6)
    for bad_id in (10.9, [10.9]):
        with pytest.raises(TypeError, match="integer IDs"):
            surface.clearance(seam_sheet, target, clearance_m=0.05, ids=bad_id)

    # 2. surface_settle & garment_measure: named mobility keys + 'region/' contacts prefix.
    body = _closed_box(half=0.5)
    body = body.replace(face={"region/all": np.ones(len(body.face["id"]), dtype=bool)})
    cloth = kata.Geometry.polygons(
        [[-0.2, -0.2, 0.4375], [0.2, -0.2, 0.4375], [0.2, 0.2, 0.4375], [-0.2, 0.2, 0.4375]],
        [[0, 1, 2], [0, 2, 3]],
        point_ids=[101, 102, 103, 104],
    )
    cloth, _ = mesh.tag_region(cloth, "pin_edge", line=[101, 102])
    contact_pref = {"part": "body", "region": "region/all", "side": "closed", "clearance": 0.0625}
    contact_bare = {"part": "body", "region": "all", "side": "closed", "clearance": 0.0625}
    settled_named, _ = surface.surface_settle(
        cloth, contacts=[contact_pref], iterations=4, mobility={"pin_edge": 0.0, "103": 0.5}, stretch=0.0, body=body
    )
    settled_ids, _ = surface.surface_settle(
        cloth,
        contacts=[contact_bare],
        iterations=4,
        mobility={101: 0.0, 102: 0.0, 103: 0.5},
        stretch=0.0,
        body=body,
    )
    assert contact_pref["region"] == "region/all"
    np.testing.assert_array_equal(settled_named.point["position"], settled_ids.point["position"])
    rev_pref = garment.garment_measure(cloth, contacts=[contact_pref], body=body)
    rev_bare = garment.garment_measure(cloth, contacts=[contact_bare], body=body)
    assert rev_pref == rev_bare


def test_surface_parting_edges_and_shell_selectors() -> None:
    # vector_heat_field & surface_trace_guides: named line & edge Selector parting_edges.
    pts = [[x * 0.1, y * 0.1, 0.0] for y in range(4) for x in range(4)]
    tris = [
        tri
        for y in range(3)
        for x in range(3)
        for a, b, c, d in [(y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x)]
        for tri in ([a, b, c], [a, c, d])
    ]
    heat_sheet = kata.Geometry.polygons(pts, tris, point_ids=list(range(100, 116)))
    heat_sheet, _ = mesh.tag_region(heat_sheet, "part_lo", line=[102, 106])
    heat_sheet, _ = mesh.tag_region(heat_sheet, "part_hi", line=[106, 110, 114])
    heat_sheet, _ = mesh.tag_region(heat_sheet, "part_full", line=[102, 106, 110, 114])
    constraints = [([0.05, 0.15, 0.0], [0.0, 1.0, 0.0]), ([0.25, 0.15, 0.0], [0.0, -1.0, 0.0])]
    explicit_pairs = [(102, 106), (106, 110), (110, 114)]
    vf_ids = surface.vector_heat_field(heat_sheet, constraints, parting_edges=explicit_pairs, level="corner")
    vf_name = surface.vector_heat_field(heat_sheet, constraints, parting_edges="region/part_full", level="corner")
    vf_sel = surface.vector_heat_field(
        heat_sheet, constraints, parting_edges={"union": ["part_lo", "part_hi"]}, level="corner"
    )
    np.testing.assert_allclose(vf_name, vf_ids, atol=1e-6)
    np.testing.assert_allclose(vf_sel, vf_ids, atol=1e-6)

    tr_ids, _ = surface.surface_trace_guides(
        heat_sheet,
        roots=[[0.05, 0.15, 0.0], [0.25, 0.15, 0.0]],
        field_constraints=constraints,
        parting_edges=explicit_pairs,
        length_m=0.1,
        step_m=0.05,
    )
    tr_sel, _ = surface.surface_trace_guides(
        heat_sheet,
        roots=[[0.05, 0.15, 0.0], [0.25, 0.15, 0.0]],
        field_constraints=constraints,
        parting_edges={"union": ["part_lo", "part_hi"]},
        length_m=0.1,
        step_m=0.05,
    )
    np.testing.assert_allclose(tr_sel.point["position"], tr_ids.point["position"], atol=1e-6)
    with pytest.raises(TypeError, match="parting_edges"):
        surface.vector_heat_field(heat_sheet, constraints, parting_edges=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="parting_edges"):
        surface.surface_trace_guides(
            heat_sheet,
            roots=[[0.05, 0.15, 0.0]],
            field_constraints=constraints,
            parting_edges=1,
        )

    # 5. surface_shell rim Selector and kata.spec coverage.
    sq = surface.subd_cage([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]])
    sq, _ = mesh.tag_region(sq, "bot", line=[int(sq.point["id"][0]), int(sq.point["id"][1])])
    sh_sel, _ = surface.surface_shell(sq, thickness_m=0.05, rim={"union": ["bot"]})
    sh_name, _ = surface.surface_shell(sq, thickness_m=0.05, rim="bot")
    assert int(sh_sel.face["region/rim"].sum()) == int(sh_name.face["region/rim"].sum()) == 1

    for algo_id in (
        "subd_fit",
        "subd_measure",
        "subd_fair",
        "surface_shell",
        "clearance",
        "vector_heat_field",
        "surface_trace_guides",
    ):
        assert "Selector" in registered(algo_id).spec["schemas"], algo_id


def test_named_curves_keep_their_own_sample_places() -> None:
    lines = {"hem": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]], "cuff": [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]}
    fits = surface.curve_fit(lines)
    assert fits == {name: surface.curve_fit(line, name) for name, line in lines.items()}
    curves = {k: f["curve"] for k, f in fits.items()}
    params = {k: f["t"] for k, f in fits.items()}
    sampled = surface.curve_sample(fits)
    assert sampled == surface.curve_sample(curves, t=params)
    assert sampled == {k: surface.curve_sample(c, t=params[k]) for k, c in curves.items()}
    assert len(surface.curve_sample(fits, count=5)["cuff"]["samples"]) == 5
    with pytest.raises(ValueError, match="match"):
        surface.curve_sample(curves, t={"hem": [0.0, 1.0]})
    with pytest.raises(ValueError, match="match"):
        surface.curve_fit(lines, controls="one")


def test_named_curves_locate_failures_and_mix_open_and_closed_lines() -> None:
    line = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    fits = surface.curve_fit({"side": line, "neck": line}, closed={"neck": True})
    assert not fits["side"]["curve"]["closed"]
    assert fits["neck"]["curve"]["closed"]
    assert surface.curve_sample(fits["side"]) == surface.curve_sample(fits)["side"]
    assert len(surface.curve_sample(fits["neck"], count=5)["samples"]) == 5
    with pytest.raises(ValueError, match=r"bad.*too few.*at least 2"):
        surface.curve_fit({"side": line, "bad": line[:1]})
    with pytest.raises(ValueError, match=r"neck.*distance.*s_m between 0"):
        surface.curve_sample(fits, s_m={"side": [0.0], "neck": [999.0]})
    with pytest.raises(ValueError, match=r"broken.*control"):
        surface.curve_sample(
            {"side": fits["side"], "broken": {"order": ["a", "b"], "controls": {"a": [0.0, 0.0, 0.0]}}}
        )
    with pytest.raises(ValueError, match="sleeve"):
        surface.curve_fit({"side": line}, closed={"sleeve": True})


def test_subd_fair_warns_on_triangle_mesh_when_hinge_is_zero() -> None:
    n = 5
    pts = np.array([[0.05 * i, 0.05 * j, 0.0] for j in range(n) for i in range(n)], dtype=np.float32)
    pts[12, 2] = 0.05
    tris = [
        [q[k] for k in tri]
        for j in range(n - 1)
        for i in range(n - 1)
        for q in ([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i],)
        for tri in ((0, 1, 2), (0, 2, 3))
    ]
    cage = kata.Geometry.polygons(pts, tris, 3)

    _, rep_center = surface.subd_fair(
        cage, settings={"vertices": [int(cage.point["id"][12])], "fair": 0.5, "hinge": 0.0, "max_move_m": 0.05}
    )
    assert rep_center["max_moved_m"] == 0.0
    assert any("hinge" in w and "shape.fair" in w for w in rep_center["warnings"])

    _, rep_all = surface.subd_fair(
        cage, settings={"vertices": cage.point["id"].tolist(), "fair": 0.5, "hinge": 0.0, "max_move_m": 0.05}
    )
    assert any("triangle" in w and "hinge" in w for w in rep_all["warnings"])

    _, rep_hinge = surface.subd_fair(
        cage, settings={"vertices": [int(cage.point["id"][12])], "fair": 0.5, "hinge": 0.5, "max_move_m": 0.05}
    )
    assert rep_hinge["max_moved_m"] > 0.01
    assert rep_hinge["warnings"] == []
