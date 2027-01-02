"""Pulling a cage by curves that say where its own lines should go."""

import itertools
import json
import re
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

import kata
from kata.algorithms import mesh, surface, topology
from kata.core.algorithm import registered

TURN = np.linspace(0, 2 * np.pi, 24, endpoint=False)
LEVELS = np.linspace(0, 0.3, 16)


def _curve(points: ArrayLike, *, closed: bool = False) -> dict[str, Any]:
    names = [f"p{i}" for i in range(len(np.asarray(points)))]
    curve: dict[str, Any] = surface.curve_fit(points, names, closed=closed)["curve"]
    return curve


def _tube(radius: float = 0.05) -> kata.Geometry:
    """An open tube along Y, the same on both sides of x = 0, with its lines as named regions."""
    rows = [[[radius * np.sin(a), y, radius * np.cos(a)] for a in TURN] for y in LEVELS]
    cage: kata.Geometry = surface.subd_cage(rows, closed=True)
    grid = np.arange(len(LEVELS) * len(TURN)).reshape(len(LEVELS), len(TURN))
    lines: dict[str, Any] = {f"ring{k}": [*grid[k], grid[k][0]] for k in (0, 5, 10, 15)}
    lines |= {"front": grid[:, 0], "back": grid[:, 12], "side.L": grid[:, 6], "side.R": grid[:, 18]}
    corners = cage.corner["point"].reshape(-1, 4)
    edges = np.unique(np.sort(np.concatenate([corners[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1), axis=0)
    masks = {}
    for name, rows_along in lines.items():
        wanted = {tuple(sorted(map(int, e))) for e in itertools.pairwise(rows_along)}
        masks[f"region/{name}"] = np.array([tuple(map(int, e)) in wanted for e in edges])
    return cage.replace(edge={"point": edges, **masks})


def _points(cage: kata.Geometry) -> NDArray[np.float64]:
    return np.asarray(cage.point["position"], dtype=np.float64).reshape(len(LEVELS), len(TURN), 3)


def _ring(radius: float, y: float, shift: float = 0.0) -> dict[str, Any]:
    around = [[radius * np.sin(a), y, radius * np.cos(a) + shift] for a in TURN[::2]]
    return {"curve": _curve(around, closed=True)}


def test_lines_of_the_cage_pair_with_curves_by_name() -> None:
    cage = _tube()
    goals = {"ring5": _ring(0.07, 0.10), "ring10": _ring(0.04, 0.20), "ring0": _ring(0.05, 0.0)}
    named, report = surface.subd_fit(cage, settings={"curves": goals})
    assert {stats["start"] for stats in report["curves"].values()} == {"chain"}
    assert report["warnings"] == []
    ids = cage.point["id"].reshape(len(LEVELS), len(TURN))
    given = {name: goal | {"start": ids[int(name[4:])]} for name, goal in goals.items()}
    said, _ = surface.subd_fit(cage, settings={"curves": given})
    np.testing.assert_allclose(named.point["position"], said.point["position"], atol=1e-5)
    limit = surface.subd_evaluate(named)[0].point["position"]
    ring = limit[5 * len(TURN) : 6 * len(TURN)]
    np.testing.assert_allclose(np.hypot(ring[:, 0], ring[:, 2]), 0.07, atol=4e-4)


def test_a_line_drawn_on_the_start_does_the_same_as_a_chain() -> None:
    cage = _tube()
    front = {"curve": _curve([[0, 0, 0.05], [0, 0.1, 0.07], [0, 0.2, 0.06], [0, 0.3, 0.05]])}
    others = {"back": {"curve": _curve([[0, 0, -0.05], [0, 0.3, -0.05]])}, "ring0": _ring(0.05, 0.0)}
    skin = surface.subd_evaluate(cage)[0]
    drawn = surface.curve_trace(skin, [[0, 0, 0.05], [0, 0.15, 0.05], [0, 0.3, 0.05]], "line")["curves"]["line"]
    chained, _ = surface.subd_fit(cage, settings={"curves": {**others, "front": front}})
    traced, report = surface.subd_fit(cage, settings={"curves": {**others, "line": {**front, "start": drawn["curve"]}}})
    assert report["curves"]["line"]["start"] == "curve"
    np.testing.assert_allclose(traced.point["position"], chained.point["position"], atol=1.5e-3)


def test_parts_without_a_curve_keep_in_proportion() -> None:
    cage = _tube()
    small = {name: _ring(0.03, 0.6 * y) for name, y in (("ring0", 0.0), ("ring5", 0.1), ("ring10", 0.2))}
    radius = {}
    for label, settings in (("fitted", {}), ("kept", {"size": 1.0}), ("near", {"reach_m": 0.05})):
        pulled, report = surface.subd_fit(cage, settings={"curves": small, **settings})
        top = _points(pulled)[-1]
        radius[label] = float(np.hypot(top[:, 0], top[:, 2]).mean())
        assert report["whole"]["size"] == pytest.approx(0.6 if label == "fitted" else 1, abs=0.01)
    assert radius["fitted"] == pytest.approx(0.03, abs=1e-3)
    assert radius["kept"] > 0.032
    assert radius["near"] == pytest.approx(0.05, abs=1e-6)
    with pytest.raises(ValueError, match="size must be positive and finite"):
        surface.subd_fit(cage, settings={"curves": small, "size": 1.0, "reach_m": 0.05})


def test_one_side_is_enough_for_a_mirrored_cage() -> None:
    cage = _tube()
    side = _curve([[0.05, 0, 0], [0.08, 0.1, 0.01], [0.06, 0.2, 0], [0.05, 0.3, 0]])
    other = _curve([[-0.05, 0, 0], [-0.08, 0.1, 0.01], [-0.06, 0.2, 0], [-0.05, 0.3, 0]])
    front = {"curve": _curve([[1e-5, 0, 0.05], [1e-5, 0.15, 0.07], [1e-5, 0.3, 0.05]])}
    one, report = surface.subd_fit(
        cage, settings={"curves": {"side.L": {"curve": side}, "front": front}, "mirror": True}
    )
    points = _points(one)
    np.testing.assert_array_equal(points[:, 0, 0], 0)
    np.testing.assert_array_equal(points[:, 6] * [-1, 1, 1], points[:, 18])
    assert set(report["curves"]) == {"side.L", "front"}
    both = {"side.L": {"curve": side}, "side.R": {"curve": other}, "front": front}
    two, _ = surface.subd_fit(cage, settings={"curves": both})
    np.testing.assert_allclose(points, _points(two), atol=4e-4)
    # What is held on one side is held on both.
    held, _ = surface.subd_fit(
        cage, settings={"curves": {"front": front}, "mirror": True, "fixed": [int(cage.point["id"][5 * 24 + 1])]}
    )
    np.testing.assert_array_equal(_points(held)[5, [1, 23]], _points(cage)[5, [1, 23]])
    lopsided = cage.replace(point={"position": cage.point["position"] + np.array([0.01, 0, 0], np.float32)})
    with pytest.raises(ValueError, match=r"nothing matches point \d+; run shape.symmetrize first"):
        surface.subd_fit(lopsided, settings={"curves": {"front": front}, "mirror": True})


def test_points_along_a_curve_keep_the_spacing_of_the_start() -> None:
    cage = _tube()
    # The rows of the start are even. Rings that sit unevenly along the front move them, and nothing bunches up.
    goals = {"front": {"curve": _curve([[0, 0, 0.05], [0, 0.15, 0.08], [0, 0.3, 0.05]])}}
    goals |= {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    front = _points(surface.subd_fit(cage, settings={"curves": goals})[0])[:, 0]
    steps = np.linalg.norm(np.diff(front, axis=0), axis=1)
    assert steps.max() / steps.min() < 1.6


def test_the_tolerance_holds_where_curves_are_close_together() -> None:
    cage = _tube()
    rng = np.random.default_rng(4)
    ids = cage.point["id"].reshape(len(LEVELS), len(TURN))
    # A net of rings with bumps that the start does not have.
    goals = {}
    for k in range(1, 15):
        wave = 0.05 + 0.006 * np.sin(3 * TURN[::2] + k / 2) + rng.normal(0, 1e-4, 12)
        ring = [[q * np.sin(a), LEVELS[k], q * np.cos(a)] for q, a in zip(wave, TURN[::2], strict=True)]
        goals[f"r{k}"] = {"curve": _curve(ring, closed=True), "start": ids[k]}
    for tolerance in (3e-4, 1e-4):
        _, report = surface.subd_fit(cage, settings={"curves": goals, "tolerance_m": tolerance})
        assert next(iter(report["curves"].values()))["max_m"] < 1.25 * tolerance
        assert report["warnings"] == []


def test_a_fold_takes_the_change_of_its_angle_alone() -> None:
    def sheet(slope: float) -> list[list[list[float]]]:
        return [
            [[x, y, -slope * max(y, 0)] for x in np.linspace(-0.06, 0.06, 13)] for y in np.linspace(-0.06, 0.06, 13)
        ]

    cage = surface.subd_cage(sheet(0.3))
    ids = cage.point["id"].reshape(13, 13)
    ends = {name: _curve([[-0.06, y, z], [0.06, y, z]]) for name, y, z in (("low", -0.06, 0), ("mid", 0, 0))}
    ends["high"] = _curve([[-0.06, 0.06, -0.06], [0.06, 0.06, -0.06]])
    bulge = {}
    for fold in (False, True):
        goals = {n: {"curve": c, "start": ids[row]} for (n, c), row in zip(ends.items(), (0, 6, 12), strict=True)}
        goals["mid"]["fold"] = fold
        pulled, _ = surface.subd_fit(cage, settings={"curves": goals})
        bulge[fold] = float(np.abs(pulled.point["position"].reshape(13, 13, 3)[1:5, :, 2]).max())
    assert bulge[True] < 0.4 * bulge[False]


def test_a_ridge_waves_unless_it_is_a_fold() -> None:
    rows = np.linspace(-0.06, 0.06, 13)
    cage = surface.subd_cage([[[x, y, 0.003 * max(0, 1 - abs(y) / 0.02)] for x in rows] for y in rows])
    ids = cage.point["id"].reshape(13, 13)
    ends = [[-0.06, 0, 0], [0.06, 0, 0]]
    goals: dict[str, Any] = {
        f"r{k}": {"curve": _curve(np.add(ends, [0, rows[k], 0.01 * (k == 6)])), "start": ids[k]}
        for k in range(0, 13, 2)
    }
    for fold in (False, True):
        goals["r6"]["fold"] = fold
        _, report = surface.subd_fit(cage, settings={"curves": goals})
        assert {wave["nearest"] for wave in report["waves"]} == (set() if fold else {"r6"})


def test_the_wrong_curve_comes_first() -> None:
    cage = _tube()
    goals: dict[str, Any] = {f"ring{k}": _ring(0.06, LEVELS[k]) for k in (0, 5, 10, 15)}
    goals["front"] = {"curve": _curve([[0, 0, 0.06], [0, 0.15, 0.06], [0, 0.3, 0.06]])}
    good, report = surface.subd_fit(cage, settings={"curves": goals})
    assert report["warnings"] == []
    goals["front"] = {"curve": _curve([[0, 0, 0.064], [0, 0.15, 0.064], [0, 0.3, 0.064]])}
    bad, report = surface.subd_fit(cage, settings={"curves": goals})
    assert report["warnings"][0].startswith("front misses 4 curves that it crosses on the surface, by up to about 4 mm")
    assert {next(iter(clash["curves"])) for clash in report["conflicts"]} == {"front"}
    # The misses there follow from it and need no word of their own.
    assert not _warned(report, "does not reach")
    moved = np.linalg.norm(_points(bad) - _points(good), axis=2)
    assert moved[:, 12].max() < 1e-3


def test_curves_that_contradict_each_other_do_not_tear_the_surface() -> None:
    cage = _tube()
    ids = cage.point["id"].reshape(len(LEVELS), len(TURN))
    goals = {
        "one": {"curve": _curve([[0.02, 0.1, 0.05], [0.05, 0.1, 0]]), "start": ids[5][2:7]},
        "two": {"curve": _curve([[0.02, 0.12, 0.05], [0.05, 0.125, 0]]), "start": ids[5][2:7]},
        "ring0": _ring(0.05, 0.0),
        "ring15": _ring(0.05, 0.3),
    }
    pulled, report = surface.subd_fit(cage, settings={"curves": goals})
    assert np.abs(_points(pulled) - _points(cage)).max() < 0.04
    assert "cross on the surface but are about 20 mm apart" in report["warnings"][0]
    assert {"one", "two"} == set(report["conflicts"][0]["curves"])


def test_a_curve_without_a_start_looks_after_the_others_have_pulled() -> None:
    cage = _tube()
    # Everything moves up by six rows, so the nearest place on the start is six rows off.
    goals: dict[str, Any] = {f"ring{k}": _ring(0.05, LEVELS[k] + 0.12) for k in (0, 5, 10, 15)}
    alone = {"loose": {"curve": _curve([[0.05, LEVELS[3] + 0.12, 0], [0.05, LEVELS[8] + 0.12, 0]])}}
    aside = {"loose": {"curve": _curve([[0.08, LEVELS[3], 0], [0.08, LEVELS[8], 0]])}}
    pulled, report = surface.subd_fit(cage, settings={"curves": goals | alone})
    assert report["curves"]["loose"]["start"] == "nearest"
    np.testing.assert_allclose(_points(pulled), _points(cage) + np.array([0, 0.12, 0]), atol=2e-3)
    _, report = surface.subd_fit(cage, settings={"curves": aside})
    assert report["warnings"][0].startswith("nothing says where these curves lie on the start")
    assert "loose (about" in report["warnings"][0]


def test_the_report_says_what_no_curve_decides_and_where_curves_make_a_v() -> None:
    cage = _tube()
    ids = cage.point["id"].reshape(len(LEVELS), len(TURN))
    goals = {
        "low": {"curve": _curve([[0, 0.05, 0.05], [0.035, 0.08, 0.035], [0.05, 0.1, 0]]), "start": ids[4][:7]},
        "level": {"curve": _curve([[0, 0.02, 0.05], [0.035, 0.02, 0.035], [0.05, 0.02, 0]]), "start": ids[1][:7]},
    }
    _, report = surface.subd_fit(cage, settings={"curves": goals, "mirror": True, "details": True})
    [corner] = report["corners"]
    assert (corner["curve"], corner["control"]) == ("low", "p0")
    assert corner["deg"] > 40
    furthest = report["loose"][0]
    assert furthest["nearest"] == "low"
    assert furthest["at_m"][1] > 0.2
    assert furthest["far_m"] > 0.15
    off = {"low": {"curve": _curve([[0.004, 0.05, 0.05], [0.05, 0.05, 0]]), "start": ids[2][:7]}}
    _, report = surface.subd_fit(cage, settings={"curves": off, "mirror": True})
    assert "the mirror image pulls that point the other way; put it on x = 0" in report["warnings"][0]


def test_the_drawing_shows_what_holds_and_what_misses() -> None:
    cage = _tube()
    goals: dict[str, Any] = {"ring5": _ring(0.06, 0.1), "ring10": _ring(0.06, 0.2)}
    goals["side.L"] = {"curve": _curve([[0.066, 0.1, 0], [0.066, 0.2, 0]]), "start": cage.point["id"][126:271:24]}
    settings = {"curves": goals, "mirror": True}
    pulled, report = surface.subd_fit(cage, settings=settings)
    shown = surface.subd_measure(pulled, start=cage, settings=settings)
    assert shown["curves"] == report["curves"]
    assert set(shown["drawing"]) == {"surface", "ring5", "ring10", "side.L", "side.R"}
    fits = {name: geometry.point["fit"] for name, geometry in shown["drawing"].items()}
    assert fits["side.L"].max() == 1
    assert fits["surface"].max() <= 0
    # Rows far from both rings are blue.
    height = shown["drawing"]["surface"].point["position"][:, 1]
    assert fits["surface"][height > height.max() - 0.01].max() < fits["surface"][np.abs(height - 0.15) < 0.01].min()
    picture = kata.render(shown["drawing"], [40, 0], look=shown["look"], size=(64, 64))
    slots = {picked["slot"] for x in range(64) for y in range(64) if (picked := picture.pick(x, y))}
    assert "surface" in slots
    with pytest.raises(ValueError, match="start must have the points and faces of the cage"):
        surface.subd_measure(pulled, start=_tube(0.05).replace(point={"id": cage.point["id"][::-1]}), settings=settings)


def test_a_pull_in_a_recipe_starts_over_from_the_start(tmp_path: Path) -> None:
    curves = {name: _ring(0.06, y) for name, y in (("ring0", 0.0), ("ring5", 0.1), ("ring10", 0.2))}
    rows = [[[0.05 * np.sin(a), y, 0.05 * np.cos(a)] for a in TURN] for y in LEVELS]
    ids = surface.subd_cage(rows, closed=True).point["id"].reshape(len(LEVELS), len(TURN))
    curves = {name: goal | {"start": ids[int(name[4:])].tolist()} for name, goal in curves.items()}
    wide = curves | {"ring5": curves["ring5"] | _ring(0.08, 0.1)}
    character = kata.Character(kata.Library(tmp_path)).apply(
        surface.subd_cage, "tube", id="start", rows=np.array(rows).tolist(), closed=True
    )
    settings = {"curves": curves, "mirror": True}
    first = character.apply(surface.subd_fit, "tube", id="pull", settings=settings)
    there = first.revise("pull", settings={"curves": wide, "mirror": True})
    back = there.revise("pull", settings=settings)
    tube, wider, again = first["tube"], there["tube"], back["tube"]
    assert isinstance(tube, kata.Geometry)
    assert isinstance(wider, kata.Geometry)
    assert isinstance(again, kata.Geometry)
    np.testing.assert_array_equal(tube.point["position"], again.point["position"])
    assert not np.array_equal(wider.point["position"], tube.point["position"])


def _warned(report: dict[str, Any], words: str) -> list[str]:
    return [warning for warning in report.get("warnings", []) if words in warning]


def _lifted(cage: kata.Geometry, bend: Callable[[NDArray[Any]], NDArray[Any]], rows: tuple[int, ...]) -> dict[str, Any]:
    """Rings of the tube, moved by `bend`."""
    grid = _points(cage)
    return {f"r{k}": {"curve": _curve(bend(grid[k, ::2]), closed=True), "start": _ids(cage)[k]} for k in rows}


def _ids(cage: kata.Geometry) -> NDArray[np.uint64]:
    ids: NDArray[np.uint64] = cage.point["id"].reshape(len(LEVELS), len(TURN))
    return ids


def test_the_tolerance_is_a_part_of_the_cage_edges_unless_given() -> None:
    fine = _tube()
    coarse = fine.replace(point={"position": fine.point["position"] * 10})
    for cage, scale in ((fine, 1), (coarse, 10)):
        ring = {"ring5": {"curve": _curve(_points(cage)[5, ::2] * [1.2, 1, 1.2], closed=True)}}
        _, report = surface.subd_fit(cage, settings={"curves": ring})
        stats = report["curves"]["ring5"]
        assert stats["tolerance_m"] == pytest.approx(1.65e-3 * scale, rel=0.1)
        assert stats["max_m"] < 1.25 * stats["tolerance_m"]
        _, report = surface.subd_fit(cage, settings={"curves": ring, "tolerance_m": 1e-4 * scale})
        assert report["curves"]["ring5"]["tolerance_m"] == 1e-4 * scale


def test_a_place_that_stays_outside_its_tolerance_is_pulled_harder() -> None:
    cage = _tube()
    goals = {}
    for k in range(1, 15):
        wave = 0.05 + 0.006 * np.sin(4 * TURN[::2] + k * 2.1)
        ring = [[q * np.sin(a), LEVELS[k], q * np.cos(a)] for q, a in zip(wave, TURN[::2], strict=True)]
        goals[f"r{k}"] = {"curve": _curve(ring, closed=True), "start": _ids(cage)[k]}
    stage = {"level": 2, "bend": 1.0, "stretch": 0.01, "iterations": 1}
    _, gentle = surface.subd_fit(cage, settings={"curves": goals, "stages": [stage]})
    _, firm = surface.subd_fit(cage, settings={"curves": goals})
    worst = [max(c["max_m"] / c["tolerance_m"] for c in r["curves"].values()) for r in (gentle, firm)]
    assert worst[0] > 1.5
    assert worst[1] < 1.25
    assert _warned(gentle, "the pull ended after its last step")
    assert firm["warnings"] == []


def test_curves_of_a_part_leave_the_whole_as_it_is_and_say_so() -> None:
    cage = _tube()
    top = {"ring10": _ring(0.08, 0.2), "ring15": _ring(0.08, 0.3)}
    _, report = surface.subd_fit(cage, settings={"curves": top})
    kept = "the curves only cover a part of it"
    assert report["whole"] == {"size": 1, "turn_deg": 0, "shift_m": [0, 0, 0], "kept": kept}
    lifted = {"front": {"curve": _curve([[-0.02, 0.17, 0.05], [0.02, 0.17, 0.05]]), "start": _ids(cage)[8, [23, 0, 1]]}}
    _, report = surface.subd_fit(cage, settings={"curves": lifted})
    assert _warned(report, "the rest went along, by up to about 10 mm")
    assert report["loose"][0]["moved_m"] == pytest.approx(0.01, abs=2e-3)
    held, report = surface.subd_fit(cage, settings={"curves": lifted, "reach_m": 0.06})
    assert not _warned(report, "went along")
    np.testing.assert_array_equal(_points(held)[0], _points(cage)[0])


def test_a_short_curve_does_not_size_the_start_beside_a_target() -> None:
    cage = _tube()
    target = surface.subd_evaluate(cage)[0]
    # Twice as wide as its line on the start.
    wide: dict[str, Any] = {"mouth": {"curve": _curve([[-0.026, 0.14, 0.044], [0, 0.14, 0.05], [0.026, 0.14, 0.044]])}}
    wide["mouth"]["start"] = _ids(cage)[7, [23, 0, 1]]
    settings = {"backend": "cpu", "curves": wide}
    pulled, report = surface.subd_fit(cage, target, settings=settings)
    assert report["whole"]["size"] == 1
    assert report["regions"]["unmarked"]["max_m"] < 1e-3
    # The target decides everywhere, so nothing is loose, and the picture shows how little is left.
    assert report["loose"] == []
    shown = surface.subd_measure(pulled, target, start=cage, settings=settings)
    assert 0 < np.abs(shown["drawing"]["surface"].point["fit"]).max() < 1e-3


@pytest.mark.parametrize("deg", [35, 120])
def test_a_turned_goal_turns_the_start_and_does_not_shrink_it(deg: float) -> None:
    cage = _tube()
    turn = np.radians(deg)
    spin = np.array([[1, 0, 0], [0, np.cos(turn), -np.sin(turn)], [0, np.sin(turn), np.cos(turn)]])
    goals = _lifted(cage, lambda points: points @ spin.T + [0, 0.1, 0], (0, 4, 8, 11))
    pulled, report = surface.subd_fit(cage, settings={"curves": goals})
    assert report["whole"]["size"] == pytest.approx(1, abs=0.01)
    assert report["whole"]["turn_deg"] == pytest.approx(deg, abs=0.5)
    # The far end has no curve and still is where it belongs.
    np.testing.assert_allclose(_points(pulled)[-1], _points(cage)[-1] @ spin.T + [0, 0.1, 0], atol=1.5e-3)
    assert bool(_warned(report, "turned by 120 degrees")) == (deg == 120)


def test_a_size_far_from_one_is_said() -> None:
    cage = _tube()
    goals = _lifted(cage, lambda points: points * 100, (0, 5, 10, 15))
    _, report = surface.subd_fit(cage, settings={"curves": goals})
    assert report["whole"]["size"] == pytest.approx(100, rel=0.01)
    [warning] = report["warnings"]
    assert "brought to 100." in warning
    assert "size=1" in warning


def test_a_point_goes_to_the_control_it_is_given() -> None:
    cage = _tube()
    controls = {"p0": [0, 0, 0.05], "p1": [0, 0.21, 0.06], "p2": [0, 0.3, 0.05]}
    line: dict[str, Any] = {"order": list(controls), "controls": controls}
    goals: dict[str, Any] = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3), "front": {"curve": line}}
    where = {}
    plain, _ = surface.subd_fit(cage, settings={"curves": goals})
    where["plain"] = _points(plain)[7, 0]
    given = goals | {"front": {"curve": line, "at": {"p1": int(_ids(cage)[7, 0])}}}
    pulled, report = surface.subd_fit(cage, settings={"curves": given})
    assert report["warnings"] == []
    where["at"] = surface.subd_evaluate(pulled)[0].point["position"][7 * len(TURN)]
    assert abs(where["plain"][1] - 0.21) > 0.04
    np.testing.assert_allclose(where["at"], [0, 0.21, 0.06], atol=2e-3)
    # What is left of the curve past the end of the line counts as a miss.
    ending = goals | {"front": {"curve": line, "at": {"p1": int(_ids(cage)[15, 0])}}}
    del ending["ring15"]
    _, report = surface.subd_fit(cage, settings={"curves": ending, "reach_m": 1.0})
    assert report["curves"]["front"]["max_m"] > 0.05
    assert _warned(report, "the curve goes on past the border of the cage or the end of its start")
    for at, words in (
        ({"p1": int(_ids(cage)[7, 5])}, "its start does not pass it"),
        ({"nose": int(_ids(cage)[7, 0])}, "at names unknown control nose"),
        ({"p0": int(_ids(cage)[9, 0]), "p1": int(_ids(cage)[5, 0]), "p2": int(_ids(cage)[7, 0])}, "in another order"),
    ):
        with pytest.raises(ValueError, match=words):
            surface.subd_fit(cage, settings={"curves": {"front": {"curve": line, "at": at}}})


def test_points_do_not_pile_up_where_curves_cross() -> None:
    cage = _tube()
    # The rows end up at other heights than an even spacing along the front would have them.
    heights = {0: 0.0, 3: 0.12, 6: 0.17, 10: 0.24, 15: 0.3}
    goals: dict[str, Any] = {f"r{k}": _ring(0.05, y) | {"start": _ids(cage)[k]} for k, y in heights.items()}
    goals["front"] = {"curve": _curve([[0, 0, 0.05], [0, 0.15, 0.05], [0, 0.3, 0.05]])}
    pulled, report = surface.subd_fit(cage, settings={"curves": goals})
    assert report["warnings"] == []
    front = _points(pulled)[:, 0, 1]
    for k, y in heights.items():
        assert front[k] == pytest.approx(y, abs=2e-3)
    steps = np.diff(front)
    assert (steps > 0).all()
    assert np.exp(np.abs(np.diff(np.log(steps)))).max() < 1.8


def test_the_report_says_where_the_cage_is_squeezed() -> None:
    cage = _tube()
    # Rows 5 to 10 have to share a sixteenth of the room that they had.
    heights = {0: 0.0, 5: 0.145, 10: 0.155, 15: 0.3}
    goals: dict[str, Any] = {f"r{k}": _ring(0.05, y) | {"start": _ids(cage)[k]} for k, y in heights.items()}
    goals["front"] = {"curve": _curve([[0, 0, 0.05], [0, 0.15, 0.05], [0, 0.3, 0.05]])}
    _, report = surface.subd_fit(cage, settings={"curves": goals, "details": True})
    shortest = report["strain"]["shortest"][0]
    assert shortest["times"] < 0.2
    assert 0.14 < shortest["at_m"][1] < 0.16
    assert shortest["nearest"] in goals
    assert len(shortest["point_ids"]) == 2
    assert report["strain"]["longest"][0]["times"] > 1.2
    [warning] = _warned(report, "crowd together along front at p1")
    assert "which wrinkles the surface" in warning
    assert _warned(report, "support rows bunch together")


def test_a_curve_beside_the_start_or_jumping_over_it_is_named() -> None:
    cage = _tube()
    goals: dict[str, Any] = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    line = _curve([[0, 0.05, 0.08], [0, 0.15, 0.09], [0, 0.25, 0.08]])
    _, report = surface.subd_fit(cage, settings={"curves": goals | {"x": {"curve": line, "start": line}}})
    [warning] = _warned(report, "does not lie on the cage: x (about 40 mm)")
    assert "draw it on the start cage" in warning
    # Two sheets with their backs to each other: the curve goes from one to the other.
    flat = np.array([[x, y, 0.01] for y in np.linspace(-0.06, 0.06, 13) for x in np.linspace(-0.06, 0.06, 13)])
    faces = np.array([[k, k + 1, k + 14, k + 13] for k in range(12 * 13) if k % 13 < 12])
    both = np.concatenate([flat, flat * [1, 1, -1]]), np.concatenate([faces, faces[:, ::-1] + 169])
    slab = kata.Geometry.polygons(both[0], both[1], 4)
    through = {"through": {"curve": _curve([[-0.04, 0, 0.008], [0.04, 0, -0.008]])}}
    _, report = surface.subd_fit(slab, settings={"curves": through})
    assert _warned(report, "the place on the start jumps along through at")
    alone = {"over": {"curve": _curve([[-0.04, 0, 0.012], [0.04, 0, 0.008]])}}
    _, report = surface.subd_fit(slab, settings={"curves": alone})
    assert not _warned(report, "jumps along")


def test_a_curve_without_a_start_looks_on_the_pulled_surface() -> None:
    cage = _tube()

    def rise(points: NDArray[Any]) -> NDArray[Any]:
        # The rows bunch up towards the top, so that the nearest one on the start is another one.
        up = 0.3 * (1 - (1 - points[:, 1] / 0.3) ** 2)
        return np.stack([points[:, 0], up, points[:, 2]], axis=1)

    goals = _lifted(cage, rise, (0, 3, 6, 9, 12, 15))
    line = rise(_points(cage)[2:9, 6])
    alone = {"side": {"curve": _curve(line + np.array([0.004, 0, 0]))}}
    pulled, _ = surface.subd_fit(cage, settings={"curves": goals | alone})
    # The rows that belong under the curve went out with it, and those above it did not.
    out = np.hypot(*_points(pulled)[:, 6, [0, 2]].T) - 0.05
    assert out[3:8].min() > 0.002
    assert np.abs(out[11:]).max() < 0.002


def test_a_miss_counts_both_ways() -> None:
    cage = _tube()
    goals = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    post = {"points": [[0, 0.15, 0.05], [0, 0.15, 0.062]]}
    _, report = surface.subd_fit(cage, settings={"curves": goals | {"post": post}})
    assert report["curves"]["post"]["max_m"] > 0.005
    # A spike narrower than the cage has points for.
    spike = [[0, y, 0.05 + (0.02 if k == 6 else 0)] for k, y in enumerate(np.linspace(0.12, 0.18, 13))]
    given = {"points": spike, "start": _ids(cage)[6:10, 0]}
    _, report = surface.subd_fit(cage, settings={"curves": goals | {"spike": given}})
    assert next(iter(report["curves"])) == "spike"
    assert report["curves"]["spike"]["max_m"] > 0.005


def test_a_small_clash_does_not_hide_a_larger_miss() -> None:
    cage = _tube()
    zigzag = [[0, 0.004, 0.05], *([0, y, 0.05 + 0.012 * (-1) ** k] for k, y in enumerate(np.linspace(0.15, 0.25, 12)))]
    # The clash at the lower end is smaller than the miss further up, or larger.
    for radius in (0.056, 0.08):
        goals = {"ring0": _ring(radius, 0.0), "front": {"points": zigzag}}
        _, report = surface.subd_fit(cage, settings={"curves": goals})
        assert [set(clash["curves"]) for clash in report["conflicts"]] == [{"ring0", "front"}]
        [warning] = _warned(report, "the surface does not reach front at")
        assert "ring0" not in warning.split(":")[0]


def test_a_line_may_run_against_its_curve_and_the_report_says_so() -> None:
    cage = _tube()
    line = _curve([[0, 0, 0.05], [0, 0.1, 0.07], [0, 0.3, 0.05]])
    ids = _ids(cage)[:, 0]
    along, report = surface.subd_fit(cage, settings={"curves": {"front": {"curve": line, "start": ids}}})
    assert "reversed" not in report["curves"]["front"]
    against, report = surface.subd_fit(cage, settings={"curves": {"front": {"curve": line, "start": ids[::-1]}}})
    assert report["curves"]["front"]["reversed"] is True
    np.testing.assert_allclose(_points(against), _points(along), atol=1e-5)


def test_mirror_says_what_it_cannot_keep() -> None:
    cage = _tube()
    left = [[0.05, 0, 0], [0.07, 0.15, 0], [0.05, 0.3, 0]]
    right = [[-0.05, 0, 0], [-0.08, 0.15, 0], [-0.05, 0.3, 0]]
    both = {"side.L": {"curve": _curve(left)}, "side.R": {"curve": _curve(right)}}
    _, report = surface.subd_fit(cage, settings={"curves": both, "mirror": True})
    assert _warned(report, "side.L and side.R are not mirror images (about 10 mm at p1)")
    same = both | {"side.R": {"curve": _curve(np.array(left) * [-1, 1, 1])}}
    _, report = surface.subd_fit(cage, settings={"curves": same, "mirror": True})
    assert report["warnings"] == []
    swapped = {"side.L": {"curve": _curve(right)}, "ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    _, report = surface.subd_fit(cage, settings={"curves": swapped, "mirror": True})
    assert report["warnings"][0].startswith("the curve lies on the other side of x = 0 than its start: side.L")
    rows = _ids(cage)[4:9]
    near, far = ([[int(a), int(b)] for a, b in itertools.pairwise(rows[:, column])] for column in (3, 21))
    creased, _ = topology.crease(cage, edges=near, sharpness=2.0)
    for sharpness, even in ((0.0, False), (1.0, False), (2.0, True)):
        both_creased, _ = topology.crease(creased, edges=far, sharpness=sharpness)
        _, report = surface.subd_fit(both_creased, settings={"curves": same, "mirror": True})
        said = _warned(report, "the creases of the cage are not the same on both sides of x = 0")
        assert bool(said) != even


def test_mirror_holds_what_is_out_of_reach_to_the_bit() -> None:
    cage = _tube()
    # A start that is a little off, as after a hand edit.
    noise = np.random.default_rng(1).normal(0, 2e-5, cage.point["position"].shape).astype(np.float32)
    off = cage.replace(point={"position": cage.point["position"] + noise})
    settings = {"curves": {"ring15": _ring(0.06, 0.3)}, "mirror": True, "reach_m": 0.08}
    pulled, _ = surface.subd_fit(off, settings=settings)
    np.testing.assert_array_equal(_points(pulled)[:10], _points(off)[:10])


def test_mirror_tells_points_that_touch_apart() -> None:
    # Two sheets that share a line of places, as closed lips do.
    x = np.linspace(-0.04, 0.04, 9)
    low = [[a, y, 0] for y in (-0.02, -0.01, 0) for a in x]
    high = [[a, y, 0] for y in (0, 0.01, 0.02) for a in x]
    faces = [[k, k + 1, k + 10, k + 9] for row in range(2) for k in range(9 * row, 9 * row + 8)]
    cage = kata.Geometry.polygons(np.array(low + high), np.array(faces + [[k + 27 for k in f] for f in faces]), 4)
    line = {"line": {"points": [[0, 0.02, 0.01], [0.04, 0.02, 0.01]], "start": cage.point["id"][[49, 50, 51, 52, 53]]}}
    pulled, _ = surface.subd_fit(cage, settings={"curves": line, "mirror": True})
    grid = pulled.point["position"].reshape(6, 9, 3)
    np.testing.assert_array_equal(grid[:, ::-1] * [-1, 1, 1], grid)


def test_a_start_is_named_or_refused_with_the_way_to_give_it() -> None:
    cage = _tube()
    line = _curve([[0, 0, 0.05], [0, 0.1, 0.07], [0, 0.3, 0.05]])
    wanted, _ = surface.subd_fit(cage, settings={"curves": {"x": {"curve": line, "start": _ids(cage)[:, 0]}}})
    for goals in ({"x": {"curve": line, "start": "front"}}, {"front": {"curve": line}}):
        pulled, report = surface.subd_fit(cage, settings={"curves": goals})
        assert next(iter(report["curves"].values()))["start"] == "chain"
        np.testing.assert_allclose(_points(pulled), _points(wanted), atol=1e-6)
    row = _ids(cage)[:, 0].tolist()
    entry = {"curve": line, "normals": {}}
    for start, words in (
        ("brow", r"\['start'\]: no edge region 'brow' .* available edge regions: \['back', 'front'"),
        (entry, "It takes union, .* or order, controls, .*. Give only what 'curve' has"),
        ([row[2], row[3], row[2], row[3]], "runs over one cage edge twice, the second time at points .* 1 and 2"),
        ([row[2], row[2], row[3]], "twice in a row, 0 and 1 in its list"),
        ([row[2], row[3], row[5]], r"none joins points \d+ and \d+, 1 and 2 in its list"),
    ):
        with pytest.raises(ValueError, match=words):
            surface.subd_fit(cage, settings={"curves": {"x": {"curve": line, "start": start}}})
    with pytest.raises(ValueError, match="Give only what 'curve' has"):
        surface.subd_fit(cage, settings={"curves": {"front": {"curve": entry}}})
    with pytest.raises(ValueError, match=r"curves\['front'\]\['points'\]: give distinct adjacent points"):
        surface.subd_fit(cage, settings={"curves": {"front": {"points": [[0, 0, 0], [0, 0, 0]]}}})


def test_neighbors_on_a_curve_stay_apart_where_others_tug_at_one() -> None:
    cage = _tube()
    ids = _ids(cage)[5]
    goals: dict[str, Any] = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    goals["front"] = {"curve": _curve([[0, 0, 0.05], [0, 0.15, 0.05], [0, 0.3, 0.05]])}
    # A row on each side of the front goes twice as high as it was, and neither says so to the front.
    for name, way in (("left", 1), ("right", -1)):
        row = [[way * 0.013, 0.2, 0.0483], [way * 0.035, 0.2, 0.036], [way * 0.05, 0.2, 0]]
        goals[name] = {"curve": _curve(row), "start": ids[[way * k for k in range(1, 7)]]}
    pulled, _ = surface.subd_fit(cage, settings={"curves": goals})
    steps = np.linalg.norm(np.diff(_points(pulled)[:, 0], axis=0), axis=1)
    assert steps.min() > 0.3 * 0.02


def test_one_side_and_its_image_say_the_same_size_as_two() -> None:
    cage = _tube()
    line = {"front": _curve([[0, 0, 0.03], [0, 0.3, 0.03]]), "back": _curve([[0, 0, -0.03], [0, 0.3, -0.03]])}
    line["side.L"] = _curve([[0.02, 0, 0], [0.02, 0.3, 0]])
    line["side.R"] = _curve([[-0.02, 0, 0], [-0.02, 0.3, 0]])
    goals = {name: {"curve": curve} for name, curve in line.items()}
    _, two = surface.subd_fit(cage, settings={"curves": goals})
    del goals["side.R"]
    _, one = surface.subd_fit(cage, settings={"curves": goals, "mirror": True})
    assert "kept" not in one["whole"]
    assert one["whole"]["size"] == pytest.approx(two["whole"]["size"], abs=1e-6)
    assert one["whole"]["size"] < 0.98


def test_a_surface_that_passes_through_itself_at_a_fold_is_said() -> None:
    cage = _tube()
    goals: dict[str, Any] = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    goals["back"] = {"curve": _curve([[0, 0, -0.05], [0, 0.3, -0.05]])}
    # The front goes out through the back. No edge turns all the way back onto itself.
    goals["front"] = {"curve": _curve([[0, 0, 0.05], [0, 0.15, -0.1], [0, 0.3, 0.05]])}
    _, report = surface.subd_fit(cage, settings={"curves": goals})
    between = {tuple(crossing["between"]): crossing for crossing in report["crossings"]}
    crossing = between["back", "front"]
    assert not crossing["on_start"]
    assert set(crossing["face_ids"]) <= set(cage.face["id"].tolist())
    [warning] = _warned(report, "the surface passes through itself where the start does not: ")
    assert "lips or lids drawn to one place" in warning


@pytest.mark.parametrize("seed", [0, 6])
def test_a_tight_net_comes_to_rest(seed: int) -> None:
    # Curves with no start on a bumpy tube, a tolerance far below what the cage can follow. Pulls that kept turning
    # with the surface would throw it back and forth.
    cage = _tube()
    rng = np.random.default_rng(seed)

    def out(y: float, a: float) -> float:
        return float(0.05 + 0.012 * np.sin(3 * a + y * 30) * np.sin(y * 25))

    goals: dict[str, Any] = {}
    rows, columns = rng.choice(range(1, 15), 5, replace=False), rng.choice(range(24), 4, replace=False)
    for k in rows:
        y = LEVELS[k] + rng.normal(0, 0.004)
        ring = [[out(y, a) * np.sin(a), y, out(y, a) * np.cos(a)] for a in TURN[::2]]
        goals[f"r{k}"] = {"curve": _curve(ring, closed=True)}
    for j in columns:
        a = TURN[j] + rng.normal(0, 0.05)
        line = [[out(y, a) * np.sin(a), y, out(y, a) * np.cos(a)] for y in np.linspace(0, 0.3, 10)]
        goals[f"c{j}"] = {"curve": _curve(line)}
    pulled, report = surface.subd_fit(cage, settings={"curves": goals, "tolerance_m": 5e-5, "details": True})
    assert report["history"][-1]["settled"]
    assert np.abs(_points(pulled) - _points(cage)).max() < 0.05


def test_drawn_curves_clash_in_height_and_not_beside_each_other() -> None:
    cage = _tube()

    def arc(radius: float, y: float) -> dict[str, Any]:
        return _curve([[radius * np.sin(a), y, radius * np.cos(a)] for a in np.linspace(-1, 1, 7)])

    def post(radius: float) -> dict[str, Any]:
        return _curve([[0, 0.08, radius], [0, 0.15, radius], [0, 0.22, radius]])

    ends = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    row = {"curve": arc(0.05, 0.146), "start": arc(0.05, 0.149)}
    for other, clash in (
        # Drawn 2 mm beside the row on the start, and 8 mm beside it where it goes.
        ({"curve": arc(0.05, 0.154), "start": arc(0.05, 0.151)}, False),
        ({"curve": post(0.05), "start": post(0.05)}, False),
        ({"curve": post(0.057), "start": post(0.05)}, True),
    ):
        goals = ends | {"row": row, "other": other}
        _, report = surface.subd_fit(cage, settings={"curves": goals, "tolerance_m": 3e-4})
        assert [set(c["curves"]) for c in report["conflicts"]] == ([{"row", "other"}] if clash else [])


def test_the_two_sides_of_a_thin_wall_do_not_cross() -> None:
    # Two sheets 2 mm apart that join at one border, as a lip does.
    x, z = np.linspace(-0.06, 0.06, 13), np.linspace(0.0, 0.06, 7)
    rows = [[[a, 0.001, b] for a in x] for b in z[::-1]] + [[[a, -0.001, b] for a in x] for b in z]
    wall = surface.subd_cage(rows)
    goals = {
        "outside": {"curve": _curve([[0, 0.001, 0.06], [0, 0.001, 0.03], [0, 0.001, 0.01]])},
        "inside": {"curve": _curve([[-0.05, -0.001, 0.04], [0, -0.001, 0.04], [0.05, -0.001, 0.04]])},
    }
    _, report = surface.subd_fit(wall, settings={"curves": goals, "tolerance_m": 3e-4})
    assert report["conflicts"] == []
    goals["across"] = {"curve": _curve([[-0.05, 0.005, 0.04], [0, 0.005, 0.04], [0.05, 0.005, 0.04]])}
    _, report = surface.subd_fit(wall, settings={"curves": goals, "tolerance_m": 1e-3})
    assert [set(c["curves"]) for c in report["conflicts"]] == [{"outside", "across"}]


def test_the_report_says_what_moved_beside_an_edit() -> None:
    cage = _tube()
    bump = {"front": {"curve": _curve([[-0.013, 0.15, 0.058], [0, 0.15, 0.06], [0.013, 0.15, 0.058]])}}
    bump["front"]["start"] = _ids(cage)[7, [23, 0, 1]].tolist()
    _, wide = surface.subd_fit(cage, settings={"curves": bump, "reach_m": 0.08})
    most = max(wide["loose"], key=lambda place: place["moved_m"])
    assert most["moved_m"] > 0.002
    # Beside the edit, and not one of the places furthest from it.
    assert 0.0165 < most["far_m"] < 3 * 0.0165
    _, narrow = surface.subd_fit(cage, settings={"curves": bump, "reach_m": most["far_m"] * 0.99})
    assert all(place["moved_m"] < most["moved_m"] for place in narrow["loose"])


def test_the_report_holds_what_was_asked_for() -> None:
    cage = _tube()
    settings: dict[str, Any] = {"curves": {"ring5": _ring(0.06, 0.1), "ring0": _ring(0.05, 0.0)}}
    always = {
        "curves",
        "conflicts",
        "loose",
        "whole",
        "waves",
        "crossings",
        "cage_crossings",
        "folded_face_ids",
        "level",
    }
    _, report = surface.subd_fit(cage, settings=settings)
    assert set(report) - {"warnings"} == always
    _, report = surface.subd_fit(cage, settings=settings | {"details": True})
    assert set(report) - {"warnings"} == always | {"before", "strain", "corners", "history"}
    target = surface.subd_evaluate(cage)[0]
    _, report = surface.subd_fit(cage, target, settings=settings | {"backend": "cpu", "fixed": _ids(cage)[0].tolist()})
    assert set(report) - {"warnings"} == always | {
        "regions",
        "off",
        "turned",
        "off_target_curves",
        "projector",
        "constraints",
    }


def test_curves_that_miss_by_less_than_they_are_drawn_to_ask_for_tolerance() -> None:
    cage = _tube()
    fine = surface.subd_evaluate(cage)[0]
    column = np.flatnonzero((np.abs(fine.point["position"][:, 0]) < 1e-6) & (fine.point["position"][:, 2] > 0))
    column = column[np.argsort(fine.point["position"][column, 1])]
    # Rings and a front that agree to 0.4 mm over 300 mm, on short edges.
    goals: dict[str, Any] = {f"r{k}": {"curve": _ring(0.05, LEVELS[k])["curve"]} for k in (0, 5, 10, 15)}
    goals["front"] = {"curve": _curve([[0, y, 0.0504] for y in np.linspace(0, 0.3, 4)])}
    goals["front"]["start"] = fine.point["id"][column]
    _, report = surface.subd_fit(fine, settings={"curves": goals, "tolerance_m": 1e-4})
    assert report["conflicts"]
    [warning] = _warned(report, "without meeting")
    assert "raise tolerance_m to that" in warning
    assert "by no more than about 0.4 mm" in warning
    _, report = surface.subd_fit(fine, settings={"curves": goals, "tolerance_m": 4e-4})
    assert report["warnings"] == []


def test_lips_that_close_are_no_fault() -> None:
    # A groove whose two sides lie on each other. Nothing passes through, so the report only asks to look.
    x = np.linspace(-0.06, 0.06, 13)
    cage = surface.subd_cage([[[a, b, -0.003 * np.exp(-((b / 0.01) ** 2))] for a in x] for b in x])
    ids = cage.point["id"].reshape(13, 13)
    goals = {
        f"row{k}": {"curve": _curve([[-0.06, y, z], [0, y, z], [0.06, y, z]]), "start": ids[k]}
        for k, y, z in ((0, -0.05, 0.0), (5, -0.001, 0.0), (6, 0.0, -0.02), (7, 0.001, 0.0), (12, 0.05, 0.0))
    }
    pulled, report = surface.subd_fit(cage, settings={"curves": goals, "tolerance_m": 1e-4})
    assert len(mesh.intersecting_faces(surface.subd_evaluate(pulled)[0])["crossing"]) == 0
    [warning] = _warned(report, "folded_face_ids")
    assert "closed lips and lids do that and are fine" in warning


def _arc(radius: float, y: float) -> dict[str, Any]:
    """A curve around the front, for seven points of a row."""
    points = [[radius * np.sin(a), y, radius * np.cos(a)] for a in np.arange(-3, 4) * TURN[1]]
    return _curve(points)


@pytest.mark.parametrize(("y", "radius"), [(0.2, 0.06), (0.2, 0.07), (0.27, 0.05)])
def test_a_line_goes_to_its_crossings_however_far_they_are(y: float, radius: float) -> None:
    cage = _tube()
    goals: dict[str, Any] = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    goals["front"] = {"curve": _curve([[0, 0, 0.05], [0, 0.15, 0.05], [0, 0.3, 0.05]])}
    # Row 5 was at 0.1. It goes higher, and some of the times 10 or 20 mm out, where the front does not reach.
    goals["row"] = {"curve": _arc(radius, y), "start": _ids(cage)[5, [21, 22, 23, 0, 1, 2, 3]]}
    pulled, report = surface.subd_fit(cage, settings={"curves": goals})
    assert _points(pulled)[5, 0, 1] == pytest.approx(y, abs=5e-3)
    steps = np.linalg.norm(np.diff(_points(pulled)[:, 0], axis=0), axis=1)
    assert steps.max() < 0.02 * 4
    assert report["folded_face_ids"] == []


def test_crossings_in_the_wrong_order_are_said_and_not_followed() -> None:
    cage = _tube()
    goals: dict[str, Any] = {f"r{k}": _ring(0.05, y) | {"start": _ids(cage)[k]} for k, y in ((0, 0.0), (15, 0.3))}
    goals |= {
        f"r{k}": {"curve": _arc(0.05, y), "start": _ids(cage)[k, [21, 22, 23, 0, 1, 2, 3]]}
        for k, y in ((5, 0.2), (10, 0.1))
    }
    goals["front"] = {"curve": _curve([[0, 0, 0.05], [0, 0.15, 0.05], [0, 0.3, 0.05]])}
    pulled, report = surface.subd_fit(cage, settings={"curves": goals})
    assert np.abs(_points(pulled)).max() < 0.5
    assert report["warnings"]


def test_lines_that_share_a_stretch_do_not_cross_there() -> None:
    cage = _tube()
    goals: dict[str, Any] = {"ring0": _ring(0.05, 0.0), "ring15": _ring(0.05, 0.3)}
    goals["front"] = {"curve": _curve([[0, 0, 0.05], [0, 0.15, 0.05], [0, 0.3, 0.05]])}
    # The middle third of the front once more, for a stretch that is shorter than its points have room.
    middle = _curve([[0, 0.12, 0.05], [0, 0.15, 0.05], [0, 0.18, 0.05]])
    goals["middle"] = {"curve": middle, "start": _ids(cage)[5:11, 0]}
    pulled, _ = surface.subd_fit(cage, settings={"curves": goals})
    # All of it is the same from below and from above.
    steps = np.diff(_points(pulled)[:, 0, 1])
    np.testing.assert_allclose(steps, steps[::-1], rtol=0.02)


def test_a_miss_smaller_than_curves_are_drawn_to_asks_for_tolerance() -> None:
    cage = _tube()
    zigzag = [[0, y, 0.05 + 2e-4 * (-1) ** k] for k, y in enumerate(np.linspace(0, 0.3, 61))]
    for tolerance, said in ((1e-5, True), (5e-4, False)):
        settings = {"curves": {"front": {"points": zigzag}}, "tolerance_m": tolerance}
        _, report = surface.subd_fit(cage, settings=settings)
        assert bool(_warned(report, "raise tolerance_m, or add an edge loop")) == said
        assert not _warned(report, "correct a curve")


def _hidden(cage: kata.Geometry, faces: Callable[[NDArray[Any]], NDArray[Any]]) -> kata.Geometry:
    """The surface of a cage as a reference, without the parts where `faces` says no."""
    skin = surface.subd_evaluate(cage)[0]
    middle = skin.point["position"][skin.corner["point"]].reshape(-1, 4, 3).mean(1)
    part: kata.Geometry = mesh.extract_faces(skin, faces=skin.face["id"][faces(middle)].tolist())[0]
    return part


def _wide(points: NDArray[Any]) -> NDArray[Any]:
    """The tube as a wider one with a waist, and a third larger."""
    bulge = 1.25 - 0.25 * np.cos(points[..., 1:2] * 2 * np.pi / 0.3)
    wide: NDArray[Any] = points * np.concatenate([bulge, np.ones_like(bulge), bulge], axis=-1) * 4 / 3
    return wide


def test_the_start_goes_on_where_the_target_ends() -> None:
    cage = _tube()
    whole = cage.replace(point={"position": _wide(cage.point["position"]).astype(np.float32)})
    target = _hidden(whole, lambda middle: middle[:, 1] < 0.26)
    curves = _lifted(cage, _wide, (0, 6))
    settings = {"backend": "cpu", "curves": curves, "mirror": True}
    laid, report = surface.subd_fit(cage, target, settings=settings)
    assert report["regions"]["unmarked"]["max_m"] < 1.5e-3
    assert report["regions"]["unmarked"]["beside"] > 100
    # The rows above it keep their distance instead of crowding at its border, and their width follows from below.
    rows = _points(laid)
    np.testing.assert_allclose(np.diff(rows[8:, 0, 1]), 0.02 * 4 / 3, rtol=0.25)
    assert np.hypot(rows[-1, :, 0], rows[-1, :, 2]).min() > 0.05
    # Every place without a counterpart is left out of the distances and stays open.
    shown = surface.subd_measure(laid, target, start=cage, settings=settings)
    assert max(abs(place["off_m"]) for place in shown["off"]) < 1.5e-3
    parts = shown["drawing"]
    assert parts["surface"].point["position"][:, 1].max() < 0.27
    assert parts["beside"].point["position"][:, 1].max() > 0.3
    # It has no value to be taken for a good one, and is drawn gray.
    assert "fit" not in parts["beside"].point
    colors = np.asarray(kata.render(parts, look=shown["look"], size=(40, 40)).images["color"].pixels)[..., :3].astype(
        int
    )
    assert np.any(np.ptp(colors[4:10], axis=-1) < 4)


def _wall(x: float, *, facing: bool = True) -> kata.Geometry:
    """A sheet of nine by nine points across x, looking towards +x or away."""
    rows = [[[x, 0.001 * (j - 4), 0.001 * (i - 4)] for j in range(9)] for i in range(9)]
    wall: kata.Geometry = surface.subd_cage(rows[::-1] if facing else rows)
    return wall


def test_a_wall_goes_to_its_own_side_and_not_to_the_neighbor() -> None:
    # The own side lies a millimetre behind, the next finger 0.4 mm ahead, all over.
    target, _ = mesh.combine(own=_wall(-0.001), other=_wall(0.0004, facing=False))
    laid, _ = surface.subd_fit(_wall(0.0), target, settings={"backend": "cpu"})
    np.testing.assert_allclose(laid.point["position"][:, 0], -0.001, atol=1e-5)
    # A neighbor of the cage itself, already there, keeps the place on it.
    pair, _ = mesh.combine(a=_wall(0.0), b=_wall(0.0021, facing=False))
    goal, _ = mesh.combine(a=_wall(0.001), b=_wall(0.0021, facing=False))
    laid, _ = surface.subd_fit(pair, goal, settings={"backend": "cpu"})
    np.testing.assert_allclose(laid.point["position"][:81, 0], 0.001, atol=1e-5)


def test_a_target_that_looks_inwards_is_refused() -> None:
    cage = _tube()
    target = surface.subd_evaluate(cage.replace(point={"position": cage.point["position"] * np.float32(1.04)}))[0]
    turned = mesh.flip_faces(target)[0]
    with pytest.raises(ValueError, match=r"look the other way than those of the cage .* mesh\.flip_faces"):
        surface.subd_fit(cage, turned, settings={"backend": "cpu"})
    laid, _ = surface.subd_fit(cage, mesh.flip_faces(turned)[0], settings={"backend": "cpu"})
    assert np.hypot(*_points(laid)[8, :, ::2].T).mean() == pytest.approx(0.052, abs=1e-3)
    # Turned over in part, that part is left out and said.
    half = mesh.flip_faces(target, faces=target.face["id"][: len(target.face["id"]) * 2 // 5].tolist())[0]
    _, report = surface.subd_fit(cage, half, settings={"backend": "cpu"})
    assert _warned(report, "only faces of the target beside it that look the other way")


def test_a_target_of_another_size_is_said_and_no_curve_is_blamed() -> None:
    cage = _tube()
    curves = _lifted(cage, lambda points: points, (0, 5, 10, 15))
    right = surface.subd_evaluate(cage)[0]
    for size, shift in ((1.3, 0), (1, 0.02), (1000, 0)):
        moved = right.point["position"].astype(float) * size + np.array([0, 0, shift])
        wrong = right.replace(point={"position": moved.astype(np.float32)})
        for report in (
            surface.subd_fit(cage, wrong, settings={"backend": "cpu", "curves": curves})[1],
            surface.subd_measure(cage, wrong, start=cage, settings={"backend": "cpu", "curves": curves}),
        ):
            assert _warned(report, "or more off it, so the surface follows neither")
            assert not _warned(report, "does not reach")
            # Three parts of the surface, and not one part three times.
            for one, two in itertools.combinations([np.array(place["at_m"]) for place in report["off"]], 2):
                assert np.linalg.norm(one - two) > 0.04
    _, report = surface.subd_fit(cage, right, settings={"backend": "cpu", "curves": curves})
    assert report["warnings"] == []


def test_one_tight_spot_does_not_hold_back_the_rest() -> None:
    # A few points crowd in one corner, where the target is crumpled. All of it lies 12 mm higher.
    line = np.concatenate(
        [np.linspace(-0.06, -0.04, 5), np.linspace(-0.0355, -0.0345, 6), np.linspace(-0.03, 0.06, 19)]
    )
    cage = surface.subd_cage([[[x, y, 0.0] for x in line] for y in line])

    def height(x: float, y: float) -> float:
        near = np.exp(-((x + 0.035) ** 2 + (y + 0.035) ** 2) / 0.002**2)
        return float(0.012 + 0.004 * near * np.sin((x + y) / 0.0008))

    fine = np.unique(np.concatenate([np.linspace(-0.08, 0.08, 81), np.linspace(-0.042, -0.028, 141)]))
    target = surface.subd_cage([[[x, y, height(x, y)] for x in fine] for y in fine])
    laid, report = surface.subd_fit(cage, target, settings={"backend": "cpu"})
    points = cage.point["position"]
    away = np.hypot(points[:, 0] + 0.035, points[:, 1] + 0.035) > 0.03
    np.testing.assert_allclose(laid.point["position"][away, 2], 0.012, atol=1e-4)
    [warning] = _warned(
        report, "stopped short of the target where its faces would have turned over or crossed: unmarked near (-"
    )
    assert "or free that region" in warning
    assert np.hypot(report["off"][0]["at_m"][0] + 0.035, report["off"][0]["at_m"][1] + 0.035) < 0.015


def test_curves_lead_a_cage_past_what_is_nearer() -> None:
    cage = _tube(0.03)

    def bent(points: NDArray[Any]) -> NDArray[Any]:
        """The upper end leans over by 9 cm."""
        lean = 0.09 * (np.clip(points[..., 1:2] / 0.3, 0, 1) ** 2)
        moved: NDArray[Any] = points + lean * np.array([1, 0, 0])
        return moved

    own = cage.replace(point={"position": bent(cage.point["position"]).astype(np.float32)})
    # Another one stands where the start does, a little thinner.
    target, _ = mesh.combine(own=own, other=_tube(0.028))
    curves = {
        name: {"curve": _curve(bent(_points(cage))[:, column])}
        for name, column in (("front", 0), ("back", 12), ("side.L", 6), ("side.R", 18))
    }
    settings = {"backend": "cpu", "curves": curves, "tolerance_m": 1e-3}
    laid, report = surface.subd_fit(cage, surface.subd_evaluate(target)[0], settings=settings)
    np.testing.assert_allclose(_points(laid)[-1].mean(0), [0.09, 0.3, 0], atol=2e-3)
    assert report["regions"]["unmarked"]["max_m"] < 1e-3


def test_a_far_target_is_reached_and_sizes_the_start() -> None:
    cage = _tube()
    # Rings at the lower end only, a third of the way up. The rest is six times as wide as the start.
    points = cage.point["position"].astype(float) * 0.8
    flare = 1 + 1.6 * np.clip((points[:, 1:2] - 0.08) / 0.16, 0, 1) ** 2
    points *= np.concatenate([flare, np.ones_like(flare), flare], axis=1)
    target = surface.subd_evaluate(cage.replace(point={"position": points.astype(np.float32)}))[0]
    settings = {"backend": "cpu", "curves": _lifted(cage, lambda ring: ring * 0.8, (0, 5))}
    laid, report = surface.subd_fit(cage, target, settings=settings)
    assert report["whole"]["size"] == pytest.approx(0.8, abs=0.01)
    np.testing.assert_allclose(np.hypot(*_points(laid)[-1, :, ::2].T), 0.104, atol=0.025)
    assert report["regions"]["unmarked"]["mean_m"] < 2e-4
    assert report["warnings"] == []
    # Without the target the rest of the cage is none of their business.
    _, report = surface.subd_fit(cage, settings=settings)
    assert report["whole"]["kept"] == "the curves only cover a part of it"


def test_a_finger_does_not_go_to_the_next_one() -> None:
    cage, other = _tube(0.03), _tube(0.03)
    pair, _ = mesh.combine(
        a=cage, b=other.replace(point={"position": other.point["position"] + np.array([0.07, 0, 0], dtype=np.float32)})
    )
    # Both are to be thinner, so that the nearest skin for the side of one is the next one.
    thin = pair.point["position"] - np.where(pair.point["position"][:, :1] > 0.035, 0.07, 0) * np.array([1, 0, 0])
    thin = thin * [0.5, 1, 0.5] + np.where(pair.point["position"][:, :1] > 0.035, 0.045, 0) * np.array([1, 0, 0])
    goal = pair.replace(point={"position": thin.astype(np.float32)})
    laid, _ = surface.subd_fit(pair, surface.subd_evaluate(goal)[0], settings={"backend": "cpu"})
    count = len(cage.point["id"])
    for part in (slice(count), slice(count, None)):
        points = laid.point["position"][part]
        assert np.ptp(points[:, 0]) < 0.036
        np.testing.assert_allclose(np.ptp(points[:, 0]), np.ptp(points[:, 2]), atol=4e-3)


def test_curves_read_off_a_cage_pull_the_start_to_it() -> None:
    cage = _tube()
    whole = cage.replace(point={"position": _wide(cage.point["position"]).astype(np.float32)})
    drawn = {**_lifted(cage, _wide, (0,)), "front": {"curve": _curve(_wide(_points(cage))[:, 0])}}
    settings = {"backend": "cpu", "curves": drawn, "mirror": True}
    laid, _ = surface.subd_fit(cage, surface.subd_evaluate(whole)[0], settings=settings)
    alone, _ = surface.subd_fit(cage, settings=settings)
    found = surface.subd_curves(laid, start=cage, settings=settings)
    assert {name: found["curves"][name] for name in drawn} == drawn
    plain = json.loads(json.dumps(found["curves"], default=lambda ids: ids.tolist()))
    again, _ = surface.subd_fit(cage, settings={**settings, "curves": plain})
    limit = [surface.subd_evaluate(one)[0].point["position"] for one in (laid, again, alone)]
    off = np.linalg.norm(limit[1] - limit[0], axis=1).max()
    assert off < 1.5e-3 < np.linalg.norm(limit[2] - limit[0], axis=1).max() / 3
    assert found["max_m"] < 1.5e-3
    assert found["warnings"] == []
    # As few as that takes, of the 29 there are.
    assert len(found["curves"]) < 15
    for name, spec in found["curves"].items():
        if name not in drawn:
            assert spec["start"]
            assert "side.R" not in name
            if f"region/{name}" not in cage.edge:
                assert name == f"{spec['start'][0]}-{spec['start'][1]}"
                columns = [cage.point["id"].tolist().index(point) % 24 for point in spec["start"]]
                assert max(columns) <= 12
    assert found["tolerance_m"] == pytest.approx(0.05 * 0.0215, rel=0.2)
    assert all(spec["tolerance_m"] < 1.5e-3 for name, spec in found["curves"].items() if name not in drawn)
    assert found["added"] == [name for name in found["curves"] if name not in drawn]
    assert found["nearest"] in found["curves"]
    # A curve that says something else than the cage is left alone, and named, instead of everything around it added.
    other = {**drawn, "front": {"curve": _curve(_wide(_points(cage))[:, 0] + [0, 0, 0.006])}}
    odd = surface.subd_curves(laid, start=cage, settings={**settings, "curves": other})
    assert odd["max_m"] > 4e-3
    assert odd["nearest"] == "front"
    assert odd["at_m"][2] > 0.05
    assert len(odd["warnings"]) == 1
    assert re.search(r"not give this cage again: .*; front from settings lies about [67] mm off", odd["warnings"][0])
    # With a finer tolerance there are more of them, and each holds to it.
    fine = surface.subd_curves(laid, start=cage, settings=settings, tolerance_m=2e-4)
    assert len(fine["curves"]) > len(found["curves"])
    assert fine["max_m"] < found["max_m"]
    # A wrong one is named among the right ones that cross it, whose names come first.
    rows = surface.subd_evaluate(laid, level=1)[0].point["position"][: len(laid.point["id"])].reshape(16, -1, 3)
    right = {
        f"a{k}": {"curve": _curve(row, closed=True), "start": ids}
        for k, (row, ids) in enumerate(zip(rows, _ids(cage), strict=True))
    }
    crossed = surface.subd_curves(laid, start=cage, settings={**settings, "curves": {**right, **other}})
    assert re.search(r"does not give this cage again: .*; front from settings lies", crossed["warnings"][0])


def _pocket(deep: float, push: float) -> kata.Geometry:
    """A sheet with a pocket behind it whose two rims touch, so that a line down the middle passes the slit twice."""
    lower = [[-0.05, 0], [-0.03, 0], [-0.015, 0], [0.00625, 0.0025], [-0.01, -0.01], [-0.02, -0.025], [-0.02, -0.04]]
    lower.append([-0.01, -deep])
    down = [*lower, [0, -deep - 0.005], *([-y, z] for y, z in reversed(lower))]
    across = np.linspace(-0.03, 0.03, 7)
    sheet: kata.Geometry = surface.subd_cage(
        [[[x, y + push * (1 - (x / 0.05) ** 2), z] for x in across] for y, z in down]
    )
    return sheet


def test_lines_through_a_closed_slit_come_back() -> None:
    start, goal = _pocket(0.05, 0.0), _pocket(0.065, 0.004)
    skin = surface.subd_evaluate(start)[0].point["position"]
    assert np.linalg.norm(skin[3 * 7 + 3] - skin[13 * 7 + 3]) < 1e-6
    found = surface.subd_curves(goal, start=start, tolerance_m=2e-4)
    assert found["warnings"] == []
    again, _ = surface.subd_fit(start, settings={"curves": found["curves"]})
    off = [surface.subd_evaluate(one)[0].point["position"] for one in (goal, again)]
    assert np.linalg.norm(off[1] - off[0], axis=1).max() < 5e-4


def test_one_line_is_read_as_it_lies() -> None:
    cage = _tube()
    whole = cage.replace(point={"position": _wide(cage.point["position"]).astype(np.float32)})
    found = surface.subd_curves(whole, ["ring5", "side.L"])
    assert set(found["curves"]) == {"ring5", "side.L"}
    skin = surface.subd_evaluate(whole)[0].point["position"]
    ring = skin[_rows(cage, 5)]
    read = surface.curve_sample(found["curves"]["ring5"]["curve"], count=3000)["samples"]
    gaps = np.linalg.norm(ring[:, None] - np.array([sample["point"] for sample in read]), axis=2).min(1)
    assert gaps.max() < 5e-4
    # A whole line of the name comes back, however many there are to choose from.
    assert set(surface.subd_curves(whole)["curves"]) == {key[7:] for key in cage.edge if key.startswith("region/")}
    with pytest.raises(ValueError, match="no edge region 'ring6'"):
        surface.subd_curves(whole, ["ring6"])
    with pytest.raises(ValueError, match="start must have the same cage point IDs"):
        surface.subd_curves(whole, start=surface.subd_cage(LEVELS[:, None, None] * np.ones((16, 3, 3))))


def _rows(cage: kata.Geometry, row: int) -> NDArray[np.intp]:
    skin = surface.subd_evaluate(cage)[0].point["id"].tolist()
    return np.array([skin.index(point) for point in _ids(cage)[row].tolist()])


def test_the_target_is_only_looked_at_when_measured() -> None:
    cage = _tube()
    settings = {"backend": "cpu", "curves": _lifted(cage, lambda points: points, (0, 5, 10, 15))}
    target = surface.subd_evaluate(
        cage.replace(point={"position": cage.point["position"] * np.array([1.02, 1, 1.02], dtype=np.float32)})
    )
    shown = surface.subd_measure(cage, target[0], start=cage, settings=settings)
    assert shown["curves"] == surface.subd_measure(cage, start=cage, settings=settings)["curves"]
    # It lies a millimetre inside all over, in metres on the picture, with the curves plain.
    fits = {name: geometry.point["fit"] for name, geometry in shown["drawing"].items()}
    np.testing.assert_allclose(fits.pop("surface"), -1e-3, atol=3e-4)
    assert all(not np.any(fit) for fit in fits.values())
    assert all(place["off_m"] < 0 for place in shown["off"])
    low, high = shown["look"]["range"]
    assert low == -high < -1e-3


def test_points_are_places_the_surface_passes() -> None:
    cage = _tube()
    corners = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = [[0.06 * np.sin(a), 0.1, 0.06 * np.cos(a)] for a in corners]
    goals = _lifted(cage, lambda points: points, (0, 10, 15)) | {
        "ring5": {"points": [*ring, ring[0]], "tolerance_m": 2e-4}
    }
    pulled, report = surface.subd_fit(cage, settings={"curves": goals})
    skin = surface.subd_evaluate(pulled)[0].point["position"][_rows(cage, 5)]
    np.testing.assert_allclose(np.hypot(skin[:, 0], skin[:, 2]), 0.06, atol=6e-4)
    assert 0 <= float(report["curves"]["ring5"]["control"]) < 8
    # The same places as the controls of a closed curve lie outside it.
    inside = {
        "order": [f"c{i}" for i in range(8)],
        "controls": {f"c{i}": p for i, p in enumerate(ring)},
        "closed": True,
    }
    sample = surface.curve_sample(inside, count=16)["samples"][0]["point"]
    assert np.hypot(sample[0], sample[2]) < 0.055


def test_a_dent_between_curves_that_disagree_is_said() -> None:
    cage = _tube()

    def off(row: int) -> float:
        return 1 + 0.03 * (row == 8)

    goals = {}
    for row in range(16):
        points = _points(cage)[row, ::2] * [off(row), 1, off(row)]
        goals[f"r{row}"] = {"curve": _curve(points, closed=True), "start": _ids(cage)[row], "tolerance_m": 1e-4}
    _, report = surface.subd_fit(cage, settings={"curves": goals})
    assert report["warnings"] == []
    assert report["waves"]
    assert all(wave["nearest"] in ("r7", "r8", "r9") and wave["deg"] > 2 for wave in report["waves"])
    assert report["waves"][0]["nearest"] == "r8"
    # A tube that widens evenly bends as well, and waves nowhere.
    _, report = surface.subd_fit(cage, settings={"curves": _lifted(cage, _wide, tuple(range(16)))})
    assert report["waves"] == []


def test_a_new_part_through_an_old_crossing_is_new() -> None:
    # Two sheets cross on the start. A third one comes through at the same faces of the first.
    flat = surface.subd_cage([[[x, y, 0.0] for x in range(7)] for y in range(7)])
    turned = flat.replace(
        point={"position": flat.point["position"][:, [0, 2, 1]] + np.array([0, 3.37, -2.6], np.float32)}
    )
    third = turned.replace(point={"position": turned.point["position"] + np.array([0, 0.2, 8], np.float32)})
    cage, _ = mesh.combine(a=flat, b=turned, c=third)
    ids = cage.point["id"].reshape(3, 7, 7)
    place = cage.point["position"].reshape(3, 7, 7, 3).astype(float)
    curves = {
        f"r{row}": {"curve": _curve(place[2, row, [0, 3, 6]] - [0, 0, 8]), "start": ids[2, row]} for row in (0, 3, 6)
    }
    settings = {"curves": curves, "fixed": ids[:2].ravel().tolist()}
    _, report = surface.subd_fit(cage, settings=settings)
    found = {tuple(crossing["between"]): crossing["on_start"] for crossing in report["crossings"]}
    assert found["a", "b"]
    assert not found["a", "c"]


def test_the_report_tells_new_crossings_from_old_ones() -> None:
    inner, outer = _tube(0.05), _tube(0.052)
    tilted = outer.point["position"] + np.array([0, 0, 0.01], dtype=np.float32) * (
        outer.point["position"][:, 1:2] < 0.05
    )
    cage, _ = mesh.combine(inner=inner, outer=outer.replace(point={"position": tilted.astype(np.float32)}))
    ids = cage.point["id"][: len(inner.point["id"])].reshape(len(LEVELS), len(TURN))
    goals = {
        f"r{row}": {**_ring(radius, LEVELS[row]), "start": ids[row]}
        for row, radius in ((0, 0.05), (6, 0.05), (11, 0.06), (15, 0.05))
    }
    _, report = surface.subd_fit(cage, settings={"curves": goals, "size": 1.0})
    found = {crossing["on_start"]: crossing for crossing in report["crossings"]}
    assert set(found) == {True, False}
    assert not report["crossings"][0]["on_start"]
    assert all(crossing["between"] == ["inner", "outer"] for crossing in found.values())
    assert found[True]["at_m"][1] < 0.08
    assert found[False]["at_m"][1] > 0.12
    [warning] = _warned(report, "passes through itself")
    assert "inner through outer" in warning


def test_lines_that_end_on_the_wrong_row_are_named_and_not_the_row() -> None:
    cage = _tube()
    ids = _ids(cage)
    goals: dict[str, Any] = {name: _ring(0.05, y) for name, y in (("ring0", 0.0), ("ring5", 0.1), ("ring15", 0.3))}
    goals["above"] = {**_ring(0.05, LEVELS[7]), "start": ids[7]}

    def upwards(first: float) -> dict[str, Any]:
        """Six columns of the start from row 5 upwards, drawn from another height."""
        places = {column: _points(cage)[0, column] for column in range(0, 24, 4)}
        return {
            f"up{column}": {"curve": _curve([[x, y, z] for y in (first, 0.17, 0.2)]), "start": ids[5:11, column]}
            for column, (x, _, z) in places.items()
        }

    _, report = surface.subd_fit(cage, settings={"curves": goals | upwards(LEVELS[7])})
    assert {name for clash in report["conflicts"] for name in clash["curves"]} >= {"ring5", "up0", "up20"}
    [warning] = [word for word in report["warnings"] if "ring5" in word]
    assert warning.startswith("on the start these lines end on ring5, but their curves end on above: up0, up12, ")
    assert not _warned(report, "does not reach up")
    # Drawn up to where they belong there is nothing to say.
    _, report = surface.subd_fit(cage, settings={"curves": goals | upwards(LEVELS[5])})
    assert not _warned(report, "end on")


def test_a_smaller_character_needs_no_word() -> None:
    cage = _tube()
    _, report = surface.subd_fit(cage, settings={"curves": _lifted(cage, lambda points: points * 0.6, (0, 5, 10, 15))})
    assert report["whole"]["size"] == pytest.approx(0.6, abs=0.01)
    assert report["warnings"] == []


def test_curves_that_changed_sides_are_named_together() -> None:
    cage = _tube()
    # Ring 6 comes to lie below ring 5, which stays. Everything else is where it was.
    goals = _lifted(cage, lambda points: points, (0, 5, 12, 15))
    goals["r6"] = {**_ring(0.05, LEVELS[5] - 0.004), "start": _ids(cage)[6]}
    _, report = surface.subd_fit(cage, settings={"curves": goals, "tolerance_m": 2e-4})
    [warning] = _warned(report, "changed sides")
    assert "r5 at p" in warning
    assert "r6 at p" in warning
    assert "(by about 4 mm)" in warning
    # Close together, but in order, they leave each other in peace.
    goals["r6"] = {**_ring(0.05, LEVELS[5] + 0.004), "start": _ids(cage)[6]}
    _, report = surface.subd_fit(cage, settings={"curves": goals, "tolerance_m": 2e-4})
    assert not _warned(report, "changed sides")
    # A strip that its columns roll into a tube turns them around, and nothing passes anything.
    strip = surface.subd_cage([[[x, y, 0] for x in range(9)] for y in range(5)])
    turn = np.radians(32) * np.arange(9)
    columns = {
        f"c{x}": {
            "points": [[1.8 * np.sin(turn[x]), y, 1.8 * (1 - np.cos(turn[x]))] for y in range(5)],
            "start": strip.point["id"].reshape(5, 9)[:, x],
            "tolerance_m": 0.05,
        }
        for x in range(9)
    }
    _, report = surface.subd_fit(strip, settings={"curves": columns})
    assert max(stats["max_m"] for stats in report["curves"].values()) < 0.06
    assert not _warned(report, "changed sides")


def test_one_wrong_number_in_a_curve_is_named() -> None:
    cage = _tube()
    goals = _lifted(cage, _wide, (0, 5, 10, 15))
    front = _wide(_points(cage))[::2, 0]
    goals["front"] = {"curve": _curve(front)}
    _, report = surface.subd_fit(cage, settings={"curves": goals})
    assert not _warned(report, "stands out")
    for out in ([0, 0, 0.02], [0, 0, -0.02]):
        for given in ("curve", "points"):
            wrong = front.copy()
            wrong[4] += out
            goals["front"] = {"curve": _curve(wrong)} if given == "curve" else {"points": wrong.tolist()}
            _, report = surface.subd_fit(cage, settings={"curves": goals})
            [warning] = _warned(report, "a control stands out of the line of those beside it")
            assert f"{'p4' if given == 'curve' else '4'} of front near (0, " in warning
            assert "check that number" in warning


@pytest.mark.parametrize("other", ["a.whole", "z.whole"])
def test_a_freed_region_stays_free_under_another_one(other: str) -> None:
    cage = _tube()
    low = cage.point["position"][cage.corner["point"]].reshape(-1, 4, 3)[..., 1].max(1) < 0.1
    named = cage.replace(face={f"region/{other}": np.ones(len(low), dtype=bool), "region/low": low})
    target = surface.subd_evaluate(
        cage.replace(point={"position": cage.point["position"] * np.array([1.2, 1, 1.2], np.float32)})
    )
    settings = {"backend": "cpu", "regions": {"low": {"weight": 0}}}
    laid, report = surface.subd_fit(named, target[0], settings=settings)
    width = np.hypot(_points(laid)[..., 0], _points(laid)[..., 2]).mean(1)
    assert width[0] < 0.0575
    assert width[-1] > 0.0595
    assert "low" in report["regions"]


def _below(level: float, middle: NDArray[Any]) -> NDArray[Any]:
    below: NDArray[Any] = middle[:, 1] < level
    return below


def test_a_ridge_where_the_target_ends_is_said() -> None:
    cage = _tube()
    # The lower half has a target, which flares at its end, as a neck does under the hair. The upper end stays.
    points = cage.point["position"].astype(float)
    flare = 1 + 3 * np.clip((points[:, 1:2] - 0.15) / 0.05, 0, None)
    points *= np.concatenate([flare, np.ones_like(flare), flare], axis=1)
    flared = cage.replace(point={"position": points.astype(np.float32)})
    curves = _lifted(cage, lambda ring: ring, (0, 4, 15))
    settings = {"backend": "cpu", "curves": curves, "size": 1.0}
    for level in (0.18, 0.13):
        target = _hidden(flared, partial(_below, level))
        _, report = surface.subd_fit(cage, target, settings=settings)
        words = _warned(report, "bends where the target ends, for that goes another way than the start")
        assert len(words) == (level == 0.18)


def test_a_surface_that_is_near_but_faces_elsewhere_is_said() -> None:
    cage = _tube()
    points = cage.point["position"]
    ripple = 1 + 0.04 * np.sin(points[:, 1:2] * 2 * np.pi / 0.06) * (points[:, 1:2] > 0.15)
    target = surface.subd_evaluate(
        cage.replace(point={"position": (points * [1, 0, 1] * ripple + points * [0, 1, 0])})
    )[0]
    settings = {"backend": "cpu", "curves": _lifted(cage, lambda points: points, (0, 15))}
    shown = surface.subd_measure(cage, target, start=cage, settings=settings)
    assert max(abs(place["off_m"]) for place in shown["off"]) < 2.4e-3
    assert shown["turned"][0]["deg"] > 6
    assert all(place["at_m"][1] > 0.13 for place in shown["turned"])
    turn = shown["drawing"]["surface"].point["turn"]
    height = shown["drawing"]["surface"].point["position"][:, 1]
    # The flat faces of the target differ by themselves, by half the angle between two of them.
    assert turn[height < 0.12].max() < 2
    assert turn.max() > 6
    look = {**shown["look"], "attribute": "turn", "range": [-12, 12]}
    colors = np.asarray(kata.render(shown["drawing"], look=look, size=(32, 32)).images["color"].pixels)
    assert len(np.unique(colors.reshape(-1, colors.shape[-1]), axis=0)) > 3


def test_half_a_curve_takes_the_half_of_its_line() -> None:
    cage = _tube()
    whole = {name: _ring(0.06, y) for name, y in (("ring0", 0.0), ("ring5", 0.1), ("ring15", 0.3))}
    wanted, _ = surface.subd_fit(cage, settings={"curves": whole, "mirror": True})
    half = {}
    for name, y in (("ring0", 0.0), ("ring5", 0.1), ("ring15", 0.3)):
        # The names stand for whole rings, and each curve is one side of them, from the front to the back.
        half[name] = {"curve": _curve([[0.06 * np.sin(a), y, 0.06 * np.cos(a)] for a in np.linspace(0, np.pi, 9)])}
        half[name]["curve"]["controls"]["p0"][0] = half[name]["curve"]["controls"]["p8"][0] = 0.0
    pulled, report = surface.subd_fit(cage, settings={"curves": half, "mirror": True})
    assert report["warnings"] == []
    np.testing.assert_allclose(_points(pulled), _points(wanted), atol=1e-3)
    with pytest.raises(ValueError, match="its start closes into a loop, but it is open"):
        surface.subd_fit(cage, settings={"curves": half})
    # A curve across the middle keeps the whole of an open line.
    edges = np.zeros(len(cage.edge["point"]), dtype=bool)
    across = {int(row) for row in np.flatnonzero(np.isin(cage.point["id"], _ids(cage)[8, [21, 22, 23, 0, 1, 2, 3]]))}
    edges[[k for k, ends in enumerate(cage.edge["point"].tolist()) if set(ends) <= across]] = True
    named = cage.replace(edge={"region/brow": edges})
    wide = {**whole, "brow": {"curve": _arc(0.06, LEVELS[8])}}
    pulled, report = surface.subd_fit(named, settings={"curves": wide, "mirror": True})
    assert report["warnings"] == []
    np.testing.assert_allclose(np.hypot(*_points(pulled)[8, [21, 0, 3], ::2].T), 0.06, atol=1.5e-3)


def test_the_shapes_of_a_cage_follow_its_pull() -> None:
    left, right = _tube(0.03), _tube(0.03)
    lean = np.zeros_like(left.point["position"])
    lean[:, 0] = 0.02 * left.point["position"][:, 1] / 0.3
    left = left.replace(point={"morph/lean": lean})
    right = right.replace(
        point={"position": right.point["position"] + np.array([0.1, 0, 0], dtype=np.float32), "morph/lean": 0 * lean}
    )
    cage, _ = mesh.combine(left=left, right=right)
    count = len(left.point["id"])
    ids = cage.point["id"].reshape(2, len(LEVELS), len(TURN))
    rest = cage.point["position"].reshape(2, len(LEVELS), len(TURN), 3).astype(float)

    def goals(size: float, gap: float) -> dict[str, Any]:
        place = {}
        for side, shift in ((0, 0.0), (1, gap - 0.1 * size)):
            for row in (0, 5, 10, 15):
                points = rest[side, row, ::2] * size + [shift, 0, 0]
                place[f"{side}{row}"] = {"curve": _curve(points, closed=True), "start": ids[side, row]}
        return place

    # A shape is as much larger as the cage, and leans no further into the one beside it.
    larger, report = surface.subd_fit(cage, settings={"curves": goals(2.0, 0.2)})
    np.testing.assert_allclose(larger.point["morph/lean"][:count], 2 * lean, atol=1.5e-3)
    assert report["morphs"] == {"lean": {"crossings": []}}
    assert report["warnings"] == []
    kept, report = surface.subd_fit(cage, settings={"curves": goals(2.0, 0.2), "keep_morphs": True})
    np.testing.assert_array_equal(kept.point["morph/lean"][:count], lean)
    np.testing.assert_array_equal(kept.point["position"], larger.point["position"])
    assert "morphs" not in report
    # With the other tube nearer it leans into it.
    _, report = surface.subd_fit(cage, settings={"curves": goals(1.0, 0.07)})
    assert report["crossings"] == []
    [crossing] = report["morphs"]["lean"]["crossings"]
    assert crossing["between"] == ["left", "right"]
    assert crossing["at_m"][1] > 0.12
    assert _warned(report, "do not on the start: lean (left through right, near (")
    # Not where the shape does so on the start.
    near = goals(1.0, 0.07)
    touching = surface.subd_fit(cage, settings={"curves": near})[0]
    _, report = surface.subd_fit(touching, settings={"curves": near})
    assert report["morphs"] == {"lean": {"crossings": []}}


def _sheet(
    height: Callable[[float, float], float], xs: NDArray[Any], ys: NDArray[Any], *, flip: bool = False
) -> kata.Geometry:
    """A grid sheet over xs by ys at z = height(x, y), facing +z unless flipped."""
    rows = [[[float(x), float(y), float(height(float(x), float(y)))] for x in xs] for y in ys]
    sheet: kata.Geometry = surface.subd_cage(rows[::-1] if flip else rows)
    return sheet


def test_a_ridge_on_a_thin_layer_is_not_flattened_by_the_far_side() -> None:
    xs = np.linspace(-0.008, 0.008, 9)
    ys = np.linspace(-0.008, 0.008, 17)
    cage = _sheet(lambda _x, y: 0.002 + 0.002 * np.exp(-((y / 0.002) ** 2)), xs, ys)
    # Wings match at z = 2 mm; under the ridge an intervening back-facing wall hides a far-side front-facing wall.
    target, _ = mesh.combine(
        pos=_sheet(lambda _x, _y: 0.002, xs, np.linspace(0.004, 0.008, 5)),
        neg=_sheet(lambda _x, _y: 0.002, xs, np.linspace(-0.008, -0.004, 5)),
        mid=_sheet(lambda _x, _y: 0.0012, xs, np.linspace(-0.003, 0.003, 7), flip=True),
        far=_sheet(lambda _x, _y: 0.0002, xs, np.linspace(-0.003, 0.003, 7)),
    )
    laid, _ = surface.subd_fit(cage, target, settings={"backend": "cpu"})
    ridge = np.abs(laid.point["position"][:, 1]) < 1e-4
    assert laid.point["position"][ridge, 2].min() > 0.0035
    # A small lump on an outer wall still pulls to its target even when the opposite-facing inner fold is nearer.
    outer = _sheet(lambda x, y: 0.0005 + 0.0009 * np.exp(-((x**2 + y**2) / 0.0025**2)), xs, xs)
    inner = _sheet(lambda _x, _y: 0.00005, np.linspace(-0.003, 0.003, 5), np.linspace(-0.003, 0.003, 5), flip=True)
    pair, _ = mesh.combine(outer=outer, inner=inner)
    laid, _ = surface.subd_fit(pair, _sheet(lambda _x, _y: 0.0, xs, xs), settings={"backend": "cpu"})
    assert laid.point["position"][: len(outer.point["id"]), 2].max() < 2e-4


def test_an_unsettled_pull_asks_for_more_iterations() -> None:
    cage = _tube()
    target = surface.subd_evaluate(
        cage.replace(point={"position": cage.point["position"] * np.array([1.4, 1, 1.4], dtype=np.float32)})
    )[0]
    _, report = surface.subd_fit(
        cage, target, settings={"backend": "cpu", "stages": [{"level": 1, "iterations": 1, "step_m": 0.002}]}
    )
    [warning] = _warned(report, "is not there yet")
    assert "give the last stage more iterations" in warning
    _, settled = surface.subd_fit(cage, target, settings={"backend": "cpu"})
    assert not _warned(settled, "is not there yet")


def test_mirror_keeps_the_rows_beside_the_middle_on_their_own_sides() -> None:
    cage = _sheet(lambda _x, _y: 0.0, np.arange(-3, 4) * 0.01, np.arange(-2, 3) * 0.01)
    row = cage.point["id"].reshape(5, 7)[:, 4]
    near = {"start": row, "points": [[0.0001, -0.02, 0], [0.0001, 0.02, 0]]}
    pulled, report = surface.subd_fit(cage, settings={"mirror": True, "curves": {"near": near}})
    x = pulled.point["position"].reshape(5, 7, 3)[:, :, 0]
    assert (x[:, 4] > 0).all()
    np.testing.assert_array_equal(x, -x[:, ::-1])
    guide = report["curves"]["near"]
    assert guide["max_m"] < guide["tolerance_m"]
    assert report["folded_face_ids"] == []


def test_mirror_keeps_a_narrow_valley_from_folding_at_the_middle() -> None:
    ys = np.linspace(-0.01, 0.01, 5)
    cage = _sheet(lambda x, _y: 0.5 * abs(x), np.arange(-3, 4) * 0.006, ys)
    xs = np.array([-0.022, -0.004, 0, 0.004, 0.022])
    target = _sheet(lambda x, _y: 0.005 + min(6 * abs(x), 0.024), xs, ys)
    fit, report = surface.subd_fit(cage, target, settings={"mirror": True, "backend": "cpu"})
    rows = fit.point["position"].reshape(5, 7, 3)
    assert (rows[:, 4, 0] > 0).all()
    assert (rows[:, 3, 2] > 0).all()
    assert report["folded_face_ids"] == []


@pytest.mark.parametrize(("target_x", "size"), [(0.005, None), (0.009, None), (0.009, 0.25)])
def test_mirrored_rigid_boundaries_stay_on_their_side_after_projection(target_x: float, size: float | None) -> None:
    xs = np.linspace(0.002, 0.014, 4)
    ys = np.linspace(-0.006, 0.006, 4)
    left, right = (surface.subd_cage([[[x, y, 0] for x in row] for y in ys]) for row in (xs, -xs[::-1]))
    cage = mesh.combine(left=left, right=right)[0]
    line = {"start": cage.point["id"][3:16:4], "points": [[target_x, y, 0] for y in (ys[0], ys[-1])]}
    settings = {"mirror": True, "backend": "cpu", "curves": {"line": line}, "size": size}
    locks = {"left": "rigid", "right": "rigid"}
    fit, report = surface.subd_fit(cage, settings=settings, boundary_locks=locks)
    p = fit.point["position"]
    assert (p[:, 0] * cage.point["position"][:, 0] > 0).all()
    np.testing.assert_allclose(p[:16, 0].reshape(4, 4), -p[16:, 0].reshape(4, 4)[:, ::-1], atol=1e-8)
    for name in locks:
        assert report["boundary_locks"][name]["max_residual_m"] < 1e-7
    assert report["curves"]["line"]["max_m"] > report["curves"]["line"]["tolerance_m"]
    assert report["folded_face_ids"] == []


def test_mirrored_planar_locks_keep_a_bent_corner_on_its_side() -> None:
    def sheet(sign: int) -> kata.Geometry:
        rows = [[[sign * x, y, 0.7 * x] for x in np.linspace(0.0003, 0.0123, 4)] for y in np.linspace(-0.006, 0.006, 4)]
        rows[0][0][2] -= 0.002
        part: kata.Geometry = surface.subd_cage(rows if sign > 0 else [row[::-1] for row in rows])
        return part

    cage = mesh.combine(left=sheet(1), right=sheet(-1))[0]
    line = {"start": cage.point["id"][3:16:4], "points": cage.point["position"][[3, 15]]}
    settings = {"mirror": True, "backend": "cpu", "curves": {"line": line}}
    locks = {"left": "planar", "right": "planar"}
    fit, report = surface.subd_fit(cage, settings=settings, boundary_locks=locks)
    assert (fit.point["position"][:, 0] * cage.point["position"][:, 0] > 0).all()
    for name in locks:
        assert report["boundary_locks"][name]["max_residual_m"] < 1e-7


def _mirrored_walls(gap: float) -> kata.Geometry:
    grid = np.linspace(-0.01, 0.01, 5)
    left, right = (surface.subd_cage([[[sign * gap, y, -sign * z] for z in grid] for y in grid]) for sign in (1, -1))
    pair: kata.Geometry = mesh.combine(left=left, right=right, tag_parts=False)[0]
    return pair


def test_mirrored_sheets_can_close_a_gap_without_a_fold_between_them() -> None:
    target = _mirrored_walls(0.001)
    fit, _ = surface.subd_fit(_mirrored_walls(0.01), target, settings={"mirror": True, "backend": "cpu"})
    np.testing.assert_allclose(fit.point["position"][:, 0], target.point["position"][:, 0], atol=1e-6)


@pytest.mark.parametrize("clearance", [0.003, 0.005])
def test_mirrored_separation_stops_before_swapping_layers(clearance: float) -> None:
    # The support normals point inward. Only 4 mm of clearance fits on each side.
    cage = mesh.combine(rim=_mirrored_walls(-0.002), support=_mirrored_walls(-0.004))[0]
    settings = {
        "backend": "cpu",
        "mirror": True,
        "size": 1.0,
        "regions": {name: {"target": name} for name in ("rim", "support")},
        "separate": {"region": "rim", "passes": 1, "clearance_m": clearance},
    }
    fit, report = surface.subd_fit(cage, cage, settings=settings)
    assert (fit.point["position"][:, 0] * cage.point["position"][:, 0] > 0).all()
    assert report["constraints"]["satisfied"] == (clearance < 0.004)
    assert report["separation"]["max_move_m"] > 0


def test_mirror_moves_the_edges_of_an_open_front_that_touch_in_the_middle() -> None:
    def coat(radius: float) -> kata.Geometry:
        turn = np.linspace(0, 2 * np.pi, 17)
        x = radius * np.sin(turn)
        x[[0, 8, 16]] = 0
        x[9:16] = -x[7:0:-1]
        ring = np.column_stack([x, radius * np.cos(turn)])
        opened: kata.Geometry = surface.subd_cage([[[*at, z] for at in ring] for z in np.linspace(0, 0.2, 5)])
        return opened

    cage, target = coat(0.1), coat(0.11)
    fit, report = surface.subd_fit(cage, target, settings={"mirror": True, "backend": "cpu"})
    front = cage.point["position"].reshape(5, 17, 3)[:, [0, 16]]
    moved = fit.point["position"].reshape(5, 17, 3)[:, [0, 16]] - front
    assert moved[..., 1].min() > 0.008
    assert not _warned(report, "turned over")


def test_mirror_keeps_both_sides_in_step_at_a_tight_spot() -> None:
    xs = np.concatenate(
        [
            np.linspace(-0.06, -0.04, 4),
            np.linspace(-0.0355, -0.0345, 5),
            np.linspace(-0.03, 0.03, 13),
            np.linspace(0.0345, 0.0355, 5),
            np.linspace(0.04, 0.06, 4),
        ]
    )
    ys = np.concatenate([np.linspace(-0.06, -0.04, 4), np.linspace(-0.0355, -0.0345, 5), np.linspace(-0.03, 0.06, 15)])
    cage = surface.subd_cage([[[float(x), float(y), 0.0] for x in xs] for y in ys])

    def height(x: float, y: float) -> float:
        near = np.exp(-((x + 0.035) ** 2 + (y + 0.035) ** 2) / 0.002**2)
        return float(0.012 + 0.006 * near * np.sin((x + y) / 0.0008))

    fine = np.unique(np.concatenate([np.linspace(-0.08, 0.08, 61), np.linspace(-0.042, -0.028, 101)]))
    target = surface.subd_cage([[[float(x), float(y), height(x, y)] for x in fine] for y in fine])
    _, report = surface.subd_fit(cage, target, settings={"backend": "cpu", "mirror": True, "details": True})
    held = set(report["history"][-1]["held_point_ids"])
    ids = cage.point["id"].tolist()
    held_x = [float(cage.point["position"][ids.index(point_id), 0]) for point_id in held]
    left = sum(x < -1e-6 for x in held_x)
    right = sum(x > 1e-6 for x in held_x)
    assert left > 0
    assert left == right


def test_one_curve_in_wrong_units_is_named_first() -> None:
    cage = _tube()
    curves = _lifted(cage, lambda points: points, (0, 5, 10, 15))
    wrong = {
        name: (
            {
                "curve": {
                    **spec["curve"],
                    "controls": {
                        key: (np.array(point) * 1000).tolist() for key, point in spec["curve"]["controls"].items()
                    },
                },
                "start": spec["start"],
            }
            if name == "r10"
            else spec
        )
        for name, spec in curves.items()
    }
    _, report = surface.subd_fit(cage, settings={"backend": "cpu", "curves": wrong})
    first = report["warnings"][0]
    assert first.startswith("these curves have another size for their lines on the start than the others")
    assert "r10 (" in first
    assert all(other not in first for other in ("r0", "r5", "r15"))


def test_stopping_short_of_the_target_comes_before_a_smaller_curve_miss() -> None:
    line = np.concatenate(
        [np.linspace(-0.06, -0.04, 5), np.linspace(-0.0355, -0.0345, 6), np.linspace(-0.03, 0.06, 19)]
    )
    cage = surface.subd_cage([[[float(x), float(y), 0.0] for x in line] for y in line])
    ids = cage.point["id"].reshape(len(line), len(line))

    def height(x: float, y: float) -> float:
        near = np.exp(-((x + 0.035) ** 2 + (y + 0.035) ** 2) / 0.002**2)
        return float(0.012 + 0.006 * near * np.sin((x + y) / 0.0008))

    fine = np.unique(np.concatenate([np.linspace(-0.08, 0.08, 81), np.linspace(-0.042, -0.028, 141)]))
    target = surface.subd_cage([[[float(x), float(y), height(x, y)] for x in fine] for y in fine])
    pts = np.linspace(-0.06, 0.06, 49)
    curves = {
        "top": {"points": [[float(x), 0.06, 0.012] for x in pts], "start": ids[-1], "tolerance_m": 1e-4},
        "bottom": {"points": [[float(x), -0.06, 0.012] for x in pts], "start": ids[0], "tolerance_m": 1e-4},
        "left": {"points": [[-0.06, float(y), 0.012] for y in pts], "start": ids[:, 0], "tolerance_m": 1e-4},
        "right": {
            "points": [
                [0.06, float(y), 0.012 + 0.0005 * float(np.sin(y * 2 * np.pi / 0.008)) * (abs(y) < 0.04)] for y in pts
            ],
            "start": ids[:, -1],
            "tolerance_m": 1e-4,
        },
    }
    _, report = surface.subd_fit(cage, target, settings={"backend": "cpu", "curves": curves, "size": 1.0})
    warnings = report["warnings"]
    stopped = next(i for i, word in enumerate(warnings) if "stopped short of the target" in word)
    missed = next(i for i, word in enumerate(warnings) if "does not reach" in word)
    assert stopped < missed


def _five_pole_patch(radius: float = 0.04, dome: float = 0.0) -> kata.Geometry:
    """A two-ring 15-quad patch with an interior valence-5 pole at vertex index 0."""
    pts: list[list[float]] = [[0.0, 0.0, dome]]
    for k in range(5):
        a = 2.0 * np.pi * k / 5.0
        pts.append([radius * 0.5 * float(np.cos(a)), radius * 0.5 * float(np.sin(a)), dome * 0.7])
    for k in range(5):
        a = 2.0 * np.pi * (k + 0.5) / 5.0
        pts.append([radius * 0.75 * float(np.cos(a)), radius * 0.75 * float(np.sin(a)), dome * 0.4])
    for k in range(10):
        a = 2.0 * np.pi * k / 10.0
        r = radius * (1.2 if k % 2 == 0 else 1.35)
        pts.append([r * float(np.cos(a)), r * float(np.sin(a)), 0.0])
    quads: list[list[int]] = []
    for s in range(5):
        a, b, c = 1 + s, 1 + (s + 1) % 5, 6 + s
        oa, om, ob = 11 + 2 * s, 11 + 2 * s + 1, 11 + (2 * s + 2) % 10
        quads.extend(([0, a, c, b], [a, oa, om, c], [c, om, ob, b]))
    return kata.Geometry.polygons(np.array(pts, dtype=np.float32), np.array(quads, dtype=np.int32).ravel(), 4)


def test_subd_measure_at_attributes_local_bump_poles_and_creases() -> None:
    xs = np.linspace(-0.03, 0.03, 7)
    base = surface.subd_cage([[[float(x), float(y), 0.0] for x in xs] for y in xs])
    bumped_pos = np.asarray(base.point["position"], dtype=np.float32).copy()
    center_idx = 3 * 7 + 3
    center_id = int(base.point["id"][center_idx])
    nbr_id = int(base.point["id"][center_idx + 1])
    bumped_pos[center_idx, 2] = 0.004
    bumped = base.replace(point={"position": bumped_pos})
    creased, _ = topology.crease(bumped, edges=[[center_id, nbr_id]], sharpness=1.5)
    creased = creased.replace(
        point={
            "corner_sharpness": np.array(
                [1.5 if i == center_idx else 0.0 for i in range(len(bumped_pos))], dtype=np.float32
            )
        }
    )

    flat_report = surface.subd_measure(base, at=center_id)
    assert set(flat_report) == {"level", "at", "warnings"}
    assert abs(flat_report["at"][0]["bump_m"]) < 1e-6
    assert flat_report["at"][0]["curvature_jump_per_m"] < 1e-3

    spot = surface.subd_measure(creased, at=center_id)["at"][0]
    assert spot["bump_m"] > 1e-4
    assert spot["curvature_jump_per_m"] > 10.0
    assert spot["max_bend_deg"] > 5.0
    top = spot["controls"][0]
    assert top["point_id"] == center_id
    assert top["weight"] > 0.5
    assert top["normal_sensitivity"] > 0.0
    assert top["curvature_sensitivity_per_m2"] > 0.0
    assert top["corner_sharpness"] == pytest.approx(1.5, abs=1e-5)
    assert len(spot["creases"]) == 1
    assert set(spot["creases"][0]["point_ids"]) == {center_id, nbr_id}
    assert spot["creases"][0]["sharpness"] == pytest.approx(1.5, abs=1e-5)

    by_xyz = surface.subd_measure(creased, at=spot["at_m"])["at"][0]
    assert by_xyz["controls"][0]["point_id"] == center_id
    assert by_xyz["off_surface_m"] < 1e-5

    # Query slightly off-center: `peak` still pinpoints the bump and its driving control.
    off_report = surface.subd_measure(creased, at={"position": [[0.004, 0.0, 0.0]], "radius_m": 0.025})
    assert off_report["at"][0]["peak"]["controls"][0]["point_id"] == center_id

    pole_patch = _five_pole_patch(dome=0.004)
    pole_id = int(pole_patch.point["id"][0])
    face_id = int(pole_patch.face["id"][0])
    pole_report = surface.subd_measure(pole_patch, at={"point": pole_id, "face": face_id, "radius_m": 0.03})
    assert len(pole_report["at"]) == 2
    assert pole_report["at"][0]["controls"][0]["point_id"] == pole_id
    assert pole_report["at"][0]["controls"][0]["valence"] == 5
    assert any(p["point_id"] == pole_id and p["valence"] == 5 for p in pole_report["at"][0]["poles"])

    with pytest.raises(ValueError, match="unknown cage point ID"):
        surface.subd_measure(base, at=999999)
    with pytest.raises(ValueError, match=r"at.radius_m.*finite real number > 0"):
        surface.subd_measure(base, at={"point": center_id, "radius_m": 0.0})


def test_pole_endpoint_miss_warns_until_a_crossing_curve_is_added() -> None:
    patch = _five_pole_patch(radius=0.04, dome=0.0)
    ids = patch.point["id"]
    pole_id = int(ids[0])
    # Spoke 0 -> 1 -> 11 ends on the 5-pole (vertex 0), while surrounding curves hold neighbors down at z = 0
    # and the spoke curve bends sharply up at the pole so a lone endpoint curve misses > tolerance.
    pos = np.asarray(patch.point["position"], dtype=float)
    spoke0_pts = [
        [0.0, 0.0, 0.008],
        [pos[1, 0] * 0.5, pos[1, 1] * 0.5, 0.001],
        [pos[1, 0], pos[1, 1], 0.0],
        [pos[11, 0], pos[11, 1], 0.0],
    ]
    ring_curves = {
        f"spoke{s}": {
            "points": [pos[1 + s].tolist(), pos[11 + 2 * s].tolist()],
            "start": [int(ids[1 + s]), int(ids[11 + 2 * s])],
            "tolerance_m": 5e-5,
        }
        for s in (1, 2, 3, 4)
    }
    ring_curves["end_on_pole"] = {
        "points": spoke0_pts,
        "start": [pole_id, int(ids[1]), int(ids[11])],
        "at": {"0": pole_id, "2": int(ids[1]), "3": int(ids[11])},
        "tolerance_m": 5e-5,
    }
    _, alone = surface.subd_fit(patch, settings={"curves": ring_curves})
    pole_warnings = [w for w in alone.get("warnings", []) if f"5-pole {pole_id}" in w]
    assert pole_warnings
    assert "end_on_pole" in pole_warnings[0]
    assert "crossing curve" in pole_warnings[0]

    cross_pts = [
        pos[15].tolist(),
        pos[3].tolist(),
        [0.0, 0.0, 0.008],
        pos[4].tolist(),
        pos[17].tolist(),
    ]
    with_cross = ring_curves | {
        "cross_pole": {
            "points": cross_pts,
            "start": [int(ids[15]), int(ids[3]), pole_id, int(ids[4]), int(ids[17])],
            "at": {"2": pole_id},
            "tolerance_m": 5e-5,
        }
    }
    _, crossed = surface.subd_fit(patch, settings={"curves": with_cross})
    assert not [w for w in crossed.get("warnings", []) if f"5-pole {pole_id}" in w]


def test_settle_removes_start_shape_bias_without_extra_folds() -> None:
    cage = _tube()
    ids = _ids(cage)
    goals = {}
    for k in (0, 3, 6, 9, 12, 15):
        bulge = 1.0 + 0.25 * np.sin(np.pi * k / 15.0)
        pts = _points(cage)[k, ::2] * [bulge, 1.0, bulge]
        goals[f"r{k}"] = {"curve": _curve(pts, closed=True), "start": ids[k]}
    # Strong stretch resistance leaves a measurable residual even with affine-preserving bend.
    settings = {"curves": goals, "stages": [{"bend": 1.0, "stretch": 0.2, "iterations": 32}]}
    plain_cage, plain = surface.subd_fit(cage, settings=settings)
    settled_cage, settled = surface.subd_fit(cage, settings={**settings, "settle": True})
    plain_max = max(v["max_m"] for v in plain["curves"].values())
    settled_max = max(v["max_m"] for v in settled["curves"].values())
    assert plain_max > 2e-4
    assert settled_max < plain_max * 0.25
    assert settled_max < 5e-5
    assert settled["folded_face_ids"] == []
    assert not any(not c["on_start"] for c in settled["crossings"])
    off_delta = np.linalg.norm(_points(settled_cage) - _points(plain_cage), axis=2).max()
    assert off_delta < 2e-3


def test_size_works_with_fixed_and_scales_free_region() -> None:
    cage = _tube()
    ids = _ids(cage)
    fixed = ids[:4].ravel().tolist()
    top = {"ring15": _ring(0.04, 0.24)}
    kept, report_kept = surface.subd_fit(cage, settings={"curves": top, "fixed": fixed, "size": 1.0})
    np.testing.assert_array_equal(_points(kept)[:4], _points(cage)[:4])
    assert report_kept["constraints"]["satisfied"]
    assert report_kept["whole"]["size"] == pytest.approx(1.0, abs=1e-6)
    scaled, report_scaled = surface.subd_fit(cage, settings={"curves": top, "fixed": fixed, "size": 0.8})
    np.testing.assert_array_equal(_points(scaled)[:4], _points(cage)[:4])
    assert report_scaled["constraints"]["satisfied"]
    assert report_scaled["whole"]["size"] == pytest.approx(0.8, abs=1e-6)
    assert report_scaled["folded_face_ids"] == []
    mid_kept = float(np.hypot(_points(kept)[9, :, 0], _points(kept)[9, :, 2]).mean())
    mid_scaled = float(np.hypot(_points(scaled)[9, :, 0], _points(scaled)[9, :, 2]).mean())
    assert mid_scaled < mid_kept - 0.001
    with pytest.raises(ValueError, match="size must be positive and finite"):
        surface.subd_fit(
            cage,
            settings={"curves": top, "size": 0.8, "slides": [{"vertices": [int(ids[0, 0])], "normal": [0, 1, 0]}]},
        )


def test_subd_fit_points_pins_limit_positions_directly() -> None:
    cage = _tube()
    ids = _ids(cage)
    targets = {
        int(ids[7, col]): [0.062 * float(np.sin(TURN[col])), float(LEVELS[7]), 0.062 * float(np.cos(TURN[col]))]
        for col in range(0, len(TURN), 2)
    }
    pulled, report = surface.subd_fit(cage, settings={"points": targets, "tolerance_m": 1e-4, "settle": True})
    assert report["points"]["count"] == len(targets)
    assert report["points"]["max_m"] < 5e-5
    assert report["warnings"] == []
    limit = surface.subd_evaluate(pulled)[0]
    lim_ids = limit.point["id"].tolist()
    for pid, goal_xyz in targets.items():
        actual = limit.point["position"][lim_ids.index(pid)]
        np.testing.assert_allclose(actual, goal_xyz, atol=6e-5)

    one_side = {str(pid): xyz for pid, xyz in targets.items() if xyz[0] >= -1e-6}
    mirrored, m_rep = surface.subd_fit(
        cage, settings={"points": one_side, "mirror": True, "tolerance_m": 1e-4, "settle": True}
    )
    assert m_rep["points"]["max_m"] < 5e-5
    np.testing.assert_array_equal(_points(mirrored)[:, 6] * [-1, 1, 1], _points(mirrored)[:, 18])
    measured = surface.subd_measure(
        mirrored, start=cage, settings={"points": one_side, "mirror": True, "tolerance_m": 1e-4}
    )
    assert measured["points"]["max_m"] == pytest.approx(m_rep["points"]["max_m"], abs=1e-6)
    with pytest.raises(ValueError, match="unknown cage point ID"):
        surface.subd_fit(cage, settings={"points": {999999: [0.0, 0.0, 0.0]}})


def test_inspect_small_radius_on_a_twisted_quad_uses_the_hit_triangle() -> None:
    cage = surface.subd_cage([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 1]]])
    ids = np.arange(4, dtype=np.uint64) + 2**63
    face_id = 2**64 - 5
    cage = cage.replace(point={"id": ids}, face={"id": [face_id]})
    hit = surface.subd_measure(cage, level=1, at={"position": [0.3, 0.22, 0.1], "radius_m": 1e-6})["at"][0]
    assert hit["face_id"] == face_id
    assert hit["peak"]["distance_m"] > 0
    weights = {c["point_id"]: c["weight"] for c in hit["controls"]}
    assert set(weights) == set(ids.tolist())
    reconstructed = np.array([weights[int(pid)] for pid in ids]) @ cage.point["position"]
    np.testing.assert_allclose(reconstructed, hit["at_m"], atol=1e-6)
    centre = surface.subd_measure(cage, at={"face": face_id})["at"][0]
    np.testing.assert_allclose(centre["at_m"], [0.5, 0.5, 0.25], atol=1e-6)


def test_inspect_between_samples_with_a_tiny_radius_includes_the_nearest_stencil() -> None:
    cage = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    spot = surface.subd_measure(cage, at={"position": [1.1, 1.1, 0.0], "radius_m": 0.001})["at"][0]
    assert spot["curvature_jump_per_m"] == pytest.approx(0)
    np.testing.assert_allclose(spot["peak"]["at_m"], [1, 1, 0])
    assert spot["peak"]["distance_m"] == pytest.approx(np.hypot(0.1, 0.1))


def test_point_report_maximum_is_in_metres_on_an_uneven_cage() -> None:
    axis = np.array([0.0, 0.01, 0.02, 0.12, 0.22])
    cage = surface.subd_cage([[[x, y, 0] for x in axis] for y in axis])
    limit = surface.subd_evaluate(cage)[0]
    ids = cage.point["id"].tolist()
    points = {ids[i]: limit.point["position"][i] + [0, 0, gap] for i, gap in [(6, 0.002), (18, 0.004)]}
    report = surface.subd_measure(cage, settings={"points": points, "details": True}, at=ids[6])
    assert report["points"]["max_m"] == pytest.approx(0.004)
    assert report["points"]["mean_m"] == pytest.approx(0.003)
    assert report["points"]["worst_point_id"] == ids[18]
    assert report["points"]["misses"][0]["point_id"] == ids[18]
    assert report["at"][0]["query"] == {"point": ids[6]}


def test_point_goals_limit_reach_and_avoid_redundant_curves() -> None:
    cage = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    ids = cage.point["id"].tolist()
    goal = [2, 2, 0.1]
    settings = {"points": {str(ids[12]): goal}, "reach_m": 0.5, "tolerance_m": 0.001}
    fitted, report = surface.subd_fit(cage, settings=settings)
    assert report["points"]["max_m"] < settings["tolerance_m"]
    fixed = np.arange(len(ids)) != 12
    np.testing.assert_array_equal(fitted.point["position"][fixed], cage.point["position"][fixed])
    found = surface.subd_curves(fitted, start=cage, settings=settings, tolerance_m=0.001)
    assert found["added"] == []
    assert found["max_m"] < 1e-6
    with pytest.raises(ValueError, match="duplicate limit point goal"):
        surface.subd_fit(cage, settings={"points": {ids[12]: goal, str(ids[12]): goal}})
    with pytest.raises(ValueError, match=r"settings.points.*finite real number"):
        surface.subd_fit(cage, settings={"points": {ids[12]: [0, 0, np.nan]}})
    with pytest.raises(TypeError, match="integer IDs"):
        surface.subd_measure(cage, at={"face": True})


def test_crease_midpoint_is_visible_even_when_both_ends_are_outside_the_radius() -> None:
    cage = surface.subd_cage([[[x, y, 0] for x in range(5)] for y in range(5)])
    ends = cage.point["id"][12:14].tolist()
    creased, _ = topology.crease(cage, edges=[ends], sharpness=2.0)
    hit = surface.subd_measure(creased, at={"position": [2.5, 2, 0], "radius_m": 0.01})["at"][0]
    (edge,) = hit["creases"]
    assert set(edge["point_ids"]) == set(ends)
    assert edge["distance_m"] == pytest.approx(0)


def test_point_goal_recipe_can_be_revised_and_replayed(tmp_path: Path) -> None:
    rows = [[[x, y, 0] for x in range(5)] for y in range(5)]
    start = kata.Character(kata.Library(tmp_path)).apply(surface.subd_cage, "patch", rows=rows)
    point = str(surface.subd_cage(rows).point["id"][12])
    settings = {"points": {point: [2, 2, 0.2]}, "settle": True, "tolerance_m": 0.001}
    pulled = start.apply(surface.subd_fit, "patch", id="pull", settings=settings)
    revised = pulled.revise("pull", settings={**settings, "points": {point: [2, 2, -0.2]}})
    again = revised.revise("pull", settings=settings)
    for character, height in [(pulled, 0.2), (revised, -0.2), (again, 0.2)]:
        patch = character["patch"]
        assert isinstance(patch, kata.Geometry)
        limit, _ = surface.subd_evaluate(patch)
        assert limit.point["position"][12, 2] == pytest.approx(height, abs=0.001)


def _short_tube(*, closed: bool = True) -> kata.Geometry:
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    rows = [[[0.05 * np.sin(t), y, 0.05 * np.cos(t)] for t in angles] for y in np.arange(5) * 0.03]
    tube: kata.Geometry = surface.subd_cage(rows, closed=closed)
    ids = tube.point["id"].reshape(5, 8)
    tube, _ = mesh.tag_region(tube, "rim", line=ids[0].tolist(), closed=closed)
    tube, _ = mesh.tag_region(tube, "middle", line=ids[2].tolist(), closed=closed)
    end = np.zeros(len(tube.face["id"]), dtype=bool)
    end[-(8 if closed else 7) :] = True
    return tube.replace(face={"region/end": end})


def test_subd_fit_boundary_locks_hold_under_interior_pull() -> None:
    cage = _short_tube()
    before = cage.point["position"]
    points = {int(cage.point["id"][8]): before[8] + [0.01, 0.016, 0.008]}
    settings = {"points": points, "settle": True, "tolerance_m": 0.0002}
    free, _ = surface.subd_fit(cage, settings=settings)
    assert np.max(np.abs(free.point["position"][:8] - before[:8])) > 0.001

    def distances(p: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(np.linalg.norm(p[:, None] - p[None, :], axis=-1))

    for mode in ("fixed", "rigid", "planar"):
        fitted, report = surface.subd_fit(cage, settings=settings, boundary_locks={"rim": mode, "end": "fixed"})
        pos = fitted.point["position"]
        np.testing.assert_array_equal(pos[-8:], before[-8:])
        assert np.linalg.norm(pos[8] - before[8]) > 0.001
        assert report["boundary_locks"]["end"]["max_residual_m"] == 0
        lock = report["boundary_locks"]["rim"]
        assert lock["mode"] == mode
        assert lock["points"] == 8
        assert lock["max_residual_m"] < 1e-7
        if mode == "fixed":
            np.testing.assert_array_equal(pos[:8], before[:8])
        else:
            assert np.linalg.norm(pos[:8] - before[:8]) > 1e-4
            if mode == "planar":
                np.testing.assert_allclose(pos[:8, 1], 0, atol=1e-8)
            else:
                np.testing.assert_allclose(distances(pos[:8]), distances(before[:8]), atol=1e-7)


@pytest.mark.parametrize(
    ("locks", "reason"),
    [
        (True, "must map"),
        ({"rim": True}, "must be 'fixed'"),
        ({"rim": "warp"}, "must be 'fixed'"),
        ({True: "fixed"}, "must be a str"),
        ({"": "fixed"}, "non-empty"),
        ({"unknown": "rigid"}, "no edge region"),
        ({"empty": "fixed"}, "no selected edges"),
        ({"middle": "fixed"}, "not an open boundary edge"),
        ({"rim": "fixed", "region/rim": "planar"}, "must not overlap"),
    ],
)
def test_subd_fit_boundary_locks_reject_invalid_groups(locks: object, reason: str) -> None:
    cage = _short_tube()
    cage = cage.replace(edge={"region/empty": np.zeros(len(cage.edge["point"]), dtype=bool)})
    with pytest.raises((TypeError, ValueError), match=rf"boundary_locks.*{reason}"):
        surface.subd_fit(cage, settings={"points": {int(cage.point["id"][8]): [0, 0.03, 0.06]}}, boundary_locks=locks)


def test_subd_curves_replays_ordered_ids_and_tags_without_edge_regions() -> None:
    cage = _short_tube()
    ids = cage.point["id"].reshape(5, 8)
    # A different start and direction from the edge tag, and an open path whose ends share an edge.
    ring = ids[2, [3, 2, 1, 0, 7, 6, 5, 4, 3]].tolist()
    arc = ids[3, ::-1]
    lines = {"region/middle": ring, "arc": arc, "border": "region/rim"}
    limits = {"default": 0.001, "middle": 0.0002}
    found = surface.subd_curves(cage, lines, tolerance_m=limits)
    curves = json.loads(json.dumps(found["curves"]))
    assert set(found["added"]) == set(curves) == {"middle", "arc", "border"}
    assert curves["middle"]["start"] == ring
    assert curves["middle"]["curve"]["closed"]
    assert curves["middle"]["tolerance_m"] == pytest.approx(0.0002)
    assert curves["arc"]["start"] == arc.tolist()
    assert not curves["arc"]["curve"]["closed"]
    assert curves["border"]["start"] == surface.subd_curves(cage, "rim")["curves"]["rim"]["start"]
    selected = surface.subd_curves(cage, {"border": {"union": ["rim"]}}, tolerance_m=limits["default"])
    assert selected["curves"]["border"]["curve"] == curves["border"]["curve"]
    bare = cage.replace(edge={"region/middle": None, "region/rim": None})
    assert surface.subd_curves(bare, {"middle": ring}, tolerance_m=limits)["curves"]["middle"] == curves["middle"]
    _, report = surface.subd_fit(bare, settings={"curves": curves})
    assert {name: c["start"] for name, c in report["curves"].items()} == dict.fromkeys(curves, "chain")


def test_subd_curves_rejects_unusable_paths_even_before_adaptive_selection() -> None:
    cage = _short_tube()
    a, b, c = cage.point["id"][:3].tolist()
    for line, reason in (
        ([], "at least two"),
        ([a], "at least two"),
        ([a, a], "twice in a row"),
        ([a, b, a], "edge twice"),
        ([a, c], "follow cage edges"),
        ([a, 2**64], "unknown cage point ID"),
        ([a, True], "integer IDs"),
        ([a, "rim"], "not both"),
    ):
        with pytest.raises((TypeError, ValueError), match=f"track.*{reason}"):
            surface.subd_curves(cage, {"track": line}, start=cage)
    with pytest.raises(ValueError, match="duplicate name"):
        surface.subd_curves(cage, {"rim": [a, b], "region/rim": [b, c]})


@pytest.mark.parametrize("direction", [1, -1])
def test_subd_curves_counts_the_closing_point_once(direction: int) -> None:
    start = _short_tube()
    positions = start.point["position"].copy()
    positions[:, [0, 2]] *= 1.04
    laid = start.replace(point={"position": positions})
    patch = np.zeros(len(start.face["id"]), dtype=bool)
    patch[8:10] = True
    tagged = start.replace(face={"region/patch": patch})
    ids = start.point["id"].reshape(5, 8)[2, ::direction]
    for offset in range(len(ids)):
        ring = np.roll(ids, offset).tolist()
        ring.append(ring[0])
        lines = {"ring": ring}
        found = surface.subd_curves(
            laid, lines, start=start, settings={"mirror": True}, tolerance_m={"default": 0.01, "ring": 0.0005}
        )
        assert found["added"] == ["ring"]
        assert found["curves"]["ring"]["start"] == ring
        assert found["max_m"] < 0.0005
        read = surface.subd_curves(tagged, lines, tolerance_m={"default": 0.001, "patch": 0.0001})
        # The patch touches three of the eight points, regardless of the first edge.
        assert read["curves"]["ring"]["tolerance_m"] == pytest.approx((3 * 0.0001 + 5 * 0.001) / 8)


@pytest.mark.parametrize("given", [False, True])
def test_subd_curves_reserves_requested_and_existing_names(*, given: bool) -> None:
    start = surface.subd_cage([[[x * 0.01, y * 0.01, 0] for x in range(5)] for y in range(5)])
    start = start.replace(point={"id": np.arange(25, dtype=np.uint64)})
    positions = start.point["position"].copy()
    positions[12, 2], positions[7, 2] = 0.004, 0.002
    laid = start.replace(point={"position": positions})
    prior = {"points": [[0, 0, 0], [0.02, 0, 0], [0.04, 0, 0]], "start": [0, 1, 2, 3, 4]}
    curves = {"2-7": prior} if given else {}
    lines = {} if given else {"2-7": [10, 11, 12, 13, 14]}
    found = surface.subd_curves(laid, lines, start=start, settings={"curves": curves}, tolerance_m=0.0004)
    result = found["curves"]
    if given:
        assert result["2-7"] == prior
    else:
        assert result["2-7"]["start"] == lines["2-7"]
    assert set(found["added"]) == result.keys() - curves.keys()
    assert any(result[name]["start"] == [2, 7, 12, 17, 22] for name in found["added"])
    again, report = surface.subd_fit(start, settings={"curves": result})
    assert report["curves"].keys() == result.keys()
    # The reader counts tangential motion at a quarter of its distance.
    a, b = (surface.subd_evaluate(g, level=1)[0].point["position"] for g in (laid, again))
    assert np.linalg.norm(a - b, axis=1).max() <= 4 * found["max_m"]


def test_subd_curves_partial_start_omits_missing_closing_edge_before_trial_fit() -> None:
    start = _short_tube(closed=False)
    base = _short_tube()
    laid = base.replace(point={"position": base.point["position"] + [0.003, 0.002, 0]})
    found = surface.subd_curves(laid, start=start, tolerance_m=0.0005)
    assert found["added"]
    assert any("omitted" in w and "cage edges" in w for w in found["warnings"])
    assert not any(spec["curve"]["closed"] for spec in found["curves"].values())
    again, _ = surface.subd_fit(start, settings={"curves": found["curves"]})
    assert np.isfinite(again.point["position"]).all()


def test_subd_curves_keeps_explicit_chain_when_named_line_is_open_on_start() -> None:
    base = _short_tube()
    start, _ = mesh.tag_region(base, "rim", line=base.point["id"][:5].tolist())
    laid = base.replace(point={"position": base.point["position"] + [0.002, 0, 0]})
    found = surface.subd_curves(laid, start=start, tolerance_m=0.0002)
    assert "start" in found["curves"]["rim"]
    assert any("rim" in w for w in found["warnings"])
    surface.subd_fit(start, settings={"curves": found["curves"]})


def test_subd_curves_partial_fit_coincident_limit_endpoints_do_not_close_an_open_chain() -> None:
    start = _short_tube(closed=False)
    pos = start.point["position"].astype(float)
    # Make the two boundary limit samples (neighbors weighted 1/6 each) coincide without joining the cage.
    pos[23] = (4 * pos[16] + pos[8] + pos[24] - pos[15] - pos[31]) / 4
    laid = start.replace(point={"position": pos})
    found = surface.subd_curves(laid, lines=[], start=start, tolerance_m=0.0005)
    assert found["added"]
    assert found["warnings"] == []
    surface.subd_fit(start, settings={"curves": found["curves"]})


def test_subd_curves_spends_only_half_the_tolerance_and_warns_only_beyond_it() -> None:
    def wave(period: float, tolerance: float, n: int = 54) -> dict[str, Any]:
        height = 0.003 * np.cos(np.arange(n) * 2 * np.pi / period)
        cage = surface.subd_cage([[[0.01 * x, 0.01 * y, z] for x, z in enumerate(height)] for y in range(3)])
        cage, _ = mesh.tag_region(cage, "wave", line=cage.point["id"][n : 2 * n].tolist())
        return surface.subd_curves(cage, ["wave"], tolerance_m=tolerance)

    assert len(wave(4, 0.0005)["curves"]["wave"]["curve"]["order"]) < 50
    # The short wave now fits with more than 50 controls. Twice as many bends still exhaust the budget.
    short = wave(2.5, 0.0004)
    assert 50 < len(short["curves"]["wave"]["curve"]["order"]) <= 100
    assert short["warnings"] == []
    # The longer wave misses by 0.66 mm, between the fitting budget and the caller's tolerance.
    assert wave(2.5, 0.0008, n=108)["warnings"] == []
    assert "bends too much" in wave(2.5, 0.0004, n=108)["warnings"][0]


def test_reading_paths_together_keeps_the_individual_drawings_and_warning_order() -> None:
    n = 24
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0.003 * np.cos(2.5 * x + y)] for x in range(n)] for y in range(3)])
    lines = dict(zip(("z", "a", "m"), cage.point["id"].reshape(3, n), strict=True))
    batch = surface.subd_curves(cage, lines, tolerance_m=1e-6)
    warnings = []
    for name in sorted(lines):
        one = surface.subd_curves(cage, {name: lines[name]}, tolerance_m=1e-6)
        assert batch["curves"][name] == one["curves"][name]
        warnings.extend(one["warnings"])
    assert len(warnings) == len(lines)
    assert batch["warnings"] == warnings
    assert batch["added"] == sorted(lines)


def test_subd_curves_tolerances_follow_face_regions_then_named_lines() -> None:
    tube = _tube()
    low = np.arange(len(tube.face["id"])) < 6 * len(TURN)
    cage = tube.replace(face={"region/low": low, "region/base": np.arange(len(low)) < len(TURN)})
    tolerances = {"default": 0.0005, "low": 0.002, "base": 0.001, "ring5": 0.003}
    found = surface.subd_curves(cage, ["ring0", "ring5", "ring10", "front"], tolerance_m=tolerances)
    assert {name: spec["tolerance_m"] for name, spec in found["curves"].items()} == pytest.approx(
        {"ring0": 0.001, "ring5": 0.003, "ring10": 0.0005, "front": (2 * 0.001 + 5 * 0.002 + 9 * 0.0005) / 16}
    )
    auto = surface.subd_curves(cage, ["ring10"])
    assert surface.subd_curves(cage, ["ring10"], tolerance_m={"low": 0.001}) == auto
    with pytest.raises(ValueError, match=r"unknown tolerance_m.*typo.*default.*low.*ring5"):
        surface.subd_curves(cage, ["ring5"], tolerance_m={"typo": 0.001})
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="tolerance_m"):
            surface.subd_curves(cage, ["ring5"], tolerance_m=bad)
        for key in ("default", "low", "ring5"):
            with pytest.raises(ValueError, match="tolerance_m"):
                surface.subd_curves(cage, ["ring5"], tolerance_m={key: bad})


def test_subd_fit_warns_about_a_seal_that_stays_open_on_the_limit_surface() -> None:
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0] for x in range(5)] for y in range(5)])
    ids = cage.point["id"].reshape(5, 5)
    meet = {"a": ids[1].tolist(), "b": ids[2].tolist()}
    settings = {
        "fixed": ids.flatten().tolist(),
        "meets": [meet | {"tolerance_m": 0.0001}, meet | {"tolerance_m": 0.02}],
    }
    _, report = surface.subd_fit(cage, settings=settings)
    assert report["meets"][0]["max_violation_m"] > 0.0001
    assert _warned(report, "meets[0]")
    assert not _warned(report, "meets[1]")


def test_subd_fit_zero_region_fair_preserves_the_unsmoothed_fit() -> None:
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0] for x in range(5)] for y in range(5)])
    point = int(cage.point["id"][12])
    settings = {"points": {point: [0.02, 0.02, 0.006]}, "fixed": cage.point["id"][:5].tolist()}

    def pull(fair: float, multiplier: float) -> NDArray[Any]:
        options = {"stages": [{"fair": fair}], "regions": {"unmarked": {"fair": multiplier}}}
        fitted, _ = surface.subd_fit(cage, settings=settings | options)
        return np.asarray(fitted.point["position"])

    plain = pull(0.0, 1.0)
    np.testing.assert_allclose(pull(2.0, 0.0), plain, atol=1e-7)
    assert np.max(np.abs(pull(2.0, 1.0) - plain)) > 1e-5
    with pytest.raises(ValueError, match="fair"):
        pull(2.0, -1.0)


def test_subd_curves_start_selection_respects_named_line_tolerance_overrides() -> None:
    start = _short_tube()
    pos = np.asarray(start.point["position"], dtype=np.float64).copy()
    pos[:, [0, 2]] *= 1.04  # +2 mm radial shift across the tube
    laid = start.replace(point={"position": pos})

    loose = surface.subd_curves(laid, start=start, tolerance_m={"default": 0.01})
    assert loose["added"] == []

    tighter = surface.subd_curves(laid, start=start, tolerance_m={"default": 0.01, "middle": 0.0005})
    assert tighter["added"] == ["middle"]
    assert tighter["curves"]["middle"]["tolerance_m"] == pytest.approx(0.0005)
    lines = {"middle": tighter["curves"]["middle"]["start"]}
    direct = surface.subd_curves(laid, lines, start=start, tolerance_m={"default": 0.01, "middle": 0.0005})
    assert direct["curves"] == tighter["curves"]

    strict = surface.subd_curves(laid, start=start, tolerance_m={"default": 0.0005})
    assert {"rim", "middle"} <= set(strict["added"])

    looser = surface.subd_curves(laid, start=start, tolerance_m={"default": 0.0005, "middle": 0.01})
    assert "middle" not in looser["added"]
    assert "rim" in looser["added"]
    assert [found["warnings"] for found in (loose, tighter, strict, looser)] == [[]] * 4


def test_subd_fit_selectors_named_points_at_start_and_region_prefixes() -> None:
    cage = surface.subd_cage([[[(x - 2) * 0.01, y * 0.01, 0.0] for x in range(5)] for y in range(5)])
    ids = cage.point["id"].reshape(5, 5)
    cage, _ = mesh.tag_region(cage, "left_seg", line=ids[2, :3].tolist())
    cage, _ = mesh.tag_region(cage, "right_seg", line=ids[2, 2:].tolist())
    cage, _ = mesh.tag_region(cage, "mid_col", line=ids[:, 2].tolist())
    cage, _ = mesh.set_landmarks(cage, points={"center": int(ids[2, 2])})

    # 1. start Selector and Sequence[str] + at landmark / Selector match explicit IDs (including mirror=True).
    goal_pts = [[(x - 2) * 0.01, 0.02, 0.004 if x == 2 else 0.0] for x in range(5)]
    half_pts = [[(x - 2) * 0.01, 0.02, 0.004 if x == 2 else 0.0] for x in range(2, 5)]
    fit_ids, _ = surface.subd_fit(
        cage,
        settings={
            "curves": {"arch": {"points": goal_pts, "start": ids[2].tolist(), "at": {"2": int(ids[2, 2])}}},
            "tolerance_m": 5e-4,
        },
    )
    fit_sel, _ = surface.subd_fit(
        cage,
        settings={
            "curves": {
                "arch": {
                    "points": goal_pts,
                    "start": {"union": ["left_seg", "right_seg"]},
                    "at": {"2": {"intersect": ["left_seg", "mid_col"]}},
                }
            },
            "tolerance_m": 5e-4,
        },
    )
    fit_seq, _ = surface.subd_fit(
        cage,
        settings={
            "curves": {
                "arch": {
                    "points": goal_pts,
                    "start": ["region/left_seg", "right_seg"],
                    "at": {"2": "center"},
                }
            },
            "tolerance_m": 5e-4,
        },
    )
    np.testing.assert_allclose(fit_sel.point["position"], fit_ids.point["position"], atol=1e-6)
    np.testing.assert_allclose(fit_seq.point["position"], fit_ids.point["position"], atol=1e-6)

    # mirror=True +X clipping on Selector start.
    fit_mir_sel, _ = surface.subd_fit(
        cage,
        settings={
            "mirror": True,
            "curves": {"arch": {"points": half_pts, "start": {"union": ["left_seg", "right_seg"]}}},
            "tolerance_m": 5e-4,
        },
    )
    fit_mir_ids, _ = surface.subd_fit(
        cage,
        settings={
            "mirror": True,
            "curves": {"arch": {"points": half_pts, "start": ids[2, 2:].tolist()}},
            "tolerance_m": 5e-4,
        },
    )
    np.testing.assert_allclose(fit_mir_sel.point["position"], fit_mir_ids.point["position"], atol=1e-6)

    # 2. settings["points"] accepts landmark names, rejects bool / negative decimal strings / multi-point names.
    pt_goal = [0.0, 0.02, 0.004]
    fit_pt_mark, _ = surface.subd_fit(cage, settings={"points": {"center": pt_goal}, "tolerance_m": 2e-4})
    fit_pt_id, _ = surface.subd_fit(cage, settings={"points": {int(ids[2, 2]): pt_goal}, "tolerance_m": 2e-4})
    np.testing.assert_allclose(fit_pt_mark.point["position"], fit_pt_id.point["position"], atol=1e-6)
    with pytest.raises(ValueError, match="duplicate limit point goal"):
        surface.subd_fit(cage, settings={"points": {int(ids[2, 2]): pt_goal, "center": pt_goal}})
    with pytest.raises(ValueError, match="non-negative"):
        surface.subd_fit(cage, settings={"points": {"-1": pt_goal}})
    with pytest.raises(TypeError, match="integer IDs"):
        surface.subd_fit(cage, settings={"points": {True: pt_goal}})
    with pytest.raises(ValueError, match="resolved to 3 points, expected 1"):
        surface.subd_fit(cage, settings={"points": {"left_seg": pt_goal}})

    # 3. 'region/' prefix normalization in regions, rule["target"], feature_regions, separate, coverage.
    n_faces = len(cage.face["id"])
    f_rows = np.arange(n_faces) // 4
    base_part = cage.replace(face={"region/low": f_rows < 2, "region/high": f_rows >= 2})
    layer_part = cage.replace(point={"position": cage.point["position"] + np.array([0, 0, 0.002], dtype=np.float32)})
    reg_cage, _ = mesh.combine(base=base_part, layer=layer_part)
    target = surface.subd_evaluate(
        base_part.replace(point={"position": base_part.point["position"] + np.array([0, 0, 0.003], dtype=np.float32)})
    )[0]
    pref_settings: dict[str, Any] = {
        "backend": "cpu",
        "regions": {
            "region/low": {"target": "region/low", "fair": 0.5},
            "region/high": {"weight": 0.0},
            "region/layer": {"weight": 0.0},
        },
        "feature_regions": ["region/low"],
        "coverage": {"samples": 16, "region": "region/low"},
        "separate": {"region": "region/layer", "clearance_m": 0.001, "passes": 1},
    }
    bare_settings = {
        "backend": "cpu",
        "regions": {
            "low": {"target": "low", "fair": 0.5},
            "high": {"weight": 0.0},
            "layer": {"weight": 0.0},
        },
        "feature_regions": ["low"],
        "coverage": {"samples": 16, "region": "low"},
        "separate": {"region": "layer", "clearance_m": 0.001, "passes": 1},
    }
    fit_pref, _ = surface.subd_fit(reg_cage, target, settings=pref_settings)
    fit_bare, _ = surface.subd_fit(reg_cage, target, settings=bare_settings)
    np.testing.assert_array_equal(fit_pref.point["position"], fit_bare.point["position"])
    assert pref_settings["regions"]["region/low"]["target"] == "region/low"

    with pytest.raises(ValueError, match="duplicate region 'low'"):
        surface.subd_fit(reg_cage, target, settings={"regions": {"low": {"fair": 0.5}, "region/low": {"fair": 0.25}}})
    with pytest.raises(ValueError, match="non-empty region name"):
        surface.subd_fit(reg_cage, target, settings={"regions": {"region/": {"fair": 0.5}}})
    with pytest.raises(ValueError, match="non-empty region name"):
        surface.subd_fit(reg_cage, target, settings={"feature_regions": ["region/"]})

    # 4. meets with edge Selector.
    fit_meet_sel, rep_meet = surface.subd_fit(
        cage,
        settings={
            "fixed": ids[0].tolist() + ids[4].tolist(),
            "meets": [
                {"a": {"union": ["left_seg", "right_seg"]}, "b": ids[1].tolist(), "gap_m": 0.005, "mode": "clear"}
            ],
        },
    )
    assert rep_meet["meets"][0]["crossings"] == 0
    assert fit_meet_sel is not None


def test_subd_measure_at_and_subd_curves_prefix_and_selectors() -> None:
    cage = surface.subd_cage([[[x * 0.01, y * 0.01, 0.0] for x in range(5)] for y in range(5)])
    ids = cage.point["id"].reshape(5, 5)
    f_rows = np.arange(len(cage.face["id"])) // 4
    tagged = cage.replace(face={"region/low": f_rows < 2, "region/high": f_rows >= 2})
    tagged, _ = mesh.tag_region(tagged, "mid", line=ids[2].tolist())
    tagged, _ = mesh.set_landmarks(tagged, points={"center": int(ids[2, 2])})

    # Top-level str routes cleanly to face region vs landmark/line and preserves ambiguity & did_you_mean.
    by_face = surface.subd_measure(tagged, at="low")
    assert len(by_face["at"]) == 8
    assert all("face" in entry["query"] for entry in by_face["at"])
    by_mark = surface.subd_measure(tagged, at="center")
    assert len(by_mark["at"]) == 1
    assert by_mark["at"][0]["query"] == {"point": int(ids[2, 2])}
    by_line = surface.subd_measure(tagged, at="mid")
    assert len(by_line["at"]) == 5
    with pytest.raises(ValueError, match="did you mean 'center'"):
        surface.subd_measure(tagged, at="centr")

    # Mapping at["point"] & at["face"] support Selectors while preserving bool TypeError ("integer IDs").
    probe_sel = surface.subd_measure(
        tagged,
        at={
            "point": {"intersect": ["mid", "center"]},
            "face": {"exclude": ["high"]},
            "radius_m": 0.02,
        },
    )
    assert len(probe_sel["at"]) == 1 + 8
    assert probe_sel["at"][0]["query"] == {"point": int(ids[2, 2])}
    with pytest.raises(TypeError, match="integer IDs"):
        surface.subd_measure(tagged, at={"point": True})
    with pytest.raises(TypeError, match="integer IDs"):
        surface.subd_measure(tagged, at={"face": True})
    assert {"SubdProbeSpec", "Selector"} <= set(registered("subd_measure").spec["schemas"])

    # subd_curves: bare str lines, 'region/' prefix in lines & tolerance_m, and collision error.
    one_bare = surface.subd_curves(tagged, "mid", tolerance_m={"default": 0.001, "region/low": 0.002})
    one_pref = surface.subd_curves(tagged, "region/mid", tolerance_m={"default": 0.001, "low": 0.002})
    assert one_bare["curves"] == one_pref["curves"]
    assert "mid" in one_bare["curves"]
    with pytest.raises(ValueError, match="duplicate region 'low'"):
        surface.subd_curves(tagged, "mid", tolerance_m={"low": 0.001, "region/low": 0.002})
    with pytest.raises(ValueError, match="non-empty region name"):
        surface.subd_curves(tagged, "region/")


def _slit(rows: Sequence[float], across: Sequence[float], line: Sequence[tuple[int, int]]) -> kata.Geometry:
    """A flat sheet with a named line through places (row, column)."""
    cage: kata.Geometry = surface.subd_cage([[[x, y, 0.0] for x in across] for y in rows])
    corners = cage.corner["point"].reshape(-1, 4)
    edges = np.unique(np.sort(np.concatenate([corners[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1), axis=0)
    chain = [row * len(across) + column for row, column in line]
    wanted = {tuple(sorted(pair)) for pair in itertools.pairwise(chain)}
    return cage.replace(edge={"point": edges, "region/lips": np.array([tuple(e) in wanted for e in edges.tolist()])})


def test_an_open_curve_may_end_where_it_starts() -> None:
    # Two lips that touch: a line goes along one, round the corner and back along the other.
    line = [(1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (3, 3), (3, 2)]
    apart, shut = (_slit(rows, range(5), line) for rows in ([0, 1, 2, 3, 4], [0, 1, 2, 1, 0]))
    found = surface.subd_curves(shut, "lips", start=apart)
    assert found["warnings"] == []
    curve = found["curves"]["lips"]["curve"]
    ends = [curve["controls"][curve["order"][k]] for k in (0, -1)]
    assert not curve["closed"]
    assert ends[0] == ends[1]
    pulled, _ = surface.subd_fit(apart, settings={"curves": {"lips": {"curve": curve}}})
    limit = surface.subd_evaluate(pulled, level=1)[0].point["position"]
    np.testing.assert_allclose(limit[[7, 17]], ends, atol=0.05)


def test_half_a_line_round_two_lips_takes_one_side_of_it() -> None:
    ring = [(1, 1), (1, 2), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1), (2, 1), (1, 1)]
    cage = _slit(range(5), range(-2, 3), ring)
    places = [[0.0, 2.0, 0.0], [0.7, 2.1, 0.0], [1.2, 2.0, 0.0], [0.7, 1.9, 0.0], [0.0, 2.0, 0.0]]
    order = [f"p{k}" for k in range(5)]
    lips = {"order": order, "controls": dict(zip(order, places, strict=True))}
    pulled, _ = surface.subd_fit(cage, settings={"curves": {"lips": {"curve": lips}}, "mirror": True})
    limit = surface.subd_evaluate(pulled, level=1)[0].point["position"].reshape(-1, 3)[:25].reshape(5, 5, 3)
    np.testing.assert_allclose(limit[[1, 3], 2], [[0, 2, 0]] * 2, atol=0.05)
    np.testing.assert_allclose(limit[2, [1, 3], 0], [-1.2, 1.2], atol=0.1)
