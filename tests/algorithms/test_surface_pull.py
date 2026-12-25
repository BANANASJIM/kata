"""Pulling a cage by curves that say where its own lines should go."""

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

import kata
from kata.algorithms import mesh, surface, topology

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
    assert "warnings" not in report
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
    with pytest.raises(ValueError, match="size must be positive, and it moves the whole start"):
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
        assert "warnings" not in report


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


def test_the_wrong_curve_comes_first() -> None:
    cage = _tube()
    goals: dict[str, Any] = {f"ring{k}": _ring(0.06, LEVELS[k]) for k in (0, 5, 10, 15)}
    goals["front"] = {"curve": _curve([[0, 0, 0.06], [0, 0.15, 0.06], [0, 0.3, 0.06]])}
    good, report = surface.subd_fit(cage, settings={"curves": goals})
    assert "warnings" not in report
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
    assert "warnings" not in firm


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


def test_a_target_says_the_size() -> None:
    cage = _tube()
    target = surface.subd_evaluate(cage)[0]
    # Twice as wide as its line on the start.
    wide: dict[str, Any] = {"mouth": {"curve": _curve([[-0.026, 0.14, 0.044], [0, 0.14, 0.05], [0.026, 0.14, 0.044]])}}
    wide["mouth"]["start"] = _ids(cage)[7, [23, 0, 1]]
    settings = {"backend": "cpu", "curves": wide}
    pulled, report = surface.subd_fit(cage, target, settings=settings)
    assert report["whole"]["size"] == 1
    assert report["regions"]["unmarked"]["max_m"] < 1e-3
    # Curves of another size all over do not move the start away from the target either.
    small = _lifted(cage, lambda points: points * 0.8, (0, 5, 10, 15))
    _, other = surface.subd_fit(cage, target, settings={"backend": "cpu", "curves": small})
    assert (other["whole"]["size"], other["whole"]["kept"]) == (1, "a target shows its size and place")
    # The target decides everywhere, so nothing is loose or blue.
    assert report["loose"] == []
    shown = surface.subd_measure(pulled, target, start=cage, settings=settings)
    assert shown["drawing"]["surface"].point["fit"].min() == 0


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
    assert "warnings" not in report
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
    assert "warnings" not in report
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
    assert "warnings" not in report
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
        (entry, "takes the curve itself: give its 'curve'"),
        ([row[2], row[3], row[2], row[3]], "runs over one cage edge twice, the second time at points .* 1 and 2"),
        ([row[2], row[2], row[3]], "twice in a row, 0 and 1 in its list"),
        ([row[2], row[3], row[5]], r"none joins points \d+ and \d+, 1 and 2 in its list"),
    ):
        with pytest.raises(ValueError, match=words):
            surface.subd_fit(cage, settings={"curves": {"x": {"curve": line, "start": start}}})
    with pytest.raises(ValueError, match="from curve_trace give the inner one"):
        surface.subd_fit(cage, settings={"curves": {"front": {"curve": entry}}})
    with pytest.raises(ValueError, match="its controls all lie in one place"):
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
    assert report["folded_face_ids"]
    assert _warned(report, "the surface passes through itself at folded_face_ids, beside")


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
    always = {"curves", "conflicts", "loose", "whole", "folded_face_ids", "level"}
    _, report = surface.subd_fit(cage, settings=settings)
    assert set(report) - {"warnings"} == always
    _, report = surface.subd_fit(cage, settings=settings | {"details": True})
    assert set(report) - {"warnings"} == always | {"before", "strain", "corners", "history"}
    target = surface.subd_evaluate(cage)[0]
    _, report = surface.subd_fit(cage, target, settings=settings | {"backend": "cpu", "fixed": _ids(cage)[0].tolist()})
    assert set(report) - {"warnings"} == always | {"regions", "projector", "constraints"}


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
    assert "warnings" not in report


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
