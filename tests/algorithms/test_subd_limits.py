"""Check the saved cage and its evaluated triangles independently of the fit report."""

import re
from typing import Any, Literal

import numpy as np
import pytest

import kata
from kata.algorithms import mesh, surface, topology
from kata.core.packing import triangles


def _grid(n: int) -> kata.Geometry:
    cage: kata.Geometry = surface.subd_cage([[[x * 0.01, y * 0.01, 0.0] for x in range(n)] for y in range(n)])
    return cage


def _assert_positive_areas(shape: kata.Geometry) -> None:
    a, b, c = shape.point["position"][triangles(shape)].astype(float).transpose(1, 0, 2)
    assert np.all(np.cross(b - a, c - a)[:, 2] > 0)


@pytest.mark.parametrize("settle", [False, True])
@pytest.mark.parametrize("x", [0.033, 0.0405])
def test_guide_move_stops_before_inverting_a_triangle(x: float, *, settle: bool) -> None:
    cage = _grid(7)
    ids = cage.point["id"].tolist()
    mid = ids[24]
    settings = {
        "fixed": ids[:24] + ids[25:],
        "points": {mid: [x, 0.03, 0.0]},
        "tolerance_m": 1e-5,
        "settle": settle,
        "details": True,
    }
    fitted, report = surface.subd_fit(cage, settings=settings)
    for shape in (
        fitted,
        surface.subd_evaluate(fitted, level=report["level"])[0],
        surface.subd_evaluate(fitted, level=4)[0],
    ):
        _assert_positive_areas(shape)
    assert report["folded_face_ids"] == []
    assert report["constraints"]["satisfied"]
    if x > cage.point["position"][25, 0]:
        assert report["points"]["max_m"] > report["points"]["tolerance_m"]
        assert mid in report["history"][-1]["held_point_ids"]
        assert any(str(mid) in w and "turn over" in w for w in report["warnings"])
    else:
        assert report["points"]["max_m"] <= report["points"]["tolerance_m"]
        assert report["warnings"] == []


@pytest.mark.parametrize("corner", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_current_limit_measurement_uses_current_sharpness(*, corner: bool, reverse: bool) -> None:
    base = _grid(5)
    positions = base.point["position"].copy()
    positions[12, 2] = 0.01
    smooth = base.replace(point={"position": positions})
    left, mid, right = smooth.point["id"][11:14].tolist()
    if corner:
        sharpness = np.zeros(len(positions), dtype=np.float32)
        sharpness[12] = 2
        sharp = smooth.replace(point={"corner_sharpness": sharpness})
    else:
        sharp, _ = topology.crease(smooth, edges=[[left, mid], [mid, right]], sharpness=2)
    start, current = (sharp, smooth) if reverse else (smooth, sharp)
    goal = surface.subd_evaluate(current, level=2)[0].point["position"][12]
    settings = {"points": {mid: goal}, "details": True}
    measured = surface.subd_measure(current, start=start, settings=settings, at=mid)
    assert measured["points"]["max_m"] < 1e-9
    assert measured["points"]["at_m"] == measured["at"][0]["at_m"]
    np.testing.assert_allclose(measured["points"]["misses"][0]["at_m"], goal, atol=1e-9)


def test_distant_probes_return_a_real_surface_point_or_refuse_unreliable_distances() -> None:
    cage = surface.subd_cage([[[x, y, 0] for x in range(2)] for y in range(2)])
    for z in (1.0, 10000.0):
        spot = surface.subd_measure(cage, at=[0.5, 0.5, z])["at"][0]
        np.testing.assert_allclose(spot["at_m"], [0.5, 0.5, 0], atol=1e-8)
        assert spot["off_surface_m"] == pytest.approx(z)
    with pytest.raises(ValueError, match="too far"):
        surface.subd_measure(cage, at=[0.5, 0.5, 2.0**66])


@pytest.mark.parametrize("flag", [True, np.bool_(0)])
def test_subd_rejects_boolean_distances_and_coordinates(*, flag: bool | np.bool_) -> None:
    cage = _grid(3)
    mid = int(cage.point["id"][4])
    with pytest.raises(TypeError, match="radius_m"):
        surface.subd_measure(cage, at={"point": mid, "radius_m": flag})
    with pytest.raises(TypeError, match="points"):
        surface.subd_fit(cage, settings={"points": {mid: [0.01, flag, 0.0]}})
    with pytest.raises(TypeError, match="at"):
        surface.subd_measure(cage, at={"position": [[0.01, 0.01, flag]]})


def test_collapsed_surface_has_no_local_frame() -> None:
    base = _grid(2)
    cage = base.replace(point={"position": np.zeros_like(base.point["position"])})
    with pytest.raises(ValueError, match="collapsed surface"):
        surface.subd_measure(cage, at=int(cage.point["id"][0]))


def test_settling_crossed_guides_adds_no_fold_to_the_pull() -> None:
    cage = _grid(7)
    ids = cage.point["id"].reshape(7, 7)
    curves = {
        name: {"points": [[0, y, 0], [0.06, y, 0]], "start": ids[row]}
        for name, y, row in (("low", 0.02, 3), ("high", 0.03, 2))
    }
    pulled, settled = (surface.subd_fit(cage, settings={"curves": curves, "settle": on})[1] for on in (False, True))
    assert set(settled["folded_face_ids"]) <= set(pulled["folded_face_ids"])
    assert all(settled["curves"][name]["max_m"] < pulled["curves"][name]["max_m"] for name in curves)
    assert any("changed sides" in word for word in settled["warnings"])


@pytest.mark.parametrize("levels", [[2, 3], [1, 2, 3, 4]])
@pytest.mark.parametrize("settle", [False, True])
def test_coarse_stage_cannot_leave_inversions_on_the_final_grid(levels: list[int], *, settle: bool) -> None:
    cage = kata.Geometry.polygons(
        [[0, 0, 0], [0.02, 0, 0], [0.02, 0.02, 0], [0, 0.02, 0]],
        [0, 1, 2, 3],
        4,
        point_ids=[10, 11, 12, 13],
        face_ids=[9001],
    )
    settings = {
        "points": {12: [0.008, 0.008, 0]},
        "fixed": [10, 11, 13],
        "settle": settle,
        "tolerance_m": 1e-5,
        "stages": [{"level": level} for level in levels],
    }
    fitted, report = surface.subd_fit(cage, settings=settings)
    assert report["level"] == levels[-1]
    _assert_positive_areas(fitted)
    _assert_positive_areas(surface.subd_evaluate(fitted, level=levels[-1])[0])
    assert report["folded_face_ids"] == []
    assert report["points"]["max_m"] > report["points"]["tolerance_m"]
    assert any("turn over" in word for word in report["warnings"])


@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("offset", [10000, -10000])
@pytest.mark.parametrize("settle", [False, True])
def test_saved_triangles_keep_positive_area_at_large_offsets(angle: int, offset: int, *, settle: bool) -> None:
    a = np.deg2rad(angle)
    rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    grid = np.array([[[0.01 * i, 0.01 * j, 0] for i in range(5)] for j in range(5)])
    shift = np.array([offset, 0, 0])
    cage = surface.subd_cage(grid @ rotation.T + shift)
    ids = cage.point["id"].tolist()
    goal = np.array([0.0305, 0.02, 0]) @ rotation.T + shift
    settings = {"points": {ids[12]: goal}, "fixed": ids[:12] + ids[13:], "settle": settle, "tolerance_m": 1e-5}
    fitted, report = surface.subd_fit(cage, settings=settings)
    for shape in (cage, fitted):
        _assert_positive_areas(shape)
        _assert_positive_areas(surface.subd_evaluate(shape, level=report["level"])[0])
    assert report["folded_face_ids"] == []
    assert report["constraints"]["satisfied"]
    assert any("turn over" in word for word in report["warnings"])


@pytest.mark.parametrize("z", [10000.0, -10000.0])
def test_distant_off_centre_probes_keep_in_plane_coordinates(z: float) -> None:
    cage = surface.subd_cage([[[x * 0.001, y * 0.001, 0] for x in range(2)] for y in range(2)])
    spot = surface.subd_measure(cage, at=[0.0004, 0.0005, z])["at"][0]
    expected = [0.0004, 0.0005, 0]
    np.testing.assert_allclose(spot["at_m"], expected, atol=1e-10)
    weights = {entry["point_id"]: entry["weight"] for entry in spot["controls"]}
    reconstructed = np.array([weights[int(pid)] for pid in cage.point["id"]]) @ cage.point["position"]
    np.testing.assert_allclose(reconstructed, expected, atol=1e-10)
    assert spot["off_surface_m"] == pytest.approx(abs(z))


def test_boundary_corner_stays_valid_on_a_finer_grid() -> None:
    cage = kata.Geometry.polygons(
        [[0, 0, 0], [0.02, 0, 0], [0.02, 0.02, 0], [0, 0.02, 0]],
        [0, 1, 2, 3],
        4,
        point_ids=[10, 11, 12, 13],
    )
    settings = {"points": {12: [0.008, 0.008, 0]}, "fixed": [10, 11, 13], "tolerance_m": 1e-5}
    fitted, report = surface.subd_fit(cage, settings=settings)
    _assert_positive_areas(surface.subd_evaluate(fitted, level=report["level"] + 2)[0])
    assert report["points"]["max_m"] > report["points"]["tolerance_m"]


def test_probe_precision_is_preserved_after_translation() -> None:
    base = _grid(2)
    cage = base.replace(point={"position": base.point["position"].astype(float) + 10000.0})
    a, b, c = cage.point["position"][:3].astype(float)
    expected = a + (b - a) * 0.697 + (c - a) * 0.693
    spot = surface.subd_measure(cage, at=expected + np.array([0, 0, 10000.0]))["at"][0]
    weights = {entry["point_id"]: entry["weight"] for entry in spot["controls"]}
    reconstructed = np.array([weights[int(pid)] for pid in cage.point["id"]]) @ cage.point["position"]
    np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(spot["at_m"], expected, rtol=0, atol=1e-10)


def _rolled(degrees: float, columns: int = 7) -> kata.Geometry:
    """A sheet whose last three rows, narrow ones, roll over by an angle."""
    turn = np.radians(degrees)
    lip = 0.0005 * np.arange(1, 4)[:, None] * [np.cos(turn), -np.sin(turn)] + [0.03, 0]
    rows = np.concatenate([[[0.01 * k, 0] for k in range(4)], lip])
    cage: kata.Geometry = surface.subd_cage([[[0.01 * i, y, z] for i in range(columns)] for y, z in rows])
    return cage


@pytest.mark.parametrize(
    "held", ["none", "point", "settle", "point, settle", "fixed", "stiffness", "meets", "boundary_locks"]
)
def test_a_curve_that_a_constraint_holds_back_names_the_constraint(held: str) -> None:
    start = _rolled(0)
    ids = start.point["id"].reshape(7, 7)
    place = surface.subd_evaluate(_rolled(140), level=2)[0].point["position"][:49].reshape(7, 7, 3)
    goals = {name: {"points": place[row].tolist(), "start": ids[row]} for name, row in (("seam", 3), ("rim", 6))}
    settings: dict[str, Any] = {"backend": "cpu", "curves": goals, "tolerance_m": 5e-5, "settle": "settle" in held}
    named = {name: name for name in held.split(", ") if name != "settle"}
    locks: dict[str, Literal["fixed"]] = {}
    if "point" in held:
        settings["points"] = {int(ids[5, 3]): place[5, 3].tolist()}
        named["point"] = f"point {ids[5, 3]}"
    if held == "fixed":
        settings["fixed"] = ids[:3].ravel()
    if held == "stiffness":
        start = start.replace(point={"stiffness": np.repeat([1, 0], [21, 28]).astype(np.float32)})
    if held == "meets":
        settings["meets"] = [{"a": ids[4], "b": ids[5], "gap_m": 4e-4, "mode": "clear"}]
    if held == "boundary_locks":
        edges = np.array([[0, 7], [7, 14]], dtype=np.uint32)
        start = start.replace(edge={"point": edges, "region/side": np.ones(2, dtype=bool)})
        locks["side"] = "fixed"
    _, report = surface.subd_fit(start, settings=settings, boundary_locks=locks)
    warnings = report.get("warnings", [])
    if not named or held == "none":
        assert max(curve["max_m"] for curve in report["curves"].values()) < 5e-5
        assert not any("does not reach" in word for word in warnings)
        return
    assert report["curves"]["rim"]["max_m"] > 1e-3
    (warning,) = [word for word in warnings if "does not reach rim" in word]
    culprits = warning.split("held back by ")[1]
    assert all(name in culprits for name in named.values())
    assert not any("too few cage faces" in word for word in warnings)


@pytest.mark.parametrize("settle", [False, True])
def test_a_curve_too_fine_for_the_cage_is_not_blamed_on_a_point_beside_it(*, settle: bool) -> None:
    cage = _grid(7)
    ids = cage.point["id"].reshape(7, 7)
    wave = [[0.005 * i, 0.03, 0.002 * (i % 2)] for i in range(13)]
    settings = {
        "curves": {"wave": {"points": wave, "start": ids[3]}},
        "points": {int(ids[3, 3]): [0.03, 0.03, 0]},
        "tolerance_m": 1e-4,
        "settle": settle,
    }
    _, report = surface.subd_fit(cage, settings=settings)
    (warning,) = [word for word in report["warnings"] if "does not reach wave" in word]
    assert "too few cage faces" in warning


def test_stiffness_that_takes_back_a_part_of_the_move_is_named() -> None:
    start = _grid(7)
    ids = start.point["id"].reshape(7, 7)
    arch = [[0.01 * i, 0.03, 0.005 * np.sin(np.pi * i / 6)] for i in range(7)]
    stiff = start.replace(point={"stiffness": np.full(49, 0.5, dtype=np.float32)})
    goals: list[dict[str, Any]] = [
        {"curves": {"arch": {"points": arch, "start": ids[3]}}},
        {"points": {int(ids[3, 3]): arch[3]}},
    ]
    for settings in goals:
        settings["tolerance_m"] = 1e-4
        _, report = surface.subd_fit(stiff, settings=settings, respect_stiffness=False)
        assert not any("does not reach" in word for word in report.get("warnings", []))
        _, report = surface.subd_fit(stiff, settings=settings)
        (warning,) = [word for word in report["warnings"] if "does not reach" in word]
        assert "only a part of the way" in warning
        assert "respect_stiffness=False" in warning


def _roll(columns: int, degrees: float) -> tuple[kata.Geometry, dict[str, Any]]:
    """A flat sheet with a narrow rim, and the settings that roll the rim over by an angle."""
    start = _rolled(0, columns)
    ids = start.point["id"].reshape(7, columns)
    goal = surface.subd_evaluate(_rolled(degrees, columns), level=2)[0].point["position"]
    place = goal[: 7 * columns].reshape(7, columns, 3)
    curves = {f"row{row}": {"points": place[row].tolist(), "start": ids[row]} for row in (3, 6)}
    return start, {"backend": "cpu", "curves": curves, "tolerance_m": 5e-5}


def _stiff(cage: kata.Geometry, row: int | slice, column: int | slice, value: float) -> kata.Geometry:
    stiffness = np.zeros((7, len(cage.point["id"]) // 7), dtype=np.float32)
    stiffness[row, column] = value
    return cage.replace(point={"stiffness": stiffness.ravel()})


@pytest.mark.parametrize("value", [0.01, 0.5, 0.99])
@pytest.mark.parametrize("column", [3, slice(None)])
def test_a_partly_stiff_row_far_from_a_roll_leaves_it_alone(value: float, column: int | slice) -> None:
    start, settings = _roll(7, 140)
    free, _ = surface.subd_fit(start, settings=settings)
    fitted, report = surface.subd_fit(_stiff(start, 0, column, value), settings=settings)
    assert max(curve["max_m"] for curve in report["curves"].values()) < 5e-5
    assert report["warnings"] == []
    was, now, bare = (g.point["position"].reshape(7, 7, 3) for g in (start, fitted, free))
    np.testing.assert_array_equal(now[1:], bare[1:])
    np.testing.assert_allclose((now - was)[0, column], (1 - value) * (bare - was)[0, column], atol=1e-7)


@pytest.mark.parametrize("value", [0.1, 0.5, 0.9])
def test_a_partly_stiff_point_on_a_roll_holds_back_only_what_is_near(value: float) -> None:
    start, settings = _roll(21, 140)
    free, _ = surface.subd_fit(start, settings=settings)
    fitted, report = surface.subd_fit(_stiff(start, 6, 10, value), settings=settings)
    assert report["folded_face_ids"] == []
    was, now, bare = (g.point["position"].reshape(7, 21, 3).astype(float) for g in (start, fitted, free))
    np.testing.assert_allclose((now - was)[6, 10], (1 - value) * (bare - was)[6, 10], atol=1e-7)
    far = np.abs(np.arange(21) - 10) > 3
    np.testing.assert_array_equal(now[:, far], bare[:, far])


@pytest.mark.parametrize("value", [0.01, 0.4])
def test_the_same_stiffness_everywhere_takes_back_that_part_of_the_move(value: float) -> None:
    start, settings = _roll(7, 140)
    free, _ = surface.subd_fit(start, settings=settings)
    fitted, _ = surface.subd_fit(_stiff(start, slice(None), slice(None), value), settings=settings)
    was, now, bare = (g.point["position"].astype(float) for g in (start, fitted, free))
    np.testing.assert_allclose(now - was, (1 - value) * (bare - was), atol=1e-7)


def test_one_sided_stiffness_holds_both_sides_alike_under_mirror() -> None:
    x = np.arange(-3, 4) * 0.01
    start = surface.subd_cage([[[a, 0.01 * k, 0.0] for a in x] for k in range(5)])
    ids = start.point["id"].reshape(5, 7)
    arch = {"points": [[a, 0.02, 0.004] for a in x[3:]], "start": ids[2, 3:]}
    settings = {"curves": {"arch": arch}, "mirror": True}
    free, _ = surface.subd_fit(start, settings=settings)
    side = np.zeros((5, 7), dtype=np.float32)
    side[2, 5] = 0.5
    fitted, _ = surface.subd_fit(start.replace(point={"stiffness": side.ravel()}), settings=settings)
    z, bare = (g.point["position"].reshape(5, 7, 3)[2, :, 2] for g in (fitted, free))
    np.testing.assert_allclose(z, bare * [1, 0.5, 1, 1, 1, 0.5, 1], atol=1e-7)


def test_a_partly_stiff_corner_does_not_keep_the_whole_start_from_its_curves() -> None:
    start = _grid(9)
    ids = start.point["id"].reshape(9, 9)
    x, y, _ = start.point["position"].reshape(9, 9, 3).transpose(2, 0, 1)
    turned = np.stack([np.zeros_like(x), y, 0.05 - x], axis=-1)
    curves = {str(row): {"points": turned[row].tolist(), "start": ids[row]} for row in (2, 5, 8)}
    corner = start.replace(point={"stiffness": np.eye(1, 81, dtype=np.float32)[0] * 0.01})
    free, _ = surface.subd_fit(start, settings={"curves": curves})
    fitted, report = surface.subd_fit(corner, settings={"curves": curves})
    assert "kept" not in report["whole"]
    assert report["whole"]["turn_deg"] == pytest.approx(90, abs=0.1)
    np.testing.assert_array_equal(fitted.point["position"][1:], free.point["position"][1:])


def test_steps_that_each_make_a_part_of_the_miss_are_named_by_the_largest() -> None:
    """Stiffness takes back a part of the move and holds more back beside it."""
    start, settings = _roll(7, 120)
    stiff = start.replace(point={"stiffness": np.repeat([0, 0.4, 0], [21, 14, 14]).astype(np.float32)})
    _, report = surface.subd_fit(stiff, settings=settings, respect_stiffness=False)
    assert report["warnings"] == []
    _, report = surface.subd_fit(stiff, settings=settings)
    (warning,) = [word for word in report["warnings"] if "row3 at" in word and "does not reach" in word]
    assert "stiffness" in warning
    assert not any("too few" in word for word in report["warnings"])


def test_many_constraints_give_few_warnings() -> None:
    n = 25
    cage = _grid(n)
    ids = cage.point["id"].reshape(n, n)
    curves = {
        f"row{r}": {"points": [[0.01 * i, 0.01 * r + 0.018, 0] for i in range(n)], "start": ids[r]}
        for r in range(2, n - 2, 2)
    }
    points = {int(ids[r, i]): [0.01 * i, 0.01 * r, 0] for r in range(1, n, 2) for i in range(n)}
    _, report = surface.subd_fit(cage, settings={"curves": curves, "points": points, "tolerance_m": 1e-4})
    held = [word for word in report["warnings"] if "held back by point" in word]
    assert 1 <= len(held) <= 3
    assert any(re.search(r"and \d+ more, beside which", word) for word in held)


def test_a_lock_on_the_line_of_a_curve_is_named_as_the_lock() -> None:
    cage = _grid(5)
    cage = cage.replace(edge={"point": [[i, i + 1] for i in range(4)], "region/side": np.ones(4, dtype=bool)})
    goal = {"points": [[0.01 * i, 0, 0.002] for i in range(5)], "start": "side"}
    _, report = surface.subd_fit(cage, settings={"curves": {"line": goal}}, boundary_locks={"side": "fixed"})
    (warning,) = [word for word in report["warnings"] if "does not reach line" in word]
    assert "boundary_locks holds the cage there" in warning
    assert "reach_m" not in warning


def test_separate_is_named_where_it_takes_a_layer_off_its_curve() -> None:
    rows = [[[0.01 * i, 0.01 * j, z] for i in range(5)] for z in (0.0, 0.004) for j in range(5)]
    sheets = surface.subd_cage(rows)
    corners = sheets.corner["point"].reshape(-1, 4)
    corners = corners[(corners // 25).min(1) == (corners // 25).max(1)]
    layers = kata.Geometry.polygons(sheets.point["position"], corners.ravel(), 4)
    layers = layers.replace(face={"region/top": corners[:, 0] >= 25})
    line = {"points": [[0.01 * i, 0.02, 0.001] for i in range(5)], "start": layers.point["id"][35:40]}
    settings = {
        "curves": {"line": line},
        "fixed": layers.point["id"][:25],
        "separate": {"region": "top", "clearance_m": 0.003, "passes": 4},
        "tolerance_m": 1e-4,
    }
    _, report = surface.subd_fit(layers, settings=settings)
    (warning,) = [word for word in report["warnings"] if "does not reach line" in word]
    assert "lower its clearance_m" in warning


def test_curves_that_do_not_give_a_cage_again_name_the_region_the_miss_and_the_reason() -> None:
    start = _grid(7)
    ids = start.point["id"].reshape(7, 7)
    start = start.replace(face={"region/rim": np.repeat([False, True], [24, 12])})
    raised = start.point["position"] + np.repeat([0, 0.004], [35, 14])[:, None] * [0, 0, 1]
    cage = start.replace(point={"position": raised.astype(np.float32)})
    assert surface.subd_curves(cage, start=start, tolerance_m=2e-4)["warnings"] == []
    settings = {"fixed": ids[5:].ravel()}
    (warning,) = surface.subd_curves(cage, start=start, settings=settings, tolerance_m=2e-4)["warnings"]
    assert re.search(r"points stay off it, rim by about [34] mm", warning)
    assert "fixed, slides or reach_m holds the cage there" in warning


def test_two_fingers_pulled_into_each_other_are_named_with_how_many_faces_cross() -> None:
    def finger(x: float) -> kata.Geometry:
        turns = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        rings = [[[x + 0.008 * np.cos(t), y, 0.008 * np.sin(t)] for t in -turns] for y in np.linspace(0, 0.05, 6)]
        tube: kata.Geometry = surface.subd_cage(rings, closed=True)
        return tube

    hand, _ = mesh.combine(index=finger(0), middle=finger(0.02))
    tip = hand.point["id"][40:48]
    ring = np.add(surface.subd_evaluate(hand, level=2)[0].point["position"][40:48], [0.012, 0, 0])
    curve = {"points": np.concatenate([ring, ring[:1]]).tolist(), "start": [*tip.tolist(), int(tip[0])]}
    settings = {"curves": {"tip": curve}, "fixed": hand.point["id"][np.r_[0:8, 48:96]].tolist()}
    _, report = surface.subd_fit(hand, settings=settings)
    assert report["folded_face_ids"] == []
    for words in ("the surface passes through itself where the start does not: ", "the control cage self-intersects"):
        (word,) = [word for word in report["warnings"] if words in word]
        assert re.search(r"index through middle near \([^)]*\) mm \(\d+ faces\)", word)
