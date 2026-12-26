"""Check the saved cage and its evaluated triangles independently of the fit report."""

import numpy as np
import pytest

import kata
from kata.algorithms import surface, topology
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
        assert "warnings" not in report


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


def test_settling_crossed_guides_preserves_the_starting_orientation() -> None:
    cage = _grid(7)
    ids = cage.point["id"].reshape(7, 7)
    curves = {
        name: {"points": [[0, y, 0], [0.06, y, 0]], "start": ids[row]}
        for name, y, row in (("low", 0.02, 3), ("high", 0.03, 2))
    }
    fitted, report = surface.subd_fit(cage, settings={"curves": curves, "settle": True})
    for shape in (fitted, surface.subd_evaluate(fitted)[0]):
        _assert_positive_areas(shape)
    assert report["folded_face_ids"] == []
    assert any("does not reach" in word for word in report["warnings"])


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
