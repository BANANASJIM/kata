import numpy as np
import pytest

from kata import legacy as kata
from tests.legacy.synthetic import eye_design, face

START = eye_design()

UPPER = [(20, 50), (75, 25), (120, 45)]
LOWER = [(20, 50), (40, 65), (75, 75), (120, 45)]


@pytest.mark.parametrize(("sign", "side"), [(1, "L"), (-1, "R")])
def test_fit_uses_pupil_center_and_keeps_glints_in_screen_axes(sign: int, side: str) -> None:
    x = 100 + sign * 50
    center = 100 - sign * 5
    fit = kata.eye_fit(
        [(200 - x, 50), (100, 21), (x, 49)],
        [(200 - x, 50), (95, 76), (x, 49)],
        iris=(70, 20, 130, 80),
        pupil=(center - 6, 39, center + 6, 57),
        glints=[(center - 18, 44, center - 12, 48)],
        prior=eye_design({"socket_depth": 0.015}),
    )
    assert fit["frame"]["side"] == side
    assert fit["frame"]["center_source"] == "pupil"
    assert fit["frame"]["iris_center_px"] == [center, 48]
    design = fit["design"]
    assert design["socket_depth"] == 0.015
    assert "socket_depth" in fit["inherited"]
    assert "iris_height" in fit["observed"]
    assert design["iris_out"] == pytest.approx(-0.05)
    assert design["iris_up"] == pytest.approx(0.005)
    assert design["iris_width"] == design["iris_height"] == 0.6
    assert design["pupil_height"] == 0.18
    assert design["glints"][0]["x"] == -0.5
    assert design["glints"][0]["ry"] == pytest.approx(4 / 60)
    assert design["contour"]["upper"][0] == pytest.approx([-0.5, -0.015])
    assert design["contour"]["lower"][-1] == pytest.approx([0.5, -0.005])


def test_profile_uses_distinct_socket_and_corner_scales_and_fits_unequal_lids() -> None:
    fit = kata.eye_fit(
        UPPER,
        LOWER,
        profile={"width_px": 200, "socket_px": -2, "spacing_px": 400, "corner_px": 52},
        glints=[],
        prior=START,
    )
    design = fit["design"]
    assert design["socket_depth"] == -0.01
    assert design["corner_recess"] == 0.13
    assert design["glints"] == []
    assert "corner_recess" in fit["observed"]
    assert "ball_depth" in fit["inherited"]
    for lid, points in [("upper", UPPER), ("lower", LOWER)]:
        t = fit["t"][lid]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        np.testing.assert_allclose(np.diff(t), lengths / lengths.sum())
        normalized = design["contour"][lid]
        np.testing.assert_allclose(normalized, (np.asarray(points) - [70, 50]) / [100, -100])
    built = kata.eye_layers(face(), design=design)
    assert "eye.highlight" not in built.parts()
    assert "eye.iris" in built.parts()


def test_incomplete_observations_keep_prior() -> None:
    prior = {"iris_out": 0.05, "iris_up": -0.125, "iris_width": 0.5, "corner_recess": 0.1}
    fit = kata.eye_fit(
        UPPER, LOWER, prior=eye_design(prior), glints=[(60, 50, 65, 55)], profile={"width_px": 50, "socket_px": 1}
    )
    assert fit["frame"]["center_source"] == "prior"
    assert fit["frame"]["iris_center_px"] == [75, 62.5]
    assert fit["design"]["glints"][0]["x"] == -0.5
    assert fit["design"]["socket_depth"] == 0.02
    for key, value in prior.items():
        assert key in fit["inherited"]
        assert fit["design"][key] == value


def test_invalid_front_or_profile_observations() -> None:
    with pytest.raises(ValueError, match="interior"):
        kata.eye_fit(UPPER[:2], LOWER, prior=START)
    with pytest.raises(ValueError, match="corners"):
        kata.eye_fit(UPPER, LOWER[::-1], prior=START)
    with pytest.raises(ValueError, match="above"):
        kata.eye_fit(LOWER, UPPER, prior=START)
    with pytest.raises(ValueError, match="distinct"):
        kata.eye_fit([UPPER[0], *UPPER], LOWER, prior=START)
    with pytest.raises(ValueError, match="nonempty"):
        kata.eye_fit(UPPER, LOWER, iris=(50, 60, 70, 50), prior=START)
    with pytest.raises(ValueError, match="calibration"):
        kata.eye_fit(UPPER, LOWER, profile={"corner_px": 4}, prior=START)
    with pytest.raises(ValueError, match="calibration"):
        kata.eye_fit(UPPER, LOWER, profile={"width_px": 0, "socket_px": 4}, prior=START)


def test_profile_pairs_points_without_shifting_the_front_trace() -> None:
    rim = {"upper": [40, 32, 60], "lower": [40, 41, 48, 60]}
    fit = kata.eye_fit(UPPER, LOWER, profile={"width_px": 200, "rim_px": rim, "socket_px": 2}, prior=START)
    design = fit["design"]
    assert design["contour"]["recess"] == {"upper": [0, -0.04, 0.1], "lower": [0, 0.005, 0.04, 0.1]}
    assert design["socket_depth"] == 0.01
    fitted = kata.eye_layers(face(), design=design)
    flat = kata.eye_layers(face(), design=eye_design({**design, "contour": {**design["contour"], "recess": None}}))
    np.testing.assert_allclose(
        fitted.part("head.face").positions[:, :2], flat.part("head.face").positions[:, :2], atol=1e-7
    )
    for side in "LR":
        curve = fitted.receipt["curves"][f"eye.{side}.upper"]
        points = np.array([curve["controls"][key] for key in curve["order"]])
        assert points[1:-1, 2].max() > points[0, 2]
        assert points[0, 2] - points[-1, 2] == pytest.approx(0.1 * np.ptp(points[:, 0]), abs=1e-7)
    patch = {"contour": {"recess": {"upper": [0, 0.04, 0.1]}}}
    edited = kata.revise(fitted, "head.face", "eye_rig#1", {"design": patch})
    a, b = (c.part("head.face").positions for c in (fitted, edited))
    np.testing.assert_array_equal(a[:, :2], b[:, :2])
    assert (a[:, 2] - b[:, 2]).max() > 0.001


def test_profile_requires_a_calibrated_pair_and_shared_corners() -> None:
    rim = {"upper": [2, 4, 6], "lower": [2, 3, 4, 6]}
    with pytest.raises(ValueError, match="width_px"):
        kata.eye_fit(UPPER, LOWER, profile={"rim_px": rim}, prior=START)
    with pytest.raises(ValueError, match="replaces"):
        kata.eye_fit(UPPER, LOWER, profile={"rim_px": rim, "corner_px": 4, "width_px": 100}, prior=START)
    for lower in ([2, 5, 6], [2, 3, 4, 7], [0, 3, 4, 6]):
        with pytest.raises(ValueError, match=r"per front point|corner"):
            kata.eye_fit(UPPER, LOWER, profile={"rim_px": {**rim, "lower": lower}, "width_px": 100}, prior=START)


def test_fit_names_the_mismatched_corner_in_input_pixels() -> None:
    upper = [(0, 0), (500, -250), (1000, -21.999999999999996)]
    lower = [(0, 0), (500, 120), (1000, -22.000000000000007)]
    with pytest.raises(ValueError, match="outer corner") as error:
        kata.eye_fit(upper, lower, prior=START)
    assert "-21.999999999999996" in str(error.value)
    assert "-22.000000000000007" in str(error.value)
    lower[-1] = upper[-1]
    kata.eye_fit(upper, lower, prior=START)
    with pytest.raises(ValueError, match="inner corner"):
        kata.eye_fit(upper, [(1, 0), *lower[1:]], prior=START)


def test_a_trace_measures_the_eye_without_a_construction() -> None:
    rim = {"upper": [40, 32, 60], "lower": [40, 41, 48, 60]}
    profile = {"width_px": 200, "rim_px": rim, "socket_px": 2}
    iris, pupil, glints = (50, 30, 100, 80), (70, 45, 80, 60), [(60, 40, 64, 44)]
    fit = kata.eye_fit(UPPER, LOWER, profile=profile, iris=iris, pupil=pupil, glints=glints)
    assert {"design", "observed", "inherited"}.isdisjoint(fit)
    trace = fit["trace"]
    np.testing.assert_allclose(trace["contour"]["upper"], (np.asarray(UPPER) - [70, 50]) / [100, -100])
    assert trace["contour"]["recess"] == {"upper": [0, -0.04, 0.1], "lower": [0, 0.005, 0.04, 0.1]}
    assert trace["depth"] == {"socket": 0.01, "corner": None}
    np.testing.assert_allclose(trace["iris"]["center"], [0.05, -0.05])
    np.testing.assert_allclose(trace["iris"]["size"], [0.5, 0.5])
    np.testing.assert_allclose(trace["pupil"]["center"], [0.05, -0.025])
    np.testing.assert_allclose(trace["glints"][0]["center"], [-0.08, 0.08])
    np.testing.assert_allclose(trace["glints"][0]["size"], [0.04, 0.04])
    assert "iris_center_px" not in fit["frame"]
    filled = kata.eye_fit(UPPER, LOWER, profile=profile, prior=START, iris=iris, pupil=pupil, glints=glints)
    assert filled["trace"] == trace
    assert filled["design"]["contour"] == trace["contour"]
    assert [filled["design"]["iris_out"], filled["design"]["iris_up"]] == trace["pupil"]["center"]
