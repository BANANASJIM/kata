import numpy as np
import pytest

import kata
from tests.synthetic import face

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
        prior={"socket_depth": 0.015},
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
    fit = kata.eye_fit(UPPER, LOWER, prior=prior, glints=[(60, 50, 65, 55)], profile={"width_px": 50, "socket_px": 1})
    assert fit["frame"]["center_source"] == "prior"
    assert fit["frame"]["iris_center_px"] == [75, 62.5]
    assert fit["design"]["glints"][0]["x"] == -0.5
    assert fit["design"]["socket_depth"] == 0.02
    for key, value in prior.items():
        assert key in fit["inherited"]
        assert fit["design"][key] == value


def test_invalid_front_or_profile_observations() -> None:
    with pytest.raises(ValueError, match="interior"):
        kata.eye_fit(UPPER[:2], LOWER)
    with pytest.raises(ValueError, match="corners"):
        kata.eye_fit(UPPER, LOWER[::-1])
    with pytest.raises(ValueError, match="above"):
        kata.eye_fit(LOWER, UPPER)
    with pytest.raises(ValueError, match="distinct"):
        kata.eye_fit([UPPER[0], *UPPER], LOWER)
    with pytest.raises(ValueError, match="nonempty"):
        kata.eye_fit(UPPER, LOWER, iris=(50, 60, 70, 50))
    with pytest.raises(ValueError, match="calibration"):
        kata.eye_fit(UPPER, LOWER, profile={"corner_px": 4})
    with pytest.raises(ValueError, match="calibration"):
        kata.eye_fit(UPPER, LOWER, profile={"width_px": 0, "socket_px": 4})
