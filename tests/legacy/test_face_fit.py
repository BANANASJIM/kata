import numpy as np
import pytest
from examples.face_fit import controls, fit, profile

from kata import legacy as kata
from tests.legacy.test_anatomy import face


def test_fit_protects_sections_and_can_replay_its_shape() -> None:
    ch = face()
    before = profile(ch)
    targets = {"width20": before["width20"] + 4, "nose_z": before["nose_z"] - 2}
    edited, report = fit(ch, targets, ["chin_width", "nose_depth"])
    measured = profile(edited)
    assert measured == report["after"]
    for k in (*targets, "width50", "width80", "z10", "z36"):
        assert measured[k] == pytest.approx(report["goals"][k], abs=0.1)
    assert profile(ch) == before
    replay = kata.deform(ch, controls=report["controls"], control_set=controls(ch))
    assert profile(replay) == measured


def test_eye_wrap_reduces_far_eye_projection_without_losing_the_opening() -> None:
    ch = face()
    goal = 0.58
    edited, report = fit(ch, {"far_over_near_45": goal}, ["eye_wrap"])
    assert goal < report["after"]["far_over_near_45"] < report["before"]["far_over_near_45"]
    assert report["after"]["outer_corner_setback"] > report["before"]["outer_corner_setback"]
    assert kata.anatomy(edited)["scale"]["eye_confidence"] == "confirmed"
    np.testing.assert_allclose(report["before"]["eye_width"] + report["before"]["intercanthal"], 100)


def test_fit_respects_one_sided_limits_and_rejects_invalid_inputs() -> None:
    ch = face()
    targets = {"nose_z": profile(ch)["nose_z"] - 10}
    _, report = fit(ch, targets, ["nose_depth"], limits={"nose_depth": (-0.0001, 0)})
    assert report["controls"]["nose_depth"] == pytest.approx(-0.0001)
    with pytest.raises(ValueError, match="include zero"):
        fit(ch, targets, ["nose_depth"], limits={"nose_depth": (0, 0)})
    with pytest.raises(ValueError, match="distinct"):
        fit(ch, targets, [])
    with pytest.raises(ValueError, match="Unknown readings"):
        fit(ch, {"nose": 2}, ["nose_depth"])
