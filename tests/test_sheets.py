from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from examples import sheets

import kata


def test_target_pose_and_projection() -> None:
    t = sheets.targets()
    assert t["heads_tall"] == 6.7
    p = sheets.scaffold(t)
    assert p["hip.L"][1] == pytest.approx(0.565 * t["stature"])
    assert p["wrist.L"][0] == -p["wrist.R"][0]
    f = sheets.Frame((512, 960), (0, 0.75, 0), 500)
    wrist = p["wrist.L"]
    assert f.project("front", wrist)[1] == f.project("side", wrist)[1]
    assert f.project("side", wrist)[0] == 256
    assert f.project("back", wrist)[0] == pytest.approx(f.project("front", p["wrist.R"])[0])
    assert f.project("top", (0.1, 1, 0.2)) == (306, 580)
    assert sheets.targets("male")["hand"] > t["hand"]


@pytest.mark.parametrize("view", sheets.VIEWS)
def test_clay_matches_pixels(view: str, sample_glb: Path) -> None:
    frame = sheets.Frame((128, 192), (0, 0.7, 0), 100)
    p = (0.123, 1.3, -0.153)
    rendered = frame.clay(kata.load(sample_glb)[0], view)
    np.testing.assert_allclose(rendered.project([p])[0, :2], frame.project(view, p), atol=0.0001)
    assert rendered.summary["program"]["name"] == "clay"


def test_brief_uses_the_supplied_scale_and_landmarks() -> None:
    t = sheets.targets(heads_tall=6.4, stature=1.6)
    f = sheets.Frame((512, 960), (0, 0.8, 0), 500)
    text = sheets.brief(f, ["side", "top"], t, "Postal courier", marks={"badge": (0.1, 1, 0.2)}, correction="badge")
    for phrase in [
        "3D",
        "90°, nose left",
        "6.4 heads",
        "125.0 px",
        "badge 380.0",
        "badge (306.0,580.0)",
        "Change only badge",
    ]:
        assert phrase in text
    with pytest.raises(ValueError, match="Unknown"):
        sheets.targets(head_tall=7)
    with pytest.raises(ValueError, match="Invalid"):
        sheets.targets(leg_length=0)
    with pytest.raises(ValueError, match="Inconsistent"):
        sheets.scaffold(sheets.targets(leg_length=0.8))


def test_measured_artwork_is_not_the_nominal_grid() -> None:
    f = sheets.Frame((640, 960), (0, 0.75, 0), 500)
    t = sheets.targets()
    xy = {k: f.project("front", v) for k, v in sheets.scaffold(t).items()}
    readings = sheets.measure("front", xy)
    for k in ("heads_tall", "eye_line", "leg_length", "leg_over_torso", "thigh_over_shin", "arm_angle", "hand"):
        assert readings[k]["value"] == pytest.approx(t[k])
        assert readings[k]["status"] == "inside"
    del xy["hip.L"]
    xy["chin"] = (320, xy["chin"][1] + 25)
    result = sheets.measure("front", xy)
    assert result["heads_tall"]["status"] == "outside"
    assert result["leg_length"] == {"status": "unknown"}
    assert "arm_angle" not in sheets.measure("side", xy)
    assert not sheets.measure("top", xy)
    xy["chin"] = xy["crown"]
    with pytest.raises(ValueError, match="landmark"):
        sheets.measure("front", xy)


def test_compare_uses_scale_axes_and_depth() -> None:
    a = sheets.Frame((640, 960), (0, 0.75, 0), 500)
    b = sheets.Frame((640, 960), (0, 1.38, 0), 1000)
    marks = {"pin": (0.1, 1.4, -0.05)}
    drawings = {
        "body": sheets.Drawing("front", a, {"pin": (370, 155)}),
        "detail": sheets.Drawing("side", b, {"pin": (370, 470)}),
        "plan": sheets.Drawing("top", b, {"pin": (420, 530)}),
        "rear": sheets.Drawing("back", a, {}),
    }
    pin = sheets.compare(drawings, marks, tolerance_m=0.02)["pin"]
    assert pin["observed"] == 3
    assert pin["height_spread_m"] == pytest.approx(0.01)
    assert pin["views"]["rear"]["status"] == "unknown"
    assert pin["views"]["plan"]["status"] == "outside"
    assert pin["worst_m"] == pytest.approx(0.1)
    assert pin["views"]["detail"]["status"] == "inside"


def test_repair_preserves_aspect_and_exposes_nonuniform_errors() -> None:
    anchors = {"heel": (10.0, 220.0), "crown": (10.0, 20.0)}
    fixed = sheets.register(anchors, {"heel": (30.0, 420.0), "crown": (30.0, 20.0)})
    assert fixed.apply((15.0, 40.0)) == (40.0, 60.0)
    with pytest.raises(ValueError, match="common"):
        sheets.register(anchors, {"heel": (0, 0)})
    with pytest.raises(ValueError, match="mirrored"):
        sheets.register(anchors, {"heel": (0, 0), "crown": (0, 100)})


def test_the_measured_geometry_names_its_metrics_and_parents(cli_json: Callable[..., Any]) -> None:
    standard = kata.default_standard()
    assert cli_json("check", "standard") == standard
    metrics, profiles = standard["geometry"]["metrics"], standard["geometry"]["profiles"]
    for name, profile in profiles.items():
        assert profile.get("inherits") in profiles.keys() - {name} | {None}
        assert profile["items"].keys() <= metrics.keys()


def test_head_uses_the_same_pose_without_requesting_a_body() -> None:
    f = sheets.Frame((704, 1024), (0, 1.25, 0), 1000)
    text = sheets.brief(f, ["back45"], sheets.targets(), "Curly hair", marks={"pin": (0.1, 1.4, 0)}, head_only=True)
    assert "135°" in text
    assert "pin (281.3,362.0)" in text
    assert "wrist" not in text
    assert "shoe depth" not in text


def test_predict_plan_from_independently_cropped_elevations() -> None:
    front = sheets.Frame((400, 800), (0.1, 1.4, -0.1), 1000)
    side = sheets.Frame((320, 640), (0, 1.3, 0.03), 500)
    a = sheets.Drawing("front", front, {"pin": (250, 400), "eye.R": (50, 420)})
    b = sheets.Drawing("side", side, {"pin": (200, 260)})
    marks = sheets.reconstruct(a, b)
    assert list(marks) == ["pin"]
    assert marks["pin"] == pytest.approx((0.15, 1.41, -0.05))
    assert front.project("top", marks["pin"]) == pytest.approx((250, 450))
    assert sheets.compare({"a": a, "b": b}, marks, tolerance_m=0.01)["pin"]["height_spread_m"] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="profile"):
        sheets.reconstruct(b, a)


def test_a_height_can_drift_across_views_even_with_each_inside_tolerance() -> None:
    f = sheets.Frame((640, 800), (0, 0.8, 0), 400)
    drawings = {
        "f": sheets.Drawing("front", f, {"crown": (310, 114)}),
        "s": sheets.Drawing("side", f, {"crown": (368, 126)}),
        "p": sheets.Drawing("top", f, {"crown": (295, 181)}),
    }
    result = sheets.compare(drawings, {"crown": (0, 1.5, 0)}, tolerance_m=0.02, rows=["crown"])["crown"]
    assert result["views"]["s"]["delta_px"] == (None, 6)
    assert result["views"]["s"]["status"] == "inside"
    assert result["views"]["p"]["status"] == "unknown"
    assert result["height_spread_m"] == pytest.approx(0.03)
    assert result["height_status"] == "outside"
