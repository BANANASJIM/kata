from pathlib import Path

import numpy as np
import pytest

import kata
from kata import sheets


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
